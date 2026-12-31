from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from math import log, sqrt
from pathlib import Path
from statistics import pstdev
import threading
from time import monotonic, perf_counter
from typing import Any

from .auto_optimizer import get_bucket_calibration
from .backtest import (
    apply_fdr_adjustment,
    beats_baseline,
    fast_holdout_backtest,
    is_reliable,
    ranking_key,
)
from .calibration import (
    aci_asymmetric_bounds,
    calibrate_and_conformal_k,
    calibrate_and_conformal_k_from_samples,
    estimate_asymmetric_k,
    interval_from_band,
    point_shrink,
)
from .config import DEFAULT_DATA_FILE, DEFAULT_HORIZON, MAX_HORIZON
from .costs import CostModel, DEFAULT_COST_MODEL
from .data import MarketRecord, group_by_item, list_items, load_market_data
from .direction_model import predict_direction_signal
from .features import enrich_records
from .forecast_tracker import _source_bucket, record_forecast_run
from .market_maker import analyze_main_force_layout, learned_layout, load_phase_model
from .models import create_model, describe_models, model_ids
from .quality import check_quality
from .risk import full_risk_report
from .steamdt import SteamDTItemSnapshot, fetch_snapshot, snapshot_to_json
from .steamdt_openapi import (
    SteamDTOpenAPIError,
    get_base_item_rarity,
    load_base_items,
    load_market_records_for_item,
    openapi_configured,
)
from .trade_plan import build_trade_plan


_CACHE_LOCK = threading.RLock()
_DATA_CACHE: dict[tuple[str, int], list[MarketRecord]] = {}
_GROUPED_DATA_CACHE: dict[tuple[str, int], dict[str, list[MarketRecord]]] = {}
_SNAPSHOT_CACHE: dict[str, tuple[float, SteamDTItemSnapshot | None, str]] = {}
_SNAPSHOT_CACHE_TTL_SECONDS = 180.0
_FORECAST_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, object]]] = {}
_FORECAST_CACHE_TTL_SECONDS = 180.0
_FORECAST_CACHE_MAX_ITEMS = 64


def _phase_model():
    """加载学习式阶段模型。返回 None 时所有调用方自动退回规则判断。

    单独包一层是为了让「模型是否存在」这件事只有一个入口，
    测试里也只需要替换这一个函数就能模拟模型缺失。
    """
    return load_phase_model()

def _data_file_key(data_file: Path | str) -> tuple[str, int]:
    path = Path(data_file).resolve()
    return str(path), path.stat().st_mtime_ns


def _load_market_data_cached(data_file: Path | str) -> list[MarketRecord]:
    key = _data_file_key(data_file)
    with _CACHE_LOCK:
        cached = _DATA_CACHE.get(key)
        if cached is not None:
            return cached
    path, _ = key
    records = load_market_data(path)
    grouped = group_by_item(records)
    with _CACHE_LOCK:
        _DATA_CACHE.clear()
        _GROUPED_DATA_CACHE.clear()
        _DATA_CACHE[key] = records
        _GROUPED_DATA_CACHE[key] = grouped
    return records


def _load_grouped_data_cached(data_file: Path | str) -> dict[str, list[MarketRecord]]:
    key = _data_file_key(data_file)
    with _CACHE_LOCK:
        cached = _GROUPED_DATA_CACHE.get(key)
        if cached is not None:
            return cached
    _load_market_data_cached(data_file)
    with _CACHE_LOCK:
        return _GROUPED_DATA_CACHE.get(key, {})


def _snapshot_for_item(item_id: str, use_live: bool, *, skip_network: bool = False) -> tuple[SteamDTItemSnapshot | None, str]:
    if not use_live:
        return None, "local"
    now = monotonic()
    with _CACHE_LOCK:
        hit = _SNAPSHOT_CACHE.get(item_id)
        if hit is not None and (now - hit[0]) <= _SNAPSHOT_CACHE_TTL_SECONDS:
            return hit[1], hit[2]
    if skip_network:
        return None, "steamdt_openapi"
    try:
        snap = fetch_snapshot(item_id)
        res = (snap, "steamdt")
    except Exception:
        res = (None, "local_fallback")
    with _CACHE_LOCK:
        if len(_SNAPSHOT_CACHE) >= 256:
            _SNAPSHOT_CACHE.clear()
        _SNAPSHOT_CACHE[item_id] = (monotonic(), res[0], res[1])
    return res


def _steamdt_rarity_for_item(item_id: str) -> str:
    try:
        return get_base_item_rarity(item_id)
    except SteamDTOpenAPIError:
        return "Unknown"


def _records_for_item(
    item_id: str,
    grouped: dict[str, list[MarketRecord]],
    *,
    refresh_live: bool,
    allow_local_fallback: bool,
) -> tuple[list[MarketRecord], str]:
    if not refresh_live and allow_local_fallback and item_id in grouped:
        return grouped[item_id], "local"

    # 优先零网络开销命中本地真实池（当今日/近期缓存已就绪时，避免每次点击重新拉网络）
    if refresh_live:
        try:
            from .real_data import load_real_kline_dataset

            real_grouped, _ = load_real_kline_dataset()
            recs_mem = real_grouped.get(item_id)
            if recs_mem and len(recs_mem) >= 30 and recs_mem[-1].date >= date.today():
                return recs_mem, "steamdt_openapi"
        except Exception:
            pass

    if openapi_configured():
        try:
            # 交互分析优先复用 30min 日线缓存与 6h 小时线缓存（background auto_sync 持续增量刷新）
            records = load_market_records_for_item(
                item_id,
                rarity=_steamdt_rarity_for_item(item_id),
                refresh=False,
                allow_stale_hourly=True,
            )
            if records:
                return records, "steamdt_openapi"
        except SteamDTOpenAPIError as exc:
            if not allow_local_fallback:
                raise SteamDTOpenAPIError(f"实时读取 SteamDT K 线失败：{exc}") from exc

    if allow_local_fallback and item_id in grouped:
        return grouped[item_id], "local"

    try:
        records = load_market_records_for_item(
            item_id,
            rarity=_steamdt_rarity_for_item(item_id),
            refresh=False,
            allow_stale_hourly=True,
        )
        if records:
            return records, "steamdt_openapi_cache"
    except SteamDTOpenAPIError as exc:
        raise SteamDTOpenAPIError(f"实时读取 SteamDT K 线失败：{exc}") from exc

    raise KeyError(f"Unknown item_id: {item_id}")


def _records_with_live_snapshot(
    records: list[MarketRecord], snapshot: SteamDTItemSnapshot | None
) -> list[MarketRecord]:
    if snapshot is None or snapshot.lowest_price is None:
        return records
    if not records:
        return records
    latest = records[-1]
    live_volume = latest.volume
    if snapshot.transaction_count_3d:
        live_volume = max(float(snapshot.transaction_count_3d) / 3.0, live_volume * 0.65)
    live_record = MarketRecord(
        item_id=latest.item_id,
        date=latest.date,
        price=float(snapshot.lowest_price),
        volume=live_volume,
        supply=latest.supply,
        rarity=latest.rarity,
        sentiment=latest.sentiment,
        steam_index=latest.steam_index,
    )
    return records[:-1] + [live_record]


def _recent_log_returns(prices: list[float], window: int = 45) -> list[float]:
    values: list[float] = []
    for index in range(max(1, len(prices) - window), len(prices)):
        previous = prices[index - 1]
        current = prices[index]
        if previous > 0 and current > 0:
            values.append(log(current / previous))
    return values


def _prediction_bounds(records: list[MarketRecord], horizon: int) -> tuple[float, float]:
    """价格包络：只用来拦住模型的荒谬外推，不参与区间校准。

    历史上这里同时承担了两个职责，会互相打架：
      - 拦住模型外推（例如把 14 步预测推到 +80%）
      - 隐含地限制了区间宽度

    实测：horizon=60 时包络只能容纳 k=2.14，而校准出的 k=2.2 会被截断，
    覆盖率因此系统性偏低。更糟的是 clip 是硬切，会把"模型外推离谱"
    这个重要事实悄悄抹掉。

    所以现在职责分开：
      - 本函数只给价格路径兜底（放宽到 3.5σ，只拦真正荒谬的值）；
      - 区间宽度完全由 calibration 的 k 决定，不再被这里限制。
    """
    prices = [record.price for record in records]
    if len(prices) < 3 or not prices[-1]:
        return 0.01, float("inf")
    returns = _recent_log_returns(prices)
    volatility = pstdev(returns) if len(returns) > 2 else 0.025
    span = 3.5 * volatility * sqrt(max(horizon, 1))
    span = max(0.05, min(span, 0.80))
    return prices[-1] * (1 - span), prices[-1] * (1 + span)


def _stabilize_points(
    records: list[MarketRecord],
    points: list[dict[str, object]],
    anchor_price: float,
    shrink: float = 0.0,
    sigma: float = 0.02,
    k: float = 2.2,
    k_low: float | None = None,
    k_high: float | None = None,
) -> list[dict[str, object]]:
    """对模型输出做三重稳健化：收缩到基准、价格包络、经验校准区间。

    三层职责严格分开，不再互相干扰：
      1. shrink  —— 按样本外证据强度，把点预测向随机漫步收缩；
      2. 包络    —— 只拦「荒谬到不可能」的外推，且被拦下时标记出来；
      3. 区间    —— 完全由 calibration 的 k 决定，不受包络限制。

    第 3 点曾经踩过坑：早期区间也被包络 clip，horizon=60 时包络只能
    容纳 k=2.14，而校准 k=2.2，于是区间被硬切，覆盖率系统性低于名义值。
    区间一旦不诚实，"报 90% 实际 80%" 的危害比没有区间更大。
    """
    if not points:
        return points
    horizon = len(points)
    envelope_lower, envelope_upper = _prediction_bounds(records, horizon)

    stabilized: list[dict[str, object]] = []
    for index, point in enumerate(points, start=1):
        raw_price = float(point["price"])
        price = raw_price
        clipped = False
        if shrink > 0:
            # 对数空间线性收缩到 anchor，等价于「按证据强度相信模型」。
            if price > 0 and anchor_price > 0:
                target_log = log(price / anchor_price) * (1.0 - shrink)
                price = anchor_price * _exp(target_log)
        if price < envelope_lower or price > envelope_upper:
            clipped = True
            price = max(envelope_lower, min(envelope_upper, price))
        if k_low is not None and k_high is not None:
            base_lower, base_upper = aci_asymmetric_bounds(price, sigma, index, k_low, k_high)
        else:
            base_lower, base_upper = interval_from_band(price, k, sigma, index)
        updated = dict(point)
        updated["raw_price"] = round(raw_price, 2)
        updated["price"] = round(price, 2)
        updated["lower"] = round(max(0.01, base_lower), 2)
        # 上界必须不小于价格本身，否则区间逻辑自相矛盾。
        updated["upper"] = round(max(base_upper, price), 2)
        if clipped:
            # 显式记录被包络拦下，而不是悄悄改掉数字。
            updated["envelope_clipped"] = True
        stabilized.append(updated)
    return stabilized


def _exp(value: float) -> float:
    from math import exp

    return exp(value)


def _skill_shrink(metrics: dict[str, float]) -> float:
    """根据样本外证据决定预测向随机漫步收缩多少。

    旧实现只看 skill_score（MAPE 相对基准的改善比例），
    但 MAPE 的差异在 8 折下噪声极大：同一模型的不同窗口
    MAPE 变异系数达 50%~65%，所以 skill_score 经常在 ±10% 间乱跳。
    现在改用配对 t 统计量作为证据强度，只有在统计上站得住时才保留
    模型信息，否则几乎完全退化为随机漫步。
    """
    edge = (
        (metrics.get("baseline_mape", 0.0) - metrics.get("mape", 0.0))
        / metrics["baseline_mape"]
        if metrics.get("baseline_mape")
        else 0.0
    )
    return point_shrink(metrics.get("edge_t_stat", 0.0), edge)


def _confidence(metrics: dict[str, float], model_spread: float, quality_score: float) -> float:
    """置信度综合三件事：样本外技能、模型分歧、数据质量。"""
    direction = metrics.get("directional_accuracy", 0.5)
    mape = metrics.get("mape", 0.1)
    samples = metrics.get("sample_count", 0.0)
    sample_factor = min(1.0, samples / 40.0)
    base = 0.45 * direction + 0.35 * (1 - min(mape, 0.35) / 0.35) + 0.20 * sample_factor
    base *= 1.0 - min(0.35, model_spread)
    base *= 0.70 + 0.30 * max(0.0, min(1.0, quality_score))
    if not is_reliable(metrics):
        base *= 0.55
    return round(max(0.05, min(0.95, base)), 4)


def _signal(
    last_price: float,
    forecast: list[dict[str, object]],
    metrics: dict[str, float],
    volatility: float,
    horizon: int,
    confidence: float,
    cost_model: CostModel,
    quality_usable: bool,
    stale_days: int,
    beats_baseline_flag: bool = True,
) -> dict[str, object]:
    """成本感知的信号。

    早期版本固定用 +5.5% / -3.5% 阈值，完全没考虑：
      - 手续费+滑点让 +3% 的预测其实亏钱；
      - 不同标的波动率差 5 倍，同一阈值毫无意义；
      - horizon 越长，需要覆盖的成本和不确定性越大。
    """
    target = float(forecast[-1]["price"]) if forecast else last_price
    gross_return = (target - last_price) / last_price if last_price else 0.0

    # 阈值 = 成本线 + 波动率噪声门槛，随 horizon 放大。
    noise_floor = max(1.2 * volatility * sqrt(max(horizon, 1)), 0.015)
    buy_threshold = cost_model.required_return(horizon, edge_multiple=2.0) + noise_floor
    sell_threshold = -(cost_model.required_return(horizon, edge_multiple=1.5) + noise_floor * 0.8)

    net_return = cost_model.net_return(gross_return, horizon)

    if gross_return >= buy_threshold and net_return > 0:
        action = "BUY"
    elif gross_return <= sell_threshold:
        action = "SELL"
    else:
        action = "HOLD"

    # 硬约束：任一成立就只允许观察，绝不给出可执行方向。
    suppress_reason: str | None = None
    if action != "HOLD":
        if not beats_baseline_flag:
            suppress_reason = "该模型样本外未跑赢随机漫步，方向信号不足以覆盖成本"
        elif not quality_usable:
            suppress_reason = "数据质量不足"
        elif stale_days > 10:
            suppress_reason = f"数据停更 {stale_days} 天"
    if suppress_reason:
        action = "HOLD"

    # 止损按波动率定，而不是固定 -6%。
    stop_distance = max(1.8 * volatility * sqrt(max(horizon, 1)), 0.03)
    stop_distance = min(stop_distance, 0.18)

    signal = {
        "action": action,
        "expected_return": round(gross_return, 4),
        "net_expected_return": round(net_return, 4),
        "expected_price": round(target, 2),
        "confidence": confidence,
        "buy_threshold": round(buy_threshold, 4),
        "sell_threshold": round(sell_threshold, 4),
        "breakeven_return": round(cost_model.breakeven_move(horizon), 4),
        "take_profit": round(last_price * (1 + max(gross_return, buy_threshold) * 0.75), 2),
        "stop_loss": round(last_price * (1 - stop_distance), 2),
    }
    if suppress_reason:
        signal["suppressed_reason"] = suppress_reason
    return signal


def available_items(
    data_file: Path | str = DEFAULT_DATA_FILE,
    *,
    query: str = "",
    include_remote: bool = False,
    real_only: bool = False,
    limit: int = 600,
) -> list[dict[str, object]]:
    from .real_data import get_chinese_name_map, load_real_kline_dataset

    grouped_real, real_summaries = load_real_kline_dataset()
    real_by_id: dict[str, dict[str, object]] = {}
    for s in real_summaries:
        real_by_id[s.item_id] = {
            "item_id": s.item_id,
            "market_hash_name": s.item_id,
            "latest_price": s.last_close,
            "last_date": s.last_date,
            "history_points": s.rows,
            "local_history": True,
            "is_real": True,
            "source": "steamdt_real",
        }

    if real_only and real_by_id:
        local_by_id = real_by_id
    else:
        local = list_items(_load_market_data_cached(data_file))
        local_by_id = {str(item["item_id"]): dict(item) for item in local}
        for iid, r_item in real_by_id.items():
            merged = dict(local_by_id.get(iid) or {})
            merged.update(r_item)
            local_by_id[iid] = merged

    zh_map = get_chinese_name_map(list(local_by_id.keys()))
    for iid, item in local_by_id.items():
        if iid in zh_map:
            item["display_name"] = zh_map[iid]

    catalog = list(local_by_id.values())
    if include_remote:
        try:
            remote = load_base_items()
        except SteamDTOpenAPIError:
            remote = []
        remote_by_id = {str(item["item_id"]): dict(item) for item in remote}
        for item_id, item in local_by_id.items():
            if item_id in remote_by_id:
                merged = remote_by_id[item_id]
                merged.update(item)
                merged["local_history"] = True
                remote_by_id[item_id] = merged
            else:
                item["local_history"] = True
                remote_by_id[item_id] = item
        catalog = list(remote_by_id.values())

    needle = query.strip().casefold()
    if needle:
        fields = ("display_name", "item_id", "market_hash_name", "weapon", "finish", "wear", "rarity")
        catalog = [
            item
            for item in catalog
            if any(needle in str(item.get(field) or "").casefold() for field in fields)
        ]
    catalog.sort(
        key=lambda item: (
            0 if item.get("is_real") else 1,
            0 if item.get("history_points") else 1,
            str(item.get("item_id") or "").casefold(),
        )
    )
    return catalog[: max(1, min(int(limit), 800))]


def model_catalog() -> list[dict[str, object]]:
    return describe_models()


def forecast_item(
    item_id: str,
    data_file: Path | str = DEFAULT_DATA_FILE,
    horizon: int = DEFAULT_HORIZON,
    selected_models: list[str] | None = None,
    use_live: bool = True,
    cost_model: CostModel = DEFAULT_COST_MODEL,
    record_ledger: bool = False,
) -> dict[str, object]:
    t_start = perf_counter()
    horizon = max(1, min(int(horizon), MAX_HORIZON))
    selected_models = selected_models or [
        "wyckoff_panel",
        "elite_blend",
        "analog_p50",
        "quantile_direct_l1",
        "alpha_v3_curve",
        "direct_ridge",
        "naive",
    ]
    valid_models = [model_id for model_id in selected_models if model_id in model_ids()]
    if not valid_models:
        raise ValueError("No valid model ids selected")

    data_path, data_mtime = _data_file_key(data_file)
    cost_key = (
        cost_model.platform,
        round(cost_model.fee_rate, 6),
        round(cost_model.withdraw_fee_rate, 6),
        round(cost_model.half_spread, 6),
        round(cost_model.slippage, 6),
        round(cost_model.capital_rate_annual, 6),
        int(cost_model.trade_lock_days),
    )
    grouped = _load_grouped_data_cached(data_file)
    raw_records, records_source = _records_for_item(
        item_id,
        grouped,
        refresh_live=use_live,
        allow_local_fallback=True,
    )
    # 已有当日真实 SteamDT K 线时跳过慢速 HTML 网页抓取（若快照缓存仍热则免费复用）
    has_fresh_real = (
        records_source.startswith("steamdt_openapi")
        and bool(raw_records)
        and raw_records[-1].date >= date.today()
    )
    snapshot, data_source = _snapshot_for_item(item_id, use_live, skip_network=has_fresh_real)
    raw_records = _records_with_live_snapshot(raw_records, snapshot)
    if records_source.startswith("steamdt_openapi"):
        data_source = "steamdt_openapi+snapshot" if snapshot else records_source

    # 质量校验先于建模：去掉重复/非正价，并拿到时效与缺口报告。
    records, quality = check_quality(raw_records)
    if not records:
        raise KeyError(f"Unknown item_id or empty history: {item_id}")
    last_price = records[-1].price
    last_date_iso = records[-1].date.isoformat()

    is_synthetic_run = (
        records_source == "local" and Path(data_file).name == "sample_prices.csv"
    )
    opt_bucket = _source_bucket(data_source, is_synthetic=is_synthetic_run)
    bucket_cal = get_bucket_calibration(opt_bucket)
    opt_version = int(bucket_cal.get("version", 0)) if bucket_cal else 0

    cache_key = (
        item_id,
        horizon,
        data_path,
        data_mtime,
        tuple(valid_models),
        bool(use_live),
        cost_key,
        last_date_iso,
        round(last_price, 2),
        len(records),
        opt_version,
    )
    now = monotonic()
    with _CACHE_LOCK:
        cached = _FORECAST_CACHE.get(cache_key)
    if cached is not None and now - cached[0] <= _FORECAST_CACHE_TTL_SECONDS:
        payload = dict(cached[1])
        payload["generated_at"] = datetime.now(timezone.utc).isoformat()
        payload["cache_hit"] = True
        payload["elapsed_ms"] = round((perf_counter() - t_start) * 1000, 1)
        if record_ledger:
            # 同一交易日同模型台账按日去重，命中缓存后补记也不会重复写入
            try:
                payload["ledger_written"] = record_forecast_run(payload)
            except Exception:
                payload["ledger_written"] = 0
        return payload

    prices = [record.price for record in records]
    volatility = pstdev(_recent_log_returns(prices)) if len(prices) > 3 else 0.02

    opt_shrink_map = (bucket_cal or {}).get("shrink_overrides") or {}
    opt_k_map = (bucket_cal or {}).get("k_overrides") or {}
    phase_model = _phase_model()
    data_file_name = Path(data_file).name

    def _run_one_model(model_id: str) -> tuple[str, dict[str, object] | None, str | None]:
        oos_samples: list[tuple[float, float, int, float]] = []
        try:
            model = create_model(model_id).fit(records)
            raw_points = [point.__dict__ for point in model.to_points(model.predict(horizon))]
            # 直接复用回测折的样本外残差做保形校准，省去 4 折完全重复的模型拟合（提速 ~40% 且残差样本更充分）
            metrics = fast_holdout_backtest(
                records, type(model), holdout=horizon, residual_sink=oos_samples
            )
        except Exception as exc:
            return model_id, None, str(exc)

        shrink = _skill_shrink(metrics)
        auto_calibrated = False
        if model_id in opt_shrink_map:
            learned_shrink = float(opt_shrink_map[model_id])
            if learned_shrink > shrink:
                shrink = learned_shrink
                auto_calibrated = True
        try:
            if oos_samples:
                k_emp, k_conf, _ = calibrate_and_conformal_k_from_samples(oos_samples)
            else:
                k_emp, k_conf, _ = calibrate_and_conformal_k(
                    records, type(model), horizon=horizon, folds=4
                )
            k_value = max(k_emp, k_conf)
            interval_method = "conformal+empirical"
        except Exception:
            k_value = 2.2
            interval_method = "prior_fallback"
        if model_id in opt_k_map:
            learned_k = float(opt_k_map[model_id])
            k_value = max(k_value, 0.5 * k_value + 0.5 * learned_k)
            interval_method = "closed_loop+conformal"
            auto_calibrated = True
        k_low_val: float | None = None
        k_high_val: float | None = None
        if oos_samples:
            signed_norm = [
                log(actual / pred) / (sig * sqrt(max(step, 1)))
                for pred, actual, step, sig in oos_samples
                if pred > 0 and actual > 0 and sig > 1e-9
            ]
            if len(signed_norm) >= 12:
                kl_emp, kh_emp = estimate_asymmetric_k(signed_norm, alpha_low=0.05, alpha_high=0.05)
                # 轻度向保形基准 k 收缩，既保留真实左偏厚尾特征又避免小样本下界过窄
                k_low_val = round(0.65 * kl_emp + 0.35 * k_value, 4)
                k_high_val = round(0.65 * kh_emp + 0.35 * k_value, 4)
                interval_method = f"{interval_method}+asym"
        model_sigma = model.recent_volatility() if hasattr(model, "recent_volatility") else volatility
        points = _stabilize_points(
            records,
            raw_points,
            anchor_price=last_price,
            shrink=shrink,
            sigma=model_sigma,
            k=k_value,
            k_low=k_low_val,
            k_high=k_high_val,
        )
        target_price = float(points[-1]["price"]) if points else None
        spread = (max(p["price"] for p in points) - min(p["price"] for p in points)) / max(
            last_price, 0.01
        )
        confidence = _confidence(metrics, spread, quality.score)
        layout = analyze_main_force_layout(
            records,
            snapshot,
            expected_return=(target_price - last_price) / last_price
            if target_price is not None and last_price
            else None,
        )
        layout = learned_layout(records, phase_model, layout, data_key=data_file_name)
        return model_id, {
            "model_id": model_id,
            "name": model.info.name,
            "category": model.info.category,
            "description": model.info.description,
            "metrics": metrics,
            "valid": bool(metrics.get("valid")),
            "reliable": is_reliable(metrics),
            "shrink": shrink,
            "interval_k": round(k_value, 4),
            "interval_k_low": k_low_val if k_low_val is not None else round(k_value, 4),
            "interval_k_high": k_high_val if k_high_val is not None else round(k_value, 4),
            "interval_method": interval_method,
            "auto_calibrated": auto_calibrated,
            "_last_price": last_price,
            "_points": points,
            "_confidence": confidence,
            "layout": layout.__dict__,
            "forecast": points,
            # 未经样本外收缩的模型原始点预测（仅供多模型对比/研究展示，不用于交易决策）
            "raw_forecast": [
                {"date": str(p.get("date")), "price": round(float(p.get("price") or 0.0), 2)}
                for p in raw_points
            ],
        }, None

    outputs: list[dict[str, object]] = []
    model_errors: list[dict[str, str]] = []
    dir_workers = 0 if is_synthetic_run else 1
    max_workers = max(1, min(6, len(valid_models) + dir_workers))

    def _run_direction() -> dict[str, object]:
        if is_synthetic_run:
            return {
                "available": False,
                "direction": "ABSTAIN",
                "p_up": 0.5,
                "confidence_margin": 0.0,
                "confidence_tier": "LOW",
                "drivers": ["当前为合成样例数据；请前往「方向雷达」查看真实 SteamDT 标的信号"],
            }
        return predict_direction_signal(records, horizon=horizon)

    # 预加载科学计算库，消除多线程下 importlib._get_module_lock 竞争与卡顿
    try:
        import numpy  # noqa: F401
        import scipy.stats  # noqa: F401
        import sklearn.ensemble  # noqa: F401
        import sklearn.linear_model  # noqa: F401
        import sklearn.preprocessing  # noqa: F401
    except ImportError:
        pass

    # 并行执行各候选模型与方向概率堆叠，大幅缩短单品分析耗时（顺序严格保持 deterministic）
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="fcst") as pool:
        dir_future = pool.submit(_run_direction)
        model_futures = [pool.submit(_run_one_model, mid) for mid in valid_models]
        for fut in model_futures:
            mid, row, err = fut.result()
            if row is not None:
                outputs.append(row)
            elif err is not None:
                model_errors.append({"model_id": mid, "error": err})
        direction_signal = dir_future.result()

    if not outputs:
        detail = "; ".join(f"{row['model_id']}: {row['error']}" for row in model_errors)
        raise RuntimeError(f"All selected models failed. {detail}")

    # 多重检验校正（Benjamini-Hochberg FDR），必须在信号与交易计划决策之前执行！
    apply_fdr_adjustment(outputs)

    for row in outputs:
        metrics = row["metrics"]
        beats_flag = beats_baseline(metrics)
        points = row.pop("_points")
        confidence = row.pop("_confidence")
        lp = row.pop("_last_price")
        target_price = float(points[-1]["price"]) if points else None
        signal = _signal(
            lp,
            points,
            metrics,
            volatility,
            horizon,
            confidence,
            cost_model,
            quality.usable,
            quality.stale_days,
            beats_baseline_flag=beats_flag,
        )
        trade_plan = build_trade_plan(
            signal=signal,
            layout=row["layout"],
            metrics=metrics,
            last_price=lp,
            target_price=target_price,
            cost_model=cost_model,
            horizon=horizon,
            quality=quality.to_json(),
        )
        row["beats_baseline"] = beats_flag
        row["signal"] = signal
        row["trade_plan"] = trade_plan.to_json()

    outputs.sort(
        key=lambda row: (
            *ranking_key(row["metrics"])[:3],
            row["model_id"],
        )
    )
    best = outputs[0]
    best_reliable = bool(best["reliable"])
    best_beats_baseline = bool(best.get("beats_baseline"))

    history_rows = enrich_records(records)[-180:]
    best_forecast = best["forecast"]
    best_expected = (
        (float(best_forecast[-1]["price"]) - last_price) / last_price if best_forecast else None
    )
    main_force_layout = learned_layout(
        records,
        phase_model,
        analyze_main_force_layout(records, snapshot, best_expected),
        data_key=data_file_name,
    )

    risk_report = full_risk_report(
        item_id,
        records,
        horizon,
        cost_model,
        expected_net_return=float(best["signal"].get("net_expected_return", 0.0)),
        beats_baseline=best_beats_baseline,
    )
    is_synthetic = is_synthetic_run
    data_provenance = {
        "source": records_source,
        "data_file": Path(data_file).name,
        "is_synthetic": is_synthetic,
        "has_real_volume": any(getattr(r, "has_real_volume", True) for r in records[-30:]),
        "has_real_supply": any(getattr(r, "has_real_supply", True) for r in records[-30:]),
        "has_ohlc": any(
            getattr(r, "high", None) is not None and getattr(r, "low", None) is not None
            for r in records[-30:]
        ),
        "trade_lock_days": cost_model.trade_lock_days,
    }

    payload = {
        "item_id": item_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "as_of_price_date": records[-1].date.isoformat(),
        "data_source": data_source,
        "data_provenance": data_provenance,
        "horizon": horizon,
        "last_price": round(last_price, 2),
        "history": history_rows,
        "models": outputs,
        "model_errors": model_errors,
        "best_model_id": best["model_id"],
        "best_model_reliable": best_reliable,
        "best_model_beats_baseline": best_beats_baseline,
        "trade_plan": best["trade_plan"],
        "risk_report": risk_report,
        "direction_signal": direction_signal,
        "main_force_layout": main_force_layout.__dict__,
        "steamdt_snapshot": snapshot_to_json(snapshot) if snapshot else None,
        "data_quality": quality.to_json(),
        "cost_model": cost_model.to_json(),
        "annualized_volatility": round(volatility * (365**0.5), 4),
        "optimization_version": opt_version,
        "elapsed_ms": round((perf_counter() - t_start) * 1000, 1),
        "cache_hit": False,
        "warnings": _collect_warnings(
            quality.to_json(), best_reliable, best_beats_baseline, outputs, is_synthetic=is_synthetic
        ),
        "vnpy": {
            "gateway_name": "CS_SKIN",
            "exchange": "LOCAL",
            "vt_symbol": f"{item_id}.LOCAL",
            "event_types": ["eSkinContract", "eSkinBar", "eSkinTick", "eSkinForecast", "eSkinPlan"],
        },
    }
    if record_ledger:
        try:
            payload["ledger_written"] = record_forecast_run(payload)
        except Exception:
            payload["ledger_written"] = 0
    with _CACHE_LOCK:
        if len(_FORECAST_CACHE) >= _FORECAST_CACHE_MAX_ITEMS:
            oldest_key = min(_FORECAST_CACHE.items(), key=lambda kv: kv[1][0])[0]
            _FORECAST_CACHE.pop(oldest_key, None)
        _FORECAST_CACHE[cache_key] = (monotonic(), payload)
    return payload


def _collect_warnings(
    quality: dict[str, object],
    best_reliable: bool,
    best_beats_baseline: bool,
    outputs: list[dict[str, object]],
    *,
    is_synthetic: bool = False,
) -> list[str]:
    warnings = list(quality.get("warnings") or [])
    if is_synthetic:
        warnings.append(
            "当前使用的是合成样例数据（sample_prices.csv），其回测结论不可直接用于实盘资金决策。"
        )
    if not best_reliable:
        warnings.append("所有候选模型样本外样本都不足或回测失败，结论仅供观察。")
    elif not best_beats_baseline:
        warnings.append(
            "最佳模型在样本外未能显著跑赢随机漫步，方向性结论不具备统计依据，"
            "系统已自动屏蔽买卖信号。"
        )
    unreliable = [row["model_id"] for row in outputs if not row["reliable"]]
    if unreliable:
        warnings.append("以下模型因样本不足或回测失败被降权：" + "、".join(unreliable[:6]))
    weak = [
        row["model_id"]
        for row in outputs
        if row["reliable"] and not row.get("beats_baseline")
    ]
    if weak and len(weak) < len(outputs):
        warnings.append("以下模型跑不赢随机漫步，仅供参考：" + "、".join(weak[:6]))
    signals = {row["signal"]["action"] for row in outputs if row["reliable"]}
    if len(signals) > 1:
        warnings.append("可靠模型之间方向不一致，说明当前信号处于噪声区。")
    return warnings
