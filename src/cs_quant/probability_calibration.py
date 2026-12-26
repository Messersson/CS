"""方向概率校准：Platt scaling / Isotonic regression + Brier / ECE 检验。

审计发现方向模型全部使用 ``class_weight="balanced"`` 且直接输出原始
``predict_proba``，这会把先验 50% 附近的胜率人为推到 70%+，导致前端展示的
``P(UP)`` 不是真实概率、置信阈值形同虚设。

本模块只做一件事：把「模型打分」映射成「校准后的命中频率」。
  - Platt scaling：在 logit 上拟合 a·logit(p) + b，单调、平滑、样本少时稳；
  - Isotonic regression：分段单调映射，样本多时更灵活；
  - 用时间切分的 holdout 比较两者与原始概率的 Brier / ECE，只有确实改善才启用；
  - 状态分层（v1.23.0）：CS2 饰品高度同涨同跌，7 日上涨的基础概率随市场状态
    （bull / side / bear）显著变化；单一全局校准在状态切换时会把方向校准反。
    因此额外提供「按市场状态分层 Platt + 时间衰减加权」，在 holdout 上择优，
    某个状态样本不足时回退到全局（带衰减）校准器；
  - 校验集不足或改善不足时返回 ``method="none"``（恒等映射），绝不为了用而用。
"""

from __future__ import annotations

from datetime import date, timedelta
from math import exp, log
from typing import Any, Mapping, Sequence

_EPS = 1e-4

#: 市场状态判定的默认阈值（20 日等权市场累计对数收益）。
REGIME_LOOKBACK_DAYS = 20
REGIME_BULL_THRESHOLD = 0.03
REGIME_BEAR_THRESHOLD = -0.03
REGIME_STATES = ("bull", "side", "bear", "unknown")

#: 市场广度（近 N 个交易日上涨标的占比）参数（v1.24.0）：实测比单纯趋势状态更能解释基准率。
BREADTH_LOOKBACK_DAYS = 5
BREADTH_WEAK_BELOW = 0.45
BREADTH_STRONG_ABOVE = 0.55
BREADTH_STATES = ("weak", "mid", "strong", "unknown")


def _clip(prob: float, lo: float = 0.01, hi: float = 0.99) -> float:
    return float(max(lo, min(hi, prob)))


def _logit(prob: float) -> float:
    p = max(_EPS, min(1.0 - _EPS, float(prob)))
    return log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = exp(-x)
        return 1.0 / (1.0 + z)
    z = exp(x)
    return z / (1.0 + z)


def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    """平均 Brier 分数（越低越好）。"""
    pairs = [(float(p), 1.0 if float(y) >= 0.5 else 0.0) for p, y in zip(probs, labels)]
    if not pairs:
        return 0.0
    return sum((p - y) ** 2 for p, y in pairs) / len(pairs)


def expected_calibration_error(
    probs: Sequence[float],
    labels: Sequence[int],
    *,
    n_bins: int = 10,
) -> float:
    """等宽分箱的 ECE：Σ (n_b / N) · |mean(p_b) − mean(y_b)|。"""
    pairs = [(max(0.0, min(1.0, float(p))), 1.0 if float(y) >= 0.5 else 0.0) for p, y in zip(probs, labels)]
    if not pairs:
        return 0.0
    bins: list[list[tuple[float, float]]] = [[] for _ in range(max(1, int(n_bins)))]
    width = 1.0 / max(1, int(n_bins))
    for p, y in pairs:
        idx = min(len(bins) - 1, int(p / width))
        bins[idx].append((p, y))
    total = len(pairs)
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        mp = sum(p for p, _ in bucket) / len(bucket)
        my = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(mp - my)
    return ece


def identity_calibration(reason: str = "insufficient_samples") -> dict[str, Any]:
    return {"method": "none", "reason": reason, "n": 0}


def fit_platt(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    sample_weight: Sequence[float] | None = None,
    min_slope: float = 0.05,
) -> dict[str, Any]:
    """在 logit(p) 上拟合 Platt scaling（L2 极弱，避免小样本发散）。

    ``min_slope``：校准映射必须保持单调（不得把模型排序反过来）。若某状态内
    拟合出负斜率（通常是该状态下样本少 + 状态内关系反转），则把斜率夹到
    ``min_slope`` 并按该状态实际基准率重算截距，保证「概率可以收缩/平移，
    但不会把高分排到低分后面」。
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    x = np.asarray([_logit(p) for p in scores], dtype=float).reshape(-1, 1)
    y = np.asarray([1 if float(v) >= 0.5 else 0 for v in labels], dtype=int)
    lr = LogisticRegression(C=1e4, solver="lbfgs", max_iter=500)
    if sample_weight is not None and len(sample_weight) == len(scores):
        w = np.asarray([max(1e-6, float(v)) for v in sample_weight], dtype=float)
        lr.fit(x, y, sample_weight=w)
    else:
        w = None
        lr.fit(x, y)
    a = float(lr.coef_[0][0])
    b = float(lr.intercept_[0])
    clamped = False
    if min_slope is not None and a < float(min_slope):
        clamped = True
        if w is not None:
            mean_y = float(np.average(y, weights=w))
            mean_logit = float(np.average(x[:, 0], weights=w))
        else:
            mean_y = float(np.mean(y))
            mean_logit = float(np.mean(x[:, 0]))
        a = float(min_slope)
        b = _logit(max(0.01, min(0.99, mean_y))) - a * mean_logit
    out: dict[str, Any] = {
        "method": "platt",
        "a": round(a, 6),
        "b": round(b, 6),
    }
    if clamped:
        out["clamped"] = True
    return out


def fit_isotonic(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    sample_weight: Sequence[float] | None = None,
) -> dict[str, Any]:
    """拟合保序回归，保存断点以便无 pickle 序列化。"""
    import numpy as np
    from sklearn.isotonic import IsotonicRegression

    x = np.asarray([float(p) for p in scores], dtype=float)
    y = np.asarray([1 if float(v) >= 0.5 else 0 for v in labels], dtype=float)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    if sample_weight is not None and len(sample_weight) == len(scores):
        w = np.asarray([max(1e-6, float(v)) for v in sample_weight], dtype=float)
        iso.fit(x, y, sample_weight=w)
    else:
        iso.fit(x, y)
    xs = [float(v) for v in np.asarray(iso.X_thresholds_, dtype=float).tolist()]
    ys = [float(v) for v in np.asarray(iso.y_thresholds_, dtype=float).tolist()]
    return {"method": "isotonic", "x": xs, "y": ys}


def apply_calibration(
    prob: float,
    calibrator: dict[str, Any] | None,
    regime: str | Mapping[str, str] | None = None,
) -> float:
    """把单个原始概率映射为校准概率；无校准器时仅做边界裁剪。

    ``calibrator`` 可以是简单的 platt / isotonic 参数，也可以是按市场状态分层的
    复合结构（``{"method": "platt", "stratified": True, "state_key": "trend|breadth",
    "regimes": {...}, "global": {...}}``）：优先使用对应状态子校准器，缺失时回退全局。

    ``regime`` 可以是字符串（单状态键，兼容旧调用）或状态字典
    ``{"trend": "bull", "breadth": "strong"}``——按校准器的 ``state_key`` 取对应状态。
    """
    p = float(prob)
    if not calibrator:
        return _clip(p)
    method = calibrator.get("method")
    if method in {"platt", "isotonic"} and (calibrator.get("regimes") or calibrator.get("global")):
        key = str(calibrator.get("state_key") or "trend")
        label: str | None = None
        if isinstance(regime, Mapping):
            raw_label = regime.get(key)
            if raw_label is None and key == "trend":
                raw_label = regime.get("regime")
            if raw_label is not None:
                label = str(raw_label)
        elif regime is not None:
            label = str(regime)
        sub = (calibrator.get("regimes") or {}).get(label) if label else None
        if not sub:
            sub = calibrator.get("global")
        if sub:
            return apply_calibration(p, sub)
    if method == "platt":
        a = float(calibrator.get("a", 1.0))
        b = float(calibrator.get("b", 0.0))
        return _clip(_sigmoid(a * _logit(p) + b))
    if method == "isotonic":
        xs = calibrator.get("x") or []
        ys = calibrator.get("y") or []
        if not xs or len(xs) != len(ys):
            return _clip(p)
        if p <= xs[0]:
            return _clip(float(ys[0]))
        if p >= xs[-1]:
            return _clip(float(ys[-1]))
        for i in range(1, len(xs)):
            if p <= xs[i]:
                x0, x1 = float(xs[i - 1]), float(xs[i])
                y0, y1 = float(ys[i - 1]), float(ys[i])
                if x1 - x0 <= 1e-12:
                    return _clip(y1)
                t = (p - x0) / (x1 - x0)
                return _clip(y0 + t * (y1 - y0))
        return _clip(float(ys[-1]))
    return _clip(p)


def apply_calibration_array(
    probs: Sequence[float],
    calibrator: dict[str, Any] | None,
    regime: str | Mapping[str, str] | None = None,
) -> list[float]:
    return [apply_calibration(p, calibrator, regime=regime) for p in probs]


def classify_regime(
    trailing_return: float | None,
    *,
    bull_threshold: float = REGIME_BULL_THRESHOLD,
    bear_threshold: float = REGIME_BEAR_THRESHOLD,
) -> str:
    """把滚动市场收益映射为 bull / side / bear（缺失返回 unknown）。"""
    if trailing_return is None:
        return "unknown"
    try:
        r = float(trailing_return)
    except (TypeError, ValueError):
        return "unknown"
    if r > float(bull_threshold):
        return "bull"
    if r < float(bear_threshold):
        return "bear"
    return "side"


def compute_market_regimes(
    mkt_daily: Mapping[Any, float] | None,
    *,
    lookback: int = REGIME_LOOKBACK_DAYS,
    bull_threshold: float = REGIME_BULL_THRESHOLD,
    bear_threshold: float = REGIME_BEAR_THRESHOLD,
) -> dict[Any, str]:
    """用每日等权市场对数收益生成逐日市场状态（严格只用截至当日的收益）。

    ``mkt_daily`` 的键为 ``date``（或可排序的 ISO 日期字符串），返回同键的
    ``{日期: 状态}``；历史不足 ``lookback`` 天的日期不输出（视为 unknown）。
    """
    if not mkt_daily:
        return {}
    try:
        keys = sorted(mkt_daily)
    except TypeError:
        return {}
    lb = max(2, int(lookback))
    out: dict[Any, str] = {}
    for i, d in enumerate(keys):
        if i + 1 < lb:
            continue
        try:
            trailing = sum(float(mkt_daily[keys[j]] or 0.0) for j in range(i - lb + 1, i + 1))
        except (TypeError, ValueError):
            continue
        out[d] = classify_regime(
            trailing, bull_threshold=bull_threshold, bear_threshold=bear_threshold
        )
    return out


def market_regime_at(
    mkt_daily: Mapping[Any, float] | None,
    as_of: Any,
    *,
    lookback: int = REGIME_LOOKBACK_DAYS,
    bull_threshold: float = REGIME_BULL_THRESHOLD,
    bear_threshold: float = REGIME_BEAR_THRESHOLD,
) -> dict[str, Any]:
    """返回 ``as_of`` 当日（含）的市场状态、滚动收益与窗口天数（无前视）。"""
    if not mkt_daily:
        return {"regime": "unknown", "trailing_return": None, "window": 0}
    try:
        keys = [d for d in sorted(mkt_daily) if d <= as_of]
    except TypeError:
        return {"regime": "unknown", "trailing_return": None, "window": 0}
    lb = max(2, int(lookback))
    window = keys[-lb:]
    if len(window) < lb:
        return {"regime": "unknown", "trailing_return": None, "window": len(window)}
    try:
        trailing = sum(float(mkt_daily[k] or 0.0) for k in window)
    except (TypeError, ValueError):
        return {"regime": "unknown", "trailing_return": None, "window": len(window)}
    return {
        "regime": classify_regime(
            trailing, bull_threshold=bull_threshold, bear_threshold=bear_threshold
        ),
        "trailing_return": round(trailing, 5),
        "window": len(window),
    }


def compute_market_breadth(
    close_by_date: Mapping[Any, Mapping[str, float]] | None,
    dates: Sequence[Any] | None = None,
    *,
    lookback: int = BREADTH_LOOKBACK_DAYS,
    min_items: int = 5,
) -> dict[Any, float]:
    """市场广度：每个交易日「近 ``lookback`` 个交易日上涨标的占比」（0~1）。

    ``close_by_date`` 形如 ``{日期: {item_id: 收盘价}}``，只用截至当日及更早的收盘价，
    无前视。近 5 日上涨家数占比衡量的是横截面参与度：实测在真实 CS2 面板上，
    广度强（>55%）时未来 7 日上涨占比约 58%，广度弱（<45%）时仅约 28%，
    而原始方向分在两种状态下几乎相同（≈0.51），因此广度状态比趋势状态更适合做校准分层。
    """
    if not close_by_date:
        return {}
    try:
        keys = (
            [d for d in sorted(set(dates)) if d in close_by_date]
            if dates is not None
            else sorted(close_by_date)
        )
    except TypeError:
        return {}
    lb = max(1, int(lookback))
    out: dict[Any, float] = {}
    for i, d in enumerate(keys):
        if i - lb < 0:
            continue
        base = close_by_date.get(keys[i - lb]) or {}
        cur = close_by_date.get(d) or {}
        up = 0
        total = 0
        for iid, p1 in cur.items():
            p0 = base.get(iid)
            try:
                v0 = float(p0) if p0 is not None else 0.0
                v1 = float(p1) if p1 is not None else 0.0
            except (TypeError, ValueError):
                continue
            if v0 <= 0 or v1 <= 0:
                continue
            total += 1
            if v1 > v0:
                up += 1
        if total >= int(min_items):
            out[d] = round(up / total, 4)
    return out


def classify_breadth(
    breadth: float | None,
    *,
    weak_below: float = BREADTH_WEAK_BELOW,
    strong_above: float = BREADTH_STRONG_ABOVE,
) -> str:
    """把广度占比映射为 weak / mid / strong（缺失返回 unknown）。"""
    if breadth is None:
        return "unknown"
    try:
        b = float(breadth)
    except (TypeError, ValueError):
        return "unknown"
    if b < float(weak_below):
        return "weak"
    if b > float(strong_above):
        return "strong"
    return "mid"


def recency_weights(
    dates: Sequence[Any] | None,
    *,
    half_life_days: float = 45.0,
) -> list[float]:
    """按时间衰减生成样本权重：越接近最新样本权重越高（半衰期 ``half_life_days``）。"""
    if not dates or len(dates) == 0:
        return []
    parsed: list[date] = []
    for d in dates:
        if isinstance(d, date):
            parsed.append(d)
        else:
            try:
                parsed.append(date.fromisoformat(str(d)[:10]))
            except ValueError:
                parsed.append(date.today())
    latest = max(parsed)
    hl = float(half_life_days)
    if hl <= 0:
        return [1.0] * len(parsed)
    out: list[float] = []
    for d in parsed:
        age = max(0, (latest - d).days)
        out.append(0.5 ** (age / hl))
    return out


def _fit_regime_platt(
    scores: Sequence[float],
    labels: Sequence[int],
    regimes: Sequence[str],
    *,
    weights: Sequence[float] | None = None,
    min_fit: int = 40,
    half_life_days: float | None = None,
    state_key: str = "trend",
) -> dict[str, Any]:
    """按状态分组拟合 Platt，样本不足的状态回退到全局（衰减）Platt。

    ``state_key`` 标记该分层所依据的市场状态维度（``trend`` / ``breadth`` 等），
    应用时 :func:`apply_calibration` 会按同一键从状态字典中取标签。
    """
    global_art = fit_platt(scores, labels, sample_weight=weights)
    grouped: dict[str, list[int]] = {}
    for idx, reg in enumerate(regimes):
        grouped.setdefault(str(reg or "unknown"), []).append(idx)
    arts: dict[str, dict[str, Any]] = {}
    skipped: dict[str, int] = {}
    for reg, idxs in grouped.items():
        if reg == "unknown" or len(idxs) < int(min_fit):
            skipped[reg] = len(idxs)
            continue
        ys = [1 if float(labels[i]) >= 0.5 else 0 for i in idxs]
        if len(set(ys)) < 2:
            skipped[reg] = len(idxs)
            continue
        try:
            arts[reg] = fit_platt(
                [float(scores[i]) for i in idxs],
                ys,
                sample_weight=([weights[i] for i in idxs] if weights is not None else None),
            )
        except Exception:
            skipped[reg] = len(idxs)
    out: dict[str, Any] = {
        "method": "platt",
        "stratified": True,
        "state_key": str(state_key),
        "regimes": arts,
        "global": global_art,
        "min_regime_fit": int(min_fit),
        "regime_counts": {k: len(v) for k, v in grouped.items()},
        "skipped_regimes": skipped,
    }
    if half_life_days is not None:
        out["decay_half_life_days"] = round(float(half_life_days), 2)
    return out


def date_purged_split(
    n: int,
    dates: Sequence[Any] | None,
    label_end_dates: Sequence[Any] | None = None,
    *,
    fit_fraction: float = 0.6,
    min_fit_samples: int = 30,
    min_eval_samples: int = 24,
) -> tuple[list[int], list[int], str, int]:
    """按时间做「日期分组 + purge」的拟合/验证切分，供校准选择与校准器版本对比复用。

    返回 ``(fit_idx, eval_idx, split_method, purged_eval_rows)``：
      - 日期分组：同一交易日横截面的样本不会被拆到拟合/验证两侧；
      - purge：若给出 ``label_end_dates``，验证集样本起始日必须 >= 拟合集最大标签结束日；
      - 无法日期分组（或切完样本不足）时退回按行 60/40（``split_method="index"``）；
        仍不足则返回 ``split_method="insufficient"`` 与空索引。
    """
    if n <= 0:
        return [], [], "insufficient", 0
    keys: list[date] | None = None
    if dates is not None and len(dates) == n:
        parsed: list[date] = []
        ok = True
        for d in dates:
            try:
                if isinstance(d, date):
                    parsed.append(d)
                else:
                    parsed.append(date.fromisoformat(str(d)[:10]))
            except (ValueError, TypeError):
                ok = False
                break
        if ok and parsed:
            keys = parsed
    if keys is not None:
        uniq = sorted(set(keys))
        cut_pos: int | None = None
        acc = 0
        for i, day in enumerate(uniq):
            acc += sum(1 for k in keys if k == day)
            if acc >= n * float(fit_fraction) and i + 1 < len(uniq):
                cut_pos = i + 1
                break
        if cut_pos is not None and cut_pos < len(uniq):
            cut_date = uniq[cut_pos]
            fit_idx = [i for i, k in enumerate(keys) if k < cut_date]
            eval_idx = [i for i, k in enumerate(keys) if k >= cut_date]
            purged = 0
            method = "date_grouped"
            if label_end_dates is not None and len(label_end_dates) == n and fit_idx:
                ends: list[date] = []
                for i in fit_idx:
                    e = label_end_dates[i]
                    try:
                        ends.append(e if isinstance(e, date) else date.fromisoformat(str(e)[:10]))
                    except (ValueError, TypeError):
                        ends.append(keys[i])
                boundary = max(ends)
                before = len(eval_idx)
                eval_idx = [i for i in eval_idx if keys[i] >= boundary]
                purged = before - len(eval_idx)
                method = "date_purged"
            if len(fit_idx) >= int(min_fit_samples) and len(eval_idx) >= max(8, int(min_eval_samples)):
                return fit_idx, eval_idx, method, purged
    fit_n = int(n * float(fit_fraction))
    fit_idx = list(range(fit_n))
    eval_idx = list(range(fit_n, n))
    if len(fit_idx) < int(min_fit_samples) or len(eval_idx) < max(8, int(min_eval_samples)):
        return [], [], "insufficient", 0
    return fit_idx, eval_idx, "index", 0


def select_calibrator(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    dates: Sequence[Any] | None = None,
    regimes: Sequence[str] | None = None,
    state_variants: Mapping[str, Sequence[str]] | None = None,
    label_end_dates: Sequence[Any] | None = None,
    min_samples: int = 80,
    min_eval_samples: int = 24,
    min_gain: float = 1e-4,
    decay_half_life_days: float = 45.0,
    min_regime_fit: int = 40,
) -> dict[str, Any]:
    """在样本内按时间切分，只有 holdout 上 Brier 改善才采纳校准。

    返回的字典包含：``method``（platt / isotonic / none）、参数、样本量，
    以及在 holdout 上的 ``brier_raw / brier_cal / ece_raw / ece_cal``（用于展示与审计）。
    ``scores`` 必须按时间顺序传入。传入 ``dates`` 时：
      - 切分按「日期分组」而不是按行号，确保同一天横截面的样本不会被拆到两边
        （否则同一天所有标的共享同一市场结果，会产生跨切分的标签泄漏）；
      - 若同时给出 ``label_end_dates``（每个样本标签窗口的结束日），验证集样本
        起始日必须 >= 拟合集最大标签结束日（purge），避免预测窗口重叠；
      - 增加时间衰减加权 Platt 候选与按市场状态分层的 Platt 候选，在 holdout 上择优；
        各候选指标记录在 ``candidate_briers`` 供审计。
    ``regimes`` 为趋势状态（bull / side / bear）；``state_variants`` 可传入其他状态维度
    （如 ``{"breadth": ["strong", "weak", ...]}``），每个维度生成独立的 ``platt_{name}``
    分层候选，校准产物用 ``state_key`` 标记所用维度，应用时按状态字典取值。
    """
    pairs = [(float(p), 1 if float(y) >= 0.5 else 0) for p, y in zip(scores, labels)]
    if len(pairs) < max(8, int(min_samples)):
        return identity_calibration("insufficient_samples")
    ys = [y for _, y in pairs]
    if len(set(ys)) < 2:
        return identity_calibration("single_class")

    has_dates = dates is not None and len(dates) == len(pairs)
    has_regimes = regimes is not None and len(regimes) == len(pairs)
    has_label_end = label_end_dates is not None and len(label_end_dates) == len(pairs)
    date_list = list(dates) if has_dates else None
    regime_list = [str(r or "unknown") for r in regimes] if has_regimes else None
    variant_lists: dict[str, list[str]] = {}
    if state_variants:
        for vname, vlabels in state_variants.items():
            key = str(vname or "").strip()
            if not key or key in {"regime", "trend"}:
                continue  # "regime" 保留给趋势分层候选
            if vlabels is not None and len(vlabels) == len(pairs):
                variant_lists[key] = [str(x or "unknown") for x in vlabels]

    fit_idx, eval_idx, split_method, purged_count = date_purged_split(
        len(pairs),
        date_list,
        label_end_dates if has_label_end else None,
        fit_fraction=0.6,
        min_fit_samples=30,
        min_eval_samples=min_eval_samples,
    )
    if split_method == "insufficient":
        return identity_calibration("insufficient_eval_samples")

    fit_scores = [pairs[i][0] for i in fit_idx]
    fit_labels = [pairs[i][1] for i in fit_idx]
    eval_scores = [pairs[i][0] for i in eval_idx]
    eval_labels = [pairs[i][1] for i in eval_idx]
    fit_dates = [date_list[i] for i in fit_idx] if date_list else None
    fit_regimes = [regime_list[i] for i in fit_idx] if regime_list else None
    eval_regimes = [regime_list[i] for i in eval_idx] if regime_list else None
    fit_weights = recency_weights(fit_dates, half_life_days=decay_half_life_days) if fit_dates else None

    def _state_at(index: int) -> dict[str, str]:
        st: dict[str, str] = {}
        if regime_list is not None:
            st["trend"] = regime_list[index]
        for vname, vlist in variant_lists.items():
            st[vname] = vlist[index]
        return st

    eval_states = [_state_at(i) for i in eval_idx]
    eval_variant_counts = {
        vname: {
            lbl: sum(1 for i in eval_idx if vlist[i] == lbl)
            for lbl in sorted({vlist[i] for i in eval_idx})
        }
        for vname, vlist in variant_lists.items()
    }

    raw_eval_brier = brier_score(eval_scores, eval_labels)
    raw_eval_ece = expected_calibration_error(eval_scores, eval_labels)

    def _eval(art: dict[str, Any]) -> tuple[float, float]:
        preds = [apply_calibration(p, art, regime=eval_states[j]) for j, p in enumerate(eval_scores)]
        return brier_score(preds, eval_labels), expected_calibration_error(preds, eval_labels)

    candidates: dict[str, dict[str, Any]] = {}
    try:
        candidates["platt"] = fit_platt(fit_scores, fit_labels)
    except Exception:
        pass
    try:
        candidates["isotonic"] = fit_isotonic(fit_scores, fit_labels)
    except Exception:
        pass
    if fit_weights is not None:
        try:
            art = fit_platt(fit_scores, fit_labels, sample_weight=fit_weights)
            art["decay_half_life_days"] = round(float(decay_half_life_days), 2)
            candidates["platt_decay"] = art
        except Exception:
            pass
    if fit_regimes is not None and len(set(fit_regimes)) >= 2:
        try:
            art = _fit_regime_platt(
                fit_scores,
                fit_labels,
                fit_regimes,
                weights=fit_weights,
                min_fit=min_regime_fit,
                half_life_days=(decay_half_life_days if fit_weights is not None else None),
                state_key="trend",
            )
            if art.get("regimes"):
                candidates["platt_regime"] = art
        except Exception:
            pass
    for vname in variant_lists:
        v_fit_labels = [variant_lists[vname][i] for i in fit_idx]
        if len(set(v_fit_labels)) < 2:
            continue
        try:
            art = _fit_regime_platt(
                fit_scores,
                fit_labels,
                v_fit_labels,
                weights=fit_weights,
                min_fit=min_regime_fit,
                half_life_days=(decay_half_life_days if fit_weights is not None else None),
                state_key=vname,
            )
            if art.get("regimes"):
                candidates[f"platt_{vname}"] = art
        except Exception:
            pass
    if not candidates:
        return identity_calibration("fit_failed")

    scored: list[tuple[float, float, str, dict[str, Any]]] = []
    candidate_briers: dict[str, dict[str, float]] = {}
    for name, art in candidates.items():
        b, ece = _eval(art)
        scored.append((b, ece, name, art))
        candidate_briers[name] = {"brier": round(b, 6), "ece": round(ece, 6)}
    scored.sort(key=lambda row: (row[0], row[1]))
    best_brier, best_ece, best_name, best_art = scored[0]
    if best_brier >= raw_eval_brier - min_gain:
        return {
            "method": "none",
            "reason": "no_brier_gain",
            "n": len(pairs),
            "fit_n": len(fit_idx),
            "eval_n": len(eval_idx),
            "split_method": split_method,
            "purged_eval_rows": purged_count,
            "brier_raw": round(raw_eval_brier, 6),
            "brier_cal": round(best_brier, 6),
            "ece_raw": round(raw_eval_ece, 6),
            "ece_cal": round(best_ece, 6),
            "candidate_briers": candidate_briers,
            "best_candidate": best_name,
            "eval_variant_counts": eval_variant_counts,
        }

    # 用全部校准样本重拟合最终参数，holdout 指标保留在上文用于审计
    try:
        all_scores = [p for p, _ in pairs]
        all_labels = [y for _, y in pairs]
        all_dates = date_list if date_list else None
        all_regimes = regime_list if regime_list else None
        all_weights = (
            recency_weights(all_dates, half_life_days=decay_half_life_days) if all_dates else None
        )
        if best_name == "platt":
            final_art = fit_platt(all_scores, all_labels)
        elif best_name == "platt_decay":
            final_art = fit_platt(
                all_scores,
                all_labels,
                sample_weight=(
                    all_weights
                    if all_weights is not None
                    else recency_weights([date.today()] * len(all_scores), half_life_days=decay_half_life_days)
                ),
            )
            final_art["decay_half_life_days"] = round(float(decay_half_life_days), 2)
        elif best_name == "platt_regime":
            final_art = _fit_regime_platt(
                all_scores,
                all_labels,
                all_regimes or ["unknown"] * len(all_scores),
                weights=all_weights,
                min_fit=min_regime_fit,
                half_life_days=(decay_half_life_days if all_weights is not None else None),
                state_key="trend",
            )
        elif best_name.startswith("platt_") and best_name[len("platt_"):] in variant_lists:
            vname = best_name[len("platt_"):]
            final_art = _fit_regime_platt(
                all_scores,
                all_labels,
                variant_lists[vname],
                weights=all_weights,
                min_fit=min_regime_fit,
                half_life_days=(decay_half_life_days if all_weights is not None else None),
                state_key=vname,
            )
        else:
            final_art = fit_isotonic(all_scores, all_labels)
    except Exception:
        return identity_calibration("refit_failed")

    return {
        **final_art,
        # 仅在 fit 段拟合的候选（未见过 holdout 标签），供 calibration_registry 公平对比线上冠军
        "holdout_candidate": best_art,
        "n": len(pairs),
        "fit_n": len(fit_idx),
        "eval_n": len(eval_idx),
        "split_method": split_method,
        "purged_eval_rows": purged_count,
        "eval_regimes": (
            {reg: eval_regimes.count(reg) for reg in sorted(set(eval_regimes))} if eval_regimes else None
        ),
        "eval_variant_counts": eval_variant_counts,
        "selected_candidate": best_name,
        "brier_raw": round(raw_eval_brier, 6),
        "brier_cal": round(best_brier, 6),
        "ece_raw": round(raw_eval_ece, 6),
        "ece_cal": round(best_ece, 6),
        "brier_gain": round(raw_eval_brier - best_brier, 6),
        "candidate_briers": candidate_briers,
    }


def calibration_summary(calibrator: dict[str, Any] | None) -> dict[str, Any]:
    art = calibrator or {}
    return {
        "method": art.get("method", "none"),
        "stratified": bool(art.get("stratified")),
        "state_key": art.get("state_key") or ("trend" if art.get("stratified") else None),
        "regimes": sorted((art.get("regimes") or {}).keys()),
        "selected_candidate": art.get("selected_candidate"),
        "best_candidate": art.get("best_candidate"),
        "decay_half_life_days": art.get("decay_half_life_days"),
        "n": int(art.get("n", 0) or 0),
        "brier_raw": art.get("brier_raw"),
        "brier_cal": art.get("brier_cal"),
        "ece_raw": art.get("ece_raw"),
        "ece_cal": art.get("ece_cal"),
        "brier_gain": art.get("brier_gain"),
        "candidate_briers": art.get("candidate_briers"),
        "reason": art.get("reason"),
    }
