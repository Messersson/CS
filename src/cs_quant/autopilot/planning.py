"""AI 托管分散建仓规划、跨平台净值对比与成交价格辅助。"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, datetime, timezone
from typing import Any

from ..costs import CostModel, get_cost_preset
from ..data import MarketRecord
from .config import (
    AutopilotConfig,
    DEFAULT_WITHDRAW_RATES,
    PLATFORM_DISPLAY_NAMES,
    PLATFORM_NOTES,
    PRICE_TIER_LABELS,
    PRICE_TIER_ORDER,
    _price_tier_bucket,
    _resolve_cost_models,
    item_category,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_date(value: str | date | None) -> date:
    if isinstance(value, date):
        return value
    if value:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()
    return date.today()


def _held_category_values(
    lots: list[dict[str, Any]],
    close_map: dict[str, float],
    *,
    skip_lot_ids: set[str] | None = None,
) -> dict[str, float]:
    """把现有持仓按品类汇总为市值（currency），用于组合级品类集中度上限。"""
    skip = skip_lot_ids or set()
    out: dict[str, float] = {}
    for lot in lots:
        if str(lot.get("lot_id")) in skip:
            continue
        iid = str(lot.get("item_id") or "")
        px = float(close_map.get(iid, lot.get("last_price", lot.get("entry_raw_price", 0.0))) or 0.0)
        value = px * float(lot.get("qty", 0) or 0)
        cat = item_category(iid)
        out[cat] = out.get(cat, 0.0) + value
    return out


def _plan_diversified_buys(
    candidates: list[tuple[str, dict[str, Any]]],
    close_map: dict[str, float],
    held_tier_counts: dict[str, int],
    cfg: AutopilotConfig,
    cm: CostModel,
    equity: float,
    investable_cash: float,
    slots_free: int,
    stress_cm: CostModel | None = None,
    risk_scale: float = 1.0,
    held_category_values: dict[str, float] | None = None,
    corr_returns: dict[str, dict[Any, float]] | None = None,
    held_corr_items: list[str] | None = None,
    capacity_map: dict[str, dict[str, Any]] | None = None,
) -> list[tuple[str, dict[str, Any], float, str, int]]:
    """在保证扣成本后预期净收益为正的前提下，跨价格档位分散并最大化资金利用率。

    ``stress_cm`` 可选：传入保守成本模型（叠加半价差+滑点）时，候选还必须在
    该口径下净收益为正——默认 ``fee_only`` 的零滑点假设不能作为唯一依据。

    组合级风控（均向后兼容，不传即不生效）：
      - ``risk_scale``：回撤节流系数（见 ``portfolio_risk.drawdown_throttle``），
        同时缩放可投资金与单仓上限；
      - ``held_category_values``：现有持仓按品类的市值（currency），同一品类
        买入后市值不得超过 ``equity × cfg.max_category_weight``；
      - ``corr_returns`` / ``held_corr_items``：候选与现有持仓（以及本次已选
        标的）的 60 日收益相关性超过 ``cfg.max_pair_correlation`` 时拒绝。
      - ``capacity_map``：每标的挂单深度容量（见 ``capacity.capacity_from_quotes``），
        容量不足最小下单额时剔除，分配阶段将件数截断到 ``max_qty``；未出现在
        该字典中的标的视为「无深度数据」，不施加约束。

    返回列表元素为: ``(item_id, score_dict, target_budget, price_tier, planned_qty)``。
    """
    scale = max(0.0, min(1.0, float(risk_scale)))
    if scale <= 1e-9:
        return []
    if slots_free <= 0 or investable_cash < cfg.min_order_notional or not candidates:
        return []

    from ..portfolio_risk import correlation_from_dated

    investable_cash = investable_cash * scale
    if investable_cash < cfg.min_order_notional:
        return []
    cap_amt = max(cfg.min_order_notional, equity * cfg.max_single_weight * scale)
    max_cat_amt = max(cfg.min_order_notional, equity * float(cfg.max_category_weight))
    cat_spent: dict[str, float] = {str(k): float(v) for k, v in (held_category_values or {}).items()}
    corr_map = corr_returns or {}
    held_corr_ids = [str(x) for x in (held_corr_items or [])]
    max_corr = float(cfg.max_pair_correlation)
    cap_lookup = capacity_map or {}

    scored: list[dict[str, Any]] = []
    for iid, sc in candidates:
        raw_px = float(close_map.get(iid, 0.0))
        if raw_px <= 0:
            continue
        exec_px = raw_px * cm.buy_cost_multiplier
        if exec_px > min(cap_amt, investable_cash) + 1e-9:
            continue
        net_ret = cm.net_return(float(sc["exp_ret"]), cfg.horizon)
        if net_ret <= 0:
            # 硬门槛：任何仓位模式下，扣当前成本后预期为负的标的一律不买
            continue
        net_ret_stress = (stress_cm or cm).net_return(float(sc["exp_ret"]), cfg.horizon)
        if stress_cm is not None and net_ret_stress <= 0:
            # 成本压力测试：按「半价差+滑点」保守口径仍须为正
            continue
        # 容量约束：挂单深度不足时剔除，避免「买得进、T+7 卖不掉」
        max_qty: int | None = None
        cap = cap_lookup.get(iid)
        if cap is not None and cap.get("checked", True):
            if not cap.get("available", False):
                continue
            max_qty = int(cap.get("max_qty") or 0)
            if max_qty < 1:
                continue
            min_lots = max(1, math.ceil(cfg.min_order_notional / exec_px))
            if min_lots > max_qty:
                continue
        edge = float(sc["edge"])
        vol = max(float(sc["vol"]), 0.01)
        if cfg.sizing_mode == "max_return":
            rank_score = max(0.0, net_ret) * max(0.05, edge)
        else:
            rank_score = max(0.01, edge) / vol
        cat = item_category(iid)
        if cat_spent.get(cat, 0.0) >= max_cat_amt - 1e-9:
            continue
        cand_rets = corr_map.get(iid)
        if cand_rets and held_corr_ids:
            blocked = False
            for hid in held_corr_ids:
                other = corr_map.get(hid)
                if other and correlation_from_dated(cand_rets, other) > max_corr:
                    blocked = True
                    break
            if blocked:
                continue
        scored.append(
            {
                "iid": iid,
                "sc": sc,
                "raw_px": raw_px,
                "exec_px": exec_px,
                "net_ret": net_ret,
                "net_ret_stress": net_ret_stress,
                "edge": edge,
                "vol": vol,
                "rank_score": rank_score,
                "tier": _price_tier_bucket(raw_px),
                "cat": cat,
                "max_qty": max_qty,
            }
        )

    if not scored:
        return []

    # max_return 优先只挑扣费预期净收益为正的标的（不为了凑档位而买负期望标的）
    if cfg.sizing_mode == "max_return":
        pos_scored = [x for x in scored if x["net_ret"] > 0]
        if pos_scored:
            scored = pos_scored

    scored.sort(key=lambda x: (x["rank_score"], x["edge"]), reverse=True)

    def _corr_conflict(x: dict[str, Any], others: list[dict[str, Any]]) -> bool:
        if not corr_map:
            return False
        xr = corr_map.get(x["iid"])
        if not xr:
            return False
        for other in others:
            orr = corr_map.get(other["iid"])
            if orr and correlation_from_dated(xr, orr) > max_corr:
                return True
        return False

    def _cap_qty(x: dict[str, Any], qty: int) -> int:
        """按挂单深度容量截断件数；无容量数据时不限制。"""
        mq = x.get("max_qty")
        q = int(qty)
        if mq is None:
            return q
        return max(0, min(q, int(mq)))

    def _cat_room(x: dict[str, Any]) -> float:
        cat = str(x.get("cat") or item_category(x["iid"]))
        return max(0.0, max_cat_amt - cat_spent.get(cat, 0.0))

    if not cfg.diversify_tiers:
        chosen: list[dict[str, Any]] = []
        for x in scored:
            if len(chosen) >= slots_free:
                break
            if _corr_conflict(x, chosen):
                continue
            chosen.append(x)
        if cfg.sizing_mode == "max_return":
            out_legacy: list[tuple[str, dict[str, Any], float, str, int]] = []
            rem = investable_cash
            for x in chosen:
                if rem < cfg.min_order_notional:
                    break
                t_amt = min(cap_amt, rem, _cat_room(x))
                qty = _cap_qty(x, math.floor(t_amt / x["exec_px"]))
                if qty < 1 or qty * x["exec_px"] < cfg.min_order_notional:
                    continue
                cost = qty * x["exec_px"]
                out_legacy.append((x["iid"], x["sc"], round(cost, 2), x["tier"], qty))
                rem -= cost
                cat = str(x["cat"])
                cat_spent[cat] = cat_spent.get(cat, 0.0) + cost
            return out_legacy
        rws = [1.0 if cfg.sizing_mode == "equal" else max(0.01, x["edge"]) / x["vol"] for x in chosen]
        w_sum = sum(rws) or 1.0
        out_leg2: list[tuple[str, dict[str, Any], float, str, int]] = []
        rem = investable_cash
        for x, rw in zip(chosen, rws):
            t_amt = min(cap_amt, investable_cash * (rw / w_sum), rem, _cat_room(x))
            qty = _cap_qty(x, math.floor(t_amt / x["exec_px"]))
            if qty < 1 or qty * x["exec_px"] < cfg.min_order_notional:
                continue
            cost = qty * x["exec_px"]
            out_leg2.append((x["iid"], x["sc"], round(cost, 2), x["tier"], qty))
            rem -= cost
            cat = str(x["cat"])
            cat_spent[cat] = cat_spent.get(cat, 0.0) + cost
        return out_leg2

    # ---- 分层择优 + 零头资金回收（保证收益同时多档位分散、尽可能多购入） ----
    tier_counts: dict[str, int] = dict(held_tier_counts)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    # Pass 1: 优先覆盖当前尚未持有的价格档位，每档取预期收益最高且买得起的一只
    by_tier: dict[str, list[dict[str, Any]]] = {}
    for x in scored:
        by_tier.setdefault(x["tier"], []).append(x)

    uncovered_tiers = [t for t in PRICE_TIER_ORDER if t in by_tier and tier_counts.get(t, 0) == 0]
    uncovered_tiers.sort(key=lambda t: (by_tier[t][0]["rank_score"], by_tier[t][0]["edge"]), reverse=True)
    for t in uncovered_tiers:
        if len(selected) >= slots_free:
            break
        pick = None
        for x in by_tier[t]:
            if _corr_conflict(x, selected):
                continue
            pick = x
            break
        if pick is None:
            continue
        selected.append(pick)
        selected_ids.add(pick["iid"])
        tier_counts[t] = tier_counts.get(t, 0) + 1

    # Pass 2: 剩余槽位继续选高收益标的，对已占用档位施加柔和惩罚以促进跨档分散
    while len(selected) < slots_free:
        best_x = None
        best_adj = -1.0
        for x in scored:
            if x["iid"] in selected_ids:
                continue
            if _corr_conflict(x, selected):
                continue
            adj = x["rank_score"] * (0.85 ** tier_counts.get(x["tier"], 0))
            if adj > best_adj:
                best_adj = adj
                best_x = x
        if best_x is None:
            break
        selected.append(best_x)
        selected_ids.add(best_x["iid"])
        tier_counts[best_x["tier"]] = tier_counts.get(best_x["tier"], 0) + 1

    # 分配阶段 A：先保证每个入选标的至少拿到满足最小下单额的起步份数（避免低价档被权重抹掉）
    qty_map: dict[str, int] = {x["iid"]: 0 for x in selected}
    rem_cash = investable_cash
    by_id: dict[str, dict[str, Any]] = {x["iid"]: x for x in selected}
    tier_spent: dict[str, float] = {}

    for x in selected:
        min_qty = max(1, math.ceil(cfg.min_order_notional / x["exec_px"]))
        init_cost = min_qty * x["exec_px"]
        if init_cost <= min(cap_amt, rem_cash, _cat_room(x)) + 1e-9:
            qty_map[x["iid"]] = min_qty
            rem_cash -= init_cost
            tier_spent[x["tier"]] = tier_spent.get(x["tier"], 0.0) + init_cost
            cat = str(x["cat"])
            cat_spent[cat] = cat_spent.get(cat, 0.0) + init_cost

    # 分配阶段 B：结合 HRP 层次风险平价（有收益历史时）逐件加仓，兼顾收益、低相关分散与高资金利用率
    hrp_target_w: dict[str, float] = {}
    if corr_map and len(selected) >= 2 and cfg.sizing_mode != "equal":
        try:
            from ..portfolio_hrp import _align_return_matrix, hrp_weights

            sel_ids = [x["iid"] for x in selected]
            kept_ids, ret_mat = _align_return_matrix(corr_map, sel_ids, min_obs=12)
            if ret_mat.shape[0] >= 12 and len(kept_ids) >= 2:
                hrp_target_w = hrp_weights(ret_mat, kept_ids, shrink=0.20, max_weight=max(0.25, float(cfg.max_single_weight)))
        except Exception:
            hrp_target_w = {}

    total_init_spent = max(investable_cash, 1.0)
    while rem_cash > 1e-6:
        best_add = None
        best_val = -1.0
        for x in selected:
            iid = x["iid"]
            next_qty = qty_map[iid] + 1
            if x.get("max_qty") is not None and next_qty > int(x["max_qty"]):
                continue  # 已达挂单深度容量上限
            if x["exec_px"] > rem_cash + 1e-9:
                continue
            if next_qty * x["exec_px"] > cap_amt + 1e-9:
                continue
            if x["exec_px"] > _cat_room(x) + 1e-9:
                continue  # 品类集中度已到上限
            hrp_boost = 1.0
            if hrp_target_w:
                cur_share = (qty_map[iid] * x["exec_px"]) / total_init_spent
                tw = float(hrp_target_w.get(iid, 1.0 / max(len(selected), 1)))
                # 低于 HRP 目标权重的低相关标的获适度优先权，防扎堆高相关品种
                hrp_boost = max(0.55, min(1.65, 1.0 + (tw - cur_share) * 2.5))
            if cfg.sizing_mode == "equal":
                val = 1.0 / (qty_map[iid] + 1.0)
            elif cfg.sizing_mode == "max_return":
                # 收益最大化同时兼顾分散：略微抑制单一已重仓档位，并叠加 HRP 风险平价系数
                t_share = tier_spent.get(x["tier"], 0.0) / total_init_spent
                val = max(x["rank_score"], 1e-6) * hrp_boost * (0.65 + 0.35 * max(0.0, 1.0 - t_share * 2.0)) / ((qty_map[iid] + 1.0) ** 0.35)
            else:
                val = max(x["rank_score"], 1e-6) * hrp_boost / ((qty_map[iid] + 1.0) ** 0.65)
            if val > best_val:
                best_val = val
                best_add = x
        if best_add is None:
            break
        iid = best_add["iid"]
        qty_map[iid] += 1
        rem_cash -= best_add["exec_px"]
        tier_spent[best_add["tier"]] = tier_spent.get(best_add["tier"], 0.0) + best_add["exec_px"]
        cat = str(best_add["cat"])
        cat_spent[cat] = cat_spent.get(cat, 0.0) + best_add["exec_px"]

    # 分配阶段 C：若仍有未使用的槽位与零头现金，回收资金再挑买得起的次优高分低价标的
    active_count = sum(1 for q in qty_map.values() if q > 0)
    if rem_cash >= cfg.min_order_notional and active_count < slots_free:
        for x in scored:
            if active_count >= slots_free or rem_cash < cfg.min_order_notional:
                break
            iid = x["iid"]
            if qty_map.get(iid, 0) > 0:
                continue
            if _corr_conflict(x, selected):
                continue
            min_qty = max(1, math.ceil(cfg.min_order_notional / x["exec_px"]))
            if x.get("max_qty") is not None and min_qty > int(x["max_qty"]):
                continue  # 容量不足以满足最小下单额
            cost = min_qty * x["exec_px"]
            if cost <= min(cap_amt, rem_cash, _cat_room(x)) + 1e-9:
                selected.append(x)
                by_id[iid] = x
                qty_map[iid] = min_qty
                rem_cash -= cost
                active_count += 1
                cat = str(x["cat"])
                cat_spent[cat] = cat_spent.get(cat, 0.0) + cost

    # 清理未达最小下单额或数量为 0 的条目
    out: list[tuple[str, dict[str, Any], float, str, int]] = []
    seen_out: set[str] = set()
    for x in selected:
        iid = x["iid"]
        if iid in seen_out:
            continue
        q = qty_map.get(iid, 0)
        if q < 1:
            continue
        cost = round(q * x["exec_px"], 2)
        if cost < cfg.min_order_notional:
            continue
        seen_out.add(iid)
        out.append((iid, x["sc"], cost, x["tier"], q))
    return out


def _cash_out_value(cash: float, market_value: float, trading_cm: CostModel, withdraw_rate: float) -> tuple[float, float, float, float]:
    """计算若当日全部平仓并提现到账的：(到手净值, 预计卖出滑点, 预计卖出交易费, 提现手续费)。"""
    liq_slip = market_value * trading_cm.side_slippage
    after_slip = market_value - liq_slip
    liq_trade_fee = after_slip * trading_cm.fee_rate
    in_platform_liq = cash + after_slip - liq_trade_fee
    withdraw_fee = max(0.0, in_platform_liq * withdraw_rate)
    cash_out_eq = in_platform_liq - withdraw_fee
    return cash_out_eq, liq_slip, liq_trade_fee, withdraw_fee


def _compute_platform_comparison(
    initial_capital: float,
    cash_in_platform: float,
    closed_trades: list[dict[str, Any]],
    open_positions: list[dict[str, Any]],
    source_cm: CostModel,
) -> list[dict[str, Any]]:
    """以同一套 AI 成交记录，横向对比各平台交易费+滑点+提现费后的真实到手盈亏。"""
    # 反推出若无平台费与滑点的原始现金变动，再用各平台精确费率重新核算
    rows: list[dict[str, Any]] = []
    # 使用原始成交金额精确重放
    base_platforms = ("buff", "youpin", "csfloat", "c5", "steam", "otc_low")
    use_slip = source_cm.side_slippage > 0
    for pkey in base_platforms:
        pcm = get_cost_preset(pkey)
        if not use_slip:
            pcm = CostModel(
                platform=pcm.platform,
                fee_rate=pcm.fee_rate,
                withdraw_fee_rate=pcm.withdraw_fee_rate,
                half_spread=0.0,
                slippage=0.0,
                capital_rate_annual=pcm.capital_rate_annual,
                trade_lock_days=pcm.trade_lock_days,
            )
        pw = DEFAULT_WITHDRAW_RATES.get(pkey, pcm.withdraw_fee_rate)
        sim_cash = initial_capital
        trade_fees = 0.0
        slip_fees = 0.0
        for tr in closed_trades:
            qty = float(tr["qty"])
            buy_px = float(tr["entry_price"])
            sell_px = float(tr["exit_price"])
            b_slip = qty * buy_px * pcm.side_slippage
            sim_cash -= qty * buy_px + b_slip
            slip_fees += b_slip
            s_gross = qty * sell_px
            s_slip = s_gross * pcm.side_slippage
            s_after_slip = s_gross - s_slip
            s_fee = s_after_slip * pcm.fee_rate
            sim_cash += s_after_slip - s_fee
            slip_fees += s_slip
            trade_fees += s_fee
        open_mv = 0.0
        for pos in open_positions:
            qty = float(pos["qty"])
            buy_px = float(pos["entry_raw_price"])
            mark_px = float(pos["mark_price"])
            b_slip = qty * buy_px * pcm.side_slippage
            sim_cash -= qty * buy_px + b_slip
            slip_fees += b_slip
            open_mv += qty * mark_px

        liq_slip = open_mv * pcm.side_slippage
        liq_after = open_mv - liq_slip
        liq_trade_fee = liq_after * pcm.fee_rate
        in_plat = sim_cash + liq_after - liq_trade_fee
        w_fee = max(0.0, in_plat * pw)
        out_eq = in_plat - w_fee
        out_pnl = out_eq - initial_capital
        all_in_fees = trade_fees + slip_fees + liq_slip + liq_trade_fee + w_fee
        full_cm = CostModel(
            platform=pkey,
            fee_rate=pcm.fee_rate,
            withdraw_fee_rate=pw,
            half_spread=pcm.half_spread,
            slippage=pcm.slippage,
        )
        trade_only_cm = CostModel(
            platform=pkey,
            fee_rate=pcm.fee_rate,
            withdraw_fee_rate=0.0,
            half_spread=pcm.half_spread,
            slippage=pcm.slippage,
        )
        rows.append(
            {
                "platform": pkey,
                "label": PLATFORM_DISPLAY_NAMES.get(pkey, pkey),
                "is_current": (pkey == source_cm.platform) or (source_cm.platform == "buff_withdraw" and pkey == "buff"),
                "fee_rate": round(pcm.fee_rate, 4),
                "withdraw_fee_rate": round(pw, 4),
                "round_trip_trade": round(trade_only_cm.round_trip_rate, 4),
                "round_trip_cash_out": round(full_cm.round_trip_rate, 4),
                "trade_fees": round(trade_fees + liq_trade_fee, 2),
                "slippage_fees": round(slip_fees + liq_slip, 2),
                "withdraw_fee": round(w_fee, 2),
                "all_in_fees": round(all_in_fees, 2),
                "cash_out_equity": round(out_eq, 2),
                "cash_out_pnl": round(out_pnl, 2),
                "cash_out_return": round(out_pnl / initial_capital, 4) if initial_capital > 0 else 0.0,
                "note": PLATFORM_NOTES.get(pkey, ""),
            }
        )
    return rows


def _exec_bar_price(rec: MarketRecord) -> float:
    """使用执行日（信号日之后一根 bar）的真实收盘价成交。

    历史实现取 ``rec.open`` 并宣称「次日开盘价成交」，但 SteamDT 日线的
    ``open`` 几乎恒等于前一日收盘（实测 99%+，小时线日开盘同理），而信号又是
    用前一日收盘算的——结果等价于按信号当日收盘价成交（同 bar 成交、零延迟）。
    这里改为取执行日收盘价，保证「t 日收盘出信号 → t+1 日收盘成交」至少滞后一根 bar。
    """
    return float(rec.price)
