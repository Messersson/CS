"""真实 SteamDT K 线数据可信度体检与模型对照脚本。

回答两个最关键的实盘上线问题：
  1. 在 **16 条真实 CS2 SteamDT K 线** 上，哪个模型能显著跑赢随机漫步（含 BH-FDR 校正）？
  2. 在真实数据上，**波动率预测（EWMA / GARCH(1,1) / HAR / Garman-Klass）**
     是否依然显著优于等权历史波动率？
  3. 扣完 BUFF / 悠悠有品 真实往返成本和 T+7 锁定后，简单策略表现如何？
"""

from __future__ import annotations

import sys
from math import log, sqrt
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cs_quant.costs import get_cost_preset
from cs_quant.metrics import benjamini_hochberg_fdr, mape, one_sided_p_value, qlike, spearman_ic
from cs_quant.models import create_model
from cs_quant.real_data import load_real_kline_dataset
from cs_quant.risk import (
    ewma_volatility,
    garch11_volatility,
    garman_klass_volatility,
    har_volatility_forecast,
    parkinson_volatility,
)
from cs_quant.strategy_backtest import run_strategy_backtest

MODELS = [
    "naive",
    "wyckoff_panel",
    "direct_ridge",
    "hgb_sklearn",
    "mean_reversion",
    "ma",
    "arima",
    "theta",
    "ridge",
    "ensemble",
]


def main() -> int:
    grouped, summaries = load_real_kline_dataset()
    items = sorted(k for k, v in grouped.items() if len(v) >= 80)
    print(f"Loaded {len(items)} real SteamDT items (rows >= 80)")
    for s in summaries:
        print(f"  {s.item_id[:44]:44s} n={s.rows:3d} {s.first_date}->{s.last_date} ret={s.total_return:+.1%} ohlc={s.has_ohlc} vol={s.has_real_volume}")

    print("\n=== 1) 真实 SteamDT K 线点预测对照（horizon=7, 3 折, BH-FDR 校正）===")
    horizon = 7
    results: list[tuple[str, float, float, float, float, float]] = []
    p_values: list[float] = []
    for mid in MODELS:
        diffs: list[float] = []
        m_mapes: list[float] = []
        b_mapes: list[float] = []
        wins = 0
        total = 0
        for item_id in items:
            recs = grouped[item_id]
            # 365 天序列上按 8 折滚动前推（起始 150 天）做严格无前视检验
            cutoffs = list(range(150, len(recs) - horizon + 1, max(horizon * 3, 21)))
            if not cutoffs:
                cutoffs = [60, 72, len(recs) - horizon]
            for end in cutoffs:
                if end + horizon > len(recs) or end < 45:
                    continue
                train = recs[:end]
                test = recs[end : end + horizon]
                actual = [r.price for r in test]
                anchor = train[-1].price
                try:
                    preds = create_model(mid).fit(train).predict(horizon)
                except Exception:
                    continue
                me = mape(actual, preds)
                be = mape(actual, [anchor] * horizon)
                m_mapes.append(me)
                b_mapes.append(be)
                diffs.append(be - me)
                if me < be:
                    wins += 1
                total += 1
        avg_m = mean(m_mapes) if m_mapes else 0.0
        avg_b = mean(b_mapes) if b_mapes else 0.0
        edge = (avg_b - avg_m) / avg_b if avg_b > 0 else 0.0
        sd = pstdev(diffs) if len(diffs) > 1 else 0.0
        t_stat = mean(diffs) / (sd / sqrt(len(diffs))) if sd > 1e-12 else 0.0
        p_val = one_sided_p_value(t_stat, df=max(1, len(diffs) - 1))
        win_rate = wins / total if total else 0.0
        results.append((mid, avg_m, avg_b, edge, t_stat, win_rate))
        p_values.append(p_val)

    q_values = benjamini_hochberg_fdr(p_values)
    print(f"{'model':16s} {'mape':>8s} {'rw_mape':>8s} {'edge':>8s} {'t':>7s} {'p':>7s} {'q(FDR)':>7s} {'win':>7s}")
    for row, p, q in sorted(zip(results, p_values, q_values), key=lambda x: -x[0][3]):
        mid, am, ab, edge, t_s, wr = row
        print(f"{mid:16s} {am:8.4f} {ab:8.4f} {edge:+8.2%} {t_s:+7.2f} {p:7.4f} {q:7.4f} {wr:7.1%}")

    print("\n=== 2) 真实数据波动率预测检验（过去 30 天预测未来 7 天已实现波动）===")
    preds_map: dict[str, list[float]] = {k: [] for k in ("std30", "ewma", "garch11", "har", "parkinson", "gk")}
    actual_vols: list[float] = []
    for item_id in items:
        recs = grouped[item_id]
        for end in range(35, len(recs) - 7, 7):
            hist = recs[:end]
            fut = recs[end : end + 7]
            h_prices = [r.price for r in hist]
            f_prices = [hist[-1].price] + [r.price for r in fut]
            f_rets = [log(f_prices[i] / f_prices[i - 1]) for i in range(1, len(f_prices)) if f_prices[i - 1] > 0]
            if len(f_rets) < 4:
                continue
            realized = sqrt(sum(r * r for r in f_rets) / len(f_rets))
            h_rets = [log(h_prices[i] / h_prices[i - 1]) for i in range(1, len(h_prices)) if h_prices[i - 1] > 0]
            actual_vols.append(realized)
            preds_map["std30"].append(pstdev(h_rets[-30:]))
            preds_map["ewma"].append(ewma_volatility(h_prices))
            preds_map["garch11"].append(garch11_volatility(h_prices, horizon=7))
            preds_map["har"].append(har_volatility_forecast(h_prices))
            pv = parkinson_volatility(hist)
            gv = garman_klass_volatility(hist)
            preds_map["parkinson"].append(pv if pv and pv > 0 else ewma_volatility(h_prices))
            preds_map["gk"].append(gv if gv and gv > 0 else ewma_volatility(h_prices))

    print(f"n_windows={len(actual_vols)}")
    print(f"{'estimator':14s} {'IC':>8s} {'QLIKE':>10s}")
    for name, pv in preds_map.items():
        ic = spearman_ic(pv, actual_vols)
        ql = qlike([a * a for a in actual_vols], [max(p * p, 1e-8) for p in pv])
        print(f"{name:14s} {ic:+8.3f} {ql:10.4f}")

    print("\n=== 3) T+7 策略回测（BUFF 精确成本 4.81%, 16 条真实 K 线均值）===")
    cm = get_cost_preset("buff")
    for strat in ("buy_and_hold", "vol_managed_momentum", "mean_reversion_gated", "model_signal"):
        rets, dds, sharpes, trades_n = [], [], [], []
        for item_id in items:
            try:
                res = run_strategy_backtest(
                    grouped[item_id],
                    strategy=strat,
                    model_id="direct_ridge",
                    cost_model=cm,
                    warmup=40,
                    rebalance_every=3,
                )
            except Exception:
                continue
            rets.append(res.total_return)
            dds.append(res.max_drawdown)
            sharpes.append(res.sharpe_ratio)
            trades_n.append(res.total_trades)
        if rets:
            print(
                f"{strat:22s} avg_ret={mean(rets):+7.2%} avg_dd={mean(dds):6.2%} "
                f"avg_sharpe={mean(sharpes):+6.2f} avg_trades={mean(trades_n):4.1f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
