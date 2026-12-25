"""一键闭环递归优化脚本（可每日定时执行）：真实 K 线无前视回填 → 误差核验 → 贝叶斯参数更新。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cs_quant.auto_optimizer import backfill_ledger_from_records, run_optimization_cycle
from cs_quant.real_data import load_real_kline_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Run closed-loop forecast error tracking & recursive optimization")
    parser.add_argument("--backfill", type=int, default=1, help="1 = 用本地真实 SteamDT K 线做无前视滚动回填")
    parser.add_argument("--horizon", type=int, default=7, help="回填预测周期（天）")
    parser.add_argument("--step", type=int, default=2, help="14 天窗口内滚动切点步长（天）")
    parser.add_argument("--retention-days", type=int, default=14, help="预测与真实数据滚动保留天数（默认 14 天 = 2 周）")
    parser.add_argument("--bucket", default="real", help="数据源分桶：real | synthetic | local")
    args = parser.parse_args()

    if args.backfill and args.bucket == "real":
        grouped, _ = load_real_kline_dataset()
        bf = backfill_ledger_from_records(
            grouped,
            horizon=args.horizon,
            step=args.step,
            retention_days=args.retention_days,
            source_bucket="real",
        )
        print(
            f"[2-Week Retention Backfill] items={bf['items_processed']} checkpoints={bf['checkpoints']} "
            f"window={bf['window_start']}->{bf['window_end']} "
            f"real_bars_kept={bf['real_bars_kept']} forecast_curves_kept={bf['forecast_curves_kept']}"
        )

    res = run_optimization_cycle(source_bucket=args.bucket, retention_days=args.retention_days)
    if not res.get("ok"):
        print(f"[Skip] {res.get('reason')}")
        return 0

    st = res["state"]
    tk = res["tracking"]
    print(
        f"\n[Optimizer v{res['version']}] bucket={args.bucket} "
        f"matured={tk['matured_forecasts']}/{tk['total_logged']} "
        f"matched_points={tk['total_matched_points']}"
    )
    print(
        f"  Equal-weight MAPE : {st['equal_mape']:.4%}\n"
        f"  Adaptive-wt  MAPE : {st['weighted_mape']:.4%} (vs RW {st['rw_mape']:.4%}, edge={st['weighted_edge_vs_rw']:+.2%})\n"
        f"  Empirical 90% cov : {st['overall_coverage_rate']:.2%}"
    )

    print("\n=== 分模型实测误差排行榜与自适应更新 ===")
    print(f"{'model':16s} {'n':>4s} {'mape':>8s} {'rw':>8s} {'edge':>8s} {'t':>6s} {'bias':>8s} {'cov90':>7s} {'wt':>7s} {'shrink':>7s} {'k':>6s}")
    for r in tk["leaderboard"]:
        mid = r["model_id"]
        print(
            f"{mid:16s} {r['matured_forecasts']:4d} {r['mape']:8.4f} {r['rw_mape']:8.4f} "
            f"{r['edge_vs_rw']:+8.2%} {r['edge_t_stat']:+6.2f} {r['bias']:+8.2%} {r['coverage_rate']:7.1%} "
            f"{st['model_weights'].get(mid, 0.0):7.2%} {st['shrink_overrides'].get(mid, 0.0):7.2f} {st['k_overrides'].get(mid, 0.0):6.2f}"
        )

    print("\n=== 按预测步长误差衰减（T+1 → T+H）===")
    print(f"{'step':>6s} {'n':>6s} {'mape':>8s} {'rw':>8s} {'edge':>8s} {'bias':>8s} {'cov90':>7s}")
    for s in tk["step_curve"]:
        print(
            f"T+{s['step']:<4d} {s['samples']:6d} {s['mape']:8.4f} {s['rw_mape']:8.4f} "
            f"{s['edge_vs_rw']:+8.2%} {s['bias']:+8.2%} {s['coverage_rate']:7.1%}"
        )

    print("\n=== 本轮递归优化建议 ===")
    for rec in st["recommendations"]:
        print(f"  - {rec}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
