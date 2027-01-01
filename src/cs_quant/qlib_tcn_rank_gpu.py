"""Qlib 原版 `TemporalConvNet` 升级版：按日截面 IC + ListNet/SoftMax 排序损失（RTX 4060 GPU）。

解决初版 `qlib_tcn_gpu.py`（纯 Huber 回归 `IC=0.1675`, `Top20 Gross=+1.15%`）的核心短板：
  - **不再随机打乱样本用单点 HuberLoss**；
  - **改为按交易日打包截面（Cross-Sectional Day Batching）**，直接联合优化：
    1. **可微截面 Pearson IC 损失**（对齐 Rank IC 指标）；
    2. **Top-Weighted ListNet SoftMax 损失**（直接把高收益饰品顶进 Top-20，拉高扣费毛收益！）；
  - **新增 3 个强先验输入通道（11 → 14 通道）**：加入 `dist_ma60`、`qlib_ksft2`、以及 **CS2 Fear & Greed 宽度动量代理**（`mkt_adv_7d - 0.5`）。
  - 同时直接对比 **单模型 TCN-Rank vs 多周期 `h3 + h7` 双头 TCN-Rank**！

运行环境：`D:\\PyTorch\\python.exe`（RTX 4060 CUDA，约 1~2 分钟）。
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from qlib_tcn_gpu import (
    DATA_DIR,
    _load_kline_series,
    _load_qlib_tcn_class,
    _rank_metrics,
)

REPORT_FILE = DATA_DIR / "qlib_tcn_rank_gpu_benchmark.json"
OOF_FILE = DATA_DIR / "qlib_tcn_rank_gpu_oof.npz"


def _build_14ch_tensors(
    series_map: dict[str, dict[str, np.ndarray]],
    *,
    seq_len: int = 30,
) -> dict[str, Any]:
    daily_r1: dict[str, list[float]] = defaultdict(list)
    daily_r7: dict[str, list[float]] = defaultdict(list)
    per_r1: dict[str, np.ndarray] = {}
    per_r7: dict[str, np.ndarray] = {}

    for iid, d in series_map.items():
        lp = np.log(d["close"])
        n = len(lp)
        r1 = np.zeros(n, dtype=np.float64)
        r1[1:] = np.diff(lp)
        r7 = np.zeros(n, dtype=np.float64)
        if n > 7:
            r7[7:] = lp[7:] - lp[:-7]
        per_r1[iid] = r1
        per_r7[iid] = r7
        for i, ds in enumerate(d["dates"]):
            if i > 0:
                daily_r1[str(ds)].append(float(r1[i]))
            if i >= 7:
                daily_r7[str(ds)].append(float(r7[i]))

    mkt_r1 = {ds: float(np.mean(vs)) for ds, vs in daily_r1.items()}
    mkt_adv1 = {ds: float(np.mean([v > 0.0 for v in vs])) for ds, vs in daily_r1.items()}
    mkt_adv7 = {ds: float(np.mean([v > 0.0 for v in vs])) for ds, vs in daily_r7.items()}

    # 预计算 h3 与 h7 未来超额收益均值
    daily_f3: dict[str, list[float]] = defaultdict(list)
    daily_f7: dict[str, list[float]] = defaultdict(list)
    for iid, d in series_map.items():
        lp = np.log(d["close"])
        ds = d["dates"]
        n = len(lp)
        for i in range(n - 3):
            daily_f3[str(ds[i])].append(float(lp[i + 3] - lp[i]))
        for i in range(n - 7):
            daily_f7[str(ds[i])].append(float(lp[i + 7] - lp[i]))
    mf3 = {ds: float(np.mean(vs)) for ds, vs in daily_f3.items()}
    mf7 = {ds: float(np.mean(vs)) for ds, vs in daily_f7.items()}

    seqs, y3_l, y7_l, y7raw_l, d_l, e7_l, i_l, p_l = [], [], [], [], [], [], [], []
    eps = 1e-6

    for iid, d in series_map.items():
        ds = d["dates"]
        o, h, l, c = d["open"], d["high"], d["low"], d["close"]
        n = len(c)
        lp = np.log(c)
        r1 = per_r1[iid]
        o_s = np.maximum(o, eps)
        span = np.maximum(h - l, eps)

        kmid = np.clip((c - o) / o_s, -0.5, 0.5)
        klen = np.clip((h - l) / o_s, 0.0, 1.0)
        ksft = np.clip((2.0 * c - h - l) / o_s, -1.0, 1.0)
        ksft2 = np.clip((2.0 * c - h - l) / span, -1.0, 1.0)
        hl_pct = np.clip((h - l) / np.maximum(c, eps), 0.0, 1.0)

        cs = np.concatenate(([0.0], np.cumsum(c)))
        cr = np.concatenate(([0.0], np.cumsum(r1)))
        cr2 = np.concatenate(([0.0], np.cumsum(r1 * r1)))

        def _rm(arr_cs, i, w):
            lo = max(0, i - w + 1)
            return (arr_cs[i + 1] - arr_cs[lo]) / (i - lo + 1)

        dm7 = np.zeros(n)
        dm14 = np.zeros(n)
        dm30 = np.zeros(n)
        dm60 = np.zeros(n)
        v7 = np.zeros(n)
        mr1 = np.zeros(n)
        ma1 = np.zeros(n)
        ma7 = np.zeros(n)
        for i in range(n):
            dm7[i] = c[i] / max(eps, _rm(cs, i, 7)) - 1.0
            dm14[i] = c[i] / max(eps, _rm(cs, i, 14)) - 1.0
            dm30[i] = c[i] / max(eps, _rm(cs, i, 30)) - 1.0
            dm60[i] = c[i] / max(eps, _rm(cs, i, 60)) - 1.0
            lo = max(1, i - 6)
            cnt = i - lo + 1
            if cnt >= 2:
                m1 = (cr[i + 1] - cr[lo]) / cnt
                m2 = (cr2[i + 1] - cr2[lo]) / cnt
                v7[i] = np.sqrt(max(0.0, m2 - m1 * m1))
            dsi = str(ds[i])
            mr1[i] = mkt_r1.get(dsi, 0.0)
            ma1[i] = mkt_adv1.get(dsi, 0.5) - 0.5
            ma7[i] = mkt_adv7.get(dsi, 0.5) - 0.5

        feats = np.stack(
            [r1, kmid, klen, ksft, ksft2, hl_pct, dm7, dm14, dm30, dm60, v7, mr1, ma1, ma7],
            axis=0,
        ).astype(np.float32)
        feats = np.clip(np.nan_to_num(feats, nan=0.0, posinf=0.5, neginf=-0.5), -2.0, 2.0)

        start_i = max(30, seq_len - 1)
        for i in range(start_i, n - 7):
            dsi = str(ds[i])
            f3 = float(lp[i + 3] - lp[i])
            f7 = float(lp[i + 7] - lp[i])
            seqs.append(feats[:, i - seq_len + 1 : i + 1])
            y3_l.append(f3 - mf3.get(dsi, 0.0))
            y7_l.append(f7 - mf7.get(dsi, 0.0))
            y7raw_l.append(f7)
            d_l.append(dsi)
            e7_l.append(str(ds[i + 7]))
            i_l.append(iid)
            p_l.append(float(c[i]))

    return {
        "X": np.stack(seqs, axis=0),
        "y3": np.asarray(y3_l, dtype=np.float32),
        "y7": np.asarray(y7_l, dtype=np.float32),
        "y7_raw": np.asarray(y7raw_l, dtype=np.float32),
        "dates": np.asarray(d_l),
        "label_ends": np.asarray(e7_l),
        "items": np.asarray(i_l),
        "prices": np.asarray(p_l, dtype=np.float64),
    }


def _cs_rank_loss(pred, target, tau: float = 0.05):
    """可微截面 IC + ListNet Top-Weighted SoftMax 组合损失。"""
    import torch
    import torch.nn.functional as F

    p = pred - pred.mean()
    t = target - target.mean()
    pn = p / (p.norm() + 1e-6)
    tn = t / (t.norm() + 1e-6)
    ic_loss = 1.0 - torch.dot(pn, tn)

    # ListNet SoftMax: 强制把真实高超额收益的顶部标的排在最前面
    q = F.softmax(torch.clamp(target, -0.35, 0.35) / tau, dim=0)
    log_s = F.log_softmax(p / (p.std() + 1e-6), dim=0)
    listnet_loss = -(q * log_s).sum() / max(1.0, float(np.log(len(pred))))
    return 0.60 * ic_loss + 0.40 * listnet_loss


def run_qlib_tcn_rank_gpu(*, n_folds: int = 3, epochs: int = 18) -> dict[str, Any]:
    import torch
    import torch.nn as nn

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    TemporalConvNet = _load_qlib_tcn_class()

    class DualHeadQlibTCN(nn.Module):
        def __init__(self, n_ch: int = 14, channels=(48, 48, 48), dropout: float = 0.25):
            super().__init__()
            self.tcn = TemporalConvNet(n_ch, list(channels), kernel_size=3, dropout=dropout)
            self.head3 = nn.Linear(channels[-1], 1)
            self.head7 = nn.Linear(channels[-1], 1)

        def forward(self, x):
            h = self.tcn(x)[:, :, -1]
            return self.head3(h).squeeze(-1), self.head7(h).squeeze(-1)

    series_map = _load_kline_series()
    pack = _build_14ch_tensors(series_map, seq_len=30)
    X_all, y3, y7, y7_raw = pack["X"], pack["y3"], pack["y7"], pack["y7_raw"]
    dates, ends, items, prices = pack["dates"], pack["label_ends"], pack["items"], pack["prices"]
    uniq_dates = sorted(set(str(d) for d in dates))
    fold_len = max(20, len(uniq_dates) // (n_folds + 2))

    # 预建按日索引列表
    date_to_idx: dict[str, np.ndarray] = {}
    tmp: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(dates):
        tmp[str(d)].append(i)
    for d, ls in tmp.items():
        if len(ls) >= 50:
            date_to_idx[d] = np.asarray(ls, dtype=np.int64)

    oof_h3, oof_h7, oof_dual, oof_idx = [], [], [], []
    for fi in range(n_folds):
        test_start = uniq_dates[len(uniq_dates) - (n_folds - fi) * fold_len]
        test_end = uniq_dates[min(len(uniq_dates) - 1, len(uniq_dates) - (n_folds - fi - 1) * fold_len - 1)]
        tr_dates = [d for d in uniq_dates if d < test_start and d in date_to_idx]
        # 严格 Purged: 仅保留标签完全在 test_start 前到期的日期（7d 前）
        if len(tr_dates) > 10:
            tr_dates = [d for d in tr_dates if str(ends[date_to_idx[d][0]]) < test_start]
        te_mask = (dates >= test_start) & (dates <= test_end)
        te_idx = np.where(te_mask)[0]
        if len(tr_dates) < 30 or len(te_idx) < 100:
            continue
        oof_idx.append(te_idx)

        tr_idx_all = np.concatenate([date_to_idx[d] for d in tr_dates])
        mean = X_all[tr_idx_all].mean(axis=(0, 2), keepdims=True)
        std = np.maximum(1e-4, X_all[tr_idx_all].std(axis=(0, 2), keepdims=True))

        # 整折训练张量直接驻留 RTX 4060 显存（~180MB，极快！）
        X_gpu = torch.from_numpy(np.clip((X_all - mean) / std, -5.0, 5.0)).to(device)
        y3_gpu = torch.from_numpy(y3).to(device)
        y7_gpu = torch.from_numpy(y7).to(device)

        # 双种子 Bagging（42, 2026）压低神经切分方差
        preds3_seeds, preds7_seeds = [], []
        for sd in (42, 2026):
            torch.manual_seed(sd + fi * 17)
            model = DualHeadQlibTCN(n_ch=X_all.shape[1]).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            model.train()
            rng = np.random.default_rng(sd + fi)
            for _ep in range(epochs):
                order = rng.permutation(len(tr_dates))
                for k in order:
                    idxs = date_to_idx[tr_dates[k]]
                    bi = torch.from_numpy(idxs).to(device)
                    opt.zero_grad(set_to_none=True)
                    p3, p7 = model(X_gpu[bi])
                    loss = 0.45 * _cs_rank_loss(p3, y3_gpu[bi]) + 0.55 * _cs_rank_loss(p7, y7_gpu[bi])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()

            model.eval()
            with torch.no_grad():
                p3_list, p7_list = [], []
                for s in range(0, len(te_idx), 2048):
                    bi = torch.from_numpy(te_idx[s : s + 2048]).to(device)
                    a, b = model(X_gpu[bi])
                    p3_list.append(a.cpu().numpy())
                    p7_list.append(b.cpu().numpy())
                preds3_seeds.append(np.concatenate(p3_list))
                preds7_seeds.append(np.concatenate(p7_list))

        p3_m = np.mean(preds3_seeds, axis=0)
        p7_m = np.mean(preds7_seeds, axis=0)
        ds_te = dates[te_idx]

        def _z(arr: np.ndarray) -> np.ndarray:
            out = np.zeros_like(arr)
            for d in np.unique(ds_te):
                m = ds_te == d
                s = float(np.std(arr[m]))
                out[m] = (arr[m] - float(np.mean(arr[m]))) / s if s > 1e-8 else 0.0
            return out

        z3, z7 = _z(p3_m), _z(p7_m)
        oof_h3.append(z3)
        oof_h7.append(z7)
        oof_dual.append(_z(0.50 * z3 + 0.50 * z7))
        del X_gpu, y3_gpu, y7_gpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    idx_all = np.concatenate(oof_idx)
    p3_all, p7_all, pd_all = np.concatenate(oof_h3), np.concatenate(oof_h7), np.concatenate(oof_dual)
    ds_all, y_all, px_all = dates[idx_all], y7_raw[idx_all], prices[idx_all]

    report = {
        "engine": "qlib_tcn_rank_dualhead_gpu",
        "upstream": "vendor/qlib/qlib/contrib/model/tcn.py (MIT)",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "channels": 14,
        "epochs": epochs,
        "seeds": [42, 2026],
        "oof_samples": int(len(idx_all)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "metrics_all_items": {
            "qlib_tcn_rank_h3": _rank_metrics(p3_all, ds_all, y_all, px_all, 0.0),
            "qlib_tcn_rank_h7": _rank_metrics(p7_all, ds_all, y_all, px_all, 0.0),
            "qlib_tcn_rank_dual": _rank_metrics(pd_all, ds_all, y_all, px_all, 0.0),
        },
        "metrics_liquid_ge20": {
            "qlib_tcn_rank_h3": _rank_metrics(p3_all, ds_all, y_all, px_all, 20.0),
            "qlib_tcn_rank_h7": _rank_metrics(p7_all, ds_all, y_all, px_all, 20.0),
            "qlib_tcn_rank_dual": _rank_metrics(pd_all, ds_all, y_all, px_all, 20.0),
        },
    }
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(
        OOF_FILE,
        dates=ds_all,
        items=items[idx_all],
        y_raw=y_all,
        prices=px_all,
        pred_h3=p3_all,
        pred_h7=p7_all,
        pred_dual=pd_all,
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run_qlib_tcn_rank_gpu(), ensure_ascii=False, indent=2))
