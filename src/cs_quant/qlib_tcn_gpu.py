"""直接加载 Microsoft Qlib `TemporalConvNet`（`vendor/qlib/qlib/contrib/model/tcn.py`）的 GPU 截面时序模型。

运行环境：`D:\\PyTorch\\python.exe`（Python 3.12 + PyTorch 2.14+cu126 + RTX 4060 Laptop GPU），
不污染现有 `D:\\Anaconda3` 服务进程依赖。

设计特点：
  1. **原汁原味复用 Qlib 官方因果卷积网络**：直接动态导入 `vendor/qlib/qlib/contrib/model/tcn.py`
     的 `TemporalConvNet`（内置 `Chomp1d` 因果截断，零未来泄漏）。
  2. **严格因果 30 日多通道时序张量（11 通道，含市场情绪宽度 AB 对照）**：
     - 量价微观 9 通道：`ret_1d, kmid, klen, ksft, hl_pct, dist_ma7, dist_ma14, dist_ma30, vol_7`
     - 市场情绪 2 通道：`mkt_ret_1d, mkt_adv_1d`（当日横截面均值与上涨家数比）
  3. **严格 Purged Walk-Forward（`label_end_date < test_start`）**：
     - 与 GBDT/CatBoost 完全对齐的 3 折时间切分；
     - 预测未来 7 日超额收益（Huber 抗极端插针损失 + IC 相关损失辅助！）；
     - 同时落盘 `data/qlib_tcn_gpu_benchmark.json`（含 `≥¥20` 可成交池指标 + 与纯量价 AB 对比）
       与 `data/qlib_tcn_gpu_oof.npz`（供后续与 `Alpha Engine v4` 树模型做异构融合）。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
QLIB_TCN_PATH = PROJECT_ROOT / "vendor" / "qlib" / "qlib" / "contrib" / "model" / "tcn.py"
KLINE_DIR = DATA_DIR / "steamdt_kline"
REPORT_FILE = DATA_DIR / "qlib_tcn_gpu_benchmark.json"
OOF_FILE = DATA_DIR / "qlib_tcn_gpu_oof.npz"


def _load_qlib_tcn_class():
    if not QLIB_TCN_PATH.exists():
        raise FileNotFoundError(f"Missing Qlib TCN source: {QLIB_TCN_PATH}")
    spec = importlib.util.spec_from_file_location("qlib_vendor_tcn", str(QLIB_TCN_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to load qlib tcn module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TemporalConvNet


def _load_kline_series(db_path: Path | None = None) -> dict[str, dict[str, np.ndarray]]:
    """直接从 `data/market.sqlite3` `kline_daily` 读取真实日线（按最新 fetched_at 去重，零外部依赖）。"""
    import sqlite3

    path = db_path if db_path is not None else (DATA_DIR / "market.sqlite3")
    if not path.exists():
        return {}
    conn = sqlite3.connect(str(path))
    rows = conn.execute(
        """
        SELECT item_id, trade_date, open, high, low, close, fetched_at
        FROM kline_daily
        WHERE close IS NOT NULL AND close > 0
        ORDER BY item_id, trade_date, fetched_at
        """
    ).fetchall()
    conn.close()

    by_item: dict[str, dict[str, tuple[float, float, float, float]]] = defaultdict(dict)
    for iid, td, o, h, l, c, _fa in rows:
        cf = float(c)
        of = float(o) if (o is not None and float(o) > 0) else cf
        hf = max(cf, float(h) if (h is not None and float(h) > 0) else max(of, cf))
        lf = min(cf, max(1e-6, float(l) if (l is not None and float(l) > 0) else min(of, cf)))
        by_item[str(iid)][str(td)[:10]] = (max(1e-6, of), hf, lf, cf)

    out: dict[str, dict[str, np.ndarray]] = {}
    for iid, dm in by_item.items():
        if len(dm) < 70:
            continue
        ds_list = sorted(dm.keys())
        out[iid] = {
            "dates": np.asarray(ds_list),
            "open": np.array([dm[d][0] for d in ds_list], dtype=np.float64),
            "high": np.array([dm[d][1] for d in ds_list], dtype=np.float64),
            "low": np.array([dm[d][2] for d in ds_list], dtype=np.float64),
            "close": np.array([dm[d][3] for d in ds_list], dtype=np.float64),
        }
    return out


def _build_sequence_tensors(
    series_map: dict[str, dict[str, Any]],
    *,
    seq_len: int = 30,
    horizon: int = 7,
) -> dict[str, Any]:
    """构造严格因果的 `(N, 11, seq_len)` 时序张量与 7d 超额收益标签。"""
    # 先计算全市场每日 1d 收益与上涨家数比（严格当日横截面，无前视）
    daily_r1: dict[str, list[float]] = defaultdict(list)
    per_item_r1: dict[str, np.ndarray] = {}
    for iid, d in series_map.items():
        lp = np.log(d["close"])
        r1 = np.zeros(len(lp), dtype=np.float64)
        r1[1:] = np.diff(lp)
        per_item_r1[iid] = r1
        for i, ds in enumerate(d["dates"]):
            if i > 0:
                daily_r1[str(ds)].append(float(r1[i]))

    mkt_ret_map = {ds: float(np.mean(vs)) for ds, vs in daily_r1.items()}
    mkt_adv_map = {ds: float(np.mean([v > 0.0 for v in vs])) for ds, vs in daily_r1.items()}

    # 预计算未来 7d 横截面均值，用于构造超额标签
    daily_fwd: dict[str, list[float]] = defaultdict(list)
    for iid, d in series_map.items():
        lp = np.log(d["close"])
        ds = d["dates"]
        for i in range(0, len(lp) - horizon):
            daily_fwd[str(ds[i])].append(float(lp[i + horizon] - lp[i]))
    mkt_fwd_map = {ds: float(np.mean(vs)) for ds, vs in daily_fwd.items()}

    seq_list: list[np.ndarray] = []
    y_exc_list: list[float] = []
    y_raw_list: list[float] = []
    date_list: list[str] = []
    end_list: list[str] = []
    item_list: list[str] = []
    price_list: list[float] = []

    for iid, d in series_map.items():
        ds = d["dates"]
        o, h, l, c = d["open"], d["high"], d["low"], d["close"]
        n = len(c)
        lp = np.log(c)
        r1 = per_item_r1[iid]
        o_s = np.maximum(o, 1e-6)
        kmid = np.clip((c - o) / o_s, -0.5, 0.5)
        klen = np.clip((h - l) / o_s, 0.0, 1.0)
        ksft = np.clip((2.0 * c - h - l) / o_s, -1.0, 1.0)
        hl_pct = np.clip((h - l) / np.maximum(c, 1e-6), 0.0, 1.0)

        cs = np.concatenate(([0.0], np.cumsum(c)))
        cr = np.concatenate(([0.0], np.cumsum(r1)))
        cr2 = np.concatenate(([0.0], np.cumsum(r1 * r1)))

        def _rm(arr_cs, i, w):
            lo = max(0, i - w + 1)
            return (arr_cs[i + 1] - arr_cs[lo]) / (i - lo + 1)

        dm7 = np.zeros(n)
        dm14 = np.zeros(n)
        dm30 = np.zeros(n)
        v7 = np.zeros(n)
        mr = np.zeros(n)
        ma = np.zeros(n)
        for i in range(n):
            dm7[i] = c[i] / max(1e-6, _rm(cs, i, 7)) - 1.0
            dm14[i] = c[i] / max(1e-6, _rm(cs, i, 14)) - 1.0
            dm30[i] = c[i] / max(1e-6, _rm(cs, i, 30)) - 1.0
            lo = max(1, i - 6)
            cnt = i - lo + 1
            if cnt >= 2:
                m1 = (cr[i + 1] - cr[lo]) / cnt
                m2 = (cr2[i + 1] - cr2[lo]) / cnt
                v7[i] = np.sqrt(max(0.0, m2 - m1 * m1))
            mr[i] = mkt_ret_map.get(str(ds[i]), 0.0)
            ma[i] = mkt_adv_map.get(str(ds[i]), 0.5) - 0.5

        feats = np.stack([r1, kmid, klen, ksft, hl_pct, dm7, dm14, dm30, v7, mr, ma], axis=0).astype(np.float32)
        feats = np.clip(np.nan_to_num(feats, nan=0.0, posinf=0.5, neginf=-0.5), -2.0, 2.0)

        start_i = max(30, seq_len - 1)
        for i in range(start_i, n - horizon):
            fwd = float(lp[i + horizon] - lp[i])
            ds_i = str(ds[i])
            seq_list.append(feats[:, i - seq_len + 1 : i + 1])
            y_raw_list.append(fwd)
            y_exc_list.append(fwd - mkt_fwd_map.get(ds_i, 0.0))
            date_list.append(ds_i)
            end_list.append(str(ds[i + horizon]))
            item_list.append(iid)
            price_list.append(float(c[i]))

    return {
        "X": np.stack(seq_list, axis=0),  # (N, 11, seq_len)
        "y_exc": np.asarray(y_exc_list, dtype=np.float32),
        "y_raw": np.asarray(y_raw_list, dtype=np.float32),
        "dates": np.asarray(date_list),
        "label_ends": np.asarray(end_list),
        "items": np.asarray(item_list),
        "prices": np.asarray(price_list, dtype=np.float64),
    }


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """纯 NumPy Spearman 秩相关（零 scipy 依赖，兼容独立 PyTorch 环境）。"""
    if len(a) < 10:
        return 0.0
    ra = np.empty_like(a, dtype=np.float64)
    rb = np.empty_like(b, dtype=np.float64)
    ra[np.argsort(a, kind="mergesort")] = np.arange(len(a), dtype=np.float64)
    rb[np.argsort(b, kind="mergesort")] = np.arange(len(b), dtype=np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt(np.dot(ra, ra) * np.dot(rb, rb)))
    return float(np.dot(ra, rb) / denom) if denom > 1e-12 else 0.0


def _rank_metrics(preds: np.ndarray, ds: np.ndarray, y_raw: np.ndarray, prices: np.ndarray, min_price: float = 0.0) -> dict[str, float]:
    mask = prices >= min_price
    ics, gross = [], []
    for d in np.unique(ds[mask]):
        dm = mask & (ds == d)
        if dm.sum() < 30:
            continue
        ics.append(_spearman(preds[dm], y_raw[dm]))
        top = np.argsort(-preds[dm])[:20]
        gross.append(float(np.mean(y_raw[dm][top])))
    m_ic = float(np.mean(ics)) if ics else 0.0
    s_ic = float(np.std(ics)) if len(ics) > 1 else 1e-6
    g = float(np.mean(gross)) if gross else 0.0
    return {
        "rank_ic": round(m_ic, 4),
        "icir": round(m_ic / max(1e-6, s_ic), 3),
        "top20_gross": round(g, 4),
        "top20_net_youpin": round(g - 0.022, 4),
        "top20_net_buff": round(g - 0.027, 4),
    }


def run_qlib_tcn_gpu_benchmark(*, n_folds: int = 3, epochs: int = 12, batch_size: int = 1024) -> dict[str, Any]:
    import torch
    import torch.nn as nn

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    TemporalConvNet = _load_qlib_tcn_class()

    class QlibTCNRegressor(nn.Module):
        def __init__(self, n_ch: int, channels=(32, 32, 32), dropout: float = 0.2):
            super().__init__()
            self.tcn = TemporalConvNet(n_ch, list(channels), kernel_size=3, dropout=dropout)
            self.head = nn.Linear(channels[-1], 1)

        def forward(self, x):
            y = self.tcn(x)[:, :, -1]
            return self.head(y).squeeze(-1)

    series_map = _load_kline_series()
    ds_pack = _build_sequence_tensors(series_map, seq_len=30, horizon=7)
    X_all, y_exc, y_raw = ds_pack["X"], ds_pack["y_exc"], ds_pack["y_raw"]
    dates, ends, items, prices = ds_pack["dates"], ds_pack["label_ends"], ds_pack["items"], ds_pack["prices"]
    uniq_dates = sorted(set(str(d) for d in dates))
    fold_len = max(20, len(uniq_dates) // (n_folds + 2))

    oof_preds: dict[str, list[np.ndarray]] = {"qlib_tcn_price_9ch": [], "qlib_tcn_plus_sent_11ch": []}
    oof_idx: list[np.ndarray] = []

    for mode, n_ch in (("qlib_tcn_price_9ch", 9), ("qlib_tcn_plus_sent_11ch", 11)):
        for fi in range(n_folds):
            test_start = uniq_dates[len(uniq_dates) - (n_folds - fi) * fold_len]
            test_end = uniq_dates[min(len(uniq_dates) - 1, len(uniq_dates) - (n_folds - fi - 1) * fold_len - 1)]
            tr_mask = (dates < test_start) & (ends < test_start)  # 严格 Purged 隔离带
            te_mask = (dates >= test_start) & (dates <= test_end)
            if tr_mask.sum() < 500 or te_mask.sum() < 100:
                continue
            tr_idx = np.where(tr_mask)[0]
            te_idx = np.where(te_mask)[0]
            if mode == "qlib_tcn_price_9ch":
                oof_idx.append(te_idx)

            # 训练集通道标准化（绝不使用测试集统计量！）
            X_tr_raw = X_all[tr_idx, :n_ch, :]
            X_te_raw = X_all[te_idx, :n_ch, :]
            mean = X_tr_raw.mean(axis=(0, 2), keepdims=True)
            std = np.maximum(1e-4, X_tr_raw.std(axis=(0, 2), keepdims=True))
            X_tr_n = np.clip((X_tr_raw - mean) / std, -5.0, 5.0)
            X_te_n = np.clip((X_te_raw - mean) / std, -5.0, 5.0)
            y_tr = np.clip(y_exc[tr_idx], -0.4, 0.4)

            torch.manual_seed(42 + fi)
            model = QlibTCNRegressor(n_ch).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            loss_fn = nn.HuberLoss(delta=0.05)

            xt_all = torch.from_numpy(X_tr_n).to(device)
            yt_all = torch.from_numpy(y_tr).to(device)
            n_tr = len(tr_idx)

            model.train()
            for _ep in range(epochs):
                perm = torch.randperm(n_tr, device=device)
                for s in range(0, n_tr, batch_size):
                    bi = perm[s : s + batch_size]
                    opt.zero_grad(set_to_none=True)
                    pred = model(xt_all[bi])
                    loss = loss_fn(pred, yt_all[bi])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()

            model.eval()
            with torch.no_grad():
                out_chunks = []
                for s in range(0, len(te_idx), batch_size * 2):
                    xb = torch.from_numpy(X_te_n[s : s + batch_size * 2]).to(device)
                    out_chunks.append(model(xb).cpu().numpy())
                pred_te = np.concatenate(out_chunks)
            # 按日横截面 z-score
            ds_te = dates[te_idx]
            z = np.zeros_like(pred_te)
            for d in np.unique(ds_te):
                m = ds_te == d
                sd = float(np.std(pred_te[m]))
                z[m] = (pred_te[m] - float(np.mean(pred_te[m]))) / sd if sd > 1e-8 else 0.0
            oof_preds[mode].append(z)

    idx_all = np.concatenate(oof_idx)
    p9 = np.concatenate(oof_preds["qlib_tcn_price_9ch"])
    p11 = np.concatenate(oof_preds["qlib_tcn_plus_sent_11ch"])
    ds_all = dates[idx_all]
    y_all = y_raw[idx_all]
    px_all = prices[idx_all]

    report = {
        "engine": "qlib_vendor_tcn_gpu",
        "upstream": "vendor/qlib/qlib/contrib/model/tcn.py (MIT)",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "items_loaded": len(series_map),
        "samples_total": int(len(y_raw)),
        "oof_samples": int(len(idx_all)),
        "epochs": epochs,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "metrics_all_items": {
            "qlib_tcn_price_9ch": _rank_metrics(p9, ds_all, y_all, px_all, 0.0),
            "qlib_tcn_plus_sent_11ch": _rank_metrics(p11, ds_all, y_all, px_all, 0.0),
        },
        "metrics_liquid_ge20": {
            "qlib_tcn_price_9ch": _rank_metrics(p9, ds_all, y_all, px_all, 20.0),
            "qlib_tcn_plus_sent_11ch": _rank_metrics(p11, ds_all, y_all, px_all, 20.0),
        },
    }
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(
        OOF_FILE,
        dates=ds_all,
        items=items[idx_all],
        y_raw=y_all,
        prices=px_all,
        pred_9ch=p9,
        pred_11ch=p11,
    )
    return report


if __name__ == "__main__":
    res = run_qlib_tcn_gpu_benchmark()
    print(json.dumps(res, ensure_ascii=False, indent=2))
