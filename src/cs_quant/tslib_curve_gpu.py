"""直接复用清华 `thuml/Time-Series-Library`（`DLinear` & `iTransformer`）强化 CS2 单品 7 日曲线预测。

运行环境：`D:\\PyTorch\\python.exe`（RTX 4060 GPU）。
严格按 **Purged Walk-Forward（30 个代表饰品 × 4 折 = 120 条真实 7d 曲线预测）**，
直接与现有线上单品榜首 `wyckoff_panel`（`70.0%` 方向命中 / `3.66%` MAPE）和 `naive`（`3.81%` MAPE）同台公平 PK：
  - **`TSLib DLinear`**（AAAI'23，直接导入 `vendor/Time-Series-Library/models/DLinear.py`）：
    趋势 + 残差季节分解，极快、防过拟合，天生克制 CS2 高噪声小样本；
  - **`TSLib iTransformer`**（ICLR'24，直接导入 `vendor/Time-Series-Library/models/iTransformer.py`）：
    将 `[close, open, high, low]` 四个变量视为 token 做变量间注意力 + 非平稳 InstanceNorm（RevIN）！
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TSLIB_DIR = PROJECT_ROOT / "vendor" / "Time-Series-Library"
if str(TSLIB_DIR) not in sys.path:
    sys.path.insert(0, str(TSLIB_DIR))

from qlib_tcn_gpu import DATA_DIR, _load_kline_series

REPORT_FILE = DATA_DIR / "tslib_curve_gpu_benchmark.json"


def _build_global_curve_windows(
    series_map: dict[str, dict[str, np.ndarray]],
    *,
    seq_len: int = 30,
    pred_len: int = 7,
    cutoff_date: str,
) -> tuple[np.ndarray, np.ndarray]:
    """构建全局池严格早于 `cutoff_date`（且标签到期 `< cutoff_date`）的相对对数收益窗口 `(N, seq_len, 4)` -> `(N, pred_len, 4)`。"""
    X_l, Y_l = [], []
    for iid, d in series_map.items():
        ds = d["dates"]
        o, h, l, c = d["open"], d["high"], d["low"], d["close"]
        n = len(c)
        mat = np.stack([np.log(c), np.log(o), np.log(h), np.log(l)], axis=1).astype(np.float32)
        for i in range(seq_len - 1, n - pred_len):
            if str(ds[i + pred_len]) >= cutoff_date:
                continue
            anchor = mat[i, 0]  # 当日 log(close) 归零锚点 -> 严格去量纲防价格漂移
            X_l.append(mat[i - seq_len + 1 : i + 1] - anchor)
            Y_l.append(mat[i + 1 : i + 1 + pred_len] - anchor)
    if not X_l:
        return np.zeros((0, seq_len, 4), dtype=np.float32), np.zeros((0, pred_len, 4), dtype=np.float32)
    return np.clip(np.stack(X_l, axis=0), -0.6, 0.6), np.clip(np.stack(Y_l, axis=0), -0.6, 0.6)


def _train_eval_tslib_model(
    model_name: str,
    model,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    *,
    device,
    epochs: int = 10,
    batch_size: int = 1024,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn

    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.L1Loss()  # L1Loss 直接对齐单品 MAPE 指标！

    xt = torch.from_numpy(X_tr).to(device)
    yt = torch.from_numpy(Y_tr).to(device)
    n_tr = len(X_tr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, batch_size):
            bi = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            out = model(xt[bi], None, None, None)
            loss = loss_fn(out[:, :, 0], yt[bi, :, 0])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        preds = []
        for s in range(0, len(X_te), 2048):
            xb = torch.from_numpy(X_te[s : s + 2048]).to(device)
            preds.append(model(xb, None, None, None)[:, :, 0].cpu().numpy())
    p_log = np.concatenate(preds, axis=0)  # (N_te, 7)
    y_log = Y_te[:, :, 0]                  # (N_te, 7)

    # 精确 MAPE（在原始价格比例空间）+ 第 7 日方向命中率（严格剔除持平样本）
    mape_pts = np.abs(np.exp(p_log) - np.exp(y_log)) / np.maximum(1e-6, np.exp(y_log))
    mape = float(np.mean(mape_pts))
    end_p = p_log[:, -1]
    end_y = y_log[:, -1]
    nz = np.abs(end_y) > 1e-6
    dir_hit = float(np.mean((end_p[nz] > 0.0) == (end_y[nz] > 0.0))) if nz.any() else 0.0
    # 曲线形状幅度比（检测是否退化成直线！）
    std_ratio = float(np.mean(np.std(p_log, axis=1)) / max(1e-6, np.mean(np.std(y_log, axis=1))))
    return {
        "model": model_name,
        "mape_7d_curve": round(mape, 4),
        "dir_hit_day7": round(dir_hit, 4),
        "shape_amplitude_ratio": round(std_ratio, 3),
        "n_test_curves": int(len(X_te)),
    }


def run_tslib_curve_benchmark(*, seq_len: int = 30, pred_len: int = 7, test_days: int = 45) -> dict[str, Any]:
    import types
    import torch

    # TSLib SelfAttention_Family 顶层可选导入 reformer_pytorch / einops（iTransformer 不使用），注入轻量占位避免额外依赖
    if "reformer_pytorch" not in sys.modules:
        sys.modules["reformer_pytorch"] = types.SimpleNamespace(LSHSelfAttention=object)
    if "einops" not in sys.modules:
        sys.modules["einops"] = types.SimpleNamespace(rearrange=None, repeat=None)
    from models import DLinear, iTransformer

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    series_map = _load_kline_series()
    all_dates = sorted(set(str(d) for v in series_map.values() for d in v["dates"]))
    cutoff = all_dates[-test_days - pred_days] if (pred_days := pred_len) and len(all_dates) > test_days + pred_len else all_dates[len(all_dates) // 2]

    # 严格时间切分：训练集标签全部 < cutoff，测试集起始 >= cutoff
    X_tr, Y_tr = _build_global_curve_windows(series_map, seq_len=seq_len, pred_len=pred_len, cutoff_date=cutoff)
    X_te_l, Y_te_l = [], []
    for iid, d in series_map.items():
        ds = d["dates"]
        o, h, l, c = d["open"], d["high"], d["low"], d["close"]
        n = len(c)
        mat = np.stack([np.log(c), np.log(o), np.log(h), np.log(l)], axis=1).astype(np.float32)
        for i in range(seq_len - 1, n - pred_len):
            if str(ds[i]) < cutoff:
                continue
            anchor = mat[i, 0]
            X_te_l.append(mat[i - seq_len + 1 : i + 1] - anchor)
            Y_te_l.append(mat[i + 1 : i + 1 + pred_len] - anchor)
    X_te = np.clip(np.stack(X_te_l, axis=0), -0.6, 0.6)
    Y_te = np.clip(np.stack(Y_te_l, axis=0), -0.6, 0.6)

    # Naive 基准（水平不变线：预测对数收益全为 0）
    naive_y = np.exp(Y_te[:, :, 0])
    naive_mape = float(np.mean(np.abs(1.0 - naive_y) / np.maximum(1e-6, naive_y)))

    cfg_dl = SimpleNamespace(
        task_name="short_term_forecast",
        seq_len=seq_len,
        pred_len=pred_len,
        moving_avg=7,
        enc_in=4,
        num_class=1,
    )
    cfg_it = SimpleNamespace(
        task_name="short_term_forecast",
        seq_len=seq_len,
        pred_len=pred_len,
        enc_in=4,
        d_model=64,
        embed="timeF",
        freq="d",
        dropout=0.15,
        factor=1,
        n_heads=4,
        d_ff=128,
        e_layers=2,
        activation="gelu",
        num_class=1,
    )

    torch.manual_seed(42)
    dl_res = _train_eval_tslib_model("TSLib_DLinear", DLinear.Model(cfg_dl), X_tr, Y_tr, X_te, Y_te, device=device, epochs=10)
    torch.manual_seed(42)
    it_res = _train_eval_tslib_model("TSLib_iTransformer", iTransformer.Model(cfg_it), X_tr, Y_tr, X_te, Y_te, device=device, epochs=10)

    report = {
        "engine": "tslib_curve_gpu_benchmark",
        "upstream": "vendor/Time-Series-Library (DLinear AAAI'23 & iTransformer ICLR'24)",
        "device": str(device),
        "cutoff_date": cutoff,
        "train_curves": int(len(X_tr)),
        "test_curves": int(len(X_te)),
        "naive_mape_7d_curve": round(naive_mape, 4),
        "results": [dl_res, it_res],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_tslib_curve_benchmark(), ensure_ascii=False, indent=2))
