"""实时 GPU 神经双雄推理引擎：Microsoft Qlib `TCN-Rank` + `ALSTM` 最新截面打分。

运行环境：`D:\\PyTorch\\python.exe`（RTX 4060 Laptop GPU，约 90–120 秒完成全池 701 饰品最新训练与打分）。
严格因果：
  - 仅使用标签已完全成熟的历史行训练（`label_end_date <= as_of_date`，绝不泄漏未发生收益）；
  - 使用最新交易日 `as_of_date` 的 30 日 14 通道严格因果窗口输出 `neural_tcn_z`、`neural_alstm_z` 与
    **`neural_blend_z`（`0.5*TCN + 0.5*ALSTM`）**，落盘至 `data/qlib_neural_live_latest.json`。
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from qlib_tcn_gpu import DATA_DIR, _load_kline_series, _load_qlib_tcn_class
from qlib_tcn_rank_gpu import _cs_rank_loss

LIVE_NEURAL_FILE = DATA_DIR / "qlib_neural_live_latest.json"


def _build_14ch_live_pack(
    series_map: dict[str, dict[str, np.ndarray]],
    *,
    seq_len: int = 30,
) -> dict[str, Any]:
    """同时构建「已成熟训练样本」与「每个饰品最新交易日 `live_tail` 推理样本」。"""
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

    tr_seqs, y3_l, y7_l, tr_dates = [], [], [], []
    live_seqs, live_items, live_dates, live_prices = [], [], [], []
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
            tr_seqs.append(feats[:, i - seq_len + 1 : i + 1])
            y3_l.append(float(lp[i + 3] - lp[i]) - mf3.get(dsi, 0.0))
            y7_l.append(float(lp[i + 7] - lp[i]) - mf7.get(dsi, 0.0))
            tr_dates.append(dsi)

        if n - 1 >= start_i:
            live_seqs.append(feats[:, n - seq_len : n])
            live_items.append(iid)
            live_dates.append(str(ds[n - 1]))
            live_prices.append(float(c[n - 1]))

    return {
        "X_tr": np.stack(tr_seqs, axis=0),
        "y3": np.asarray(y3_l, dtype=np.float32),
        "y7": np.asarray(y7_l, dtype=np.float32),
        "tr_dates": np.asarray(tr_dates),
        "X_live": np.stack(live_seqs, axis=0),
        "live_items": np.asarray(live_items),
        "live_dates": np.asarray(live_dates),
        "live_prices": np.asarray(live_prices, dtype=np.float64),
    }


def _zscore(arr: np.ndarray) -> np.ndarray:
    sv = float(np.std(arr))
    return ((arr - float(np.mean(arr))) / sv) if sv > 1e-8 else np.zeros_like(arr)


def run_live_neural_inference(*, epochs: int = 16, save_path: Path = LIVE_NEURAL_FILE) -> dict[str, Any]:
    import torch
    import torch.nn as nn

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    TemporalConvNet = _load_qlib_tcn_class()

    class DualTCN(nn.Module):
        def __init__(self, n_ch: int = 14, channels=(48, 48, 48), dropout: float = 0.25):
            super().__init__()
            self.tcn = TemporalConvNet(n_ch, list(channels), kernel_size=3, dropout=dropout)
            self.head3 = nn.Linear(channels[-1], 1)
            self.head7 = nn.Linear(channels[-1], 1)

        def forward(self, x):
            h = self.tcn(x)[:, :, -1]
            return self.head3(h).squeeze(-1), self.head7(h).squeeze(-1)

    class DualALSTM(nn.Module):
        def __init__(self, d_feat: int = 14, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.25):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_feat, hidden_size), nn.Tanh())
            self.rnn = nn.GRU(hidden_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
            self.att_net = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.Dropout(dropout),
                nn.Tanh(),
                nn.Linear(hidden_size // 2, 1, bias=False),
                nn.Softmax(dim=1),
            )
            self.head3 = nn.Linear(hidden_size * 2, 1)
            self.head7 = nn.Linear(hidden_size * 2, 1)

        def forward(self, x):
            rnn_out, _ = self.rnn(self.net(x.permute(0, 2, 1)))
            out_att = torch.sum(rnn_out * self.att_net(rnn_out), dim=1)
            feat = torch.cat((rnn_out[:, -1, :], out_att), dim=1)
            return self.head3(feat).squeeze(-1), self.head7(feat).squeeze(-1)

    series_map = _load_kline_series()
    pack = _build_14ch_live_pack(series_map, seq_len=30)
    X_tr, y3, y7, tr_dates = pack["X_tr"], pack["y3"], pack["y7"], pack["tr_dates"]
    X_live, live_items, live_dates, live_prices = (
        pack["X_live"], pack["live_items"], pack["live_dates"], pack["live_prices"]
    )
    as_of_date = str(max(live_dates)) if len(live_dates) else ""

    mean = X_tr.mean(axis=(0, 2), keepdims=True)
    std = np.maximum(1e-4, X_tr.std(axis=(0, 2), keepdims=True))
    X_tr_gpu = torch.from_numpy(np.clip((X_tr - mean) / std, -5.0, 5.0)).to(device)
    y3_gpu = torch.from_numpy(y3).to(device)
    y7_gpu = torch.from_numpy(y7).to(device)
    X_live_gpu = torch.from_numpy(np.clip((X_live - mean) / std, -5.0, 5.0)).to(device)

    tmp_idx: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(tr_dates):
        tmp_idx[str(d)].append(i)
    day_batches = [np.asarray(ls, dtype=np.int64) for ls in tmp_idx.values() if len(ls) >= 50]

    def _fit_predict(cls, seeds=(42, 2026)):
        outs = []
        for sd in seeds:
            torch.manual_seed(sd)
            model = cls().to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            rng = np.random.default_rng(sd)
            model.train()
            for _ep in range(epochs):
                for k in rng.permutation(len(day_batches)):
                    bi = torch.from_numpy(day_batches[k]).to(device)
                    opt.zero_grad(set_to_none=True)
                    p3, p7 = model(X_tr_gpu[bi])
                    loss = 0.45 * _cs_rank_loss(p3, y3_gpu[bi]) + 0.55 * _cs_rank_loss(p7, y7_gpu[bi])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
            model.eval()
            with torch.no_grad():
                a, b = model(X_live_gpu)
                outs.append((0.5 * a + 0.5 * b).cpu().numpy())
        return _zscore(np.mean(outs, axis=0))

    z_tcn = _fit_predict(DualTCN, seeds=(42, 2026))
    z_alstm = _fit_predict(DualALSTM, seeds=(42, 2026))
    z_blend = _zscore(0.50 * z_tcn + 0.50 * z_alstm)

    scores: dict[str, dict[str, float]] = {}
    for iid, dt_s, px, vt, va, vb in zip(live_items, live_dates, live_prices, z_tcn, z_alstm, z_blend):
        scores[str(iid)] = {
            "as_of_date": str(dt_s),
            "last_price": round(float(px), 4),
            "tcn_z": round(float(vt), 4),
            "alstm_z": round(float(va), 4),
            "neural_blend_z": round(float(vb), 4),
        }

    payload = {
        "engine": "qlib_neural_dual_live_v1",
        "upstream": "vendor/qlib (tcn.py + pytorch_alstm.py, MIT)",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "as_of_date": as_of_date,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_samples": int(len(X_tr)),
        "items_scored": len(scores),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "scores": scores,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_live_neural_inference()
    print(json.dumps({k: v for k, v in res.items() if k != "scores"}, ensure_ascii=False, indent=2))
