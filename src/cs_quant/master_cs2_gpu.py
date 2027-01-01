"""直接基于上海交大 AAAI'24 `SJTU-DMTai/MASTER`（`vendor/MASTER/master.py`）改造的 CS2 GPU 模型。

运行环境：`D:\\PyTorch\\python.exe`（RTX 4060 Laptop GPU，严格与 `qlib_tcn_rank_gpu.py` /
`qlib_alstm_gpu.py` 共享完全相同的 3 折 Purged 切分与 `(dates, items)` 对齐索引！）。

架构亮点（原汁原味复用官方 `vendor/MASTER/master.py` 的 `Gate / PositionalEncoding / TAttention / SAttention / TemporalAttention`）：
  - `src`（11 个单品量价微观通道）：`r1, kmid, klen, ksft, ksft2, hl_pct, dm7, dm14, dm30, dm60, v7`
  - `gate_input`（**7 个真实因果 CS2 市场情绪与宽度引导通道**）：
    `mkt_ret_1d, mkt_adv_1d, mkt_adv_7d, mkt_above_ma30, mkt_crash_share_7d, mkt_surge_share_7d, mkt_vol_14d`
  - **市场状态动态门控（Feature Gate）**：由当日 CS2 全市场情绪自动重加权单品量价特征；
  - **双向注意力**：`TAttention` 提炼 30 日时序节奏 → `SAttention` 让当天全部 **701 个 CS2 饰品直接跨标的互相注意**！
  - **双头输出 + 排序损失**：`h3 + h7` 共享注意力主干，用可微 `IC + ListNet SoftMax` 损失训练，
    并自动与已落盘的 `Qlib TCN + ALSTM` 融合输出 **三架构神经委员会（TCN + ALSTM + MASTER）**！
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENDOR_MASTER = PROJECT_ROOT / "vendor" / "MASTER"
if str(VENDOR_MASTER) not in sys.path:
    sys.path.insert(0, str(VENDOR_MASTER))

from qlib_tcn_gpu import DATA_DIR, _load_kline_series, _rank_metrics
from qlib_tcn_rank_gpu import OOF_FILE as TCN_OOF_FILE, _cs_rank_loss

ALSTM_OOF_FILE = DATA_DIR / "qlib_alstm_gpu_oof.npz"
REPORT_FILE = DATA_DIR / "master_cs2_gpu_benchmark.json"
OOF_FILE = DATA_DIR / "master_cs2_gpu_oof.npz"


def _build_master_tensors(
    series_map: dict[str, dict[str, np.ndarray]],
    *,
    seq_len: int = 20,
) -> dict[str, Any]:
    """构造 MASTER 专用 `(N, seq_len, 18)` 时序张量（11 单品特征 + 7 市场情绪引导门控）。"""
    # 预计算全市场严格当日横截面统计（zero lookahead）
    dr1: dict[str, list[float]] = defaultdict(list)
    dr7: dict[str, list[float]] = defaultdict(list)
    ddm30: dict[str, list[float]] = defaultdict(list)
    dv14: dict[str, list[float]] = defaultdict(list)
    df3: dict[str, list[float]] = defaultdict(list)
    df7: dict[str, list[float]] = defaultdict(list)

    per_item: dict[str, dict[str, np.ndarray]] = {}
    eps = 1e-6

    for iid, d in series_map.items():
        ds = d["dates"]
        o, h, l, c = d["open"], d["high"], d["low"], d["close"]
        n = len(c)
        lp = np.log(c)
        r1 = np.zeros(n)
        r1[1:] = np.diff(lp)
        r7 = np.zeros(n)
        if n > 7:
            r7[7:] = lp[7:] - lp[:-7]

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
        v14 = np.zeros(n)
        for i in range(n):
            dm7[i] = c[i] / max(eps, _rm(cs, i, 7)) - 1.0
            dm14[i] = c[i] / max(eps, _rm(cs, i, 14)) - 1.0
            dm30[i] = c[i] / max(eps, _rm(cs, i, 30)) - 1.0
            dm60[i] = c[i] / max(eps, _rm(cs, i, 60)) - 1.0
            for w, out_v in ((7, v7), (14, v14)):
                lo = max(1, i - w + 1)
                cnt = i - lo + 1
                if cnt >= 2:
                    m1 = (cr[i + 1] - cr[lo]) / cnt
                    m2 = (cr2[i + 1] - cr2[lo]) / cnt
                    out_v[i] = np.sqrt(max(0.0, m2 - m1 * m1))
            dsi = str(ds[i])
            if i > 0:
                dr1[dsi].append(float(r1[i]))
            if i >= 7:
                dr7[dsi].append(float(r7[i]))
            if i >= 29:
                ddm30[dsi].append(float(dm30[i]))
            if i >= 14:
                dv14[dsi].append(float(v14[i]))
            if i < n - 3:
                df3[dsi].append(float(lp[i + 3] - lp[i]))
            if i < n - 7:
                df7[dsi].append(float(lp[i + 7] - lp[i]))

        per_item[iid] = {
            "dates": ds,
            "close": c,
            "lp": lp,
            "item_feats": np.stack([r1, kmid, klen, ksft, ksft2, hl_pct, dm7, dm14, dm30, dm60, v7], axis=1).astype(np.float32),
        }

    # 7 个严格因果市场情绪门控通道
    mkt_gate: dict[str, np.ndarray] = {}
    all_ds = set(dr1.keys()) | set(dr7.keys())
    for dsi in all_ds:
        r1s = dr1.get(dsi, [0.0])
        r7s = dr7.get(dsi, [0.0])
        d30s = ddm30.get(dsi, [0.0])
        v14s = dv14.get(dsi, [0.02])
        mkt_gate[dsi] = np.array(
            [
                float(np.mean(r1s)),
                float(np.mean([x > 0.0 for x in r1s])) - 0.5,
                float(np.mean([x > 0.0 for x in r7s])) - 0.5,
                float(np.mean([x > 0.0 for x in d30s])) - 0.5,
                float(np.mean([x < -0.08 for x in r7s])),
                float(np.mean([x > 0.08 for x in r7s])),
                float(np.mean(v14s)),
            ],
            dtype=np.float32,
        )

    mf3 = {ds: float(np.mean(vs)) for ds, vs in df3.items()}
    mf7 = {ds: float(np.mean(vs)) for ds, vs in df7.items()}

    seqs, y3_l, y7_l, y7r_l, d_l, e7_l, i_l, p_l = [], [], [], [], [], [], [], []
    zero_g = np.zeros(7, dtype=np.float32)

    # 与 qlib_tcn_rank_gpu.py 完全对齐 start_i=max(30, 29)=30 以保证 136,627 OOF 行对齐！
    for iid, info in per_item.items():
        ds = info["dates"]
        c = info["close"]
        lp = info["lp"]
        if_mat = info["item_feats"]
        n = len(c)
        g_mat = np.stack([mkt_gate.get(str(x), zero_g) for x in ds], axis=0)
        full = np.clip(np.nan_to_num(np.hstack([if_mat, g_mat]), nan=0.0, posinf=0.5, neginf=-0.5), -2.0, 2.0)

        for i in range(30, n - 7):
            dsi = str(ds[i])
            f3 = float(lp[i + 3] - lp[i])
            f7 = float(lp[i + 7] - lp[i])
            seqs.append(full[i - seq_len + 1 : i + 1, :])
            y3_l.append(f3 - mf3.get(dsi, 0.0))
            y7_l.append(f7 - mf7.get(dsi, 0.0))
            y7r_l.append(f7)
            d_l.append(dsi)
            e7_l.append(str(ds[i + 7]))
            i_l.append(iid)
            p_l.append(float(c[i]))

    return {
        "X": np.stack(seqs, axis=0),  # (N, seq_len, 18)
        "y3": np.asarray(y3_l, dtype=np.float32),
        "y7": np.asarray(y7_l, dtype=np.float32),
        "y7_raw": np.asarray(y7r_l, dtype=np.float32),
        "dates": np.asarray(d_l),
        "label_ends": np.asarray(e7_l),
        "items": np.asarray(i_l),
        "prices": np.asarray(p_l, dtype=np.float64),
    }


def run_master_cs2_gpu(*, n_folds: int = 3, epochs: int = 16, seq_len: int = 20) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from master import Gate, PositionalEncoding, SAttention, TAttention, TemporalAttention

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 直接复用官方 vendor/MASTER/master.py 的全部 5 个核心模块，扩展双周期 (h3+h7) 预测头
    class CS2MASTERDual(nn.Module):
        def __init__(self, d_feat: int = 11, d_gate: int = 7, d_model: int = 64, t_nhead: int = 4, s_nhead: int = 2, dropout: float = 0.25, beta: float = 2.0):
            super().__init__()
            self.d_feat = d_feat
            self.feature_gate = Gate(d_gate, d_feat, beta=beta)
            self.backbone = nn.Sequential(
                nn.Linear(d_feat, d_model),
                PositionalEncoding(d_model, max_len=64),
                TAttention(d_model=d_model, nhead=t_nhead, dropout=dropout),
                SAttention(d_model=d_model, nhead=s_nhead, dropout=dropout),
                TemporalAttention(d_model=d_model),
            )
            self.head3 = nn.Linear(d_model, 1)
            self.head7 = nn.Linear(d_model, 1)

        def forward(self, x):
            src = x[:, :, : self.d_feat]
            gate_in = x[:, -1, self.d_feat :]
            src = src * self.feature_gate(gate_in).unsqueeze(1)
            h = self.backbone(src)
            return self.head3(h).squeeze(-1), self.head7(h).squeeze(-1)

    series_map = _load_kline_series()
    pack = _build_master_tensors(series_map, seq_len=seq_len)
    X_all, y3, y7, y7_raw = pack["X"], pack["y3"], pack["y7"], pack["y7_raw"]
    dates, ends, items, prices = pack["dates"], pack["label_ends"], pack["items"], pack["prices"]
    uniq_dates = sorted(set(str(d) for d in dates))
    fold_len = max(20, len(uniq_dates) // (n_folds + 2))

    date_to_idx: dict[str, np.ndarray] = {}
    tmp: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(dates):
        tmp[str(d)].append(i)
    for d, ls in tmp.items():
        if len(ls) >= 50:
            date_to_idx[d] = np.asarray(ls, dtype=np.int64)

    oof_master, oof_idx = [], []
    for fi in range(n_folds):
        test_start = uniq_dates[len(uniq_dates) - (n_folds - fi) * fold_len]
        test_end = uniq_dates[min(len(uniq_dates) - 1, len(uniq_dates) - (n_folds - fi - 1) * fold_len - 1)]
        tr_dates = [d for d in uniq_dates if d < test_start and d in date_to_idx]
        if len(tr_dates) > 10:
            tr_dates = [d for d in tr_dates if str(ends[date_to_idx[d][0]]) < test_start]
        te_mask = (dates >= test_start) & (dates <= test_end)
        te_idx = np.where(te_mask)[0]
        if len(tr_dates) < 30 or len(te_idx) < 100:
            continue
        oof_idx.append(te_idx)

        tr_idx_all = np.concatenate([date_to_idx[d] for d in tr_dates])
        mean = X_all[tr_idx_all].mean(axis=(0, 1), keepdims=True)
        std = np.maximum(1e-4, X_all[tr_idx_all].std(axis=(0, 1), keepdims=True))
        X_gpu = torch.from_numpy(np.clip((X_all - mean) / std, -5.0, 5.0)).to(device)
        y3_gpu = torch.from_numpy(y3).to(device)
        y7_gpu = torch.from_numpy(y7).to(device)

        # MASTER 的 SAttention 需要同日全部标的作为一个完整 batch（测试同样按日喂入！）
        te_dates = sorted(set(str(d) for d in dates[te_idx]))
        te_pos_map = defaultdict(list)
        for loc_i, glob_i in enumerate(te_idx):
            te_pos_map[str(dates[glob_i])].append((loc_i, int(glob_i)))

        preds_seeds = []
        for sd in (42, 2026):
            torch.manual_seed(sd + fi * 29)
            model = CS2MASTERDual(d_feat=11, d_gate=7, d_model=64).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            rng = np.random.default_rng(sd + fi)
            model.train()
            for _ep in range(epochs):
                for k in rng.permutation(len(tr_dates)):
                    bi = torch.from_numpy(date_to_idx[tr_dates[k]]).to(device)
                    opt.zero_grad(set_to_none=True)
                    p3, p7 = model(X_gpu[bi])
                    loss = 0.45 * _cs_rank_loss(p3, y3_gpu[bi]) + 0.55 * _cs_rank_loss(p7, y7_gpu[bi])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()

            model.eval()
            out_te = np.zeros(len(te_idx), dtype=np.float32)
            with torch.no_grad():
                for d in te_dates:
                    pairs = te_pos_map[d]
                    locs = np.asarray([p[0] for p in pairs], dtype=np.int64)
                    globs = np.asarray([p[1] for p in pairs], dtype=np.int64)
                    a, b = model(X_gpu[torch.from_numpy(globs).to(device)])
                    out_te[locs] = (0.5 * a + 0.5 * b).cpu().numpy()
            preds_seeds.append(out_te)

        pm = np.mean(preds_seeds, axis=0)
        ds_te = dates[te_idx]
        z = np.zeros_like(pm)
        for d in np.unique(ds_te):
            m = ds_te == d
            sv = float(np.std(pm[m]))
            z[m] = (pm[m] - float(np.mean(pm[m]))) / sv if sv > 1e-8 else 0.0
        oof_master.append(z)
        del X_gpu, y3_gpu, y7_gpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    idx_all = np.concatenate(oof_idx)
    p_master = np.concatenate(oof_master)
    ds_all, y_all, px_all = dates[idx_all], y7_raw[idx_all], prices[idx_all]
    it_all = items[idx_all]

    metrics_all = {"master_aaai24": _rank_metrics(p_master, ds_all, y_all, px_all, 0.0)}
    metrics_liq = {"master_aaai24": _rank_metrics(p_master, ds_all, y_all, px_all, 20.0)}
    extra_save: dict[str, Any] = {}

    # 若 Qlib TCN & ALSTM OOF 存在，按 (date, item_id) 精确对齐计算神经三巨头融合！
    if TCN_OOF_FILE.exists() and ALSTM_OOF_FILE.exists():
        tcn = np.load(TCN_OOF_FILE, allow_pickle=True)
        als = np.load(ALSTM_OOF_FILE, allow_pickle=True)
        t_map = {(str(d), str(i)): float(v) for d, i, v in zip(tcn["dates"], tcn["items"], tcn["pred_dual"])}
        a_map = {(str(d), str(i)): float(v) for d, i, v in zip(als["dates"], als["items"], als["pred_alstm"])}
        t_arr = np.asarray([t_map.get((str(d), str(i)), np.nan) for d, i in zip(ds_all, it_all)])
        a_arr = np.asarray([a_map.get((str(d), str(i)), np.nan) for d, i in zip(ds_all, it_all)])
        ok = np.isfinite(t_arr) & np.isfinite(a_arr)
        if ok.sum() > 10000:
            raw_trio = np.where(ok, 0.25 * t_arr + 0.40 * a_arr + 0.35 * p_master, p_master)
            zt = np.zeros_like(raw_trio)
            for d in np.unique(ds_all):
                m = ds_all == d
                sv = float(np.std(raw_trio[m]))
                zt[m] = (raw_trio[m] - float(np.mean(raw_trio[m]))) / sv if sv > 1e-8 else 0.0
            metrics_all["neural_trio_tcn_alstm_master"] = _rank_metrics(zt, ds_all, y_all, px_all, 0.0)
            metrics_liq["neural_trio_tcn_alstm_master"] = _rank_metrics(zt, ds_all, y_all, px_all, 20.0)
            extra_save["pred_neural_trio"] = zt
            extra_save["trio_aligned_rows"] = int(ok.sum())

    np.savez_compressed(
        OOF_FILE,
        dates=ds_all,
        items=it_all,
        y_raw=y_all,
        prices=px_all,
        pred_master=p_master,
        **({k: v for k, v in extra_save.items() if isinstance(v, np.ndarray)}),
    )
    report = {
        "engine": "master_cs2_aaai24_gpu",
        "upstream": "vendor/MASTER/master.py (AAAI'24, SJTU-DMTai)",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seq_len": seq_len,
        "item_feats": 11,
        "market_gate_feats": 7,
        "oof_samples": int(len(idx_all)),
        "trio_aligned_rows": extra_save.get("trio_aligned_rows", 0),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "metrics_all_items": metrics_all,
        "metrics_liquid_ge20": metrics_liq,
    }
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_master_cs2_gpu(), ensure_ascii=False, indent=2))
