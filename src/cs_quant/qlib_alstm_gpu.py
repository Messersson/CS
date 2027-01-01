"""直接迁移 Microsoft Qlib `ALSTMModel`（`vendor/qlib/qlib/contrib/model/pytorch_alstm.py`）至 CS2 GPU 排名任务。

运行环境：`D:\\PyTorch\\python.exe`（RTX 4060 CUDA，与 `qlib_tcn_rank_gpu.py` 共享完全相同的 14 通道与 3 折 Purged 切分，
确保样本外预测行 100% 对齐，直接测试 **Qlib TCN + Qlib ALSTM（Attention-GRU）神经双雄融合**！）。
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from qlib_tcn_gpu import DATA_DIR, _load_kline_series, _rank_metrics
from qlib_tcn_rank_gpu import OOF_FILE as TCN_OOF_FILE, _build_14ch_tensors, _cs_rank_loss

REPORT_FILE = DATA_DIR / "qlib_alstm_gpu_benchmark.json"
OOF_FILE = DATA_DIR / "qlib_alstm_gpu_oof.npz"


def run_qlib_alstm_gpu(*, n_folds: int = 3, epochs: int = 16) -> dict[str, Any]:
    import torch
    import torch.nn as nn

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 忠实移植自 vendor/qlib/qlib/contrib/model/pytorch_alstm.py :: ALSTMModel（MIT License）
    # 扩展为双周期 (h3 + h7) 共享注意力隐藏层输出头
    class DualHeadQlibALSTM(nn.Module):
        def __init__(self, d_feat: int = 14, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.25, rnn_type: str = "GRU"):
            super().__init__()
            klass = getattr(nn, rnn_type.upper())
            self.net = nn.Sequential(nn.Linear(d_feat, hidden_size), nn.Tanh())
            self.rnn = klass(
                input_size=hidden_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout,
            )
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
            # x: [batch, d_feat, seq_len] -> [batch, seq_len, d_feat]
            x = x.permute(0, 2, 1)
            rnn_out, _ = self.rnn(self.net(x))
            att = self.att_net(rnn_out)
            out_att = torch.sum(rnn_out * att, dim=1)
            feat = torch.cat((rnn_out[:, -1, :], out_att), dim=1)
            return self.head3(feat).squeeze(-1), self.head7(feat).squeeze(-1)

    series_map = _load_kline_series()
    pack = _build_14ch_tensors(series_map, seq_len=30)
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

    oof_dual, oof_idx = [], []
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
        mean = X_all[tr_idx_all].mean(axis=(0, 2), keepdims=True)
        std = np.maximum(1e-4, X_all[tr_idx_all].std(axis=(0, 2), keepdims=True))
        X_gpu = torch.from_numpy(np.clip((X_all - mean) / std, -5.0, 5.0)).to(device)
        y3_gpu = torch.from_numpy(y3).to(device)
        y7_gpu = torch.from_numpy(y7).to(device)

        preds_seeds = []
        for sd in (42, 2026):
            torch.manual_seed(sd + fi * 31)
            model = DualHeadQlibALSTM(d_feat=X_all.shape[1]).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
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
            with torch.no_grad():
                p_list = []
                for s in range(0, len(te_idx), 2048):
                    bi = torch.from_numpy(te_idx[s : s + 2048]).to(device)
                    a, b = model(X_gpu[bi])
                    p_list.append((0.5 * a + 0.5 * b).cpu().numpy())
                preds_seeds.append(np.concatenate(p_list))

        pm = np.mean(preds_seeds, axis=0)
        ds_te = dates[te_idx]
        z = np.zeros_like(pm)
        for d in np.unique(ds_te):
            m = ds_te == d
            sd_v = float(np.std(pm[m]))
            z[m] = (pm[m] - float(np.mean(pm[m]))) / sd_v if sd_v > 1e-8 else 0.0
        oof_dual.append(z)
        del X_gpu, y3_gpu, y7_gpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    idx_all = np.concatenate(oof_idx)
    p_alstm = np.concatenate(oof_dual)
    ds_all, y_all, px_all = dates[idx_all], y7_raw[idx_all], prices[idx_all]

    metrics_all = {"qlib_alstm_dual": _rank_metrics(p_alstm, ds_all, y_all, px_all, 0.0)}
    metrics_liq = {"qlib_alstm_dual": _rank_metrics(p_alstm, ds_all, y_all, px_all, 20.0)}

    # 若 Qlib TCN-Rank OOF 已存在，直接计算 TCN + ALSTM 神经双雄融合指标！
    if TCN_OOF_FILE.exists():
        tcn = np.load(TCN_OOF_FILE, allow_pickle=True)
        if len(tcn["pred_dual"]) == len(p_alstm):
            p_tcn = tcn["pred_dual"]
            p_blend = 0.50 * p_tcn + 0.50 * p_alstm
            # 按日重标准化
            zb = np.zeros_like(p_blend)
            for d in np.unique(ds_all):
                m = ds_all == d
                sd_v = float(np.std(p_blend[m]))
                zb[m] = (p_blend[m] - float(np.mean(p_blend[m]))) / sd_v if sd_v > 1e-8 else 0.0
            metrics_all["qlib_tcn_plus_alstm"] = _rank_metrics(zb, ds_all, y_all, px_all, 0.0)
            metrics_liq["qlib_tcn_plus_alstm"] = _rank_metrics(zb, ds_all, y_all, px_all, 20.0)
            np.savez_compressed(
                OOF_FILE,
                dates=ds_all,
                items=items[idx_all],
                y_raw=y_all,
                prices=px_all,
                pred_alstm=p_alstm,
                pred_neural_blend=zb,
            )
        else:
            np.savez_compressed(OOF_FILE, dates=ds_all, items=items[idx_all], y_raw=y_all, prices=px_all, pred_alstm=p_alstm)
    else:
        np.savez_compressed(OOF_FILE, dates=ds_all, items=items[idx_all], y_raw=y_all, prices=px_all, pred_alstm=p_alstm)

    report = {
        "engine": "qlib_alstm_dualhead_gpu",
        "upstream": "vendor/qlib/qlib/contrib/model/pytorch_alstm.py (MIT)",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "oof_samples": int(len(idx_all)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "metrics_all_items": metrics_all,
        "metrics_liquid_ge20": metrics_liq,
    }
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_qlib_alstm_gpu(), ensure_ascii=False, indent=2))
