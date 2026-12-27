"""Offline model challenge. Run with python -m cs_quant.panel_challenge (PYTHONPATH=src)."""
from collections import defaultdict
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .panel_ml import (build_panel_matrix, load_real_kline_dataset, detect_ml_backends,
                       _fit_and_predict_models, panel_rank_score, FEATURE_NAMES)


def fit_challengers(x, y, dates, test, topk):
    from lightgbm import LGBMRanker
    order = np.argsort(dates, kind='stable')
    _, sizes = np.unique(dates[order], return_counts=True)
    grades = np.empty(len(y), dtype=int)
    start = 0
    for size in sizes:
        sl = slice(start, start + size)
        grades[sl] = ((rankdata(y[order[sl]]) - 1) * 5 / size).astype(int)
        start += size
    ranker = LGBMRanker(n_estimators=120, learning_rate=0.04, num_leaves=15,
                         lambdarank_truncation_level=topk+3, n_jobs=4, verbosity=-1, random_state=42)
    ranker.fit(x[order], grades, group=sizes)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    ridge.fit(x.astype(float), y)
    return {'daily_lambdarank': ranker.predict(test), 'panel_ridge': ridge.predict(test)}


def replay(signals, prices, topk=20, cash=100000., fee=.025, slip=.002, *, retain=False, return_scores=None):
    """Signal at close; next calendar day open only. Integer units, seven-day lock.
    Missing opens are no fills; missing marks carry forward. End NAV reserves exit costs.
    """
    initial = cash
    positions = {}
    curve = []
    bought = sold = missed = held = 0
    fees = slippage = gross_pnl = 0.
    basis = {}
    first = date.fromisoformat(min(signals)) + timedelta(days=1)
    last = date.fromisoformat(max(signals)) + timedelta(days=8)
    for ordinal in range(first.toordinal(), last.toordinal()+1):
        d = date.fromordinal(ordinal)
        bars = prices.get(d.isoformat(), {})
        prev = (d-timedelta(days=1)).isoformat()
        rebalance = prev in signals and (d-first).days % 7 == 0
        desired = signals[prev][:topk] if rebalance else []
        if return_scores is not None and rebalance:
            # Forecasts are gross arithmetic returns. An incumbent avoids the extra sell/buy leg.
            scores = return_scores[prev]
            factor = (1-slip)*(1-fee)/(1+slip)
            desired = sorted(scores, key=lambda k: (-(1+scores[k])*(1 if k in positions else factor), k))[:topk]
        keep = set(desired) & positions.keys() if (retain or return_scores is not None) and rebalance else set()
        held += len(keep)
        for k, (qty, unlock, mark) in list(positions.items()):
            op, close = bars.get(k, (0, 0))
            if k in keep:
                positions[k] = (qty, d+timedelta(days=7), close if close > 0 else mark)
                continue
            if d >= unlock and op > 0:
                fees += qty*op*(1-slip)*fee
                slippage += qty*op*slip
                gross_pnl += qty*(op-basis.pop(k))
                cash += qty * op * (1-slip) * (1-fee)
                del positions[k]
                sold += 1
            elif close > 0:
                positions[k] = (qty, unlock, close)
        if rebalance:
            budget = cash/max(1, topk-len(positions))
            for k in desired:
                if k in keep:
                    continue
                op, close = bars.get(k, (0, 0))
                if k in positions or not op > 0 or len(positions) >= topk:
                    missed += 1
                    continue
                unit = op*(1+slip)
                qty = int(min(cash, budget)/unit)
                if qty:
                    basis[k] = op
                    slippage += qty*op*slip
                    cash -= qty*unit
                    positions[k] = (qty, d+timedelta(days=7), close if close > 0 else op)
                    bought += 1
        curve.append(cash + sum(q*m*(1-slip)*(1-fee) for q, _, m in positions.values()))
    nav = np.r_[initial, curve]
    return dict(net_return=float(nav[-1]/initial-1), max_drawdown=float(np.min(nav/np.maximum.accumulate(nav)-1)), buys=bought, sells=sold, held=held, unavailable=missed, open_positions=len(positions), fees=float(fees), slippage=float(slippage), gross_pnl=float(gross_pnl))


def run():
    grouped, _ = load_real_kline_dataset()
    prices = defaultdict(dict)
    for item, records in grouped.items():
        for r in records:
            prices[r.date.isoformat()][item] = (r.open or 0, r.price)
    p = build_panel_matrix(grouped, horizon=7, include_live_tail=True)
    dates, x, end = p['dates'], p['X'], p['label_end_dates']
    days = np.unique(dates[p['has_label']]); days = days[days <= (date.fromisoformat(max(prices))-timedelta(days=8)).isoformat()]
    folds = np.array_split(days[int(.55*len(days)):], 3)
    signals = defaultdict(dict); daily_ic = defaultdict(list); fold_stats = []
    for fold in folds:
        train = (end != '') & (end < fold[0]); test = np.isin(dates, fold)
        y = p['fwd_ret'][train]; xt = x[test]; dt = dates[test]; ids = p['items'][test]
        models = fit_challengers(x[train], y, dates[train], xt, 20)
        base = _fit_and_predict_models(x[train], y, p['y_up'][train], xt, detect_ml_backends())
        models.update({k: panel_rank_score(v, base['preds_prob'][k]) for k,v in base['preds_reg'].items()})
        models['rev30'] = -xt[:, FEATURE_NAMES.index('dist_ma30')]
        labels = p['fwd_ret'][test]; known = p['has_label'][test]
        for name, score in models.items():
            for d in fold:
                m = dt == d
                idx = np.lexsort((ids[m], -score[m]))[:20]
                signals[name][d] = ids[m][idx].tolist()
                ok = m & known
                a,b = rankdata(score[ok]),rankdata(labels[ok]);
                if len(a)>2 and a.std()>0 and b.std()>0:
                    daily_ic[name].append(float(np.corrcoef(a,b)[0,1]))
        fold_stats.append(dict(first=str(fold[0]),last=str(fold[-1]),train_rows=int(train.sum()),max_label_end=str(max(end[train]))))
    return {'assumptions':{'capital':100000,'topk':20,'rebalance_days':7,'lock_days':7,'sell_fee':.025,'one_way_slippage':.002,'fill':'next calendar open proxy; no depth model'},'folds':fold_stats,'models':{k:dict(rank_ic=float(np.mean(daily_ic[k])),**replay(v,prices)) for k,v in signals.items()}}


if __name__ == '__main__':
    result = run()
    path = Path(__file__).resolve().parents[2]/'data'/'panel_account_challenge.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(result['models'])
