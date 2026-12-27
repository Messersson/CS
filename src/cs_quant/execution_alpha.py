"""Offline execution-target experiment. No live model or account changes."""
from collections import defaultdict
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor
from scipy.stats import rankdata

from .panel_challenge import replay
from .panel_ml import build_panel_matrix, load_real_kline_dataset


def targets(prices, dates, items, fee=.025, slip=.002):
    """NaN means either required open was unavailable, not a zero-return trade."""
    windows = {}
    for s in set(dates):
        d = date.fromisoformat(s)
        windows[s] = tuple((d+timedelta(days=n)).isoformat() for n in (1,8))
    y = np.full(len(dates), np.nan)
    ends = []
    for i,(s,k) in enumerate(zip(dates,items)):
        a,b = windows[s]; ends.append(b)
        buy = prices.get(a,{}).get(k,(0,0))[0]; sell = prices.get(b,{}).get(k,(0,0))[0]
        if buy > 0 and sell > 0:
            y[i] = sell*(1-slip)*(1-fee)/(buy*(1+slip))-1
    return y,np.array(ends)


def run():
    grouped,_ = load_real_kline_dataset()
    prices = defaultdict(dict)
    for k,recs in grouped.items():
        for r in recs:
            prices[r.date.isoformat()][k] = (r.open or 0,r.price)
    p = build_panel_matrix(grouped,horizon=7,include_live_tail=True)
    ds,ids,x = p['dates'],p['items'],p['X']
    y,ends = targets(prices,ds,ids)
    days = np.unique(ds[p['has_label']]); days = days[days <= (date.fromisoformat(max(prices))-timedelta(days=8)).isoformat()]
    signals = defaultdict(dict); diagnostics = []; gross_scores = {}
    for fold in np.array_split(days[int(.55*len(days)):],3):
        train = (ends < fold[0]) & np.isfinite(y) & p['has_label'] & (p['label_end_dates'] < fold[0]); test = np.isin(ds,fold)
        dt,ii,actual = ds[test],ids[test],y[test]; record = {'first':str(fold[0]),'last':str(fold[-1]),'train':int(train.sum())}
        # Same feature matrix, hyperparameters and training rows for both targets.
        # Learn relative strength against that day's median; only mature training rows contribute.
        residual = y.copy()
        for day in np.unique(ds[train]):
            same = train & (ds == day)
            residual[same] -= np.median(y[same])
        for key,label in [('close_control',np.expm1(p['fwd_ret'])),('execution',y),('relative_huber',residual)]:
            model = LGBMRegressor(objective='huber' if key=='relative_huber' else 'regression',n_estimators=160,num_leaves=23,learning_rate=.04,min_child_samples=80,reg_lambda=3,n_jobs=4,random_state=42,verbosity=-1)
            model.fit(x[train],label[train]); score = model.predict(x[test]); ics=[]
            for day in fold:
                m = dt==day; s=score[m]; i=ii[m]; ret=actual[m]; ok=np.isfinite(ret)
                if ok.sum()>2 and np.std(s[ok]) and np.std(ret[ok]):
                    ics.append(float(np.corrcoef(rankdata(s[ok]),rankdata(ret[ok]))[0,1]))
                if key == 'execution':
                    gross_scores[day] = dict(zip(i, (1+s)*1.002/(.998*.975)-1))
                order=np.lexsort((i,-s))[:20]; signals[key][day]=i[order].tolist()
                threshold = (1.002/(.998*.975)-1) if key=='close_control' else 0.
                if key != 'relative_huber':  # Relative outperformance is not a net-profit forecast.
                    signals[key+'_gated'][day]=i[order[s[order]>threshold]].tolist()
                signals['cash'][day]=[]
            record[key+'_exec_ic']=float(np.mean(ics))
        diagnostics.append(record)
    return {'cost_switch':replay(signals['execution'],prices,return_scores=gross_scores),'folds':diagnostics,'models':{k:replay(v,prices) for k,v in signals.items()},'retain':{k:replay(v,prices,retain=True) for k,v in signals.items()},'gating':'positive predicted net; same 20 slots, unused slots in cash'}


if __name__=='__main__':
    result=run(); path=Path(__file__).resolve().parents[2]/'data'/'execution_switch.json'
    path.write_text(json.dumps(result,indent=2),encoding='utf-8'); print(result)
