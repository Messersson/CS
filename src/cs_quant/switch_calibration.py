"""Offline paired spread calibration; preserves the production engine."""
from collections import defaultdict
from datetime import date, timedelta
import json
from pathlib import Path
import numpy as np
from lightgbm import LGBMRegressor
from .execution_alpha import targets
from .panel_ml import build_panel_matrix, load_real_kline_dataset
from .panel_challenge import replay


def pairs(days, dates, ids, pred, actual):
    # Compare today's entrants to last week's displaced top picks; not actual fills.
    prev = {}; out = []
    for d in days:
        m = dates == d; keys = ids[m]; s = pred[m]; y = actual[m]
        ranking = np.lexsort((keys,-s)); current = set(keys[ranking[:20]])
        prior = prev.get((date.fromisoformat(d)-timedelta(days=7)).isoformat())
        prev[d] = current
        if prior is None: continue
        entrants = [j for j in ranking if keys[j] in current-prior]
        displaced = [j for j in ranking[::-1] if keys[j] in prior-current]
        for a,b in zip(entrants,displaced):
            if np.isfinite(y[a]) and np.isfinite(y[b]): out.append((s[a]-s[b],y[a]-y[b]))
    return np.asarray(out).reshape(-1,2)


def run():
    grouped,_=load_real_kline_dataset(); prices=defaultdict(dict)
    for k,rs in grouped.items():
        for r in rs: prices[r.date.isoformat()][k]=(r.open or 0,r.price)
    p=build_panel_matrix(grouped,horizon=7,include_live_tail=True)
    ds,ids,x=p['dates'],p['items'],p['X']; y,end=targets(prices,ds,ids,fee=0,slip=0)
    days=np.unique(ds[p['has_label']]); days=days[days<=(date.fromisoformat(max(prices))-timedelta(days=8)).isoformat()]
    folds=[]; signals={}; raw={}; calibrated={}
    for fold in np.array_split(days[int(.55*len(days)):],3):
        caldays=days[days < (date.fromisoformat(fold[0])-timedelta(days=8)).isoformat()][-42:]
        train=(end<caldays[0]) & np.isfinite(y); cm=np.isin(ds,caldays); tm=np.isin(ds,fold)
        reg=LGBMRegressor(n_estimators=160,num_leaves=23,learning_rate=.04,min_child_samples=80,reg_lambda=3,n_jobs=4,random_state=42,verbosity=-1)
        reg.fit(x[train],y[train]); pred=reg.predict(x[cm]); c=pairs(caldays,ds[cm],ids[cm],pred,y[cm]); a,b=c.T
        scale=float(np.clip(a@b/max(a@a,1e-12),0,3)); anchor=float(np.mean(pred))
        s=reg.predict(x[tm]); sc=anchor+scale*(s-anchor); t=pairs(fold,ds[tm],ids[tm],s,y[tm]); a,b=t.T
        folds.append(dict(start=str(fold[0]),end=str(fold[-1]),cal_pairs=len(c),test_pairs=len(t),scale=scale,raw_mae=float(np.mean(abs(a-b))),scaled_mae=float(np.mean(abs(scale*a-b)))))
        for d in fold:
            m=ds[tm]==d; k=ids[tm][m]; raw[d]=dict(zip(k,s[m])); calibrated[d]=dict(zip(k,sc[m])); signals[d]=k[np.lexsort((k,-s[m]))[:20]].tolist()
    return dict(folds=folds,raw=replay(signals,prices,return_scores=raw),calibrated=replay(signals,prices,return_scores=calibrated))


if __name__=='__main__':
    result=run(); path=Path(__file__).resolve().parents[2]/'data'/'switch_calibration.json'; path.write_text(json.dumps(result,indent=2),encoding='utf-8'); print(result)
