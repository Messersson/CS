"""Frozen hourly ablation: identical rows, net targets, costs, weekly entry rule."""
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
import json
import numpy as np
from lightgbm import LGBMRegressor
from .execution_alpha import targets
from .panel_ml import load_real_kline_dataset, build_panel_matrix, FEATURE_NAMES
from .panel_challenge import replay


def run():
    g,_=load_real_kline_dataset(); prices=defaultdict(dict); covered=set()
    for k,rs in g.items():
        for r in rs:
            d=r.date.isoformat(); prices[d][k]=(r.open or 0,r.price)
            if r.active_hours and all(getattr(r,f,None) is not None for f in ('intraday_rv','intraday_jump','dip_recovery','twap')): covered.add((d,k))
    p=build_panel_matrix(g,horizon=7,include_live_tail=True); ds,ids=p['dates'],p['items']; x=p['X'].copy()
    good=np.array([(d,k) in covered for d,k in zip(ds,ids)]); y,end=targets(prices,ds,ids)
    micro=np.isin(FEATURE_NAMES,['active_hours','intraday_rv','intraday_jump','dip_recovery','twap_dev']); assert micro.sum()==5
    x[np.ix_(~good,micro)]=np.nan
    days=np.unique(ds[p['has_label']]); days=days[days<=(date.fromisoformat(max(prices))-timedelta(days=8)).isoformat()]; sig={'daily':{},'daily_hourly':{}}; folds=[]
    for fold in np.array_split(days[int(.55*len(days)):],3):
        train=np.isfinite(y)&(end<fold[0]); test=np.isin(ds,fold); dt=ds[test]; it=ids[test]
        folds.append(dict(first=str(fold[0]),last=str(fold[-1]),train_hourly=int(sum(train&good)),test_hourly=int(sum(test&good))))
        for name,cols in [('daily',~micro),('daily_hourly',np.ones_like(micro))]:
            model=LGBMRegressor(n_estimators=160,num_leaves=23,learning_rate=.04,min_child_samples=80,reg_lambda=3,n_jobs=4,random_state=42,verbosity=-1)
            model.fit(x[train][:,cols],y[train]); pred=model.predict(x[test][:,cols]);
            for d in fold:
                m=dt==d; s=pred[m]; k=it[m]; idx=np.lexsort((k,-s))[:20]; sig[name][d]=k[idx[s[idx]>0]].tolist()
    return dict(folds=folds,policy='positive predicted net, 20 equal slots, retain incumbents, full universe, missing hourly fields NaN',results={k:replay(v,prices,retain=True) for k,v in sig.items()})

if __name__=='__main__':
    result=run(); (Path(__file__).resolve().parents[2]/'data'/'hourly_ablation.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(result)
