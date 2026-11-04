#!/usr/bin/env python3
"""Fair paired baseline comparisons; threshold parameters selected on validation."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from powstudy.calibration import load_snapshot,empirical_path
from powstudy.simulator import run
from scripts.run_learning_study import SCENARIOS


def control_one(task):
    profile,snapshot,paths=task
    name=profile['name'];seed=profile['seed'];config=SCENARIOS[name]
    _,loads,splits,manifest=load_snapshot(snapshot);mean=float(loads[splits['calibration']].mean())
    candidates=[]
    for operation in (.25,1.,4.,24.):
        for participation in (6.,24.,72.):
            candidates.append((f'threshold_{operation:g}h_{participation:g}h',
                               replace(config,threshold_hours=operation,participation_horizon_hours=participation)))
    validation=[]
    for label,c in candidates:
        values=[]
        for j in range(paths):
            fees=empirical_path(loads[splits['validation']],168,700000+seed*1000+j)
            r=run(c,fees,mean,800000+seed*1000+j,[2]*5)
            values.append(r['summary']['net_profit_btc_per_hour'])
        validation.append(dict(label=label,mean=float(np.mean(values))))
    best=max(range(len(validation)),key=lambda k:validation[k]['mean'])
    policies=[('always',config,[0]*5),('idle',config,[4]*5),('instant',config,[1]*5),
              ('default_threshold',config,[2]*5),('selected_threshold',candidates[best][1],[2]*5)]
    out=[]
    for label,c,kinds in policies:
        values=[]
        for j in range(paths):
            fees=empirical_path(loads[splits['test']],168,700000+seed*1000+j)
            r=run(c,fees,mean,800000+seed*1000+j,kinds)
            values.append(dict(path=j,summary=r['summary'],miners=r['miners']))
        out.append(dict(name=name,seed=seed,policy=label,values=values,
                        selected_threshold=candidates[best][0],validation_scores=validation))
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--learning',default='results/learning_20261013')
    ap.add_argument('--snapshot',default='data/snapshots/coinmetrics_btc_20261013')
    ap.add_argument('--workers',type=int,default=4);ap.add_argument('--paths',type=int,default=5)
    args=ap.parse_args();root=Path(args.learning);selected=json.loads((root/'selected_profiles.json').read_text())
    out=root/'controls.jsonl';done=set()
    if out.exists():
        done={(r['name'],r['seed']) for r in (json.loads(x) for x in out.read_text().splitlines() if x.strip())}
    jobs=[(p,args.snapshot,args.paths) for p in selected if (p['name'],p['seed']) not in done]
    with ProcessPoolExecutor(max_workers=args.workers) as pool,out.open('a') as stream:
        fs={pool.submit(control_one,j):j for j in jobs}
        for index,f in enumerate(as_completed(fs),1):
            result=f.result()
            for r in result:stream.write(json.dumps(r,separators=(',',':'))+'\n')
            stream.flush();print(json.dumps(dict(completed=index,total=len(jobs))),flush=True)
