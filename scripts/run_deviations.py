#!/usr/bin/env python3
"""Select unilateral candidates on validation, then report independent test gains."""
from dataclasses import asdict,replace
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
import argparse,json,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from powstudy.calibration import load_snapshot,empirical_path
from powstudy.learning import PPOSettings,load_actors,train_deviation
from powstudy.simulator import StudyConfig,run
from powstudy.experiments import summarize
from scripts.run_learning_study import SCENARIOS


def one_agent(task):
    profile,focal,snapshot,outroot,validation_paths,test_paths=task
    name=profile['name'];seed=profile['seed'];config=SCENARIOS[name]
    root=Path(outroot)/name/f'seed_{seed-900000:03d}'/f'agent_{focal}'
    root.mkdir(parents=True,exist_ok=True)
    if (root/'result.json').exists():return json.loads((root/'result.json').read_text())
    _,loads,splits,manifest=load_snapshot(snapshot);mean=float(loads[splits['calibration']].mean())
    actor=load_actors(profile['profile'])
    response=root/'rl_response'
    if not (response/'metadata.json').exists():
        train_deviation(config,loads[splits['calibration']],mean,profile['profile'],focal,
                        1000000+(seed-900000)*100+focal,response,updates=6)
    response_actor=load_actors(response)
    candidates=[dict(id='incumbent',kind=3,actor=actor,config=config),
                dict(id='rl_response',kind=3,actor=response_actor,config=config),
                dict(id='always_run',kind=0,actor=actor,config=config),
                dict(id='idle_exit',kind=4,actor=actor,config=config),
                dict(id='instant',kind=1,actor=actor,config=config)]
    for hours in (.25,1.,4.,24.):
        candidates.append(dict(id=f'threshold_{hours:g}h',kind=2,actor=actor,config=replace(config,threshold_hours=hours)))
    other_seed=900000+(seed-900000+1)%10
    cross=Path(profile['profile']).parents[1]/f'seed_{other_seed-900000:03d}'/'final'
    if cross.exists():
        alternate=load_actors(cross);weights=[a.copy() for a in actor]
        for j in range(6):weights[j][focal]=alternate[j][focal]
        candidates.append(dict(id='cross_seed',kind=3,actor=weights,config=config))
    def values(candidate,split,n):
        results=[]
        for path in range(n):
            salt=0 if split=='validation' else 10000
            demand_seed=1100000+(seed-900000)*1000+salt+path
            block_seed=1200000+(seed-900000)*1000+salt+path
            fees=empirical_path(loads[splits[split]],config.warmup_days+config.evaluation_days,demand_seed)
            kinds=[3]*5;kinds[focal]=candidate['kind']
            r=run(candidate['config'],fees,mean,block_seed,kinds,actor=candidate['actor'],stochastic=True)
            results.append(r['miners'][focal]['profit_btc_per_hour'])
        return np.asarray(results)
    scores=[]
    base=values(candidates[0],'validation',validation_paths)
    for c in candidates:
        v=base if c['id']=='incumbent' else values(c,'validation',validation_paths)
        scores.append(dict(candidate=c['id'],validation_profit=float(v.mean()),
                           validation_gain=float((v-base).mean())))
    best_index=max(range(len(scores)),key=lambda i:scores[i]['validation_profit'])
    choice=candidates[best_index]
    baseline=values(candidates[0],'test',test_paths)
    deviated=baseline if choice['id']=='incumbent' else values(choice,'test',test_paths)
    gains=deviated-baseline
    payload=dict(name=name,seed=seed,agent=focal,profile=profile['profile'],selected_candidate=choice['id'],
                 search_candidates=scores,validation_paths=validation_paths,test_paths=test_paths,
                 baseline_test_profit=float(baseline.mean()),deviated_test_profit=float(deviated.mean()),
                 test_gains=gains.tolist(),**summarize(gains),
                 response_training_updates=6,response_training_days=28,
                 interpretation='validation-selected restricted deviation; no full-space Nash certificate')
    (root/'result.json').write_text(json.dumps(payload,indent=2)+'\n')
    return payload


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--learning',default='results/learning_20261013')
    ap.add_argument('--snapshot',default='data/snapshots/coinmetrics_btc_20261013')
    ap.add_argument('--output',default='results/deviations_20261013');ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--validation-paths',type=int,default=2);ap.add_argument('--test-paths',type=int,default=5)
    ap.add_argument('--scenarios',default='high_spread1p5,transition_spread1p5,low_spread1p5,smooth_transition')
    args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    selected=json.loads((Path(args.learning)/'selected_profiles.json').read_text())
    allowed=set(args.scenarios.split(','))
    jobs=[(p,i,args.snapshot,out,args.validation_paths,args.test_paths) for p in selected if p['name'] in allowed for i in range(5)]
    print(json.dumps(dict(deviation_jobs=len(jobs),search='validation selected, independent test')),flush=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool,(out/'deviations.jsonl').open('w') as stream:
        fs={pool.submit(one_agent,j):j for j in jobs}
        for index,f in enumerate(as_completed(fs),1):
            j=fs[f]
            try:r=f.result()
            except Exception as e:r=dict(name=j[0]['name'],seed=j[0]['seed'],agent=j[1],error=repr(e))
            rows.append(r);stream.write(json.dumps(r)+'\n');stream.flush()
            print(json.dumps(dict(completed=index,total=len(jobs),name=r['name'],agent=r['agent'],
                                  selected=r.get('selected_candidate'),gain=r.get('mean'),error=r.get('error'))),flush=True)
    failed=sum('error' in r for r in rows)
    if failed:raise SystemExit(f'{failed} deviations failed; errors retained')


if __name__=='__main__':main()
