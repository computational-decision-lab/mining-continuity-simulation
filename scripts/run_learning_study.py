#!/usr/bin/env python3
"""Train representative PPO profiles and select checkpoints on validation paths."""
import argparse,json,sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace,asdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from powstudy.calibration import load_snapshot,empirical_path
from powstudy.learning import PPOSettings,train_profile,load_actors
from powstudy.simulator import StudyConfig,run


SCENARIOS={
    'high_spread1p5':StudyConfig(subsidy_s=1.,cost_spread=1.5),
    'transition_spread1p5':StudyConfig(subsidy_s=.5,cost_spread=1.5),
    'low_spread1p5':StudyConfig(subsidy_s=.25,cost_spread=1.5),
    'transition_homogeneous':StudyConfig(subsidy_s=.5,cost_spread=1.),
    'transition_spread3':StudyConfig(subsidy_s=.5,cost_spread=3.),
    'smooth_transition':StudyConfig(subsidy_s=.5,cost_spread=1.5,smoothing_blocks=16),
}


def train_one(task):
    name,config,seed,snapshot,outroot,settings=task
    rows,loads,splits,manifest=load_snapshot(snapshot)
    mean=float(loads[splits['calibration']].mean())
    out=Path(outroot)/name/f'seed_{seed-900000:03d}'
    if (out/'final'/'metadata.json').exists() and (out/'training.jsonl').exists():
        return dict(name=name,seed=seed,path=str(out),status='exists')
    result=train_profile(config,loads[splits['calibration']],mean,seed,out,settings)
    return dict(name=name,seed=seed,path=str(out),status='trained',result=result)


def evaluate_profile(path,config,fees,mean,seed):
    actor=load_actors(path)
    r=run(config,fees,mean,seed,[3]*5,actor=actor,stochastic=True)
    return r


def eval_task(task):
    name,config,seed,profile,snapshot,split,paths=task
    rows,loads,splits,manifest=load_snapshot(snapshot)
    mean=float(loads[splits['calibration']].mean())
    values=[]
    for j in range(paths):
        fees=empirical_path(loads[splits[split]],config.warmup_days+config.evaluation_days,700000+seed*1000+j)
        r=evaluate_profile(profile,config,fees,mean,800000+seed*1000+j)
        values.append(dict(path=j,summary=r['summary'],miners=r['miners']))
    return dict(name=name,seed=seed,profile=str(profile),split=split,values=values)


def eval_wrap(j):
    name,c,seed,profile,snapshot,split,paths,round_name=j
    r=eval_task((name,c,seed,profile,snapshot,split,paths));r['round']=round_name;return r


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--snapshot',default='data/snapshots/coinmetrics_btc_20261013')
    ap.add_argument('--output',default='results/learning_20261013');ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--seeds',type=int,default=10);ap.add_argument('--paths',type=int,default=10)
    ap.add_argument('--rounds',type=int,default=4);ap.add_argument('--training-days',type=int,default=14)
    args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    settings=PPOSettings(training_days=args.training_days,response_rounds=args.rounds,clone_epochs=4)
    (out/'settings.json').write_text(json.dumps(dict(settings=asdict(settings),seeds=args.seeds,paths=args.paths),indent=2)+'\n')
    jobs=[(name,c,900000+i,args.snapshot,out,settings) for name,c in SCENARIOS.items() for i in range(args.seeds)]
    trainlog=out/'training_runs.jsonl';done={}
    if trainlog.exists():
        for line in trainlog.read_text().splitlines():
            if line.strip():
                x=json.loads(line);done[(x['name'],x['seed'])]=x
    pending=[j for j in jobs if (j[0],j[2]) not in done]
    print(json.dumps(dict(training_total=len(jobs),pending=len(pending),workers=args.workers)),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool,trainlog.open('a') as stream:
        fs={pool.submit(train_one,j):j for j in pending}
        for f in as_completed(fs):
            j=fs[f]
            try:x=f.result()
            except Exception as e:x=dict(name=j[0],seed=j[2],status='failed',error=repr(e))
            stream.write(json.dumps(x)+'\n');stream.flush();print(json.dumps(x),flush=True)
    # Evaluate every population round on validation paths, then test only the
    # best validation round for each training seed.
    evalpath=out/'evaluations.jsonl';evaldone=set()
    if evalpath.exists():
        evaldone={tuple((x['name'],x['seed'],x['round'],x['split'])) for x in (json.loads(z) for z in evalpath.read_text().splitlines() if z.strip())}
    evaljobs=[]
    for name,c in SCENARIOS.items():
        for seed in range(900000,900000+args.seeds):
            root=out/name/f'seed_{seed-900000:03d}'
            for round_dir in sorted(root.glob('round_*'))+[root/'final']:
                if not (round_dir/'metadata.json').exists():continue
                round_name=round_dir.name
                for split in ('validation',):
                    key=(name,seed,round_name,split)
                    if key not in evaldone:evaljobs.append((name,c,seed,round_dir,args.snapshot,split,args.paths,round_name))
    print(json.dumps(dict(evaluation_pending=len(evaljobs))),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool,evalpath.open('a') as stream:
        fs={pool.submit(eval_wrap,j):j for j in evaljobs}
        for f in as_completed(fs):
            j=fs[f]
            try:x=f.result()
            except Exception as e:x=dict(name=j[0],seed=j[2],round=j[7],split=j[5],status='failed',error=repr(e))
            stream.write(json.dumps(x,separators=(',',':'))+'\n');stream.flush()
            if len(evaljobs)>0 and sum(fut.done() for fut in fs)%20==0:
                print(json.dumps(dict(validation_completed=sum(fut.done() for fut in fs),total=len(evaljobs))),flush=True)
    # Select max validation mean total miner profit; test records for selected
    # profiles are retained as final locked estimates.
    records=[json.loads(z) for z in evalpath.read_text().splitlines() if z.strip()]
    selected={}
    for x in records:
        if x.get('split')!='validation' or 'values' not in x:continue
        score=float(np.mean([v['summary']['net_profit_btc_per_hour'] for v in x['values']]))
        key=(x['name'],x['seed'])
        if key not in selected or score>selected[key]['validation_score']:
            selected[key]=dict(name=x['name'],seed=x['seed'],round=x['round'],profile=x['profile'],validation_score=score)
    (out/'selected_profiles.json').write_text(json.dumps(list(selected.values()),indent=2)+'\n')
    test=[]
    testpath=out/'locked_test.jsonl'
    if testpath.exists():test=[json.loads(z) for z in testpath.read_text().splitlines() if z.strip()]
    completed={(x['name'],x['seed']) for x in test}
    finaljobs=[(x['name'],SCENARIOS[x['name']],x['seed'],x['profile'],args.snapshot,'test',args.paths,x['round'])
               for x in selected.values() if (x['name'],x['seed']) not in completed]
    with ProcessPoolExecutor(max_workers=args.workers) as pool,testpath.open('a') as stream:
        fs={pool.submit(eval_wrap,j):j for j in finaljobs}
        for f in as_completed(fs):
            x=f.result();x['selected_by_validation']=True
            test.append(x);stream.write(json.dumps(x,separators=(',',':'))+'\n');stream.flush()
    print(json.dumps(dict(selected=len(selected),locked_test=len(test))),flush=True)


if __name__=='__main__':main()
