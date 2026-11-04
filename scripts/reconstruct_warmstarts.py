#!/usr/bin/env python3
"""Recover unsaved initial opponent-population members from frozen seeds.

This does not train extra responses or alter checkpoint selection. Recovered
members are labelled retrospective and checked against original clone logs.
"""
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from powstudy.calibration import load_snapshot,empirical_path
from powstudy.learning import ActorCritic,PPOSettings,clone_threshold,save_profile
from powstudy.simulator import run
from scripts.run_learning_study import SCENARIOS

def one(task):
    name,seed,root,snapshot,settings=task
    directory=Path(root)/name/f'seed_{seed-900000:03d}'
    out=directory/'warmstart_reconstructed'
    if (out/'metadata.json').exists():return dict(name=name,seed=seed,status='cached')
    _,loads,splits,manifest=load_snapshot(snapshot);mu=float(loads[splits['calibration']].mean())
    torch.set_num_threads(1);torch.manual_seed(seed)
    generator=torch.Generator().manual_seed(seed+77)
    models=[ActorCritic(settings.width) for _ in range(5)]
    config=SCENARIOS[name]
    training=replace(config,warmup_days=0,evaluation_days=settings.training_days)
    original=[json.loads(x) for x in (directory/'training.jsonl').read_text().splitlines()]
    logs=[]
    for i in range(5):
        fees=empirical_path(loads[splits['calibration']],settings.training_days,seed+100+i)
        trajectory=run(training,fees,mu,seed+200+i,[2]*5,focal=i,collect=True)['training']
        result=clone_threshold(models[i],trajectory,settings,generator)
        old=next(r for r in original if r['stage']=='clone' and r['agent']==i)
        for key in ('clone_loss','clone_accuracy','samples'):
            assert np.isclose(result[key],old[key],rtol=1e-8,atol=1e-9),(name,seed,i,key)
        logs.append(dict(agent=i,**result))
    save_profile(models,out,dict(kind='retrospectively_reconstructed_initial_population_member',
                                root_seed=seed,cloning_logs_match_original=True,
                                selected_for_final_evaluation=False,settings=settings.__dict__,
                                explanation='seed-based recovery only; no new response learning or test selection'))
    (out/'clone_verification.json').write_text(json.dumps(logs,indent=2)+'\n')
    return dict(name=name,seed=seed,status='reconstructed_and_clone_log_verified')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--learning',default='results/learning_20261013')
    ap.add_argument('--snapshot',default='data/snapshots/coinmetrics_btc_20261013');ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args();root=Path(a.learning)
    settings=PPOSettings(**json.loads((root/'settings.json').read_text())['settings'])
    jobs=[(n,s,root,a.snapshot,settings) for n in SCENARIOS for s in range(900000,900010)]
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(one,j) for j in jobs]
        for f in as_completed(futures):rows.append(f.result())
    (root/'warmstart_reconstruction.json').write_text(json.dumps(dict(status='passed',members=len(rows),records=rows),indent=2)+'\n')
    print(json.dumps(dict(status='passed',members=len(rows),selection_unchanged=True)))
