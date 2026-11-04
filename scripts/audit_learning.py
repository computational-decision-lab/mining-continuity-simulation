#!/usr/bin/env python3
"""Audit selected profiles, accounting, chronological separation and exact replay."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from powstudy.calibration import load_snapshot, empirical_path
from powstudy.learning import load_actors
from powstudy.simulator import run
from scripts.run_learning_study import SCENARIOS

def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]

def audit(root,snapshot):
    root=Path(root);selected=read(root/'locked_test.jsonl');validation=read(root/'evaluations.jsonl')
    choices=json.loads((root/'selected_profiles.json').read_text())
    assert len(selected)==len(choices)==60 and len(validation)==420
    assert all('error' not in r for r in validation+selected)
    assert len({(r['name'],r['seed']) for r in selected})==60
    _,fees,splits,data=load_snapshot(snapshot);mu=float(fees[splits['calibration']].mean())
    for a,b in (('calibration','validation'),('validation','test')):
        assert int(np.max(splits[a]))<int(np.min(splits[b]))
    policies=[];maxerr=0.
    for c in choices:
        eligible=[r for r in validation if r['name']==c['name'] and r['seed']==c['seed']]
        assert len(eligible)==7
        score=lambda r:np.mean([v['summary']['net_profit_btc_per_hour'] for v in r['values']])
        assert abs(c['validation_score']-max(map(score,eligible)))<1e-12
        for r in eligible:
            load_actors(r['profile'])
            md=json.loads((Path(r['profile'])/'metadata.json').read_text())
            assert md['root_seed']==c['seed'] and md['config']==asdict(SCENARIOS[c['name']])
            policies.append(dict(profile=r['profile'],sha256=md['weights_sha256']))
    for r in selected:
        c=next(c for c in choices if (c['name'],c['seed'])==(r['name'],r['seed']))
        assert c['profile']==r['profile'] and len(r['values'])==5
        for value in r['values']:
            s=value['summary'];assert s['elapsed_hours']==3360
            for key in ('fee_conservation_error','measurement_fee_conservation_error','smoothing_conservation_error'):
                error=abs(s[key]);maxerr=max(maxerr,error);assert error<1e-5
            for m in value['miners']:
                assert abs(m['subsidy_btc']+m['fee_receipts_btc']-m['cost_btc']-m['profit_btc'])<1e-7
    replayed=[]
    for name in SCENARIOS:
        record=next(r for r in selected if r['name']==name and r['seed']==900000)
        seed=record['seed'];c=SCENARIOS[name]
        path=empirical_path(fees[splits['test']],168,700000+seed*1000)
        actual=run(c,path,mu,800000+seed*1000,[3]*5,actor=load_actors(record['profile']),stochastic=True)
        saved=record['values'][0]['summary']
        for metric in saved:
            a=actual['summary'][metric];b=saved[metric]
            if b is None:assert a is None
            else:assert np.isclose(a,b,rtol=1e-11,atol=1e-7),(name,metric)
        replayed.append(dict(name=name,seed=seed,path=0))
    sources={str(p):sha256(p.read_bytes()).hexdigest() for p in
             [Path('powstudy/simulator.py'),Path('powstudy/learning.py'),Path('powstudy/calibration.py'),
              Path('scripts/run_learning_study.py'),Path('scripts/run_deviations.py'),
              Path('scripts/evaluate_learning_controls.py')]}
    recovered=0
    for c in choices:
        directory=Path(c['profile']).parent/'warmstart_reconstructed'
        if not directory.exists():continue
        load_actors(directory)
        diagnostics=json.loads((directory/'clone_verification.json').read_text())
        originals=read(directory.parent/'training.jsonl')
        assert len(diagnostics)==5
        for d in diagnostics:
            original=next(o for o in originals if o['stage']=='clone' and o['agent']==d['agent'])
            for key in ('clone_loss','clone_accuracy','samples'):
                assert np.isclose(d[key],original[key],rtol=1e-8,atol=1e-9)
        recovered+=1
    assert recovered in (0,60), 'Partial reconstructed population archive'
    payload=dict(status='passed',training_roots=60,validation_records=420,validation_paths=2100,
                 locked_test_records=60,locked_test_paths=300,policies=policies,
                 data_sha256=data['normalized_sha256'],sources=sources,
                 maximum_accounting_error=maxerr,replayed=replayed,
                 checkpoint_note='six response-round checkpoints plus duplicate final; initial population members recovered retrospectively without changing selection',
                 warmstart_reconstruction=dict(status='passed' if recovered==60 else 'not_requested',members=recovered,
                                               retrospective=True,evaluation_selection_unchanged=True))
    (root/'verification.json').write_text(json.dumps(payload,indent=2)+'\n')
    return {k:v for k,v in payload.items() if k!='policies'}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--learning',default='results/learning_20261013')
    ap.add_argument('--snapshot',default='data/snapshots/coinmetrics_btc_20261013')
    args=ap.parse_args();print(json.dumps(audit(args.learning,args.snapshot),indent=2))
