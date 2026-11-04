#!/usr/bin/env python3
"""Check frozen opponents, selection, seed separation and response replay."""
import argparse,json,sys
from hashlib import sha256
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from powstudy.calibration import load_snapshot,empirical_path
from powstudy.simulator import run
from powstudy.learning import load_actors
from scripts.run_learning_study import SCENARIOS
from dataclasses import replace

def audit(learning,deviations,snapshot):
    root=Path(deviations);records=[json.loads(x) for x in (root/'deviations.jsonl').read_text().splitlines()]
    assert len(records)==200 and all('error' not in r for r in records)
    assert len({(r['name'],r['seed'],r['agent']) for r in records})==200
    profiles=json.loads((Path(learning)/'selected_profiles.json').read_text())
    lookup={(r['name'],r['seed']):r for r in profiles}
    for r in records:
        assert r['profile']==lookup[(r['name'],r['seed'])]['profile']
        chosen=max(r['search_candidates'],key=lambda c:c['validation_profit'])
        assert chosen['candidate']==r['selected_candidate']
        assert r['validation_paths']==2 and r['test_paths']==5 and len(r['test_gains'])==5
        assert abs(np.mean(r['test_gains'])-r['mean'])<1e-12
        assert abs(r['deviated_test_profit']-r['baseline_test_profit']-r['mean'])<1e-10
        response=root/r['name']/f"seed_{r['seed']-900000:03d}"/f"agent_{r['agent']}"/'rl_response'
        incumbent=load_actors(r['profile']);new=load_actors(response)
        for w,n in zip(incumbent,new):
            for i in range(5):
                if i!=r['agent']:np.testing.assert_array_equal(w[i],n[i])
    _,loads,splits,manifest=load_snapshot(snapshot);mean=float(loads[splits['calibration']].mean())
    replayed=[]
    for name in sorted({r['name'] for r in records}):
        r=next(r for r in records if r['name']==name and r['seed']==900000 and r['agent']==0)
        actor=load_actors(r['profile']);c=SCENARIOS[name];focal=r['agent'];choice=r['selected_candidate'];kind=3
        if choice=='rl_response':actor=load_actors(root/name/'seed_000'/'agent_0'/'rl_response')
        elif choice=='always_run':kind=0
        elif choice=='idle_exit':kind=4
        elif choice=='instant':kind=1
        elif choice.startswith('threshold_'):
            kind=2;c=replace(c,threshold_hours=float(choice.split('_')[1][:-1]))
        elif choice=='cross_seed':
            alternate=load_actors(Path(r['profile']).parents[1]/'seed_001'/'final')
            for j in range(6):actor[j][focal]=alternate[j][focal]
        gains=[]
        for path in range(5):
            dseed=1100000+10000+path;bseed=1200000+10000+path
            fees=empirical_path(loads[splits['test']],168,dseed)
            incumbent=run(SCENARIOS[name],fees,mean,bseed,[3]*5,actor=load_actors(r['profile']),stochastic=True)
            kinds=[3]*5;kinds[focal]=kind
            response=run(c,fees,mean,bseed,kinds,actor=actor,stochastic=True)
            gains.append(response['miners'][focal]['profit_btc_per_hour']-incumbent['miners'][focal]['profit_btc_per_hour'])
        np.testing.assert_allclose(gains,r['test_gains'],rtol=1e-11,atol=1e-8)
        replayed.append(dict(name=name,seed=900000,agent=0,paths=5))
    result=dict(status='passed',operator_searches=200,training_roots=40,test_pairs=1000,
                frozen_opponent_weight_checks=200,validation_only_selection=True,replayed=replayed,
                data_sha256=manifest['normalized_sha256'],
                interpretation='finite validation-selected response search; no full-space equilibrium certificate')
    (root/'verification.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--learning',default='results/learning_20261013')
    ap.add_argument('--deviations',default='results/deviations_20261013')
    ap.add_argument('--snapshot',default='data/snapshots/coinmetrics_btc_20261013')
    a=ap.parse_args();print(json.dumps(audit(a.learning,a.deviations,a.snapshot),indent=2))
