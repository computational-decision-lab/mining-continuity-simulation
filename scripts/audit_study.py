#!/usr/bin/env python3
"""Ledger, snapshot, equal-calendar, pairing, and saved-output replay audit."""
import argparse,csv,json,math,sys
from pathlib import Path
from hashlib import sha256
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from powstudy.simulator import StudyConfig,run,miner_parameters
from powstudy.calibration import load_snapshot


def audit(directory,snapshot,replays=12):
    directory=Path(directory)
    manifest=json.loads((directory/'manifest.json').read_text())
    for source,expected in manifest['sources'].items():
        p=directory/'source_snapshot'/source
        assert sha256(p.read_bytes()).hexdigest()==expected,(source,'frozen source hash')
        assert sha256(Path(source).read_bytes()).hexdigest()==expected,(source,'current source changed')
    _,loads,splits,data=load_snapshot(snapshot)
    assert data['normalized_sha256']==manifest['data_sha256']
    mean=float(loads[splits['calibration']].mean())
    records=[json.loads(line) for line in (directory/'runs.jsonl').read_text().splitlines()]
    assert len({r['run_id'] for r in records})==len(records)
    design=json.loads((directory/'design.json').read_text())
    assert len(records)==len(design)*manifest['replicates'], 'incomplete design'
    maxerrors={k:0. for k in ('fee_conservation_error','measurement_fee_conservation_error','smoothing_conservation_error','ledger_error')}
    for record in records:
        config=StudyConfig(**record['config']);s=record['summary']
        assert s['elapsed_hours']==config.evaluation_days*24
        for k in maxerrors:
            if k!='ledger_error' and s.get(k) is not None:
                maxerrors[k]=max(maxerrors[k],abs(s[k]))
                if config.endogenous_fees or k=='smoothing_conservation_error':assert abs(s[k])<1e-5,(record['run_id'],k,s[k])
        m=record['miners']
        assert abs(sum(x['hashrate']*x['unit_cost'] for x in m)-config.cost_ratio*(3.125+mean))<1e-10
        for x in m:
            error=x['subsidy_btc']+x['fee_receipts_btc']-x['cost_btc']-x['profit_btc']
            maxerrors['ledger_error']=max(maxerrors['ledger_error'],abs(error));assert abs(error)<1e-7
        assert abs(sum(x['profit_btc'] for x in m)-s['net_profit_btc'])<1e-7
        assert 0<=s['active_hashrate']<=1+1e-8
        assert 0<=s['zero_hashrate_share']<=1+1e-8
        if s['active_hhi'] is not None:assert .1999999<=s['active_hhi']<=1+1e-8
        else:assert s['active_hashrate']<1e-9
    # Four treatment cells share demand tapes and event random roots by replicate.
    cells={}
    for r in records:
        if r['family'].startswith('core_'):
            key=(r['config']['subsidy_s'],r['config']['cost_spread'],r['replicate'])
            cells.setdefault(key,[]).append(r)
    for key,rows in cells.items():
        assert len(rows)==4
        assert len({r['fee_path_sha256'] for r in rows})==1
        assert len({r['block_seed'] for r in rows})==1
    replayed=[]
    indices=np.linspace(0,len(records)-1,replays,dtype=int)
    kinds={'always':[0]*5,'idle':[4]*5,'instant':[1]*5,'amortized':[2]*5}
    for index in indices:
        r=records[int(index)];c=StudyConfig(**r['config'])
        if c.cost_order=='random':
            from dataclasses import replace
            c=replace(c,cost_permutation_seed=400000+r['replicate'])
        with np.load(directory/'trajectories'/(r['run_id']+'.npz')) as saved:
            fees=saved['fee_path'].copy();ledger=saved['ledger'].copy();trace=saved['trace'].copy()
        assert sha256(fees.tobytes()).hexdigest()==r['fee_path_sha256']
        subsidy=None
        if r['family']=='path_down_up':subsidy=np.repeat(np.array([1.,.5,.25,0.,.25,.5,1.])*3.125,40)
        actual=run(c,fees,mean,r['block_seed'],kinds[r['policy']],subsidy_path=subsidy)
        np.testing.assert_allclose(actual['ledger'],ledger,rtol=1e-11,atol=1e-7)
        np.testing.assert_allclose(actual['trace'],trace,rtol=1e-11,atol=1e-7)
        replayed.append(r['run_id'])
    payload=dict(status='passed',runs=len(records),settings=len(design),miner_ledgers=len(records)*5,
                 paired_four_cell_units=len(cells),maximum_absolute_errors=maxerrors,
                 replayed=replayed,interpretation='checks the reconstructed simulator; does not replicate the original missing code')
    (directory/'verification.json').write_text(json.dumps(payload,indent=2)+'\n')
    return payload


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('directory')
    ap.add_argument('--snapshot',default='data/snapshots/coinmetrics_btc_20261013')
    args=ap.parse_args();print(json.dumps(audit(args.directory,args.snapshot),indent=2))
