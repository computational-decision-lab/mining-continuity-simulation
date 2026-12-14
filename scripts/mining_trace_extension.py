"""Retain and independently reconcile event traces for the headline and controls.

The simulator is unchanged. Existing headline paths must match exactly. The
extension is a diagnostic fixed before execution, not a new confirmatory test.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from powstudy.calibration import load_snapshot
from powstudy.simulator import StudyConfig, miner_parameters, run

BASE = ROOT / 'results/headline'
SNAPSHOT = ROOT / 'data/snapshots/coinmetrics_btc_20261013'


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def reconcile(events, config, parameters, result):
    """Vector arithmetic from retained rows, independent of kernel accumulators."""
    minute = events[events[:, 2] == 0]
    blocks = events[events[:, 2] == 1]
    retargets = events[events[:, 2] == 2]
    dt = config.decision_minutes / 10
    warm = config.warmup_days * 144
    warm_tick = config.warmup_days * 1440 // config.decision_minutes
    state = minute[:, 17:22].astype(np.uint8)
    assert len(state) == (config.warmup_days + config.evaluation_days)*1440//config.decision_minutes
    assert np.isin(state, [0, 1, 2]).all()
    active, ready = state == 2, state != 0
    previous = np.vstack((np.full((1,5),2), state[:-1]))
    costs = np.empty((len(state),5,7))
    costs[:,:,0] = dt * active * (parameters[:,0]*parameters[:,1])
    costs[:,:,1] = dt * parameters[:,2]
    costs[:,:,2] = dt * ready * parameters[:,3]
    costs[:,:,3] = dt * active * parameters[:,4]
    costs[:,:,4] = ((active & (previous != 2))*parameters[:,5]
                     + ((~active) & (previous == 2))*parameters[:,6])
    costs[:,:,5] = (ready & (previous == 0))*parameters[:,7]
    costs[:,:,6] = ((~ready) & (previous != 0))*parameters[:,8]
    measured = blocks[blocks[:,1] >= warm]
    ledger = np.zeros((5,9))
    for operator in range(5):
        won = measured[measured[:,16] == operator]
        ledger[operator,0] = won[:,15].sum()
        ledger[operator,1] = won[:,14].sum()
    ledger[:,2:] = costs[warm_tick:].sum(axis=0)
    np.testing.assert_allclose(ledger, result['ledger'], rtol=2e-10, atol=3e-6)
    h = active[warm_tick:] @ parameters[:,0]
    np.testing.assert_allclose(minute[warm_tick:,4], h, atol=1e-14)
    p = float(np.mean(h > 0))
    s = result['summary']
    np.testing.assert_allclose([h.mean(),1-p], [s['active_hashrate'],s['zero_hashrate_share']], atol=1e-9)
    if (h > 0).any():
        hh = ((active[warm_tick:][h>0]*parameters[:,0])/h[h>0,None])**2
        np.testing.assert_allclose(hh.sum(axis=1).mean(),s['active_hhi'],atol=1e-9)
    end = (config.warmup_days+config.evaluation_days)*144
    longest = float(np.diff(np.r_[warm, measured[:,1], end]).max()/6)
    np.testing.assert_allclose(longest,s['longest_no_block_hours'],atol=1e-8)
    assert len(measured) == s['blocks']
    if len(retargets):
        np.testing.assert_allclose(retargets[:,6],retargets[:,5]*np.clip(retargets[:,8]/config.retarget_blocks,.25,4),rtol=1e-12)
    if config.endogenous_fees:
        # Block fees grouped by decision row; row order disambiguates boundaries.
        tick_of_event = np.cumsum(events[:,2] == 0)
        service = np.bincount(tick_of_event[events[:,2]==1],weights=blocks[:,12],minlength=len(minute))[:len(minute)]
        expected = np.r_[0,minute[:-1,10]] + minute[:,11] - minute[:,13] - service
        np.testing.assert_allclose(expected,minute[:,10],rtol=2e-9,atol=1e-7)
    return dict(status='passed', minute_rows=len(minute), block_rows=len(blocks),
                retarget_rows=len(retargets), measured_blocks=len(measured),
                ledger_max_absolute_error=float(np.abs(ledger-result['ledger']).max()),
                longest_no_block_hours=longest), costs.sum(axis=2).T


def one(job, output):
    output = Path(output)
    ident = job['run_id']
    target = output/'records'/f'{ident}.json'
    if target.exists():
        return json.loads(target.read_text())
    _,loads,splits,_ = load_snapshot(SNAPSHOT)
    mean_fee = float(loads[splits['calibration']].mean())
    rep = job['replicate']
    base_path = next(r for r in BASE_ROWS if r['replicate']==rep)
    with np.load(BASE/'trajectories'/f"{base_path['run_id']}.npz") as saved:
        fees = saved['fee_path'].copy()
    config = StudyConfig(**job['config'])
    result = run(config,fees,mean_fee,300000+rep,[2]*5,collect_ledger=True)
    if job['source'] == 'headline':
        original = job['original']
        assert result['summary'] == original['summary'], ident
        assert result['miners'] == original['miners'], ident
        with np.load(BASE/'trajectories'/f'{ident}.npz') as saved:
            np.testing.assert_array_equal(result['trace'],saved['trace'])
            np.testing.assert_array_equal(result['ledger'],saved['ledger'])
    parameters = miner_parameters(config,mean_fee)
    verification,costs = reconcile(result['event_ledger'],config,parameters,result)
    arrays = output/'traces'/f'{ident}.npz'
    arrays.parent.mkdir(exist_ok=True)
    np.savez_compressed(arrays, event_columns=result['event_ledger'].T,
                        minute_operator_total_cost_btc=costs,
                        fee_path=fees, parameters=parameters,
                        daily_trace=result['trace'], operator_ledger=result['ledger'])
    row = dict(run_id=ident,replicate=rep,source=job['source'],config=asdict(config),
               demand_seed=100000+rep,block_seed=300000+rep,
               fee_path_sha256=sha256(fees.tobytes()).hexdigest(),
               summary=result['summary'],miners=result['miners'],verification=verification,
               arrays_sha256=sha256(arrays.read_bytes()).hexdigest(),arrays_bytes=arrays.stat().st_size)
    dump(target,row)
    return row


BASE_ROWS = [json.loads(x) for x in (BASE/'runs.jsonl').read_text().splitlines()]


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    jobs=[dict(run_id=r['run_id'],replicate=r['replicate'],config=r['config'],
               original=r,source='headline') for r in BASE_ROWS]
    for spread,order in [(3.,'descending'),(1.,'equal_size'),(3.,'equal_size'),(1.5,'ascending')]:
        cfg=replace(StudyConfig(),subsidy_s=.5,cost_spread=spread,cost_order=order)
        for rep in range(80):
            jobs.append(dict(run_id=f'control_{order}_spread{spread:g}_r{rep:03d}',
                replicate=rep,config=asdict(cfg),source='extension'))
    args.output.mkdir(parents=True,exist_ok=True)
    design=args.output/'design.json'
    if not design.exists():
        dump(design,dict(created_unix=time.time(),headline_runs=640,extension_runs=320,
             status='fixed_before_extension_execution',classification='post-hoc robustness diagnostic',
             jobs=[{k:v for k,v in j.items() if k!='original'} for j in jobs],
             baseline_sha256=sha256((BASE/'runs.jsonl').read_bytes()).hexdigest(),
             simulator_sha256=sha256((ROOT/'powstudy/simulator.py').read_bytes()).hexdigest(),
             event_schema='powstudy simulator event ledger 1.0; transposed columns in NPZ',
             costs='Each minute/operator total: flow plus realized transitions, including warmup; aggregate ledger excludes warmup'))
        for name in ['powstudy/simulator.py','powstudy/calibration.py','scripts/mining_trace_extension.py']:
            dst=args.output/'source_snapshot'/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/name,dst)
    if args.limit:jobs=jobs[:args.limit]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(one,j,args.output) for j in jobs]
        for f in as_completed(futures):
            rows.append(f.result())
            if len(rows)%20==0 or len(rows)==len(jobs):
                print(json.dumps(dict(completed=len(rows),total=len(jobs))),flush=True)
    if not args.limit:
        rows.sort(key=lambda x:x['run_id'])
        (args.output/'runs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        dump(args.output/'verification.json',dict(status='passed',runs=len(rows),
            exact_headline_reproductions=sum(r['source']=='headline' for r in rows),
            minute_rows=sum(r['verification']['minute_rows'] for r in rows),
            block_rows=sum(r['verification']['block_rows'] for r in rows),
            retarget_rows=sum(r['verification']['retarget_rows'] for r in rows),
            max_accounting_error=max(r['verification']['ledger_max_absolute_error'] for r in rows),
            bytes=sum(r['arrays_bytes'] for r in rows)))


if __name__=='__main__':main()
