#!/usr/bin/env python3
"""Run all frozen fee-data-constrained scenarios; resume by immutable run ID."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from powstudy.calibration import load_snapshot
from powstudy.experiments import design,matched_fee_factors,execute_job


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='results/ce_final_20261013')
    parser.add_argument('--snapshot',default='data/snapshots/coinmetrics_btc_20261013')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--replicates',type=int,default=30)
    args=parser.parse_args()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    _,loads,splits,data=load_snapshot(args.snapshot)
    source_paths=[Path('powstudy/simulator.py'),Path('powstudy/calibration.py'),
                  Path('powstudy/experiments.py'),Path(__file__).relative_to(Path.cwd())]
    sources={str(p):sha256(p.read_bytes()).hexdigest() for p in source_paths}
    manifest_path=output/'manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if manifest['sources']!=sources:raise ValueError('Source changed; use a new output directory')
        matched=manifest['matched_reward_reference']
    else:
        matched=matched_fee_factors(loads[splits['calibration']],float(loads[splits['calibration']].mean()))
        manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),sources=sources,
                      data_sha256=data['normalized_sha256'],replicates=args.replicates,
                      experimental_unit='independent bootstrap demand and integrated-hazard path',
                      calibration='finite empirical daily fee support and dependence only',
                      costs='scenario assumptions, not measured mining costs',matched_reward_reference=matched)
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
        for p in source_paths:
            target=output/'source_snapshot'/p;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,target)
        (output/'design.json').write_text(json.dumps(design(),indent=2)+'\n')
    done=set()
    result_path=output/'runs.jsonl'
    if result_path.exists():
        done={json.loads(line)['run_id'] for line in result_path.read_text().splitlines() if line.strip()}
    jobs=[]
    for setting in design():
        for rep in range(args.replicates):
            job=dict(setting,replicate=rep,run_id=setting['config_id']+f'_r{rep:03d}')
            if job['run_id'] not in done:jobs.append(job)
    started=time.time();failures=0
    print(json.dumps(dict(settings=len(design()),total=len(design())*args.replicates,
                          pending=len(jobs),workers=args.workers)),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, result_path.open('a') as stream:
        futures={pool.submit(execute_job,j,args.snapshot,matched,output):j for j in jobs}
        for index,future in enumerate(as_completed(futures),1):
            job=futures[future]
            try:
                record=future.result()
                stream.write(json.dumps(record,separators=(',',':'))+'\n');stream.flush()
            except Exception as exc:
                failures+=1
                with (output/'failures.jsonl').open('a') as f:
                    f.write(json.dumps(dict(job=job,error=repr(exc)))+'\n')
            if index%100==0 or index==len(jobs):
                print(json.dumps(dict(completed=index,pending=len(jobs)-index,failures=failures,
                                      seconds=round(time.time()-started,1))),flush=True)
    if failures:raise SystemExit(f'{failures} failed runs retained')


if __name__=='__main__':main()
