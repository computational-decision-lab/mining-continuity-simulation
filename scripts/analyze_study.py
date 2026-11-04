#!/usr/bin/env python3
"""One auditable result source for paper contrasts, numerical text and plots."""
import argparse,csv,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from powstudy.experiments import summarize,SUBSIDIES,SPREADS

METRICS=('net_profit_btc_per_hour','active_hashrate','active_hhi','zero_hashrate_share',
         'active_groups','mean_served_wait_hours','longest_no_block_hours','exit_count','entry_count',
         'gross_subsidy_btc','gross_fee_receipts_btc','eta_realized','expired_fees_btc')


def write_csv(path,rows):
    if not rows:return
    keys=list(rows[0])
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def analyze(directory):
    directory=Path(directory)
    verification=json.loads((directory/'verification.json').read_text());assert verification['status']=='passed'
    records=[json.loads(x) for x in (directory/'runs.jsonl').read_text().splitlines()]
    flat=[]
    for r in records:
        flat.append(dict(run_id=r['run_id'],config_id=r['config_id'],family=r['family'],policy=r['policy'],
                         split=r['split'],replicate=r['replicate'],**r['config'],**r['summary']))
    write_csv(directory/'runs_flat.csv',flat)
    groups=defaultdict(list)
    for r in records:groups[r['config_id']].append(r)
    summaries=[]
    for cid,rows in groups.items():
        base=dict(config_id=cid,family=rows[0]['family'],policy=rows[0]['policy'],split=rows[0]['split'],
                  **{k:rows[0]['config'][k] for k in ('subsidy_s','cost_spread','cost_order','cost_ratio',
                                                    'allow_timing','allow_exit','endogenous_fees','adjust_difficulty',
                                                    'smoothing_blocks','subsidy_floor_s','decision_minutes',
                                                    'switch_minutes','reentry_hours','expiry_days','rho',
                                                    'threshold_hours','participation_horizon_hours')})
        for metric in METRICS:
            summaries.append(dict(base,metric=metric,**summarize([r['summary'][metric] for r in rows])))
    write_csv(directory/'summary.csv',summaries)
    lookup={}
    for r in records:
        if r['family'].startswith('core_'):
            lookup[(r['config']['cost_spread'],r['config']['subsidy_s'],r['family'][-1],r['replicate'])]=r
    contrasts=[]
    for spread in SPREADS:
        for subsidy in SUBSIDIES:
            for metric in METRICS:
                for effect,weights in [('timing',{'B':1,'A':-1}),('exit',{'C':1,'A':-1}),
                                       ('interaction',{'D':1,'B':-1,'C':-1,'A':1}),('combined',{'D':1,'A':-1})]:
                    values=[]
                    for rep in range(30):
                        terms=[lookup[(spread,subsidy,world,rep)]['summary'][metric] for world in weights]
                        if all(v is not None for v in terms):values.append(sum(weights[w]*v for w,v in zip(weights,terms)))
                    contrasts.append(dict(cost_spread=spread,subsidy_s=subsidy,metric=metric,effect=effect,**summarize(values)))
    write_csv(directory/'contrasts.csv',contrasts)
    # All manuscript macros have a numerical source and configurable precision.
    main={(row['cost_spread'],row['subsidy_s'],row['metric']):row for row in summaries
          if row['family']=='core_D'}
    numbers={}
    for spread in SPREADS:
        for s in SUBSIDIES:
            for metric in ('active_hashrate','active_hhi','zero_hashrate_share','net_profit_btc_per_hour'):
                key=f'D_spread{spread}_s{s}_{metric}'
                numbers[key]=main[(spread,s,metric)]
    (directory/'paper_numbers.json').write_text(json.dumps(numbers,indent=2)+'\n')
    # Finite down/up path gaps use daily traces and last 20 days of each plateau.
    path_rows=[]
    for r in records:
        if r['family']!='path_down_up':continue
        with np.load(directory/'trajectories'/(r['run_id']+'.npz')) as data:trace=data['trace'].copy()
        for plateau,s in enumerate((1.,.5,.25,0.,.25,.5,1.)):
            window=trace[plateau*40+20:(plateau+1)*40]
            path_rows.append(dict(run_id=r['run_id'],replicate=r['replicate'],switch_minutes=r['config']['switch_minutes'],
                                  plateau=plateau,subsidy_s=s,active_hashrate=float(window[:,0].sum()/(20*144)),
                                  active_hhi=float(window[:,1].sum()/window[:,2].sum()) if window[:,2].sum() else None,
                                  blocks=float(window[:,3].mean())))
    write_csv(directory/'path_plateaus.csv',path_rows)
    selected=[]
    for s in (1.,.5,0.):
        for sp in SPREADS:
            selected.append(dict(subsidy_s=s,cost_spread=sp,
                                 **{metric:main[(sp,s,metric)]['mean'] for metric in
                                    ('active_hashrate','active_hhi','zero_hashrate_share','net_profit_btc_per_hour')}))
    return dict(runs=len(records),summary_rows=len(summaries),contrasts=len(contrasts),core_selected=selected)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('directory');args=ap.parse_args()
    print(json.dumps(analyze(args.directory),indent=2))
