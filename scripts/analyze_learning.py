#!/usr/bin/env python3
"""Seed-level learning comparisons and validation-selected deviation diagnostics."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from powstudy.experiments import summarize

METRICS = ('net_profit_btc_per_hour', 'active_hashrate', 'active_hhi',
           'zero_hashrate_share', 'transition_count', 'mean_served_wait_hours')

def read(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]

def write(path, rows):
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def mean_metric(row, metric):
    values = [v['summary'][metric] for v in row['values']
              if v['summary'].get(metric) is not None]
    return float(np.mean(values)) if values else None

def analyze(root, deviations):
    root = Path(root)
    learned = read(root/'locked_test.jsonl')
    controls = read(root/'controls.jsonl')
    assert len(learned) == 60 and len(controls) == 300
    groups = defaultdict(list)
    lookup = {}
    for r in learned + controls:
        policy = r.get('policy', 'PPO')
        lookup[(r['name'], r['seed'], policy)] = r
        for metric in METRICS:
            groups[(r['name'], policy, metric)].append(mean_metric(r, metric))
    summary = [dict(name=n, policy=p, metric=m, **summarize(v))
               for (n,p,m),v in sorted(groups.items())]
    write(root/'summary.csv', summary)
    contrasts = []
    for name in sorted({r['name'] for r in learned}):
        for policy in ('always', 'idle', 'instant', 'default_threshold', 'selected_threshold'):
            for metric in METRICS:
                values = []
                for seed in range(900000, 900010):
                    a = mean_metric(lookup[(name, seed, 'PPO')], metric)
                    b = mean_metric(lookup[(name, seed, policy)], metric)
                    if a is not None and b is not None: values.append(a-b)
                contrasts.append(dict(name=name, contrast='PPO-'+policy,
                                      metric=metric, **summarize(values)))
    write(root/'contrasts.csv', contrasts)
    out = dict(experimental_unit='independent training-root bundle; five test paths averaged within root',
               training_roots=60, locked_paths=300, control_profiles=300,
               summary=summary, contrasts=contrasts)
    dpath = Path(deviations)/'deviations.jsonl'
    if dpath.exists():
        records = read(dpath)
        if len(records) == 200 and all('error' not in r for r in records):
            dsummary = []
            for name in sorted({r['name'] for r in records}):
                rows = [r for r in records if r['name']==name]
                root_means = [np.mean([r['mean'] for r in rows if r['seed']==seed])
                              for seed in range(900000,900010)]
                selected = defaultdict(int)
                for r in rows: selected[r['selected_candidate']] += 1
                dsummary.append(dict(name=name, agents_tested=len(rows),
                                     selected_candidates=dict(selected),
                                     positive_point_gains=sum(r['mean']>0 for r in rows),
                                     **summarize(root_means)))
            out['deviations'] = dsummary
            (Path(deviations)/'summary.json').write_text(json.dumps(dsummary,indent=2)+'\n')
    (root/'paper_numbers.json').write_text(json.dumps(out,indent=2)+'\n')
    return dict(training_roots=60, controls=300, deviations='deviations' in out,
                profit_contrasts=[r for r in contrasts if r['metric']=='net_profit_btc_per_hour'
                                 and r['contrast']=='PPO-selected_threshold'])

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--learning',default='results/learning_20261013')
    ap.add_argument('--deviations',default='results/deviations_20261013')
    args=ap.parse_args();print(json.dumps(analyze(args.learning,args.deviations),indent=2))
