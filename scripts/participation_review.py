#!/usr/bin/env python3
"""Review-requested 72-hour four-cell extension using the unchanged simulator.

This is a diagnostic follow-up to inspected baseline results, not a newly
preregistered confirmation. Original batches are never modified by this tool.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from powstudy.calibration import load_snapshot
from powstudy.experiments import WORLDS, configuration_id, execute_job, summarize
from powstudy.simulator import StudyConfig, miner_parameters, run

DEFAULT_OUTPUT = 'results/participation_review_20261013'
METRICS = ('active_hashrate', 'active_hhi', 'net_profit_btc_per_hour',
           'exit_count', 'entry_count', 'zero_hashrate_share')


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read_records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def extension_design():
    base = StudyConfig(subsidy_s=.5, cost_spread=1.5,
                       participation_horizon_hours=72.)
    settings = []
    for world, (timing, exits) in WORLDS.items():
        config = replace(base, allow_timing=timing, allow_exit=exits)
        family = 'participation_review_' + world
        settings.append(dict(config=asdict(config), family=family,
                             policy='amortized', split='calibration', kinds=[2]*5,
                             config_id=configuration_id(config, family, 'amortized', 'calibration')))
    return settings


def execute(output, baseline, snapshot, workers):
    output.mkdir(parents=True, exist_ok=True)
    sources = [Path('powstudy/simulator.py'), Path('powstudy/calibration.py'),
               Path('powstudy/experiments.py'), Path('scripts/participation_review.py')]
    hashes = {str(path): digest(path) for path in sources}
    _, _, _, data = load_snapshot(snapshot)
    manifest_path = output/'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert manifest['sources'] == hashes, 'Source changed: use a new output directory'
        assert manifest['baseline_runs_sha256'] == digest(baseline/'runs.jsonl')
    else:
        manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                        sources=hashes, data_sha256=data['normalized_sha256'],
                        baseline_runs_sha256=digest(baseline/'runs.jsonl'),
                        replicates=30, horizon_hours=72, subsidy_s=.5, cost_spread=1.5,
                        experimental_unit='paired independent demand/integrated-hazard path',
                        purpose='review-requested diagnostic after inspecting baseline results',
                        simulator_changed=False)
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
        (output/'design.json').write_text(json.dumps(extension_design(), indent=2)+'\n')
        for path in sources:
            destination = output/'source_snapshot'/path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
    results_path = output/'runs.jsonl'
    completed = {row['run_id'] for row in read_records(results_path)} if results_path.exists() else set()
    jobs = []
    for setting in extension_design():
        for replicate in range(30):
            job = dict(setting, replicate=replicate,
                       run_id=setting['config_id']+f'_r{replicate:03d}')
            if job['run_id'] not in completed:
                jobs.append(job)
    print(json.dumps(dict(total=120, pending=len(jobs), workers=workers)), flush=True)
    failures = 0
    with ProcessPoolExecutor(max_workers=workers) as pool, results_path.open('a') as stream:
        tasks = {pool.submit(execute_job, job, snapshot, {}, output): job for job in jobs}
        for index, task in enumerate(as_completed(tasks), 1):
            try:
                stream.write(json.dumps(task.result(), separators=(',', ':'))+'\n')
                stream.flush()
            except Exception as exc:
                failures += 1
                with (output/'failures.jsonl').open('a') as log:
                    log.write(json.dumps(dict(job=tasks[task], error=repr(exc)))+'\n')
            if index % 30 == 0 or index == len(jobs):
                print(json.dumps(dict(completed=index, failures=failures)), flush=True)
    if failures:
        raise RuntimeError(f'{failures} failed runs retained')


def audit(output, baseline, snapshot):
    manifest = json.loads((output/'manifest.json').read_text())
    for source, expected in manifest['sources'].items():
        assert digest(source) == expected, (source, 'current source changed')
        assert digest(output/'source_snapshot'/source) == expected
    assert digest(baseline/'runs.jsonl') == manifest['baseline_runs_sha256']
    _, loads, splits, data = load_snapshot(snapshot)
    assert data['normalized_sha256'] == manifest['data_sha256']
    mean = float(loads[splits['calibration']].mean())
    records = read_records(output/'runs.jsonl')
    assert len(records) == 120 and len({r['run_id'] for r in records}) == 120
    expected_ids = {s['config_id']+f'_r{rep:03d}'
                    for s in extension_design() for rep in range(30)}
    assert {r['run_id'] for r in records} == expected_ids
    cells = {(row['family'][-1], row['replicate']): row for row in records}
    errors = dict(fee_conservation_error=0., measurement_fee_conservation_error=0.,
                  smoothing_conservation_error=0., ledger_error=0.)
    for row in records:
        summary = row['summary']
        assert summary['elapsed_hours'] == 140*24
        for name in errors:
            if name == 'ledger_error':
                continue
            errors[name] = max(errors[name], abs(summary[name]))
            assert abs(summary[name]) < 1e-5
        for operator in row['miners']:
            discrepancy = abs(operator['subsidy_btc']+operator['fee_receipts_btc']
                              -operator['cost_btc']-operator['profit_btc'])
            errors['ledger_error'] = max(errors['ledger_error'], discrepancy)
            assert discrepancy < 1e-7
    for replicate in range(30):
        rows = [cells[(world, replicate)] for world in 'ABCD']
        assert len({row['fee_path_sha256'] for row in rows}) == 1
        assert len({row['block_seed'] for row in rows}) == 1
    original = [row for row in read_records(baseline/'runs.jsonl')
                if row['family'] == 'participation_horizon'
                and row['config']['subsidy_s'] == .5
                and row['config']['participation_horizon_hours'] == 72.]
    assert len(original) == 30
    for row in original:
        revised = cells[('D', row['replicate'])]
        assert row['config'] == revised['config']
        assert row['summary'] == revised['summary']
        assert row['miners'] == revised['miners']
        with np.load(baseline/'trajectories'/(row['run_id']+'.npz')) as old, \
             np.load(output/'trajectories'/(revised['run_id']+'.npz')) as new:
            for name in ('fee_path', 'trace', 'ledger'):
                np.testing.assert_array_equal(old[name], new[name])
    replayed = []
    for world in 'ABCD':
        row = cells[(world, 0)]
        with np.load(output/'trajectories'/(row['run_id']+'.npz')) as saved:
            fees = saved['fee_path'].copy()
            ledger, trace = saved['ledger'].copy(), saved['trace'].copy()
        actual = run(StudyConfig(**row['config']), fees, mean, row['block_seed'], [2]*5)
        np.testing.assert_allclose(actual['ledger'], ledger, rtol=1e-11, atol=1e-7)
        np.testing.assert_allclose(actual['trace'], trace, rtol=1e-11, atol=1e-7)
        replayed.append(row['run_id'])
    report = dict(status='passed', runs=120, new_scenarios=4, paired_four_cell_units=30,
                  miner_ledgers=600, exact_original_D_matches=30, replayed=replayed,
                  maximum_absolute_errors=errors, simulator_changed=False)
    (output/'verification.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(output, snapshot):
    assert json.loads((output/'verification.json').read_text())['status'] == 'passed'
    records = read_records(output/'runs.jsonl')
    cells = {(row['family'][-1], row['replicate']): row for row in records}
    summaries, contrasts = [], []
    for world in 'ABCD':
        for metric in METRICS:
            summaries.append(dict(world=world, metric=metric,
                                  **summarize([cells[(world, rep)]['summary'][metric]
                                               for rep in range(30)])))
    for effect, weights in [('timing', {'B':1, 'A':-1}),
                            ('exit', {'C':1, 'A':-1}),
                            ('interaction', {'D':1, 'B':-1, 'C':-1, 'A':1}),
                            ('combined', {'D':1, 'A':-1}),
                            ('withdrawal_given_waiting', {'D':1, 'B':-1})]:
        for metric in METRICS:
            values = []
            for rep in range(30):
                terms = [cells[(world, rep)]['summary'][metric] for world in weights]
                if all(term is not None for term in terms):
                    values.append(sum(weights[world]*value
                                      for world, value in zip(weights, terms)))
            contrasts.append(dict(effect=effect, metric=metric, **summarize(values)))
    write_csv(output/'summary.csv', summaries)
    write_csv(output/'contrasts.csv', contrasts)
    _, loads, splits, _ = load_snapshot(snapshot)
    mean_fee = float(loads[splits['calibration']].mean())
    config = StudyConfig()
    miners = miner_parameters(config, mean_fee)
    single_exit = miners[:, 8]/(6*miners[:, 3])
    round_trip = (miners[:, 7]+miners[:, 8])/(6*miners[:, 3])
    breakpoints = dict(units='physical hours', cost_spread=1.5,
                       single_exit_hours=single_exit.tolist(),
                       exit_and_reentry_hours=round_trip.tolist(),
                       actual_rule='horizon * current expected flow - current transition cost',
                       future_reentry_in_current_score=False,
                       initial_state='committed and running before warm-up',
                       terminal_readiness_value_in_current_score=False)
    (output/'threshold_breakpoints.json').write_text(json.dumps(breakpoints, indent=2)+'\n')
    print(json.dumps(dict(summary=summaries, contrasts=contrasts,
                          breakpoints=breakpoints), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'audit', 'analyze', 'all'))
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    parser.add_argument('--baseline', default='results/ce_final_20261013')
    parser.add_argument('--snapshot', default='data/snapshots/coinmetrics_btc_20261013')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    output, baseline = Path(args.output), Path(args.baseline)
    if args.mode in ('run', 'all'):
        execute(output, baseline, args.snapshot, args.workers)
    if args.mode in ('audit', 'all'):
        print(json.dumps(audit(output, baseline, args.snapshot), indent=2))
    if args.mode in ('analyze', 'all'):
        analyze(output, args.snapshot)


if __name__ == '__main__':
    main()
