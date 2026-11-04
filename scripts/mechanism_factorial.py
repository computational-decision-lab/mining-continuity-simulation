#!/usr/bin/env python3
"""Small paired cost-dispersion by feedback factorial using the frozen simulator."""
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
from powstudy.experiments import configuration_id, execute_job, summarize
from powstudy.simulator import StudyConfig, miner_parameters, run

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / 'results/ce_final_20261013'
SNAPSHOT = ROOT / 'data/snapshots/coinmetrics_btc_20261013'
DEFAULT_OUTPUT = ROOT / 'results/mechanism_factorial_20261028'
WORLDS = {
    'external_fixed': (False, False),
    'external_retarget': (False, True),
    'queue_fixed': (True, False),
    'queue_retarget': (True, True),
}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read_records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def design():
    settings = []
    for world, (endogenous_fees, adjust_difficulty) in WORLDS.items():
        for spread in (1.0, 3.0):
            config = replace(StudyConfig(), subsidy_s=.5, cost_spread=spread,
                             endogenous_fees=endogenous_fees,
                             adjust_difficulty=adjust_difficulty)
            family = 'mechanism_factorial'
            settings.append(dict(config=asdict(config), family=family,
                                 policy='amortized', split='calibration',
                                 kinds=[2]*5,
                                 config_id=configuration_id(config, family,
                                                            'amortized', 'calibration'),
                                 world=world))
    return settings


def run_jobs(output, workers, replicates):
    output.mkdir(parents=True, exist_ok=True)
    source_paths = [Path('powstudy/simulator.py'), Path('powstudy/calibration.py'),
                    Path('powstudy/experiments.py'), Path('scripts/mechanism_factorial.py')]
    sources = {str(p): digest(ROOT/p) for p in source_paths}
    _, _, _, data = load_snapshot(SNAPSHOT)
    manifest_path = output/'manifest.json'
    baseline_hash = digest(BASELINE/'runs.jsonl')
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert manifest['sources'] == sources, 'Sources changed; use a new output directory.'
        assert manifest['baseline_runs_sha256'] == baseline_hash
        assert manifest['data_sha256'] == data['normalized_sha256']
        assert manifest['replicates'] == replicates
    else:
        manifest = dict(
            created_utc=datetime.now(timezone.utc).isoformat(),
            sources=sources,
            baseline_runs_sha256=baseline_hash,
            data_sha256=data['normalized_sha256'],
            objective='Identify whether queue service and retargeting change the mean-preserving spread-three capacity contrast.',
            scenarios=design(), replicates=replicates,
            total_evaluations=len(design())*replicates,
            repeated_unit='paired demand, integrated-hazard, and winner seed by replicate',
            controls='half subsidy; default two-margin local threshold; fixed mean cost; 1x versus 3x spread',
            diagnostic='Post-hoc mechanism diagnostic; not a new confirmatory test.',
            hhi='Undefined on all-idle paths; paired HHI uses paths active in both treatments.')
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
        (output/'design.json').write_text(json.dumps(design(), indent=2)+'\n')
        for p in source_paths:
            dst = output/'source_snapshot'/p
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT/p, dst)
    result_path = output/'runs.jsonl'
    done = {r['run_id'] for r in read_records(result_path)} if result_path.exists() else set()
    jobs = []
    for setting in design():
        for rep in range(replicates):
            job = dict(setting, replicate=rep,
                       run_id=setting['config_id']+f'_r{rep:03d}')
            if job['run_id'] not in done:
                jobs.append(job)
    print(json.dumps(dict(total=len(design())*replicates,
                          pending=len(jobs), workers=workers)), flush=True)
    failures = 0
    with ProcessPoolExecutor(max_workers=workers) as pool, result_path.open('a') as stream:
        tasks = {pool.submit(execute_job, job, SNAPSHOT, {}, output): job for job in jobs}
        for index, future in enumerate(as_completed(tasks), 1):
            try:
                stream.write(json.dumps(future.result(), separators=(',', ':'))+'\n')
                stream.flush()
            except Exception as exc:
                failures += 1
                with (output/'failures.jsonl').open('a') as log:
                    log.write(json.dumps(dict(job=tasks[future], error=repr(exc)))+'\n')
            if index % 30 == 0 or index == len(jobs):
                print(json.dumps(dict(completed=index, failures=failures)), flush=True)
    if failures:
        raise RuntimeError(f'{failures} simulations failed; failures are retained.')


def path_stats(record, trace):
    measured = trace[record['config']['warmup_days']:]
    duration = record['summary']['elapsed_hours']*6
    active_time = float(measured[:, 2].sum())
    active_hhi = float(measured[:, 1].sum()/active_time) if active_time else None
    return dict(active_hashrate=float(measured[:, 0].sum()/duration),
                positive_share=float(active_time/duration),
                conditional_capacity=float(measured[:, 0].sum()/active_time) if active_time else None,
                zero_hashrate_share=float(1-active_time/duration),
                active_hhi=active_hhi,
                longest_no_block_hours=float(record['summary']['longest_no_block_hours']))


def bootstrap_mean(values, seed, repeats=5000):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), (repeats, len(values)))].mean(axis=1)
    return dict(n=len(values), mean=float(values.mean()),
                ci_low=float(np.quantile(draws, .025)),
                ci_high=float(np.quantile(draws, .975)))


def audit_and_summarize(output, replicates):
    records = read_records(output/'runs.jsonl')
    expected = {s['config_id']+f'_r{rep:03d}'
                for s in design() for rep in range(replicates)}
    assert len(records) == len(expected)
    assert {r['run_id'] for r in records} == expected
    by_key = {}
    cell_records = {(r['config']['endogenous_fees'], r['config']['adjust_difficulty'],
                     r['config']['cost_spread'], r['replicate']): r for r in records}
    _, loads, splits, data = load_snapshot(SNAPSHOT)
    mean_fee = float(loads[splits['calibration']].mean())
    for r in records:
        cfg = StudyConfig(**r['config'])
        miners = miner_parameters(cfg, mean_fee)
        assert abs(np.dot(miners[:, 0], miners[:, 1])-.8*(3.125+mean_fee)) < 1e-10
        assert abs(miners[:, 1].max()/miners[:, 1].min()-cfg.cost_spread) < 1e-10
        path = output/'trajectories'/(r['run_id']+'.npz')
        with np.load(path) as saved:
            trace, ledger = saved['trace'].copy(), saved['ledger'].copy()
            stats = path_stats(r, trace)
            np.testing.assert_allclose(stats['active_hashrate'], r['summary']['active_hashrate'], atol=1e-10)
            np.testing.assert_allclose(stats['zero_hashrate_share'], r['summary']['zero_hashrate_share'], atol=1e-10)
            if stats['active_hhi'] is None:
                assert r['summary']['active_hhi'] is None
            else:
                np.testing.assert_allclose(stats['active_hhi'], r['summary']['active_hhi'], atol=1e-10)
            assert abs(r['summary']['fee_conservation_error']) < 1e-5
            # The external-fee ablation intentionally bypasses the queue and
            # therefore has no measured queue-conservation residual.  Queue
            # worlds must satisfy both the full-window and measured-window
            # identities; the ablation records the latter as not applicable.
            measurement_error = r['summary']['measurement_fee_conservation_error']
            if cfg.endogenous_fees:
                assert measurement_error is not None
                assert abs(measurement_error) < 1e-5
            else:
                assert measurement_error is None
            for i, miner in enumerate(r['miners']):
                assert abs(miner['subsidy_btc']+miner['fee_receipts_btc']-
                           miner['cost_btc']-miner['profit_btc']) < 1e-7
            by_key[(cfg.endogenous_fees, cfg.adjust_difficulty,
                    cfg.cost_spread, r['replicate'])] = (r, stats, trace, ledger)

    # Independently replay one paired seed in every cell with the saved fee path.
    replays = []
    for endogenous, adjust in WORLDS.values():
        for spread in (1.0, 3.0):
            r = cell_records[(endogenous, adjust, spread, 0)]
            with np.load(output/'trajectories'/(r['run_id']+'.npz')) as saved:
                replay = run(StudyConfig(**r['config']), saved['fee_path'].copy(),
                             mean_fee, 300000, [2]*5)
                np.testing.assert_allclose(replay['trace'], saved['trace'], rtol=1e-11, atol=1e-7)
                np.testing.assert_allclose(replay['ledger'], saved['ledger'], rtol=1e-11, atol=1e-7)
            replays.append(r['run_id'])

    cell_rows, contrast_rows = [], []
    environment_order = list(WORLDS)
    for env_index, (world, (endogenous, adjust)) in enumerate(WORLDS.items()):
        stats_by_spread = {}
        for spread in (1.0, 3.0):
            rows = [by_key[(endogenous, adjust, spread, rep)] for rep in range(replicates)]
            path_values = [x[1] for x in rows]
            active = np.array([x['active_hashrate'] for x in path_values])
            positive = np.array([x['positive_share'] for x in path_values])
            hhi_values = [x['active_hhi'] for x in path_values if x['active_hhi'] is not None]
            pooled_h = sum(float(x[2][28:, 0].sum()) for x in rows)
            pooled_positive = sum(float(x[2][28:, 2].sum()) for x in rows)
            pooled_duration = replicates*140*144
            conditional_pool = pooled_h/pooled_positive if pooled_positive else None
            hhi_mean = float(np.mean(hhi_values)) if hhi_values else None
            row = dict(world=world, endogenous_fees=endogenous,
                       adjust_difficulty=adjust, cost_spread=spread,
                       n=replicates, active_hashrate_mean=float(active.mean()),
                       positive_activity_share=float(positive.mean()),
                       conditional_capacity_pooled=conditional_pool,
                       all_idle_share=float(1-positive.mean()),
                       active_hhi_mean=hhi_mean, active_hhi_n=len(hhi_values),
                       longest_no_block_mean=float(np.mean([x['longest_no_block_hours'] for x in path_values])))
            cell_rows.append(row)
            stats_by_spread[spread] = path_values
        for metric_index, metric in enumerate(('active_hashrate', 'positive_share',
                                               'conditional_capacity', 'zero_hashrate_share',
                                               'active_hhi', 'longest_no_block_hours')):
            left, right = stats_by_spread[1.0], stats_by_spread[3.0]
            valid = [i for i in range(replicates)
                     if left[i][metric] is not None and right[i][metric] is not None]
            differences = [right[i][metric]-left[i][metric] for i in valid]
            if not differences:
                estimate = dict(n=0, mean=None, ci_low=None, ci_high=None)
            else:
                estimate = bootstrap_mean(differences, 20261028+100*env_index+metric_index)
            contrast_rows.append(dict(world=world, metric=metric,
                                      contrast='spread3_minus_homogeneous', **estimate))

    write_csv(output/'cell_summary.csv', cell_rows)
    write_csv(output/'paired_spread_contrasts.csv', contrast_rows)
    report = dict(status='passed', evaluations=len(records), paired_replicates=replicates,
                  cells=len(design()), path_trace_checks=len(records),
                  independent_replays=replays,
                  cost_mean_and_ratio_checks=len(records),
                  pooled_extensive_intensive_identity=True,
                  scope='Saved-result, accounting, and replay audit; no claim about real-world miner behaviour.')
    (output/'verification.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--replicates', type=int, default=30)
    args = parser.parse_args()
    run_jobs(args.output, args.workers, args.replicates)
    report = audit_and_summarize(args.output, args.replicates)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
