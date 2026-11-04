#!/usr/bin/env python3
"""Targeted cost/size follow-up and reanalysis of archived later-fee paths.

Uses the unchanged simulator. The original 7,080 paths remain untouched.
The diagnostic scope is fixed before running the four additional settings;
later-fee paths have already been inspected and are not a new locked test.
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
from powstudy.experiments import configuration_id, execute_job, summarize
from powstudy.simulator import StudyConfig, run, miner_parameters

DEFAULT_OUTPUT = 'results/cost_robustness_review_20261013'
METRICS = ('active_hashrate', 'active_hhi', 'zero_hashrate_share',
           'net_profit_btc_per_hour', 'exit_count', 'entry_count')


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read_records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def extension_design():
    settings = []
    for spread, order in ((3., 'descending'), (3., 'random'),
                          (3., 'equal_size'), (1., 'equal_size')):
        config = StudyConfig(subsidy_s=.5, cost_spread=spread, cost_order=order)
        family = 'cost_robustness_review'
        settings.append(dict(config=asdict(config), family=family, policy='amortized',
                             split='calibration', kinds=[2]*5,
                             config_id=configuration_id(config, family, 'amortized', 'calibration')))
    return settings


def baseline_selection(baseline):
    records = [row for row in read_records(baseline/'runs.jsonl')
               if row['family'] in ('core_D', 'heldout')
               and row['config']['subsidy_s'] == .5]
    assert len(records) == 180
    assert all(row['config']['cost_spread'] in (1., 1.5, 3.) for row in records)
    return records


def execute(output, baseline, snapshot, workers):
    output.mkdir(parents=True, exist_ok=True)
    sources = [Path('powstudy/simulator.py'), Path('powstudy/calibration.py'),
               Path('powstudy/experiments.py'), Path('scripts/cost_robustness_review.py')]
    hashes = {str(path): digest(path) for path in sources}
    _, _, _, data = load_snapshot(snapshot)
    manifest_path = output/'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert manifest['sources'] == hashes, 'Source changed: use a new output directory'
        assert manifest['baseline_runs_sha256'] == digest(baseline/'runs.jsonl')
    else:
        manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), sources=hashes,
                        data_sha256=data['normalized_sha256'],
                        baseline_runs_sha256=digest(baseline/'runs.jsonl'), replicates=30,
                        settings=4, new_evaluations=120, baseline_paths_reanalyzed=180,
                        subsidy_s=.5, cost_normalization='fixed to calibration mean',
                        purpose='targeted diagnostic after inspecting baseline findings',
                        later_fee_role='reanalysis of existing held-out paths, no tuning',
                        hhi_missing='undefined on all-idle paths, never imputed',
                        random_order='one permutation per paired replicate, joint shock/assignment variation',
                        simulator_changed=False)
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
        (output/'design.json').write_text(json.dumps(extension_design(), indent=2)+'\n')
        for path in sources:
            destination = output/'source_snapshot'/path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        refs = [dict(run_id=row['run_id'], family=row['family'], split=row['split'],
                     cost_spread=row['config']['cost_spread'], replicate=row['replicate'])
                for row in baseline_selection(baseline)]
        (output/'baseline_references.json').write_text(json.dumps(refs, indent=2)+'\n')
    result_path = output/'runs.jsonl'
    done = {row['run_id'] for row in read_records(result_path)} if result_path.exists() else set()
    jobs = []
    for setting in extension_design():
        for rep in range(30):
            job = dict(setting, replicate=rep, run_id=setting['config_id']+f'_r{rep:03d}')
            if job['run_id'] not in done:
                jobs.append(job)
    print(json.dumps(dict(total=120, pending=len(jobs), workers=workers)), flush=True)
    failures = 0
    with ProcessPoolExecutor(max_workers=workers) as pool, result_path.open('a') as stream:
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
        raise RuntimeError(f'{failures} failures retained')


def audit(output, baseline, snapshot):
    manifest = json.loads((output/'manifest.json').read_text())
    for source, expected in manifest['sources'].items():
        assert digest(source) == expected
        assert digest(output/'source_snapshot'/source) == expected
    assert digest(baseline/'runs.jsonl') == manifest['baseline_runs_sha256']
    _, loads, splits, data = load_snapshot(snapshot)
    assert data['normalized_sha256'] == manifest['data_sha256']
    mean_fee = float(loads[splits['calibration']].mean())
    new = read_records(output/'runs.jsonl')
    expected_ids = {setting['config_id']+f'_r{rep:03d}'
                    for setting in extension_design() for rep in range(30)}
    assert len(new) == 120 and {row['run_id'] for row in new} == expected_ids
    original = baseline_selection(baseline)
    assert {r['run_id'] for r in original} == {
        r['run_id'] for r in json.loads((output/'baseline_references.json').read_text())}
    errors = dict(fee_conservation_error=0., measurement_fee_conservation_error=0.,
                  smoothing_conservation_error=0., ledger_error=0.)
    records = original+new
    for row in records:
        config = StudyConfig(**row['config'])
        assert config.evaluation_days == 140 and config.warmup_days == 28
        assert config.subsidy_s == .5 and config.cost_ratio == .8
        if config.cost_order == 'random':
            assert config.cost_permutation_seed == 400000+row['replicate']
        params = miner_parameters(config, mean_fee)
        assert abs(np.dot(params[:,0], params[:,1])-.8*(3.125+mean_fee)) < 1e-10
        assert abs(params[:,1].max()/params[:,1].min()-config.cost_spread) < 1e-10
        if config.cost_order == 'equal_size':
            np.testing.assert_array_equal(params[:,0], np.full(5, .2))
        elif config.cost_order == 'descending':
            assert np.all(np.diff(params[:,1]) < 0)
        summary = row['summary']
        assert summary['elapsed_hours'] == 3360
        assert 0 <= summary['active_hashrate'] <= 1+1e-8
        if summary['active_hhi'] is None:
            assert summary['active_hashrate'] == 0
            assert summary['zero_hashrate_share'] > 1-1e-8
        for name in errors:
            if name != 'ledger_error':
                errors[name] = max(errors[name], abs(summary[name]))
                assert abs(summary[name]) < 1e-5
        for i, operator in enumerate(row['miners']):
            discrepancy = abs(operator['subsidy_btc']+operator['fee_receipts_btc']
                              -operator['cost_btc']-operator['profit_btc'])
            assert abs(operator['unit_cost']-params[i,1]) < 1e-10
            errors['ledger_error'] = max(errors['ledger_error'], discrepancy)
            assert discrepancy < 1e-7
    # Every treatment within a fee split uses the same shock paths; chronological
    # environments themselves have distinct demand roots and are never paired.
    for split in ('calibration', 'test'):
        for rep in range(30):
            cells = [r for r in records if r['split']==split and r['replicate']==rep]
            assert len(cells) == (7 if split=='calibration' else 3)
            assert len({r['fee_path_sha256'] for r in cells}) == 1
            assert len({r['block_seed'] for r in cells}) == 1
    replayed = []
    sample = [r for r in records if r['replicate']==0]
    for row in sample:
        origin = output if row['family']=='cost_robustness_review' else baseline
        with np.load(origin/'trajectories'/(row['run_id']+'.npz')) as saved:
            fees = saved['fee_path'].copy()
            ledger, trace = saved['ledger'].copy(), saved['trace'].copy()
        assert sha256(fees.tobytes()).hexdigest()==row['fee_path_sha256']
        actual = run(StudyConfig(**row['config']), fees, mean_fee, row['block_seed'], [2]*5)
        np.testing.assert_allclose(actual['ledger'], ledger, rtol=1e-11, atol=1e-7)
        np.testing.assert_allclose(actual['trace'], trace, rtol=1e-11, atol=1e-7)
        replayed.append(row['run_id'])
    result = dict(status='passed', new_evaluations=120, new_settings=4,
                  original_paths_reanalyzed=180, total_records=300,
                  new_miner_ledgers=600, total_miner_ledgers=1500,
                  paired_split_path_bundles=60, replayed=replayed,
                  maximum_absolute_errors=errors, simulator_changed=False,
                  conditional_hhi_missing_not_imputed=True,
                  costs_not_refit_on_test=True)
    (output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(output, baseline):
    assert json.loads((output/'verification.json').read_text())['status']=='passed'
    records = baseline_selection(baseline)+read_records(output/'runs.jsonl')
    groups = {}
    for row in records:
        config = row['config']
        key = (row['split'], config['cost_spread'], config['cost_order'])
        groups.setdefault(key, {})[row['replicate']] = row
    summary = []
    for (split, spread, order), bundle in sorted(groups.items()):
        for metric in METRICS:
            values = [bundle[rep]['summary'][metric] for rep in range(30)]
            summary.append(dict(split=split, cost_spread=spread, cost_order=order,
                                metric=metric, paths_total=30,
                                paths_with_activity=sum(r['summary']['active_hhi'] is not None
                                                        for r in bundle.values()),
                                **summarize(values)))
    contrasts = []
    comparisons = [
        ('calibration', 'spread3_vs1_default', (3.,'ascending'), (1.,'ascending')),
        ('calibration', 'spread3_vs1_reverse', (3.,'descending'), (1.,'ascending')),
        ('calibration', 'spread3_vs1_random', (3.,'random'), (1.,'ascending')),
        ('calibration', 'spread3_vs1_equal_capacity', (3.,'equal_size'), (1.,'equal_size')),
        ('calibration', 'wide_reverse_vsdefault', (3.,'descending'), (3.,'ascending')),
        ('calibration', 'wide_random_vsdefault', (3.,'random'), (3.,'ascending')),
        ('test', 'spread3_vs1_laterfees', (3.,'ascending'), (1.,'ascending')),
        ('test', 'spread1p5_vs1_laterfees', (1.5,'ascending'), (1.,'ascending')),
    ]
    for split, label, treated, reference in comparisons:
        for metric in METRICS:
            values = []
            for rep in range(30):
                left = groups[(split,*treated)][rep]['summary'][metric]
                right = groups[(split,*reference)][rep]['summary'][metric]
                if left is not None and right is not None:
                    values.append(left-right)
            contrasts.append(dict(split=split, contrast=label, metric=metric,
                                  complete_pairs=len(values), paths_total=30,
                                  interpretation='HHI: complete active pairs only; capacity: all paths',
                                  **summarize(values)))
    write_csv(output/'summary.csv', summary)
    write_csv(output/'contrasts.csv', contrasts)
    report = dict(new_evaluations=120, archived_paths_reanalyzed=180,
                  later_fee_status='existing test paths, no new selection or parameter fitting',
                  conditional_hhi_counts=[dict(split=row['split'], spread=row['cost_spread'],
                                               order=row['cost_order'], n=row['n'])
                                          for row in summary if row['metric']=='active_hhi'])
    (output/'analysis_manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(manifest=report, summary=summary, contrasts=contrasts), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run','audit','analyze','all'))
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    parser.add_argument('--baseline', default='results/ce_final_20261013')
    parser.add_argument('--snapshot', default='data/snapshots/coinmetrics_btc_20261013')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    output, baseline = Path(args.output), Path(args.baseline)
    if args.mode in ('run','all'):
        execute(output, baseline, args.snapshot, args.workers)
    if args.mode in ('audit','all'):
        print(json.dumps(audit(output, baseline, args.snapshot), indent=2))
    if args.mode in ('analyze','all'):
        analyze(output, baseline)


if __name__=='__main__':
    main()
