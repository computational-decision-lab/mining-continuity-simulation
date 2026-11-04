#!/usr/bin/env python3
"""Verify provenance, paired calendars and cashflows, then replay saved policies."""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reference_model.environment import DemandTape, Environment, WorldConfig, make_miners
from reference_model.experiments import derive_seed, rollout
from reference_model.policies import ConstantPolicy, QPolicy, ThresholdPolicy


def csv_rows(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def close(lhs, rhs):
    return math.isclose(float(lhs), float(rhs), rel_tol=1e-10, abs_tol=1e-9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    folder = args.results
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    config = json.loads((folder/'config.json').read_text(encoding='utf-8'))
    errors = []

    def check(condition, message):
        if not condition:
            errors.append(message)

    check(manifest['status'] == 'complete_synthetic_reference_only', 'Incomplete runner status')
    check(manifest['failure_count'] == 0, 'Failures are present')
    check(not manifest['empirical_calibration'], 'Unexpected empirical-calibration claim')
    for name, expected in manifest['artifacts_sha256'].items():
        path = folder/name
        check(path.is_file() and sha256(path.read_bytes()).hexdigest() == expected, f'Artifact hash: {name}')
    for name, expected in manifest['source_files'].items():
        path = folder/'source_snapshot'/name
        check(path.is_file() and sha256(path.read_bytes()).hexdigest() == expected, f'Source hash: {name}')
        current = ROOT/name
        check(current.is_file() and sha256(current.read_bytes()).hexdigest() == expected,
              f'Workspace code changed; replay from frozen snapshot instead: {name}')

    records = csv_rows(folder/'network_results.csv')
    miners = csv_rows(folder/'miner_results.csv')
    costs = ('variable_cost', 'common_fixed_cost', 'ready_fixed_cost', 'running_fixed_cost',
             'switching_cost', 'entry_cost', 'exit_cost')
    by_run, bundles = defaultdict(list), defaultdict(list)
    for row in miners:
        by_run[row['run_id']].append(row)
        cash = float(row['gross_subsidy'])+float(row['gross_fees'])-sum(float(row[k]) for k in costs)
        check(close(cash, row['net_profit']), f'Miner cashflow: {row["run_id"]}/{row["miner_id"]}')
    for row in records:
        run = row['run_id']
        cash = float(row['gross_subsidy'])+float(row['gross_fees'])-sum(float(row[k]) for k in costs)
        check(close(cash, row['net_profit']), f'Network cashflow: {run}')
        check(close(float(row['net_profit'])/float(row['elapsed_hours']), row['net_profit_per_hour']),
              f'Profit time conversion: {run}')
        check(len(by_run[run]) == 5, f'Missing miner ledger: {run}')
        check(close(sum(float(r['net_profit']) for r in by_run[run]), row['net_profit']), f'Miner aggregation: {run}')
        weighted = sum(float(r['hashrate'])*float(r['unit_cost']) for r in by_run[run])
        check(close(weighted, config['mean_unit_cost']), f'Mean cost: {run}')
        if row['endogenous_fees'] == 'True':
            check(close(row['fee_conservation_error'], 0), f'Fee conservation: {run}')
            check(int(row['arrived_transactions']) == int(row['included_transactions'])+int(row['final_queue_size']),
                  f'Transaction conservation: {run}')
        if float(row['zero_hashrate_duration']) == float(row['elapsed_time']):
            check(row['active_hashrate_hhi'] == '' and int(row['blocks']) == 0, f'Zero-H classification: {run}')
        if int(row['blocks']) == 0:
            check(row['production_hhi'] == '' and row['mean_block_time'] == '', f'No-block missing statistics: {run}')
        bundles[(row['economic_id'], row['bundle_id'], row['evaluation_path'])].append(row)
    check(len({r['run_id'] for r in records}) == len(records), 'Duplicate run identifiers')
    check(len(records) == manifest['evaluation_runs'], 'Evaluation row count')
    check(len(miners) == 5*len(records), 'Miner row count')
    for key, rows in bundles.items():
        check(len(rows) == 8, f'Missing comparison cell: {key}')
        for field in ('elapsed_time', 'shock_seed', 'data_snapshot', 'evaluation_root_seed'):
            check(len({r[field] for r in rows}) == 1, f'Unpaired {field}: {key}')
        for row in rows:
            for kind in ('always_run', 'always_stop'):
                candidates = [r for r in rows if r['strategy'] == kind and
                              r['endogenous_fees'] == row['endogenous_fees']]
                check(len(candidates) == 1, f'Missing {kind} baseline: {key}')
                if candidates:
                    expected = float(row['net_profit_per_hour'])-float(candidates[0]['net_profit_per_hour'])
                    check(close(expected, row[f'profit_difference_vs_{kind}']), f'Baseline difference: {row["run_id"]}')
    registry = csv_rows(folder/'shock_registry.csv')
    train = {r['shock_seed'] for r in registry if r['split'] == 'train'}
    test = {r['shock_seed'] for r in registry if r['split'] == 'test'}
    check(not train & test, 'Training/test demand overlap')

    replayed = []
    if not errors:
        for subsidy in (min(config['subsidy_levels']), max(config['subsidy_levels'])):
            for cell in 'ABCD':
                row = next(r for r in records if float(r['subsidy_s']) == subsidy and r['cell'] == cell)
                cfg = replace(WorldConfig(**config['world']), subsidy_s=subsidy, feedback=cell in 'CD')
                miners_config = make_miners(config['mean_unit_cost'], float(row['cost_spread']))
                if row['strategy'] == 'tabular_q':
                    snapshot = json.loads((folder/'policies'/f'{row["policy_id"]}.json').read_text(encoding='utf-8'))
                    policies = []
                    for miner, saved in zip(miners_config, snapshot['agents']):
                        policy = QPolicy(miner, cfg, seed=0, training=False)
                        policy.beta = saved['beta']
                        policy.q = {(tuple(e['state']), e['action']): e['value'] for e in saved['entries']}
                        policy.visits = {(tuple(e['state']), e['action']): e['visits'] for e in saved['entries']}
                        policy.fallback.amortization_horizon = saved['fallback_amortization_horizon']
                        policy.freeze()
                        policies.append(policy)
                else:
                    policies = [ThresholdPolicy(m, cfg) for m in miners_config]
                payload = json.loads((folder/'tapes'/f'{row["shock_seed"]}.json').read_text(encoding='utf-8'))
                tape = DemandTape(tuple(payload['states']), tuple(tuple(tx) for tx in payload['transactions']),
                                  tuple(payload['external_fee_path']))
                result = rollout(Environment(cfg, miners_config, derive_seed(int(row['shock_seed']), 'events'), tape=tape), policies)
                for field, value in result.items():
                    check(row[field] == '' if value is None else close(row[field], value), f'Replay {row["run_id"]}: {field}')
                replayed.append(row['run_id'])

    report = dict(status='passed' if not errors else 'failed', errors=errors,
                  evidence_scope='synthetic reference accounting and replay only',
                  source_sha256=manifest['source_sha256'], config_id=manifest['config_id'],
                  evaluation_runs=len(records), miner_ledgers=len(miners), paired_evaluation_paths=len(bundles),
                  artifact_hashes_checked=len(manifest['artifacts_sha256']), replayed_runs=replayed,
                  independent_training_bundles=len(config['train_seeds']), empirical_validation=False,
                  equilibrium_validation=False, audit_script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (folder/'verification.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('source_sha256', 'config_id', 'replayed_runs', 'audit_script_sha256')}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
