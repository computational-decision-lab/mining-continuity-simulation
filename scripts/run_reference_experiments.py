#!/usr/bin/env python3
"""Run the independent synthetic pilot; never import or substitute manuscript results."""

import argparse
import csv
import json
import platform
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference_model.environment import Environment, WorldConfig, generate_tape, make_miners
from reference_model.experiments import (
    derive_seed, describe_paired, frozen_q_snapshot, rollout, shadow_fee_tape,
)
from reference_model.mdp import OperatingModel, solve
from reference_model.policies import ConstantPolicy, QPolicy, ThresholdPolicy


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode('utf-8')


def digest(value):
    return sha256(encoded(value)).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class Pilot:
    def __init__(self, config, output):
        self.config, self.output = config, output
        self.base_world = WorldConfig(**config['world'])
        self.network, self.miners, self.training, self.path_trace = [], [], [], []
        self.tapes, self.failures = {}, []
        self.shock_registry = []
        self.started = time.monotonic()
        train, test = config['train_seeds'], config['evaluation_seeds']
        if len(train) != len(test) or len(train) < 2:
            raise ValueError('Matching lists of at least two independent seed bundles required')
        if len(set(train)) != len(train) or len(set(test)) != len(test) or set(train) & set(test):
            raise ValueError('Training and evaluation roots must be unique and disjoint')
        for key in ('training_episodes', 'evaluation_paths_per_training_seed', 'bootstrap_replicates'):
            if not isinstance(config[key], int) or config[key] < 1:
                raise ValueError(f'Positive integer {key} required')
        if config.get('evidence_status') != 'synthetic_reference_pilot_not_empirical':
            raise ValueError('This runner is restricted to explicitly synthetic reference pilots')
        self.sources = {}
        for name in ('reference_model', 'scripts', 'tests'):
            for file in sorted((ROOT/name).glob('*.py')):
                relative = file.relative_to(ROOT)
                target = output/'source_snapshot'/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, target)
                self.sources[str(relative)] = sha256(file.read_bytes()).hexdigest()
        try:
            commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                             stderr=subprocess.DEVNULL, timeout=3, text=True).strip()
        except (OSError, subprocess.SubprocessError):
            commit = None
        self.manifest = dict(
            schema_version=1, evidence_status=config['evidence_status'], status='running',
            created_utc=datetime.now(timezone.utc).isoformat(), config_id=digest(config),
            source_sha256=digest(self.sources), source_files=self.sources,
            code_commit=commit, source_of_truth='source_snapshot hashes; commit may omit local changes',
            data_snapshot='synthetic generated demand tapes, saved in tapes/',
            python_version=platform.python_version(), platform=platform.platform(),
            time_unit_seconds=600, currency_unit='arbitrary normalized currency, NOT USD or BTC',
            main_paper_settings=False,
            replication_unit='independent training-root/evaluation-root bundle; paths nested within bundle',
            event_coupling='common demand tape and integrated unit-exponential hazards; shared winner uniforms',
            actor_information='current observation only; no future tape or opponent costs',
            external_fees='causal full-participation fixed-ease shadow-producer opportunities',
            training_method='simultaneous independent tabular Q-learning; not PPO, PSRO or best response',
            completed_equilibrium_search=False, empirical_calibration=False,
            limitations=['accelerated retarget and participation clocks', 'no warmup in regression pilot',
                         'equal transaction sizes; no abandonment', 'short training, no convergence claim',
                         'conditional HHI/delay statistics; final observations may be censored',
                         'external reward schedule is a counterfactual, not a conserving transaction ledger'],
        )
        write_json(output/'config.json', config)
        write_json(output/'manifest.json', self.manifest)
        for name in ('tapes', 'policies'):
            (output/name).mkdir()
        (output/'failures.jsonl').touch()

    def tape(self, seed, split, root_seed, episode):
        if seed not in self.tapes:
            tape = generate_tape(self.base_world, seed)
            miners = make_miners(self.config['mean_unit_cost'])
            result = shadow_fee_tape(self.base_world, miners, tape, derive_seed(seed, 'shadow'))
            payload = asdict(result)
            snapshot = digest(payload)
            write_json(self.output/'tapes'/f'{seed}.json', payload)
            self.tapes[seed] = (result, snapshot)
            self.shock_registry.append(dict(
                shock_seed=seed, root_seed=root_seed, split=split, episode=episode,
                tape_sha256=snapshot, events_seed=derive_seed(seed, 'events'),
                shadow_events_seed=derive_seed(seed, 'shadow'),
            ))
        return self.tapes[seed]

    def record_failure(self, context):
        failure = dict(context, error=traceback.format_exc())
        self.failures.append(failure)
        with (self.output/'failures.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(encoded(failure).decode('utf-8')+'\n')

    def policies(self, cfg, miners, kind, seed=None):
        if kind == 'tabular_q':
            return [QPolicy(m, cfg, derive_seed(seed, 'actor', i),
                            discount_rate=self.config['discount_rate']) for i, m in enumerate(miners)]
        if kind == 'threshold':
            return [ThresholdPolicy(m, cfg) for m in miners]
        return [ConstantPolicy(2 if kind == 'always_run' else 0) for _ in miners]

    def learn(self, cfg, miners, seed, economic_id, cell):
        policies = self.policies(cfg, miners, 'tabular_q', seed)
        for episode in range(self.config['training_episodes']):
            shock = derive_seed(seed, 'training_demand', episode)
            tape, tape_hash = self.tape(shock, 'train', seed, episode)
            env = Environment(cfg, miners, derive_seed(shock, 'events'), tape=tape)
            start = time.monotonic()
            result = rollout(env, policies, train=True)
            self.training.append(dict(
                economic_id=economic_id, cell=cell, train_seed=seed, episode=episode,
                shock_seed=shock, data_snapshot=tape_hash, training_steps=cfg.ticks,
                wall_time_seconds=time.monotonic()-start, **result,
            ))
        for policy in policies:
            policy.freeze()
        snapshot = dict(economic_id=economic_id, cell=cell, train_seed=seed,
                        training_episodes=self.config['training_episodes'], world=asdict(cfg),
                        miners=[asdict(m) for m in miners], **frozen_q_snapshot(policies))
        policy_id = digest(snapshot)
        write_json(self.output/'policies'/f'{policy_id}.json', snapshot)
        return policies, policy_id

    def evaluate(self, cfg, miners, policies, policy_id, meta, tape):
        for policy in policies:
            if isinstance(policy, QPolicy):
                policy.freeze()  # reset diagnostic counters; never update values
        env = Environment(cfg, miners, derive_seed(meta['shock_seed'], 'events'), tape=tape)
        start = time.monotonic()
        result = rollout(env, policies)
        row = dict(meta, run_id=digest(dict(meta, policy_id=policy_id)), policy_id=policy_id,
                   config_id=digest(dict(world=asdict(cfg), miners=[asdict(m) for m in miners])),
                   wall_time_seconds=time.monotonic()-start, elapsed_hours=cfg.horizon/6,
                   source_sha256=self.manifest['source_sha256'], split='test',
                   endogenous_fees=cfg.queue_feedback, difficulty_feedback=cfg.difficulty_feedback,
                   allow_exit=cfg.allow_exit, allow_timing=cfg.allow_timing,
                   evaluation_failed=False, training_failed=False,
                   strict_convergence=None, equilibrium_tested=False,
                   **result)
        decisions = sum(p.evaluation_decisions for p in policies if isinstance(p, QPolicy))
        unknown = sum(p.unknown_evaluation_states for p in policies if isinstance(p, QPolicy))
        row['unknown_state_fallback_rate'] = unknown/decisions if decisions else None
        for i, (miner, policy) in enumerate(zip(miners, policies)):
            self.miners.append(dict(
                run_id=row['run_id'], config_id=row['config_id'], miner_id=i,
                hashrate=miner.hashrate, unit_cost=miner.unit_cost,
                elapsed_hours=cfg.horizon/6, net_profit=env.profit(i),
                net_profit_per_hour=env.profit(i)/(cfg.horizon/6),
                operating_share=env.operating_time[i]/cfg.horizon, blocks=env.blocks[i],
                entry_count=env.entries[i], exit_count=env.exits[i],
                switch_on_count=env.switches_on[i], switch_off_count=env.switches_off[i],
                **env.components[i],
            ))
        with (self.output/'completed_runs.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(encoded(row).decode('utf-8')+'\n')
        self.network.append(row)
        return row

    def run_cells(self):
        for spread in self.config['cost_spreads']:
            miners = make_miners(self.config['mean_unit_cost'], spread)
            for subsidy in self.config['subsidy_levels']:
                economic_id = digest(dict(spread=spread, subsidy_s=subsidy))[:16]
                cfg = replace(self.base_world, subsidy_s=subsidy)
                print(f'Synthetic cells: spread={spread}, s={subsidy}', flush=True)
                for bundle, (train, test) in enumerate(zip(
                    self.config['train_seeds'], self.config['evaluation_seeds']
                )):
                    try:
                        learned = {}
                        for cell, feedback in (('B', False), ('D', True)):
                            world = replace(cfg, feedback=feedback)
                            learned[cell] = self.learn(world, miners, train, economic_id, cell)
                        for path in range(self.config['evaluation_paths_per_training_seed']):
                            shock = derive_seed(test, 'held_out_demand', path)
                            tape, tape_hash = self.tape(shock, 'test', test, path)
                            rows = []
                            profiles = [('A', False, 'threshold'), ('B', False, 'tabular_q'),
                                        ('C', True, 'threshold'), ('D', True, 'tabular_q')]
                            profiles += [(f'{kind}_{feedback}', feedback, kind)
                                         for feedback in (False, True)
                                         for kind in ('always_run', 'always_stop')]
                            for cell, feedback, kind in profiles:
                                world = replace(cfg, feedback=feedback)
                                if kind == 'tabular_q':
                                    policies, policy_id = learned[cell]
                                else:
                                    policies = self.policies(world, miners, kind)
                                    policy_id = digest(dict(kind=kind, world=asdict(world),
                                                           amortization_horizon=4.0))
                                meta = dict(
                                    economic_id=economic_id, cost_spread=spread, subsidy_s=subsidy,
                                    bundle_id=bundle, train_seed=train if kind == 'tabular_q' else None,
                                    evaluation_root_seed=test, evaluation_path=path, shock_seed=shock,
                                    data_snapshot=tape_hash, cell=cell, strategy=kind,
                                    external_fee_schedule_mean=mean(tape.external_fee_path),
                                    external_fee_schedule_sd=pstdev(tape.external_fee_path),
                                )
                                rows.append(self.evaluate(world, miners, policies, policy_id, meta, tape))
                            for row in rows:
                                matches = [r for r in rows if r['endogenous_fees'] == row['endogenous_fees']]
                                for kind in ('always_run', 'always_stop'):
                                    baseline = next(r for r in matches if r['strategy'] == kind)
                                    row[f'profit_difference_vs_{kind}'] = (
                                        row['net_profit_per_hour']-baseline['net_profit_per_hour']
                                    )
                    except Exception:
                        self.record_failure(dict(economic_id=economic_id, bundle_id=bundle))
                        raise
                self.save_tables()  # completed configurations remain inspectable if later work fails

    def contrasts(self):
        rows = []
        metrics = ('net_profit_per_hour', 'active_hashrate_time_weighted', 'zero_hashrate_duration',
                   'low_hashrate_duration', 'active_hashrate_hhi', 'production_hhi')
        contrasts = {'learning_external': {'B': 1, 'A': -1},
                     'learning_feedback': {'D': 1, 'C': -1},
                     'feedback_fixed': {'C': 1, 'A': -1},
                     'feedback_learned': {'D': 1, 'B': -1},
                     'interaction_D_minus_B_minus_C_plus_A': {'D': 1, 'B': -1, 'C': -1, 'A': 1}}
        for economic_id in sorted({r['economic_id'] for r in self.network}):
            records = [r for r in self.network if r['economic_id'] == economic_id and r['cell'] in 'ABCD']
            for metric in metrics:
                for contrast, weights in contrasts.items():
                    values = []
                    for bundle in range(len(self.config['train_seeds'])):
                        group = [r for r in records if r['bundle_id'] == bundle]
                        means = {}
                        for cell in weights:
                            observations = [r[metric] for r in group if r['cell'] == cell]
                            if len(observations) != self.config['evaluation_paths_per_training_seed'] or any(
                                v is None for v in observations
                            ):
                                break
                            means[cell] = mean(observations)
                        if len(means) == len(weights):
                            values.append(sum(weights[cell]*means[cell] for cell in weights))
                    estimate = describe_paired(
                        values, self.config['bootstrap_replicates'], derive_seed(77, economic_id, metric, contrast)
                    ) if len(values) >= 2 else dict(
                        mean=mean(values) if values else None, ci_low=None, ci_high=None,
                        standard_error=None, independent_bundles=len(values), uncertainty='insufficient_bundles',
                    )
                    rows.append(dict(economic_id=economic_id, cost_spread=records[0]['cost_spread'],
                                     subsidy_s=records[0]['subsidy_s'], metric=metric, contrast=contrast,
                                     omitted_bundles=len(self.config['train_seeds'])-len(values), **estimate))
        write_csv(self.output/'paired_contrasts.csv', rows)

    def theory_scan(self):
        rows = []
        for cost in (0.7, 1.1):
            for switches in (False, True):
                base = OperatingModel(fees=(0.1, 0.4), transition=((1.0, 0.0), (0.0, 1.0)),
                                      subsidy=0.0, hashrate=0.5, unit_cost=cost,
                                      on_switch_cost=0.3 if switches else 0.0,
                                      off_switch_cost=0.15 if switches else 0.0, beta=0.9)
                solutions = {j: solve(replace(base, subsidy=0.9*j/50)) for j in range(51)}
                for direction, grid, previous in (('down', range(50, -1, -1), 1),
                                                   ('up', range(51), 0)):
                    for demand, fee in enumerate(base.fees):
                        state = previous
                        for j in grid:
                            solution = solutions[j]
                            action = solution.policy[2*demand+state]
                            rows.append(dict(
                                unit_cost=cost, switching_costs=switches, direction=direction,
                                demand_state=demand, fee=fee, subsidy_s=j/50, previous_state=state,
                                operating=action, bellman_residual=solution.bellman_residual,
                                entry_subsidy=(cost+(1-base.beta)*base.on_switch_cost/base.hashrate-fee)/0.9,
                                exit_subsidy=(cost-(1-base.beta)*base.off_switch_cost/base.hashrate-fee)/0.9,
                            ))
                            state = action
        write_csv(self.output/'analytic_subsidy_scan.csv', rows)

    def path_pilot(self):
        plateau, levels = self.config['path_plateau'], self.config['path_levels']
        ticks_per_plateau = round(plateau/self.base_world.dt)
        if abs(ticks_per_plateau*self.base_world.dt-plateau) > 1e-10:
            raise ValueError('Path plateaus must be exact multiples of dt')
        cfg = replace(self.base_world, horizon=plateau*len(levels), feedback=True)
        subsidy_path = [s for s in levels for _ in range(ticks_per_plateau)]
        summary_rows = []
        for root in self.config['path_seeds']:
            shock = derive_seed(root, 'path_demand')
            tape = generate_tape(cfg, shock)
            write_json(self.output/'tapes'/f'path-{shock}.json', asdict(tape))
            base_miners = make_miners(self.config['mean_unit_cost'], self.config['cost_spreads'][0])
            variants = [
                ('full', cfg, base_miners),
                ('zero_operating_switch_cost', cfg, tuple(replace(m, switch_on=0, switch_off=0) for m in base_miners)),
                ('zero_all_transition_cost', cfg, tuple(replace(m, switch_on=0, switch_off=0, enter=0, exit=0) for m in base_miners)),
                ('fixed_difficulty', replace(cfg, retarget=False), base_miners),
            ]
            for variant, world, miners in variants:
                env = Environment(world, miners, derive_seed(shock, 'events'), tape=tape,
                                  subsidy_path=subsidy_path, record_trace=True)
                rollout(env, self.policies(world, miners, 'threshold'))
                for index, trace in enumerate(env.trace):
                    self.path_trace.append(dict(root_seed=root, variant=variant,
                                                plateau=index//ticks_per_plateau, **trace))
                for p, subsidy in enumerate(levels):
                    observations = env.trace[p*ticks_per_plateau:(p+1)*ticks_per_plateau]
                    summary_rows.append(dict(
                        root_seed=root, variant=variant, plateau=p, subsidy_s=subsidy,
                        active_hashrate=mean(r['active_hashrate'] for r in observations),
                        ease=mean(r['ease'] for r in observations),
                        active_groups=mean(r['active_groups'] for r in observations),
                        evidence_status='finite_time_path_gap_only',
                    ))
        write_csv(self.output/'path_plateau_summary.csv', summary_rows)

    def save_tables(self):
        write_csv(self.output/'network_results.csv', self.network)
        write_csv(self.output/'miner_results.csv', self.miners)
        write_csv(self.output/'training_results.csv', self.training)
        write_csv(self.output/'path_trace.csv', self.path_trace)
        write_csv(self.output/'shock_registry.csv', self.shock_registry)

    def finish(self, status):
        self.save_tables()
        self.manifest.update(status=status, wall_time_seconds=time.monotonic()-self.started,
                             evaluation_runs=len(self.network), training_episodes=len(self.training),
                             failure_count=len(self.failures), tape_count=len(self.tapes))
        self.manifest['artifacts_sha256'] = {
            str(path.relative_to(self.output)): sha256(path.read_bytes()).hexdigest()
            for path in sorted(self.output.rglob('*')) if path.is_file() and path.name != 'manifest.json'
        }
        write_json(self.output/'manifest.json', self.manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/reference_pilot.json')
    parser.add_argument('--output', type=Path, required=True, help='New directory; existing results are preserved')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=False)
    pilot = Pilot(config, args.output)
    try:
        pilot.run_cells()
        pilot.contrasts()
        pilot.theory_scan()
        pilot.path_pilot()
    except Exception:
        if not pilot.failures:
            pilot.record_failure(dict(stage='runner'))
        pilot.finish('failed')
        raise
    pilot.finish('complete_synthetic_reference_only')
    print(f'Completed {len(pilot.network)} synthetic evaluations in {time.monotonic()-pilot.started:.1f}s: {args.output}', flush=True)


if __name__ == '__main__':
    main()
