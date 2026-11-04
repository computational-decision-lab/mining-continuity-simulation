"""Policy snapshot populations and restricted unilateral deviation tests."""

from dataclasses import dataclass
from math import sqrt
from statistics import mean, stdev

from .environment import Environment
from .experiments import describe_paired, rollout
from .policies import ConstantPolicy, ThresholdPolicy
from .ppo import PPOPolicy


@dataclass(frozen=True)
class PolicySnapshot:
    policy_id: str
    agent_id: int
    algorithm: str
    payload: dict


class PolicyPopulation:
    def __init__(self):
        self._snapshots = {}

    def add(self, snapshot):
        if snapshot.policy_id in self._snapshots:
            raise ValueError("Duplicate policy snapshot ID")
        self._snapshots[snapshot.policy_id] = snapshot

    def ids(self):
        return tuple(sorted(self._snapshots))

    def get(self, policy_id):
        return self._snapshots[policy_id]

    def __len__(self):
        return len(self._snapshots)

    def manifest(self):
        return [dict(policy_id=s.policy_id, agent_id=s.agent_id, algorithm=s.algorithm)
                for s in sorted(self._snapshots.values(), key=lambda s: s.policy_id)]


def policy_from_snapshot(snapshot, miner, config):
    if snapshot.algorithm == 'ppo':
        return PPOPolicy.from_snapshot(snapshot.payload, training=False)
    if snapshot.algorithm == 'threshold':
        return ThresholdPolicy(miner, config)
    if snapshot.algorithm == 'always_run':
        return ConstantPolicy(2)
    if snapshot.algorithm == 'always_stop':
        return ConstantPolicy(0)
    raise ValueError(f"Unsupported policy algorithm: {snapshot.algorithm}")


def _profile_from_baseline(profile, miners, config):
    policies = []
    for agent, item in enumerate(profile):
        if isinstance(item, PolicySnapshot):
            policies.append(policy_from_snapshot(item, miners[agent], config))
        elif hasattr(item, 'act'):
            policies.append(item)
        else:
            raise TypeError("Profile entries must be policies or snapshots")
    return policies


def evaluate_profile(env_factory, profile, miners, config):
    """Evaluate a frozen profile and return one row per independent path."""
    rows = []
    for path in range(env_factory.paths):
        env = env_factory.make(path)
        policies = _profile_from_baseline(profile, miners, config)
        summary = rollout(env, policies)
        rows.append(dict(path=path, network=summary,
                         miner_profit=tuple(env.profit(i)/(config.horizon/6)
                                             for i in range(len(miners)))))
    return rows


def unilateral_deviation_test(env_factory, baseline, candidates, focal_agent, miners, config):
    """Search a finite candidate set for profitable unilateral deviations.

    Opponents are reconstructed from frozen snapshots for every path.  The
    returned gain is an out-of-sample estimate over this searched class, not a
    full-policy-space Nash certificate.
    """
    if len(baseline) != len(miners):
        raise ValueError("Baseline profile must include every miner")
    if not candidates:
        raise ValueError("At least one deviation candidate required")
    base_rows = evaluate_profile(env_factory, baseline, miners, config)
    base_values = [row['miner_profit'][focal_agent] for row in base_rows]
    results = []
    for candidate in candidates:
        profile = list(baseline)
        profile[focal_agent] = candidate
        rows = evaluate_profile(env_factory, profile, miners, config)
        values = [row['miner_profit'][focal_agent] for row in rows]
        gains = [value-base for value, base in zip(values, base_values)]
        if len(gains) >= 2:
            estimate = describe_paired(gains, bootstrap_replicates=1000,
                                       seed=env_factory.seed+focal_agent)
        else:
            estimate = dict(mean=gains[0] if gains else None, standard_error=None,
                            ci_low=None, ci_high=None, independent_bundles=len(gains),
                            uncertainty='insufficient_paths')
        results.append(dict(focal_agent=focal_agent, candidate_id=getattr(candidate, 'policy_id', None),
                            candidate_class=type(candidate).__name__, searched_paths=len(gains),
                            **estimate))
    best = max(results, key=lambda row: row['mean'] if row['mean'] is not None else float('-inf'))
    return dict(focal_agent=focal_agent, baseline_mean=mean(base_values) if base_values else None,
                candidate_results=results, best_candidate=best,
                interpretation='maximum gain within finite searched candidate class; not full Nash')
