"""Paired synthetic reference experiments, without empirical or equilibrium claims."""

from dataclasses import replace
from hashlib import sha256
from math import sqrt
from random import Random
from statistics import mean, stdev

from .environment import DemandTape, Environment


def derive_seed(base, *labels):
    """Stable domain separation; never rely on Python's randomized hash()."""
    payload = repr((base, labels)).encode('utf-8')
    return int.from_bytes(sha256(payload).digest()[:8], 'big')


def rollout(env, policies, train=False):
    if len(policies) != len(env.miners):
        raise ValueError('One policy per miner required')
    while env.tick < env.config.ticks:
        observations = [env.observe(i) for i in range(len(policies))]
        actions = [p.act(o) for p, o in zip(policies, observations)]
        rewards = env.step(actions)
        if train:
            for i, (policy, obs, action, reward) in enumerate(
                zip(policies, observations, actions, rewards)
            ):
                next_obs = env.observe(i) if env.tick < env.config.ticks else None
                policy.update(obs, action, reward, next_obs)
    return env.summary()


def shadow_fee_tape(config, miners, tape, seed):
    """Reference producer clears the same arrivals at full H and fixed ease.

    Fee opportunities are measured before each decision and only after the
    preceding events. Once constructed, the path is exogenous to tested policies.
    Actual external-world blocks receive the current tick's fee opportunity;
    they do not consume transactions from the shadow queue.
    """
    shadow_cfg = replace(config, feedback=True, endogenous_fees=True,
                         retarget=False, allow_exit=False, allow_timing=False)
    env = Environment(shadow_cfg, miners, seed, tape=tape)
    fees = []
    while env.tick < config.ticks:
        fees.append(env.observe(0).available_fee)
        env.step([2]*len(miners))
    return DemandTape(tape.states, tape.transactions, tuple(fees))


def frozen_q_snapshot(policies):
    if any(p.training for p in policies):
        raise ValueError('Save frozen policies only')
    return dict(
        algorithm='tabular_q_reference_only', schema_version=1,
        agents=[dict(
            beta=p.beta, epsilon_at_evaluation=0.0,
            learning_rate=p.learning_rate,
            fallback_amortization_horizon=p.fallback.amortization_horizon,
            entries=[dict(state=list(state), action=action, value=value,
                          visits=p.visits[(state, action)])
                     for (state, action), value in sorted(p.q.items())],
        ) for p in policies],
    )


def describe_paired(values, bootstrap_replicates=2000, seed=0):
    """Bootstrap independent paired training/path bundles, not block events."""
    if len(values) < 2 or bootstrap_replicates < 1:
        raise ValueError('At least two independent bundles and a positive budget required')
    rng, n = Random(seed), len(values)
    resamples = sorted(mean(rng.choices(values, k=n)) for _ in range(bootstrap_replicates))
    return dict(mean=mean(values), standard_error=stdev(values)/sqrt(n),
                ci_low=resamples[int(0.025*(bootstrap_replicates-1))],
                ci_high=resamples[int(0.975*(bootstrap_replicates-1))],
                independent_bundles=n,
                uncertainty='descriptive_paired_bundle_percentile_bootstrap')
