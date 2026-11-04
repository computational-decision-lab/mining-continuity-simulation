"""Transparent threshold and tabular learning pilots, with frozen evaluation.

Tabular Q-learning is a small implementation check, not a substitute for the
paper's planned PPO comparison or an equilibrium solver.
"""

from math import exp, log2
from random import Random

from .environment import Miner, Observation, WorldConfig


def immediate_reward(miner: Miner, obs: Observation, action: int, cfg: WorldConfig):
    committed, running = action != 0, action == 2
    flow = -miner.common_fixed-miner.ready_fixed*committed
    if running:
        flow += cfg.base_block_rate*obs.ease*miner.hashrate*(obs.subsidy+obs.available_fee)
        flow -= miner.unit_cost*miner.hashrate+miner.running_fixed
    cost = (miner.enter if committed and not obs.committed else
            miner.exit if not committed and obs.committed else 0.0)
    cost += (miner.switch_on if running and not obs.running else
             miner.switch_off if not running and obs.running else 0.0)
    return cfg.dt*flow-cost


class ThresholdPolicy:
    """Current-reward rule with a fixed four-time-unit amortization horizon."""
    def __init__(self, miner, config, amortization_horizon=4.0):
        self.miner, self.config, self.amortization_horizon = miner, config, amortization_horizon

    def act(self, obs):
        costs = self.config.dt
        # Horizon is specified in advance and never selected on evaluation data.
        values = []
        for action in obs.allowed_actions:
            direct = immediate_reward(self.miner, obs, action, self.config)
            fixed_state = Observation(obs.subsidy, obs.available_fee, obs.queue_size,
                                      obs.ease, obs.previous_hashrate, action != 0,
                                      action == 2, obs.participation_due, obs.allowed_actions)
            flow = immediate_reward(self.miner, fixed_state, action, self.config)/costs
            switching = costs*flow-direct
            values.append((self.amortization_horizon*flow-switching, action))
        best = max(v for v, _ in values)
        current = 2 if obs.running else 1 if obs.committed else 0
        tied = [a for v, a in values if abs(v-best) < 1e-12]
        return current if current in tied else min(tied)


class ConstantPolicy:
    def __init__(self, action):
        self.action = action

    def act(self, obs):
        if self.action in obs.allowed_actions:
            return self.action
        if self.action == 2 and 1 in obs.allowed_actions:
            return 1
        return min(obs.allowed_actions)


class QPolicy:
    def __init__(self, miner, config, seed, training=True, epsilon=0.15,
                 learning_rate=0.25, discount_rate=0.02):
        self.miner, self.config, self.training = miner, config, training
        self.rng, self.epsilon, self.learning_rate = Random(seed), epsilon, learning_rate
        self.beta = exp(-discount_rate*config.dt)
        self.q, self.visits = {}, {}
        self.unknown_evaluation_states = self.evaluation_decisions = 0
        self.fallback = ThresholdPolicy(miner, config)

    def state(self, obs):
        unit_margin = self.config.base_block_rate*obs.ease*(obs.subsidy+obs.available_fee)
        unit_margin -= self.miner.unit_cost+self.miner.running_fixed/self.miner.hashrate
        profit_bin = max(-6, min(6, int(round(unit_margin/0.20))))
        ease_bin = max(-4, min(4, int(round(log2(obs.ease)))))
        # Exclude latent demand, competitor costs, and all future observations.
        return (profit_bin, ease_bin, int(obs.committed), int(obs.running), int(obs.participation_due))

    def estimate(self, obs, action):
        return self.q.get((self.state(obs), action),
                          immediate_reward(self.miner, obs, action, self.config)/self.miner.hashrate)

    def act(self, obs):
        if self.training and self.rng.random() < self.epsilon:
            return self.rng.choice(obs.allowed_actions)
        if not self.training:
            self.evaluation_decisions += 1
            if not any((self.state(obs), a) in self.q for a in obs.allowed_actions):
                self.unknown_evaluation_states += 1
                return self.fallback.act(obs)
        values = [(self.estimate(obs, action), action) for action in obs.allowed_actions]
        best = max(v for v, _ in values)
        tied = [a for v, a in values if abs(v-best) < 1e-12]
        default = self.fallback.act(obs)
        return default if default in tied else min(tied)

    def update(self, obs, action, reward, next_obs):
        if not self.training:
            raise RuntimeError("Evaluation policies must remain frozen")
        key = (self.state(obs), action)
        n = self.visits.get(key, 0)+1
        self.visits[key] = n
        target = reward/self.miner.hashrate
        if next_obs is not None:
            target += self.beta*max(self.estimate(next_obs, a) for a in next_obs.allowed_actions)
        old = self.estimate(obs, action)
        alpha = self.learning_rate/(n**0.3)
        self.q[key] = old+alpha*(target-old)

    def freeze(self):
        self.training = False
        self.unknown_evaluation_states = self.evaluation_decisions = 0
