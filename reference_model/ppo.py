"""Small dependency-free PPO implementation for the mining reference model.

This module intentionally uses a linear categorical actor and linear value
function.  It implements the clipped PPO objective, GAE, action masks and
frozen snapshots without importing PyTorch or stable-baselines.  It is a
reproducible implementation check and a computationally light baseline; it is
not a claim that the manuscript's original [64, 64] PPO was recovered.
"""

from dataclasses import dataclass
from math import exp, isfinite, log, sqrt
from random import Random

from .environment import Observation


def _safe_exp(value):
    if value < -60.0:
        return 0.0
    if value > 60.0:
        return exp(60.0)
    return exp(value)


def _softmax(logits, allowed):
    if not allowed:
        raise ValueError("At least one action must be allowed")
    maximum = max(logits[a] for a in allowed)
    weights = {a: _safe_exp(logits[a]-maximum) for a in allowed}
    total = sum(weights.values())
    if not isfinite(total) or total <= 0:
        raise ValueError("Invalid policy normalization")
    return {a: weights[a]/total for a in allowed}


def observation_features(obs: Observation):
    """Features available to an actor; no latent demand or future information."""
    queue = 0.0 if obs.queue_size is None else min(1.0, obs.queue_size/100.0)
    fee = max(0.0, min(1.0, obs.available_fee/1.0))
    subsidy = max(0.0, min(1.0, obs.subsidy/2.0))
    ease = max(-4.0, min(4.0, obs.ease))
    return (1.0, subsidy, fee, queue, ease, obs.previous_hashrate,
            float(obs.committed), float(obs.running), float(obs.participation_due))


@dataclass(frozen=True)
class Transition:
    features: tuple[float, ...]
    allowed_actions: tuple[int, ...]
    action: int
    old_log_probability: float
    old_value: float
    reward: float
    done: bool
    next_value: float


class PPOPolicy:
    """Independent discrete-action PPO actor/value pair for one miner."""

    algorithm = "linear_clipped_ppo_reference"
    schema_version = 1

    def __init__(self, seed, feature_count=9, action_count=3, learning_rate=3e-3,
                 value_learning_rate=1e-2, clip_epsilon=0.2, gamma=0.995,
                 gae_lambda=0.95, entropy_coefficient=0.01, update_epochs=4,
                 minibatch_size=64, training=True):
        values = (seed, feature_count, action_count, learning_rate,
                  value_learning_rate, clip_epsilon, gamma, gae_lambda,
                  entropy_coefficient, update_epochs, minibatch_size)
        if feature_count < 1 or action_count < 2:
            raise ValueError("Positive feature count and at least two actions required")
        if any(not isfinite(float(v)) for v in values[3:]) or learning_rate <= 0 or value_learning_rate <= 0:
            raise ValueError("PPO hyperparameters must be finite and positive")
        if not 0 < clip_epsilon < 1 or not 0 < gamma <= 1 or not 0 <= gae_lambda <= 1:
            raise ValueError("Invalid PPO discount or clipping parameters")
        if update_epochs < 1 or minibatch_size < 1:
            raise ValueError("Positive PPO update budgets required")
        self.rng = Random(seed)
        self.seed = seed
        self.feature_count, self.action_count = feature_count, action_count
        self.learning_rate = learning_rate
        self.value_learning_rate = value_learning_rate
        self.clip_epsilon, self.gamma, self.gae_lambda = clip_epsilon, gamma, gae_lambda
        self.entropy_coefficient = entropy_coefficient
        self.update_epochs, self.minibatch_size = update_epochs, minibatch_size
        scale = 0.05
        self.actor = [[self.rng.uniform(-scale, scale) for _ in range(feature_count)]
                      for _ in range(action_count)]
        self.actor_bias = [0.0]*action_count
        self.value = [0.0]*feature_count
        self.value_bias = 0.0
        self.training = training
        self.updates = 0
        self.samples_seen = 0
        self.evaluation_decisions = 0

    def _check_features(self, features):
        if len(features) != self.feature_count or any(not isfinite(float(x)) for x in features):
            raise ValueError("Invalid observation feature vector")

    def logits(self, features):
        self._check_features(features)
        return tuple(sum(w*x for w, x in zip(row, features))+bias
                     for row, bias in zip(self.actor, self.actor_bias))

    def value_of(self, features):
        self._check_features(features)
        return sum(w*x for w, x in zip(self.value, features))+self.value_bias

    def probabilities(self, features, allowed_actions):
        if any(a < 0 or a >= self.action_count for a in allowed_actions):
            raise ValueError("Action outside policy support")
        return _softmax(self.logits(features), allowed_actions)

    def sample_with_info(self, obs, deterministic=False):
        features = observation_features(obs)
        probabilities = self.probabilities(features, obs.allowed_actions)
        if deterministic or not self.training:
            action = min(probabilities, key=lambda a: (-probabilities[a], a))
        else:
            draw = self.rng.random()
            action = min(probabilities)
            cumulative = 0.0
            for candidate in sorted(probabilities):
                cumulative += probabilities[candidate]
                if draw <= cumulative:
                    action = candidate
                    break
        return action, math_log(probabilities[action]), self.value_of(features), features

    def act(self, obs):
        self.evaluation_decisions += 1 if not self.training else 0
        return self.sample_with_info(obs, deterministic=not self.training)[0]

    def _advantages(self, transitions):
        advantages = [0.0]*len(transitions)
        running = 0.0
        for index in range(len(transitions)-1, -1, -1):
            transition = transitions[index]
            delta = transition.reward + self.gamma*transition.next_value*(not transition.done)-transition.old_value
            running = delta + self.gamma*self.gae_lambda*(not transition.done)*running
            advantages[index] = running
        returns = [a+t.old_value for a, t in zip(advantages, transitions)]
        mean = sum(advantages)/len(advantages) if advantages else 0.0
        variance = sum((a-mean)**2 for a in advantages)/len(advantages) if advantages else 0.0
        scale = sqrt(max(variance, 1e-12))
        normalized = [(a-mean)/scale for a in advantages]
        return normalized, returns

    def update(self, transitions):
        """Perform PPO epochs over one on-policy trajectory and return diagnostics."""
        if not self.training:
            raise RuntimeError("Frozen PPO policies cannot be updated")
        if not transitions:
            raise ValueError("Cannot update PPO with an empty trajectory")
        advantages, returns = self._advantages(transitions)
        indices = list(range(len(transitions)))
        actor_loss = value_loss = 0.0
        for _ in range(self.update_epochs):
            self.rng.shuffle(indices)
            for start in range(0, len(indices), self.minibatch_size):
                batch = indices[start:start+self.minibatch_size]
                for index in batch:
                    transition = transitions[index]
                    probabilities = self.probabilities(transition.features, transition.allowed_actions)
                    probability = probabilities[transition.action]
                    ratio = probability/_safe_exp(transition.old_log_probability)
                    advantage = advantages[index]
                    clipped = min(max(ratio, 1.0-self.clip_epsilon), 1.0+self.clip_epsilon)
                    objective_ratio = ratio*advantage
                    objective_clipped = clipped*advantage
                    use_gradient = objective_ratio <= objective_clipped + 1e-12
                    gradient_scale = ratio*advantage if use_gradient else 0.0
                    logits = self.logits(transition.features)
                    # Gradient ascent on clipped actor objective.
                    for action in transition.allowed_actions:
                        target = (1.0 if action == transition.action else 0.0)-probabilities[action]
                        scale = self.learning_rate*gradient_scale*target
                        for feature, x in enumerate(transition.features):
                            self.actor[action][feature] += scale*x
                        self.actor_bias[action] += scale
                    current_value = self.value_of(transition.features)
                    value_error = returns[index]-current_value
                    for feature, x in enumerate(transition.features):
                        self.value[feature] += self.value_learning_rate*value_error*x
                    self.value_bias += self.value_learning_rate*value_error
                    actor_loss += -min(objective_ratio, objective_clipped)
                    value_loss += 0.5*value_error*value_error
        self.updates += 1
        self.samples_seen += len(transitions)
        denominator = max(1, len(transitions)*self.update_epochs)
        return dict(actor_loss=actor_loss/denominator, value_loss=value_loss/denominator,
                    mean_advantage=sum(advantages)/len(advantages), samples=len(transitions),
                    updates=self.updates)

    def freeze(self):
        self.training = False

    def snapshot(self):
        return dict(algorithm=self.algorithm, schema_version=self.schema_version,
                    seed=self.seed, feature_count=self.feature_count, action_count=self.action_count,
                    learning_rate=self.learning_rate, value_learning_rate=self.value_learning_rate,
                    clip_epsilon=self.clip_epsilon, gamma=self.gamma, gae_lambda=self.gae_lambda,
                    entropy_coefficient=self.entropy_coefficient,
                    update_epochs=self.update_epochs, minibatch_size=self.minibatch_size,
                    actor=[list(row) for row in self.actor], actor_bias=list(self.actor_bias),
                    value=list(self.value), value_bias=self.value_bias,
                    updates=self.updates, samples_seen=self.samples_seen, frozen=not self.training)

    @classmethod
    def from_snapshot(cls, snapshot, training=False):
        if snapshot.get('algorithm') != cls.algorithm or snapshot.get('schema_version') != cls.schema_version:
            raise ValueError("Unsupported PPO snapshot")
        policy = cls(snapshot['seed'], snapshot['feature_count'], snapshot['action_count'],
                     snapshot['learning_rate'], snapshot['value_learning_rate'],
                     snapshot['clip_epsilon'], snapshot['gamma'], snapshot['gae_lambda'],
                     snapshot['entropy_coefficient'], snapshot['update_epochs'],
                     snapshot['minibatch_size'], training=training)
        policy.actor = [list(row) for row in snapshot['actor']]
        policy.actor_bias = list(snapshot['actor_bias'])
        policy.value = list(snapshot['value'])
        policy.value_bias = snapshot['value_bias']
        policy.updates = snapshot.get('updates', 0)
        policy.samples_seen = snapshot.get('samples_seen', 0)
        return policy


def math_log(value):
    if not isfinite(value) or value <= 0:
        raise ValueError("Log probability requires a positive probability")
    return log(value)


def train_independent_ppo(env_factory, policies, episodes, update_each_episode=True):
    """Train all policies against the current policy profile.

    `env_factory(episode)` must return a fresh environment with an independent
    or explicitly paired demand tape.  Policies are updated only after an
    episode, so all agents in that episode face the same frozen profile.
    """
    if episodes < 1 or not policies:
        raise ValueError("Positive episode count and at least one policy required")
    history = []
    for episode in range(episodes):
        env = env_factory(episode)
        trajectories = [[] for _ in policies]
        while env.tick < env.config.ticks:
            observations = [env.observe(i) for i in range(len(policies))]
            decisions = [policy.sample_with_info(obs) for policy, obs in zip(policies, observations)]
            actions = [decision[0] for decision in decisions]
            rewards = env.step(actions)
            next_values = []
            for i, policy in enumerate(policies):
                next_values.append(policy.value_of(observation_features(env.observe(i)))
                                   if env.tick < env.config.ticks else 0.0)
            for i, (decision, obs, reward) in enumerate(zip(decisions, observations, rewards)):
                action, log_probability, value, features = decision
                trajectories[i].append(Transition(features, obs.allowed_actions, action,
                                                   log_probability, value, reward,
                                                   env.tick >= env.config.ticks, next_values[i]))
        diagnostics = [policy.update(trajectory) if update_each_episode else {}
                       for policy, trajectory in zip(policies, trajectories)]
        history.append(dict(episode=episode, summary=env.summary(), diagnostics=diagnostics))
    return history
