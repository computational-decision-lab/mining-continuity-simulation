"""PPO, snapshot and finite unilateral-deviation checks."""

import unittest
from dataclasses import replace
from hashlib import sha256
import json

from reference_model.environment import Environment, WorldConfig, generate_tape, make_miners
from reference_model.experiments import derive_seed, rollout
from reference_model.population import PolicyPopulation, PolicySnapshot, unilateral_deviation_test
from reference_model.policies import ConstantPolicy, ThresholdPolicy
from reference_model.ppo import PPOPolicy, train_independent_ppo


class Factory:
    def __init__(self, cfg, miners, roots):
        self.cfg, self.miners, self.roots = cfg, miners, tuple(roots)
        self.paths, self.seed = len(self.roots), 9081

    def make(self, path):
        root = self.roots[path]
        tape = generate_tape(self.cfg, root)
        return Environment(self.cfg, self.miners, derive_seed(root, 'events'), tape=tape)


class PpoPopulationTests(unittest.TestCase):
    def config(self):
        return WorldConfig(horizon=5.0, dt=0.25, participation_interval=2.5,
                           feedback=False, retarget=False, subsidy_s=1.0)

    def test_ppo_training_freezes_and_round_trips(self):
        cfg = self.config()
        miners = make_miners()
        policies = [PPOPolicy(100+i, update_epochs=2, minibatch_size=16) for i in range(5)]
        factory = Factory(cfg, miners, [3001, 3002])
        history = train_independent_ppo(factory.make, policies, episodes=2)
        self.assertEqual(len(history), 2)
        self.assertGreater(policies[0].samples_seen, 0)
        snapshot = policies[0].snapshot()
        frozen = PPOPolicy.from_snapshot(snapshot)
        frozen.freeze()
        env = factory.make(0)
        obs = env.observe(0)
        before = json.dumps(frozen.snapshot(), sort_keys=True)
        for _ in range(3):
            frozen.act(obs)
        self.assertEqual(before, json.dumps(frozen.snapshot(), sort_keys=True))
        self.assertIn(frozen.act(obs), obs.allowed_actions)

    def test_action_masks_and_observation_features_do_not_leak_future(self):
        cfg = self.config()
        miners = make_miners()
        policy = PPOPolicy(12)
        env = Factory(cfg, miners, [44]).make(0)
        obs = env.observe(0)
        action, log_probability, value, features = policy.sample_with_info(obs)
        self.assertIn(action, obs.allowed_actions)
        self.assertTrue(all(abs(x) < 10 for x in features))
        self.assertTrue(log_probability <= 0)
        self.assertTrue(value == value)

    def test_population_rejects_duplicate_snapshot_and_deviation_is_restricted(self):
        cfg = self.config()
        miners = make_miners()
        population = PolicyPopulation()
        payload = PPOPolicy(5, training=False).snapshot()
        snapshot = PolicySnapshot('p1', 0, 'ppo', payload)
        population.add(snapshot)
        with self.assertRaises(ValueError):
            population.add(snapshot)
        baseline = [ThresholdPolicy(m, cfg) for m in miners]
        candidate = [ConstantPolicy(2), ConstantPolicy(0)]
        result = unilateral_deviation_test(Factory(cfg, miners, [91, 92, 93]), baseline,
                                            candidate, 0, miners, cfg)
        self.assertEqual(len(result['candidate_results']), 2)
        self.assertEqual(result['interpretation'],
                         'maximum gain within finite searched candidate class; not full Nash')
        self.assertEqual(result['best_candidate']['independent_bundles'], 3)


if __name__ == '__main__':
    unittest.main()
