"""Causal external-fee construction and paired replication checks."""

import unittest

from reference_model.environment import DemandTape, Environment, WorldConfig, make_miners
from reference_model.experiments import derive_seed, describe_paired, shadow_fee_tape


class ExperimentTests(unittest.TestCase):
    def test_shadow_fee_path_excludes_future_arrivals(self):
        cfg = WorldConfig(horizon=10.0, base_block_rate=1e-9)
        tape = DemandTape((0,)*cfg.ticks, ((5.1, 0.08, 0),))
        shadow = shadow_fee_tape(cfg, make_miners(), tape, seed=19)
        self.assertTrue(all(f == 0 for f in shadow.external_fee_path[:21]))
        self.assertGreater(shadow.external_fee_path[21], 0)

    def test_external_path_is_shared_and_not_consumed_by_actual_actions(self):
        cfg = WorldConfig(horizon=10.0, feedback=False)
        tape = DemandTape((0,)*cfg.ticks, (), (0.2,)*cfg.ticks)
        active = Environment(cfg, make_miners(), 20, tape=tape)
        inactive = Environment(cfg, make_miners(), 20, tape=tape)
        for _ in range(20):
            active.step([2]*5)
            inactive.step([0]*5)
        self.assertEqual(active.observe(0).available_fee, inactive.observe(0).available_fee)
        self.assertEqual(inactive.time, 5.0)
        self.assertEqual(sum(inactive.blocks), 0)

    def test_domain_separated_seed_is_stable(self):
        self.assertEqual(derive_seed(7, 'train', 1), derive_seed(7, 'train', 1))
        self.assertNotEqual(derive_seed(7, 'train', 1), derive_seed(7, 'test', 1))

    def test_paired_bootstrap_retains_known_constant_interaction(self):
        result = describe_paired([0.25]*10, 100, seed=41)
        self.assertEqual(result['mean'], 0.25)
        self.assertEqual(result['ci_low'], 0.25)
        self.assertEqual(result['ci_high'], 0.25)
        self.assertEqual(result['independent_bundles'], 10)


if __name__ == '__main__':
    unittest.main()
