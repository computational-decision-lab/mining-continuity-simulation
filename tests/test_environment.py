"""Economic accounting, calendar clocks, causal demand and learning safeguards."""

import unittest
from dataclasses import replace
from math import sqrt
from statistics import mean

from reference_model.environment import DemandTape, Environment, WorldConfig, make_miners, retarget_ease
from reference_model.policies import ConstantPolicy, QPolicy, ThresholdPolicy


def rollout(env, policies):
    while env.tick < env.config.ticks:
        obs = [env.observe(i) for i in range(len(policies))]
        env.step([policy.act(o) for policy, o in zip(policies, obs)])
    return env.summary()


class EnvironmentTests(unittest.TestCase):
    def test_cost_spread_and_rank_permutation_preserve_weighted_mean(self):
        for spread in (1, 2, 5):
            for seed in (None, 1, 42):
                miners = make_miners(0.85, spread, seed)
                self.assertAlmostEqual(sum(m.hashrate*m.unit_cost for m in miners), 0.85)
                if spread > 1:
                    self.assertAlmostEqual(max(m.unit_cost for m in miners)/min(m.unit_cost for m in miners), spread)

    def test_zero_hashrate_advances_time_and_keeps_unavoidable_costs(self):
        cfg = WorldConfig(horizon=10.0)
        miners = make_miners()
        env = Environment(cfg, miners, seed=42)
        result = rollout(env, [ConstantPolicy(0) for _ in miners])
        self.assertEqual(result['blocks'], 0)
        self.assertEqual(result['elapsed_time'], 10)
        self.assertEqual(result['zero_hashrate_duration'], 10)
        self.assertGreater(result['final_queue_size'], 0)
        self.assertGreater(result['common_fixed_cost'], 0)
        self.assertIsNone(result['active_hashrate_hhi'])
        self.assertLess(result['net_profit'], 0)

    def test_reentry_without_a_block_or_difficulty_epoch(self):
        cfg = WorldConfig(horizon=20.0, participation_interval=5.0)
        miners = make_miners()
        env = Environment(cfg, miners, seed=1)
        for _ in range(20):
            env.step([0]*len(miners))
        self.assertEqual(env.time, 5.0)
        self.assertEqual(sum(env.blocks), 0)
        self.assertTrue(env.observe(0).participation_due)
        self.assertIn(2, env.observe(0).allowed_actions)
        env.step([2]*len(miners))
        self.assertEqual(sum(env.entries), 5)
        self.assertTrue(all(env.running))

    def test_fee_and_profit_conservation_and_capacity_bound(self):
        cfg = WorldConfig(horizon=80.0)
        miners = make_miners()
        env = Environment(cfg, miners, seed=20)
        result = rollout(env, [ThresholdPolicy(m, cfg) for m in miners])
        self.assertAlmostEqual(result['fee_conservation_error'], 0.0, places=9)
        self.assertEqual(result['arrived_transactions'], result['included_transactions']+result['final_queue_size'])
        revenue = result['gross_subsidy']+result['gross_fees']
        total_cost = sum(v for key, v in result.items() if key.endswith('_cost'))
        self.assertAlmostEqual(result['net_profit'], revenue-total_cost)
        self.assertLessEqual(max(env.rewards, default=0), cfg.base_subsidy*cfg.subsidy_s+cfg.block_capacity*cfg.fee_max+1e-10)

    def test_constant_reward_matches_poisson_revenue_per_calendar_time(self):
        cfg = WorldConfig(horizon=20, subsidy_s=1, feedback=False, external_fees=(0.2, 0.2))
        miners = make_miners()
        rewards = []
        for seed in range(250):
            env = Environment(cfg, miners, seed)
            result = rollout(env, [ConstantPolicy(2) for _ in miners])
            rewards.append((result['gross_subsidy']+result['gross_fees'])/cfg.horizon)
        expected = cfg.base_block_rate*cfg.initial_ease*(cfg.base_subsidy+0.2)
        se = (cfg.base_subsidy+0.2)*sqrt(cfg.base_block_rate*cfg.initial_ease/(250*cfg.horizon))
        self.assertLess(abs(mean(rewards)-expected), 4*se)

    def test_retarget_direction_and_clamp(self):
        self.assertEqual(retarget_ease(1, 40, 20, 1), 2)
        self.assertEqual(retarget_ease(1, 10, 20, 1), 0.5)
        self.assertEqual(retarget_ease(1, 200, 20, 1), 4)
        self.assertEqual(retarget_ease(1, 1, 20, 1), 0.25)

    def test_episode_reproducibility(self):
        cfg = WorldConfig(horizon=30)
        miners = make_miners()
        def run():
            env = Environment(cfg, miners, 19)
            return rollout(env, [ThresholdPolicy(m, cfg) for m in miners])
        self.assertEqual(run(), run())

    def test_future_arrivals_are_not_visible_at_time_zero(self):
        cfg = WorldConfig(horizon=10)
        future = DemandTape(tuple(0 for _ in range(cfg.ticks)), ((5.0, 0.08, 0),))
        env = Environment(cfg, make_miners(), 2, tape=future)
        self.assertEqual(env.observe(0).available_fee, 0)
        self.assertEqual(env.observe(0).queue_size, 0)

    def test_training_frozen_during_evaluation(self):
        cfg = WorldConfig(horizon=10)
        miners = make_miners()
        env = Environment(cfg, miners, 2)
        policy = QPolicy(miners[0], cfg, 2)
        obs = env.observe(0)
        policy.update(obs, 2, 0.1, obs)
        policy.freeze()
        before_q, before_visits = dict(policy.q), dict(policy.visits)
        for _ in range(100):
            policy.act(obs)
        self.assertEqual(policy.q, before_q)
        self.assertEqual(policy.visits, before_visits)
        with self.assertRaises(RuntimeError):
            policy.update(obs, 2, 0.1, obs)

    def test_calendar_horizon_validation(self):
        with self.assertRaises(ValueError):
            WorldConfig(horizon=1.1, dt=0.25)
        with self.assertRaises(ValueError):
            WorldConfig(fee_max=float('inf'))


if __name__ == '__main__':
    unittest.main()
