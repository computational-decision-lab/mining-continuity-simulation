"""Check economic identities against analytic and exhaustive solutions."""

import unittest
from dataclasses import replace

from reference_model.mdp import OperatingModel, enumerate_policies, evaluate_policy, solve


class OperatingTests(unittest.TestCase):
    def model(self, **kwargs):
        defaults = dict(fees=(0.1, 0.6), transition=((0.9, 0.1), (0.2, 0.8)),
                        subsidy=0.5, hashrate=0.3, unit_cost=0.9, beta=0.94)
        defaults.update(kwargs)
        return OperatingModel(**defaults)

    def test_value_iteration_against_all_stationary_policies(self):
        model = self.model(common_cost=0.02, on_fixed_cost=0.03,
                           off_fixed_cost=0.01, on_switch_cost=0.08,
                           off_switch_cost=0.02)
        solution = solve(model)
        evaluated = evaluate_policy(model, solution.policy)
        for lhs, rhs in zip(solution.values, evaluated):
            self.assertAlmostEqual(lhs, rhs, places=8)
        for _, candidate in enumerate_policies(model):
            for optimal, alternative in zip(solution.values, candidate):
                self.assertGreaterEqual(optimal+1e-8, alternative)
        self.assertLess(solution.bellman_residual, 1e-10)

    def test_zero_switch_cost_recovers_incremental_profit_rule(self):
        model = self.model(on_fixed_cost=0.03, off_fixed_cost=0.01)
        solution = solve(model)
        for z in range(2):
            should_mine = int(model.reward(z, 0, 1) > model.reward(z, 0, 0))
            self.assertEqual(solution.policy[2*z], should_mine)
            self.assertEqual(solution.policy[2*z+1], should_mine)

    def test_on_and_off_charges_follow_actual_transitions(self):
        model = self.model(on_switch_cost=0.08, off_switch_cost=0.02)
        self.assertAlmostEqual(model.reward(0, 1, 1)-model.reward(0, 0, 1), 0.08)
        self.assertAlmostEqual(model.reward(0, 0, 0)-model.reward(0, 1, 0), 0.02)

    def test_one_state_hysteresis_matches_exact_boundaries(self):
        # beta=.9, k_on=.5, k_off=.25, h=.5: g=.5*(S-.8).
        # Exact turn-on boundary S=.9; exact turn-off S=.75.
        model = self.model(fees=(0.2,), transition=((1.0,),), subsidy=0.8,
                           unit_cost=1.0, hashrate=0.5, beta=0.9,
                           on_switch_cost=0.5, off_switch_cost=0.25)
        self.assertEqual(solve(replace(model, subsidy=0.91)).policy, (1, 1))
        self.assertEqual(solve(replace(model, subsidy=0.85)).policy, (0, 1))
        self.assertEqual(solve(replace(model, subsidy=0.74)).policy, (0, 0))

    def test_unavoidable_cost_remains_when_waiting(self):
        model = self.model(fees=(0.0,), transition=((1.0,),), subsidy=0.0,
                           common_cost=0.04, off_fixed_cost=0.01, beta=0.9)
        solution = solve(model)
        self.assertEqual(solution.policy, (0, 0))
        self.assertAlmostEqual(solution.values[0], -0.05/(1-0.9), places=8)

    def test_common_cost_does_not_change_operating_decision(self):
        model = self.model(on_switch_cost=0.08, off_switch_cost=0.02)
        plain, costly = solve(model), solve(replace(model, common_cost=0.2))
        self.assertEqual(plain.policy, costly.policy)
        for a, b in zip(plain.values, costly.values):
            self.assertAlmostEqual(a-b, 0.2*model.dt/(1-model.beta), places=8)

    def test_invalid_infinite_horizon_or_distribution_rejected(self):
        with self.assertRaises(ValueError):
            self.model(beta=1.0)
        with self.assertRaises(ValueError):
            self.model(transition=((0.9, 0.9), (0.2, 0.8)))
        with self.assertRaises(ValueError):
            self.model(fees=(float('inf'), 0.6))


if __name__ == '__main__':
    unittest.main()
