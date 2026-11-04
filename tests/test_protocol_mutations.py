import unittest

from powstudy.protocol import retarget_target
from powstudy.protocol_validation import (
    _fault_mutants,
    mutation_sensitivity_report,
    target_property_results,
)


class RetargetMutationSensitivityTests(unittest.TestCase):
    def test_reference_passes_all_target_properties(self):
        self.assertTrue(all(target_property_results(retarget_target).values()))

    def test_each_fault_mutant_is_rejected_by_its_target_property(self):
        expected_failures = {
            "reversed_direction": "slow_epoch_target_increases",
            "missing_lower_bound": "fast_epoch_bound_applies",
            "missing_upper_bound": "slow_epoch_bound_applies",
            "missing_pow_limit": "pow_limit_bound_applies",
        }
        for name, mutant in _fault_mutants().items():
            with self.subTest(mutant=name):
                results = target_property_results(mutant)
                self.assertFalse(results[expected_failures[name]])

    def test_mutation_report_accounts_for_all_injected_faults(self):
        report = mutation_sensitivity_report()
        self.assertEqual(report["faults_injected"], 4)
        self.assertEqual(report["faults_rejected"], 4)
        self.assertTrue(report["all_faults_rejected"])


if __name__ == "__main__":
    unittest.main()
