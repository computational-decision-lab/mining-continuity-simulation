import unittest

from powstudy.protocol import retarget_target
from powstudy.protocol_validation import metamorphic_property_results


class ProtocolMetamorphicTests(unittest.TestCase):
    def test_protocol_relations_hold_for_reference(self):
        checks = metamorphic_property_results(retarget_target)
        self.assertTrue(all(checks.values()))

    def test_mutant_breaking_upper_clip_is_detected(self):
        def no_upper_clip(old, actual, target, limit):
            bounded = max(target // 4, actual)
            return min(limit, old * bounded // target)

        checks = metamorphic_property_results(no_upper_clip)
        self.assertFalse(checks["upper_clipping_idempotent"])


if __name__ == "__main__":
    unittest.main()
