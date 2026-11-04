import unittest
import numpy as np

from powstudy.protocol import (
    MAINNET_ADJUSTMENT_INTERVAL_BLOCKS,
    MAINNET_TARGET_SPACING_SECONDS,
    MAINNET_TARGET_SPAN_SECONDS,
    decode_compact,
    encode_compact,
    retarget_difficulty,
    retarget_ease,
    retarget_target,
)


class ProtocolReferenceTests(unittest.TestCase):
    def test_retarget_grid_is_monotone_and_ease_inverts_difficulty(self):
        target_span = MAINNET_TARGET_SPAN_SECONDS
        previous_target = -1
        grid = np.unique(np.rint(np.linspace(1, 8 * target_span, 2163)).astype(np.int64))
        self.assertEqual(len(grid), 2163)
        for actual in grid:
            target = retarget_target(1_000, actual, target_span, 100_000)
            ease = retarget_ease(1.0, actual, target_span)
            difficulty = retarget_difficulty(1.0, actual, target_span)
            self.assertGreaterEqual(target, previous_target)
            self.assertAlmostEqual(ease * difficulty, 1.0, places=12)
            self.assertGreaterEqual(ease, 0.25)
            self.assertLessEqual(ease, 4.0)
            previous_target = target

    def test_slow_epoch_moves_target_up_and_difficulty_down(self):
        target = 1000
        self.assertEqual(retarget_target(target, 2_000, 1_000, 10_000), 2_000)
        self.assertGreater(retarget_ease(1.0, 2_000, 1_000), 1.0)
        self.assertLess(retarget_difficulty(1.0, 2_000, 1_000), 1.0)

    def test_fast_epoch_is_bounded(self):
        self.assertEqual(retarget_target(1_000, 1, 1_000, 10_000), 250)
        self.assertEqual(retarget_target(1_000, 100_000, 1_000, 10_000), 4_000)

    def test_mainnet_span_boundaries_are_explicit(self):
        target_span = MAINNET_TARGET_SPAN_SECONDS
        self.assertEqual(MAINNET_TARGET_SPACING_SECONDS, 600)
        self.assertEqual(MAINNET_ADJUSTMENT_INTERVAL_BLOCKS, 2016)
        self.assertEqual(target_span, 1_209_600)
        self.assertEqual(target_span // 4, 302_400)
        self.assertEqual(target_span * 4, 4_838_400)
        self.assertEqual(retarget_target(1_000, target_span // 4, target_span, 100_000), 250)
        self.assertEqual(retarget_target(1_000, target_span // 4 - 1, target_span, 100_000), 250)
        self.assertEqual(retarget_target(1_000, target_span, target_span, 100_000), 1_000)
        self.assertEqual(retarget_target(1_000, target_span * 4, target_span, 100_000), 4_000)
        self.assertEqual(retarget_target(1_000, target_span * 4 + 1, target_span, 100_000), 4_000)

    def test_genesis_compact_target_round_trip(self):
        nbits = 0x1D00FFFF
        target = decode_compact(nbits)
        self.assertEqual(encode_compact(target), nbits)
        self.assertGreater(target, 0)

    def test_compact_encoding_handles_sign_bit_boundary(self):
        value = 0x80FFFF
        encoded = encode_compact(value)
        # Compact encoding drops low-order bits when it crosses a byte boundary.
        self.assertEqual(decode_compact(encoded), value & ~0xFF)


if __name__ == "__main__":
    unittest.main()
