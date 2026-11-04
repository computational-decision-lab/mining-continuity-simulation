import unittest

from powstudy.block_sample import split_height_gaps


class HeightAwareGapTests(unittest.TestCase):
    def test_excludes_nonconsecutive_heights_but_keeps_timestamp_anomalies(self):
        rows = [
            {"avgHeight": 101, "timestamp": 900},
            {"avgHeight": 100, "timestamp": 1000},
            {"avgHeight": 103, "timestamp": 2500},
        ]

        consecutive, excluded = split_height_gaps(rows)

        self.assertEqual(
            consecutive,
            [
                {
                    "height_from": 100,
                    "height_to": 101,
                    "height_delta": 1,
                    "timestamp_delta_seconds": -100,
                }
            ],
        )
        self.assertEqual(
            excluded,
            [
                {
                    "height_from": 101,
                    "height_to": 103,
                    "height_delta": 2,
                    "timestamp_delta_seconds": 1600,
                }
            ],
        )

    def test_duplicate_heights_fail_closed(self):
        rows = [
            {"avgHeight": 100, "timestamp": 1000},
            {"avgHeight": 100, "timestamp": 1100},
        ]
        with self.assertRaisesRegex(ValueError, "duplicate heights"):
            split_height_gaps(rows)


if __name__ == "__main__":
    unittest.main()
