import json
import tempfile
import unittest
from pathlib import Path
from data.coinmetrics import normalize, summarize, write_snapshot


class CoinMetricsTests(unittest.TestCase):
    def rows(self):
        return [
            {'asset':'btc','time':'2020-01-02T00:00:00Z','BlkCnt':'10','FeeTotNtv':'2','IssTotNtv':'125'},
            {'asset':'btc','time':'2020-01-01T00:00:00Z','BlkCnt':'10','FeeTotNtv':'1','IssTotNtv':'125'},
        ]

    def test_normalize_sorts_and_summarizes(self):
        rows=normalize(self.rows())
        self.assertEqual([r['date'] for r in rows], ['2020-01-01','2020-01-02'])
        self.assertEqual(summarize(rows)['total_blocks'],20)
        self.assertAlmostEqual(summarize(rows)['fee_per_block_p50_btc'],.15)

    def test_snapshot_has_content_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest=write_snapshot(Path(tmp)/'snapshot',self.rows(),[],'2020-01-01','2020-01-03')
            loaded=json.loads((Path(tmp)/'snapshot/manifest.json').read_text())
            self.assertEqual(loaded['normalized_sha256'],manifest['normalized_sha256'])

    def test_rejects_duplicate_dates(self):
        with self.assertRaises(ValueError):
            normalize(self.rows()+[self.rows()[0]])


if __name__ == '__main__':
    unittest.main()
