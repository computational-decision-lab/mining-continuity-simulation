#!/usr/bin/env python3
"""Freeze an exact block-level fee sample from the public mempool.space API."""
from __future__ import annotations

import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "public_calibration"
URL = "https://mempool.space/api/v1/mining/blocks/fees/3d"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    req = Request(URL, headers={"User-Agent": "pow-fee-granularity-check/1.0"})
    with urlopen(req, timeout=30) as response:
        rows = json.load(response)
    path = OUT / "mempool_blocks_fees_3d.json"
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    fees = [float(row["avgFees"]) for row in rows]
    timestamps = [int(row["timestamp"]) for row in rows]
    summary = {
        "retrieved_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "source_url": URL,
        "interpretation": "The 3-day endpoint returns exact fees for each included block according to the API documentation; this is a recent validation sample, not a historical replacement for the Coin Metrics daily input.",
        "blocks": len(rows),
        "first_height": min(int(row["avgHeight"]) for row in rows),
        "last_height": max(int(row["avgHeight"]) for row in rows),
        "first_timestamp": min(timestamps),
        "last_timestamp": max(timestamps),
        "fee_sat_mean": statistics.mean(fees),
        "fee_sat_median": statistics.median(fees),
        "fee_sat_p90": sorted(fees)[int(0.9 * (len(fees) - 1))],
        "fee_sat_min": min(fees),
        "fee_sat_max": max(fees),
        "fee_sat_sd": statistics.stdev(fees) if len(fees) > 1 else 0.0,
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (OUT / "mempool_blocks_fees_3d_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
