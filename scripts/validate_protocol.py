#!/usr/bin/env python3
"""Run protocol-direction and block-gap audit checks for the ICBC paper."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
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
from powstudy.protocol_validation import (
    metamorphic_property_results,
    mutation_sensitivity_report,
    target_property_results,
)
from powstudy.block_sample import split_height_gaps

SAMPLE = ROOT / "data" / "public_calibration" / "mempool_blocks_fees_3d.json"
OUT = ROOT / "results" / "icbc_protocol_validation.json"


def main() -> None:
    rows = json.loads(SAMPLE.read_text())
    rows = sorted(rows, key=lambda row: int(row["avgHeight"]))
    consecutive_pairs, excluded_pairs = split_height_gaps(rows)
    gaps = [pair["timestamp_delta_seconds"] for pair in consecutive_pairs]
    positive = np.asarray(sorted(gap for gap in gaps if gap > 0), dtype=float)
    target = decode_compact(0x1D00FFFF)
    # Bitcoin Mainnet: 2016 blocks x 600 seconds = two weeks.
    target_span = MAINNET_TARGET_SPAN_SECONDS
    grid = np.unique(np.rint(np.linspace(1, 8 * target_span, 2163)).astype(np.int64))
    if len(grid) != 2163:
        raise AssertionError("span grid lost integer points")
    previous_target = -1
    grid_ok = True
    grid_points = 0
    for actual in grid:
        updated = retarget_target(1_000, actual, target_span, 100_000)
        ease = retarget_ease(1.0, actual, target_span)
        difficulty = retarget_difficulty(1.0, actual, target_span)
        grid_ok &= updated >= previous_target and abs(ease * difficulty - 1.0) < 1e-12
        grid_ok &= 0.25 <= ease <= 4.0
        previous_target = updated
        grid_points += 1
    lower = target_span // 4
    upper = target_span * 4
    boundary_checks = {
        "mainnet_lower_span_below": retarget_target(1_000, lower - 1, target_span, 100_000) == 250,
        "mainnet_lower_span": retarget_target(1_000, lower, target_span, 100_000) == 250,
        "mainnet_target_span": retarget_target(1_000, target_span, target_span, 100_000) == 1_000,
        "mainnet_upper_span": retarget_target(1_000, upper, target_span, 100_000) == 4_000,
        "mainnet_upper_span_above": retarget_target(1_000, upper + 1, target_span, 100_000) == 4_000,
        "mainnet_target_spacing": MAINNET_TARGET_SPACING_SECONDS == 600,
        "mainnet_adjustment_interval": (
            MAINNET_ADJUSTMENT_INTERVAL_BLOCKS
            == target_span // MAINNET_TARGET_SPACING_SECONDS
        ),
    }
    checks = {
        **target_property_results(retarget_target),
        **metamorphic_property_results(retarget_target),
        "genesis_compact_round_trip": encode_compact(target) == 0x1D00FFFF,
        "sample_heights_unique_and_gap_filter_consistent": (
            len({int(row["avgHeight"]) for row in rows}) == len(rows)
            and all(pair["height_delta"] == 1 for pair in consecutive_pairs)
            and all(pair["height_delta"] > 1 for pair in excluded_pairs)
            and len(consecutive_pairs) + len(excluded_pairs) == max(0, len(rows) - 1)
        ),
        "span_grid_monotone_and_inverse": bool(grid_ok),
        **boundary_checks,
    }
    mutation_report = mutation_sensitivity_report()
    checks["mutation_faults_rejected"] = mutation_report["all_faults_rejected"]
    if not all(checks.values()):
        raise SystemExit(json.dumps(checks, indent=2))
    summary = {
        "retrieved_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "source": "data/public_calibration/mempool_blocks_fees_3d.json",
        "source_sha256": hashlib.sha256(SAMPLE.read_bytes()).hexdigest(),
        "blocks": len(rows),
        "adjacent_record_pairs": max(0, len(rows) - 1),
        "consecutive_height_pairs": len(consecutive_pairs),
        "excluded_nonconsecutive_height_pairs": len(excluded_pairs),
        "excluded_pair_details": excluded_pairs,
        "nonpositive_consecutive_height_gaps": sum(gap <= 0 for gap in gaps),
        "positive_gap_pairs": len(positive),
        "span_grid_points": grid_points,
        "target_span_seconds": target_span,
        "target_span_lower_bound_seconds": lower,
        "target_span_upper_bound_seconds": upper,
        "target_spacing_seconds": MAINNET_TARGET_SPACING_SECONDS,
        "adjustment_interval_blocks": MAINNET_ADJUSTMENT_INTERVAL_BLOCKS,
        "positive_gap_mean_seconds": float(np.mean(positive)),
        "positive_gap_median_seconds": float(np.quantile(positive, .50, method="linear")),
        "positive_gap_p95_seconds": float(np.quantile(positive, .95, method="linear")),
        "positive_gap_p99_seconds": float(np.quantile(positive, .99, method="linear")),
        "positive_gap_max_seconds": float(np.max(positive)),
        "percentile_method": "numpy_linear",
        "protocol_checks": checks,
        "metamorphic_checks": metamorphic_property_results(retarget_target),
        "mutation_sensitivity": mutation_report,
        "interpretation": "Header-time smoke test and independent retarget reference; not a historical causal estimate.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
