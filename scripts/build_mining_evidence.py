#!/usr/bin/env python3
"""Generate descriptive fee-composition macros for the mining study."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "snapshots" / "coinmetrics_btc_20261013" / "btc_daily.csv"
OUT = ROOT / "paper" / "generated" / "mining_empirical.tex"


def main() -> None:
    rows = list(csv.DictReader(SOURCE.open()))
    windows = [
        ("Early", "2015-01-01", "2019-01-01"),
        ("Middle", "2019-01-01", "2022-01-01"),
        ("PostHalving", "2022-01-01", "2024-01-01"),
        ("Recent", "2024-01-01", "2026-10-02"),
    ]
    stats = {}
    for label, start, end in windows:
        values = []
        for row in rows:
            if not start <= row["date"] < end:
                continue
            fees = float(row["FeeTotNtv"])
            issuance = float(row["IssTotNtv"])
            if fees + issuance > 0:
                values.append(fees / (fees + issuance))
        stats[label] = {"n": len(values), "mean": statistics.mean(values),
                        "median": statistics.median(values)}
    OUT.write_text(
        "\\newcommand{\\FeeShareEarlyN}{%d}\n"
        "\\newcommand{\\FeeShareEarlyMean}{%.2f}\n"
        "\\newcommand{\\FeeShareEarlyMedian}{%.2f}\n"
        "\\newcommand{\\FeeShareMiddleN}{%d}\n"
        "\\newcommand{\\FeeShareMiddleMean}{%.2f}\n"
        "\\newcommand{\\FeeShareMiddleMedian}{%.2f}\n"
        "\\newcommand{\\FeeSharePostN}{%d}\n"
        "\\newcommand{\\FeeSharePostMean}{%.2f}\n"
        "\\newcommand{\\FeeSharePostMedian}{%.2f}\n"
        "\\newcommand{\\FeeShareRecentN}{%d}\n"
        "\\newcommand{\\FeeShareRecentMean}{%.2f}\n"
        "\\newcommand{\\FeeShareRecentMedian}{%.2f}\n" % (
            stats["Early"]["n"], 100 * stats["Early"]["mean"], 100 * stats["Early"]["median"],
            stats["Middle"]["n"], 100 * stats["Middle"]["mean"], 100 * stats["Middle"]["median"],
            stats["PostHalving"]["n"], 100 * stats["PostHalving"]["mean"], 100 * stats["PostHalving"]["median"],
            stats["Recent"]["n"], 100 * stats["Recent"]["mean"], 100 * stats["Recent"]["median"],
        )
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
