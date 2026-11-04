#!/usr/bin/env python3
"""Generate descriptive fee-composition macros for the CAAW draft."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "snapshots" / "coinmetrics_btc_20261013" / "btc_daily.csv"
OUT = ROOT / "paper" / "generated" / "caaw_empirical.tex"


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
        "\\newcommand{\\CAAWEarlyN}{%d}\n"
        "\\newcommand{\\CAAWEarlyMean}{%.2f}\n"
        "\\newcommand{\\CAAWEarlyMedian}{%.2f}\n"
        "\\newcommand{\\CAAWMiddleN}{%d}\n"
        "\\newcommand{\\CAAWMiddleMean}{%.2f}\n"
        "\\newcommand{\\CAAWMiddleMedian}{%.2f}\n"
        "\\newcommand{\\CAAWPostN}{%d}\n"
        "\\newcommand{\\CAAWPostMean}{%.2f}\n"
        "\\newcommand{\\CAAWPostMedian}{%.2f}\n"
        "\\newcommand{\\CAAWRecentN}{%d}\n"
        "\\newcommand{\\CAAWRecentMean}{%.2f}\n"
        "\\newcommand{\\CAAWRecentMedian}{%.2f}\n" % (
            stats["Early"]["n"], 100 * stats["Early"]["mean"], 100 * stats["Early"]["median"],
            stats["Middle"]["n"], 100 * stats["Middle"]["mean"], 100 * stats["Middle"]["median"],
            stats["PostHalving"]["n"], 100 * stats["PostHalving"]["mean"], 100 * stats["PostHalving"]["median"],
            stats["Recent"]["n"], 100 * stats["Recent"]["mean"], 100 * stats["Recent"]["median"],
        )
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
