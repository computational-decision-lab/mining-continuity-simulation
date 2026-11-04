#!/usr/bin/env python3
"""Hold readiness and switching charges fixed while reusing mechanism paths."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from powstudy.calibration import load_snapshot
from powstudy.simulator import StudyConfig, run

SOURCE = ROOT / "results" / "headline"
OUTPUT = ROOT / "results" / "transition_cost_control_20261030_checked"


def metrics(record: dict, trace: np.ndarray) -> dict[str, float | None]:
    measured = trace[record["config"]["warmup_days"]:]
    total = record["summary"]["elapsed_hours"] * 6
    active = float(measured[:, 2].sum())
    capacity = float(measured[:, 0].sum())
    return {
        "active_capacity": capacity / total,
        "positive_share": active / total,
        "conditional_capacity": capacity / active if active else None,
        "conditional_hhi": float(measured[:, 1].sum() / active) if active else None,
    }


def main() -> None:
    _, loads, splits, snapshot = load_snapshot(ROOT / "data/snapshots/coinmetrics_btc_20261013")
    mean_fee = float(loads[splits["calibration"]].mean())
    records = [json.loads(line) for line in (SOURCE / "runs.jsonl").read_text().splitlines() if line]
    selected = [r for r in records if r["family"] == "mechanism_factorial"
                and r["config"]["endogenous_fees"]
                and r["config"]["adjust_difficulty"]]
    by_spread = {(r["config"]["cost_spread"], r["replicate"]): r for r in selected}
    if len(selected) != 60:
        raise ValueError(f"Expected 60 queue+retarget runs, got {len(selected)}")

    rows = []
    for replicate in range(30):
        paired = {}
        for spread in (1.0, 3.0):
            record = by_spread[(spread, replicate)]
            config = StudyConfig(**record["config"])
            path = SOURCE / "trajectories" / f"{record['run_id']}.npz"
            with np.load(path) as saved:
                replay = run(config, saved["fee_path"].copy(), mean_fee,
                             300000 + replicate, [2] * 5,
                             transition_cost_basis="mean_cost")
                paired[spread] = metrics(record, replay["trace"])
            rows.append({"replicate": replicate, "spread": spread, **paired[spread]})

    OUTPUT.mkdir(parents=True, exist_ok=False)
    with (OUTPUT / "cells.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    contrasts = []
    for metric in ("active_capacity", "positive_share", "conditional_capacity", "conditional_hhi"):
        paired_values = []
        for replicate in range(30):
            left = next(row[metric] for row in rows
                        if row["replicate"] == replicate and row["spread"] == 1.0)
            right = next(row[metric] for row in rows
                         if row["replicate"] == replicate and row["spread"] == 3.0)
            if left is not None and right is not None:
                paired_values.append((float(left), float(right)))
        if not paired_values:
            contrasts.append({"metric": metric, "n": 0, "mean": None,
                              "ci_low": None, "ci_high": None})
            continue
        left = np.array([value[0] for value in paired_values], dtype=float)
        right = np.array([value[1] for value in paired_values], dtype=float)
        differences = right - left
        rng = np.random.default_rng(20261030 + len(contrasts))
        draws = differences[rng.integers(0, len(differences), (5000, len(differences)))].mean(axis=1)
        contrasts.append({"metric": metric, "n": len(differences), "mean": float(differences.mean()),
                          "ci_low": float(np.quantile(draws, .025)),
                          "ci_high": float(np.quantile(draws, .975))})
    (OUTPUT / "paired_contrasts.json").write_text(json.dumps(contrasts, indent=2) + "\n")
    (OUTPUT / "manifest.json").write_text(json.dumps({
        "source_result": "results/headline",
        "source_fee_snapshot_sha256": snapshot["normalized_sha256"],
        "replicates": 30,
        "transition_cost_basis": "capacity-weighted mean cost, common across groups and cost-spread treatments",
        "all_other_simulator_inputs_and_random_tapes_reused": True,
        "purpose": "Sensitivity diagnostic for cost-proportional switching and readiness-transition charges",
    }, indent=2) + "\n")
    print(json.dumps(contrasts, indent=2))


if __name__ == "__main__":
    main()
