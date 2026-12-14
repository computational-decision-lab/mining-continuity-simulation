#!/usr/bin/env python3
"""Quantify path-level Monte Carlo precision for the mining mechanism factorial."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "headline"
RUNS = RESULTS / "runs.jsonl"
OUT_JSON = RESULTS / "precision_analysis.json"
OUT_TEX = ROOT / "paper" / "generated" / "mining_precision_table.tex"
SEED = 20261102
BOOTSTRAPS = 20_000
WORLD_FLAGS = {
    "external_fixed": (False, False),
    "external_retarget": (False, True),
    "queue_fixed": (True, False),
    "queue_retarget": (True, True),
}


def percentile_result(samples: np.ndarray, point: float, n: int) -> dict[str, float | int]:
    low, high = np.quantile(samples, [0.025, 0.975])
    half_width = float(max(point - low, high - point))
    target = 0.10 * abs(point)
    sd_path = float(np.std(samples, ddof=1) * np.sqrt(n))
    n_target = None if target == 0 else int(np.ceil((1.96 * sd_path / target) ** 2))
    return {
        "n": n,
        "estimate": float(point),
        "ci_low": float(low),
        "ci_high": float(high),
        "ci_half_width": half_width,
        "bootstrap_sd": float(np.std(samples, ddof=1)),
        "projected_n_for_10pct_relative_half_width": n_target,
    }


def load_cells() -> dict[str, dict[float, dict[str, np.ndarray]]]:
    rows = [json.loads(line) for line in RUNS.read_text().splitlines() if line.strip()]
    cells: dict[str, dict[float, dict[str, np.ndarray]]] = {}
    for world, (fees, retarget) in WORLD_FLAGS.items():
        cells[world] = {}
        for spread in (1.0, 3.0):
            selected = [
                row for row in rows
                if bool(row["config"]["endogenous_fees"]) == fees
                and bool(row["config"]["adjust_difficulty"]) == retarget
                and float(row["config"]["cost_spread"]) == spread
            ]
            selected.sort(key=lambda row: int(row["replicate"]))
            if len(selected) != 80:
                raise ValueError(f"{world=} {spread=} expected 80 paths, found {len(selected)}")
            h = np.asarray([row["summary"]["active_hashrate"] for row in selected], dtype=float)
            p = 1.0 - np.asarray([row["summary"]["zero_hashrate_share"] for row in selected], dtype=float)
            hhi_raw = [row["summary"]["active_hhi"] for row in selected]
            hhi = np.asarray([np.nan if value is None else float(value) for value in hhi_raw])
            h[np.abs(h) < 1e-12] = 0.0
            p[np.abs(p) < 1e-12] = 0.0
            if np.any((p < 0) | (p > 1)):
                raise ValueError("positive-activity shares outside [0, 1]")
            if np.any(np.abs(h[~np.isnan(hhi)]) > p[~np.isnan(hhi)] + 1e-10):
                raise ValueError("active capacity cannot exceed positive-activity share")
            cells[world][spread] = {"h": h, "p": p, "hhi": hhi}
    return cells


def summarize_world(cell: dict[float, dict[str, np.ndarray]], seed: int) -> dict[str, object]:
    h0, h1 = cell[1.0]["h"], cell[3.0]["h"]
    p0, p1 = cell[1.0]["p"], cell[3.0]["p"]
    if len(h0) != len(h1):
        raise ValueError("paired path dimensions differ")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(h0), size=(BOOTSTRAPS, len(h0)))
    h0b, h1b = h0[picks], h1[picks]
    p0b, p1b = p0[picks], p1[picks]
    m0, m1 = h0b.mean(axis=1), h1b.mean(axis=1)
    q0, q1 = p0b.mean(axis=1), p1b.mean(axis=1)
    c0 = np.divide(m0, q0, out=np.full_like(m0, np.nan), where=q0 > 0)
    c1 = np.divide(m1, q1, out=np.full_like(m1, np.nan), where=q1 > 0)
    pooled_c0 = float(h0.mean() / p0.mean())
    pooled_c1 = float(h1.mean() / p1.mean())
    estimates = {
        "mean_active_capacity": (
            float(h1.mean() - h0.mean()), h1b.mean(axis=1) - h0b.mean(axis=1), len(h0)
        ),
        "positive_activity_share": (
            float(p1.mean() - p0.mean()), p1b.mean(axis=1) - p0b.mean(axis=1), len(p0)
        ),
        "pooled_conditional_capacity": (
            pooled_c1 - pooled_c0, c1 - c0, len(h0)
        ),
        "activity_share_shapley": (
            0.5 * (pooled_c0 + pooled_c1) * (p1.mean() - p0.mean()),
            0.5 * (c0 + c1) * (q1 - q0), len(h0)
        ),
        "conditional_capacity_shapley": (
            0.5 * (p0.mean() + p1.mean()) * (pooled_c1 - pooled_c0),
            0.5 * (q0 + q1) * (c1 - c0), len(h0)
        ),
    }
    out: dict[str, object] = {
        "n_paths": len(h0), "bootstrap_replicates": BOOTSTRAPS, "metrics": {}
    }
    for name, (point, draws, n) in estimates.items():
        if not np.isfinite(draws).all():
            raise ValueError(f"non-finite bootstrap estimates for {name}")
        out["metrics"][name] = percentile_result(draws, point, n)
    hhi0, hhi1 = cell[1.0]["hhi"], cell[3.0]["hhi"]
    valid = ~np.isnan(hhi0) & ~np.isnan(hhi1)
    if valid.sum() < 2:
        out["metrics"]["conditional_active_hhi"] = {"n": int(valid.sum()), "estimate": None}
    else:
        diffs = hhi1[valid] - hhi0[valid]
        sample = rng.integers(0, len(diffs), size=(BOOTSTRAPS, len(diffs)))
        out["metrics"]["conditional_active_hhi"] = percentile_result(
            diffs[sample].mean(axis=1), float(diffs.mean()), int(valid.sum())
        )
    return out


def main() -> None:
    cells = load_cells()
    results = {
        "source": str(RUNS.relative_to(ROOT)),
        "seed": SEED,
        "target_relative_ci_half_width": 0.10,
        "precision_interpretation": (
            "Projected path counts extrapolate the observed paired-path bootstrap standard error under iid paths; "
            "they are precision targets, not a substitute for new independent simulation paths."
        ),
        "worlds": {
            world: summarize_world(data, SEED + i * 101)
            for i, (world, data) in enumerate(cells.items())
        },
    }
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    metrics = results["worlds"]["queue_retarget"]["metrics"]
    rows = [
        ("Mean active-capacity contrast", "mean_active_capacity"),
        ("Positive-activity-share contrast", "positive_activity_share"),
        ("Pooled conditional-capacity contrast", "pooled_conditional_capacity"),
        ("Activity-share Shapley contribution", "activity_share_shapley"),
        ("Conditional-capacity Shapley contribution", "conditional_capacity_shapley"),
        ("Conditional active-HHI contrast", "conditional_active_hhi"),
    ]
    table = []
    for index, (label, key) in enumerate(rows):
        item = metrics[key]
        estimate = item.get("estimate")
        if estimate is None:
            line = f"{label} & {item['n']} & -- & -- & -- " + r"\\"
            table.append(line)
            continue
        interval = r"\CI{" + f"{item['ci_low']:.3f}" + "}{" + f"{item['ci_high']:.3f}" + "}"
        required = item.get("projected_n_for_10pct_relative_half_width")
        required_text = "--" if required is None else str(required)
        line = f"{label} & {item['n']} & {estimate:.3f} & {interval} & {required_text} " + r"\\"
        table.append(line)
        if index < len(rows) - 1:
            table.append(r"\addlinespace[3pt]")
    OUT_TEX.write_text("\n".join(table) + "\n\\bottomrule\n")
    print(json.dumps({"json": str(OUT_JSON), "table": str(OUT_TEX), "status": "passed"}, indent=2))


if __name__ == "__main__":
    main()
