"""Model-independent checks for a frozen event-ledger replay artifact.

This module intentionally does not import the event simulator, the simulator's
protocol helper, or its audit-contract module.  The replay path carries its
own small schema and continuous retarget reference so that it can challenge
the event kernel across a module boundary.  It remains a validation reference
for the declared contract, not a complete Bitcoin Core implementation.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

REPLAY_ARTIFACT_VERSION = "1.0.0"
ABS_TOL = 1e-9
REL_TOL = 1e-11

# Keep these declarations local.  Importing the simulator's schema or protocol
# helper would make a replay pass partly tautological.
EVENT_LEDGER_COLUMNS = (
    "sequence", "time_units", "event_kind", "day", "active_hashrate",
    "ease_before", "ease_after", "epoch_blocks", "epoch_span_units",
    "queue_mass", "pending_fee_btc", "arrived_fee_btc", "served_fee_btc",
    "expired_fee_btc", "block_fee_btc", "subsidy_btc", "winner",
    "action_0", "action_1", "action_2", "action_3", "action_4",
)


def ledger_schema() -> dict[str, Any]:
    """Return the replay verifier's positional schema declaration."""
    return {
        "schema_version": "1.0",
        "event_kinds": {"0": "decision", "1": "block", "2": "retarget"},
        "columns": list(EVENT_LEDGER_COLUMNS),
        "replay_requirements": [
            "rows are ordered by sequence",
            "block rows account for fee and subsidy receipts",
            "retarget rows contain the pre/post ease and observed span",
            "decision rows contain the five feasible action codes",
        ],
    }


def retarget_ease(old_ease: float, actual_timespan: float,
                  target_timespan: float) -> float:
    """Evaluate the declared continuous reciprocal-ease update locally."""
    if old_ease <= 0 or actual_timespan <= 0 or target_timespan <= 0:
        raise ValueError("ease and timespans must be positive")
    bounded = max(target_timespan / 4.0,
                  min(float(actual_timespan), target_timespan * 4.0))
    return old_ease * bounded / target_timespan


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _close(actual: float, expected: float, atol: float = ABS_TOL,
           rtol: float = REL_TOL) -> bool:
    return math.isfinite(actual) and math.isfinite(expected) and abs(actual - expected) <= (
        atol + rtol * abs(expected)
    )


def _retarget_mutation_sensitivity() -> dict[str, Any]:
    """Check that replay comparisons reject three simulator-side map defects."""
    cases = {
        "reversed_factor": (2.0, 24.0, 12.0, 0.5),
        "missing_lower_clip": (1.0, 0.12, 12.0, 0.01),
        "missing_upper_clip": (1.0, 96.0, 12.0, 8.0),
    }
    results = {}
    for name, (old, observed, target_span, mutated_factor) in cases.items():
        expected = retarget_ease(old, observed, target_span)
        corrupted_after = old * mutated_factor
        results[name] = {
            "rejected": not _close(corrupted_after, expected),
            "expected_after": expected,
            "mutated_after": corrupted_after,
        }
    return {
        "faults_injected": len(results),
        "faults_rejected": sum(result["rejected"] for result in results.values()),
        "all_faults_rejected": all(result["rejected"] for result in results.values()),
        "mutants": results,
        "scope": "Replay-oracle sensitivity cases; not source-code mutation of the simulator.",
    }


def verify_replay_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    """Validate a replay artifact without invoking or importing the simulator."""
    checks: dict[str, bool] = {
        "artifact_version": artifact.get("artifact_version") == REPLAY_ARTIFACT_VERSION,
        "input_digest": False,
        "ledger_schema_order": False,
        "ledger_shape_and_values": False,
        "decision_actions_and_capacity": False,
        "retarget_reference_replay": False,
        "fee_conservation": False,
        "independent_profit_reconstruction": False,
        "random_tapes_recorded": False,
    }
    inputs = artifact.get("inputs", {})
    reported = artifact.get("reported", {})
    rows = artifact.get("event_ledger", [])
    try:
        checks["input_digest"] = artifact.get("input_sha256") == canonical_sha256(inputs)
        schema = artifact.get("event_ledger_schema", {})
        checks["ledger_schema_order"] = (
            schema == ledger_schema()
            and schema.get("columns") == list(EVENT_LEDGER_COLUMNS)
            and len(schema.get("columns", [])) == 22
        )
        checks["random_tapes_recorded"] = all(
            isinstance(inputs.get("random_tapes", {}).get(key), list) and
            len(inputs["random_tapes"][key]) > 0
            for key in ("unit_exponential_hazards", "winner_uniforms", "policy_uniforms")
        )

        config = inputs["config"]
        decision_minutes = int(config["decision_minutes"])
        dt = decision_minutes / 10.0
        warmup_days = int(config["warmup_days"])
        hasherates = [float(row[0]) for row in inputs["miner_parameters"]]
        reported_miners = reported["miners"]
        width = len(EVENT_LEDGER_COLUMNS)
        shape_ok = bool(rows) and all(len(row) == width for row in rows)
        finite_ok = shape_ok and all(
            math.isfinite(float(value)) for row in rows for value in row
        )
        order_ok = shape_ok and all(
            int(row[0]) == i and (i == 0 or float(row[1]) >= float(rows[i - 1][1]))
            and int(row[2]) in (0, 1, 2)
            for i, row in enumerate(rows)
        )
        checks["ledger_shape_and_values"] = bool(finite_ok and order_ok)

        action_rows = [row for row in rows if int(row[2]) == 0]
        action_ok = bool(action_rows) and len(hasherates) == 5
        for row in rows:
            actions = [int(row[17 + i]) for i in range(5)]
            if any(action not in (0, 1, 2) for action in actions):
                action_ok = False
                break
            active = sum(hasherates[i] for i, action in enumerate(actions) if action == 2)
            if not _close(float(row[4]), active):
                action_ok = False
                break
            if int(row[2]) == 1:
                winner = int(row[16])
                if winner not in range(5) or actions[winner] != 2:
                    action_ok = False
                    break
        checks["decision_actions_and_capacity"] = bool(action_ok)

        target_blocks = float(config["retarget_blocks"])
        retarget_rows = [row for row in rows if int(row[2]) == 2]
        retarget_ok = bool(retarget_rows)
        block_count = 0
        epoch_start = 0.0
        last_block_time = None
        for row in rows:
            event_kind = int(row[2])
            if event_kind == 1:
                block_count += 1
                last_block_time = float(row[1])
            elif event_kind == 2:
                observed_span = float(row[8])
                old_ease = float(row[5])
                new_ease = float(row[6])
                expected_span = float(row[1]) - epoch_start
                expected_ease = retarget_ease(old_ease, observed_span, target_blocks)
                retarget_ok &= (
                    block_count == int(target_blocks)
                    and last_block_time is not None
                    and _close(observed_span, expected_span)
                    and _close(new_ease, expected_ease)
                    and _close(float(row[7]), target_blocks)
                )
                block_count = 0
                epoch_start = float(row[1])
                last_block_time = None
        checks["retarget_reference_replay"] = bool(retarget_ok)

        arrived = sum(float(row[11]) for row in rows)
        served = sum(float(row[12]) for row in rows)
        expired = sum(float(row[13]) for row in rows)
        pending = float(rows[-1][10]) if rows else math.nan
        fee_residual = arrived - served - expired - pending
        checks["fee_conservation"] = _close(fee_residual, 0.0, atol=1e-7, rtol=0.0)

        # Reconstruct receipts from block events and costs from action transitions.
        # This path does not read the simulator's aggregate cash-flow calculations.
        reconstructed = [[0.0] * 9 for _ in range(5)]
        previous_ready = [True] * 5
        previous_running = [True] * 5
        for row in rows:
            event_kind = int(row[2])
            if event_kind == 1:
                winner = int(row[16])
                reconstructed[winner][0] += float(row[15])
                reconstructed[winner][1] += float(row[14])
            elif event_kind == 0:
                for i in range(5):
                    action = int(row[17 + i])
                    ready = action != 0
                    running = action == 2
                    miner = inputs["miner_parameters"][i]
                    reconstructed[i][2] += dt * float(miner[1]) * float(miner[0]) * running
                    reconstructed[i][3] += dt * float(miner[2])
                    reconstructed[i][4] += dt * float(miner[3]) * ready
                    reconstructed[i][5] += dt * float(miner[4]) * running
                    if running and not previous_running[i]:
                        reconstructed[i][6] += float(miner[5])
                    elif not running and previous_running[i]:
                        reconstructed[i][6] += float(miner[6])
                    if ready and not previous_ready[i]:
                        reconstructed[i][7] += float(miner[7])
                    elif not ready and previous_ready[i]:
                        reconstructed[i][8] += float(miner[8])
                    previous_ready[i] = ready
                    previous_running[i] = running

        if warmup_days != 0:
            checks["independent_profit_reconstruction"] = False
        else:
            comparisons = []
            for i in range(5):
                reported_row = reported_miners[i]
                reported_receipts = [
                    float(reported_row["subsidy_btc"]),
                    float(reported_row["fee_receipts_btc"]),
                ]
                comparisons.extend(
                    _close(reconstructed[i][j], reported_receipts[j], atol=1e-8, rtol=1e-10)
                    for j in range(2)
                )
                comparisons.append(_close(
                    sum(reconstructed[i][2:]), float(reported_row["cost_btc"]),
                    atol=1e-8, rtol=1e-10,
                ))
                reconstructed_profit = reconstructed[i][0] + reconstructed[i][1] - sum(
                    reconstructed[i][2:]
                )
                comparisons.append(_close(
                    reconstructed_profit, float(reported_row["profit_btc"]),
                    atol=1e-8, rtol=1e-10,
                ))
            checks["independent_profit_reconstruction"] = all(comparisons)

        reconstructed_profit = [
            values[0] + values[1] - sum(values[2:]) for values in reconstructed
        ]
        details = {
            "ledger_rows": len(rows),
            "ledger_columns": width if shape_ok else None,
            "block_events": sum(int(row[2]) == 1 for row in rows),
            "retarget_events": len(retarget_rows),
            "decision_events": len(action_rows),
            "actions_observed": sorted({int(row[17 + i]) for row in action_rows for i in range(5)}),
            "fee_residual": fee_residual,
            "reconstructed_profit_btc": reconstructed_profit,
            "mutation_sensitivity": _retarget_mutation_sensitivity(),
        }
    except (KeyError, TypeError, ValueError, IndexError, OverflowError):
        details = {"error": "Malformed replay artifact"}

    checks["all_pass"] = all(checks.values())
    return {"checks": checks, "all_pass": checks["all_pass"], **details}
