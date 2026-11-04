"""Versioned contracts used by the protocol-aware audit.

The contracts deliberately describe the boundary between a protocol-facing
reference and an economic event kernel.  They are small enough to be reused by
another simulator without importing the study model.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Sequence


AUDIT_CERTIFICATE_VERSION = "1.1.0"
EVENT_LEDGER_SCHEMA_VERSION = "1.0"

# The numeric event array returned by ``run(..., collect_ledger=True)`` uses
# this stable order.  Keeping names outside the simulator prevents a column
# shift from becoming an undocumented change to the audit artifact.
EVENT_LEDGER_COLUMNS = (
    "sequence",
    "time_units",
    "event_kind",          # 0=decision, 1=block, 2=retarget
    "day",
    "active_hashrate",
    "ease_before",
    "ease_after",
    "epoch_blocks",
    "epoch_span_units",
    "queue_mass",
    "pending_fee_btc",
    "arrived_fee_btc",
    "served_fee_btc",
    "expired_fee_btc",
    "block_fee_btc",
    "subsidy_btc",
    "winner",
    "action_0",
    "action_1",
    "action_2",
    "action_3",
    "action_4",
)


@dataclass(frozen=True)
class ProtocolStateContract:
    """Executable declaration of the protocol state convention."""

    state_variable: str = "target"
    reciprocal_state: str = "ease"
    target_spacing_seconds: int = 600
    adjustment_interval_blocks: int = 2016
    lower_factor: float = 0.25
    upper_factor: float = 4.0

    @property
    def target_span_seconds(self) -> int:
        return self.target_spacing_seconds * self.adjustment_interval_blocks

    def preconditions(self, old_target: int, actual_span: int,
                      pow_limit: int) -> dict[str, bool]:
        return {
            "old_target_positive": int(old_target) > 0,
            "actual_span_positive": int(actual_span) > 0,
            "pow_limit_positive": int(pow_limit) > 0,
            "target_span_positive": self.target_span_seconds > 0,
            "bounds_ordered": 0 < self.lower_factor <= 1 <= self.upper_factor,
        }

    def postconditions(self, old_target: int, updated_target: int,
                       actual_span: int, pow_limit: int) -> dict[str, bool]:
        span = max(self.target_span_seconds * self.lower_factor,
                   min(float(actual_span), self.target_span_seconds * self.upper_factor))
        expected_direction = (
            updated_target >= old_target if span >= self.target_span_seconds
            else updated_target <= old_target
        )
        return {
            "target_positive": int(updated_target) > 0,
            "target_within_pow_limit": int(updated_target) <= int(pow_limit),
            "direction_matches_span": bool(expected_direction),
        }

    def as_dict(self) -> dict[str, object]:
        values = asdict(self)
        values["target_span_seconds"] = self.target_span_seconds
        return values


def ledger_schema() -> dict[str, object]:
    """Return a machine-readable description of the replay columns."""
    return {
        "schema_version": EVENT_LEDGER_SCHEMA_VERSION,
        "event_kinds": {"0": "decision", "1": "block", "2": "retarget"},
        "columns": list(EVENT_LEDGER_COLUMNS),
        "replay_requirements": [
            "rows are ordered by sequence",
            "block rows account for fee and subsidy receipts",
            "retarget rows contain the pre/post ease and observed span",
            "decision rows contain the five feasible action codes",
        ],
    }


def validate_ledger_array(rows: Sequence[Sequence[float]]) -> dict[str, object]:
    """Validate structural properties without interpreting economic policy."""
    n = len(rows)
    width = len(rows[0]) if n else len(EVENT_LEDGER_COLUMNS)
    checks = {
        "width_matches_schema": width == len(EVENT_LEDGER_COLUMNS),
        "sequence_contiguous": True,
        "event_kinds_valid": True,
        "time_non_decreasing": True,
    }
    if n:
        previous_sequence = rows[0][0]
        previous_time = rows[0][1]
        for row in rows:
            checks["sequence_contiguous"] &= row[0] == previous_sequence
            checks["event_kinds_valid"] &= int(row[2]) in (0, 1, 2)
            checks["time_non_decreasing"] &= row[1] >= previous_time
            previous_sequence += 1
            previous_time = row[1]
    checks["all_pass"] = all(checks.values())
    return {"rows": n, "columns": width, "checks": checks}


def fee_residual(arrived: float, served: float, expired: float,
                 pending: float) -> float:
    """Return the workload conservation residual used by the certificate."""
    return float(arrived - served - expired - pending)


def certificate_scope() -> dict[str, str]:
    return {
        "protocol": "Selected Bitcoin-style target arithmetic and bounds",
        "execution": "Readable/compiled event-kernel agreement on common tapes",
        "accounting": "Fee-workload and cash-flow closure on tested paths",
        "data": "Recent block-header parser and anomaly handling",
        "excluded": "Full consensus implementation beyond the declared arithmetic, causal miner estimates, and security proof",
    }
