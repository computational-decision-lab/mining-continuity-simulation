"""Height-aware timestamp-gap extraction for public block API snapshots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def split_height_gaps(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, int]], list[dict[str, int]]]:
    """Return consecutive-height gaps and excluded nonconsecutive row pairs."""
    ordered = sorted(rows, key=lambda row: int(row["avgHeight"]))
    heights = [int(row["avgHeight"]) for row in ordered]
    if len(set(heights)) != len(heights):
        raise ValueError("block sample contains duplicate heights")

    consecutive: list[dict[str, int]] = []
    excluded: list[dict[str, int]] = []
    for left, right in zip(ordered, ordered[1:]):
        height_from = int(left["avgHeight"])
        height_to = int(right["avgHeight"])
        pair = {
            "height_from": height_from,
            "height_to": height_to,
            "height_delta": height_to - height_from,
            "timestamp_delta_seconds": int(right["timestamp"]) - int(left["timestamp"]),
        }
        if pair["height_delta"] == 1:
            consecutive.append(pair)
        else:
            excluded.append(pair)
    return consecutive, excluded
