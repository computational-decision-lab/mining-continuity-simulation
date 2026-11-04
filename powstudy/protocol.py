"""Small, independent Bitcoin-style difficulty retargeting reference.

The study simulator uses a reciprocal-ease state for speed.  This module keeps
the protocol-facing target/difficulty convention separate so that the
direction of a retarget and compact ``nBits`` encoding can be tested without
depending on the event simulator's Numba kernel.
"""

from __future__ import annotations

MAINNET_TARGET_SPACING_SECONDS = 10 * 60
MAINNET_ADJUSTMENT_INTERVAL_BLOCKS = 2016
MAINNET_TARGET_SPAN_SECONDS = (
    MAINNET_TARGET_SPACING_SECONDS * MAINNET_ADJUSTMENT_INTERVAL_BLOCKS
)


def clipped_timespan(actual_timespan: int, target_timespan: int,
                     minimum_factor: int = 4,
                     maximum_factor: int = 4) -> int:
    """Apply Bitcoin's 1/4--4x adjustment bounds."""
    if actual_timespan <= 0 or target_timespan <= 0:
        raise ValueError("timespans must be positive")
    lower = target_timespan // minimum_factor
    upper = target_timespan * maximum_factor
    return max(lower, min(actual_timespan, upper))


def retarget_target(old_target: int, actual_timespan: int,
                    target_timespan: int, pow_limit: int) -> int:
    """Return the bounded integer target used by a difficulty update.

    A slower epoch has a larger target (lower difficulty), subject to the
    proof-of-work limit.  Integer truncation is deliberate and mirrors the
    consensus calculation at the target level.
    """
    if old_target <= 0 or pow_limit <= 0:
        raise ValueError("targets must be positive")
    bounded = clipped_timespan(actual_timespan, target_timespan)
    return min(pow_limit, old_target * bounded // target_timespan)


def retarget_ease(old_ease: float, actual_timespan: float,
                  target_timespan: float) -> float:
    """Continuous reciprocal-difficulty analogue used by the simulator."""
    if old_ease <= 0 or actual_timespan <= 0 or target_timespan <= 0:
        raise ValueError("ease and timespans must be positive")
    bounded = max(target_timespan / 4.0,
                  min(float(actual_timespan), target_timespan * 4.0))
    return old_ease * bounded / target_timespan


def retarget_difficulty(old_difficulty: float, actual_timespan: float,
                        target_timespan: float) -> float:
    """Continuous difficulty analogue; it moves opposite to reciprocal ease."""
    if old_difficulty <= 0:
        raise ValueError("difficulty must be positive")
    bounded = max(target_timespan / 4.0,
                  min(float(actual_timespan), target_timespan * 4.0))
    return old_difficulty * target_timespan / bounded


def decode_compact(nbits: int) -> int:
    """Decode Bitcoin's compact target representation."""
    nbits = int(nbits) & 0xFFFFFFFF
    size = nbits >> 24
    word = nbits & 0x007FFFFF
    if size <= 3:
        value = word >> (8 * (3 - size))
    else:
        value = word << (8 * (size - 3))
    if nbits & 0x00800000:
        value = -value
    return value


def encode_compact(value: int) -> int:
    """Encode a non-negative target in Bitcoin's compact representation."""
    if value < 0:
        raise ValueError("proof-of-work targets must be non-negative")
    if value == 0:
        return 0
    size = (value.bit_length() + 7) // 8
    if size <= 3:
        compact = value << (8 * (3 - size))
    else:
        compact = value >> (8 * (size - 3))
    if compact & 0x00800000:
        compact >>= 8
        size += 1
    return int((compact & 0x007FFFFF) | (size << 24))
