"""Property checks and controlled fault mutants for target retargeting."""

from __future__ import annotations

from collections.abc import Callable

Retarget = Callable[[int, int, int, int], int]


def target_property_results(retarget: Retarget) -> dict[str, bool]:
    """Evaluate direction, span-bound, and proof-of-work-cap properties."""
    return {
        "slow_epoch_target_increases": retarget(1_000, 2_000, 1_000, 10_000) > 1_000,
        "fast_epoch_bound_applies": retarget(1_000, 1, 1_000, 10_000) == 250,
        "slow_epoch_bound_applies": retarget(1_000, 100_000, 1_000, 100_000) == 4_000,
        "pow_limit_bound_applies": retarget(9_000, 100_000, 1_000, 10_000) == 10_000,
    }


def metamorphic_property_results(retarget: Retarget) -> dict[str, bool]:
    """Check relations that must hold under transformations of one input.

    These are protocol-level relations, so they do not assume anything about
    miner policy, fee demand, or the event simulator.
    """
    target_span = 1_209_600
    old_target = 10_000_000
    pow_limit = 100_000_000
    lower = target_span // 4
    upper = target_span * 4
    return {
        "lower_clipping_idempotent": (
            retarget(old_target, lower - 1, target_span, pow_limit)
            == retarget(old_target, lower, target_span, pow_limit)
        ),
        "upper_clipping_idempotent": (
            retarget(old_target, upper + 1, target_span, pow_limit)
            == retarget(old_target, upper, target_span, pow_limit)
        ),
        "target_monotone_in_span": (
            retarget(old_target, lower, target_span, pow_limit)
            <= retarget(old_target, target_span, target_span, pow_limit)
            <= retarget(old_target, upper, target_span, pow_limit)
        ),
        "target_never_exceeds_limit": all(
            retarget(old_target, span, target_span, pow_limit) <= pow_limit
            for span in (1, lower, target_span, upper, 8 * target_span)
        ),
    }


def _fault_mutants() -> dict[str, Retarget]:
    def reversed_direction(old: int, actual: int, target: int, limit: int) -> int:
        span = max(target // 4, min(actual, target * 4))
        return min(limit, old * target // span)

    def missing_lower_bound(old: int, actual: int, target: int, limit: int) -> int:
        span = min(actual, target * 4)
        return min(limit, old * span // target)

    def missing_upper_bound(old: int, actual: int, target: int, limit: int) -> int:
        span = max(actual, target // 4)
        return min(limit, old * span // target)

    def missing_pow_limit(old: int, actual: int, target: int, _limit: int) -> int:
        span = max(target // 4, min(actual, target * 4))
        return old * span // target

    return {
        "reversed_direction": reversed_direction,
        "missing_lower_bound": missing_lower_bound,
        "missing_upper_bound": missing_upper_bound,
        "missing_pow_limit": missing_pow_limit,
    }


def mutation_sensitivity_report() -> dict[str, object]:
    """Check that each known arithmetic defect violates a stated property."""
    mutants = {}
    for name, retarget in _fault_mutants().items():
        failures = [
            property_name
            for property_name, passed in target_property_results(retarget).items()
            if not passed
        ]
        mutants[name] = {"rejected": bool(failures), "failed_properties": failures}

    rejected = sum(result["rejected"] for result in mutants.values())
    return {
        "faults_injected": len(mutants),
        "faults_rejected": rejected,
        "all_faults_rejected": rejected == len(mutants),
        "mutants": mutants,
    }
