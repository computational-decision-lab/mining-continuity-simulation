"""Discounted operating decisions with calendar-time units."""

from dataclasses import dataclass
from itertools import product
from math import isfinite
from typing import Sequence


@dataclass(frozen=True)
class OperatingModel:
    fees: tuple[float, ...]
    transition: tuple[tuple[float, ...], ...]
    subsidy: float
    hashrate: float
    unit_cost: float
    common_cost: float = 0.0
    on_fixed_cost: float = 0.0
    off_fixed_cost: float = 0.0
    on_switch_cost: float = 0.0
    off_switch_cost: float = 0.0
    block_scale: float = 1.0
    ease: float = 1.0
    dt: float = 1.0
    beta: float = 0.95

    def __post_init__(self) -> None:
        n = len(self.fees)
        if n == 0 or len(self.transition) != n:
            raise ValueError("Fees and transition matrix must have matching states")
        for row in self.transition:
            if len(row) != n or any(not isfinite(p) or p < 0 for p in row):
                raise ValueError("Invalid transition probability")
            if abs(sum(row) - 1.0) > 1e-12:
                raise ValueError("Transition rows must sum to one")
        nonnegative = (
            *self.fees, self.subsidy, self.unit_cost, self.common_cost,
            self.on_fixed_cost, self.off_fixed_cost, self.on_switch_cost,
            self.off_switch_cost,
        )
        if any(not isfinite(x) or x < 0 for x in nonnegative):
            raise ValueError("Rewards and costs must be finite and nonnegative")
        if any(not isfinite(x) or x <= 0 for x in (
            self.hashrate, self.block_scale, self.ease, self.dt,
        )) or not 0 <= self.beta < 1:
            raise ValueError("Positive scales and 0 <= beta < 1 required")

    def reward(self, demand: int, previous: int, action: int) -> float:
        flow = -self.common_cost
        if action:
            flow += self.block_scale * self.ease * self.hashrate * (
                self.subsidy + self.fees[demand]
            ) - self.unit_cost * self.hashrate - self.on_fixed_cost
        else:
            flow -= self.off_fixed_cost
        switching = self.on_switch_cost if not previous and action else (
            self.off_switch_cost if previous and not action else 0.0
        )
        return self.dt * flow - switching


@dataclass(frozen=True)
class Solution:
    values: tuple[float, ...]
    policy: tuple[int, ...]
    bellman_residual: float
    iterations: int


def action_values(model: OperatingModel, values: Sequence[float], z: int, m: int):
    return tuple(
        model.reward(z, m, a)
        + model.beta * sum(
            prob * values[2*nxt+a]
            for nxt, prob in enumerate(model.transition[z])
        ) for a in (0, 1)
    )


def _best(q: Sequence[float], previous: int) -> int:
    return previous if abs(q[1]-q[0]) <= 1e-12 else int(q[1] > q[0])


def solve(model: OperatingModel, tolerance: float = 1e-11,
          max_iterations: int = 100_000) -> Solution:
    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Positive finite tolerance required")
    values = [0.0] * (2*len(model.fees))
    for iteration in range(1, max_iterations+1):
        updated = [max(action_values(model, values, z, m))
                   for z in range(len(model.fees)) for m in (0, 1)]
        residual = max(abs(a-b) for a, b in zip(updated, values))
        values = updated
        if residual <= tolerance:
            policy = tuple(_best(action_values(model, values, z, m), m)
                           for z in range(len(model.fees)) for m in (0, 1))
            bellman_residual = max(
                abs(values[2*z+m]-max(action_values(model, values, z, m)))
                for z in range(len(model.fees)) for m in (0, 1)
            )
            return Solution(tuple(values), policy, bellman_residual, iteration)
    raise RuntimeError("Value iteration did not reach its tolerance")


def _linear_solve(matrix: list[list[float]], rhs: list[float]) -> tuple[float, ...]:
    """Small dense system with partial pivoting, independent of value iteration."""
    n = len(rhs)
    augmented = [row[:] + [value] for row, value in zip(matrix, rhs)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(augmented[row][col]))
        if abs(augmented[pivot][col]) < 1e-14:
            raise ValueError("Singular policy evaluation system")
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        scale = augmented[col][col]
        augmented[col] = [x/scale for x in augmented[col]]
        for row in range(n):
            if row == col:
                continue
            scale = augmented[row][col]
            augmented[row] = [a-scale*b for a, b in zip(augmented[row], augmented[col])]
    return tuple(row[-1] for row in augmented)


def evaluate_policy(model: OperatingModel, policy: Sequence[int]) -> tuple[float, ...]:
    n = 2*len(model.fees)
    if len(policy) != n or any(a not in (0, 1) for a in policy):
        raise ValueError("One binary action per demand/previous-action state required")
    matrix = [[float(i == j) for j in range(n)] for i in range(n)]
    rewards = []
    for state, action in enumerate(policy):
        z, m = divmod(state, 2)
        rewards.append(model.reward(z, m, action))
        for nxt, prob in enumerate(model.transition[z]):
            matrix[state][2*nxt+action] -= model.beta*prob
    return _linear_solve(matrix, rewards)


def enumerate_policies(model: OperatingModel):
    """Exhaustive check for the small benchmark, not the full game."""
    for policy in product((0, 1), repeat=2*len(model.fees)):
        yield policy, evaluate_policy(model, policy)
