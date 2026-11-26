"""Exact contribution measures on a value table, and budgeted estimators of them
(protocol sections 6 and 7, H3).

A value table is a sequence of length 2**n; entry `mask` is the value when the findings
whose bits are set in `mask` are delivered. An estimator sees the system only through
`draw(mask)`, which returns one noisy outcome (in the study: one recorded Lead answer,
scored 0 or 1). Every call to `draw` counts as one unit of budget.
"""

from __future__ import annotations

import itertools
import random
from typing import Callable, Sequence

import numpy as np

Draw = Callable[[int], float]


# ---------- exact quantities ----------

def banzhaf(table: Sequence[float], n: int) -> list[float]:
    """Average effect of adding finding j when every other finding is in or out by fair
    coin flip. This is estimand E1 computed on a known table."""
    out = []
    for j in range(n):
        bit = 1 << j
        diffs = [table[m | bit] - table[m] for m in range(1 << n) if not m & bit]
        out.append(sum(diffs) / len(diffs))
    return out


def shapley(table: Sequence[float], n: int) -> list[float]:
    """Average effect of adding finding j over uniformly random orderings."""
    from math import comb

    out = []
    for j in range(n):
        bit = 1 << j
        total = 0.0
        for m in range(1 << n):
            if m & bit:
                continue
            size = bin(m).count("1")
            total += (table[m | bit] - table[m]) / (n * comb(n - 1, size))
        out.append(total)
    return out


def interaction(table: Sequence[float], n: int, i: int, j: int) -> float:
    """Estimand E2: positive when two findings help each other, negative when they
    duplicate each other. Others in or out by fair coin flip."""
    bi, bj = 1 << i, 1 << j
    diffs = [
        table[m | bi | bj] - table[m | bi] - table[m | bj] + table[m]
        for m in range(1 << n)
        if not m & (bi | bj)
    ]
    return sum(diffs) / len(diffs)


# ---------- budgeted estimators: per-finding scores ----------

def _mean_draws(draw: Draw, mask: int, reps: int) -> float:
    return sum(draw(mask) for _ in range(reps)) / reps


def leave_one_out(draw: Draw, n: int, budget: int, rng: random.Random) -> list[float]:
    """Value with everything delivered, minus value with finding j withheld."""
    reps = max(1, budget // (n + 1))
    full = (1 << n) - 1
    base = _mean_draws(draw, full, reps)
    return [base - _mean_draws(draw, full & ~(1 << j), reps) for j in range(n)]


def add_one_in(draw: Draw, n: int, budget: int, rng: random.Random) -> list[float]:
    """Value with only finding j delivered, minus value with nothing delivered."""
    reps = max(1, budget // (n + 1))
    base = _mean_draws(draw, 0, reps)
    return [_mean_draws(draw, 1 << j, reps) - base for j in range(n)]


def _random_design(draw: Draw, n: int, budget: int, rng: random.Random):
    masks = [rng.getrandbits(n) for _ in range(budget)]
    x = np.array([[1.0 if m >> j & 1 else -1.0 for j in range(n)] for m in masks])
    y = np.array([draw(m) for m in masks])
    return x, y


def random_difference(draw: Draw, n: int, budget: int, rng: random.Random) -> list[float]:
    """Random patterns; mean outcome with finding j minus mean outcome without it."""
    x, y = _random_design(draw, n, budget, rng)
    scores = []
    for j in range(n):
        inside, outside = y[x[:, j] > 0], y[x[:, j] < 0]
        scores.append(float(inside.mean() - outside.mean()) if len(inside) and len(outside) else 0.0)
    return scores


def _ridge(features: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Ridge regression with an unpenalized intercept in column 0."""
    penalty = lam * np.eye(features.shape[1])
    penalty[0, 0] = 0.0
    return np.linalg.solve(features.T @ features + penalty, features.T @ y)


def random_main_effects(
    draw: Draw, n: int, budget: int, rng: random.Random, lam: float = 1e-3
) -> list[float]:
    """Random patterns; regression with one term per finding. Scores are on the same
    scale as `banzhaf` (the effect of switching a finding from out to in)."""
    x, y = _random_design(draw, n, budget, rng)
    beta = _ridge(np.column_stack([np.ones(len(y)), x]), y, lam)
    return [2.0 * float(b) for b in beta[1:]]


def shapley_permutations(draw: Draw, n: int, budget: int, rng: random.Random) -> list[float]:
    """Add findings one at a time in random order; credit each with the change it makes."""
    rounds = max(1, budget // (n + 1))
    totals = [0.0] * n
    for _ in range(rounds):
        order = list(range(n))
        rng.shuffle(order)
        mask, previous = 0, draw(0)
        for j in order:
            mask |= 1 << j
            current = draw(mask)
            totals[j] += current - previous
            previous = current
    return [t / rounds for t in totals]


SCORE_ESTIMATORS = {
    "leave_one_out": leave_one_out,
    "add_one_in": add_one_in,
    "random_difference": random_difference,
    "random_main_effects": random_main_effects,
    "shapley_permutations": shapley_permutations,
}


# ---------- budgeted estimator: a fitted set function ----------

def _pairwise_features(x: np.ndarray) -> np.ndarray:
    n = x.shape[1]
    pairs = [x[:, i] * x[:, j] for i, j in itertools.combinations(range(n), 2)]
    return np.column_stack([np.ones(len(x)), x, *pairs])


def random_pairwise(
    draw: Draw, n: int, budget: int, rng: random.Random, lam: float = 1.0
) -> Callable[[int], float]:
    """Random patterns; ridge regression with a term for every finding and every pair.
    Returns a function that predicts the value of any pattern."""
    x, y = _random_design(draw, n, budget, rng)
    beta = _ridge(_pairwise_features(x), y, lam)

    def predict(mask: int) -> float:
        row = np.array([[1.0 if mask >> j & 1 else -1.0 for j in range(n)]])
        return float(_pairwise_features(row)[0] @ beta)

    return predict


# ---------- turning an estimate into a sharing decision ----------

def select_by_scores(
    scores: Sequence[float], reader_bits: Sequence[Sequence[int]], k: int, rng: random.Random
) -> int:
    """Each reader forwards its k highest-scoring findings, skipping any whose score is
    not positive. Ties are broken at random."""
    mask = 0
    for bits in reader_bits:
        ranked = sorted(bits, key=lambda b: (-scores[b], rng.random()))
        for b in ranked[:k]:
            if scores[b] > 0:
                mask |= 1 << b
    return mask


def select_by_function(predict: Callable[[int], float], feasible: Sequence[int]) -> int:
    """Forward the allowed pattern with the highest predicted value; ties go to fewer
    findings, then to the lower mask."""
    return min(feasible, key=lambda m: (-predict(m), bin(m).count("1"), m))
