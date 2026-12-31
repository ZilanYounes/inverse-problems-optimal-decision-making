"""Exhaustive design, Fisher design and finite-horizon acquisition policies."""

from collections.abc import Callable, Iterator
from functools import lru_cache
from itertools import combinations

import numpy as np

from .decision_theory import Experiment, Selection

History = tuple[int, ...]  # -1 means the channel has yet to be acquired.
Probabilities = tuple[tuple[int, float], ...]
Policy = Callable[[History], Probabilities]
PASS, FLAG = -2, -3


def feasible(costs: tuple[int, ...], budget: int) -> Iterator[Selection]:
    """Enumerate feasible subsets in cardinality and catalogue order."""
    if not isinstance(budget, (int, np.integer)) or budget < 0:
        raise ValueError("Budget must be a non-negative integer")
    for size in range(len(costs) + 1):
        for selected in combinations(range(len(costs)), size):
            if sum(costs[i] for i in selected) <= budget:
                yield selected


def reveal(history: History, index: int, bit: int) -> History:
    """Return a new history after the selected channel returns a bit."""
    if not 0 <= index < len(history) or history[index] != -1 or bit not in (0, 1):
        raise ValueError("An unacquired channel and a binary observation are required")
    return history[:index] + (bit,) + history[index+1:]


def observed(history: History) -> tuple[Selection, tuple[int, ...]]:
    selected = tuple(i for i, bit in enumerate(history) if bit != -1)
    return selected, tuple(history[i] for i in selected)


def available(history: History, costs: tuple[int, ...], budget: int) -> tuple[int, ...]:
    remaining = budget - sum(cost for cost, bit in zip(costs, history, strict=True) if bit != -1)
    if remaining < 0:
        raise ValueError("History already exceeds budget")
    return tuple(i for i, bit in enumerate(history) if bit == -1 and costs[i] <= remaining)


def fixed_optimum(experiment: Experiment, budget: int) -> tuple[Selection, float]:
    """Minimise risk inclusive of cost over all feasible static subsets."""
    optimum = min(((s, experiment.risk(s) + experiment.spend(s)) for s in feasible(experiment.costs, budget)),
                  key=lambda design: round(design[1], 13))
    return optimum


def d_optimum(experiment: Experiment, budget: int, information: np.ndarray) -> Selection:
    """Maximise the local penalised log determinant at the synthetic channel midpoint."""
    n = len(experiment.costs)
    if information.shape != (n, 2, 2) or not np.isfinite(information).all():
        raise ValueError("A finite two-coordinate information matrix is required for each channel")
    def score(subset: Selection) -> float:
        precision = np.eye(2) + information[list(subset)].sum(axis=0)
        return round(float(np.linalg.slogdet(precision)[1]), 13)
    return max(feasible(experiment.costs, budget), key=score)


def terminal(experiment: Experiment, history: History) -> int:
    losses = experiment.joint_risks(experiment.joint(*observed(history)))
    return FLAG if losses[1] < losses[0] else PASS


def fixed_policy(experiment: Experiment, subset: Selection,
                 flag_probability: np.ndarray | None = None) -> Policy:
    """Observe a predetermined subset and apply its terminal rule."""
    def policy(history: History) -> Probabilities:
        for i in subset:
            if history[i] == -1:
                return ((i, 1.0),)
        if flag_probability is None:
            return ((terminal(experiment, history), 1.0),)
        index = sum(history[i] << j for j, i in enumerate(reversed(subset)))
        flag = float(flag_probability[index])
        return ((PASS, 1 - flag), (FLAG, flag))
    return policy


def random_policy(experiment: Experiment, budget: int) -> Policy:
    """Draw uniformly among affordable channels until none remains, then decide."""
    def policy(history: History) -> Probabilities:
        candidates = available(history, experiment.costs, budget)
        if candidates:
            return tuple((i, 1 / len(candidates)) for i in candidates)
        return ((terminal(experiment, history), 1.0),)
    return policy


def sequential(experiment: Experiment, budget: int, lookahead: int | None = None) -> tuple[Policy, float, Callable]:
    """Solve the mass-weighted Bellman equations; a finite lookahead is replanned after each observation."""
    if not isinstance(budget, (int, np.integer)) or budget < 0:
        raise ValueError("Budget must be a non-negative integer")
    horizon = len(experiment.costs) if lookahead is None else lookahead
    if not isinstance(horizon, int) or horizon < 0:
        raise ValueError("Lookahead must be a non-negative integer")
    initial = (-1,) * len(experiment.costs)

    @lru_cache(maxsize=None)
    def solve(history: History, stages: int) -> tuple[float, int]:
        joint = experiment.joint(*observed(history))
        mass = float(joint.sum())
        pass_risk, flag_risk = experiment.joint_risks(joint)
        optimum = (flag_risk, FLAG) if flag_risk < pass_risk else (pass_risk, PASS)
        if mass and stages:
            for index in available(history, experiment.costs, budget):
                value = experiment.rate * experiment.costs[index] * mass
                value += sum(solve(reveal(history, index, bit), stages - 1)[0] for bit in (0, 1))
                if value < optimum[0] - 1e-13 * mass:
                    optimum = value, index
        return optimum

    def policy(history: History) -> Probabilities:
        return ((solve(history, horizon)[1], 1.0),)

    return policy, solve(initial, horizon)[0], solve
