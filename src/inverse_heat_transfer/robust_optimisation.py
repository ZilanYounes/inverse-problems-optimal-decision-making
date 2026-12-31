"""Minimax static design over a declared finite set of probabilistic models."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from .acquisition_policies import feasible
from .decision_theory import Experiment, Selection


@dataclass(frozen=True)
class RobustDesign:
    subset: Selection
    flag_probability: np.ndarray
    scenario_loss: np.ndarray
    dual_weights: np.ndarray
    lower_bound: float
    objective: float


def minimax(experiments: tuple[Experiment, ...], budget: int) -> RobustDesign:
    """Enumerate designs and optimise post-observation randomisation by linear programming."""
    if not experiments or any(e.costs != experiments[0].costs for e in experiments):
        raise ValueError("Robust scenarios must share the same token schedule")
    best = None
    for subset in feasible(experiments[0].costs, budget):
        risks = np.array([e.outcome_risks(subset) for e in experiments])
        baseline = risks[:, :, 0].sum(axis=1) + [e.spend(subset) for e in experiments]
        slope = risks[:, :, 1] - risks[:, :, 0]
        n = len(slope[0])
        result = linprog(np.r_[np.zeros(n), 1.0],
                         A_ub=np.column_stack((slope, -np.ones(len(experiments)))),
                         b_ub=-baseline, bounds=[(0, 1)] * n + [(None, None)], method="highs")
        if not result.success:
            raise RuntimeError(f"Minimax linear programme failed: {result.message}")
        flag = np.clip(result.x[:-1], 0, 1)
        scenario_loss = baseline + slope @ flag
        objective = float(scenario_loss.max())
        dual = -result.ineqlin.marginals
        lower = float(dual @ baseline + np.minimum(dual @ slope, 0).sum())
        if (np.max(np.abs([objective - result.fun, objective - lower, 1 - dual.sum()])) > 1e-8
                or dual.min() < -1e-10):
            raise ArithmeticError("Robust terminal rule did not pass its primal-dual check")
        if best is None or objective < best.objective - 1e-11:
            best = RobustDesign(subset, flag, scenario_loss, dual, lower, objective)
    assert best is not None
    return best
