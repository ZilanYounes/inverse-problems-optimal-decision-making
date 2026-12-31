"""Linear and nonlinear inverse problems in identifiable coordinates."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, lsq_linear

from .models import loss_grid


@dataclass(frozen=True)
class Fit:
    """Fit parameters and residuals using the observed-minus-predicted convention."""

    parameters: np.ndarray
    fitted: np.ndarray
    residual: np.ndarray

    @property
    def sse(self) -> float:
        """Unweighted squared-error objective, in squared temperature units."""
        return float(self.residual @ self.residual)


def solve(design: np.ndarray, observed: np.ndarray, constrained: bool = True) -> Fit:
    """Fit an unrestricted intercept and optionally non-negative temperature drops."""
    if (design.ndim != 2 or observed.shape != (design.shape[0],) or design.shape[1] < 2
            or not np.isfinite(design).all() or not np.isfinite(observed).all()
            or np.linalg.matrix_rank(design) != design.shape[1]):
        raise ValueError("A finite, full-column-rank design and matching response are required")
    if constrained:
        lower = np.r_[-np.inf, np.zeros(design.shape[1] - 1)]
        answer = lsq_linear(design, observed, bounds=(lower, np.inf), method="bvls", tol=1e-12)
        if not answer.success:
            raise RuntimeError(f"Constrained solve failed: {answer.message}")
        parameters = answer.x
    else:
        parameters = np.linalg.lstsq(design, observed, rcond=None)[0]
    prediction = design @ parameters
    return Fit(parameters, prediction, observed - prediction)


def signed_drops(temperature: np.ndarray) -> np.ndarray:
    """Difference temperatures from hot to cold, preserving negative values."""
    return -np.diff(temperature, axis=-1)


def lab_methods(x_m: np.ndarray, temperatures: np.ndarray, power: np.ndarray, area: float):
    """Reproduce the four conditional Fourier methods and retain all components.

    Exact zero drops return NaN; near-zero signed drops are left visible.
    """
    drop = signed_drops(temperatures)
    cumulative = temperatures[:, :1] - temperatures[:, 1:]
    slopes = []
    intercepts = []
    for section in np.split(np.arange(x_m.size), 3):
        centred = x_m[section] - x_m[section].mean()
        slope = (temperatures[:, section] @ centred) / (centred @ centred)
        slopes.append(slope)
        intercepts.append(temperatures[:, section].mean(1) - slope * x_m[section].mean())
    slope = np.array(slopes).T
    power_per_area = power[:, None] / area

    def divide(num, den):
        return np.divide(num, den, out=np.full(den.shape, np.nan), where=den != 0)

    local = divide(power_per_area * np.diff(x_m), drop)
    reference = divide(power_per_area * (x_m[1:] - x_m[0]), cumulative)
    segments = divide(-power_per_area, slope)
    return dict(local=local, cumulative=reference, segments=segments,
                slope=slope, intercept=np.array(intercepts).T,
                endpoint=divide(power * (x_m[-1] - x_m[0]) / area, cumulative[:, -1]))


def loss_fit(x_m: np.ndarray, y: np.ndarray, length_m: float, hot: float,
             cold: float, ambient: float, initial_beta: float):
    """Fit the non-negative loss combination using a finite-difference forward solve."""
    if y.shape != x_m.shape or not np.isfinite(y).all():
        raise ValueError("Finite temperatures must match the observation positions")

    def residual(p):
        grid, values = loss_grid(256, length_m, p[0], hot, cold, ambient)
        return np.interp(x_m, grid, values) - y

    fit = least_squares(residual, [initial_beta], bounds=(0, np.inf),
                        xtol=1e-11, gtol=1e-9, ftol=1e-11)
    if not fit.success:
        raise RuntimeError(f"Loss fit failed: {fit.message}")
    return float(fit.x[0]), float(2 * fit.cost), fit.nfev, float(fit.optimality)
