"""Steady one-dimensional conduction with optional contact jumps and losses."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import solve_banded


def path_basis(x_m: ArrayLike, length_m: float, interfaces_m: ArrayLike):
    """Return cumulative section fractions and right-continuous contact steps."""
    cuts = np.r_[0.0, interfaces_m, length_m]
    x = np.asarray(x_m, dtype=float)
    if (x.ndim != 1 or x.size == 0 or not np.isfinite(x).all()
            or not np.isfinite(cuts).all() or np.any(np.diff(cuts) <= 0)
            or np.any((x < 0) | (x > length_m))):
        raise ValueError("Expected positions in an ordered finite rod geometry")
    fractions = np.clip((x[:, None] - cuts[:-1]) / np.diff(cuts), 0.0, 1.0)
    return fractions, (x[:, None] >= cuts[1:-1]).astype(float), np.diff(cuts)


def matrix(x_m: ArrayLike, length_m: float, interfaces_m: ArrayLike, model: int):
    """Design for intercept, full-section temperature drops and contact jumps."""
    if model not in (0, 1, 2):
        raise ValueError("Use model 0, 1 or 2")
    fractions, steps, _ = path_basis(x_m, length_m, [] if model == 0 else interfaces_m)
    parts = [np.ones(fractions.shape[0]), -fractions]
    if model == 2:
        parts.append(-steps)
    return np.column_stack(parts)


def physical_drops(q_W: float, k: ArrayLike, resistance: ArrayLike,
                   lengths_m: ArrayLike, area_m2: float):
    """Convert physical values to section drops and interface jumps in K."""
    k, resistance, lengths_m = (np.asarray(z, dtype=float) for z in (k, resistance, lengths_m))
    positive = np.r_[q_W, k, lengths_m, area_m2]
    if (k.ndim != 1 or lengths_m.shape != k.shape or resistance.shape != (len(k) - 1,)
            or not np.all(np.isfinite(positive) & (positive > 0))
            or not np.all(np.isfinite(resistance) & (resistance >= 0))):
        raise ValueError("Invalid conductivity, heat rate, contact or geometry")
    return q_W * lengths_m / (area_m2 * k), q_W * resistance


def log_jacobian(x_m: ArrayLike, length_m: float, interfaces_m: ArrayLike,
                 q_W: float, k: ArrayLike, resistance: ArrayLike, area_m2: float):
    """Absolute-temperature Jacobian for (T0, log q, log k_j, log R_i)."""
    fractions, steps, lengths = path_basis(x_m, length_m, interfaces_m)
    bulk, contact = physical_drops(q_W, k, resistance, lengths, area_m2)
    if np.any(contact <= 0):
        raise ValueError("Log-contact sensitivities require positive resistances")
    fb, sr = fractions * bulk, steps * contact
    return np.column_stack((np.ones(len(fb)), -fb.sum(1) - sr.sum(1), fb, -sr))


def _loss_coordinates(x_m: ArrayLike, length_m: float, beta: float,
                      hot: float, cold: float, ambient: float):
    x = np.asarray(x_m, dtype=float)
    if (not np.all(np.isfinite(np.r_[x, length_m, beta, hot, cold, ambient]))
            or length_m <= 0 or beta < 0 or np.any((x < 0) | (x > length_m))):
        raise ValueError("Loss model requires finite temperatures, beta >= 0 and valid positions")
    return x / length_m


def loss_exact(x_m: ArrayLike, length_m: float, beta: float,
               hot: float, cold: float, ambient: float):
    """Analytic Dirichlet solution with beta = g L²/(k A), including beta=0."""
    t = _loss_coordinates(x_m, length_m, beta, hot, cold, ambient)
    m = np.sqrt(beta)
    if m == 0:
        return (1 - t) * hot + t * cold

    def ratio(z):
        return np.exp(m * (z - 1)) * np.expm1(-2 * m * z) / np.expm1(-2 * m)

    return ambient + (hot - ambient) * ratio(1 - t) + (cold - ambient) * ratio(t)


def loss_grid(intervals: int, length_m: float, beta: float,
              hot: float, cold: float, ambient: float):
    """Second-order centred differences for the loss equation at uniform nodes."""
    if not isinstance(intervals, (int, np.integer)) or intervals < 2:
        raise ValueError("At least two integer intervals are required")
    x = np.linspace(0.0, length_m, intervals + 1)
    _loss_coordinates(x, length_m, beta, hot, cold, ambient)
    n = intervals - 1
    bands = np.full((3, n), -1.0)
    bands[1] = 2 + beta / intervals**2
    rhs = np.zeros(n)
    rhs[0] += hot - ambient
    rhs[-1] += cold - ambient
    return x, np.r_[hot, solve_banded((1, 1), bands, rhs) + ambient, cold]
