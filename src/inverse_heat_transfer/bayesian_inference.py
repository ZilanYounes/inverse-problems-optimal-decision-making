"""Exact Gaussian updating for synthetic log drops and absolute heat rates."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

Vector = NDArray[np.float64]


@dataclass(frozen=True)
class Gaussian:
    """A proper Gaussian distribution over dimensionless log coordinates."""

    mean: Vector
    covariance: Vector

    def __post_init__(self) -> None:
        mean, covariance = np.array(self.mean, dtype=float), np.array(self.covariance, dtype=float)
        if (mean.ndim != 1 or mean.size == 0 or covariance.shape != (mean.size, mean.size)
                or not np.isfinite(mean).all() or not np.isfinite(covariance).all()
                or not np.allclose(covariance, covariance.T, rtol=0, atol=1e-14)
                or np.linalg.eigvalsh(covariance).min() <= 0):
            raise ValueError("A finite mean and symmetric positive definite covariance are required")
        mean.setflags(write=False)
        covariance.setflags(write=False)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "covariance", covariance)

    def update(self, row: ArrayLike, observed: float, noise_sd: float) -> "Gaussian":
        """Update with y = row @ X + N(0, noise_sd**2), using a Joseph covariance update."""
        h, projected, predictive = self._projection(row, noise_sd)
        if noise_sd == 0 or not np.isfinite(observed):
            raise ValueError("Updating a proper Gaussian requires finite data and positive noise")
        gain = projected / predictive
        remainder = np.eye(len(h)) - np.outer(gain, h)
        updated_cov = remainder @ self.covariance @ remainder.T + noise_sd**2 * np.outer(gain, gain)
        return Gaussian(self.mean + gain * (observed - h @ self.mean), updated_cov)

    def _projection(self, row: ArrayLike, sd: float) -> tuple[Vector, Vector, float]:
        h = np.asarray(row, dtype=float)
        if h.shape != self.mean.shape or not np.isfinite(h).all() or not np.isfinite(sd) or sd < 0:
            raise ValueError("Row dimension and finite non-negative noise are required")
        cross = self.covariance @ h
        return h, cross, float(h @ cross + sd**2)

    def sample_value(self, row: ArrayLike, noise_sd: float, target: ArrayLike) -> float:
        """Squared-error EVSI for a linear target in the same log coordinates."""
        _, cross, variance = self._projection(row, noise_sd)
        t = np.asarray(target, dtype=float)
        if t.shape != self.mean.shape or not np.isfinite(t).all():
            raise ValueError("Target must match the coordinate dimension")
        return float((t @ cross)**2 / variance) if variance else 0.0

    def mutual_information(self, row: ArrayLike, noise_sd: float) -> float:
        """Gaussian information about the entire state in natural log units."""
        h, cross, _ = self._projection(row, noise_sd)
        signal = float(h @ cross)
        if signal == 0:
            return 0.0
        return float(np.log1p(signal / noise_sd**2)) / 2 if noise_sd else np.inf


def conductivity_actions(log_mean: float, log_variance: float, reference: float) -> dict[str, float]:
    """Lognormal conductivity actions and minimum losses in physical units."""
    if not np.all(np.isfinite([log_mean, log_variance, reference])) or log_variance < 0 or reference <= 0:
        raise ValueError("Expected a finite log distribution and positive physical reference")
    median = reference * np.exp(log_mean)
    mean = median * np.exp(log_variance / 2)
    return {
        "squared_action": float(mean),
        "absolute_action": float(median),
        "squared_risk": float(mean**2 * np.expm1(log_variance)),
        "absolute_risk": float(mean * (2 * ndtr(np.sqrt(log_variance)) - 1)),
    }
