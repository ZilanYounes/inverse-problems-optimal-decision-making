"""Terminal decisions and exact finite-experiment Bayes risks."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from numpy.typing import NDArray
from scipy.special import xlogy

Vector = NDArray[np.float64]
Bits = tuple[int, ...]
Selection = tuple[int, ...]


@dataclass(frozen=True)
class BinaryLoss:
    """Loss paid for flagging a negative state or passing a positive state."""

    fp: float
    fn: float

    def __post_init__(self) -> None:
        if not np.all(np.isfinite([self.fp, self.fn])) or min(self.fp, self.fn) <= 0:
            raise ValueError("Both misclassification losses must be finite and positive")

    @property
    def threshold(self) -> float:
        return self.fp / (self.fp + self.fn)

    def risks(self, event_probability: float) -> tuple[float, float]:
        """Conditional risks for actions (pass, flag)."""
        return self.fn * event_probability, self.fp * (1 - event_probability)

    def entropic_threshold(self, aversion: float) -> float:
        """Probability at which conditional entropic risks for pass and flag coincide."""
        if aversion < 0 or not np.isfinite(aversion):
            raise ValueError("Risk aversion must be finite and non-negative")
        if aversion == 0:
            return self.threshold
        maximum = aversion * max(self.fp, self.fn)
        if maximum < 1:
            numerator = np.expm1(aversion * self.fp)
            return float(numerator / (numerator + np.expm1(aversion * self.fn)))
        # Divide both exponentials by the largest to prevent overflow.
        pass_weight = np.exp(aversion * (self.fn - max(self.fp, self.fn))) * -np.expm1(-aversion * self.fn)
        flag_weight = np.exp(aversion * (self.fp - max(self.fp, self.fn))) * -np.expm1(-aversion * self.fp)
        return float(flag_weight / (flag_weight + pass_weight))


@dataclass(frozen=True)
class Experiment:
    """Finite hidden state and conditionally independent Bernoulli observations."""

    prior: Vector
    positive: NDArray[np.bool_]
    likelihood: Vector
    costs: tuple[int, ...]
    rate: float
    loss: BinaryLoss

    def __post_init__(self) -> None:
        prior = np.array(self.prior, dtype=float)
        positive = np.array(self.positive, dtype=bool)
        likelihood = np.array(self.likelihood, dtype=float)
        costs = tuple(self.costs)
        if (prior.ndim != 1 or not prior.size or positive.shape != prior.shape
                or likelihood.shape != (len(costs), len(prior))
                or not np.isfinite(prior).all() or (prior < 0).any()
                or not np.isclose(prior.sum(), 1, atol=1e-12, rtol=0)
                or not np.isfinite(likelihood).all() or ((likelihood < 0) | (likelihood > 1)).any()
                or any(not isinstance(c, (int, np.integer)) or c < 0 for c in costs)
                or not np.isfinite(self.rate) or self.rate < 0):
            raise ValueError("Invalid discrete prior, likelihood, loss rate or token schedule")
        prior /= prior.sum()
        for key, value in (("prior", prior), ("positive", positive), ("likelihood", likelihood)):
            value.setflags(write=False)
            object.__setattr__(self, key, value)
        object.__setattr__(self, "costs", costs)

    def spend(self, selected: Selection) -> float:
        """Convert the tokens consumed by a design into decision-loss units."""
        return self.rate * sum(self.costs[i] for i in selected)

    def joint(self, selected: Selection, bits: Bits) -> Vector:
        """Return P(state, bits) in an ordered design, including zero-probability branches."""
        if (len(selected) != len(bits) or len(set(selected)) != len(selected)
                or any(i < 0 or i >= len(self.costs) for i in selected)
                or any(bit not in (0, 1) for bit in bits)):
            raise ValueError("A history needs one binary result per distinct valid acquisition")
        joint = self.prior.copy()
        for index, bit in zip(selected, bits, strict=True):
            prob = self.likelihood[index]
            joint *= prob if bit else 1 - prob
        return joint

    def posterior(self, selected: Selection, bits: Bits) -> Vector:
        joint = self.joint(selected, bits)
        mass = joint.sum()
        if mass == 0:
            raise ValueError("Posterior undefined for an impossible observation")
        return joint / mass

    def joint_risks(self, joint: Vector) -> tuple[float, float]:
        """Mass-weighted terminal risks, defined even on null histories."""
        p = joint[self.positive].sum()
        n = joint[~self.positive].sum()
        return float(self.loss.fn * p), float(self.loss.fp * n)

    def outcome_risks(self, selected: Selection) -> Vector:
        """Rows in binary lexical order; columns pass and flag integrated over state."""
        return np.array([self.joint_risks(self.joint(selected, bits))
                         for bits in product((0, 1), repeat=len(selected))])

    def risk(self, selected: Selection = ()) -> float:
        """Preposterior Bayes risk before acquisition cost."""
        return float(self.outcome_risks(selected).min(axis=1).sum())

    def evsi(self, selected: Selection) -> float:
        """Gross value of the design in units of terminal decision loss."""
        return self.risk() - self.risk(selected)

    def information(self, selected: Selection, groups: NDArray | None = None) -> float:
        """I(group(state); outcomes) in nats. The default group is the complete state."""
        group_ids = np.arange(len(self.prior)) if groups is None else np.asarray(groups)
        if group_ids.shape != self.prior.shape:
            raise ValueError("A group label is required per state")
        _, index = np.unique(group_ids, return_inverse=True)
        tables = [np.bincount(index, weights=self.joint(selected, bits), minlength=index.max() + 1)
                  for bits in product((0, 1), repeat=len(selected))]
        p = np.array(tables)
        margins = p.sum(axis=1, keepdims=True) * p.sum(axis=0, keepdims=True)
        ratio = np.divide(p, margins, out=np.ones_like(p), where=p > 0)
        return float(xlogy(p, ratio).sum())
