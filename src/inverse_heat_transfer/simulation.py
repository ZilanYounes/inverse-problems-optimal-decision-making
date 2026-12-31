"""Paired synthetic trials with an observation interface and no policy access to truth."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .acquisition_policies import FLAG, PASS, History, Policy, available, reveal
from .decision_theory import Experiment


@dataclass(frozen=True)
class Trials:
    """World-side arrays. Only a selected bit is released to the policy engine."""

    states: np.ndarray
    potential: np.ndarray
    uniforms: np.ndarray


@dataclass(frozen=True)
class Outcome:
    flag: np.ndarray
    tokens: np.ndarray
    first: np.ndarray
    count: np.ndarray
    terminal_loss: np.ndarray
    spend: np.ndarray
    total: np.ndarray
    error: np.ndarray


def draw(experiment: Experiment, count: int, generator: np.random.Generator) -> Trials:
    """Sample hidden states, independent potential outcomes and policy uniforms."""
    if not isinstance(count, int) or count < 1:
        raise ValueError("The simulation requires a positive integer trial count")
    width = len(experiment.costs)
    states = generator.choice(len(experiment.prior), count, p=experiment.prior)
    potential = generator.random((count, width)) < experiment.likelihood[:, states].T
    return Trials(states, potential, generator.random((count, width + 1)))


def _validated(policy: Policy, experiment: Experiment, budget: int, history: History):
    choices = tuple((option, p) for option, p in policy(history) if p != 0)
    options = tuple(option for option, _ in choices)
    probs = np.array([p for _, p in choices])
    permitted = {PASS, FLAG, *available(history, experiment.costs, budget)}
    if (not choices or len(set(options)) != len(options) or any(i not in permitted for i in options)
            or not np.isfinite(probs).all() or np.any(probs < 0)
            or not np.isclose(probs.sum(), 1, atol=1e-12, rtol=0)):
        raise ValueError("A policy returned an invalid or unaffordable action distribution")
    return options, probs / probs.sum()


def run_policy(policy: Policy, experiment: Experiment, budget: int, trials: Trials) -> Outcome:
    """Execute a history-only policy against the world's one-channel-at-a-time interface."""
    n = len(trials.states)
    width = len(experiment.costs)
    if (trials.potential.shape != (n, width) or trials.uniforms.shape != (n, width + 1)
            or trials.states.ndim != 1):
        raise ValueError("Trial arrays have inconsistent dimensions")
    flag = np.zeros(n, dtype=bool)
    tokens = np.zeros(n, dtype=int)
    first = np.full(n, -1, dtype=int)
    count = np.zeros(n, dtype=int)

    def visit(indices: np.ndarray, history: History, depth: int) -> None:
        if indices.size == 0:
            return
        options, probs = _validated(policy, experiment, budget, history)
        if len(options) == 1:
            branches = (indices,)
        else:
            breaks = np.cumsum(probs)
            breaks[-1] = 1.0
            branch = np.searchsorted(breaks, trials.uniforms[indices, depth], side="right")
            branches = tuple(indices[branch == j] for j in range(len(options)))
        for option, chosen in zip(options, branches, strict=True):
            if option in (PASS, FLAG):
                flag[chosen] = option == FLAG
                continue
            if depth == 0:
                first[chosen] = option
            tokens[chosen] += experiment.costs[option]
            count[chosen] += 1
            acquired = trials.potential[chosen, option]
            visit(chosen[~acquired], reveal(history, option, 0), depth + 1)
            visit(chosen[acquired], reveal(history, option, 1), depth + 1)

    visit(np.arange(n), (-1,) * width, 0)
    true = experiment.positive[trials.states]
    terminal_loss = experiment.loss.fp * (flag & ~true) + experiment.loss.fn * (~flag & true)
    spend = experiment.rate * tokens
    return Outcome(flag, tokens, first, count, terminal_loss, spend, terminal_loss + spend, flag != true)


def exact_metrics(policy: Policy, experiment: Experiment, budget: int) -> np.ndarray:
    """Integrate terminal risk, spend, error rate and observation count across policy histories."""
    @lru_cache(maxsize=None)
    def visit(history: History) -> np.ndarray:
        selected = tuple(i for i, bit in enumerate(history) if bit >= 0)
        joint = experiment.joint(selected, tuple(history[i] for i in selected))
        mass = joint.sum()
        expected = np.zeros(4)
        if not mass:
            return expected
        options, probs = _validated(policy, experiment, budget, history)
        for option, prob in zip(options, probs, strict=True):
            if option in (PASS, FLAG):
                passed = option == PASS
                weighted_loss = experiment.joint_risks(joint)[0 if passed else 1]
                mistake = joint[experiment.positive if passed else ~experiment.positive].sum()
                branch = np.array([weighted_loss, mass * experiment.spend(selected), mistake, mass * len(selected)])
            else:
                branch = sum((visit(reveal(history, option, bit)) for bit in (0, 1)))
            expected += prob * branch
        return expected
    return visit((-1,) * len(experiment.costs))
