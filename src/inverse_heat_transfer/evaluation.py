"""Exact and paired Monte Carlo policy comparisons for the synthetic catalogue."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .acquisition_policies import (
    Policy, d_optimum, fixed_optimum, fixed_policy, random_policy, reveal, sequential,
)
from .experimental_design import Study
from .robust_optimisation import RobustDesign, minimax
from .simulation import Trials, draw, exact_metrics, run_policy

POLICY_NAMES = {
    "stop": "Stop",
    "random": "Random",
    "fixed": "Exact fixed",
    "d_opt": "D-optimal",
    "greedy": "Greedy EVSI",
    "lookahead": "Two-step",
    "exact": "Exact adaptive",
    "robust": "Minimax fixed",
}


@dataclass(frozen=True)
class Evaluation:
    metrics: list[dict]
    convergence: list[dict]
    distribution: list[dict]
    paths: list[dict]
    trials: dict[str, Trials]
    robust: RobustDesign
    fixed: tuple[int, ...]
    d_subset: tuple[int, ...]


def policy_set(study: Study) -> tuple[Mapping[str, Policy], RobustDesign, tuple[int, ...], tuple[int, ...]]:
    budget = study.config["study"]["budget"]
    nominal = study.nominal
    fixed, _ = fixed_optimum(nominal, budget)
    d_subset = d_optimum(nominal, budget, study.information)
    robust = minimax(tuple(s.experiment for s in study.scenarios if s.robust_set), budget)
    policies = {
        "stop": fixed_policy(nominal, ()),
        "random": random_policy(nominal, budget),
        "fixed": fixed_policy(nominal, fixed),
        "d_opt": fixed_policy(nominal, d_subset),
        "greedy": sequential(nominal, budget, 1)[0],
        "lookahead": sequential(nominal, budget, 2)[0],
        "exact": sequential(nominal, budget)[0],
        "robust": fixed_policy(nominal, robust.subset, robust.flag_probability),
    }
    return policies, robust, fixed, d_subset


def mean_se(values: np.ndarray) -> tuple[float, float]:
    """Estimate a sample mean and its independent-world Monte Carlo standard error."""
    return float(np.mean(values)), float(np.std(values, ddof=1) / np.sqrt(len(values)))


def tail_mean(values: np.ndarray, fraction: float = .05) -> float:
    """Empirical upper expected shortfall with fractional mass at the cut."""
    descending = np.sort(values)[::-1]
    mass = len(values) * fraction
    whole = int(mass)
    partial = (mass - whole) * descending[whole] if whole < len(values) else 0
    return float((descending[:whole].sum() + partial) / mass)


def evaluate(study: Study) -> Evaluation:
    cfg = study.config["study"]
    budget = cfg["budget"]
    policies, robust, fixed, d_subset = policy_set(study)
    # Development trials check feasibility on a separate stream. Optimisers use analytical probabilities.
    pilot = draw(study.nominal, cfg["development_trials"], np.random.default_rng(cfg["development_seed"]))
    for policy in policies.values():
        pilot_result = run_policy(policy, study.nominal, budget, pilot)
        if pilot_result.tokens.max() > budget:
            raise AssertionError("Development feasibility check failed")
    metrics, convergence, distribution, paths = [], [], [], []
    datasets = {}
    seeds = np.random.SeedSequence(cfg["evaluation_seed"]).spawn(len(study.scenarios))
    for scenario, seed in zip(study.scenarios, seeds, strict=True):
        model = scenario.experiment
        trials = draw(model, cfg["evaluation_trials"], np.random.default_rng(seed))
        datasets[scenario.name] = trials
        oracle, oracle_value, _ = sequential(model, budget)
        oracle_realised = run_policy(oracle, model, budget, trials).total
        fixed_realised = run_policy(policies["fixed"], model, budget, trials).total
        for name, policy in policies.items():
            realised = run_policy(policy, model, budget, trials)
            risk, spend, error, count = exact_metrics(policy, model, budget)
            total, se = mean_se(realised.total)
            paired, paired_se = mean_se(realised.total - fixed_realised)
            regret, regret_se = mean_se(realised.total - oracle_realised)
            metrics.append(dict(
                scenario=scenario.name, policy=name, trials=len(realised.total),
                exact_terminal_loss=risk, exact_expenditure=spend, exact_error_frequency=error,
                exact_observation_count=count, exact_total=risk + spend,
                exact_regret=risk + spend - oracle_value, exact_oracle_total=oracle_value,
                mean_total=total, standard_error=se, ci_low=total - 1.96 * se, ci_high=total + 1.96 * se,
                mean_terminal_loss=float(realised.terminal_loss.mean()),
                median_total=float(np.median(realised.total)), p95_total=float(np.quantile(realised.total, .95)),
                expected_shortfall_95=tail_mean(realised.total),
                mean_expenditure=float(realised.spend.mean()), mean_tokens=float(realised.tokens.mean()),
                error_frequency=float(realised.error.mean()), mean_regret=regret, regret_se=regret_se,
                regret_ci_low=regret - 1.96 * regret_se, regret_ci_high=regret + 1.96 * regret_se,
                paired_fixed_difference=paired, paired_fixed_se=paired_se,
                paired_fixed_ci_low=paired - 1.96 * paired_se, paired_fixed_ci_high=paired + 1.96 * paired_se,
                frequency_worse_than_oracle=float(np.mean(realised.total > oracle_realised + 1e-12)),
                frequency_no_acquisition=float(np.mean(realised.count == 0)),
                max_tokens=int(realised.tokens.max()),
            ))
            if scenario.name == "nominal" and name in ("fixed", "exact", "greedy", "d_opt"):
                values, counts = np.unique(np.round(realised.total - oracle_realised, 10), return_counts=True)
                distribution.extend(dict(policy=name, paired_regret=float(v), frequency=int(n))
                                    for v, n in zip(values, counts, strict=True))
                for n in (500, 1000, 2500, 5000, 10000, 20000, len(realised.total)):
                    if n <= len(realised.total):
                        delta, interval_se = mean_se((realised.total - fixed_realised)[:n])
                        convergence.append(dict(policy=name, trials=n, estimate=delta, standard_error=interval_se,
                                                low=delta - 1.96 * interval_se, high=delta + 1.96 * interval_se))
    model = study.nominal
    for name in ("greedy", "lookahead", "exact"):
        def trace(history: tuple[int, ...], sequence: tuple[str, ...]) -> None:
            available_choice = policies[name](history)[0][0]
            picked = tuple(i for i, bit in enumerate(history) if bit >= 0)
            bits = tuple(history[i] for i in picked)
            joint = model.joint(picked, bits)
            mass = float(joint.sum())
            if not mass:
                return
            action = study.names[available_choice] if available_choice >= 0 else ("flag" if available_choice == -3 else "pass")
            paths.append(dict(policy=name, sequence=" / ".join(sequence) or "start",
                              probability=mass, posterior_event=float(joint[model.positive].sum() / mass),
                              action=action, tokens=sum(model.costs[i] for i in picked)))
            if available_choice >= 0:
                for bit in (0, 1):
                    trace(reveal(history, available_choice, bit), (*sequence, f"{action}={bit}"))
        trace((-1,) * len(model.costs), ())
    return Evaluation(metrics, convergence, distribution, paths, datasets, robust, fixed, d_subset)
