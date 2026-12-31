"""Synthetic Gaussian benchmark, exact design curves and decision diagnostics."""

from dataclasses import replace

import numpy as np
from scipy.special import logsumexp

from .acquisition_policies import d_optimum, feasible, fixed_optimum, sequential
from .bayesian_inference import Gaussian, conductivity_actions
from .experimental_design import Study
from .simulation import exact_metrics


def gaussian_benchmark(study: Study) -> tuple[list[dict], list[tuple[Gaussian, Gaussian]]]:
    """Recover log-conductivity under four priors, then compare exact EVSI sources."""
    config = study.config["gaussian"]
    physical = study.config["physical"]
    length_m = np.diff(physical["interfaces_mm"])[0] / 1000
    area = np.pi * (physical["diameter_mm"] / 2000)**2
    reference = config["q0_W"] * length_m / (area * config["drop0_K"])
    drop_sd = config["drop_prior_sd"]
    direction = np.array([-1, 1])
    rows = []
    distributions = []
    fields = ("prior_name", "flow_prior_mean", "flow_prior_sd", "prior_correlation")
    for name, flow_mean, flow_sd, rho in zip(*(config[k] for k in fields), strict=True):
        cross = rho * drop_sd * flow_sd
        prior = Gaussian([0, flow_mean], [[drop_sd**2, cross], [cross, flow_sd**2]])
        posterior = prior.update([1, 0], config["observed_log_drop"], config["log_drop_noise_sd"])
        mu = direction @ posterior.mean
        var = direction @ posterior.covariance @ direction
        after_flow = posterior.update([0, 1], 0, config["log_flow_noise_sd"])
        rows.append(dict(prior=name, flow_prior_mean=flow_mean, flow_prior_sd=flow_sd,
                         flow_posterior_mean=posterior.mean[1],
                         flow_posterior_sd=np.sqrt(posterior.covariance[1, 1]),
                         log_k_mean=mu, log_k_sd=np.sqrt(var),
                         log_k_sd_after_flow=np.sqrt(direction @ after_flow.covariance @ direction),
                         repeat_evsi_log_k2=posterior.sample_value([1, 0], config["log_drop_noise_sd"], direction),
                         flow_evsi_log_k2=posterior.sample_value([0, 1], config["log_flow_noise_sd"], direction),
                         repeat_information_nats=posterior.mutual_information([1, 0], config["log_drop_noise_sd"]),
                         flow_information_nats=posterior.mutual_information([0, 1], config["log_flow_noise_sd"]),
                         **conductivity_actions(mu, var, reference)))
        distributions.append((prior, posterior))
    return rows, distributions


def catalogue_values(study: Study) -> list[dict]:
    model = study.nominal
    rows = []
    for subset in feasible(model.costs, sum(model.costs)):
        value = model.evsi(subset)
        rows.append(dict(design="+".join(study.names[i] for i in subset) or "stop",
                         number=len(subset), tokens=sum(model.costs[i] for i in subset),
                         terminal_risk=model.risk(subset), evsi=value,
                         net_value=value - model.spend(subset),
                         information_nats=model.information(subset),
                         scale_information_nats=model.information(subset, study.flow_state)))
    return rows


def frontier(study: Study) -> list[dict]:
    """Static and sequential solutions across both budgets and acquisition prices."""
    model = study.nominal
    settings = study.config["study"]
    grid = [(b, model.rate, "budget") for b in settings["budget_grid"]]
    grid += [(settings["budget"], rate, "price") for rate in settings["cost_grid"]]
    rows = []
    for budget, rate, sweep in grid:
        priced = replace(model, rate=rate)
        fixed, fixed_risk = fixed_optimum(priced, budget)
        greedy, _, _ = sequential(priced, budget, 1)
        plan, exact, _ = sequential(priced, budget)
        d_set = d_optimum(priced, budget, study.information)
        start = (-1,) * len(priced.costs)
        first = plan(start)[0][0]
        g = exact_metrics(greedy, priced, budget)
        rows.append(dict(sweep=sweep, budget=budget, price=rate, stop_risk=priced.risk(),
                         fixed_risk=fixed_risk, exact_risk=exact, greedy_risk=float(g[0] + g[1]),
                         d_risk=priced.risk(d_set) + priced.spend(d_set),
                         fixed_design="+".join(study.names[i] for i in fixed) or "stop",
                         d_design="+".join(study.names[i] for i in d_set) or "stop",
                         exact_first=study.names[first] if first >= 0 else "stop"))
    return rows


def prior_sensitivity(study: Study) -> list[dict]:
    """Use each alternative prior with the nominal channels to isolate prior effects."""
    rows = []
    model = study.nominal
    budget = study.config["study"]["budget"]
    for scenario in study.scenarios:
        altered = replace(model, prior=scenario.experiment.prior)
        fixed, risk = fixed_optimum(altered, budget)
        adaptive, value, _ = sequential(altered, budget)
        first = adaptive((-1,) * len(altered.costs))[0][0]
        rows.append(dict(prior=scenario.name, event_probability=float(altered.prior[altered.positive].sum()),
                         flow_probability=float(altered.prior @ study.flow_state),
                         flow_probability_after_spatial_1=float(altered.posterior((0,), (1,)) @ study.flow_state),
                         no_acquisition_risk=altered.risk(), fixed_total_risk=risk,
                         exact_total_risk=value, fixed_design="+".join(study.names[i] for i in fixed) or "stop",
                         exact_first=study.names[first] if first >= 0 else "stop"))
    return rows

def risk_sensitivity(study: Study) -> list[dict]:
    """Compare expected and entropic terminal criteria after the first spatial reading."""
    m = study.nominal
    rows = []
    for label, selection, bits in (("current", (), ()), ("spatial=0", (0,), (0,)),
                                    ("spatial=1", (0,), (1,))):
        probability = float(m.posterior(selection, bits)[m.positive].sum())
        for gamma in (0.0, study.config["study"]["risk_aversion"]):
            if gamma == 0:
                passed, flagged = m.loss.risks(probability)
            else:
                passed = logsumexp([0, gamma * m.loss.fn], b=[1 - probability, probability]) / gamma
                flagged = logsumexp([0, gamma * m.loss.fp], b=[probability, 1 - probability]) / gamma
            rows.append(dict(history=label, event_probability=probability, risk_aversion=gamma,
                             pass_criterion=passed, flag_criterion=flagged,
                             selected_action="flag" if flagged < passed else "pass"))
    return rows
