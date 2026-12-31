"""Independent reconstruction from the scenario specification, then checks against saved results."""

import csv
from itertools import product
import json
from math import pi, prod
from pathlib import Path
from statistics import NormalDist
import tomllib

import numpy as np
from scipy.integrate import quad
from scipy.optimize import linprog


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(got, expected, tolerance=2e-10):
    np.testing.assert_allclose(got, expected, atol=tolerance, rtol=tolerance)


def load_channels(config, scenario):
    """Rebuild by traversing the three sections and jumps in physical order."""
    phys = config["physical"]
    cuts = phys["interfaces_mm"]
    shifts = scenario.get("interface_shift_mm", [0.0, 0.0])
    actual = [c + d for c, d in zip(cuts, shifts, strict=True)]
    q = phys["flows_W"]
    L = phys["length_mm"]

    def temperature(x, shape, rate, joins, bending):
        temp = phys["reference_hot_degC"]
        drops = [d + shape * e for d, e in zip(phys["reference_drop_K"], phys["drop_increment_K"], strict=True)]
        for j, (left, right) in enumerate(zip([0, *joins], [*joins, L], strict=True)):
            distance = max(0, min(x, right) - left)
            temp -= rate * drops[j] * distance / (right - left)
            if j < 2 and x >= right:
                temp -= rate * drops[j + 3]
        return temp + bending * (4 * x * (L - x) / L**2)

    def signal(m, state, joints, bending, bias):
        if m["kind"] == "flow":
            return q[state % 2] + bias
        values = [temperature(x, state // 2, m["multiplier"], joints, bending) for x in m["positions_mm"]]
        return -values[0] if len(values) == 1 else values[0] - values[1]

    likelihood = []
    for m in config["measurement"]:
        mu0, mu3 = (signal(m, state, cuts, 0, 0) for state in (0, 3))
        threshold = (mu0 + mu3) / 2
        scale = "flow" if m["kind"] == "flow" else "temperature"
        sd = m["noise_sd"] * scenario.get(f"{scale}_noise_factor", 1)
        likelihood.append([NormalDist(threshold, sd).cdf(signal(m, state, actual, scenario.get("curvature_K", 0),
                                                             scenario.get("flow_bias_W", 0))) for state in range(4)])
    area = pi * (phys["diameter_mm"] / 2000)**2
    k = [q[s % 2] * (actual[1] - actual[0]) /
         (1_000 * area * (phys["reference_drop_K"][1] + s // 2 * phys["drop_increment_K"][1])) for s in range(4)]
    positive = tuple(v > phys["conductivity_threshold_W_mK"] for v in k)
    return likelihood, k, positive


def verify(root):
    cfg = tomllib.loads((root / "decision-study.toml").read_text())
    folder = root / "results/decision"
    state_rows = rows(folder / "states.csv")
    channels = rows(folder / "likelihoods.csv")
    stats = rows(folder / "policy_evaluation.csv")
    values = rows(folder / "catalogue.csv")
    report = json.loads((folder / "summary.json").read_text())
    pref = cfg["study"]
    weights = (pref["false_positive"], pref["false_negative"])
    budget = pref["budget"]
    costs = [m["tokens"] for m in cfg["measurement"]]
    subsets = [tuple(i for i, use in enumerate(mask) if use)
               for mask in product((False, True), repeat=len(costs))
               if sum(c for use, c in zip(mask, costs, strict=True) if use) <= budget]
    channels_by_scenario = []
    for spec in cfg["scenario"]:
        likelihood, k, event = load_channels(cfg, spec)
        name = spec["name"]
        p = spec["prior"]
        rate = pref["cost_per_token"] * spec.get("cost_factor", 1)
        channels_by_scenario.append((spec, likelihood, event, rate))
        require([float(x["insert_conductivity_W_mK"]) for x in state_rows if x["scenario"] == name], k)
        for i, sensor in enumerate(cfg["measurement"]):
            require([float(r["probability_bit_1"]) for r in channels
                     if r["scenario"] == name and r["measurement"] == sensor["name"]], likelihood[i])

        def bellman(belief, remaining, allowed):
            """Conditional posterior recursion with fresh normalisation at every branch."""
            p_event = sum(w for w, flag in zip(belief, event, strict=True) if flag)
            best = min(weights[0] * (1 - p_event), weights[1] * p_event)
            for i in allowed:
                if costs[i] > remaining:
                    continue
                total = costs[i] * rate
                for bit in (0, 1):
                    next_weights = [w * (v if bit else 1 - v) for w, v in zip(belief, likelihood[i], strict=True)]
                    mass = sum(next_weights)
                    if mass:
                        total += mass * bellman([w / mass for w in next_weights], remaining - costs[i],
                                                tuple(j for j in allowed if j != i))
                best = min(best, total)
            return best
        oracle = bellman(p, budget, tuple(range(len(costs))))
        require([float(r["exact_oracle_total"]) for r in stats if r["scenario"] == name], oracle)
        if name == "nominal":
            require(report["nominal_exact"]["exact"], oracle)

    def terminal_table(subset, likelihood, prior, event):
        risk = []
        for bits in product((0, 1), repeat=len(subset)):
            joint = [prior[s] * prod(likelihood[i][s] if bit else 1 - likelihood[i][s]
                                     for i, bit in zip(subset, bits, strict=True)) for s in range(len(prior))]
            risk.append([sum(joint[s] * weights[flag] for s in range(len(prior)) if event[s] != (flag == 0))
                         for flag in (1, 0)])
        return np.array(risk)

    nominal, likelihood, event, rate = channels_by_scenario[0]
    costs_by_set = []
    for row in values:
        names = [m["name"] for m in cfg["measurement"]]
        subset = tuple(names.index(v) for v in row["design"].split("+")) if row["design"] != "stop" else ()
        risk = terminal_table(subset, likelihood, nominal["prior"], event).min(axis=1).sum()
        require(float(row["terminal_risk"]), risk)
        if subset in subsets:
            costs_by_set.append(risk + sum(costs[i] for i in subset) * rate)
    require(min(costs_by_set), report["nominal_exact"]["fixed"])

    # Dual of the robust terminal programme: maximize p·b + sum_j min(0, p·s_j).
    # In contrast to the production primal, use scenario weights and a variable for each outcome.
    robust_values = []
    pool = [s for s in channels_by_scenario if s[0]["robust_set"]]
    k = len(pool)
    for subset in subsets:
        table = np.array([terminal_table(subset, L, spec["prior"], event) for spec, L, event, _ in pool])
        const = table[:, :, 0].sum(axis=1) + [sum(costs[i] for i in subset)*price for _, _, _, price in pool]
        slopes = table[:, :, 1] - table[:, :, 0]
        n = slopes.shape[1]
        answer = linprog(-np.r_[const, np.ones(n)], A_ub=np.c_[-slopes.T, np.eye(n)], b_ub=np.zeros(n),
                         A_eq=np.r_[np.ones(k), np.zeros(n)].reshape(1,-1), b_eq=[1],
                         bounds=[(0, 1)]*k + [(None, 0)]*n, method="highs-ipm")
        assert answer.success
        robust_values.append(-answer.fun)
    require(min(robust_values), report["robust_lower_bound"])

    for r in stats:
        assert int(r["max_tokens"]) <= budget
        assert float(r["exact_regret"]) > -1e-10
        assert abs(float(r["exact_total"]) - float(r["mean_total"])) <= 5 * float(r["standard_error"]) + 1e-12
        if r["policy"] == "exact" and r["scenario"] == "nominal":
            assert float(r["paired_fixed_ci_high"]) < 0

    # Integrate the Gaussian posterior in standardised coordinates without the software update.
    g = cfg["gaussian"]
    observed, noise, sd = g["observed_log_drop"], g["log_drop_noise_sd"], g["drop_prior_sd"]
    norm = NormalDist()
    for r, mean, scale, rho in zip(rows(folder / "gaussian.csv"), g["flow_prior_mean"],
                                    g["flow_prior_sd"], g["prior_correlation"], strict=True):
        density = lambda z: norm.pdf(z) * norm.pdf((observed - sd*z) / noise)
        mass = quad(density, -12, 12, epsabs=1e-13)[0]
        conditional_mean = lambda z: mean + (rho*scale - sd) * z
        m = quad(lambda z: density(z)*conditional_mean(z), -12, 12, epsabs=1e-13)[0] / mass
        var = quad(lambda z: density(z)*(conditional_mean(z)-m)**2, -12, 12, epsabs=1e-13)[0] / mass
        var += scale**2 * (1 - rho**2)
        require(float(r["log_k_mean"]), m)
        require(float(r["log_k_sd"])**2, var)
    print("Independent decision verification passed: physical likelihoods, normalised Bellman recursion, "
          "static values, robust dual, paired Monte Carlo and Gaussian quadrature.")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parents[1])
