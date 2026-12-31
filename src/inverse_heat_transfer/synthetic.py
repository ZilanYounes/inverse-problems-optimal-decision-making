"""Independent forward generation, parameter recovery and design scenarios."""

from itertools import combinations

import numpy as np

from .inverse import loss_fit, solve
from .models import log_jacobian, loss_exact, loss_grid, matrix


def resistance_network(x: np.ndarray, length: float, cuts: np.ndarray, area: float,
                       hot: float, q: float, k: np.ndarray, contact: np.ndarray):
    """Walk physical resistors sequentially and evaluate interior sensor readings."""
    boundaries = [0.0, *cuts, length]
    output = np.empty(x.shape)
    upstream = hot
    for i, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        mask = (x >= left) & ((x < right) if i < len(cuts) else (x <= right))
        output[mask] = upstream - q * (x[mask] - left) / (area * k[i])
        if i < len(cuts):
            upstream -= q * ((right - left) / (area * k[i]) + contact[i])
    return output


def recovery(x: np.ndarray, cuts: np.ndarray, area: float, cfg: dict,
             rng: np.random.Generator):
    """Recover physical parameters with known q, and quantify loss-model bias."""
    length = x[-1]
    settings = cfg["synthetic"]
    hot, cold, ambient, q = (settings[name] for name in
                             ("hot_degC", "cold_degC", "ambient_degC", "flow_W"))
    k = np.array(settings["conductivities_W_mK"])
    contact = np.array(settings["contacts_K_W"])
    truth = resistance_network(x, length, cuts, area, hot, q, k, contact)
    a = matrix(x, length, cuts, 2)
    widths = np.diff(np.r_[0, cuts, length])

    def back_transform(beta, rate):
        return rate * widths / (area * beta[..., 1:4]), beta[..., 4:] / rate

    exact_k, exact_r = back_transform(solve(a, truth).parameters, q)
    samples = []
    scenarios = [("original", x), ("clustered",
                                  np.array([0, 4, 8, 34, 36, 38, 65, 69, 73]) / 1000)]
    for name, positions in scenarios:
        design = matrix(positions, length, cuts, 2)
        target = resistance_network(positions, length, cuts, area, hot, q, k, contact)
        for sigma in cfg["scenario"]["temperature_noise_K"]:
            count = cfg["scenario"]["trials"]
            temp = target + rng.normal(0, sigma, (count, len(positions)))
            estimated = temp @ np.linalg.pinv(design).T
            admissible = (estimated[:, 1:4] > 0).all(1) & (estimated[:, 4:] >= 0).all(1)
            k_hat, r_hat = back_transform(estimated[admissible], q)
            for column, estimates in (("insert_k", k_hat[:, 1]), ("contact1", r_hat[:, 0])):
                value = k[1] if column == "insert_k" else contact[0]
                errors = 100 * (estimates / value - 1)
                quantiles = np.quantile(errors, [0.05, 0.5, 0.95]) if errors.size else [np.nan] * 3
                samples.append(dict(layout=name, sigma_K=sigma, parameter=column,
                                    accepted=int(admissible.sum()), trials=count,
                                    p05_percent=quantiles[0], median_percent=quantiles[1],
                                    p95_percent=quantiles[2],
                                    rmse_percent=np.sqrt(np.mean(errors**2)) if errors.size else np.nan))

    g = settings["loss_conductance_W_mK"]
    beta = g * length**2 / (area * k[1])
    loss_y = loss_exact(x, length, beta, hot, cold, ambient)
    loss_x = x[1:-1]
    nonlinear = [dict(initial_beta=initial, fitted_beta=fit[0], sse_K2=fit[1],
                      evaluations=fit[2], optimality=fit[3])
                 for initial in (0.01, 0.5, 5.0)
                 for fit in [loss_fit(loss_x, loss_y[1:-1], length, hot, cold, ambient, initial)]]
    convergence = []
    for intervals in settings["convergence_intervals"]:
        grid, numerical = loss_grid(intervals, length, beta, hot, cold, ambient)
        error = float(np.max(np.abs(numerical - loss_exact(grid, length, beta, hot, cold, ambient))))
        order = np.log2(convergence[-1]["max_error_K"] / error) if convergence else None
        convergence.append(dict(intervals=intervals, max_error_K=error, order=order))
    theta = hot - ambient, cold - ambient
    m = np.sqrt(beta)
    q_in = (area * k[1] / length * m
            * (theta[0] * np.cosh(m) - theta[1]) / np.sinh(m))
    q_out = (area * k[1] / length * m
             * (theta[0] - theta[1] * np.cosh(m)) / np.sinh(m))
    apparent = q_in * length / (area * (hot - cold))
    return dict(truth=truth, exact_k=exact_k, exact_r=exact_r, samples=samples,
                loss_y=loss_y, beta=beta, nonlinear=nonlinear, convergence=convergence,
                loss_q_in_W=q_in, loss_q_out_W=q_out, loss_apparent_k=apparent,
                loss_bias_percent=100 * (apparent / k[1] - 1))


def rank_and_singular(a: np.ndarray):
    """Use the standard shape-scaled machine-precision rank tolerance."""
    s = np.linalg.svd(a, compute_uv=False)
    cutoff = s[0] * max(a.shape) * np.finfo(float).eps
    return int(np.count_nonzero(s > cutoff)), s


def design_study(x: np.ndarray, cuts: np.ndarray, area: float, cfg: dict,
                 rng: np.random.Generator):
    """Enumerate local D-optimal additions and test rank with a heat-rate observation."""
    settings, scenario = cfg["synthetic"], cfg["scenario"]
    length, q = x[-1], settings["flow_W"]
    k, r = settings["conductivities_W_mK"], settings["contacts_K_W"]
    sigma_t, sigma_q = scenario["design_noise_K"], scenario["flow_noise_W"]

    def temperature_rows(positions, flow=q):
        return log_jacobian(positions, length, cuts, flow, k, r, area) / sigma_t

    def flow_row(noise):
        return np.array([[0, q / noise, 0, 0, 0, 0, 0]])

    def quotient(j):
        # Holding q fixed gives coordinates for the observable combinations.
        return np.delete(j, 1, axis=1)

    base = temperature_rows(x)
    candidates = []
    for pair in combinations(settings["design_grid_mm"], 2):
        j = np.vstack((base, temperature_rows(np.array(pair) / 1000)))
        reduced = quotient(j)
        score = 2 * np.log(np.linalg.svd(reduced, compute_uv=False)).sum()
        candidates.append(dict(x1_mm=pair[0], x2_mm=pair[1], quotient_logdet=score))
    candidates.sort(key=lambda row: (-round(row["quotient_logdet"], 10),
                                     row["x1_mm"], row["x2_mm"]))
    best = candidates[0]
    tied_pairs = [row for row in candidates
                  if abs(row["quotient_logdet"] - best["quotient_logdet"]) < 1e-10]
    extra = np.array([best["x1_mm"], best["x2_mm"]]) / 1000
    augmented = np.vstack((base, temperature_rows(extra)))
    other = np.vstack([temperature_rows(x, q * multiplier)
                       for multiplier in settings["noisy_heating_multipliers"]])
    # Each run may have its own hot-side intercept. Eliminate those nuisances by centring.
    centred_other = other.reshape(-1, len(x), 7)
    centred_other = (centred_other - centred_other.mean(1, keepdims=True)).reshape(-1, 7)
    cases = {
        "original": base,
        "two_extra_sensors": augmented,
        "repeat_at_same_heat": np.vstack((base, base)),
        "additional_relative_heats": np.vstack((base, centred_other)),
        "independent_heat_rate": np.vstack((base, flow_row(sigma_q))),
        "noisier_heat_rate": np.vstack((base, flow_row(scenario["low_flow_noise_W"]))),
        "extra_sensors_and_heat_rate": np.vstack((augmented, flow_row(sigma_q)))
    }
    rows, spectra = [], {}
    for name, j in cases.items():
        rank, spectrum = rank_and_singular(j)
        _, sq, vq = np.linalg.svd(quotient(j), full_matrices=False)
        qdet = 2 * np.log(sq).sum()
        covariance = (vq.T / sq**2) @ vq
        theory = simulated = flow_correlation = None
        if rank == j.shape[1]:
            pseudo = np.linalg.pinv(j)
            variance = pseudo @ pseudo.T
            insert_index = 3
            theory = np.sqrt(variance[insert_index, insert_index])
            flow_correlation = variance[1, insert_index] / np.sqrt(
                variance[1, 1] * variance[insert_index, insert_index])
            perturbations = rng.normal(size=(scenario["trials"], len(j))) @ pseudo.T
            simulated = float(perturbations[:, insert_index].std(ddof=1))
        rows.append(dict(design=name, rank=rank, quotient_logdet=qdet,
                         quotient_condition=sq[0] / sq[-1],
                         quotient_insert_sd=np.sqrt(covariance[2, 2]),
                         full_insert_log_sd=theory, linearised_MC_sd=simulated,
                         flow_insert_correlation=flow_correlation))
        spectra[name] = spectrum
    return dict(rows=rows, candidates=candidates, spectra=spectra, best=best, tied_pairs=tied_pairs)
