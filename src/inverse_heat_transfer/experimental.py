"""Descriptive, geometry-conditional and sensitivity analyses of the lab runs."""

from itertools import product

import numpy as np

from .data import Experiment
from .inverse import lab_methods, solve
from .models import matrix


def low_rank(temperature: np.ndarray, x_m: np.ndarray):
    """Compare run-centred SVD, a linear shape and alternative centring choices."""
    centred = temperature - temperature.mean(1, keepdims=True)
    u, s, vt = np.linalg.svd(centred, full_matrices=False)
    rank1 = (u[:, :1] * s[0]) @ vt[:1]
    xc = x_m - x_m.mean()
    linear = np.outer(centred @ xc / (xc @ xc), xc)
    detrended = centred - linear
    alternatives = {
        "sensor_centred": temperature - temperature.mean(0),
        "first_sensor_referenced": temperature - temperature[:, :1],
        "detrended": detrended,
        "successive_differences": np.diff(temperature, axis=1),
        "endpoint_normalised_run_centred": centred / (temperature[:, :1] - temperature[:, -1:])
    }

    def share(a):
        singular = np.linalg.svd(a, compute_uv=False)
        return float(singular[0]**2 / (singular @ singular))

    metrics = {name: share(values) for name, values in alternatives.items()}
    metrics.update(run_centred=float(s[0]**2 / (s @ s)),
                   linear_share=float(1 - np.sum(detrended**2) / (s @ s)),
                   rank1_rmse_K=float(np.sqrt(np.mean((centred - rank1)**2))),
                   line_rmse_K=float(np.sqrt(np.mean(detrended**2))))
    return dict(metrics=metrics, s=s, detrended_s=np.linalg.svd(detrended, compute_uv=False),
                rank1=rank1 + temperature.mean(1, keepdims=True))


def endpoint_holdout(temperature: np.ndarray, x_m: np.ndarray):
    """Predict each run's seven interior sensors given its two measured endpoints."""
    span = temperature[:, :1] - temperature[:, -1:]
    normalised = (temperature[:, :1] - temperature) / span
    line = np.broadcast_to(x_m / x_m[-1], normalised.shape)
    template = np.stack([normalised[np.arange(len(temperature)) != i].mean(axis=0)
                         for i in range(len(temperature))])
    return {name: (temperature[:, :1] - span * shape)[:, 1:-1]
            for name, shape in (("straight_line", line), ("shared_template", template))}


def analyse(experiment: Experiment, cfg: dict):
    """Compute fits, conditional legacy estimates, and explicit geometry scenarios."""
    x, y = experiment.x_m, experiment.temperature_degC
    length = x[-1]
    cuts = np.array(cfg["geometry"]["interfaces_mm"]) / 1000
    fits = [[solve(matrix(x, length, cuts, model), row) for row in y]
            for model in range(3)]
    legacy = lab_methods(x, y, experiment.power_W, experiment.area_m2)
    power_rows = []
    centred = y - y.mean(1, keepdims=True)
    endpoints = y[:, 0] - y[:, -1]
    for choices in product((False, True), repeat=2):
        alternative = np.array([*choices, False])
        p = np.where(alternative, experiment.alternative_W, experiment.power_W)
        method = lab_methods(x, y, p, experiment.area_m2)
        scaled_shape = p @ centred / (p @ p)
        power_rows.append(dict(A_W=p[0], B_W=p[1], C_W=p[2],
                               A_endpoint_k=method["endpoint"][0],
                               B_endpoint_k=method["endpoint"][1],
                               C_endpoint_k=method["endpoint"][2],
                               A_insert_k=method["segments"][0, 1],
                               B_insert_k=method["segments"][1, 1],
                               C_insert_k=method["segments"][2, 1],
                               power_shared_shape_rmse_K=np.sqrt(np.mean(
                                   (centred - np.outer(p, scaled_shape))**2))))
    geo_rows = []
    for dx1, dx2, d_factor in product(cfg["geometry"]["interface_shifts_mm"],
                                      cfg["geometry"]["interface_shifts_mm"],
                                      cfg["geometry"]["diameter_factors"]):
        positions = cuts + np.array([dx1, dx2]) / 1000
        area = experiment.area_m2 * d_factor**2
        a = matrix(x, length, positions, 2)
        for run, row, p in zip(experiment.runs, y, experiment.power_W, strict=True):
            f = solve(a, row)
            geo_rows.append(dict(run=run, interface1_mm=positions[0] * 1000,
                                 interface2_mm=positions[1] * 1000, diameter_factor=d_factor,
                                 jump1_K=f.parameters[-2], jump2_K=f.parameters[-1],
                                 insert_k_if_P_equals_q=p * (positions[1] - positions[0])
                                 / (area * f.parameters[2]), sse_K2=f.sse))

    holdout = endpoint_holdout(y, x)
    holdout_rmse = {key: np.sqrt(np.mean((y[:, 1:-1] - pred)**2, axis=1))
                    for key, pred in holdout.items()}
    return dict(fits=fits, legacy=legacy, power=power_rows, geometry=geo_rows,
                low=low_rank(y, x), holdout=holdout, holdout_rmse=holdout_rmse,
                endpoints=endpoints, gaps=y[:, [2, 5]] - y[:, [3, 6]], cuts=cuts)


def perturb(experiment: Experiment, cfg: dict, rng: np.random.Generator):
    """Perturb readings hypothetically, summarising effects without imputing any data."""
    y = experiment.temperature_degC
    cuts = np.array(cfg["geometry"]["interfaces_mm"]) / 1000
    a = matrix(experiment.x_m, experiment.x_m[-1], cuts, 2)
    inverse = np.linalg.pinv(a).T
    rows = []
    for sigma in cfg["scenario"]["temperature_noise_K"]:
        perturbed = y + rng.normal(0, sigma, (cfg["scenario"]["trials"], *y.shape))
        theta = perturbed @ inverse
        for i, run in enumerate(experiment.runs):
            qs = np.quantile(theta[:, i, -2:], [0.05, 0.5, 0.95], axis=0)
            rows.append(dict(run=run, assumed_sigma_K=sigma,
                             first_drop_nonpositive=float(np.mean(perturbed[:, i, 0]
                                                                   <= perturbed[:, i, 1])),
                             jump1_p05_K=qs[0, 0], jump1_p50_K=qs[1, 0], jump1_p95_K=qs[2, 0],
                             jump2_p05_K=qs[0, 1], jump2_p50_K=qs[1, 1], jump2_p95_K=qs[2, 1]))
    return rows
