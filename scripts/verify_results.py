"""Independently recompute published numerical controls from data and tables."""

import csv
from fractions import Fraction as F
from itertools import combinations
import json
from math import erfc, isclose, pi, sqrt, cosh, sinh
from pathlib import Path
import tomllib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def close(value, target, label, abs_tol=1e-10):
    if not isclose(float(value), float(target), rel_tol=4e-12, abs_tol=abs_tol):
        raise AssertionError(f"{label}: observed {value}, independently obtained {target}")


def mean(values):
    return sum(values) / len(values)


def rational_fit(columns, y):
    """Solve exact rational normal equations by Gauss–Jordan elimination."""
    table = [[sum(a * b for a, b in zip(left, right, strict=True))
              for right in [*columns, y]] for left in columns]
    for j in range(len(columns)):
        pivot = table[j][j]
        table[j] = [cell / pivot for cell in table[j]]
        for k in range(len(columns)):
            if k != j:
                ratio = table[k][j]
                table[k] = [a - ratio * b for a, b in zip(table[k], table[j], strict=True)]
    return [row[-1] for row in table]


def verify_experiment(configuration, summary):
    data = read_csv(ROOT / "data/experimental/temperatures.csv")
    power = read_csv(ROOT / "data/experimental/power.csv")
    meta = json.loads((ROOT / "data/experimental/provenance.json").read_text(encoding="utf-8"))
    diameter = meta["apparatus"]["diameter_mm"]["value"] / 1000
    area = pi * (diameter / 2)**2
    x = [F(row["x_mm"]) for row in data]
    X = [F(1)] * len(x), x
    c1, c2 = map(F, configuration["geometry"]["interfaces_mm"])
    y = [[F(row[f"{run}_degC"]) for row in data] for run in "ABC"]
    centred = np.array([[float(z - mean(row)) for z in row] for row in y])
    gram = centred @ centred.T
    share = np.linalg.eigvalsh(gram)[-1] / np.trace(gram)
    close(summary["low_rank"]["run_centred"], share, "Rank-one energy share")
    methods = read_csv(OUT / "laboratory_methods.csv")
    components = read_csv(OUT / "fourier_components.csv")
    fits = read_csv(OUT / "fits.csv")
    geo = read_csv(OUT / "geometry_scenarios.csv")
    holdout = read_csv(OUT / "holdout.csv")
    pooled = [0., 0., 0.]
    holdout_squared = [0., 0.]
    for i, row in enumerate(y):
        p = F(power[i]["baseline_electrical_W"])
        secants = [((row[j] - row[j-1]) / (x[j] - x[j-1])) for j in range(1, len(x))]
        cumulants = [((row[j] - row[0]) / (x[j] - x[0])) for j in range(1, len(x))]
        slopes = []
        intercepts = []
        segmented = []
        for j in range(0, 9, 3):
            slope = (row[j+2] - row[j]) / (x[j+2] - x[j])
            slopes.append(slope)
            intercepts.append(mean(row[j:j+3]) - slope * x[j+1])
            segmented.extend(intercepts[-1] + slope * position for position in x[j:j+3])
        for column, slopes_to_check in zip(("mean_M1", "mean_M2", "mean_M3"),
                                           (secants, cumulants, slopes), strict=True):
            close(methods[i][column], mean([-float(p / a) / (1000*area) for a in slopes_to_check]), column)
        for j, (first, second) in enumerate(zip(secants, cumulants, strict=True)):
            close(components[8*i+j]["adjacent_k_W_mK"], -float(p / first)/(1000*area), "Adjacent k")
            close(components[8*i+j]["first_sensor_k_W_mK"], -float(p / second)/(1000*area), "T1 k")
        close(methods[i]["M4"], -float(p / cumulants[-1])/(1000*area), "Endpoint k")
        close(methods[i]["insert_M3"], -float(p / slopes[1])/(1000*area), "Insert k")
        close(methods[i]["gap_share"], (row[2]-row[3]+row[5]-row[6])/(row[0]-row[-1]), "Gap share")
        hinge = [*X, [max(F(0), t-c1) for t in x], [max(F(0), t-c2) for t in x]]
        for m, columns in enumerate((X, hinge)):
            theta = rational_fit(columns, row)
            residuals = [o - sum(b * v for b, v in zip(theta, terms, strict=True))
                         for o, terms in zip(row, zip(*columns, strict=True), strict=True)]
            error = sum(r**2 for r in residuals)
            pooled[m] += float(error)
            close(fits[3*i+m]["sse_K2"], error, f"Model {m} exact SSE")
        error = sum((o - f)**2 for o, f in zip(row, segmented, strict=True))
        pooled[2] += float(error)
        close(fits[3*i+2]["sse_K2"], error, "Segmented exact SSE")

        for record in [r for r in geo if r["run"] == "ABC"[i]]:
            for j in range(2):
                cut = F(record[f"interface{j+1}_mm"])
                jump = intercepts[j] - intercepts[j+1] + (slopes[j]-slopes[j+1])*cut
                close(record[f"jump{j+1}_K"], jump, "Geometry-conditional jump")
            close(record["sse_K2"], error, "Geometry-invariant SSE")
            alternative_area = area * float(record["diameter_factor"])**2
            close(record["insert_k_if_P_equals_q"], -float(p/slopes[1])/(1000*alternative_area),
                  "Diameter scaling")
        for j in range(1, 8):
            test = holdout[7*i+j-1]
            span = row[0]-row[-1]
            straight = row[0] - x[j]/x[-1]*span
            reference = mean([(r[0]-r[j])/(r[0]-r[-1]) for a, r in enumerate(y) if a != i])
            template = row[0] - reference*span
            for b, (key, pred) in enumerate(zip(
                ("independent_line_prediction_degC", "shared_template_prediction_degC"),
                (straight, template), strict=True
            )):
                close(test[key], pred, "Holdout prediction")
                holdout_squared[b] += float((row[j]-pred)**2)
    for m, sse in enumerate(pooled):
        close(summary["aggregate_fit_rmse_K"][m], sqrt(sse/27), "Pooled RMSE")
    for key, sse in zip(("straight_line", "shared_template"), holdout_squared, strict=True):
        close(summary["holdout_rmse_K"][key], sqrt(sse/21), "Holdout RMSE")
    line = np.array([float(i - mean(x)) for i in x])
    straight_energy = float(np.sum((centred @ line)**2) / ((line @ line)*np.trace(gram)))
    close(summary["low_rank"]["linear_share"], straight_energy, "Straight-line energy")
    for row in read_csv(OUT / "power_scenarios.csv"):
        for i, label in enumerate("ABC"):
            close(row[f"{label}_endpoint_k"], float(row[f"{label}_W"])*(float(x[-1])/1000)
                  / (area*float(y[i][0]-y[i][-1])), "Disputed reading")
        p = np.array([float(row[f"{label}_W"]) for label in "ABC"])
        projection = np.outer(p, p)/(p @ p)
        close(row["power_shared_shape_rmse_K"],
              np.linalg.norm((np.eye(3)-projection)@centred)/sqrt(27), "Power shape RMSE")
    for row in read_csv(OUT / "experimental_perturbations.csv"):
        if row["run"] == "B":
            sigma = float(row["assumed_sigma_K"])
            analytic = 0.5*erfc(0.1/(2*sigma))
            if abs(float(row["first_drop_nonpositive"]) - analytic) > 0.035:
                raise AssertionError("Empirical sign reversals disagree with Gaussian difference")
    return area


def verify_synthetic(cfg, summary, area):
    syn, scen = cfg["synthetic"], cfg["scenario"]
    k, r, q = syn["conductivities_W_mK"], syn["contacts_K_W"], syn["flow_W"]
    for measured, true in zip(summary["synthetic_exact_k_W_mK"], k, strict=True):
        close(measured, true, "Noiseless k")
    for measured, true in zip(summary["synthetic_exact_R_K_W"], r, strict=True):
        close(measured, true, "Noiseless R")
    beta = syn["loss_conductance_W_mK"]*.08**2/(area*k[1])
    close(summary["synthetic_loss"]["beta"], beta, "Loss ratio")
    hot, cold, amb = (syn[name] for name in ("hot_degC", "cold_degC", "ambient_degC"))
    slope_t = ((cold - amb) - (hot - amb)*cosh(sqrt(beta))) * sqrt(beta)/sinh(sqrt(beta))
    qin = -area*k[1]*slope_t/.08
    close(summary["synthetic_loss"]["loss_q_in_W"], qin, "Inlet heat rate")
    close(summary["synthetic_loss"]["loss_bias_percent"],
          100 * (qin*.08/(area*(hot-cold)*k[1])-1), "Lossless model bias")
    for row in read_csv(OUT / "loss_solver.csv"):
        close(row["fitted_beta"], beta, "Finite-grid inverse", abs_tol=1e-6)
    if float(read_csv(OUT / "loss_convergence.csv")[-1]["order"]) < 1.98:
        raise AssertionError("Finite-difference convergence order fell short of two")
    design_rows = {r["design"]: r for r in read_csv(OUT / "design.csv")}
    cols = np.r_[0, np.array(cfg["geometry"]["interfaces_mm"])/1000, .08]

    def rows(positions):
        result = []
        for x in positions:
            bulk = [q*max(0, min(x, cols[j+1])-cols[j])/(area*k[j]) for j in range(3)]
            jump = [-q*r[j]*(x >= cols[j+1]) for j in range(2)]
            result.append(np.r_[1, bulk, jump]/scen["design_noise_K"])
        return np.array(result)

    design = rows(np.arange(9)/100)
    scores = []
    for a, b in combinations(syn["design_grid_mm"], 2):
        appended = np.vstack((design, rows([a/1000, b/1000])))
        scores.append((np.linalg.slogdet(appended.T @ appended)[1], a, b))
    score = max(item[0] for item in scores)
    close(summary["design_winner"]["quotient_logdet"], score, "D-optimal objective")
    tied = [(a, b) for value, a, b in scores if score - value < 1e-10]
    assert min(tied) == (summary["design_winner"]["x1_mm"], summary["design_winner"]["x2_mm"])
    assert sorted(tied) == sorted((r["x1_mm"], r["x2_mm"]) for r in summary["design_tied_pairs"])
    variance_at_fixed_rate = np.linalg.inv(design.T @ design)[2, 2]
    for name, sigma in (("independent_heat_rate", scen["flow_noise_W"]),
                        ("noisier_heat_rate", scen["low_flow_noise_W"])):
        row = design_rows[name]
        variance = variance_at_fixed_rate + (sigma/q)**2
        close(row["full_insert_log_sd"], sqrt(variance), "Independent design variance")
        close(row["linearised_MC_sd"], sqrt(variance), "Monte Carlo design SD", abs_tol=0.005)
        assert row["rank"] == "7"
    assert all(design_rows[name]["rank"] == "6" for name in
               ("original", "two_extra_sensors", "repeat_at_same_heat", "additional_relative_heats"))


def main():
    """Run independent numerical calculations without importing project routines."""
    with (ROOT / "study.toml").open("rb") as stream:
        cfg = tomllib.load(stream)
    summary = json.loads((OUT / "summary.json").read_text())
    area = verify_experiment(cfg, summary)
    verify_synthetic(cfg, summary, area)
    print("Independent verification passed: Fourier calculations, model fits, geometry, SVD, "
          "power, holdout, perturbation, loss recovery and experimental design.")


if __name__ == "__main__":
    main()
