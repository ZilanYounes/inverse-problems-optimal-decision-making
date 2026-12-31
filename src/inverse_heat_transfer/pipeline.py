"""Regenerate all tables, figures, synthetic observations and LaTeX numbers."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .data import load_experiment, read_config
from .experimental import analyse, perturb
from .figures import draw
from .models import log_jacobian, matrix, physical_drops
from .synthetic import design_study, rank_and_singular, recovery


def _csv(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ridge(exp, analysis, cfg):
    """Profile the absolute temperature intercept and verify the scale orbit."""
    q = np.linspace(*cfg["scenario"]["profile_flows_W"], 101)
    y = exp.temperature_degC[0]
    x = exp.x_m
    xc = x - x.mean()
    slope = analysis["fits"][0][0].parameters[1] / x[-1]
    ridge_k = q / (exp.area_m2 * slope)
    k = np.linspace(ridge_k.min() * .8, ridge_k.max() * 1.15, 151)
    objective = np.sum((y - y.mean() + q[:, None, None] / (exp.area_m2 * k[None, :, None])
                        * xc)**2, axis=-1)
    cuts = analysis["cuts"]
    f = analysis["fits"][2][0]
    fractions = np.diff(np.r_[0, cuts, x[-1]])
    k_all = q[:, None] * fractions / (exp.area_m2 * f.parameters[1:4])
    resistance = f.parameters[4:] / q[:, None]
    design = matrix(x, x[-1], cuts, 2)
    profile_sse = np.array([np.sum((y - design @ np.r_[f.parameters[0], *np.concatenate(
        physical_drops(rate, conductivity, contact, fractions, exp.area_m2))])**2)
        for rate, conductivity, contact in zip(q, k_all, resistance, strict=True)])
    return dict(q=q, k=k, sse=objective, ridge_k=ridge_k, k_insert=k_all[:, 1],
                r1=resistance[:, 0], sse_m2=profile_sse, min_sse=analysis["fits"][0][0].sse)


def _records(exp, analysis):
    fit_rows, residual_rows, method_rows = [], [], []
    legacy = analysis["legacy"]
    for i, run in enumerate(exp.runs):
        row = dict(run=run, mean_M1=np.mean(legacy["local"][i]),
                   mean_M2=np.mean(legacy["cumulative"][i]),
                   mean_M3=np.mean(legacy["segments"][i]), M4=legacy["endpoint"][i],
                   hot_M3=legacy["segments"][i, 0], insert_M3=legacy["segments"][i, 1],
                   cold_M3=legacy["segments"][i, 2], average_drop_K=analysis["endpoints"][i] / 8,
                   endpoint_drop_K=analysis["endpoints"][i],
                   gap_share=float(analysis["gaps"][i].sum() / analysis["endpoints"][i]),
                   M4_relative_to_reference_percent=100 * (legacy["endpoint"][i] / exp.reference_k - 1))
        method_rows.append(row)
        for m, fits in enumerate(analysis["fits"]):
            f = fits[i]
            fit_rows.append(dict(run=run, model=m, parameters=len(f.parameters),
                                 sse_K2=f.sse, rmse_K=np.sqrt(f.sse / len(f.fitted)),
                                 hot_intercept_degC=f.parameters[0],
                                 bulk_drops_K=" ".join(map(str, f.parameters[1:2 if m == 0 else 4])),
                                 jump1_K=f.parameters[-2] if m == 2 else None,
                                 jump2_K=f.parameters[-1] if m == 2 else None))
            residual_rows.extend(dict(run=run, model=m, x_mm=x * 1000,
                                      observed_degC=t, fitted_degC=p, residual_K=r)
                                 for x, t, p, r in zip(exp.x_m, exp.temperature_degC[i],
                                                      f.fitted, f.residual, strict=True))
    return method_rows, fit_rows, residual_rows


def _macros(root, exp, a, syn, d, metrics, methods):
    low, r = a["low"]["metrics"], a["ridge"]
    best = d["best"]
    by_design = {row["design"]: row for row in d["rows"]}
    payload = {
        "TiedPairs": str(len(d["tied_pairs"])),
        "RankOneShare": f'{100*low["run_centred"]:.3f}',
        "LineShare": f'{100*low["linear_share"]:.2f}',
        "DetrendShare": f'{100*low["detrended"]:.2f}',
        "SensorShare": f'{100*low["sensor_centred"]:.2f}',
        "DifferenceShare": f'{100*low["successive_differences"]:.2f}',
        "NormShare": f'{100*low["endpoint_normalised_run_centred"]:.2f}',
        "RankOneError": f'{low["rank1_rmse_K"]:.2f}',
        "LineError": f'{low["line_rmse_K"]:.2f}',
        "MzeroError": f'{metrics["aggregate_fit_rmse_K"][0]:.2f}',
        "MoneError": f'{metrics["aggregate_fit_rmse_K"][1]:.2f}',
        "MtwoError": f'{metrics["aggregate_fit_rmse_K"][2]:.2f}',
        "HoldLine": f'{metrics["holdout_rmse_K"]["straight_line"]:.2f}',
        "HoldShape": f'{metrics["holdout_rmse_K"]["shared_template"]:.2f}',
        "PowError": f'{metrics["power_shape_baseline_rmse_K"]:.2f}',
        "LossBeta": f'{syn["beta"]:.4f}',
        "LossBias": f'{syn["loss_bias_percent"]:.1f}',
        "LossOrder": f'{syn["convergence"][-1]["order"]:.2f}',
        "DesignA": str(best["x1_mm"]), "DesignB": str(best["x2_mm"]),
        "DesignGain": f'{by_design["two_extra_sensors"]["quotient_logdet"]-by_design["original"]["quotient_logdet"]:.2f}',
        "FlowSd": f'{100*by_design["independent_heat_rate"]["full_insert_log_sd"]:.1f}',
        "NoisyFlowSd": f'{100*by_design["noisier_heat_rate"]["full_insert_log_sd"]:.1f}',
        "ProfileSpan": f'{np.ptp(r["sse_m2"]):.1e}',
        "EndpointSd": f'{np.std(a["legacy"]["endpoint"], ddof=1):.2f}',
        "TempArea": f'{exp.area_m2*1e4:.4f}'
    }
    for i, run in enumerate(exp.runs):
        f = a["fits"][2][i]
        geography = [row for row in a["geometry"] if row["run"] == run]
        payload[f"GeoOneMin{run}"] = f'{min(row["jump1_K"] for row in geography):.2f}'
        payload[f"GeoOneMax{run}"] = f'{max(row["jump1_K"] for row in geography):.2f}'
        payload[f"GeoTwoMin{run}"] = f'{min(row["jump2_K"] for row in geography):.2f}'
        payload[f"GeoTwoMax{run}"] = f'{max(row["jump2_K"] for row in geography):.2f}'
        entries = [exp.power_W[i], a["endpoints"][i], 100 * methods[i]["gap_share"],
                   methods[i]["mean_M1"], methods[i]["mean_M2"], methods[i]["mean_M3"],
                   methods[i]["M4"], methods[i]["insert_M3"], *f.parameters[-2:]]
        specs = ["d", ".1f", ".1f", ".2f", ".2f", ".2f", ".2f", ".2f", ".2f", ".2f"]
        names = ["Power", "Drop", "GapShare", "LabOne", "LabTwo", "LabThree", "LabFour",
                 "Insert", "JumpOne", "JumpTwo"]
        for name, value, spec in zip(names, entries, specs, strict=True):
            payload[name + run] = format(int(value) if spec == "d" else value, spec)
    (root / "report" / "computed.tex").write_text(
        "".join(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in payload.items()),
        encoding="utf-8")


def run(root: Path):
    """Run the entire analysis and write the research outputs under root."""
    for relative in ("figures", "results", "data/synthetic", "report"):
        (root / relative).mkdir(parents=True, exist_ok=True)
    exp = load_experiment(root / "data" / "experimental")
    cfg = read_config(root)
    a = analyse(exp, cfg)
    a["ridge"] = ridge(exp, a, cfg)
    seed = np.random.SeedSequence(cfg["scenario"]["seed"])
    perturb_rng, synth_rng, design_rng = map(np.random.default_rng, seed.spawn(3))
    syn = recovery(exp.x_m, a["cuts"], exp.area_m2, cfg, synth_rng)
    d = design_study(exp.x_m, a["cuts"], exp.area_m2, cfg, design_rng)
    methods, fits, residuals = _records(exp, a)
    results = root / "results"
    _csv(results / "laboratory_methods.csv", methods)
    _csv(results / "fits.csv", fits)
    _csv(results / "residuals.csv", residuals)
    _csv(results / "power_scenarios.csv", a["power"])
    _csv(results / "geometry_scenarios.csv", a["geometry"])
    _csv(results / "experimental_perturbations.csv", perturb(exp, cfg, perturb_rng))
    _csv(results / "synthetic_recovery.csv", syn["samples"])
    _csv(results / "loss_convergence.csv", syn["convergence"])
    _csv(results / "loss_solver.csv", syn["nonlinear"])
    _csv(results / "design.csv", d["rows"])
    _csv(results / "design_candidates.csv", d["candidates"])
    _csv(results / "ridge_profile.csv", [
        dict(fixed_q_W=q, M0_ridge_k_W_mK=k, M2_insert_k_W_mK=ki, M2_R1_K_W=r, M2_sse_K2=s)
        for q, k, ki, r, s in zip(*(a["ridge"][key] for key in
                                   ("q", "ridge_k", "k_insert", "r1", "sse_m2")), strict=True)])
    _csv(results / "holdout.csv", [
        dict(run=run, x_mm=1000 * exp.x_m[j], observed_degC=exp.temperature_degC[i, j],
             independent_line_prediction_degC=a["holdout"]["straight_line"][i, j - 1],
             shared_template_prediction_degC=a["holdout"]["shared_template"][i, j - 1])
        for i, run in enumerate(exp.runs) for j in range(1, len(exp.x_m) - 1)])
    _csv(results / "fourier_components.csv", [
        dict(run=run, right_sensor=j + 2, adjacent_k_W_mK=a["legacy"]["local"][i, j],
             first_sensor_k_W_mK=a["legacy"]["cumulative"][i, j])
        for i, run in enumerate(exp.runs) for j in range(len(exp.x_m) - 1)])
    _csv(root / "data" / "synthetic" / "noiseless_profiles.csv", [
        dict(x_mm=1000 * x, contact_model_degC=t, distributed_loss_model_degC=y)
        for x, t, y in zip(exp.x_m, syn["truth"], syn["loss_y"], strict=True)])

    synthesis = cfg["synthetic"]
    rank, singular = rank_and_singular(log_jacobian(
        exp.x_m, exp.x_m[-1], a["cuts"], synthesis["flow_W"],
        synthesis["conductivities_W_mK"], synthesis["contacts_K_W"], exp.area_m2))
    metrics = dict(
        sample=dict(runs=len(exp.runs), temperatures=exp.temperature_degC.size),
        low_rank=a["low"]["metrics"], singular_values_K=a["low"]["s"].tolist(),
        detrended_singular_values_K=a["low"]["detrended_s"].tolist(),
        aggregate_fit_rmse_K=[float(np.sqrt(sum(f.sse for f in fits) / exp.temperature_degC.size))
                              for fits in a["fits"]],
        holdout_rmse_K={key: float(np.sqrt(np.mean(vals**2)))
                        for key, vals in a["holdout_rmse"].items()},
        power_shape_baseline_rmse_K=float(a["power"][0]["power_shared_shape_rmse_K"]),
        geometry_condition_numbers=[float(np.linalg.cond(matrix(exp.x_m, exp.x_m[-1], a["cuts"], m)))
                                    for m in range(3)],
        physical_temperature_jacobian_rank=rank, physical_singular_values=singular.tolist(),
        m2_orbit_sse_span_K2=float(np.ptp(a["ridge"]["sse_m2"])),
        synthetic_exact_k_W_mK=syn["exact_k"].tolist(), synthetic_exact_R_K_W=syn["exact_r"].tolist(),
        synthetic_loss={key: float(syn[key]) for key in
                        ("beta", "loss_q_in_W", "loss_q_out_W", "loss_apparent_k", "loss_bias_percent")},
        design_winner=d["best"], design_tied_pairs=d["tied_pairs"])
    (results / "summary.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")
    _macros(root, exp, a, syn, d, metrics, methods)
    draw(root / "figures", exp, a, syn, d, cfg)
    print(f"Regenerated study. Centred rank-one share: {100*a['low']['metrics']['run_centred']:.4f}%")


def main():
    """Run from a repository root or pass its path explicitly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
