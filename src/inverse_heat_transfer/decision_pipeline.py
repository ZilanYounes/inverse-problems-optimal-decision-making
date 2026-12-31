"""Reproduce the decision study, synthetic data, figures and LaTeX tables."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

from .evaluation import POLICY_NAMES, Evaluation, evaluate
from .experimental_design import Study, load_study
from .value_of_information import catalogue_values, frontier, gaussian_benchmark, prior_sensitivity, risk_sensitivity


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_trials(path: Path, study: Study, evaluation: Evaluation) -> None:
    with path.open("wb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as zipped:
        with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("synthetic_scenario", "trial", "hidden_state", *study.names))
            for name, trials in evaluation.trials.items():
                bits = trials.potential.astype(np.uint8)
                for index, (state, row) in enumerate(zip(trials.states, bits, strict=True)):
                    writer.writerow((name, index, state, *row))


def report_inputs(study: Study, evaluation: Evaluation, gaussian: list[dict], catalogue: list[dict]) -> dict:
    by = {(r["scenario"], r["policy"]): r for r in evaluation.metrics}
    nominal = {name: by["nominal", name] for name in POLICY_NAMES}
    robust_max = {p: max(by[s.name, p]["exact_total"] for s in study.scenarios if s.robust_set)
                  for p in POLICY_NAMES}
    exact = nominal["exact"]
    g = gaussian[1]
    individual = {r["design"]: r for r in catalogue}
    config = study.config["study"]
    macros = {
        "DecisionBudget": config["budget"], "DecisionPrice": f'{study.nominal.rate:.3f}',
        "DecisionTrials": f'{config["evaluation_trials"]:,}',
        "DecisionStop": f'{nominal["stop"]["exact_total"]:.4f}',
        "DecisionFixed": f'{nominal["fixed"]["exact_total"]:.4f}',
        "DecisionGreedy": f'{nominal["greedy"]["exact_total"]:.4f}',
        "DecisionExact": f'{exact["exact_total"]:.4f}',
        "DecisionDelta": f'{nominal["fixed"]["exact_total"] - exact["exact_total"]:.4f}',
        "DecisionLow": f'{-exact["paired_fixed_ci_high"]:.4f}',
        "DecisionHigh": f'{-exact["paired_fixed_ci_low"]:.4f}',
        "DecisionWorstFixed": f'{robust_max["fixed"]:.4f}',
        "DecisionWorstExact": f'{robust_max["exact"]:.4f}',
        "DecisionWorstRobust": f'{robust_max["robust"]:.4f}',
        "DecisionNomRobust": f'{nominal["robust"]["exact_total"]:.4f}',
        "DecisionHoldExact": f'{by["combined_holdout", "exact"]["exact_total"]:.4f}',
        "DecisionHoldRobust": f'{by["combined_holdout", "robust"]["exact_total"]:.4f}',
        "DecisionRepEV": f'{g["repeat_evsi_log_k2"]:.5f}',
        "DecisionFlowEV": f'{g["flow_evsi_log_k2"]:.5f}',
        "DecisionSpatialEV": f'{individual["spatial"]["evsi"]:.4f}',
        "DecisionSingleFlowEV": f'{individual["flow"]["evsi"]:.4f}',
        "DecisionPairEV": f'{individual["spatial+flow"]["evsi"]:.4f}',
        "DecisionConditionalFlowEV": f'{individual["spatial+flow"]["evsi"] - individual["spatial"]["evsi"]:.4f}',
        "DecisionTailExact": f'{exact["expected_shortfall_95"]:.3f}',
        "DecisionTailFixed": f'{nominal["fixed"]["expected_shortfall_95"]:.3f}',
        "DecisionEntropic": f'{study.nominal.loss.entropic_threshold(config["risk_aversion"]):.3f}',
        "DecisionContinueProb": f'{next(r["probability"] for r in evaluation.paths if r["policy"] == "exact" and r["sequence"].endswith("=0") and r["tokens"] == 1):.3f}',
        "DecisionRobustFlag": f'{evaluation.robust.flag_probability[-1]:.3f}',
    }
    return dict(macros=macros, nominal_exact={p: r["exact_total"] for p, r in nominal.items()},
                worst_in_set=robust_max, fixed=[study.names[i] for i in evaluation.fixed],
                d_opt=[study.names[i] for i in evaluation.d_subset],
                robust=[study.names[i] for i in evaluation.robust.subset],
                robust_flag_probabilities=evaluation.robust.flag_probability.tolist(),
                robust_dual_weights=evaluation.robust.dual_weights.tolist(),
                robust_lower_bound=evaluation.robust.lower_bound,
                paired_improvement_ci=[-exact["paired_fixed_ci_high"], -exact["paired_fixed_ci_low"]])


def generate(root: Path, figures: bool = True) -> None:
    study = load_study(root)
    values = catalogue_values(study)
    allocation = frontier(study)
    priors = prior_sensitivity(study)
    gaussian, distributions = gaussian_benchmark(study)
    evaluation = evaluate(study)
    result = root / "results" / "decision"
    result.mkdir(parents=True, exist_ok=True)
    layout = {
        "catalogue": values, "frontiers": allocation, "prior_sensitivity": priors,
        "gaussian": gaussian, "policy_evaluation": evaluation.metrics,
        "monte_carlo_convergence": evaluation.convergence, "regret_distribution": evaluation.distribution,
        "decision_paths": evaluation.paths, "risk_sensitivity": risk_sensitivity(study),
    }
    for name, rows in layout.items():
        write_csv(result / f"{name}.csv", rows)
    state_rows, channel_rows = [], []
    for scenario in study.scenarios:
        model = scenario.experiment
        for i, p in enumerate(model.prior):
            state_rows.append(dict(scenario=scenario.name, state=i, prior=p, drop_K=study.insert_drop_K[i],
                                   axial_heat_rate_W=study.flow_W[i], insert_conductivity_W_mK=scenario.conductivity_W_mK[i],
                                   event=int(model.positive[i]), loss_per_token=model.rate, robust_set=int(scenario.robust_set)))
            channel_rows.extend(dict(scenario=scenario.name, state=i, measurement=name,
                                     probability_bit_1=model.likelihood[j, i], tokens=model.costs[j])
                                for j, name in enumerate(study.names))
    write_csv(result / "states.csv", state_rows)
    write_csv(result / "likelihoods.csv", channel_rows)
    write_trials(root / "data/synthetic/decision_trials.csv.gz", study, evaluation)
    summary = report_inputs(study, evaluation, gaussian, values)
    (result / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [r"% Regenerated by inverse_heat_transfer.decision_pipeline."]
    lines += [rf"\newcommand{{\{name}}}{{{value}}}" for name, value in summary["macros"].items()]
    for row in evaluation.metrics:
        if row["scenario"] == "nominal":
            identifier = row["policy"].replace("_", "").title()
            fields = (row["exact_terminal_loss"], row["exact_expenditure"], row["exact_total"], row["exact_error_frequency"])
            cells = " & ".join(f"{float(value):.4f}" for value in fields)
            lines.append(rf"\newcommand{{\Policy{identifier}}}{{{POLICY_NAMES[row['policy']]} & {cells} \\}}")
    (root / "report/decision_computed.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if figures:
        from .visualisation import render
        render(root / "figures", study, evaluation, values, allocation, gaussian, distributions)
    print(f"Decision study regenerated: {len(study.scenarios)} scenarios, "
          f"{study.config['study']['evaluation_trials']:,} paired worlds per scenario.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--no-figures", action="store_true", help="Regenerate numerical results and synthetic data only")
    args = parser.parse_args()
    generate(args.root, figures=not args.no_figures)


if __name__ == "__main__":
    main()
