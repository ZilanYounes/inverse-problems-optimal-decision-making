"""Publication figures from the synthetic decision study and its exact benchmarks."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from matplotlib.ticker import FixedLocator
from scipy.stats import multivariate_normal

from .evaluation import POLICY_NAMES, Evaluation
from .experimental_design import Study
from .figures import save_figure

BLUE, TEAL, ORANGE, PURPLE, GREY = "#225B8F", "#007D74", "#B95B26", "#7554A0", "#647789"
COLORS = dict(zip(POLICY_NAMES, [GREY, "#A18F76", BLUE, PURPLE, ORANGE, "#528383", TEAL, "#AC5380"], strict=True))
SHORT = {"spatial": "Spatial", "repeat": "Repeat", "interface": "Interface",
         "higher_heat": "Higher heat", "flow": "Heat rate", "precise_flow": "Precise heat rate"}


def title(ax, label: str, heading: str) -> None:
    ax.set_title(f"{label}  {heading}", loc="left", fontweight="bold", pad=10)


def posterior_figure(directory: Path, gaussian: list[dict], distributions: list) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.4), layout="constrained")
    colors = [BLUE, TEAL, ORANGE, PURPLE]
    _, current = distributions[1]
    prior, _ = distributions[1]
    ax = axes[0, 0]
    q, k = np.meshgrid(np.linspace(-.6, .6, 201), np.linspace(-.65, .65, 201))
    coords = np.stack((q - k, q), axis=-1)
    for density, color, name in [(prior, GREY, "Prior"), (current, TEAL, "After log-drop reading")]:
        z = multivariate_normal.pdf(coords, density.mean, density.covariance)
        ax.contour(q, k, z / z.max(), levels=[.15, .55], colors=[color], linewidths=1.2)
        ax.plot([], [], color=color, label=name)
    ax.set(xlabel=r"Log heat rate relative to reference", ylabel=r"Log conductivity relative to reference")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    title(ax, "A", "Posterior narrows along a ridge")

    ax = axes[0, 1]
    for i, (row, color) in enumerate(zip(gaussian, colors, strict=True)):
        for fields, dy, marker, alpha in [
            (("flow_prior_mean", "flow_prior_sd"), .12, "o", .40),
            (("flow_posterior_mean", "flow_posterior_sd"), -.12, "s", 1),
        ]:
            mean, sd = (row[f] for f in fields)
            ax.errorbar(mean, i + dy, xerr=1.96 * sd, color=color, marker=marker, alpha=alpha, capsize=3)
    ax.plot([], [], "o", color=GREY, alpha=.5, label="Prior")
    ax.plot([], [], "s", color=GREY, label="After log-drop reading")
    ax.set_yticks(range(4), ["Tight", "Reference", "Wide shifted", "Correlated"])
    ax.invert_yaxis()
    ax.set_xlabel("Log heat rate, central 95% interval")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    title(ax, "B", "Scale precision depends on the prior")

    ax = axes[1, 0]
    for i, (row, color) in enumerate(zip(gaussian, colors, strict=True)):
        ax.plot([row["log_k_sd_after_flow"], row["log_k_sd"]], [i, i], color=color, alpha=.6)
        ax.scatter(row["log_k_sd"], i, color=color, marker="o")
        ax.scatter(row["log_k_sd_after_flow"], i, color=color, marker="s")
    ax.plot([], [], "o", color=GREY, label="After log drop")
    ax.plot([], [], "s", color=GREY, label="After log drop + flow")
    ax.set_yticks(range(4), ["Tight", "Reference", "Wide shifted", "Correlated"])
    ax.invert_yaxis()
    ax.set_xlabel("Posterior SD of log conductivity")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    title(ax, "C", "Flow reduces conductivity uncertainty")

    ax = axes[1, 1]
    pos = np.arange(4)
    ax.bar(pos - .18, [r["repeat_evsi_log_k2"] for r in gaussian], .36, color=BLUE, label="Log-drop repeat")
    ax.bar(pos + .18, [r["flow_evsi_log_k2"] for r in gaussian], .36, color=TEAL, label="Log heat rate")
    ax.set_yscale("log")
    ax.set_xticks(pos, ["Tight", "Reference", "Wide", "Correlated"], rotation=13)
    ax.set_ylabel("EVSI under log squared-error loss")
    ax.legend(frameon=False, fontsize=8)
    title(ax, "D", "Decision value depends on the prior")
    save_figure(fig, directory, "07_posterior_and_scale")


def design_figure(directory: Path, values: list[dict], allocation: list[dict], rate: float) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.3), layout="constrained")
    one = [r for r in values if r["number"] == 1]
    rows = [*one, next(r for r in values if r["design"] == "spatial+flow")]
    names = [SHORT[r["design"]] for r in one] + ["Spatial + heat rate"]
    pos = np.arange(len(rows))
    ax = axes[0, 0]
    ax.barh(pos - .18, [r["evsi"] for r in rows], .36, color=TEAL, label="Gross EVSI")
    ax.barh(pos + .18, [r["net_value"] for r in rows], .36, color=ORANGE, label="Net value")
    ax.axvline(0, color=GREY, lw=.7)
    ax.set_yticks(pos, names)
    ax.invert_yaxis()
    ax.set_xlabel("Expected reduction in decision-loss units")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    title(ax, "A", "Single measurements and a pair")

    ax = axes[0, 1]
    for index, row in enumerate(values):
        n = row["number"]
        if not n:
            continue
        ax.scatter(row["information_nats"], row["evsi"], s=20, color=TEAL if n == 1 else GREY,
                   alpha=.90 if n == 1 else .27, label="Single channel" if index == 1 else None)
    ax.set(xlabel="Information about both factors (nats)", ylabel="Gross EVSI (loss units)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    title(ax, "B", "Information and decision value differ")

    for panel, ax, sweep, x, label in [
        ("C", axes[1, 0], "budget", "budget", "Budget (tokens)"),
        ("D", axes[1, 1], "price", "price", "Acquisition price (loss units per token)"),
    ]:
        subset = [r for r in allocation if r["sweep"] == sweep and (sweep == "budget" or r[x] <= .12)]
        for field, pretty, color, ls in [
            ("stop_risk", "Stop", GREY, ":"), ("d_risk", "D-optimal", PURPLE, "--"),
            ("fixed_risk", "Exact fixed", BLUE, "-."), ("greedy_risk", "Greedy EVSI", ORANGE, "--"),
            ("exact_risk", "Exact adaptive", TEAL, "-"),
        ]:
            ax.plot([r[x] for r in subset], [r[field] for r in subset], color=color, ls=ls, label=pretty,
                    marker="." if field == "exact_risk" else None)
        if sweep == "budget":
            ax.xaxis.set_major_locator(FixedLocator([0, 2, 4, 6, 8, 10]))
        else:
            ax.axvline(rate, color=GREY, alpha=.5, lw=.8)
            ax.set_ylim(.06, .86)
        ax.set(xlabel=label, ylabel="Expected total loss")
        title(ax, panel, "Budget frontier" if sweep == "budget" else "Price sensitivity")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=5, loc="outside lower center")
    save_figure(fig, directory, "08_value_and_allocation")


def evaluation_figure(directory: Path, evaluation: Evaluation) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5), layout="constrained")
    ax = axes[0]
    exact = [r for r in evaluation.paths if r["policy"] == "exact"]
    positions = [(0.08,.54), (.46,.74), (.88,.92), (.88,.54), (.46,.24)]
    edges = [(0,1,"0"), (0,4,"1"), (1,2,"0"), (1,3,"1")]
    for i, j, bit in edges:
        x, y = positions[i]
        xx, yy = positions[j]
        ax.annotate("", (xx, yy), (x, y), arrowprops={"arrowstyle": "->", "color": GREY, "lw": 1.2,
                                                     "shrinkA": 30, "shrinkB": 29})
        ax.text((x+xx)/2, (y+yy)/2+.035, bit, color=GREY, fontsize=8)
    labels = {"spatial": "Spatial", "precise_flow": "Precise flow", "pass": "Pass", "flag": "Flag"}
    for row, (x, y) in zip(exact, positions, strict=True):
        ax.text(x, y, f"{labels[row['action']]}\nP(event) {row['posterior_event']:.3f}",
                va="center", ha="center", fontsize=8,
                bbox={"boxstyle": "round,pad=.32", "fc": "#E7F5F1" if row["tokens"] < 6 else "#EDF2FA",
                      "ec": "none"})
    ax.set(xlim=(-.06, 1.03), ylim=(.05, 1.05))
    ax.axis("off")
    title(ax, "A", "Exact adaptive rule at six tokens")

    ax = axes[1]
    metrics = [r for r in evaluation.metrics if r["scenario"] == "nominal" and r["policy"] != "lookahead"]
    pos = np.arange(len(metrics))
    for i, r in enumerate(metrics):
        color = COLORS[r["policy"]]
        ax.barh(i, r["exact_terminal_loss"], color=color, alpha=.90)
        ax.barh(i, r["exact_expenditure"], left=r["exact_terminal_loss"], color=color, alpha=.28)
    ax.set_yticks(pos, [POLICY_NAMES[r["policy"]] for r in metrics])
    ax.invert_yaxis()
    handles = [Patch(facecolor=GREY, alpha=.9, label="Terminal loss"),
               Patch(facecolor=GREY, alpha=.28, label="Expenditure")]
    fig.legend(handles=handles, frameon=False, fontsize=8, ncol=2, loc="outside lower right")
    ax.set_xlabel("Expected total loss and components")
    title(ax, "B", "Expected loss by policy")
    save_figure(fig, directory, "09_sequential_policy")


def robustness_figure(directory: Path, evaluation: Evaluation) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.9), layout="constrained")
    distinct = ["stop", "random", "fixed", "d_opt", "greedy", "exact", "robust"]
    grouped = {(r["scenario"], r["policy"]): r for r in evaluation.metrics}
    scenarios = list(dict.fromkeys(r["scenario"] for r in evaluation.metrics))
    ax = axes[0, 0]
    regret = np.array([[grouped[s, p]["exact_regret"] for p in distinct] for s in scenarios])
    image = ax.imshow(regret, cmap="YlGnBu", aspect="auto", vmin=0)
    ax.set_xticks(range(len(distinct)), [POLICY_NAMES[p] for p in distinct], rotation=43, ha="right", fontsize=7)
    ax.set_yticks(range(len(scenarios)), [s.replace("_", " ").capitalize() for s in scenarios], fontsize=8)
    fig.colorbar(image, ax=ax, shrink=.84, label="Expected excess loss")
    title(ax, "A", "Scenario-oracle regret")

    ax = axes[0, 1]
    offsets = {"stop":(-5,-14), "random":(-7,8), "fixed":(-4,8), "d_opt":(8,3),
               "greedy":(7,-14), "exact":(5,5), "robust":(9,-12)}
    for p in distinct:
        row = grouped["nominal", p]
        x, y = row["exact_total"], row["expected_shortfall_95"]
        ax.scatter(x, y, color=COLORS[p], s=25)
        ax.annotate(POLICY_NAMES[p], (x, y), xytext=offsets[p], textcoords="offset points", fontsize=7)
    ax.set(xlim=(.253,.516), ylim=(1.77,2.38), xlabel="Expected total loss",
           ylabel="Mean of worst 5% of realised losses")
    title(ax, "B", "Mean and tail loss")

    ax = axes[1, 0]
    for name in ("fixed", "greedy", "d_opt"):
        rows = [r for r in evaluation.distribution if r["policy"] == name]
        x = [r["paired_regret"] for r in rows]
        counts = np.array([r["frequency"] for r in rows])
        ax.step([-2.2, *x, 2.2], np.r_[0, counts.cumsum()/counts.sum(), 1],
                where="post", label=POLICY_NAMES[name], color=COLORS[name])
    ax.axvline(0, color=GREY, lw=.7)
    ax.set(xlabel="World-level excess loss against oracle", ylabel="Empirical cumulative probability")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    title(ax, "C", "Pairing reveals gains and setbacks")

    ax = axes[1, 1]
    for name in ("exact", "greedy", "d_opt"):
        rows = [r for r in evaluation.convergence if r["policy"] == name]
        n = [r["trials"] for r in rows]
        ax.plot(n, [r["estimate"] for r in rows], color=COLORS[name], marker=".", label=POLICY_NAMES[name])
        ax.fill_between(n, [r["low"] for r in rows], [r["high"] for r in rows], color=COLORS[name], alpha=.15)
        reference = grouped["nominal", name]["exact_total"] - grouped["nominal", "fixed"]["exact_total"]
        ax.axhline(reference, color=COLORS[name], ls=":", lw=.75)
    ax.axhline(0, color=GREY, lw=.6)
    ax.set(xscale="log", xlabel="Paired simulation worlds", ylabel="Mean loss difference vs exact fixed")
    ax.legend(loc="center right", bbox_to_anchor=(.99, .38), frameon=False, fontsize=8)
    title(ax, "D", "Monte Carlo convergence")
    save_figure(fig, directory, "10_policy_robustness")


def render(directory: Path, study: Study, evaluation: Evaluation, values: list[dict],
           allocation: list[dict], gaussian: list[dict], distributions: list) -> None:
    """Export all decision-study figures as vector PDF and 300 dpi PNG."""
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#253649",
                         "axes.titlecolor": "#172635", "text.color": "#172635"}):
        posterior_figure(directory, gaussian, distributions)
        design_figure(directory, values, allocation, study.nominal.rate)
        evaluation_figure(directory, evaluation)
        robustness_figure(directory, evaluation)
