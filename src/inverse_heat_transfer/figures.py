"""Typeset scientific graphics using the computed analysis objects."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .models import loss_exact, matrix

COLOURS = ("#006CA8", "#AC4200", "#007A61")
INK = "#182634"
METADATA = {"Author": "Zilan Younes", "Creator": "Zilan Younes",
            "CreationDate": None, "ModDate": None}


def _canvas(columns=2, height=3.0):
    return plt.subplots(1, columns, figsize=(7.1, height), layout="constrained")


def save_figure(fig, directory: Path, name: str):
    for suffix in ("png", "pdf"):
        metadata = METADATA if suffix == "pdf" else {"Author": "Zilan Younes"}
        fig.savefig(directory / f"{name}.{suffix}", dpi=300, metadata=metadata)
    plt.close(fig)


def draw(directory, exp, analysis, synthetic, design, cfg):
    """Export all plots as high-resolution PNG and vector PDF."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "axes.titleweight": "bold", "legend.frameon": False,
                         "axes.grid": True, "grid.alpha": 0.18,
                         "pdf.fonttype": 42, "lines.linewidth": 1.6})
    x, y = exp.x_m, exp.temperature_degC
    cuts = analysis["cuts"]
    fig, axes = _canvas()
    for i, (run, row, colour) in enumerate(zip(exp.runs, y, COLOURS, strict=True)):
        axes[0].plot(x * 1000, row, "o-", color=colour, ms=4, label=f"Run {run}")
        axes[1].plot(500 * (x[:-1] + x[1:]), -np.diff(row), "o-", color=colour, ms=4)
    for left, right in ((20, 30), (50, 60)):
        for ax in axes:
            ax.axvspan(left, right, color="#8EA0AF", alpha=.20, linewidth=0)
    axes[0].set(title="Measured profiles", xlabel="Sensor position (mm)", ylabel="Temperature (°C)")
    axes[0].legend()
    axes[1].set(title="Adjacent sensor drops", xlabel="Interval midpoint (mm)", ylabel="Temperature drop (K)")
    save_figure(fig, directory, "01_observations")

    fig, axes = _canvas()
    i = 1
    axes[0].plot(x * 1000, y[i], "ko", ms=4, label="Observed")
    grid = np.linspace(0, x[-1], 401)
    for model, (fits, colour, name) in enumerate(zip(analysis["fits"], COLOURS,
                                                   ("M0", "M1", "M2"), strict=True)):
        if model == 2:
            # Separate segments preserve the temperature jumps in the drawing.
            for j, (left, right) in enumerate(zip(np.r_[0, cuts], np.r_[cuts, x[-1]], strict=True)):
                points = np.linspace(left, np.nextafter(right, left), 80)
                axes[0].plot(points * 1000, matrix(points, x[-1], cuts, model) @ fits[i].parameters,
                             color=colour, label=name if j == 0 else None)
        else:
            axes[0].plot(grid * 1000, matrix(grid, x[-1], cuts, model) @ fits[i].parameters,
                         color=colour, linestyle=("--", "-.")[model], label=name)
        axes[1].plot(x * 1000, fits[i].residual, "o-", ms=3, color=colour, label=name)
    axes[0].set(title="Competing fits · run B", xlabel="Position (mm)", ylabel="Temperature (°C)")
    axes[0].legend(ncol=2)
    axes[1].axhline(0, color="grey", lw=.9)
    axes[1].set(title="Spatial residuals · run B", xlabel="Position (mm)", ylabel="Observed minus fitted (K)")
    save_figure(fig, directory, "02_fits")

    fig, axes = _canvas()
    for i, (run, colour) in enumerate(zip(exp.runs, COLOURS, strict=True)):
        axes[0].plot(x * 1000, analysis["low"]["rank1"][i], color=colour, label=f"Run {run}")
        axes[0].plot(x * 1000, y[i], "o", ms=3.5, color=colour)
    for name, key, colour in zip(("Run-centred", "After removing line"), ("s", "detrended_s"),
                                 COLOURS, strict=False):
        singular = analysis["low"][key]
        axes[1].semilogy([1, 2, 3], singular, "o-", color=colour, label=name)
    axes[0].set(title="Rank-one fit + run means", xlabel="Position (mm)", ylabel="Temperature (°C)")
    axes[0].legend()
    axes[1].set(title="Singular spectrum", xlabel="Component", ylabel="Singular value (K)", xticks=[1, 2, 3])
    axes[1].legend()
    save_figure(fig, directory, "03_low_rank")

    fig, axes = _canvas()
    profile = analysis["ridge"]
    q, k, obj = profile["q"], profile["k"], profile["sse"]
    contours = axes[0].contourf(k, q, np.log10(1 + np.maximum(0, obj - profile["min_sse"])), 16,
                                cmap="GnBu")
    fig.colorbar(contours, ax=axes[0], label=r"$\log_{10}(1 + \Delta\mathrm{SSE}/\mathrm{K}^2)$")
    axes[0].plot(profile["ridge_k"], q, color="#8F3600", ls="--", label="Analytic ridge")
    axes[0].set(title="M0 objective · run A", xlabel="Conductivity (W m⁻¹ K⁻¹)", ylabel="Axial heat rate (W)",
                xlim=(k.min(), k.max()), ylim=(q.min(), q.max()))
    axes[0].legend(loc="upper left")
    axes[1].plot(q, profile["k_insert"], color=COLOURS[0], label="Insert conductivity")
    twin = axes[1].twinx()
    twin.spines["right"].set_visible(True)
    twin.plot(q, profile["r1"], color=COLOURS[1], ls="--")
    axes[1].set(title="Equivalent M2 fits · run A", xlabel="Fixed axial heat rate (W)",
                ylabel="Insert conductivity (W m⁻¹ K⁻¹)")
    axes[1].yaxis.label.set_color(COLOURS[0])
    twin.set_ylabel("First contact resistance (K W⁻¹)", color=COLOURS[1])
    twin.grid(False)
    save_figure(fig, directory, "04_identifiability")

    fig, axes = _canvas()
    for j, (name, colour) in enumerate(zip(("original", "clustered"), COLOURS, strict=False)):
        rows = [row for row in synthetic["samples"] if row["layout"] == name
                and row["parameter"] == "insert_k"]
        xpos = np.arange(len(rows)) + (j - 0.5) * .17
        median = np.array([row["median_percent"] for row in rows])
        low = np.array([row["p05_percent"] for row in rows])
        high = np.array([row["p95_percent"] for row in rows])
        axes[0].errorbar(xpos, median, yerr=[median - low, high - median],
                         fmt="o", capsize=3, color=colour, label=name.capitalize())
    axes[0].axhline(0, color="grey", lw=.9)
    axes[0].set(title="Synthetic insert recovery", ylabel="Relative error (%)", xlabel="Assumed sensor SD (K)",
                xticks=np.arange(len(rows)), xticklabels=[str(row["sigma_K"]) for row in rows])
    axes[0].legend()
    settings = cfg["synthetic"]
    hot, cold, ambient = [settings[key] for key in ("hot_degC", "cold_degC", "ambient_degC")]
    axes[1].plot(grid * 1000, loss_exact(grid, x[-1], synthetic["beta"], hot, cold, ambient),
                 color=COLOURS[0], label="With distributed loss")
    axes[1].plot(grid * 1000, loss_exact(grid, x[-1], 0, hot, cold, ambient),
                 color=COLOURS[1], ls="--", label="Lossless chord")
    axes[1].set(title="Synthetic loss stress test", xlabel="Position (mm)", ylabel="Temperature (°C)")
    axes[1].legend()
    save_figure(fig, directory, "05_synthetic")

    fig, axes = _canvas()
    legends = {"original": "Original", "two_extra_sensors": "+ 2 temperatures",
               "independent_heat_rate": "+ Heat rate"}
    for (name, label), colour in zip(legends.items(), COLOURS, strict=True):
        s = design["spectra"][name]
        axes[0].semilogy(np.arange(1, len(s) + 1), np.where(s > 1e-10, s, np.nan),
                         "o-", ms=4, color=colour, label=label)
    axes[0].set(title="Synthetic design · information rank", xlabel="Singular component",
                ylabel="Whitened sensitivity singular value", xticks=range(1, 8))
    axes[0].legend()
    by_name = {row["design"]: row for row in design["rows"]}
    labels = ["Heat rate\n(2 W SD)", "Heat rate\n(0.5 W SD)", "0.5 W SD +\n2 temperatures"]
    options = ["noisier_heat_rate", "independent_heat_rate", "extra_sensors_and_heat_rate"]
    theory = [100 * by_name[name]["full_insert_log_sd"] for name in options]
    mc = [100 * by_name[name]["linearised_MC_sd"] for name in options]
    axes[1].bar(np.arange(3), theory, color="#BCD9E6", label="Linearised SD")
    axes[1].plot(np.arange(3), mc, "o", color=COLOURS[1], label="Monte Carlo SD")
    axes[1].set(title="Synthetic design · insert precision", ylabel="SD of log conductivity × 100",
                xticks=np.arange(3), xticklabels=labels)
    axes[1].legend()
    save_figure(fig, directory, "06_design")
