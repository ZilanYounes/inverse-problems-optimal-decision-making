"""Read and validate the experimental records and their explicit units."""

import csv
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]


@dataclass(frozen=True)
class Experiment:
    """Three runs on a shared grid, with temperature rows ordered by run."""

    runs: tuple[str, ...]
    x_m: Vector
    temperature_degC: Vector
    power_W: Vector
    alternative_W: Vector
    diameter_m: float
    reference_k: float

    @property
    def area_m2(self) -> float:
        """Nominal circular cross-sectional area."""
        return np.pi * self.diameter_m**2 / 4


def read_config(root: Path) -> dict:
    """Return all geometry and synthetic analysis scenarios."""
    with (root / "study.toml").open("rb") as stream:
        return tomllib.load(stream)


def load_experiment(folder: Path) -> Experiment:
    """Convert nominal millimetres to metres and retain both power records."""
    meta = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    runs = tuple(meta["run_ids"])
    if runs != ("A", "B", "C"):
        raise ValueError("Expected the three MEM222 runs in A/B/C order")
    columns = ["sensor", "x_mm", "section", *(run + "_degC" for run in runs)]
    with (folder / "temperatures.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != columns:
            raise ValueError("Unexpected temperature columns or units")
        rows = list(reader)
    x = np.array([float(row["x_mm"]) for row in rows]) / 1000
    temp = np.array([[float(row[key]) for row in rows] for key in columns[3:]])
    if ([int(row["sensor"]) for row in rows] != list(range(1, 10))
            or [row["section"] for row in rows] != ["hot"] * 3 + ["insert"] * 3 + ["cold"] * 3
            or not np.allclose(x, np.arange(9) / 100, rtol=0, atol=1e-14)
            or not np.isfinite(temp).all()):
        raise ValueError("Invalid sensor identifiers, positions, assignments or readings")
    with (folder / "power.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["run", "baseline_electrical_W", "alternative_electrical_W"]:
            raise ValueError("Unexpected power columns or units")
        rows = list(reader)
    if tuple(row["run"] for row in rows) != runs:
        raise ValueError("Power identifiers must match the temperature runs")
    p, alt = np.array([[float(row[key]) for row in rows] for key in reader.fieldnames[1:]])
    apparatus = meta["apparatus"]
    d = float(apparatus["diameter_mm"]["value"]) / 1000
    ref = float(apparatus["reference_conductivity"]["value"])
    positive = np.r_[p, alt, d, ref]
    if not np.all(np.isfinite(positive) & (positive > 0)):
        raise ValueError("Powers, diameter and reference conductivity must be finite and positive")
    return Experiment(runs, x, temp, p, alt, d, ref)
