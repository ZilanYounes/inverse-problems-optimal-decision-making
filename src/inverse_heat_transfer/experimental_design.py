"""A synthetic, physically linked catalogue of binary observation channels."""

from dataclasses import dataclass
from pathlib import Path
import tomllib

import numpy as np
from scipy.special import ndtr

from .decision_theory import BinaryLoss, Experiment
from .models import path_basis


@dataclass(frozen=True)
class Scenario:
    """A named evaluation model. A scenario may be excluded from robust optimisation."""

    name: str
    experiment: Experiment
    robust_set: bool
    conductivity_W_mK: np.ndarray


@dataclass(frozen=True)
class Study:
    """Configured observation catalogue and two-by-two synthetic state space."""

    config: dict
    scenarios: tuple[Scenario, ...]
    names: tuple[str, ...]
    labels: tuple[str, ...]
    information: np.ndarray
    shape_state: np.ndarray
    flow_state: np.ndarray
    flow_W: np.ndarray
    insert_drop_K: np.ndarray
    conductivity_W_mK: np.ndarray

    @property
    def nominal(self) -> Experiment:
        return self.scenarios[0].experiment


def load_study(root: Path) -> Study:
    """Load the declared synthetic design and derive each likelihood from its physical channel."""
    with (root / "decision-study.toml").open("rb") as stream:
        return build_study(tomllib.load(stream))


def build_study(config: dict) -> Study:
    standard = config["study"]
    physical = config["physical"]
    measures = config["measurement"]
    shape_state = np.repeat([0, 1], 2)
    flow_state = np.tile([0, 1], 2)
    flow = np.array(physical["flows_W"])[flow_state]
    reference = np.array(physical["reference_drop_K"])
    increment = np.array(physical["drop_increment_K"])
    drop = reference[1] + increment[1] * shape_state
    area = np.pi * (physical["diameter_mm"] / 2000)**2
    length = physical["length_mm"]
    cuts = np.array(physical["interfaces_mm"], dtype=float)
    k = flow * (cuts[1] - cuts[0]) / (1000 * area * drop)
    positive = k > physical["conductivity_threshold_W_mK"]
    costs = tuple(m["tokens"] for m in measures)
    loss = BinaryLoss(standard["false_positive"], standard["false_negative"])
    if (not np.all(np.isfinite(k) & (k > 0)) or not positive.any() or positive.all()
            or len({m["name"] for m in measures}) != len(measures)):
        raise ValueError("Invalid physical states, threshold or catalogue labels")

    def channel(measure: dict, scenario: dict) -> tuple[np.ndarray, float]:
        sd = measure["noise_sd"]
        if measure["kind"] == "flow":
            return flow + scenario.get("flow_bias_W", 0), sd * scenario.get("flow_noise_factor", 1)
        if measure["kind"] != "temperature":
            raise ValueError("Unrecognised observation type")
        x = np.asarray(measure["positions_mm"], dtype=float)
        if x.size not in (1, 2):
            raise ValueError("A temperature design uses a point or a two-point contrast")
        joins = cuts + scenario.get("interface_shift_mm", [0.0, 0.0])
        fractions, steps, _ = path_basis(x, length, joins)
        basis = np.column_stack((fractions, steps))
        drops = reference[None, :] + shape_state[:, None] * increment[None, :]
        offset = scenario.get("curvature_K", 0) * 4 * (x / length) * (1 - x / length)
        # Negative temperature is increasing in drop; the two-point contrast drops the intercept.
        t = physical["reference_hot_degC"] - measure["multiplier"] * (drops @ basis.T) + offset
        mean = -t[:, 0] if x.size == 1 else t[:, 0] - t[:, 1]
        return mean, sd * scenario.get("temperature_noise_factor", 1)

    information = []
    thresholds = []
    for measure in measures:
        mean, sd = channel(measure, {})
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError("Analog observation SD must be positive")
        thresholds.append(float((mean.min() + mean.max()) / 2))
        derivative = np.array([mean[2] - mean[0], mean[1] - mean[0]]) / (sd * np.sqrt(2 * np.pi))
        information.append(4 * np.outer(derivative, derivative))
    scenarios = []
    for scenario in config["scenario"]:
        channels = [channel(m, scenario) for m in measures]
        if any(not np.isfinite(sd) or sd <= 0 for _, sd in channels):
            raise ValueError("Scenario observation SD must be positive")
        prob = np.array([ndtr((mean - cut) / sd) for (mean, sd), cut in zip(channels, thresholds, strict=True)])
        joins = cuts + scenario.get("interface_shift_mm", [0.0, 0.0])
        scenario_k = k * (joins[1] - joins[0]) / (cuts[1] - cuts[0])
        event = scenario_k > physical["conductivity_threshold_W_mK"]
        model = Experiment(scenario["prior"], event, prob, costs,
                           standard["cost_per_token"] * scenario.get("cost_factor", 1), loss)
        scenarios.append(Scenario(scenario["name"], model, scenario["robust_set"], scenario_k))
    if not scenarios or scenarios[0].name != "nominal" or not scenarios[0].robust_set:
        raise ValueError("The nominal reference scenario must be the first robust scenario")
    return Study(config, tuple(scenarios), tuple(m["name"] for m in measures),
                 tuple(m["label"] for m in measures), np.array(information),
                 shape_state, flow_state, flow, drop, k)
