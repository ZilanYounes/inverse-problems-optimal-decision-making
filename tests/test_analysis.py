"""Preservation, identifiable combinations and pipeline reproducibility."""

import json
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from inverse_heat_transfer.data import load_experiment, read_config
from inverse_heat_transfer.experimental import analyse, endpoint_holdout, low_rank, perturb
from inverse_heat_transfer.pipeline import ridge
from inverse_heat_transfer.synthetic import design_study, recovery

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/experimental"
EXP, CONFIG = load_experiment(DATA), read_config(ROOT)
CUTS = np.array([.025, .055])


def test_transcription_and_provenance():
    expected = [[68, 66.3, 63.4, 52.2, 48.9, 47.2, 35.7, 34.2, 32.4],
                [83, 82.9, 78.5, 62.9, 58.5, 56.2, 40.3, 38.1, 35.6],
                [99.3, 94.8, 88.8, 68.5, 63.5, 60.9, 42.4, 37.9, 34.1]]
    np.testing.assert_array_equal(EXP.temperature_degC, expected)
    np.testing.assert_array_equal(EXP.power_W, [36, 53, 47])
    np.testing.assert_array_equal(EXP.alternative_W, [37, 54, 47])
    metadata = json.loads((DATA / "provenance.json").read_text(encoding="utf-8"))
    assert metadata["fields"]["baseline_electrical_W"]["unit"] == "W"
    assert metadata["fields"]["x_mm"]["unit"] == "mm"
    assert metadata["fields"]["A_degC"]["unit"] == "degC"
    assert "axial heat flow" in metadata["missing"]


def test_bad_unit_label_and_nonfinite_value(tmp_path):
    copytree(DATA, tmp_path / "data")
    path = tmp_path / "data/temperatures.csv"
    original = path.read_text()
    path.write_text(original.replace("x_mm", "x_cm"))
    with pytest.raises(ValueError, match="columns or units"):
        load_experiment(path.parent)
    path.write_text(original.replace("68.0", "nan"))
    with pytest.raises(ValueError, match="readings"):
        load_experiment(path.parent)


def test_low_rank_against_gram_eigenvalues():
    actual = low_rank(EXP.temperature_degC, EXP.x_m)
    centred = EXP.temperature_degC - EXP.temperature_degC.mean(axis=1, keepdims=True)
    gram = centred @ centred.T
    assert actual["metrics"]["run_centred"] == pytest.approx(
        np.linalg.eigvalsh(gram)[-1] / np.trace(gram), abs=5e-15)
    assert actual["metrics"]["linear_share"] < actual["metrics"]["run_centred"]


@pytest.mark.parametrize("held", range(3))
def test_holdout_has_no_interior_leakage(held):
    y = EXP.temperature_degC.copy()
    before = endpoint_holdout(y, EXP.x_m)
    y[held, 1:-1] += 19 * np.arange(1, 8)
    after = endpoint_holdout(y, EXP.x_m)
    for method in after:
        np.testing.assert_array_equal(before[method][held], after[method][held])


def test_covariance_after_transforming_sensor_errors():
    differencing = np.eye(9)[:-1] - np.eye(9)[1:]
    referencing = np.eye(9)[:1] - np.eye(9)[1:]
    centring = np.eye(9) - np.ones((9, 9)) / 9
    assert (differencing @ differencing.T)[0, 1] == -1
    assert (referencing @ referencing.T)[0, 1] == 1
    assert np.linalg.matrix_rank(centring) == 8
    for transform in (differencing, referencing, centring):
        np.testing.assert_allclose(transform @ np.ones(9), 0, atol=1e-15)


def test_power_geometry_and_flat_profile():
    result = analyse(EXP, CONFIG)
    assert len(result["power"]) == 4
    assert len(result["geometry"]) == 81
    assert result["power"][-1]["A_endpoint_k"] / result["power"][0]["A_endpoint_k"] == pytest.approx(37/36)
    assert result["power"][-1]["B_insert_k"] / result["power"][0]["B_insert_k"] == pytest.approx(54/53)
    for run in EXP.runs:
        sses = [r["sse_K2"] for r in result["geometry"] if r["run"] == run]
        assert np.ptp(sses) < 1e-10
    assert np.ptp(ridge(EXP, result, CONFIG)["sse_m2"]) < 1e-10


def test_repeatable_monte_carlo_and_design():
    first = perturb(EXP, CONFIG, np.random.default_rng(42))
    second = perturb(EXP, CONFIG, np.random.default_rng(42))
    assert first == second
    result = design_study(EXP.x_m, CUTS, EXP.area_m2, CONFIG, np.random.default_rng(42))
    rows = {r["design"]: r for r in result["rows"]}
    assert rows["two_extra_sensors"]["rank"] == rows["repeat_at_same_heat"]["rank"] == 6
    assert rows["additional_relative_heats"]["rank"] == 6
    assert rows["independent_heat_rate"]["rank"] == 7
    assert rows["extra_sensors_and_heat_rate"]["full_insert_log_sd"] < rows["independent_heat_rate"]["full_insert_log_sd"]
    assert rows["independent_heat_rate"]["full_insert_log_sd"] < rows["noisier_heat_rate"]["full_insert_log_sd"]
    assert len(result["candidates"]) == 171


def test_noise_and_placement_degrade_synthetic_recovery():
    s = recovery(EXP.x_m, CUTS, EXP.area_m2, CONFIG, np.random.default_rng(42))
    rows = {(r["layout"], r["sigma_K"], r["parameter"]): r for r in s["samples"]}
    assert rows["original", .1, "insert_k"]["rmse_percent"] < rows["original", .5, "insert_k"]["rmse_percent"]
    assert rows["original", .5, "insert_k"]["rmse_percent"] < rows["clustered", .5, "insert_k"]["rmse_percent"]
    assert s["loss_q_in_W"] > s["loss_q_out_W"] > 0
