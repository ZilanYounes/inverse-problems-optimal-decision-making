"""Numerical and physical regression tests with independent analytical controls."""

from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import approx_fprime, nnls

from inverse_heat_transfer.data import load_experiment
from inverse_heat_transfer.inverse import lab_methods, loss_fit, solve
from inverse_heat_transfer.models import (
    log_jacobian, loss_exact, loss_grid, matrix, path_basis, physical_drops,
)
from inverse_heat_transfer.synthetic import rank_and_singular, resistance_network

ROOT = Path(__file__).resolve().parents[1]
EXP = load_experiment(ROOT / "data/experimental")
X, AREA, LENGTH = EXP.x_m, EXP.area_m2, EXP.x_m[-1]
CUTS = np.array([.025, .055])
K, R, Q = np.array([180., 113., 150.]), np.array([.58, .64]), 18.
HOT = 86.


def test_homogeneous_dirichlet_and_conservation():
    cold = 35.
    q = AREA * K[1] * (HOT - cold) / LENGTH
    drop, _ = physical_drops(q, K[1:2], [], [LENGTH], AREA)
    y = matrix(X, LENGTH, CUTS, 0) @ np.r_[HOT, drop]
    np.testing.assert_allclose(y[[0, -1]], [HOT, cold], atol=2e-13)
    np.testing.assert_allclose(-K[1] * AREA * np.diff(y) / np.diff(X), q, atol=2e-12)


def test_interface_limits_and_heat_conservation():
    points = np.sort(np.r_[X, np.nextafter(CUTS, 0), CUTS])
    basis = matrix(points, LENGTH, CUTS, 2)
    bulk, contact = physical_drops(Q, K, R, np.diff(np.r_[0, CUTS, LENGTH]), AREA)
    theta = np.r_[HOT, bulk, contact]
    y = basis @ theta
    independent = resistance_network(points, LENGTH, CUTS, AREA, HOT, Q, K, R)
    np.testing.assert_allclose(y, independent, atol=2e-13)
    for i, cut in enumerate(CUTS):
        right = int(np.searchsorted(points, cut))
        assert y[right-1] - y[right] == pytest.approx(Q * R[i])
    classes = np.searchsorted(CUTS, X)
    at_sensors = matrix(X, LENGTH, CUTS, 2) @ theta
    same = classes[:-1] == classes[1:]
    local_q = -np.diff(at_sensors)[same] / np.diff(X)[same] * AREA * K[classes[:-1][same]]
    np.testing.assert_allclose(local_q, Q, atol=2e-12)


def test_piecewise_continuity_without_jumps():
    for cut in CUTS:
        left, right = matrix([np.nextafter(cut, 0), cut], LENGTH, CUTS, 1)
        np.testing.assert_allclose(left, right, rtol=0, atol=4e-16)


@pytest.mark.parametrize("scale", [.07, .5, 2., 50.])
def test_global_scale_orbit(scale):
    widths = np.diff(np.r_[0, CUTS, LENGTH])
    first = physical_drops(Q, K, R, widths, AREA)
    second = physical_drops(scale * Q, scale * K, R / scale, widths, AREA)
    np.testing.assert_allclose(first[0], second[0], atol=1e-13)
    np.testing.assert_allclose(first[1], second[1], atol=1e-13)


def test_similar_metres_and_millimetres_give_same_shape_basis():
    np.testing.assert_allclose(matrix(X, LENGTH, CUTS, 2),
                               matrix(1e3*X, 1e3*LENGTH, 1e3*CUTS, 2), atol=1e-14)
    np.testing.assert_allclose(AREA, np.pi * .0125**2)


def test_log_jacobian_and_null_direction():
    truth = np.r_[HOT, np.log(Q), np.log(K), np.log(R)]
    exact = log_jacobian(X, LENGTH, CUTS, Q, K, R, AREA)

    def evaluate(theta):
        p = np.exp(theta[1:])
        return resistance_network(X, LENGTH, CUTS, AREA, theta[0], p[0], p[1:4], p[4:])

    step = 2e-5
    finite = (approx_fprime(truth, evaluate, step) + approx_fprime(truth, evaluate, -step)) / 2
    np.testing.assert_allclose(exact, finite, rtol=5e-9, atol=7e-9)
    np.testing.assert_allclose(exact @ [0, 1, 1, 1, 1, -1, -1], 0, atol=2e-14)
    assert rank_and_singular(exact)[0] == 6
    assert rank_and_singular(np.vstack((exact, [0, Q, 0, 0, 0, 0, 0])))[0] == 7


@pytest.mark.parametrize("model", [0, 1, 2])
@pytest.mark.parametrize("run", range(3))
def test_linear_methods_and_objective(model, run):
    a = matrix(X, LENGTH, CUTS, model)
    y = EXP.temperature_degC[run]
    f = solve(a, y)
    ols = solve(a, y, constrained=False)
    direct, _ = nnls(a[:, 1:] - a[:, 1:].mean(0), y - y.mean())
    np.testing.assert_allclose(f.parameters[1:], direct, atol=3e-12)
    assert f.sse == pytest.approx(np.linalg.norm(y - a @ f.parameters)**2)
    assert ols.sse <= f.sse + 1e-10
    derivative = -2 * a.T @ f.residual
    assert abs(derivative[0]) < 1e-10
    assert np.min(derivative[1:]) >= -1e-10
    np.testing.assert_allclose(f.parameters[1:] * derivative[1:], 0, atol=1e-9)


def test_binding_constraint_on_rising_temperature():
    y = 12 + X / LENGTH
    f = solve(matrix(X, LENGTH, CUTS, 0), y)
    assert f.parameters[1] == 0
    assert f.parameters[0] == pytest.approx(y.mean())


def test_independent_noiseless_recovery():
    y = resistance_network(X, LENGTH, CUTS, AREA, HOT, Q, K, R)
    fitted = solve(matrix(X, LENGTH, CUTS, 2), y)
    np.testing.assert_allclose(Q * np.diff(np.r_[0, CUTS, LENGTH]) / (AREA * fitted.parameters[1:4]), K)
    np.testing.assert_allclose(fitted.parameters[4:] / Q, R)


@pytest.mark.parametrize("n", [2, 8, 24])
def test_loss_zero_limit(n):
    x, y = loss_grid(n, LENGTH, 0, 86, 35, 22)
    np.testing.assert_allclose(loss_exact(x, LENGTH, 0, 86, 35, 22), y, atol=2e-12)


def test_loss_exact_balance_and_second_order_convergence():
    beta = 1.4
    m = np.sqrt(beta)
    hot, cold, ambient = 86, 35, 22
    g = beta * AREA * K[1] / LENGTH**2
    q_loss, _ = quad(lambda x: g * (loss_exact(x, LENGTH, beta, hot, cold, ambient) - ambient),
                     0, LENGTH)
    q_balance = AREA * K[1] * m / LENGTH * (hot+cold-2*ambient) * np.tanh(m/2)
    assert q_loss == pytest.approx(q_balance, rel=2e-13)
    errors = []
    for n in (16, 32, 64):
        x, y = loss_grid(n, LENGTH, beta, hot, cold, ambient)
        errors.append(np.max(np.abs(y - loss_exact(x, LENGTH, beta, hot, cold, ambient))))
    assert 3.9 < errors[0]/errors[1] < 4.1
    assert 3.9 < errors[1]/errors[2] < 4.1


@pytest.mark.parametrize("initial", [.01, .5, 5.])
def test_nonlinear_inverse_independent_forward(initial):
    y = loss_exact(X[1:-1], LENGTH, .17, 86, 35, 22)
    estimate, sse, _, _ = loss_fit(X[1:-1], y, LENGTH, 86, 35, 22, initial)
    assert estimate == pytest.approx(.17, abs=1.5e-6)
    assert sse < 1e-9


@pytest.mark.parametrize("cuts", [[.055, .025], [0, .055], [.025, .081], [np.nan, .05]])
def test_invalid_geometry(cuts):
    with pytest.raises(ValueError):
        path_basis(X, LENGTH, cuts)


def test_negative_physical_parameters_and_invalid_observations():
    with pytest.raises(ValueError):
        physical_drops(Q, K, [-1., .2], [.025, .03, .025], AREA)
    with pytest.raises(ValueError):
        loss_grid(8, LENGTH, -1, 86, 35, 22)
    with pytest.raises(ValueError):
        solve(matrix([0, .005], LENGTH, CUTS, 2), np.array([75., 74.]))
    with pytest.raises(ValueError):
        solve(matrix(X, LENGTH, CUTS, 0), np.full(len(X), np.nan))


def test_small_and_zero_drop_handling():
    result = lab_methods(X, EXP.temperature_degC, EXP.power_W, AREA)
    assert result["local"][1, 0] > 10000
    y = EXP.temperature_degC.copy()
    y[1, 1] = y[1, 0]
    assert np.isnan(lab_methods(X, y, EXP.power_W, AREA)["local"][1, 0])
