"""Decision mathematics, limiting cases, policy feasibility and data isolation."""

from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import lognorm

from inverse_heat_transfer.acquisition_policies import (
    FLAG, PASS, available, d_optimum, feasible, fixed_optimum, fixed_policy, reveal, sequential,
)
from inverse_heat_transfer.bayesian_inference import Gaussian, conductivity_actions
from inverse_heat_transfer.decision_theory import BinaryLoss, Experiment
from inverse_heat_transfer.evaluation import policy_set, tail_mean
from inverse_heat_transfer.experimental_design import load_study
from inverse_heat_transfer.robust_optimisation import minimax
from inverse_heat_transfer.simulation import Trials, draw, exact_metrics, run_policy
from inverse_heat_transfer.value_of_information import catalogue_values, gaussian_benchmark, risk_sensitivity

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def study():
    return load_study(ROOT)


@pytest.mark.parametrize("value", [-2.0, 0.1, 2.0])
def test_gaussian_update_matches_precision_form(value):
    mean = np.array([-.02, .10])
    sigma = np.array([[.1, .075], [.075, .2]])
    prior = Gaussian(mean, sigma)
    h = np.array([1., -.4])
    noise = .09
    updated = prior.update(h, value, noise)
    precision = np.linalg.inv(sigma) + np.outer(h, h) / noise**2
    alternative_cov = np.linalg.inv(precision)
    np.testing.assert_allclose(updated.covariance, alternative_cov)
    np.testing.assert_allclose(updated.mean, alternative_cov @ (np.linalg.solve(sigma, mean) + h*value/noise**2))


def test_gaussian_factorisation_and_adaptivity_limit():
    model = Gaussian([0., .2], [[.3, 0.], [0., .1]])
    h, g = [1., 0.], [0., 1.]
    post1, post2 = [model.update(h, v, .12) for v in (.2, -.5)]
    assert post1.mean[1] == model.mean[1]
    assert post1.covariance[1, 1] == model.covariance[1, 1]
    assert post1.sample_value(h, .12, g) == 0
    assert post1.mutual_information(h, .12) > 0
    assert post1.sample_value(g, .1, [-1., 1.]) == post2.sample_value(g, .1, [-1., 1.])
    perfect = post1.sample_value(g, 0, g)
    assert perfect == pytest.approx(post1.covariance[1, 1])
    assert perfect > post1.sample_value(g, 1e-4, g) > post1.sample_value(g, 1., g)
    assert post1.sample_value(g, 1e6, g) < 1e-12
    assert post1.mutual_information([0., 0.], 0) == 0


def test_repeated_and_two_coordinate_gaussian_observations():
    prior = Gaussian([0, 0], np.diag([.25,.04]))
    posterior = prior
    for _ in range(10):
        posterior = posterior.update([1, 0], .12, .07)
    expected = 1/(1/.25+10/.07**2)
    assert posterior.covariance[0, 0] == pytest.approx(expected)
    assert posterior.covariance[1, 1] == prior.covariance[1, 1]
    calibrated = posterior.update([0, 1], .05, .01)
    assert calibrated.covariance[1, 1] < .000101


def test_log_normal_loss_quadrature_is_independent():
    reference, mu, sigma = 130, .035, .27
    result = conductivity_actions(mu, sigma**2, reference)
    distribution = lognorm(sigma, scale=reference*np.exp(mu))
    median = result["absolute_action"]
    absolute = quad(lambda x: (median-x)*distribution.pdf(x), 0, median)[0]
    absolute += quad(lambda x: (x-median)*distribution.pdf(x), median, np.inf)[0]
    assert result["absolute_risk"] == pytest.approx(absolute, rel=1e-9)
    assert result["squared_action"] == pytest.approx(distribution.mean())
    assert result["squared_risk"] == pytest.approx(distribution.var())


@pytest.mark.parametrize("matrix", [[[1., 2.], [2., 1.]], [[1., .1], [.2, 1.]], [[np.nan, 0], [0, 1]]])
def test_invalid_gaussian(matrix):
    with pytest.raises(ValueError):
        Gaussian([0, 0], matrix)


def test_decision_threshold_and_risk_sensitive_switch(study):
    loss = BinaryLoss(1, 2)
    assert loss.threshold == pytest.approx(1/3)
    assert loss.entropic_threshold(.7) == pytest.approx(1/(2+np.exp(.7)))
    assert loss.entropic_threshold(0) == loss.threshold
    assert loss.entropic_threshold(1e6) == 0.0
    rows = [r for r in risk_sensitivity(study) if r["history"] == "spatial=0"]
    assert [r["selected_action"] for r in rows] == ["pass", "flag"]
    with pytest.raises(ValueError):
        BinaryLoss(0, 1)


def simple(likelihood, rate=0.0):
    return Experiment([.55, .45], [False, True], likelihood, tuple([1]*len(likelihood)), rate, BinaryLoss(1, 2))


def test_perfect_uninformative_and_impossible_observations():
    model = simple([[.4, .4], [0, 1], [1, 1]])
    np.testing.assert_allclose(model.posterior((0,), (0,)), model.prior)
    assert model.evsi((0,)) == pytest.approx(0)
    assert model.evsi((1,)) == pytest.approx(model.risk())
    assert model.risk((0,1,2)) == 0.0
    assert model.information((0,)) == pytest.approx(0., abs=1e-14)
    with pytest.raises(ValueError, match="impossible"):
        model.posterior((2,), (0,))
    with pytest.raises(ValueError):
        simple([[.2, 1.5]])


@pytest.mark.parametrize("noise", [.01,.1,.25,.49])
def test_binary_evsi_declines_with_symmetric_noise(noise):
    base = simple([[noise, 1-noise], [.5, .5]])
    degraded = simple([[noise+.01, 1-noise-.01]])
    assert base.evsi((0,)) >= degraded.evsi((0,)) - 1e-12 >= -1e-12
    assert base.risk((0, 1)) == pytest.approx(base.risk((0,)))


def test_conditional_expectation_bayes_risk_and_complementarity(study):
    m = study.nominal
    for i, j in product(range(len(m.costs)), repeat=2):
        subset = (i,) if i == j else (i,j)
        posterior_average = np.zeros(len(m.prior))
        for bits in product((0,1), repeat=len(subset)):
            posterior_average += m.posterior(subset, bits) * m.joint(subset,bits).sum()
        np.testing.assert_allclose(posterior_average, m.prior)
    assert min(row["evsi"] for row in catalogue_values(study)) >= -1e-12
    assert m.evsi((0,)) == pytest.approx(0, abs=1e-12)
    assert m.evsi((0,4)) > m.evsi((4,)) + m.evsi((0,))
    assert m.information((0,1,2,3), study.flow_state) == pytest.approx(0, abs=1e-13)
    assert m.information((0,1,2,3)) > 0.1


@pytest.mark.parametrize("budget", [0, 1, 2, 3, 4, 6, 8, 10])
def test_feasible_and_exact_against_fixed(budget, study):
    m = study.nominal
    subsets = list(feasible(m.costs, budget))
    assert len(set(subsets)) == len(subsets)
    assert all(sum(m.costs[i] for i in subset) <= budget for subset in subsets)
    _, fixed = fixed_optimum(m, budget)
    policy, optimal, _ = sequential(m,budget)
    assert optimal <= fixed + 1e-12 <= m.risk() + 1e-12
    analytic = exact_metrics(policy,m,budget)
    assert sum(analytic[:2]) == pytest.approx(optimal, abs=1e-12)
    assert set(d_optimum(m,budget,study.information)).issubset(range(len(m.costs)))


def test_high_cost_stops_and_free_perfect_reading_is_acquired():
    m = simple([[0., 1.]])
    assert sequential(m, 1)[1] == 0.
    high = replace(m, rate=10)
    policy, loss, _ = sequential(high, 1)
    assert loss == high.risk()
    assert policy((-1,))[0][0] == FLAG


def test_history_validation_and_nonanticipation(study):
    m = study.nominal
    exact, _, _ = sequential(m, 6)
    assert exact((-1,)*6)[0][0] == 0
    assert exact((1,-1,-1,-1,-1,-1)) == ((PASS, 1.0),)
    assert available((1,-1,-1,-1,-1,-1), m.costs, 6) == (1,2,3,4,5)
    assert reveal((-1,)*6, 0, 1) == (1,-1,-1,-1,-1,-1)
    with pytest.raises(ValueError):
        reveal((1,-1), 0, 0)
    world1 = Trials(np.array([1]), np.ones((1,6), dtype=bool), np.zeros((1,7)))
    future = world1.potential.copy()
    future[:,1:] = False
    world2 = Trials(np.array([0]), future, world1.uniforms)
    a, b = [run_policy(exact,m,6,world) for world in (world1,world2)]
    for field in ("tokens","flag","first","count"):
        np.testing.assert_array_equal(getattr(a,field), getattr(b,field))
    assert a.terminal_loss[0] != b.terminal_loss[0]
    with pytest.raises(ValueError, match="unaffordable"):
        run_policy(lambda _: ((5,1.0),),m,1,world1)


def test_robust_program_has_valid_primal_dual_and_mixing(study):
    pool = tuple(s.experiment for s in study.scenarios if s.robust_set)
    answer = minimax(pool,6)
    policy = fixed_policy(study.nominal,answer.subset,answer.flag_probability)
    evaluated = [sum(exact_metrics(policy,m,6)[:2]) for m in pool]
    np.testing.assert_allclose(evaluated, answer.scenario_loss)
    assert answer.objective == pytest.approx(answer.lower_bound, abs=1e-10)
    assert 0 < answer.flag_probability[-1] < 1
    assert np.dot(answer.dual_weights, answer.scenario_loss) == pytest.approx(answer.objective)
    single = minimax((study.nominal,),6)
    assert single.objective == pytest.approx(fixed_optimum(study.nominal,6)[1])


def test_simulation_reproducibility_and_exact_agreement(study):
    model = study.nominal
    a, b = [draw(model,25000,np.random.default_rng(2027)) for _ in range(2)]
    np.testing.assert_array_equal(a.states,b.states)
    np.testing.assert_array_equal(a.potential,b.potential)
    np.testing.assert_array_equal(a.uniforms,b.uniforms)
    policies, _, _, _ = policy_set(study)
    for policy in policies.values():
        ra, rb = run_policy(policy,model,6,a), run_policy(policy,model,6,b)
        np.testing.assert_array_equal(ra.total,rb.total)
        exact = sum(exact_metrics(policy,model,6)[:2])
        assert abs(ra.total.mean() - exact) <= 4.5*ra.total.std(ddof=1)/np.sqrt(len(ra.total)) + 1e-12
        assert ra.tokens.max() <= 6


def test_conditioning_and_outputs_are_explicitly_synthetic(study):
    # The designed cases use physical units but form a four-point synthetic probability space.
    assert len(study.conductivity_W_mK) == 4
    np.testing.assert_array_equal(study.nominal.positive, [False,True,False,False])
    assert not study.scenarios[-1].robust_set
    assert all(np.isfinite(s.experiment.likelihood).all() for s in study.scenarios)
    rows, _ = gaussian_benchmark(study)
    assert rows[0]["repeat_evsi_log_k2"] > rows[0]["flow_evsi_log_k2"]
    assert rows[1]["repeat_evsi_log_k2"] < rows[1]["flow_evsi_log_k2"]


def test_tail_mean_handles_fractional_quantile_mass():
    assert tail_mean(np.array([0., 1., 2.]), .5) == pytest.approx(5/3)


def test_observation_order_leaves_belief_and_set_value_invariant(study):
    model = study.nominal
    np.testing.assert_allclose(model.posterior((0,4),(1,0)),model.posterior((4,0),(0,1)),atol=1e-14)
    assert model.risk((0,4)) == pytest.approx(model.risk((4,0)))
