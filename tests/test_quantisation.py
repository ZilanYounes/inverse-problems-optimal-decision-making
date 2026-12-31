from pathlib import Path
import numpy as np
from scipy.special import ndtr
from inverse_heat_transfer.experimental_design import load_study
from inverse_heat_transfer.quantisation import (
    binary_benchmark, continuous_benchmark, equivalence, matched_experiment, spatial_parameters,
)
ROOT=Path(__file__).resolve().parents[1]

def setup_model(rate=None):
    s=load_study(ROOT)
    mu,sd=spatial_parameters(s)
    return s,matched_experiment(s,rate=rate),(mu[1]-mu[0])/(2*sd)

def test_matched_likelihood_and_nominal_values():
    s,e,d=setup_model()
    np.testing.assert_allclose(ndtr([-d,-d,d,d]),e.likelihood[0],atol=1e-14)
    np.testing.assert_array_equal(e.likelihood[1],s.nominal.likelihood[s.names.index("precise_flow")])
    bit=binary_benchmark(e)
    cont=continuous_benchmark(e,d)
    assert abs(bit["adaptive"].total-.2745036080544892)<1e-12
    gross=cont["stop"].terminal-cont["spatial_only"].terminal
    assert abs(gross-.0302)<.0001 and gross-e.rate<0
    assert cont["adaptive"].total<=bit["adaptive"].total+1e-12
    assert cont["fixed"].total<=bit["fixed"].total+1e-12

def test_full_pair_equivalence():
    s,e,d=setup_model()
    rows=equivalence(s)
    assert len(rows)==4 and all(r["adaptive"]==r["always_both"] for r in rows)
    assert abs(sum(r["probability"] for r in rows)-1)<1e-12
    assert abs(sum(r["probability"] for r in rows if not r["precise_bought"])-.4464752006044538)<1e-12

def test_price_limits_and_adaptation():
    for price in (0,.015,.045,.09,1):
        _,e,d=setup_model(price)
        for out in (binary_benchmark(e),continuous_benchmark(e,d)):
            assert out["adaptive"].total<=out["fixed"].total+1e-12
            assert out["fixed"].total<=out["stop"].total+1e-12
            if price==0: assert abs(out["adaptive"].total-out["both"].total)<1e-12
            if price==1: assert out["adaptive"].first=="stop"
