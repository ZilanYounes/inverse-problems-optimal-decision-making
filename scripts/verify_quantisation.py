"""Independent numerical integration of the matched benchmark.

Uses direct section traversal for mean spatial temperatures, scalar Gaussian
densities and adaptive quadrature, not envelope intersections or solver code.
"""
from pathlib import Path
import math
import json
import tomllib
import csv
from scipy.integrate import quad

ROOT=Path(__file__).resolve().parents[1]
cfg=tomllib.loads((ROOT/"decision-study.toml").read_text())
p=cfg["physical"]
x=40.0
def temperature(shape):
    a,b=p["interfaces_mm"]
    d=[v+shape*i for v,i in zip(p["reference_drop_K"],p["drop_increment_K"])]
    return p["reference_hot_degC"]-d[0]-d[3]-d[1]*(x-a)/(b-a)
means=[-temperature(s) for s in (0,1)]
sd=next(m["noise_sd"] for m in cfg["measurement"] if m["name"]=="spatial")
d=(means[1]-means[0])/(2*sd)
qsd=next(m["noise_sd"] for m in cfg["measurement"] if m["name"]=="precise_flow")
q0,q1=p["flows_W"]
prob_high=.5*(1+math.erf((q1-q0)/(2*qsd*math.sqrt(2))))
bprob=[1-prob_high,prob_high,1-prob_high,prob_high]


def integrate(p_high,price):
    w=[.58*(1-p_high),.58*p_high,.42*(1-p_high),.42*p_high]
    def risk(v): return min(2*v[1],v[0]+v[2]+v[3])
    def split(v,bit):
        return [v[i]*(bprob[i] if bit else 1-bprob[i]) for i in range(4)]
    def joint(z):
        return [w[i]*math.exp(-.5*(z-(-d if i<2 else d))**2)/math.sqrt(2*math.pi) for i in range(4)]
    def integral(fn):
        # Split into moderate subintervals to reliably detect decision kinks.
        return sum(quad(fn,k,k+1,epsabs=1e-11,epsrel=1e-10,limit=250)[0] for k in range(-13,13))
    stop=risk(w)
    spatial=integral(lambda z:risk(joint(z)))+price
    flow=sum(risk(split(w,b)) for b in (0,1))+5*price
    both=integral(lambda z:sum(risk(split(joint(z),b)) for b in (0,1)))+6*price
    buy_s=price+integral(lambda z:min(risk(joint(z)),5*price*sum(joint(z))+sum(risk(split(joint(z),b)) for b in (0,1))))
    buy_f=5*price+sum(min(risk(split(w,b)),price*sum(split(w,b))+integral(lambda z:risk(split(joint(z),b)))) for b in (0,1))
    return dict(stop=stop,spatial_only=spatial,precise_only=flow,both=both,
                fixed=min(stop,spatial,flow,both),adaptive=min(stop,buy_s,buy_f),
                spatial_first=buy_s,precise_first=buy_f)

def main():
    summary=json.loads((ROOT/"results/decision/quantisation.json").read_text())
    actual=integrate(.38,.045)
    for k,v in actual.items():
        assert abs(v-summary["continuous"][k]["total"])<2e-8,(k,v,summary["continuous"][k])
    gross=actual["stop"]-(actual["spatial_only"]-.045)
    assert abs(gross-summary["spatial_gross_evsi"])<2e-8
    # Independent exhaustive enumeration of pair decisions from likelihoods.
    pair=list(csv.DictReader((ROOT/"results/decision/pair_equivalence.csv").open()))
    w=[.3596,.2204,.2604,.1596]
    sp=.5*(1+math.erf(d/math.sqrt(2)))
    skipped=0.
    for r in pair:
        a,b=int(r["spatial"]),int(r["precise_flow"])
        J=[w[i]*( (1-sp if i<2 else sp) if a else (sp if i<2 else 1-sp))* (bprob[i] if b else 1-bprob[i]) for i in range(4)]
        action="flag" if 2*J[1]>sum(J)-J[1] else "pass"
        assert r["adaptive"]==r["always_both"]==action
        assert abs(float(r["probability"])-sum(J))<1e-12
        if a==1: skipped+=sum(J)
    assert abs(skipped-summary["skipped_precise"])<1e-12
    assert abs(.225*skipped-summary["expected_cost_saved"])<1e-12
    # Sample actual grid points on either side of nominal.
    rows=list(csv.DictReader((ROOT/"results/decision/quantisation_sweep.csv").open()))
    for p0,c0 in [(.2,0),(.3,.03),(.4,.045),(.5,.06),(.6,.09)]:
        row=min((r for r in rows if r["spatial_type"]=="continuous"),
                key=lambda r:abs(float(r["prior_high_flow"])-p0)+abs(float(r["price"])-c0))
        v=integrate(float(row["prior_high_flow"]),float(row["price"]))
        assert abs(v["adaptive"]-float(row["adaptive_total"]))<2e-8
        assert abs(v["fixed"]-float(row["fixed_total"]))<2e-8
    print("Independent Gaussian quadrature, 4 pair outcomes, and 5 sweep points verified.")
    print("Standalone continuous gross/net EVSI:",gross,gross-.045)

if __name__=="__main__": main()
