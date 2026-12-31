"""Matched two-channel benchmark: spatial bit versus full Gaussian reading.

The two spatial shape densities have equal variance. Integrate the lower
envelope of all feasible terminal/continuation rules by partitioning their
likelihood ratio at pairwise intersections and evaluating Gaussian CDFs.
No discretisation of the continuous observation or simulation is required.
"""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import json
import csv

import numpy as np
from scipy.special import ndtr

from .acquisition_policies import PASS, FLAG, fixed_optimum, fixed_policy, sequential
from .decision_theory import Experiment
from .experimental_design import load_study
from .models import path_basis
from .simulation import exact_metrics
from .decision_pipeline import write_csv


@dataclass(frozen=True)
class Result:
    terminal: float
    cost: float
    first: str
    continuation: float = 0.0

    @property
    def total(self):
        return self.terminal + self.cost

    def record(self):
        return dict(terminal=self.terminal, cost=self.cost, total=self.total,
                    first=self.first, continuation=self.continuation)


def spatial_parameters(study):
    """Derive means of -temperature directly from the nominal forward model."""
    p = study.config["physical"]
    m = study.config["measurement"][study.names.index("spatial")]
    fractions, steps, _ = path_basis(np.array(m["positions_mm"]),
                                     p["length_mm"], np.array(p["interfaces_mm"]))
    drops = np.array(p["reference_drop_K"]) + np.arange(2)[:, None] * np.array(p["drop_increment_K"])
    means = -p["reference_hot_degC"] + m["multiplier"] * (drops @ np.column_stack((fractions, steps)).T)[:, 0]
    sd = m["noise_sd"]
    return means, sd


def _shape_coefficients(weights):
    return np.asarray(weights).reshape(2, 2).sum(axis=1)


def _risks(w, event, loss):
    return np.array([_shape_coefficients(w * event * loss.fn),
                     _shape_coefficients(w * ~event * loss.fp)])


def envelope(terminal, expense, d, continued=None):
    """Integrate minimised cost+terminal loss over z, means (-d,+d), SD 1.

    Each row is a two-component coefficient vector multiplying the two
    normal densities. Their ratio f1/f0=exp(2*d*z). Enumerate intersections,
    choose the lower line on each open interval, and integrate its components
    by normal CDF differences. Stop rules precede buy rules for ties.
    """
    t, c = np.asarray(terminal), np.asarray(expense)
    a = t + c
    if d <= 0:
        raise ValueError("Spatial means must be strictly ordered")
    breaks = [-np.inf, np.inf]
    for i in range(len(a)):
        for j in range(i):
            delta = a[i] - a[j]
            if delta[0] * delta[1] < 0:
                breaks.append(np.log(-delta[0] / delta[1]) / (2*d))
    breaks = sorted(set(breaks))
    out = np.zeros(3)
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        if np.isneginf(lo) and np.isposinf(hi):
            z = 0.
        else:
            z = hi - 1 if np.isneginf(lo) else lo + 1 if np.isposinf(hi) else (lo+hi)/2
        # Stable selection in likelihood-ratio coordinates.
        ratio = np.exp(-abs(2*d*z))
        density = np.array([1., ratio] if z < 0 else [ratio, 1.])
        ix = int(np.argmin(a @ density))
        mass = ndtr(hi - np.array([-d,d])) - ndtr(lo - np.array([-d,d]))
        out[0] += t[ix] @ mass
        out[1] += c[ix] @ mass
        if continued is not None:
            out[2] += continued[ix] @ mass
    return out


def continuous_benchmark(exp, d):
    """All four fixed designs and both adaptive roots; budget exactly 6."""
    w, event, loss = exp.prior, exp.positive, exp.loss
    price, flow_price = exp.rate, 5*exp.rate
    l = exp.likelihood[1]
    bit_weights = [w * (1-l), w*l]
    sr = _risks(w, event, loss)
    sc = _shape_coefficients(w)
    zero = np.zeros_like(sr)
    stop = Result(float(sr.sum(axis=1).min()), 0., "stop")
    spatial = Result(float(envelope(sr, zero, d)[0]), price, "spatial")
    flow = Result(sum(float(_risks(v,event,loss).sum(axis=1).min()) for v in bit_weights),
                  flow_price, "precise_flow")
    both_risks = [_risks(v,event,loss) for v in bit_weights]
    both = Result(sum(float(envelope(r, zero,d)[0]) for r in both_risks),
                  price+flow_price, "both")
    fixed = min((stop,spatial,flow,both), key=lambda x:x.total)
    # After x, either stop, or buy the bit and choose pass/flag for each outcome.
    continuation_t = np.array([both_risks[0][i]+both_risks[1][j]
                               for i,j in product(range(2),repeat=2)])
    t = np.vstack([sr,continuation_t])
    c = np.vstack([zero,np.tile(flow_price*sc,(4,1))])
    con = np.vstack([zero,np.tile(sc,(4,1))])
    st, extra, probability = envelope(t,c,d,con)
    buy_s = Result(float(st),float(price+extra),"spatial",float(probability))
    # After the flow bit, either stop or buy x; each branch is unconditional mass.
    terminal, cost, probability = 0.,flow_price,0.
    for v,r in zip(bit_weights,both_risks,strict=True):
        immediate = float(r.sum(axis=1).min())
        updated = float(envelope(r,zero,d)[0])
        mass = float(v.sum())
        if updated+price*mass < immediate:
            terminal += updated
            cost += price*mass
            probability += mass
        else:
            terminal += immediate
    buy_f = Result(terminal,cost,"precise_flow",probability)
    adaptive = min((stop,buy_s,buy_f),key=lambda x:round(x.total,13))
    return dict(stop=stop,spatial_only=spatial,precise_only=flow,both=both,
                fixed=fixed,adaptive=adaptive,spatial_first=buy_s,precise_first=buy_f)


def binary_benchmark(exp):
    """Original finite-state solver restricted to the same two channels."""
    names = ("spatial","precise_flow")
    out = {}
    for key,subset in (("stop",()),("spatial_only",(0,)),("precise_only",(1,)),
                       ("both",(0,1)),("fixed",fixed_optimum(exp,6)[0])):
        t,c,_,_ = exact_metrics(fixed_policy(exp,subset),exp,6)
        name = "both" if len(subset)==2 else names[subset[0]] if subset else "stop"
        out[key] = Result(float(t),float(c),name)
    policy,_,_ = sequential(exp,6)
    choice = policy((-1,-1))[0][0]
    t,c,_,n = exact_metrics(policy,exp,6)
    first = names[choice] if choice>=0 else "stop"
    out["adaptive"] = Result(float(t),float(c),first,float(n-1) if choice>=0 else 0.)
    return out


def matched_experiment(study,p_high=None,rate=None):
    base = study.nominal
    idx = [study.names.index(n) for n in ("spatial","precise_flow")]
    low_drop = float(base.prior[:2].sum())
    w = base.prior if p_high is None else np.array([low_drop*(1-p_high),low_drop*p_high,(1-low_drop)*(1-p_high),(1-low_drop)*p_high])
    return Experiment(w,base.positive,base.likelihood[idx],(1,5),base.rate if rate is None else rate,base.loss)


def equivalence(study):
    """Exhaustively compare terminal decisions on every potential pair."""
    base = study.nominal
    a,b = [study.names.index(n) for n in ("spatial","precise_flow")]
    policy,_,_ = sequential(base,6)
    full = fixed_policy(base,(a,b))
    rows=[]
    for bits in product((0,1),repeat=2):
        history = [-1]*len(base.costs)
        while True:
            choice=policy(tuple(history))[0][0]
            if choice in (PASS,FLAG): break
            history[choice]=bits[(a,b).index(choice)]
        both_history = [-1]*len(base.costs)
        both_history[a],both_history[b] = bits
        comparator = full(tuple(both_history))[0][0]
        rows.append(dict(spatial=bits[0],precise_flow=bits[1],
                         probability=float(base.joint((a,b),bits).sum()),
                         adaptive="flag" if choice==FLAG else "pass",
                         always_both="flag" if comparator==FLAG else "pass",
                         precise_bought=history[b]!=-1))
    assert all(r["adaptive"]==r["always_both"] for r in rows)
    return rows


def generate(root):
    study=load_study(root)
    means,sd=spatial_parameters(study)
    d=float((means[1]-means[0])/(2*sd))
    exp=matched_experiment(study)
    np.testing.assert_allclose(ndtr(np.array([-d,-d,d,d])),exp.likelihood[0])
    bit=binary_benchmark(exp)
    continuous=continuous_benchmark(exp,d)
    eq=equivalence(study)
    skipped=sum(r["probability"] for r in eq if not r["precise_bought"])
    gross=continuous["stop"].terminal-continuous["spatial_only"].terminal
    summary=dict(spatial_means=means.tolist(),spatial_sd=sd,standardised_half_gap=d,
                 spatial_gross_evsi=gross,spatial_net_evsi=gross-exp.rate,
                 skipped_precise=skipped,expected_cost_saved=5*exp.rate*skipped,
                 bit={k:v.record() for k,v in bit.items()},
                 continuous={k:v.record() for k,v in continuous.items()})
    dest=root/"results/decision"
    (dest/"quantisation.json").write_text(json.dumps(summary,indent=2)+"\n")
    write_csv(dest/"pair_equivalence.csv",eq)
    rows=[]
    for p in np.linspace(.10,.85,76):
        for price in np.linspace(.0,.12,81):
            model=matched_experiment(study,p,price)
            for label,results in (("bit",binary_benchmark(model)),("continuous",continuous_benchmark(model,d))):
                a,f=results["adaptive"],results["fixed"]
                rows.append(dict(spatial_type=label,prior_high_flow=float(p),price=float(price),
                                 first=a.first,fixed=f.first,adaptive_total=a.total,fixed_total=f.total,
                                 gain=max(0.,f.total-a.total),continuation=a.continuation))
    write_csv(dest/"quantisation_sweep.csv",rows)
    plot(root,rows)
    render_tree(root)
    report_values(root,summary)
    print(json.dumps(summary,indent=2))


def plot(root,rows):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.lines import Line2D
    fig,ax=plt.subplots(2,2,figsize=(10,6.6),layout="constrained",sharex=True,sharey=True)
    colors=["#e8e8e8","#007d78","#bf7134"]
    cmap=ListedColormap(colors)
    norm=BoundaryNorm([-.5,.5,1.5,2.5],3)
    for col,name in enumerate(("bit","continuous")):
        subset=[r for r in rows if r["spatial_type"]==name]
        p=np.unique([r["prior_high_flow"] for r in subset])
        price=np.unique([r["price"] for r in subset])
        first=np.array([["stop","spatial","precise_flow"].index(r["first"]) for r in subset]).reshape(len(p),len(price)).T
        gain=np.array([r["gain"] for r in subset]).reshape(len(p),len(price)).T
        ax[0,col].pcolormesh(p,price,first,cmap=cmap,norm=norm,shading="nearest")
        ax[0,col].set_title("One-bit spatial" if col==0 else "Full Gaussian spatial",fontweight="bold")
        im=ax[1,col].pcolormesh(p,price,gain,cmap="viridis",vmin=0,vmax=max(r["gain"] for r in rows),shading="nearest")
        if gain.max()>1e-6:
            ax[1,col].contour(p,price,gain,levels=[.00001],colors="white",linewidths=.8)
        for a in ax[:,col]:
            a.plot(.38,.045,marker="*",markersize=13,markerfacecolor="white",markeredgecolor="black")
        ax[1,col].set_xlabel("Prior probability of high heat rate")
    ax[0,0].set_ylabel("Price per token")
    ax[1,0].set_ylabel("Price per token")
    ax[0,1].legend(handles=[Line2D([0],[0],marker="s",linestyle="",color=c,label=l)
                              for c,l in zip(colors,["Stop","Spatial first","Precise first"])],
                   loc="upper right",fontsize=8,framealpha=.95)
    fig.colorbar(im,ax=ax[1,:],label="Best fixed minus adaptive (loss units)",shrink=.9)
    fig.suptitle("Two-channel decision boundaries and adaptation value",fontsize=15,fontweight="bold")
    for ext in ("pdf","png"):
        fig.savefig(root/"figures"/f"11_quantisation_sensitivity.{ext}",dpi=200)
    plt.close(fig)



def report_values(root,summary):
    """Emit the numerical tables consumed by the manuscript."""
    rows=list(csv.DictReader((root/"results/decision/policy_evaluation.csv").open()))
    by={(r["scenario"],r["policy"]):r for r in rows}
    keys=[("Stop","stop"),("Best fixed (six-channel menu)","fixed"),
          ("Always spatial + precise","d_opt"),("Adaptive (six-channel menu)","exact")]
    lines=[r"% Generated by inverse_heat_transfer.quantisation."]
    for name,key in keys:
        r=by["nominal",key]
        fields=[float(r[k]) for k in ("exact_terminal_loss","exact_expenditure","exact_total")]
        macro={"stop":"Stop","fixed":"Fixed","d_opt":"Both","exact":"Adaptive"}[key]
        line=" & ".join([name]+[f"{v:.4f}" for v in fields])
        lines.append(r"\newcommand{\Executive"+macro+"}{"+line+r" \\}")
    for kind in ("bit","continuous"):
        for key in ("stop","fixed","adaptive"):
            r=summary[kind][key]
            name=("One bit" if kind=="bit" else "Continuous")+" / "+key
            line=" & ".join([name]+[f"{r[k]:.4f}" for k in ("terminal","cost","total")])
            lines.append(r"\newcommand{\Matched"+kind.title()+key.title()+"}{"+line+r" \\}")
    (root/"report/quantisation_computed.tex").write_text("\n".join(lines)+"\n")


def render_tree(root):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    data=json.loads((root/"results/decision/quantisation.json").read_text())
    skip=data["skipped_precise"]
    fig,ax=plt.subplots(figsize=(10.5,2.7),layout="constrained")
    ax.set_xlim(0,10.5); ax.set_ylim(0,3.0); ax.axis("off")
    def box(x,y,w,h,title,sub,fill):
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=0.075,rounding_size=0.09",
                                    linewidth=1.1,edgecolor="#28565a",facecolor=fill))
        ax.text(x,y+.13,title,ha="center",va="center",fontsize=11,fontweight="bold",color="#153b40")
        ax.text(x,y-.15,sub,ha="center",va="center",fontsize=9,color="#283b49")
    def arrow(x1,y1,x2,y2,lab,tx,ty):
        ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="->",color="#496b6e",lw=1.25))
        ax.text(tx,ty,lab,ha="center",va="center",fontsize=9,color="#283b49",
                bbox=dict(fc="white",ec="none",pad=1.0))
    box(1.25,1.5,2.15,.85,"Buy spatial","1 token","#dcefed")
    box(5.1,2.28,2.4,.85,"Buy precise heat rate","5 more tokens","#dcefed")
    box(5.1,.65,2.4,.85,"Pass and stop","1 token total","#f3f5f4")
    box(9.25,2.28,2.1,.72,"Flag","6 tokens total","#f5e8d9")
    box(9.25,1.02,2.1,.72,"Pass","6 tokens total","#f3f5f4")
    arrow(2.4,1.7,3.85,2.16,f"bit 0 · {100*(1-skip):.1f}%",3.02,2.12)
    arrow(2.4,1.3,3.85,.78,f"bit 1 · {100*skip:.1f}%",3.02,.92)
    arrow(6.38,2.28,8.12,2.28,"bit 1",7.25,2.47)
    arrow(6.38,2.05,8.12,1.1,"bit 0",7.35,1.78)
    for ext in ("pdf","png"):
        fig.savefig(root/"figures"/f"00_policy_tree.{ext}",dpi=200)
    plt.close(fig)

if __name__=="__main__":
    generate(Path.cwd())
