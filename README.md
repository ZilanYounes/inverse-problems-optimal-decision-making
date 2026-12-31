# Inverse Problems and Optimal Decision-Making under Partial Information

**Zilan Younes · Mechanical Engineering and Materials Science, Cyprus University of Technology**

**When is it worth buying a cheap signal so you can decide whether to pay for a better one?**

A decision-maker must pass or flag an uncertain state, with a six-token cap and a higher penalty for missing a positive event. In the nominal synthetic experiment, Bayesian dynamic programming buys a one-token spatial reading first. Only one of its two outcomes justifies the five-token precise heat-rate reading.

![Nominal adaptive policy: buy the spatial bit; buy precise heat rate only on bit zero; otherwise pass and stop.](figures/00_policy_tree.png)

## Results in one minute

**23.4% lower nominal expected total loss** than the best fixed design from the same six-channel menu, with no change to the loss function or budget.

| Nominal policy (six-channel reference) | Terminal loss | Measurement cost | Total |
| --- | ---: | ---: | ---: |
| Stop without reading | 0.4408 | 0.0000 | 0.4408 |
| Best fixed: spatial + ordinary heat rate | 0.1781 | 0.1800 | 0.3581 |
| Always buy spatial + precise heat rate | 0.1050 | 0.2700 | 0.3750 |
| **Adaptive: spatial, then selectively precise** | **0.1050** | **0.1695** | **0.2745** |

All entries are exact finite-state expected losses in hypothetical loss units; displayed values are independently rounded. Against the best fixed design, the improvement of 0.0836 combines a 0.0732 reduction in terminal loss and 0.0105 in expected expenditure (unrounded calculations). Against always buying both of the same channels, the adaptive policy makes **identical terminal decisions for all four potential pairs of bits**, skips the precise reading on 44.6% of worlds, and saves 0.1005 expected loss units (2.2324 tokens).

**Where it fails.** Under a combined model shift, the frozen nominal policy costs 0.3506 versus 0.2800 for stopping. A lower event prior (0.14 instead of 0.2204), shifted means, 25% larger observation SDs, changed geometry and a 25% higher price make information less profitable. This is a deliberately constructed stress case, not an observed market or laboratory outcome.

## Does the result survive without spatial quantisation?

The one-bit spatial reading has zero standalone gross decision value: its most informative outcome raises the event probability to 0.3323, just below the 1/3 flag threshold. Retaining the full Gaussian temperature statistic makes the standalone gross value **0.0302**, but its net value is **−0.0148** after the 0.045 cost.

In a **matched two-channel** experiment (spatial and precise heat-rate bit only), the same prior, six-token cap, prices and loss apply; only spatial quantisation changes.

| Spatial observation | Stop | Best fixed (both channels) | Adaptive | Fixed minus adaptive |
| --- | ---: | ---: | ---: | ---: |
| One bit (exact enumeration) | 0.4408 | 0.3750 | 0.2745 | 0.1005 (26.8%) |
| Full Gaussian (CDF integration) | 0.4408 | 0.3582 | 0.2740 | 0.0843 (23.5%) |

The full reading still leads the optimal policy, which buys the precise bit about 57.6% of the time. The adaptation advantage narrows, and the zero-gross-value claim no longer applies. Unlike the bit case, continuous adaptive terminal decisions need not coincide with buying both: they incur 0.0994 terminal loss versus 0.0882 for always buying both, more than offset by lower expected expenditure.

![Matched two-channel sweep: first acquisition and expected loss improvement over best fixed, by high-flow prior and price; star marks nominal.](figures/11_quantisation_sensitivity.png)

The plotted price/prior sweep shows regions in which stopping is optimal and regions where spatial-first acquisition outperforms fixed acquisition. At the nominal prior, the grid switches to stopping at price 0.0900 for the bit and 0.0915 for the continuous case (grid step 0.0015). At zero price there is no adaptation advantage because both readings can be acquired for free. Precise-first was considered but is not optimal anywhere on this grid (ties resolved toward spatial first).

## Why heat transfer motivates this decision

Three axial heat-transfer profiles provide an example of partial identifiability. At fixed geometry, temperature observations identify bulk ratios of heat rate to conductivity and contact products of heat rate and resistance, not their absolute scale. Even more temperature measurements cannot break that symmetry. An independent absolute heat-rate reading can, under the lossless model.

The 27 measured temperatures motivate the physical problem; **the classification state grid, priors, noise, threshold, acquisition costs and conditional-independence assumptions are synthetic**, not fitted from these three runs. The report retains the physical derivations, data provenance, conditional models and all original six-channel benchmarks. Neither the decision result nor the 50,000 paired simulated worlds per scenario demonstrate trading profitability. The Monte Carlo interval [0.0806, 0.0869] concerns the improvement in the reference six-channel model only.

## Reproduce

Use Python 3.12, GNU Make and [Tectonic](https://tectonic-typesetting.github.io/) (the first build may need its bundle).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e '.[test]'
make all
```

| Command | Output |
| --- | --- |
| `make reproduce` | Experimental and synthetic analyses, figure files, CSVs and LaTeX inputs |
| `make test` | Automated tests including matched quantisation and decision equivalence |
| `make verify` | Independent physical and decision verifiers, plus scalar numerical quadrature for the continuous benchmark |
| `make report` | Compiled research paper |

## Research materials

| Material | Location |
| --- | --- |
| Research paper and source | [PDF](report/research_report.pdf), [LaTeX](report/research_report.tex), [decision sections](report/decision_study.tex), [matched benchmark](report/quantisation_study.tex) |
| Provenance and inputs | [Laboratory provenance](data/provenance.md), [transcribed measurements](data/experimental/), [synthetic records](data/synthetic/README.md) |
| Results and configuration | [Decision catalogue](decision-study.toml), [output definitions](results/README.md), [reference summary](results/decision/summary.json), [matched results](results/decision/quantisation.json), [pair equivalence](results/decision/pair_equivalence.csv), [sweep](results/decision/quantisation_sweep.csv) |
| Code and verification | [Source](src/inverse_heat_transfer/), [tests](tests/), [physical verifier](scripts/verify_results.py), [decision verifier](scripts/verify_decisions.py), [continuous verifier](scripts/verify_quantisation.py) |
| Release verification | [Verification record](VERIFICATION.md) |
| Release instructions | [Publishing](PUBLISHING.md) |
