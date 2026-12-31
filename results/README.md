# Generated numerical results

| Output | Contents |
| --- | --- |
| [summary.json](summary.json) | Headline fit, singular spectrum, design and loss statistics |
| [laboratory_methods.csv](laboratory_methods.csv), [fourier_components.csv](fourier_components.csv) | Legacy apparent conductivities in W/(m K), conditional on electrical power equalling axial heat rate |
| [fits.csv](fits.csv), [residuals.csv](residuals.csv) | Per-run coefficients, observed and fitted temperatures, K residuals and squared-error objectives |
| [power_scenarios.csv](power_scenarios.csv), [geometry_scenarios.csv](geometry_scenarios.csv) | Full power and geometry sensitivity scenarios |
| [holdout.csv](holdout.csv) | Interior predictions conditioned on held-out endpoints |
| [experimental_perturbations.csv](experimental_perturbations.csv) | Hypothetical temperature perturbation summaries for the original profiles |
| [ridge_profile.csv](ridge_profile.csv) | Equivalent parameter profiles with fixed axial heat rate |
| [synthetic_recovery.csv](synthetic_recovery.csv) | Recovery errors, admissible draw counts and conditional quantiles |
| [loss_solver.csv](loss_solver.csv), [loss_convergence.csv](loss_convergence.csv) | Multi-start optimisation and grid convergence for the synthetic loss model |
| [design.csv](design.csv), [design_candidates.csv](design_candidates.csv) | Local information comparisons and ranked probe-placement candidates |

Blank cells represent inapplicable quantities, e.g. a jump in M0 or the full physical log-conductivity uncertainty for a rank-deficient design. The three-digit and higher precision in CSV values supports reproducibility and numerical comparison. Interpret accuracy using the scenario assumptions and experimental limitations in the report.

## Synthetic decision study

| Output | Contents |
| --- | --- |
| [summary.json](decision/summary.json) | Headline policy comparisons, confidence interval, exact design choices and minimax primal–dual results |
| [states.csv](decision/states.csv), [likelihoods.csv](decision/likelihoods.csv) | Physical state definitions, prior masses, scenario prices, event indicators, robust-set membership and Bernoulli channel probabilities |
| [gaussian.csv](decision/gaussian.csv), [prior_sensitivity.csv](decision/prior_sensitivity.csv), [risk_sensitivity.csv](decision/risk_sensitivity.csv) | Gaussian estimates and risk/EVSI, single-factor changes in the finite prior, expected-loss and entropic terminal criteria |
| [catalogue.csv](decision/catalogue.csv), [frontiers.csv](decision/frontiers.csv) | Exact risk, EVSI and mutual information for every subset, and the budget and price sweeps |
| [policy_evaluation.csv](decision/policy_evaluation.csv) | Exact risk and scenario-oracle benchmarks alongside paired Monte Carlo estimates, expenditure, error frequency and tail risk |
| [decision_paths.csv](decision/decision_paths.csv) | Purchased history, unconditional path probability, posterior event probability and next action |
| [regret_distribution.csv](decision/regret_distribution.csv), [monte_carlo_convergence.csv](decision/monte_carlo_convergence.csv) | Paired distributions and convergence towards exact differences |

A token is a budget unit. Expenditure converts tokens to hypothetical decision-loss units at the scenario price. Regret is the excess total loss over a scenario-aware policy with the same observation rights. Its exact expectation is non-negative. Individual paired losses can favour either policy. Standard errors measure Monte Carlo uncertainty from finite simulation samples. Reported worst-case values are maxima over the declared scenarios.

## Matched spatial quantisation benchmark (two channels only)

- `decision/quantisation.json`: standalone continuous gross/net EVSI, matched fixed and adaptive totals and components, continuation probability, both root alternatives, and exact skip/cost-saving metrics.
- `decision/pair_equivalence.csv`: exhaustive four potential binary pairs, their joint probabilities and terminal actions under the nominal reference policy and always-both comparator.
- `decision/quantisation_sweep.csv`: 76 prior values × 81 prices × two spatial representations; exact finite-state one-bit results and Gaussian CDF-integrated continuous results. A positive gain is best fixed minus adaptive. No Monte Carlo estimation.
- Figure 11 plots both first actions and gains on common scales. Figure 00 summarises the nominal reference tree.

Run `python -m inverse_heat_transfer.quantisation` after the original pipelines. Run `python scripts/verify_quantisation.py` for direct Gaussian-density quadrature and independent pair checks.
