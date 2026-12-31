# Release verification — 2.1.0

Verification performed in a newly created CPython 3.12.16 virtual environment on 31 December 2026, using the pinned requirements (NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8, pytest 9.0.2).

| Check | Result |
| --- | --- |
| `make all` | Passed: original physical and six-channel decision analyses plus the matched quantisation study, all figures and tables, test suite, all three independent verifiers and LaTeX report |
| Automated test suite | 77 passed (74 existing + 3 targeted new tests) |
| `scripts/verify_results.py` | Passed independent physical calculations, fitted profiles, geometry, SVD, prediction, perturbation, power, loss recovery and experimental design |
| `scripts/verify_decisions.py` | Passed independent likelihood reconstruction, normalised Bellman recursion, fixed values, minimax dual, paired Monte Carlo and Gaussian quadrature |
| `scripts/verify_quantisation.py` | Passed direct adaptive quadrature against the full Gaussian spatial model, four pair outcomes and five independent sweep points |
| Source transcription | All 27 temperatures and nine coordinates match workbook cells; baseline electrical powers match; notebook and handout provenance retained. Overwritten start entry and power alternatives remain documented |
| Report | Successfully compiled with Tectonic; all 20 pages rendered and inspected. No overfull boxes or unresolved references reported by the final compiler |
| Markdown | README rendered to HTML; local links and images checked; no private application links |
| PDF | Internal destinations and external URL syntax checked. Availability of external bibliographic websites was not tested |

The later pagination-only report revisions were recompiled after the successful `make all` run. Exact finite-state values, CDF-based continuous integration, independent scalar quadrature, and Monte Carlo estimates are distinct. All comparisons retain the stated synthetic loss units and do not estimate market returns.

## Key cross-checks

- Six-channel reference: best fixed total 0.3581291654, nominal adaptive total 0.2745036081, relative reduction 23.350669%.
- All four pair outcomes agree with buying both spatial and precise bits; skip probability 0.4464752006, expenditure saving 0.1004569201.
- Combined stress: frozen nominal adaptive total 0.3505823558 versus stopping at 0.2800.
- Continuous standalone gross EVSI 0.0301817116 and net EVSI -0.0148182884.
- Matched two-channel fixed/adaptive: bit 0.3749605282 / 0.2745036081; continuous 0.3582355912 / 0.2739574609. Continuation survives, but the improvement narrows.


## Additional Windows verification - 31 December 2026

- Environment: Windows, CPython 3.12.10.
- All three numerical research pipelines reproduced successfully.
- Automated test suite: 77 passed.
- All three independent numerical verification scripts passed.
- Explicit UTF-8 decoding was added in the provenance test and physical verification script for cross-platform compatibility.
- No mathematical calculations, experimental observations, or test assertions were modified by these compatibility corrections.
