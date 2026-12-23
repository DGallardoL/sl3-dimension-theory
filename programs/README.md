# Programs

`python3 run_all.py 4` runs everything with 4 processes in less than 5 minutes and writes what the programs print to the two
`output/` folders. The files that are there now come from such a run. The first line of each file is the command.

Needed: Python 3 with numpy, sympy and mpmath; and gcc. The programs were written with Claude, like the papers.

"Exact" means rational, integer or algebraic arithmetic. "Bounds" means interval arithmetic, or 30 to 40 digits with margins
far above the rounding errors. "Numerical" means floating point or Monte Carlo, which proves nothing.

## Paper 1, `non-tempered-subgroups/`

| Where in the paper | What | Program | Type |
|---|---|---|---|
| Table 1, rows 1 and 2; groups (5,5,5) and (9,9,9) | Lyapunov gap `β(τ)` | `lyapunov_gap.c` | numerical |
| Table 1, row 3 | `δ_ρ` from a count of 109 880 381 group elements | `count.c`, `count_analysis.py` | numerical |
| Section 7 | critical parameters of (5,5,5) and (9,9,9) | `critical_parameters.py` | numerical |
| Section 7 | the constant `0.24837…` in closed form | `second_variation_exact.py` | exact |
| Section 7 | the same constant with 40 digits | `second_variation.py` | numerical |

The first row of Table 1 was computed with a slower program. `lyapunov_gap.c` was written independently of it, and the two
agree to within 0.0003.

## Paper 2, `second-layer/`

| Where in the paper | What | Program | Type |
|---|---|---|---|
| Theorem 28.8, and the second example in Appendix B.6 | the certificate | `asymmetric_examples.py` | exact, bounds |
| Theorem 28.8 | box counting | `box_entropy_check.py` | numerical |
| Section 22, Example (1) | the three pieces are disjoint | `separation_exact.py` | exact |
| Section 22, Example (2) | two pieces intersect; the argument is in [`intersection_certificate.md`](second-layer/intersection_certificate.md) | `intersect_cert.py`, `verify_intersect.py` | exact |
| Section 22, Examples (1) to (3), and Corollary 23.7 | `h`, `K`, `χ₁`, `KY(h)` | `rigorous_numbers.py` | bounds |
| Section 22, Example (2) | box counting and ambiguity rate | `numerical_numbers.py` | numerical |
| Proposition 23.2, Remark 23.3 | Zariski density from the span of the adjoint representation, modulo a prime | `adjoint_span.py` | exact |
| Proposition 23.11, Table 1, Corollary 23.7, Theorems 28.8 and 29.4 | steps that the paper proves by hand | `exact_checks.py` | exact |
| Table 1, last column | `χ₁` and `KY(h)` | `table1_lyapunov.py` | numerical |
| Sections 22, 23.5 and 28 | two-sided bounds for `h` by enumeration of words | `entropy_enclosures.py` | double precision |
| Section 23.5 | entropy of the last observation given a cell of the belief | `two_state_histogram.py` | numerical |
| Theorem 29.4 | steps that the paper proves by hand | `interior_example_exact.py` | exact, bounds |
| Remark A.35 | models with `N` states | `n_state_lyapunov.py` | numerical |
| Remark C.23 | measure of small balls | `small_balls.py`, `models.py` | numerical |

The numbers in Remark C.23 come from larger samples than the ones saved in `output/`. In the commands of
`small_balls.py`, the number after the model is the number of points.
