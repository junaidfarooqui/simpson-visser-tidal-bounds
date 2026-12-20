# Code for "Tidal survivability bounds and exterior degeneracy of Simpson–Visser black bounces"

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25461110.svg)](https://doi.org/10.5281/zenodo.25461110)

Author: Junaid Farooqui (ORCID 0009-0006-4990-255X). Reproduces every number and the figure in the paper.

## Run
```
pip install -r requirements.txt
python -m pytest -q tests          # about 15 s; runs every script and its internal asserts
python generate_figures.py         # writes fig1_survival.pdf
```

## Files
| File | Paper | What it checks |
|---|---|---|
| `simpson_visser_tides.py` | Sec. II, Eq. (3) | Riemann tensor of SV from the metric; radial/angular tidal eigenvalues for general E; radial is E-independent; whole-path numerical a_s(E) for Sgr A* |
| `general_energy_bounds.py` | Sec. II, Prop. 1 | Dimensionless profiles h(y), g(y; β); bounds used in the proof; brute-force sup over the accessible path equals max(1, \|2−β\|); a_s(E, M), M_c(E) |
| `nec_integrals.py` | Sec. II | Volume integral quantifier over one exterior, coordinate (a²/4m) and proper (a²/3m) measures |
| `exterior_observables.py` | Sec. III | Areal form; weak deflection, periapsis advance, photon-orbit Lyapunov exponent by direct numerical integration vs. analytic formulas |
| `aos_convergence.py` | Sec. IV, App. A | AOS metric (2.8), lapse (2.17), solutions (2.21)–(2.25); exact area-gap roots and large-m δ's (4.6); Hamilton-equation residuals; Schwarzschild limit; curvature at the transition surface for m = 10³–10⁴⁰; analytic isolation; frozen-p_b variant reproducing the originally published 16/256/1024⁄3/768. The limits 18/258/300/708 agree with the corrected coefficients in the Note Added to arXiv:1806.02406v4 (Dec 2026) |
| `aos_log_convergence.py` | App. A | Asymptotic fits: exact roots 8 − K_Tθ ≈ 5.750 m^(−2/3) (pure power); (4.6) δ's 708 − K ≈ m^(−4/3)(4.88 ln²m + 20.6 ln m + 6.3) |
| `aos_curvature_symbolic.py` | App. A | Independent check: Riemann from a generic Kantowski–Sachs metric by symbolic differentiation, then the AOS solutions substituted |
| `generate_figures.py` | Fig. 1 | Parameter space with general-E curves; Lyapunov shift band |
| `tests/test_identities.py` | — | Schwarzschild limits, invariant identity K = Weyl² + 2Ric² − R²/3, Proposition 1, all scripts' asserts |

## Conventions
G = c = 1 (SV); G = ħ = 1 with fiducial L_o = 1 (AOS; only L_oδ_c and p_b/L_o are invariant). γ = 0.2375, Δ = 4√3πγ ℓ_P².
Tidal eigenvalue sign: K = −R_{ê0ê0} (positive = stretching). Tidal bound K_s = g_lim/(c²L), g_lim = 10 g, L = 2 m.
AOS: derivatives in T are analytic from Hamilton's equations (checked against numerical differentiation to 1e−30); 80–120-digit mpmath arithmetic; tolerances are in the asserts.

## Paper
`paper/main.tex` (REVTeX 4.2) and the compiled draft `paper/farooqui-sv-tidal-bounds-v0.4.pdf`.

## Citation
See `CITATION.cff`. AOS reference values: the limits 18/258/300/708 agree with the Note Added to arXiv:1806.02406v4.
