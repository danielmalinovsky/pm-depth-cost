# Order-Book Depth and the Cost of Probability Movements on Polymarket

Replication package for *Order-Book Depth and the Cost of Probability Movements on Polymarket* by Daniel Malinovsky.

## Contents

- `manuscript/Manuscript.pdf` — Compiled manuscript (including Specification & Reproducibility Appendix).
- `run_experiments.py` — Single-command deterministic experiment runner (`SEED = 42`, `numpy.random.default_rng(42)`).
- `src/` — Modular Python implementation:
  - `clob_math.py` — Exact integer micro-dollar discrete CLOB walkers (scalar reference loops and vectorized NumPy engine), conservative order-statistic quantile `Q+`, Uniform-CLOB and equal-depth LMSR analytical foils, displayed-price regime helpers ($s_0 > 10\text{¢}$; $3\text{¢} \le s_0 \le 10\text{¢}$), and 12 SymPy symbolic verification gates.
  - `empirical_analysis.py` — Empirical analysis of Dubach (2026a,b) and Kurg (2026), event/series-template clustered inference ($G = 205$, $t(G-1)$), cluster-heterogeneity diagnostics (Carter–Schnepel–Steigerwald $G^*$, CV3 jackknife, 9,999-draw WCR bootstrap $p$-values and 95% CIs, cadence-only $G = 187$ clustering, exact $6^G$ category Webb check), zero-safe PPML and extensive-margin hurdle slippage models, full-sample Kyle-$\lambda$ audit and negative-$\lambda$ sign placebo, 5-fold out-of-sample CV on-chain diagnostic horse race ($D_5$ vs. $V_{28\mathrm{d}}$ vs. percent quoted spread, with template-clustered Clark–West nested tests), and finite quantiles (median, IQR, p90) of 50-tick Bernoulli tick-gap bias.
  - `clob_simulation.py` — Exact conservative order-statistic protective thresholds $L^*_q(\Delta p, B)$ ($q \in \{50\%, 90\%, 95\%\}$, integer-ceiling screen values) with $R_{\mathrm{boot}} = 5{,}000$ common-index template-cluster bootstrap 95% CIs across subpopulations, depth-matched pools, and price buckets for both gross outlay and expected holding loss, plus the $N = 10{,}000$ CRN curve grid for Figures 1–2.
  - `figures.py` — Publication-grade 2D figure generator (Type-42 TrueType fonts, deterministic `CreationDate=None` PDF metadata).
  - `fetch_empirical_data.py` — Strict SHA-256-verified downloader (`EXPECTED_SHA256` + `data_manifest.json`; atomic download verification before replacing files) for open-licensed empirical archives.
  - `collect_polymarket.py` — Optional live Polymarket Gamma + CLOB API snapshot collector.
- `data/` — SHA-256-verified open-licensed 2026 Polymarket archives (`data_manifest.json`):
  - Dubach (2026), MIT license (pinned commit `c20b9037bc67f3602ec1971b3b6e7283ae2eee7f`; Zenodo v1.0 software DOI `10.5281/zenodo.19811426`; SSRN paper DOI `10.2139/ssrn.6658364`).
  - Kurg (2026), CC BY 4.0 (Zenodo DOI `10.5281/zenodo.24292871`).
- `results/` — All verified CSV and JSON tables referenced in the manuscript, plus `verification_checks.json`.
- `figures/` — Generated PDF figures (`fig1_dual_scaling_thresholds.pdf`, `fig2_cumulative_move_cost.pdf`).

## Reproduction

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_experiments.py
```

Running `run_experiments.py` executes:
1. Reference-vs.-vectorized CLOB equivalence checks (`max_unit_abs_diff < 1e-12`, zero cent-grid boundary errors) and 12/12 SymPy symbolic identity proofs.
2. SHA-256 verification of all empirical input files in `data/`.
3. Full empirical estimation, inference, out-of-sample CV horse race, and nonparametric book-shape resampling (`SEED = 42`).
4. Regeneration of all tables in `results/` and figures in `figures/`.

## License

Code is released under the MIT License (`LICENSE`). Third-party datasets retain their original open licenses (Dubach 2026: MIT; Kurg 2026: CC BY 4.0).
