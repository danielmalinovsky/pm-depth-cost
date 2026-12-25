# Order-Book Depth and the Cost of Probability Movements on Polymarket

Replication package for *Order-Book Depth and the Cost of Probability Movements on Polymarket* by Daniel Malinovsky.

## Contents

- `manuscript/Manuscript.pdf` — Compiled manuscript (including Specification & Reproducibility Appendix).
- `run_experiments.py` — Single-command deterministic experiment runner (`SEED = 42`, `numpy.random.default_rng(42)`).
- `src/` — Modular Python implementation:
  - `clob_math.py` — Exact integer micro-dollar discrete CLOB walkers (scalar reference loops and vectorized NumPy engine), Uniform-CLOB and equal-depth LMSR analytical foils, displayed-price regime helpers, and 12 SymPy symbolic verification gates.
  - `empirical_analysis.py` — Empirical analysis of Dubach (2026) and Kurg (2026), exact-token category clustering ($G = 4$), HC3 / Bell–McCaffrey CR2 / restricted 6-point Webb wild-cluster bootstrap inference, full-sample Kyle-$\lambda$ audit, 5-fold out-of-sample CV depth-vs.-volume horse race, and Bernoulli tick-gap bias simulation.
  - `clob_simulation.py` — Nonparametric empirical book-shape resampling ($N = 10{,}000$ CRN draws; $B = 5{,}000$ bootstrap draws for 95% CIs) producing protective depth thresholds $L^*_q(\Delta p, B)$ for $q \in \{50\%, 90\%, 95\%\}$ under gross capital outlay and expected holding loss.
  - `figures.py` — Publication-grade 2D figure generator (Type-42 TrueType fonts).
  - `fetch_empirical_data.py` — SHA-256-verified downloader for open-licensed empirical archives.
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
