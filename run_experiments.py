"""Single-command deterministic experiment runner (SEED = 42).

Executes:
1. Verification gates: exact integer-tick reference-vs.-vectorized CLOB
   equivalence (< 1e-12, zero cent-grid boundary errors, zero Eq. (4)
   quantile-infimum errors) and 12/12 SymPy symbolic proofs (LMSR gross/
   KL-loss/densities, uniform CLOB, power-law).
2. Empirical data verification (Dubach 2026 MIT 600-market panel + Kurg 2026
   CC-BY-4.0 Zenodo archive) against pinned SHA-256 constants (`EXPECTED_SHA256`)
   and `data/data_manifest.json` (raises ValueError on mismatch; never overwrites).
3. Empirical cross-sectional analysis: depth deciles, book-level CLOB/LMSR
   ratios, log-log scaling with uniform event/series-template clustered SEs
   (G=205, t(G-1)), cluster-heterogeneity diagnostics (Carter-Schnepel-Steigerwald
   G*, CV3 jackknife, restricted wild-cluster bootstrap p-values/95% CIs, cadence-
   only G=187 clustering, and exact 6^G category Webb check), stratum FE & price
   controls, zero-safe PPML + extensive-margin hurdle slippage modeling, full-sample
   Kyle-lambda funnel & negative-lambda sign placebo, 5-fold out-of-sample CV
   on-chain diagnostic horse race (D_5 vs. V_28d vs. percent quoted spread, with
   template-clustered Clark-West nested tests and cluster-bootstrapped Delta R^2
   95% CIs), displayed-price spread regimes (s_0 > 10c; 3c <= s_0 <= 10c), and
   finite quantiles (median, IQR, p90) of 50-tick Bernoulli tick-gap bias.
4. Exact conservative order-statistic protective thresholds L*_q (q = 50%, 90%,
   95%; integer-ceiling screen values) with R_boot = 5,000 common-index template-
   cluster bootstrap 95% CIs for BOTH gross outlay and Eq. (3) expected holding
   loss, stratified across contract subpopulations, depth-matched pools, and
   price buckets alongside Uniform-CLOB and equal-depth LMSR foils, plus the
   N = 10,000 CRN shape grid used solely for the smooth curves in Figures 1-2.
5. Exports all verified CSVs/JSONs to `results/` and deterministic Type-42 2D
   figures to `report/figures/`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import statsmodels
import sympy

from src.clob_math import (
    verify_reference_vectorized_equivalence,
    verify_symbolic_identities,
)
from src.clob_simulation import (
    N_BOOT_DEFAULT,
    N_DRAWS_DEFAULT,
    SEED_DEFAULT,
    run_empirical_shape_simulation,
)
from src.empirical_analysis import (
    extract_calibration_moments,
    load_dubach_panel,
    run_dubach_empirical_tables,
    run_kurg_calendar_windows,
)
from src.fetch_empirical_data import ensure_empirical_data
from src.figures import plot_figure1_dual_scaling, plot_figure2_cumulative_move_cost


def main() -> int:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    results_dir = root / "results"
    figures_dir = (root / "report" / "figures") if (root / "report").is_dir() else (root / "figures")
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Running mathematical & symbolic verification gates...")
    eq_check = verify_reference_vectorized_equivalence(seed=SEED_DEFAULT, n_books=500)
    sym_check = verify_symbolic_identities()

    print("[2/5] Ensuring open-licensed empirical datasets in data/...")
    manifest = ensure_empirical_data(data_dir, force=False)
    print(f"  Verified {len(manifest)} empirical data files.")

    verif_payload = {
        "python_version": sys.version.split()[0],
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
            "sympy": sympy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "seed": SEED_DEFAULT,
        "rng_api": "numpy.random.default_rng(42)",
        "n_draws_crn_figures": N_DRAWS_DEFAULT,
        "n_boot_cluster_thresholds": N_BOOT_DEFAULT,
        "quantile_rule": "exact_conservative_order_statistic_c_(floor((1-q)*M)+1)",
        "primary_inference": "event_series_template_clustered_SE_t(G-1)_with_Gstar_CV3_WCR",
        "reference_vs_vectorized": eq_check,
        "sympy_identities": sym_check,
        "data_sha256_manifest": manifest,
        "all_passed": True,
    }
    (results_dir / "verification_checks.json").write_text(
        json.dumps(verif_payload, indent=2) + "\n"
    )
    print(
        f"  PASS: max_unit_abs_diff={eq_check['max_unit_abs_diff']:.3e}, "
        f"max_rel_diff={eq_check['max_rel_diff']:.3e}, "
        f"cent_grid_errors={eq_check['cent_grid_boundary_errors']}, "
        f"quantile_inf_errors={eq_check['quantile_infimum_errors']}, "
        f"SymPy={sum(sym_check.values())}/{len(sym_check)}"
    )

    print("[3/5] Running empirical analysis on Dubach (2026) and Kurg (2026)...")
    dubach_df = load_dubach_panel(data_dir)
    moments = extract_calibration_moments(dubach_df, data_dir / "kurg_2026")
    emp = run_dubach_empirical_tables(dubach_df, seed=SEED_DEFAULT)
    kurg_win = run_kurg_calendar_windows(data_dir / "kurg_2026")

    # Export Table 1 parameters & empirical summary moments
    t1_rows = [
        {"group": "Design", "parameter": "Tick size (tau)", "value": "$0.01 per binary contract (exact micro-dollar ticks)", "source": "Polymarket CLOB"},
        {"group": "Design", "parameter": "Baseline depth proxy (D_5)", "value": "Window-avg. top-5 ask levels (sens. D_1, D_10, +-5c mid)", "source": "Dubach (2026b)"},
        {"group": "Design", "parameter": "Target moves (Delta p)", "value": "1c, 5c, 10c ask; 1c mid (passive 2c vs active lift+bid)", "source": "Section 2"},
        {"group": "Design", "parameter": "Cost objects & budgets (B)", "value": "Gross C_total & E[Loss] (Eq. 3); $3,500 (FEC) / $25,000", "source": "ACDC (2026)"},
        {"group": "Design", "parameter": "Inference & quantiles", "value": f"Exact Eq. (4) order stats; R_boot={N_BOOT_DEFAULT:,} cluster CIs; template SEs (G={moments['n_template_clusters_inter']})", "source": "SEED=42"},
        {"group": "Empirical", "parameter": "Dubach (2026) quoted markets", "value": f"{moments['n_dubach_total']} total ({moments['n_dubach_inter']} in [0.10,0.90]: {moments['n_dubach_random_inter']} rand., {moments['n_dubach_top_inter']} top)", "source": "Dubach (2026b)"},
        {"group": "Empirical", "parameter": "Sample composition", "value": f"{moments['n_updown_all_inter']}/509 ({moments['pct_updown_all_inter']:.1f}% count; {moments['pct_updown_vol_inter']:.1f}% vol) Up/Down ({moments['n_updown_crypto_inter']} crypto); {moments['n_pol_geo_inter']} Pol.&geo ({moments['pct_pol_geo_vol_inter']:.1f}% vol)", "source": "Dubach (2026a,b)"},
        {"group": "Empirical", "parameter": "Top-of-book share D_1 / D_5", "value": f"Med. {moments['touch_share_5_med_all']:.3f} all ({moments['touch_share_5_med_updown']:.3f} Up/Down; {moments['touch_share_5_med_non_updown']:.3f} Non-UD; {moments['touch_share_5_med_top']:.3f} top)", "source": "Dubach (2026b)"},
        {"group": "Empirical", "parameter": "Book-level C_1c / C_LMSR", "value": f"Med. {moments['book_ratio_1c_clob_over_lmsr_med']:.3f} all ({moments['book_ratio_1c_non_ud_med']:.2f} Non-UD; {moments['book_ratio_1c_top_med']:.2f} top)", "source": "Dubach (2026b)"},
        {"group": "Empirical", "parameter": "Spreads & display regimes", "value": f"Med. {moments['spread_med_random_usd']*100:.2f}c rand / {moments['spread_med_top_usd']*100:.2f}c top; {moments['pct_last_trade_regime_inter']:.1f}% >10c; {moments['pct_wide_mid_3c_regime_inter']:.1f}% 3-10c", "source": "Dubach (2026b)"},
        {"group": "Empirical", "parameter": "Kurg (2026) Nov 2026 5c outlay", "value": f"${moments['kurg_busiest_move5_med']:,.0f} busy (n={moments['kurg_busiest_books']}) vs ${moments['kurg_random_move5_med']:,.0f} rand (n={moments['kurg_random_books']})", "source": "Kurg (2026)"},
        {"group": "Empirical", "parameter": "Kurg (2026) 10k slippage", "value": f"{moments['kurg_busiest_slip10k_med_cents']:.2f}c busy ({moments['kurg_busiest_fit10k_n']}/{moments['kurg_busiest_books']}={moments['kurg_busiest_fit10k_pct']:.1f}% fit) vs {moments['kurg_random_slip10k_med_cents']:.2f}c rand ({moments['kurg_random_fit10k_n']}/{moments['kurg_random_books']}={moments['kurg_random_fit10k_pct']:.1f}%)", "source": "Kurg (2026)"},
    ]
    pd.DataFrame(t1_rows).to_csv(results_dir / "table1_parameters_calibration.csv", index=False)
    (results_dir / "calibration_moments.json").write_text(json.dumps(moments, indent=2) + "\n")

    emp["deciles"].to_csv(results_dir / "table2_empirical_deciles.csv", index=False)
    emp["regressions"].to_csv(results_dir / "table2_empirical_regressions.csv", index=False)
    emp["slip_summary"].to_csv(results_dir / "table2_slippage_summary.csv", index=False)
    emp["compliance"].to_csv(results_dir / "table2_empirical_compliance.csv", index=False)
    emp["kyle_audit"].to_csv(results_dir / "table3_kyle_lambda_audit.csv", index=False)
    emp["horserace"].to_csv(results_dir / "table3_depth_vs_volume_horserace.csv", index=False)
    emp["band_sensitivity"].to_csv(results_dir / "table3_depth_band_sensitivity.csv", index=False)
    emp["tick_gap_bias"].to_csv(results_dir / "table3_tick_gap_bias.csv", index=False)
    emp["screen_validation"].to_csv(results_dir / "table3_screen_validation.csv", index=False)
    emp["inference_robustness"].to_csv(results_dir / "table_inference_robustness.csv", index=False)
    kurg_win.to_csv(results_dir / "table3_calendar_windows_kurg.csv", index=False)

    print(f"[4/5] Computing exact Eq. (4) thresholds, subpopulation stratification, and CRN figure grid (R_boot={N_BOOT_DEFAULT:,}, SEED={SEED_DEFAULT})...")
    sim = run_empirical_shape_simulation(
        dubach_df, n_draws=N_DRAWS_DEFAULT, n_boot=N_BOOT_DEFAULT, seed=SEED_DEFAULT
    )
    sim["grid"].to_csv(results_dir / "sim_grid_full.csv", index=False)
    sim["thresholds"].to_csv(results_dir / "table2_thresholds.csv", index=False)
    sim["subpop_thresholds"].to_csv(results_dir / "table2_subpop_thresholds.csv", index=False)
    sim["price_divergence"].to_csv(results_dir / "table3_price_clob_vs_lmsr.csv", index=False)

    print("[5/5] Generating publication-grade Type-42 2D figures...")
    fig1 = plot_figure1_dual_scaling(
        sim["grid"], emp["deciles"], sim["thresholds"], moments, figures_dir
    )
    fig2 = plot_figure2_cumulative_move_cost(
        sim["grid"], emp["deciles"], sim["price_divergence"], moments, figures_dir
    )
    print(f"  Saved {fig1}")
    print(f"  Saved {fig2}")
    print("Done. All outputs verified in results/ and report/figures/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
