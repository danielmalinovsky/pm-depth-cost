"""Nonparametric empirical book-shape resampling engine & analytical CLOB/LMSR foils.

Replaces the Round-1 parametric Gamma + extrapolated pooled-logit generator with
direct nonparametric resampling of observed normalized Polymarket ask-ladder
shapes {(s_{1,j}, r_{10/5,j})} from Dubach (2026), paired with exact closed-form
uniform-CLOB (gamma = 0) and equal-depth LMSR analytical foils.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.clob_math import (
    budget_move_vectorized,
    fixed_size_slippage_vectorized,
    lmsr_equal_depth_b,
    lmsr_expected_loss,
    lmsr_fixed_size_slippage,
    lmsr_move_cost,
    lmsr_threshold_Lstar,
    move_cost_vectorized,
    uniform_clob_move_cost,
    uniform_clob_threshold_Lstar,
)

TICK = 0.01
N_DRAWS_DEFAULT = 10_000
N_BOOT_DEFAULT = 5_000
SEED_DEFAULT = 42
OUTER_DECAY = 0.96


def extract_empirical_shapes(sub: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Extract normalized empirical ladder shape vectors (s1, r10_5) from observed books."""
    s1 = sub["touch_share_5"].to_numpy(dtype=float)
    r10 = sub["outer_ratio_10_5"].to_numpy(dtype=float)
    mask = np.isfinite(s1) & np.isfinite(r10) & (s1 > 0.0) & (s1 <= 1.0) & (r10 >= 1.0)
    return s1[mask], r10[mask]


def build_empirical_shape_books(
    D5: float,
    a1: float,
    s1_draws: np.ndarray,
    r10_draws: np.ndarray,
    spread_s0: float | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct (N_draws, K) discrete 1c-tick ask ladders by scaling empirical shapes to D5."""
    n_draws = len(s1_draws)
    a1_tick = round(float(a1), 2)
    k_levels = max(2, int(round((0.99 - a1_tick) / TICK)) + 1)
    prices_1d = np.round(a1_tick + np.arange(k_levels) * TICK, 2)
    ask_prices = np.broadcast_to(prices_1d[None, :], (n_draws, k_levels)).copy()

    w = np.zeros((n_draws, k_levels), dtype=float)
    w[:, 0] = s1_draws
    if k_levels > 1:
        inner_n = min(4, k_levels - 1)
        w[:, 1 : 1 + inner_n] = ((1.0 - s1_draws) / 4.0)[:, None]
    w_outer = (r10_draws - 1.0) / 5.0
    if k_levels > 5:
        upper10 = min(10, k_levels)
        w[:, 5:upper10] = w_outer[:, None]
    if k_levels > 10:
        ks = np.arange(1, k_levels - 9, dtype=float)
        w[:, 10:] = w_outer[:, None] * (OUTER_DECAY ** ks)[None, :]

    ask_sizes = D5 * w
    s0 = (0.01 if D5 >= 1000.0 else 0.02) if spread_s0 is None else float(spread_s0)
    mid_prices = np.full(n_draws, max(0.005, a1_tick - 0.5 * s0), dtype=float)
    return ask_prices, ask_sizes, mid_prices


def _unit_depth_costs_vector(
    s1: np.ndarray,
    r10: np.ndarray,
    a1: float,
    delta_p: float,
    cost_type: str = "gross",
    spread: float = 0.01,
) -> np.ndarray:
    """Exact per-unit-D5 manipulation cost c_j(Delta p; a1, s0) for empirical book shapes."""
    ap, av, mp = build_empirical_shape_books(1.0, a1, s1, r10, spread_s0=spread)
    _, c_tot, _, e_loss = move_cost_vectorized(ap, av, mp, delta_p)
    return c_tot if cost_type == "gross" else e_loss


def compute_protective_thresholds(
    s1: np.ndarray,
    r10: np.ndarray,
    a1: float,
    delta_p: float,
    budget_usd: float,
    cost_type: str = "gross",
    spread: float = 0.01,
    quantiles: Tuple[float, ...] = (0.50, 0.90, 0.95),
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED_DEFAULT,
    obs_D5: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Compute protective reliability thresholds L*_q (q = 50%, 90%, 95%) with 95% bootstrap CIs."""
    unit_c = _unit_depth_costs_vector(s1, r10, a1, delta_p, cost_type=cost_type, spread=spread)
    unit_usd5 = _unit_depth_costs_vector(s1, r10, a1, 0.05, cost_type="gross", spread=spread)
    med_usd_mult = float(np.median(unit_usd5))

    n = len(unit_c)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_c = unit_c[boot_idx]

    L_unif = uniform_clob_threshold_Lstar(a1, delta_p, budget_usd, cost_type=cost_type, spread=spread)
    L_lmsr = lmsr_threshold_Lstar(a1, delta_p, budget_usd, cost_type=cost_type, delta_band=0.05)

    out: Dict[str, Any] = {
        "a1": float(a1),
        "delta_p": float(delta_p),
        "budget_usd": float(budget_usd),
        "cost_type": cost_type,
        "n_shape_pool": int(n),
        "Lstar_unif": float(L_unif),
        "Lstar_lmsr": float(L_lmsr),
    }

    for q in quantiles:
        qlbl = f"q{int(round(q * 100))}"
        alpha_tail = 1.0 - q
        pt_denom = float(np.quantile(unit_c, alpha_tail))
        L_pt = float(budget_usd / pt_denom) if pt_denom > 0.0 else float("nan")
        b_denoms = np.quantile(boot_c, alpha_tail, axis=1)
        b_L = np.where(b_denoms > 0.0, budget_usd / b_denoms, np.nan)
        ci_lo = float(np.nanquantile(b_L, 0.025))
        ci_hi = float(np.nanquantile(b_L, 0.975))
        se_boot = float(np.nanstd(b_L, ddof=1))

        out[f"Lstar_{qlbl}"] = L_pt
        out[f"Lstar_{qlbl}_se"] = se_boot
        out[f"Lstar_{qlbl}_ci_lo"] = ci_lo
        out[f"Lstar_{qlbl}_ci_hi"] = ci_hi
        out[f"Lstar_{qlbl}_usd5"] = float(L_pt * med_usd_mult) if np.isfinite(L_pt) else float("nan")
        out[f"ratio_{qlbl}_to_lmsr"] = float(L_pt / L_lmsr) if np.isfinite(L_lmsr) and L_lmsr > 0 else float("nan")
        out[f"ratio_{qlbl}_to_unif"] = float(L_pt / L_unif) if np.isfinite(L_unif) and L_unif > 0 else float("nan")
        if obs_D5 is not None and np.isfinite(L_pt):
            out[f"n_obs_ge_{qlbl}"] = int(np.sum(obs_D5 >= L_pt))
        else:
            out[f"n_obs_ge_{qlbl}"] = -1
    return out


def run_empirical_shape_simulation(
    df: pd.DataFrame,
    n_draws: int = N_DRAWS_DEFAULT,
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED_DEFAULT,
) -> Dict[str, pd.DataFrame]:
    """Run nonparametric empirical book-shape resampling, protective thresholds, and price-bucket foils."""
    inter = df[df["mean_mid"].between(0.10, 0.90)].copy().reset_index(drop=True)
    s1_all, r10_all = extract_empirical_shapes(inter)
    obs_D5_inter = inter["D_5"].to_numpy(dtype=float)

    deep5k = inter[inter["D_5"] >= 5000.0].copy()
    s1_deep, r10_deep = extract_empirical_shapes(deep5k)

    # Single CRN draw vector over the 509 empirical book shapes (reused across all D_5)
    rng = np.random.default_rng(seed)
    crn_idx = rng.integers(0, len(s1_all), size=n_draws)
    s1_crn = s1_all[crn_idx]
    r10_crn = r10_all[crn_idx]

    # 1. 25-point continuous grid from D_5 = 10 to 10^6 contracts (D1=24 sits inside range!)
    L_grid = np.logspace(1.0, 6.0, 25)
    a1_base = 0.50
    grid_rows: List[Dict[str, Any]] = []

    for D5 in L_grid:
        ap, av, mp = build_empirical_shape_books(D5, a1_base, s1_crn, r10_crn, spread_s0=None)

        _, c1, _, l1 = move_cost_vectorized(ap, av, mp, 0.01)
        _, c2, _, _ = move_cost_vectorized(ap, av, mp, 0.02)
        _, c5, _, l5 = move_cost_vectorized(ap, av, mp, 0.05)
        _, c10, _, l10 = move_cost_vectorized(ap, av, mp, 0.10)

        f1k, _, s1k, _ = fixed_size_slippage_vectorized(ap, av, 1000.0)
        f10k, _, s10k, _ = fixed_size_slippage_vectorized(ap, av, 10000.0)
        dp_3500, _ = budget_move_vectorized(ap, av, 3500.0)
        dp_25000, _ = budget_move_vectorized(ap, av, 25000.0)

        # Analytical Uniform-CLOB foil (gamma = 0)
        s0_cur = 0.01 if D5 >= 1000.0 else 0.02
        c1_unif, _, _ = uniform_clob_move_cost(a1_base, 0.01, D5, spread=s0_cur)
        c5_unif, _, l5_unif = uniform_clob_move_cost(a1_base, 0.05, D5, spread=s0_cur)
        c10_unif, _, _ = uniform_clob_move_cost(a1_base, 0.10, D5, spread=s0_cur)

        # Analytical Equal-Depth LMSR foil
        b_eq = float(lmsr_equal_depth_b(D5, a1_base, 0.05))
        c1_lmsr = float(lmsr_move_cost(a1_base, 0.01, b_eq))
        c5_lmsr = float(lmsr_move_cost(a1_base, 0.05, b_eq))
        c10_lmsr = float(lmsr_move_cost(a1_base, 0.10, b_eq))
        l5_lmsr = float(lmsr_expected_loss(a1_base, 0.05, b_eq))
        s1k_lmsr, _ = lmsr_fixed_size_slippage(a1_base, 1000.0, b_eq)
        s10k_lmsr, _ = lmsr_fixed_size_slippage(a1_base, 10000.0, b_eq)

        s1k_valid = s1k[f1k] * 100.0
        s10k_valid = s10k[f10k] * 100.0

        grid_rows.append(
            {
                "D5": float(D5),
                "L05": float(D5),
                "log10_D5": float(np.log10(D5)),
                "C_1c_p05": float(np.quantile(c1, 0.05)),
                "C_1c_p10": float(np.quantile(c1, 0.10)),
                "C_1c_med": float(np.median(c1)),
                "C_1c_p90": float(np.quantile(c1, 0.90)),
                "C_2c_med": float(np.median(c2)),
                "C_5c_p10": float(np.quantile(c5, 0.10)),
                "C_5c_med": float(np.median(c5)),
                "C_5c_p90": float(np.quantile(c5, 0.90)),
                "E_loss_1c_med": float(np.median(l1)),
                "E_loss_5c_p10": float(np.quantile(l5, 0.10)),
                "E_loss_5c_med": float(np.median(l5)),
                "E_loss_10c_med": float(np.median(l10)),
                "C_10c_p10": float(np.quantile(c10, 0.10)),
                "C_10c_med": float(np.median(c10)),
                "C_10c_p90": float(np.quantile(c10, 0.90)),
                "C_1c_unif": float(c1_unif),
                "C_5c_unif": float(c5_unif),
                "C_10c_unif": float(c10_unif),
                "E_loss_5c_unif": float(l5_unif),
                "lmsr_b_eq": b_eq,
                "C_1c_lmsr": c1_lmsr,
                "C_5c_lmsr": c5_lmsr,
                "C_10c_lmsr": c10_lmsr,
                "E_loss_5c_lmsr": l5_lmsr,
                "fit_1k_pct": float(100.0 * np.mean(f1k)),
                "S_1k_med_cents": float(np.median(s1k_valid)) if len(s1k_valid) > 0 else np.nan,
                "S_1k_zero_pct": float(100.0 * np.mean(s1k_valid <= 1e-9)) if len(s1k_valid) > 0 else np.nan,
                "fit_10k_pct": float(100.0 * np.mean(f10k)),
                "S_10k_p10_cents": float(np.quantile(s10k_valid, 0.10)) if len(s10k_valid) > 0 else np.nan,
                "S_10k_med_cents": float(np.median(s10k_valid)) if len(s10k_valid) > 0 else np.nan,
                "S_10k_p90_cents": float(np.quantile(s10k_valid, 0.90)) if len(s10k_valid) > 0 else np.nan,
                "S_10k_zero_pct": float(100.0 * np.mean(s10k_valid <= 1e-9)) if len(s10k_valid) > 0 else np.nan,
                "S_1k_lmsr_cents": float(s1k_lmsr * 100.0),
                "S_10k_lmsr_cents": float(s10k_lmsr * 100.0),
                "dp_B3500_med_cents": float(np.median(dp_3500) * 100.0),
                "dp_B25000_med_cents": float(np.median(dp_25000) * 100.0),
            }
        )
    grid_df = pd.DataFrame(grid_rows)

    # 2. Protective Reliability Thresholds (Table 2 Panel C) — Gross Outlay AND Expected Loss!
    thr_rows: List[Dict[str, Any]] = []
    deep_lbl = f"Deep books D5>=5k (n={len(s1_deep)})"
    specs_thr = [
        ("All intermediate (n=509)", s1_all, r10_all, 0.01, "1c ask / active 1c mid", 3500.0, "gross"),
        ("All intermediate (n=509)", s1_all, r10_all, 0.01, "1c ask / active 1c mid", 25000.0, "gross"),
        ("All intermediate (n=509)", s1_all, r10_all, 0.02, "1c mid passive (2c ask)", 3500.0, "gross"),
        ("All intermediate (n=509)", s1_all, r10_all, 0.05, "5c best ask", 3500.0, "gross"),
        ("All intermediate (n=509)", s1_all, r10_all, 0.05, "5c best ask", 25000.0, "gross"),
        ("All intermediate (n=509)", s1_all, r10_all, 0.10, "10c best ask", 3500.0, "gross"),
        ("All intermediate (n=509)", s1_all, r10_all, 0.10, "10c best ask", 25000.0, "gross"),
        ("All intermediate (n=509)", s1_all, r10_all, 0.01, "1c ask (E[Loss], Eq. 3)", 3500.0, "expected_loss"),
        ("All intermediate (n=509)", s1_all, r10_all, 0.05, "5c ask (E[Loss], Eq. 3)", 3500.0, "expected_loss"),
        ("All intermediate (n=509)", s1_all, r10_all, 0.05, "5c ask (E[Loss], Eq. 3)", 25000.0, "expected_loss"),
        ("All intermediate (n=509)", s1_all, r10_all, 0.10, "10c ask (E[Loss], Eq. 3)", 3500.0, "expected_loss"),
        (deep_lbl, s1_deep, r10_deep, 0.01, "1c ask (deep-book pool)", 3500.0, "gross"),
        (deep_lbl, s1_deep, r10_deep, 0.05, "5c ask (deep-book pool)", 3500.0, "gross"),
        (deep_lbl, s1_deep, r10_deep, 0.05, "5c E[Loss] (deep-book pool)", 3500.0, "expected_loss"),
    ]
    for i_s, (pool_lbl, s1_p, r10_p, dp, move_lbl, bud, ctype) in enumerate(specs_thr):
        res = compute_protective_thresholds(
            s1_p,
            r10_p,
            a1=a1_base,
            delta_p=dp,
            budget_usd=bud,
            cost_type=ctype,
            spread=0.01,
            quantiles=(0.50, 0.90, 0.95),
            n_boot=n_boot,
            seed=seed + 100 + i_s,
            obs_D5=obs_D5_inter,
        )
        res["shape_pool"] = pool_lbl
        res["move_label"] = move_lbl
        thr_rows.append(res)
    thresholds_df = pd.DataFrame(thr_rows)

    # 3. Price-Bucket Empirical CLOB vs. Uniform vs. Equal-Depth LMSR (Table 3 Panel B)
    bucket_specs = [
        ("Longshot (<0.10)", df[df["mean_mid"] < 0.10], 0.05),
        ("Low-inter [0.10,0.25)", df[(df["mean_mid"] >= 0.10) & (df["mean_mid"] < 0.25)], 0.15),
        ("Mid-market [0.25,0.75]", df[df["mean_mid"].between(0.25, 0.75)], 0.50),
        ("High-inter (0.75,0.90]", df[(df["mean_mid"] > 0.75) & (df["mean_mid"] <= 0.90)], 0.85),
        ("Favorite (>0.90)", df[df["mean_mid"] > 0.90], 0.92),
    ]
    price_rows: List[Dict[str, Any]] = []
    for i_b, (blbl, sub, a_ref) in enumerate(bucket_specs):
        s1_b, r10_b = extract_empirical_shapes(sub)
        valid_rat = sub["ratio_1c_clob_over_lmsr"].dropna()
        med_rat_obs = float(valid_rat.median()) if len(valid_rat) > 0 else np.nan
        pct_gt1_obs = float(100.0 * (valid_rat > 1.0).mean()) if len(valid_rat) > 0 else np.nan

        uc1 = _unit_depth_costs_vector(s1_b, r10_b, a_ref, 0.01, cost_type="gross", spread=0.01)
        c1_clob_10k = float(10000.0 * np.median(uc1))
        c1_unif_10k, _, _ = uniform_clob_move_cost(a_ref, 0.01, 10000.0, spread=0.01)
        b_ref = float(lmsr_equal_depth_b(10000.0, a_ref, 0.05))
        c1_lmsr_10k = float(lmsr_move_cost(a_ref, 0.01, b_ref)) if np.isfinite(b_ref) else np.nan

        t1 = compute_protective_thresholds(
            s1_b, r10_b, a_ref, 0.01, 3500.0, "gross", 0.01, (0.50, 0.90), n_boot=n_boot, seed=seed + 200 + i_b
        )
        t5 = compute_protective_thresholds(
            s1_b, r10_b, a_ref, 0.05, 3500.0, "gross", 0.01, (0.50, 0.90), n_boot=n_boot, seed=seed + 300 + i_b
        )

        price_rows.append(
            {
                "price_bucket": blbl,
                "n_books": int(len(sub)),
                "a_ref": float(a_ref),
                "med_D5": float(sub["D_5"].median()),
                "med_touch_share": float(np.median(s1_b)),
                "p10_touch_share": float(np.quantile(s1_b, 0.10)),
                "obs_book_ratio_1c_med": med_rat_obs,
                "obs_book_ratio_1c_pct_gt1": pct_gt1_obs,
                "C1c_clob_L10k": c1_clob_10k,
                "C1c_unif_L10k": float(c1_unif_10k),
                "C1c_lmsr_L10k": c1_lmsr_10k,
                "C1c_clob_over_lmsr_at_aref": float(c1_clob_10k / c1_lmsr_10k) if np.isfinite(c1_lmsr_10k) else np.nan,
                "Lstar_1c_q50": t1["Lstar_q50"],
                "Lstar_1c_q50_ci_lo": t1["Lstar_q50_ci_lo"],
                "Lstar_1c_q50_ci_hi": t1["Lstar_q50_ci_hi"],
                "Lstar_1c_q90": t1["Lstar_q90"],
                "Lstar_1c_unif": t1["Lstar_unif"],
                "Lstar_1c_lmsr": t1["Lstar_lmsr"],
                "ratio_1c_q50_to_lmsr": t1["ratio_q50_to_lmsr"],
                "Lstar_5c_q50": t5["Lstar_q50"],
                "Lstar_5c_q90": t5["Lstar_q90"],
                "pct_C5c_le_3500": float(100.0 * (sub["C_total_5c"] <= 3500.0).mean()),
            }
        )
    price_div_df = pd.DataFrame(price_rows)

    return {
        "grid": grid_df,
        "thresholds": thresholds_df,
        "price_divergence": price_div_df,
    }
