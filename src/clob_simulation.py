"""Empirical book-shape order-statistic thresholds, cluster-bootstrap CIs, and CRN curve grids.

Evaluates exact finite-sample Eq. (4) protective thresholds L*_q(Delta p, B) directly
from observed normalized Polymarket ask-ladder shapes {(u_{1,j}, r_{10/5,j})} using
conservative order-statistic quantiles Q^+_{1-q}(c) = c_{(floor((1-q)*M) + 1)} that
guarantee >= q finite-sample coverage, paired with event/series-template cluster-
bootstrap 95% confidence intervals (common resample indices across budgets) and exact
closed-form Uniform-CLOB (gamma = 0) and equal-depth LMSR comparators. The N=10,000
CRN shape grid feeds only the smooth continuous curves in Figures 1-2.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.clob_math import (
    budget_move_vectorized,
    conservative_order_stat_quantile,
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


def extract_empirical_shapes(sub: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract normalized empirical ladder shape vectors (u1, r10_5, template_cluster)."""
    s1 = sub["touch_share_5"].to_numpy(dtype=float)
    r10 = sub["outer_ratio_10_5"].to_numpy(dtype=float)
    if "template_cluster" in sub.columns:
        cl = sub["template_cluster"].astype(str).to_numpy()
    else:
        cl = np.arange(len(sub)).astype(str)
    mask = np.isfinite(s1) & np.isfinite(r10) & (s1 > 0.0) & (s1 <= 1.0) & (r10 >= 1.0)
    return s1[mask], r10[mask], cl[mask]


def precompute_cluster_bootstrap_indices(
    clusters: np.ndarray,
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED_DEFAULT,
) -> List[np.ndarray]:
    """Precompute cluster-level nonparametric bootstrap index draws (common across rows/budgets)."""
    uniq_c = np.unique(clusters)
    g_cnt = len(uniq_c)
    c_map = [np.flatnonzero(clusters == c) for c in uniq_c]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, g_cnt, size=(n_boot, g_cnt))
    return [np.concatenate([c_map[i] for i in row]) for row in draws]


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
    quantiles_pct: Tuple[int, ...] = (50, 90, 95),
    clusters: np.ndarray | None = None,
    boot_indices: List[np.ndarray] | None = None,
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED_DEFAULT,
    obs_D5: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Compute exact Eq. (4) order-statistic protective thresholds L*_q with cluster-bootstrap 95% CIs."""
    unit_c = _unit_depth_costs_vector(s1, r10, a1, delta_p, cost_type=cost_type, spread=spread)
    unit_usd5 = _unit_depth_costs_vector(s1, r10, a1, 0.05, cost_type="gross", spread=spread)
    med_usd_mult = float(np.median(unit_usd5))

    n = len(unit_c)
    if boot_indices is None:
        cl_use = np.arange(n).astype(str) if clusters is None else clusters
        boot_indices = precompute_cluster_bootstrap_indices(cl_use, n_boot=n_boot, seed=seed)
    n_clusters = int(len(np.unique(clusters))) if clusters is not None else int(n)
    b_draws = len(boot_indices)

    # Evaluate all requested order statistics across bootstrap draws in one pass
    b_denoms: Dict[int, np.ndarray] = {qp: np.empty(b_draws, dtype=float) for qp in quantiles_pct}
    for b_i, idx in enumerate(boot_indices):
        arr = unit_c[idx]
        m_b = len(arr)
        k_positions = [max(0, min(m_b - 1, m_b - ((qp * m_b + 99) // 100))) for qp in quantiles_pct]
        part = np.partition(arr, k_positions)
        for qp, pos in zip(quantiles_pct, k_positions):
            b_denoms[qp][b_i] = float(part[pos])

    L_unif = uniform_clob_threshold_Lstar(a1, delta_p, budget_usd, cost_type=cost_type, spread=spread)
    L_lmsr = lmsr_threshold_Lstar(a1, delta_p, budget_usd, cost_type=cost_type, delta_band=0.05)

    out: Dict[str, Any] = {
        "a1": float(a1),
        "delta_p": float(delta_p),
        "budget_usd": float(budget_usd),
        "cost_type": cost_type,
        "n_shape_pool": int(n),
        "n_clusters": int(n_clusters),
        "Lstar_unif": float(L_unif),
        "Lstar_lmsr": float(L_lmsr),
    }

    for qp in quantiles_pct:
        qlbl = f"q{qp}"
        pt_denom = conservative_order_stat_quantile(unit_c, qp, 100)
        L_pt = float(budget_usd / pt_denom) if pt_denom > 0.0 else float("nan")
        L_ceil = int(math.ceil(L_pt)) if np.isfinite(L_pt) else -1
        # Strict finite-sample coverage gate: P_emp(L*_q * c >= B) >= q (relative 1e-12 ULP guard)
        emp_cov = float(np.mean(L_pt * unit_c >= budget_usd * (1.0 - 1e-12))) if np.isfinite(L_pt) else float("nan")
        if np.isfinite(emp_cov) and emp_cov < qp / 100.0 - 1e-15:
            raise AssertionError(
                f"Exact order-statistic coverage failed for q={qp}%: {emp_cov:.6f} < {qp/100.0:.2f}"
            )
        if L_ceil > 0:
            ceil_cov = float(np.mean(L_ceil * unit_c >= budget_usd))
            if ceil_cov < qp / 100.0 - 1e-15:
                raise AssertionError(
                    f"Integer ceiling threshold coverage failed for q={qp}%: {ceil_cov:.6f} < {qp/100.0:.2f}"
                )
        bd = b_denoms[qp]
        b_L = np.where(bd > 0.0, budget_usd / bd, np.nan)
        ci_lo = float(np.nanquantile(b_L, 0.025))
        ci_hi = float(np.nanquantile(b_L, 0.975))
        se_boot = float(np.nanstd(b_L, ddof=1))

        out[f"Lstar_{qlbl}"] = L_pt
        out[f"Lstar_{qlbl}_ceil"] = L_ceil
        out[f"cov_{qlbl}_pct"] = float(100.0 * emp_cov)
        out[f"Lstar_{qlbl}_se"] = se_boot
        out[f"Lstar_{qlbl}_ci_lo"] = ci_lo
        out[f"Lstar_{qlbl}_ci_hi"] = ci_hi
        out[f"Lstar_{qlbl}_usd5"] = float(L_pt * med_usd_mult) if np.isfinite(L_pt) else float("nan")
        out[f"ratio_{qlbl}_to_lmsr"] = float(L_pt / L_lmsr) if np.isfinite(L_lmsr) and L_lmsr > 0 else float("nan")
        out[f"ratio_{qlbl}_to_unif"] = float(L_pt / L_unif) if np.isfinite(L_unif) and L_unif > 0 else float("nan")
        if obs_D5 is not None and np.isfinite(L_pt):
            out[f"n_obs_ge_{qlbl}"] = int(np.sum(obs_D5 >= L_pt))
            out[f"n_obs_ge_{qlbl}_ceil"] = int(np.sum(obs_D5 >= float(L_ceil)))
        else:
            out[f"n_obs_ge_{qlbl}"] = -1
            out[f"n_obs_ge_{qlbl}_ceil"] = -1
    return out


def run_empirical_shape_simulation(
    df: pd.DataFrame,
    n_draws: int = N_DRAWS_DEFAULT,
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED_DEFAULT,
) -> Dict[str, pd.DataFrame]:
    """Run exact order-statistic thresholds, subpopulation stratification, price-bucket foils, and CRN figure grid."""
    inter = df[df["mean_mid"].between(0.10, 0.90)].copy().reset_index(drop=True)
    s1_all, r10_all, cl_all = extract_empirical_shapes(inter)
    obs_D5_inter = inter["D_5"].to_numpy(dtype=float)
    total_vol_inter = float(inter["volume_usd"].sum())

    # Single common cluster-bootstrap stream for the M=509 pool (ensures exact linear 25k/3.5k CI scaling)
    boot_all = precompute_cluster_bootstrap_indices(cl_all, n_boot=n_boot, seed=seed + 100)

    # Single CRN draw vector over the 509 empirical book shapes (feeds Figures 1-2 curves only)
    rng = np.random.default_rng(seed)
    crn_idx = rng.integers(0, len(s1_all), size=n_draws)
    s1_crn = s1_all[crn_idx]
    r10_crn = r10_all[crn_idx]

    # 1. 25-point continuous grid from D_5 = 10 to 10^6 contracts (used for Figures 1-2)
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

        s0_cur = 0.01 if D5 >= 1000.0 else 0.02
        c1_unif, _, _ = uniform_clob_move_cost(a1_base, 0.01, D5, spread=s0_cur)
        c5_unif, _, l5_unif = uniform_clob_move_cost(a1_base, 0.05, D5, spread=s0_cur)
        c10_unif, _, _ = uniform_clob_move_cost(a1_base, 0.10, D5, spread=s0_cur)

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

    # 2. Protective Reliability Thresholds (Table 2 Panel C) — Gross Outlay AND Expected Loss
    #    Uses exact order-statistic quantiles and common cluster-bootstrap draws across all rows!
    thr_rows: List[Dict[str, Any]] = []
    specs_thr = [
        ("All intermediate (n=509)", 0.01, "1c ask / active 1c mid", 3500.0, "gross"),
        ("All intermediate (n=509)", 0.01, "1c ask / active 1c mid", 25000.0, "gross"),
        ("All intermediate (n=509)", 0.02, "1c mid passive (2c ask)", 3500.0, "gross"),
        ("All intermediate (n=509)", 0.05, "5c best ask", 3500.0, "gross"),
        ("All intermediate (n=509)", 0.05, "5c best ask", 25000.0, "gross"),
        ("All intermediate (n=509)", 0.10, "10c best ask", 3500.0, "gross"),
        ("All intermediate (n=509)", 0.10, "10c best ask", 25000.0, "gross"),
        ("All intermediate (n=509)", 0.01, "1c ask (E[Loss], Eq. 3)", 3500.0, "expected_loss"),
        ("All intermediate (n=509)", 0.05, "5c ask (E[Loss], Eq. 3)", 3500.0, "expected_loss"),
        ("All intermediate (n=509)", 0.05, "5c ask (E[Loss], Eq. 3)", 25000.0, "expected_loss"),
        ("All intermediate (n=509)", 0.10, "10c ask (E[Loss], Eq. 3)", 3500.0, "expected_loss"),
    ]
    for pool_lbl, dp, move_lbl, bud, ctype in specs_thr:
        res = compute_protective_thresholds(
            s1_all,
            r10_all,
            a1=a1_base,
            delta_p=dp,
            budget_usd=bud,
            cost_type=ctype,
            spread=0.01,
            quantiles_pct=(50, 90, 95),
            clusters=cl_all,
            boot_indices=boot_all,
            obs_D5=obs_D5_inter,
        )
        res["shape_pool"] = pool_lbl
        res["move_label"] = move_lbl
        thr_rows.append(res)
    thresholds_df = pd.DataFrame(thr_rows)

    # 3. Subpopulation & Depth-Matched Shape Stratification (Issue 2 & R3-2: CLOB-vs-LMSR & 1c/5c L*_q)
    subpop_specs = [
        ("All intermediate", inter),
        ("Intraday Crypto Up/Down", inter[inter["is_crypto_updown"]]),
        ("All Up/Down (incl. 2 eq.)", inter[inter["is_updown"]]),
        ("Non-Up/Down", inter[~inter["is_updown"]]),
        ("Non-crypto", inter[inter["category"] != "Crypto"]),
        ("Politics & geopolitics", inter[inter["category"] == "Politics_Geopolitics"]),
        ("Sports", inter[inter["category"] == "Sports"]),
        ("Random stratum", inter[inter["stratum"] == "random"]),
        ("Top-volume stratum", inter[inter["stratum"] == "top"]),
        ("Depth-matched D5>=5k", inter[inter["D_5"] >= 5000.0]),
        ("Depth-matched D5>=10k", inter[inter["D_5"] >= 10000.0]),
        ("Depth-matched D5>=20k", inter[inter["D_5"] >= 20000.0]),
    ]
    subpop_rows: List[Dict[str, Any]] = []
    for i_sp, (sp_lbl, sp_df) in enumerate(subpop_specs):
        s1_s, r10_s, cl_s = extract_empirical_shapes(sp_df)
        b_idx = boot_all if sp_lbl == "All intermediate" else precompute_cluster_bootstrap_indices(cl_s, n_boot=n_boot, seed=seed + 400 + i_sp)
        t1 = compute_protective_thresholds(
            s1_s, r10_s, a1_base, 0.01, 3500.0, "gross", 0.01, (50, 90, 95),
            clusters=cl_s, boot_indices=b_idx, obs_D5=sp_df["D_5"].to_numpy(dtype=float),
        )
        t5e = compute_protective_thresholds(
            s1_s, r10_s, a1_base, 0.05, 3500.0, "expected_loss", 0.01, (50, 90, 95),
            clusters=cl_s, boot_indices=b_idx, obs_D5=sp_df["D_5"].to_numpy(dtype=float),
        )
        rat_obs = sp_df["ratio_1c_clob_over_lmsr"].dropna()
        vol_share_pct = float(100.0 * sp_df["volume_usd"].sum() / total_vol_inter) if total_vol_inter > 0 else np.nan
        subpop_rows.append(
            {
                "subpopulation": sp_lbl,
                "n_books": int(len(sp_df)),
                "n_clusters": int(len(np.unique(cl_s))),
                "pct_count_inter": float(100.0 * len(sp_df) / len(inter)),
                "pct_vol_inter": vol_share_pct,
                "med_D5": float(sp_df["D_5"].median()),
                "med_u1": float(np.median(s1_s)),
                "q50_u1": float(conservative_order_stat_quantile(s1_s, 50, 100)),
                "p10_u1": float(conservative_order_stat_quantile(s1_s, 90, 100)),
                "book_ratio_1c_med": float(rat_obs.median()) if len(rat_obs) > 0 else np.nan,
                "book_ratio_1c_pct_gt1": float(100.0 * (rat_obs > 1.0).mean()) if len(rat_obs) > 0 else np.nan,
                "Lstar_1c_q50": t1["Lstar_q50"],
                "Lstar_1c_q50_ceil": t1["Lstar_q50_ceil"],
                "Lstar_1c_q50_ci_lo": t1["Lstar_q50_ci_lo"],
                "Lstar_1c_q50_ci_hi": t1["Lstar_q50_ci_hi"],
                "ratio_1c_q50_to_lmsr": t1["ratio_q50_to_lmsr"],
                "Lstar_1c_q90": t1["Lstar_q90"],
                "Lstar_1c_q90_ceil": t1["Lstar_q90_ceil"],
                "Lstar_1c_q90_ci_lo": t1["Lstar_q90_ci_lo"],
                "Lstar_1c_q90_ci_hi": t1["Lstar_q90_ci_hi"],
                "ratio_1c_q90_to_lmsr": t1["ratio_q90_to_lmsr"],
                "Lstar_1c_q95": t1["Lstar_q95"],
                "Lstar_1c_q95_ceil": t1["Lstar_q95_ceil"],
                "Lstar_1c_q95_ci_lo": t1["Lstar_q95_ci_lo"],
                "Lstar_1c_q95_ci_hi": t1["Lstar_q95_ci_hi"],
                "Lstar_5c_eloss_q50": t5e["Lstar_q50"],
                "Lstar_5c_eloss_q50_ceil": t5e["Lstar_q50_ceil"],
                "Lstar_5c_eloss_q90": t5e["Lstar_q90"],
                "Lstar_5c_eloss_q90_ceil": t5e["Lstar_q90_ceil"],
                "pct_C1c_le_3500_cnt": float(100.0 * (sp_df["C_total_1c"] <= 3500.0).mean()),
                "pct_C5c_le_3500_cnt": float(100.0 * (sp_df["C_total_5c"] <= 3500.0).mean()),
                "pct_C5c_le_3500_vol": float(100.0 * sp_df.loc[sp_df["C_total_5c"] <= 3500.0, "volume_usd"].sum() / sp_df["volume_usd"].sum()) if sp_df["volume_usd"].sum() > 0 else np.nan,
                "pct_Eloss5c_le_3500_cnt": float(100.0 * (sp_df["E_loss_5c"] <= 3500.0).mean()),
                "pct_Eloss5c_le_3500_vol": float(100.0 * sp_df.loc[sp_df["E_loss_5c"] <= 3500.0, "volume_usd"].sum() / sp_df["volume_usd"].sum()) if sp_df["volume_usd"].sum() > 0 else np.nan,
            }
        )
    subpop_df = pd.DataFrame(subpop_rows)

    # 4. Price-Bucket Empirical CLOB vs. Uniform vs. Equal-Depth LMSR (Table 3 Panel B)
    bucket_specs = [
        ("Longshot (<0.10)", df[df["mean_mid"] < 0.10], 0.05),
        ("Low-inter [0.10,0.25)", df[(df["mean_mid"] >= 0.10) & (df["mean_mid"] < 0.25)], 0.15),
        ("Mid-market [0.25,0.75]", df[df["mean_mid"].between(0.25, 0.75)], 0.50),
        ("High-inter (0.75,0.90]", df[(df["mean_mid"] > 0.75) & (df["mean_mid"] <= 0.90)], 0.85),
        ("Favorite (>0.90)", df[df["mean_mid"] > 0.90], 0.92),
    ]
    price_rows: List[Dict[str, Any]] = []
    for i_b, (blbl, sub, a_ref) in enumerate(bucket_specs):
        s1_b, r10_b, cl_b = extract_empirical_shapes(sub)
        b_idx = precompute_cluster_bootstrap_indices(cl_b, n_boot=n_boot, seed=seed + 200 + i_b)
        valid_rat = sub["ratio_1c_clob_over_lmsr"].dropna()
        med_rat_obs = float(valid_rat.median()) if len(valid_rat) > 0 else np.nan
        pct_gt1_obs = float(100.0 * (valid_rat > 1.0).mean()) if len(valid_rat) > 0 else np.nan

        uc1 = _unit_depth_costs_vector(s1_b, r10_b, a_ref, 0.01, cost_type="gross", spread=0.01)
        c1_clob_10k = float(10000.0 * conservative_order_stat_quantile(uc1, 50, 100))
        c1_unif_10k, _, _ = uniform_clob_move_cost(a_ref, 0.01, 10000.0, spread=0.01)
        b_ref = float(lmsr_equal_depth_b(10000.0, a_ref, 0.05))
        c1_lmsr_10k = float(lmsr_move_cost(a_ref, 0.01, b_ref)) if np.isfinite(b_ref) else np.nan

        t1 = compute_protective_thresholds(
            s1_b, r10_b, a_ref, 0.01, 3500.0, "gross", 0.01, (50, 90), clusters=cl_b, boot_indices=b_idx
        )
        t5 = compute_protective_thresholds(
            s1_b, r10_b, a_ref, 0.05, 3500.0, "gross", 0.01, (50, 90), clusters=cl_b, boot_indices=b_idx
        )

        price_rows.append(
            {
                "price_bucket": blbl,
                "n_books": int(len(sub)),
                "n_lmsr_valid": int(len(valid_rat)),
                "n_clusters": int(len(np.unique(cl_b))),
                "a_ref": float(a_ref),
                "med_D5": float(sub["D_5"].median()),
                "med_touch_share": float(np.median(s1_b)),
                "q50_touch_share": float(conservative_order_stat_quantile(s1_b, 50, 100)),
                "p10_touch_share": float(conservative_order_stat_quantile(s1_b, 90, 100)),
                "obs_book_ratio_1c_med": med_rat_obs,
                "obs_book_ratio_1c_pct_gt1": pct_gt1_obs,
                "C1c_clob_L10k": c1_clob_10k,
                "C1c_unif_L10k": float(c1_unif_10k),
                "C1c_lmsr_L10k": c1_lmsr_10k,
                "C1c_clob_over_lmsr_at_aref": float(c1_clob_10k / c1_lmsr_10k) if np.isfinite(c1_lmsr_10k) else np.nan,
                "Lstar_1c_q50": t1["Lstar_q50"],
                "Lstar_1c_q50_ceil": t1["Lstar_q50_ceil"],
                "Lstar_1c_q50_ci_lo": t1["Lstar_q50_ci_lo"],
                "Lstar_1c_q50_ci_hi": t1["Lstar_q50_ci_hi"],
                "Lstar_1c_q90": t1["Lstar_q90"],
                "Lstar_1c_q90_ceil": t1["Lstar_q90_ceil"],
                "Lstar_1c_q90_ci_lo": t1["Lstar_q90_ci_lo"],
                "Lstar_1c_q90_ci_hi": t1["Lstar_q90_ci_hi"],
                "Lstar_1c_unif": t1["Lstar_unif"],
                "Lstar_1c_lmsr": t1["Lstar_lmsr"],
                "ratio_1c_q50_to_lmsr": t1["ratio_q50_to_lmsr"],
                "Lstar_5c_q50": t5["Lstar_q50"],
                "Lstar_5c_q50_ceil": t5["Lstar_q50_ceil"],
                "Lstar_5c_q90": t5["Lstar_q90"],
                "Lstar_5c_q90_ceil": t5["Lstar_q90_ceil"],
                "pct_C5c_le_3500": float(100.0 * (sub["C_total_5c"] <= 3500.0).mean()),
            }
        )
    price_div_df = pd.DataFrame(price_rows)

    return {
        "grid": grid_df,
        "thresholds": thresholds_df,
        "subpop_thresholds": subpop_df,
        "price_divergence": price_div_df,
    }
