"""Empirical analysis on Polymarket order-book and on-chain fill datasets.

Analyzes:
1. Dubach (2026) 600-market Polymarket microstructure panel (MIT, Feb-Mar 2026):
   - Reconstructs piecewise-uniform 10-level resting ask ladders on an exact 1c
     tick grid from window-averaged top-1, top-5, and top-10 resting quantities
     (D_1, D_5, D_10), mid-prices, and quoted spreads.
   - Estimates nonparametric depth-decile cost curves, book-level CLOB-vs-LMSR
     ratios, log-log scaling with HC3, CR2, and restricted 6-point Webb
     wild-cluster bootstrap inference (MacKinnon & Webb 2017) across G=4
     exact-token categories, stratum FE + price/variance controls, and explicit
     two-part / uncensored S(Q)=0 slippage modeling.
   - Runs a full-sample Kyle-lambda & 60s-impact audit (reporting the exact
     509 -> 425 -> 127 funnel, full-sample rank/asinh tests, negative-lambda
     sign placebo, and all 4 lags) alongside an honest Goyenko-Holden-Trzcinka
     in-sample and 5-fold out-of-sample CV horse race (depth vs. 28-day volume)
     on untruncated on-chain execution costs (effective spread in bps, full-sample
     Amihud illiquidity).
   - Quantifies empirical threshold vulnerability (both gross outlay and Eq. 3
     expected loss with exact binomial SEs), Polymarket displayed-price regimes
     (midpoint vs. last-trade spread > 10c), price-bucket stratification, and
     tick-gap overstatement bias under Bernoulli tick occupancy.
2. Kurg (2026) Polymarket realized-cost and displayed-depth archive (CC-BY-4.0,
   Nov 2022 - Nov 2026):
   - Platform fragmentation context across 2022-2026 calendar windows, Oct/Nov
     2026 displayed-book benchmarks, and same-day displayed-vs-realized checks.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm

from src.clob_math import (
    band_depth_vectorized,
    budget_move_vectorized,
    displayed_price_mid1c_attack,
    fixed_size_slippage_vectorized,
    lmsr_equal_depth_b,
    lmsr_expected_loss,
    lmsr_move_cost,
    move_cost_vectorized,
)

TICK = 0.01
BUDGETS = (3500.0, 25000.0)


def _classify_category(tags: Any) -> str:
    """Assign each market to one of G=4 non-singleton primary categories using exact comma-separated tags.

    Uses exact lowercase token membership (avoiding fragile substring matches)
    and folds the single Culture/Oscars contract with Finance/Tech into
    'Finance_Other' (n=12) so no singleton cluster exists.
    """
    if not isinstance(tags, str) or not tags.strip():
        return "Finance_Other"
    toks = {t.strip().lower() for t in tags.split(",") if t.strip()}
    if toks & {
        "politics",
        "geopolitics",
        "elections",
        "us politics",
        "foreign policy",
        "world",
        "middle east",
        "iran",
        "trump",
    }:
        return "Politics"
    if toks & {
        "sports",
        "nba",
        "nfl",
        "nhl",
        "mlb",
        "soccer",
        "football",
        "tennis",
        "ufc",
        "f1",
        "cricket",
        "golf",
        "ncaa",
        "ncaa basketball",
        "esports",
        "basketball",
        "baseball",
        "hockey",
    }:
        return "Sports"
    if toks & {
        "crypto",
        "bitcoin",
        "ethereum",
        "solana",
        "crypto prices",
        "defi",
        "token sales",
    }:
        return "Crypto"
    return "Finance_Other"


def _cr2_se(X: np.ndarray, resid: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Bell-McCaffrey (2002) CR2 bias-reduced cluster-robust standard errors."""
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    uniq_g = np.unique(clusters)
    meat = np.zeros((k, k), dtype=float)
    for g in uniq_g:
        mask = clusters == g
        Xg = X[mask]
        ug = resid[mask]
        Hgg = Xg @ XtX_inv @ Xg.T
        ImH = np.eye(len(ug)) - Hgg
        # Symmetric inverse square root via eigendecomposition (clipped for stability)
        eigvals, eigvecs = np.linalg.eigh(ImH)
        inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-8))) @ eigvecs.T
        u_tilde = inv_sqrt @ ug
        sg = Xg.T @ u_tilde
        meat += np.outer(sg, sg)
    V_cr2 = XtX_inv @ meat @ XtX_inv
    return np.sqrt(np.maximum(np.diag(V_cr2), 0.0))


def webb_wild_cluster_bootstrap_p(
    y: np.ndarray,
    X: np.ndarray,
    clusters: np.ndarray,
    param_idx: int = 1,
    h0: float = 0.0,
    n_boot: int = 4999,
    seed: int = 42,
) -> float:
    """Restricted 6-point Webb wild-cluster bootstrap p-value (MacKinnon & Webb 2017)."""
    uniq_g, g_inv = np.unique(clusters, return_inverse=True)
    G = len(uniq_g)
    n, k = X.shape
    if G < 3 or n <= k + 1:
        return float("nan")

    res_u = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": clusters})
    se_obs = float(res_u.bse[param_idx])
    if se_obs <= 0.0 or not np.isfinite(se_obs):
        return float("nan")
    t_obs = (float(res_u.params[param_idx]) - h0) / se_obs

    # Impose H0: beta[param_idx] == h0
    y_adj = y - h0 * X[:, param_idx]
    cols_r = [c for c in range(k) if c != param_idx]
    Xr = X[:, cols_r]
    beta_r = np.linalg.lstsq(Xr, y_adj, rcond=None)[0]
    y_hat_r = Xr @ beta_r + h0 * X[:, param_idx]
    e_r = y - y_hat_r

    XtX_inv = np.linalg.inv(X.T @ X)
    # Precompute cluster index masks for vectorized score aggregation
    cluster_masks = [g_inv == g for g in range(G)]
    dof_corr = (G / (G - 1.0)) * ((n - 1.0) / (n - k))
    webb_vals = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])

    rng = np.random.default_rng(seed)
    W_all = webb_vals[rng.integers(0, 6, size=(n_boot, G))]
    t_boots = np.empty(n_boot, dtype=float)
    # Process in vectorized chunks for speed
    chunk = 500
    for start in range(0, n_boot, chunk):
        end = min(n_boot, start + chunk)
        W = W_all[start:end]  # (B, G)
        # y_b: (B, n)
        Y_b = y_hat_r[None, :] + e_r[None, :] * W[:, g_inv]
        Beta_b = (Y_b @ X) @ XtX_inv.T  # (B, k)
        U_b = Y_b - Beta_b @ X.T  # (B, n)
        # Cluster score sums: (B, G, k)
        B_cur = end - start
        meat_diag = np.zeros(B_cur, dtype=float)
        # Need (XtX_inv[param_idx, :] @ sg)^2 summed over g
        row_p = XtX_inv[param_idx, :]  # (k,)
        X_proj = X @ row_p  # (n,)
        for m in cluster_masks:
            sg_p = U_b[:, m] @ X_proj[m]  # (B,)
            meat_diag += sg_p ** 2
        se_b = np.sqrt(np.maximum(dof_corr * meat_diag, 1e-30))
        t_boots[start:end] = (Beta_b[:, param_idx] - h0) / se_b

    return float((np.sum(np.abs(t_boots) >= abs(t_obs)) + 1.0) / (n_boot + 1.0))


def _ols_with_se(
    x: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray | None = None,
    extra_x: np.ndarray | None = None,
    h0_bench: float = 0.0,
    n_wcb: int = 4999,
    seed: int = 42,
) -> Dict[str, float]:
    """Run OLS y = a + b*x (+ controls) returning HC3 (primary), CR1, CR2, t(G-1), and Webb WCB p-values."""
    if extra_x is not None:
        X = np.column_stack([np.ones_like(x), x, extra_x])
    else:
        X = np.column_stack([np.ones_like(x), x])
    model = sm.OLS(y, X)
    res_hc3 = model.fit(cov_type="HC3")
    b = float(res_hc3.params[1])
    se_hc3 = float(res_hc3.bse[1])
    p_hc3_zero = float(2.0 * (1.0 - stats.t.cdf(abs(b / se_hc3), df=len(y) - X.shape[1]))) if se_hc3 > 0 else float("nan")
    p_hc3_bench = float(2.0 * (1.0 - stats.t.cdf(abs((b - h0_bench) / se_hc3), df=len(y) - X.shape[1]))) if se_hc3 > 0 else float("nan")

    out: Dict[str, float] = {
        "n": int(len(y)),
        "intercept": float(res_hc3.params[0]),
        "slope": b,
        "se_hc3": se_hc3,
        "p_hc3_zero": p_hc3_zero,
        "p_hc3_bench": p_hc3_bench,
        "r2": float(res_hc3.rsquared),
    }
    if clusters is not None and len(np.unique(clusters)) >= 3:
        G = int(len(np.unique(clusters)))
        res_cl = model.fit(cov_type="cluster", cov_kwds={"groups": clusters})
        se_cr1 = float(res_cl.bse[1])
        se_cr2 = float(_cr2_se(X, res_hc3.resid, clusters)[1])
        p_t_cr2_zero = float(2.0 * (1.0 - stats.t.cdf(abs(b / se_cr2), df=G - 1))) if se_cr2 > 0 else float("nan")
        p_t_cr2_bench = float(2.0 * (1.0 - stats.t.cdf(abs((b - h0_bench) / se_cr2), df=G - 1))) if se_cr2 > 0 else float("nan")
        p_wcb_zero = webb_wild_cluster_bootstrap_p(y, X, clusters, param_idx=1, h0=0.0, n_boot=n_wcb, seed=seed)
        p_wcb_bench = (
            p_wcb_zero
            if abs(h0_bench) < 1e-12
            else webb_wild_cluster_bootstrap_p(y, X, clusters, param_idx=1, h0=h0_bench, n_boot=n_wcb, seed=seed + 1)
        )
        out.update(
            {
                "se_cr1": se_cr1,
                "se_cr2": se_cr2,
                "n_clusters": G,
                "p_cr2_t_zero": p_t_cr2_zero,
                "p_cr2_t_bench": p_t_cr2_bench,
                "p_wcb_zero": p_wcb_zero,
                "p_wcb_bench": p_wcb_bench,
            }
        )
    else:
        out.update(
            {
                "se_cr1": se_hc3,
                "se_cr2": se_hc3,
                "n_clusters": int(len(y)),
                "p_cr2_t_zero": p_hc3_zero,
                "p_cr2_t_bench": p_hc3_bench,
                "p_wcb_zero": float("nan"),
                "p_wcb_bench": float("nan"),
            }
        )
    return out


def _bootstrap_median_se(values: np.ndarray, rng: np.random.Generator, n_boot: int = 1000) -> float:
    vals = values[np.isfinite(values)]
    if len(vals) < 2:
        return float("nan")
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    meds = np.median(vals[idx], axis=1)
    return float(np.std(meds, ddof=1))


def _binom_se_pct(p_pct: float, n: int) -> float:
    p = p_pct / 100.0
    return float(100.0 * np.sqrt(max(p * (1.0 - p), 0.0) / max(n, 1)))


def load_dubach_panel(data_dir: Path) -> pd.DataFrame:
    """Load and merge Dubach (2026) 600-market quote, metadata, and trade panels.

    Constructs piecewise-uniform 10-level ask ladders on an exact 1c tick grid
    (rounding derived best_ask to nearest $0.01 tick so integer-tick band membership
    never leaks level 6 into D_5).
    """
    d_dir = data_dir / "dubach_2026"
    panel = pd.read_parquet(d_dir / "panel.parquet")
    meta = pd.read_parquet(d_dir / "panel_metadata.parquet")
    depth = pd.read_parquet(d_dir / "depth.parquet")
    spread = pd.read_parquet(d_dir / "spread.parquet")
    sf2 = pd.read_parquet(d_dir / "sf2_depth_profile.parquet")
    tm = pd.read_parquet(d_dir / "panel_trade_measures.parquet")

    dw = depth.pivot(index="market_id", columns="k", values=["mean_ask_depth", "mean_bid_depth"])
    dw.columns = [f"{a}_k{k}" for a, k in dw.columns]
    dw = dw.reset_index()

    amihud = tm[tm["measure"] == "amihud_illiquidity"][
        ["market_id", "amihud_ratio_of_means", "amihud_mean_of_ratios"]
    ].drop_duplicates("market_id")
    eff = tm[tm["measure"] == "effective_spread"][
        [
            "market_id",
            "half_spread_prob_dw",
            "half_spread_prob_ew",
            "eff_spread_bps_mid_dw",
            "eff_spread_bps_mid_ew",
            "dollar_volume",
        ]
    ].drop_duplicates("market_id")
    kyle = tm[tm["measure"] == "kyle_lambda"][
        ["market_id", "kyle_lambda_price", "kyle_lambda_logodds", "kyle_r2", "insufficient_buckets_flag"]
    ].drop_duplicates("market_id")

    df = (
        panel.merge(meta[["market_id", "question", "tags"]], on="market_id", how="left")
        .merge(spread, on="market_id", how="left")
        .merge(dw, on="market_id", how="left")
        .merge(sf2, on="market_id", how="left")
        .merge(amihud, on="market_id", how="left")
        .merge(eff, on="market_id", how="left")
        .merge(kyle, on="market_id", how="left")
    )
    # Merge all four realized-spread / price-impact lags (15s, 30s, 60s, 300s)
    for lag in (15, 30, 60, 300):
        rs = tm[(tm["measure"] == "realized_spread") & (tm["lag_sec"] == lag)][
            ["market_id", "price_impact_prob_dw", "realized_half_spread_dw"]
        ].drop_duplicates("market_id")
        rs = rs.rename(
            columns={
                "price_impact_prob_dw": f"price_impact_{lag}s_dw",
                "realized_half_spread_dw": f"realized_hs_{lag}s_dw",
            }
        )
        df = df.merge(rs, on="market_id", how="left")
    df["price_impact_prob_dw"] = df["price_impact_60s_dw"]

    df["category"] = df["tags"].apply(_classify_category)

    # Derived quoted spread in USD (clipped to >= 1 tick and <= 0.98)
    raw_spread = df["mean_mid"] * df["median_spread_bps"] / 10000.0
    df["spread_usd"] = np.clip(raw_spread, TICK, 0.98)
    # Snap best_ask to exact 1c CLOB tick grid (eliminates float boundary leak at 0.94..0.95)
    best_ask_raw = np.clip(df["mean_mid"] + 0.5 * df["spread_usd"], 0.01, 0.99)
    df["best_ask"] = np.clip(np.rint(best_ask_raw * 100.0) / 100.0, 0.01, 0.99)
    df["best_bid"] = np.clip(np.rint((df["mean_mid"] - 0.5 * df["spread_usd"]) * 100.0) / 100.0, 0.01, 0.98)
    # Keep tick-consistent implied mid & spread for expected-loss calculation
    df["mid_eff"] = np.minimum(df["mean_mid"], df["best_ask"] - 0.5 * TICK)

    valid = df[
        (df["mean_ask_depth_k1"] > 0)
        & (df["mean_ask_depth_k5"] > 0)
        & (df["mean_ask_depth_k10"] > 0)
        & df["mean_mid"].notna()
        & (df["mean_mid"] > 0.0)
        & (df["mean_mid"] < 1.0)
    ].copy().reset_index(drop=True)

    # Window-averaged top-k-level ask depths (explicitly named D_1, D_5, D_10)
    valid["ask_k1"] = valid["mean_ask_depth_k1"].astype(float)
    valid["ask_k5"] = np.maximum(valid["ask_k1"], valid["mean_ask_depth_k5"].astype(float))
    valid["ask_k10"] = np.maximum(valid["ask_k5"], valid["mean_ask_depth_k10"].astype(float))
    valid["D_1"] = valid["ask_k1"]
    valid["D_5"] = valid["ask_k5"]
    valid["D_10"] = valid["ask_k10"]
    valid["touch_share_5"] = valid["ask_k1"] / valid["ask_k5"]
    valid["touch_share_10"] = valid["ask_k1"] / valid["ask_k10"]
    valid["outer_ratio_10_5"] = valid["ask_k10"] / valid["ask_k5"]

    # Reconstruct 10-level piecewise-uniform resting ask ladder on exact 1c ticks
    n = len(valid)
    k_levels = 10
    a1 = valid["best_ask"].to_numpy(dtype=float)
    m0 = valid["mid_eff"].to_numpy(dtype=float)
    ask_prices = np.round(np.minimum(0.99, a1[:, None] + np.arange(k_levels)[None, :] * TICK), 2)
    ask_sizes = np.zeros((n, k_levels), dtype=float)
    ask_sizes[:, 0] = valid["ask_k1"].to_numpy()
    rem_2_5 = (valid["ask_k5"] - valid["ask_k1"]).to_numpy() / 4.0
    rem_6_10 = (valid["ask_k10"] - valid["ask_k5"]).to_numpy() / 5.0
    ask_sizes[:, 1:5] = rem_2_5[:, None]
    ask_sizes[:, 5:10] = rem_6_10[:, None]
    dup = np.concatenate(
        [np.zeros((n, 1), dtype=bool), ask_prices[:, 1:] <= ask_prices[:, :-1] + 1e-12],
        axis=1,
    )
    ask_sizes[dup] = 0.0

    # Exact integer-tick band depths & move costs via verified vectorized engine
    for delta, label in ((0.01, "01"), (0.05, "05"), (0.10, "10")):
        q_b, u_b = band_depth_vectorized(ask_prices, ask_sizes, delta)
        valid[f"L_{label}"] = q_b
        valid[f"L_usd_{label}"] = u_b
    q_mid, u_mid = band_depth_vectorized(
        ask_prices, ask_sizes, 0.05, anchor_prices=valid["mean_mid"].to_numpy(dtype=float), inclusive_upper=True
    )
    valid["L_mid_05"] = q_mid
    valid["L_mid_usd_05"] = u_mid

    for dp, label in ((0.01, "1c"), (0.02, "2c"), (0.05, "5c"), (0.10, "10c")):
        q_req, c_tot, c_exc, e_loss = move_cost_vectorized(ask_prices, ask_sizes, m0, dp)
        valid[f"Q_req_{label}"] = q_req
        valid[f"C_total_{label}"] = c_tot
        valid[f"C_excess_{label}"] = c_exc
        valid[f"E_loss_{label}"] = e_loss

    # Displayed-price midpoint attack costs & regime indicators (Issue 5)
    disp = displayed_price_mid1c_attack(
        valid["C_total_1c"].to_numpy(),
        valid["C_total_2c"].to_numpy(),
        valid["spread_usd"].to_numpy(),
    )
    for k_d, v_d in disp.items():
        valid[k_d] = v_d

    for q_sz, label in ((1000.0, "1k"), (10000.0, "10k")):
        can_f, vwap, slip, mmove = fixed_size_slippage_vectorized(ask_prices, ask_sizes, q_sz)
        valid[f"fit_{label}"] = can_f
        valid[f"S_{label}_cents"] = slip * 100.0
        valid[f"dp_{label}_cents"] = mmove * 100.0

    for bud, label in ((3500.0, "3500"), (25000.0, "25000")):
        bdp, bsh = budget_move_vectorized(ask_prices, ask_sizes, bud)
        valid[f"move_B{label}_cents"] = bdp * 100.0

    # Equal-depth LMSR foil strictly on valid domain a1 + max(0.05, dp) < 1.0 (no silent clipping!)
    b_eq = lmsr_equal_depth_b(valid["D_5"].to_numpy(), a1, 0.05)
    valid["lmsr_b_eq"] = b_eq
    valid["C_lmsr_1c"] = lmsr_move_cost(a1, 0.01, b_eq)
    valid["C_lmsr_5c"] = lmsr_move_cost(a1, 0.05, b_eq)
    valid["C_lmsr_10c"] = lmsr_move_cost(a1, 0.10, b_eq)
    valid["E_loss_lmsr_5c"] = lmsr_expected_loss(a1, 0.05, b_eq)
    valid["ratio_1c_clob_over_lmsr"] = valid["C_total_1c"] / valid["C_lmsr_1c"]

    # Price-level buckets (5 granular buckets + 3 coarse strata)
    valid["price_stratum"] = np.where(
        valid["mean_mid"] < 0.10,
        "Longshot (p<0.10)",
        np.where(valid["mean_mid"] <= 0.90, "Intermediate (0.10<=p<=0.90)", "Favorite (p>0.90)"),
    )
    valid["price_bucket"] = pd.cut(
        valid["mean_mid"],
        bins=[0.0, 0.10, 0.25, 0.75, 0.90, 1.0],
        labels=[
            "Longshot (<0.10)",
            "Low-inter [0.10,0.25)",
            "Mid-market [0.25,0.75]",
            "High-inter (0.75,0.90]",
            "Favorite (>0.90)",
        ],
        include_lowest=True,
    )
    return valid


def extract_calibration_moments(df: pd.DataFrame, kurg_dir: Path) -> Dict[str, Any]:
    """Compute empirical summary moments from Dubach (2026) and Kurg (2026)."""
    inter = df[df["mean_mid"].between(0.10, 0.90)].copy()
    rand = inter[inter["stratum"] == "random"]
    top = inter[inter["stratum"] == "top"]
    deep5k = inter[inter["D_5"] >= 5000.0]
    deep50k = inter[inter["D_5"] >= 50000.0]

    kurg_nov = json.loads((kurg_dir / "book-read-2026-11-11.json").read_text())
    kurg_desk = json.loads((kurg_dir / "book-read-2026-11-11-desk-measures.json").read_text())
    kurg_sum = json.loads((kurg_dir / "realized-cost-summary.json").read_text())

    valid_lmsr = inter[inter["ratio_1c_clob_over_lmsr"].notna()]

    return {
        "n_dubach_total": int(len(df)),
        "n_dubach_inter": int(len(inter)),
        "n_dubach_random_inter": int(len(rand)),
        "n_dubach_top_inter": int(len(top)),
        "n_dubach_deep5k": int(len(deep5k)),
        "n_dubach_deep50k": int(len(deep50k)),
        "n_last_trade_regime_inter": int(inter["is_last_trade_regime"].sum()),
        "pct_last_trade_regime_inter": float(100.0 * inter["is_last_trade_regime"].mean()),
        "n_wide_mid_regime_inter": int(inter["is_wide_mid_regime"].sum()),
        "touch_share_5_med_all": float(inter["touch_share_5"].median()),
        "touch_share_5_p10_all": float(inter["touch_share_5"].quantile(0.10)),
        "touch_share_5_p05_all": float(inter["touch_share_5"].quantile(0.05)),
        "touch_share_5_iqr_all": float(inter["touch_share_5"].quantile(0.75) - inter["touch_share_5"].quantile(0.25)),
        "touch_share_5_med_random": float(rand["touch_share_5"].median()),
        "touch_share_5_med_top": float(top["touch_share_5"].median()),
        "touch_share_5_med_deep50k": float(deep50k["touch_share_5"].median()),
        "outer_ratio_10_5_all": float(inter["outer_ratio_10_5"].median()),
        "outer_ratio_10_5_random": float(rand["outer_ratio_10_5"].median()),
        "outer_ratio_10_5_top": float(top["outer_ratio_10_5"].median()),
        "book_ratio_1c_clob_over_lmsr_med": float(valid_lmsr["ratio_1c_clob_over_lmsr"].median()),
        "book_ratio_1c_clob_over_lmsr_pct_gt1": float(100.0 * (valid_lmsr["ratio_1c_clob_over_lmsr"] > 1.0).mean()),
        "spread_med_random_usd": float(rand["spread_usd"].median()),
        "spread_med_top_usd": float(top["spread_usd"].median()),
        "D5_med_all": float(inter["D_5"].median()),
        "D5_med_random": float(rand["D_5"].median()),
        "D5_med_top": float(top["D_5"].median()),
        "D5_p90_all": float(inter["D_5"].quantile(0.90)),
        "D5_p95_all": float(inter["D_5"].quantile(0.95)),
        "D5_max_all": float(inter["D_5"].max()),
        "median_eloss_to_gross_5c": float((inter["E_loss_5c"] / inter["C_total_5c"]).median()),
        "median_eloss_to_gross_1c": float((inter["E_loss_1c"] / inter["C_total_1c"]).median()),
        "corr_lnD5_lnV28d": float(np.corrcoef(np.log(inter["D_5"]), np.log(inter["volume_usd"]))[0, 1]),
        "kurg_busiest_books": int(kurg_nov["busiest"]["books"]),
        "kurg_random_books": int(kurg_nov["random"]["books"]),
        "kurg_busiest_move5_med": float(kurg_nov["busiest"]["move5"]["median"]),
        "kurg_busiest_move5_p10": float(kurg_nov["busiest"]["move5"]["p10"]),
        "kurg_busiest_move5_p90": float(kurg_nov["busiest"]["move5"]["p90"]),
        "kurg_random_move5_med": float(kurg_nov["random"]["move5"]["median"]),
        "kurg_random_move5_p10": float(kurg_nov["random"]["move5"]["p10"]),
        "kurg_random_move5_p90": float(kurg_nov["random"]["move5"]["p90"]),
        "kurg_busiest_slip10k_med_cents": float(kurg_nov["busiest"]["sizes"]["10000-full"]["median"]),
        "kurg_random_slip10k_med_cents": float(kurg_nov["random"]["sizes"]["10000-full"]["median"]),
        "kurg_busiest_fit10k_pct": float(kurg_nov["busiest"]["sizes"]["10000-full"]["share"]),
        "kurg_random_fit10k_pct": float(kurg_nov["random"]["sizes"]["10000-full"]["share"]),
        "kurg_politics_move5_med": float(kurg_desk["busiest"]["categories"]["politics"]["move5Median"]),
        "kurg_sports_move5_med": float(kurg_desk["busiest"]["categories"]["sports"]["move5Median"]),
        "kurg_crypto_move5_med": float(kurg_desk["busiest"]["categories"]["crypto"]["move5Median"]),
        "kurg_sameday_orders": int(kurg_sum["same_day_check_2026_11_11"]["orders"]),
        "kurg_sameday_walked_pct": float(kurg_sum["same_day_check_2026_11_11"]["walked_share"]),
        "kurg_sameday_cost_mean_cents": float(kurg_sum["same_day_check_2026_11_11"]["cost_mean"]),
        "kurg_sameday_cost_p50_cents": float(kurg_sum["same_day_check_2026_11_11"]["cost_p50"]),
        "kurg_sameday_cost_p90_cents": float(kurg_sum["same_day_check_2026_11_11"]["cost_p90"]),
    }


def _five_fold_cv_ols(y: np.ndarray, X: np.ndarray, folds: np.ndarray) -> Tuple[float, float]:
    """Return 5-fold out-of-sample R^2 and RMSE for OLS."""
    preds = np.empty_like(y)
    for f in range(5):
        tr, te = folds != f, folds == f
        beta = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        preds[te] = X[te] @ beta
    r2_oos = float(1.0 - np.sum((y - preds) ** 2) / np.sum((y - y.mean()) ** 2))
    rmse = float(np.sqrt(np.mean((y - preds) ** 2)))
    return r2_oos, rmse


def simulate_tick_gap_bias(seed: int = 42, n_books: int = 5000) -> pd.DataFrame:
    """Quantify overstatement bias of top-k-level depth D_k vs true band depth L_delta under tick gaps.

    Simulates sparse 1c-tick ask ladders at a1 = 0.50 where each tick above a1 is
    populated independently with Bernoulli probability q_occ in {1.0, 0.8, 0.5, 0.3}
    and level sizes follow identical Gamma(1, 1) draws across occupancy rates.
    """
    rng = np.random.default_rng(seed)
    max_ticks = 45
    base_sizes = rng.gamma(shape=1.0, scale=100.0, size=(n_books, max_ticks))
    base_u = rng.random(size=(n_books, max_ticks))
    rows: List[Dict[str, Any]] = []
    a1 = 0.50
    for q_occ in (1.0, 0.8, 0.5, 0.3):
        occ = base_u < q_occ
        occ[:, 0] = True  # best ask is always populated
        d5_ratios, c5_ratios, d10_ratios, c1_ratios = [], [], [], []
        for i in range(n_books):
            idx = np.flatnonzero(occ[i])
            if len(idx) < 10:
                continue
            prices = a1 + idx * TICK
            sizes = base_sizes[i, idx]
            # True band depths (prices strictly < a1 + delta)
            true_L05 = float(np.sum(sizes[idx < 5]))
            true_C05 = float(np.sum(prices[idx < 5] * sizes[idx < 5]))
            true_L10 = float(np.sum(sizes[idx < 10]))
            true_C01 = float(a1 * sizes[0])
            # Reconstructed from top-1, top-5, top-10 level totals placed on contiguous 1c ticks
            D1 = float(sizes[0])
            D5 = float(np.sum(sizes[:5]))
            D10 = float(np.sum(sizes[:10]))
            recon_C01 = a1 * D1
            recon_C05 = a1 * D1 + (a1 + 0.025) * (D5 - D1)
            d5_ratios.append(D5 / true_L05)
            c5_ratios.append(recon_C05 / true_C05)
            d10_ratios.append(D10 / true_L10)
            c1_ratios.append(recon_C01 / true_C01)
        rows.append(
            {
                "tick_occupancy_pct": float(100.0 * q_occ),
                "D5_over_true_L05_med": float(np.median(d5_ratios)),
                "C5_recon_over_true_med": float(np.median(c5_ratios)),
                "D10_over_true_L10_med": float(np.median(d10_ratios)),
                "C1_recon_over_true_med": float(np.median(c1_ratios)),
            }
        )
    return pd.DataFrame(rows)


def run_dubach_empirical_tables(df: pd.DataFrame, seed: int = 42) -> Dict[str, pd.DataFrame]:
    """Produce all revised empirical tables with honest inference and full-sample diagnostics."""
    rng = np.random.default_rng(seed)
    inter = df[df["mean_mid"].between(0.10, 0.90)].copy().reset_index(drop=True)
    inter["decile"] = pd.qcut(inter["D_5"], 10, labels=[f"D{i}" for i in range(1, 11)])

    # 1. Depth-decile nonparametric summary (Table 2 Panel A)
    dec_rows: List[Dict[str, Any]] = []
    for dec, g in inter.groupby("decile", observed=True):
        s1k_all = g.loc[g["fit_1k"], "S_1k_cents"].to_numpy()
        s10k_all = g.loc[g["fit_10k"], "S_10k_cents"].to_numpy()
        rat = g["ratio_1c_clob_over_lmsr"].dropna().to_numpy()
        pct_c5_3500 = float(100.0 * (g["C_total_5c"] <= 3500.0).mean())
        dec_rows.append(
            {
                "decile": str(dec),
                "n_markets": int(len(g)),
                "D5_med": float(g["D_5"].median()),
                "L05_med": float(g["D_5"].median()),  # alias for plotting convenience
                "L05_usd_med": float(g["L_usd_05"].median()),
                "C_1c_med": float(g["C_total_1c"].median()),
                "C_1c_se": _bootstrap_median_se(g["C_total_1c"].to_numpy(), rng),
                "C_2c_mid1c_med": float(g["C_total_2c"].median()),
                "C_5c_med": float(g["C_total_5c"].median()),
                "C_5c_se": _bootstrap_median_se(g["C_total_5c"].to_numpy(), rng),
                "E_loss_5c_med": float(g["E_loss_5c"].median()),
                "C_10c_med": float(g["C_total_10c"].median()),
                "C_lmsr_1c_med": float(g["C_lmsr_1c"].median()),
                "C_lmsr_5c_med": float(g["C_lmsr_5c"].median()),
                "ratio_1c_clob_lmsr_med": float(np.median(rat)) if len(rat) > 0 else np.nan,
                "fit_1k_pct": float(100.0 * g["fit_1k"].mean()),
                "n_fit_1k": int(len(s1k_all)),
                "S_1k_med_cents": float(np.median(s1k_all)) if len(s1k_all) > 0 else np.nan,
                "fit_10k_pct": float(100.0 * g["fit_10k"].mean()),
                "n_fit_10k": int(len(s10k_all)),
                "S_10k_med_cents": float(np.median(s10k_all)) if len(s10k_all) > 0 else np.nan,
                "touch_share_5_med": float(g["touch_share_5"].median()),
                "pct_C5c_le_3500": pct_c5_3500,
                "se_pct_C5c_le_3500": _binom_se_pct(pct_c5_3500, len(g)),
                "pct_Eloss5c_le_3500": float(100.0 * (g["E_loss_5c"] <= 3500.0).mean()),
                "pct_C5c_le_25000": float(100.0 * (g["C_total_5c"] <= 25000.0).mean()),
            }
        )
    deciles_df = pd.DataFrame(dec_rows)

    # 2. Main log-log scaling regressions with HC3 (primary), CR2, and Webb WCB (Table 2 Panel B)
    reg_rows: List[Dict[str, Any]] = []
    ctrl_full = np.column_stack(
        [
            (inter["stratum"] == "top").astype(float).to_numpy(),
            np.log(inter["best_ask"].to_numpy()),
            (inter["mean_mid"] * (1.0 - inter["mean_mid"])).to_numpy(),
        ]
    )

    def _add_reg(
        name: str,
        sub: pd.DataFrame,
        x_vals: np.ndarray,
        y_vals: np.ndarray,
        extra: np.ndarray | None,
        h0_bench: float,
        s_off: int,
        note: str = "",
    ) -> None:
        out = _ols_with_se(
            x_vals,
            y_vals,
            clusters=sub["category"].to_numpy(),
            extra_x=extra,
            h0_bench=h0_bench,
            seed=seed + s_off,
        )
        out["spec"] = name
        out["h0_bench"] = h0_bench
        out["note"] = note
        reg_rows.append(out)

    # Primal C_total(1c) — unconditional, controlled (stratum + ln a1 + p(1-p)), random-only, top-only
    _add_reg("Primal: ln C_total(1c) vs ln D_5 (unconditional)", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["C_total_1c"].to_numpy()), None, 1.0, 1, "Pooled composition")
    _add_reg("Primal: ln C_total(1c) vs ln D_5 (+ stratum, ln a1, p(1-p))", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["C_total_1c"].to_numpy()), ctrl_full, 1.0, 2, "Controlled")
    sub_r = inter[inter["stratum"] == "random"]
    _add_reg("Primal: ln C_total(1c) vs ln D_5 (random stratum)", sub_r, np.log(sub_r["D_5"].to_numpy()), np.log(sub_r["C_total_1c"].to_numpy()), None, 1.0, 3, "Random only")
    sub_t = inter[inter["stratum"] == "top"]
    _add_reg("Primal: ln C_total(1c) vs ln D_5 (top stratum)", sub_t, np.log(sub_t["D_5"].to_numpy()), np.log(sub_t["C_total_1c"].to_numpy()), None, 1.0, 4, "Top only")

    # Primal C_total(5c) & C_total(10c) & E[Loss](5c)
    _add_reg("Primal: ln C_total(5c) vs ln D_5 (identity; uncond.)", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["C_total_5c"].to_numpy()), None, 1.0, 5, "C_5c = a_bar * D_5")
    _add_reg("Primal: ln C_total(5c) vs ln D_5 (+ ln a1)", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["C_total_5c"].to_numpy()), np.log(inter["best_ask"].to_numpy())[:, None], 1.0, 6, "Identity check")
    _add_reg("Primal: ln C_total(10c) vs ln D_5 (unconditional)", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["C_total_10c"].to_numpy()), None, 1.0, 7, "")
    _add_reg("Primal: ln E[Loss](5c) vs ln D_5 (unconditional)", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["E_loss_5c"].to_numpy()), None, 1.0, 8, "Eq. 3 loss")

    # Dual displayed slippage: BOTH conditional S > 0 AND uncensored ln(S + 0.05c) on ALL fillable books
    s1k_pos = inter[inter["fit_1k"] & (inter["S_1k_cents"] > 0)].copy()
    s1k_all = inter[inter["fit_1k"]].copy()
    s10k_pos = inter[inter["fit_10k"] & (inter["S_10k_cents"] > 0)].copy()
    s10k_all = inter[inter["fit_10k"]].copy()
    _add_reg("Dual: ln S(1k) vs ln D_5 (S>0 conditional)", s1k_pos, np.log(s1k_pos["D_5"].to_numpy()), np.log(s1k_pos["S_1k_cents"].to_numpy()), None, -1.0, 9, f"Drops {len(s1k_all)-len(s1k_pos)} S=0")
    _add_reg("Dual: ln(S(1k)+0.05c) vs ln D_5 (all fillable)", s1k_all, np.log(s1k_all["D_5"].to_numpy()), np.log(s1k_all["S_1k_cents"].to_numpy() + 0.05), None, -1.0, 10, f"Includes {len(s1k_all)-len(s1k_pos)} S=0")
    _add_reg("Dual: ln S(10k) vs ln D_5 (S>0 conditional)", s10k_pos, np.log(s10k_pos["D_5"].to_numpy()), np.log(s10k_pos["S_10k_cents"].to_numpy()), None, -1.0, 11, f"Drops {len(s10k_all)-len(s10k_pos)} S=0")
    _add_reg("Dual: ln(S(10k)+0.05c) vs ln D_5 (all fillable)", s10k_all, np.log(s10k_all["D_5"].to_numpy()), np.log(s10k_all["S_10k_cents"].to_numpy() + 0.05), None, -1.0, 12, f"Includes {len(s10k_all)-len(s10k_pos)} S=0")

    # Independent untruncated on-chain execution cost: effective spread (bps, n=507, 0% truncated!)
    s_eff = inter[inter["eff_spread_bps_mid_dw"].notna() & (inter["eff_spread_bps_mid_dw"] > 0)].copy()
    ctrl_eff = np.column_stack(
        [
            (s_eff["stratum"] == "top").astype(float).to_numpy(),
            np.log((s_eff["mean_mid"] * (1.0 - s_eff["mean_mid"])).to_numpy()),
        ]
    )
    _add_reg("On-chain: ln EffSpread(bps, dw) vs ln D_5 (untrunc.)", s_eff, np.log(s_eff["D_5"].to_numpy()), np.log(s_eff["eff_spread_bps_mid_dw"].to_numpy()), None, 0.0, 13, "100% positive")
    _add_reg("On-chain: ln EffSpread(bps, dw) vs ln D_5 (+ ctrl)", s_eff, np.log(s_eff["D_5"].to_numpy()), np.log(s_eff["eff_spread_bps_mid_dw"].to_numpy()), ctrl_eff, 0.0, 14, "+ stratum, p(1-p)")
    _add_reg("On-chain: ln EffSpread(bps, ew) vs ln D_5 (untrunc.)", s_eff, np.log(s_eff["D_5"].to_numpy()), np.log(s_eff["eff_spread_bps_mid_ew"].to_numpy()), None, 0.0, 15, "100% positive")

    regs_df = pd.DataFrame(reg_rows)

    # Also record uncensored Spearman correlations for S(1k), S(10k), Amihud, EffSpread
    sp_s1k, p_s1k = stats.spearmanr(s1k_all["D_5"], s1k_all["S_1k_cents"])
    sp_s10k, p_s10k = stats.spearmanr(s10k_all["D_5"], s10k_all["S_10k_cents"])
    slip_summary_df = pd.DataFrame(
        [
            {
                "order_size": "1k",
                "n_fillable": int(len(s1k_all)),
                "n_S_pos": int(len(s1k_pos)),
                "n_S_zero": int(len(s1k_all) - len(s1k_pos)),
                "spearman_all_fillable": float(sp_s1k),
                "spearman_p": float(p_s1k),
            },
            {
                "order_size": "10k",
                "n_fillable": int(len(s10k_all)),
                "n_S_pos": int(len(s10k_pos)),
                "n_S_zero": int(len(s10k_all) - len(s10k_pos)),
                "spearman_all_fillable": float(sp_s10k),
                "spearman_p": float(p_s10k),
            },
        ]
    )

    # 3. Full-sample Kyle's lambda & signed price-impact audit (Issue 1)
    kyle_rows: List[Dict[str, Any]] = []
    lam_nn = inter[inter["kyle_lambda_price"].notna()].copy()
    lam_pos = lam_nn[lam_nn["kyle_lambda_price"] > 0].copy()
    lam_neg = lam_nn[lam_nn["kyle_lambda_price"] < 0].copy()
    lam_zero = lam_nn[lam_nn["kyle_lambda_price"] == 0].copy()
    sp_lam, p_lam = stats.spearmanr(np.log(lam_nn["D_5"]), lam_nn["kyle_lambda_price"])
    scale_lam = float(np.median(np.abs(lam_nn.loc[lam_nn["kyle_lambda_price"] != 0, "kyle_lambda_price"])))
    y_asinh = np.arcsinh(lam_nn["kyle_lambda_price"].to_numpy() / scale_lam)
    r_asinh = _ols_with_se(np.log(lam_nn["D_5"].to_numpy()), y_asinh, clusters=lam_nn["category"].to_numpy(), h0_bench=0.0, seed=seed + 21)
    r_pos = _ols_with_se(np.log(lam_pos["D_5"].to_numpy()), np.log(lam_pos["kyle_lambda_price"].to_numpy()), clusters=lam_pos["category"].to_numpy(), h0_bench=-1.0, seed=seed + 22)
    r_neg = _ols_with_se(np.log(lam_neg["D_5"].to_numpy()), np.log(np.abs(lam_neg["kyle_lambda_price"].to_numpy())), clusters=lam_neg["category"].to_numpy(), h0_bench=-1.0, seed=seed + 23)

    kyle_rows.append(
        {
            "test": "Kyle lambda: all non-null (Spearman)",
            "n": int(len(lam_nn)),
            "n_pos": int(len(lam_pos)),
            "n_neg": int(len(lam_neg)),
            "n_zero": int(len(lam_zero)),
            "estimate": float(sp_lam),
            "se_hc3": float("nan"),
            "p_hc3_or_rank": float(p_lam),
            "p_wcb_zero": float("nan"),
            "r2": float("nan"),
            "med_lnD5": float(np.log(lam_nn["D_5"]).median()),
        }
    )
    kyle_rows.append(
        {
            "test": "Kyle lambda: all non-null (asinh OLS)",
            "n": r_asinh["n"],
            "n_pos": int(len(lam_pos)),
            "n_neg": int(len(lam_neg)),
            "n_zero": int(len(lam_zero)),
            "estimate": r_asinh["slope"],
            "se_hc3": r_asinh["se_hc3"],
            "p_hc3_or_rank": r_asinh["p_hc3_zero"],
            "p_wcb_zero": r_asinh["p_wcb_zero"],
            "r2": r_asinh["r2"],
            "med_lnD5": float(np.log(lam_nn["D_5"]).median()),
        }
    )
    kyle_rows.append(
        {
            "test": "Kyle lambda: positive only (ln lambda > 0)",
            "n": r_pos["n"],
            "n_pos": int(len(lam_pos)),
            "n_neg": 0,
            "n_zero": 0,
            "estimate": r_pos["slope"],
            "se_hc3": r_pos["se_hc3"],
            "p_hc3_or_rank": r_pos["p_hc3_zero"],
            "p_wcb_zero": r_pos["p_wcb_zero"],
            "r2": r_pos["r2"],
            "med_lnD5": float(np.log(lam_pos["D_5"]).median()),
        }
    )
    kyle_rows.append(
        {
            "test": "Kyle lambda: NEGATIVE PLACEBO (ln |lambda|, lambda < 0)",
            "n": r_neg["n"],
            "n_pos": 0,
            "n_neg": int(len(lam_neg)),
            "n_zero": 0,
            "estimate": r_neg["slope"],
            "se_hc3": r_neg["se_hc3"],
            "p_hc3_or_rank": r_neg["p_hc3_zero"],
            "p_wcb_zero": r_neg["p_wcb_zero"],
            "r2": r_neg["r2"],
            "med_lnD5": float(np.log(lam_neg["D_5"]).median()),
        }
    )
    kyle_rows.append(
        {
            "test": "Kyle lambda: exact zeros (truncated deep tail)",
            "n": int(len(lam_zero)),
            "n_pos": 0,
            "n_neg": 0,
            "n_zero": int(len(lam_zero)),
            "estimate": 0.0,
            "se_hc3": float("nan"),
            "p_hc3_or_rank": float("nan"),
            "p_wcb_zero": float("nan"),
            "r2": float("nan"),
            "med_lnD5": float(np.log(lam_zero["D_5"]).median()),
        }
    )
    # Signed realized price impact across all 4 lags (15s, 30s, 60s, 300s)
    for lag in (15, 30, 60, 300):
        col = f"price_impact_{lag}s_dw"
        s_all = inter[inter[col].notna()]
        sp_i, p_i = stats.spearmanr(np.log(s_all["D_5"]), s_all[col])
        kyle_rows.append(
            {
                "test": f"Price impact {lag}s: all non-null (Spearman)",
                "n": int(len(s_all)),
                "n_pos": int((s_all[col] > 0).sum()),
                "n_neg": int((s_all[col] < 0).sum()),
                "n_zero": int((s_all[col] == 0).sum()),
                "estimate": float(sp_i),
                "se_hc3": float("nan"),
                "p_hc3_or_rank": float(p_i),
                "p_wcb_zero": float("nan"),
                "r2": float("nan"),
                "med_lnD5": float(np.log(s_all["D_5"]).median()),
            }
        )
    kyle_audit_df = pd.DataFrame(kyle_rows)

    # 4. Honest Goyenko-Holden-Trzcinka Depth vs Volume Horse Race (Issue 2 & Issue 9)
    hr_rows: List[Dict[str, Any]] = []
    # (a) Untruncated log-linear outcomes with 5-fold OOS CV
    for ycol, label, trunc_note in [
        ("eff_spread_bps_mid_dw", "On-chain Eff. Spread (bps, dw)", "Untruncated (100% > 0)"),
        ("eff_spread_bps_mid_ew", "On-chain Eff. Spread (bps, ew)", "Untruncated (100% > 0)"),
        ("kyle_lambda_price", "Positive Kyle lambda (>0 only)", "Outcome-selected; V in denom."),
        ("price_impact_60s_dw", "Positive 60s Impact (>0 only)", "Outcome-selected"),
        ("amihud_ratio_of_means", "Positive Amihud (>0 only)", "Drops 159 zeros; V in denom."),
    ]:
        sub = inter[(inter[ycol] > 0) & (inter["volume_usd"] > 0) & (inter["D_5"] > 0)].copy().reset_index(drop=True)
        y = np.log(sub[ycol].to_numpy(dtype=float))
        xD = np.log(sub["D_5"].to_numpy(dtype=float))
        xV = np.log(sub["volume_usd"].to_numpy(dtype=float))
        pvar = np.log((sub["mean_mid"] * (1.0 - sub["mean_mid"])).to_numpy(dtype=float))
        st_top = (sub["stratum"] == "top").astype(float).to_numpy()

        XD = sm.add_constant(xD)
        XV = sm.add_constant(xV)
        XB = sm.add_constant(np.column_stack([xD, xV]))
        XC = sm.add_constant(np.column_stack([xD, xV, pvar, st_top]))

        rD = sm.OLS(y, XD).fit(cov_type="HC3")
        rV = sm.OLS(y, XV).fit(cov_type="HC3")
        rB = sm.OLS(y, XB).fit(cov_type="HC3")
        rC = sm.OLS(y, XC).fit(cov_type="HC3")

        folds = np.random.default_rng(seed).permutation(len(sub)) % 5
        oos_D, rmse_D = _five_fold_cv_ols(y, XD, folds)
        oos_V, rmse_V = _five_fold_cv_ols(y, XV, folds)
        oos_B, rmse_B = _five_fold_cv_ols(y, XB, folds)

        hr_rows.append(
            {
                "outcome": label,
                "sample_note": trunc_note,
                "n": int(len(sub)),
                "r2_depth": float(rD.rsquared),
                "r2_vol": float(rV.rsquared),
                "r2_both": float(rB.rsquared),
                "oos_r2_depth": oos_D,
                "oos_r2_vol": oos_V,
                "oos_r2_both": oos_B,
                "b_depth_joint": float(rB.params[1]),
                "se_depth_joint": float(rB.bse[1]),
                "b_vol_joint": float(rB.params[2]),
                "se_vol_joint": float(rB.bse[2]),
                "b_depth_ctrl": float(rC.params[1]),
                "se_depth_ctrl": float(rC.bse[1]),
                "b_vol_ctrl": float(rC.params[2]),
                "se_vol_ctrl": float(rC.bse[2]),
            }
        )

    # (b) Full-sample untruncated Amihud (n=475, incl. 159 deep zeros): Spearman + hurdle P(Amihud > 0)
    s_ami = inter[inter["amihud_ratio_of_means"].notna() & (inter["volume_usd"] > 0)].copy().reset_index(drop=True)
    sp_ami_D, _ = stats.spearmanr(s_ami["D_5"], s_ami["amihud_ratio_of_means"])
    sp_ami_V, _ = stats.spearmanr(s_ami["volume_usd"], s_ami["amihud_ratio_of_means"])
    y_hurdle = (s_ami["amihud_ratio_of_means"] > 0).astype(float).to_numpy()
    xD_a = np.log(s_ami["D_5"].to_numpy())
    xV_a = np.log(s_ami["volume_usd"].to_numpy())
    pvar_a = np.log((s_ami["mean_mid"] * (1.0 - s_ami["mean_mid"])).to_numpy())
    st_a = (s_ami["stratum"] == "top").astype(float).to_numpy()
    folds_a = np.random.default_rng(seed).permutation(len(s_ami)) % 5
    rD_h = sm.OLS(y_hurdle, sm.add_constant(xD_a)).fit(cov_type="HC3")
    rV_h = sm.OLS(y_hurdle, sm.add_constant(xV_a)).fit(cov_type="HC3")
    rB_h = sm.OLS(y_hurdle, sm.add_constant(np.column_stack([xD_a, xV_a]))).fit(cov_type="HC3")
    rC_h = sm.OLS(y_hurdle, sm.add_constant(np.column_stack([xD_a, xV_a, pvar_a, st_a]))).fit(cov_type="HC3")
    oos_Dh, _ = _five_fold_cv_ols(y_hurdle, sm.add_constant(xD_a), folds_a)
    oos_Vh, _ = _five_fold_cv_ols(y_hurdle, sm.add_constant(xV_a), folds_a)
    oos_Bh, _ = _five_fold_cv_ols(y_hurdle, sm.add_constant(np.column_stack([xD_a, xV_a])), folds_a)
    hr_rows.append(
        {
            "outcome": "Full-sample Amihud Hurdle 1(Ami>0)",
            "sample_note": f"Untruncated (Sp D={sp_ami_D:.3f}, V={sp_ami_V:.3f})",
            "n": int(len(s_ami)),
            "r2_depth": float(rD_h.rsquared),
            "r2_vol": float(rV_h.rsquared),
            "r2_both": float(rB_h.rsquared),
            "oos_r2_depth": oos_Dh,
            "oos_r2_vol": oos_Vh,
            "oos_r2_both": oos_Bh,
            "b_depth_joint": float(rB_h.params[1]),
            "se_depth_joint": float(rB_h.bse[1]),
            "b_vol_joint": float(rB_h.params[2]),
            "se_vol_joint": float(rB_h.bse[2]),
            "b_depth_ctrl": float(rC_h.params[1]),
            "se_depth_ctrl": float(rC_h.bse[1]),
            "b_vol_ctrl": float(rC_h.params[2]),
            "se_vol_ctrl": float(rC_h.bse[2]),
        }
    )
    horserace_df = pd.DataFrame(hr_rows)

    # 5. Empirical threshold compliance (BOTH gross outlay AND Eq. 3 expected loss, with binomial SEs)
    comp_rows: List[Dict[str, Any]] = []
    for label, sub in [
        ("All intermediate (0.10<=p<=0.90)", inter),
        ("Random tail stratum", inter[inter["stratum"] == "random"]),
        ("Top-100 volume stratum", inter[inter["stratum"] == "top"]),
        ("Politics category (inter.)", inter[inter["category"] == "Politics"]),
        ("All quoted markets (incl. tails)", df),
    ]:
        n_s = len(sub)
        row: Dict[str, Any] = {
            "subset": label,
            "n_markets": int(n_s),
            "pct_last_trade_regime": float(100.0 * sub["is_last_trade_regime"].mean()),
            "pct_wide_mid_regime": float(100.0 * sub["is_wide_mid_regime"].mean()),
        }
        for dp_lbl in ("1c", "2c", "5c", "10c"):
            c = sub[f"C_total_{dp_lbl}"]
            e = sub[f"E_loss_{dp_lbl}"]
            p35 = float(100.0 * (c <= 3500.0).mean())
            p25 = float(100.0 * (c <= 25000.0).mean())
            pe35 = float(100.0 * (e <= 3500.0).mean())
            pe25 = float(100.0 * (e <= 25000.0).mean())
            row[f"med_C_{dp_lbl}"] = float(c.median())
            row[f"med_Eloss_{dp_lbl}"] = float(e.median())
            row[f"pct_{dp_lbl}_le_3500"] = p35
            row[f"se_{dp_lbl}_le_3500"] = _binom_se_pct(p35, n_s)
            row[f"pct_{dp_lbl}_le_25000"] = p25
            row[f"se_{dp_lbl}_le_25000"] = _binom_se_pct(p25, n_s)
            row[f"pct_eloss_{dp_lbl}_le_3500"] = pe35
            row[f"se_eloss_{dp_lbl}_le_3500"] = _binom_se_pct(pe35, n_s)
            row[f"pct_eloss_{dp_lbl}_le_25000"] = pe25
        comp_rows.append(row)
    compliance_df = pd.DataFrame(comp_rows)

    # 6. Depth-band sensitivity (Table 3 Panel C — NO redundant constant vulnerability column!)
    band_rows: List[Dict[str, Any]] = []
    for lbl, col in [
        ("Touch-only (D_1, k=1)", "D_1"),
        ("Baseline top-5 (D_5, k=5)", "D_5"),
        ("Wide top-10 (D_10, k=10)", "D_10"),
        ("Mid-anchored band (+-5c)", "L_mid_05"),
    ]:
        s = inter[(inter[col] > 0) & (inter["C_total_1c"] > 0) & (inter["C_total_5c"] > 0)]
        r1 = _ols_with_se(np.log(s[col].to_numpy()), np.log(s["C_total_1c"].to_numpy()), clusters=s["category"].to_numpy(), h0_bench=1.0, seed=seed + 31)
        r5 = _ols_with_se(np.log(s[col].to_numpy()), np.log(s["C_total_5c"].to_numpy()), clusters=s["category"].to_numpy(), h0_bench=1.0, seed=seed + 32)
        band_rows.append(
            {
                "variant": lbl,
                "n": r1["n"],
                "alpha_1c": r1["slope"],
                "alpha_1c_se_hc3": r1["se_hc3"],
                "alpha_1c_p_wcb1": r1["p_wcb_bench"],
                "alpha_5c": r5["slope"],
                "alpha_5c_se_hc3": r5["se_hc3"],
                "Lfit_1c_3500": float(np.exp((np.log(3500.0) - r1["intercept"]) / r1["slope"])),
                "Lfit_5c_3500": float(np.exp((np.log(3500.0) - r5["intercept"]) / r5["slope"])),
                "Lfit_5c_25000": float(np.exp((np.log(25000.0) - r5["intercept"]) / r5["slope"])),
            }
        )
    band_sens_df = pd.DataFrame(band_rows)

    # 7. Tick-gap overstatement bias simulation (Issue 6)
    tick_gap_df = simulate_tick_gap_bias(seed=seed)

    # 8. Out-of-sample realization check: books above vs below static $3,500 5c screen on independent on-chain metrics
    s_screen = inter[inter["eff_spread_bps_mid_dw"].notna() & (inter["eff_spread_bps_mid_dw"] > 0)].copy()
    s_screen["pass_5c_3500"] = s_screen["C_total_5c"] > 3500.0
    screen_rows = []
    for passed, grp in s_screen.groupby("pass_5c_3500"):
        ami_sub = grp["amihud_ratio_of_means"].dropna()
        screen_rows.append(
            {
                "screen_group": "Pass (C_5c > $3,500)" if passed else "Fail (C_5c <= $3,500)",
                "n": int(len(grp)),
                "med_D5": float(grp["D_5"].median()),
                "med_eff_spread_bps_dw": float(grp["eff_spread_bps_mid_dw"].median()),
                "med_eff_spread_bps_ew": float(grp["eff_spread_bps_mid_ew"].median()),
                "pct_amihud_zero": float(100.0 * (ami_sub == 0).mean()) if len(ami_sub) > 0 else np.nan,
                "med_amihud": float(ami_sub.median()) if len(ami_sub) > 0 else np.nan,
            }
        )
    screen_val_df = pd.DataFrame(screen_rows)

    return {
        "deciles": deciles_df,
        "regressions": regs_df,
        "slip_summary": slip_summary_df,
        "kyle_audit": kyle_audit_df,
        "horserace": horserace_df,
        "compliance": compliance_df,
        "band_sensitivity": band_sens_df,
        "tick_gap_bias": tick_gap_df,
        "screen_validation": screen_val_df,
    }


def run_kurg_calendar_windows(kurg_dir: Path) -> pd.DataFrame:
    """Analyze Kurg (2026) daily realized-cost archive across calendar & price windows."""
    daily = pd.read_csv(kurg_dir / "realized-cost-daily.csv")
    summary = json.loads((kurg_dir / "realized-cost-summary.json").read_text())
    top10_map = {str(r["year"]): float(r["top10_share"]) for r in summary["top_ten_contract_share_by_year"]}

    daily["dt"] = pd.to_datetime(daily["date"])
    daily["window"] = np.where(
        daily["dt"] < "2024-01-01",
        "Pre-2024 (Nov 2022-Dec 2023)",
        np.where(
            daily["dt"] < "2025-01-01",
            "2024 Election Year",
            "Post-2024 (Jan 2025-Nov 2026)",
        ),
    )

    rows: List[Dict[str, Any]] = []
    for win in ("Pre-2024 (Nov 2022-Dec 2023)", "2024 Election Year", "Post-2024 (Jan 2025-Nov 2026)"):
        for pband in ("10c to 90c", "outside 10c to 90c"):
            for bucket in ("1,000 to 10,000", "10,000 and over"):
                g = daily[
                    (daily["window"] == win)
                    & (daily["price_band"] == pband)
                    & (daily["size_bucket_contracts"] == bucket)
                ]
                if len(g) == 0:
                    continue
                w = g["orders"].to_numpy(dtype=float)
                total_orders = float(np.sum(w))
                total_usd = float(np.sum(g["dollars"].to_numpy(dtype=float)))
                mean_cost = float(np.sum(w * g["cost_mean_cents"].to_numpy(dtype=float)) / total_orders)
                walked_pct = float(100.0 * np.sum(g["orders_two_or_more_levels"].to_numpy(dtype=float)) / total_orders)
                # Weighted daily standard error (clustering at daily level)
                d_means = g["cost_mean_cents"].to_numpy(dtype=float)
                weights_norm = w / total_orders
                se_daily = float(np.sqrt(np.sum((weights_norm ** 2) * ((d_means - mean_cost) ** 2))))
                rows.append(
                    {
                        "window": win,
                        "price_band": pband,
                        "size_bucket": bucket,
                        "n_days": int(len(g)),
                        "total_orders": int(total_orders),
                        "total_usd_m": total_usd / 1e6,
                        "mean_cost_cents": mean_cost,
                        "se_daily_cents": se_daily,
                        "walked_share_pct": walked_pct,
                        "top10_share_note": (
                            f"{top10_map.get('2023', np.nan):.1f}% (2023)"
                            if win.startswith("Pre")
                            else (
                                f"{top10_map.get('2024', np.nan):.1f}% (2024)"
                                if win.startswith("2024")
                                else f"{top10_map.get('2025', np.nan):.1f}% / {top10_map.get('2026', np.nan):.1f}%"
                            )
                        ),
                    }
                )
    return pd.DataFrame(rows)
