"""Empirical analysis on Polymarket order-book and on-chain fill datasets.

Analyzes:
1. Dubach (2026) 600-market Polymarket microstructure panel (MIT, Feb-Mar 2026):
   - Reconstructs piecewise-uniform 10-level resting ask ladders on an exact 1c
     tick grid from window-averaged top-1, top-5, and top-10 resting quantities
     (D_1, D_5, D_10), mid-prices, and quoted spreads.
   - Estimates nonparametric depth-decile cost curves, book-level CLOB-vs-LMSR
     ratios, log-log scaling with uniform event/series-template clustered SEs
     (G=205, t(G-1)), Carter-Schnepel-Steigerwald (2017) effective cluster count
     G*(rho), CV3 jackknife SEs, restricted wild-cluster bootstrap (WCR) p-values
     and 95% CIs (MacKinnon, Nielsen & Webb 2023), cadence-only clustering
     sensitivity (G=187), stratum FE + price controls, and zero-safe PPML +
     extensive-margin hurdle slippage modeling.
   - Runs a full-sample Kyle-lambda & 60s-impact audit alongside an independent
     on-chain 5-fold out-of-sample CV horse race (depth vs. 28-day volume vs.
     percent quoted spread) with template-clustered Clark-West nested tests and
     cluster-bootstrapped Delta R^2_OOS 95% CIs.
   - Quantifies within-panel count- and volume-weighted threshold vulnerability
     (both gross outlay and Eq. 3 expected loss under m_eff and strict s0/2),
     Polymarket displayed-price regimes (midpoint vs. last-trade spread > 10c;
     3c-10c zero-execution regime), price-bucket stratification, and finite
     quantiles (median, IQR, p90) of Bernoulli tick-gap overstatement bias.
2. Kurg (2026) Polymarket realized-cost and displayed-depth archive (CC-BY-4.0,
   Nov 2022 - Nov 2026):
   - Platform fragmentation context across 2022-2026 calendar windows, Oct/Nov
     2026 displayed-book benchmarks, and same-day displayed-vs-realized checks.
"""
from __future__ import annotations

import itertools
import json
import re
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


def _updown_cadence(rest: str) -> str:
    """Parse cadence bucket (5m, 15m, 1h, 240m, daily) from an 'Up or Down' question suffix."""
    m_tr = re.search(
        r"(\d{1,2})(?::(\d{2}))?(AM|PM)-(\d{1,2})(?::(\d{2}))?(AM|PM)",
        rest,
        flags=re.IGNORECASE,
    )
    if m_tr:
        h1, m1, ap1, h2, m2, ap2 = m_tr.groups()
        t1 = (int(h1) % 12 + (12 if ap1.upper() == "PM" else 0)) * 60 + int(m1 or 0)
        t2 = (int(h2) % 12 + (12 if ap2.upper() == "PM" else 0)) * 60 + int(m2 or 0)
        return f"{(t2 - t1) % (24 * 60)}m"
    if re.search(r"\d{1,2}(AM|PM)\s*ET", rest, flags=re.IGNORECASE):
        return "1h"
    return "daily"


def _assign_template_cluster(question: Any) -> str:
    """Assign each market to its deterministic event/series template cluster.

    Groups recurring intraday 'Up or Down' contracts by asset + cadence (e.g.,
    'solana up or down_5m') and normalizes dates, dollar strikes, and numeric
    thresholds in other contracts so multi-date/multi-strike series share a cluster
    (yielding G=205 clusters across the 509 intermediate markets).
    """
    q = str(question or "").strip()
    if not q:
        return "unknown"
    m_ud = re.match(r"^(.+?\bUp or Down)\b(.*)$", q, flags=re.IGNORECASE)
    if m_ud:
        return f"{m_ud.group(1).strip().lower()}_{_updown_cadence(m_ud.group(2))}"
    s = q.lower()
    s = re.sub(
        r"\b(january|february|march|april|may|june|july|august|september|october|november|december"
        r"|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\s+\d{1,2}(?:,?\s*\d{4})?\b",
        "<date>",
        s,
    )
    s = re.sub(
        r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b",
        "<mon>",
        s,
    )
    s = re.sub(r"\$[\d,]+(?:\.\d+)?[kmb]?", "<usd>", s)
    s = re.sub(r"\b\d+(?:\.\d+)?%?\b", "<n>", s)
    return re.sub(r"\s+", " ", s).strip()


def _assign_cadence_cluster(question: Any, template_cluster: str) -> str:
    """Pool recurring 'Up or Down' contracts by cadence only (yielding G=187 clusters)."""
    q = str(question or "").strip()
    if re.match(r"^(.+?\bUp or Down)\b(.*)$", q, flags=re.IGNORECASE) and "_" in template_cluster:
        return "updown_" + template_cluster.rsplit("_", 1)[1]
    return template_cluster


def _classify_category(tags: Any) -> str:
    """Assign each market to one of G=4 non-singleton primary categories using exact comma-separated tags.

    Uses exact lowercase token membership with precedence Politics_Geopolitics > Sports > Crypto > Finance_Other.
    The n=40 Politics_Geopolitics group in the intermediate panel consists of 27 war/geopolitics contracts
    and 3 Iran-tagged crude-oil contracts (95.5% of its $555.3M volume), 4 mention markets, 3 other, and
    3 non-U.S.-election/legislation random-stratum contracts (zero U.S. election markets).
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
        return "Politics_Geopolitics"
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


def _effective_clusters_css(
    X: np.ndarray,
    clusters: np.ndarray,
    param_idx: int = 1,
    rho: float = 0.0,
) -> float:
    """Carter, Schnepel & Steigerwald (2017) effective number of clusters G*(rho)."""
    uniq_g = np.unique(clusters)
    G = len(uniq_g)
    if G < 2:
        return float(G)
    XtX_inv = np.linalg.inv(X.T @ X)
    e = np.zeros(X.shape[1], dtype=float)
    e[param_idx] = 1.0
    a = XtX_inv @ e
    gammas = np.empty(G, dtype=float)
    for i, g in enumerate(uniq_g):
        Xg = X[clusters == g]
        # a' Xg' [(1-rho)I + rho 11'] Xg a = (1-rho) ||Xg a||^2 + rho (1' Xg a)^2
        z = Xg @ a
        gammas[i] = (1.0 - rho) * float(np.dot(z, z)) + rho * float(np.sum(z) ** 2)
    gbar = float(np.mean(gammas))
    if gbar <= 0.0:
        return float("nan")
    Gamma = float(np.mean((gammas / gbar - 1.0) ** 2))
    return float(G / (1.0 + Gamma))


def _cv3_jackknife_se(
    y: np.ndarray,
    X: np.ndarray,
    clusters: np.ndarray,
    param_idx: int = 1,
) -> float:
    """MacKinnon, Nielsen & Webb (2023) CV3 cluster-jackknife standard error."""
    uniq_g = np.unique(clusters)
    G = len(uniq_g)
    if G < 3:
        return float("nan")
    b_full = float(np.linalg.lstsq(X, y, rcond=None)[0][param_idx])
    b_loo = np.empty(G, dtype=float)
    for i, g in enumerate(uniq_g):
        m = clusters != g
        b_loo[i] = float(np.linalg.lstsq(X[m], y[m], rcond=None)[0][param_idx])
    return float(np.sqrt(((G - 1.0) / G) * np.sum((b_loo - b_full) ** 2)))


def _wcr_bootstrap_p_and_ci(
    y: np.ndarray,
    X: np.ndarray,
    clusters: np.ndarray,
    param_idx: int = 1,
    h0: float = 1.0,
    weights: str = "rademacher",
    n_boot: int = 9999,
    seed: int = 42,
    compute_ci: bool = False,
) -> Tuple[float, float, float]:
    """Restricted wild-cluster bootstrap (WCR) p-value and optional 95% test-inversion CI."""
    uniq_g, g_inv = np.unique(clusters, return_inverse=True)
    G = len(uniq_g)
    n, k = X.shape
    if G < 3 or n <= k + 1:
        return float("nan"), float("nan"), float("nan")

    res_u = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": clusters})
    b_hat = float(res_u.params[param_idx])
    se_cr1 = float(res_u.bse[param_idx])
    if se_cr1 <= 0.0 or not np.isfinite(se_cr1):
        return float("nan"), float("nan"), float("nan")

    XtX_inv = np.linalg.inv(X.T @ X)
    X_proj = X @ XtX_inv[param_idx, :]
    cols_r = [c for c in range(k) if c != param_idx]
    Xr = X[:, cols_r]
    # Precompute restricted residuals for y and x_p: e_r(h) = e_0 - h * e_x
    e_0 = y - Xr @ np.linalg.lstsq(Xr, y, rcond=None)[0]
    e_x = X[:, param_idx] - Xr @ np.linalg.lstsq(Xr, X[:, param_idx], rcond=None)[0]
    # Cluster score matrix projector: for cluster g, U_b[:, m] @ X_proj[m] =
    # (W * e_r)' [ (I - P_X) diag(1_m) X_proj ]. Precompute A_g = (I - P_X) (1_m * X_proj) for every g!
    # Wait: (M_X z)' (1_m * X_proj) = z' M_X (1_m * X_proj) because M_X is symmetric!
    # Let P_X = X XtX_inv X'. Then M_X (1_m * X_proj) has shape (n,); stack across G clusters -> (G, n)!
    # Even simpler & exact: for any cluster g, sg = sum_{i in g} u_i * xp_i = sum_j z_j * M_X[j, m] @ xp_m!
    # And z_j = W[b, g_inv[j]] * e_r[j], so for each cluster g' and cluster g:
    # S[g', g](h) = sum_{j in g'} e_r(h)[j] * (M_X (1_g * xp))[j]  --> (G, G) matrix!
    # Then sg_b = W @ S(h) in ONE matrix multiply! That is exact to machine precision AND 100x faster!
    M_X = np.eye(n) - X @ XtX_inv @ X.T
    A_cols = np.empty((n, G), dtype=float)
    for g in range(G):
        v = np.zeros(n, dtype=float)
        m = g_inv == g
        v[m] = X_proj[m]
        A_cols[:, g] = M_X @ v

    # Aggregate A_cols by cluster row weighted by e_0 and e_x -> S0, Sx of shape (G, G)
    S0 = np.zeros((G, G), dtype=float)
    Sx = np.zeros((G, G), dtype=float)
    p0 = np.zeros(G, dtype=float)
    px = np.zeros(G, dtype=float)
    for g in range(G):
        m = g_inv == g
        S0[g, :] = e_0[m] @ A_cols[m, :]
        Sx[g, :] = e_x[m] @ A_cols[m, :]
        p0[g] = float(np.dot(e_0[m], X_proj[m]))
        px[g] = float(np.dot(e_x[m], X_proj[m]))

    dof_corr = (G / (G - 1.0)) * ((n - 1.0) / (n - k))
    rng = np.random.default_rng(seed)
    if weights == "rademacher":
        w_vals = np.array([-1.0, 1.0], dtype=float)
    else:
        w_vals = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)], dtype=float)
    W = w_vals[rng.integers(0, len(w_vals), size=(n_boot, G))]

    # Precompute W @ p0, W @ px, W @ S0, W @ Sx once for instant exact evaluation at ANY h0!
    Wp0 = W @ p0
    Wpx = W @ px
    WS0 = W @ S0
    WSx = W @ Sx

    def _eval_p(h_val: float) -> float:
        t_obs = (b_hat - h_val) / se_cr1
        num = Wp0 - h_val * Wpx
        S_mat = WS0 - h_val * WSx
        se_b = np.sqrt(np.maximum(dof_corr * np.sum(S_mat ** 2, axis=1), 1e-30))
        t_b = num / se_b
        tol = max(1e-12, 1e-10 * abs(t_obs))
        return float((np.sum(np.abs(t_b) >= abs(t_obs) - tol) + 1.0) / (n_boot + 1.0))

    p_val = _eval_p(h0)
    if not compute_ci:
        return p_val, float("nan"), float("nan")

    # Bisection for 95% WCR confidence interval (solving _eval_p(h) = 0.05)
    lo_in, lo_out = b_hat, b_hat - 4.0 * se_cr1
    while _eval_p(lo_out) > 0.05 and abs(b_hat - lo_out) < 50.0 * se_cr1:
        lo_out -= 4.0 * se_cr1
    for _ in range(24):
        mid = 0.5 * (lo_in + lo_out)
        if _eval_p(mid) >= 0.05:
            lo_in = mid
        else:
            lo_out = mid
    ci_lo = 0.5 * (lo_in + lo_out)

    hi_in, hi_out = b_hat, b_hat + 4.0 * se_cr1
    while _eval_p(hi_out) > 0.05 and abs(hi_out - b_hat) < 50.0 * se_cr1:
        hi_out += 4.0 * se_cr1
    for _ in range(24):
        mid = 0.5 * (hi_in + hi_out)
        if _eval_p(mid) >= 0.05:
            hi_in = mid
        else:
            hi_out = mid
    ci_hi = 0.5 * (hi_in + hi_out)
    return p_val, float(ci_lo), float(ci_hi)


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
    """Restricted 6-point Webb wild-cluster bootstrap p-value (MacKinnon & Webb 2017).

    When G <= 5 (6^G <= 7,776), enumerates ALL 6^G weight vectors exactly (zero
    Monte Carlo error; respects the exact 6/6^G floor from constant weight vectors).
    """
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

    y_adj = y - h0 * X[:, param_idx]
    cols_r = [c for c in range(k) if c != param_idx]
    Xr = X[:, cols_r]
    beta_r = np.linalg.lstsq(Xr, y_adj, rcond=None)[0]
    y_hat_r = Xr @ beta_r + h0 * X[:, param_idx]
    e_r = y - y_hat_r

    XtX_inv = np.linalg.inv(X.T @ X)
    cluster_masks = [g_inv == g for g in range(G)]
    dof_corr = (G / (G - 1.0)) * ((n - 1.0) / (n - k))
    webb_vals = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])

    exact_enum = G <= 5
    if exact_enum:
        W_all = np.array(list(itertools.product(webb_vals, repeat=G)), dtype=float)
        b_total = len(W_all)
    else:
        rng = np.random.default_rng(seed)
        W_all = webb_vals[rng.integers(0, 6, size=(n_boot, G))]
        b_total = n_boot

    t_boots = np.empty(b_total, dtype=float)
    row_p = XtX_inv[param_idx, :]
    X_proj = X @ row_p
    chunk = 500
    for start in range(0, b_total, chunk):
        end = min(b_total, start + chunk)
        W = W_all[start:end]
        Y_b = y_hat_r[None, :] + e_r[None, :] * W[:, g_inv]
        Beta_b = (Y_b @ X) @ XtX_inv.T
        U_b = Y_b - Beta_b @ X.T
        B_cur = end - start
        meat_diag = np.zeros(B_cur, dtype=float)
        for m in cluster_masks:
            sg_p = U_b[:, m] @ X_proj[m]
            meat_diag += sg_p ** 2
        se_b = np.sqrt(np.maximum(dof_corr * meat_diag, 1e-30))
        t_boots[start:end] = (Beta_b[:, param_idx] - h0) / se_b

    tol = max(1e-12, 1e-10 * abs(t_obs))
    if exact_enum:
        return float(np.mean(np.abs(t_boots) >= abs(t_obs) - tol))
    return float((np.sum(np.abs(t_boots) >= abs(t_obs) - tol) + 1.0) / (b_total + 1.0))


def _ols_with_se(
    x: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray | None = None,
    cat_clusters: np.ndarray | None = None,
    extra_x: np.ndarray | None = None,
    h0_bench: float = 0.0,
    seed: int = 42,
) -> Dict[str, float]:
    """Run OLS y = a + b*x (+ controls) with primary event/series-template clustered SEs (t(G-1))."""
    if extra_x is not None:
        X = np.column_stack([np.ones_like(x), x, extra_x])
    else:
        X = np.column_stack([np.ones_like(x), x])
    model = sm.OLS(y, X)
    res_hc3 = model.fit(cov_type="HC3")
    b = float(res_hc3.params[1])
    se_hc3 = float(res_hc3.bse[1])
    df_hc3 = max(len(y) - X.shape[1], 1)
    p_hc3_zero = float(2.0 * (1.0 - stats.t.cdf(abs(b / se_hc3), df=df_hc3))) if se_hc3 > 0 else float("nan")
    p_hc3_bench = float(2.0 * (1.0 - stats.t.cdf(abs((b - h0_bench) / se_hc3), df=df_hc3))) if se_hc3 > 0 else float("nan")

    if clusters is not None and len(np.unique(clusters)) >= 3:
        G = int(len(np.unique(clusters)))
        res_cl = model.fit(cov_type="cluster", cov_kwds={"groups": clusters})
        se_cl = float(res_cl.bse[1])
        p_cl_zero = float(2.0 * (1.0 - stats.t.cdf(abs(b / se_cl), df=G - 1))) if se_cl > 0 else float("nan")
        p_cl_bench = float(2.0 * (1.0 - stats.t.cdf(abs((b - h0_bench) / se_cl), df=G - 1))) if se_cl > 0 else float("nan")
    else:
        G = int(len(y))
        se_cl = se_hc3
        p_cl_zero = p_hc3_zero
        p_cl_bench = p_hc3_bench

    out: Dict[str, float] = {
        "estimator": "OLS",
        "n": int(len(y)),
        "n_clusters": int(G),
        "intercept": float(res_hc3.params[0]),
        "slope": b,
        "se_cl": se_cl,
        "p_cl_zero": p_cl_zero,
        "p_cl_bench": p_cl_bench,
        "se_hc3": se_hc3,
        "p_hc3_zero": p_hc3_zero,
        "p_hc3_bench": p_hc3_bench,
        "r2": float(res_hc3.rsquared),
    }

    # Optional exact G=4 category Webb diagnostic (exact 6^G enumeration)
    if cat_clusters is not None and len(np.unique(cat_clusters)) >= 3:
        out["p_webb_cat_zero"] = webb_wild_cluster_bootstrap_p(
            y, X, cat_clusters, param_idx=1, h0=0.0, seed=seed
        )
        out["p_webb_cat_bench"] = (
            out["p_webb_cat_zero"]
            if abs(h0_bench) < 1e-12
            else webb_wild_cluster_bootstrap_p(y, X, cat_clusters, param_idx=1, h0=h0_bench, seed=seed)
        )
    else:
        out["p_webb_cat_zero"] = float("nan")
        out["p_webb_cat_bench"] = float("nan")
    return out


def _ppml_with_se(
    x: np.ndarray,
    y_levels: np.ndarray,
    clusters: np.ndarray,
    h0_bench: float = -1.0,
) -> Dict[str, float]:
    """Zero-safe Poisson Pseudo-Maximum Likelihood (PPML) with template-clustered SEs (Santos Silva & Tenreyro 2006)."""
    X = np.column_stack([np.ones_like(x), x])
    G = int(len(np.unique(clusters)))
    glm = sm.GLM(y_levels, X, family=sm.families.Poisson())
    fit_cl = glm.fit(cov_type="cluster", cov_kwds={"groups": clusters})
    fit_hc1 = glm.fit(cov_type="HC1")
    b = float(fit_cl.params[1])
    se_cl = float(fit_cl.bse[1])
    se_hc1 = float(fit_hc1.bse[1])
    p_cl_zero = float(2.0 * (1.0 - stats.t.cdf(abs(b / se_cl), df=max(G - 1, 1)))) if se_cl > 0 else float("nan")
    p_cl_bench = float(2.0 * (1.0 - stats.t.cdf(abs((b - h0_bench) / se_cl), df=max(G - 1, 1)))) if se_cl > 0 else float("nan")
    pseudo_r2 = float(np.corrcoef(y_levels, fit_cl.mu)[0, 1] ** 2)
    return {
        "estimator": "PPML",
        "n": int(len(y_levels)),
        "n_clusters": G,
        "intercept": float(fit_cl.params[0]),
        "slope": b,
        "se_cl": se_cl,
        "p_cl_zero": p_cl_zero,
        "p_cl_bench": p_cl_bench,
        "se_hc3": se_hc1,
        "p_hc3_zero": float(fit_hc1.pvalues[1]),
        "p_hc3_bench": float(2.0 * (1.0 - stats.norm.cdf(abs((b - h0_bench) / se_hc1)))) if se_hc1 > 0 else float("nan"),
        "r2": pseudo_r2,
        "p_webb_cat_zero": float("nan"),
        "p_webb_cat_bench": float("nan"),
    }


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
    df["template_cluster"] = df["question"].apply(_assign_template_cluster)
    df["cadence_cluster"] = [
        _assign_cadence_cluster(q, cl) for q, cl in zip(df["question"], df["template_cluster"])
    ]
    df["is_updown"] = df["question"].fillna("").str.contains(r"Up or Down", case=False, regex=True)
    df["is_crypto_updown"] = df["is_updown"] & (df["category"] == "Crypto")

    # Derived quoted spread in USD (clipped to >= 1 tick and <= 0.98)
    raw_spread = df["mean_mid"] * df["median_spread_bps"] / 10000.0
    df["spread_usd"] = np.clip(raw_spread, TICK, 0.98)
    # Snap best_ask to exact 1c CLOB tick grid (clip(round_0.01(m0 + s0/2), 0.01, 0.99))
    df["best_ask"] = np.clip(np.rint((df["mean_mid"] + 0.5 * df["spread_usd"]) * 100.0) / 100.0, 0.01, 0.99)
    df["best_bid"] = np.clip(np.rint((df["mean_mid"] - 0.5 * df["spread_usd"]) * 100.0) / 100.0, 0.01, 0.98)
    df["spread_tick_cents"] = np.rint((df["best_ask"] - df["best_bid"]) * 100.0).astype("Int64")
    # Keep tick-consistent implied mid for expected-loss calculation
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
    ud_all = inter[inter["is_updown"]]
    ud_crypto = inter[inter["is_crypto_updown"]]
    non_ud = inter[~inter["is_updown"]]
    deep5k = inter[inter["D_5"] >= 5000.0]
    deep20k = inter[inter["D_5"] >= 20000.0]
    deep50k = inter[inter["D_5"] >= 50000.0]

    kurg_nov = json.loads((kurg_dir / "book-read-2026-11-11.json").read_text())
    kurg_desk = json.loads((kurg_dir / "book-read-2026-11-11-desk-measures.json").read_text())
    kurg_sum = json.loads((kurg_dir / "realized-cost-summary.json").read_text())

    valid_lmsr = inter[inter["ratio_1c_clob_over_lmsr"].notna()]
    valid_lmsr_non_ud = non_ud[non_ud["ratio_1c_clob_over_lmsr"].notna()]
    valid_lmsr_top = top[top["ratio_1c_clob_over_lmsr"].notna()]

    s_eff = inter[inter["eff_spread_bps_mid_dw"].notna() & (inter["eff_spread_bps_mid_dw"] > 0)]
    ratio_eff_quoted = s_eff["eff_spread_bps_mid_dw"] / s_eff["median_spread_bps"]
    tot_vol = float(inter["volume_usd"].sum())

    # Cluster-size summary (R3-3)
    cl_counts = inter["template_cluster"].value_counts()

    # Politics & geopolitics subtype breakdown (R3-2)
    pol = inter[inter["category"] == "Politics_Geopolitics"].copy()
    pol_vol = float(pol["volume_usd"].sum())
    pol_oil = pol[pol["question"].str.contains("Crude Oil", case=False, na=False)]
    pol_mention = pol[pol["question"].str.contains('say "', case=False, na=False)]
    pol_elec = pol[pol["question"].str.contains("Slovenia|Spain snap|SAVE Act", case=False, na=False)]
    pol_other = pol[pol["question"].str.contains("aliens|Epstein|visit China", case=False, na=False)]
    pol_war = pol.drop(pol_oil.index.union(pol_mention.index).union(pol_elec.index).union(pol_other.index))

    # Strict s0/2 vs m_eff expected-loss comparison (R3-5)
    el_strict_5c = 0.5 * inter["spread_usd"] * inter["Q_req_5c"] + inter["C_excess_5c"]
    el_strict_pol = el_strict_5c[inter["category"] == "Politics_Geopolitics"]

    return {
        "n_dubach_total": int(len(df)),
        "n_dubach_inter": int(len(inter)),
        "n_dubach_random_inter": int(len(rand)),
        "n_dubach_top_inter": int(len(top)),
        "n_template_clusters_inter": int(inter["template_cluster"].nunique()),
        "n_cadence_clusters_inter": int(inter["cadence_cluster"].nunique()),
        "cluster_size_max": int(cl_counts.iloc[0]),
        "cluster_top5_share_pct": float(100.0 * cl_counts.head(5).sum() / len(inter)),
        "cluster_n_singletons": int((cl_counts == 1).sum()),
        "pct_vol_top_stratum_inter": float(100.0 * top["volume_usd"].sum() / tot_vol),
        "n_updown_all_inter": int(len(ud_all)),
        "pct_updown_all_inter": float(100.0 * len(ud_all) / len(inter)),
        "n_updown_crypto_inter": int(len(ud_crypto)),
        "pct_updown_vol_inter": float(100.0 * ud_all["volume_usd"].sum() / tot_vol),
        "n_non_updown_inter": int(len(non_ud)),
        "pct_non_updown_vol_inter": float(100.0 * non_ud["volume_usd"].sum() / tot_vol),
        "n_pol_geo_inter": int(len(pol)),
        "pct_pol_geo_vol_inter": float(100.0 * pol_vol / tot_vol),
        "n_pol_geo_war": int(len(pol_war)),
        "pct_pol_geo_war_vol": float(100.0 * pol_war["volume_usd"].sum() / pol_vol),
        "n_pol_geo_oil": int(len(pol_oil)),
        "pct_pol_geo_oil_vol": float(100.0 * pol_oil["volume_usd"].sum() / pol_vol),
        "pct_pol_geo_war_plus_oil_vol": float(100.0 * (pol_war["volume_usd"].sum() + pol_oil["volume_usd"].sum()) / pol_vol),
        "n_pol_geo_mentions": int(len(pol_mention)),
        "n_pol_geo_other": int(len(pol_other)),
        "n_pol_geo_elec_legis": int(len(pol_elec)),
        "n_pol_geo_us_elections": 0,
        "pct_eloss5c_strict_s0_le_3500_cnt": float(100.0 * (el_strict_5c <= 3500.0).mean()),
        "pct_eloss5c_strict_s0_le_3500_vol": float(100.0 * inter.loc[el_strict_5c <= 3500.0, "volume_usd"].sum() / tot_vol),
        "pct_pol_eloss5c_strict_s0_le_3500_cnt": float(100.0 * (el_strict_pol <= 3500.0).mean()),
        "pct_pol_eloss5c_strict_s0_le_3500_vol": float(100.0 * pol.loc[el_strict_pol <= 3500.0, "volume_usd"].sum() / pol_vol),
        "total_vol_28d_inter_usd": tot_vol,
        "n_dubach_deep5k": int(len(deep5k)),
        "n_dubach_deep20k": int(len(deep20k)),
        "n_dubach_deep50k": int(len(deep50k)),
        "n_last_trade_regime_inter": int(inter["is_last_trade_regime"].sum()),
        "pct_last_trade_regime_inter": float(100.0 * inter["is_last_trade_regime"].mean()),
        "n_wide_mid_3c_regime_inter": int(inter["is_wide_mid_regime"].sum()),
        "pct_wide_mid_3c_regime_inter": float(100.0 * inter["is_wide_mid_regime"].mean()),
        "n_sub3c_wide_regime_inter": int(inter["is_sub3c_wide_regime"].sum()),
        "pct_sub3c_wide_regime_inter": float(100.0 * inter["is_sub3c_wide_regime"].mean()),
        "n_between_1c_2c_regime_inter": int(inter["is_between_1c_2c_regime"].sum()),
        "n_tight_1c_regime_inter": int(inter["is_tight_1c_regime"].sum()),
        "n_tick_wide_3c_inter": int(((inter["spread_tick_cents"] >= 3) & (inter["spread_tick_cents"] <= 10)).sum()),
        "pct_tick_wide_3c_inter": float(100.0 * ((inter["spread_tick_cents"] >= 3) & (inter["spread_tick_cents"] <= 10)).mean()),
        "touch_share_5_med_all": float(inter["touch_share_5"].median()),
        "touch_share_5_p10_all": float(inter["touch_share_5"].quantile(0.10)),
        "touch_share_5_p05_all": float(inter["touch_share_5"].quantile(0.05)),
        "touch_share_5_iqr_all": float(inter["touch_share_5"].quantile(0.75) - inter["touch_share_5"].quantile(0.25)),
        "touch_share_5_med_random": float(rand["touch_share_5"].median()),
        "touch_share_5_med_top": float(top["touch_share_5"].median()),
        "touch_share_5_med_updown": float(ud_all["touch_share_5"].median()),
        "touch_share_5_med_non_updown": float(non_ud["touch_share_5"].median()),
        "touch_share_5_med_deep50k": float(deep50k["touch_share_5"].median()),
        "outer_ratio_10_5_all": float(inter["outer_ratio_10_5"].median()),
        "outer_ratio_10_5_random": float(rand["outer_ratio_10_5"].median()),
        "outer_ratio_10_5_top": float(top["outer_ratio_10_5"].median()),
        "book_ratio_1c_clob_over_lmsr_med": float(valid_lmsr["ratio_1c_clob_over_lmsr"].median()),
        "book_ratio_1c_clob_over_lmsr_pct_gt1": float(100.0 * (valid_lmsr["ratio_1c_clob_over_lmsr"] > 1.0).mean()),
        "book_ratio_1c_non_ud_med": float(valid_lmsr_non_ud["ratio_1c_clob_over_lmsr"].median()),
        "book_ratio_1c_top_med": float(valid_lmsr_top["ratio_1c_clob_over_lmsr"].median()),
        "eff_spread_bps_dw_med": float(s_eff["eff_spread_bps_mid_dw"].median()),
        "eff_spread_bps_dw_mean": float(s_eff["eff_spread_bps_mid_dw"].mean()),
        "eff_spread_bps_dw_p95": float(s_eff["eff_spread_bps_mid_dw"].quantile(0.95)),
        "quoted_spread_bps_med": float(s_eff["median_spread_bps"].median()),
        "eff_over_quoted_ratio_of_medians": float(s_eff["eff_spread_bps_mid_dw"].median() / s_eff["median_spread_bps"].median()),
        "eff_over_quoted_ratio_med": float(ratio_eff_quoted.median()),
        "eff_over_quoted_pct_gt10x": float(100.0 * (ratio_eff_quoted > 10.0).mean()),
        "eff_spread_pct_gt10000bps": float(100.0 * (s_eff["eff_spread_bps_mid_dw"] > 10000.0).mean()),
        "signed_half_spread_pct_neg": float(100.0 * (s_eff["half_spread_prob_dw"] < 0.0).mean()),
        "signed_half_spread_med": float(s_eff["half_spread_prob_dw"].median()),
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
        "kurg_busiest_fit10k_n": int(kurg_nov["busiest"]["sizes"]["10000-full"]["fit"]),
        "kurg_random_fit10k_n": int(kurg_nov["random"]["sizes"]["10000-full"]["fit"]),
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


def _five_fold_cv_ols(y: np.ndarray, X: np.ndarray, folds: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """Return 5-fold out-of-sample R^2, RMSE, and out-of-fold predictions for OLS."""
    preds = np.empty_like(y)
    for f in range(5):
        tr, te = folds != f, folds == f
        beta = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        preds[te] = X[te] @ beta
    r2_oos = float(1.0 - np.sum((y - preds) ** 2) / np.sum((y - y.mean()) ** 2))
    rmse = float(np.sqrt(np.mean((y - preds) ** 2)))
    return r2_oos, rmse, preds


def _clark_west_cv(
    y: np.ndarray,
    preds_small: np.ndarray,
    preds_big: np.ndarray,
    clusters: np.ndarray | None = None,
) -> Dict[str, float]:
    """Clark & West (2007) nested MSPE-adjusted one-sided test (both iid and template-clustered)."""
    e_s = y - preds_small
    e_b = y - preds_big
    f_cw = e_s ** 2 - (e_b ** 2 - (preds_small - preds_big) ** 2)
    n = len(f_cw)
    se_iid = float(np.std(f_cw, ddof=1) / np.sqrt(n))
    t_iid = float(np.mean(f_cw) / se_iid) if se_iid > 0.0 else float("nan")
    p_iid = float(1.0 - stats.norm.cdf(t_iid)) if np.isfinite(t_iid) else float("nan")

    if clusters is not None and len(np.unique(clusters)) >= 3:
        G = int(len(np.unique(clusters)))
        fit_cl = sm.OLS(f_cw, np.ones((n, 1), dtype=float)).fit(
            cov_type="cluster", cov_kwds={"groups": clusters}
        )
        se_cl = float(fit_cl.bse[0])
        t_cl = float(fit_cl.params[0] / se_cl) if se_cl > 0.0 else float("nan")
        p_cl = float(1.0 - stats.t.cdf(t_cl, df=G - 1)) if np.isfinite(t_cl) else float("nan")
    else:
        t_cl, p_cl = t_iid, p_iid
    return {"t_iid": t_iid, "p_iid": p_iid, "t_cl": t_cl, "p_cl": p_cl}


def simulate_tick_gap_bias(seed: int = 42, n_books: int = 5000) -> pd.DataFrame:
    """Quantify overstatement bias of top-k-level depth D_k vs true band depth L_delta under tick gaps.

    Simulates sparse 1c-tick ask ladders at a1 = 0.50 across all 50 valid cent ticks
    {0.50, 0.51, ..., 0.99}. RNG draw order (default_rng(seed)): first draw a (n_books, 50)
    matrix of i.i.d. Gamma(1, 100) level sizes, then draw a single (n_books, 50) Uniform(0, 1)
    occupancy matrix shared across rates q_occ in {1.0, 0.8, 0.5, 0.3} (nested occupancy U < q_occ
    with column 0 forced occupied). Filters per rate for ladders with >= 10 occupied ticks
    (n = 4,897 at 30%). Because E[1/Gamma(1, 100)] = +inf, sample means of D_k / L_delta have no
    finite population expectation for q_occ < 1; this routine therefore reports finite quantiles
    (median, 25th/75th percentiles / IQR, and 90th percentile).
    """
    rng = np.random.default_rng(seed)
    max_ticks = 50  # 0.50 to 0.99 inclusive
    base_sizes = rng.gamma(shape=1.0, scale=100.0, size=(n_books, max_ticks))
    base_u = rng.random(size=(n_books, max_ticks))
    rows: List[Dict[str, Any]] = []
    a1 = 0.50
    for q_occ in (1.0, 0.8, 0.5, 0.3):
        occ = base_u < q_occ
        occ[:, 0] = True
        d5_ratios, c5_ratios, d10_ratios, c10_ratios, c1_ratios = [], [], [], [], []
        for i in range(n_books):
            idx = np.flatnonzero(occ[i])
            if len(idx) < 10:
                continue
            prices = a1 + idx * TICK
            sizes = base_sizes[i, idx]
            true_L05 = float(np.sum(sizes[idx < 5]))
            true_C05 = float(np.sum(prices[idx < 5] * sizes[idx < 5]))
            true_L10 = float(np.sum(sizes[idx < 10]))
            true_C10 = float(np.sum(prices[idx < 10] * sizes[idx < 10]))
            true_C01 = float(a1 * sizes[0])

            D1 = float(sizes[0])
            D5 = float(np.sum(sizes[:5]))
            D10 = float(np.sum(sizes[:10]))
            recon_C01 = a1 * D1
            recon_C05 = a1 * D1 + (a1 + 0.025) * (D5 - D1)
            recon_C10 = recon_C05 + (a1 + 0.070) * (D10 - D5)
            d5_ratios.append(D5 / true_L05)
            c5_ratios.append(recon_C05 / true_C05)
            d10_ratios.append(D10 / true_L10)
            c10_ratios.append(recon_C10 / true_C10)
            c1_ratios.append(recon_C01 / true_C01)
        rows.append(
            {
                "tick_occupancy_pct": float(100.0 * q_occ),
                "n_valid_ladders": int(len(d5_ratios)),
                "D5_over_true_L05_med": float(np.median(d5_ratios)),
                "D5_over_true_L05_p25": float(np.quantile(d5_ratios, 0.25)),
                "D5_over_true_L05_p75": float(np.quantile(d5_ratios, 0.75)),
                "D5_over_true_L05_iqr": float(np.quantile(d5_ratios, 0.75) - np.quantile(d5_ratios, 0.25)),
                "D5_over_true_L05_p90": float(np.quantile(d5_ratios, 0.90)),
                "C5_recon_over_true_med": float(np.median(c5_ratios)),
                "C5_recon_over_true_p25": float(np.quantile(c5_ratios, 0.25)),
                "C5_recon_over_true_p75": float(np.quantile(c5_ratios, 0.75)),
                "C5_recon_over_true_iqr": float(np.quantile(c5_ratios, 0.75) - np.quantile(c5_ratios, 0.25)),
                "C5_recon_over_true_p90": float(np.quantile(c5_ratios, 0.90)),
                "D10_over_true_L10_med": float(np.median(d10_ratios)),
                "D10_over_true_L10_p25": float(np.quantile(d10_ratios, 0.25)),
                "D10_over_true_L10_p75": float(np.quantile(d10_ratios, 0.75)),
                "D10_over_true_L10_iqr": float(np.quantile(d10_ratios, 0.75) - np.quantile(d10_ratios, 0.25)),
                "D10_over_true_L10_p90": float(np.quantile(d10_ratios, 0.90)),
                "C10_recon_over_true_med": float(np.median(c10_ratios)),
                "C10_recon_over_true_p25": float(np.quantile(c10_ratios, 0.25)),
                "C10_recon_over_true_p75": float(np.quantile(c10_ratios, 0.75)),
                "C10_recon_over_true_iqr": float(np.quantile(c10_ratios, 0.75) - np.quantile(c10_ratios, 0.25)),
                "C10_recon_over_true_p90": float(np.quantile(c10_ratios, 0.90)),
                "C1_recon_over_true_med": float(np.median(c1_ratios)),
                "C1_recon_over_true_p90": float(np.quantile(c1_ratios, 0.90)),
            }
        )
    return pd.DataFrame(rows)


def run_dubach_empirical_tables(df: pd.DataFrame, seed: int = 42) -> Dict[str, pd.DataFrame]:
    """Produce all empirical tables with uniform event/series-template clustered inference."""
    rng = np.random.default_rng(seed)
    inter = df[df["mean_mid"].between(0.10, 0.90)].copy().reset_index(drop=True)
    inter["decile"] = pd.qcut(inter["D_5"], 10, labels=[f"Dec. {i}" for i in range(1, 11)])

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
                "L05_med": float(g["D_5"].median()),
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

    # 2. Main scaling regressions with ONE uniform primary inference strategy:
    #    event/series-template clustered SEs (G=205 clusters, t(G-1) p-values),
    #    plus zero-safe PPML + extensive-margin hurdle for slippage (Issue 4).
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
            clusters=sub["template_cluster"].to_numpy(),
            cat_clusters=sub["category"].to_numpy(),
            extra_x=extra,
            h0_bench=h0_bench,
            seed=seed + s_off,
        )
        out["spec"] = name
        out["h0_bench"] = h0_bench
        out["note"] = note
        reg_rows.append(out)

    def _add_ppml(
        name: str,
        sub: pd.DataFrame,
        x_vals: np.ndarray,
        y_levels: np.ndarray,
        h0_bench: float,
        note: str = "",
    ) -> None:
        out = _ppml_with_se(
            x_vals,
            y_levels,
            clusters=sub["template_cluster"].to_numpy(),
            h0_bench=h0_bench,
        )
        out["spec"] = name
        out["h0_bench"] = h0_bench
        out["note"] = note
        reg_rows.append(out)

    # Primal C_total(1c) — unconditional, controlled, random-only, top-only
    _add_reg("Primal: ln C_total(1c) vs ln D_5 (unconditional)", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["C_total_1c"].to_numpy()), None, 1.0, 1, "Pooled composition")
    _add_reg("Primal: ln C_total(1c) vs ln D_5 (+ stratum, ln a1, p(1-p))", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["C_total_1c"].to_numpy()), ctrl_full, 1.0, 2, "Controlled")
    sub_r = inter[inter["stratum"] == "random"]
    _add_reg("Primal: ln C_total(1c) vs ln D_5 (random stratum)", sub_r, np.log(sub_r["D_5"].to_numpy()), np.log(sub_r["C_total_1c"].to_numpy()), None, 1.0, 3, "Random only")
    sub_t = inter[inter["stratum"] == "top"]
    _add_reg("Primal: ln C_total(1c) vs ln D_5 (top stratum)", sub_t, np.log(sub_t["D_5"].to_numpy()), np.log(sub_t["C_total_1c"].to_numpy()), None, 1.0, 4, "Top only")

    # Primal C_total(5c), C_total(10c), and E[Loss](5c)
    _add_reg("Primal: ln C_total(5c) vs ln D_5 (identity; uncond.)", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["C_total_5c"].to_numpy()), None, 1.0, 5, "C_5c = a_bar * D_5")
    _add_reg("Primal: ln C_total(5c) vs ln D_5 (+ ln a1)", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["C_total_5c"].to_numpy()), np.log(inter["best_ask"].to_numpy())[:, None], 1.0, 6, "Identity check")
    _add_reg("Primal: ln C_total(10c) vs ln D_5 (unconditional)", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["C_total_10c"].to_numpy()), None, 1.0, 7, "")
    _add_reg("Primal: ln E[Loss](5c) vs ln D_5 (unconditional)", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["E_loss_5c"].to_numpy()), None, 1.0, 8, "Eq. 3 loss")

    # Dual displayed slippage: zero-safe PPML + extensive-margin hurdle + conditional S > 0 OLS
    s1k_pos = inter[inter["fit_1k"] & (inter["S_1k_cents"] > 0)].copy()
    s1k_all = inter[inter["fit_1k"]].copy()
    s10k_pos = inter[inter["fit_10k"] & (inter["S_10k_cents"] > 0)].copy()
    s10k_all = inter[inter["fit_10k"]].copy()

    _add_ppml("Dual PPML: S(10k) in levels vs ln D_5 (all fillable)", s10k_all, np.log(s10k_all["D_5"].to_numpy()), s10k_all["S_10k_cents"].to_numpy(), -1.0, f"Zero-safe; incl. {len(s10k_all)-len(s10k_pos)} S=0")
    _add_ppml("Dual PPML: S(1k) in levels vs ln D_5 (all fillable)", s1k_all, np.log(s1k_all["D_5"].to_numpy()), s1k_all["S_1k_cents"].to_numpy(), -1.0, f"Zero-safe; incl. {len(s1k_all)-len(s1k_pos)} S=0")
    _add_reg("Dual Hurdle: 1(S(10k)>0) vs ln D_5 (all fillable)", s10k_all, np.log(s10k_all["D_5"].to_numpy()), (s10k_all["S_10k_cents"] > 0).astype(float).to_numpy(), None, 0.0, 9, "Extensive margin")
    _add_reg("Dual Hurdle: 1(S(1k)>0) vs ln D_5 (all fillable)", s1k_all, np.log(s1k_all["D_5"].to_numpy()), (s1k_all["S_1k_cents"] > 0).astype(float).to_numpy(), None, 0.0, 10, "Extensive margin")
    _add_reg("Dual OLS: ln S(10k) cond. S>0 (drops S=0)", s10k_pos, np.log(s10k_pos["D_5"].to_numpy()), np.log(s10k_pos["S_10k_cents"].to_numpy()), None, -1.0, 11, f"Drops {len(s10k_all)-len(s10k_pos)} S=0")
    _add_reg("Dual OLS: ln S(1k) cond. S>0 (drops S=0)", s1k_pos, np.log(s1k_pos["D_5"].to_numpy()), np.log(s1k_pos["S_1k_cents"].to_numpy()), None, -1.0, 12, f"Drops {len(s1k_all)-len(s1k_pos)} S=0")

    # On-chain absolute fill-to-pre-trade-mid deviation (accurately labeled; Issue 1)
    s_eff = inter[inter["eff_spread_bps_mid_dw"].notna() & (inter["eff_spread_bps_mid_dw"] > 0)].copy()
    ctrl_eff = np.column_stack(
        [
            (s_eff["stratum"] == "top").astype(float).to_numpy(),
            np.log((s_eff["mean_mid"] * (1.0 - s_eff["mean_mid"])).to_numpy()),
        ]
    )
    _add_reg("On-chain: ln AbsFillDev(bps, dw) vs ln D_5 (uncond.)", s_eff, np.log(s_eff["D_5"].to_numpy()), np.log(s_eff["eff_spread_bps_mid_dw"].to_numpy()), None, 0.0, 13, "Abs |fill-mid|; ratio of meds 24.3x, med mkt ratio 23.3x")
    _add_reg("On-chain: ln AbsFillDev(bps, dw) vs ln D_5 (+ ctrl)", s_eff, np.log(s_eff["D_5"].to_numpy()), np.log(s_eff["eff_spread_bps_mid_dw"].to_numpy()), ctrl_eff, 0.0, 14, "+ stratum, ln[p(1-p)]")
    s_eff_nonud = s_eff[~s_eff["is_updown"]].copy()
    ctrl_eff_nu = np.column_stack(
        [
            (s_eff_nonud["stratum"] == "top").astype(float).to_numpy(),
            np.log((s_eff_nonud["mean_mid"] * (1.0 - s_eff_nonud["mean_mid"])).to_numpy()),
        ]
    )
    _add_reg("On-chain: ln AbsFillDev(bps, dw) Non-Up/Down (uncond.)", s_eff_nonud, np.log(s_eff_nonud["D_5"].to_numpy()), np.log(s_eff_nonud["eff_spread_bps_mid_dw"].to_numpy()), None, 0.0, 15, "Non-Up/Down only")
    _add_reg("On-chain: ln AbsFillDev(bps, dw) Non-Up/Down (+ ctrl)", s_eff_nonud, np.log(s_eff_nonud["D_5"].to_numpy()), np.log(s_eff_nonud["eff_spread_bps_mid_dw"].to_numpy()), ctrl_eff_nu, 0.0, 16, "Non-Up/Down + ctrl")

    regs_df = pd.DataFrame(reg_rows)

    # Uncensored Spearman + PPML summary for S(1k) & S(10k)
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

    # 3. Full-sample Kyle's lambda & signed price-impact audit (uniform template-clustered SEs)
    kyle_rows: List[Dict[str, Any]] = []
    lam_nn = inter[inter["kyle_lambda_price"].notna()].copy()
    lam_pos = lam_nn[lam_nn["kyle_lambda_price"] > 0].copy()
    lam_neg = lam_nn[lam_nn["kyle_lambda_price"] < 0].copy()
    lam_zero = lam_nn[lam_nn["kyle_lambda_price"] == 0].copy()
    sp_lam, p_lam = stats.spearmanr(np.log(lam_nn["D_5"]), lam_nn["kyle_lambda_price"])
    scale_lam = float(np.median(np.abs(lam_nn.loc[lam_nn["kyle_lambda_price"] != 0, "kyle_lambda_price"])))
    y_asinh = np.arcsinh(lam_nn["kyle_lambda_price"].to_numpy() / scale_lam)
    r_asinh = _ols_with_se(np.log(lam_nn["D_5"].to_numpy()), y_asinh, clusters=lam_nn["template_cluster"].to_numpy(), h0_bench=0.0, seed=seed + 21)
    r_pos = _ols_with_se(np.log(lam_pos["D_5"].to_numpy()), np.log(lam_pos["kyle_lambda_price"].to_numpy()), clusters=lam_pos["template_cluster"].to_numpy(), h0_bench=-1.0, seed=seed + 22)
    r_neg = _ols_with_se(np.log(lam_neg["D_5"].to_numpy()), np.log(np.abs(lam_neg["kyle_lambda_price"].to_numpy())), clusters=lam_neg["template_cluster"].to_numpy(), h0_bench=-1.0, seed=seed + 23)

    kyle_rows.append(
        {
            "test": "Kyle lambda: all non-null (Spearman)",
            "n": int(len(lam_nn)),
            "n_clusters": int(lam_nn["template_cluster"].nunique()),
            "n_pos": int(len(lam_pos)),
            "n_neg": int(len(lam_neg)),
            "n_zero": int(len(lam_zero)),
            "estimate": float(sp_lam),
            "se_cl": float("nan"),
            "p_cl_or_rank": float(p_lam),
            "r2": float("nan"),
            "med_lnD5": float(np.log(lam_nn["D_5"]).median()),
        }
    )
    for lbl, r_obj, np_, nn_, nz_, df_k in [
        ("Kyle lambda: all non-null (asinh OLS)", r_asinh, len(lam_pos), len(lam_neg), len(lam_zero), lam_nn),
        ("Kyle lambda: positive only (ln lambda > 0)", r_pos, len(lam_pos), 0, 0, lam_pos),
        ("Kyle lambda: NEGATIVE PLACEBO (ln |lambda|, lambda < 0)", r_neg, 0, len(lam_neg), 0, lam_neg),
    ]:
        kyle_rows.append(
            {
                "test": lbl,
                "n": r_obj["n"],
                "n_clusters": r_obj["n_clusters"],
                "n_pos": int(np_),
                "n_neg": int(nn_),
                "n_zero": int(nz_),
                "estimate": r_obj["slope"],
                "se_cl": r_obj["se_cl"],
                "p_cl_or_rank": r_obj["p_cl_zero"],
                "r2": r_obj["r2"],
                "med_lnD5": float(np.log(df_k["D_5"]).median()),
            }
        )
    kyle_rows.append(
        {
            "test": "Kyle lambda: exact zeros (truncated deep tail)",
            "n": int(len(lam_zero)),
            "n_clusters": int(lam_zero["template_cluster"].nunique()),
            "n_pos": 0,
            "n_neg": 0,
            "n_zero": int(len(lam_zero)),
            "estimate": 0.0,
            "se_cl": float("nan"),
            "p_cl_or_rank": float("nan"),
            "r2": float("nan"),
            "med_lnD5": float(np.log(lam_zero["D_5"]).median()),
        }
    )
    for lag in (15, 30, 60, 300):
        col = f"price_impact_{lag}s_dw"
        s_all = inter[inter[col].notna()]
        sp_i, p_i = stats.spearmanr(np.log(s_all["D_5"]), s_all[col])
        kyle_rows.append(
            {
                "test": f"Price impact {lag}s: all non-null (Spearman)",
                "n": int(len(s_all)),
                "n_clusters": int(s_all["template_cluster"].nunique()),
                "n_pos": int((s_all[col] > 0).sum()),
                "n_neg": int((s_all[col] < 0).sum()),
                "n_zero": int((s_all[col] == 0).sum()),
                "estimate": float(sp_i),
                "se_cl": float("nan"),
                "p_cl_or_rank": float(p_i),
                "r2": float("nan"),
                "med_lnD5": float(np.log(s_all["D_5"]).median()),
            }
        )
    kyle_audit_df = pd.DataFrame(kyle_rows)

    # 4. Honest Independent-Outcome Horse Race (Issue 1):
    #    - Includes Quoted Spread (bps) alongside D_5 and V_28d
    #    - Stratifies Abs. Fill-to-Mid Deviation by All / Non-Up/Down / Up/Down
    #    - Reports repeated 5-fold CV (200 repeats), template-cluster bootstrap 95% CI on dR2(D-V),
    #      Clark-West nested test, and template-clustered joint+controlled coefficients!
    hr_rows: List[Dict[str, Any]] = []
    rng_hr = np.random.default_rng(seed + 700)

    def _run_horserace_row(
        sub_df: pd.DataFrame,
        y: np.ndarray,
        label: str,
        sample_note: str,
        n_boot_cv: int = 1000,
    ) -> Dict[str, Any]:
        sub_df = sub_df.reset_index(drop=True)
        xD = np.log(sub_df["D_5"].to_numpy(dtype=float))
        xV = np.log(sub_df["volume_usd"].to_numpy(dtype=float))
        xQ = np.log(sub_df["median_spread_bps"].to_numpy(dtype=float))
        pvar = np.log((sub_df["mean_mid"] * (1.0 - sub_df["mean_mid"])).to_numpy(dtype=float))
        st_top = (sub_df["stratum"] == "top").astype(float).to_numpy()
        cl = sub_df["template_cluster"].to_numpy()
        G = int(len(np.unique(cl)))

        XD = sm.add_constant(xD)
        XV = sm.add_constant(xV)
        XQ = sm.add_constant(xQ)
        XDV = sm.add_constant(np.column_stack([xD, xV]))
        XDQ = sm.add_constant(np.column_stack([xD, xQ]))
        Xall = sm.add_constant(np.column_stack([xD, xV, xQ]))
        if np.std(st_top) > 0:
            XC = sm.add_constant(np.column_stack([xD, xV, xQ, pvar, st_top]))
        else:
            XC = sm.add_constant(np.column_stack([xD, xV, xQ, pvar]))

        rD = sm.OLS(y, XD).fit(cov_type="cluster", cov_kwds={"groups": cl})
        rV = sm.OLS(y, XV).fit(cov_type="cluster", cov_kwds={"groups": cl})
        rQ = sm.OLS(y, XQ).fit(cov_type="cluster", cov_kwds={"groups": cl})
        rC = sm.OLS(y, XC).fit(cov_type="cluster", cov_kwds={"groups": cl})

        # Primary deterministic 5-fold split (default_rng(seed))
        folds = np.random.default_rng(seed).permutation(len(sub_df)) % 5
        oos_D, _, pD = _five_fold_cv_ols(y, XD, folds)
        oos_V, _, pV = _five_fold_cv_ols(y, XV, folds)
        oos_Q, _, pQ = _five_fold_cv_ols(y, XQ, folds)
        oos_DV, _, pDV = _five_fold_cv_ols(y, XDV, folds)
        oos_DQ, _, pDQ = _five_fold_cv_ols(y, XDQ, folds)
        oos_all, _, _ = _five_fold_cv_ols(y, Xall, folds)

        cw_dv = _clark_west_cv(y, pV, pDV, clusters=cl)
        cw_dq = _clark_west_cv(y, pQ, pDQ, clusters=cl)

        # Repeated 5-fold CV (200 random splits)
        rep_d, rep_v, rep_q, rep_gap = [], [], [], []
        for _ in range(200):
            fr = rng_hr.permutation(len(sub_df)) % 5
            d_r, _, _ = _five_fold_cv_ols(y, XD, fr)
            v_r, _, _ = _five_fold_cv_ols(y, XV, fr)
            q_r, _, _ = _five_fold_cv_ols(y, XQ, fr)
            rep_d.append(d_r)
            rep_v.append(v_r)
            rep_q.append(q_r)
            rep_gap.append(d_r - v_r)

        # Cluster-level bootstrap 95% CI on dR2_OOS(D5 - V)
        uniq_c = np.unique(cl)
        c_map = [np.flatnonzero(cl == c) for c in uniq_c]
        boot_gaps = np.empty(n_boot_cv, dtype=float)
        draws_c = rng_hr.integers(0, len(uniq_c), size=(n_boot_cv, len(uniq_c)))
        for bi in range(n_boot_cv):
            idx_b = np.concatenate([c_map[ci] for ci in draws_c[bi]])
            fb = rng_hr.permutation(len(idx_b)) % 5
            d_b, _, _ = _five_fold_cv_ols(y[idx_b], XD[idx_b], fb)
            v_b, _, _ = _five_fold_cv_ols(y[idx_b], XV[idx_b], fb)
            boot_gaps[bi] = d_b - v_b

        return {
            "outcome": label,
            "sample_note": sample_note,
            "n": int(len(sub_df)),
            "n_clusters": G,
            "r2_depth": float(rD.rsquared),
            "r2_vol": float(rV.rsquared),
            "r2_qspread": float(rQ.rsquared),
            "oos_r2_depth": oos_D,
            "oos_r2_vol": oos_V,
            "oos_r2_qspread": oos_Q,
            "oos_r2_dv": oos_DV,
            "oos_r2_dq": oos_DQ,
            "oos_r2_all3": oos_all,
            "rep200_oos_r2_depth": float(np.mean(rep_d)),
            "rep200_oos_r2_vol": float(np.mean(rep_v)),
            "rep200_oos_r2_qspread": float(np.mean(rep_q)),
            "dr2_dv_single": float(oos_D - oos_V),
            "dr2_dv_clboot_lo": float(np.quantile(boot_gaps, 0.025)),
            "dr2_dv_clboot_hi": float(np.quantile(boot_gaps, 0.975)),
            "cw_t_dv_vs_v_cl": cw_dv["t_cl"],
            "cw_p_dv_vs_v_cl": cw_dv["p_cl"],
            "cw_t_dv_vs_v_iid": cw_dv["t_iid"],
            "cw_p_dv_vs_v_iid": cw_dv["p_iid"],
            "cw_t_dq_vs_q_cl": cw_dq["t_cl"],
            "cw_p_dq_vs_q_cl": cw_dq["p_cl"],
            "cw_t_dq_vs_q_iid": cw_dq["t_iid"],
            "cw_p_dq_vs_q_iid": cw_dq["p_iid"],
            "b_depth_ctrl": float(rC.params[1]),
            "se_depth_ctrl": float(rC.bse[1]),
            "p_depth_ctrl": float(2.0 * (1.0 - stats.t.cdf(abs(rC.params[1] / rC.bse[1]), df=max(G - 1, 1)))),
            "b_vol_ctrl": float(rC.params[2]),
            "se_vol_ctrl": float(rC.bse[2]),
            "p_vol_ctrl": float(2.0 * (1.0 - stats.t.cdf(abs(rC.params[2] / rC.bse[2]), df=max(G - 1, 1)))),
            "b_qspread_ctrl": float(rC.params[3]),
            "se_qspread_ctrl": float(rC.bse[3]),
            "p_qspread_ctrl": float(2.0 * (1.0 - stats.t.cdf(abs(rC.params[3] / rC.bse[3]), df=max(G - 1, 1)))),
        }

    # (a) Abs. Fill-to-Pre-Trade-Mid Deviation (All, Non-Up/Down, Up/Down; dw & ew)
    s_eff_all = inter[(inter["eff_spread_bps_mid_dw"] > 0) & (inter["volume_usd"] > 0) & (inter["D_5"] > 0) & (inter["median_spread_bps"] > 0)].copy()
    hr_rows.append(_run_horserace_row(s_eff_all, np.log(s_eff_all["eff_spread_bps_mid_dw"].to_numpy()), "Abs. Fill-to-Mid Dev. (bps, dw; All)", "Med 9,729 bps (ratio of meds 24.3x; med mkt ratio 23.3x)"))
    hr_rows.append(_run_horserace_row(s_eff_all, np.log(s_eff_all["eff_spread_bps_mid_ew"].to_numpy()), "Abs. Fill-to-Mid Dev. (bps, ew; All)", "Equal-weighted"))
    s_eff_nu = s_eff_all[~s_eff_all["is_updown"]].copy()
    hr_rows.append(_run_horserace_row(s_eff_nu, np.log(s_eff_nu["eff_spread_bps_mid_dw"].to_numpy()), "Abs. Fill-to-Mid Dev. (dw; Non-Up/Down)", "Quoted spread wins OOS"))
    s_eff_ud = s_eff_all[s_eff_all["is_updown"]].copy()
    hr_rows.append(_run_horserace_row(s_eff_ud, np.log(s_eff_ud["eff_spread_bps_mid_dw"].to_numpy()), "Abs. Fill-to-Mid Dev. (dw; Up/Down)", "31.8x quoted"))

    # (b) Full-sample Amihud Hurdle 1(Ami > 0) (n=475)
    s_ami = inter[inter["amihud_ratio_of_means"].notna() & (inter["volume_usd"] > 0) & (inter["median_spread_bps"] > 0)].copy()
    sp_ami_D, _ = stats.spearmanr(s_ami["D_5"], s_ami["amihud_ratio_of_means"])
    sp_ami_V, _ = stats.spearmanr(s_ami["volume_usd"], s_ami["amihud_ratio_of_means"])
    sp_ami_Q, _ = stats.spearmanr(s_ami["median_spread_bps"], s_ami["amihud_ratio_of_means"])
    hr_rows.append(
        _run_horserace_row(
            s_ami,
            (s_ami["amihud_ratio_of_means"] > 0).astype(float).to_numpy(),
            "Full-sample Amihud Hurdle 1(Ami>0)",
            f"Sp D={sp_ami_D:.3f}, V={sp_ami_V:.3f}, Q={sp_ami_Q:.3f}",
        )
    )

    # (c) Outcome-selected positive subsamples (transparently labeled as selected)
    for ycol, label, trunc_note in [
        ("kyle_lambda_price", "Positive Kyle lambda (>0 only)", "Outcome-selected; V denom."),
        ("price_impact_60s_dw", "Positive 60s Impact (>0 only)", "Outcome-selected; lags null"),
        ("amihud_ratio_of_means", "Positive Amihud (>0 only)", "Drops 159 zeros; V denom."),
    ]:
        sub = inter[(inter[ycol] > 0) & (inter["volume_usd"] > 0) & (inter["D_5"] > 0) & (inter["median_spread_bps"] > 0)].copy()
        hr_rows.append(_run_horserace_row(sub, np.log(sub[ycol].to_numpy(dtype=float)), label, trunc_note))

    horserace_df = pd.DataFrame(hr_rows)

    # 5. Empirical threshold compliance — BOTH by market count AND weighted by 28-day volume (Issue 5)
    comp_rows: List[Dict[str, Any]] = []
    for label, sub in [
        ("All intermediate (0.10<=p<=0.90)", inter),
        ("Random stratum", inter[inter["stratum"] == "random"]),
        ("Top-volume stratum", inter[inter["stratum"] == "top"]),
        ("Non-Up/Down", inter[~inter["is_updown"]]),
        ("Intraday Crypto Up/Down", inter[inter["is_crypto_updown"]]),
        ("Politics & geopolitics (inter.)", inter[inter["category"] == "Politics_Geopolitics"]),
        ("All quoted markets (incl. tails)", df),
    ]:
        n_s = len(sub)
        vol = sub["volume_usd"].to_numpy(dtype=float)
        v_tot = float(np.sum(vol))

        def _vshare(mask_s: pd.Series) -> float:
            return float(100.0 * np.sum(vol[mask_s.to_numpy(dtype=bool)]) / v_tot) if v_tot > 0 else float("nan")

        row: Dict[str, Any] = {
            "subset": label,
            "n_markets": int(n_s),
            "total_vol_28d_usd": v_tot,
            "pct_last_trade_cnt": float(100.0 * sub["is_last_trade_regime"].mean()),
            "pct_last_trade_vol": _vshare(sub["is_last_trade_regime"]),
            "pct_wide_mid_3c_cnt": float(100.0 * sub["is_wide_mid_regime"].mean()),
            "pct_wide_mid_3c_vol": _vshare(sub["is_wide_mid_regime"]),
            "pct_sub3c_wide_cnt": float(100.0 * sub["is_sub3c_wide_regime"].mean()),
        }
        for dp_lbl in ("1c", "2c", "5c", "10c"):
            c = sub[f"C_total_{dp_lbl}"]
            e = sub[f"E_loss_{dp_lbl}"]
            m_c35 = c <= 3500.0
            m_c25 = c <= 25000.0
            m_e35 = e <= 3500.0
            m_e25 = e <= 25000.0
            p35 = float(100.0 * m_c35.mean())
            p25 = float(100.0 * m_c25.mean())
            pe35 = float(100.0 * m_e35.mean())
            pe25 = float(100.0 * m_e25.mean())
            row[f"med_C_{dp_lbl}"] = float(c.median())
            row[f"med_Eloss_{dp_lbl}"] = float(e.median())
            row[f"pct_{dp_lbl}_le_3500"] = p35
            row[f"se_{dp_lbl}_le_3500"] = _binom_se_pct(p35, n_s)
            row[f"pct_vol_{dp_lbl}_le_3500"] = _vshare(m_c35)
            row[f"pct_{dp_lbl}_le_25000"] = p25
            row[f"se_{dp_lbl}_le_25000"] = _binom_se_pct(p25, n_s)
            row[f"pct_vol_{dp_lbl}_le_25000"] = _vshare(m_c25)
            row[f"pct_eloss_{dp_lbl}_le_3500"] = pe35
            row[f"se_eloss_{dp_lbl}_le_3500"] = _binom_se_pct(pe35, n_s)
            row[f"pct_vol_eloss_{dp_lbl}_le_3500"] = _vshare(m_e35)
            row[f"pct_eloss_{dp_lbl}_le_25000"] = pe25
            row[f"pct_vol_eloss_{dp_lbl}_le_25000"] = _vshare(m_e25)
        comp_rows.append(row)
    compliance_df = pd.DataFrame(comp_rows)

    # 6. Depth-band sensitivity (Table 3 Panel C — uniform template-clustered SEs)
    band_rows: List[Dict[str, Any]] = []
    for lbl, col in [
        ("Touch-only (D_1, k=1)", "D_1"),
        ("Baseline top-5 (D_5, k=5)", "D_5"),
        ("Wide top-10 (D_10, k=10)", "D_10"),
        ("Mid-anchored band (+-5c)", "L_mid_05"),
    ]:
        s = inter[(inter[col] > 0) & (inter["C_total_1c"] > 0) & (inter["C_total_5c"] > 0)]
        r1 = _ols_with_se(np.log(s[col].to_numpy()), np.log(s["C_total_1c"].to_numpy()), clusters=s["template_cluster"].to_numpy(), cat_clusters=s["category"].to_numpy(), h0_bench=1.0, seed=seed + 31)
        r5 = _ols_with_se(np.log(s[col].to_numpy()), np.log(s["C_total_5c"].to_numpy()), clusters=s["template_cluster"].to_numpy(), cat_clusters=s["category"].to_numpy(), h0_bench=1.0, seed=seed + 32)
        band_rows.append(
            {
                "variant": lbl,
                "n": r1["n"],
                "n_clusters": r1["n_clusters"],
                "alpha_1c": r1["slope"],
                "alpha_1c_se_cl": r1["se_cl"],
                "alpha_1c_p_cl1": r1["p_cl_bench"],
                "alpha_5c": r5["slope"],
                "alpha_5c_se_cl": r5["se_cl"],
                "alpha_5c_p_cl1": r5["p_cl_bench"],
                "Lfit_1c_3500": float(np.exp((np.log(3500.0) - r1["intercept"]) / r1["slope"])),
                "Lfit_5c_3500": float(np.exp((np.log(3500.0) - r5["intercept"]) / r5["slope"])),
                "Lfit_5c_25000": float(np.exp((np.log(25000.0) - r5["intercept"]) / r5["slope"])),
            }
        )
    band_sens_df = pd.DataFrame(band_rows)

    # 7. Tick-gap overstatement bias simulation (50-tick ladder, medians AND means)
    tick_gap_df = simulate_tick_gap_bias(seed=seed)

    # 8. Observable dollar-screen summary (count & volume shares; Issue 5)
    vol_tot_inter = float(inter["volume_usd"].sum())
    screen_defs = [
        ("Direct Touch a1*D1 > $3,500", inter["C_total_1c"] > 3500.0),
        ("Direct 5c Band C_5c > $3,500", inter["C_total_5c"] > 3500.0),
        ("Direct 5c Band C_5c > $25,000", inter["C_total_5c"] > 25000.0),
        ("Direct 5c E[Loss] > $3,500", inter["E_loss_5c"] > 3500.0),
        ("Direct 5c E[Loss] > $25,000", inter["E_loss_5c"] > 25000.0),
        ("Aggregate Proxy D5 >= 301,035 (L*90 1c)", inter["D_5"] >= 301035.0),
        ("Aggregate Proxy D5 >= 148,531 (L*50 5c loss)", inter["D_5"] >= 148531.0),
    ]
    screen_rows = []
    for s_lbl, mask_pass in screen_defs:
        p_df = inter[mask_pass]
        f_df = inter[~mask_pass]
        screen_rows.append(
            {
                "screen_rule": s_lbl,
                "n_pass": int(len(p_df)),
                "pct_pass_cnt": float(100.0 * len(p_df) / len(inter)),
                "pct_fail_cnt": float(100.0 * len(f_df) / len(inter)),
                "pct_pass_vol": float(100.0 * p_df["volume_usd"].sum() / vol_tot_inter),
                "pct_fail_vol": float(100.0 * f_df["volume_usd"].sum() / vol_tot_inter),
                "n_pass_non_updown": int((~p_df["is_updown"]).sum()),
                "med_D5_pass": float(p_df["D_5"].median()) if len(p_df) > 0 else np.nan,
            }
        )
    screen_val_df = pd.DataFrame(screen_rows)

    # 9. Cluster-heterogeneity inference robustness (R3-3: G*, CV3, WCR 9,999 draws + 95% CIs, cadence G=187, G=4 exact Webb)
    s_mid_rob = inter[(inter["L_mid_05"] > 0) & (inter["C_total_1c"] > 0)].copy()
    rob_specs = [
        ("Primal ln C_1c (D_5; uncond.)", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["C_total_1c"].to_numpy()), None, "template_cluster", 1.0),
        ("Primal ln C_1c (D_5; +ctrl)", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["C_total_1c"].to_numpy()), ctrl_full, "template_cluster", 1.0),
        ("Primal ln C_1c (D_5; cadence G=187)", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["C_total_1c"].to_numpy()), None, "cadence_cluster", 1.0),
        ("Primal ln C_1c (D_5; top stratum)", sub_t, np.log(sub_t["D_5"].to_numpy()), np.log(sub_t["C_total_1c"].to_numpy()), None, "template_cluster", 1.0),
        ("Primal ln C_5c (D_5; uncond.)", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["C_total_5c"].to_numpy()), None, "template_cluster", 1.0),
        ("Primal ln E[Loss]_5c (D_5; uncond.)", inter, np.log(inter["D_5"].to_numpy()), np.log(inter["E_loss_5c"].to_numpy()), None, "template_cluster", 1.0),
        ("Depth variant: Touch D_1 -> ln C_1c", inter, np.log(inter["D_1"].to_numpy()), np.log(inter["C_total_1c"].to_numpy()), None, "template_cluster", 1.0),
        ("Depth variant: Top-10 D_10 -> ln C_1c", inter, np.log(inter["D_10"].to_numpy()), np.log(inter["C_total_1c"].to_numpy()), None, "template_cluster", 1.0),
        ("Depth variant: Mid +-5c -> ln C_1c", s_mid_rob, np.log(s_mid_rob["L_mid_05"].to_numpy()), np.log(s_mid_rob["C_total_1c"].to_numpy()), None, "template_cluster", 1.0),
    ]
    rob_rows: List[Dict[str, Any]] = []
    for i_r, (r_lbl, r_sub, rx, ry, rex, c_col, h0_val) in enumerate(rob_specs):
        X_r = np.column_stack([np.ones_like(rx), rx] + ([rex] if rex is not None else []))
        cl_r = r_sub[c_col].to_numpy()
        G_r = int(len(np.unique(cl_r)))
        fit_r = sm.OLS(ry, X_r).fit(cov_type="cluster", cov_kwds={"groups": cl_r})
        b_r = float(fit_r.params[1])
        se_cr1 = float(fit_r.bse[1])
        p_cr1 = float(2.0 * (1.0 - stats.t.cdf(abs((b_r - h0_val) / se_cr1), df=max(G_r - 1, 1))))
        se_cv3 = _cv3_jackknife_se(ry, X_r, cl_r, param_idx=1)
        p_cv3 = float(2.0 * (1.0 - stats.t.cdf(abs((b_r - h0_val) / se_cv3), df=max(G_r - 1, 1))))
        gs0 = _effective_clusters_css(X_r, cl_r, param_idx=1, rho=0.0)
        gs05 = _effective_clusters_css(X_r, cl_r, param_idx=1, rho=0.5)
        gs1 = _effective_clusters_css(X_r, cl_r, param_idx=1, rho=1.0)
        p_rad, ci_lo, ci_hi = _wcr_bootstrap_p_and_ci(
            ry, X_r, cl_r, param_idx=1, h0=h0_val, weights="rademacher", n_boot=9999, seed=seed + 900 + i_r, compute_ci=True
        )
        p_webb, _, _ = _wcr_bootstrap_p_and_ci(
            ry, X_r, cl_r, param_idx=1, h0=h0_val, weights="webb", n_boot=9999, seed=seed + 950 + i_r, compute_ci=False
        )
        cat_cl = r_sub["category"].to_numpy()
        p_cat_g4 = webb_wild_cluster_bootstrap_p(ry, X_r, cat_cl, param_idx=1, h0=h0_val, seed=seed) if len(np.unique(cat_cl)) >= 3 else float("nan")
        rob_rows.append(
            {
                "spec": r_lbl,
                "n": int(len(ry)),
                "G": G_r,
                "G_star_rho0": gs0,
                "G_star_rho05": gs05,
                "G_star_rho1": gs1,
                "h0": h0_val,
                "slope": b_r,
                "se_cr1": se_cr1,
                "p_cr1": p_cr1,
                "se_cv3": se_cv3,
                "p_cv3": p_cv3,
                "p_wcr_rad": p_rad,
                "p_wcr_webb": p_webb,
                "wcr_ci_lo": ci_lo,
                "wcr_ci_hi": ci_hi,
                "p_webb_cat_g4": p_cat_g4,
            }
        )
    # Also add joint horse-race b_D WCR check (All & Non-UD)
    for j_lbl, j_sub in [("Joint HR b_D (dw; All)", s_eff_all), ("Joint HR b_D (dw; Non-UD)", s_eff_nu)]:
        xD_j = np.log(j_sub["D_5"].to_numpy(dtype=float))
        xV_j = np.log(j_sub["volume_usd"].to_numpy(dtype=float))
        xQ_j = np.log(j_sub["median_spread_bps"].to_numpy(dtype=float))
        pv_j = np.log((j_sub["mean_mid"] * (1.0 - j_sub["mean_mid"])).to_numpy(dtype=float))
        st_j = (j_sub["stratum"] == "top").astype(float).to_numpy()
        X_j = np.column_stack([np.ones_like(xD_j), xD_j, xV_j, xQ_j, pv_j, st_j])
        y_j = np.log(j_sub["eff_spread_bps_mid_dw"].to_numpy(dtype=float))
        cl_j = j_sub["template_cluster"].to_numpy()
        G_j = int(len(np.unique(cl_j)))
        fit_j = sm.OLS(y_j, X_j).fit(cov_type="cluster", cov_kwds={"groups": cl_j})
        b_j, se_cr1_j = float(fit_j.params[1]), float(fit_j.bse[1])
        p_cr1_j = float(2.0 * (1.0 - stats.t.cdf(abs(b_j / se_cr1_j), df=max(G_j - 1, 1))))
        se_cv3_j = _cv3_jackknife_se(y_j, X_j, cl_j, param_idx=1)
        p_cv3_j = float(2.0 * (1.0 - stats.t.cdf(abs(b_j / se_cv3_j), df=max(G_j - 1, 1))))
        p_rad_j, ci_lo_j, ci_hi_j = _wcr_bootstrap_p_and_ci(
            y_j, X_j, cl_j, param_idx=1, h0=0.0, weights="rademacher", n_boot=9999, seed=seed + 990 + (0 if "All" in j_lbl else 1), compute_ci=True
        )
        p_webb_j, _, _ = _wcr_bootstrap_p_and_ci(
            y_j, X_j, cl_j, param_idx=1, h0=0.0, weights="webb", n_boot=9999, seed=seed + 995 + (0 if "All" in j_lbl else 1), compute_ci=False
        )
        rob_rows.append(
            {
                "spec": j_lbl,
                "n": int(len(y_j)),
                "G": G_j,
                "G_star_rho0": _effective_clusters_css(X_j, cl_j, param_idx=1, rho=0.0),
                "G_star_rho05": _effective_clusters_css(X_j, cl_j, param_idx=1, rho=0.5),
                "G_star_rho1": _effective_clusters_css(X_j, cl_j, param_idx=1, rho=1.0),
                "h0": 0.0,
                "slope": b_j,
                "se_cr1": se_cr1_j,
                "p_cr1": p_cr1_j,
                "se_cv3": se_cv3_j,
                "p_cv3": p_cv3_j,
                "p_wcr_rad": p_rad_j,
                "p_wcr_webb": p_webb_j,
                "wcr_ci_lo": ci_lo_j,
                "wcr_ci_hi": ci_hi_j,
                "p_webb_cat_g4": float("nan"),
            }
        )
    inference_robustness_df = pd.DataFrame(rob_rows)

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
        "inference_robustness": inference_robustness_df,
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
