"""Exact discrete CLOB cost/slippage math, analytical foils, and verification.

Implements both scalar reference loops and a vectorized NumPy engine for walking
discrete binary prediction-market limit order books using exact integer
micro-dollar tick comparisons (eliminating IEEE-754 boundary misclassifications),
exact closed-form uniform-CLOB and equal-depth LMSR foils (both gross outlay and
expected holding loss), Polymarket displayed-price regime helpers, and SymPy
symbolic proofs.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import sympy as sp

MICRO_SCALE = 1_000_000  # Exact integer micro-dollars ($1e-6) for boundary checks


def _to_micro_scalar(x: float) -> int:
    return int(round(float(x) * MICRO_SCALE))


def _to_micro_array(x: np.ndarray) -> np.ndarray:
    return np.rint(np.asarray(x, dtype=float) * MICRO_SCALE).astype(np.int64)


# ---------------------------------------------------------------------------
# Reference (scalar loop) discrete CLOB walkers (exact integer-micro ticks)
# ---------------------------------------------------------------------------

def band_depth_reference(
    ask_prices: np.ndarray,
    ask_sizes: np.ndarray,
    delta: float,
    anchor_price: float | None = None,
    inclusive_upper: bool = False,
) -> Tuple[float, float]:
    """Compute ask-side cumulative depth (contracts, USD) within `delta` of anchor.

    Uses exact integer micro-dollar arithmetic so boundary comparisons like
    `0.07 + 0.05 == 0.12` never suffer IEEE-754 floating-point drift.
    """
    a0 = float(ask_prices[0]) if anchor_price is None else float(anchor_price)
    upper_mu = _to_micro_scalar(a0) + _to_micro_scalar(delta)
    qty = 0.0
    usd = 0.0
    for p, q in zip(ask_prices, ask_sizes):
        pf, qf = float(p), float(q)
        if qf <= 0.0 or not np.isfinite(pf):
            continue
        p_mu = _to_micro_scalar(pf)
        cond = (p_mu <= upper_mu) if inclusive_upper else (p_mu < upper_mu)
        if cond:
            qty += qf
            usd += pf * qf
    return qty, usd


def move_cost_reference(
    ask_prices: np.ndarray,
    ask_sizes: np.ndarray,
    mid_price: float,
    delta_p: float,
) -> Tuple[float, float, float, float]:
    """Total USD expenditure and expected loss to move best ask up by `delta_p`.

    Exhausts every resting ask level strictly below `a_1 + delta_p` in exact
    integer micro-dollar arithmetic.
    """
    a1 = float(ask_prices[0])
    target_mu = _to_micro_scalar(a1) + _to_micro_scalar(delta_p)
    q_req = 0.0
    c_total = 0.0
    c_excess = 0.0
    exp_loss = 0.0
    for p, q in zip(ask_prices, ask_sizes):
        pf, qf = float(p), float(q)
        if qf <= 0.0 or not np.isfinite(pf):
            continue
        if _to_micro_scalar(pf) < target_mu:
            q_req += qf
            c_total += pf * qf
            c_excess += (pf - a1) * qf
            exp_loss += (pf - mid_price) * qf
    return q_req, c_total, c_excess, exp_loss


def fixed_size_slippage_reference(
    ask_prices: np.ndarray,
    ask_sizes: np.ndarray,
    order_size: float,
) -> Tuple[bool, float, float, float]:
    """Walk the ask ladder for a fixed buy order of `order_size` contracts.

    Returns:
        can_fill   : True if cumulative ask depth >= order_size
        vwap       : volume-weighted average fill price (USD/contract)
        slippage   : VWAP - a_1 (USD/contract)
        marg_move  : marginal fill price minus a_1 (USD/contract)
    """
    a1 = float(ask_prices[0])
    rem = float(order_size)
    spent = 0.0
    last_price = a1
    for p, q in zip(ask_prices, ask_sizes):
        pf, qf = float(p), float(q)
        if qf <= 0.0 or not np.isfinite(pf):
            continue
        take = min(rem, qf)
        spent += take * pf
        rem -= take
        last_price = pf
        if rem <= 1e-12:
            vwap = spent / order_size
            return True, vwap, vwap - a1, last_price - a1
    return False, np.nan, np.nan, np.nan


def budget_move_reference(
    ask_prices: np.ndarray,
    ask_sizes: np.ndarray,
    budget_usd: float,
) -> Tuple[float, float]:
    """Best-ask shift achieved by spending up to `budget_usd` USD on market buys.

    Returns:
        delta_p_achieved : post-trade best ask minus pre-trade best ask
        shares_bought    : total contracts acquired
    """
    a1 = float(ask_prices[0])
    rem_usd = float(budget_usd)
    shares = 0.0
    post_ask = a1
    for idx, (p, q) in enumerate(zip(ask_prices, ask_sizes)):
        pf, qf = float(p), float(q)
        if qf <= 0.0 or not np.isfinite(pf):
            continue
        level_cost = pf * qf
        if rem_usd >= level_cost - 1e-12:
            rem_usd -= level_cost
            shares += qf
            # Advance post_ask to next populated level if one exists
            next_p = np.nan
            for np_p, np_q in zip(ask_prices[idx + 1 :], ask_sizes[idx + 1 :]):
                if float(np_q) > 0.0 and np.isfinite(float(np_p)):
                    next_p = float(np_p)
                    break
            post_ask = next_p if np.isfinite(next_p) else min(1.0, pf + 0.01)
        else:
            shares += rem_usd / pf
            post_ask = pf
            rem_usd = 0.0
            break
    return post_ask - a1, shares


# ---------------------------------------------------------------------------
# Vectorized NumPy CLOB walkers for (N, K) batched books
# ---------------------------------------------------------------------------

def band_depth_vectorized(
    ask_prices: np.ndarray,
    ask_sizes: np.ndarray,
    delta: float,
    anchor_prices: np.ndarray | None = None,
    inclusive_upper: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized ask-side band depth for shape (N, K) books (exact integer-micro ticks)."""
    valid = (ask_sizes > 0.0) & np.isfinite(ask_prices)
    p_safe = np.where(valid, ask_prices, 0.0)
    p_mu = _to_micro_array(p_safe)
    a0 = ask_prices[:, 0:1] if anchor_prices is None else anchor_prices[:, None]
    upper_mu = _to_micro_array(a0) + _to_micro_scalar(delta)
    if inclusive_upper:
        mask = valid & (p_mu <= upper_mu)
    else:
        mask = valid & (p_mu < upper_mu)
    qty = np.sum(np.where(mask, ask_sizes, 0.0), axis=1)
    usd = np.sum(np.where(mask, p_safe * ask_sizes, 0.0), axis=1)
    return qty, usd


def move_cost_vectorized(
    ask_prices: np.ndarray,
    ask_sizes: np.ndarray,
    mid_prices: np.ndarray,
    delta_p: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized move cost for shape (N, K) books (exact integer-micro ticks)."""
    a1 = ask_prices[:, 0:1]
    m0 = mid_prices[:, None]
    valid = (ask_sizes > 0.0) & np.isfinite(ask_prices)
    p_safe = np.where(valid, ask_prices, 0.0)
    p_mu = _to_micro_array(p_safe)
    target_mu = _to_micro_array(a1) + _to_micro_scalar(delta_p)
    mask = valid & (p_mu < target_mu)
    q_req = np.sum(np.where(mask, ask_sizes, 0.0), axis=1)
    c_total = np.sum(np.where(mask, p_safe * ask_sizes, 0.0), axis=1)
    c_excess = np.sum(np.where(mask, (p_safe - a1) * ask_sizes, 0.0), axis=1)
    exp_loss = np.sum(np.where(mask, (p_safe - m0) * ask_sizes, 0.0), axis=1)
    return q_req, c_total, c_excess, exp_loss


def fixed_size_slippage_vectorized(
    ask_prices: np.ndarray,
    ask_sizes: np.ndarray,
    order_size: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized fixed-size buy walk for shape (N, K) books."""
    valid = (ask_sizes > 0.0) & np.isfinite(ask_prices)
    sizes = np.where(valid, ask_sizes, 0.0)
    prices = np.where(valid, ask_prices, 0.0)
    a1 = ask_prices[:, 0]

    cum_q = np.cumsum(sizes, axis=1)
    prev_q = np.concatenate([np.zeros((sizes.shape[0], 1)), cum_q[:, :-1]], axis=1)
    take = np.clip(order_size - prev_q, 0.0, sizes)
    can_fill = cum_q[:, -1] >= order_size - 1e-12

    spent = np.sum(take * prices, axis=1)
    vwap = np.where(can_fill, spent / order_size, np.nan)
    slippage = np.where(can_fill, vwap - a1, np.nan)

    # Marginal fill level: first index where cum_q >= order_size - 1e-12
    reached = cum_q >= order_size - 1e-12
    first_idx = np.argmax(reached, axis=1)
    marg_price = prices[np.arange(sizes.shape[0]), first_idx]
    marg_move = np.where(can_fill, marg_price - a1, np.nan)
    return can_fill, vwap, slippage, marg_move


def budget_move_vectorized(
    ask_prices: np.ndarray,
    ask_sizes: np.ndarray,
    budget_usd: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized fixed-USD-budget market buy walk for shape (N, K) books."""
    n, k_len = ask_prices.shape
    valid = (ask_sizes > 0.0) & np.isfinite(ask_prices)
    sizes = np.where(valid, ask_sizes, 0.0)
    prices = np.where(valid, ask_prices, 0.0)
    level_costs = prices * sizes
    a1 = ask_prices[:, 0]

    cum_cost = np.cumsum(level_costs, axis=1)
    prev_cost = np.concatenate([np.zeros((n, 1)), cum_cost[:, :-1]], axis=1)
    rem_before = np.maximum(0.0, budget_usd - prev_cost)

    fully_cleared = valid & (rem_before >= level_costs - 1e-12)
    partial_usd = np.where(valid & (~fully_cleared), rem_before, 0.0)
    # Only the FIRST non-cleared valid level receives partial_usd
    not_cleared_valid = valid & (~fully_cleared)
    has_remaining = np.any(not_cleared_valid, axis=1)
    first_rem_idx = np.argmax(not_cleared_valid, axis=1)

    shares = np.sum(np.where(fully_cleared, sizes, 0.0), axis=1)
    row_idx = np.arange(n)
    rem_p = prices[row_idx, first_rem_idx]
    rem_u = partial_usd[row_idx, first_rem_idx]
    shares = np.where(has_remaining & (rem_p > 0), shares + rem_u / np.where(rem_p > 0, rem_p, 1.0), shares)

    # Post-trade best ask: price of first non-cleared valid level, or min(1, last_valid_p + 0.01)
    rev_valid = valid[:, ::-1]
    last_valid_idx = k_len - 1 - np.argmax(rev_valid, axis=1)
    last_valid_p = prices[row_idx, last_valid_idx]
    exhausted_post = np.minimum(1.0, last_valid_p + 0.01)
    post_ask = np.where(has_remaining, rem_p, exhausted_post)
    return post_ask - a1, shares


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Exact Closed-Form Uniform-CLOB & LMSR Analytical Foils + Displayed-Price Helpers
# ---------------------------------------------------------------------------

def uniform_clob_move_cost(
    a1: np.ndarray | float,
    delta_p: float,
    L05: np.ndarray | float,
    tick: float = 0.01,
    spread: float = 0.01,
) -> Tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    """Exact closed-form move costs for a deterministic uniform 1c-grid CLOB.

    Each tick level carries v_k = L05 / 5 contracts (gamma = 0). Moving the ask
    by delta_p = m * tick clears m levels {a1, ..., a1 + (m-1)*tick}.
    Returns (c_total, c_excess, exp_loss).
    """
    m = int(round(delta_p / tick))
    a1a = np.asarray(a1, dtype=float)
    La = np.asarray(L05, dtype=float)
    q_req = La * (m / 5.0)
    avg_walk = 0.5 * (m - 1) * tick
    c_total = q_req * (a1a + avg_walk)
    c_excess = q_req * avg_walk
    exp_loss = q_req * (0.5 * spread + avg_walk)
    return c_total, c_excess, exp_loss


def uniform_clob_threshold_Lstar(
    a1: float,
    delta_p: float,
    budget_usd: float,
    cost_type: str = "gross",
    tick: float = 0.01,
    spread: float = 0.01,
) -> float:
    """Closed-form depth threshold L* for a deterministic uniform CLOB."""
    c_unit, _, el_unit = uniform_clob_move_cost(a1, delta_p, 1.0, tick=tick, spread=spread)
    denom = float(c_unit) if cost_type == "gross" else float(el_unit)
    return float(budget_usd / denom) if denom > 0.0 else float("nan")


def lmsr_equal_depth_b(L_delta: np.ndarray | float, p0: np.ndarray | float, delta: float) -> np.ndarray | float:
    """LMSR liquidity parameter b matching CLOB band depth L_delta on [p0, p0 + delta].

    Domain: 0 < p0 and p0 + delta < 1. Returns NaN outside domain.
    """
    p0a = np.asarray(p0, dtype=float)
    p1 = p0a + delta
    La = np.asarray(L_delta, dtype=float)
    valid = (p0a > 0.0) & (p1 < 1.0)
    safe_p0 = np.where(valid, p0a, 0.5)
    safe_p1 = np.where(valid, p1, 0.55)
    denom = np.log((safe_p1 * (1.0 - safe_p0)) / (safe_p0 * (1.0 - safe_p1)))
    res = np.where(valid, La / denom, np.nan)
    return float(res) if np.ndim(res) == 0 else res


def lmsr_move_cost(p0: np.ndarray | float, delta_p: float, b: np.ndarray | float) -> np.ndarray | float:
    """Exact total USD outlay C_b(q1) - C_b(q0) to move LMSR price from p0 to p0 + delta_p."""
    p0a = np.asarray(p0, dtype=float)
    ba = np.asarray(b, dtype=float)
    valid = (p0a > 0.0) & (p0a + delta_p < 1.0)
    safe_p0 = np.where(valid, p0a, 0.5)
    res = np.where(valid, ba * np.log((1.0 - safe_p0) / (1.0 - safe_p0 - delta_p)), np.nan)
    return float(res) if np.ndim(res) == 0 else res


def lmsr_expected_loss(p0: np.ndarray | float, delta_p: float, b: np.ndarray | float) -> np.ndarray | float:
    """Exact expected manipulation loss b * D_KL(p0 || p0 + delta_p) under LMSR."""
    p0a = np.asarray(p0, dtype=float)
    ba = np.asarray(b, dtype=float)
    p1 = p0a + delta_p
    valid = (p0a > 0.0) & (p1 < 1.0)
    safe_p0 = np.where(valid, p0a, 0.5)
    safe_p1 = np.where(valid, p1, 0.55)
    kl = safe_p0 * np.log(safe_p0 / safe_p1) + (1.0 - safe_p0) * np.log((1.0 - safe_p0) / (1.0 - safe_p1))
    res = np.where(valid, ba * kl, np.nan)
    return float(res) if np.ndim(res) == 0 else res


def lmsr_threshold_Lstar(
    p0: float,
    delta_p: float,
    budget_usd: float,
    cost_type: str = "gross",
    delta_band: float = 0.05,
) -> float:
    """Exact equal-depth LMSR threshold L*(delta_p, B; p0) for gross outlay or KL loss."""
    if p0 <= 0.0 or p0 + max(delta_band, delta_p) >= 1.0:
        return float("nan")
    b1 = float(lmsr_equal_depth_b(1.0, p0, delta_band))
    unit_cost = (
        float(lmsr_move_cost(p0, delta_p, b1))
        if cost_type == "gross"
        else float(lmsr_expected_loss(p0, delta_p, b1))
    )
    return float(budget_usd / unit_cost) if unit_cost > 0.0 else float("nan")


def conservative_order_stat_quantile(
    values: np.ndarray,
    q_num: int,
    q_den: int = 100,
) -> float:
    """Exact infimum denominator Q^+_{1-q}(c) = c_{(floor((1-q)*M) + 1)} for Eq. (4).

    For an empirical pool c_(1) <= ... <= c_(M) of unit-depth costs, solving
        L*_q = inf { L > 0 : (1/M) * sum_j 1(L * c_j >= B) >= q }
    requires at least k_need = ceil(q * M) shapes to satisfy c_j >= B / L.
    In 0-based indexing, the exact threshold order statistic sits at
    idx = M - k_need = floor((1 - q) * M), guaranteeing finite-sample coverage >= q.
    """
    arr = np.sort(np.asarray(values, dtype=float))
    m = len(arr)
    if m == 0:
        return float("nan")
    k_need = (q_num * m + q_den - 1) // q_den
    idx0 = max(0, min(m - 1, m - k_need))
    return float(arr[idx0])


def displayed_price_mid1c_attack(
    c_total_1c: np.ndarray,
    c_total_2c: np.ndarray,
    spread_usd: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Map best-ask walk costs into Polymarket's displayed-price rules for a +1c move.

    Polymarket displays the bid-ask midpoint when spread <= $0.10, and the last
    traded price when spread > $0.10 (mutually exclusive micro-dollar partition):
      - Last-trade regime (s0 > $0.10): a minimal-size fill resets displayed price
        (ask-walk outlay ~ 0; passive quote narrowing to <= $0.10 also switches to mid).
      - Wide-midpoint zero-execution regime ($0.03 <= s0 <= $0.10): posting a
        non-marketable inside bid at b1 + $0.02 <= a1 - $0.01 shifts m0 by +1c
        with zero immediate execution outlay.
      - Sub-3c wide regime ($0.02 <= s0 < $0.03): best non-marketable bid a1 - $0.01
        raises m0 by at most +0.5c (display impact depends on undisclosed rounding);
        a full +1c shift requires lifting the touch (C_total(1c)) plus a resting bid.
      - Intermediate derived spread ($0.01 < s0 < $0.02): window-averaged spread
        between 1c and 2c ticks; active +1c shift costs C_total(1c).
      - Tight 1c-spread regime (s0 == $0.01):
          * Passive-bid (frozen b1) bound requires walking 2c on the ask: C_total(2c).
          * Active lift-touch-then-bid attack lifts a1 (cost C_total(1c)) and posts
            a bid at old a1, shifting m0 by +1c for immediate outlay C_total(1c).
    """
    sp_mu = _to_micro_array(spread_usd)
    is_last_trade = sp_mu > _to_micro_scalar(0.10)
    is_wide_mid_3c = (~is_last_trade) & (sp_mu >= _to_micro_scalar(0.03))
    is_sub3c_wide = (sp_mu >= _to_micro_scalar(0.02)) & (sp_mu < _to_micro_scalar(0.03))
    is_between_1c_2c = (sp_mu > _to_micro_scalar(0.01)) & (sp_mu < _to_micro_scalar(0.02))
    is_tight_1c = sp_mu <= _to_micro_scalar(0.01)
    passive_bid = np.where(is_last_trade, 0.0, c_total_2c)
    lift_and_bid = np.where(is_last_trade | is_wide_mid_3c, 0.0, c_total_1c)
    return {
        "is_last_trade_regime": is_last_trade,
        "is_wide_mid_regime": is_wide_mid_3c,
        "is_sub3c_wide_regime": is_sub3c_wide,
        "is_between_1c_2c_regime": is_between_1c_2c,
        "is_tight_1c_regime": is_tight_1c,
        "passive_bid_1c_mid_cost": passive_bid,
        "lift_and_bid_1c_mid_cost": lift_and_bid,
    }


def lmsr_fixed_size_slippage(
    p0: np.ndarray | float,
    order_size: float,
    b: np.ndarray | float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact LMSR per-contract slippage S(Q | b) and marginal price move Delta_p(Q | b).

    Buying Q YES shares from q0 = b ln(p0/(1-p0)) shifts price to
        p1 = 1 / (1 + ((1-p0)/p0) * exp(-Q/b))
    at total cost
        C = b * ln(1 - p0 + p0 * exp(Q/b))  [computed stably via logaddexp].
    """
    p0a = np.asarray(p0, dtype=float)
    ba = np.asarray(b, dtype=float)
    x = order_size / ba
    # Stable computation of ln((1 - p0) + p0 * exp(x))
    log_term = np.logaddexp(np.log(1.0 - p0a), np.log(p0a) + x)
    total_cost = ba * log_term
    vwap = total_cost / order_size
    slippage = vwap - p0a

    # Stable post-trade marginal price p1 = p0*exp(x) / ((1-p0) + p0*exp(x))
    p1 = np.exp(np.log(p0a) + x - log_term)
    marg_move = p1 - p0a
    return slippage, marg_move


# ---------------------------------------------------------------------------
# Verification Gates (Vectorized Equivalence < 1e-12 + SymPy Proofs)
# ---------------------------------------------------------------------------

def verify_reference_vectorized_equivalence(seed: int = 42, n_books: int = 500) -> Dict[str, float]:
    """Verify exact equivalence (< 1e-12) between reference loops and vectorized engine."""
    rng = np.random.default_rng(seed)
    k_levels = 30
    a1 = rng.uniform(0.10, 0.70, size=n_books)
    a1 = np.round(a1 * 100.0) / 100.0
    m0 = a1 - 0.005 * rng.choice([1.0, 2.0, 4.0], size=n_books)
    ticks = np.arange(k_levels)[None, :] * 0.01
    ask_prices = np.minimum(0.99, a1[:, None] + ticks)
    # Include zero-size sparse gaps and heavy tails
    ask_sizes = rng.gamma(shape=1.5, scale=400.0, size=(n_books, k_levels))
    gap_mask = rng.random(size=(n_books, k_levels)) < 0.15
    gap_mask[:, 0] = False  # best ask is always populated
    ask_sizes[gap_mask] = 0.0
    # Ensure monotonic unique prices up to 0.99 (mask duplicates beyond 0.99)
    dup = np.concatenate([np.zeros((n_books, 1), dtype=bool), ask_prices[:, 1:] <= ask_prices[:, :-1] + 1e-12], axis=1)
    ask_sizes[dup] = 0.0

    diffs: Dict[str, float] = {}

    # 1. Band depth (best-ask anchored & mid-anchored)
    for delta in (0.01, 0.05, 0.10):
        vq, vu = band_depth_vectorized(ask_prices, ask_sizes, delta)
        rq = np.empty(n_books)
        ru = np.empty(n_books)
        for i in range(n_books):
            rq[i], ru[i] = band_depth_reference(ask_prices[i], ask_sizes[i], delta)
        diffs[f"band_qty_d{int(delta*100)}"] = float(np.max(np.abs(vq - rq)))
        diffs[f"band_usd_d{int(delta*100)}"] = float(np.max(np.abs(vu - ru)))

    vq_m, vu_m = band_depth_vectorized(ask_prices, ask_sizes, 0.05, anchor_prices=m0, inclusive_upper=True)
    rq_m = np.empty(n_books)
    ru_m = np.empty(n_books)
    for i in range(n_books):
        rq_m[i], ru_m[i] = band_depth_reference(ask_prices[i], ask_sizes[i], 0.05, anchor_price=m0[i], inclusive_upper=True)
    diffs["band_mid_qty_d5"] = float(np.max(np.abs(vq_m - rq_m)))
    diffs["band_mid_usd_d5"] = float(np.max(np.abs(vu_m - ru_m)))

    # 2. Move costs
    for dp in (0.01, 0.02, 0.05, 0.10):
        vq, vc, ve, vl = move_cost_vectorized(ask_prices, ask_sizes, m0, dp)
        rq, rc, re_, rl = [np.empty(n_books) for _ in range(4)]
        for i in range(n_books):
            rq[i], rc[i], re_[i], rl[i] = move_cost_reference(ask_prices[i], ask_sizes[i], m0[i], dp)
        diffs[f"move_q_dp{int(dp*100)}"] = float(np.max(np.abs(vq - rq)))
        diffs[f"move_ctot_dp{int(dp*100)}"] = float(np.max(np.abs(vc - rc)))
        diffs[f"move_cexc_dp{int(dp*100)}"] = float(np.max(np.abs(ve - re_)))
        diffs[f"move_loss_dp{int(dp*100)}"] = float(np.max(np.abs(vl - rl)))

    # 3. Fixed-size slippage
    for q_sz in (1000.0, 10000.0):
        vf, vv, vs, vm = fixed_size_slippage_vectorized(ask_prices, ask_sizes, q_sz)
        rf = np.empty(n_books, dtype=bool)
        rv, rs, rm = [np.empty(n_books) for _ in range(3)]
        for i in range(n_books):
            rf[i], rv[i], rs[i], rm[i] = fixed_size_slippage_reference(ask_prices[i], ask_sizes[i], q_sz)
        assert np.array_equal(vf, rf), f"Fill mask mismatch for Q={q_sz}"
        diffs[f"slip_vwap_Q{int(q_sz)}"] = float(np.max(np.abs(vv[vf] - rv[rf]))) if np.any(vf) else 0.0
        diffs[f"slip_s_Q{int(q_sz)}"] = float(np.max(np.abs(vs[vf] - rs[rf]))) if np.any(vf) else 0.0
        diffs[f"slip_marg_Q{int(q_sz)}"] = float(np.max(np.abs(vm[vf] - rm[rf]))) if np.any(vf) else 0.0

    # 4. Fixed-budget move
    for bud in (3500.0, 25000.0):
        vdp, vsh = budget_move_vectorized(ask_prices, ask_sizes, bud)
        rdp, rsh = np.empty(n_books), np.empty(n_books)
        for i in range(n_books):
            rdp[i], rsh[i] = budget_move_reference(ask_prices[i], ask_sizes[i], bud)
        diffs[f"bud_dp_B{int(bud)}"] = float(np.max(np.abs(vdp - rdp)))
        diffs[f"bud_sh_rel_B{int(bud)}"] = float(
            np.max(np.abs(vsh - rsh) / np.maximum(1.0, np.abs(rsh)))
        )

    # Also compute normalized relative diff for large-magnitude share/USD totals
    rel_diffs: Dict[str, float] = {}
    for delta in (0.01, 0.05, 0.10):
        vq, vu = band_depth_vectorized(ask_prices, ask_sizes, delta)
        rq = np.array([band_depth_reference(ask_prices[i], ask_sizes[i], delta)[0] for i in range(n_books)])
        ru = np.array([band_depth_reference(ask_prices[i], ask_sizes[i], delta)[1] for i in range(n_books)])
        rel_diffs[f"band_qty_rel_d{int(delta*100)}"] = float(np.max(np.abs(vq - rq) / np.maximum(1.0, np.abs(rq))))
        rel_diffs[f"band_usd_rel_d{int(delta*100)}"] = float(np.max(np.abs(vu - ru) / np.maximum(1.0, np.abs(ru))))

    for dp in (0.01, 0.02, 0.05, 0.10):
        vq, vc, ve, vl = move_cost_vectorized(ask_prices, ask_sizes, m0, dp)
        res_ref = np.array([move_cost_reference(ask_prices[i], ask_sizes[i], m0[i], dp) for i in range(n_books)])
        rel_diffs[f"move_q_rel_dp{int(dp*100)}"] = float(np.max(np.abs(vq - res_ref[:, 0]) / np.maximum(1.0, np.abs(res_ref[:, 0]))))
        rel_diffs[f"move_c_rel_dp{int(dp*100)}"] = float(np.max(np.abs(vc - res_ref[:, 1]) / np.maximum(1.0, np.abs(res_ref[:, 1]))))
        rel_diffs[f"move_e_rel_dp{int(dp*100)}"] = float(np.max(np.abs(ve - res_ref[:, 2]) / np.maximum(1.0, np.abs(res_ref[:, 2]))))
        rel_diffs[f"move_l_rel_dp{int(dp*100)}"] = float(np.max(np.abs(vl - res_ref[:, 3]) / np.maximum(1.0, np.abs(res_ref[:, 3]))))

    # Exhaustive exact cent-grid boundary verification (covers a1=0.07 + 0.05 == 0.12 etc.)
    cent_grid_errors = 0
    for a1_c in range(1, 95):
        a1_val = a1_c / 100.0
        k_max = 100 - a1_c
        prices = np.array([(a1_c + j) / 100.0 for j in range(k_max)], dtype=float)
        sizes = np.ones(k_max, dtype=float)
        for d_c in (1, 2, 5, 10):
            if a1_c + d_c <= 100:
                q_ref, _ = band_depth_reference(prices, sizes, d_c / 100.0)
                q_vec, _ = band_depth_vectorized(prices[None, :], sizes[None, :], d_c / 100.0)
                if int(round(q_ref)) != d_c or int(round(float(q_vec[0]))) != d_c:
                    cent_grid_errors += 1

    # Exhaustive exact Eq. (4) order-statistic quantile infimum verification
    quantile_inf_errors = 0
    rng_q = np.random.default_rng(seed + 999)
    for m_test in (4, 19, 28, 33, 40, 54, 76, 207, 300, 462, 509, 1000):
        c_test = np.sort(rng_q.uniform(0.01, 0.99, size=m_test))
        for q_num in (50, 90, 95):
            c_star = conservative_order_stat_quantile(c_test, q_num, 100)
            L_star = 3500.0 / c_star
            cov_at = float(np.mean(L_star * c_test >= 3500.0 - 1e-12))
            # Just below L_star must drop below q (assuming unique draws)
            cov_below = float(np.mean((L_star * (1.0 - 1e-9)) * c_test >= 3500.0))
            if cov_at < q_num / 100.0 - 1e-15 or cov_below >= q_num / 100.0:
                quantile_inf_errors += 1

    # Unit-scale absolute diffs (prices, moves, slippage) and relative diffs for totals
    unit_abs_keys = [k for k in diffs if k.startswith(("slip_", "bud_dp_"))]
    max_unit_abs = max(diffs[k] for k in unit_abs_keys)
    max_rel = max(max(rel_diffs.values()), diffs["bud_sh_rel_B3500"], diffs["bud_sh_rel_B25000"])
    max_all_abs = max(diffs.values())

    summary = {
        "max_unit_abs_diff": float(max_unit_abs),
        "max_rel_diff": float(max_rel),
        "max_raw_abs_diff": float(max_all_abs),
        "cent_grid_boundary_errors": int(cent_grid_errors),
        "quantile_infimum_errors": int(quantile_inf_errors),
        "n_books_tested": int(n_books),
    }
    if max_unit_abs >= 1e-12 or max_rel >= 1e-12 or cent_grid_errors > 0 or quantile_inf_errors > 0:
        raise AssertionError(
            f"Reference vs vectorized equivalence failed: "
            f"max_unit_abs={max_unit_abs:.3e}, max_rel={max_rel:.3e}, "
            f"cent_grid_errors={cent_grid_errors}, quantile_inf_errors={quantile_inf_errors}"
        )
    return summary


def verify_symbolic_identities() -> Dict[str, bool]:
    """Symbolically verify LMSR, uniform-CLOB, and power-law impact identities with SymPy.

    Uses logistic parameterization p0 = 1/(1+exp(-x0)), p1 = 1/(1+exp(-(x0+h)))
    so 0 < p0 < p1 < 1 holds strictly without unconstrained log simplifications.
    """
    b, q_sym, Q, L, delta, a1, tau = sp.symbols("b q_sym Q L delta a1 tau", positive=True, real=True)
    x0 = sp.Symbol("x0", real=True)
    h = sp.Symbol("h", positive=True, real=True)
    g = sp.Symbol("g", real=True, positive=True)  # g = 1 + gamma > 0 (domain gamma > -1)
    gamma = g - 1

    p0 = 1 / (1 + sp.exp(-x0))
    p1 = 1 / (1 + sp.exp(-(x0 + h)))
    q0 = b * x0
    q1 = b * (x0 + h)

    # Identity 1: dC_b/dq == p(q) and p(b*x0) == p0
    C_b = b * sp.log(1 + sp.exp(q_sym / b))
    p_of_q = sp.simplify(sp.diff(C_b, q_sym))
    id1 = sp.simplify(p_of_q.subs(q_sym, q0) - p0) == 0

    # Identity 2: C_b(q1) - C_b(q0) == b * log((1-p0)/(1-p1)) via exact ratio inside log
    arg_lhs = (1 + sp.exp(x0 + h)) / (1 + sp.exp(x0))
    arg_rhs = (1 - p0) / (1 - p1)
    id2 = sp.simplify(arg_lhs / arg_rhs - 1) == 0

    # Identity 3: Expected LMSR loss b*log((1-p0)/(1-p1)) - p0*(q1-q0) == b*D_KL(p0 || p1)
    # Equivalently, (1-p0)/(1-p1) * exp(-p0*h) == (p0/p1)^p0 * ((1-p0)/(1-p1))^(1-p0),
    # i.e. ((1-p0)/(1-p1))^p0 * (p1/p0)^p0 * exp(-p0*h) == 1, i.e. [(p1/(1-p1))/(p0/(1-p0))] * exp(-h) == 1.
    odds_ratio = (p1 / (1 - p1)) / (p0 / (1 - p0))
    id3 = sp.simplify(odds_ratio * sp.exp(-h) - 1) == 0

    # Identity 4: LMSR share density dq/dp == b/(p(1-p)) and dollar density p*dq/dp == b/(1-p) (strictly increasing)
    p_s = sp.Symbol("p_s", positive=True)
    q_s = b * sp.log(p_s / (1 - p_s))
    rho_share = sp.simplify(sp.diff(q_s, p_s))
    rho_dollar = sp.simplify(p_s * rho_share)
    id4a = sp.simplify(rho_share - b / (p_s * (1 - p_s))) == 0
    id4b = sp.simplify(rho_dollar - b / (1 - p_s)) == 0
    id4c = sp.simplify(sp.diff(rho_dollar, p_s) - b / (1 - p_s) ** 2) == 0  # strictly > 0 on (0,1)

    # Identity 5: Small-Q LMSR slippage S(Q | b) = p_s*(1-p_s)*Q/(2*b) + O(Q^2)
    cost_Q = b * sp.log((1 - p_s) + p_s * sp.exp(Q / b))
    slip_Q = cost_Q / Q - p_s
    series_slip = sp.series(slip_Q, Q, 0, 2).removeO()
    id5 = sp.simplify(series_slip - p_s * (1 - p_s) * Q / (2 * b)) == 0

    # Identity 6: Power-law virtual impact (Maslov-Mills / CKS) for gamma > -1 (g = 1 + gamma > 0)
    u = sp.Symbol("u", positive=True, real=True)
    x = sp.Symbol("x", positive=True, real=True)
    rho_u = g * (L / delta) * (u / delta) ** gamma
    band_int = sp.simplify(sp.integrate(rho_u, (u, 0, delta)))
    id6a = sp.simplify(band_int - L) == 0

    Q_of_u = sp.simplify(sp.integrate(rho_u.subs(u, x), (x, 0, u)))
    u_of_Q = delta * (Q / L) ** (1 / g)
    id6b = sp.simplify(Q_of_u.subs(u, u_of_Q) - Q) == 0

    excess_int = sp.simplify(sp.integrate(x * rho_u.subs(u, x), (x, 0, u_of_Q)))
    slip_clob = sp.simplify(excess_int / Q)
    expected_slip = (g / (g + 1)) * u_of_Q
    id6c = sp.simplify(slip_clob - expected_slip) == 0

    # Identity 7: Degree-one homogeneity of power-law primal expenditure in L for every gamma > -1
    dp = sp.Symbol("dp", positive=True, real=True)
    c_primal = sp.simplify(sp.integrate((a1 + x) * rho_u.subs(u, x), (x, 0, dp)))
    c_expected = L * (dp / delta) ** g * (a1 * (g + 1) + g * dp) / (g + 1)
    id7 = sp.simplify(c_primal - c_expected) == 0

    # Identity 8: Uniform 1c-grid CLOB closed form for m = 5 levels
    sum_5 = sum((a1 + j * tau) * (L / 5) for j in range(5))
    id8 = sp.simplify(sum_5 - L * (a1 + 2 * tau)) == 0

    checks = {
        "lmsr_inverse_price": bool(id1),
        "lmsr_move_cost_closed_form": bool(id2),
        "lmsr_expected_loss_kl": bool(id3),
        "lmsr_share_density": bool(id4a),
        "lmsr_dollar_density": bool(id4b),
        "lmsr_dollar_density_monotone": bool(id4c),
        "lmsr_small_Q_slippage": bool(id5),
        "clob_powerlaw_band_norm": bool(id6a),
        "clob_powerlaw_impact_duality": bool(id6b),
        "clob_powerlaw_slippage_ratio": bool(id6c),
        "clob_primal_homogeneity_in_L": bool(id7),
        "uniform_clob_5c_closed_form": bool(id8),
    }
    if not all(checks.values()):
        raise AssertionError(f"SymPy symbolic check failed: {checks}")
    return checks


if __name__ == "__main__":
    eq = verify_reference_vectorized_equivalence()
    sym = verify_symbolic_identities()
    print(
        f"Equivalence PASS (max_unit_abs={eq['max_unit_abs_diff']:.3e}, "
        f"max_rel={eq['max_rel_diff']:.3e})"
    )
    print(f"SymPy PASS ({sum(sym.values())}/{len(sym)} identities verified)")
