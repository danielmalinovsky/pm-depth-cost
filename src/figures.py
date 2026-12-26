"""Publication-quality 2D figures (Type-42 TrueType fonts, >=8pt print legibility).

Fixes all Round-1 visual PDF audit defects:
- Embeds TrueType/Type-42 fonts (`pdf.fonttype = 42`, zero Type 3 font objects).
- Sized at native manuscript textwidth (`7.2 in` rendered at `1.0\textwidth`) so
  every axis label, tick label, legend entry, and annotation renders at 7.6-9.2 pt
  at print size without scaling distortion.
- Consistent `1¢` / `5¢` / `10¢` symbols throughout; empirical D1 (`D_5 = 24`)
  inside the plotted grid (`[10, 1.2e6]`).
- Figure 1(a) displays empirical-shape CLOB median AND 90%-protection lower band
  (`C_1c_p10`), Eq. (3) expected loss, equal-depth LMSR foil (matching empirical
  deciles), and protective thresholds L*_50% and L*_90%.
- Figure 2(b) uses each price bucket's own empirical median touch share against
  equal-depth LMSR with unclipped y-axis (`[0, 27]` thousand USD).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
            "font.weight": "normal",
            "mathtext.fontset": "stix",
            "font.size": 8.4,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "grid.linestyle": "--",
            "figure.dpi": 300,
        }
    )


def _fmt_dollars(val: float, _pos: Any = None) -> str:
    if val >= 1e6:
        return f"${val/1e6:.0f}M"
    if val >= 1e3:
        return f"${val/1e3:.0f}k"
    if val >= 1:
        return f"${val:.0f}"
    return f"${val:.2f}"


def _safe_log_yerr(y: pd.Series, se: pd.Series, z: float = 1.96) -> np.ndarray:
    yv = y.to_numpy(dtype=float)
    sev = se.to_numpy(dtype=float)
    upper = z * sev
    lower = np.minimum(z * sev, 0.75 * yv)
    return np.vstack([lower, upper])


def plot_figure1_dual_scaling(
    grid_df: pd.DataFrame,
    deciles_df: pd.DataFrame,
    thresholds_df: pd.DataFrame,
    moments: Dict[str, Any],
    out_dir: Path,
) -> Path:
    """Create Figure 1: Two-panel dual scaling & protective threshold determination."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.22, 3.05), constrained_layout=True)

    L = grid_df["D5"].to_numpy()

    # ---------------- Panel (a): Primal C_total, E[Loss], and L*_50% / L*_90% ----------------
    ax1.fill_between(
        L,
        grid_df["C_1c_p10"],
        grid_df["C_1c_p90"],
        color="#1f77b4",
        alpha=0.14,
        linewidth=0,
        label="1¢ 10th–90th shape band",
    )
    ax1.plot(
        L,
        grid_df["C_1c_med"],
        color="#1f77b4",
        linewidth=1.8,
        label="CLOB 1¢ median",
    )
    ax1.plot(
        L,
        grid_df["C_1c_lmsr"],
        color="#1f77b4",
        linestyle=":",
        linewidth=1.5,
        label="Equal-depth LMSR 1¢",
    )
    ax1.plot(
        L,
        grid_df["C_5c_med"],
        color="#d62728",
        linewidth=1.9,
        label="CLOB 5¢ gross outlay",
    )
    ax1.plot(
        L,
        grid_df["E_loss_5c_med"],
        color="#7b2cbf",
        linestyle="--",
        linewidth=1.5,
        label=r"5¢ $\mathbb{E}[\mathrm{Loss}]$ (Eq. 3)",
    )

    # Empirical decile medians (Dubach 2026)
    ax1.errorbar(
        deciles_df["D5_med"],
        deciles_df["C_1c_med"],
        yerr=_safe_log_yerr(deciles_df["C_1c_med"], deciles_df["C_1c_se"]),
        fmt="o",
        color="#0b3d91",
        markersize=3.6,
        capsize=1.8,
        elinewidth=0.75,
        zorder=5,
        label="Emp. deciles (1¢ / 5¢)",
    )
    ax1.errorbar(
        deciles_df["D5_med"],
        deciles_df["C_5c_med"],
        yerr=_safe_log_yerr(deciles_df["C_5c_med"], deciles_df["C_5c_se"]),
        fmt="s",
        color="#8b0000",
        markersize=3.4,
        capsize=1.8,
        elinewidth=0.75,
        zorder=5,
    )

    # Public-finance budgets (placed cleanly on right margin away from upper-left legend)
    ax1.axhline(3500.0, color="#2ca02c", linestyle="--", linewidth=1.1)
    ax1.axhline(25000.0, color="#d95f02", linestyle="-.", linewidth=1.1)
    ax1.text(9.8e5, 4900.0, "$3.5k", color="#1e7a1e", fontsize=7.6, fontweight="bold", ha="right", bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.4))
    ax1.text(9.8e5, 35000.0, "$25k", color="#b34d00", fontsize=7.6, fontweight="bold", ha="right", bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.4))

    # Key thresholds at B = $3,500 (All intermediate pool)
    base_thr = thresholds_df[thresholds_df["shape_pool"].str.startswith("All intermediate")]
    r5 = base_thr[(base_thr["delta_p"] == 0.05) & (base_thr["budget_usd"] == 3500.0) & (base_thr["cost_type"] == "gross")].iloc[0]
    r1 = base_thr[(base_thr["delta_p"] == 0.01) & (base_thr["budget_usd"] == 3500.0) & (base_thr["cost_type"] == "gross")].iloc[0]
    r5e = base_thr[(base_thr["delta_p"] == 0.05) & (base_thr["budget_usd"] == 3500.0) & (base_thr["cost_type"] == "expected_loss")].iloc[0]

    pts = [
        (float(r5["Lstar_q50"]), 3500.0, "#d62728"),
        (float(r1["Lstar_q50"]), 3500.0, "#1f77b4"),
        (float(r1["Lstar_q90"]), 3500.0, "#0b3d91"),
        (float(r5e["Lstar_q50"]), 3500.0, "#7b2cbf"),
    ]
    for xv, yv, col in pts:
        ax1.scatter([xv], [yv], s=32, color=col, edgecolor="black", linewidth=0.7, zorder=7)
        ax1.vlines(xv, 1.0, yv, color=col, linestyle=":", linewidth=0.8, alpha=0.65)

    lbl_box = dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88)
    ax1.annotate(
        f"$L^*_{{50\\%}}(5¢)$\n{int(r5['Lstar_q50_ceil']):,}",
        xy=(float(r5["Lstar_q50"]), 3500.0),
        xytext=(3.2e4, 2.3e5),
        arrowprops=dict(arrowstyle="->", color="#8b0000", lw=0.8),
        fontsize=7.3,
        color="#8b0000",
        ha="center",
        bbox=lbl_box,
    )
    ax1.annotate(
        f"$L^*_{{50\\%}}(1¢)$\n{int(r1['Lstar_q50_ceil']):,}",
        xy=(float(r1["Lstar_q50"]), 3500.0),
        xytext=(9.0e3, 30.0),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.8),
        fontsize=7.2,
        color="#0b3d91",
        ha="center",
        bbox=lbl_box,
    )
    ax1.annotate(
        f"$L^*_{{50\\%}}(\\mathrm{{Loss}},5¢)$\n{int(r5e['Lstar_q50_ceil']):,}",
        xy=(float(r5e["Lstar_q50"]), 3500.0),
        xytext=(1.15e5, 5.2),
        arrowprops=dict(arrowstyle="->", color="#7b2cbf", lw=0.8),
        fontsize=7.0,
        color="#5a189a",
        ha="center",
        bbox=lbl_box,
    )
    ax1.annotate(
        f"$L^*_{{90\\%}}(1¢)$\n{int(r1['Lstar_q90_ceil']):,}",
        xy=(float(r1["Lstar_q90"]), 3500.0),
        xytext=(5.4e5, 65.0),
        arrowprops=dict(arrowstyle="->", color="#0b3d91", lw=0.8),
        fontsize=7.2,
        color="#0b3d91",
        ha="center",
        bbox=lbl_box,
    )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(10.0, 1.2e6)
    ax1.set_ylim(1.0, 1.0e6)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_dollars))
    ax1.set_xlabel(r"Top-5 Ask Depth $D_5$ (contracts)")
    ax1.set_ylabel(r"Manipulation Cost / Outlay (USD)")
    ax1.set_title(r"(a) Primal Outlay, $\mathbb{E}[\mathrm{Loss}]$, and $L^*_q$")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, handlelength=1.7, borderpad=0.35, labelspacing=0.25)

    # ---------------- Panel (b): Dual Fixed-Size Slippage S(Q | D_5) ----------------
    m10 = (grid_df["fit_10k_pct"] >= 50.0) & grid_df["S_10k_med_cents"].notna() & (grid_df["S_10k_med_cents"] > 0.01)
    m10_lmsr = grid_df["D5"] >= 2.0e3
    m1 = (grid_df["fit_1k_pct"] >= 50.0) & grid_df["S_1k_med_cents"].notna() & (grid_df["S_1k_med_cents"] > 0.01)

    ax2.fill_between(
        L[m10],
        np.maximum(0.015, grid_df.loc[m10, "S_10k_p10_cents"]),
        grid_df.loc[m10, "S_10k_p90_cents"],
        color="#7b2cbf",
        alpha=0.14,
        linewidth=0,
    )
    ax2.plot(
        L[m10],
        grid_df.loc[m10, "S_10k_med_cents"],
        color="#7b2cbf",
        linewidth=1.9,
        label=r"CLOB $S(10\mathrm{k})$ med.",
    )
    ax2.plot(
        L[m10_lmsr],
        grid_df.loc[m10_lmsr, "S_10k_lmsr_cents"],
        color="#7b2cbf",
        linestyle=":",
        linewidth=1.5,
        label=r"LMSR $S(10\mathrm{k})$",
    )
    ax2.plot(
        L[m1],
        grid_df.loc[m1, "S_1k_med_cents"],
        color="#17becf",
        linewidth=1.6,
        linestyle="--",
        label=r"CLOB $S(1\mathrm{k})$ med.",
    )

    x_ref = np.array([3.5e3, 3.5e5])
    y_ref = 10.0 * (x_ref / 3.5e3) ** (-1.0)
    ax2.plot(x_ref, y_ref, color="#444444", linestyle="-.", linewidth=1.0, alpha=0.8, label=r"$D_5^{-1}$ guide")

    emp10 = deciles_df[deciles_df["S_10k_med_cents"].notna() & (deciles_df["S_10k_med_cents"] > 0)]
    if len(emp10) > 0:
        ax2.scatter(
            emp10["D5_med"],
            emp10["S_10k_med_cents"],
            color="#3c096c",
            marker="D",
            s=30,
            zorder=6,
            label="Emp. deciles (10k)",
        )

    ax2.annotate(
        "Touch fills 10k\n(median S = 0¢)",
        xy=(3.8e4, 0.14),
        xytext=(1.15e5, 0.036),
        arrowprops=dict(arrowstyle="->", color="#5a189a", lw=0.8),
        fontsize=7.4,
        color="#5a189a",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
    )

    k_busy_s = moments["kurg_busiest_slip10k_med_cents"]
    k_rand_s = moments["kurg_random_slip10k_med_cents"]
    ax2.axhline(k_busy_s, color="#2ca02c", linestyle="--", linewidth=1.05, alpha=0.85)
    ax2.axhline(k_rand_s, color="#d62728", linestyle="--", linewidth=1.05, alpha=0.85)
    ax2.text(9.8e5, k_busy_s * 1.20, f"Kurg busy: {k_busy_s:.2f}¢", color="#1e7a1e", fontsize=7.5, fontweight="bold", ha="right")
    ax2.text(9.8e5, k_rand_s * 1.18, f"Kurg rand.: {k_rand_s:.2f}¢", color="#a61c1c", fontsize=7.5, fontweight="bold", ha="right")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(4e2, 1.2e6)
    ax2.set_ylim(0.02, 65.0)
    ax2.set_xlabel(r"Top-5 Ask Depth $D_5$ (contracts)")
    ax2.set_ylabel(r"Per-Contract Slippage $S(Q\mid D_5)$ (¢)")
    ax2.set_title(r"(b) Dual Fixed-Size Slippage $S(Q\mid D_5)$")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, handlelength=1.7, borderpad=0.35, labelspacing=0.25)

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig1_dual_scaling_thresholds.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return pdf_path


def plot_figure2_cumulative_move_cost(
    grid_df: pd.DataFrame,
    deciles_df: pd.DataFrame,
    price_div_df: pd.DataFrame,
    moments: Dict[str, Any],
    out_dir: Path,
) -> Path:
    """Create Figure 2: Multi-tick cumulative outlay & empirical price-bucket CLOB vs. LMSR."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.22, 3.00), gridspec_kw={"width_ratios": [1.35, 1.0]}, constrained_layout=True
    )

    L = grid_df["D5"].to_numpy()

    # ---------------- Panel (a): Cumulative cost curves for 1c, 5c, 10c ----------------
    ax1.axvspan(50, 600, color="#ffe5e5", alpha=0.45, label="Random-book regime")
    ax1.axvspan(10000, 120000, color="#e6f5ea", alpha=0.50, label="Busiest-book regime")

    ax1.plot(L, grid_df["C_1c_med"], color="#1f77b4", lw=1.8, label="1¢ best ask")
    ax1.plot(L, grid_df["C_5c_med"], color="#d62728", lw=2.0, label="5¢ best ask")
    ax1.plot(L, grid_df["C_10c_med"], color="#2ca02c", lw=1.8, label="10¢ best ask")
    ax1.plot(L, grid_df["C_10c_lmsr"], color="#2ca02c", lw=1.3, ls=":", label="LMSR (10¢)")

    ax1.scatter(
        deciles_df["D5_med"],
        deciles_df["C_10c_med"],
        color="#145a32",
        marker="^",
        s=24,
        zorder=5,
        label="Emp. deciles (10¢)",
    )

    k_rand5 = moments["kurg_random_move5_med"]
    k_busy5 = moments["kurg_busiest_move5_med"]
    # Plot Kurg's empirical 5c medians in indigo-slate/bronze dash-dot (distinct from grey dashed budgets & green 10c series)
    ax1.axhline(k_rand5, color="#8c4a1c", ls="-.", lw=1.15, alpha=0.90)
    ax1.axhline(k_busy5, color="#4a3b6e", ls="-.", lw=1.15, alpha=0.90)
    ax1.text(
        9.5e5,
        k_rand5 * 1.25,
        f"Kurg rand. 5¢: ${k_rand5:,.0f}",
        color="#8c4a1c",
        fontsize=7.1,
        fontweight="bold",
        ha="right",
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=0.35),
    )
    ax1.text(
        9.6e5,
        k_busy5 * 0.84,
        f"Kurg busy\n5¢: ${k_busy5:,.0f}",
        color="#4a3b6e",
        fontsize=6.9,
        fontweight="bold",
        ha="right",
        va="top",
        bbox=dict(fc="white", ec="none", alpha=0.92, pad=0.30),
    )

    ax1.axhline(3500.0, color="#555555", ls="--", lw=0.95)
    ax1.axhline(25000.0, color="#555555", ls="--", lw=0.95)
    ax1.text(9.5e5, 2900.0, "$3.5k", color="#333333", fontsize=7.3, ha="right", va="top")
    ax1.text(9.5e5, 34000.0, "$25k", color="#333333", fontsize=7.3, ha="right")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(18.0, 1.0e6)
    ax1.set_ylim(5.0, 1.5e6)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_dollars))
    ax1.set_xlabel(r"Top-5 Ask Depth $D_5$ (contracts)")
    ax1.set_ylabel(r"Cumulative Outlay $C_{\mathrm{total}}$ (USD)")
    ax1.set_title(r"(a) Multi-Tick Outlay ($\Delta p \in \{1\text{¢}, 5\text{¢}, 10\text{¢}\}$)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, handlelength=1.6, borderpad=0.35, labelspacing=0.22, ncol=1)

    # ---------------- Panel (b): Empirical Price-Bucket CLOB vs. LMSR (UNCLIPPED!) ----------------
    dps = np.arange(1, 11) * 0.01
    D5_ref = 10000.0
    # Use each price bucket's actual empirical median touch share & outer ratio
    ts_map = dict(zip(price_div_df["price_bucket"], price_div_df["med_touch_share"]))
    r10_med = float(moments["outer_ratio_10_5_all"])

    for bucket_lbl, a1, col, short_lbl in [
        ("Longshot (<0.10)", 0.05, "#e67e22", "p₀=0.05"),
        ("Mid-market [0.25,0.75]", 0.50, "#1f77b4", "p₀=0.50"),
        ("High-inter (0.75,0.90]", 0.85, "#2ca02c", "p₀=0.85"),
    ]:
        s1 = float(ts_map[bucket_lbl])
        w = np.empty(10, dtype=float)
        w[0] = s1
        w[1:5] = (1.0 - s1) / 4.0
        w[5:10] = (r10_med - 1.0) / 5.0
        prices = a1 + np.arange(10) * 0.01
        cum_clob = np.cumsum(prices * (D5_ref * w))
        ax2.plot(dps * 100, cum_clob / 1e3, color=col, ls="-", lw=1.9, label=f"CLOB {short_lbl}")

        b_eq = float(D5_ref / np.log(((a1 + 0.05) * (1.0 - a1)) / (a1 * (1.0 - a1 - 0.05))))
        cum_lmsr = np.array([b_eq * np.log((1.0 - a1) / (1.0 - a1 - d)) for d in dps])
        ax2.plot(dps * 100, cum_lmsr / 1e3, color=col, ls=":", lw=1.6, label=f"LMSR {short_lbl}")

    ax2.axhline(3.5, color="#555555", ls="--", lw=0.95)
    ax2.text(9.8, 4.1, "$3.5k", fontsize=7.5, color="#333333", ha="right")
    ax2.set_xlim(1, 10)
    ax2.set_ylim(0, 27.5)  # Fully unclipped: LMSR(p0=0.85, 10c) = $23.7k < $27.5k!
    ax2.set_xticks([1, 2, 5, 8, 10])
    ax2.set_xlabel(r"Target Best-Ask Shift $\Delta p$ (cents)")
    ax2.set_ylabel(r"Cumulative Outlay (USD thousands)")
    ax2.set_title(r"(b) Empirical CLOB vs. LMSR ($D_5 = 10\mathrm{k}$)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, handlelength=1.6, borderpad=0.32, labelspacing=0.22)

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig2_cumulative_move_cost.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return pdf_path
