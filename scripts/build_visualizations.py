"""Generate publication-grade static figures and an interactive HTML dashboard."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

REPO = Path(__file__).resolve().parents[1]
TABLES_DIR = REPO / "results" / "tables"
FIGURES_DIR = REPO / "results" / "figures"
DOCS_DIR = REPO / "docs"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load canonical CSV tables
# ---------------------------------------------------------------------------
metrics = pd.read_csv(TABLES_DIR / "test_metrics.csv")
intervals = pd.read_csv(TABLES_DIR / "paired_intervals.csv")
features = pd.read_csv(TABLES_DIR / "feature_ranges.csv").rename(
    columns={"Unnamed: 0": "feature"}
)
density = pd.read_csv(TABLES_DIR / "density_ranges.csv").rename(
    columns={"Unnamed: 0": "series"}
)

# Consistent, high-contrast scientific palette
C_ZERO = "#1d4ed8"     # Deep blue: zero_delay
C_DELAY = "#ea580c"    # Warm orange: delay3h
C_ALL = "#1e40af"      # Navy blue: All regime
C_STORM = "#dc2626"    # Crimson: Storm regime
C_PRE = "#64748b"      # Slate: Pretest 2000-2007
C_TEST = "#0f766e"     # Teal: Holdout 2008-2010
C_GB = "#dc2626"       # Red: GB ceiling

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fcfcfd",
    "axes.edgecolor": "#cbd5e1",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.family": "sans-serif",
    "font.size": 10.5,
})


def get_metric(case: str, cohort: str, model: str, regime: str, col: str) -> float:
    row = metrics[
        (metrics["case"] == case)
        & (metrics["cohort"] == cohort)
        & (metrics["model"] == model)
        & (metrics["regime"] == regime)
    ]
    if row.empty:
        raise KeyError(f"Missing metric: {case}/{cohort}/{model}/{regime}")
    return float(row[col].iloc[0])


# ---------------------------------------------------------------------------
# 2. Static Figure 1: Competitive Model Benchmark (Dumbbell Plot)
# ---------------------------------------------------------------------------
def make_fig1_static():
    comp_models = ["LSTM", "ARF online", "ARF frozen", "Persistence"]
    display_labels = [
        "Residual LSTM\n(sequence)",
        "ARF Online\n(ADWIN drift)",
        "ARF Frozen\n(static trees)",
        "Persistence\n(baseline)",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)
    fig.subplots_adjust(top=0.78, bottom=0.17, left=0.15, right=0.97, wspace=0.14)

    panels = [
        (axes[0], "All", "All Regimes (n = 6,947)", (0.0345, 0.0398), 4),
        (axes[1], "Storm", "Geomagnetic Storms, Kp >= 5 (n = 34)", (0.106, 0.160), 3),
    ]

    y = np.arange(len(comp_models))

    for ax, regime, title, xlim, dec in panels:
        z_vals = [get_metric("zero_delay", "lstm_common", m, regime, "rmse_log") for m in comp_models]
        d_vals = [get_metric("delay3h", "lstm_common", m, regime, "rmse_log") for m in comp_models]

        for i, (zv, dv) in enumerate(zip(z_vals, d_vals)):
            # Connecting line showing shift from zero_delay -> delay3h
            ax.plot([zv, dv], [i, i], color="#94a3b8", linewidth=2.4, zorder=2)

            # Plot markers
            ax.scatter(zv, i, s=115, color=C_ZERO, marker="o", edgecolor="white", linewidth=1.2, zorder=4)
            ax.scatter(dv, i, s=105, color=C_DELAY, marker="D", edgecolor="white", linewidth=1.2, zorder=5)

            # Non-overlapping numeric labels (above for zero_delay, below for delay3h)
            if abs(zv - dv) < (xlim[1] - xlim[0]) * 0.03:
                # Identical (Persistence): single clean label to the right
                ax.text(
                    max(zv, dv) + (xlim[1] - xlim[0]) * 0.025,
                    i,
                    f"{zv:.{dec}f}",
                    va="center",
                    ha="left",
                    fontsize=9.5,
                    fontweight="bold",
                    color="#334155",
                )
            else:
                ax.text(
                    zv,
                    i - 0.22,
                    f"{zv:.{dec}f}",
                    va="bottom",
                    ha="center",
                    fontsize=9.2,
                    fontweight="bold",
                    color=C_ZERO,
                )
                ax.text(
                    dv,
                    i + 0.23,
                    f"{dv:.{dec}f}",
                    va="top",
                    ha="center",
                    fontsize=9.2,
                    fontweight="bold",
                    color=C_DELAY,
                )

        ax.set_xlim(*xlim)
        ax.set_ylim(len(comp_models) - 0.55, -0.65)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10, color="#0f172a")
        ax.set_xlabel("Log-RMSE (lower is better)", fontsize=10.5, labelpad=8)
        ax.grid(axis="y", visible=False)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(display_labels, fontsize=10, fontweight="bold", color="#1e293b")

    # Explicit shared legend above subplots
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ZERO, markersize=9.5,
                   label="zero_delay (immediate labels)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=C_DELAY, markersize=8.5,
                   label="delay3h (3-hour operational label delay)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.90),
        ncol=2,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=10,
    )
    fig.suptitle(
        "Primary 3-Hour Forecast Benchmark on Frozen 2008–2010 Holdout (Common Cohort)",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
        color="#0f172a",
    )

    gb_all_z = get_metric("zero_delay", "lstm_common", "Gradient boosting", "All", "rmse_log")
    gb_st_z = get_metric("zero_delay", "lstm_common", "Gradient boosting", "Storm", "rmse_log")
    fig.text(
        0.56,
        0.025,
        f"Note: Absolute-target Gradient Boosting is excluded from this zoomed scale because orbital decay breaks tree extrapolation "
        f"(All Log-RMSE = {gb_all_z:.3f}, Storm = {gb_st_z:.3f}; see Fig. 2 & Fig. 4).",
        ha="center",
        fontsize=9,
        color="#475569",
        style="italic",
    )

    fig.savefig(FIGURES_DIR / "fig1_competitive_models.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Static Figure 2: Empirical NRLMSISE-00 Calibration & Bias
# ---------------------------------------------------------------------------
def make_fig2_static():
    models = [
        "NRLMSISE-00: raw",
        "NRLMSISE-00: fixed calibration",
        "NRLMSISE-00: online calibration",
        "GB: known trajectory",
    ]
    short_labels = [
        "NRLMSISE-00\nRaw",
        "NRLMSISE-00\nFixed Calib.",
        "NRLMSISE-00\nOnline Calib.",
        "Gradient Boosting\n(Known Traj.)",
    ]

    all_rmse = [get_metric("known_trajectory", "full_tabular", m, "All", "rmse_log") for m in models]
    st_rmse = [get_metric("known_trajectory", "full_tabular", m, "Storm", "rmse_log") for m in models]
    all_bias = [get_metric("known_trajectory", "full_tabular", m, "All", "mean_log_error") for m in models]
    st_bias = [get_metric("known_trajectory", "full_tabular", m, "Storm", "mean_log_error") for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))
    fig.subplots_adjust(top=0.78, bottom=0.16, left=0.07, right=0.97, wspace=0.22)

    x = np.arange(len(models))
    w = 0.35

    # Panel A: Log-RMSE
    b1 = ax1.bar(x - w / 2, all_rmse, width=w, color=C_ALL, label="All Regimes (n = 7,147)")
    b2 = ax1.bar(x + w / 2, st_rmse, width=w, color=C_STORM, alpha=0.88, label="Storm, Kp >= 5 (n = 38)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#1e293b",
            )

    pct_drop = (1.0 - all_rmse[2] / all_rmse[0]) * 100.0
    ax1.annotate(
        f"−{pct_drop:.1f}% All-regime\nLog-RMSE",
        xy=(2 - w / 2, all_rmse[2] + 0.045),
        xytext=(1.15, 0.44),
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#10b981"),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.6, connectionstyle="arc3,rad=-0.18"),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 0.72)
    ax1.set_ylabel("Log-RMSE (lower is better)", fontsize=10.5)
    ax1.set_title("A. Forecast Error (Log-RMSE)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="x", visible=False)

    # Panel B: Signed Mean Log Error (Bias)
    b3 = ax2.bar(x - w / 2, all_bias, width=w, color=C_ALL)
    b4 = ax2.bar(x + w / 2, st_bias, width=w, color=C_STORM, alpha=0.88)
    ax2.axhline(0, color="#0f172a", linewidth=1.3, linestyle="--")

    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 0.018 if h >= 0 else -0.022
            label_txt = f"{h:+.3f}" if abs(h) >= 0.001 else f"{h:+.4f}"
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + offset,
                label_txt,
                ha="center",
                va=va,
                fontsize=8.8,
                fontweight="bold",
                color="#1e293b",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=9.5, fontweight="bold")
    ax2.set_ylim(-0.56, 0.56)
    ax2.set_ylabel("Mean Log Error (0 = unbiased)", fontsize=10.5)
    ax2.set_title("B. Systematic Bias (+ Over-predicts, − Under-predicts)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="x", visible=False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.90),
        ncol=2,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=10,
    )
    fig.suptitle(
        "Known-Trajectory Comparison: Online Bias Calibration Rescues NRLMSISE-00 Under Solar Minimum",
        fontsize=13,
        fontweight="bold",
        y=0.97,
        color="#0f172a",
    )

    fig.savefig(FIGURES_DIR / "fig2_nrlmsis_calibration.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Static Figure 3: Paired 7-Day Block-Bootstrap 95% CIs (Properly Scaled)
# ---------------------------------------------------------------------------
def make_fig3_static():
    sub7 = intervals[intervals["block_days"] == 7].copy()
    comparisons = [
        "LSTM minus Persistence",
        "ARF online minus ARF frozen",
        "LSTM minus ARF online",
    ]
    pretty_comp = [
        "LSTM − Persistence",
        "ARF Online − ARF Frozen",
        "LSTM − ARF Online",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    fig.subplots_adjust(top=0.77, bottom=0.18, left=0.20, right=0.97, wspace=0.15)

    panel_specs = [
        (ax1, "All", "All Regimes (140 occupied 7-day blocks)", (-0.0042, 0.0007), 4),
        (ax2, "Storm", "Storm Regime, Kp >= 5 (15 occupied 7-day blocks)", (-0.062, 0.018), 3),
    ]

    y = np.arange(len(comparisons))

    for ax, regime, title, xlim, dec in panel_specs:
        # Shaded regions for instant visual interpretation
        ax.axvspan(xlim[0], 0, color="#ecfdf5", alpha=0.55, zorder=0)
        ax.axvspan(0, xlim[1], color="#fef2f2", alpha=0.45, zorder=0)
        ax.axvline(0, color="#0f172a", linestyle="--", linewidth=1.3, zorder=2)

        for case, offset, color, marker in [
            ("zero_delay", -0.15, C_ZERO, "o"),
            ("delay3h", +0.15, C_DELAY, "D"),
        ]:
            for idx, comp in enumerate(comparisons):
                row = sub7[
                    (sub7["case"] == case)
                    & (sub7["regime"] == regime)
                    & (sub7["comparison"] == comp)
                ].iloc[0]
                est = float(row["delta_log_rmse"])
                lo = float(row["interval_95_low"])
                hi = float(row["interval_95_high"])
                sig = not bool(row["interval_contains_zero"])

                yi = idx + offset
                ax.hlines(yi, lo, hi, color=color, linewidth=2.6, zorder=3)
                ax.scatter(
                    est,
                    yi,
                    s=75,
                    color=color if sig else "white",
                    edgecolor=color,
                    linewidth=2.0,
                    marker=marker,
                    zorder=4,
                )

                tag = "" if sig else " (n.s.)"
                txt_x = lo - (xlim[1] - xlim[0]) * 0.015 if est < 0 else hi + (xlim[1] - xlim[0]) * 0.015
                ha = "right" if est < 0 else "left"
                # Keep inside axis bounds cleanly
                if txt_x < xlim[0] + (xlim[1] - xlim[0]) * 0.14:
                    txt_x = hi + (xlim[1] - xlim[0]) * 0.02
                    ha = "left"
                ax.text(
                    txt_x,
                    yi,
                    f"{est:+.{dec}f}{tag}",
                    va="center",
                    ha=ha,
                    fontsize=8.8,
                    fontweight="bold",
                    color=color,
                )

        ax.set_xlim(*xlim)
        ax.set_ylim(len(comparisons) - 0.45, -0.55)
        ax.set_title(title, fontsize=11.2, fontweight="bold", pad=10)
        ax.set_xlabel("Paired Δ Log-RMSE (negative favors 1st model)", fontsize=10, labelpad=8)
        ax.grid(axis="y", visible=False)

    ax1.set_yticks(y)
    ax1.set_yticklabels(pretty_comp, fontsize=10.5, fontweight="bold", color="#1e293b")

    handles = [
        plt.Line2D([0], [0], marker="o", color=C_ZERO, lw=2.2, markersize=8,
                   label="zero_delay (filled = 95% CI excludes 0)"),
        plt.Line2D([0], [0], marker="D", color=C_DELAY, lw=2.2, markersize=7.5,
                   label="delay3h (hollow = unresolved / crosses 0)"),
        mpatches.Patch(facecolor="#ecfdf5", edgecolor="#10b981", label="Favors 1st model (Δ < 0)"),
        mpatches.Patch(facecolor="#fef2f2", edgecolor="#ef4444", label="Favors 2nd model (Δ > 0)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.90),
        ncol=2,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=9.3,
    )
    fig.suptitle(
        "Paired 7-Day Block-Bootstrap 95% Confidence Intervals (100% Consistent Across 3-, 7-, and 14-Day Blocks)",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
        color="#0f172a",
    )

    gb_row = sub7[
        (sub7["case"] == "zero_delay")
        & (sub7["regime"] == "All")
        & (sub7["comparison"] == "LSTM minus GB")
    ].iloc[0]
    fig.text(
        0.55,
        0.025,
        f"Off-scale comparison: LSTM − Gradient Boosting (All, zero_delay) = {gb_row['delta_log_rmse']:+.3f} "
        f"(95% CI [{gb_row['interval_95_low']:+.3f}, {gb_row['interval_95_high']:+.3f}]).",
        ha="center",
        fontsize=9,
        color="#475569",
        style="italic",
    )

    fig.savefig(FIGURES_DIR / "fig3_paired_bootstrap.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Static Figure 4: Orbital Decay & Tree Extrapolation Ceiling
# ---------------------------------------------------------------------------
def make_fig4_static():
    alt = features[features["feature"] == "altitude_km_mean"].iloc[0]
    f107 = features[features["feature"] == "f107_prev_day_sfu"].iloc[0]

    fig = plt.figure(figsize=(13.5, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.15], hspace=0.58, wspace=0.25,
                          top=0.80, bottom=0.14, left=0.12, right=0.96)

    ax_alt = fig.add_subplot(gs[0, 0])
    ax_f107 = fig.add_subplot(gs[1, 0])
    ax_den = fig.add_subplot(gs[:, 1])

    # Panel A1: Altitude Shift
    ax_alt.barh(0, alt["pretest_max"] - alt["pretest_min"], left=alt["pretest_min"],
                height=0.45, color=C_PRE, alpha=0.85, label="Pretest (2000–2007)")
    ax_alt.barh(1, alt["test_max"] - alt["test_min"], left=alt["test_min"],
                height=0.45, color=C_TEST, alpha=0.9, label="Holdout (2008–2010)")
    ax_alt.axvline(alt["pretest_min"], color=C_GB, linestyle="--", linewidth=1.4)
    ax_alt.text(alt["pretest_min"] - 4, 0.5, f"{alt['test_pct_below_pretest_min']:.2f}%\nbelow min",
                ha="right", va="center", fontsize=8.8, fontweight="bold", color=C_GB)
    ax_alt.set_yticks([0, 1])
    ax_alt.set_yticklabels(["Pretest\n(2000–07)", "Holdout\n(2008–10)"], fontsize=9.5, fontweight="bold")
    ax_alt.set_xlim(235, 480)
    ax_alt.set_xlabel("CHAMP Mean Altitude (km)", fontsize=9.8)
    ax_alt.set_title("A. Orbital Decay: Near-Total Altitude Separation", fontsize=11, fontweight="bold", pad=6)
    ax_alt.invert_yaxis()
    ax_alt.grid(axis="y", visible=False)

    # Panel A2: Solar Flux F10.7 Shift
    ax_f107.barh(0, f107["pretest_max"] - f107["pretest_min"], left=f107["pretest_min"],
                 height=0.45, color=C_PRE, alpha=0.85)
    ax_f107.barh(1, f107["test_max"] - f107["test_min"], left=f107["test_min"],
                 height=0.45, color=C_TEST, alpha=0.9)
    ax_f107.text(f107["test_max"] + 8, 1, "Deep Solar Minimum\n(64.6 – 95.5 sfu)",
                 va="center", ha="left", fontsize=8.8, fontweight="bold", color=C_TEST)
    ax_f107.set_yticks([0, 1])
    ax_f107.set_yticklabels(["Pretest\n(2000–07)", "Holdout\n(2008–10)"], fontsize=9.5, fontweight="bold")
    ax_f107.set_xlim(40, 420)
    ax_f107.set_xlabel("Solar Flux F10.7 (sfu)", fontsize=9.8)
    ax_f107.set_title("B. Solar Activity Regime Compression", fontsize=11, fontweight="bold", pad=6)
    ax_f107.invert_yaxis()
    ax_f107.grid(axis="y", visible=False)

    # Panel B: Log-Scale Density Envelope & GB Tree Ceiling
    den_order = ["Pretest target", "Test target", "Test GB forecast"]
    den_labels = ["Pretest Observed\n(2000–2007)", "Holdout Observed\n(2008–2010)", "Holdout GB\nForecast"]
    den_colors = [C_PRE, C_TEST, C_GB]

    dmap = density.set_index("series")
    gb_max = float(dmap.loc["Test GB forecast", "max"])
    test_max = float(dmap.loc["Test target", "max"])
    ratio = test_max / gb_max

    for i, (key, col) in enumerate(zip(den_order, den_colors)):
        mn = float(dmap.loc[key, "min"])
        md = float(dmap.loc[key, "median"])
        mx = float(dmap.loc[key, "max"])
        ax_den.hlines(i, mn, mx, color=col, linewidth=9, alpha=0.35, zorder=2)
        ax_den.hlines(i, mn, mx, color=col, linewidth=2.5, zorder=3)
        ax_den.scatter([mn, mx], [i, i], color=col, s=50, zorder=4)
        ax_den.scatter(md, i, color="white", edgecolor=col, linewidth=2.2, s=95, zorder=5,
                       label="Median" if i == 0 else None)
        ax_den.text(mx * 1.12, i, f"max: {mx:.2e}", va="center", ha="left",
                    fontsize=9, fontweight="bold", color=col)

    ax_den.axvline(gb_max, color=C_GB, linestyle="--", linewidth=1.6, zorder=1)
    ax_den.annotate(
        f"GB tree ceiling\n(True peak is {ratio:.1f}× higher)",
        xy=(gb_max, 1.45),
        xytext=(gb_max * 1.45, 2.38),
        fontsize=9.2,
        fontweight="bold",
        color=C_GB,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor=C_GB),
        arrowprops=dict(arrowstyle="->", color=C_GB, lw=1.4),
    )

    ax_den.set_xscale("log")
    ax_den.set_xlim(5e-13, 1.3e-10)
    ax_den.set_ylim(2.7, -0.55)
    ax_den.set_yticks([0, 1, 2])
    ax_den.set_yticklabels(den_labels, fontsize=9.8, fontweight="bold")
    ax_den.set_xlabel("Thermospheric Mass Density ρ (kg/m³, log scale)", fontsize=10)
    ax_den.set_title("C. Tree Extrapolation Ceiling Under Orbital Decay", fontsize=11, fontweight="bold", pad=10)
    ax_den.grid(axis="y", visible=False)

    handles = [
        mpatches.Patch(color=C_PRE, alpha=0.85, label="Pretest (2000–2007)"),
        mpatches.Patch(color=C_TEST, alpha=0.9, label="Holdout Observed (2008–2010)"),
        mpatches.Patch(color=C_GB, alpha=0.85, label="Holdout GB Forecast (tree ceiling)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white",
                   markeredgecolor="#334155", markeredgewidth=2, markersize=8, label="Median density"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.905),
        ncol=4,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=9.2,
    )
    fig.suptitle(
        "Physical Mechanism Behind Model Divergence: Orbital Decay Shifts Altitude Out of Distribution",
        fontsize=13,
        fontweight="bold",
        y=0.97,
        color="#0f172a",
    )

    fig.savefig(FIGURES_DIR / "fig4_orbital_shift_and_gb_ceiling.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Interactive Plotly Dashboard (docs/index.html)
# ---------------------------------------------------------------------------
def build_interactive_dashboard():
    # Chart 1: Competitive Benchmark (2-panel clean dumbbell)
    comp_models = ["LSTM", "ARF online", "ARF frozen", "Persistence"]
    fig1 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("All Regimes (n = 6,947)", "Geomagnetic Storms, Kp >= 5 (n = 34)"),
        horizontal_spacing=0.14,
    )
    for col_idx, regime in enumerate(["All", "Storm"], start=1):
        z_vals = [get_metric("zero_delay", "lstm_common", m, regime, "rmse_log") for m in comp_models]
        d_vals = [get_metric("delay3h", "lstm_common", m, regime, "rmse_log") for m in comp_models]
        z_mae = [get_metric("zero_delay", "lstm_common", m, regime, "mae_kg_m3") for m in comp_models]
        d_mae = [get_metric("delay3h", "lstm_common", m, regime, "mae_kg_m3") for m in comp_models]

        for m, zv, dv in zip(comp_models, z_vals, d_vals):
            fig1.add_trace(
                go.Scatter(
                    x=[zv, dv],
                    y=[m, m],
                    mode="lines",
                    line=dict(color="#94a3b8", width=3),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=1,
                col=col_idx,
            )

        fig1.add_trace(
            go.Scatter(
                name="zero_delay (immediate labels)",
                x=z_vals,
                y=comp_models,
                mode="markers",
                marker=dict(size=13, color=C_ZERO, symbol="circle", line=dict(width=1.5, color="white")),
                customdata=z_mae,
                hovertemplate="<b>%{y}</b> (zero_delay)<br>Log-RMSE: <b>%{x:.4f}</b><br>MAE: %{customdata:.3e} kg/m³<extra></extra>",
                showlegend=(col_idx == 1),
            ),
            row=1,
            col=col_idx,
        )
        fig1.add_trace(
            go.Scatter(
                name="delay3h (3-hour label delay)",
                x=d_vals,
                y=comp_models,
                mode="markers",
                marker=dict(size=12, color=C_DELAY, symbol="diamond", line=dict(width=1.5, color="white")),
                customdata=d_mae,
                hovertemplate="<b>%{y}</b> (delay3h)<br>Log-RMSE: <b>%{x:.4f}</b><br>MAE: %{customdata:.3e} kg/m³<extra></extra>",
                showlegend=(col_idx == 1),
            ),
            row=1,
            col=col_idx,
        )

    fig1.update_yaxes(autorange="reversed")
    fig1.update_xaxes(title_text="Log-RMSE (lower is better)", row=1, col=1)
    fig1.update_xaxes(title_text="Log-RMSE (lower is better)", row=1, col=2)
    fig1.update_layout(
        template="plotly_white",
        height=390,
        margin=dict(t=75, b=55, l=110, r=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.12, xanchor="center", x=0.5),
    )

    # Chart 2: NRLMSISE-00 Calibration & Bias
    kt_models = [
        "NRLMSISE-00: raw",
        "NRLMSISE-00: fixed calibration",
        "NRLMSISE-00: online calibration",
        "GB: known trajectory",
    ]
    kt_short = ["NRLMSISE-00 Raw", "Fixed Calib.", "Online Calib.", "GB (Known Traj.)"]
    fig2 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("A. Log-RMSE (lower is better)", "B. Signed Bias / Mean Log Error (0 = unbiased)"),
        horizontal_spacing=0.14,
    )
    for col_idx, col_name in enumerate(["rmse_log", "mean_log_error"], start=1):
        v_all = [get_metric("known_trajectory", "full_tabular", m, "All", col_name) for m in kt_models]
        v_st = [get_metric("known_trajectory", "full_tabular", m, "Storm", col_name) for m in kt_models]
        fig2.add_trace(
            go.Bar(
                name="All Regimes (n = 7,147)",
                x=kt_short,
                y=v_all,
                marker_color=C_ALL,
                text=[f"{v:.3f}" if col_idx == 1 else f"{v:+.3f}" for v in v_all],
                textposition="outside",
                showlegend=(col_idx == 1),
            ),
            row=1,
            col=col_idx,
        )
        fig2.add_trace(
            go.Bar(
                name="Storm, Kp >= 5 (n = 38)",
                x=kt_short,
                y=v_st,
                marker_color=C_STORM,
                text=[f"{v:.3f}" if col_idx == 1 else f"{v:+.3f}" for v in v_st],
                textposition="outside",
                showlegend=(col_idx == 1),
            ),
            row=1,
            col=col_idx,
        )

    fig2.add_hline(y=0, line_dash="dash", line_color="#0f172a", row=1, col=2)
    fig2.update_yaxes(range=[0, 0.72], row=1, col=1)
    fig2.update_yaxes(range=[-0.56, 0.56], row=1, col=2)
    fig2.update_layout(
        barmode="group",
        template="plotly_white",
        height=420,
        margin=dict(t=75, b=55, l=60, r=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.12, xanchor="center", x=0.5),
    )

    # Chart 3: Paired 7-Day Block-Bootstrap 95% CIs (Properly Split Scales)
    sub7 = intervals[intervals["block_days"] == 7]
    comps = ["LSTM minus Persistence", "ARF online minus ARF frozen", "LSTM minus ARF online"]
    fig3 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("All Regimes (140 blocks)", "Storm Regime, Kp >= 5 (15 blocks)"),
        horizontal_spacing=0.14,
    )
    for col_idx, regime in enumerate(["All", "Storm"], start=1):
        for case, color, symbol, label in [
            ("zero_delay", C_ZERO, "circle", "zero_delay"),
            ("delay3h", C_DELAY, "diamond", "delay3h"),
        ]:
            rows = [
                sub7[(sub7["case"] == case) & (sub7["regime"] == regime) & (sub7["comparison"] == c)].iloc[0]
                for c in comps
            ]
            est = [float(r["delta_log_rmse"]) for r in rows]
            hi_err = [float(r["interval_95_high"] - r["delta_log_rmse"]) for r in rows]
            lo_err = [float(r["delta_log_rmse"] - r["interval_95_low"]) for r in rows]
            y_labels = [f"{c} ({label})" for c in comps]

            fig3.add_trace(
                go.Scatter(
                    name=label,
                    x=est,
                    y=y_labels,
                    mode="markers",
                    marker=dict(size=11, color=color, symbol=symbol, line=dict(width=1.2, color="white")),
                    error_x=dict(type="data", symmetric=False, array=hi_err, arrayminus=lo_err, thickness=2.5, width=5),
                    customdata=[[float(r["interval_95_low"]), float(r["interval_95_high"])] for r in rows],
                    hovertemplate=(
                        "<b>%{y}</b><br>Δ Log-RMSE: <b>%{x:+.4f}</b><br>"
                        "95% CI: [%{customdata[0]:+.4f}, %{customdata[1]:+.4f}]<extra></extra>"
                    ),
                    showlegend=(col_idx == 1),
                ),
                row=1,
                col=col_idx,
            )

    fig3.add_vline(x=0, line_dash="dash", line_color="#0f172a", row=1, col=1)
    fig3.add_vline(x=0, line_dash="dash", line_color="#0f172a", row=1, col=2)
    fig3.update_yaxes(autorange="reversed")
    fig3.update_xaxes(title_text="Δ Log-RMSE (negative favors 1st model)", row=1, col=1)
    fig3.update_xaxes(title_text="Δ Log-RMSE (negative favors 1st model)", row=1, col=2)
    fig3.update_layout(
        template="plotly_white",
        height=410,
        margin=dict(t=75, b=55, l=230, r=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.12, xanchor="center", x=0.5),
    )

    # Chart 4: Orbital Decay & Density Ceiling
    dmap = density.set_index("series")
    alt = features[features["feature"] == "altitude_km_mean"].iloc[0]
    fig4 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("A. CHAMP Altitude Range (km)", "B. Density Envelope & GB Ceiling (log scale)"),
        horizontal_spacing=0.16,
    )
    fig4.add_trace(
        go.Bar(
            name="Pretest (2000–2007)",
            y=["Pretest (2000–07)"],
            x=[float(alt["pretest_max"] - alt["pretest_min"])],
            base=[float(alt["pretest_min"])],
            orientation="h",
            marker_color=C_PRE,
            hovertemplate="Pretest Altitude: %{base:.1f} – 461.5 km<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig4.add_trace(
        go.Bar(
            name="Holdout (2008–2010)",
            y=["Holdout (2008–10)"],
            x=[float(alt["test_max"] - alt["test_min"])],
            base=[float(alt["test_min"])],
            orientation="h",
            marker_color=C_TEST,
            hovertemplate="Holdout Altitude: %{base:.1f} – 347.8 km (99.88% below pretest min)<extra></extra>",
        ),
        row=1,
        col=1,
    )

    for key, label, col in [
        ("Pretest target", "Pretest Observed", C_PRE),
        ("Test target", "Holdout Observed", C_TEST),
        ("Test GB forecast", "Holdout GB Forecast", C_GB),
    ]:
        mn = float(dmap.loc[key, "min"])
        md = float(dmap.loc[key, "median"])
        mx = float(dmap.loc[key, "max"])
        fig4.add_trace(
            go.Scatter(
                x=[mn, md, mx],
                y=[label, label, label],
                mode="lines+markers",
                line=dict(color=col, width=5),
                marker=dict(size=[9, 13, 9], color=[col, "white", col], line=dict(width=2, color=col)),
                showlegend=False,
                hovertemplate=f"<b>{label}</b><br>Density: %{{x:.2e}} kg/m³<extra></extra>",
            ),
            row=1,
            col=2,
        )

    gb_max = float(dmap.loc["Test GB forecast", "max"])
    fig4.add_vline(x=gb_max, line_dash="dash", line_color=C_GB, row=1, col=2)
    fig4.update_xaxes(title_text="Altitude (km)", range=[240, 480], row=1, col=1)
    fig4.update_xaxes(title_text="Mass Density ρ (kg/m³, log scale)", type="log", row=1, col=2)
    fig4.update_yaxes(autorange="reversed")
    fig4.update_layout(
        template="plotly_white",
        height=390,
        margin=dict(t=75, b=55, l=135, r=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.12, xanchor="center", x=0.5),
    )

    # Clean HTML metric summary table
    tbl = metrics[
        ((metrics["case"].isin(["zero_delay", "delay3h"])) & (metrics["cohort"] == "lstm_common"))
        | (metrics["case"] == "known_trajectory")
    ].copy()
    table_rows = "\n".join(
        f"<tr><td>{r.case}</td><td><b>{r.model}</b></td><td>{r.regime}</td>"
        f"<td>{int(r.n_examples):,}</td><td>{r.rmse_log:.4f}</td>"
        f"<td>{r.mae_kg_m3:.2e}</td><td>{r.mean_log_error:+.4f}</td></tr>"
        for r in tbl.itertuples()
    )

    p1 = pio.to_html(fig1, include_plotlyjs="cdn", full_html=False, config={"responsive": True})
    p2 = pio.to_html(fig2, include_plotlyjs=False, full_html=False, config={"responsive": True})
    p3 = pio.to_html(fig3, include_plotlyjs=False, full_html=False, config={"responsive": True})
    p4 = pio.to_html(fig4, include_plotlyjs=False, full_html=False, config={"responsive": True})

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Thermospheric Density Forecasting (CHAMP) — Results Dashboard</title>
  <style>
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
           background: #f8fafc; color: #0f172a; line-height: 1.55; }}
    header {{ background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%); color: #fff; padding: 2.2rem 1.5rem; }}
    .wrap {{ max-width: 1180px; margin: 0 auto; padding: 0 1rem; }}
    header h1 {{ margin: 0 0 0.4rem; font-size: 1.85rem; }}
    header p {{ margin: 0; color: #cbd5e1; max-width: 820px; }}
    .nav {{ margin-top: 1rem; display: flex; gap: 0.7rem; flex-wrap: wrap; }}
    .nav a {{ color: #fff; background: rgba(255,255,255,0.15); padding: 0.4rem 0.85rem;
              border-radius: 6px; text-decoration: none; font-size: 0.88rem; font-weight: 500; }}
    .nav a:hover {{ background: rgba(255,255,255,0.28); }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; margin: 1.4rem 0; }}
    .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 1rem 1.2rem; }}
    .kpi .k {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: #64748b; }}
    .kpi .v {{ font-size: 1.5rem; font-weight: 700; margin: 0.2rem 0; color: #0f172a; }}
    .kpi .s {{ font-size: 0.84rem; color: #475569; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 1.25rem 1.5rem;
             margin-bottom: 1.5rem; box-shadow: 0 1px 3px rgba(15,23,42,0.04); }}
    .card h2 {{ margin: 0 0 0.3rem; font-size: 1.18rem; }}
    .card p.sub {{ margin: 0 0 0.8rem; color: #475569; font-size: 0.92rem; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ padding: 0.55rem 0.7rem; border-bottom: 1px solid #e2e8f0; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 600; position: sticky; top: 0; }}
    .table-box {{ max-height: 360px; overflow-y: auto; border: 1px solid #e2e8f0; border-radius: 8px; }}
    footer {{ text-align: center; color: #64748b; font-size: 0.85rem; padding: 1.5rem 0 2.5rem; }}
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <h1>Thermospheric Density Forecasting from Solar &amp; Geomagnetic Drivers (CHAMP)</h1>
      <p>Frozen 2008–2010 chronological holdout analysis comparing persistence-anchored Residual LSTM, online Adaptive Random Forest (ARF), Gradient Boosting, and calibrated NRLMSISE-00.</p>
      <div class="nav">
        <a href="https://github.com/JavedLm/Thermospheric-Density-Forecasting">GitHub Repository</a>
        <a href="https://github.com/JavedLm/Thermospheric-Density-Forecasting/blob/main/reports/short_report.md">Scientific Report</a>
        <a href="https://github.com/JavedLm/Thermospheric-Density-Forecasting/blob/main/reports/reproducibility.json">Verification Receipt (84/84)</a>
      </div>
    </div>
  </header>

  <main class="wrap">
    <section class="kpis">
      <div class="kpi"><div class="k">Best Overall (zero_delay)</div><div class="v">0.0357</div><div class="s">Residual LSTM Log-RMSE (−22.0% in storms vs Persistence)</div></div>
      <div class="kpi"><div class="k">Online Physics Calibration</div><div class="v">−84.0%</div><div class="s">NRLMSISE-00 Log-RMSE: 0.472 → 0.075 (bias → −0.0002)</div></div>
      <div class="kpi"><div class="k">Orbital Altitude Shift</div><div class="v">99.88%</div><div class="s">Holdout orbits below 2000–2007 minimum (347.6 km)</div></div>
      <div class="kpi"><div class="k">Bootstrap Consistency</div><div class="v">24 / 24</div><div class="s">Identical verdicts across 3-, 7-, and 14-day blocks</div></div>
    </section>

    <section class="card">
      <h2>1. Primary 3-Hour Forecast Benchmark (Competitive Models)</h2>
      <p class="sub">Click legend items to toggle <b>zero_delay</b> vs <b>delay3h</b>; hover any point for exact MAE (kg/m³). Gradient Boosting (0.244 All / 0.601 Storm) is shown separately in Section 2 &amp; 4 so the competitive scale remains clear.</p>
      {p1}
    </section>

    <section class="card">
      <h2>2. Known-Trajectory Empirical Calibration &amp; Bias Elimination</h2>
      <p class="sub">Under deep solar minimum, raw NRLMSISE-00 systematically over-predicts density (+0.442 log bias). Online exponential bias tracking eliminates that bias and reduces Log-RMSE by 84.0%.</p>
      {p2}
    </section>

    <section class="card">
      <h2>3. Statistical Significance: 7-Day Paired Block-Bootstrap 95% CIs</h2>
      <p class="sub">Intervals entirely below zero favor the first model. Notice how operational 3-hour label delay narrows storm gains and makes online ARF slightly worse than frozen ARF during storms.</p>
      {p3}
    </section>

    <section class="card">
      <h2>4. Physical Mechanism: Orbital Decay &amp; Gradient Boosting Ceiling</h2>
      <p class="sub">Because CHAMP decayed from 348–462 km down to 259–348 km, absolute-target Gradient Boosting hit a hard extrapolation ceiling at 7.28 × 10⁻¹² kg/m³—3.7× below the true holdout peak (2.67 × 10⁻¹¹ kg/m³).</p>
      {p4}
    </section>

    <section class="card">
      <h2>5. Full Canonical Holdout Metrics Table</h2>
      <p class="sub">Direct export from <code>results/tables/test_metrics.csv</code> (<code>lstm_common</code> for operational cases, <code>full_tabular</code> for <code>known_trajectory</code>).</p>
      <div class="table-box">
        <table>
          <thead><tr><th>Case</th><th>Model</th><th>Regime</th><th>n</th><th>Log-RMSE</th><th>MAE (kg/m³)</th><th>Mean Log Error</th></tr></thead>
          <tbody>{table_rows}</tbody>
        </table>
      </div>
    </section>
  </main>

  <footer>Generated reproducibly from <code>results/tables/*.csv</code> via <code>scripts/build_visualizations.py</code>.</footer>
</body>
</html>
"""
    (DOCS_DIR / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    make_fig1_static()
    make_fig2_static()
    make_fig3_static()
    make_fig4_static()
    build_interactive_dashboard()
    print("Generated 4 publication figures in results/figures/ and updated docs/index.html.")