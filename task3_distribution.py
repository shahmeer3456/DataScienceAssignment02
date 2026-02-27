"""
Task 3 — Distribution Modelling & Tail Integrity
Student ID: 21F-9432

Objective:
    Produce two distribution plots for a selected industrial zone:
    1. A KDE (Kernel Density Estimate) on a linear scale — optimised to reveal peaks.
    2. A KDE / histogram on a logarithmic scale — optimised to reveal the long tail
       and rare extreme events (PM2.5 > 200 μg/m³).

Why two views?
    A single histogram hides the tail because bin counts for extreme values are
    dwarfed by the bulk of the distribution. Log-scaling the x-axis stretches
    the tail and makes rare events visible without distorting the bulk.

Justification for log-scale as the "honest" plot:
    Linear histograms visually compress the tail into 1-2 pixels, implying
    extreme events are negligible. The log-scale preserves the proportional
    distance between 100 and 200 μg/m³, giving the viewer an accurate
    perception of both frequency and severity — it is therefore the more
    "honest" depiction of hazardous events.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from config import (
    ENV_VARIABLES, FIGURES_DIR, FIGURE_DPI,
    PM25_HEALTH_THRESHOLD, PM25_EXTREME_HAZARD,
    INDUSTRIAL_STATIONS,
)
from data_ingestion import get_data


def select_industrial_data(df: pd.DataFrame) -> pd.Series:
    """Extract PM2.5 readings for a single industrial station with extreme events."""
    industrial = df[df["zone"] == "Industrial"]

    # Pick the station with the most extreme events
    station_extremes = (
        industrial[industrial["PM2.5"] > PM25_EXTREME_HAZARD]
        .groupby("station_id")
        .size()
        .sort_values(ascending=False)
    )

    if len(station_extremes) > 0:
        best_station = station_extremes.index[0]
    else:
        best_station = INDUSTRIAL_STATIONS[0]

    data = industrial[industrial["station_id"] == best_station]["PM2.5"].dropna()
    print(f"[Task 3] Selected station {best_station}  |  n = {len(data):,}")
    return data, best_station


def plot_linear_distribution(pm25: pd.Series, station_id: int,
                             save: bool = True) -> plt.Figure:
    """
    Plot 1: Linear-scale KDE + histogram — optimised to reveal the peak (mode).
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # Histogram
    ax.hist(
        pm25, bins=80, density=True, alpha=0.45,
        color="#3498DB", edgecolor="white", linewidth=0.4,
        label="Histogram",
    )

    # KDE
    kde = stats.gaussian_kde(pm25, bw_method=0.15)
    x_grid = np.linspace(pm25.min(), pm25.max(), 500)
    ax.plot(x_grid, kde(x_grid), color="#E74C3C", linewidth=2.5,
            label="KDE (Gaussian)")

    # Thresholds
    ax.axvline(PM25_HEALTH_THRESHOLD, color="#F39C12", linewidth=2,
               linestyle="--", label=f"Health Threshold ({PM25_HEALTH_THRESHOLD} μg/m³)")
    ax.axvline(PM25_EXTREME_HAZARD, color="#8E44AD", linewidth=2,
               linestyle="--", label=f"Extreme Hazard ({PM25_EXTREME_HAZARD} μg/m³)")

    # 99th percentile
    p99 = np.percentile(pm25, 99)
    ax.axvline(p99, color="#1ABC9C", linewidth=2, linestyle=":",
               label=f"99th percentile ({p99:.1f} μg/m³)")

    ax.set_xlabel("PM2.5 (μg/m³)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Density", fontsize=13, fontweight="bold")
    ax.set_title(
        f"Distribution of PM2.5 — Station {station_id} (Industrial)\n"
        "Linear Scale — Optimised for Peak Visibility",
        fontsize=14, fontweight="bold", pad=12,
    )
    ax.legend(fontsize=10, framealpha=0.9, edgecolor="gray")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    if save:
        path = os.path.join(FIGURES_DIR, "task3_linear_distribution.png")
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"[Task 3] Saved → {path}")

    return fig


def plot_log_distribution(pm25: pd.Series, station_id: int,
                          save: bool = True) -> plt.Figure:
    """
    Plot 2: Log-scale — optimised to reveal the long tail and rare extremes.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # Filter positive values only for log
    pm25_pos = pm25[pm25 > 0]

    # Log-spaced bins
    log_bins = np.logspace(
        np.log10(pm25_pos.min()),
        np.log10(pm25_pos.max()),
        80
    )

    ax.hist(
        pm25_pos, bins=log_bins, density=True, alpha=0.45,
        color="#2ECC71", edgecolor="white", linewidth=0.4,
        label="Histogram (log-bins)",
    )

    # KDE on log-transformed data
    log_data = np.log10(pm25_pos)
    kde = stats.gaussian_kde(log_data, bw_method=0.15)
    x_log = np.linspace(log_data.min(), log_data.max(), 500)
    x_lin = 10 ** x_log
    # Transform KDE density back to linear space
    kde_vals = kde(x_log) / (x_lin * np.log(10))
    ax.plot(x_lin, kde_vals, color="#E74C3C", linewidth=2.5,
            label="KDE (log-space)")

    ax.set_xscale("log")

    # Thresholds
    ax.axvline(PM25_HEALTH_THRESHOLD, color="#F39C12", linewidth=2,
               linestyle="--", label=f"Health Threshold ({PM25_HEALTH_THRESHOLD})")
    ax.axvline(PM25_EXTREME_HAZARD, color="#8E44AD", linewidth=2,
               linestyle="--", label=f"Extreme Hazard ({PM25_EXTREME_HAZARD})")

    p99 = np.percentile(pm25, 99)
    ax.axvline(p99, color="#1ABC9C", linewidth=2, linestyle=":",
               label=f"99th percentile ({p99:.1f})")

    ax.set_xlabel("PM2.5 (μg/m³)  [log scale]", fontsize=13, fontweight="bold")
    ax.set_ylabel("Density", fontsize=13, fontweight="bold")
    ax.set_title(
        f"Distribution of PM2.5 — Station {station_id} (Industrial)\n"
        "Log Scale — Optimised for Tail / Extreme-Event Visibility",
        fontsize=14, fontweight="bold", pad=12,
    )
    ax.legend(fontsize=10, framealpha=0.9, edgecolor="gray")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    if save:
        path = os.path.join(FIGURES_DIR, "task3_log_distribution.png")
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"[Task 3] Saved → {path}")

    return fig


def get_analysis_text(pm25: pd.Series) -> str:
    """Return the distribution analysis report."""
    p90 = np.percentile(pm25, 90)
    p95 = np.percentile(pm25, 95)
    p99 = np.percentile(pm25, 99)
    p999 = np.percentile(pm25, 99.9)
    n_extreme = (pm25 > PM25_EXTREME_HAZARD).sum()
    n_total = len(pm25)

    text = (
        "═══════════════════════════════════════════════════\n"
        "  TASK 3 — DISTRIBUTION ANALYSIS REPORT\n"
        "═══════════════════════════════════════════════════\n\n"
        f"Total observations    : {n_total:,}\n"
        f"Extreme events (>200) : {n_extreme}  "
        f"({n_extreme/n_total*100:.4f}%)\n\n"
        "── Percentile Table ──\n"
        f"  90th percentile  : {p90:.2f} μg/m³\n"
        f"  95th percentile  : {p95:.2f} μg/m³\n"
        f"  99th percentile  : {p99:.2f} μg/m³\n"
        f"  99.9th percentile: {p999:.2f} μg/m³\n\n"
        "── Plot Comparison ──\n"
        "  • Linear-scale plot (Plot 1):\n"
        "    – Clearly shows the mode and bulk of the distribution.\n"
        "    – The long tail is compressed into a tiny sliver on the right,\n"
        "      making extreme events appear negligible.\n\n"
        "  • Log-scale plot (Plot 2):\n"
        "    – Stretches the tail, making extreme events distinctly visible.\n"
        "    – The separation between 100 μg/m³ and 200 μg/m³ is\n"
        "      proportionally preserved, giving an honest representation.\n\n"
        "── Technical Justification ──\n"
        "The log-scale plot is the more 'honest' depiction because:\n"
        "  1. It does not visually suppress low-probability, high-impact events.\n"
        "  2. It preserves the multiplicative nature of concentration changes\n"
        "     (doubling from 50→100 is visually equal to doubling from 100→200).\n"
        "  3. Regulatory risk assessments should use log-scale or survival\n"
        "     functions (1−CDF) to accurately represent tail probabilities.\n"
    )
    return text


def run_task3(df: pd.DataFrame | None = None) -> dict:
    """Execute the full Task 3 pipeline."""
    if df is None:
        df = get_data()

    print("\n" + "=" * 60)
    print("  TASK 3 — Distribution Modelling & Tail Integrity")
    print("=" * 60)

    pm25, station_id = select_industrial_data(df)

    fig_linear = plot_linear_distribution(pm25, station_id)
    fig_log = plot_log_distribution(pm25, station_id)

    analysis = get_analysis_text(pm25)
    print(analysis)

    return {
        "figures": [fig_linear, fig_log],
        "pm25": pm25,
        "station_id": station_id,
        "analysis": analysis,
    }


if __name__ == "__main__":
    run_task3()
    plt.show()
