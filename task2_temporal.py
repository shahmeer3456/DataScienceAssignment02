"""
Task 2 — High-Density Temporal Analysis
Student ID: 21F-9432

Objective:
    Visualise PM2.5 health-threshold violations (> 35 μg/m³) across 100 sensors
    in a compact format that avoids the clutter of 100 overlapping line charts.

Chosen Method: Temporal Heatmap (Stations × Time)
    Each row = one station, each column = one time period.
    Cell colour = PM2.5 concentration or violation indicator.

Why Heatmap?
    1. Encodes 100 time-series in a compact 2D image — zero overplotting.
    2. Maximises data-ink ratio (no axes clutter per series).
    3. Reveals both periodic patterns (daily/monthly) and spatial clusters
       (which stations violate consistently).
    4. Alternatives considered:
       - Horizon chart: good for ~20 series, but 100 is still crowded.
       - Small multiples: requires 100 panels → too much whitespace.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import MultipleLocator

from config import (
    ENV_VARIABLES, FIGURES_DIR, FIGURE_DPI,
    PM25_HEALTH_THRESHOLD, NUM_STATIONS,
)
from data_ingestion import get_data


# ─────────────────────────────────────────────────────────────
# Helper: pivot to matrix
# ─────────────────────────────────────────────────────────────
def _pivot_daily_violations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily violation rate per station:
        fraction of hours in a day where PM2.5 > 35 μg/m³.
    Returns a (num_stations × 365) DataFrame.
    """
    df = df.copy()
    df["date"] = df["timestamp"].dt.date
    df["violated"] = (df["PM2.5"] > PM25_HEALTH_THRESHOLD).astype(int)

    daily = (
        df.groupby(["station_id", "date"])["violated"]
        .mean()
        .reset_index()
        .rename(columns={"violated": "violation_rate"})
    )

    pivot = daily.pivot(index="station_id", columns="date", values="violation_rate")
    pivot = pivot.fillna(0)
    return pivot


def _pivot_hourly_avg(df: pd.DataFrame) -> pd.DataFrame:
    """
    Average PM2.5 per station per hour-of-day (0-23), averaged across the year.
    Returns (num_stations × 24) matrix  → reveals diurnal patterns.
    """
    df = df.copy()
    df["hour"] = df["timestamp"].dt.hour

    hourly = (
        df.groupby(["station_id", "hour"])["PM2.5"]
        .mean()
        .reset_index()
    )
    pivot = hourly.pivot(index="station_id", columns="hour", values="PM2.5")
    return pivot


def _pivot_monthly_avg(df: pd.DataFrame) -> pd.DataFrame:
    """
    Average PM2.5 per station per month.
    Returns (num_stations × 12) matrix → reveals seasonal patterns.
    """
    df = df.copy()
    df["month"] = df["timestamp"].dt.month

    monthly = (
        df.groupby(["station_id", "month"])["PM2.5"]
        .mean()
        .reset_index()
    )
    pivot = monthly.pivot(index="station_id", columns="month", values="PM2.5")
    return pivot


# ─────────────────────────────────────────────────────────────
# Plot 1: Daily violation heatmap (stations × 365 days)
# ─────────────────────────────────────────────────────────────
def plot_daily_violation_heatmap(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Full-year heatmap: row = station, column = day, colour = violation rate."""
    pivot = _pivot_daily_violations(df)

    fig, ax = plt.subplots(figsize=(16, 8))
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "violation", ["#1B2631", "#F39C12", "#E74C3C", "#C0392B"], N=256
    )
    im = ax.imshow(
        pivot.values, aspect="auto", cmap=cmap,
        interpolation="nearest", vmin=0, vmax=1,
    )

    ax.set_xlabel("Day of Year 2025", fontsize=13, fontweight="bold")
    ax.set_ylabel("Station ID (0-49: Industrial, 50-99: Residential)",
                  fontsize=12, fontweight="bold")
    ax.set_title(
        "PM2.5 Health-Threshold Violations (> 35 μg/m³)\n"
        "Daily Violation Rate per Station",
        fontsize=14, fontweight="bold", pad=12,
    )

    # Horizontal separator between Industrial & Residential
    ax.axhline(49.5, color="white", linewidth=1.5, linestyle="--")
    ax.text(5, 24, "Industrial", fontsize=11, color="white",
            fontweight="bold", va="center")
    ax.text(5, 74, "Residential", fontsize=11, color="white",
            fontweight="bold", va="center")

    # Month markers
    month_starts = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax.set_xticks(month_starts)
    ax.set_xticklabels(month_names, fontsize=10)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Violation Rate (fraction of hours)", fontsize=11)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    if save:
        path = os.path.join(FIGURES_DIR, "task2_daily_violations.png")
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"[Task 2] Saved → {path}")

    return fig


# ─────────────────────────────────────────────────────────────
# Plot 2: Diurnal cycle heatmap (stations × 24 hours)
# ─────────────────────────────────────────────────────────────
def plot_diurnal_heatmap(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Heatmap showing average PM2.5 by hour-of-day for each station."""
    pivot = _pivot_hourly_avg(df)

    fig, ax = plt.subplots(figsize=(12, 8))
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "pm25_diurnal", ["#1A5276", "#F4D03F", "#E74C3C"], N=256
    )
    im = ax.imshow(pivot.values, aspect="auto", cmap=cmap, interpolation="nearest")

    ax.set_xlabel("Hour of Day", fontsize=13, fontweight="bold")
    ax.set_ylabel("Station ID", fontsize=13, fontweight="bold")
    ax.set_title(
        "Diurnal Cycle — Average PM2.5 by Hour of Day\n"
        "Reveals Rush-Hour Pollution Peaks (8 AM & 6 PM)",
        fontsize=14, fontweight="bold", pad=12,
    )
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], fontsize=9)

    ax.axhline(49.5, color="white", linewidth=1.5, linestyle="--")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("PM2.5 (μg/m³)", fontsize=11)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    if save:
        path = os.path.join(FIGURES_DIR, "task2_diurnal_heatmap.png")
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"[Task 2] Saved → {path}")

    return fig


# ─────────────────────────────────────────────────────────────
# Plot 3: Monthly seasonal heatmap (stations × 12 months)
# ─────────────────────────────────────────────────────────────
def plot_monthly_heatmap(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Heatmap: average PM2.5 per month per station."""
    pivot = _pivot_monthly_avg(df)

    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "pm25_monthly", ["#1B4F72", "#F5B041", "#CB4335"], N=256
    )
    im = ax.imshow(pivot.values, aspect="auto", cmap=cmap, interpolation="nearest")

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax.set_xticks(range(12))
    ax.set_xticklabels(month_names, fontsize=10)
    ax.set_xlabel("Month", fontsize=13, fontweight="bold")
    ax.set_ylabel("Station ID", fontsize=13, fontweight="bold")
    ax.set_title(
        "Seasonal Pattern — Average PM2.5 by Month\n"
        "Winter Months Show Elevated Pollution (Heating + Inversions)",
        fontsize=14, fontweight="bold", pad=12,
    )

    ax.axhline(49.5, color="white", linewidth=1.5, linestyle="--")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("PM2.5 (μg/m³)", fontsize=11)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    if save:
        path = os.path.join(FIGURES_DIR, "task2_monthly_heatmap.png")
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"[Task 2] Saved → {path}")

    return fig


def get_analysis_text(df: pd.DataFrame) -> str:
    """Compute and return the periodic-signature analysis."""
    df = df.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["month"] = df["timestamp"].dt.month

    # Hourly variance
    hourly_mean = df.groupby("hour")["PM2.5"].mean()
    hourly_range = hourly_mean.max() - hourly_mean.min()

    # Monthly variance
    monthly_mean = df.groupby("month")["PM2.5"].mean()
    monthly_range = monthly_mean.max() - monthly_mean.min()

    # Violations
    total = len(df)
    violations = (df["PM2.5"] > PM25_HEALTH_THRESHOLD).sum()
    industrial_viol = (
        df[df["zone"] == "Industrial"]["PM2.5"] > PM25_HEALTH_THRESHOLD
    ).sum()

    text = (
        "═══════════════════════════════════════════════════\n"
        "  TASK 2 — PERIODIC SIGNATURE ANALYSIS\n"
        "═══════════════════════════════════════════════════\n\n"
        f"Total data points          : {total:,}\n"
        f"Health-threshold violations: {violations:,} "
        f"({violations/total*100:.2f}%)\n"
        f"Industrial-zone violations : {industrial_viol:,}\n\n"
        "── Diurnal (24-hour) Pattern ──\n"
        f"  Peak hour: {hourly_mean.idxmax():02d}:00  "
        f"({hourly_mean.max():.1f} μg/m³)\n"
        f"  Trough   : {hourly_mean.idxmin():02d}:00  "
        f"({hourly_mean.min():.1f} μg/m³)\n"
        f"  Range    : {hourly_range:.1f} μg/m³\n\n"
        "── Seasonal (Monthly) Pattern ──\n"
        f"  Peak month : Month {monthly_mean.idxmax()}  "
        f"({monthly_mean.max():.1f} μg/m³)\n"
        f"  Trough     : Month {monthly_mean.idxmin()}  "
        f"({monthly_mean.min():.1f} μg/m³)\n"
        f"  Range      : {monthly_range:.1f} μg/m³\n\n"
        "── Conclusion ──\n"
        "Both daily (traffic-driven rush-hour) and monthly (seasonal\n"
        "heating / atmospheric inversions) cycles are present.\n"
        f"The seasonal range ({monthly_range:.1f} μg/m³) exceeds the\n"
        f"diurnal range ({hourly_range:.1f} μg/m³), indicating that\n"
        "30-day seasonal shifts are the dominant driver of sustained\n"
        "health-threshold violations, while 24-hour traffic spikes\n"
        "cause acute but shorter exceedances.\n"
    )
    return text


def run_task2(df: pd.DataFrame | None = None) -> dict:
    """Execute the full Task 2 pipeline."""
    if df is None:
        df = get_data()

    print("\n" + "=" * 60)
    print("  TASK 2 — High-Density Temporal Analysis")
    print("=" * 60)

    fig1 = plot_daily_violation_heatmap(df)
    fig2 = plot_diurnal_heatmap(df)
    fig3 = plot_monthly_heatmap(df)

    analysis = get_analysis_text(df)
    print(analysis)

    return {
        "figures": [fig1, fig2, fig3],
        "analysis": analysis,
    }


if __name__ == "__main__":
    run_task2()
    plt.show()
