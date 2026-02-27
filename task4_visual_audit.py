
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable

from config import (
    FIGURES_DIR, FIGURE_DPI, NUM_STATIONS,
    CMAP_SEQUENTIAL, ENV_VARIABLES,
)
from data_ingestion import get_data


# ─────────────────────────────────────────────────────────────
# Helper: aggregate station-level data
# ─────────────────────────────────────────────────────────────
def _prepare_station_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean PM2.5 and population density per station."""
    agg = df.groupby(["station_id", "station_name", "zone", "region",
                       "population_density"]).agg(
        avg_pm25=("PM2.5", "mean"),
        max_pm25=("PM2.5", "max"),
        avg_pm10=("PM10", "mean"),
    ).reset_index()
    return agg


# ─────────────────────────────────────────────────────────────
# Plot 1: Small Multiples — faceted by Region
# ─────────────────────────────────────────────────────────────
def plot_small_multiples(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """
    Small-multiples bar chart: one panel per Region.
    X-axis = Zone (Industrial / Residential)
    Y-axis = Mean PM2.5
    Colour  = Population Density (sequential scale)
    """
    summary = _prepare_station_summary(df)
    regions = sorted(summary["region"].unique())
    n_regions = len(regions)

    fig, axes = plt.subplots(1, n_regions, figsize=(4 * n_regions, 6),
                             sharey=True)

    norm = mcolors.Normalize(
        vmin=summary["population_density"].min(),
        vmax=summary["population_density"].max(),
    )
    cmap = plt.cm.get_cmap(CMAP_SEQUENTIAL)

    for i, region in enumerate(regions):
        ax = axes[i] if n_regions > 1 else axes
        sub = summary[summary["region"] == region]

        for _, row in sub.iterrows():
            color = cmap(norm(row["population_density"]))
            offset = -0.15 if row["zone"] == "Industrial" else 0.15
            x_pos = 0 + offset
            ax.bar(
                x_pos, row["avg_pm25"], width=0.25,
                color=color, edgecolor="white", linewidth=0.5,
                alpha=0.85,
            )

        ax.set_title(region, fontsize=13, fontweight="bold")
        ax.set_xticks([-.15, .15])
        ax.set_xticklabels(["Industrial", "Residential"], fontsize=9,
                           rotation=30, ha="right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if i == 0:
            ax.set_ylabel("Avg PM2.5 (μg/m³)", fontsize=12, fontweight="bold")

    fig.suptitle(
        "Small Multiples — Pollution × Zone × Region\n"
        "Colour = Population Density (Sequential Scale: YlOrRd)",
        fontsize=14, fontweight="bold", y=1.04,
    )

    # Colour bar
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.04)
    cbar.set_label("Population Density (people/km²)", fontsize=11)

    fig.tight_layout()

    if save:
        path = os.path.join(FIGURES_DIR, "task4_small_multiples.png")
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"[Task 4] Saved → {path}")

    return fig


# ─────────────────────────────────────────────────────────────
# Plot 2: Bivariate Scatter Map
# ─────────────────────────────────────────────────────────────
def plot_bivariate_map(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """
    Bivariate scatter: X = Population Density, Y = Mean PM2.5,
    colour = Region, shape = Zone.
    """
    summary = _prepare_station_summary(df)

    fig, ax = plt.subplots(figsize=(12, 8))

    region_colors = {
        "Central": "#E74C3C",
        "East": "#3498DB",
        "North": "#2ECC71",
        "South": "#F39C12",
        "West": "#9B59B6",
    }
    zone_markers = {"Industrial": "s", "Residential": "o"}

    for (region, zone), grp in summary.groupby(["region", "zone"]):
        ax.scatter(
            grp["population_density"], grp["avg_pm25"],
            c=region_colors.get(region, "#7F8C8D"),
            marker=zone_markers.get(zone, "o"),
            s=100 if zone == "Industrial" else 70,
            alpha=0.8, edgecolors="white", linewidths=0.5,
            label=f"{region} — {zone}",
        )

    ax.set_xlabel("Population Density (people/km²)", fontsize=13,
                  fontweight="bold")
    ax.set_ylabel("Mean PM2.5 (μg/m³)", fontsize=13, fontweight="bold")
    ax.set_title(
        "Bivariate Map — Pollution vs. Population Density\n"
        "Colour = Region, Shape = Zone (□ Industrial, ○ Residential)",
        fontsize=14, fontweight="bold", pad=12,
    )

    ax.legend(fontsize=9, ncol=2, loc="upper left",
              framealpha=0.9, edgecolor="gray")
    ax.grid(True, alpha=0.2, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    if save:
        path = os.path.join(FIGURES_DIR, "task4_bivariate_map.png")
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"[Task 4] Saved → {path}")

    return fig


# ─────────────────────────────────────────────────────────────
# Plot 3: Grouped Bar Chart (clean 2D alternative to 3D)
# ─────────────────────────────────────────────────────────────
def plot_grouped_bars(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """
    Grouped 2D bar chart: Region × Zone comparison.
    Clean, high data-ink ratio alternative to the proposed 3D chart.
    """
    summary = _prepare_station_summary(df)

    region_zone = (
        summary.groupby(["region", "zone"])["avg_pm25"]
        .mean()
        .reset_index()
    )

    regions = sorted(region_zone["region"].unique())
    n = len(regions)
    x = np.arange(n)
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    industrial = region_zone[region_zone["zone"] == "Industrial"].set_index("region")
    residential = region_zone[region_zone["zone"] == "Residential"].set_index("region")

    bars1 = ax.bar(
        x - width / 2,
        [industrial.loc[r, "avg_pm25"] if r in industrial.index else 0 for r in regions],
        width, label="Industrial",
        color="#E74C3C", edgecolor="white", alpha=0.85,
    )
    bars2 = ax.bar(
        x + width / 2,
        [residential.loc[r, "avg_pm25"] if r in residential.index else 0 for r in regions],
        width, label="Residential",
        color="#2ECC71", edgecolor="white", alpha=0.85,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(regions, fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean PM2.5 (μg/m³)", fontsize=13, fontweight="bold")
    ax.set_title(
        "Pollution by Region & Zone — Clean 2D Grouped Bars\n"
        "(Replaces Proposed 3D Bar Chart — No Perspective Distortion)",
        fontsize=14, fontweight="bold", pad=12,
    )
    ax.legend(fontsize=11, framealpha=0.9, edgecolor="gray")

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.5,
                f"{h:.1f}", ha="center", va="bottom", fontsize=9,
            )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    if save:
        path = os.path.join(FIGURES_DIR, "task4_grouped_bars.png")
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"[Task 4] Saved → {path}")

    return fig


def get_analysis_text() -> str:
    """Return the visual integrity audit report."""
    text = (
        "═══════════════════════════════════════════════════\n"
        "  TASK 4 — VISUAL INTEGRITY AUDIT REPORT\n"
        "═══════════════════════════════════════════════════\n\n"
        "── PROPOSAL: 3D Bar Chart ──\n"
        "  Decision: ❌ REJECTED\n\n"
        "── Reasons for Rejection ──\n\n"
        "1. Lie Factor > 1.0\n"
        "   3D bars introduce perspective projection, which makes bars\n"
        "   farther from the viewer appear smaller. Two bars representing\n"
        "   the same value will appear to have different heights. This\n"
        "   violates Tufte's Lie Factor principle (the visual size of an\n"
        "   effect should equal its statistical size).\n\n"
        "2. Data-Ink Ratio ≈ 0.3\n"
        "   The 3D rendering adds depth faces, shadows, and perspective\n"
        "   gridlines — none of which encode data. Tufte recommends\n"
        "   maximising the fraction of ink that represents data. A clean\n"
        "   2D bar chart achieves a data-ink ratio > 0.8.\n\n"
        "3. Occlusion\n"
        "   In 3D plots, front bars can hide back bars entirely,\n"
        "   making some data invisible. This is a critical failure for\n"
        "   any analytical dashboard.\n\n"
        "── Replacement: Small Multiples + Bivariate Map ──\n"
        "  We implement both alternatives:\n"
        "  • Small Multiples: One panel per region, allowing direct\n"
        "    visual comparison without occlusion or perspective distortion.\n"
        "  • Bivariate Scatter: Uses position (x, y) for two quantitative\n"
        "    variables and colour/shape for categorical ones.\n\n"
        "── Colour Scale Justification ──\n"
        "  Choice: Sequential (YlOrRd) over Rainbow\n\n"
        "  1. Perceptual Uniformity: YlOrRd has monotonically increasing\n"
        "     luminance — darker values always mean 'more'. Rainbow\n"
        "     scales have arbitrary luminance jumps (bright yellow, dark\n"
        "     blue) that do not map to data ordering.\n\n"
        "  2. Weber-Fechner Law: Human perception of brightness is\n"
        "     logarithmic. Sequential scales align with this, providing\n"
        "     perceptually equal steps. Rainbow scales violate this.\n\n"
        "  3. Accessibility: ~8% of males have colour-vision deficiency.\n"
        "     Sequential scales remain readable under CVD simulation;\n"
        "     rainbow scales produce ambiguous bands.\n"
    )
    return text


def run_task4(df: pd.DataFrame | None = None) -> dict:
    """Execute the full Task 4 pipeline."""
    if df is None:
        df = get_data()

    print("\n" + "=" * 60)
    print("  TASK 4 — Visual Integrity Audit")
    print("=" * 60)

    fig1 = plot_small_multiples(df)
    fig2 = plot_bivariate_map(df)
    fig3 = plot_grouped_bars(df)

    analysis = get_analysis_text()
    print(analysis)

    return {
        "figures": [fig1, fig2, fig3],
        "analysis": analysis,
    }


if __name__ == "__main__":
    run_task4()
    plt.show()
