"""
Interactive Streamlit Dashboard — Urban Environmental Intelligence Challenge
Student ID: 21F-9432

Usage:
    streamlit run dashboard.py
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy import stats

# ──────────────────────────────────────────────
# Config & Data Import
# ──────────────────────────────────────────────
from config import (
    ENV_VARIABLES, NUM_STATIONS, YEAR,
    PM25_HEALTH_THRESHOLD, PM25_EXTREME_HAZARD,
    INDUSTRIAL_STATIONS, RESIDENTIAL_STATIONS,
    COLOR_INDUSTRIAL, COLOR_RESIDENTIAL,
    CMAP_SEQUENTIAL,
)
from data_ingestion import get_data

# ──────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Urban Environmental Intelligence Dashboard",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS for premium look
# ──────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .main .block-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
    }
    
    h1, h2, h3, h4 {
        font-family: 'Inter', sans-serif !important;
        font-weight: 700 !important;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid rgba(255,255,255,0.1);
        text-align: center;
        margin: 5px 0;
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #00d2ff;
        margin: 0;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #a0a0b0;
        margin: 0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .analysis-box {
        background: rgba(26, 26, 46, 0.8);
        border-left: 4px solid #00d2ff;
        border-radius: 8px;
        padding: 18px 22px;
        margin: 15px 0;
        font-family: 'Inter', monospace;
        font-size: 0.9rem;
        line-height: 1.6;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 24px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Data Loading (cached)
# ──────────────────────────────────────────────
@st.cache_data(show_spinner="Loading air quality data …")
def load_data():
    return get_data(force_synthetic=False)


def render_metric(label, value, color="#00d2ff"):
    st.markdown(f"""
    <div class="metric-card">
        <p class="metric-value" style="color: {color};">{value}</p>
        <p class="metric-label">{label}</p>
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("# 🌍 Environmental Intelligence")
    st.markdown("**Student ID:** 21F-9432")
    st.markdown("**Year:** 2025")
    st.markdown("**Stations:** 100 Global Sensors")
    st.divider()
    
    task = st.radio(
        "📋 Select Task",
        [
            "🏠 Overview",
            "📊 Task 1: Dimensionality (PCA)",
            "🔥 Task 2: Temporal Analysis",
            "📈 Task 3: Distribution Modeling",
            "🔍 Task 4: Visual Integrity Audit",
        ],
        index=0,
    )
    
    st.divider()
    st.markdown("### ⚙️ Filters")
    zone_filter = st.multiselect(
        "Zone", ["Industrial", "Residential"],
        default=["Industrial", "Residential"],
    )
    
    st.divider()
    st.caption("Built with Streamlit • Matplotlib • Scikit-learn")


# Load data
df = load_data()
df_filtered = df[df["zone"].isin(zone_filter)]


# ══════════════════════════════════════════════════════════════
# OVERVIEW PAGE
# ══════════════════════════════════════════════════════════════
if "Overview" in task:
    st.markdown("# 🌍 Urban Environmental Intelligence Dashboard")
    st.markdown("#### Diagnostic Engine for Environmental Anomaly Detection — 100 Global Sensor Nodes, Year 2025")
    st.divider()
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric("Total Records", f"{len(df):,}", "#00d2ff")
    with col2:
        violations = (df["PM2.5"] > PM25_HEALTH_THRESHOLD).sum()
        render_metric("PM2.5 Violations", f"{violations:,}", "#f39c12")
    with col3:
        extremes = (df["PM2.5"] > PM25_EXTREME_HAZARD).sum()
        render_metric("Extreme Events", f"{extremes:,}", "#e74c3c")
    with col4:
        render_metric("Stations", f"{NUM_STATIONS}", "#2ecc71")
    
    st.markdown("---")
    
    # Summary stats
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### 📊 Variable Statistics")
        stats_df = df[ENV_VARIABLES].describe().round(2).T
        st.dataframe(stats_df, use_container_width=True)
    
    with col_b:
        st.markdown("### 🗺️ Zone Comparison")
        zone_stats = df.groupby("zone")[ENV_VARIABLES].mean().round(2).T
        st.dataframe(zone_stats, use_container_width=True)
    
    # Quick Time Series
    st.markdown("### 📈 PM2.5 Daily Average (All Stations)")
    daily_avg = df.groupby([df["timestamp"].dt.date, "zone"])["PM2.5"].mean().reset_index()
    daily_avg.columns = ["date", "zone", "PM2.5"]
    
    fig, ax = plt.subplots(figsize=(14, 4))
    for zone in ["Industrial", "Residential"]:
        sub = daily_avg[daily_avg["zone"] == zone]
        color = COLOR_INDUSTRIAL if zone == "Industrial" else COLOR_RESIDENTIAL
        ax.plot(sub["date"], sub["PM2.5"], color=color, alpha=0.8, linewidth=1.2, label=zone)
    ax.axhline(PM25_HEALTH_THRESHOLD, color="#F39C12", linestyle="--", linewidth=1.5, label="Health Threshold (35)")
    ax.legend(fontsize=10)
    ax.set_ylabel("PM2.5 (μg/m³)", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════
# TASK 1: DIMENSIONALITY (PCA)
# ══════════════════════════════════════════════════════════════
elif "Task 1" in task:
    st.markdown("# 📊 Task 1: Dimensionality Challenge (PCA)")
    st.markdown("**Objective:** Project 6 environmental variables → 2D to reveal Industrial vs. Residential clustering.")
    st.divider()
    
    # Compute PCA
    df_stations = df_filtered.groupby(["station_id", "station_name", "zone"])[ENV_VARIABLES].mean().reset_index()
    X = df_stations[ENV_VARIABLES].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    var1 = pca.explained_variance_ratio_[0] * 100
    var2 = pca.explained_variance_ratio_[1] * 100
    
    col1, col2, col3 = st.columns(3)
    with col1:
        render_metric("PC1 Variance", f"{var1:.1f}%", "#3498db")
    with col2:
        render_metric("PC2 Variance", f"{var2:.1f}%", "#e74c3c")
    with col3:
        render_metric("Cumulative", f"{var1 + var2:.1f}%", "#2ecc71")
    
    st.markdown("---")
    
    # PCA Scatter
    col_a, col_b = st.columns([3, 2])
    with col_a:
        st.markdown("### PCA Scatter — Zone Clustering")
        fig, ax = plt.subplots(figsize=(10, 7))
        zones = df_stations["zone"].values
        colors = [COLOR_INDUSTRIAL if z == "Industrial" else COLOR_RESIDENTIAL for z in zones]
        ax.scatter(X_pca[:, 0], X_pca[:, 1], c=colors, s=90, alpha=0.85, edgecolors="white", linewidths=0.6)
        ax.set_xlabel(f"PC 1  ({var1:.1f}% variance)", fontsize=13, fontweight="bold")
        ax.set_ylabel(f"PC 2  ({var2:.1f}% variance)", fontsize=13, fontweight="bold")
        ax.set_title("PCA Projection — 6D → 2D", fontsize=14, fontweight="bold")
        handles = [
            mpatches.Patch(color=COLOR_INDUSTRIAL, label="Industrial"),
            mpatches.Patch(color=COLOR_RESIDENTIAL, label="Residential"),
        ]
        ax.legend(handles=handles, fontsize=11, loc="upper right")
        ax.grid(True, alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    
    with col_b:
        st.markdown("### PCA Loadings")
        loadings = pd.DataFrame(pca.components_.T, columns=["PC1", "PC2"], index=ENV_VARIABLES)
        
        fig, axes = plt.subplots(2, 1, figsize=(6, 8))
        for i, pc in enumerate(["PC1", "PC2"]):
            vals = loadings[pc].values
            colors_bar = ["#E74C3C" if v > 0 else "#3498DB" for v in vals]
            axes[i].barh(ENV_VARIABLES, vals, color=colors_bar, edgecolor="white", height=0.55)
            axes[i].set_title(f"{pc} ({pca.explained_variance_ratio_[i]*100:.1f}%)", fontsize=12, fontweight="bold")
            axes[i].axvline(0, color="gray", linewidth=0.8, linestyle="--")
            axes[i].spines["top"].set_visible(False)
            axes[i].spines["right"].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    
    # Biplot
    st.markdown("### Biplot — Loadings + Scatter")
    fig, ax = plt.subplots(figsize=(10, 8))
    zones = df_stations["zone"].values
    colors = [COLOR_INDUSTRIAL if z == "Industrial" else COLOR_RESIDENTIAL for z in zones]
    ax.scatter(X_pca[:, 0], X_pca[:, 1], c=colors, s=80, alpha=0.7, edgecolors="white", linewidths=0.5)
    loadings_raw = pca.components_.T
    scale = max(np.abs(X_pca).max(axis=0)) * 0.85
    for i, var in enumerate(ENV_VARIABLES):
        ax.annotate("", xy=(loadings_raw[i, 0] * scale, loadings_raw[i, 1] * scale),
                     xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#2C3E50", lw=2))
        ax.text(loadings_raw[i, 0] * scale * 1.12, loadings_raw[i, 1] * scale * 1.12,
                var, fontsize=11, fontweight="bold", color="#2C3E50", ha="center", va="center")
    ax.set_xlabel(f"PC 1 ({var1:.1f}%)", fontsize=13, fontweight="bold")
    ax.set_ylabel(f"PC 2 ({var2:.1f}%)", fontsize=13, fontweight="bold")
    ax.set_title("Biplot — PCA Projection with Loading Vectors", fontsize=14, fontweight="bold")
    handles = [mpatches.Patch(color=COLOR_INDUSTRIAL, label="Industrial"),
               mpatches.Patch(color=COLOR_RESIDENTIAL, label="Residential")]
    ax.legend(handles=handles, fontsize=11, loc="upper right")
    ax.grid(True, alpha=0.2, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    
    # Analysis
    st.markdown("### 📝 Analysis")
    st.markdown(f"""
    <div class="analysis-box">
    <strong>Justification for PCA:</strong><br>
    PCA was chosen over t-SNE and UMAP because it produces <em>interpretable axes</em> via loadings, 
    is deterministic, and computationally efficient for 876K+ data points.<br><br>
    <strong>Loadings Interpretation:</strong><br>
    • <strong>PC1</strong> ({var1:.1f}% variance) is driven by particulate matter (PM2.5, PM10) and NO2 — 
    the classic markers of industrial combustion and traffic.<br>
    • <strong>PC2</strong> ({var2:.1f}% variance) captures weather-related variation (Temperature, Humidity) 
    and photochemical Ozone.<br><br>
    The clear spatial separation confirms that <u>pollution variables are the strongest discriminators</u> 
    between Industrial and Residential zones.
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TASK 2: TEMPORAL ANALYSIS
# ══════════════════════════════════════════════════════════════
elif "Task 2" in task:
    st.markdown("# 🔥 Task 2: High-Density Temporal Analysis")
    st.markdown("**Objective:** Visualise PM2.5 violations across 100 sensors without the clutter of 100 line charts.")
    st.divider()
    
    # Metrics
    violations = (df["PM2.5"] > PM25_HEALTH_THRESHOLD).sum()
    ind_viol = (df[df["zone"] == "Industrial"]["PM2.5"] > PM25_HEALTH_THRESHOLD).sum()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        render_metric("Total Violations", f"{violations:,}", "#f39c12")
    with col2:
        render_metric("Industrial Violations", f"{ind_viol:,}", "#e74c3c")
    with col3:
        render_metric("% from Industrial", f"{ind_viol/max(violations,1)*100:.1f}%", "#e74c3c")
    
    st.markdown("---")
    
    # Daily Violation Heatmap
    st.markdown("### 🗓️ Daily Violation Rate Heatmap (Stations × 365 Days)")
    dfv = df.copy()
    dfv["date"] = dfv["timestamp"].dt.date
    dfv["violated"] = (dfv["PM2.5"] > PM25_HEALTH_THRESHOLD).astype(int)
    daily = dfv.groupby(["station_id", "date"])["violated"].mean().reset_index().rename(columns={"violated": "vr"})
    pivot = daily.pivot(index="station_id", columns="date", values="vr").fillna(0)
    
    fig, ax = plt.subplots(figsize=(16, 7))
    cmap = mcolors.LinearSegmentedColormap.from_list("viol", ["#1B2631", "#F39C12", "#E74C3C", "#C0392B"], N=256)
    im = ax.imshow(pivot.values, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=1)
    ax.set_xlabel("Day of Year 2025", fontsize=12, fontweight="bold")
    ax.set_ylabel("Station ID (0-49: Industrial, 50-99: Residential)", fontsize=11, fontweight="bold")
    ax.set_title("PM2.5 Health-Threshold Violations (>35 μg/m³) — Daily Rate per Station", fontsize=13, fontweight="bold")
    ax.axhline(49.5, color="white", linewidth=1.5, linestyle="--")
    ax.text(5, 24, "Industrial", fontsize=11, color="white", fontweight="bold", va="center")
    ax.text(5, 74, "Residential", fontsize=11, color="white", fontweight="bold", va="center")
    month_starts = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax.set_xticks(month_starts)
    ax.set_xticklabels(month_names, fontsize=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Violation Rate", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    
    # Diurnal + Monthly side by side
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.markdown("### 🕐 Diurnal Cycle (Hour of Day)")
        dfh = df.copy()
        dfh["hour"] = dfh["timestamp"].dt.hour
        hourly = dfh.groupby(["station_id", "hour"])["PM2.5"].mean().reset_index()
        pivot_h = hourly.pivot(index="station_id", columns="hour", values="PM2.5")
        
        fig, ax = plt.subplots(figsize=(9, 6))
        cmap_d = mcolors.LinearSegmentedColormap.from_list("d", ["#1A5276", "#F4D03F", "#E74C3C"], N=256)
        im = ax.imshow(pivot_h.values, aspect="auto", cmap=cmap_d, interpolation="nearest")
        ax.set_xlabel("Hour of Day", fontsize=12, fontweight="bold")
        ax.set_ylabel("Station ID", fontsize=12, fontweight="bold")
        ax.set_title("Diurnal Pattern — Rush Hour Peaks", fontsize=13, fontweight="bold")
        ax.set_xticks(range(0, 24, 3))
        ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 3)])
        ax.axhline(49.5, color="white", linewidth=1.5, linestyle="--")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).set_label("PM2.5 (μg/m³)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    
    with col_b:
        st.markdown("### 📅 Seasonal Pattern (Monthly)")
        dfm = df.copy()
        dfm["month"] = dfm["timestamp"].dt.month
        monthly = dfm.groupby(["station_id", "month"])["PM2.5"].mean().reset_index()
        pivot_m = monthly.pivot(index="station_id", columns="month", values="PM2.5")
        
        fig, ax = plt.subplots(figsize=(9, 6))
        cmap_m = mcolors.LinearSegmentedColormap.from_list("m", ["#1B4F72", "#F5B041", "#CB4335"], N=256)
        im = ax.imshow(pivot_m.values, aspect="auto", cmap=cmap_m, interpolation="nearest")
        ax.set_xticks(range(12))
        ax.set_xticklabels(month_names, fontsize=9)
        ax.set_xlabel("Month", fontsize=12, fontweight="bold")
        ax.set_ylabel("Station ID", fontsize=12, fontweight="bold")
        ax.set_title("Seasonal Pattern — Winter Peaks", fontsize=13, fontweight="bold")
        ax.axhline(49.5, color="white", linewidth=1.5, linestyle="--")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).set_label("PM2.5 (μg/m³)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    
    # Analysis
    dfana = df.copy()
    dfana["hour"] = dfana["timestamp"].dt.hour
    dfana["month"] = dfana["timestamp"].dt.month
    hourly_mean = dfana.groupby("hour")["PM2.5"].mean()
    monthly_mean = dfana.groupby("month")["PM2.5"].mean()
    h_range = hourly_mean.max() - hourly_mean.min()
    m_range = monthly_mean.max() - monthly_mean.min()
    
    st.markdown("### 📝 Periodic Signature Analysis")
    st.markdown(f"""
    <div class="analysis-box">
    <strong>Diurnal (24-hour) Cycle:</strong><br>
    Peak at {hourly_mean.idxmax():02d}:00 ({hourly_mean.max():.1f} μg/m³), 
    Trough at {hourly_mean.idxmin():02d}:00 ({hourly_mean.min():.1f} μg/m³). 
    Range: {h_range:.1f} μg/m³<br><br>
    <strong>Seasonal (30-day) Cycle:</strong><br>
    Peak in Month {monthly_mean.idxmax()} ({monthly_mean.max():.1f} μg/m³), 
    Trough in Month {monthly_mean.idxmin()} ({monthly_mean.min():.1f} μg/m³). 
    Range: {m_range:.1f} μg/m³<br><br>
    <strong>Conclusion:</strong> Both daily and seasonal cycles are present. 
    The seasonal range ({m_range:.1f} μg/m³) exceeds the diurnal range ({h_range:.1f} μg/m³), 
    indicating that <u>30-day seasonal shifts</u> are the dominant driver.
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TASK 3: DISTRIBUTION
# ══════════════════════════════════════════════════════════════
elif "Task 3" in task:
    st.markdown("# 📈 Task 3: Distribution Modelling & Tail Integrity")
    st.markdown("**Objective:** Reveal the probability of extreme hazard events (PM2.5 > 200 μg/m³).")
    st.divider()
    
    # Select industrial station
    industrial_df = df[df["zone"] == "Industrial"]
    station_extremes = (
        industrial_df[industrial_df["PM2.5"] > PM25_EXTREME_HAZARD]
        .groupby("station_id").size().sort_values(ascending=False)
    )
    
    available_stations = sorted(industrial_df["station_id"].unique())
    default_station = int(station_extremes.index[0]) if len(station_extremes) > 0 else available_stations[0]
    
    selected_station = st.selectbox(
        "🏭 Select Industrial Station",
        available_stations,
        index=available_stations.index(default_station),
    )
    
    pm25 = industrial_df[industrial_df["station_id"] == selected_station]["PM2.5"].dropna()
    
    p90 = np.percentile(pm25, 90)
    p95 = np.percentile(pm25, 95)
    p99 = np.percentile(pm25, 99)
    n_extreme = (pm25 > PM25_EXTREME_HAZARD).sum()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric("Observations", f"{len(pm25):,}", "#3498db")
    with col2:
        render_metric("99th Percentile", f"{p99:.1f}", "#f39c12")
    with col3:
        render_metric("Extreme Events", f"{n_extreme}", "#e74c3c")
    with col4:
        render_metric("Mean PM2.5", f"{pm25.mean():.1f}", "#2ecc71")
    
    st.markdown("---")
    
    col_a, col_b = st.columns(2)
    
    # Plot 1: Linear
    with col_a:
        st.markdown("### Plot 1: Linear Scale (Peak Optimised)")
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.hist(pm25, bins=80, density=True, alpha=0.45, color="#3498DB", edgecolor="white", linewidth=0.4)
        kde = stats.gaussian_kde(pm25, bw_method=0.15)
        x_grid = np.linspace(pm25.min(), pm25.max(), 500)
        ax.plot(x_grid, kde(x_grid), color="#E74C3C", linewidth=2.5, label="KDE")
        ax.axvline(PM25_HEALTH_THRESHOLD, color="#F39C12", linewidth=2, linestyle="--", label=f"Health ({PM25_HEALTH_THRESHOLD})")
        ax.axvline(PM25_EXTREME_HAZARD, color="#8E44AD", linewidth=2, linestyle="--", label=f"Extreme ({PM25_EXTREME_HAZARD})")
        ax.axvline(p99, color="#1ABC9C", linewidth=2, linestyle=":", label=f"99th pctl ({p99:.1f})")
        ax.set_xlabel("PM2.5 (μg/m³)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Density", fontsize=12, fontweight="bold")
        ax.set_title("Linear Scale — Peak Visibility", fontsize=13, fontweight="bold")
        ax.legend(fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    
    # Plot 2: Log
    with col_b:
        st.markdown("### Plot 2: Log Scale (Tail Optimised)")
        fig, ax = plt.subplots(figsize=(9, 5.5))
        pm25_pos = pm25[pm25 > 0]
        log_bins = np.logspace(np.log10(pm25_pos.min()), np.log10(pm25_pos.max()), 80)
        ax.hist(pm25_pos, bins=log_bins, density=True, alpha=0.45, color="#2ECC71", edgecolor="white", linewidth=0.4)
        log_data = np.log10(pm25_pos)
        kde_log = stats.gaussian_kde(log_data, bw_method=0.15)
        x_log = np.linspace(log_data.min(), log_data.max(), 500)
        x_lin = 10 ** x_log
        kde_vals = kde_log(x_log) / (x_lin * np.log(10))
        ax.plot(x_lin, kde_vals, color="#E74C3C", linewidth=2.5, label="KDE (log)")
        ax.set_xscale("log")
        ax.axvline(PM25_HEALTH_THRESHOLD, color="#F39C12", linewidth=2, linestyle="--", label=f"Health ({PM25_HEALTH_THRESHOLD})")
        ax.axvline(PM25_EXTREME_HAZARD, color="#8E44AD", linewidth=2, linestyle="--", label=f"Extreme ({PM25_EXTREME_HAZARD})")
        ax.axvline(p99, color="#1ABC9C", linewidth=2, linestyle=":", label=f"99th pctl ({p99:.1f})")
        ax.set_xlabel("PM2.5 (μg/m³) [log scale]", fontsize=12, fontweight="bold")
        ax.set_ylabel("Density", fontsize=12, fontweight="bold")
        ax.set_title("Log Scale — Tail Visibility", fontsize=13, fontweight="bold")
        ax.legend(fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    
    st.markdown("### 📝 Analysis")
    st.markdown(f"""
    <div class="analysis-box">
    <strong>99th Percentile:</strong> {p99:.2f} μg/m³<br>
    <strong>Extreme Events (>200):</strong> {n_extreme} out of {len(pm25):,} ({n_extreme/len(pm25)*100:.4f}%)<br><br>
    <strong>Plot Comparison:</strong><br>
    • <strong>Linear scale</strong> clearly shows the mode but compresses the tail into ~1 pixel.<br>
    • <strong>Log scale</strong> stretches the tail, making extreme events distinctly visible.<br><br>
    <strong>Conclusion:</strong> The log-scale is the more <em>honest</em> depiction because it does not 
    visually suppress rare, high-impact events and preserves proportional distances.
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TASK 4: VISUAL INTEGRITY AUDIT
# ══════════════════════════════════════════════════════════════
elif "Task 4" in task:
    st.markdown("# 🔍 Task 4: Visual Integrity Audit")
    st.markdown("**Proposal:** 3D Bar Chart for Pollution × Population Density × Region")
    st.divider()
    
    st.markdown("""
    <div class="analysis-box">
    <h3 style="color: #e74c3c; margin-top: 0;">❌ DECISION: REJECTED</h3>
    <strong>1. Lie Factor > 1.0:</strong> 3D bars suffer from perspective distortion — bars farther from 
    the viewer appear smaller, violating the principle that visual size should equal statistical size.<br><br>
    <strong>2. Data-Ink Ratio ≈ 0.3:</strong> 3D rendering adds depth faces, shadows, and non-data 
    surfaces — pure chart junk. A clean 2D chart achieves > 0.8.<br><br>
    <strong>3. Occlusion:</strong> Front bars can completely hide back bars, making data invisible.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    summary = df.groupby(["station_id", "station_name", "zone", "region", "population_density"]).agg(
        avg_pm25=("PM2.5", "mean"), max_pm25=("PM2.5", "max")
    ).reset_index()
    
    # Small Multiples
    st.markdown("### 📊 Replacement 1: Small Multiples")
    regions = sorted(summary["region"].unique())
    n_regions = len(regions)
    
    fig, axes = plt.subplots(1, n_regions, figsize=(4 * n_regions, 5), sharey=True)
    norm = mcolors.Normalize(vmin=summary["population_density"].min(), vmax=summary["population_density"].max())
    cmap = plt.cm.get_cmap(CMAP_SEQUENTIAL)
    
    for i, region in enumerate(regions):
        ax = axes[i] if n_regions > 1 else axes
        sub = summary[summary["region"] == region]
        for _, row in sub.iterrows():
            color = cmap(norm(row["population_density"]))
            offset = -0.15 if row["zone"] == "Industrial" else 0.15
            ax.bar(offset, row["avg_pm25"], width=0.25, color=color, edgecolor="white", linewidth=0.5, alpha=0.85)
        ax.set_title(region, fontsize=12, fontweight="bold")
        ax.set_xticks([-.15, .15])
        ax.set_xticklabels(["Ind.", "Res."], fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if i == 0:
            ax.set_ylabel("Avg PM2.5 (μg/m³)", fontsize=11, fontweight="bold")
    
    fig.suptitle("Small Multiples — Pollution × Zone × Region\nColour = Population Density (YlOrRd)", fontsize=13, fontweight="bold", y=1.04)
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.04)
    cbar.set_label("Pop. Density", fontsize=10)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    
    # Bivariate Map
    st.markdown("### 🗺️ Replacement 2: Bivariate Scatter Map")
    fig, ax = plt.subplots(figsize=(12, 7))
    region_colors = {"Central": "#E74C3C", "East": "#3498DB", "North": "#2ECC71", "South": "#F39C12", "West": "#9B59B6"}
    zone_markers = {"Industrial": "s", "Residential": "o"}
    for (region, zone), grp in summary.groupby(["region", "zone"]):
        ax.scatter(grp["population_density"], grp["avg_pm25"],
                   c=region_colors.get(region, "#7F8C8D"),
                   marker=zone_markers.get(zone, "o"),
                   s=100 if zone == "Industrial" else 70,
                   alpha=0.8, edgecolors="white", linewidths=0.5,
                   label=f"{region} — {zone}")
    ax.set_xlabel("Population Density (people/km²)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Mean PM2.5 (μg/m³)", fontsize=13, fontweight="bold")
    ax.set_title("Bivariate Map — Pollution vs. Population Density\n□ Industrial, ○ Residential", fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, ncol=2, loc="upper left", framealpha=0.9, edgecolor="gray")
    ax.grid(True, alpha=0.2, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    
    # Grouped bars
    st.markdown("### 📊 Replacement 3: Grouped 2D Bars")
    region_zone = summary.groupby(["region", "zone"])["avg_pm25"].mean().reset_index()
    x = np.arange(n_regions)
    width = 0.35
    fig, ax = plt.subplots(figsize=(11, 5))
    ind = region_zone[region_zone["zone"] == "Industrial"].set_index("region")
    res = region_zone[region_zone["zone"] == "Residential"].set_index("region")
    bars1 = ax.bar(x - width/2, [ind.loc[r, "avg_pm25"] if r in ind.index else 0 for r in regions], width, label="Industrial", color="#E74C3C", edgecolor="white", alpha=0.85)
    bars2 = ax.bar(x + width/2, [res.loc[r, "avg_pm25"] if r in res.index else 0 for r in regions], width, label="Residential", color="#2ECC71", edgecolor="white", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(regions, fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean PM2.5 (μg/m³)", fontsize=12, fontweight="bold")
    ax.set_title("Clean 2D Grouped Bars — No Perspective Distortion", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.3, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    
    # Color scale justification
    st.markdown("### 🎨 Colour Scale Justification")
    st.markdown("""
    <div class="analysis-box">
    <strong>Choice: Sequential (YlOrRd) over Rainbow</strong><br><br>
    <strong>1. Perceptual Uniformity:</strong> YlOrRd has monotonically increasing luminance — 
    darker always means "more". Rainbow has arbitrary luminance jumps.<br><br>
    <strong>2. Weber-Fechner Law:</strong> Human brightness perception is logarithmic. 
    Sequential scales align with this perceptual model.<br><br>
    <strong>3. Accessibility:</strong> ~8% of males have colour-vision deficiency. 
    Sequential palettes remain readable; rainbow scales create ambiguous bands.
    </div>
    """, unsafe_allow_html=True)
