# Urban Environmental Intelligence Challenge
## Student ID: 21F-9432

### Data Science Assignment 02 — Smart City Diagnostic Engine

---

## 📖 Overview

This project builds a diagnostic engine for identifying environmental anomalies using
data from 100 global sensor nodes. Each node records hourly values for **PM2.5, PM10,
NO2, Ozone, Temperature, and Humidity** throughout 2025 (876,000 total records).

## 🏗️ Architecture

```
├── config.py               # Central configuration (constants, paths, thresholds)
├── data_ingestion.py       # Data fetching (OpenAQ API + synthetic fallback)
├── task1_dimensionality.py # Task 1: PCA dimensionality reduction
├── task2_temporal.py       # Task 2: High-density temporal heatmaps
├── task3_distribution.py   # Task 3: Distribution modelling & tail integrity
├── task4_visual_audit.py   # Task 4: Visual integrity audit (Lie Factor analysis)
├── main.py                 # Master pipeline (runs all 4 tasks)
├── dashboard.py            # Interactive Streamlit dashboard
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (generates data + all figures)
python main.py

# 3. Launch the interactive dashboard
streamlit run dashboard.py
```

## 📊 Task Breakdown

### Task 1: Dimensionality Challenge (PCA)
- **Method:** Principal Component Analysis
- **Justification:** Interpretable loadings, deterministic, efficient on 876K rows
- **Finding:** PM2.5, PM10, and NO2 drive PC1 (pollution axis); Temperature/Humidity drive PC2

### Task 2: High-Density Temporal Analysis
- **Method:** Temporal heatmaps (stations × time) — avoids 100-line-chart clutter
- **Finding:** Both 24-hour (rush-hour) and 30-day (seasonal) patterns exist; seasonal dominates

### Task 3: Distribution Modelling & Tail Integrity
- **Method:** Dual KDE plots (linear for peaks, log-scale for tails)
- **Finding:** Log-scale is the more "honest" depiction — it preserves multiplicative distance

### Task 4: Visual Integrity Audit
- **Decision:** 3D bar chart REJECTED (Lie Factor > 1, Data-Ink Ratio ≈ 0.3)
- **Replacement:** Small multiples + bivariate scatter + grouped bars
- **Colour scale:** Sequential (YlOrRd) preferred over Rainbow for perceptual uniformity

## 🔬 Big Data Handling
- Data stored in **compressed Parquet** format (Snappy compression)
- Efficient vectorised NumPy operations for data generation
- Station-level aggregation before PCA to avoid memory issues
- Cached data loading in Streamlit dashboard

## 📝 Technical Constraints Met
1. ✅ Big Data Handling (Parquet, vectorised ops, caching)
2. ✅ No Graphical Ducks (no 3D effects, shadows, or unnecessary grids)
3. ✅ Reproducibility (modular Python .py pipeline, random seed = 9432)
4. ✅ Interactive Streamlit Dashboard
