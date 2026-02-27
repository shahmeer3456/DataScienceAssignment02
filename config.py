
import os

# ──────────────────────────────────────────────
# Project Paths
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

# Create directories if they don't exist
for d in [DATA_DIR, OUTPUT_DIR, FIGURES_DIR]:
    os.makedirs(d, exist_ok=True)

# ──────────────────────────────────────────────
# Data Parameters
# ──────────────────────────────────────────────
NUM_STATIONS = 100
YEAR = 2025
HOURS_PER_DAY = 24
DAYS_IN_YEAR = 365
TOTAL_HOURS = HOURS_PER_DAY * DAYS_IN_YEAR  # 8760

# Environmental variables monitored
ENV_VARIABLES = ["PM2.5", "PM10", "NO2", "Ozone", "Temperature", "Humidity"]

# Zone classification
ZONE_TYPES = ["Industrial", "Residential"]

# ──────────────────────────────────────────────
# Health & Safety Thresholds
# ──────────────────────────────────────────────
PM25_HEALTH_THRESHOLD = 35.0       # μg/m³ — WHO Health Threshold
PM25_EXTREME_HAZARD = 200.0        # μg/m³ — Extreme Hazard level
PM10_THRESHOLD = 150.0             # μg/m³
NO2_THRESHOLD = 100.0              # ppb
OZONE_THRESHOLD = 70.0             # ppb

# ──────────────────────────────────────────────
# OpenAQ API Configuration
# ──────────────────────────────────────────────
OPENAQ_BASE_URL = "https://api.openaq.org/v3"
OPENAQ_API_KEY = os.getenv("OPENAQ_API_KEY", "71442d2762c71b047a1bf19ec3b67e8285fd2c83e66b0888c2b3f2649831e48a")
# To use the OpenAQ API, get a free key at: https://openaq.org
# Then set it:  set OPENAQ_API_KEY=your_key_here  (Windows)
#           or: export OPENAQ_API_KEY=your_key_here (Linux/Mac)

# ──────────────────────────────────────────────
# Visualization Settings
# ──────────────────────────────────────────────
FIGURE_DPI = 150
FIGURE_SIZE_LARGE = (14, 10)
FIGURE_SIZE_MEDIUM = (12, 8)
FIGURE_SIZE_SMALL = (8, 6)
COLOR_INDUSTRIAL = "#E74C3C"
COLOR_RESIDENTIAL = "#2ECC71"
CMAP_SEQUENTIAL = "YlOrRd"
CMAP_DIVERGING = "RdYlGn_r"

# ──────────────────────────────────────────────
# City Zone Definitions (synthetic mapping)
# ──────────────────────────────────────────────
# Stations 0-49 → Industrial, 50-99 → Residential
INDUSTRIAL_STATIONS = list(range(0, 50))
RESIDENTIAL_STATIONS = list(range(50, 100))

# ──────────────────────────────────────────────
# Random Seed for Reproducibility
# ──────────────────────────────────────────────
RANDOM_SEED = 9432
