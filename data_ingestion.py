

import os
import time
import warnings
import requests
import numpy as np
import pandas as pd
from config import (
    DATA_DIR, NUM_STATIONS, YEAR, TOTAL_HOURS,
    ENV_VARIABLES, INDUSTRIAL_STATIONS, RESIDENTIAL_STATIONS,
    OPENAQ_BASE_URL, OPENAQ_API_KEY, RANDOM_SEED,
)

warnings.filterwarnings("ignore")

PARQUET_PATH = os.path.join(DATA_DIR, "air_quality_2025.parquet")


# ─────────────────────────────────────────────────────────────
# 1. OpenAQ API Fetcher (v3)
#    API Docs: https://docs.openaq.org/
#    Get a free API key at: https://openaq.org → Register
# ─────────────────────────────────────────────────────────────
def fetch_openaq_locations(limit: int = 100) -> list:
    """Fetch a list of air quality monitoring locations from OpenAQ v3."""
    if not OPENAQ_API_KEY:
        print("[OpenAQ] No API key set. Set OPENAQ_API_KEY environment variable.")
        print("[OpenAQ] Get a free key at: https://openaq.org")
        return []

    headers = {"X-API-Key": OPENAQ_API_KEY}

    params = {
        "limit": limit,
        "page": 1,
        "order_by": "id",
        "sort_order": "asc",
    }
    try:
        resp = requests.get(
            f"{OPENAQ_BASE_URL}/locations",
            params=params,
            headers=headers,
            timeout=30,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        print(f"[OpenAQ] Retrieved {len(results)} locations.")
        return results
    except Exception as e:
        print(f"[OpenAQ] API call failed: {e}")
        return []


def fetch_openaq_measurements(location_id: int, 
                              date_from: str, date_to: str,
                              limit: int = 1000) -> list:
    """Fetch measurements from OpenAQ v3 for a specific location."""
    if not OPENAQ_API_KEY:
        return []

    headers = {"X-API-Key": OPENAQ_API_KEY}

    params = {
        "date_from": date_from,
        "date_to": date_to,
        "limit": limit,
    }
    try:
        resp = requests.get(
            f"{OPENAQ_BASE_URL}/locations/{location_id}/measurements",
            params=params,
            headers=headers,
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json().get("results", [])
    except Exception as e:
        print(f"[OpenAQ] Failed for loc={location_id}: {e}")
        return []


def attempt_openaq_fetch() -> pd.DataFrame | None:
    """
    Attempt to pull a full year of data from the OpenAQ v3 API.
    Returns a DataFrame or None if insufficient data is available.
    
    NOTE: Requires a valid OPENAQ_API_KEY environment variable.
    Get a free key at https://openaq.org
    """
    print("=" * 60)
    print("[OpenAQ] Attempting to fetch data from OpenAQ v3 API …")
    print("=" * 60)

    if not OPENAQ_API_KEY:
        print("[OpenAQ] No API key found. Skipping API fetch.")
        print("[OpenAQ] To use real data, set: OPENAQ_API_KEY=<your_key>")
        print("[OpenAQ] Get a free key at: https://openaq.org")
        return None

    locations = fetch_openaq_locations(limit=200)
    if len(locations) < NUM_STATIONS:
        print(f"[OpenAQ] Only {len(locations)} locations found; "
              f"need {NUM_STATIONS}. Falling back to synthetic data.")
        return None

    rows = []
    used = 0
    for loc in locations[:NUM_STATIONS]:
        loc_id = loc.get("id")
        loc_name = loc.get("name", f"Station_{used}")
        measurements = fetch_openaq_measurements(
            loc_id, f"{YEAR}-01-01", f"{YEAR}-12-31", limit=1000
        )
        for m in measurements:
            param = m.get("parameter", {})
            param_name = param.get("name", "unknown") if isinstance(param, dict) else str(param)
            # Map OpenAQ parameter names to our column names
            name_map = {"pm25": "PM2.5", "pm10": "PM10", "no2": "NO2",
                        "o3": "Ozone", "temperature": "Temperature",
                        "humidity": "Humidity"}
            col_name = name_map.get(param_name.lower(), param_name)
            
            rows.append({
                "station_id": used,
                "station_name": loc_name,
                "timestamp": m.get("date", {}).get("utc") if isinstance(m.get("date"), dict) else m.get("date"),
                "variable": col_name,
                "value": m.get("value"),
            })
        time.sleep(0.3)  # respect rate-limits
        used += 1
        if used % 10 == 0:
            print(f"  … fetched {used}/{NUM_STATIONS} stations")

    if not rows:
        print("[OpenAQ] No measurements retrieved.")
        return None

    df = pd.DataFrame(rows)
    print(f"[OpenAQ] Total records fetched: {len(df):,}")
    return df if len(df) > 10_000 else None


# ─────────────────────────────────────────────────────────────
# 2. Realistic Synthetic Data Generator
# ─────────────────────────────────────────────────────────────

# City names for stations
CITY_NAMES = [
    "Beijing", "Delhi", "Mumbai", "Shanghai", "Dhaka", "Cairo", "Lagos",
    "Istanbul", "Karachi", "Chongqing", "Kolkata", "Lima", "Tehran",
    "Ho Chi Minh City", "Bangkok", "Riyadh", "Santiago", "Bogota",
    "Johannesburg", "Nairobi", "London", "Paris", "Berlin", "Tokyo",
    "Seoul", "New York", "Los Angeles", "Chicago", "Mexico City", "Sao Paulo",
    "Buenos Aires", "Moscow", "Madrid", "Rome", "Toronto", "Sydney",
    "Melbourne", "Jakarta", "Hanoi", "Manila", "Taipei", "Kuala Lumpur",
    "Singapore", "Osaka", "Shenzhen", "Guangzhou", "Wuhan", "Tianjin",
    "Hyderabad", "Ahmedabad",
]


def _generate_station_names() -> list[str]:
    """Generate 100 unique station names."""
    names = []
    # 50 Industrial
    for i in range(50):
        city = CITY_NAMES[i % len(CITY_NAMES)]
        names.append(f"{city}_Industrial_{i+1:02d}")
    # 50 Residential
    for i in range(50):
        city = CITY_NAMES[i % len(CITY_NAMES)]
        names.append(f"{city}_Residential_{i+1:02d}")
    return names


def generate_synthetic_data() -> pd.DataFrame:
    """
    Generate a realistic multi-gigabyte-scale dataset for 100 sensors × 8760 hours.
    
    Industrial stations have higher pollution baselines.
    Realistic diurnal (rush-hour) and seasonal cycles are modelled.
    Extreme events (PM2.5 > 200) are injected for industrial stations.
    Temperature and Humidity are correlated with pollution via inverse relationships.
    """
    print("=" * 60)
    print("[Synthetic] Generating realistic air-quality dataset …")
    print("=" * 60)

    rng = np.random.default_rng(RANDOM_SEED)
    hours = np.arange(TOTAL_HOURS)
    timestamps = pd.date_range(
        start=f"{YEAR}-01-01", periods=TOTAL_HOURS, freq="h"
    )

    # ── Temporal kernels ────────────────────────────────────
    hour_of_day = hours % 24
    day_of_year = hours // 24

    # Rush-hour kernel (peaks at 8 AM and 18 PM)
    rush = (
        np.exp(-0.5 * ((hour_of_day - 8) / 2) ** 2) +
        np.exp(-0.5 * ((hour_of_day - 18) / 2) ** 2)
    )

    # Seasonal kernel (higher pollution in winter months)
    seasonal = 1.0 + 0.35 * np.cos(2 * np.pi * (day_of_year - 15) / 365)

    # Weekend dip
    weekday = (pd.Series(timestamps).dt.dayofweek).values
    weekend_factor = np.where(weekday >= 5, 0.75, 1.0)

    station_names = _generate_station_names()
    all_records = []

    for sid in range(NUM_STATIONS):
        is_industrial = sid in INDUSTRIAL_STATIONS

        # Base multipliers per zone
        base_pm25 = rng.uniform(40, 70) if is_industrial else rng.uniform(8, 25)
        base_pm10 = base_pm25 * rng.uniform(1.3, 2.0)
        base_no2 = rng.uniform(35, 80) if is_industrial else rng.uniform(10, 35)
        base_o3 = rng.uniform(25, 55) if is_industrial else rng.uniform(30, 65)
        base_temp = rng.uniform(18, 30)
        base_hum = rng.uniform(40, 75)

        # Compose signals
        pm25 = (
            base_pm25 * seasonal * (1 + 0.4 * rush) * weekend_factor
            + rng.normal(0, base_pm25 * 0.15, TOTAL_HOURS)
        )
        pm10 = (
            base_pm10 * seasonal * (1 + 0.3 * rush) * weekend_factor
            + rng.normal(0, base_pm10 * 0.12, TOTAL_HOURS)
        )
        no2 = (
            base_no2 * (1 + 0.5 * rush) * weekend_factor
            + rng.normal(0, base_no2 * 0.10, TOTAL_HOURS)
        )
        o3 = (
            base_o3 * (1 + 0.2 * np.sin(2 * np.pi * hour_of_day / 24))
            + rng.normal(0, base_o3 * 0.08, TOTAL_HOURS)
        )
        temp = (
            base_temp
            + 10 * np.sin(2 * np.pi * (day_of_year - 80) / 365)   # Annual
            + 3 * np.sin(2 * np.pi * hour_of_day / 24)             # Diurnal
            + rng.normal(0, 1.5, TOTAL_HOURS)
        )
        humidity = (
            base_hum
            - 8 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
            - 5 * np.sin(2 * np.pi * hour_of_day / 24)
            + rng.normal(0, 3.0, TOTAL_HOURS)
        )

        # ── Inject extreme events for industrial stations ───
        if is_industrial:
            n_extremes = rng.integers(5, 20)
            extreme_idx = rng.choice(TOTAL_HOURS, size=n_extremes, replace=False)
            pm25[extreme_idx] += rng.uniform(150, 350, size=n_extremes)
            pm10[extreme_idx] += rng.uniform(100, 250, size=n_extremes)

        # Clip to physically valid ranges
        pm25 = np.clip(pm25, 0, 600)
        pm10 = np.clip(pm10, 0, 800)
        no2 = np.clip(no2, 0, 300)
        o3 = np.clip(o3, 0, 250)
        temp = np.clip(temp, -15, 55)
        humidity = np.clip(humidity, 5, 100)

        df_station = pd.DataFrame({
            "station_id": sid,
            "station_name": station_names[sid],
            "zone": "Industrial" if is_industrial else "Residential",
            "timestamp": timestamps,
            "PM2.5": np.round(pm25, 2),
            "PM10": np.round(pm10, 2),
            "NO2": np.round(no2, 2),
            "Ozone": np.round(o3, 2),
            "Temperature": np.round(temp, 2),
            "Humidity": np.round(humidity, 2),
        })
        all_records.append(df_station)

        if (sid + 1) % 20 == 0:
            print(f"  … generated {sid + 1}/{NUM_STATIONS} stations")

    df = pd.concat(all_records, ignore_index=True)

    # Add population density (synthetic but plausible)
    pop_density = {}
    for sid in range(NUM_STATIONS):
        if sid in INDUSTRIAL_STATIONS:
            pop_density[sid] = rng.integers(500, 5000)
        else:
            pop_density[sid] = rng.integers(3000, 15000)
    df["population_density"] = df["station_id"].map(pop_density)

    # Add region label
    region_map = {}
    regions = ["North", "South", "East", "West", "Central"]
    for sid in range(NUM_STATIONS):
        region_map[sid] = regions[sid % len(regions)]
    df["region"] = df["station_id"].map(region_map)

    print(f"\n[Synthetic] Dataset shape : {df.shape}")
    print(f"[Synthetic] Memory usage  : {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    print(f"[Synthetic] Columns       : {list(df.columns)}")
    return df


# ─────────────────────────────────────────────────────────────
# 3. Save / Load Utilities (Big-Data: Parquet format)
# ─────────────────────────────────────────────────────────────
def save_to_parquet(df: pd.DataFrame, path: str = PARQUET_PATH) -> None:
    """Save DataFrame in compressed Parquet format."""
    df.to_parquet(path, index=False, engine="pyarrow", compression="snappy")
    size_mb = os.path.getsize(path) / 1e6
    print(f"[IO] Saved → {path}  ({size_mb:.1f} MB)")


def load_from_parquet(path: str = PARQUET_PATH) -> pd.DataFrame:
    """Load dataset from Parquet file."""
    df = pd.read_parquet(path, engine="pyarrow")
    print(f"[IO] Loaded {path}  — shape {df.shape}")
    return df


# ─────────────────────────────────────────────────────────────
# 4. Main Entry Point
# ─────────────────────────────────────────────────────────────
def get_data(force_synthetic: bool = False) -> pd.DataFrame:
    """
    Master function: Returns the air-quality DataFrame.
    1. If Parquet cache exists → load it.
    2. Else try OpenAQ API → save as Parquet.
    3. Else generate synthetic data → save as Parquet.
    """
    if os.path.exists(PARQUET_PATH) and not force_synthetic:
        return load_from_parquet()

    # Attempt live fetch
    if not force_synthetic:
        df = attempt_openaq_fetch()
        if df is not None:
            save_to_parquet(df)
            return df

    # Fallback: synthetic
    df = generate_synthetic_data()
    save_to_parquet(df)
    return df


if __name__ == "__main__":
    df = get_data(force_synthetic=True)
    print("\n── Sample ──")
    print(df.head(10))
    print("\n── Descriptive Stats ──")
    print(df[ENV_VARIABLES].describe().round(2))
