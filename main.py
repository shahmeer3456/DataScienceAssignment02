"""
Main Pipeline — Urban Environmental Intelligence Challenge
Student ID: 21F-9432

This is the master entry point that runs all four tasks sequentially.
Usage:
    python main.py
"""

import sys
import warnings
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for pipeline mode
warnings.filterwarnings("ignore")

from data_ingestion import get_data
from task1_dimensionality import run_task1
from task2_temporal import run_task2
from task3_distribution import run_task3
from task4_visual_audit import run_task4


def main():
    """Run the complete diagnostic engine pipeline."""
    print("╔══════════════════════════════════════════════════════╗")
    print("║  Urban Environmental Intelligence Challenge         ║")
    print("║  Student: 21F-9432                                  ║")
    print("║  Data: 100 Global Sensor Nodes × 8760 Hours (2025)  ║")
    print("╚══════════════════════════════════════════════════════╝\n")

    # ── Step 1: Load / Generate Data ──────────────────────────
    print("[Pipeline] Loading data …")
    df = get_data(force_synthetic=False)
    print(f"[Pipeline] Dataset ready → {df.shape[0]:,} rows × {df.shape[1]} cols")
    print(f"[Pipeline] Memory → {df.memory_usage(deep=True).sum() / 1e6:.1f} MB\n")

    # ── Step 2: Run all tasks ─────────────────────────────────
    results = {}

    results["task1"] = run_task1(df)
    results["task2"] = run_task2(df)
    results["task3"] = run_task3(df)
    results["task4"] = run_task4(df)

    # ── Summary ───────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  PIPELINE COMPLETE")
    print("═" * 60)
    print("All figures saved to outputs/figures/")
    print("Run the Streamlit dashboard with:")
    print("  streamlit run dashboard.py")

    return results


if __name__ == "__main__":
    main()
