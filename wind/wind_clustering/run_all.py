"""
run_all.py — Execute the full ERA5 Wind-Solar clustering & plotting pipeline.

Usage:
    python run_all.py
    python run_all.py --skip-hourly   # skip download_medoids.py even if present
"""

import argparse
import os
import subprocess
import sys
import time

# Ordered pipeline steps: (script_filename, description, required)
PIPELINE_STEPS = [
    ("cluster_global_sites.py", "Download ERA5 monthly data, cluster 30,773 cells, extract medoids", True),
    ("download_medoids.py", "Download 8,784-hour ERA5 solar series for the 6 medoids", False),
    ("plot_clusters.py", "Generate global cluster map (global_clusters_map_2024.png)", False),
    ("plot_cluster_space.py", "Generate 4-panel feature-space plot (cluster_feature_space_2024.png)", False),
]


def run_step(script: str, description: str, step_idx: int, total: int) -> None:
    print(f"\n[{step_idx}/{total}] {script} — {description}")
    print("-" * 72)
    start = time.perf_counter()
    result = subprocess.run([sys.executable, script], check=False)
    elapsed = time.perf_counter() - start
    if result.returncode != 0:
        print(f"\nERROR: {script} failed with exit code {result.returncode} after {elapsed:.1f}s.")
        sys.exit(result.returncode)
    print(f"-> Completed {script} in {elapsed:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full ERA5 clustering pipeline.")
    parser.add_argument(
        "--skip-hourly",
        action="store_true",
        help="Skip download_medoids.py (hourly ERA5 download).",
    )
    args = parser.parse_args()

    # Ensure we execute from the directory containing this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    steps = []
    for script, desc, required in PIPELINE_STEPS:
        if args.skip_hourly and script == "download_medoids.py":
            print(f"[SKIP] {script} (--skip-hourly flag set)")
            continue
        if not os.path.exists(script):
            if required:
                print(f"ERROR: Required script '{script}' not found in {script_dir}")
                sys.exit(1)
            print(f"[SKIP] {script} (file not found)")
            continue
        steps.append((script, desc))

    total_start = time.perf_counter()
    for idx, (script, desc) in enumerate(steps, start=1):
        run_step(script, desc, idx, len(steps))

    total_elapsed = time.perf_counter() - total_start
    print("\n" + "=" * 72)
    print(f"All {len(steps)} step(s) completed successfully in {total_elapsed:.1f}s.")
    print("=" * 72)


if __name__ == "__main__":
    main()