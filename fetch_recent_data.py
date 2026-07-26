"""
Optional: fetch a much more recent real dataset (Season 18, ~Dec 2024,
37.9M ladder matches, includes real card levels) from Kaggle.

The default pipeline in this project (src/data_pipeline.py) uses a Dec 2021
dataset that's freely downloadable with no login. This one is newer and
richer, but Kaggle requires a free account + API token to download
anything — there's no way around that without one.

Setup (one-time, ~2 minutes):
  1. Create a free Kaggle account: https://www.kaggle.com
  2. Go to https://www.kaggle.com/settings/account -> "Create New Token"
     This downloads a kaggle.json file.
  3. Move it to ~/.kaggle/kaggle.json (chmod 600 ~/.kaggle/kaggle.json)
  4. pip install kaggle
  5. python fetch_recent_data.py

This script only downloads the raw files — it does NOT try to guess the
column schema and wire it into the training pipeline. That dataset's exact
CSV structure hasn't been verified here (Kaggle requires auth to even see
it), so rather than ship parsing code for a schema that might be wrong,
run this, then check the first few rows:

    head -1 data/raw/kaggle_s18/*.csv

and share that back — the data_pipeline.py integration for it is a quick
follow-up once the real column names are confirmed.
"""

import subprocess
import sys
from pathlib import Path

DATASET = "bwandowando/clash-royale-season-18-dec-0320-dataset"
OUT_DIR = Path(__file__).parent / "data" / "raw" / "kaggle_s18"


def main():
    try:
        import kaggle  # noqa: F401
    except ImportError:
        print("[ERROR] The `kaggle` package isn't installed.")
        print("        Run: pip install kaggle")
        sys.exit(1)

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print(f"[ERROR] No Kaggle API token found at {kaggle_json}")
        print("        Get one free at https://www.kaggle.com/settings/account")
        print("        -> 'Create New Token', then move the downloaded file there.")
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Downloading {DATASET} to {OUT_DIR} ...")
    print("[INFO] This is a large dataset (multi-GB) — may take a while.")

    subprocess.run(
        ["kaggle", "datasets", "download", "-d", DATASET, "-p", str(OUT_DIR), "--unzip"],
        check=True,
    )

    print(f"\n[DONE] Files downloaded to {OUT_DIR}")
    print("[NEXT] Check the real column names with:")
    print(f"       head -1 {OUT_DIR}/*.csv")
    print("       Share that output and the data_pipeline.py integration can be finished correctly.")


if __name__ == "__main__":
    main()
