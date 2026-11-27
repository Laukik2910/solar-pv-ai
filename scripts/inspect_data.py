"""Run this first after downloading GPVS: checks columns, sizes and the sampling rate.

    python scripts/inspect_data.py              # inspects data/raw (or the sample)
    python scripts/inspect_data.py --data-dir D

It prints the window_size that equals one 50 Hz cycle, so you can set
features.window_size correctly in config/config.yaml.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from solarpv.config import load_config  # noqa: E402
from solarpv.data import find_data_dir, normalise_columns  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=None)
ap.add_argument("--grid-hz", type=float, default=50.0)
args = ap.parse_args()
cfg = load_config()
d = Path(args.data_dir) if args.data_dir else find_data_dir(cfg)
print(f"Data folder: {d}\n")
for idx in cfg["classes"]:
    p = d / cfg["data"]["file_pattern"].format(idx=idx)
    if not p.exists():
        print(f"F{idx}: MISSING ({p.name})")
        continue
    df = normalise_columns(pd.read_csv(p))
    missing = [s for s in cfg["signals"] if s not in df.columns]
    line = f"F{idx}: {len(df):>8} rows  cols={list(df.columns)}"
    if "Time" in df:
        dt = float(np.median(np.diff(df["Time"].to_numpy()[:5000])))
        line += f"\n     sampling interval ~ {dt*1e6:.2f} us -> one {args.grid_hz:.0f} Hz cycle = " \
                f"{round(1 / (args.grid_hz * dt))} samples"
    if missing:
        line += f"\n     !! missing expected signals: {missing} (add aliases in src/solarpv/data.py)"
    print(line)
print(f"\nCurrent config window_size = {cfg['features']['window_size']}")
