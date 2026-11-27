"""Re-calibrate a trained model's per-unit reference to YOUR system (e.g. the ESP32 prototype).

Record a few minutes of NORMAL operation as a CSV (same signal names as config.yaml), then:

    python scripts/calibrate_reference.py my_normal_log.csv --model hardware

The model then sees your readings "relative to your normal", the same way it saw GPVS
relative to GPVS normal. This narrows the domain gap; it does NOT replace validating
(and ideally retraining) on labelled prototype data.
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from solarpv.config import resolve  # noqa: E402
from solarpv.data import normalise_columns  # noqa: E402
from solarpv.features import per_unit_reference  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--model", default="hardware", choices=["full", "hardware"])
ap.add_argument("--out-name", default=None, help="save as models/<out-name>/ instead of overwriting")
args = ap.parse_args()

src = resolve("models") / args.model / "bundle.joblib"
bundle = joblib.load(src)
if not bundle.get("per_unit_ref"):
    raise SystemExit("This model was trained without per_unit scaling - retrain with per_unit: true.")
df = normalise_columns(pd.read_csv(args.csv))
new_ref = per_unit_reference(df, bundle["config"])
old = bundle["per_unit_ref"]
for k in old:
    if k in new_ref:
        print(f"{k:10s} GPVS normal = {old[k]:10.4g}   your normal = {new_ref[k]:10.4g}")
        old[k] = new_ref[k]
bundle["data_source"] += f" | reference calibrated on {Path(args.csv).name}"
out = resolve("models") / (args.out_name or args.model)
out.mkdir(parents=True, exist_ok=True)
joblib.dump(bundle, out / "bundle.joblib", compress=3)
print(f"Saved -> {out / 'bundle.joblib'}")
