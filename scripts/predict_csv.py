"""Score every window of any CSV (GPVS-format or your own ESP32 log) and save the results.

    python scripts/predict_csv.py path/to/file.csv --model hardware --out results.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from solarpv.data import normalise_columns  # noqa: E402
from solarpv.inference import Predictor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--model", default="full", choices=["full", "hardware"])
ap.add_argument("--out", default=None)
args = ap.parse_args()

pred = Predictor.load(args.model)
W = pred.cfg["features"]["window_size"]
df = normalise_columns(pd.read_csv(args.csv))
rows = []
for k in range(len(df) // W):
    p = pred.predict_window(df.iloc[k * W:(k + 1) * W])
    rows.append({"window": k, "status": p.status, "label": p.label, "confidence": p.confidence,
                 "anomaly_score": p.anomaly_score, "health": p.health["score"],
                 "band": p.health["band"], "issues": "; ".join(p.issues)})
res = pd.DataFrame(rows)
print(res["label"].value_counts().to_string())
if args.out:
    res.to_csv(args.out, index=False)
    print(f"Saved {len(res)} windows -> {args.out}")
