"""Raw GPVS CSVs -> processed window-feature tables (optional speed-up).

    python scripts/build_processed.py
    python scripts/train.py --processed data/processed/full_windows.csv

Writes <set>_windows.csv plus processing.json (settings + per-unit reference, which
live inference needs). Re-run this whenever you change the data or windowing settings.
"""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from solarpv.config import load_config, resolve  # noqa: E402
from solarpv.data import find_data_dir, is_synthetic, load_dataset  # noqa: E402
from solarpv.training import make_table  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
cfg = load_config()
data_dir = find_data_dir(cfg)
out = resolve(cfg["data"]["processed_dir"])
out.mkdir(parents=True, exist_ok=True)
dataset = load_dataset(cfg, data_dir)
meta = {"source": "synthetic" if is_synthetic(data_dir) else f"GPVS ({data_dir.name})",
        "label_mode": cfg["data"]["label_mode"], "features": cfg["features"], "sets": {}}
for fs in cfg["features"]["sets"]:
    table, ref = make_table(dataset, cfg, fs)
    path = out / f"{fs}_windows.csv"
    table.to_csv(path, index=False)
    meta["sets"][fs] = {"file": path.name, "per_unit_ref": ref, "windows": len(table)}
    print(f"{fs}: {len(table)} windows, {table.shape[1]} columns -> {path}")
with open(out / "processing.json", "w") as f:
    json.dump(meta, f, indent=2)
print(f"Settings saved -> {out / 'processing.json'}")
