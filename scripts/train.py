"""Train all models.

    python scripts/train.py                                   # from RAW data (recommended)
    python scripts/train.py --sets hardware                   # one feature set only
    python scripts/train.py --label-mode whole_file           # reproduce Wali & Khan labelling
    python scripts/train.py --processed data/processed/full_windows.csv   # from processed table
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from solarpv.config import load_config  # noqa: E402
from solarpv.data import find_data_dir, is_synthetic, load_dataset  # noqa: E402
from solarpv.training import save_bundle, train_feature_set  # noqa: E402


def report(bundle, out):
    m = bundle["metrics"]
    print(f"\n=== {m['feature_set'].upper()} ({m['n_features']} features, data: {m['data_source']}, "
          f"per-unit: {m['per_unit']}) ===")
    for k in ("xgboost", "random_forest"):
        tag = "  <- main" if k == m["main_classifier"] else ""
        print(f"{k:14s} acc={m[k]['accuracy']:.4f}  macro-F1={m[k]['macro_f1']:.4f}{tag}")
    i, s = m["isolation_forest"], m["system"]
    print(f"isolation fst. fault recall={i['fault_recall']:.3f}  false alarm={i['false_alarm_rate']:.3f}")
    print(f"full system    exact={s['exact_match_accuracy']:.4f}  unknown={s['unknown_rate']:.3f}  "
          f"data-problem={s['data_problem_rate']:.3f}  missed faults={s['missed_fault_rate']:.3f}")
    print(f"saved -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--sets", nargs="+", default=None, help="full and/or hardware")
    ap.add_argument("--label-mode", default=None,
                    choices=["drop_pre_fault", "relabel_normal", "whole_file"])
    ap.add_argument("--processed", default=None,
                    help="processed CSV: feature columns + 'label' (+ optional 'split')")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.label_mode:
        cfg["data"]["label_mode"] = args.label_mode

    if args.processed:
        path = Path(args.processed)
        table = pd.read_csv(path)
        if "label" not in table:
            raise SystemExit("Processed file needs a 'label' column (class ids from config.yaml).")
        fs = args.sets[0] if args.sets else path.stem.split("_")[0]
        meta_path = path.parent / "processing.json"
        ref, source = None, f"processed ({path.name})"
        if meta_path.exists():
            meta = json.load(open(meta_path))
            ref = meta["sets"].get(fs, {}).get("per_unit_ref")
            cfg["features"].update(meta["features"])       # keep windowing consistent
            source = f"{meta['source']} via {path.name}"
        else:
            cfg["features"]["per_unit"] = False
            logging.warning("No processing.json found: treating file as external features. "
                            "Live replay / raw-window prediction will not match these features.")
        bundle = train_feature_set(None, cfg, fs, source, table=table, ref=ref)
        report(bundle, save_bundle(bundle, cfg))
        return

    data_dir = Path(args.data_dir) if args.data_dir else find_data_dir(cfg)
    source = "synthetic" if is_synthetic(data_dir) else f"GPVS ({data_dir.name})"
    dataset = load_dataset(cfg, data_dir)
    for fs in args.sets or cfg["features"]["sets"]:
        bundle = train_feature_set(dataset, cfg, fs, source)
        report(bundle, save_bundle(bundle, cfg))


if __name__ == "__main__":
    main()
