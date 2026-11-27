"""Generate SYNTHETIC GPVS-shaped CSVs in data/sample/ (for testing without the real data)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from solarpv.config import load_config, resolve  # noqa: E402
from solarpv.data import make_synthetic_gpvs  # noqa: E402

if __name__ == "__main__":
    cfg = load_config()
    out = resolve(cfg["data"]["sample_dir"])
    make_synthetic_gpvs(out)
    print(f"Synthetic data written to {out}")
