"""Export EDA figures (PNG) and tables (CSV) for the project report.

    python scripts/eda_report.py                 # full feature set
    python scripts/eda_report.py --set hardware

Output: reports/eda/<set>/  (fig01_... .png, tables .csv)
The same analyses are interactive on the app's EDA page.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from solarpv import eda  # noqa: E402
from solarpv.config import load_config, resolve  # noqa: E402
from solarpv.data import find_data_dir, is_synthetic, label_file  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="full", choices=["full", "hardware"])
args = ap.parse_args()
cfg = load_config()
data_dir = find_data_dir(cfg)
out = resolve(cfg["paths"]["reports_dir"]) / "eda" / args.set
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 140, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
tag = " (SYNTHETIC data)" if is_synthetic(data_dir) else ""

raw = eda.load_unlabelled(cfg, data_dir)
labelled = {k: label_file(v, k, cfg) for k, v in raw.items()}
T = eda.window_table_physical(labelled, cfg, args.set)
feat_cols = [c for c in T.columns if c not in ("label", "split", "source_file", "window_idx", "class")]
sigs = [s for s in eda.KEY_SIGNALS if f"{s}_mean" in T]
classes = sorted(T["class"].unique())
colors = plt.cm.tab10(np.arange(len(classes)))


def unit(s):
    return eda.UNITS.get(s, "")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(out / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", out / name)


# 1. dataset summary + class balance
summary = eda.dataset_summary(raw, cfg)
summary.to_csv(out / "table01_dataset_summary.csv", index=False)
raw[0].describe().T.to_csv(out / "table02_normal_descriptive_stats.csv")
cnt = T["class"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.barh(cnt.index[::-1], cnt.values[::-1], color=colors[::-1])
for i, v in enumerate(cnt.values[::-1]):
    ax.text(v, i, f" {v}", va="center")
ax.set_xlabel("windows")
ax.set_title("Windows per class" + tag)
save(fig, "fig01_class_balance.png")

# 2. fault onset (one figure per fault file, key signals)
for k in [k for k in raw if k != 0]:
    seg, onset = eda.onset_segment(raw[k], cfg)
    step = max(len(seg) // 3000, 1)
    show = ["Ipv", "Vpv", "Vdc", "Iabc"]
    fig, axs = plt.subplots(len(show), 1, figsize=(8, 6), sharex=True)
    for ax, s in zip(axs, show):
        ax.plot(seg.index[::step], seg[s].iloc[::step], lw=0.7)
        ax.axvline(onset, color="red", ls="--", lw=1)
        ax.set_ylabel(f"{s} ({unit(s)})")
    axs[0].set_title(f"F{k} – {cfg['classes'][k]['name']}: signals around fault onset{tag}")
    axs[-1].set_xlabel("sample")
    save(fig, f"fig02_onset_F{k}.png")

# 3. distributions (box plots of window means and stds)
for stat in ("mean", "std"):
    n = len(sigs)
    fig, axs = plt.subplots((n + 1) // 2, 2, figsize=(10, 2.6 * ((n + 1) // 2)))
    for ax, s in zip(axs.flat, sigs):
        data = [T.loc[T["class"] == c, f"{s}_{stat}"] for c in classes]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False)
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.6)
        ax.set_xticks(range(1, len(classes) + 1), [c.split()[0] for c in classes])
        ax.set_title(f"{s} window {stat} ({unit(s)})")
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    fig.suptitle(f"Distribution of window {stat} per class{tag}", y=1.0)
    save(fig, f"fig03_boxplots_{stat}.png")

# 4. fault-signature heatmap
prof = eda.class_profile(T, sigs)
prof.to_csv(out / "table03_fault_signatures.csv")
delta = prof[[c for c in prof.columns if c.endswith("Δ%")]]
lim = np.nanpercentile(np.abs(delta.values), 95) or 1
fig, ax = plt.subplots(figsize=(9, 4.2))
im = ax.imshow(delta.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
ax.set_xticks(range(delta.shape[1]), [c.replace(" Δ%", "") for c in delta.columns])
ax.set_yticks(range(delta.shape[0]), delta.index)
for i in range(delta.shape[0]):
    for j in range(delta.shape[1]):
        v = delta.values[i, j]
        if np.isfinite(v):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, label="% change vs Normal (mean)")
ax.set_title("Fault signatures" + tag)
ax.grid(False)
save(fig, "fig04_fault_signatures.png")

# 5. correlation (all + normal only)
for only_n, name in ((False, "all"), (True, "normal")):
    corr = eda.correlation(T, sigs, "mean", only_n)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    lbl = [c.replace("_mean", "") for c in corr.columns]
    ax.set_xticks(range(len(lbl)), lbl, rotation=45, ha="right")
    ax.set_yticks(range(len(lbl)), lbl)
    for i in range(len(lbl)):
        for j in range(len(lbl)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax)
    ax.set_title(f"Correlation of window means ({name} windows){tag}")
    ax.grid(False)
    save(fig, f"fig05_correlation_{name}.png")

# 6. operating point Vpv vs Ipv
S = T.sample(min(len(T), 5000), random_state=0)
fig, ax = plt.subplots(figsize=(7, 5))
for c, col in zip(classes, colors):
    d = S[S["class"] == c]
    ax.scatter(d["Ipv_mean"], d["Vpv_mean"], s=6, alpha=0.5, color=col, label=c)
ax.set_xlabel("Ipv mean (A)")
ax.set_ylabel("Vpv mean (V)")
ax.set_title("PV operating point per window" + tag)
ax.legend(fontsize=7, markerscale=2)
save(fig, "fig06_operating_point.png")

# 7. PCA
pc, var = eda.pca_2d(T, feat_cols)
fig, ax = plt.subplots(figsize=(7, 5))
for c, col in zip(classes, colors):
    d = pc[pc["class"] == c]
    ax.scatter(d.PC1, d.PC2, s=6, alpha=0.5, color=col, label=c)
ax.set_xlabel(f"PC1 ({var[0]:.0%} variance)")
ax.set_ylabel(f"PC2 ({var[1]:.0%} variance)")
ax.set_title(f"PCA of all {len(feat_cols)} features{tag}")
ax.legend(fontsize=7, markerscale=2)
save(fig, "fig07_pca.png")

# 8. separability
sep = eda.separability(T, feat_cols)
sep.to_csv(out / "table04_feature_separability.csv", header=["fisher_score"])
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(sep.index[::-1], sep.values[::-1])
ax.set_xlabel("between-class / within-class variance")
ax.set_title("Most separating single features" + tag)
save(fig, "fig08_separability.png")

print(f"\nDone -> {out}")
