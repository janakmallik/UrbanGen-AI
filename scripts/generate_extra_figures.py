"""Generate extra paper figures from summary.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

s = json.load(open("outputs/week5_arms/summary.json"))
out = Path("figures")
out.mkdir(exist_ok=True)

arms = ["A", "C", "D", "D-138", "D-bal"]
arm_labels = ["A (real)", "C (photo)", "D (276)", "D-138 (138)", "D-bal (276 mix)"]
class_names = ["City", "Highway", "Residential"]

# ---- Figure A: confusion matrix heatmaps (night) ----
fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
for i, arm in enumerate(arms):
    cm = np.array(s[arm]["42"]["night"]["confusion_matrix"])
    cm_norm = cm / cm.sum(axis=1, keepdims=True)  # row-normalize
    ax = axes[i]
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(class_names, rotation=45, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_title(arm, fontsize=9)
    for r in range(3):
        for c in range(3):
            ax.text(
                c,
                r,
                f"{cm[r, c]}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if cm_norm[r, c] > 0.5 else "black",
            )
fig.colorbar(
    im, ax=axes, orientation="vertical", fraction=0.02, pad=0.02, label="Row-normalized rate"
)
fig.suptitle("Nighttime confusion matrices (row-normalized), seed 42", fontsize=10, y=1.02)
plt.savefig(out / "confusion_night_heatmap.png", dpi=200, bbox_inches="tight")
plt.close()

# ---- Figure B: stacked bar - where predictions go (night) ----
fig, axes = plt.subplots(1, 5, figsize=(15, 3.2), sharey=True)
for i, arm in enumerate(arms):
    cm = np.array(s[arm]["42"]["night"]["confusion_matrix"])
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    ax = axes[i]
    bottom = np.zeros(3)
    colors = ["#1f77b4", "#2ca02c", "#d62728"]
    for c in range(3):
        ax.bar(
            range(3),
            cm_norm[:, c],
            bottom=bottom,
            color=colors[c],
            label=class_names[c] if i == 0 else None,
        )
        bottom += cm_norm[:, c]
    ax.set_xticks(range(3))
    ax.set_xticklabels(class_names, rotation=45, fontsize=7)
    ax.set_title(arm, fontsize=9)
    if i == 0:
        ax.set_ylabel("Fraction of true class")
        ax.legend(fontsize=7, loc="lower right")
fig.suptitle("Where each true class is predicted, nighttime (row-normalized)", fontsize=10, y=1.02)
plt.savefig(out / "confusion_night_stacked.png", dpi=200, bbox_inches="tight")
plt.close()

# ---- Figure C: per-class F1 delta heatmap (D-A and D-138-A, night and day) ----
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for i, (arm, label) in enumerate([("D", "D (276)"), ("D-138", "D-138 (138)")]):
    ax = axes[i]
    deltas = np.zeros((3, 2))  # rows = class, cols = [night, day]
    for c, cls in enumerate(["city street", "highway", "residential"]):
        d_night = (
            s[arm]["42"]["night"]["per_class"][cls]["f1"]
            - s["A"]["42"]["night"]["per_class"][cls]["f1"]
        )
        d_day = (
            s[arm]["42"]["day"]["per_class"][cls]["f1"]
            - s["A"]["42"]["day"]["per_class"][cls]["f1"]
        )
        deltas[c, 0] = d_night
        deltas[c, 1] = d_day
    im = ax.imshow(deltas, cmap="RdBu", vmin=-0.1, vmax=0.1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Night", "Day"], fontsize=8)
    ax.set_yticks(range(3))
    ax.set_yticklabels(["City", "Highway", "Residential"], fontsize=8)
    ax.set_title(f"{label} $-$ A (F1 delta)", fontsize=9)
    for r in range(3):
        for c in range(2):
            ax.text(c, r, f"{deltas[r, c]:+.3f}", ha="center", va="center", fontsize=8)
fig.colorbar(
    im, ax=axes, orientation="vertical", fraction=0.02, pad=0.02, label="F1 delta vs. Arm A"
)
plt.savefig(out / "f1_delta_heatmap.png", dpi=200, bbox_inches="tight")
plt.close()

# ---- Figure D: precision-recall scatter for residential class ----
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, split, title in zip(axes, ["night", "day"], ["Nighttime", "Daytime"]):
    for arm in arms:
        p = s[arm]["42"][split]["per_class"]["residential"]["precision"]
        r = s[arm]["42"][split]["per_class"]["residential"]["recall"]
        ax.scatter(r, p, s=100, label=arm, zorder=3)
        ax.annotate(arm, (r, p), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Residential recall")
    ax.set_ylabel("Residential precision")
    ax.set_title(f"{title} residential class", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig(out / "residential_precision_recall.png", dpi=200, bbox_inches="tight")
plt.close()

print(f"Wrote 4 figures to {out}/")
