"""Additional analytical figures for UrbanGen-AI paper."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

with open("outputs/week5_arms/summary.json") as f:
    s = json.load(f)

out = Path("figures")
out.mkdir(exist_ok=True)

classes = ["city street", "highway", "residential"]
class_labels = ["City", "Highway", "Residential"]
arms = ["A", "C", "D", "D-138", "D-bal"]
arm_labels = ["A", "C", "D", "D-138", "D-bal"]

# ---------- Figure X6: error migration matrix (A vs D, nighttime) ----------
labels = np.array(s["A"]["42"]["night"]["labels"])
preds_a = np.array(s["A"]["42"]["night"]["predictions"])
preds_d = np.array(s["D"]["42"]["night"]["predictions"])
labels_d = np.array(s["D"]["42"]["night"]["labels"])

# Verify prediction alignment and label equality
assert len(labels) == len(preds_a) == len(preds_d), "prediction array length mismatch"
assert np.array_equal(labels, labels_d), "labels differ between A and D on the nighttime subset"
assert np.isin(labels, [0, 1, 2]).all(), "labels contain values outside {0,1,2}"
assert np.isin(preds_a, [0, 1, 2]).all(), "Arm A predictions contain values outside {0,1,2}"
assert np.isin(preds_d, [0, 1, 2]).all(), "Arm D predictions contain values outside {0,1,2}"
# NOTE: summary.json stores no image IDs. Label-sequence equality is the
# strongest available alignment guarantee. Figure X6 is valid ONLY if the
# evaluation pipeline fed the same nighttime image IDs, in the same order,
# to both arms. Confirm this in the prediction-generation code before
# citing X6 in the paper. Recommended caption footnote:
# "Labels and predictions are aligned by image index; the two arms evaluated
#  the same nighttime images in the same order."

# Per class, count the four outcomes
migration = np.zeros((3, 4), dtype=int)  # rows = class, cols = [both_ok, regress, gain, both_bad]
for c in range(3):
    mask = labels == c
    correct_a = preds_a[mask] == c
    correct_d = preds_d[mask] == c
    migration[c, 0] = np.sum(correct_a & correct_d)
    migration[c, 1] = np.sum(correct_a & ~correct_d)
    migration[c, 2] = np.sum(~correct_a & correct_d)
    migration[c, 3] = np.sum(~correct_a & ~correct_d)
    print(f"Class {class_labels[c]}:")
    print(f"  both correct: {migration[c, 0]}")
    print(f"  A correct, D wrong (regression): {migration[c, 1]}")
    print(f"  A wrong, D correct (gain): {migration[c, 2]}")
    print(f"  both wrong: {migration[c, 3]}")

# Net correction per class
print()
for c in range(3):
    net = migration[c, 2] - migration[c, 1]
    print(
        f"{class_labels[c]} net correction: {net:+d}  "
        f"(gain {migration[c, 2]}, regression {migration[c, 1]})"
    )

# Numerical safeguard
assert migration.sum(axis=1).min() > 0, "migration row is empty"

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(3)
width = 0.2
colors = ["#2ca02c", "#d62728", "#1f77b4", "#7f7f7f"]
outcome_labels = ["Both correct", "A correct → D wrong", "A wrong → D correct", "Both wrong"]
for i in range(4):
    ax.bar(x + (i - 1.5) * width, migration[:, i], width, label=outcome_labels[i], color=colors[i])
ax.set_xticks(x)
ax.set_xticklabels(class_labels)
ax.set_ylabel("Number of nighttime images")
ax.set_title("Error migration, Arm A → Arm D (nighttime)", fontsize=10)
ax.legend(fontsize=8, loc="upper right")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(out / "error_migration.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- Figure X7: domain generalization gap (day − night F1 per class per arm) ----------
gaps = np.zeros((3, 5))  # rows = class, cols = arm
for j, arm in enumerate(arms):
    for i, cls in enumerate(classes):
        day_f1 = s[arm]["42"]["day"]["per_class"][cls]["f1"]
        night_f1 = s[arm]["42"]["night"]["per_class"][cls]["f1"]
        gaps[i, j] = day_f1 - night_f1

# Domain-gap diagnostic output
print()
print("NOTE: a smaller gap can come from a LOWER day F1, not a higher night F1.")
print("Compare absolute day/night F1 values before interpreting gap size.")
for j, arm in enumerate(arms):
    for i, cls in enumerate(classes):
        day_f1 = s[arm]["42"]["day"]["per_class"][cls]["f1"]
        night_f1 = s[arm]["42"]["night"]["per_class"][cls]["f1"]
        print(
            f"{arm:6s} | {class_labels[i]:12s} | "
            f"day F1 {day_f1:.3f} | night F1 {night_f1:.3f} | gap {gaps[i, j]:+.3f}"
        )

# Numerical safeguards
assert gaps.shape == (3, 5), "gap matrix has wrong shape"
assert np.isfinite(gaps).all(), "gap matrix contains NaN or inf"

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(5)
width = 0.25
class_colors = ["#1f77b4", "#2ca02c", "#d62728"]
for i in range(3):
    ax.bar(x + (i - 1) * width, gaps[i, :], width, label=class_labels[i], color=class_colors[i])
ax.axhline(0, color="black", lw=0.5)
ax.set_xticks(x)
ax.set_xticklabels(arm_labels)
ax.set_ylabel("Day F1 − Night F1")
ax.set_title("Domain generalization gap (day − night F1), seed 42", fontsize=10)
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(out / "domain_gap.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"\nWrote {out}/error_migration.png and {out}/domain_gap.png")
