import json

import matplotlib.pyplot as plt

with open("results/results.json") as f:
    r = json.load(f)

temps = [s["temperature"] for s in r["students"]]
panels = [("accuracy", "test accuracy, percent"),
          ("dpd", "demographic parity difference, points"),
          ("eod", "equalized odds difference, points")]

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (key, label) in zip(axes, panels):
    ax.axhline(r["teacher"][key], color="#52514e", linestyle="--", label=f"BERT teacher {r['teacher'][key]}")
    ax.axhline(r["baseline"][key], color="#eb6834", linestyle=":", label=f"no teacher {r['baseline'][key]}")
    values = [s[key] for s in r["students"]]
    ax.plot(temps, values, color="#2a78d6", marker="o", label="distilled students")
    for t, v in zip(temps, values):
        ax.annotate(f"{v}", (t, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.margins(y=0.3)
    ax.set_xticks(temps)
    ax.set_xlabel("temperature")
    ax.set_ylabel(label)
    ax.legend(fontsize=8, frameon=False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)

fig.suptitle("DistilBERT students of a fine tuned BERT teacher, female vs male reviewers, "
             f"{r['settings']['test_size']} test reviews, one seed", fontsize=10)
fig.tight_layout()
fig.savefig("results/test_metrics.png", dpi=150)
print("saved results/test_metrics.png")
