import json

import matplotlib.pyplot as plt

with open("results/results.json") as f:
    r = json.load(f)

temps = [s["temperature"] for s in r["students"]]
accs = [s["accuracy"] for s in r["students"]]

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.axhline(r["teacher"]["accuracy"], color="#52514e", linewidth=1.5, linestyle="--")
ax.axhline(r["baseline"]["accuracy"], color="#eb6834", linewidth=1.5, linestyle=":")
ax.plot(temps, accs, color="#2a78d6", linewidth=2, marker="o", markersize=7)

# Label the two reference lines on the left.
ax.text(temps[0], r["teacher"]["accuracy"] + 0.05, f"BERT teacher {r['teacher']['accuracy']}",
        ha="left", va="bottom", color="#52514e", fontsize=9)
ax.text(temps[0], r["baseline"]["accuracy"] + 0.05, f"student with no teacher {r['baseline']['accuracy']}",
        ha="left", va="bottom", color="#52514e", fontsize=9)
for t, a in zip(temps, accs):
    ax.annotate(f"{a}", (t, a), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)

low = min(accs + [r["baseline"]["accuracy"]])
high = max(accs + [r["teacher"]["accuracy"]])
ax.set_ylim(low - 0.5, high + 0.5)
ax.set_xticks(temps)
ax.set_xlabel("temperature")
ax.set_ylabel(f"test accuracy, percent ({r['settings']['test_size']} reviews)")
ax.set_title("DistilBERT students trained with a fine tuned BERT teacher", fontsize=11)
ax.grid(axis="y", color="#e5e4df", linewidth=0.8)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)

fig.tight_layout()
fig.savefig("results/test_accuracy.png", dpi=150)
print("saved results/test_accuracy.png")
