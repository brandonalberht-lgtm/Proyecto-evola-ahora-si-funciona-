from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
m = pd.read_csv(ROOT / "results" / "mlp_fit_metrics.csv")
labels = ["Without density", "With density"]
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, metric in zip(axes.flat, ["MAE", "MSE", "RMSE", "R2"]):
    bars = ax.bar(labels, m[metric], color=["#64748b", "#16877d"])
    ax.set_title(metric)
    ax.bar_label(bars, fmt="%.6f" if metric == "R2" else "%.2f", padding=4)
    ax.set_ylim(0, max(m[metric])*1.18)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Historical in-sample fit: model comparison")
fig.tight_layout()
fig.savefig(OUT / "09_mlp_metrics.png", dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 6))
sizes = [5, 32, 16, 1]
shown = [5, 8, 6, 1]
positions = [np.linspace(-1, 1, n) if n > 1 else np.array([0.]) for n in shown]
for i in range(3):
    for y in positions[i]:
        for z in positions[i+1]:
            ax.plot([i, i+1], [y, z], color="#94a3b8", alpha=.23, lw=.6)
for i, ys in enumerate(positions):
    ax.scatter(np.full(len(ys), i), ys, s=220, zorder=3, color=["#2563eb", "#16877d", "#16877d", "#d97706"][i])
for y, label in zip(positions[0], ["Day", "Density", "Guinea", "Liberia", "Sierra Leone"]):
    ax.text(-.16, y, label, ha="right", va="center", fontsize=10)
for i, label in enumerate(["5 inputs", "32 neurons (ReLU)", "16 neurons (ReLU)", "1 output"]):
    ax.text(i, -1.25, label, ha="center", fontsize=11)
ax.text(1.5, 1.35, "MLP with population density", ha="center", fontsize=16)
ax.text(1.5, -1.52, "Schematic: hidden layers shown with fewer nodes", ha="center", fontsize=10)
ax.set(xlim=(-.9, 3.5), ylim=(-1.7, 1.6))
ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "10_mlp_architecture.png", dpi=300)
plt.close(fig)
print("Saved:", OUT / "09_mlp_metrics.png", OUT / "10_mlp_architecture.png")
