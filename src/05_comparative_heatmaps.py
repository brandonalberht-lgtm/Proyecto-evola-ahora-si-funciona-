from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(OUT / "mlp_historical_fit.csv", parse_dates=["date"])
df["month"] = df["date"].dt.to_period("M").astype(str)
df["absolute_error"] = (df["confirmed_cumulative"] - df["MLP_with_density"]).abs()
monthly = df.sort_values("date").groupby(["Country", "month"]).tail(1)
months = sorted(monthly["month"].unique())
countries = ["Guinea", "Liberia", "Sierra Leone"]
cols = ["confirmed_cumulative", "MLP_without_density", "MLP_with_density", "absolute_error"]
titles = ["A. Observed historical cases", "B. MLP without population density", "C. MLP with population density", "D. Absolute fitting error"]
matrices = [monthly.pivot(index="Country", columns="month", values=c).reindex(index=countries, columns=months) for c in cols]
vmin = min(0, min(float(m.min().min()) for m in matrices[:3]))
vmax = max(float(m.max().max()) for m in matrices[:3])
fig, axes = plt.subplots(4, 1, figsize=(16, 12), constrained_layout=True)
for i, (ax, matrix, title) in enumerate(zip(axes, matrices, titles)):
    sns.heatmap(matrix, mask=matrix.isna(), cmap="YlOrRd" if i < 3 else "magma", vmin=vmin if i < 3 else 0, vmax=vmax if i < 3 else None, ax=ax, cbar_kws={"label": "Cases" if i < 3 else "Absolute error (cases)"})
    ax.set_title(title, loc="left")
    ax.set_xlabel("Month of last available report")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
fig.savefig(FIG / "08_mlp_comparative_heatmaps.png", dpi=300)
plt.close(fig)
rows = []
for country, group in df.groupby("Country"):
    for model in cols[1:3]:
        residual = group["confirmed_cumulative"] - group[model]
        rows.append({"Country": country, "model": model, "n": len(group), "MAE": residual.abs().mean(), "RMSE": np.sqrt((residual**2).mean()), "mean_residual": residual.mean(), "negative_fitted_values": int((group[model] < 0).sum())})
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "mlp_country_fit_metrics.csv", index=False)
monthly.to_csv(OUT / "mlp_monthly_historical_comparison.csv", index=False)
print(summary.to_string(index=False))
print("Saved comparative heatmaps and historical fit metrics.")
print("All metrics are in-sample; no independent forecast validation.")
