from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ROOT / "data/processed/ebola_processed.csv", parse_dates=["date"])
df = df.sort_values(["Country", "date"])
df["cases_per_100k"] = 100000 * df["confirmed_cumulative"] / df["population"]
sns.set_theme(style="whitegrid")
for column, ylabel, filename in [
    ("confirmed_cumulative", "Cumulative confirmed cases", "01_cumulative_cases.png"),
    ("cases_per_100k", "Cumulative confirmed cases per 100,000 inhabitants", "02_cases_per_100k.png")
]:
    fig, ax = plt.subplots(figsize=(12, 6))
    for country, g in df.groupby("Country"):
        ax.plot(g["date"], g[column], marker=".", markersize=2, label=country)
    ax.set(xlabel="Report date", ylabel=ylabel)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=300)
    plt.close(fig)

# Last observed report per month, without filling missing months.
df["month"] = df["date"].dt.to_period("M").astype(str)
monthly = df.groupby(["Country", "month"]).tail(1)
matrix = monthly.pivot(index="Country", columns="month", values="cases_per_100k")
fig, ax = plt.subplots(figsize=(15, 4))
sns.heatmap(matrix, cmap="YlOrRd", mask=matrix.isna(), ax=ax,
            cbar_kws={"label": "Cumulative confirmed cases per 100,000"})
ax.set(xlabel="Month of last available report", ylabel="Country")
fig.tight_layout()
fig.savefig(OUT / "03_historical_heatmap.png", dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
demo = df[["Country", "year", "density"]].drop_duplicates()
sns.barplot(data=demo, x="Country", y="density", hue="year", ax=ax)
ax.set(xlabel="Country", ylabel="Population density (inhabitants/km²)")
fig.tight_layout()
fig.savefig(OUT / "04_population_density.png", dpi=300)
plt.close(fig)

df["report_change"] = df.groupby("Country")["confirmed_cumulative"].diff()
print("Negative cumulative revisions by country:")
print(df.assign(revision=df["report_change"].lt(0)).groupby("Country")["revision"].sum())
print("Figures saved in:", OUT)
