from pathlib import Path
import requests
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
url = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson"
response = requests.get(url, timeout=90)
response.raise_for_status()
features = response.json()["features"]
df = pd.read_csv(ROOT / "data/processed/ebola_processed.csv", parse_dates=["date"])
latest = df.sort_values("date").groupby("iso3").tail(1).set_index("iso3")
latest["cases_per_100k"] = 100000 * latest["confirmed_cumulative"] / latest["population"]
positions = {"GIN": (-10.6, 10.8), "LBR": (-9.2, 6.5), "SLE": (-11.8, 8.3)}
fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
for ax, column, title in zip(axes, ["confirmed_cumulative", "cases_per_100k"], ["A. Cumulative confirmed cases", "B. Cumulative cases per 100,000"]):
    norm = Normalize(vmin=0, vmax=latest[column].max())
    cmap = plt.get_cmap("YlOrRd")
    seen = set()
    for feature in features:
        p = feature["properties"]
        code = p.get("ADM0_A3")
        geom = feature["geometry"]
        if not geom or geom["type"] not in ("Polygon", "MultiPolygon"):
            continue
        polygons = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        color = "#e7e7e7"
        if code in latest.index:
            seen.add(code)
            color = cmap(norm(latest.loc[code, column]))
        for poly in polygons:
            ax.add_patch(Polygon(poly[0], closed=True, facecolor=color, edgecolor="#777777", linewidth=.6))
    if seen != set(latest.index):
        raise ValueError(f"Missing boundaries: {set(latest.index)-seen}")
    for code, (x, y) in positions.items():
        val = latest.loc[code, column]
        ax.text(x, y, f"{code}\n{val:,.0f}" if column == "confirmed_cumulative" else f"{code}\n{val:.1f}", ha="center", va="center", fontsize=9, bbox=dict(facecolor="white", alpha=.8, edgecolor="none", pad=2))
    ax.set(xlim=(-16, -6), ylim=(4, 13), aspect="equal", title=title, xlabel="Longitude", ylabel="Latitude")
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=.65)
fig.suptitle("West Africa: last available historical reports (" + latest["date"].min().strftime("%Y-%m-%d") + " to " + latest["date"].max().strftime("%Y-%m-%d") + ")")
fig.savefig(OUT / "11_historical_geographic_map.png", dpi=300)
plt.close(fig)
print(latest[["Country", "date", "confirmed_cumulative", "cases_per_100k"]].to_string())
print("Saved:", OUT / "11_historical_geographic_map.png")
