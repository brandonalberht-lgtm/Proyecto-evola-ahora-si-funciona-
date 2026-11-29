from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ROOT / "data/processed/ebola_processed.csv", parse_dates=["date"])
df = df.sort_values(["Country", "date"]).reset_index(drop=True)
df["day"] = (df["date"] - df["date"].min()).dt.days
y = df["confirmed_cumulative"]
metrics = []
sns.set_theme(style="whitegrid")
fig_loss, ax_loss = plt.subplots(figsize=(9, 5))
for name, numeric in [("MLP_without_density", ["day"]), ("MLP_with_density", ["day", "density"])]:
    prep = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("country", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Country"])
    ])
    net = MLPRegressor(hidden_layer_sizes=(32, 16), activation="relu",
                       solver="adam", max_iter=2000, random_state=42,
                       tol=1e-7, n_iter_no_change=50)
    model = TransformedTargetRegressor(regressor=make_pipeline(prep, net), transformer=StandardScaler())
    model.fit(df, y)
    fitted = model.predict(df)
    df[name] = fitted
    mse = mean_squared_error(y, fitted)
    trained = model.regressor_.named_steps["mlpregressor"]
    metrics.append({"model": name, "evaluation": "in_sample_descriptive_fit",
                    "MAE": mean_absolute_error(y, fitted), "MSE": mse,
                    "RMSE": np.sqrt(mse), "R2": r2_score(y, fitted),
                    "iterations": trained.n_iter_})
    ax_loss.plot(np.arange(1, len(trained.loss_curve_)+1), trained.loss_curve_, label=name)
ax_loss.set(xlabel="Iteration", ylabel="Training loss (scaled target)")
ax_loss.set_yscale("log")
ax_loss.legend()
fig_loss.tight_layout()
fig_loss.savefig(FIG / "05_mlp_loss.png", dpi=300)
plt.close(fig_loss)
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
for ax, (country, g) in zip(axes, df.groupby("Country")):
    ax.scatter(g["date"], g["confirmed_cumulative"], s=9, label="Observed")
    for name in ["MLP_without_density", "MLP_with_density"]:
        ax.plot(g["date"], g[name], label=name)
    ax.set(title=country, ylabel="Cumulative cases")
    ax.legend()
axes[-1].set_xlabel("Report date")
fig.tight_layout()
fig.savefig(FIG / "06_mlp_historical_fit.png", dpi=300)
plt.close(fig)
fig, ax = plt.subplots(figsize=(10, 5))
for name in ["MLP_without_density", "MLP_with_density"]:
    sns.histplot(y - df[name], bins=35, element="step", fill=False, label=name, ax=ax)
ax.set(xlabel="Observed minus fitted cases", ylabel="Frequency")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "07_mlp_residuals.png", dpi=300)
plt.close(fig)
pd.DataFrame(metrics).to_csv(OUT / "mlp_fit_metrics.csv", index=False)
df.to_csv(OUT / "mlp_historical_fit.csv", index=False)
print(pd.DataFrame(metrics).to_string(index=False))
print("In-sample historical fit only; not a forecasting evaluation.")
