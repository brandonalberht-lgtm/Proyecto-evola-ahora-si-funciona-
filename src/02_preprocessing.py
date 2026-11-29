from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
COUNTRIES = {"Guinea": "GIN", "Liberia": "LBR", "Sierra Leone": "SLE"}

def main():
    cases = pd.read_csv(RAW / "ebola_cases.csv")
    demo = pd.read_csv(RAW / "demography.csv")
    cases = cases.loc[
        cases["Country"].isin(COUNTRIES)
        & cases["Indicator"].str.strip().eq("Cumulative number of confirmed Ebola cases")
    ].copy()
    if cases.empty:
        raise ValueError("No matching historical indicator.")
    cases["date"] = pd.to_datetime(cases["Date"], errors="raise")
    cases["iso3"] = cases["Country"].map(COUNTRIES)
    cases["year"] = cases["date"].dt.year
    cases["confirmed_cumulative"] = pd.to_numeric(cases["value"], errors="raise")
    if cases.duplicated(["iso3", "date"]).any():
        raise ValueError("Multiple reports per country/date; inspect before merging.")
    cases = cases[["iso3", "Country", "date", "year", "confirmed_cumulative"]]
    data = cases.merge(demo, on=["iso3", "year"], how="left", validate="many_to_one")
    if data[["population", "density", "land_area"]].isna().any().any():
        raise ValueError("Missing demographic match.")
    data = data.sort_values(["iso3", "date"])
    OUT.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT / "ebola_processed.csv", index=False)
    print(data.groupby("Country").agg(reports=("date", "size"), first_report=("date", "min"), last_report=("date", "max")).to_string())
    print("Total historical records:", len(data))
    print("Saved:", OUT / "ebola_processed.csv")

if __name__ == "__main__":
    main()
