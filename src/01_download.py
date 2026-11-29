from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

def main():
    frames = []
    for name, code in {"density": "EN.POP.DNST", "population": "SP.POP.TOTL", "land_area": "AG.LND.TOTL.K2"}.items():
        url = f"https://api.worldbank.org/v2/country/GIN;LBR;SLE/indicator/{code}"
        response = requests.get(url, params={"date": "2014:2016", "format": "json", "per_page": 100}, timeout=60)
        response.raise_for_status()
        payload = response.json()
        if len(payload) < 2 or not payload[1]:
            raise ValueError(f"No data for {code}")
        frame = pd.DataFrame([{"iso3": row["countryiso3code"], "year": int(row["date"]), name: row["value"]} for row in payload[1]])
        frames.append(frame.set_index(["iso3", "year"]))
    data = pd.concat(frames, axis=1).sort_index().reset_index()
    if len(data) != 9 or data.isna().any().any():
        raise ValueError("Incomplete demographic data; inspect source before proceeding.")
    data.to_csv(OUT / "demography.csv", index=False)
    print(data.to_string(index=False))

if __name__ == "__main__":
    main()
