"""
The same pipeline, run against a real monitoring record.

Everything else in this repository is synthetic, which means the quality-control
stage only ever catches faults I injected myself. This module answers the
obvious objection by pointing the identical code at a real Dutch monitoring
well: 55 years of piezometric observations, four real abstraction records and
real precipitation and evaporation series.

Data: the example dataset shipped with pastas (MIT licensed), case study by
R.C. Calje, D.A. Brakenhoff and R.A. Collenteur (Artesia Water). It is fetched
from the pastas repository at run time and not redistributed here.

Two questions:
  1. What does the quality-control stage find in a record nobody tampered with?
  2. How much of the head variation can climate and abstraction explain, and how
     far does a shuffled split overstate that compared with a chronological one?
"""
from __future__ import annotations

import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline import quality_control

BASE = ("https://raw.githubusercontent.com/pastas/pastas/master/"
        "doc/examples/data_notebook_10/")
FILES = ["Observation_well.csv", "Precipitation.csv", "Evaporation.csv",
         "Extraction 1.csv", "Extraction 2.csv", "Extraction 3.csv",
         "Extraction 4.csv"]
RAW = "data/real"
HEAD_LO, HEAD_HI = 0.0, 30.0        # plausible bounds for this well, m
TRAIN_END = "1999-12-31"            # chronological split


def fetch() -> None:
    os.makedirs(RAW, exist_ok=True)
    for f in FILES:
        dst = os.path.join(RAW, f)
        if not os.path.exists(dst):
            urllib.request.urlretrieve(BASE + f.replace(" ", "%20"), dst)


def series(name: str) -> pd.Series:
    df = pd.read_csv(os.path.join(RAW, name), index_col=0, parse_dates=True)
    return df.iloc[:, 0].sort_index()


def qc_real() -> tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex]:
    """Run the project's own quality control over the real head record.

    Returns the QC summary, the cleaned series, and the timestamps the checks
    flagged. Flagged readings are replaced, not deleted: most are refilled by
    the gap interpolation, so the record keeps its length while the suspect
    values are gone.
    """
    head = series("Observation_well.csv")
    frame = pd.DataFrame({"piezo_id": "OBS", "date": head.index,
                          "head_m": head.to_numpy()})
    clean, summary = quality_control(frame, lo=HEAD_LO, hi=HEAD_HI, max_gap=2)
    flagged = pd.DatetimeIndex(clean.loc[clean.flag != "", "date"])
    return summary, clean.set_index("date").head_m.dropna(), flagged


def monthly_table(head: pd.Series) -> pd.DataFrame:
    prec = series("Precipitation.csv").resample("MS").sum()
    evap = series("Evaporation.csv").resample("MS").sum()
    extr = sum(series(f"Extraction {i}.csv").resample("MS").mean().fillna(0.0)
               for i in range(1, 5))
    h = head.resample("MS").mean()

    df = pd.DataFrame({"gwl": h, "prec": prec, "evap": evap, "abstraction": extr}).dropna()
    df["net"] = df.prec - df.evap
    # aquifer memory: the water table integrates past forcing, so give the model
    # exponentially weighted histories rather than the current month alone
    for hl in (3, 12, 36, 120):
        df[f"net_{hl}"] = df.net.ewm(halflife=hl).mean()
        df[f"abs_{hl}"] = df.abstraction.ewm(halflife=hl).mean()
    m = df.index.month
    df["sin"], df["cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    return df.dropna()


def evaluate(df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=["gwl"]).to_numpy()
    y = df["gwl"].to_numpy()
    tr = df.index <= TRAIN_END
    rows = []
    models = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random forest": RandomForestRegressor(n_estimators=400, random_state=0, n_jobs=-1),
        "Gradient boosting": GradientBoostingRegressor(random_state=0),
    }
    for name, m in models.items():
        m.fit(X[tr], y[tr])
        pred = m.predict(X[~tr])
        chrono_rmse = float(np.sqrt(mean_squared_error(y[~tr], pred)))
        chrono_r2 = r2_score(y[~tr], pred)
        shuffled = cross_val_score(m, X, y, cv=KFold(5, shuffle=True, random_state=0),
                                   scoring="r2").mean()
        rows.append({"model": name, "chrono_rmse_m": chrono_rmse,
                     "chrono_r2": chrono_r2, "shuffled_r2": shuffled,
                     "optimism": shuffled - chrono_r2})
    base = float(np.sqrt(mean_squared_error(y[~tr], np.full((~tr).sum(), y[tr].mean()))))
    rows.append({"model": "Mean of training period", "chrono_rmse_m": base,
                 "chrono_r2": r2_score(y[~tr], np.full((~tr).sum(), y[tr].mean())),
                 "shuffled_r2": np.nan, "optimism": np.nan})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    fetch()
    summary, head, flagged = qc_real()
    print("--- quality control on a real record (no injected faults) ---")
    print(summary.to_string(index=False))
    raw_n = len(series("Observation_well.csv"))
    print(f"\nflagged by the checks: {len(flagged)} readings "
          f"(replaced, then mostly refilled by interpolation)")
    print(f"\nrecord: {head.index.min().date()} to {head.index.max().date()}, "
          f"{raw_n} readings")
    step = pd.Series(head.index).diff().dt.days.dropna()
    print(f"sampling interval: median {step.median():.0f} d, "
          f"min {step.min():.0f} d, max {step.max():.0f} d "
          f"(the record changes frequency; it is not a regular series)")

    df = monthly_table(head)
    print(f"\nmonthly table: {len(df)} months, {df.index.min():%Y-%m} to {df.index.max():%Y-%m}")
    res = evaluate(df)
    pd.set_option("display.width", 120)
    print("\n--- head explained by climate and abstraction only (no lagged head) ---")
    print(res.to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    df.to_csv("results/real_monthly.csv")
    res.to_csv("results/real_eval.csv", index=False)
    summary.to_csv("results/real_qc_summary.csv", index=False)
