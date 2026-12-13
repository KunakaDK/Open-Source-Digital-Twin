"""Figure for the real-record component."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from real_data import TRAIN_END, fetch, monthly_table, qc_real, series

plt.rcParams.update({"figure.dpi": 130, "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.25})

fetch()
raw = series("Observation_well.csv")
_, clean, flagged = qc_real()
df = monthly_table(clean)

fig, ax = plt.subplots(1, 2, figsize=(11.0, 3.5))

ax[0].plot(raw.index, raw.to_numpy(), lw=0.6, c="steelblue", label="raw record")
ax[0].plot(flagged, raw.reindex(flagged).to_numpy(), ".", ms=6, c="crimson",
           label=f"flagged by QC ({len(flagged)})")
ax[0].set_ylabel("head (m)")
ax[0].set_title("Real monitoring well, 1960–2015: 2,846 readings,\n"
                "sampling interval 1 to 263 days")
ax[0].legend(fontsize=8)

X = df.drop(columns=["gwl"]).to_numpy()
y = df["gwl"].to_numpy()
tr = df.index <= TRAIN_END
m = GradientBoostingRegressor(random_state=0).fit(X[tr], y[tr])
ax[1].plot(df.index, y, "k-", lw=1.2, label="observed (monthly mean)")
ax[1].plot(df.index[tr], m.predict(X[tr]), c="seagreen", lw=1.0, label="fit, training period")
ax[1].plot(df.index[~tr], m.predict(X[~tr]), c="darkorange", lw=1.2,
           label="prediction, held-out years")
ax[1].axvline(pd.Timestamp(TRAIN_END), c="k", ls=":", lw=0.9)
ax[1].set_ylabel("head (m)")
ax[1].set_title("Head from climate and abstraction only\n"
                "chronological hold-out: RMSE 0.365 m, R² 0.38 (shuffled: 0.94)")
ax[1].legend(fontsize=7.5)

fig.autofmt_xdate(); fig.tight_layout()
fig.savefig("figures/fig7_real_record.png"); plt.close(fig)
print("figures/fig7_real_record.png written")
