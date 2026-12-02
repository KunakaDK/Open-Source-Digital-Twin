"""
Streamlit dashboard: aquifer state, forecasts, uncertainty and management
scenarios. Run with:  streamlit run src/dashboard.py
"""
from __future__ import annotations

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from aquifer_model import (NCOL, NROW, N_ASSIMILATED, N_MONTHS, PIEZO_CELLS,
                           WELL_CELLS)
from surrogate import HORIZON

N_CELLS = NROW * NCOL
MONTHS = pd.date_range("2022-01-31", periods=N_MONTHS, freq="ME")
FUTURE = pd.date_range(MONTHS[-1], periods=HORIZON + 1, freq="ME")[1:]
PIDS = [f"P{i:02d}" for i in range(len(PIEZO_CELLS))]
SPINUP = 6                  # months of filter spin-up excluded from the decline metric
N_BAND = 60                 # surrogate runs per scenario band


@st.cache_resource
def load():
    E = np.load("results/enkf.npz")
    return (np.load("results/truth_heads.npy").reshape(N_MONTHS, N_CELLS),
            E["ens_mean"], E["ens_std"], E["open_mean"],
            joblib.load("results/surrogate.joblib"),
            pd.read_csv("data/piezometers_clean.csv", parse_dates=["date"]),
            pd.read_csv("results/qc_summary.csv"))


truth, ens, std, ol, S, obs, qc = load()
cell = lambda p: PIEZO_CELLS[p][0] * NCOL + PIEZO_CELLS[p][1]


def forecast(rch: float, pump: float, offset: float) -> np.ndarray:
    th = np.atleast_2d([rch, pump, offset])
    z = S["zs"].inverse_transform(S["model"].predict(S["xs"].transform(th)))
    return S["pca"].inverse_transform(z)[0].reshape(HORIZON, N_CELLS)


st.set_page_config(page_title="Aquifer digital twin", layout="wide")
st.title("Aquifer digital twin — state, forecast and management scenarios")
st.caption("Synthetic 20 × 20 km semi-arid aquifer. MODFLOW 6 core, "
           "ensemble Kalman filter, ML surrogate. No real field data.")

with st.sidebar:
    st.header("Scenario")
    rch = st.slider("Recharge, fraction of climatology", 0.6, 1.4, 1.0, 0.05)
    pump = st.slider("Abstraction, fraction of current", 0.5, 1.3, 1.0, 0.05)
    off = st.slider("log₁₀ K offset", -0.15, 0.15, 0.0, 0.01)
    pid = st.selectbox("Piezometer", PIDS, index=5)
    month = st.slider("Month of record", 1, N_MONTHS, N_MONTHS)
    st.caption("Gold piezometers P09–P11 were withheld from assimilation.")

p = PIDS.index(pid)
j = cell(p)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Mean head, latest", f"{ens[-1].mean():.2f} m")
# The filter needs a few months to pull its rough initial survey towards the
# observations, so measuring decline from month 1 compares against a state
# that is ~2 m off. Measure from the end of the spin-up instead.
c2.metric(f"Head decline, months {SPINUP + 1}–{N_MONTHS}",
          f"{ens[SPINUP].mean() - ens[-1].mean():.2f} m",
          help=f"Domain-average assimilated head at month {SPINUP + 1} minus month "
               f"{N_MONTHS}. The first {SPINUP} months are filter spin-up.")
va = [cell(i) for i in range(N_ASSIMILATED, len(PIEZO_CELLS))]
rmse_enkf = np.sqrt(((ens[:, va] - truth[:, va]) ** 2).mean())
rmse_ol = np.sqrt(((ol[:, va] - truth[:, va]) ** 2).mean())
# negative delta = lower error than open loop; "inverse" shows that in green
c3.metric("RMSE at withheld wells", f"{rmse_enkf:.2f} m",
          f"{rmse_enkf - rmse_ol:+.2f} m vs open loop", delta_color="inverse")
fc = forecast(rch, pump, off)
c4.metric("Forecast change, 24 months", f"{fc[-1].mean() - ens[-1].mean():+.2f} m")

t1, t2, t3 = st.tabs(["Aquifer state", "Monitoring network", "Scenarios"])

with t1:
    a, b = st.columns(2)
    for col, (field, title) in zip((a, b),
                                   [(ens[month - 1], f"Assimilated head, {MONTHS[month-1]:%b %Y}"),
                                    (std[month - 1], "Ensemble standard deviation (uncertainty)")]):
        fig, ax = plt.subplots(figsize=(5, 4.2))
        im = ax.imshow(field.reshape(NROW, NCOL),
                       cmap="Blues_r" if "head" in title else "magma")
        plt.colorbar(im, ax=ax, label="m", shrink=0.85)
        for r, c in WELL_CELLS:
            ax.plot(c, r, "v", c="crimson", ms=5, mec="k", mew=0.3)
        for i, (r, c) in enumerate(PIEZO_CELLS):
            ax.plot(c, r, "o", ms=4, mec="k", mew=0.3,
                    c="white" if i < N_ASSIMILATED else "gold")
        ax.set_title(title, fontsize=9)
        col.pyplot(fig)

with t2:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(MONTHS, truth[:, j], "k-", lw=1.6, label="truth")
    ax.plot(MONTHS, ol[:, j], c="darkorange", ls="--", lw=1.2, label="open loop")
    ax.plot(MONTHS, ens[:, j], c="steelblue", lw=1.5, label="assimilated")
    ax.fill_between(MONTHS, ens[:, j] - std[:, j], ens[:, j] + std[:, j],
                    color="steelblue", alpha=0.25, label="±1σ")
    o = obs[obs.piezo_id == pid]
    if p < N_ASSIMILATED:
        ax.plot(o.date, o.head_m, ".", c="crimson", ms=5, label="observations (QC passed)")
    ax.set_ylabel("head (m a.s.l.)"); ax.legend(fontsize=8, ncol=5)
    ax.set_title(f"{pid}" + ("" if p < N_ASSIMILATED else "  — withheld from assimilation"))
    st.pyplot(fig)
    st.subheader("Quality control on the incoming record")
    st.dataframe(qc, hide_index=True, width="stretch")

with t3:
    st.write(f"Each band is {N_BAND} surrogate runs ({3 * N_BAND} in all), with the "
             "log₁₀ K offset drawn uniformly across ±0.15; the line is their mean.")
    fig, ax = plt.subplots(figsize=(10, 4.0))
    ax.plot(MONTHS[-18:], ens[-18:, j], c="steelblue", lw=1.6, label="assimilated state")
    rng = np.random.default_rng(0)
    for mult, lab, colr in [(1.3, "+30 % abstraction", "firebrick"),
                            (1.0, "current abstraction", "dimgray"),
                            (0.7, "−30 % abstraction", "seagreen")]:
        band = np.array([forecast(rch, mult, o)[:, j]
                         for o in rng.uniform(-0.15, 0.15, N_BAND)])
        ax.plot(FUTURE, band.mean(0), c=colr, lw=1.6, label=lab)
        ax.fill_between(FUTURE, band.min(0), band.max(0), color=colr, alpha=0.15)
    ax.axvline(MONTHS[-1], c="k", lw=0.8, ls=":")
    ax.set_ylabel("head (m a.s.l.)"); ax.legend(fontsize=8)
    st.pyplot(fig)
    drop = fc[-1].mean() - ens[-1].mean()
    st.info(f"Under the selected scenario the domain-average head changes by "
            f"**{drop:+.2f} m** over 24 months.")
