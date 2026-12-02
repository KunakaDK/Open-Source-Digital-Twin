"""Static figures for the README."""
from __future__ import annotations

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aquifer_model import (NCOL, NROW, N_ASSIMILATED, N_MONTHS, PIEZO_CELLS,
                           WELL_CELLS, climate_recharge)
from surrogate import HORIZON, forecast_forcing

plt.rcParams.update({"figure.dpi": 130, "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.25})
N_CELLS = NROW * NCOL
MONTHS = pd.date_range("2022-01-31", periods=N_MONTHS, freq="ME")

truth = np.load("results/truth_heads.npy")
logk = np.load("results/truth_logk.npy")
ss = np.load("results/steady_heads.npy")
E = np.load("results/enkf.npz")
ens, std, ol = E["ens_mean"], E["ens_std"], E["open_mean"]
T = truth.reshape(N_MONTHS, N_CELLS)
idx = lambda rc: rc[0] * NCOL + rc[1]

# ---------------------------------------------------------------- fig 1
fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.0))
im = ax[0].imshow(10.0 ** logk, cmap="YlGnBu", origin="upper")
plt.colorbar(im, ax=ax[0], label="K (m/d)", shrink=0.85)
for r, c in WELL_CELLS:
    ax[0].plot(c, r, "v", c="crimson", ms=6, mec="k", mew=0.4)
for i, (r, c) in enumerate(PIEZO_CELLS):
    ax[0].plot(c, r, "o", ms=5, mec="k", mew=0.4,
               c="white" if i < N_ASSIMILATED else "gold")
ax[0].set_title("Hydraulic conductivity, wells (▼) and piezometers\n"
                "white = assimilated, gold = withheld")
cs = ax[1].contourf(ss, levels=18, cmap="Blues_r")
plt.colorbar(cs, ax=ax[1], label="head (m a.s.l.)", shrink=0.85)
ax[1].contour(ss, levels=18, colors="k", linewidths=0.3)
ax[1].invert_yaxis()
ax[1].set_title("Pre-development steady-state head")
for a in ax:
    a.set_xlabel("column (500 m cells)")
ax[0].set_ylabel("row")
fig.tight_layout(); fig.subplots_adjust(top=0.84)
fig.savefig("figures/fig1_setup.png"); plt.close(fig)

# ---------------------------------------------------------------- fig 2
raw = pd.read_csv("data/piezometers_raw.csv", parse_dates=["date"])
clean = pd.read_csv("data/piezometers_clean.csv", parse_dates=["date"])
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3), sharey=False)
for a, pid in zip(ax, ["P05", "P02"]):
    r = raw[raw.piezo_id == pid].sort_values("date")
    c = clean[clean.piezo_id == pid].sort_values("date")
    a.plot(r.date, r.head_m, ".", c="lightcoral", ms=7, label="raw")
    a.plot(c.date, c.head_m, "-o", c="steelblue", ms=3, lw=1.2, label="after QC")
    lo, hi = c.head_m.min(), c.head_m.max()
    pad = max(0.4, 0.25 * (hi - lo))
    a.set_ylim(lo - pad, hi + pad)
    a.set_title(f"{pid}: outages, spikes and a stuck sensor")
    a.legend(fontsize=8)
ax[0].set_ylabel("head (m a.s.l.)")
fig.autofmt_xdate(); fig.tight_layout()
fig.savefig("figures/fig2_quality_control.png"); plt.close(fig)

# ---------------------------------------------------------------- fig 3
held = list(range(N_ASSIMILATED, len(PIEZO_CELLS)))
fig, ax = plt.subplots(1, 3, figsize=(11.0, 3.3), sharex=True)
for a, p in zip(ax, held):
    j = idx(PIEZO_CELLS[p])
    a.plot(MONTHS, T[:, j], "k-", lw=1.8, label="truth")
    a.plot(MONTHS, ol[:, j], c="darkorange", lw=1.3, ls="--", label="open loop")
    a.plot(MONTHS, ens[:, j], c="steelblue", lw=1.4, label="EnKF mean")
    a.fill_between(MONTHS, ens[:, j] - std[:, j], ens[:, j] + std[:, j],
                   color="steelblue", alpha=0.25, label="±1σ")
    a.set_title(f"P{p:02d} (never assimilated)")
ax[0].set_ylabel("head (m a.s.l.)"); ax[0].legend(fontsize=7.5)
fig.autofmt_xdate(); fig.tight_layout()
fig.savefig("figures/fig3_withheld_piezometers.png"); plt.close(fig)

# ---------------------------------------------------------------- fig 4
aa = np.array([idx(PIEZO_CELLS[i]) for i in range(N_ASSIMILATED)])
va = np.array([idx(PIEZO_CELLS[i]) for i in held])
rm = lambda a, b, cols: np.sqrt(((a[:, cols] - b[:, cols]) ** 2).mean(1))
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3), sharey=True)
for a, (cols, name) in zip(ax, [(aa, "9 assimilated piezometers"),
                                (va, "3 withheld piezometers")]):
    a.plot(MONTHS, rm(ol, T, cols), c="darkorange", ls="--", label="open loop")
    a.plot(MONTHS, rm(ens, T, cols), c="steelblue", label="EnKF")
    a.set_title(name); a.set_yscale("log"); a.legend(fontsize=8)
ax[0].set_ylabel("head RMSE vs truth (m)")
fig.autofmt_xdate(); fig.tight_layout()
fig.savefig("figures/fig4_rmse.png"); plt.close(fig)

# ---------------------------------------------------------------- fig 5
ev = np.load("results/surrogate_eval.npz")
S = joblib.load("results/surrogate.joblib")
rng = np.random.default_rng(0)
from scipy.stats import qmc
from surrogate import BOUNDS, run_scenario
th = qmc.scale(qmc.LatinHypercube(d=3, seed=77).random(12), BOUNDS[:, 0], BOUNDS[:, 1])
strt = ens[-1].reshape(NROW, NCOL)
true_y, pred_y = [], []
for t in th:
    true_y.append(run_scenario(t, strt, "/tmp/surr_fig").reshape(-1))
pred_y = S["pca"].inverse_transform(
    S["zs"].inverse_transform(S["model"].predict(S["xs"].transform(th))))
true_y = np.array(true_y)
sub = rng.choice(true_y.size, 20000, replace=False)
fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.6))
ax[0].plot(true_y.ravel()[sub], pred_y.ravel()[sub], ".", ms=1.2, alpha=0.25, c="steelblue")
lims = [true_y.min(), true_y.max()]
ax[0].plot(lims, lims, "k-", lw=0.8)
ax[0].set_xlabel("MODFLOW head (m)"); ax[0].set_ylabel("surrogate head (m)")
ax[0].set_title(f"12 unseen scenarios\nR² = {float(ev['r2']):.5f}")
ax[1].hist((pred_y - true_y).ravel(), bins=80, color="steelblue")
ax[1].set_xlabel("surrogate − MODFLOW (m)"); ax[1].set_ylabel("count")
ax[1].set_title(f"RMSE {float(ev['rmse'])*100:.2f} cm, "
                f"{float(ev['mf_time'])/float(ev['surr_time']):.0f}× faster")
fig.tight_layout(); fig.savefig("figures/fig5_surrogate.png"); plt.close(fig)

# ---------------------------------------------------------------- fig 6
fig, ax = plt.subplots(figsize=(6.6, 3.6))
fut = pd.date_range(MONTHS[-1], periods=HORIZON + 1, freq="ME")[1:]
j = idx(PIEZO_CELLS[5])
for mult, lab, col in [(1.30, "+30 % abstraction", "firebrick"),
                       (1.00, "current abstraction", "dimgray"),
                       (0.70, "−30 % abstraction", "seagreen")]:
    th1 = np.array([[1.0, mult, 0.0]])
    y = S["pca"].inverse_transform(S["zs"].inverse_transform(
        S["model"].predict(S["xs"].transform(th1))))[0].reshape(HORIZON, N_CELLS)
    ax.plot(fut, y[:, j], label=lab, c=col, lw=1.6)
ax.plot(MONTHS[-18:], ens[-18:, j], c="steelblue", lw=1.6, label="assimilated state")
ax.axvline(MONTHS[-1], c="k", lw=0.8, ls=":")
ax.set_ylabel("head (m a.s.l.)"); ax.legend(fontsize=8)
ax.set_title("24-month management scenarios at P05 (surrogate, <1 ms each)")
fig.autofmt_xdate(); fig.tight_layout()
fig.savefig("figures/fig6_scenarios.png"); plt.close(fig)
print("figures written:", sorted(__import__("os").listdir("figures")))
