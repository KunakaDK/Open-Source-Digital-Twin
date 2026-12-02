"""
Ensemble Kalman filter with sequential monthly updating.

Each member carries its own hydraulic-conductivity field, a global log-K
offset and a recharge multiplier. Every month the members are advanced one
stress period with MODFLOW 6, then heads and the two parameters are updated
against the quality-controlled piezometric observations.

Nine piezometers are assimilated. Three are withheld entirely and used only
to judge whether the filter helps at locations it never saw.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from aquifer_model import (BOTM, NCOL, N_MONTHS, NROW, N_ASSIMILATED,
                           PIEZO_CELLS, TOP, Scenario, climate_recharge,
                           pumping_rates, run_model, steady_state_heads,
                           true_log_k)

DIAG = bool(int(os.environ.get("DIAG", "0")))
N_MONTHS_RUN = int(os.environ.get("MONTHS", str(N_MONTHS)))
N_ENS = 50
OBS_SIGMA = 0.05          # m, instrument noise on the record
FILTER_SIGMA = 0.15       # m, instrument + representativeness (point vs 500 m cell)
PRIOR_HEAD_SIGMA = 0.5    # m, uncertainty of the interpolated initial survey
PARAM_DAMPING = 0.15      # damped parameter updates, standard for joint state-parameter EnKF
OFFSET_BOUNDS = (-0.5, 0.5)     # log10 K multiplier
LOGMULT_BOUNDS = (-0.9, 0.9)    # log recharge multiplier
LOC_RADIUS_M = 5000.0     # Gaspari-Cohn half-width
CELL_M = 500.0
N_CELLS = NROW * NCOL

ASSIM_IDS = [f"P{i:02d}" for i in range(N_ASSIMILATED)]
VALID_IDS = [f"P{i:02d}" for i in range(N_ASSIMILATED, len(PIEZO_CELLS))]


def gaspari_cohn(d: np.ndarray, c: float) -> np.ndarray:
    r = np.asarray(d, dtype=float) / c
    w = np.zeros_like(r)
    m1 = r <= 1.0
    m2 = (r > 1.0) & (r <= 2.0)
    w[m1] = (-0.25 * r[m1] ** 5 + 0.5 * r[m1] ** 4 + 0.625 * r[m1] ** 3
             - 5.0 / 3.0 * r[m1] ** 2 + 1.0)
    rr = r[m2]
    w[m2] = (rr ** 5 / 12.0 - 0.5 * rr ** 4 + 0.625 * rr ** 3
             + 5.0 / 3.0 * rr ** 2 - 5.0 * rr + 4.0 - 2.0 / (3.0 * rr))
    return np.clip(w, 0.0, 1.0)


def localization_matrix(obs_cells: list[tuple[int, int]]) -> np.ndarray:
    rows, cols = np.meshgrid(np.arange(NROW), np.arange(NCOL), indexing="ij")
    rho = np.empty((N_CELLS, len(obs_cells)))
    for k, (r, c) in enumerate(obs_cells):
        d = np.hypot((rows - r) * CELL_M, (cols - c) * CELL_M)
        rho[:, k] = gaspari_cohn(d.ravel(), LOC_RADIUS_M)
    return rho


def make_ensemble(seed: int = 2026):
    """Prior ensemble: independent K fields, log-K offset, recharge multiplier."""
    rng = np.random.default_rng(seed)
    fields = [true_log_k(seed=int(s)) for s in rng.integers(1, 10 ** 6, N_ENS)]
    offset = rng.normal(0.0, 0.15, N_ENS)          # log10 units
    logmult = rng.normal(0.0, 0.30, N_ENS)         # log recharge multiplier
    return fields, offset, logmult


def advance(member: int, log_k: np.ndarray, strt: np.ndarray,
            rch: float, wel: np.ndarray) -> np.ndarray:
    sc = Scenario(log_k=log_k, recharge=np.array([rch]),
                  pumping=wel.reshape(1, -1), strt=strt, name="mem")
    return run_model(sc, f"/tmp/enkf/m{member}")[0]


def run_filter():
    truth = np.load("results/truth_heads.npy")
    obs = pd.read_csv("data/piezometers_clean.csv", parse_dates=["date"])
    obs = obs.dropna(subset=["head_m"])
    obs_by_month = {t: g for t, g in obs.groupby(obs.date.rank(method="dense").astype(int) - 1)}

    rch_true, wel = climate_recharge(), pumping_rates()
    fields, offset, logmult = make_ensemble()

    os.makedirs("/tmp/enkf", exist_ok=True)
    print("building the prior state ...", flush=True)
    # The initial head field stands for an interpolated piezometric survey: one
    # best estimate, known to about half a metre. Starting every member from its
    # own steady state would claim an initial spread no survey could justify.
    mean_field = np.mean(fields, axis=0)
    sc0 = Scenario(log_k=mean_field, recharge=np.array([float(rch_true[:12].mean())]),
                   pumping=np.zeros((1, wel.shape[1])), steady_first=True, name="ss")
    base = run_model(sc0, "/tmp/enkf/base")[0]
    prng = np.random.default_rng(404)
    heads = np.empty((N_ENS, N_CELLS))
    for i in range(N_ENS):
        bump = gaussian_filter(prng.standard_normal((NROW, NCOL)), sigma=6.0, mode="reflect")
        bump = PRIOR_HEAD_SIGMA * bump / bump.std()
        heads[i] = (base + bump).ravel()
    prior_heads = heads.copy()

    piezo_idx = np.array([r * NCOL + c for r, c in PIEZO_CELLS])
    assim_cells = PIEZO_CELLS[:N_ASSIMILATED]
    rho_head = localization_matrix(assim_cells)
    rng = np.random.default_rng(99)

    aa_idx = np.array([r * NCOL + c for r, c in assim_cells])
    n_state = N_CELLS + 2
    X = np.empty((n_state, N_ENS))
    X[:N_CELLS] = heads.T
    X[N_CELLS] = offset
    X[N_CELLS + 1] = logmult

    ens_mean = np.empty((N_MONTHS, N_CELLS))
    ens_std = np.empty((N_MONTHS, N_CELLS))
    ens_spread = np.empty(N_MONTHS)
    param_hist = np.empty((N_MONTHS, 2, N_ENS))
    n_used = np.zeros(N_MONTHS, dtype=int)

    t0 = time.time()
    for t in range(N_MONTHS_RUN):
        # ---- forecast -------------------------------------------------
        for i in range(N_ENS):
            k_i = fields[i] + X[N_CELLS, i]
            rch_i = float(rch_true[t] * np.exp(X[N_CELLS + 1, i]))
            h = advance(i, k_i, X[:N_CELLS, i].reshape(NROW, NCOL), rch_i, wel[t])
            X[:N_CELLS, i] = h.ravel()

        fcast_mean = X[:N_CELLS].mean(1).copy()

        # ---- analysis -------------------------------------------------
        g = obs_by_month.get(t)
        if g is not None:
            g = g[g.piezo_id.isin(ASSIM_IDS)]
        if g is not None and len(g) > 0:
            ids = [ASSIM_IDS.index(p) for p in g.piezo_id]
            state_rows = np.array([assim_cells[j][0] * NCOL + assim_cells[j][1] for j in ids])
            d_obs = g.head_m.to_numpy()
            m = len(d_obs)
            n_used[t] = m

            Y = X[state_rows, :]
            Xa, Ya = X - X.mean(1, keepdims=True), Y - Y.mean(1, keepdims=True)
            Cxy = Xa @ Ya.T / (N_ENS - 1)
            Cyy = Ya @ Ya.T / (N_ENS - 1)
            R = np.eye(m) * FILTER_SIGMA ** 2

            rho = np.ones((n_state, m))
            rho[:N_CELLS] = rho_head[:, ids]
            rho[N_CELLS:] = PARAM_DAMPING
            D = d_obs[:, None] + rng.normal(0.0, FILTER_SIGMA, (m, N_ENS))
            K = (rho * Cxy) @ np.linalg.inv(Cyy + R)
            X = X + K @ (D - Y)
            X[:N_CELLS] = np.clip(X[:N_CELLS], BOTM + 1.0, TOP)
            X[N_CELLS] = np.clip(X[N_CELLS], *OFFSET_BOUNDS)
            X[N_CELLS + 1] = np.clip(X[N_CELLS + 1], *LOGMULT_BOUNDS)

        ens_mean[t] = X[:N_CELLS].mean(1)
        ens_std[t] = X[:N_CELLS].std(1)
        ens_spread[t] = X[:N_CELLS].std(1).mean()
        param_hist[t] = X[N_CELLS:N_CELLS + 2]
        if DIAG:
            Tt = truth[t].ravel()
            fc = np.sqrt(np.mean((fcast_mean[aa_idx] - Tt[aa_idx]) ** 2))
            an = np.sqrt(np.mean((X[:N_CELLS].mean(1)[aa_idx] - Tt[aa_idx]) ** 2))
            dom = np.sqrt(np.mean((X[:N_CELLS].mean(1) - Tt) ** 2))
            print(f"  t={t:02d} m={n_used[t]:2d} assim RMSE fcast {fc:6.3f} -> "
                  f"analysis {an:6.3f} | domain {dom:6.3f} | spread {ens_spread[t]:5.3f}",
                  flush=True)
        elif (t + 1) % 12 == 0:
            print(f"  month {t+1}/{N_MONTHS}  {time.time()-t0:.0f}s", flush=True)

    # ---- open loop: same ensemble, no updates -------------------------
    print("open loop ...", flush=True)
    open_mean = np.zeros((N_MONTHS, N_CELLS))
    for i in range(N_ENS):
        sc = Scenario(log_k=fields[i] + offset[i],
                      recharge=rch_true * np.exp(logmult[i]), pumping=wel,
                      strt=prior_heads[i].reshape(NROW, NCOL), name="ol")
        open_mean += run_model(sc, f"/tmp/enkf/m{i}").reshape(N_MONTHS, N_CELLS)
    open_mean /= N_ENS

    np.savez("results/enkf.npz", ens_mean=ens_mean, ens_std=ens_std, open_mean=open_mean,
             ens_spread=ens_spread, param_hist=param_hist, n_used=n_used,
             piezo_idx=piezo_idx)
    return truth, ens_mean, open_mean, ens_spread, param_hist, piezo_idx, n_used


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


if __name__ == "__main__":
    truth, ens, ol, spread, par, pidx, n_used = run_filter()
    T = truth.reshape(N_MONTHS, N_CELLS)
    va = np.array([pidx[i] for i in range(N_ASSIMILATED, len(PIEZO_CELLS))])
    aa = np.array([pidx[i] for i in range(N_ASSIMILATED)])

    print("\n--- head RMSE vs truth (m), 48 months ---")
    print(f"domain-wide    open loop {rmse(ol, T):6.3f}   EnKF {rmse(ens, T):6.3f}")
    print(f"assimilated    open loop {rmse(ol[:, aa], T[:, aa]):6.3f}   EnKF {rmse(ens[:, aa], T[:, aa]):6.3f}")
    print(f"withheld (x3)  open loop {rmse(ol[:, va], T[:, va]):6.3f}   EnKF {rmse(ens[:, va], T[:, va]):6.3f}")
    print(f"\nmean observations assimilated per month: {n_used.mean():.1f}")
    print(f"ensemble spread: {spread[0]:.3f} m -> {spread[-1]:.3f} m")
    print(f"recharge multiplier: prior {np.exp(par[0,1]).mean():.3f} "
          f"-> posterior {np.exp(par[-1,1]).mean():.3f} (truth 1.000)")
    print(f"log-K offset: prior {par[0,0].mean():+.3f} -> posterior {par[-1,0].mean():+.3f}")
