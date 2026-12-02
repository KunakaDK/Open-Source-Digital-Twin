"""
Machine-learning surrogate of the MODFLOW forecast.

MODFLOW is the physical core, but a 24-month scenario run takes about half a
second, which is too slow for a dashboard where a manager drags a slider and
expects the aquifer to respond. The surrogate learns the map

    (recharge multiplier, pumping multiplier, log-K offset)
        -> 24 monthly head fields

from MODFLOW runs, compressed with PCA, and returns it in milliseconds.
Accuracy is reported against held-out MODFLOW runs, never against itself.
"""
from __future__ import annotations

import time

import joblib
import numpy as np
from scipy.stats import qmc
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from aquifer_model import (NCOL, NROW, N_MONTHS, Scenario, climate_recharge,
                           pumping_rates, run_model, true_log_k)

HORIZON = 24
N_TRAIN, N_TEST = 400, 100
N_PC = 40
N_CELLS = NROW * NCOL

# scenario ranges: recharge 60-140 % of climatology, pumping 50-130 % of
# current abstraction, log-K offset within the posterior uncertainty
BOUNDS = np.array([[0.6, 1.4], [0.5, 1.3], [-0.15, 0.15]])


def climatology() -> np.ndarray:
    """Mean recharge by calendar month over the 48-month record."""
    r = climate_recharge()
    return np.array([r[m::12].mean() for m in range(12)])


def forecast_forcing(rch_mult: float, pump_mult: float):
    clim = np.tile(climatology(), HORIZON // 12)
    last_year = pumping_rates()[-12:]
    pump = np.tile(last_year, (HORIZON // 12, 1))
    return clim * rch_mult, pump * pump_mult


def run_scenario(theta: np.ndarray, strt: np.ndarray, ws: str) -> np.ndarray:
    rch, pump = forecast_forcing(theta[0], theta[1])
    sc = Scenario(log_k=true_log_k() + theta[2], recharge=rch, pumping=pump,
                  strt=strt, name="fx")
    return run_model(sc, ws)


def build_dataset(strt: np.ndarray, n: int, seed: int, tag: str):
    sampler = qmc.LatinHypercube(d=3, seed=seed)
    theta = qmc.scale(sampler.random(n), BOUNDS[:, 0], BOUNDS[:, 1])
    Y = np.empty((n, HORIZON * N_CELLS), dtype=np.float32)
    t0 = time.time()
    for i in range(n):
        Y[i] = run_scenario(theta[i], strt, f"/tmp/surr_{tag}").reshape(-1)
        if (i + 1) % 100 == 0:
            print(f"  {tag} {i+1}/{n}  {time.time()-t0:.0f}s", flush=True)
    return theta, Y, (time.time() - t0) / n


if __name__ == "__main__":
    enkf = np.load("results/enkf.npz")
    strt = enkf["ens_mean"][-1].reshape(NROW, NCOL)

    print("generating MODFLOW training runs ...", flush=True)
    th_tr, Y_tr, _ = build_dataset(strt, N_TRAIN, 1, "tr")
    th_te, Y_te, mf_time = build_dataset(strt, N_TEST, 2, "te")

    pca = PCA(n_components=N_PC).fit(Y_tr)
    Z_tr = pca.transform(Y_tr)
    xs, zs = StandardScaler().fit(th_tr), StandardScaler().fit(Z_tr)

    model = MLPRegressor(hidden_layer_sizes=(128, 128), activation="tanh",
                         max_iter=4000, random_state=0, early_stopping=True,
                         n_iter_no_change=40, tol=1e-7)
    t0 = time.time()
    model.fit(xs.transform(th_tr), zs.transform(Z_tr))
    train_time = time.time() - t0

    t0 = time.time()
    pred = pca.inverse_transform(zs.inverse_transform(model.predict(xs.transform(th_te))))
    surr_time = (time.time() - t0) / N_TEST

    err = pred - Y_te
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    p95 = float(np.percentile(np.abs(err), 95))
    r2 = r2_score(Y_te.ravel(), pred.ravel())
    recon = float(np.sqrt(np.mean((pca.inverse_transform(pca.transform(Y_te)) - Y_te) ** 2)))

    joblib.dump({"pca": pca, "model": model, "xs": xs, "zs": zs,
                 "bounds": BOUNDS, "horizon": HORIZON}, "results/surrogate.joblib")
    np.savez("results/surrogate_eval.npz", rmse=rmse, mae=mae, p95=p95, r2=r2,
             mf_time=mf_time, surr_time=surr_time, recon=recon,
             var_explained=pca.explained_variance_ratio_.sum())

    print(f"\n--- surrogate vs held-out MODFLOW ({N_TEST} runs, {HORIZON} months) ---")
    print(f"PCA components {N_PC}, variance explained {pca.explained_variance_ratio_.sum()*100:.2f} %")
    print(f"PCA reconstruction floor   {recon:.4f} m")
    print(f"surrogate RMSE             {rmse:.4f} m")
    print(f"surrogate MAE              {mae:.4f} m   95th pct |error| {p95:.4f} m")
    print(f"R2 over all cells/months   {r2:.5f}")
    print(f"MODFLOW   {mf_time*1000:8.1f} ms per scenario")
    print(f"surrogate {surr_time*1000:8.1f} ms per scenario   speedup {mf_time/surr_time:.0f}x")
    print(f"training time {train_time:.1f}s")
