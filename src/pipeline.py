"""
Observation pipeline: generate synthetic piezometric records, then clean them.

The generator deliberately injects the faults that real piezometric networks
have - outages, duplicated timestamps, spikes, stuck sensors and impossible
values - so that the quality-control stage has something to catch. Only the
cleaned series is passed to the assimilation step.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from aquifer_model import (BOTM, N_MONTHS, PIEZO_CELLS, TOP, Scenario,
                           climate_recharge, pumping_rates, run_model,
                           steady_state_heads, true_log_k)

OBS_SIGMA = 0.05          # m, instrument noise
START = pd.Timestamp("2022-01-31")


def truth_run(ws_ss: str = "/tmp/twin_ss", ws_tr: str = "/tmp/twin_truth"):
    log_k = true_log_k()
    ss = steady_state_heads(log_k, ws_ss)
    sc = Scenario(log_k=log_k, recharge=climate_recharge(),
                  pumping=pumping_rates(), strt=ss, name="truth")
    return log_k, ss, run_model(sc, ws_tr)


def raw_observations(heads: np.ndarray, seed: int = 11) -> pd.DataFrame:
    """Sample the truth at the piezometers and corrupt it realistically."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, periods=N_MONTHS, freq="ME")
    rows = []
    for pid, (r, c) in enumerate(PIEZO_CELLS):
        series = heads[:, r, c] + rng.normal(0.0, OBS_SIGMA, N_MONTHS)
        for t in range(N_MONTHS):
            rows.append({"piezo_id": f"P{pid:02d}", "date": dates[t],
                         "head_m": series[t], "row": r, "col": c})
    df = pd.DataFrame(rows)

    n = len(df)
    # 1. sensor outages
    outage = rng.choice(n, size=int(0.03 * n), replace=False)
    df.loc[outage, "head_m"] = np.nan
    # 2. spikes
    spike = rng.choice(n, size=int(0.015 * n), replace=False)
    df.loc[spike, "head_m"] += rng.choice([-1, 1], len(spike)) * rng.uniform(0.6, 3.0, len(spike))
    # 3. one stuck sensor, five consecutive months
    stuck = df[(df.piezo_id == "P05") & (df.date >= START + pd.offsets.MonthEnd(18))].index[:5]
    df.loc[stuck, "head_m"] = df.loc[stuck[0], "head_m"]
    # 4. impossible values from a logger fault
    bad = rng.choice(n, size=6, replace=False)
    df.loc[bad, "head_m"] = rng.choice([-999.0, 0.0, 9999.0], 6)
    # 5. duplicated timestamps
    dup = df.sample(frac=0.02, random_state=3)
    df = pd.concat([df, dup], ignore_index=True)
    return df.sort_values(["piezo_id", "date"]).reset_index(drop=True)


def quality_control(df: pd.DataFrame, lo: float = BOTM, hi: float = TOP + 5.0,
                    max_gap: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean frame, QC summary). Flags are explicit, never silent.

    lo/hi are the physically plausible head bounds; they default to the
    synthetic aquifer but are passed explicitly when the same checks are run
    against a real monitoring record.
    """
    log = []
    work = df.copy()
    work["flag"] = ""

    n0 = len(work)
    work = work.drop_duplicates(subset=["piezo_id", "date"], keep="first")
    log.append(("duplicate timestamps removed", n0 - len(work)))

    missing = work.head_m.isna().sum()
    log.append(("missing values on arrival", int(missing)))

    out_of_range = ~work.head_m.between(lo, hi) & work.head_m.notna()
    work.loc[out_of_range, "flag"] = "range"
    log.append(("values outside physical range", int(out_of_range.sum())))
    work.loc[out_of_range, "head_m"] = np.nan

    # robust spike detection on first differences, per piezometer
    n_spike = 0
    for pid, g in work.groupby("piezo_id"):
        d = g.head_m.diff()
        mad = (d - d.median()).abs().median()
        if not np.isfinite(mad) or mad == 0:
            continue
        z = 0.6745 * (d - d.median()).abs() / mad
        hit = g.index[(z > 6.0).fillna(False)]
        work.loc[hit, "flag"] = "spike"
        work.loc[hit, "head_m"] = np.nan
        n_spike += len(hit)
    log.append(("spikes removed (MAD z > 6)", n_spike))

    # stuck sensor: three or more identical consecutive readings
    n_flat = 0
    for pid, g in work.groupby("piezo_id"):
        same = g.head_m.diff().abs() < 1e-9
        run = same.groupby((~same).cumsum()).cumsum()
        hit = g.index[run >= 2]
        work.loc[hit, "flag"] = "flatline"
        work.loc[hit, "head_m"] = np.nan
        n_flat += len(hit)
    log.append(("flatlined readings removed", n_flat))

    # fill gaps of a single month only; longer gaps stay missing
    filled = 0
    out = []
    for pid, g in work.groupby("piezo_id"):
        g = g.sort_values("date").copy()
        before = g.head_m.isna().sum()
        g["head_m"] = g.head_m.interpolate(limit=max_gap, limit_area="inside")
        filled += before - g.head_m.isna().sum()
        out.append(g)
    work = pd.concat(out, ignore_index=True)
    log.append((f"gaps of <= {max_gap} step(s) interpolated", int(filled)))
    log.append(("usable observations retained", int(work.head_m.notna().sum())))

    summary = pd.DataFrame(log, columns=["check", "count"])
    return work, summary


if __name__ == "__main__":
    log_k, ss, heads = truth_run()
    np.save("results/truth_heads.npy", heads)
    np.save("results/truth_logk.npy", log_k)
    np.save("results/steady_heads.npy", ss)

    raw = raw_observations(heads)
    clean, summary = quality_control(raw)
    raw.to_csv("data/piezometers_raw.csv", index=False)
    clean.to_csv("data/piezometers_clean.csv", index=False)
    summary.to_csv("results/qc_summary.csv", index=False)

    print(summary.to_string(index=False))
    print(f"\nraw rows {len(raw)}  clean rows {len(clean)}")
    pz = [heads[:, r, c] for r, c in PIEZO_CELLS]
    rng_m = [p.max() - p.min() for p in pz]
    print(f"piezometer head range over 48 months: "
          f"min {min(rng_m):.2f} m, max {max(rng_m):.2f} m, mean {np.mean(rng_m):.2f} m")
