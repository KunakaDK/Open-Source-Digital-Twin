"""
MODFLOW 6 model of a synthetic semi-arid alluvial aquifer.

Physical setting (synthetic, loosely modelled on a Moroccan plain aquifer):
  - 20 km x 20 km single-layer unconfined aquifer, 500 m cells (40 x 40).
  - Mountain-front recharge on the east boundary, discharge zone on the west.
  - Heterogeneous hydraulic conductivity (correlated lognormal field).
  - Monthly recharge from a semi-arid climate series with a multi-year drought.
  - Eight irrigation abstraction wells with pumping that grows each year.

No real field data is used. The point is the architecture and the methods.
"""
from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass, field

import flopy
import numpy as np
from scipy.ndimage import gaussian_filter

def mf6_path() -> str:
    """Locate the MODFLOW 6 executable.

    Order: the MF6_EXE environment variable, then PATH (which is where
    `get-modflow :python` puts it inside an active virtual environment), then a
    couple of common folders. Raises with the install command if nothing works.
    """
    env = os.environ.get("MF6_EXE")
    if env:
        return env
    found = shutil.which("mf6")
    if found:
        return found
    for name in ("mf6", "mf6.exe"):
        for folder in ("~/bin", "~/.local/bin", "~/.local/share/flopy/bin"):
            cand = os.path.join(os.path.expanduser(folder), name)
            if os.path.exists(cand):
                return cand
    raise FileNotFoundError(
        "MODFLOW 6 executable not found.\n"
        "With your virtual environment active, run:  get-modflow :python\n"
        "Or install it anywhere and set the MF6_EXE environment variable to its path."
    )

NROW, NCOL = 40, 40
DELR = DELC = 500.0           # m
TOP, BOTM = 410.0, 300.0      # m a.s.l.
SY, SS = 0.12, 1.0e-5
H_EAST, H_WEST = 392.0, 380.0  # m, constant-head boundaries
N_MONTHS = 48
DAYS_PER_MONTH = 30.44

# Eight abstraction wells in the irrigated centre of the plain.
WELL_CELLS = [(12, 14), (14, 22), (18, 12), (19, 25),
              (22, 18), (24, 27), (27, 15), (29, 22)]
WELL_BASE_RATE = [-2250.0, -3500.0, -1750.0, -4500.0,
                  -2750.0, -4000.0, -2000.0, -3000.0]   # m3/d, year 1
PUMPING_GROWTH = 0.06        # +6 % per year, overexploitation trend

# Twelve piezometers. The last three are never assimilated; they are the
# independent check on whether assimilation actually helps.
PIEZO_CELLS = [(8, 10), (10, 28), (15, 18), (17, 33), (20, 8), (21, 21),
               (25, 30), (28, 11), (31, 24), (13, 24), (23, 14), (30, 17)]
N_ASSIMILATED = 9


def true_log_k(seed: int = 20261202) -> np.ndarray:
    """Correlated lognormal hydraulic conductivity field, log10(K) in m/d."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((NROW, NCOL))
    smooth = gaussian_filter(noise, sigma=4.0, mode="reflect")
    smooth /= smooth.std()
    # mean K ~ 5 m/d, roughly one order of magnitude of spread
    return 0.7 + 0.35 * smooth


def climate_recharge(seed: int = 7) -> np.ndarray:
    """Monthly recharge rate (m/d) for N_MONTHS: winter-weighted, with drought."""
    rng = np.random.default_rng(seed)
    months = np.arange(N_MONTHS)
    season = 0.5 * (1.0 + np.cos(2.0 * np.pi * (months % 12) / 12.0)) ** 2
    annual_factor = np.repeat([1.15, 0.95, 0.45, 0.35], 12)[:N_MONTHS]  # drought in yrs 3-4
    noise = np.clip(rng.lognormal(0.0, 0.35, N_MONTHS), 0.3, 2.5)
    # ~30 mm/yr mean recharge in the wet years, semi-arid
    base = 30.0 / 1000.0 / 365.0
    return np.clip(base * season * annual_factor * noise, 0.0, None)


def pumping_rates() -> np.ndarray:
    """(N_MONTHS, n_wells) abstraction in m3/d. Summer-weighted, growing yearly."""
    months = np.arange(N_MONTHS)
    # irrigation peaks in summer
    season = 0.45 + 1.1 * (0.5 * (1.0 - np.cos(2.0 * np.pi * ((months + 6) % 12) / 12.0)))
    growth = (1.0 + PUMPING_GROWTH) ** (months // 12)
    return np.outer(season * growth, np.array(WELL_BASE_RATE))


@dataclass
class Scenario:
    """Everything that distinguishes one model run from another."""
    log_k: np.ndarray
    recharge: np.ndarray                   # (n_periods,) m/d
    pumping: np.ndarray                    # (n_periods, n_wells) m3/d
    strt: np.ndarray | None = None         # starting heads, (NROW, NCOL)
    steady_first: bool = False
    name: str = "run"
    perioddata: list = field(default_factory=list)


def build_model(sc: Scenario, ws: str) -> flopy.mf6.MFSimulation:
    if os.path.isdir(ws):
        shutil.rmtree(ws)
    os.makedirs(ws, exist_ok=True)

    nper = len(sc.recharge)
    sim = flopy.mf6.MFSimulation(sim_name=sc.name, sim_ws=ws,
                                 exe_name=mf6_path(), version="mf6")

    perioddata = []
    sstate = {}
    for p in range(nper):
        if sc.steady_first and p == 0:
            perioddata.append((1.0, 1, 1.0))
            sstate[p] = True
        else:
            perioddata.append((DAYS_PER_MONTH, 3, 1.0))
            sstate[p] = False
    flopy.mf6.ModflowTdis(sim, nper=nper, perioddata=perioddata, time_units="days")
    ims = flopy.mf6.ModflowIms(sim, complexity="MODERATE", outer_maximum=80,
                         inner_maximum=120, outer_dvclose=1e-5, inner_dvclose=1e-6,
                         linear_acceleration="BICGSTAB", print_option="NONE")

    gwf = flopy.mf6.ModflowGwf(sim, modelname=sc.name, save_flows=False, newtonoptions="NEWTON")
    flopy.mf6.ModflowGwfdis(gwf, nlay=1, nrow=NROW, ncol=NCOL, delr=DELR, delc=DELC,
                            top=TOP, botm=BOTM, length_units="meters")

    strt = sc.strt if sc.strt is not None else np.full((NROW, NCOL), 0.5 * (H_EAST + H_WEST))
    flopy.mf6.ModflowGwfic(gwf, strt=strt.reshape(1, NROW, NCOL))
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=1, k=(10.0 ** sc.log_k).reshape(1, NROW, NCOL))
    flopy.mf6.ModflowGwfsto(gwf, iconvert=1, sy=SY, ss=SS, steady_state=sstate,
                            transient={p: not v for p, v in sstate.items()})

    chd = [[(0, r, 0), H_WEST] for r in range(NROW)] + \
          [[(0, r, NCOL - 1), H_EAST] for r in range(NROW)]
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data={0: chd})

    rch = {p: sc.recharge[p] for p in range(nper)}
    flopy.mf6.ModflowGwfrcha(gwf, recharge=rch)

    wel = {}
    for p in range(nper):
        wel[p] = [[(0, r, c), float(sc.pumping[p, i])]
                  for i, (r, c) in enumerate(WELL_CELLS)]
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data=wel)

    sim.register_ims_package(ims, [gwf.name])
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord=f"{sc.name}.hds",
                           saverecord=[("HEAD", "LAST")])
    return sim


def run_model(sc: Scenario, ws: str) -> np.ndarray:
    """Run and return heads with shape (n_periods, NROW, NCOL)."""
    sim = build_model(sc, ws)
    sim.write_simulation(silent=True)
    ok, _ = sim.run_simulation(silent=True)
    if not ok:
        raise RuntimeError(f"MODFLOW failed in {ws}")
    hds = flopy.utils.HeadFile(os.path.join(ws, f"{sc.name}.hds"))
    return hds.get_alldata()[:, 0, :, :]


def steady_state_heads(log_k: np.ndarray, ws: str) -> np.ndarray:
    """Pre-development steady state: mean recharge, no pumping."""
    rch = np.array([float(climate_recharge()[:12].mean())])
    sc = Scenario(log_k=log_k, recharge=rch,
                  pumping=np.zeros((1, len(WELL_CELLS))),
                  steady_first=True, name="ss")
    return run_model(sc, ws)[0]


if __name__ == "__main__":
    t0 = time.time()
    lk = true_log_k()
    ss = steady_state_heads(lk, "/tmp/twin_ss")
    print(f"steady state in {time.time()-t0:.2f}s  "
          f"head range {ss.min():.2f} - {ss.max():.2f} m")
    t1 = time.time()
    sc = Scenario(log_k=lk, recharge=climate_recharge(), pumping=pumping_rates(),
                  strt=ss, name="truth")
    h = run_model(sc, "/tmp/twin_truth")
    print(f"48-month transient in {time.time()-t1:.2f}s  shape {h.shape}")
    print(f"mean head start {h[0].mean():.2f} m  end {h[-1].mean():.2f} m  "
          f"depletion {h[0].mean()-h[-1].mean():.2f} m")
