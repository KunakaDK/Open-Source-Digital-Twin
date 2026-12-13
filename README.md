# Aquifer digital twin — MODFLOW 6 core, ensemble Kalman filter, ML surrogate

A working prototype of the pieces a groundwater digital twin needs: a physical
model, a monitoring feed that is cleaned before it is trusted, sequential
assimilation of that feed into the model, a machine-learning surrogate fast
enough for interactive use, and a dashboard that shows state, forecast and
uncertainty.

**The aquifer is synthetic, on purpose.** A 20 × 20 km semi-arid plain was
invented so that the truth is known and every claim below can be checked
against it. With a known truth you can measure whether assimilation actually
helps, which is impossible to do honestly on a real aquifer.

The obvious objection to that is fair: quality control that only ever meets
faults you injected yourself has not been tested. So section 5 points the same
code at a **real** record — 55 years of observations from a Dutch monitoring
well, four real abstraction series and real precipitation and evaporation —
and reports what it finds there.

---

## Architecture

```
  piezometers        climate          abstraction
  (monthly head)     (recharge)       (well rates)
        |                |                 |
        v                v                 v
  +-----------------------------------------------+
  |  pipeline.py   ingest -> QC -> clean series    |
  |  duplicates, range, spikes, flatlines, gaps    |
  +-----------------------------------------------+
                         |
                         v
  +-----------------------------------------------+
  |  assimilate.py   ensemble Kalman filter        |
  |  50 members x 48 monthly steps                 |
  |  state: 1600 heads + log-K offset + recharge   |
  +--------------------+--------------------------+
          |                              |
          v                              v
  +---------------------+     +--------------------------+
  |  aquifer_model.py   |     |  surrogate.py            |
  |  MODFLOW 6 / FloPy  |---->|  PCA + MLP, 1240x faster |
  |  physical core      |     |  trained on MODFLOW runs |
  +---------------------+     +--------------------------+
                         |
                         v
  +-----------------------------------------------+
  |  dashboard.py   state, forecast, uncertainty,  |
  |  management scenarios (Streamlit)              |
  +-----------------------------------------------+
```

## The aquifer

Single-layer unconfined aquifer, 40 × 40 cells of 500 m, solved with MODFLOW 6
under the Newton formulation. Mountain-front recharge holds the eastern
boundary at 392 m, a discharge zone holds the west at 380 m. Hydraulic
conductivity is a correlated lognormal field averaging about 5 m/d. Monthly
recharge follows a semi-arid, winter-weighted series with a two-year drought in
years 3 and 4. Eight irrigation wells abstract roughly 24 000 m³/d, growing
6 % a year. Twelve piezometers are monitored monthly for four years.

![setup](figures/fig1_setup.png)

## 1. Observation pipeline and quality control

Synthetic piezometric records are deliberately corrupted the way real networks
are, then cleaned. Nothing is silently repaired: every rejected value is
flagged with a reason.

| check | count |
|---|---|
| duplicate timestamps removed | 12 |
| missing values on arrival | 16 |
| values outside physical range | 6 |
| spikes removed (MAD z > 6) | 13 |
| flatlined readings removed | 3 |
| single-month gaps interpolated | 27 |
| **usable observations retained** | **565** of 576 |

![quality control](figures/fig2_quality_control.png)

## 2. Data assimilation

An ensemble Kalman filter with 50 members runs 48 monthly cycles. Each member
has its own hydraulic-conductivity field plus two estimated parameters, a
global log-K offset and a recharge multiplier. Head updates are localised with
a Gaspari–Cohn taper of 5 km; parameter updates are damped, which is what keeps
the joint state–parameter filter from running away.

**Nine piezometers are assimilated. Three are withheld completely** and exist
only to answer the question that matters: does the twin improve where it was
never told the answer?

| head RMSE vs truth, 48 months | open loop | EnKF | reduction |
|---|---|---|---|
| domain-wide (1600 cells) | 2.691 m | **1.167 m** | 57 % |
| 9 assimilated piezometers | 3.458 m | **0.492 m** | 86 % |
| **3 withheld piezometers** | 3.400 m | **0.829 m** | **76 %** |

Ensemble spread stays healthy (0.43 → 0.58 m) rather than collapsing. The
recharge multiplier converges to 1.235 against a true value of 1.000, and the
log-K offset to −0.047 against a true 0.000.

![withheld piezometers](figures/fig3_withheld_piezometers.png)
![rmse](figures/fig4_rmse.png)

## 3. Machine-learning surrogate

A 24-month MODFLOW scenario takes 392 ms, too slow for a slider a manager
drags. A PCA + MLP surrogate learns the map from three scenario parameters
(recharge multiplier, abstraction multiplier, log-K offset) to 24 monthly head
fields, trained on 400 MODFLOW runs and tested on 100 it never saw.

| metric | value |
|---|---|
| RMSE vs held-out MODFLOW | 0.016 m |
| MAE / 95th percentile error | 0.006 m / 0.020 m |
| R² over all cells and months | 0.99999 |
| MODFLOW per scenario | 392 ms |
| surrogate per scenario | 0.3 ms |
| **speedup** | **1240 ×** |

![surrogate](figures/fig5_surrogate.png)

That speed is what makes uncertainty cheap: the dashboard draws its forecast
band from hundreds of surrogate calls that would otherwise be minutes of
MODFLOW.

![scenarios](figures/fig6_scenarios.png)

## 4. The same pipeline on a real record

Everything above is synthetic. To test the parts that can be tested against
reality, the quality-control stage and an honest train–test split were run on a
real case: one monitoring well observed from 1960 to 2015, the four abstraction
wells that draw on it, and the precipitation and evaporation over it. The data
is the `multiple_wells` example shipped with
[pastas](https://github.com/pastas/pastas) (MIT; case study by R. C. Calje,
D. A. Brakenhoff and R. A. Collenteur, Artesia Water). It is downloaded at run
time, not redistributed here.

**What the checks found in a record nobody tampered with.** 2,846 readings, with
the sampling interval running from 1 day to 263 days — the series changes
frequency partway through and is not regular. The same code flagged 11 spikes
and 16 flatlined readings, and interpolated 27 short gaps. Flagged values are
replaced rather than deleted, so the record keeps its length.

![real record](figures/fig7_real_record.png)

**How much of the head a model can explain from forcing alone.** Monthly head
regressed on precipitation, evaporation and total abstraction, with
exponentially weighted histories at 3, 12, 36 and 120 months for aquifer
memory. Lagged head is deliberately excluded: including it would predict the
series from itself.

| model | chronological hold-out RMSE | chronological R² | shuffled 5-fold R² | optimism |
|---|---|---|---|---|
| Gradient boosting | **0.365 m** | **0.380** | 0.937 | +0.558 |
| Random forest | 0.383 m | 0.316 | 0.926 | +0.610 |
| Ridge | 0.774 m | −1.789 | 0.725 | +2.514 |
| Mean of training period | 0.670 m | −1.088 | — | — |

The last column is the point. A shuffled split would have reported R² = 0.94.
Trained on 1970–1999 and tested on 2000–2015, the same model scores 0.38.
Neighbouring months are not independent, so shuffling leaks the answer across
the split; the honest figure is the chronological one, and it is the one quoted
here. Ridge does worse than predicting the training mean, which only shows up
once the split is done properly.

## 5. Dashboard

`streamlit run src/dashboard.py` gives three views: the assimilated head field
with its per-cell uncertainty, the monitoring network with observed against
assimilated series and the QC log, and management scenarios with forecast
bands.

## Getting started

Open the folder in VS Code, then create an environment and install everything.

**macOS / Linux**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
get-modflow :python          # MODFLOW 6 into the venv, tested with 6.9
```

**Windows (PowerShell)**
```powershell
py -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
get-modflow :python
```

`get-modflow` ships with FloPy and puts `mf6` beside the interpreter, so the
code finds it on PATH. If you install it elsewhere, set `MF6_EXE` to its full
path instead.

In VS Code press **Ctrl/Cmd+Shift+P → Python: Select Interpreter** and pick
`.venv`. The bundled `.vscode/launch.json` then gives you one run
configuration per stage in the Run and Debug panel, plus the dashboard.

From a terminal:
```bash
python run_all.py                 # every stage in order, ~10 minutes
streamlit run src/dashboard.py    # the dashboard, at localhost:8501
```

Every number in this README comes from `run_all.py`; seeds are fixed, so a
rerun reproduces them exactly. The real-record stage downloads its data on
first run and needs an internet connection.

## Limitations

These matter more than the results, so they are stated plainly.

- **The twin itself is synthetic.** The MODFLOW model, the assimilation and the
  surrogate are all exercised against an invented aquifer; only the quality
  control and the train–test discipline of section 4 have met real data, and
  that was a single well in a temperate Dutch setting, not a semi-arid
  Moroccan one.
- **The real-data model is not the twin.** Section 4 is a statistical model of
  one well, not a physically based twin with assimilation. The two halves have
  not been joined.
- **The setting is favourable.** Truth and ensemble are drawn from the same
  geostatistical model, so the filter faces parameter error but not structural
  error. Real aquifers punish model structure far harder than this.
- **The surrogate's accuracy is not a general claim.** Three smooth scalar
  inputs make the response surface easy. A spatially distributed
  parameterisation would be a much harder learning problem.
- **Physics is deliberately simple.** One layer, no unsaturated zone, no
  stream–aquifer exchange beyond fixed heads, no transport, no density effects.
- **Parameter estimation is two global scalars**, not a spatial field. Pilot
  points or a Karhunen–Loève parameterisation would be the honest next step.
- **No remote sensing yet.** GRACE storage anomalies, ERA5-Land forcing and
  InSAR subsidence are the obvious next inputs and none of them are wired in.
- No inflation scheme was tested, and the localisation radius was set by
  judgement rather than tuned.

## Files

| file | what it does |
|---|---|
| `src/aquifer_model.py` | MODFLOW 6 model construction and execution through FloPy |
| `src/pipeline.py` | synthetic observation generation, quality control |
| `src/assimilate.py` | localised ensemble Kalman filter, open-loop comparison |
| `src/surrogate.py` | PCA + MLP surrogate, benchmarked against held-out MODFLOW |
| `src/real_data.py` | the same QC and an honest temporal split on a real 55-year record |
| `src/figures.py` | figures 1–6 |
| `src/figures_real.py` | figure 7, the real record |
| `src/dashboard.py` | Streamlit dashboard |

Built with MODFLOW 6, FloPy, NumPy, pandas, scikit-learn and Streamlit.
