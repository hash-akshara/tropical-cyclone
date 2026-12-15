# Tropical Cyclone AI and Live Cyclone Map

A lightweight, CPU-friendly machine-learning system for tropical cyclones. It was built first for the **Indian Ocean** (North Indian: Bay of Bengal and Arabian Sea; South Indian) and later retrained on **every basin**. From a storm's best-track history, ERA5 reanalysis fields and geostationary satellite infrared imagery, it produces:

1. **Track and intensity forecasts** at +6, +12 and +24 h, with 10th / 50th / 90th percentile ranges calibrated by conformalized quantile regression (CQR).
2. **Rapid-intensification (RI) probability** (at least 30 kt in 24 h), isotonic-calibrated.
3. **Satellite intensity estimates** from a small CNN on 96x96 IR crops and a CNN + ERA5 fusion network (3-seed ensembles).
4. **Life-cycle phase** classification (4 stages).
5. **Recurring-pattern clusters** of storm life cycles (scale-free k-means, k = 2 and 3), with a classifier that predicts the cluster 48 h after genesis.
6. **Rule-based alerts**: L1 Watch (calibrated RI probability above a threshold), L2 Warning (+24 h q90 wind at least 64 kt), L3 Urgent (L1 and L2).

These run in three front ends: a Streamlit warning dashboard on held-out Indian Ocean test storms, a live world map of currently active storms, and an animated landing page.

> **Research project, not an official forecast.** Use the outputs of your national meteorological service or RSMC for any real decision.

---

## Data

| Source | What it gives | Used for |
|---|---|---|
| [IBTrACS v04r01](https://www.ncei.noaa.gov/products/international-best-track-archive) (`ibtracs.since1980.list.v04r01.csv`) | Best-track positions, winds, basins, 1980 onward | Labels and history features |
| SETCD archives (`SETCD/<year>.zip`, ~138 GB) | Per-fix `ERA5_data.npy` (69 x 80 x 80) and `GRIDSAT_data.npy` (3 x 286 x 286: IR, WV, IR2) | ERA5 features and IR crops for training |
| IBTrACS ACTIVE + JTWC / NHC ATCF b-decks | Current storm positions | Live map |
| NOAA GFS and GMGSI on AWS Open Data | Near-real-time atmosphere and global IR mosaic | Live substitutes for ERA5 and GridSat |

Neither raw dataset is in this repo (see `.gitignore`). The SETCD zips are read directly in memory with `zipfile`, never unpacked, because the project was built on a laptop with about 3 GB of free disk. The Indian Ocean modelling set is 967 storms (282 NI, 685 SI) and 30,103 timestamps. The global set is 3,981 storms across NI, SI, WP, EP, NA and SP (the 2 South Atlantic storms are folded into SP).

All train / validation / test splits are **by storm (SID), never by timestamp**, so no storm leaks between sets.

## Models

All tabular models are scikit-learn `HistGradientBoosting` models; the intensity networks are small PyTorch models.

| Model | Inputs | Files |
|---|---|---|
| M3 history-only forecast | 18 track / wind history features (24 in the global version, with basin one-hot) | `forecast_m3_hist_*` |
| M4 history + ERA5 forecast | History + 15 ERA5 features (shear, steering flow, 700 hPa moisture, MSLP, warm core, 850 hPa vorticity, ...) | `forecast_m4_era5_*` |
| CQR quantile ranges | Same as M4, q10 / q50 / q90, widened by conformal deltas | `cqr_reg_*`, `cqr_deltas.json` |
| RI classifier | History + ERA5, plus a "noisy" version trained on satellite-estimated winds | `ri_classifier_*`, `ri_isotonic_calibrator_*` |
| Satellite intensity | IR crop (CNN), IR crop + ERA5 (Fusion), ERA5 only | `intensity_*` |
| Life-cycle phase | M2 history-only, M4 history + ERA5 + IR stats | `phase_classifier_*` |
| Clusters | 17 scale-free life-cycle features; 48 h classifier | `cluster_*` |

Frozen artifacts live in:

- `outputs/frozen/`: Indian Ocean models (Phase 10a). Hashes and the pre-registered test protocol are in [`FREEZE_MANIFEST.md`](FREEZE_MANIFEST.md), including a post-freeze errata section.
- `outputs/frozen_v2/`: phase classifiers refitted with a corrected feature join (`refit_phase_m4_v2.py`).
- `outputs/frozen_global/`: all-basin models (Phase 12). See [`FREEZE_MANIFEST_GLOBAL.md`](FREEZE_MANIFEST_GLOBAL.md). Clusters were not refrozen and stay in `outputs/frozen/`.

## Results

### Held-out test storms

146 Indian Ocean storms that were never used for training or model choices (mean errors):

| Horizon | Track error | Constant velocity | Skill | Wind MAE | Persistence | Skill | Wind 80% range coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| +6 h | 30.8 km | 34.1 km | 9.7% | 3.0 kt | 3.6 kt | 16.5% | 80.1% |
| +12 h | 63.1 km | 74.7 km | 15.6% | 5.0 kt | 7.0 kt | 27.7% | 78.1% |
| +24 h | 139.6 km | 172.4 km | 19.0% | 8.4 kt | 12.9 kt | 34.6% | 78.4% |

Reproduce it from the committed predictions with `python score_dashboard_test.py`. It loads no models and refits nothing.

### Validation and other basins

The Indian Ocean test split was scored exactly once (Phase 10, locked 2026-10-21, see `FINAL_TEST_RUN_DONE.lock`); that run printed its metrics to the console. The numbers below come from the Phase 11 cross-basin report, [`outputs/cross_basin/report.md`](outputs/cross_basin/report.md): the Indian-Ocean-trained models scored on Indian Ocean **validation** storms and on every other basin, with no refitting.

Indian Ocean validation (145 storms):

| Horizon | Track error M4 | Constant velocity | Skill | Wind MAE | Persistence | Wind 80% range coverage |
|---|---:|---:|---:|---:|---:|---:|
| +6 h | 27.4 km | 29.3 km | 6.6% | 2.8 kt | 3.5 kt | 82.4% |
| +12 h | 57.6 km | 66.2 km | 13.0% | 4.8 kt | 6.6 kt | 80.9% |
| +24 h | 130.2 km | 158.8 km | 18.0% | 8.2 kt | 12.2 kt | 81.5% |

- RI at +24 h: ROC-AUC 0.865, PR-AUC 0.275 (base rate 5.5%).
- Satellite intensity: Fusion MAE 8.6 kt, CNN 9.9 kt, ERA5-only 11.7 kt.
- Life-cycle phase (M4): 83.5% accuracy, macro-F1 0.813.

On other basins the Indian Ocean models were clearly weaker, for example +24 h track skill of +5.0% in WP, -7.2% in EP and -15.3% in NA against constant velocity. That result motivated the Phase 12 global retrain. Validation was used for some model choices, so these figures are mildly optimistic. The global models' locked test report is written to `outputs/global/`, which is not committed.

## Setup

Python 3.14 was used (macOS, Apple Silicon, CPU only; MPS was checked with `verify_torch_mps.py`).

```bash
python3 -m venv venv-torch
source venv-torch/bin/activate
pip install -r requirements-torch.txt
```

`requirements-torch.txt` covers the models, dashboard and live map (torch, scikit-learn, streamlit, folium, cfgrib / eccodes, xarray, netCDF4). `requirements-phase1-6.txt` is the older environment used for the early data phases.

## Usage

### Warning dashboard (works from a fresh clone)

```bash
pip install -r requirements.txt   # dashboard only, no torch needed
./run_dashboard.sh          # or: streamlit run app.py
```

Opens on <http://localhost:8501>. It reads the precomputed test-split files `outputs/dashboard_test_storms.parquet` and `outputs/dashboard_test_crops.parquet`, which are committed, and shows the satellite intensity estimate, life-cycle phase, cluster, alert level and +6 / +12 / +24 h forecast cones for each test storm. Regenerating those files needs the full cache and raw data: `python generate_dashboard_dataset.py`.

### Live cyclone map

```bash
python live_map.py                      # every active storm in the world
python live_map.py --indian-only        # only the NI / SI basins
python live_map.py --ibtracs-csv FILE   # use a local IBTrACS ACTIVE csv
```

It writes `outputs/live/map.html` (self-contained Leaflet map), `outputs/live/latest.json` and, if `landing/landing.html` exists, `outputs/live/index.html` (the landing page linking into the map). Each storm shows its forecast cone, an 80% wind range table, RI probability and alert level, labelled with its basin's measured skill from Phase 11 (`outputs/cross_basin/basin_skill.json`); basins where skill is weaker than the Indian Ocean get a dashed amber ring.

In this repo the live pipeline runs the Indian Ocean models in `outputs/frozen/` (phase classifier from `outputs/frozen_v2/` when present). Because GFS draws storms stronger than ERA5, the Fusion wind runs about 4-5 kt high live; the pipeline applies a small linear correction (fitted on 2023+ storms) when `outputs/calibration/satellite_intensity_calibration.json` exists. The committed copy sits at `outputs/satellite_intensity_calibration.json`, so move it there to enable the correction. The `outputs/frozen_global/` models are not wired into the live map in this version.

To run a single storm:

```bash
python live_fetch_one_storm.py                      # most recently updated NI/SI storm
python live_fetch_one_storm.py --sid 2026305N12088  # a specific IBTrACS SID
python live_fetch_one_storm.py --all-basins
python live_fetch_one_storm.py --lat 14.5 --lon 88.0 --time "2026-11-08 00:00" --wind 45
```

GFS and GMGSI are not the training data (different model, 8-bit IR), so treat live outputs as indicative until the models are checked on those sources.

### Landing page

`landing.html` (a copy is in `landing/landing.html`) is a self-contained animated introduction to the project. Open it in a browser.

### Rebuilding from raw data

Each phase script is single-purpose and was run in order after the previous phase's output was reviewed. They expect `SETCD/` and the IBTrACS CSV in the project root, and write only to `outputs/`.

| Phase | Scripts | Purpose |
|---|---|---|
| 1-2 | `phase1_index_setcd.py`, `phase2_label_alignment.py` | Index SETCD zips, align to IBTrACS |
| 3 | `phase3a_*`, `phase3b_*` | Integrity checks, intensity labels, life-cycle phases, forecast targets |
| 4 | `phase4a_cleanup_and_split.py`, `phase4b_*` | Cleanup and storm-stratified split |
| 5 | `phase5a_design_checks.py`, `phase5b_cache_dry_run.py`, `phase5b_cache_pipeline.py` | Cache ERA5 features and IR / WV crops to `outputs/cache/` |
| 6 | `phase6a`-`phase6d` | Forecast baselines, quantiles, CQR and RI calibration |
| 7 | `phase7b`-`phase7d` | IR CNN and fusion intensity models |
| 8 | `phase8_*`, `phase8b_*`, `phase8c_*` | Life-cycle phase and scale-free clusters |
| 9 | `phase9_*`, `phase9b_*` | Alert rules, real-time stress test with noisy inputs |
| 10 | `phase10a_freeze_models.py`, `phase10_final_eval.py` | Freeze and one-time locked test evaluation |
| 11 | `phase11_cross_basin_eval.py` | Score frozen models on all other basins |
| 12 | `phase12a`-`phase12f`, `phase12_final_eval.py` | Global table, crops, retrain, freeze, validation and test report |

The final evaluations are guarded: they need an approval file (`FINAL_TEST_RUN_APPROVED.txt`, or `outputs/global/FINAL_TEST_RUN_GLOBAL_APPROVED.txt`), verify the frozen hashes, and refuse to run again once the lock file exists. `safe_move_setcd.py` is retired; do not run it.

## Repository layout

```
app.py                      Streamlit warning dashboard
run_dashboard.sh            Dashboard launcher
generate_dashboard_dataset.py
live_fetch_one_storm.py     Live pipeline for one storm (GFS + GMGSI + b-decks)
live_map.py                 Live world map for all active storms
landing.html, landing/      Animated landing page
phase*.py                   Data, training and evaluation pipeline (phases 1-12)
assets/                     Basemap GeoJSON for the maps
outputs/
  frozen/, frozen_v2/       Indian Ocean frozen models
  frozen_global/            All-basin frozen models
  cross_basin/              Phase 11 report, basin skill, predictions
  live/                     Latest live map, JSON and per-storm snapshots
  dashboard_test_*.parquet  Dashboard data
  phase*_summary.json       Per-phase summaries
FREEZE_MANIFEST.md          Indian Ocean freeze, hashes, protocol, errata
FREEZE_MANIFEST_GLOBAL.md   Global freeze
PROJECT_CONTEXT.md          Scope, data verification and engineering rules
```

## Known limitations

- Training data ends with the 2022 season, and five seasons have no SETCD archive (1994, 1995, 2009, 2010, 2018).
- The intensity networks' saved epoch was chosen on validation MAE, so validation intensity scores are optimistic.
- The original `phase_classifier_m4_full.joblib` in `outputs/frozen/` had a feature-join bug; `outputs/frozen_v2/` holds the corrected refit. See `FREEZE_MANIFEST.md` section 6.
- Forecasts stop at +24 h, and there is no genesis (formation) forecast yet.
**[Open the live demo](https://hash-akshara.github.io/tropical-cyclone/outputs/live/index.html)**
