# Project Context: Indian Ocean Tropical Cyclone AI System

## 1. Project Overview & Scope
This project develops an end-to-end, lightweight AI system for tropical cyclones (TCs) occurring in the **Indian Ocean** basin (North Indian Ocean: Bay of Bengal and Arabian Sea; South Indian Ocean). 

The system delivers five core capabilities:
1. **Life-Cycle Stage Identification**: Classifying storm development stages (e.g., genesis, intensification, mature, decaying, extratropical transition).
2. **Intensity & Structural Classification**: Assessing current intensity (wind speed / pressure category) and structural characteristics (e.g., core organization, eye formation, asymmetry).
3. **Multi-Horizon Track & Intensity Forecasting**: Forecasting position ($\Delta\text{lat}, \Delta\text{lon}$) and maximum sustained wind speed at $+6$, $+12$, and $+24$ hours with probabilistic low, median, and high bounds (10th, 50th, and 90th quantiles).
4. **Recurring-Pattern Clustering**: Clustering spatio-temporal trajectories and structural characteristics to identify historical storm analogs.
5. **Rule-Based Operational Alert System**: Raising automated alerts for critical operational thresholds (e.g., Rapid Intensification [$\ge 30\text{ kts} / 24\text{h}$], impending landfall proximity, gale wind expansion).

---

## 2. Data Verification & Ground-Truth Architecture
*Verified directly on disk on 2026-10-15; no assumptions made.*

### 2.1 Satellite & Reanalysis Data (`SETCD/`)
- **Physical Location**: `~/Downloads/SETCD` (`/Users/aksharapaladugu/Downloads/SETCD`), completely outside iCloud Drive / Documents / Desktop syncing.
- **Workspace Symlink**: `/Users/aksharapaladugu/Downloads/heping/SETCD` -> `/Users/aksharapaladugu/Downloads/SETCD` (or direct resolution, completely outside iCloud sync).
- **Container Format**: The `SETCD/` folder contains **38 annual `.zip` archives** (`1980.zip` through `2021_0.zip`, `2022_0 copy.zip`), consuming approximately **138 GB** of compressed storage. Five seasons have no archive at all (1994, 1995, 2009, 2010, 2018), and `2022_0 copy.zip` is partial (312 rows, ~37% of 2022 storms).
- **Internal Archive Layout**: Inside each `.zip` file, data is arranged in the expected hierarchy:
  ```text
  SETCD/<year>.zip
    └── <SID>/                     # Storm Identifier (e.g., 1979357S10095)
         └── <YYYY-MM-DD HH_MM_SS>/ # Timestamp folder (e.g., 1980-01-01 00_00_00)
              ├── ERA5_data.npy    # Reanalysis atmospheric fields
              └── GRIDSAT_data.npy # Geostationary satellite infrared/visible fields
  ```
- **Verified Array Shapes & Types**:
  - `ERA5_data.npy`: Shape `(69, 80, 80)`, dtype `float32` (~1.76 MB per timestamp). Multi-level atmospheric fields (geopotential height, temperature, humidity, wind components at various pressure levels).
  - `GRIDSAT_data.npy`: Shape `(3, 286, 286)`, dtype `float32` (~981 KB per timestamp). Tri-channel satellite imagery (infrared window, water vapor, visible/IR2). *Note: Archives are named by SI season, so `1980.zip` also holds late-1979 storms. GRIDSAT is not usable for all of 1980.zip (IR 100% missing) and is patchy in 1981.zip (IR 41%, WV 99% missing); see `outputs/phase5b_full_cache_summary.json`.*

### 2.2 Ground-Truth Labels (`ibtracs.since1980.list.v04r01.csv`)
- **File Details**: 137.4 MB, 174 columns, tracking tropical cyclones globally from 1980 through 2026.
- **Header Parsing**:
  - Row 0: Column names (`SID`, `SEASON`, `BASIN`, `SUBBASIN`, `NAME`, `ISO_TIME`, `NATURE`, `LAT`, `LON`, `WMO_WIND`, `WMO_PRES`, agency records).
  - Row 1: Measurement units (`degrees_north`, `kts`, `mb`, etc.). *Must be skipped (`skiprows=[1]`) during programmatic ingestion.*
- **Indian Ocean Filtering Criteria**:
  - `BASIN == 'NI'` (North Indian Ocean: subbasins `AS` for Arabian Sea, `BB` for Bay of Bengal).
  - `BASIN == 'SI'` (South Indian Ocean: subbasins `WA` West Australia, `EA` East Australia, `MM` Madagascar/Mozambique/Central).
  - Total Indian Ocean population: **1,386 unique storm tracks (SIDs)** across 1980–2026 (1,269 through the 2022 season, the last with SETCD data). After matching to SETCD, the modelling set has **967 storms** (282 NI, 685 SI) and 30,103 timestamps.

---

## 3. Hardware & Environmental Constraints
- **Compute**: Local laptop environment with **no GPU** (CPU only).
  - All algorithms must be computationally efficient (e.g., gradient boosting such as LightGBM/XGBoost, linear/quantile regressors, lightweight tabular encoders, scikit-learn).
  - Deep learning models (if used) must remain strictly compact or rely on lightweight pre-extracted embeddings.
- **Disk Storage Constraint**:
  - The local system currently has **~2.9 GiB of free disk space** remaining on `/System/Volumes/Data`.
  - **CRITICAL DIRECTIVE**: Unzipping all or even large portions of `SETCD/*.zip` to disk is impossible and strictly forbidden.
  - All data reading must be performed **directly from the `.zip` archives in-memory** (using Python's `zipfile` module and `io.BytesIO`) or extracted selectively on-the-fly for targeted Indian Ocean storms.
  - Intermediate preprocessed feature representations must be highly compressed, compact, and cached strictly in `outputs/` (e.g., Parquet with snappy/zstd compression or condensed `.npz`).

---

## 4. Core Project Engineering Rules
1. **Raw Data Immutability**:
   - Never modify, overwrite, delete, or recompress files inside `SETCD/` or `ibtracs.since1980.list.v04r01.csv`.
   - Raw data must be treated as strictly read-only.
2. **Isolated Outputs**:
   - All generated files, indices, preprocessed features, model weights, logs, plots, and evaluation metrics must be saved exclusively inside the `outputs/` directory.
3. **Storm-Level Splitting (Zero Leakage)**:
   - Data partitioning into Train, Validation, and Test sets must **ALWAYS be split by storm (`SID`)**, NEVER by timestamp.
   - Splitting by timestamp leaks temporal auto-correlation and spatial context from the same storm between train and test sets.
4. **Code Quality & Documentation**:
   - Every script must feature plain-English comments that explain the **why** behind implementation choices (meteorological context, data transformations, numerical choices).
   - Scripts must remain concise, modular, and single-purpose per project phase.
5. **Strict Phased Confirmation Gate**:
   - Work proceeds strictly phase-by-phase.
   - No code or execution for a subsequent phase may begin until the user has reviewed, validated, and explicitly confirmed the output of the preceding phase.
6. **No Premature Code**:
   - Only configuration, context, and structural folders are created initially. No downstream modeling or preprocessing scripts are created prior to authorization.

---

## 5. Phased Roadmap
> **Status (2026-10-27):** this roadmap is the original plan and is superseded. The code ran as phases 1–10 plus 11a (dashboard): data/index phases 1–5b, forecasting & uncertainty 6a–6d, satellite intensity 7b–7d, life-cycle & clusters 8–8c, alerts & stress test 9–9b, model freeze 10a, final test evaluation 10 (run once, locked 2026-10-21), dashboard `app.py`. Known issues are listed in `FREEZE_MANIFEST.md` Section 6.

- **Phase 0: Environment & Data Verification** *(Completed)*
  - Verify raw data formats, archive structures, disk space, and label schemas.
  - Establish `outputs/` and create project context documentation.
- **Phase 1: Storm Indexing, Indian Ocean Filtering & Train/Val/Test Split Manifest**
  - Scan `.zip` archives without full extraction to build a lightweight index of available SIDs and timestamps.
  - Cross-reference with IBTrACS Indian Ocean storms (`NI`, `SI`).
  - Generate and save a deterministic, storm-stratified Train/Val/Test split manifest to `outputs/split_manifest.parquet` or `.csv`.
- **Phase 2: On-The-Fly Preprocessing & Feature Extraction Pipeline**
  - Read required `.npy` arrays directly from zip streams for Indian Ocean storms.
  - Extract physically meaningful, low-dimensional spatial and atmospheric summary features (e.g., center shear, radial wind profile, minimum central brightness temperature, SST/geopotential proxies).
  - Cache compact feature tables to disk inside `outputs/`.
- **Phase 3: Life-Cycle Stage Identification & Structural Classification**
  - Train lightweight multi-class classifiers to identify genesis, intensification, maturity, and decay.
  - Classify intensity categories and structural characteristics.
- **Phase 4: Multi-Horizon Forecasting with Quantile Ranges (+6h, +12h, +24h)**
  - Implement position ($\Delta\text{lat}, \Delta\text{lon}$) and wind speed ($\Delta\text{wind}$) multi-step forecasting models.
  - Predict 10th, 50th, and 90th quantiles to provide calibrated uncertainty envelopes.
- **Phase 5: Recurring-Pattern Clustering & Operational Alert Engine**
  - Trajectory and structure clustering (e.g., via dynamic time warping / PCA / k-means / HDBSCAN) to identify historical analog storms.
  - Rule-based operational alert logic (Rapid Intensification, landfall proximity, threshold alerts).
- **Phase 6: Comprehensive Evaluation & Diagnostics**
  - Verify track errors (MAE in km), intensity errors (MAE in knots), quantile calibration, and alert reliability on the holdout test storms.

## 6. Phase 12: Global Models (2026-11-20)
- **What:** every model except the clusters / 48 h cluster classifiers was retrained on all six basins (NI, SI, WP, EP, NA, SP; the 2 SA storms are folded into SP). Scripts `phase12a`–`phase12f`, `phase12_final_eval.py`; shared helpers in `phase12_common.py` / `phase12_predict.py`.
- **Split:** IO storms keep their Phase 4a split; other basins use a seeded 70/15/15 storm-level split stratified by basin × RI × 64 kt (`outputs/global/split_assignment_global.parquet`).
- **Features:** `is_si` replaced by basin one-hot + `is_sh`; `vort850_1e5s` replaced by `vort850_cyc_1e5s` (× sign of latitude).
- **Frozen:** `outputs/frozen_global/` (manifest `FREEZE_MANIFEST_GLOBAL.md`). The locked test run is done (`outputs/global/FINAL_TEST_RUN_GLOBAL_DONE.lock`); results in `outputs/global/phase12_test_report.md` and `phase12_test_skill.json`. Do not re-run it.
- **Live map** (`live_fetch_one_storm.py`, `live_map.py`) uses `frozen_global` and labels each storm with its basin's test skill. The IO dashboard (`app.py`) still uses `outputs/frozen` (+ `frozen_v2`), kept untouched as the fallback.
