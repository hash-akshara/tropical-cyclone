#!/usr/bin/env python3
"""
Phase 11: Cross-Basin Evaluation of the Frozen Models
=====================================================
The frozen models (outputs/frozen/) were trained only on Indian Ocean storms (NI, SI).
The live map runs them on every basin, so this script measures how well they actually
do on past storms of every other basin (WP, EP, NA, SP, SA), using the same inputs
they were trained on.

Why this is a fair test:
  - SETCD is global: besides the Indian Ocean it holds ERA5 + GridSat for ~3,000 storms
    in the other basins (Phase 1 index). None of those storms was used for training,
    validation or threshold choices, so every one of them is out-of-sample.
  - Labels and features are built with the exact functions the training pipeline used
    (phase2 SID rescue matching, phase3b targets / RI / life-cycle phases, phase5b ERA5
    features and IR fill rule, phase10 history lags), so the only thing that changes
    is the basin.
  - Basin-specific choices copy the live map (live_fetch_one_storm.py), because the
    point is to score what the map shows:
      * is_si = 1 for storms in the southern hemisphere (SP, SA), 0 otherwise
      * conformal (CQR) widening uses the pooled 'ALL' delta for basins it has no entry for
      * longitudes are wrapped to -180..180
      * life-cycle phase uses outputs/frozen_v2 Model 4 when it exists
  - Nothing is fitted or recalibrated. outputs/frozen/ is only read.

Stages (each one is resumable):
  labels   Match SETCD folders to IBTrACS, build targets and history features
           -> outputs/cross_basin/labels.parquet
  extract  Stream ERA5 + GridSat from the SETCD zips in memory (never unzipped), compute
           the 15 ERA5 features, IR summary stats and satellite intensity predictions.
           IR crops are NOT kept (disk is tight); one small parquet per zip.
           -> outputs/cross_basin/rows/<zip>.parquet
  score    Run every frozen model the live map uses and report skill per basin, next to
           the Indian Ocean validation split as a reference.
           -> outputs/cross_basin/predictions.parquet, basin_skill.json, report.md, log

Usage (from the project folder, with the project venv):
  ./venv-torch/bin/python phase11_cross_basin_eval.py --stage all
  ./venv-torch/bin/python phase11_cross_basin_eval.py --stage all --zips 2015.zip --max-storms 5 --out-subdir smoke
"""

import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib_cache')
import io
import sys
import json
import time
import shutil
import zipfile
import argparse
import warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore", category=RuntimeWarning)

from phase2_label_alignment import run_rescue_matching
from phase3b_storm_identity_and_forecast_targets import (
    compute_lifecycle_phases, compute_forecast_targets_and_ri, assign_saffir_simpson_stages
)
from phase5b_cache_pipeline import (
    extract_era5_15_features, process_channel_with_fill_rule, resolve_latitude, IR_TARGET_SHAPE
)
from phase6a_forecasting_baselines import (
    haversine_distance_km, latlon_to_displacement_km, displacement_to_latlon, HORIZONS
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
FROZEN_DIR = os.path.join(OUTPUTS_DIR, "frozen")
FROZEN_V2_DIR = os.path.join(OUTPUTS_DIR, "frozen_v2")
SETCD_DIR = os.path.expanduser("~/Downloads/SETCD")
SETCD_INDEX_CSV = os.path.join(OUTPUTS_DIR, "setcd_index.csv")
IBTRACS_CSV = os.path.join(PROJECT_ROOT, "ibtracs.since1980.list.v04r01.csv")
MODEL_TABLE_PATH = os.path.join(OUTPUTS_DIR, "model_table_v2.parquet")

TRAINED_BASINS = ('NI', 'SI')
EVAL_BASINS = ['WP', 'EP', 'NA', 'SP', 'SA']
BASIN_NAMES = {'NI': 'North Indian Ocean', 'SI': 'South Indian Ocean', 'WP': 'Western North Pacific',
               'EP': 'Eastern North Pacific', 'NA': 'North Atlantic', 'SP': 'South Pacific',
               'SA': 'South Atlantic'}
# Why: with fewer storms than this a basin's numbers are too noisy to call it "tested"
MIN_STORMS_FOR_TESTED = 20
MIN_FREE_DISK_GB = 1.0

HISTORY_FEATURES = [
    'LAT', 'LON', 'hour_sin', 'hour_cos', 'doy_sin', 'doy_cos', 'is_si',
    'current_usa_wind', 'storm_age_hours',
    'disp_north_prev6h', 'disp_east_prev6h', 'delta_wind_prev6h',
    'disp_north_prev12h', 'disp_east_prev12h', 'delta_wind_prev12h',
    'disp_north_prev24h', 'disp_east_prev24h', 'delta_wind_prev24h'
]
ERA5_COLS = [
    'shear_mag_kt', 'shear_u_ms', 'shear_v_ms', 'steer_u_ms', 'steer_v_ms',
    'steer_spd_kt', 'q700_ring_gkg', 'min_msl_hpa', 'max_wind10_kt', 'mean_wind10_kt',
    'mean_t2m_c', 't300_center_c', 'warm_core_k', 'vort850_1e5s', 'vort850_peak_1e5s'
]
ALL_FEATURES = HISTORY_FEATURES + ERA5_COLS
IR_STAT_COLS = [
    'ir_stat_min', 'ir_stat_center_mean', 'ir_stat_frac_lt_220', 'ir_stat_frac_lt_240',
    'ir_stat_center_frac_lt_220', 'ir_stat_center_frac_lt_240', 'ir_stat_std'
]
PHASES_4 = ['formation', 'developing', 'mature', 'decaying']


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


# =============================================================================
# STAGE 1: LABELS
# =============================================================================
def build_labels(out_dir, zips=None, max_storms=None):
    print("\n" + "=" * 80)
    print("STAGE 1: MATCH SETCD TO IBTRACS AND BUILD LABELS (non-Indian-Ocean storms)")
    print("=" * 80)
    setcd = pd.read_csv(SETCD_INDEX_CSV)
    setcd['time'] = pd.to_datetime(setcd['timestamp'])
    # Why: SETCD's own 'dt'/'basin' columns would clash with the IBTrACS join; IBTrACS is the label source
    setcd = setcd.drop(columns=['dt', 'basin'], errors='ignore')
    print(f"• SETCD index: {len(setcd):,} timestamps, {setcd['sid'].nunique():,} folders")

    ib = pd.read_csv(IBTRACS_CSV, skiprows=[1], keep_default_na=False, na_values=[' ', ''],
                     usecols=['SID', 'SEASON', 'BASIN', 'NAME', 'ISO_TIME', 'LAT', 'LON', 'USA_WIND'],
                     low_memory=False)
    ib['dt'] = pd.to_datetime(ib['ISO_TIME'])
    ib['SEASON'] = pd.to_numeric(ib['SEASON'], errors='coerce')
    for c in ['LAT', 'LON', 'USA_WIND']:
        ib[c] = pd.to_numeric(ib[c], errors='coerce')
    # Why: same "consensus basin" rule as phase3b (first BASIN in file order for the SID)
    consensus = ib.groupby('SID', sort=False)['BASIN'].first()
    print(f"• IBTrACS: {len(ib):,} fixes, {ib['SID'].nunique():,} storms")

    # Same SID matching as phase 2: exact match, plus rescued near-matches (<=3 days, <=3 deg).
    # Conflict and ambiguous folders are left out, as they were for the Indian Ocean.
    direct, rescued, conflicts, ambiguous, unmatched = run_rescue_matching(set(setcd['sid'].unique()), ib)
    folder_to_ib = {s: s for s in direct}
    folder_to_ib.update({r['setcd_sid']: r['ibtracs_sid'] for r in rescued})
    setcd['ibtracs_sid'] = setcd['sid'].map(folder_to_ib)
    setcd = setcd[setcd['ibtracs_sid'].notna()].copy()
    setcd['consensus_basin'] = setcd['ibtracs_sid'].map(consensus)

    # Leakage guard: drop every storm in the Indian Ocean modelling table, whatever its basin label
    io_sids = set(pd.read_parquet(MODEL_TABLE_PATH, columns=['ibtracs_sid'])['ibtracs_sid'].unique())
    df = setcd[~setcd['consensus_basin'].isin(TRAINED_BASINS) & ~setcd['ibtracs_sid'].isin(io_sids)].copy()
    print(f"• Left out: {len(conflicts)} conflict + {len(ambiguous)} ambiguous + {len(unmatched)} unmatched folders (all basins)")
    print(f"• Non-Indian-Ocean storms matched: {df['ibtracs_sid'].nunique():,} "
          f"({', '.join(f'{b} {n}' for b, n in df.groupby('consensus_basin')['ibtracs_sid'].nunique().items())})")

    if zips:
        df = df[df['zip_name'].isin(zips)]
    if max_storms:
        keep = df.groupby('consensus_basin')['ibtracs_sid'].unique().apply(lambda a: list(a[:max_storms])).sum()
        df = df[df['ibtracs_sid'].isin(keep)]

    # Two folders can map to one storm (exact + rescued): keep one row per time, exact folder first
    df['is_rescued'] = df['sid'] != df['ibtracs_sid']
    df = df.sort_values(['ibtracs_sid', 'time', 'is_rescued']).drop_duplicates(['ibtracs_sid', 'time'])

    lab = (ib.drop_duplicates(['SID', 'dt'])[['SID', 'dt', 'NAME', 'LAT', 'LON', 'USA_WIND']]
           .rename(columns={'SID': 'ibtracs_sid', 'dt': 'time'}))
    df = df.merge(lab, on=['ibtracs_sid', 'time'], how='left')
    # Why: the live map wraps longitudes to -180..180, so the models see the same convention here
    df['LON'] = (df['LON'] + 180.0) % 360.0 - 180.0
    df = df.sort_values(['ibtracs_sid', 'time']).reset_index(drop=True)

    # Targets, RI and stages exactly as phase3b (6-hourly continuity, USA_WIND only, no imputation)
    df['is_conflict_variant'] = False
    df = compute_forecast_targets_and_ri(df)
    df['phase_v2'] = df.groupby('ibtracs_sid', group_keys=False).apply(compute_lifecycle_phases)
    df = assign_saffir_simpson_stages(df)

    # Unlocated rows are excluded, as in phase 6a / 10
    n0 = len(df)
    df = df[df['LAT'].notna()].reset_index(drop=True)
    print(f"• Rows with an IBTrACS position: {len(df):,} of {n0:,}")

    # History features: same definitions as phase10.load_evaluation_data
    df['hour_sin'] = np.sin(2 * np.pi * df['time'].dt.hour / 24.0)
    df['hour_cos'] = np.cos(2 * np.pi * df['time'].dt.hour / 24.0)
    df['doy_sin'] = np.sin(2 * np.pi * df['time'].dt.dayofyear / 365.25)
    df['doy_cos'] = np.cos(2 * np.pi * df['time'].dt.dayofyear / 365.25)
    # Live-map rule: is_si effectively means "southern hemisphere" outside the trained basins
    df['is_si'] = (df['LAT'] < 0).astype(float)
    df['current_usa_wind'] = df['USA_WIND']
    df['storm_age_hours'] = (df['time'] - df.groupby('ibtracs_sid')['time'].transform('min')).dt.total_seconds() / 3600.0
    base = df[['ibtracs_sid', 'time', 'LAT', 'LON', 'USA_WIND']]
    for h in [6, 12, 24]:
        prev = base.rename(columns={'LAT': 'p_lat', 'LON': 'p_lon', 'USA_WIND': 'p_w'}).copy()
        prev['time'] = prev['time'] + pd.Timedelta(hours=h)
        m = df[['ibtracs_sid', 'time', 'LAT', 'LON', 'USA_WIND']].merge(prev, on=['ibtracs_sid', 'time'], how='left')
        dn, de = latlon_to_displacement_km(m['p_lat'].values, m['p_lon'].values, m['LAT'].values, m['LON'].values)
        df[f'disp_north_prev{h}h'] = np.where(m['p_lat'].notna(), dn, np.nan)
        df[f'disp_east_prev{h}h'] = np.where(m['p_lat'].notna(), de, np.nan)
        df[f'delta_wind_prev{h}h'] = (m['USA_WIND'] - m['p_w']).values

    for h in HORIZONS:
        dn, de = latlon_to_displacement_km(df['LAT'], df['LON'], df[f'lat_lead_{h}h'], df[f'lon_lead_{h}h'])
        df[f'target_disp_north_{h}h'] = np.where(df[f'lat_lead_{h}h'].notna(), dn, np.nan)
        df[f'target_disp_east_{h}h'] = np.where(df[f'lon_lead_{h}h'].notna(), de, np.nan)
        df[f'target_delta_wind_{h}h'] = np.where(df[f'wind_lead_{h}h'].notna() & df['USA_WIND'].notna(),
                                                 df[f'wind_lead_{h}h'] - df['USA_WIND'], np.nan)

    df['row_key'] = df['ibtracs_sid'] + '|' + df['time'].dt.strftime('%Y-%m-%d %H:%M')
    df = df.drop(columns=['is_conflict_variant'])
    os.makedirs(out_dir, exist_ok=True)
    df.to_parquet(os.path.join(out_dir, 'labels.parquet'), index=False)
    print(f"• Saved labels: {len(df):,} rows, {df['ibtracs_sid'].nunique():,} storms")
    print(df.groupby('consensus_basin').agg(storms=('ibtracs_sid', 'nunique'), rows=('row_key', 'size')).to_string())
    return df


# =============================================================================
# STAGE 2: EXTRACT ERA5 FEATURES, IR STATS AND SATELLITE INTENSITY
# =============================================================================
def ir_stats(crop):
    """The 7 IR summary statistics, same windows as phase10.evaluate_phases."""
    a = crop.astype(np.float32)
    return {
        'ir_stat_min': float(a.min()), 'ir_stat_center_mean': float(a[36:60, 36:60].mean()),
        'ir_stat_frac_lt_220': float((a < 220.0).mean()), 'ir_stat_frac_lt_240': float((a < 240.0).mean()),
        'ir_stat_center_frac_lt_220': float((a[24:72, 24:72] < 220.0).mean()),
        'ir_stat_center_frac_lt_240': float((a[24:72, 24:72] < 240.0).mean()),
        'ir_stat_std': float(a.std()),
    }


class IntensityRunner:
    """Frozen satellite-intensity ensembles (Fusion + CNN, seeds 42/1/2), as in phase10."""

    def __init__(self):
        import torch
        from phase7c_advanced_intensity import FusionIntensityModel, IntensityCNN
        self.torch = torch
        norm = pd.read_parquet(os.path.join(FROZEN_DIR, "ir_normalization.parquet"))
        self.ir_mean, self.ir_std = float(norm['train_mean_k'].iloc[0]), float(norm['train_std_k'].iloc[0])
        st = json.load(open(os.path.join(FROZEN_DIR, "era5_standardization.json")))
        self.e_cols = st['features']
        self.e_mean = np.array([st['mean'][c] for c in self.e_cols], dtype=np.float32)
        self.e_std = np.array([st['std'][c] for c in self.e_cols], dtype=np.float32)
        self.models = {}
        for name, cls, files in [('fusion', FusionIntensityModel, ['intensity_fusion_seed42.pt', 'intensity_fusion_seed1.pt', 'intensity_fusion_seed2.pt']),
                                 ('cnn', IntensityCNN, ['intensity_cnn_seed42.pt', 'intensity_cnn_seed1.pt', 'intensity_cnn_seed2.pt'])]:
            ms = []
            for fn in files:
                m = cls(dropout_rate=0.3)
                m.load_state_dict(torch.load(os.path.join(FROZEN_DIR, fn), map_location='cpu'))
                m.eval()
                ms.append(m)
            self.models[name] = ms

    def predict(self, crops_f16, era5_df):
        torch = self.torch
        x_ir = torch.from_numpy((crops_f16.astype(np.float32) - self.ir_mean) / self.ir_std).unsqueeze(1)
        x_e = torch.from_numpy((era5_df[self.e_cols].values.astype(np.float32) - self.e_mean) / self.e_std)
        out = {}
        with torch.no_grad():
            for name, ms in self.models.items():
                seeds = []
                for m in ms:
                    preds = []
                    for b in range(0, len(x_ir), 128):
                        y = m(x_ir[b:b + 128], x_e[b:b + 128]) if name == 'fusion' else m(x_ir[b:b + 128])
                        preds.append(y.numpy().flatten() * 100.0)
                    seeds.append(np.concatenate(preds))
                out[f'{name}_intensity_kt'] = np.mean(seeds, axis=0)
        return out


def extract_zip(zip_name, rows, runner):
    """Stream one SETCD zip in memory; return one feature row per labelled timestamp."""
    zpath = os.path.join(SETCD_DIR, zip_name)
    recs, crops = [], []
    with zipfile.ZipFile(zpath, 'r') as z:
        for r in rows.itertuples(index=False):
            rec = {'row_key': r.row_key}
            era = np.load(io.BytesIO(z.read(r.era5_path)))
            assert era.shape == (69, 80, 80), f"Unexpected ERA5 shape {era.shape} in {zip_name}:{r.era5_path}"
            lat = resolve_latitude({'LAT': r.LAT, 'lat_lead_24h': np.nan, 'ibtracs_sid': r.ibtracs_sid,
                                    'consensus_basin': r.consensus_basin})
            feats = extract_era5_15_features(era, lat)
            rec.update({k: feats[k] for k in ERA5_COLS})
            if isinstance(r.gridsat_path, str) and r.gridsat_path:
                grid = np.load(io.BytesIO(z.read(r.gridsat_path)))
                crop, all_miss, _, _, nan_frac = process_channel_with_fill_rule(grid[0], IR_TARGET_SHAPE)
            else:
                crop, all_miss, nan_frac = np.zeros(IR_TARGET_SHAPE, dtype=np.float16), True, 1.0
            rec['ir_all_missing'] = bool(all_miss)
            rec['ir_nan_fraction_raw'] = round(float(nan_frac), 5)
            # Why: phase10 sets IR stats to NaN when the whole IR channel is missing
            rec.update(ir_stats(crop) if not all_miss else {c: np.nan for c in IR_STAT_COLS})
            recs.append(rec)
            crops.append(crop)
    out = pd.DataFrame(recs)
    preds = runner.predict(np.stack(crops), out)
    for k, v in preds.items():
        out[k] = np.where(out['ir_all_missing'], np.nan, v)
    return out


def run_extract(out_dir, labels):
    print("\n" + "=" * 80)
    print("STAGE 2: STREAM SETCD ZIPS (in memory) -> ERA5 FEATURES, IR STATS, SATELLITE INTENSITY")
    print("=" * 80)
    if not os.path.isdir(SETCD_DIR):
        raise SystemExit(f"SETCD folder not found at {SETCD_DIR}")
    rows_dir = os.path.join(out_dir, 'rows')
    os.makedirs(rows_dir, exist_ok=True)
    runner = IntensityRunner()
    t_all = time.time()
    zips = sorted(labels['zip_name'].unique())
    for i, zn in enumerate(zips, 1):
        dest = os.path.join(rows_dir, zn.replace('.zip', '').replace(' ', '_') + '.parquet')
        sub = labels[labels['zip_name'] == zn]
        if os.path.exists(dest) and len(pd.read_parquet(dest, columns=['row_key'])) == len(sub):
            print(f"[{i}/{len(zips)}] {zn}: already done ({len(sub):,} rows), skipping")
            continue
        if free_gb(out_dir) < MIN_FREE_DISK_GB:
            raise SystemExit(f"Stopping: less than {MIN_FREE_DISK_GB} GB free on disk")
        t0 = time.time()
        res = extract_zip(zn, sub, runner)
        tmp = dest + '.tmp'
        res.to_parquet(tmp, index=False)
        os.replace(tmp, dest)
        dt = time.time() - t0
        print(f"[{i}/{len(zips)}] {zn}: {len(res):,} rows in {dt:.0f}s ({1000 * dt / max(len(res), 1):.1f} ms/row), "
              f"IR missing {res['ir_all_missing'].mean():.1%}, elapsed {(time.time() - t_all) / 60:.1f} min")


# =============================================================================
# STAGE 3: SCORE
# =============================================================================
def load_extracted(out_dir):
    labels = pd.read_parquet(os.path.join(out_dir, 'labels.parquet'))
    rows_dir = os.path.join(out_dir, 'rows')
    parts = [pd.read_parquet(os.path.join(rows_dir, f)) for f in sorted(os.listdir(rows_dir)) if f.endswith('.parquet')]
    feats = pd.concat(parts, ignore_index=True)
    df = labels.merge(feats, on='row_key', how='inner')
    missing = len(labels) - len(df)
    if missing:
        print(f"[!] {missing:,} labelled rows have no extracted features yet (extract stage incomplete)")
    return df


def load_io_reference():
    """Indian Ocean validation split (test split stays locked), built by the Phase 10 loader."""
    import phase10_final_eval as p10
    df, _, _, _ = p10.load_evaluation_data('val')
    assert 'test' not in set(df['split']), "Test rows must never be loaded here"
    df['ir_all_missing'] = df['ir_all_missing'].fillna(True).astype(bool)
    # IR stats + satellite intensity from the cached crops, as phase10 does
    ir = np.zeros((len(df), 96, 96), dtype=np.float16)
    df['_pos'] = np.arange(len(df))
    for fldr, g in df[df['cache_folder'].notna()].groupby('cache_folder'):
        mm = np.load(os.path.join(p10.CACHE_DIR, fldr, 'ir.npy'), mmap_mode='r')
        ir[g['_pos'].values] = mm[g['cache_row_idx'].astype(int).values]
    stats = pd.DataFrame([ir_stats(c) for c in ir])
    stats.loc[df['ir_all_missing'].values, :] = np.nan
    for c in IR_STAT_COLS:
        df[c] = stats[c].values
    preds = IntensityRunner().predict(ir, df)
    for k, v in preds.items():
        df[k] = np.where(df['ir_all_missing'], np.nan, v)
    return df


def predict_all(df):
    """Every frozen-model output the live map shows, for every row."""
    deltas = json.load(open(os.path.join(FROZEN_DIR, "cqr_deltas.json")))
    X = df[ALL_FEATURES]
    basins = df['consensus_basin'].values
    lat0, lon0, w0 = df['LAT'].values, df['LON'].values, df['USA_WIND'].values
    for h in HORIZONS:
        def ld(name):
            return joblib.load(os.path.join(FROZEN_DIR, name))
        for tag, feats in [('m3', HISTORY_FEATURES), ('m4', ALL_FEATURES)]:
            pref = 'forecast_m3_hist' if tag == 'm3' else 'forecast_m4_era5'
            dn = ld(f"{pref}_disp_north_{h}h.joblib").predict(df[feats])
            de = ld(f"{pref}_disp_east_{h}h.joblib").predict(df[feats])
            dw = ld(f"{pref}_delta_wind_{h}h.joblib").predict(df[feats])
            df[f'{tag}_lat_{h}h'], df[f'{tag}_lon_{h}h'] = displacement_to_latlon(lat0, lon0, dn, de)
            df[f'{tag}_wind_{h}h'] = w0 + dw
        # Constant-velocity baseline (phase10 Model 2)
        step = h / 6.0
        cdn = np.nan_to_num(df['disp_north_prev6h'].values) * step
        cde = np.nan_to_num(df['disp_east_prev6h'].values) * step
        df[f'cv_lat_{h}h'], df[f'cv_lon_{h}h'] = displacement_to_latlon(lat0, lon0, cdn, cde)
        # Conformal ranges, widened with the basin delta (pooled 'ALL' for untrained basins, as the map does)
        widths = []
        for targ in ['disp_north', 'disp_east', 'delta_wind']:
            q = [ld(f"cqr_reg_{targ}_{h}h_q{k}.joblib").predict(X) for k in ('10', '50', '90')]
            d = np.array([deltas[str(h)][targ].get(b, deltas[str(h)][targ]['ALL']) for b in basins])
            m = np.sort(np.column_stack([q[0] - d, q[1], q[2] + d]), axis=1)
            df[f'cqr_{targ}_{h}h_q10'], df[f'cqr_{targ}_{h}h_q50'], df[f'cqr_{targ}_{h}h_q90'] = m[:, 0], m[:, 1], m[:, 2]
            if targ != 'delta_wind':
                widths.append(m[:, 2] - m[:, 0])
        # The map's position circle: same heuristic radius as live_fetch_one_storm.run_models
        df[f'map_radius_km_{h}h'] = np.maximum(10.0, 0.5 * np.hypot(widths[0], widths[1]) / np.sqrt(2.0))
        df[f'map_wind_q50_{h}h'] = np.maximum(w0 + df[f'cqr_delta_wind_{h}h_q50'].values, 0)

    clf = joblib.load(os.path.join(FROZEN_DIR, "ri_classifier_full_clean.joblib"))
    iso = joblib.load(os.path.join(FROZEN_DIR, "ri_isotonic_calibrator_clean.joblib"))
    df['ri_prob'] = np.clip(iso.predict(clf.predict_proba(X)[:, 1]), 0, 1)
    t1 = json.load(open(os.path.join(FROZEN_DIR, "alert_thresholds.json")))['t1_clean']
    df['alert_L1'] = (df['ri_prob'] >= t1).astype(int)
    q90w = np.maximum(w0 + df['cqr_delta_wind_24h_q90'].values, 0)
    df['alert_L2'] = (q90w >= 64.0).astype(int)
    df['alert_B1'] = (df['USA_WIND'] >= 50.0).astype(int)
    df['alert_B2'] = ((df['USA_WIND'] >= 35.0) & (df['delta_wind_prev12h'] >= 10.0)).astype(int)

    df['phase_m2'] = joblib.load(os.path.join(FROZEN_DIR, "phase_classifier_m2_hist.joblib")).predict(df[HISTORY_FEATURES])
    v2 = os.path.join(FROZEN_V2_DIR, "phase_classifier_m4_full.joblib")
    m4_path = v2 if os.path.exists(v2) else os.path.join(FROZEN_DIR, "phase_classifier_m4_full.joblib")
    df['phase_m4'] = joblib.load(m4_path).predict(df[ALL_FEATURES + IR_STAT_COLS])
    st = json.load(open(os.path.join(FROZEN_DIR, "era5_standardization.json")))
    df['era5_only_intensity_kt'] = joblib.load(os.path.join(FROZEN_DIR, "intensity_era5_only_regressor.joblib")).predict(df[st['features']])
    return df, os.path.relpath(m4_path, PROJECT_ROOT)


def contingency(a, e):
    a, e = np.asarray(a).astype(int), np.asarray(e).astype(int)
    hits, misses = int(((a == 1) & (e == 1)).sum()), int(((a == 0) & (e == 1)).sum())
    fa, cr = int(((a == 1) & (e == 0)).sum()), int(((a == 0) & (e == 0)).sum())
    pod = hits / (hits + misses) if hits + misses else np.nan
    pofd = fa / (fa + cr) if fa + cr else np.nan
    far = fa / (hits + fa) if hits + fa else np.nan
    return {'events': hits + misses, 'alerts': hits + fa, 'pod': pod, 'far': far, 'pss': pod - pofd}


def score_group(g):
    """Headline metrics for one basin (same definitions as phase10)."""
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, f1_score
    r = {'storms': int(g['ibtracs_sid'].nunique()), 'rows': int(len(g)), 'forecast': {}}
    for h in HORIZONS:
        s = g[g[f'lat_lead_{h}h'].notna() & g[f'wind_lead_{h}h'].notna() & g['USA_WIND'].notna()]
        if not len(s):
            continue
        tl, tn, tw = s[f'lat_lead_{h}h'].values, s[f'lon_lead_{h}h'].values, s[f'wind_lead_{h}h'].values
        e = {
            'n': int(len(s)), 'storms': int(s['ibtracs_sid'].nunique()),
            'persistence_track_km': float(haversine_distance_km(tl, tn, s['LAT'].values, s['LON'].values).mean()),
            'const_velocity_track_km': float(haversine_distance_km(tl, tn, s[f'cv_lat_{h}h'].values, s[f'cv_lon_{h}h'].values).mean()),
            'm3_track_km': float(haversine_distance_km(tl, tn, s[f'm3_lat_{h}h'].values, s[f'm3_lon_{h}h'].values).mean()),
        }
        m4_err = haversine_distance_km(tl, tn, s[f'm4_lat_{h}h'].values, s[f'm4_lon_{h}h'].values)
        e['m4_track_km'] = float(m4_err.mean())
        e['m4_track_median_km'] = float(np.median(m4_err))
        e['m4_track_skill_vs_cv_pct'] = 100.0 * (1 - e['m4_track_km'] / e['const_velocity_track_km'])
        e['persistence_wind_mae_kt'] = float(np.abs(s['USA_WIND'].values - tw).mean())
        e['m4_wind_mae_kt'] = float(np.abs(s[f'm4_wind_{h}h'].values - tw).mean())
        e['map_wind_mae_kt'] = float(np.abs(s[f'map_wind_q50_{h}h'].values - tw).mean())
        e['map_wind_bias_kt'] = float((s[f'map_wind_q50_{h}h'].values - tw).mean())
        e['map_wind_skill_vs_persistence_pct'] = 100.0 * (1 - e['map_wind_mae_kt'] / e['persistence_wind_mae_kt']) if e['persistence_wind_mae_kt'] > 0 else np.nan
        for targ in ['disp_north', 'disp_east', 'delta_wind']:
            y = s[f'target_{targ}_{h}h'].values
            e[f'cqr80_coverage_{targ}_pct'] = float(100 * ((y >= s[f'cqr_{targ}_{h}h_q10'].values) & (y <= s[f'cqr_{targ}_{h}h_q90'].values)).mean())
        e['map_circle_hit_pct'] = float(100 * (m4_err <= s[f'map_radius_km_{h}h'].values).mean())
        r['forecast'][f'+{h}h'] = e

    s = g[g['lat_lead_24h'].notna() & g['wind_lead_24h'].notna() & g['USA_WIND'].notna()]
    y = s['rapid_intensification'].astype(int).values
    ri = {'n': int(len(s)), 'events': int(y.sum())}
    if 0 < y.sum() < len(y):
        p = s['ri_prob'].values
        base = y.mean()
        ri.update({'roc_auc': float(roc_auc_score(y, p)), 'pr_auc': float(average_precision_score(y, p)),
                   'base_rate': float(base), 'brier_skill': float(1 - brier_score_loss(y, p) / (base * (1 - base)))})
    ri['L1_on_RI'] = contingency(s['alert_L1'], y)
    ri['B2_on_RI'] = contingency(s['alert_B2'], y)
    lt = s[s['USA_WIND'] < 64.0]
    onset = (lt['wind_lead_24h'] >= 64.0).astype(int)
    ri['L2_on_hurricane_onset'] = contingency(lt['alert_L2'], onset)
    ri['B1_on_hurricane_onset'] = contingency(lt['alert_B1'], onset)
    r['ri_alerts'] = ri

    ph = g[g['phase_v2'].isin(PHASES_4)]
    if len(ph):
        yt = ph['phase_v2'].map({p: i for i, p in enumerate(PHASES_4)}).values
        r['phase'] = {'n': int(len(ph))}
        for c in ['phase_m2', 'phase_m4']:
            r['phase'][f'{c}_accuracy_pct'] = float(100 * (ph[c].values == yt).mean())
            r['phase'][f'{c}_macro_f1'] = float(f1_score(yt, ph[c].values, average='macro'))

    u = g[(~g['ir_all_missing'].fillna(True).astype(bool)) & (g['ir_nan_fraction_raw'] <= 0.05) & g['USA_WIND'].notna()]
    if len(u):
        tw = u['USA_WIND'].values
        stage = lambda w: np.select([w < 34, w < 64, w < 96], [0, 1, 2], 3)
        r['intensity'] = {'n': int(len(u)), 'storms': int(u['ibtracs_sid'].nunique())}
        for c in ['fusion_intensity_kt', 'cnn_intensity_kt', 'era5_only_intensity_kt']:
            pw = u[c].values
            r['intensity'][c.replace('_intensity_kt', '_mae_kt')] = float(np.abs(pw - tw).mean())
            r['intensity'][c.replace('_intensity_kt', '_bias_kt')] = float((pw - tw).mean())
            r['intensity'][c.replace('_intensity_kt', '_stage_acc_pct')] = float(100 * (stage(pw) == stage(tw)).mean())
    return r


def verdict(b, ref):
    """Plain-language label for the live map, judged against the Indian Ocean reference."""
    if b['storms'] < MIN_STORMS_FOR_TESTED:
        return 'limited', f"Only {b['storms']} past storms available, too few for a reliable test."
    f, rf = b['forecast'].get('+24h'), (ref or {}).get('forecast', {}).get('+24h')
    if not f:
        return 'limited', "No past storms with a complete 24-hour verification."
    worse = []
    if rf:
        if f['m4_track_km'] > 1.25 * rf['m4_track_km'] or f['m4_track_skill_vs_cv_pct'] < 0:
            worse.append('track' + (' (no better than straight-line extrapolation)' if f['m4_track_skill_vs_cv_pct'] < 0 else ''))
        if f['map_wind_mae_kt'] > 1.25 * rf['map_wind_mae_kt']:
            worse.append('wind')
    elif f['m4_track_skill_vs_cv_pct'] < 0:
        worse.append('track (no better than straight-line extrapolation)')
    if worse:
        return 'tested_weaker', "Tested; skill is clearly lower than in the Indian Ocean for " + ' and '.join(worse) + "."
    return 'tested', "Tested; skill is comparable to the Indian Ocean."


def run_score(out_dir, with_io_reference=True):
    print("\n" + "=" * 80)
    print("STAGE 3: SCORE EVERY FROZEN MODEL THE LIVE MAP USES, PER BASIN")
    print("=" * 80)
    df = load_extracted(out_dir)
    df, phase_model = predict_all(df)
    keep = ['row_key', 'ibtracs_sid', 'consensus_basin', 'time', 'LAT', 'LON', 'USA_WIND', 'ri_prob',
            'alert_L1', 'alert_L2', 'phase_m4', 'fusion_intensity_kt'] + \
           [c for c in df.columns if c.startswith(('m4_lat', 'm4_lon', 'map_wind_q50', 'map_radius'))]
    df[keep].to_parquet(os.path.join(out_dir, 'predictions.parquet'), index=False)

    ref = None
    if with_io_reference:
        try:
            io_df, _ = predict_all(load_io_reference())
            ref = {'ALL_IO_VAL': score_group(io_df)}
            for b in TRAINED_BASINS:
                ref[f'{b}_VAL'] = score_group(io_df[io_df['consensus_basin'] == b])
        except Exception as e:
            print(f"[!] Indian Ocean reference skipped ({type(e).__name__}: {e})")

    results = {}
    for b in EVAL_BASINS:
        g = df[df['consensus_basin'] == b]
        if len(g):
            results[b] = score_group(g)
            results[b]['status'], results[b]['summary'] = verdict(results[b], (ref or {}).get('ALL_IO_VAL'))
    other = sorted(set(df['consensus_basin']) - set(EVAL_BASINS))
    if other:
        print(f"[!] Basins present but not in the list scored: {other}")
    results['ALL_OTHER_BASINS'] = score_group(df)

    out = {
        'generated_utc': pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M'),
        'what': ("Frozen models (trained on Indian Ocean only) scored on past storms of every other basin, "
                 "using the same ERA5 + GridSat inputs they were trained on (SETCD). No refitting."),
        'phase_model_used': phase_model,
        'min_storms_for_tested': MIN_STORMS_FOR_TESTED,
        'basins': results,
        'indian_ocean_reference': ref,
        'reference_note': "Indian Ocean reference is the validation split (the test split stays locked); "
                          "val was used for some model choices, so it is mildly optimistic.",
    }
    with open(os.path.join(out_dir, 'basin_skill.json'), 'w') as f:
        json.dump(clean_json(out), f, indent=2)
    write_report(out, os.path.join(out_dir, 'report.md'))
    print(open(os.path.join(out_dir, 'report.md')).read())


def clean_json(o):
    """NaN -> null and numpy scalars -> Python, so the live map can read the file with plain json."""
    if isinstance(o, dict):
        return {k: clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if np.isnan(o) else float(o)
    return o


def write_report(out, path):
    def fmt(v, d=1):
        return '—' if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"
    cols = list(out['basins'].items()) + list((out['indian_ocean_reference'] or {}).items())
    L = ["# Phase 11: Frozen models on every basin", "", out['what'], "",
         f"Generated {out['generated_utc']} UTC. Phase model: `{out['phase_model_used']}`. {out['reference_note']}", ""]
    L += ["## Coverage", "", "| Group | Storms | Fixes | Status |", "|---|---:|---:|---|"]
    for k, b in cols:
        L.append(f"| {k} | {b['storms']:,} | {b['rows']:,} | {b.get('status', 'reference')} |")
    for h in HORIZONS:
        L += ["", f"## +{h}h forecast", "",
              "| Group | Fixes | Track err M4 (km) | Const. vel. (km) | Skill vs CV | Map wind MAE (kt) | Persistence (kt) | Wind bias (kt) | Wind 80% cover | Inside map circle |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for k, b in cols:
            e = b['forecast'].get(f'+{h}h')
            if e:
                L.append(f"| {k} | {e['n']:,} | {fmt(e['m4_track_km'])} | {fmt(e['const_velocity_track_km'])} | {fmt(e['m4_track_skill_vs_cv_pct'])}% | "
                         f"{fmt(e['map_wind_mae_kt'])} | {fmt(e['persistence_wind_mae_kt'])} | {fmt(e['map_wind_bias_kt'])} | "
                         f"{fmt(e['cqr80_coverage_delta_wind_pct'])}% | {fmt(e['map_circle_hit_pct'])}% |")
    L += ["", "## Rapid intensification and alerts (+24h)", "",
          "| Group | RI events | ROC-AUC | PR-AUC | Base rate | L1 POD / FAR | L2 POD / FAR (onset ≥64 kt) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, b in cols:
        r = b['ri_alerts']
        L.append(f"| {k} | {r['events']:,} | {fmt(r.get('roc_auc'), 3)} | {fmt(r.get('pr_auc'), 3)} | {fmt(100 * r['base_rate'] if 'base_rate' in r else None)}% | "
                 f"{fmt(r['L1_on_RI']['pod'], 2)} / {fmt(r['L1_on_RI']['far'], 2)} | {fmt(r['L2_on_hurricane_onset']['pod'], 2)} / {fmt(r['L2_on_hurricane_onset']['far'], 2)} |")
    L += ["", "## Life-cycle phase and satellite intensity", "",
          "| Group | Phase M4 acc | Phase M4 macro-F1 | Fusion MAE (kt) | Fusion bias (kt) | CNN MAE (kt) | ERA5-only MAE (kt) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, b in cols:
        p, i = b.get('phase', {}), b.get('intensity', {})
        L.append(f"| {k} | {fmt(p.get('phase_m4_accuracy_pct'))}% | {fmt(p.get('phase_m4_macro_f1'), 3)} | {fmt(i.get('fusion_mae_kt'))} | "
                 f"{fmt(i.get('fusion_bias_kt'))} | {fmt(i.get('cnn_mae_kt'))} | {fmt(i.get('era5_only_mae_kt'))} |")
    L += ["", "## Verdicts used by the live map", ""]
    for k, b in out['basins'].items():
        if 'status' in b:
            L.append(f"- **{BASIN_NAMES.get(k, k)} ({k})**: {b['summary']}")
    open(path, 'w').write('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser(description="Phase 11: score the frozen models on every non-Indian-Ocean basin")
    ap.add_argument('--stage', choices=['labels', 'extract', 'score', 'all'], default='all')
    ap.add_argument('--zips', nargs='*', help="Only these SETCD zips (smoke test)")
    ap.add_argument('--max-storms', type=int, help="At most this many storms per basin (smoke test)")
    ap.add_argument('--out-subdir', default='', help="Write under outputs/cross_basin/<subdir> (smoke test)")
    ap.add_argument('--no-io-reference', action='store_true')
    args = ap.parse_args()

    out_dir = os.path.join(OUTPUTS_DIR, 'cross_basin', args.out_subdir)
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, f"phase11_log_{time.strftime('%Y%m%d_%H%M%S')}.txt"), 'w')
    sys.stdout = _Tee(sys.__stdout__, log)
    print(f"Phase 11 cross-basin evaluation · {time.strftime('%Y-%m-%d %H:%M:%S')} · output {out_dir}")
    print(f"• Free disk: {free_gb(out_dir):.1f} GB")
    t0 = time.time()

    lab_path = os.path.join(out_dir, 'labels.parquet')
    if args.stage in ('labels', 'all'):
        labels = build_labels(out_dir, args.zips, args.max_storms)
    if args.stage in ('extract', 'all'):
        labels = labels if args.stage == 'all' else pd.read_parquet(lab_path)
        run_extract(out_dir, labels)
    if args.stage in ('score', 'all'):
        run_score(out_dir, with_io_reference=not args.no_io_reference)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min.")


if __name__ == '__main__':
    main()
