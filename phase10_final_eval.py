#!/usr/bin/env python3
"""
Phase 10: Final Evaluation Pipeline
===================================
Unified evaluation script for the frozen TC forecasting, intensity, phase,
and clustering models.

Usage:
    python phase10_final_eval.py --split val
    python phase10_final_eval.py --split test

Security & Integrity Constraints:
- In val mode: it is mathematically impossible to read, touch, score, or print test rows.
  All test rows are strictly excluded upon initial data loading.
- In test mode:
  1. Checks for FINAL_TEST_RUN_DONE.lock. If present, halts immediately.
  2. Checks for FINAL_TEST_RUN_APPROVED.txt. If absent, halts immediately.
  3. Verifies every single frozen artifact's SHA-256 against FREEZE_MANIFEST.md.
  4. After successful evaluation, writes FINAL_TEST_RUN_DONE.lock.
- NO model fitting is performed in this script; all models and calibrators are loaded
  strictly from outputs/frozen/.
"""

import os
os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib_cache'
import sys
import time
import json
import argparse
import hashlib
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, roc_auc_score,
    average_precision_score, brier_score_loss, confusion_matrix,
    accuracy_score, f1_score
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
CACHE_DIR = os.path.join(OUTPUTS_DIR, "cache")
FROZEN_DIR = os.path.join(OUTPUTS_DIR, "frozen")
MODEL_TABLE_PATH = os.path.join(OUTPUTS_DIR, "model_table_v2.parquet")
COMBINED_INDEX_PATH = os.path.join(CACHE_DIR, "combined_index.parquet")
SPLIT_ASSIGNMENT_PATH = os.path.join(OUTPUTS_DIR, "split_assignment.parquet")
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "FREEZE_MANIFEST.md")

LOCK_FILE = os.path.join(PROJECT_ROOT, "FINAL_TEST_RUN_DONE.lock")
APPROVAL_FILE = os.path.join(PROJECT_ROOT, "FINAL_TEST_RUN_APPROVED.txt")

from phase6a_forecasting_baselines import (
    haversine_distance_km,
    displacement_to_latlon,
    latlon_to_displacement_km,
    HORIZONS
)
from phase7c_advanced_intensity import FusionIntensityModel, IntensityCNN


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0)**2
    return 2.0 * R * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def bearing_deg(lat1, lon1, lat2, lon2):
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dlon = np.radians(lon2 - lon1)
    y = np.sin(dlon) * np.cos(phi2)
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlon)
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0

PHASES_4 = ['formation', 'developing', 'mature', 'decaying']
PHASE_MAP = {p: i for i, p in enumerate(PHASES_4)}


def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def calc_contingency(alerts, events):
    a = np.asarray(alerts).astype(int)
    e = np.asarray(events).astype(int)
    hits = int(np.sum((a == 1) & (e == 1)))
    misses = int(np.sum((a == 0) & (e == 1)))
    fa = int(np.sum((a == 1) & (e == 0)))
    cr = int(np.sum((a == 0) & (e == 0)))
    tot_alerts = hits + fa
    tot_events = hits + misses
    tot_non_events = fa + cr
    pod = hits / tot_events if tot_events > 0 else 0.0
    far = fa / tot_alerts if tot_alerts > 0 else 0.0
    pofd = fa / tot_non_events if tot_non_events > 0 else 0.0
    pss = pod - pofd
    return {
        'alerts_issued': tot_alerts,
        'hits': hits,
        'misses': misses,
        'false_alarms': fa,
        'correct_rejections': cr,
        'total_events': tot_events,
        'total_non_events': tot_non_events,
        'pod': pod,
        'far': far,
        'pofd': pofd,
        'pss': pss
    }


# =============================================================================
# MANIFEST INTEGRITY VERIFICATION
# =============================================================================
def verify_manifest():
    print("=" * 80)
    print("VERIFYING FROZEN ARTIFACT INTEGRITY AGAINST FREEZE_MANIFEST.MD")
    print("=" * 80)
    assert os.path.exists(MANIFEST_PATH), f"Missing manifest: {MANIFEST_PATH}"
    
    with open(MANIFEST_PATH, 'r') as f:
        lines = f.readlines()
        
    artifact_hashes = {}
    table_started = False
    for line in lines:
        if "| Artifact Filename |" in line:
            table_started = True
            continue
        if table_started and line.startswith("| `"):
            parts = [p.strip().replace('`', '') for p in line.split('|')[1:-1]]
            fname, rel_path, size_bytes, sha = parts[0], parts[1], parts[2], parts[3]
            artifact_hashes[rel_path] = sha
        elif table_started and line.strip() == "":
            table_started = False
            
    print(f"• Cataloged {len(artifact_hashes)} frozen artifacts in manifest.")
    mismatches = []
    for rel_path, expected_sha in artifact_hashes.items():
        full_path = os.path.join(PROJECT_ROOT, rel_path)
        if not os.path.exists(full_path):
            mismatches.append(f"MISSING: {rel_path}")
            continue
        actual_sha = sha256_file(full_path)
        if actual_sha != expected_sha:
            mismatches.append(f"SHA MISMATCH: {rel_path} (Expected {expected_sha}, got {actual_sha})")
            
    if mismatches:
        for m in mismatches:
            print(f"  [!] {m}")
        raise RuntimeError(f"Manifest verification failed with {len(mismatches)} errors!")
        
    print(f"• [x] All {len(artifact_hashes)} frozen artifact hashes match perfectly.")
    
    # Verify split assignment SHA
    actual_split_sha = sha256_file(SPLIT_ASSIGNMENT_PATH)
    expected_split_sha = "01b7c32388c9c4bb32423c5720785710a3806c649abb872c1104d9a293f7a5d3"
    assert actual_split_sha == expected_split_sha, f"Split assignment table hash altered! {actual_split_sha}"
    print(f"• [x] Split assignment table hash verified: {actual_split_sha}")


# =============================================================================
# DATA LOADER & RIGID LEAKAGE ISOLATION
# =============================================================================
def load_evaluation_data(split):
    print("\n" + "=" * 80)
    print(f"LOADING EVALUATION DATA FOR SPLIT: {split.upper()}")
    print("=" * 80)
    
    model_df = pd.read_parquet(MODEL_TABLE_PATH)
    model_df['orig_model_idx'] = np.arange(len(model_df))
    
    # RIGID LEAKAGE ISOLATION: In val mode, filter out test split IMMEDIATELY!
    if split == 'val':
        print("• Enforcing strict split isolation: Purging all 'test' split rows prior to processing.")
        df = model_df[model_df['split'] != 'test'].copy()
        assert (df['split'] == 'test').sum() == 0, "CRITICAL ERROR: Test rows present in memory!"
        assert 'test' not in df['split'].values, "CRITICAL ERROR: Test split detected!"
        print(f"• Test split rows strictly excluded: 0 test rows in memory.")
    elif split == 'test':
        df = model_df.copy()
    else:
        raise ValueError(f"Unknown split: {split}")
        
    # Exclude unlocated rows
    df = df[df['LAT'].notna()].copy().reset_index(drop=True)
    df['time'] = pd.to_datetime(df['iso_time'])
    
    # Temporal & Basin features
    df['hour'] = df['time'].dt.hour
    df['hour_sin'] = np.sin(2.0 * np.pi * df['hour'] / 24.0)
    df['hour_cos'] = np.cos(2.0 * np.pi * df['hour'] / 24.0)
    df['doy'] = df['time'].dt.dayofyear
    df['doy_sin'] = np.sin(2.0 * np.pi * df['doy'] / 365.25)
    df['doy_cos'] = np.cos(2.0 * np.pi * df['doy'] / 365.25)
    df['is_si'] = (df['consensus_basin'] == 'SI').astype(float)
    df['current_usa_wind'] = df['USA_WIND']
    
    first_times = df.groupby('ibtracs_sid')['time'].transform('min')
    df['storm_age_hours'] = (df['time'] - first_times).dt.total_seconds() / 3600.0
    
    # Fast storm lookups for lags
    storm_lookups = {}
    for sid, grp in df.groupby('ibtracs_sid'):
        storm_lookups[sid] = grp.set_index('time')[['LAT', 'LON', 'USA_WIND']].to_dict('index')
        
    for h in [6, 12, 24]:
        dn_list, de_list, dw_list = [], [], []
        for _, row in df[['ibtracs_sid', 'time', 'LAT', 'LON', 'USA_WIND']].iterrows():
            sid = row['ibtracs_sid']
            t = row['time']
            smap = storm_lookups[sid]
            t_prev = t - pd.Timedelta(hours=h)
            if t_prev in smap:
                p_rec = smap[t_prev]
                dn, de = latlon_to_displacement_km(p_rec['LAT'], p_rec['LON'], row['LAT'], row['LON'])
                dw = (row['USA_WIND'] - p_rec['USA_WIND']) if (pd.notna(row['USA_WIND']) and pd.notna(p_rec['USA_WIND'])) else np.nan
                dn_list.append(dn); de_list.append(de); dw_list.append(dw)
            else:
                dn_list.append(np.nan); de_list.append(np.nan); dw_list.append(np.nan)
        df[f'disp_north_prev{h}h'] = dn_list
        df[f'disp_east_prev{h}h'] = de_list
        df[f'delta_wind_prev{h}h'] = dw_list
        
    # Targets
    for h in HORIZONS:
        dn_targ, de_targ = latlon_to_displacement_km(
            df['LAT'], df['LON'],
            df[f'lat_lead_{h}h'], df[f'lon_lead_{h}h']
        )
        df[f'target_disp_north_{h}h'] = np.where(df[f'lat_lead_{h}h'].notna(), dn_targ, np.nan)
        df[f'target_disp_east_{h}h'] = np.where(df[f'lon_lead_{h}h'].notna(), de_targ, np.nan)
        df[f'target_delta_wind_{h}h'] = np.where(
            df[f'wind_lead_{h}h'].notna() & df['USA_WIND'].notna(),
            df[f'wind_lead_{h}h'] - df['USA_WIND'],
            np.nan
        )
        
    # Merge ERA5 features via combined_index
    ci = pd.read_parquet(COMBINED_INDEX_PATH)
    era5_cols = [
        'shear_mag_kt', 'shear_u_ms', 'shear_v_ms', 'steer_u_ms', 'steer_v_ms',
        'steer_spd_kt', 'q700_ring_gkg', 'min_msl_hpa', 'max_wind10_kt', 'mean_wind10_kt',
        'mean_t2m_c', 't300_center_c', 'warm_core_k', 'vort850_1e5s', 'vort850_peak_1e5s'
    ]
    era5_dfs = []
    qc_dfs = []
    # Why: a missing cache folder would silently turn its ERA5/IR features into NaN,
    # so stop here instead of producing quietly degraded results.
    _missing = [f for f in sorted(ci['cache_folder'].unique())
                if not all(os.path.exists(os.path.join(CACHE_DIR, f, n)) for n in ('era5_features.parquet', 'qc.parquet', 'ir.npy'))]
    if _missing:
        raise FileNotFoundError(f"Cache incomplete: {len(_missing)} folder(s) missing files under {CACHE_DIR}: {_missing}")
    for fldr in sorted(ci['cache_folder'].unique()):
        p = os.path.join(CACHE_DIR, fldr, 'era5_features.parquet')
        if os.path.exists(p):
            e = pd.read_parquet(p)
            e['cache_folder'] = fldr
            e['row_idx'] = np.arange(len(e))
            era5_dfs.append(e[['cache_folder', 'row_idx'] + era5_cols])
        qp = os.path.join(CACHE_DIR, fldr, 'qc.parquet')
        if os.path.exists(qp):
            q = pd.read_parquet(qp)
            q['cache_folder'] = fldr
            qc_dfs.append(q[['cache_folder', 'row_idx', 'ir_nan_fraction_raw']])
            
    all_era5 = pd.concat(era5_dfs, ignore_index=True)
    all_qc = pd.concat(qc_dfs, ignore_index=True)
    ci = ci.merge(all_era5, left_on=['cache_folder', 'cache_row_idx'], right_on=['cache_folder', 'row_idx'], how='left')
    ci = ci.merge(all_qc, left_on=['cache_folder', 'cache_row_idx'], right_on=['cache_folder', 'row_idx'], how='left')
    
    df = df.merge(ci[['model_row_idx', 'cache_folder', 'cache_row_idx', 'ir_all_missing', 'ir_nan_fraction_raw'] + era5_cols], left_on='orig_model_idx', right_on='model_row_idx', how='left')
    
    # Feature sets
    history_features = [
        'LAT', 'LON', 'hour_sin', 'hour_cos', 'doy_sin', 'doy_cos', 'is_si',
        'current_usa_wind', 'storm_age_hours',
        'disp_north_prev6h', 'disp_east_prev6h', 'delta_wind_prev6h',
        'disp_north_prev12h', 'disp_east_prev12h', 'delta_wind_prev12h',
        'disp_north_prev24h', 'disp_east_prev24h', 'delta_wind_prev24h'
    ]
    all_features = history_features + era5_cols
    
    # Filter strictly to target split
    eval_df = df[df['split'] == split].copy().reset_index(drop=True)
    print(f"• Filtered working evaluation split '{split}': {len(eval_df):,d} crops across {eval_df['ibtracs_sid'].nunique():,d} storms.")
    
    return eval_df, history_features, era5_cols, all_features


# =============================================================================
# EVALUATION MODULES
# =============================================================================

def evaluate_forecasting(eval_df, history_features, all_features):
    print("\n" + "=" * 80)
    print("1. EVALUATION: FORECASTING POSITION ERROR & WIND MAE (+6, +12, +24 h)")
    print("=" * 80)
    
    results = {}
    
    for h in HORIZONS:
        print(f"\n==================== Lead Horizon +{h:02d}h ====================")
        # Evaluation rows matching Phase 6a unified criteria:
        # Both position lead and wind lead and current USA_WIND must be present
        eval_mask = eval_df[f'lat_lead_{h}h'].notna() & eval_df[f'wind_lead_{h}h'].notna() & eval_df['USA_WIND'].notna()
        sub = eval_df[eval_mask].copy().reset_index(drop=True)
        n_eval = len(sub)
        print(f"• Evaluation crops at +{h}h: {n_eval:,d} across {sub['ibtracs_sid'].nunique():,d} storms.")
        
        true_lat = sub[f'lat_lead_{h}h'].values
        true_lon = sub[f'lon_lead_{h}h'].values
        true_wind = sub[f'wind_lead_{h}h'].values
        curr_lat = sub['LAT'].values
        curr_lon = sub['LON'].values
        curr_wind = sub['USA_WIND'].values
        
        # 1. Model 1: Persistence
        m1_pred_lat = curr_lat
        m1_pred_lon = curr_lon
        m1_pred_wind = curr_wind
        
        # 2. Model 2: Constant Velocity
        step = float(h) / 6.0
        prev_dn = sub['disp_north_prev6h'].values
        prev_de = sub['disp_east_prev6h'].values
        m2_dn = np.where(np.isnan(prev_dn), 0.0, step * prev_dn)
        m2_de = np.where(np.isnan(prev_de), 0.0, step * prev_de)
        m2_pred_lat, m2_pred_lon = displacement_to_latlon(curr_lat, curr_lon, m2_dn, m2_de)
        m2_pred_wind = curr_wind
        
        # 3. Model 3: History-Only (Frozen Regressors)
        reg_m3_dn = joblib.load(os.path.join(FROZEN_DIR, f"forecast_m3_hist_disp_north_{h}h.joblib"))
        reg_m3_de = joblib.load(os.path.join(FROZEN_DIR, f"forecast_m3_hist_disp_east_{h}h.joblib"))
        reg_m3_dw = joblib.load(os.path.join(FROZEN_DIR, f"forecast_m3_hist_delta_wind_{h}h.joblib"))
        
        m3_dn = reg_m3_dn.predict(sub[history_features])
        m3_de = reg_m3_de.predict(sub[history_features])
        m3_dw = reg_m3_dw.predict(sub[history_features])
        m3_pred_lat, m3_pred_lon = displacement_to_latlon(curr_lat, curr_lon, m3_dn, m3_de)
        m3_pred_wind = curr_wind + m3_dw
        
        # 4. Model 4: History+ERA5 (Frozen Regressors)
        reg_m4_dn = joblib.load(os.path.join(FROZEN_DIR, f"forecast_m4_era5_disp_north_{h}h.joblib"))
        reg_m4_de = joblib.load(os.path.join(FROZEN_DIR, f"forecast_m4_era5_disp_east_{h}h.joblib"))
        reg_m4_dw = joblib.load(os.path.join(FROZEN_DIR, f"forecast_m4_era5_delta_wind_{h}h.joblib"))
        
        m4_dn = reg_m4_dn.predict(sub[all_features])
        m4_de = reg_m4_de.predict(sub[all_features])
        m4_dw = reg_m4_dw.predict(sub[all_features])
        m4_pred_lat, m4_pred_lon = displacement_to_latlon(curr_lat, curr_lon, m4_dn, m4_de)
        m4_pred_wind = curr_wind + m4_dw
        
        model_preds = {
            'Persistence (M1)': (m1_pred_lat, m1_pred_lon, m1_pred_wind),
            'Constant Velocity (M2)': (m2_pred_lat, m2_pred_lon, m2_pred_wind),
            'History-Only (M3)': (m3_pred_lat, m3_pred_lon, m3_pred_wind),
            'History+ERA5 (M4)': (m4_pred_lat, m4_pred_lon, m4_pred_wind),
        }
        
        for b_name in ['ALL', 'NI', 'SI']:
            b_mask = (sub['consensus_basin'] == b_name).values if b_name != 'ALL' else np.ones(n_eval, dtype=bool)
            n_b = int(b_mask.sum())
            print(f"\n--- Basin: {b_name} ({n_b:,d} crops) ---")
            print(f"{'Model':<24} | {'Pos Mean (km)':>14} | {'Pos Med (km)':>13} | {'Wind MAE (kt)':>14} | {'Wind Bias (kt)':>14}")
            print(f"{'-'*24}-|-{'-'*14}-|-{'-'*13}-|-{'-'*14}-|-{'-'*14}")
            
            for m_name, (plat, plon, pwind) in model_preds.items():
                pos_err = haversine_distance_km(true_lat[b_mask], true_lon[b_mask], plat[b_mask], plon[b_mask])
                w_mae = mean_absolute_error(true_wind[b_mask], pwind[b_mask])
                w_bias = float(np.mean(pwind[b_mask] - true_wind[b_mask]))
                pos_mean = float(np.mean(pos_err))
                pos_med = float(np.median(pos_err))
                
                results[(h, b_name, m_name)] = {
                    'pos_mean_km': pos_mean, 'pos_med_km': pos_med,
                    'wind_mae_kt': w_mae, 'wind_bias_kt': w_bias, 'n': n_b
                }
                print(f"{m_name:<24} | {pos_mean:14.2f} | {pos_med:13.2f} | {w_mae:14.2f} | {w_bias:+14.2f}")
                
    return results


def evaluate_conformal(eval_df, all_features):
    print("\n" + "=" * 80)
    print("2. EVALUATION: CONFORMAL UNCERTAINTY RANGES (80% TARGET COVERAGE)")
    print("=" * 80)
    
    with open(os.path.join(FROZEN_DIR, "cqr_deltas.json"), 'r') as f:
        deltas = json.load(f)
        
    targets = [
        ('target_disp_north', 'disp_north', 'km'),
        ('target_disp_east', 'disp_east', 'km'),
        ('target_delta_wind', 'delta_wind', 'kt')
    ]
    
    results = {}
    
    for h in HORIZONS:
        print(f"\n==================== Lead Horizon +{h:02d}h ====================")
        eval_mask = eval_df[f'lat_lead_{h}h'].notna() & eval_df[f'wind_lead_{h}h'].notna() & eval_df['USA_WIND'].notna()
        sub = eval_df[eval_mask].copy().reset_index(drop=True)
        n_eval = len(sub)
        
        for targ_col, targ_key, unit in targets:
            col_name = f'{targ_col}_{h}h'
            y_true = sub[col_name].values
            
            # Load frozen quantile regressors
            reg_q10 = joblib.load(os.path.join(FROZEN_DIR, f"cqr_reg_{targ_key}_{h}h_q10.joblib"))
            reg_q50 = joblib.load(os.path.join(FROZEN_DIR, f"cqr_reg_{targ_key}_{h}h_q50.joblib"))
            reg_q90 = joblib.load(os.path.join(FROZEN_DIR, f"cqr_reg_{targ_key}_{h}h_q90.joblib"))
            
            raw_q10 = reg_q10.predict(sub[all_features])
            raw_q50 = reg_q50.predict(sub[all_features])
            raw_q90 = reg_q90.predict(sub[all_features])
            
            targ_deltas = deltas[str(h)][targ_key]
            delta_vec = np.array([targ_deltas.get(b, targ_deltas['ALL']) for b in sub['consensus_basin'].values])
            
            cqr_mat = np.column_stack([
                raw_q10 - delta_vec,
                raw_q50,
                raw_q90 + delta_vec
            ])
            cqr_mat = np.sort(cqr_mat, axis=1)
            q10_cqr = cqr_mat[:, 0]
            q90_cqr = cqr_mat[:, 2]
            
            covered = (y_true >= q10_cqr) & (y_true <= q90_cqr)
            widths = q90_cqr - q10_cqr
            
            print(f"\nTarget: {targ_key} (+{h}h, {unit}):")
            print(f"{'Basin':<10} | {'Coverage (Truth in [q10, q90])':>32} | {'Mean Width':>16} | {'Median Width':>16}")
            print(f"{'-'*10}-|-{'-'*32}-|-{'-'*16}-|-{'-'*16}")
            
            for b_name in ['ALL', 'NI', 'SI']:
                b_mask = (sub['consensus_basin'] == b_name).values if b_name != 'ALL' else np.ones(n_eval, dtype=bool)
                cov_val = float(covered[b_mask].mean()) * 100.0
                mean_w = float(widths[b_mask].mean())
                med_w = float(np.median(widths[b_mask]))
                n_b = int(b_mask.sum())
                hits = int(covered[b_mask].sum())
                cov_str = f"{hits:,d} / {n_b:,d} ({cov_val:5.2f}%)"
                
                results[(h, targ_key, b_name)] = {
                    'coverage_pct': cov_val, 'mean_width': mean_w, 'med_width': med_w,
                    'hits': hits, 'n': n_b
                }
                print(f"{b_name:<10} | {cov_str:>32} | {mean_w:13.2f} {unit} | {med_w:13.2f} {unit}")
                
    return results


def evaluate_ri_and_alerts(eval_df, all_features):
    print("\n" + "=" * 80)
    print("3. EVALUATION: RAPID INTENSIFICATION (RI) & OPERATIONAL ALERT RULES")
    print("=" * 80)
    
    # Lead +24h evaluation rows
    eval_mask = eval_df['lat_lead_24h'].notna() & eval_df['wind_lead_24h'].notna() & eval_df['USA_WIND'].notna()
    sub = eval_df[eval_mask].copy().reset_index(drop=True)
    n_eval = len(sub)
    n_storms = sub['ibtracs_sid'].nunique()
    print(f"• Evaluation crops at +24h: {n_eval:,d} across {n_storms} storms.")
    
    y_ri = sub['rapid_intensification'].astype(int).values
    curr_wind = sub['USA_WIND'].values
    lead_wind = sub['wind_lead_24h'].values
    
    # -------------------------------------------------------------------------
    # A. Clean RI Classifier Evaluation
    # -------------------------------------------------------------------------
    clf_ri = joblib.load(os.path.join(FROZEN_DIR, "ri_classifier_full_clean.joblib"))
    iso_ri = joblib.load(os.path.join(FROZEN_DIR, "ri_isotonic_calibrator_clean.joblib"))
    with open(os.path.join(FROZEN_DIR, "alert_thresholds.json"), 'r') as f:
        thresh = json.load(f)
    t1 = thresh['t1_clean']
    
    p_raw = clf_ri.predict_proba(sub[all_features])[:, 1]
    p_cal = np.clip(iso_ri.predict(p_raw), 0.0, 1.0)
    
    roc_auc = roc_auc_score(y_ri, p_cal)
    pr_auc = average_precision_score(y_ri, p_cal)
    brier = brier_score_loss(y_ri, p_cal)
    base_rate = float(np.mean(y_ri))
    brier_clim = base_rate * (1.0 - base_rate)
    bss = 1.0 - (brier / brier_clim) if brier_clim > 0 else 0.0
    
    print("\n--- RI Model Metrics (+24h Lead) ---")
    print(f"• Event Count:      {y_ri.sum():,d} / {n_eval:,d} ({base_rate*100:.2f}%)")
    print(f"• ROC-AUC:          {roc_auc:.4f}")
    print(f"• PR-AUC:           {pr_auc:.4f}")
    print(f"• Brier Score:      {brier:.4f}")
    print(f"• Brier Skill Score:{bss:+.4f}")
    
    # Reliability Table
    print("\n--- RI Reliability Calibration Table ---")
    print(f"{'Bin Range':<16} | {'Crops in Bin':>14} | {'Mean Pred Prob':>16} | {'Observed Frequency':>24}")
    print(f"{'-'*16}-|-{'-'*14}-|-{'-'*16}-|-{'-'*24}")
    bins_p = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 1.0]
    for b_idx in range(len(bins_p) - 1):
        low, high = bins_p[b_idx], bins_p[b_idx+1]
        m_bin = (p_cal >= low) & (p_cal < high) if b_idx < len(bins_p) - 2 else (p_cal >= low) & (p_cal <= high)
        n_b = int(m_bin.sum())
        if n_b > 0:
            mean_p = float(p_cal[m_bin].mean())
            obs_f = float(y_ri[m_bin].mean())
            obs_str = f"{int(y_ri[m_bin].sum()):,d} / {n_b:,d} ({obs_f*100:5.2f}%)"
            print(f"[{low:.2f}, {high:.2f}){' ' if high<1 else ']':<5} | {n_b:14,d} | {mean_p*100:15.2f}% | {obs_str:>24}")
            
    # -------------------------------------------------------------------------
    # B. Operational Alert Rules Evaluation (E1 and E2-onset)
    # -------------------------------------------------------------------------
    # Conformal q90 forecast wind at +24h
    reg_dw_q90 = joblib.load(os.path.join(FROZEN_DIR, "cqr_reg_delta_wind_24h_q90.joblib"))
    with open(os.path.join(FROZEN_DIR, "cqr_deltas.json"), 'r') as f:
        cqr_deltas = json.load(f)
    delta_w_vec = np.array([cqr_deltas['24']['delta_wind'].get(b, cqr_deltas['24']['delta_wind']['ALL']) for b in sub['consensus_basin'].values])
    fc_q90_wind = curr_wind + reg_dw_q90.predict(sub[all_features]) + delta_w_vec
    
    # Define rules
    alert_l1 = (p_cal >= t1)
    alert_l2 = (fc_q90_wind >= 64.0)
    alert_l3 = (alert_l1 & alert_l2)
    alert_b1 = (curr_wind >= 50.0)
    alert_b2 = (curr_wind >= 35.0) & (sub['delta_wind_prev12h'] >= 10.0).fillna(False).values
    
    sub['alert_L1'] = alert_l1.astype(int)
    sub['alert_L2'] = alert_l2.astype(int)
    sub['alert_L3'] = alert_l3.astype(int)
    sub['alert_B1'] = alert_b1.astype(int)
    sub['alert_B2'] = alert_b2.astype(int)
    
    # Events
    sub['event_E1'] = y_ri
    sub['event_E2_onset'] = ((curr_wind < 64.0) & (lead_wind >= 64.0)).astype(int)
    
    rules = [
        ('L1 (Watch: RI Prob >= t1)', 'alert_L1'),
        ('L2 (Warning: q90 Wind >= 64kt)', 'alert_L2'),
        ('L3 (Urgent: L1 and L2)', 'alert_L3'),
        ('B1 (Baseline: Current >= 50kt)', 'alert_B1'),
        ('B2 (Baseline: Current >= 35kt & Δ12h >= 10kt)', 'alert_B2'),
    ]
    
    # 1. Event E1 Evaluation
    print("\n" + "=" * 80)
    print(f"EVENT E1: RAPID INTENSIFICATION ({y_ri.sum():,d} / {n_eval:,d} Crops, {y_ri.sum()/n_eval*100:.2f}%)")
    print("=" * 80)
    print(f"{'Rule':<44} | {'Alerts Issued':>16} | {'Hits / Events (POD)':>22} | {'FA / Alerts (FAR)':>20} | {'POFD':>10} | {'Peirce':>10}")
    print(f"{'-'*44}-|-{'-'*16}-|-{'-'*22}-|-{'-'*20}-|-{'-'*10}-|-{'-'*10}")
    for r_name, r_col in rules:
        m = calc_contingency(sub[r_col].values, sub['event_E1'].values)
        al_str = f"{m['alerts_issued']:,d} / {n_eval:,d} ({m['alerts_issued']/n_eval*100:.2f}%)"
        hits_str = f"{m['hits']:,d} / {m['total_events']:,d} ({m['pod']*100:.2f}%)"
        far_str = f"{m['false_alarms']:,d} / {m['alerts_issued']:,d} ({m['far']*100:.2f}%)"
        print(f"{r_name:<44} | {al_str:>16} | {hits_str:>22} | {far_str:>20} | {m['pofd']*100:9.2f}% | {m['pss']:+10.4f}")
        
    # 2. Event E2-onset Evaluation (Evaluated on rows with current_usa_wind < 64 kt)
    mask_lt64 = (sub['USA_WIND'] < 64.0)
    sub_lt64 = sub[mask_lt64].copy().reset_index(drop=True)
    n_lt64 = len(sub_lt64)
    n_e2_on = int(sub_lt64['event_E2_onset'].sum())
    
    print("\n" + "=" * 80)
    print(f"EVENT E2-ONSET: REACHING >= 64 KT FROM < 64 KT ({n_e2_on:,d} / {n_lt64:,d} Crops, {n_e2_on/n_lt64*100:.2f}%)")
    print("=" * 80)
    print(f"{'Rule':<44} | {'Alerts Issued':>16} | {'Hits / Events (POD)':>22} | {'FA / Alerts (FAR)':>20} | {'POFD':>10} | {'Peirce':>10}")
    print(f"{'-'*44}-|-{'-'*16}-|-{'-'*22}-|-{'-'*20}-|-{'-'*10}-|-{'-'*10}")
    for r_name, r_col in rules:
        m = calc_contingency(sub_lt64[r_col].values, sub_lt64['event_E2_onset'].values)
        al_str = f"{m['alerts_issued']:,d} / {n_lt64:,d} ({m['alerts_issued']/n_lt64*100:.2f}%)"
        hits_str = f"{m['hits']:,d} / {n_e2_on:,d} ({m['pod']*100:.2f}%)"
        far_str = f"{m['false_alarms']:,d} / {m['alerts_issued']:,d} ({m['far']*100:.2f}%)" if m['alerts_issued'] > 0 else "0/0 (0.00%)"
        print(f"{r_name:<44} | {al_str:>16} | {hits_str:>22} | {far_str:>20} | {m['pofd']*100:9.2f}% | {m['pss']:+10.4f}")

    # Lead Times, Unalerted Storms & Alert Burden
    print("\n--- Storm-Level Event Detection, Lead Times, and Alert Burden ---")
    for ev_name, ev_col, ev_sub in [('E1 (Rapid Intensification)', 'event_E1', sub), ('E2-onset (Onset to >=64 kt)', 'event_E2_onset', sub)]:
        ev_storms = ev_sub.groupby('ibtracs_sid')[ev_col].max()
        event_sids = ev_storms[ev_storms == 1].index.tolist()
        n_ev_storms = len(event_sids)
        print(f"\nEvent: {ev_name} ({n_ev_storms} / {n_storms} storms)")
        print(f"{'Rule':<44} | {'Alerted Storms':>16} | {'Never Alerted':>18} | {'Lead Time Med [IQR]':>22} | {'Alerts/Storm':>16}")
        print(f"{'-'*44}-|-{'-'*16}-|-{'-'*18}-|-{'-'*22}-|-{'-'*16}")
        
        for r_name, r_col in rules:
            never_alerted = 0
            leads = []
            for sid in event_sids:
                sdf = ev_sub[ev_sub['ibtracs_sid'] == sid].sort_values('time')
                first_ev_t = pd.to_datetime(sdf[sdf[ev_col] == 1]['time'].iloc[0])
                alert_rows = sdf[sdf[r_col] == 1]
                if len(alert_rows) == 0:
                    never_alerted += 1
                else:
                    first_al_t = pd.to_datetime(alert_rows['time'].iloc[0])
                    leads.append((first_ev_t - first_al_t).total_seconds() / 3600.0)
                    
            tot_al = int(ev_sub[r_col].sum())
            al_per_storm = tot_al / n_storms
            med_lead = float(np.median(leads)) if len(leads) > 0 else np.nan
            p25_lead = float(np.percentile(leads, 25)) if len(leads) > 0 else np.nan
            p75_lead = float(np.percentile(leads, 75)) if len(leads) > 0 else np.nan
            
            al_str = f"{len(leads)} / {n_ev_storms} ({len(leads)/n_ev_storms*100:.1f}%)"
            never_str = f"{never_alerted} / {n_ev_storms} ({never_alerted/n_ev_storms*100:.1f}%)"
            lead_str = f"{med_lead:+.1f}h [{p25_lead:+.1f}h, {p75_lead:+.1f}h]" if not np.isnan(med_lead) else "N/A"
            b_str = f"{al_per_storm:.2f} ({tot_al}/{n_storms})"
            print(f"{r_name:<44} | {al_str:>16} | {never_str:>18} | {lead_str:>22} | {b_str:>16}")

    # Bootstrap Differences (1,000 Replicates by Storm)
    print("\n--- Storm-Level Bootstrap Differences (1,000 Replicates by Storm) ---")
    val_sids = sub['ibtracs_sid'].unique()
    sid_to_rows = {sid: np.where(sub['ibtracs_sid'].values == sid)[0] for sid in val_sids}
    sid_to_rows_lt64 = {sid: np.where(sub_lt64['ibtracs_sid'].values == sid)[0] for sid in sub_lt64['ibtracs_sid'].unique()}
    
    rng = np.random.RandomState(42)
    boot_l1_b2_e1 = []
    boot_l2_b1_e2on = []
    boot_l2_b2_e2on = []
    
    for _ in range(1000):
        # E1: L1 minus B2
        s_sids = rng.choice(val_sids, size=len(val_sids), replace=True)
        s_rows = np.concatenate([sid_to_rows[sid] for sid in s_sids])
        m_l1 = calc_contingency(sub['alert_L1'].values[s_rows], sub['event_E1'].values[s_rows])
        m_b2 = calc_contingency(sub['alert_B2'].values[s_rows], sub['event_E1'].values[s_rows])
        boot_l1_b2_e1.append(m_l1['pss'] - m_b2['pss'])
        
        # E2-onset: L2 minus B1 and L2 minus B2
        s_sids_lt64 = rng.choice(sub_lt64['ibtracs_sid'].unique(), size=sub_lt64['ibtracs_sid'].nunique(), replace=True)
        s_rows_lt64 = np.concatenate([sid_to_rows_lt64[sid] for sid in s_sids_lt64])
        m_l2_on = calc_contingency(sub_lt64['alert_L2'].values[s_rows_lt64], sub_lt64['event_E2_onset'].values[s_rows_lt64])
        m_b1_on = calc_contingency(sub_lt64['alert_B1'].values[s_rows_lt64], sub_lt64['event_E2_onset'].values[s_rows_lt64])
        m_b2_on = calc_contingency(sub_lt64['alert_B2'].values[s_rows_lt64], sub_lt64['event_E2_onset'].values[s_rows_lt64])
        boot_l2_b1_e2on.append(m_l2_on['pss'] - m_b1_on['pss'])
        boot_l2_b2_e2on.append(m_l2_on['pss'] - m_b2_on['pss'])
        
    print(f"• L1 minus B2 on E1:       {np.mean(boot_l1_b2_e1):+.4f} [95% CI: {np.percentile(boot_l1_b2_e1, 2.5):+.4f}, {np.percentile(boot_l1_b2_e1, 97.5):+.4f}] (Excludes 0? {'YES' if np.percentile(boot_l1_b2_e1, 2.5)>0 or np.percentile(boot_l1_b2_e1, 97.5)<0 else 'NO'})")
    print(f"• L2 minus B1 on E2-onset: {np.mean(boot_l2_b1_e2on):+.4f} [95% CI: {np.percentile(boot_l2_b1_e2on, 2.5):+.4f}, {np.percentile(boot_l2_b1_e2on, 97.5):+.4f}] (Excludes 0? {'YES' if np.percentile(boot_l2_b1_e2on, 2.5)>0 or np.percentile(boot_l2_b1_e2on, 97.5)<0 else 'NO'})")
    print(f"• L2 minus B2 on E2-onset: {np.mean(boot_l2_b2_e2on):+.4f} [95% CI: {np.percentile(boot_l2_b2_e2on, 2.5):+.4f}, {np.percentile(boot_l2_b2_e2on, 97.5):+.4f}] (Excludes 0? {'YES' if np.percentile(boot_l2_b2_e2on, 2.5)>0 or np.percentile(boot_l2_b2_e2on, 97.5)<0 else 'NO'})")


def evaluate_intensity(eval_df):
    print("\n" + "=" * 80)
    print("4. EVALUATION: SATELLITE INTENSITY ESTIMATION (CNN & FUSION ENSEMBLES)")
    print("=" * 80)
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"• PyTorch Compute Device: {device}")
    
    # Filter usable crops with USA_WIND present
    usable_mask = (~eval_df['ir_all_missing']) & (eval_df['ir_nan_fraction_raw'] <= 0.05) & eval_df['USA_WIND'].notna()
    sub = eval_df[usable_mask].copy().reset_index(drop=True)
    n_usable = len(sub)
    n_storms = sub['ibtracs_sid'].nunique()
    print(f"• Usable evaluation crops with ground-truth wind: {n_usable:,d} across {n_storms:,d} storms.")
    
    # Load IR Normalization & ERA5 Standardization
    norm_df = pd.read_parquet(os.path.join(FROZEN_DIR, "ir_normalization.parquet"))
    train_mean_ir = float(norm_df['train_mean_k'].iloc[0])
    train_std_ir = float(norm_df['train_std_k'].iloc[0])
    
    with open(os.path.join(FROZEN_DIR, "era5_standardization.json"), 'r') as f:
        era5_stats = json.load(f)
    era5_cols = era5_stats['features']
    e_mean = np.array([era5_stats['mean'][c] for c in era5_cols], dtype=np.float32)
    e_std = np.array([era5_stats['std'][c] for c in era5_cols], dtype=np.float32)
    
    # Load IR arrays via mmap
    sub['sub_pos'] = np.arange(len(sub))
    ir_arr = np.empty((len(sub), 96, 96), dtype=np.float16)
    for fldr, grp in sub.groupby('cache_folder'):
        p = os.path.join(CACHE_DIR, fldr, 'ir.npy')
        mmap = np.load(p, mmap_mode='r')
        ir_arr[grp['sub_pos'].values] = mmap[grp['cache_row_idx'].values]
        
    X_norm = torch.from_numpy((ir_arr.astype(np.float32) - train_mean_ir) / train_std_ir).unsqueeze(1)
    X_era5 = torch.from_numpy((sub[era5_cols].values.astype(np.float32) - e_mean) / e_std)
    
    # 1. Fusion Ensemble (seeds 42, 1, 2)
    fusion_ckpts = ['intensity_fusion_seed42.pt', 'intensity_fusion_seed1.pt', 'intensity_fusion_seed2.pt']
    fusion_preds = []
    with torch.no_grad():
        for ckpt in fusion_ckpts:
            m = FusionIntensityModel(dropout_rate=0.3).to(device)
            m.load_state_dict(torch.load(os.path.join(FROZEN_DIR, ckpt), map_location=device))
            m.eval()
            preds = []
            for b in range(0, len(sub), 128):
                bx = X_norm[b:b+128].to(device)
                be = X_era5[b:b+128].to(device)
                out = m(bx, be) * 100.0
                preds.append(out.cpu().numpy().flatten())
            fusion_preds.append(np.concatenate(preds))
    pred_fusion = np.mean(fusion_preds, axis=0)
    
    # 2. CNN Ensemble (seeds 42, 1, 2)
    cnn_ckpts = ['intensity_cnn_seed42.pt', 'intensity_cnn_seed1.pt', 'intensity_cnn_seed2.pt']
    cnn_preds = []
    with torch.no_grad():
        for ckpt in cnn_ckpts:
            m = IntensityCNN(dropout_rate=0.3).to(device)
            m.load_state_dict(torch.load(os.path.join(FROZEN_DIR, ckpt), map_location=device))
            m.eval()
            preds = []
            for b in range(0, len(sub), 128):
                bx = X_norm[b:b+128].to(device)
                out = m(bx) * 100.0
                preds.append(out.cpu().numpy().flatten())
            cnn_preds.append(np.concatenate(preds))
    pred_cnn = np.mean(cnn_preds, axis=0)
    
    # 3. ERA5-Only Regressor
    reg_era5 = joblib.load(os.path.join(FROZEN_DIR, "intensity_era5_only_regressor.joblib"))
    pred_era5 = reg_era5.predict(sub[era5_cols])
    
    true_w = sub['USA_WIND'].values
    
    # Stage mapping: TD <34, TS 34-63, C1-C2 64-95, C3-C5 96+
    def get_stage(w):
        return np.select([w < 34.0, (w >= 34.0) & (w < 64.0), (w >= 64.0) & (w < 96.0), w >= 96.0], [0, 1, 2, 3])
        
    s_true = get_stage(true_w)
    s_fus = get_stage(pred_fusion)
    s_cnn = get_stage(pred_cnn)
    s_era = get_stage(pred_era5)
    
    models = [
        ('Fusion Ensemble (3 Seeds)', pred_fusion, s_fus),
        ('CNN Ensemble (3 Seeds)', pred_cnn, s_cnn),
        ('ERA5-Only Baseline', pred_era5, s_era),
    ]
    
    print("\n--- Summary Intensity Performance (Usable Crops) ---")
    print(f"{'Model':<28} | {'MAE (kt)':>10} | {'RMSE (kt)':>10} | {'Bias (kt)':>10} | {'4-Class Accuracy':>20}")
    print(f"{'-'*28}-|-{'-'*10}-|-{'-'*10}-|-{'-'*10}-|-{'-'*20}")
    for m_name, p_w, p_s in models:
        mae = mean_absolute_error(true_w, p_w)
        rmse = np.sqrt(mean_squared_error(true_w, p_w))
        bias = float(np.mean(p_w - true_w))
        acc = accuracy_score(s_true, p_s) * 100.0
        hits = int(np.sum(s_true == p_s))
        acc_str = f"{hits:,d} / {n_usable:,d} ({acc:5.2f}%)"
        print(f"{m_name:<28} | {mae:10.2f} | {rmse:10.2f} | {bias:+10.2f} | {acc_str:>20}")
        
    # Fusion Ensemble Confusion Matrix
    print("\n--- Fusion Ensemble Confusion Matrix (Rows=True, Cols=Predicted) ---")
    print("Stages: 0=TD (<34kt), 1=TS (34-63kt), 2=C1-C2 (64-95kt), 3=C3-C5 (96+kt)")
    cm = confusion_matrix(s_true, s_fus)
    print(f"{'True \\ Pred':<12} | {'TD (<34)':>10} | {'TS (34-63)':>10} | {'C1-C2 (64-95)':>14} | {'C3-C5 (96+)':>12}")
    print(f"{'-'*12}-|-{'-'*10}-|-{'-'*10}-|-{'-'*14}-|-{'-'*12}")
    st_names = ['TD (<34)', 'TS (34-63)', 'C1-C2 (64-95)', 'C3-C5 (96+)']
    for idx, s_name in enumerate(st_names):
        print(f"{s_name:<12} | {cm[idx, 0]:10,d} | {cm[idx, 1]:10,d} | {cm[idx, 2]:14,d} | {cm[idx, 3]:12,d}")
        
    # Bias by Stage and Era
    print("\n--- Fusion Signed Bias by True Stage and Era (kt) ---")
    years = sub['time'].dt.year.values
    era_pre96 = (years <= 1995)
    era_post96 = (years >= 1996)
    
    print(f"{'Stage':<16} | {'All Eras Bias':>16} | {'Pre-1996 Bias':>16} | {'1996+ Bias':>16}")
    print(f"{'-'*16}-|-{'-'*16}-|-{'-'*16}-|-{'-'*16}")
    for idx, s_name in enumerate(st_names):
        m_st = (s_true == idx)
        b_all = float(np.mean(pred_fusion[m_st] - true_w[m_st])) if m_st.sum()>0 else np.nan
        b_pre = float(np.mean(pred_fusion[m_st & era_pre96] - true_w[m_st & era_pre96])) if (m_st & era_pre96).sum()>0 else np.nan
        b_post = float(np.mean(pred_fusion[m_st & era_post96] - true_w[m_st & era_post96])) if (m_st & era_post96).sum()>0 else np.nan
        print(f"{s_name:<16} | {b_all:+16.2f} | {b_pre:+16.2f} | {b_post:+16.2f}")


def evaluate_realtime_stress(eval_df, all_features):
    print("\n" + "=" * 80)
    print("5. EVALUATION: REAL-TIME STRESS TEST (ESTIMATED INPUTS & NOISY MODELS)")
    print("=" * 80)
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    
    # 1. Generate Estimated Winds for all usable crops
    usable_mask = (~eval_df['ir_all_missing']) & (eval_df['ir_nan_fraction_raw'] <= 0.05)
    usable_crops = eval_df[usable_mask].copy().reset_index(drop=True)
    
    norm_df = pd.read_parquet(os.path.join(FROZEN_DIR, "ir_normalization.parquet"))
    train_mean_ir = float(norm_df['train_mean_k'].iloc[0])
    train_std_ir = float(norm_df['train_std_k'].iloc[0])
    
    with open(os.path.join(FROZEN_DIR, "era5_standardization.json"), 'r') as f:
        era5_stats = json.load(f)
    era5_cols = era5_stats['features']
    e_mean = np.array([era5_stats['mean'][c] for c in era5_cols], dtype=np.float32)
    e_std = np.array([era5_stats['std'][c] for c in era5_cols], dtype=np.float32)
    
    usable_crops['sub_pos'] = np.arange(len(usable_crops))
    ir_arr = np.empty((len(usable_crops), 96, 96), dtype=np.float16)
    for fldr, grp in usable_crops.groupby('cache_folder'):
        p = os.path.join(CACHE_DIR, fldr, 'ir.npy')
        mmap = np.load(p, mmap_mode='r')
        ir_arr[grp['sub_pos'].values] = mmap[grp['cache_row_idx'].values]
        
    X_norm = torch.from_numpy((ir_arr.astype(np.float32) - train_mean_ir) / train_std_ir).unsqueeze(1)
    X_era5 = torch.from_numpy((usable_crops[era5_cols].values.astype(np.float32) - e_mean) / e_std)
    
    fusion_ckpts = ['intensity_fusion_seed42.pt', 'intensity_fusion_seed1.pt', 'intensity_fusion_seed2.pt']
    fusion_preds = []
    with torch.no_grad():
        for ckpt in fusion_ckpts:
            m = FusionIntensityModel(dropout_rate=0.3).to(device)
            m.load_state_dict(torch.load(os.path.join(FROZEN_DIR, ckpt), map_location=device))
            m.eval()
            preds = []
            for b in range(0, len(usable_crops), 128):
                bx = X_norm[b:b+128].to(device)
                be = X_era5[b:b+128].to(device)
                preds.append((m(bx, be) * 100.0).cpu().numpy().flatten())
            fusion_preds.append(np.concatenate(preds))
    usable_crops['est_wind'] = np.mean(fusion_preds, axis=0)
    
    # Build lookup map: (ibtracs_sid, time) -> est_wind
    est_wind_map = {(r['ibtracs_sid'], r['time']): float(r['est_wind']) for _, r in usable_crops.iterrows()}
    
    # Overlapping evaluation rows at +24h
    eval_mask = eval_df['lat_lead_24h'].notna() & eval_df['wind_lead_24h'].notna() & eval_df['USA_WIND'].notna()
    sub_24 = eval_df[eval_mask].copy().reset_index(drop=True)
    
    both_mask = [(r['ibtracs_sid'], r['time']) in est_wind_map for _, r in sub_24.iterrows()]
    sub_both = sub_24[both_mask].copy().reset_index(drop=True)
    n_both = len(sub_both)
    print(f"• Overlapping evaluation crops with usable estimated inputs: {n_both:,d} / {len(sub_24):,d} ({n_both/len(sub_24)*100:.2f}%)")
    
    # Rebuild estimated wind features
    v_curr, v_d6, v_d12, v_d24 = [], [], [], []
    for _, r in sub_both.iterrows():
        sid = r['ibtracs_sid']
        t = r['time']
        w = est_wind_map.get((sid, t), np.nan)
        w6 = est_wind_map.get((sid, t - pd.Timedelta(hours=6)), np.nan)
        w12 = est_wind_map.get((sid, t - pd.Timedelta(hours=12)), np.nan)
        w24 = est_wind_map.get((sid, t - pd.Timedelta(hours=24)), np.nan)
        v_curr.append(w)
        v_d6.append(w - w6 if pd.notna(w) and pd.notna(w6) else np.nan)
        v_d12.append(w - w12 if pd.notna(w) and pd.notna(w12) else np.nan)
        v_d24.append(w - w24 if pd.notna(w) and pd.notna(w24) else np.nan)
        
    X_est = sub_both[all_features].copy()
    X_est['current_usa_wind'] = v_curr
    X_est['delta_wind_prev6h'] = v_d6
    X_est['delta_wind_prev12h'] = v_d12
    X_est['delta_wind_prev24h'] = v_d24
    
    true_w24 = sub_both['wind_lead_24h'].values
    y_ri_both = sub_both['rapid_intensification'].astype(int).values
    
    # Load Frozen Noisy Models
    reg_q50_noisy = joblib.load(os.path.join(FROZEN_DIR, "noisy_cqr_reg_delta_wind_24h_q50.joblib"))
    reg_q90_noisy = joblib.load(os.path.join(FROZEN_DIR, "noisy_cqr_reg_delta_wind_24h_q90.joblib"))
    with open(os.path.join(FROZEN_DIR, "noisy_cqr_deltas_24h.json"), 'r') as f:
        noisy_deltas = json.load(f)
    delta_noisy_vec = np.array([noisy_deltas.get(b, noisy_deltas['ALL']) for b in sub_both['consensus_basin'].values])
    
    fc_w24_noisy = np.array(v_curr) + reg_q50_noisy.predict(X_est)
    fc_q90_noisy = np.array(v_curr) + reg_q90_noisy.predict(X_est) + delta_noisy_vec
    
    clf_ri_noisy = joblib.load(os.path.join(FROZEN_DIR, "ri_classifier_full_noisy.joblib"))
    iso_ri_noisy = joblib.load(os.path.join(FROZEN_DIR, "ri_isotonic_calibrator_noisy.joblib"))
    with open(os.path.join(FROZEN_DIR, "alert_thresholds.json"), 'r') as f:
        thresh = json.load(f)
    t1_noisy = thresh['t1_noisy']
    
    p_ri_cal_noisy = np.clip(iso_ri_noisy.predict(clf_ri_noisy.predict_proba(X_est)[:, 1]), 0.0, 1.0)
    
    mae_noisy = mean_absolute_error(true_w24, fc_w24_noisy)
    roc_noisy = roc_auc_score(y_ri_both, p_ri_cal_noisy)
    pr_noisy = average_precision_score(y_ri_both, p_ri_cal_noisy)
    
    alert_l1_noisy = (p_ri_cal_noisy >= t1_noisy)
    alert_l2_noisy = (fc_q90_noisy >= 64.0)
    
    m_l1_noisy = calc_contingency(alert_l1_noisy, (y_ri_both == 1))
    m_l2_noisy = calc_contingency(alert_l2_noisy, (true_w24 >= 64.0))
    
    print("\n--- Real-Time Stress Test Performance (Noisy-Trained Models) ---")
    print(f"• +24h Wind Forecast MAE:   {mae_noisy:.2f} kt")
    print(f"• RI ROC-AUC:               {roc_noisy:.4f}")
    print(f"• RI PR-AUC:                {pr_noisy:.4f}")
    print(f"• L1 POD (Watch on E1):     {m_l1_noisy['hits']:,d} / {m_l1_noisy['total_events']:,d} ({m_l1_noisy['pod']*100:.2f}%)")
    print(f"• L1 False Alarm Ratio:     {m_l1_noisy['false_alarms']:,d} / {m_l1_noisy['alerts_issued']:,d} ({m_l1_noisy['far']*100:.2f}%)")
    print(f"• L1 Peirce Skill Score:    {m_l1_noisy['pss']:+.4f}")
    print(f"• L2 POD (Warning on E2):   {m_l2_noisy['hits']:,d} / {m_l2_noisy['total_events']:,d} ({m_l2_noisy['pod']*100:.2f}%)")
    print(f"• L2 False Alarm Ratio:     {m_l2_noisy['false_alarms']:,d} / {m_l2_noisy['alerts_issued']:,d} ({m_l2_noisy['far']*100:.2f}%)")
    print(f"• L2 Peirce Skill Score:    {m_l2_noisy['pss']:+.4f}")


def evaluate_phases(eval_df):
    print("\n" + "=" * 80)
    print("6. EVALUATION: LIFE-CYCLE PHASE CLASSIFIERS (MODELS 1, 2, 4)")
    print("=" * 80)
    
    # 4-class working dataset
    phase_sub = eval_df[eval_df['phase_v2'].isin(PHASES_4)].copy().reset_index(drop=True)
    n_phase = len(phase_sub)
    print(f"• 4-Class phase evaluation crops: {n_phase:,d}")
    
    y_true_phase = np.array([PHASE_MAP[p] for p in phase_sub['phase_v2']])
    
    # Extract 7 IR summary stats for Model 4
    phase_sub['df_pos'] = np.arange(n_phase)
    ci_valid = phase_sub[phase_sub['ir_all_missing'] == False]
    ir_stats_arr = np.full((n_phase, 7), np.nan, dtype=np.float32)
    
    for fldr, grp in ci_valid.groupby('cache_folder'):
        p = os.path.join(CACHE_DIR, fldr, 'ir.npy')
        if not os.path.exists(p): continue
        mmap = np.load(p, mmap_mode='r')
        c_rows = grp['cache_row_idx'].values
        d_pos = grp['df_pos'].values
        for i in range(0, len(c_rows), 2000):
            end = i + 2000
            sub_c = c_rows[i:end]
            sub_p = d_pos[i:end]
            arr = mmap[sub_c].astype(np.float32)
            ir_stats_arr[sub_p, 0] = arr.min(axis=(1, 2))
            ir_stats_arr[sub_p, 1] = arr[:, 36:60, 36:60].mean(axis=(1, 2))
            ir_stats_arr[sub_p, 2] = (arr < 220.0).mean(axis=(1, 2))
            ir_stats_arr[sub_p, 3] = (arr < 240.0).mean(axis=(1, 2))
            ir_stats_arr[sub_p, 4] = (arr[:, 24:72, 24:72] < 220.0).mean(axis=(1, 2))
            ir_stats_arr[sub_p, 5] = (arr[:, 24:72, 24:72] < 240.0).mean(axis=(1, 2))
            ir_stats_arr[sub_p, 6] = arr.std(axis=(1, 2))
            
    ir_stat_cols = [
        'ir_stat_min', 'ir_stat_center_mean', 'ir_stat_frac_lt_220',
        'ir_stat_frac_lt_240', 'ir_stat_center_frac_lt_220',
        'ir_stat_center_frac_lt_240', 'ir_stat_std'
    ]
    for idx, c in enumerate(ir_stat_cols):
        phase_sub[c] = ir_stats_arr[:, idx]
        
    feats_m2 = [
        'LAT', 'LON', 'hour_sin', 'hour_cos', 'doy_sin', 'doy_cos', 'is_si',
        'current_usa_wind', 'storm_age_hours',
        'disp_north_prev6h', 'disp_east_prev6h', 'delta_wind_prev6h',
        'disp_north_prev12h', 'disp_east_prev12h', 'delta_wind_prev12h',
        'disp_north_prev24h', 'disp_east_prev24h', 'delta_wind_prev24h'
    ]
    era5_cols = [
        'shear_mag_kt', 'shear_u_ms', 'shear_v_ms', 'steer_u_ms', 'steer_v_ms',
        'steer_spd_kt', 'q700_ring_gkg', 'min_msl_hpa', 'max_wind10_kt', 'mean_wind10_kt',
        'mean_t2m_c', 't300_center_c', 'warm_core_k', 'vort850_1e5s', 'vort850_peak_1e5s'
    ]
    feats_m4 = feats_m2 + era5_cols + ir_stat_cols
    
    # 1. Model 1: Majority Class
    with open(os.path.join(FROZEN_DIR, "phase_majority_class.json"), 'r') as f:
        maj_info = json.load(f)
    pred_m1 = np.full(n_phase, maj_info['class_index'])
    
    # 2. Model 2: History Only
    clf_m2 = joblib.load(os.path.join(FROZEN_DIR, "phase_classifier_m2_hist.joblib"))
    pred_m2 = clf_m2.predict(phase_sub[feats_m2])
    
    # 3. Model 4: History + ERA5 + IR Stats
    clf_m4 = joblib.load(os.path.join(FROZEN_DIR, "phase_classifier_m4_full.joblib"))
    pred_m4 = clf_m4.predict(phase_sub[feats_m4])
    
    p_models = [
        ('Model 1 (Majority Class Baseline)', pred_m1),
        ('Model 2 (History Only, 18 feats)', pred_m2),
        ('Model 4 (History + ERA5 + IR, 40 feats)', pred_m4),
    ]
    
    print("\n--- Phase Classification Performance ---")
    print(f"{'Model':<42} | {'4-Class Accuracy':>20} | {'Macro-F1 Score':>16}")
    print(f"{'-'*42}-|-{'-'*20}-|-{'-'*16}")
    for m_name, p_arr in p_models:
        acc = accuracy_score(y_true_phase, p_arr) * 100.0
        mf1 = f1_score(y_true_phase, p_arr, average='macro')
        hits = int(np.sum(y_true_phase == p_arr))
        acc_str = f"{hits:,d} / {n_phase:,d} ({acc:5.2f}%)"
        print(f"{m_name:<42} | {acc_str:>20} | {mf1:16.4f}")


def extract_scale_free_and_rt_from_df(sdf, era5_cols):
    DISP_THRESHOLD = 300.0  # km threshold for heading calculation
    rated = sdf.groupby('ibtracs_sid')['phase_v2'].apply(lambda s: (s != 'unrated').any())
    ge8 = sdf.groupby('ibtracs_sid')['USA_WIND'].apply(lambda s: s.notna().sum() >= 8)
    valid_sids = rated[rated & ge8].index
    
    c_records = []
    rt_records = []
    
    for sid in valid_sids:
        s = sdf[sdf['ibtracs_sid'] == sid].sort_values('time')
        dur = (s['time'].max() - s['time'].min()).total_seconds() / 3600.0
        peak_w = s['USA_WIND'].max()
        peak_idx = s['USA_WIND'].idxmax()
        peak_time = s.loc[peak_idx, 'time']
        hrs_to_peak = (peak_time - s['time'].min()).total_seconds() / 3600.0
        norm_time_to_peak = hrs_to_peak / dur if dur > 0 else 0.5
        
        time_map = dict(zip(s['time'], s['USA_WIND']))
        max_rise = 0.0
        for t, w in time_map.items():
            t_lead = t + pd.Timedelta(hours=24)
            if t_lead in time_map and pd.notna(w) and pd.notna(time_map[t_lead]):
                dw = float(time_map[t_lead] - w)
                if dw > max_rise: max_rise = dw
        norm_max_24h_rise = max_rise / peak_w if peak_w > 0 else 0.0
        
        w_interp = s['USA_WIND'].interpolate(method='linear').bfill().ffill()
        t_sec = (s['time'] - s['time'].min()).dt.total_seconds().values
        target_t = np.linspace(0, t_sec[-1], 12) if t_sec[-1] > 0 else np.zeros(12)
        resampled_w = np.interp(target_t, t_sec, w_interp.values) / peak_w
        
        lats = s['LAT'].values
        lons = s['LON'].values
        track_len = sum(haversine_km(lats[i], lons[i], lats[i+1], lons[i+1]) for i in range(len(lats)-1))
        net_disp = haversine_km(lats[0], lons[0], lats[-1], lons[-1])
        straightness = net_disp / track_len if track_len > 0 else 1.0
        
        is_si = (s['consensus_basin'].iloc[0] == 'SI')
        poleward_deg = (lats[0] - lats[-1]) if is_si else (lats[-1] - lats[0])
        poleward_frac = (poleward_deg * 111.139) / track_len if track_len > 0 else 0.0
        
        if net_disp >= DISP_THRESHOLD:
            segs = [bearing_deg(lats[i], lons[i], lats[i+1], lons[i+1]) for i in range(len(lats)-1)]
            m3 = max(1, len(segs) // 3)
            segs1 = segs[:m3]
            segs3 = segs[-m3:]
            h1 = (np.degrees(np.arctan2(np.sin(np.radians(segs1)).mean(), np.cos(np.radians(segs1)).mean())) + 360.0) % 360.0
            h3 = (np.degrees(np.arctan2(np.sin(np.radians(segs3)).mean(), np.cos(np.radians(segs3)).mean())) + 360.0) % 360.0
            heading_diff = (h3 - h1 + 180.0) % 360.0 - 180.0
        else:
            heading_diff = 0.0
            
        c_rec = {
            'ibtracs_sid': sid,
            'storm_name': s['NAME'].dropna().iloc[0] if s['NAME'].notna().any() else 'UNNAMED',
            'consensus_basin': s['consensus_basin'].iloc[0],
            'duration_hours': dur,
            'peak_usa_wind': peak_w,
            'genesis_month': s['time'].min().month,
            'norm_time_to_peak': norm_time_to_peak,
            'norm_max_24h_rise': norm_max_24h_rise,
            'straightness': straightness,
            'poleward_frac': poleward_frac,
            'heading_diff': heading_diff,
            'net_disp_km': net_disp,
            'track_len_km': track_len
        }
        for k in range(12): c_rec[f'w_norm_{k}'] = resampled_w[k]
        c_records.append(c_rec)
        
        # 48h Real-time features
        t0 = s['time'].iloc[0]
        t24 = t0 + pd.Timedelta(hours=24)
        t48 = t0 + pd.Timedelta(hours=48)
        
        has_exact_48 = (t48 in set(s['time']))
        if has_exact_48:
            row48 = s[s['time'] == t48]
            w48 = time_map.get(t48, np.nan)
        else:
            row48 = s.iloc[-1:]
            w48 = row48['USA_WIND'].iloc[0]
            
        w0 = time_map.get(t0, np.nan)
        w24 = time_map.get(t24, np.nan)
        w_trend = (w48 - w0) if (pd.notna(w48) and pd.notna(w0)) else (w24 - w0 if (pd.notna(w24) and pd.notna(w0)) else 0.0)
        
        row0 = s[s['time'] == t0]
        rt_rec = {
            'ibtracs_sid': sid,
            'is_si': 1.0 if is_si else 0.0,
            'w_0h': w0,
            'w_24h': w24,
            'w_48h': w48,
            'wind_trend_48h': w_trend,
            'lat_0h': s['LAT'].iloc[0],
            'lon_0h': s['LON'].iloc[0],
            'genesis_month': s['time'].min().month,
            'genesis_month_sin': np.sin(2.0 * np.pi * s['time'].min().month / 12.0),
            'genesis_month_cos': np.cos(2.0 * np.pi * s['time'].min().month / 12.0),
            'has_exact_48': 1.0 if has_exact_48 else 0.0
        }
        for col in era5_cols:
            rt_rec[f'{col}_0h'] = row0[col].iloc[0] if len(row0) > 0 else np.nan
            rt_rec[f'{col}_48h'] = row48[col].iloc[0] if len(row48) > 0 else np.nan
        rt_records.append(rt_rec)
        
    return pd.DataFrame(c_records), pd.DataFrame(rt_records)


def evaluate_clusters(eval_df, era5_cols):
    print("\n" + "=" * 80)
    print("7. EVALUATION: SCALE-FREE CLUSTERS & 48-HOUR REAL-TIME PREDICTION")
    print("=" * 80)
    
    eval_c, eval_rt = extract_scale_free_and_rt_from_df(eval_df, era5_cols)
    n_storms = len(eval_c)
    print(f"• Rated evaluation storms meeting scale-free criteria: {n_storms}")
    
    # Sign Correction: multiply heading_diff by -1 for SI storms
    eval_c.loc[eval_c['consensus_basin'] == 'SI', 'heading_diff'] = -eval_c.loc[eval_c['consensus_basin'] == 'SI', 'heading_diff']
    
    scale_free_cols = [
        'norm_time_to_peak', 'norm_max_24h_rise', 'straightness',
        'poleward_frac', 'heading_diff'
    ] + [f'w_norm_{k}' for k in range(12)]
    
    scaler = joblib.load(os.path.join(FROZEN_DIR, "cluster_scale_free_scaler.joblib"))
    X_eval = scaler.transform(eval_c[scale_free_cols])
    
    with open(os.path.join(FROZEN_DIR, "cluster_metadata.json"), 'r') as f:
        c_meta = json.load(f)
        
    full_rt_features = [c for c in eval_rt.columns if c not in ['ibtracs_sid', 'has_exact_48']]
    b2_features = ['is_si', 'w_0h', 'w_48h']
    
    for k in [2, 3]:
        print(f"\n==================== Clusters k = {k} ====================")
        km = joblib.load(os.path.join(FROZEN_DIR, f"cluster_kmeans_k{k}.joblib"))
        y_clust = km.predict(X_eval)
        
        print("\n--- Measured Cluster Profiles on Evaluation Storms ---")
        for c in range(k):
            sub_c = eval_c[y_clust == c]
            share = (y_clust == c).mean() * 100.0
            print(f"Cluster {c} ({len(sub_c)} / {n_storms} storms, {share:5.1f}%):")
            print(f"  • Median Peak Wind:          {sub_c['peak_usa_wind'].median():.1f} kt")
            print(f"  • Median Duration:           {sub_c['duration_hours'].median():.1f} h")
            print(f"  • Median Heading Difference: {sub_c['heading_diff'].median():+.1f} deg (positive = recurving)")
            print(f"  • Median Track Straightness: {sub_c['straightness'].median():.3f}")
            
        # 48-Hour Real-Time Prediction
        clf_full = joblib.load(os.path.join(FROZEN_DIR, f"cluster_48h_clf_k{k}_full.joblib"))
        clf_b2 = joblib.load(os.path.join(FROZEN_DIR, f"cluster_48h_clf_k{k}_base3.joblib"))
        mode_c = c_meta[f'k{k}']['most_common_cluster']
        
        pred_full = clf_full.predict(eval_rt[full_rt_features])
        pred_b2 = clf_b2.predict(eval_rt[b2_features])
        pred_mode = np.full(n_storms, mode_c)
        
        acc_full = accuracy_score(y_clust, pred_full) * 100.0
        acc_b2 = accuracy_score(y_clust, pred_b2) * 100.0
        acc_mode = accuracy_score(y_clust, pred_mode) * 100.0
        
        print(f"\n--- 48-Hour Cluster Prediction Accuracy (k = {k}) ---")
        print(f"• (a) Full 39-Feature Model:                  {int(np.sum(pred_full == y_clust))} / {n_storms} ({acc_full:5.2f}%)")
        print(f"• (b) Baseline (Basin + w0 + w48, 3 feats):   {int(np.sum(pred_b2 == y_clust))} / {n_storms} ({acc_b2:5.2f}%)")
        print(f"• (c) Most-Common-Cluster Baseline (Clust {mode_c}): {int(np.sum(pred_mode == y_clust))} / {n_storms} ({acc_mode:5.2f}%)")
        
        # Fresh Storm-Level Bootstrap 95% Confidence Intervals (1,000 Replicates)
        rng = np.random.RandomState(42)
        diff_a_b = []
        diff_a_c = []
        diff_b_c = []
        for _ in range(1000):
            idx_b = rng.choice(n_storms, size=n_storms, replace=True)
            a_boot = accuracy_score(y_clust[idx_b], pred_full[idx_b]) * 100.0
            b_boot = accuracy_score(y_clust[idx_b], pred_b2[idx_b]) * 100.0
            c_boot = accuracy_score(y_clust[idx_b], pred_mode[idx_b]) * 100.0
            diff_a_b.append(a_boot - b_boot)
            diff_a_c.append(a_boot - c_boot)
            diff_b_c.append(b_boot - c_boot)
            
        print("\nDifferences & Fresh Bootstrap 95% Confidence Intervals:")
        print(f"• (a) minus (b) [Full vs 3-Feat Baseline]: {acc_full - acc_b2:+6.2f}% [95% CI: {np.percentile(diff_a_b, 2.5):+6.2f}%, {np.percentile(diff_a_b, 97.5):+6.2f}%] (Excludes 0? {'YES' if np.percentile(diff_a_b, 2.5)>0 or np.percentile(diff_a_b, 97.5)<0 else 'NO'})")
        print(f"• (a) minus (c) [Full vs Most-Common]:     {acc_full - acc_mode:+6.2f}% [95% CI: {np.percentile(diff_a_c, 2.5):+6.2f}%, {np.percentile(diff_a_c, 97.5):+6.2f}%] (Excludes 0? {'YES' if np.percentile(diff_a_c, 2.5)>0 or np.percentile(diff_a_c, 97.5)<0 else 'NO'})")
        print(f"• (b) minus (c) [3-Feat vs Most-Common]:   {acc_b2 - acc_mode:+6.2f}% [95% CI: {np.percentile(diff_b_c, 2.5):+6.2f}%, {np.percentile(diff_b_c, 97.5):+6.2f}%] (Excludes 0? {'YES' if np.percentile(diff_b_c, 2.5)>0 or np.percentile(diff_b_c, 97.5)<0 else 'NO'})")


# =============================================================================
# MAIN ORCHESTRATOR & ENTRY POINT
# =============================================================================
class _Tee:
    """Writes everything to both the console and a log file."""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for st in self.streams:
            st.write(data)
    def flush(self):
        for st in self.streams:
            st.flush()


def main():
    parser = argparse.ArgumentParser(description="Phase 10 Final Evaluation Pipeline")
    parser.add_argument('--split', type=str, choices=['val', 'test'], default='val',
                        help="Split to evaluate: 'val' (validation dry run) or 'test' (final unblinded test)")
    args = parser.parse_args()
    
    # Why: every metric below is only printed, and the test run is one-shot (lock file),
    # so mirror all console output into a timestamped log under outputs/ that survives the run.
    log_path = os.path.join(OUTPUTS_DIR, f"phase10_{args.split}_eval_{time.strftime('%Y%m%d_%H%M%S')}.log")
    log_file = open(log_path, 'w')
    sys.stdout = _Tee(sys.__stdout__, log_file)
    print(f"• Logging all output to {log_path}")
    
    t0 = time.time()
    print("=" * 80)
    print(f"PHASE 10 EVALUATION: SPLIT = {args.split.upper()}")
    print("=" * 80)
    
    # Security Gate for Test Split
    if args.split == 'test':
        if os.path.exists(LOCK_FILE):
            print(f"\n[!] SECURITY VIOLATION: Lock file {LOCK_FILE} exists!")
            print("    The final test evaluation has ALREADY been executed and cannot be re-run.")
            sys.exit(1)
        if not os.path.exists(APPROVAL_FILE):
            print(f"\n[!] SECURITY VIOLATION: Missing approval file {APPROVAL_FILE}!")
            print("    Refusing to execute on test split until explicit user authorization is recorded.")
            sys.exit(1)
        print("• [x] Test execution approved and unlocked.")
        
    # Verify Manifest Hashes
    verify_manifest()
    
    # Load Evaluation Data with Strict Split Isolation
    eval_df, history_features, era5_cols, all_features = load_evaluation_data(args.split)
    
    # 1. Forecasting Performance
    evaluate_forecasting(eval_df, history_features, all_features)
    
    # 2. Conformal Uncertainty Ranges
    evaluate_conformal(eval_df, all_features)
    
    # 3. RI and Alert Rules
    evaluate_ri_and_alerts(eval_df, all_features)
    
    # 4. Satellite Intensity Estimation
    evaluate_intensity(eval_df)
    
    # 5. Real-Time Operational Stress Test
    evaluate_realtime_stress(eval_df, all_features)
    
    # 6. Life-Cycle Phase Classification
    evaluate_phases(eval_df)
    
    # 7. Scale-Free Clusters & 48-Hour Prediction
    evaluate_clusters(eval_df, era5_cols)
    
    # Flush the results log to disk before locking, so the one-shot test metrics are never lost
    sys.stdout.flush()
    os.fsync(log_file.fileno())
    
    # If test run succeeded, create lock file
    if args.split == 'test':
        with open(LOCK_FILE, 'w') as f:
            f.write(f"TEST RUN COMPLETED AT {time.ctime()}\n")
        print(f"\n[x] Written test completion lock file: {LOCK_FILE}")
        
    print("\n" + "=" * 80)
    print(f"PHASE 10 EVALUATION COMPLETE IN {time.time()-t0:.2f} SECONDS")
    print("=" * 80)


if __name__ == '__main__':
    main()
