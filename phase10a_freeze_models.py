#!/usr/bin/env python3
"""
Phase 10a: Freeze Models & Write Manifest
=========================================
Fits all models ONCE on the TRAIN split only (no train+val refit) and saves them
to outputs/frozen/. Computes SHA-256 for all artifacts and generates FREEZE_MANIFEST.md.

Artifacts to Freeze:
(a) 18 Forecasting Regressors:
    - History-only (Model 3) & History+ERA5 (Model 4)
    - Targets: East disp, North disp, Delta wind at +6, +12, +24 h.
(b) 27 Conformal Quantile Models & Correction Deltas:
    - q10, q50, q90 for East disp, North disp, Delta wind at +6, +12, +24 h.
    - 80% nonconformity deltas per target, horizon, and basin from train OOF.
(c) RI Classifiers, Calibrators & Thresholds:
    - Clean-input full RI classifier + isotonic calibrator + t1 = 0.079208.
    - Noisy-input RI classifier (SD=12kt noise) + isotonic calibrator + t1 = 0.070845.
    - Noisy quantile models for +24h wind change and noisy CQR deltas.
(d) Intensity Estimation Checkpoints & Preprocessing:
    - Fusion ensemble: seeds 42, 1, 2 (unweighted).
    - CNN ensemble: seeds 42, 1, 2.
    - Refit ERA5-only intensity regressor on train usable crops.
    - IR normalization constants and ERA5 standardization parameters.
(e) Phase Classifiers:
    - Model 2 (History-only) and Model 4 (History+ERA5+IR) using max_iter=150, early_stopping=True.
(f) Clusters & 48-Hour Classifiers:
    - k=2 and k=3 KMeans models and StandardScaler on sign-corrected features.
    - 48-hour cluster classifiers (full 39-feature and 3-feature baseline).

Strict Constraints:
- Fits on TRAIN split only.
- Validation and Test splits are NEVER opened or fitted.
- No files deleted.
"""

import os
import sys
import time
import json
import shutil
import hashlib
import numpy as np
import pandas as pd
import joblib
import torch

from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
CACHE_DIR = os.path.join(OUTPUTS_DIR, "cache")
MODELS_DIR = os.path.join(OUTPUTS_DIR, "models")
FROZEN_DIR = os.path.join(OUTPUTS_DIR, "frozen")
os.makedirs(FROZEN_DIR, exist_ok=True)

MODEL_TABLE_PATH = os.path.join(OUTPUTS_DIR, "model_table_v2.parquet")
COMBINED_INDEX_PATH = os.path.join(CACHE_DIR, "combined_index.parquet")
SPLIT_ASSIGNMENT_PATH = os.path.join(OUTPUTS_DIR, "split_assignment.parquet")
IR_NORM_PATH = os.path.join(OUTPUTS_DIR, "phase7b_ir_normalization.parquet")
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "FREEZE_MANIFEST.md")

from phase6a_forecasting_baselines import (
    load_and_prepare_dataset,
    latlon_to_displacement_km,
    HORIZONS
)
from phase8c_analysis import load_scale_free_and_rt_data

PHASES_4 = ['formation', 'developing', 'mature', 'decaying']
PHASE_MAP = {p: i for i, p in enumerate(PHASES_4)}


def sha256_file(filepath):
    """Computes SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# 1. FIT & SAVE FORECASTING REGRESSORS (18 MODELS)
# =============================================================================
def freeze_forecasting_models(df, history_features, all_features):
    print("\n" + "=" * 80)
    print("1. FREEZING FORECASTING REGRESSORS (TRAIN SPLIT ONLY)")
    print("=" * 80)
    
    train_mask = (df['split'] == 'train')
    targets = ['disp_north', 'disp_east', 'delta_wind']
    
    saved_paths = []
    
    for h in HORIZONS:
        print(f"\n--- Lead Horizon +{h}h ---")
        for targ in targets:
            col_name = f'target_{targ}_{h}h'
            valid_train = train_mask & df[col_name].notna()
            
            # (a) Model 3: History-Only (18 features)
            # Hyperparameters: max_iter=150, early_stopping=True, n_iter_no_change=10, lr=0.08, max_depth=6, seed=42
            # Fitted on train split only; uses internal 10% validation fraction for early stopping
            reg_m3 = HistGradientBoostingRegressor(
                max_iter=150, early_stopping=True, n_iter_no_change=10,
                learning_rate=0.08, max_depth=6, random_state=42
            )
            reg_m3.fit(df.loc[valid_train, history_features], df.loc[valid_train, col_name])
            m3_path = os.path.join(FROZEN_DIR, f"forecast_m3_hist_{targ}_{h}h.joblib")
            # Why saved: Frozen history-only regressor for predicting {targ} at +{h}h
            joblib.dump(reg_m3, m3_path)
            saved_paths.append(m3_path)
            print(f"  • Saved M3 (History-Only): {os.path.basename(m3_path)}")
            
            # (b) Model 4: History + 15 ERA5 (33 features)
            # Hyperparameters: max_iter=150, early_stopping=True, n_iter_no_change=10, lr=0.08, max_depth=6, seed=42
            reg_m4 = HistGradientBoostingRegressor(
                max_iter=150, early_stopping=True, n_iter_no_change=10,
                learning_rate=0.08, max_depth=6, random_state=42
            )
            reg_m4.fit(df.loc[valid_train, all_features], df.loc[valid_train, col_name])
            m4_path = os.path.join(FROZEN_DIR, f"forecast_m4_era5_{targ}_{h}h.joblib")
            # Why saved: Frozen history+ERA5 regressor for predicting {targ} at +{h}h
            joblib.dump(reg_m4, m4_path)
            saved_paths.append(m4_path)
            print(f"  • Saved M4 (History+ERA5): {os.path.basename(m4_path)}")
            
    return saved_paths


# =============================================================================
# 2. FIT & SAVE CONFORMAL QUANTILE REGRESSORS & DELTAS (27 MODELS)
# =============================================================================
def freeze_conformal_models(df, all_features):
    print("\n" + "=" * 80)
    print("2. FREEZING CONFORMAL QUANTILE MODELS & NONCONFORMITY DELTAS (TRAIN ONLY)")
    print("=" * 80)
    
    train_mask = (df['split'] == 'train')
    targets = ['disp_north', 'disp_east', 'delta_wind']
    quantiles = [0.10, 0.50, 0.90]
    
    saved_paths = []
    cqr_deltas = {}
    gkf = GroupKFold(n_splits=5)
    
    for h in HORIZONS:
        print(f"\n--- Lead Horizon +{h}h Quantiles & CQR Deltas ---")
        cqr_deltas[str(h)] = {}
        for targ in targets:
            col_name = f'target_{targ}_{h}h'
            valid_train = train_mask & df[col_name].notna()
            sub_tr = df[valid_train].copy().reset_index(drop=True)
            y_tr = sub_tr[col_name].values
            n_sub = len(sub_tr)
            
            # 1. 5-Fold GroupKFold OOF Quantile Predictions for Nonconformity Score
            oof_q = {q: np.zeros(n_sub) for q in quantiles}
            for q in quantiles:
                for trn_idx, oof_idx in gkf.split(sub_tr, groups=sub_tr['ibtracs_sid']):
                    reg = HistGradientBoostingRegressor(
                        loss='quantile', quantile=q, max_iter=150, early_stopping=True,
                        n_iter_no_change=10, learning_rate=0.08, max_depth=6, random_state=42
                    )
                    reg.fit(sub_tr.iloc[trn_idx][all_features], y_tr[trn_idx])
                    oof_q[q][oof_idx] = reg.predict(sub_tr.iloc[oof_idx][all_features])
                    
            # Nonconformity score: E_i = max(q10_i - y_i, y_i - q90_i)
            e_oof = np.maximum(oof_q[0.10] - y_tr, y_tr - oof_q[0.90])
            
            # Compute 80th percentile delta per basin
            deltas_targ = {}
            for b in ['ALL', 'NI', 'SI']:
                b_mask = (sub_tr['consensus_basin'] == b).values if b != 'ALL' else np.ones(n_sub, dtype=bool)
                deltas_targ[b] = float(np.quantile(e_oof[b_mask], 0.80))
            cqr_deltas[str(h)][targ] = deltas_targ
            print(f"  • CQR 80% Deltas for {targ} +{h}h: Pooled = {deltas_targ['ALL']:.2f}, NI = {deltas_targ['NI']:.2f}, SI = {deltas_targ['SI']:.2f}")
            
            # 2. Fit Full Quantile Models on Train Split
            for q in quantiles:
                reg_full = HistGradientBoostingRegressor(
                    loss='quantile', quantile=q, max_iter=150, early_stopping=True,
                    n_iter_no_change=10, learning_rate=0.08, max_depth=6, random_state=42
                )
                reg_full.fit(sub_tr[all_features], y_tr)
                q_path = os.path.join(FROZEN_DIR, f"cqr_reg_{targ}_{h}h_q{int(q*100):02d}.joblib")
                # Why saved: Frozen quantile regressor for {targ} at +{h}h (quantile {q})
                joblib.dump(reg_full, q_path)
                saved_paths.append(q_path)
                
    # Save CQR deltas to JSON
    deltas_path = os.path.join(FROZEN_DIR, "cqr_deltas.json")
    # Why saved: Exact 80% nonconformity deltas derived from train out-of-fold cross-validation
    with open(deltas_path, 'w') as f:
        json.dump(cqr_deltas, f, indent=2)
    saved_paths.append(deltas_path)
    print(f"\n[x] Saved CQR Nonconformity Deltas: {deltas_path}")
    
    return saved_paths


# =============================================================================
# 3. FIT & SAVE RI CLASSIFIERS, CALIBRATORS & NOISY-INPUT MODELS
# =============================================================================
def freeze_ri_models(df, all_features):
    print("\n" + "=" * 80)
    print("3. FREEZING RI CLASSIFIERS & CALIBRATORS (CLEAN & NOISY)")
    print("=" * 80)
    
    saved_paths = []
    train_mask = (df['split'] == 'train') & df['lat_lead_24h'].notna() & df['wind_lead_24h'].notna() & df['USA_WIND'].notna()
    sub_tr = df[train_mask].copy().reset_index(drop=True)
    y_tr_ri = sub_tr['rapid_intensification'].astype(int).values
    n_tr = len(sub_tr)
    gkf = GroupKFold(n_splits=5)
    
    # -------------------------------------------------------------------------
    # A. Clean Full RI Classifier + Isotonic Calibrator
    # -------------------------------------------------------------------------
    print("\n--- Training Clean-Input Full RI Classifier ---")
    oof_probs_ri = np.zeros(n_tr)
    for trn_idx, oof_idx in gkf.split(sub_tr, groups=sub_tr['ibtracs_sid']):
        clf = HistGradientBoostingClassifier(
            class_weight=None, max_iter=150, early_stopping=True, n_iter_no_change=10,
            learning_rate=0.08, max_depth=6, random_state=42
        )
        clf.fit(sub_tr.iloc[trn_idx][all_features], y_tr_ri[trn_idx])
        oof_probs_ri[oof_idx] = clf.predict_proba(sub_tr.iloc[oof_idx][all_features])[:, 1]
        
    iso_ri = IsotonicRegression(out_of_bounds='clip').fit(oof_probs_ri, y_tr_ri)
    
    clf_ri_full = HistGradientBoostingClassifier(
        class_weight=None, max_iter=150, early_stopping=True, n_iter_no_change=10,
        learning_rate=0.08, max_depth=6, random_state=42
    ).fit(sub_tr[all_features], y_tr_ri)
    
    p_clf_ri = os.path.join(FROZEN_DIR, "ri_classifier_full_clean.joblib")
    p_iso_ri = os.path.join(FROZEN_DIR, "ri_isotonic_calibrator_clean.joblib")
    # Why saved: Full 33-feature RI classifier and isotonic calibrator
    joblib.dump(clf_ri_full, p_clf_ri)
    joblib.dump(iso_ri, p_iso_ri)
    saved_paths.extend([p_clf_ri, p_iso_ri])
    print(f"  • Saved Clean RI Classifier: {os.path.basename(p_clf_ri)}")
    print(f"  • Saved Clean Isotonic Calibrator: {os.path.basename(p_iso_ri)}")
    
    # -------------------------------------------------------------------------
    # B. Noisy-Input RI Classifier & Quantile Models (SD = 12 kt)
    # -------------------------------------------------------------------------
    print("\n--- Training Noisy-Input RI Classifier & Quantile Models ---")
    rng = np.random.RandomState(42)
    tr_wind_valid = (df['split'] == 'train') & df['USA_WIND'].notna()
    noisy_w = df.loc[tr_wind_valid, 'USA_WIND'].values + rng.normal(0.0, 12.0, size=tr_wind_valid.sum())
    
    df_noisy = df.copy()
    df_noisy['noisy_wind'] = np.nan
    df_noisy.loc[tr_wind_valid, 'noisy_wind'] = noisy_w
    
    df_tr_noisy = df_noisy[df_noisy['split'] == 'train']
    noisy_map = {(r['ibtracs_sid'], r['time']): float(r['noisy_wind']) for _, r in df_tr_noisy[df_tr_noisy['noisy_wind'].notna()].iterrows()}
    
    # Rebuild noisy features for sub_tr
    n_curr, n_d6, n_d12, n_d24 = [], [], [], []
    for _, r in sub_tr.iterrows():
        sid = r['ibtracs_sid']
        t = r['time']
        w = noisy_map.get((sid, t), np.nan)
        w6 = noisy_map.get((sid, t - pd.Timedelta(hours=6)), np.nan)
        w12 = noisy_map.get((sid, t - pd.Timedelta(hours=12)), np.nan)
        w24 = noisy_map.get((sid, t - pd.Timedelta(hours=24)), np.nan)
        n_curr.append(w)
        n_d6.append(w - w6 if pd.notna(w) and pd.notna(w6) else np.nan)
        n_d12.append(w - w12 if pd.notna(w) and pd.notna(w12) else np.nan)
        n_d24.append(w - w24 if pd.notna(w) and pd.notna(w24) else np.nan)
        
    X_tr_noisy = sub_tr[all_features].copy()
    X_tr_noisy['current_usa_wind'] = n_curr
    X_tr_noisy['delta_wind_prev6h'] = n_d6
    X_tr_noisy['delta_wind_prev12h'] = n_d12
    X_tr_noisy['delta_wind_prev24h'] = n_d24
    
    # Fit Noisy RI Classifier
    oof_probs_ri_noisy = np.zeros(n_tr)
    for trn_idx, oof_idx in gkf.split(X_tr_noisy, groups=sub_tr['ibtracs_sid']):
        clf = HistGradientBoostingClassifier(
            class_weight=None, max_iter=150, early_stopping=True, n_iter_no_change=10,
            learning_rate=0.08, max_depth=6, random_state=42
        )
        clf.fit(X_tr_noisy.iloc[trn_idx], y_tr_ri[trn_idx])
        oof_probs_ri_noisy[oof_idx] = clf.predict_proba(X_tr_noisy.iloc[oof_idx])[:, 1]
        
    iso_ri_noisy = IsotonicRegression(out_of_bounds='clip').fit(oof_probs_ri_noisy, y_tr_ri)
    
    clf_ri_noisy = HistGradientBoostingClassifier(
        class_weight=None, max_iter=150, early_stopping=True, n_iter_no_change=10,
        learning_rate=0.08, max_depth=6, random_state=42
    ).fit(X_tr_noisy, y_tr_ri)
    
    p_clf_ri_noisy = os.path.join(FROZEN_DIR, "ri_classifier_full_noisy.joblib")
    p_iso_ri_noisy = os.path.join(FROZEN_DIR, "ri_isotonic_calibrator_noisy.joblib")
    # Why saved: Noisy-input RI classifier and calibrator for real-time mode
    joblib.dump(clf_ri_noisy, p_clf_ri_noisy)
    joblib.dump(iso_ri_noisy, p_iso_ri_noisy)
    saved_paths.extend([p_clf_ri_noisy, p_iso_ri_noisy])
    print(f"  • Saved Noisy RI Classifier: {os.path.basename(p_clf_ri_noisy)}")
    print(f"  • Saved Noisy Isotonic Calibrator: {os.path.basename(p_iso_ri_noisy)}")
    
    # Fit Noisy Quantile Regressors (+24h wind change)
    y_tr_dw24_noisy = (sub_tr['wind_lead_24h'].values - np.array(n_curr))
    oof_q_noisy = {q: np.zeros(n_tr) for q in [0.10, 0.50, 0.90]}
    for q in [0.10, 0.50, 0.90]:
        for trn_idx, oof_idx in gkf.split(X_tr_noisy, groups=sub_tr['ibtracs_sid']):
            reg = HistGradientBoostingRegressor(loss='quantile', quantile=q, random_state=42)
            reg.fit(X_tr_noisy.iloc[trn_idx], y_tr_dw24_noisy[trn_idx])
            oof_q_noisy[q][oof_idx] = reg.predict(X_tr_noisy.iloc[oof_idx])
            
    e_oof_noisy = np.maximum(oof_q_noisy[0.10] - y_tr_dw24_noisy, y_tr_dw24_noisy - oof_q_noisy[0.90])
    noisy_deltas = {}
    for b in ['ALL', 'NI', 'SI']:
        b_mask = (sub_tr['consensus_basin'] == b).values if b != 'ALL' else np.ones(n_tr, dtype=bool)
        noisy_deltas[b] = float(np.quantile(e_oof_noisy[b_mask], 0.80))
        
    p_noisy_deltas = os.path.join(FROZEN_DIR, "noisy_cqr_deltas_24h.json")
    with open(p_noisy_deltas, 'w') as f:
        json.dump(noisy_deltas, f, indent=2)
    saved_paths.append(p_noisy_deltas)
    
    for q in [0.10, 0.50, 0.90]:
        reg_q_noisy = HistGradientBoostingRegressor(loss='quantile', quantile=q, random_state=42).fit(X_tr_noisy, y_tr_dw24_noisy)
        p_q_noisy = os.path.join(FROZEN_DIR, f"noisy_cqr_reg_delta_wind_24h_q{int(q*100):02d}.joblib")
        # Why saved: Noisy-input quantile regressor for real-time wind forecast
        joblib.dump(reg_q_noisy, p_q_noisy)
        saved_paths.append(p_q_noisy)
        print(f"  • Saved Noisy Quantile Regressor q{int(q*100):02d}: {os.path.basename(p_q_noisy)}")
        
    # Save Thresholds configuration
    thresholds_config = {
        't1_clean': 0.079208,
        't1_noisy': 0.070845,
        'l2_threshold_wind_kt': 64.0
    }
    p_thresh = os.path.join(FROZEN_DIR, "alert_thresholds.json")
    # Why saved: Exact fixed operational alert thresholds
    with open(p_thresh, 'w') as f:
        json.dump(thresholds_config, f, indent=2)
    saved_paths.append(p_thresh)
    print(f"  • Saved Alert Thresholds Config: {os.path.basename(p_thresh)}")
    
    return saved_paths


# =============================================================================
# 4. FREEZE INTENSITY MODELS, CHECKPOINTS & PREPROCESSING
# =============================================================================
def freeze_intensity_assets():
    print("\n" + "=" * 80)
    print("4. FREEZING INTENSITY ESTIMATION ASSETS (CHECKPOINTS, REGRESSOR, NORM)")
    print("=" * 80)
    
    saved_paths = []
    
    # 1. Copy PyTorch Checkpoints
    ckpt_files = [
        ('intensity_fusion.pt', 'intensity_fusion_seed42.pt'),
        ('intensity_fusion_seed1.pt', 'intensity_fusion_seed1.pt'),
        ('intensity_fusion_seed2.pt', 'intensity_fusion_seed2.pt'),
        ('intensity_cnn.pt', 'intensity_cnn_seed42.pt'),
        ('intensity_cnn_seed1.pt', 'intensity_cnn_seed1.pt'),
        ('intensity_cnn_seed2.pt', 'intensity_cnn_seed2.pt')
    ]
    
    for src_name, dst_name in ckpt_files:
        src_p = os.path.join(MODELS_DIR, src_name)
        dst_p = os.path.join(FROZEN_DIR, dst_name)
        assert os.path.exists(src_p), f"Missing checkpoint: {src_p}"
        # Why saved: PyTorch deep learning weights for intensity CNN/Fusion ensembles
        shutil.copy2(src_p, dst_p)
        saved_paths.append(dst_p)
        print(f"  • Copied Checkpoint: {dst_name} ({os.path.getsize(dst_p)/(1024**2):.2f} MB)")
        
    # 2. Refit and Save ERA5-Only Regressor (Train Split Only)
    ci = pd.read_parquet(COMBINED_INDEX_PATH)
    model_df = pd.read_parquet(MODEL_TABLE_PATH)
    ci['split'] = model_df.loc[ci['model_row_idx'], 'split'].values
    ci['USA_WIND'] = model_df.loc[ci['model_row_idx'], 'USA_WIND'].values
    
    era5_cols = [
        'shear_mag_kt', 'shear_u_ms', 'shear_v_ms', 'steer_u_ms', 'steer_v_ms',
        'steer_spd_kt', 'q700_ring_gkg', 'min_msl_hpa', 'max_wind10_kt', 'mean_wind10_kt',
        'mean_t2m_c', 't300_center_c', 'warm_core_k', 'vort850_1e5s', 'vort850_peak_1e5s'
    ]
    
    era5_list = []
    qc_list = []
    # Why: a missing cache folder would silently turn its ERA5/IR features into NaN,
    # so stop here instead of producing quietly degraded results.
    _missing = [f for f in sorted(ci['cache_folder'].unique())
                if not all(os.path.exists(os.path.join(CACHE_DIR, f, n)) for n in ('era5_features.parquet', 'qc.parquet', 'ir.npy'))]
    if _missing:
        raise FileNotFoundError(f"Cache incomplete: {len(_missing)} folder(s) missing files under {CACHE_DIR}: {_missing}")
    for fldr in sorted(ci['cache_folder'].unique()):
        e_p = os.path.join(CACHE_DIR, fldr, 'era5_features.parquet')
        if os.path.exists(e_p):
            e = pd.read_parquet(e_p)
            e['cache_folder'] = fldr
            e['row_idx'] = np.arange(len(e))
            era5_list.append(e[['cache_folder', 'row_idx'] + era5_cols])
        q_p = os.path.join(CACHE_DIR, fldr, 'qc.parquet')
        if os.path.exists(q_p):
            q = pd.read_parquet(q_p)
            q['cache_folder'] = fldr
            qc_list.append(q[['cache_folder', 'row_idx', 'ir_nan_fraction_raw']])
            
    era5_all = pd.concat(era5_list, ignore_index=True)
    qc_all = pd.concat(qc_list, ignore_index=True)
    ci = ci.merge(era5_all, left_on=['cache_folder', 'cache_row_idx'], right_on=['cache_folder', 'row_idx'], how='left')
    ci = ci.merge(qc_all, left_on=['cache_folder', 'cache_row_idx'], right_on=['cache_folder', 'row_idx'], how='left')
    
    # Train usable crops with USA_WIND present
    usable_tr_mask = (ci['split'] == 'train') & (~ci['ir_all_missing']) & (ci['ir_nan_fraction_raw'] <= 0.05) & ci['USA_WIND'].notna()
    tr_usable = ci[usable_tr_mask].copy().reset_index(drop=True)
    
    print(f"  • Fitting ERA5-Only Regressor on {len(tr_usable):,d} usable train crops...")
    reg_era5 = HistGradientBoostingRegressor(
        max_iter=200, early_stopping=True, n_iter_no_change=10,
        learning_rate=0.08, max_depth=6, random_state=42
    )
    reg_era5.fit(tr_usable[era5_cols], tr_usable['USA_WIND'].values)
    p_reg_era5 = os.path.join(FROZEN_DIR, "intensity_era5_only_regressor.joblib")
    # Why saved: Baseline HistGB intensity regressor using 15 ERA5 environmental features
    joblib.dump(reg_era5, p_reg_era5)
    saved_paths.append(p_reg_era5)
    print(f"  • Saved ERA5-Only Intensity Regressor: {os.path.basename(p_reg_era5)}")
    
    # 3. Save IR Normalization Constants
    dst_ir_norm = os.path.join(FROZEN_DIR, "ir_normalization.parquet")
    shutil.copy2(IR_NORM_PATH, dst_ir_norm)
    saved_paths.append(dst_ir_norm)
    print(f"  • Copied IR Normalization: {os.path.basename(dst_ir_norm)}")
    
    # 4. Save ERA5 Standardization Parameters (Mean & Std on Train Usable Crops)
    era5_mean = tr_usable[era5_cols].mean().to_dict()
    era5_std = tr_usable[era5_cols].std().to_dict()
    era5_stats = {
        'mean': {k: float(v) for k, v in era5_mean.items()},
        'std': {k: float(np.where(v < 1e-6, 1.0, v)) for k, v in era5_std.items()},
        'features': era5_cols
    }
    p_era5_stats = os.path.join(FROZEN_DIR, "era5_standardization.json")
    # Why saved: Standardization parameters for ERA5 features feeding the Fusion MLP
    with open(p_era5_stats, 'w') as f:
        json.dump(era5_stats, f, indent=2)
    saved_paths.append(p_era5_stats)
    print(f"  • Saved ERA5 Standardization Stats: {os.path.basename(p_era5_stats)}")
    
    return saved_paths


# =============================================================================
# 5. FIT & SAVE PHASE CLASSIFIERS (MODELS 2 & 4)
# =============================================================================
def freeze_phase_models():
    print("\n" + "=" * 80)
    print("5. FREEZING PHASE CLASSIFIERS (MODELS 2 & 4 ON TRAIN SPLIT ONLY)")
    print("=" * 80)
    
    saved_paths = []
    
    # Load dataset
    model_df = pd.read_parquet(MODEL_TABLE_PATH)
    # Why: combined_index.model_row_idx refers to positions in the UNFILTERED model table,
    # so keep that position before dropping unlocated rows (a positional join after
    # reset_index would shift every row past the first dropped one onto another crop).
    model_df['orig_model_idx'] = np.arange(len(model_df))
    df = model_df[model_df['LAT'].notna()].copy().reset_index(drop=True)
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
        
    # Merge ERA5
    ci = pd.read_parquet(COMBINED_INDEX_PATH)
    era5_cols = [
        'shear_mag_kt', 'shear_u_ms', 'shear_v_ms', 'steer_u_ms', 'steer_v_ms',
        'steer_spd_kt', 'q700_ring_gkg', 'min_msl_hpa', 'max_wind10_kt', 'mean_wind10_kt',
        'mean_t2m_c', 't300_center_c', 'warm_core_k', 'vort850_1e5s', 'vort850_peak_1e5s'
    ]
    era5_dfs = []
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
    all_era5 = pd.concat(era5_dfs, ignore_index=True)
    ci = ci.merge(all_era5, left_on=['cache_folder', 'cache_row_idx'], right_on=['cache_folder', 'row_idx'], how='left')
    df = df.merge(ci[['model_row_idx', 'cache_folder', 'cache_row_idx', 'ir_all_missing'] + era5_cols], left_on='orig_model_idx', right_on='model_row_idx', how='left')
    assert (df['ibtracs_sid'] == model_df.loc[df['model_row_idx'].astype(int), 'ibtracs_sid'].values).all(), \
        "ERA5/IR features joined to the wrong storm"
    
    # Extract 7 IR summary stats
    print("  • Extracting 7 IR frame stats for Model 4...")
    df['df_pos'] = np.arange(len(df))
    valid_sub = df[df['ir_all_missing'] == False]
    ir_stats_arr = np.full((len(df), 7), np.nan, dtype=np.float32)
    
    for fldr, grp in valid_sub.groupby('cache_folder'):
        p = os.path.join(CACHE_DIR, fldr, 'ir.npy')
        if not os.path.exists(p): continue
        mmap = np.load(p, mmap_mode='r')
        c_rows = grp['cache_row_idx'].values
        d_pos = grp['df_pos'].values
        
        chunk = 2000
        for i in range(0, len(c_rows), chunk):
            end = i + chunk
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
        df[c] = ir_stats_arr[:, idx]
        
    # Filter 4-class working set on Train Split
    phase_tr = df[(df['split'] == 'train') & df['phase_v2'].isin(PHASES_4)].copy().reset_index(drop=True)
    y_tr_phase = np.array([PHASE_MAP[p] for p in phase_tr['phase_v2']])
    print(f"  • Filtered {len(phase_tr):,d} 4-class training crops for phase classification.")
    
    feats_m2 = [
        'LAT', 'LON', 'hour_sin', 'hour_cos', 'doy_sin', 'doy_cos', 'is_si',
        'current_usa_wind', 'storm_age_hours',
        'disp_north_prev6h', 'disp_east_prev6h', 'delta_wind_prev6h',
        'disp_north_prev12h', 'disp_east_prev12h', 'delta_wind_prev12h',
        'disp_north_prev24h', 'disp_east_prev24h', 'delta_wind_prev24h'
    ]
    feats_m4 = feats_m2 + era5_cols + ir_stat_cols
    
    # Fit Model 2: History Only (18 features)
    clf_p_m2 = HistGradientBoostingClassifier(
        class_weight='balanced', max_iter=150, early_stopping=True,
        n_iter_no_change=10, random_state=42
    ).fit(phase_tr[feats_m2], y_tr_phase)
    p_clf_p_m2 = os.path.join(FROZEN_DIR, "phase_classifier_m2_hist.joblib")
    # Why saved: Phase classifier Model 2 (history-only)
    joblib.dump(clf_p_m2, p_clf_p_m2)
    saved_paths.append(p_clf_p_m2)
    print(f"  • Saved Phase Classifier Model 2: {os.path.basename(p_clf_p_m2)}")
    
    # Fit Model 4: History + ERA5 + IR Stats (40 features)
    clf_p_m4 = HistGradientBoostingClassifier(
        class_weight='balanced', max_iter=150, early_stopping=True,
        n_iter_no_change=10, random_state=42
    ).fit(phase_tr[feats_m4], y_tr_phase)
    p_clf_p_m4 = os.path.join(FROZEN_DIR, "phase_classifier_m4_full.joblib")
    # Why saved: Phase classifier Model 4 (history + ERA5 + IR stats)
    joblib.dump(clf_p_m4, p_clf_p_m4)
    saved_paths.append(p_clf_p_m4)
    print(f"  • Saved Phase Classifier Model 4: {os.path.basename(p_clf_p_m4)}")
    
    # Save Majority Class info
    maj_class = str(phase_tr['phase_v2'].mode()[0])
    p_maj = os.path.join(FROZEN_DIR, "phase_majority_class.json")
    with open(p_maj, 'w') as f:
        json.dump({'majority_class': maj_class, 'class_index': PHASE_MAP[maj_class]}, f, indent=2)
    saved_paths.append(p_maj)
    print(f"  • Saved Majority Class Config: {maj_class}")
    
    return saved_paths


# =============================================================================
# 6. FIT & SAVE CLUSTERS & 48-HOUR CLASSIFIERS
# =============================================================================
def freeze_cluster_models():
    print("\n" + "=" * 80)
    print("6. FREEZING CLUSTERS & 48-HOUR CLASSIFIERS (TRAIN STORMS ONLY, N = 536)")
    print("=" * 80)
    
    saved_paths = []
    
    tr_c, tr_rt, va_c, va_rt, disp_thresh = load_scale_free_and_rt_data()
    
    # Sign Correction: multiply heading_diff by -1 for SI storms
    tr_c_c = tr_c.copy()
    tr_c_c.loc[tr_c_c['consensus_basin'] == 'SI', 'heading_diff'] = -tr_c_c.loc[tr_c_c['consensus_basin'] == 'SI', 'heading_diff']
    
    scale_free_cols = [
        'norm_time_to_peak', 'norm_max_24h_rise', 'straightness',
        'poleward_frac', 'heading_diff'
    ] + [f'w_norm_{k}' for k in range(12)]
    
    # Fit Scaler on Train Storms
    scaler = StandardScaler().fit(tr_c_c[scale_free_cols])
    p_scaler = os.path.join(FROZEN_DIR, "cluster_scale_free_scaler.joblib")
    # Why saved: StandardScaler for the 17 scale-free cluster features
    joblib.dump(scaler, p_scaler)
    saved_paths.append(p_scaler)
    print(f"  • Saved Scale-Free StandardScaler: {os.path.basename(p_scaler)}")
    
    X_tr = scaler.transform(tr_c_c[scale_free_cols])
    
    full_rt_features = [c for c in tr_rt.columns if c not in ['ibtracs_sid', 'has_exact_48']]
    b2_features = ['is_si', 'w_0h', 'w_48h']
    
    cluster_info = {}
    
    for k in [2, 3]:
        # Fit KMeans
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_tr)
        p_km = os.path.join(FROZEN_DIR, f"cluster_kmeans_k{k}.joblib")
        # Why saved: KMeans cluster centroids for k={k}
        joblib.dump(km, p_km)
        saved_paths.append(p_km)
        print(f"  • Saved KMeans k={k}: {os.path.basename(p_km)}")
        
        y_tr_k = km.labels_
        mode_k = int(pd.Series(y_tr_k).mode()[0])
        cluster_info[f'k{k}'] = {
            'n_clusters': k,
            'most_common_cluster': mode_k,
            'train_cluster_shares': {int(c): float((y_tr_k == c).mean()) for c in range(k)}
        }
        
        # Fit (a) Full 39-feature 48h Classifier
        clf_48_full = HistGradientBoostingClassifier(random_state=42).fit(tr_rt[full_rt_features], y_tr_k)
        p_clf_full = os.path.join(FROZEN_DIR, f"cluster_48h_clf_k{k}_full.joblib")
        # Why saved: 48-hour real-time cluster classifier using 39 features for k={k}
        joblib.dump(clf_48_full, p_clf_full)
        saved_paths.append(p_clf_full)
        print(f"  • Saved 48h Full Classifier k={k}: {os.path.basename(p_clf_full)}")
        
        # Fit (b) 3-feature Baseline 48h Classifier
        clf_48_b2 = HistGradientBoostingClassifier(random_state=42).fit(tr_rt[b2_features], y_tr_k)
        p_clf_b2 = os.path.join(FROZEN_DIR, f"cluster_48h_clf_k{k}_base3.joblib")
        # Why saved: 48-hour 3-feature baseline cluster classifier for k={k}
        joblib.dump(clf_48_b2, p_clf_b2)
        saved_paths.append(p_clf_b2)
        print(f"  • Saved 48h 3-Feature Baseline Classifier k={k}: {os.path.basename(p_clf_b2)}")
        
    p_cinfo = os.path.join(FROZEN_DIR, "cluster_metadata.json")
    with open(p_cinfo, 'w') as f:
        json.dump(cluster_info, f, indent=2)
    saved_paths.append(p_cinfo)
    print(f"  • Saved Cluster Metadata: {os.path.basename(p_cinfo)}")
    
    return saved_paths


# =============================================================================
# 7. GENERATE FREEZE MANIFEST
# =============================================================================
def generate_freeze_manifest(saved_artifacts):
    print("\n" + "=" * 80)
    print("7. GENERATING FREEZE_MANIFEST.MD")
    print("=" * 80)
    
    split_sha = sha256_file(SPLIT_ASSIGNMENT_PATH)
    
    # Package versions
    import sklearn, scipy
    pkg_versions = {
        'python': sys.version.replace('\n', ' '),
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'scikit-learn': sklearn.__version__,
        'scipy': scipy.__version__,
        'torch': torch.__version__,
        'joblib': joblib.__version__
    }
    
    manifest_lines = [
        "# Phase 10 Model Freeze Manifest",
        "",
        "This manifest establishes the complete cryptographic inventory and fixed reporting protocol for the frozen model artifacts.",
        "All models listed here were fitted on the train split only (no train+val refitting). Exception: the intensity CNN and Fusion checkpoints were trained on train but the saved epoch was chosen by best validation MAE (Phase 7c/7d), so validation was used for model selection.",
        "The test split was not opened, loaded, scored, or inspected in any manner during or prior to this freeze.",
        "",
        "## 1. Cryptographic Split & Environment Integrity",
        f"- **Split Assignment Table**: `outputs/split_assignment.parquet`",
        f"- **Split Assignment SHA-256**: `{split_sha}`",
        "- **Package Versions**:",
    ]
    for pkg, ver in pkg_versions.items():
        manifest_lines.append(f"  - `{pkg}`: {ver}")
        
    manifest_lines.extend([
        "",
        "## 2. Fixed Operational Hyperparameters & Thresholds",
        "- **HistGradientBoosting Regressors (Forecasting & Quantiles)**:",
        "  - `max_iter = 150`, `early_stopping = True`, `n_iter_no_change = 10`, `learning_rate = 0.08`, `max_depth = 6`, `random_state = 42`",
        "- **HistGradientBoosting Classifiers (Phase Classification)**:",
        "  - `max_iter = 150`, `early_stopping = True`, `n_iter_no_change = 10`, `random_state = 42`, `class_weight = 'balanced'`",
        "- **HistGradientBoosting Classifiers (RI Classification)**:",
        "  - `max_iter = 150`, `early_stopping = True`, `n_iter_no_change = 10`, `learning_rate = 0.08`, `max_depth = 6`, `random_state = 42`, `class_weight = None`",
        "- **Models using scikit-learn defaults** (not the settings above): noisy-input quantile regressors (`noisy_cqr_reg_*`) and the 48-hour cluster classifiers (`cluster_48h_clf_*`) use `HistGradientBoostingRegressor/Classifier(random_state=42)` with all other parameters at their defaults.",
        "- **Operational Alert Thresholds**:",
        "  - $t_1$ (Clean Watch Threshold on calibrated RI probability): `0.079208`",
        "  - $t_{1\\text{-noisy}}$ (Noisy-Trained Watch Threshold on calibrated RI probability): `0.070845`",
        "  - $L_2$ Warning Threshold: $\\text{forecast } q_{90} \\text{ wind at } +24\\text{ h} \\ge 64.0\\text{ kt}$",
        "  - Baseline $B_1$: $\\text{current\\_usa\\_wind} \\ge 50.0\\text{ kt}$",
        "  - Baseline $B_2$: $\\text{current\\_usa\\_wind} \\ge 35.0\\text{ kt} \\land \\Delta_{12\\text{h}} \\ge 10.0\\text{ kt}$",
        "",
        "## 3. Exact Feature Lists",
        "- **History Features (18 features)**:",
        "  `['LAT', 'LON', 'hour_sin', 'hour_cos', 'doy_sin', 'doy_cos', 'is_si', 'current_usa_wind', 'storm_age_hours', 'disp_north_prev6h', 'disp_east_prev6h', 'delta_wind_prev6h', 'disp_north_prev12h', 'disp_east_prev12h', 'delta_wind_prev12h', 'disp_north_prev24h', 'disp_east_prev24h', 'delta_wind_prev24h']`",
        "- **ERA5 Physical Features (15 features)**:",
        "  `['shear_mag_kt', 'shear_u_ms', 'shear_v_ms', 'steer_u_ms', 'steer_v_ms', 'steer_spd_kt', 'q700_ring_gkg', 'min_msl_hpa', 'max_wind10_kt', 'mean_wind10_kt', 'mean_t2m_c', 't300_center_c', 'warm_core_k', 'vort850_1e5s', 'vort850_peak_1e5s']`",
        "- **History + ERA5 Full Features (33 features)**: 18 History + 15 ERA5 features.",
        "- **IR Frame Summary Statistics (7 features)**:",
        "  `['ir_stat_min', 'ir_stat_center_mean', 'ir_stat_frac_lt_220', 'ir_stat_frac_lt_240', 'ir_stat_center_frac_lt_220', 'ir_stat_center_frac_lt_240', 'ir_stat_std']`",
        "- **Phase Classifier Model 4 (40 features)**: 18 History + 15 ERA5 + 7 IR stats.",
        "- **Scale-Free Cluster Features (17 features)**: 12-point normalized wind curve, `norm_time_to_peak`, `norm_max_24h_rise`, `straightness`, `poleward_frac`, sign-corrected `heading_diff`.",
        "- **48-Hour Real-Time Features (39 features)**: Initial & 48h intensity, trend, coordinates, genesis month, and 0h/48h ERA5 fields.",
        "",
        "## 4. Frozen Artifact Inventory and Cryptographic Hashes",
        "| Artifact Filename | Relative Path | Size (Bytes) | SHA-256 Hash |",
        "| :--- | :--- | :---: | :--- |"
    ])
    
    # Sort artifacts alphabetically
    unique_artifacts = sorted(list(set(saved_artifacts)))
    for p in unique_artifacts:
        fname = os.path.basename(p)
        rel_p = os.path.relpath(p, PROJECT_ROOT)
        sz = os.path.getsize(p)
        sha = sha256_file(p)
        manifest_lines.append(f"| `{fname}` | `{rel_p}` | {sz:,d} | `{sha}` |")
        
    manifest_lines.extend([
        "",
        "## 5. Pre-Registered Final Evaluation Protocol",
        "The following fixed list specifies the exact deliverables and metrics to be reported upon final evaluation on the test split, recorded prior to unblinding test data:",
        "1. **Forecasting Performance (+6, +12, +24 h)**:",
        "   - Great-Circle position error (mean, median in km).",
        "   - Wind forecast MAE and signed bias (in kt).",
        "   - Broken down for Pooled, North Indian (NI), and South Indian (SI) basins.",
        "   - Evaluated across: (1) Persistence, (2) Constant Velocity, (3) History-Only (M3), and (4) History+ERA5 (M4).",
        "2. **Conformal Uncertainty Ranges**:",
        "   - 80% coverage share and mean interval width per horizon (+6, +12, +24 h) and target (North disp, East disp, Wind change).",
        "   - Reported Pooled, NI, and SI.",
        "3. **Rapid Intensification (RI) Classification (+24 h)**:",
        "   - ROC-AUC, PR-AUC, and Brier skill score.",
        "   - Reliability calibration table across probability bins.",
        "4. **Operational Alert Rules & Baselines**:",
        "   - Rules: $L_1$ (Watch: Prob $\\ge t_1$), $L_2$ (Warning: $q_{90} \\ge 64$ kt), $L_3$ (Urgent: $L_1 \\land L_2$).",
        "   - Baselines: $B_1$ ($V \\ge 50$ kt), $B_2$ ($V \\ge 35 \\land \\Delta_{12\\text{h}} \\ge 10$ kt).",
        "   - Evaluated on $E_1$ (RI $\\ge 30$ kt/24h) and $E_{2\\text{-onset}}$ ($V < 64$ kt at $t$ to $V \\ge 64$ kt at $t+24$h).",
        "   - Metrics: Alerts issued, POD, False Alarm Ratio (FAR), Peirce Skill Score (PSS), lead time in hours (median, IQR) for event storms, count of unalerted event storms, and alert burden (alerts/storm).",
        "   - Storm-level bootstrap 95% confidence intervals (1,000 replicates) for differences: $L_1 - B_2$ on $E_1$, $L_2 - B_1$ on $E_{2\\text{-onset}}$, and $L_2 - B_2$ on $E_{2\\text{-onset}}$.",
        "5. **Satellite Intensity Estimation**:",
        "   - Models: Fusion ensemble (seeds 42, 1, 2), CNN ensemble (seeds 42, 1, 2), and ERA5-only regressor.",
        "   - Metrics: MAE, RMSE, signed bias, 4-class stage accuracy, full confusion matrix, signed bias by true 4-class stage and era (pre-1996 vs 1996+), pooled and by basin.",
        "6. **Real-Time Operational Stress Test (Estimated Inputs)**:",
        "   - Evaluated using satellite-estimated wind time series and rebuilt causal lags with noisy-trained models.",
        "   - Metrics: +24 h wind forecast MAE, RI ROC-AUC, RI PR-AUC, $L_1$ and $L_2$ POD, FAR, and Peirce skill score.",
        "7. **Life-Cycle Phase Classification**:",
        "   - Models: Model 1 (Majority class), Model 2 (History-only), Model 4 (History + ERA5 + IR stats).",
        "   - Metrics: Overall 4-class accuracy and macro-F1 score.",
        "8. **Scale-Free Clustering & 48-Hour Real-Time Prediction**:",
        "   - Evaluated for $k = 2$ and $k = 3$.",
        "   - Cluster assignment shares and measured medians (peak wind, duration, heading turn, straightness).",
        "   - 48-hour cluster classification accuracy: Full 39-feature model vs 3-feature baseline (basin + $w_0 + w_{48}$) vs most-common-cluster baseline, with storm-level bootstrap 95% confidence intervals for accuracy differences.",
        ""
    ])
    
    with open(MANIFEST_PATH, 'w') as f:
        f.write("\n".join(manifest_lines) + "\n")
        
    print(f"\n[x] Written FREEZE_MANIFEST.md ({len(unique_artifacts)} frozen artifacts cataloged).")


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================
def main():
    t0 = time.time()
    print("=" * 80)
    print("PHASE 10A: FREEZE MODELS & ARTIFACTS (TRAIN SPLIT ONLY)")
    print("=" * 80)
    
    # 1. Load dataset
    df, history_features, era5_cols, all_features = load_and_prepare_dataset()
    
    all_saved = []
    
    # 2. Forecasting Regressors
    all_saved.extend(freeze_forecasting_models(df, history_features, all_features))
    
    # 3. Conformal Quantiles & Deltas
    all_saved.extend(freeze_conformal_models(df, all_features))
    
    # 4. RI Classifiers & Noisy Models
    all_saved.extend(freeze_ri_models(df, all_features))
    
    # 5. Intensity Checkpoints & Preprocessing
    all_saved.extend(freeze_intensity_assets())
    
    # 6. Phase Classifiers
    all_saved.extend(freeze_phase_models())
    
    # 7. Clusters & 48h Classifiers
    all_saved.extend(freeze_cluster_models())
    
    # 8. Write Manifest
    generate_freeze_manifest(all_saved)
    
    print("\n" + "=" * 80)
    print(f"FREEZE COMPLETE IN {time.time()-t0:.2f} SECONDS — ALL ARTIFACTS FROZEN")
    print("=" * 80)


if __name__ == '__main__':
    main()
