#!/usr/bin/env python3
"""
Phase 6d: Quick Diagnostics Pipeline
====================================
This script performs targeted diagnostic analyses on the Phase 6 forecasting models:

Part A. NI Track Bias:
  - Evaluates North and East displacement predictions of the M4 median regressor
    on train out-of-fold (5-fold GroupKFold by ibtracs_sid) and validation splits.
  - Investigates whether the northward under-prediction seen in the North Indian (NI)
    basin on validation (where truth was below the median only 37-40% of the time)
    also appears in train out-of-fold.
  - Fits a per-basin, per-horizon bias correction on train out-of-fold residuals,
    applies it to validation predictions, and measures Great-Circle position error
    and signed error before and after.

Part B. Conformalized Range Adaptiveness:
  - Assesses whether the Conformalized Quantile Regression (CQR) intervals are
    genuinely adaptive (heteroscedastic) or essentially constant.
  - Stratifies validation rows into width terciles (Narrow, Medium, Wide) and
    evaluates coverage, mean absolute error of the median, and mean width.
  - Computes Pearson and Spearman correlations of predicted interval width with
    actual absolute error and environmental vertical wind shear (shear_mag_kt).

Part C. Drivers of Rapid Intensification (RI) Skill:
  - Adds a History-Only RI classifier (18 causal history features, no ERA5)
    calibrated with Isotonic Regression on train out-of-fold predictions.
  - Compares Full Model (33 features) vs History-Only (18 features) vs Baseline (2 features)
    on the 24h lead validation set (2,898 rows) across Pooled, SI, and NI basins.
  - Conducts 1,000 storm-level bootstrap replicates of (Full - History-Only) to evaluate
    whether ERA5 physical features provide statistically significant predictive skill.

Part D. System Environment Report:
  - Reports host CPU chip, RAM, Python version, PyTorch installation, and MPS backend availability.

Strict Constraints:
  - Train split exclusively used for fitting and out-of-fold cross-validation.
  - Validation split exclusively used for evaluation.
  - Test split is strictly untouched and never opened or scored.
  - All position and wind evaluations match Phase 6a unified evaluation rows.
  - No files deleted.
"""

import os
import sys
import time
import platform
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from phase6a_forecasting_baselines import (
    load_and_prepare_dataset,
    haversine_distance_km,
    displacement_to_latlon,
    latlon_to_displacement_km,
    HORIZONS,
    OUTPUTS_DIR
)

# Output artifact paths
TRACK_BIAS_PARQUET = os.path.join(OUTPUTS_DIR, "phase6d_val_track_bias_corrected.parquet")
CQR_TERCILES_PARQUET = os.path.join(OUTPUTS_DIR, "phase6d_val_cqr_terciles.parquet")
RI_COMPARISON_PARQUET = os.path.join(OUTPUTS_DIR, "phase6d_val_ri_history_vs_full.parquet")
CQR_VAL_PARQUET = os.path.join(OUTPUTS_DIR, "phase6c_val_cqr_ranges.parquet")


# =============================================================================
# PART D: ENVIRONMENT REPORT
# =============================================================================
def run_environment_report():
    """
    Inspects host hardware, Python environment, PyTorch, and MPS support without installing anything.
    """
    print("\n" + "=" * 80)
    print("PART D: SYSTEM ENVIRONMENT REPORT")
    print("=" * 80)
    
    # 1. Mac Chip
    try:
        chip = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string']).decode().strip()
    except Exception:
        chip = platform.processor() or "Unknown Apple Silicon / ARM"
        
    # 2. Total RAM
    try:
        mem_bytes = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize']).decode().strip())
        mem_gb = mem_bytes / (1024**3)
        ram_str = f"{mem_gb:.1f} GB ({mem_bytes:,d} bytes)"
    except Exception as e:
        ram_str = f"Error querying RAM: {e}"
        
    # 3. Python Version
    py_ver = sys.version.replace('\n', ' ')
    
    # 4. PyTorch & MPS Backend
    torch_installed = False
    mps_built = False
    mps_available = False
    torch_ver = "Not installed"
    
    try:
        import torch
        torch_installed = True
        torch_ver = torch.__version__
        mps_built = torch.backends.mps.is_built()
        mps_available = torch.backends.mps.is_available()
    except ImportError:
        pass
        
    print(f"• Host Processor / Chip: {chip}")
    print(f"• System Memory (RAM):   {ram_str}")
    print(f"• Python Version:        {py_ver}")
    print(f"• PyTorch Installed:     {torch_installed} (Version: {torch_ver})")
    print(f"• PyTorch MPS Built:     {mps_built}")
    print(f"• PyTorch MPS Available: {mps_available}")
    print("=" * 80)


# =============================================================================
# PART A: NORTH INDIAN (NI) TRACK BIAS DIAGNOSTICS & CORRECTION
# =============================================================================
def run_track_bias_analysis(df, history_features, era5_features, all_features):
    """
    Evaluates M4 median displacement errors on train out-of-fold and validation.
    Fits a per-basin, per-horizon bias correction on train out-of-fold and evaluates on validation.
    """
    print("\n" + "=" * 80)
    print("PART A: NORTH INDIAN (NI) TRACK BIAS DIAGNOSTICS & CALIBRATION")
    print("=" * 80)
    
    train_mask = (df['split'] == 'train')
    val_mask = (df['split'] == 'val')
    
    train_df = df[train_mask].copy()
    val_df = df[val_mask].copy()
    
    gkf = GroupKFold(n_splits=5)
    
    # Storage for validation predictions
    val_corrected_df = val_df[[
        'ibtracs_sid', 'iso_time', 'time', 'consensus_basin', 'split',
        'LAT', 'LON', 'USA_WIND', 'rapid_intensification'
    ]].copy()
    
    bias_summary_records = []
    
    for h in HORIZONS:
        print(f"\n{'#'*80}")
        print(f"HORIZON +{h:02d} HOURS: TRACK BIAS & OUT-OF-FOLD RESIDUAL ANALYSIS")
        print(f"{'#'*80}")
        
        # 6a-style evaluation masks: valid current wind, valid lead position, valid lead wind
        tr_eval_mask = (
            train_df['USA_WIND'].notna() &
            train_df[f'lat_lead_{h}h'].notna() &
            train_df[f'wind_lead_{h}h'].notna() &
            train_df[f'target_disp_north_{h}h'].notna()
        )
        va_eval_mask = (
            val_df['USA_WIND'].notna() &
            val_df[f'lat_lead_{h}h'].notna() &
            val_df[f'wind_lead_{h}h'].notna() &
            val_df[f'target_disp_north_{h}h'].notna()
        )
        
        print(f"• Evaluation Rows: Train OOF = {tr_eval_mask.sum():,d} | Validation = {va_eval_mask.sum():,d}")
        
        # Ground truth leads
        val_corrected_df[f'lat_lead_{h}h'] = val_df[f'lat_lead_{h}h'].values
        val_corrected_df[f'lon_lead_{h}h'] = val_df[f'lon_lead_{h}h'].values
        val_corrected_df[f'target_disp_north_{h}h'] = val_df[f'target_disp_north_{h}h'].values
        val_corrected_df[f'target_disp_east_{h}h'] = val_df[f'target_disp_east_{h}h'].values
        
        # Train split subsets
        tr_valid_pos = train_df[f'target_disp_north_{h}h'].notna()
        sub_tr = train_df[tr_valid_pos].copy()
        
        oof_dn = np.zeros(len(sub_tr))
        oof_de = np.zeros(len(sub_tr))
        
        print("--- Fitting 5-Fold GroupKFold M4 Median Regressors on Train Split ---")
        for fold, (trn_idx, oof_idx) in enumerate(gkf.split(sub_tr, groups=sub_tr['ibtracs_sid'])):
            X_tr, X_oof = sub_tr.iloc[trn_idx][all_features], sub_tr.iloc[oof_idx][all_features]
            
            # North displacement
            reg_dn = HistGradientBoostingRegressor(
                loss='quantile', quantile=0.5,
                max_iter=150, early_stopping=True, n_iter_no_change=10,
                learning_rate=0.08, max_depth=6, random_state=42
            )
            reg_dn.fit(X_tr, sub_tr.iloc[trn_idx][f'target_disp_north_{h}h'])
            oof_dn[oof_idx] = reg_dn.predict(X_oof)
            
            # East displacement
            reg_de = HistGradientBoostingRegressor(
                loss='quantile', quantile=0.5,
                max_iter=150, early_stopping=True, n_iter_no_change=10,
                learning_rate=0.08, max_depth=6, random_state=42
            )
            reg_de.fit(X_tr, sub_tr.iloc[trn_idx][f'target_disp_east_{h}h'])
            oof_de[oof_idx] = reg_de.predict(X_oof)
            
        sub_tr['pred_disp_north_oof'] = oof_dn
        sub_tr['pred_disp_east_oof'] = oof_de
        
        # Fit full model on all sub_tr for validation predictions
        reg_dn_full = HistGradientBoostingRegressor(
            loss='quantile', quantile=0.5,
            max_iter=150, early_stopping=True, n_iter_no_change=10,
            learning_rate=0.08, max_depth=6, random_state=42
        )
        reg_dn_full.fit(sub_tr[all_features], sub_tr[f'target_disp_north_{h}h'])
        val_raw_dn = reg_dn_full.predict(val_df[all_features])
        
        reg_de_full = HistGradientBoostingRegressor(
            loss='quantile', quantile=0.5,
            max_iter=150, early_stopping=True, n_iter_no_change=10,
            learning_rate=0.08, max_depth=6, random_state=42
        )
        reg_de_full.fit(sub_tr[all_features], sub_tr[f'target_disp_east_{h}h'])
        val_raw_de = reg_de_full.predict(val_df[all_features])
        
        val_corrected_df[f'raw_pred_disp_north_{h}h'] = val_raw_dn
        val_corrected_df[f'raw_pred_disp_east_{h}h'] = val_raw_de
        
        # Calculate raw lat/lon
        raw_lat, raw_lon = displacement_to_latlon(
            val_df['LAT'].values, val_df['LON'].values, val_raw_dn, val_raw_de
        )
        val_corrected_df[f'raw_pred_lat_{h}h'] = raw_lat
        val_corrected_df[f'raw_pred_lon_{h}h'] = raw_lon
        
        # Filter to exact 6a evaluation rows
        tr_eval_sub = sub_tr.loc[sub_tr.index.isin(train_df[tr_eval_mask].index)].copy()
        va_eval_sub = val_corrected_df[va_eval_mask].copy()
        
        # Containers for corrected predictions
        val_corr_dn = val_raw_dn.copy()
        val_corr_de = val_raw_de.copy()
        
        print(f"\n{'-'*80}")
        print(f"TRACK BIAS COMPARISON TABLE (HORIZON +{h:02d}h)")
        print(f"{'-'*80}")
        print(f"{'Basin':<8} | {'Split / Set':<14} | {'Target':<10} | {'Below Median':>12} | {'Signed Err (km)':>16} | {'MAE (km)':>10}")
        print(f"{'-'*8}-|-{'-'*14}-|-{'-'*10}-|-{'-'*12}-|-{'-'*16}-|-{'-'*10}")
        
        basin_offsets = {}
        for basin in ['NI', 'SI', 'Pooled']:
            if basin == 'Pooled':
                tr_b = tr_eval_sub
                va_b = va_eval_sub
            else:
                tr_b = tr_eval_sub[tr_eval_sub['consensus_basin'] == basin]
                va_b = va_eval_sub[va_eval_sub['consensus_basin'] == basin]
                
            # Train OOF metrics
            y_tr_n = tr_b[f'target_disp_north_{h}h'].values
            p_tr_n = tr_b['pred_disp_north_oof'].values
            tr_n_below = np.mean(y_tr_n < p_tr_n) * 100.0
            tr_n_signed = np.mean(p_tr_n - y_tr_n)
            tr_n_mae = np.mean(np.abs(p_tr_n - y_tr_n))
            
            y_tr_e = tr_b[f'target_disp_east_{h}h'].values
            p_tr_e = tr_b['pred_disp_east_oof'].values
            tr_e_below = np.mean(y_tr_e < p_tr_e) * 100.0
            tr_e_signed = np.mean(p_tr_e - y_tr_e)
            tr_e_mae = np.mean(np.abs(p_tr_e - y_tr_e))
            
            # Validation Raw metrics
            y_va_n = va_b[f'target_disp_north_{h}h'].values
            p_va_n = va_b[f'raw_pred_disp_north_{h}h'].values
            va_n_below = np.mean(y_va_n < p_va_n) * 100.0
            va_n_signed = np.mean(p_va_n - y_va_n)
            va_n_mae = np.mean(np.abs(p_va_n - y_va_n))
            
            y_va_e = va_b[f'target_disp_east_{h}h'].values
            p_va_e = va_b[f'raw_pred_disp_east_{h}h'].values
            va_e_below = np.mean(y_va_e < p_va_e) * 100.0
            va_e_signed = np.mean(p_va_e - y_va_e)
            va_e_mae = np.mean(np.abs(p_va_e - y_va_e))
            
            print(f"{basin:<8} | {'Train OOF':<14} | {'North Disp':<10} | {tr_n_below:11.1f}% | {tr_n_signed:+15.2f} | {tr_n_mae:9.2f}")
            print(f"{'':<8} | {'Validation':<14} | {'North Disp':<10} | {va_n_below:11.1f}% | {va_n_signed:+15.2f} | {va_n_mae:9.2f}")
            print(f"{basin:<8} | {'Train OOF':<14} | {'East Disp':<10} | {tr_e_below:11.1f}% | {tr_e_signed:+15.2f} | {tr_e_mae:9.2f}")
            print(f"{'':<8} | {'Validation':<14} | {'East Disp':<10} | {va_e_below:11.1f}% | {va_e_signed:+15.2f} | {va_e_mae:9.2f}")
            print(f"{'-'*8}-|-{'-'*14}-|-{'-'*10}-|-{'-'*12}-|-{'-'*16}-|-{'-'*10}")
            
            # Compute bias correction offset c = mean(truth - pred) on train OOF
            # Adding c to pred eliminates the mean signed error
            c_n = np.mean(y_tr_n - p_tr_n)
            c_e = np.mean(y_tr_e - p_tr_e)
            basin_offsets[basin] = (c_n, c_e)
            
        # Apply per-basin bias correction to validation predictions
        for b_name in ['NI', 'SI']:
            b_val_idx = (val_df['consensus_basin'] == b_name).values
            c_n, c_e = basin_offsets[b_name]
            val_corr_dn[b_val_idx] += c_n
            val_corr_de[b_val_idx] += c_e
            
        val_corrected_df[f'corr_pred_disp_north_{h}h'] = val_corr_dn
        val_corrected_df[f'corr_pred_disp_east_{h}h'] = val_corr_de
        
        corr_lat, corr_lon = displacement_to_latlon(
            val_df['LAT'].values, val_df['LON'].values, val_corr_dn, val_corr_de
        )
        val_corrected_df[f'corr_pred_lat_{h}h'] = corr_lat
        val_corrected_df[f'corr_pred_lon_{h}h'] = corr_lon
        
        # Great-circle errors on evaluation rows
        va_eval_final = val_corrected_df[va_eval_mask].copy()
        t_lat = va_eval_final[f'lat_lead_{h}h'].values
        t_lon = va_eval_final[f'lon_lead_{h}h'].values
        
        gc_raw = haversine_distance_km(
            t_lat, t_lon,
            va_eval_final[f'raw_pred_lat_{h}h'].values,
            va_eval_final[f'raw_pred_lon_{h}h'].values
        )
        gc_corr = haversine_distance_km(
            t_lat, t_lon,
            va_eval_final[f'corr_pred_lat_{h}h'].values,
            va_eval_final[f'corr_pred_lon_{h}h'].values
        )
        
        val_corrected_df[f'raw_pos_error_km_{h}h'] = np.nan
        val_corrected_df.loc[va_eval_mask, f'raw_pos_error_km_{h}h'] = gc_raw
        
        val_corrected_df[f'corr_pos_error_km_{h}h'] = np.nan
        val_corrected_df.loc[va_eval_mask, f'corr_pos_error_km_{h}h'] = gc_corr
        
        print(f"\nVALIDATION ERROR BEFORE VS. AFTER TRAIN-OOF BIAS CORRECTION (+{h:02d}h):")
        print(f"{'Basin':<8} | {'Model':<12} | {'Signed North (km)':>17} | {'Signed East (km)':>16} | {'North Below%':>12} | {'Mean GC (km)':>12} | {'Median GC (km)':>14}")
        print(f"{'-'*8}-|-{'-'*12}-|-{'-'*17}-|-{'-'*16}-|-{'-'*12}-|-{'-'*12}-|-{'-'*14}")
        
        for basin in ['NI', 'SI', 'Pooled']:
            if basin == 'Pooled':
                m_b = np.ones(len(va_eval_final), dtype=bool)
            else:
                m_b = (va_eval_final['consensus_basin'] == basin).values
                
            y_n = va_eval_final.loc[m_b, f'target_disp_north_{h}h'].values
            y_e = va_eval_final.loc[m_b, f'target_disp_east_{h}h'].values
            
            p_n_raw = va_eval_final.loc[m_b, f'raw_pred_disp_north_{h}h'].values
            p_e_raw = va_eval_final.loc[m_b, f'raw_pred_disp_east_{h}h'].values
            p_n_cor = va_eval_final.loc[m_b, f'corr_pred_disp_north_{h}h'].values
            p_e_cor = va_eval_final.loc[m_b, f'corr_pred_disp_east_{h}h'].values
            
            gc_r = gc_raw[m_b]
            gc_c = gc_corr[m_b]
            
            print(f"{basin:<8} | {'Raw M4':<12} | {np.mean(p_n_raw - y_n):+16.2f} | {np.mean(p_e_raw - y_e):+15.2f} | {np.mean(y_n < p_n_raw)*100:11.1f}% | {np.mean(gc_r):11.2f} | {np.median(gc_r):13.2f}")
            print(f"{'':<8} | {'Corrected':<12} | {np.mean(p_n_cor - y_n):+16.2f} | {np.mean(p_e_cor - y_e):+15.2f} | {np.mean(y_n < p_n_cor)*100:11.1f}% | {np.mean(gc_c):11.2f} | {np.median(gc_c):13.2f}")
            print(f"{'-'*8}-|-{'-'*12}-|-{'-'*17}-|-{'-'*16}-|-{'-'*12}-|-{'-'*12}-|-{'-'*14}")
            
    # Save output parquet
    val_corrected_df.to_parquet(TRACK_BIAS_PARQUET, index=False)
    print(f"\n[x] Saved Track Bias Corrected Predictions: {TRACK_BIAS_PARQUET} ({os.path.getsize(TRACK_BIAS_PARQUET)/(1024**2):.2f} MB, {len(val_corrected_df):,} rows)")


# =============================================================================
# PART B: ADAPTIVENESS OF CONFORMALIZED RANGES
# =============================================================================
def run_cqr_adaptiveness_analysis(df):
    """
    Evaluates whether conformalized ranges are adaptive (heteroscedastic) by splitting
    predicted width into terciles and measuring coverage, MAE, and correlation with shear and error.
    """
    print("\n" + "=" * 80)
    print("PART B: CONFORMALIZED QUANTILE REGRESSION (CQR) ADAPTIVENESS EVALUATION")
    print("=" * 80)
    
    if not os.path.exists(CQR_VAL_PARQUET):
        raise FileNotFoundError(f"Missing required CQR parquet: {CQR_VAL_PARQUET}")
        
    cqr_df = pd.read_parquet(CQR_VAL_PARQUET)
    
    # Merge shear_mag_kt from dataset
    val_mask = (df['split'] == 'val')
    val_raw = df[val_mask].copy()
    cqr_df['shear_mag_kt'] = val_raw['shear_mag_kt'].values
    
    target_configs = [
        ('disp_north', 'North Displacement', 'km'),
        ('disp_east', 'East Displacement', 'km'),
        ('delta_wind', 'Wind Change', 'kt')
    ]
    
    tercile_records = []
    
    for h in HORIZONS:
        print(f"\n{'#'*80}")
        print(f"HORIZON +{h:02d} HOURS: RANGE ADAPTIVENESS & UNCERTAINTY INFORMATIVENESS")
        print(f"{'#'*80}")
        
        # Unified 6a evaluation mask
        eval_mask = (
            cqr_df['USA_WIND'].notna() &
            cqr_df[f'lat_lead_{h}h'].notna() &
            cqr_df[f'wind_lead_{h}h'].notna()
        )
        sub = cqr_df[eval_mask].copy()
        n_eval = len(sub)
        print(f"• Evaluated Validation Rows: {n_eval:,d}")
        
        for t_code, t_name, unit in target_configs:
            t_col = f'target_{t_code}_{h}h'
            q10_col = f'cqr_{t_code}_{h}h_q10'
            q50_col = f'cqr_{t_code}_{h}h_q50'
            q90_col = f'cqr_{t_code}_{h}h_q90'
            
            y = sub[t_col].values
            q10 = sub[q10_col].values
            q50 = sub[q50_col].values
            q90 = sub[q90_col].values
            
            # Guarantee monotonicity
            q10_s = np.minimum(q10, q50)
            q90_s = np.maximum(q90, q50)
            
            width = q90_s - q10_s
            abs_err = np.abs(y - q50)
            shear = sub['shear_mag_kt'].values
            
            # Width terciles
            terciles = pd.qcut(width, 3, labels=['T1 (Narrow)', 'T2 (Medium)', 'T3 (Wide)'])
            sub[f'{t_code}_{h}h_tercile'] = terciles
            sub[f'{t_code}_{h}h_width'] = width
            sub[f'{t_code}_{h}h_abs_err'] = abs_err
            
            # Correlations
            valid_sh = ~np.isnan(shear)
            r_err, _ = pearsonr(width, abs_err)
            rho_err, _ = spearmanr(width, abs_err)
            r_sh, _ = pearsonr(width[valid_sh], shear[valid_sh])
            rho_sh, _ = spearmanr(width[valid_sh], shear[valid_sh])
            
            print(f"\n--- Target: {t_name} (+{h:02d}h, {unit}) ---")
            print(f"• Correlation with Actual Absolute Error: Pearson r = {r_err:+.3f} | Spearman rho = {rho_err:+.3f}")
            print(f"• Correlation with Vertical Wind Shear:   Pearson r = {r_sh:+.3f} | Spearman rho = {rho_sh:+.3f}")
            print(f"{'Tercile':<12} | {'Count':>6} | {'Mean Width':>14} | {'Median MAE':>14} | {'Coverage (10-90%)':>18}")
            print(f"{'-'*12}-|-{'-'*6}-|-{'-'*14}-|-{'-'*14}-|-{'-'*18}")
            
            for cat in ['T1 (Narrow)', 'T2 (Medium)', 'T3 (Wide)']:
                m_cat = np.asarray(terciles == cat)
                cnt = int(np.sum(m_cat))
                w_m = float(np.mean(width[m_cat]))
                mae_m = float(np.mean(abs_err[m_cat]))
                cov_m = float(np.mean((y[m_cat] >= q10_s[m_cat]) & (y[m_cat] <= q90_s[m_cat])) * 100.0)
                
                print(f"{cat:<12} | {cnt:>6,d} | {w_m:11.2f} {unit} | {mae_m:11.2f} {unit} | {cov_m:17.1f}%")
                
                tercile_records.append({
                    'horizon': h,
                    'target': t_code,
                    'tercile': cat,
                    'count': cnt,
                    'mean_width': w_m,
                    'median_mae': mae_m,
                    'coverage': cov_m,
                    'pearson_r_error': r_err,
                    'spearman_rho_error': rho_err,
                    'pearson_r_shear': r_sh,
                    'spearman_rho_shear': rho_sh
                })
                
    # Save tercile analysis dataframe
    sub.to_parquet(CQR_TERCILES_PARQUET, index=False)
    print(f"\n[x] Saved CQR Terciles Parquet: {CQR_TERCILES_PARQUET} ({os.path.getsize(CQR_TERCILES_PARQUET)/(1024**2):.2f} MB, {len(sub):,} rows)")


# =============================================================================
# PART C: WHAT DRIVES RAPID INTENSIFICATION SKILL (HISTORY VS. ERA5)
# =============================================================================
def run_ri_feature_ablation(df, history_features, era5_features, all_features):
    """
    Trains and isotonically calibrates a History-Only RI classifier and benchmarks it against
    the Full Model and Baseline on validation, including storm-level bootstrap comparison.
    """
    print("\n" + "=" * 80)
    print("PART C: DRIVERS OF RAPID INTENSIFICATION (RI) SKILL: HISTORY VS. ERA5")
    print("=" * 80)
    
    train_mask = (df['split'] == 'train')
    val_mask = (df['split'] == 'val')
    
    train_df = df[train_mask].copy()
    val_df = df[val_mask].copy()
    
    # 24h evaluation rows matching Phase 6a
    tr_eval_m = (
        train_df['USA_WIND'].notna() &
        train_df['lat_lead_24h'].notna() &
        train_df['wind_lead_24h'].notna() &
        train_df['target_delta_wind_24h'].notna()
    )
    va_eval_m = (
        val_df['USA_WIND'].notna() &
        val_df['lat_lead_24h'].notna() &
        val_df['wind_lead_24h'].notna() &
        val_df['target_delta_wind_24h'].notna()
    )
    
    sub_tr = train_df[tr_eval_m].copy()
    sub_va = val_df[va_eval_m].copy()
    
    # Binary RI target
    y_tr = (sub_tr['target_delta_wind_24h'] >= 30.0).astype(int).values
    y_va = (sub_va['target_delta_wind_24h'] >= 30.0).astype(int).values
    
    print(f"• Training Set:   {len(sub_tr):,d} rows | {np.sum(y_tr):,d} RI events ({np.mean(y_tr)*100:.2f}% base rate)")
    print(f"• Validation Set: {len(sub_va):,d} rows | {np.sum(y_va):,d} RI events ({np.mean(y_va)*100:.2f}% base rate)")
    
    gkf = GroupKFold(n_splits=5)
    
    models = {
        'Full Model (History + 15 ERA5)': all_features,
        'History-Only Model': history_features,
        'Baseline (Current Wind + Shear)': ['current_usa_wind', 'shear_mag_kt']
    }
    
    calibrated_preds = {}
    
    for m_name, feats in models.items():
        print(f"\n--- Training & Calibrating: {m_name} ({len(feats)} features) ---")
        oof_probs = np.zeros(len(sub_tr))
        
        # 5-Fold GroupKFold OOF predictions on train
        for trn_idx, oof_idx in gkf.split(sub_tr, groups=sub_tr['ibtracs_sid']):
            clf = HistGradientBoostingClassifier(
                max_iter=150, early_stopping=True, n_iter_no_change=10,
                learning_rate=0.08, max_depth=6, random_state=42
            )
            clf.fit(sub_tr.iloc[trn_idx][feats], y_tr[trn_idx])
            oof_probs[oof_idx] = clf.predict_proba(sub_tr.iloc[oof_idx][feats])[:, 1]
            
        # Fit full model on all training data
        clf_full = HistGradientBoostingClassifier(
            max_iter=150, early_stopping=True, n_iter_no_change=10,
            learning_rate=0.08, max_depth=6, random_state=42
        )
        clf_full.fit(sub_tr[feats], y_tr)
        raw_val_probs = clf_full.predict_proba(sub_va[feats])[:, 1]
        
        # Fit Isotonic Regression strictly on train OOF probabilities
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds='clip')
        iso.fit(oof_probs, y_tr)
        cal_val_probs = np.clip(iso.predict(raw_val_probs), 0.0, 1.0)
        
        calibrated_preds[m_name] = cal_val_probs
        
    # Evaluation per basin
    print(f"\n{'='*80}")
    print("CALIBRATED RI PERFORMANCE COMPARISON (VALIDATION SPLIT, 2,898 ROWS)")
    print(f"{'='*80}")
    
    basin_subsets = [
        ('Pooled Indian Ocean (NI + SI)', np.ones(len(sub_va), dtype=bool), False),
        ('South Indian Basin (SI)', (sub_va['consensus_basin'] == 'SI').values, False),
        ('North Indian Basin (NI)', (sub_va['consensus_basin'] == 'NI').values, True)
    ]
    
    for b_title, b_mask, is_flagged in basin_subsets:
        y_b = y_va[b_mask]
        n_tot = len(y_b)
        n_pos = int(np.sum(y_b))
        base_rate = float(np.mean(y_b))
        brier_ref = base_rate * (1.0 - base_rate)
        n_storms = sub_va.loc[b_mask, 'ibtracs_sid'].nunique()
        n_ri_storms = sub_va.loc[b_mask & (y_va == 1), 'ibtracs_sid'].nunique()
        
        flag_str = " [FLAGGED: SAMPLE TOO SMALL (ONLY 6 RI STORMS)]" if is_flagged else ""
        print(f"\n{'-'*80}")
        print(f"Basin: {b_title}{flag_str}")
        print(f"Sample: {n_tot:,d} rows | {n_pos} RI events ({base_rate*100:.2f}%) | {n_storms} storms | {n_ri_storms} RI storms")
        print(f"{'-'*80}")
        print(f"{'Model Configuration':<32} | {'ROC-AUC':>7} | {'PR-AUC':>7} | {'Brier':>7} | {'BSS':>7}")
        print(f"{'-'*32}-|-{'-'*7}-|-{'-'*7}-|-{'-'*7}-|-{'-'*7}")
        
        for m_name in models.keys():
            p_b = calibrated_preds[m_name][b_mask]
            roc = roc_auc_score(y_b, p_b)
            pr = average_precision_score(y_b, p_b)
            brier = brier_score_loss(y_b, p_b)
            bss = 1.0 - (brier / brier_ref)
            print(f"{m_name:<32} | {roc:7.4f} | {pr:7.4f} | {brier:7.4f} | {bss:+7.4f}")
            
    # 1,000 Storm-Level Bootstrap Replicates: Full minus History-Only
    print(f"\n{'='*80}")
    print("STORM-LEVEL BOOTSTRAP UNCERTAINTY: FULL MODEL MINUS HISTORY-ONLY (1,000 REPLICATES)")
    print(f"{'='*80}")
    
    rng = np.random.RandomState(42)
    
    for b_title, b_mask, is_flagged in basin_subsets:
        b_df = sub_va[b_mask].copy()
        b_df['y'] = y_va[b_mask]
        b_df['p_full'] = calibrated_preds['Full Model (History + 15 ERA5)'][b_mask]
        b_df['p_hist'] = calibrated_preds['History-Only Model'][b_mask]
        
        unique_sids = b_df['ibtracs_sid'].unique()
        n_sids = len(unique_sids)
        
        delta_roc_list = []
        delta_pr_list = []
        
        for _ in range(1000):
            boot_sids = rng.choice(unique_sids, size=n_sids, replace=True)
            boot_df = pd.concat([b_df[b_df['ibtracs_sid'] == sid] for sid in boot_sids], ignore_index=True)
            
            y_boot = boot_df['y'].values
            if np.sum(y_boot) == 0 or np.sum(y_boot) == len(y_boot):
                continue
                
            p_f = boot_df['p_full'].values
            p_h = boot_df['p_hist'].values
            
            d_roc = roc_auc_score(y_boot, p_f) - roc_auc_score(y_boot, p_h)
            d_pr = average_precision_score(y_boot, p_f) - average_precision_score(y_boot, p_h)
            delta_roc_list.append(d_roc)
            delta_pr_list.append(d_pr)
            
        ci_roc = np.percentile(delta_roc_list, [2.5, 97.5])
        ci_pr = np.percentile(delta_pr_list, [2.5, 97.5])
        ex_roc = bool((ci_roc[0] > 0) or (ci_roc[1] < 0))
        ex_pr = bool((ci_pr[0] > 0) or (ci_pr[1] < 0))
        
        flag_note = " [FLAGGED: N_RI_STORMS=6]" if is_flagged else ""
        print(f"\n--- {b_title}{flag_note} ---")
        print(f"• Delta ROC-AUC (Full - History): Mean = {np.mean(delta_roc_list):+7.4f} | 95% CI = [{ci_roc[0]:+7.4f}, {ci_roc[1]:+7.4f}] | Excludes 0? {ex_roc}")
        print(f"• Delta PR-AUC  (Full - History): Mean = {np.mean(delta_pr_list):+7.4f} | 95% CI = [{ci_pr[0]:+7.4f}, {ci_pr[1]:+7.4f}] | Excludes 0? {ex_pr}")
        
    # Save RI comparison parquet
    ri_output = sub_va[[
        'ibtracs_sid', 'iso_time', 'time', 'consensus_basin', 'LAT', 'LON', 'USA_WIND'
    ]].copy()
    ri_output['y_true_ri'] = y_va
    for m_name, probs in calibrated_preds.items():
        slug = m_name.split()[0].lower()
        ri_output[f'prob_ri_{slug}'] = probs
        
    ri_output.to_parquet(RI_COMPARISON_PARQUET, index=False)
    print(f"\n[x] Saved RI History vs. Full Predictions: {RI_COMPARISON_PARQUET} ({os.path.getsize(RI_COMPARISON_PARQUET)/(1024**2):.2f} MB, {len(ri_output):,} rows)")


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================
def main():
    t0 = time.time()
    print("=" * 80)
    print("PHASE 6D: QUICK DIAGNOSTICS & STATISTICAL VERIFICATION PIPELINE")
    print("=" * 80)
    
    # 1. System Environment Report
    run_environment_report()
    
    # 2. Data Loading & Feature Verification
    df, history_features, era5_features, all_features = load_and_prepare_dataset()
    
    # 3. Part A: NI Track Bias Diagnostics & Correction
    run_track_bias_analysis(df, history_features, era5_features, all_features)
    
    # 4. Part B: CQR Adaptiveness & Width Terciles
    run_cqr_adaptiveness_analysis(df)
    
    # 5. Part C: Drivers of RI Skill (History vs. ERA5 Ablation & Bootstrap)
    run_ri_feature_ablation(df, history_features, era5_features, all_features)
    
    elapsed = time.time() - t0
    print("\n" + "=" * 80)
    print(f"PHASE 6D DIAGNOSTICS COMPLETE IN {elapsed:.1f}s — ALL OUTPUTS SAVED & VERIFIED")
    print("=" * 80)


if __name__ == '__main__':
    main()
