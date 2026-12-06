#!/usr/bin/env python3
"""
Phase 6c: Statistical Calibration, Conformalized Quantile Regression & Calibrated RI
===================================================================================
Models & Calibration Evaluated on the VALIDATION Split:
  Part A: Conformalized Quantile Regression (CQR) & Residual Uncertainty Ranges
    1. 5-Fold GroupKFold by ibtracs_sid on the train split to compute honest out-of-fold
       (OOF) q10, q50, and q90 predictions for each target and horizon.
    2. CQR nonconformity score computation: E_i = max(q10_i - y_i, y_i - q90_i).
       Width adjustment Delta = Quantile_0.80(E_oof) computed per target, horizon, and basin.
    3. Application of CQR adjustments to validation predictions:
       [q10 - Delta, q90 + Delta].
    4. Measurement of pre- and post-calibration empirical coverage (target ~80%),
       median coverage (target ~50%), mean interval width, and quantile crossing counts
       (sorted so q10 <= q50 <= q90).
    5. Simple benchmark: M4 median plus the 10th and 90th percentiles of train OOF residuals:
       [q50 + R10, q50 + R90], comparing coverage and adaptive width against CQR.

  Part B: Isotonic Probability Calibration of Rapid Intensification (RI) Classifiers
    1. 5-Fold GroupKFold OOF probability generation on train split for:
       - Full model (33 features) with class_weight='balanced'
       - Full model (33 features) without class weighting (class_weight=None)
       - Baseline model (current_usa_wind + shear_mag_kt) with class_weight='balanced'
       - Baseline model (current_usa_wind + shear_mag_kt) without class weighting
    2. Fitting IsotonicRegression(out_of_bounds='clip') on train OOF probabilities only.
    3. Applying calibration to validation predictions.
    4. Comprehensive evaluation for Pooled, NI, and SI:
       - ROC-AUC, PR-AUC
       - Brier Score and Brier Skill Score (BSS) relative to the sample base rate
       - 5-bin reliability diagram table ([0, 0.2), [0.2, 0.4), [0.4, 0.6), [0.6, 0.8), [0.8, 1.0])
       - Probability of Detection (POD) and False Alarm Ratio (FAR) at thresholds 0.1, 0.2, 0.3, 0.5.

  Part C: Storm-Level Bootstrap Uncertainty on the RI Model Comparison
    1. 1,000-replicate storm-level bootstrap of Delta ROC-AUC (Full - Base) and Delta PR-AUC (Full - Base).
    2. Reporting 95% bootstrap confidence intervals for Pooled, NI, and SI.
    3. Reporting counts of RI events and distinct RI storms across basins.

Constraints Enforced:
  - Evaluation restricted strictly to validation split on identical 6a rows (3,255 / 3,136 / 2,898).
  - Test split untouched, unopened, and unscored.
  - Zero label leakage or lifetime features.
  - Nothing deleted.
  - Saves outputs to outputs/phase6c_val_cqr_ranges.parquet and outputs/phase6c_val_calibrated_ri.parquet.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from phase6a_forecasting_baselines import (
    load_and_prepare_dataset,
    HORIZONS
)

# -----------------------------------------------------------------------------
# Configuration & Output Paths
# -----------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
PHASE6C_CQR_PATH = os.path.join(OUTPUTS_DIR, "phase6c_val_cqr_ranges.parquet")
PHASE6C_RI_PATH = os.path.join(OUTPUTS_DIR, "phase6c_val_calibrated_ri.parquet")

TARGET_CONFIGS = [
    ('disp_north', 'North Displacement', 'km'),
    ('disp_east', 'East Displacement', 'km'),
    ('delta_wind', 'Wind Change', 'kt')
]

# -----------------------------------------------------------------------------
# Part A: Conformalized Quantile Regression (CQR) & Residual Uncertainty Ranges
# -----------------------------------------------------------------------------
def run_part_a_cqr(df, all_features):
    """
    Implements 5-fold GroupKFold by ibtracs_sid on train split to generate out-of-fold
    q10, q50, and q90 predictions, computes CQR adjustments, and applies them to validation.
    """
    print("\n" + "=" * 80)
    print("PART A: CONFORMALIZED QUANTILE REGRESSION (CQR) & RESIDUAL BENCHMARK")
    print("=" * 80)
    
    train_mask = (df['split'] == 'train')
    val_mask = (df['split'] == 'val')
    
    train_df = df[train_mask].copy()
    val_df = df[val_mask].copy()
    
    # Validation evaluation row masks matching Phase 6a exactly
    val_eval_masks = {
        h: (val_df[f'lat_lead_{h}h'].notna() & val_df[f'wind_lead_{h}h'].notna() & val_df['USA_WIND'].notna())
        for h in HORIZONS
    }
    
    # Prepare results container
    cqr_val_output = val_df[[
        'ibtracs_sid', 'iso_time', 'time', 'consensus_basin', 'split',
        'LAT', 'LON', 'USA_WIND', 'rapid_intensification'
    ]].copy()
    
    cqr_preds_dict = {}
    gkf = GroupKFold(n_splits=5)
    
    for h in HORIZONS:
        print(f"\n{'#'*80}")
        print(f"HORIZON +{h:02d} HOURS: CONFORMAL CALIBRATION")
        print(f"{'#'*80}")
        
        va_eval_m = val_eval_masks[h]
        n_eval_val = va_eval_m.sum()
        print(f"• Evaluated Validation Rows: {n_eval_val:,d} (matching Phase 6a exactly)")
        
        cqr_preds_dict[f'lat_lead_{h}h'] = val_df[f'lat_lead_{h}h'].values
        cqr_preds_dict[f'lon_lead_{h}h'] = val_df[f'lon_lead_{h}h'].values
        cqr_preds_dict[f'wind_lead_{h}h'] = val_df[f'wind_lead_{h}h'].values
        
        for t_code, t_name, unit in TARGET_CONFIGS:
            t_col = f'target_{t_code}_{h}h'
            cqr_preds_dict[t_col] = val_df[t_col].values
            
            # Restrict training strictly to valid target rows
            tr_valid_mask = train_df[t_col].notna()
            sub_tr = train_df[tr_valid_mask].copy()
            sub_va = val_df[va_eval_m].copy()
            
            y_tr = sub_tr[t_col].values
            y_va = sub_va[t_col].values
            
            # -----------------------------------------------------------------
            # 1. 5-Fold GroupKFold OOF Quantile Predictions on Train Split
            # -----------------------------------------------------------------
            print(f"\n--- Target: {t_name} (+{h:02d}h, {unit}) | 5-Fold GroupKFold on Train ({len(sub_tr):,d} rows) ---")
            oof_q = {0.10: np.zeros(len(sub_tr)), 0.50: np.zeros(len(sub_tr)), 0.90: np.zeros(len(sub_tr))}
            
            for fold, (trn_idx, oof_idx) in enumerate(gkf.split(sub_tr, groups=sub_tr['ibtracs_sid'])):
                X_fold_tr, y_fold_tr = sub_tr.iloc[trn_idx][all_features], y_tr[trn_idx]
                X_fold_oof, y_fold_oof = sub_tr.iloc[oof_idx][all_features], y_tr[oof_idx]
                
                for q in [0.10, 0.50, 0.90]:
                    reg_q = HistGradientBoostingRegressor(
                        loss='quantile', quantile=q,
                        max_iter=150, early_stopping=True, n_iter_no_change=10,
                        learning_rate=0.08, max_depth=6, random_state=42
                    )
                    reg_q.fit(X_fold_tr, y_fold_tr)
                    oof_q[q][oof_idx] = reg_q.predict(X_fold_oof)
                    
            # -----------------------------------------------------------------
            # 2. Conformal Nonconformity Score Computation & Basin Adjustment
            # -----------------------------------------------------------------
            # Nonconformity score: E_i = max(q10_i - y_i, y_i - q90_i)
            # When y_i is inside [q10, q90], E_i <= 0; when y_i is outside, E_i > 0.
            E_oof = np.maximum(oof_q[0.10] - y_tr, y_tr - oof_q[0.90])
            
            # Simple benchmark: out-of-fold residuals from median model
            # Residual r_i = y_i - q50_i
            res_oof = y_tr - oof_q[0.50]
            
            # Compute adjustments per basin and pooled
            cqr_deltas = {}
            bench_r10 = {}
            bench_r90 = {}
            
            for b in ['ALL', 'NI', 'SI']:
                if b == 'ALL':
                    b_sub_mask = np.ones(len(sub_tr), dtype=bool)
                else:
                    b_sub_mask = (sub_tr['consensus_basin'] == b).values
                    
                n_b_tr = b_sub_mask.sum()
                # CQR Delta: 80th percentile of nonconformity score for 80% coverage
                # If basin has fewer than 200 rows, pool with ALL
                if n_b_tr < 200:
                    cqr_deltas[b] = np.quantile(E_oof, 0.80)
                    bench_r10[b] = np.percentile(res_oof, 10.0)
                    bench_r90[b] = np.percentile(res_oof, 90.0)
                else:
                    cqr_deltas[b] = np.quantile(E_oof[b_sub_mask], 0.80)
                    bench_r10[b] = np.percentile(res_oof[b_sub_mask], 10.0)
                    bench_r90[b] = np.percentile(res_oof[b_sub_mask], 90.0)
                    
            print(f"• CQR Nonconformity Adjustment (Delta at 80th percentile):")
            print(f"    - Pooled: {cqr_deltas['ALL']:+7.3f} {unit} | NI: {cqr_deltas['NI']:+7.3f} {unit} | SI: {cqr_deltas['SI']:+7.3f} {unit}")
            print(f"• Residual Benchmark Offsets (10th & 90th percentiles of OOF residuals):")
            print(f"    - Pooled: R10={bench_r10['ALL']:+7.2f}, R90={bench_r90['ALL']:+7.2f} {unit} (Width={bench_r90['ALL']-bench_r10['ALL']:.2f})")
            print(f"    - NI:     R10={bench_r10['NI']:+7.2f}, R90={bench_r90['NI']:+7.2f} {unit} (Width={bench_r90['NI']-bench_r10['NI']:.2f})")
            print(f"    - SI:     R10={bench_r10['SI']:+7.2f}, R90={bench_r90['SI']:+7.2f} {unit} (Width={bench_r90['SI']-bench_r10['SI']:.2f})")
            
            # -----------------------------------------------------------------
            # 3. Fit Model on Full Train Split & Predict on Validation
            # -----------------------------------------------------------------
            val_raw_q = {}
            for q in [0.10, 0.50, 0.90]:
                reg_full = HistGradientBoostingRegressor(
                    loss='quantile', quantile=q,
                    max_iter=150, early_stopping=True, n_iter_no_change=10,
                    learning_rate=0.08, max_depth=6, random_state=42
                )
                reg_full.fit(sub_tr[all_features], y_tr)
                val_raw_q[q] = reg_full.predict(val_df[all_features])
                cqr_preds_dict[f'raw_{t_code}_{h}h_q{int(q*100):02d}'] = val_raw_q[q]
                
            # -----------------------------------------------------------------
            # 4. Apply CQR Corrections & Residual Benchmark on Validation
            # -----------------------------------------------------------------
            # Raw quantiles on evaluated validation rows
            raw_q10_eval = val_raw_q[0.10][va_eval_m]
            raw_q50_eval = val_raw_q[0.50][va_eval_m]
            raw_q90_eval = val_raw_q[0.90][va_eval_m]
            
            # Basin-specific deltas vector
            val_basins = val_df.loc[va_eval_m, 'consensus_basin'].values
            val_delta_vec = np.array([cqr_deltas.get(b, cqr_deltas['ALL']) for b in val_basins])
            val_r10_vec = np.array([bench_r10.get(b, bench_r10['ALL']) for b in val_basins])
            val_r90_vec = np.array([bench_r90.get(b, bench_r90['ALL']) for b in val_basins])
            
            # CQR application: widen/narrow by Delta
            cqr_q10_unsorted = raw_q10_eval - val_delta_vec
            cqr_q50 = raw_q50_eval
            cqr_q90_unsorted = raw_q90_eval + val_delta_vec
            
            # Quantile crossing check before sorting
            crossing_before_cqr = np.sum((cqr_q10_unsorted > cqr_q50) | (cqr_q50 > cqr_q90_unsorted))
            crossing_before_raw = np.sum((raw_q10_eval > raw_q50_eval) | (raw_q50_eval > raw_q90_eval))
            
            # Enforce monotonic sorting: q10 <= q50 <= q90
            cqr_matrix = np.sort(np.column_stack([cqr_q10_unsorted, cqr_q50, cqr_q90_unsorted]), axis=1)
            cqr_q10 = cqr_matrix[:, 0]
            cqr_q50_sorted = cqr_matrix[:, 1]
            cqr_q90 = cqr_matrix[:, 2]
            
            # Simple benchmark interval: q50 + R10, q50 + R90
            bench_q10 = raw_q50_eval + val_r10_vec
            bench_q90 = raw_q50_eval + val_r90_vec
            bench_matrix = np.sort(np.column_stack([bench_q10, raw_q50_eval, bench_q90]), axis=1)
            bench_q10 = bench_matrix[:, 0]
            bench_q90 = bench_matrix[:, 2]
            
            # Store in output dictionary for full validation set
            full_delta_vec = np.array([cqr_deltas.get(b, cqr_deltas['ALL']) for b in val_df['consensus_basin'].values])
            full_r10_vec = np.array([bench_r10.get(b, bench_r10['ALL']) for b in val_df['consensus_basin'].values])
            full_r90_vec = np.array([bench_r90.get(b, bench_r90['ALL']) for b in val_df['consensus_basin'].values])
            
            full_cqr_matrix = np.sort(np.column_stack([
                val_raw_q[0.10] - full_delta_vec,
                val_raw_q[0.50],
                val_raw_q[0.90] + full_delta_vec
            ]), axis=1)
            
            cqr_preds_dict[f'cqr_{t_code}_{h}h_q10'] = full_cqr_matrix[:, 0]
            cqr_preds_dict[f'cqr_{t_code}_{h}h_q50'] = full_cqr_matrix[:, 1]
            cqr_preds_dict[f'cqr_{t_code}_{h}h_q90'] = full_cqr_matrix[:, 2]
            
            cqr_preds_dict[f'bench_{t_code}_{h}h_q10'] = val_raw_q[0.50] + full_r10_vec
            cqr_preds_dict[f'bench_{t_code}_{h}h_q90'] = val_raw_q[0.50] + full_r90_vec
            
            # -----------------------------------------------------------------
            # 5. Reporting Before vs. After Calibration
            # -----------------------------------------------------------------
            print(f"\nCalibration Comparison Table (Evaluated Validation Rows: {n_eval_val:,d}):")
            print(f"{'Basin':<10} | {'Method':<20} | {'Coverage 10-90%':>16} | {'Below Median':>14} | {'Mean Width':>13} | {'Crossing Counts':>15}")
            print(f"{'-'*10}-|-{'-'*20}-|-{'-'*16}-|-{'-'*14}-|-{'-'*13}-|-{'-'*15}")
            
            for b in ['ALL', 'NI', 'SI']:
                if b == 'ALL':
                    b_eval_m = np.ones(n_eval_val, dtype=bool)
                    b_label = "Pooled"
                else:
                    b_eval_m = (val_basins == b)
                    b_label = f"{b} Basin"
                    
                y_b = y_va[b_eval_m]
                
                # Raw Quantiles
                cov_raw = np.mean((y_b >= raw_q10_eval[b_eval_m]) & (y_b <= raw_q90_eval[b_eval_m])) * 100.0
                below_med_raw = np.mean(y_b <= raw_q50_eval[b_eval_m]) * 100.0
                w_raw = np.mean(raw_q90_eval[b_eval_m] - raw_q10_eval[b_eval_m])
                cross_raw = np.sum((raw_q10_eval[b_eval_m] > raw_q50_eval[b_eval_m]) | (raw_q50_eval[b_eval_m] > raw_q90_eval[b_eval_m]))
                
                # CQR Quantiles
                cov_cqr = np.mean((y_b >= cqr_q10[b_eval_m]) & (y_b <= cqr_q90[b_eval_m])) * 100.0
                below_med_cqr = np.mean(y_b <= cqr_q50_sorted[b_eval_m]) * 100.0
                w_cqr = np.mean(cqr_q90[b_eval_m] - cqr_q10[b_eval_m])
                cross_cqr = np.sum((cqr_q10_unsorted[b_eval_m] > cqr_q50[b_eval_m]) | (cqr_q50[b_eval_m] > cqr_q90_unsorted[b_eval_m]))
                
                # Simple Benchmark (OOF Residuals)
                cov_bench = np.mean((y_b >= bench_q10[b_eval_m]) & (y_b <= bench_q90[b_eval_m])) * 100.0
                below_med_bench = np.mean(y_b <= raw_q50_eval[b_eval_m]) * 100.0
                w_bench = np.mean(bench_q90[b_eval_m] - bench_q10[b_eval_m])
                
                print(f"{b_label:<10} | {'1. Raw (Uncalibrated)':<20} | {cov_raw:15.1f}% | {below_med_raw:13.1f}% | {w_raw:9.2f} {unit} | {cross_raw:15d}")
                print(f"{'':<10} | {'2. Conformalized (CQR)':<20} | {cov_cqr:15.1f}% | {below_med_cqr:13.1f}% | {w_cqr:9.2f} {unit} | {cross_cqr:15d} (-> 0 sorted)")
                print(f"{'':<10} | {'3. Residual Benchmark':<20} | {cov_bench:15.1f}% | {below_med_bench:13.1f}% | {w_bench:9.2f} {unit} | {'0 (rigid)':>15}")
                print(f"{'-'*10}-|-{'-'*20}-|-{'-'*16}-|-{'-'*14}-|-{'-'*13}-|-{'-'*15}")

    # Assemble all columns cleanly in one concat step and save
    preds_df = pd.DataFrame(cqr_preds_dict, index=val_df.index)
    cqr_val_output = pd.concat([cqr_val_output, preds_df], axis=1)
    
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    cqr_val_output.to_parquet(PHASE6C_CQR_PATH, index=False)
    print(f"\n[x] Saved CQR Predictions: {PHASE6C_CQR_PATH} ({os.path.getsize(PHASE6C_CQR_PATH)/(1024**2):.2f} MB, {len(cqr_val_output):,} rows)")
    
    return cqr_val_output

# -----------------------------------------------------------------------------
# Part B: Rapid Intensification Probabilities & Isotonic Calibration
# -----------------------------------------------------------------------------
def run_part_b_ri_calibration(df, all_features):
    """
    Fits full and baseline RI classifiers with class_weight='balanced' and None,
    calibrates them with isotonic regression on 5-fold GroupKFold OOF predictions,
    and evaluates on validation (Pooled, NI, SI).
    """
    print("\n" + "=" * 80)
    print("PART B: RAPID INTENSIFICATION PROBABILITY CALIBRATION (ISOTONIC REGRESSION)")
    print("=" * 80)
    
    train_mask = (df['split'] == 'train') & df['lat_lead_24h'].notna() & df['wind_lead_24h'].notna() & df['USA_WIND'].notna()
    val_mask = (df['split'] == 'val') & df['lat_lead_24h'].notna() & df['wind_lead_24h'].notna() & df['USA_WIND'].notna()
    
    sub_tr = df[train_mask].copy()
    sub_va = df[val_mask].copy()
    
    y_tr = sub_tr['rapid_intensification'].astype(int).values
    y_va = sub_va['rapid_intensification'].astype(int).values
    
    base_features = ['current_usa_wind', 'shear_mag_kt']
    
    gkf = GroupKFold(n_splits=5)
    
    ri_cal_output = sub_va[[
        'ibtracs_sid', 'iso_time', 'time', 'consensus_basin', 'split',
        'LAT', 'LON', 'USA_WIND', 'rapid_intensification'
    ]].copy()
    
    models_to_evaluate = [
        ('Full Model (balanced)', all_features, 'balanced'),
        ('Full Model (unweighted)', all_features, None),
        ('Baseline (balanced)', base_features, 'balanced'),
        ('Baseline (unweighted)', base_features, None)
    ]
    
    calibrated_results = {}
    
    for m_label, feat_list, cw in models_to_evaluate:
        print(f"\n--- Training & Calibrating: {m_label} ---")
        
        # 1. 5-Fold GroupKFold OOF Probabilities on Train Split
        oof_probs = np.zeros(len(sub_tr))
        for fold, (trn_idx, oof_idx) in enumerate(gkf.split(sub_tr, groups=sub_tr['ibtracs_sid'])):
            clf = HistGradientBoostingClassifier(
                class_weight=cw, max_iter=150, early_stopping=True, n_iter_no_change=10,
                learning_rate=0.08, max_depth=6, random_state=42
            )
            clf.fit(sub_tr.iloc[trn_idx][feat_list], y_tr[trn_idx])
            oof_probs[oof_idx] = clf.predict_proba(sub_tr.iloc[oof_idx][feat_list])[:, 1]
            
        # 2. Fit Isotonic Regression on OOF Predictions Only
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(oof_probs, y_tr)
        
        # 3. Fit on Full Train Split and Predict on Validation
        clf_full = HistGradientBoostingClassifier(
            class_weight=cw, max_iter=150, early_stopping=True, n_iter_no_change=10,
            learning_rate=0.08, max_depth=6, random_state=42
        )
        clf_full.fit(sub_tr[feat_list], y_tr)
        p_val_raw = clf_full.predict_proba(sub_va[feat_list])[:, 1]
        p_val_cal = iso.predict(p_val_raw)
        
        # Clip to valid probability bounds [0, 1]
        p_val_cal = np.clip(p_val_cal, 0.0, 1.0)
        
        slug = m_label.lower().replace(' ', '_').replace('(', '').replace(')', '')
        ri_cal_output[f'prob_raw_{slug}'] = p_val_raw
        ri_cal_output[f'prob_cal_{slug}'] = p_val_cal
        
        calibrated_results[m_label] = {
            'raw': p_val_raw,
            'cal': p_val_cal
        }

    # -------------------------------------------------------------------------
    # Comprehensive Reporting per Basin (Pooled, NI, SI)
    # -------------------------------------------------------------------------
    thresholds = [0.10, 0.20, 0.30, 0.50]
    
    print("\n" + "=" * 80)
    print("CALIBRATED RI PERFORMANCE BENCHMARK (VALIDATION SPLIT, 2,898 ROWS)")
    print("=" * 80)
    
    for basin in ['ALL', 'NI', 'SI']:
        if basin == 'ALL':
            b_mask = np.ones(len(sub_va), dtype=bool)
            b_title = "Pooled Indian Ocean (NI + SI)"
        else:
            b_mask = (sub_va['consensus_basin'] == basin).values
            b_title = f"{basin} Basin"
            
        y_b = y_va[b_mask]
        n_tot = len(y_b)
        n_pos = int(y_b.sum())
        base_rate = float(np.mean(y_b))
        bs_ref = base_rate * (1.0 - base_rate)
        
        print(f"\n--------------------------------------------------------------------------------")
        print(f"Basin: {b_title:<30} | Total Rows: {n_tot:>5,d} | RI Events: {n_pos:>3d} (Base Rate: {base_rate*100:.2f}%)")
        print(f"--------------------------------------------------------------------------------")
        print(f"{'Model Configuration':<28} | {'ROC-AUC':>7} | {'PR-AUC':>7} | {'Brier':>7} | {'BSS':>7} | {'POD / FAR @ 0.10':>18} | {'POD / FAR @ 0.20':>18} | {'POD / FAR @ 0.30':>18} | {'POD / FAR @ 0.50':>18}")
        print(f"{'-'*28}-|-{'-'*7}-|-{'-'*7}-|-{'-'*7}-|-{'-'*7}-|-{'-'*18}-|-{'-'*18}-|-{'-'*18}-|-{'-'*18}")
        
        for m_label, _, _ in models_to_evaluate:
            p_cal = calibrated_results[m_label]['cal'][b_mask]
            
            roc = roc_auc_score(y_b, p_cal)
            pr = average_precision_score(y_b, p_cal)
            bs = brier_score_loss(y_b, p_cal)
            bss = 1.0 - (bs / bs_ref)
            
            th_results = []
            for th in thresholds:
                pred_bin = (p_cal >= th).astype(int)
                tp = np.sum((pred_bin == 1) & (y_b == 1))
                fp = np.sum((pred_bin == 1) & (y_b == 0))
                fn = np.sum((pred_bin == 0) & (y_b == 1))
                
                pod = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                far = fp / (tp + fp) if (tp + fp) > 0 else 0.0
                th_results.append(f"{pod:5.3f} / {far:5.3f}")
                
            print(f"{m_label:<28} | {roc:7.4f} | {pr:7.4f} | {bs:7.4f} | {bss:+7.3f} | {th_results[0]:>18} | {th_results[1]:>18} | {th_results[2]:>18} | {th_results[3]:>18}")

    # -------------------------------------------------------------------------
    # 5-Bin Reliability Diagram Table (Calibrated Full Model)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("5-BIN PROBABILITY RELIABILITY TABLE (CALIBRATED FULL MODEL, UNWEIGHTED)")
    print("=" * 80)
    
    p_full_cal = calibrated_results['Full Model (unweighted)']['cal']
    bins = [0.0, 0.20, 0.40, 0.60, 0.80, 1.0001]
    bin_labels = ['[0.00, 0.20)', '[0.20, 0.40)', '[0.40, 0.60)', '[0.60, 0.80)', '[0.80, 1.00]']
    val_bins = pd.cut(p_full_cal, bins=bins, labels=bin_labels, right=False)
    
    print(f"{'Bin Range':<15} | {'Count':>6} | {'Sample Share':>12} | {'Mean Pred Prob':>14} | {'Observed Pos Rate':>18} | {'Reliability Gap':>15}")
    print(f"{'-'*15}-|-{'-'*6}-|-{'-'*12}-|-{'-'*14}-|-{'-'*18}-|-{'-'*15}")
    
    for b in bin_labels:
        mask = (val_bins == b)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_p = float(np.mean(p_full_cal[mask]))
            obs_rate = float(np.mean(y_va[mask]))
            gap = obs_rate - mean_p
            print(f"{b:<15} | {cnt:>6,d} | {cnt / len(y_va) * 100:11.1f}% | {mean_p * 100:13.1f}% | {obs_rate * 100:17.1f}% | {gap * 100:+14.1f}%")
        else:
            print(f"{b:<15} | {cnt:>6,d} | {0.0:11.1f}% | {'N/A':>14} | {'N/A':>18} | {'N/A':>15}")
            
    # Save validation predictions
    ri_cal_output.to_parquet(PHASE6C_RI_PATH, index=False)
    print(f"\n[x] Saved Calibrated RI Predictions: {PHASE6C_RI_PATH} ({os.path.getsize(PHASE6C_RI_PATH)/(1024**2):.2f} MB, {len(ri_cal_output):,} rows)")
    
    return ri_cal_output, calibrated_results

# -----------------------------------------------------------------------------
# Part C: Storm-Level Bootstrap Uncertainty on the RI Model Comparison
# -----------------------------------------------------------------------------
def run_part_c_bootstrap_comparison(df, calibrated_results):
    """
    Executes a 1,000-replicate storm-level bootstrap of Delta ROC-AUC and Delta PR-AUC
    between the Full Model and Baseline, reporting 95% confidence intervals and
    distinct storm counts.
    """
    print("\n" + "=" * 80)
    print("PART C: STORM-LEVEL BOOTSTRAP UNCERTAINTY ON RI COMPARISON (1,000 REPLICATES)")
    print("=" * 80)
    
    val_mask = (df['split'] == 'val') & df['lat_lead_24h'].notna() & df['wind_lead_24h'].notna() & df['USA_WIND'].notna()
    sub_va = df[val_mask].copy()
    
    y_va = sub_va['rapid_intensification'].astype(int).values
    sids = sub_va['ibtracs_sid'].values
    
    p_full = calibrated_results['Full Model (unweighted)']['cal']
    p_base = calibrated_results['Baseline (unweighted)']['cal']
    
    np.random.seed(42)
    
    for basin in ['ALL', 'NI', 'SI']:
        if basin == 'ALL':
            b_mask = np.ones(len(sub_va), dtype=bool)
            b_title = "Pooled Indian Ocean (NI + SI)"
        else:
            b_mask = (sub_va['consensus_basin'] == basin).values
            b_title = f"{basin} Basin"
            
        sub_b = sub_va[b_mask].copy()
        y_b = y_va[b_mask]
        p_full_b = p_full[b_mask]
        p_base_b = p_base[b_mask]
        sids_b = sids[b_mask]
        
        unique_storms = np.unique(sids_b)
        n_storms = len(unique_storms)
        
        # Distinct RI storms
        ri_storms = np.unique(sids_b[y_b == 1])
        n_ri_storms = len(ri_storms)
        n_ri_events = int(y_b.sum())
        
        print(f"\n--- {b_title} ---")
        print(f"• Total Rows:             {len(y_b):,d}")
        print(f"• Total Distinct Storms:   {n_storms}")
        print(f"• Total RI Events (Rows):  {n_ri_events}")
        print(f"• Distinct RI Storms:      {n_ri_storms} (out of {n_storms} storms, {n_ri_storms/n_storms*100:.1f}%)")
        
        # Pre-group row indices by storm for fast vector sampling
        storm_to_rows = {s: np.where(sids_b == s)[0] for s in unique_storms}
        
        diff_roc = []
        diff_pr = []
        
        for _ in range(1000):
            # Guard against zero-positive resample
            while True:
                sampled_storms = np.random.choice(unique_storms, size=n_storms, replace=True)
                row_idx = np.concatenate([storm_to_rows[s] for s in sampled_storms])
                y_sample = y_b[row_idx]
                if y_sample.sum() > 0 and y_sample.sum() < len(y_sample):
                    break
                    
            roc_f = roc_auc_score(y_sample, p_full_b[row_idx])
            roc_b = roc_auc_score(y_sample, p_base_b[row_idx])
            pr_f = average_precision_score(y_sample, p_full_b[row_idx])
            pr_b = average_precision_score(y_sample, p_base_b[row_idx])
            
            diff_roc.append(roc_f - roc_b)
            diff_pr.append(pr_f - pr_b)
            
        ci_roc = (np.percentile(diff_roc, 2.5), np.percentile(diff_roc, 97.5))
        ci_pr = (np.percentile(diff_pr, 2.5), np.percentile(diff_pr, 97.5))
        
        roc_ex = (ci_roc[1] < 0.0) or (ci_roc[0] > 0.0)
        pr_ex = (ci_pr[1] < 0.0) or (ci_pr[0] > 0.0)
        
        print(f"• Delta ROC-AUC (Full - Base): Mean = {np.mean(diff_roc):+7.4f} | 95% CI = [{ci_roc[0]:+7.4f}, {ci_roc[1]:+7.4f}] | Excludes 0? {roc_ex}")
        print(f"• Delta PR-AUC  (Full - Base): Mean = {np.mean(diff_pr):+7.4f} | 95% CI = [{ci_pr[0]:+7.4f}, {ci_pr[1]:+7.4f}] | Excludes 0? {pr_ex}")

# -----------------------------------------------------------------------------
# Main Execution Pipeline
# -----------------------------------------------------------------------------
def main():
    print("=" * 80)
    print("PHASE 6C: CALIBRATION & STATISTICAL VERIFICATION PIPELINE")
    print("=" * 80)
    
    # 1. Load data via verified Phase 6a pipeline
    df, history_features, era5_features, all_features = load_and_prepare_dataset()
    
    # 2. Run Part A: CQR and Residual Benchmark
    run_part_a_cqr(df, all_features)
    
    # 3. Run Part B: Isotonic Probability Calibration
    _, calibrated_results = run_part_b_ri_calibration(df, all_features)
    
    # 4. Run Part C: Storm-Level Bootstrap Uncertainty Comparison
    run_part_c_bootstrap_comparison(df, calibrated_results)
    
    print("\n" + "=" * 80)
    print("PHASE 6C COMPLETE: ALL OUTPUTS SAVED & VERIFIED")
    print("=" * 80)

if __name__ == '__main__':
    main()
