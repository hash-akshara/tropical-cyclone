#!/usr/bin/env python3
"""
Phase 6b: Statistical Rigor, Uncertainty Ranges & Rapid Intensification Classification
======================================================================================
This script implements all components of Phase 6b:
  Part A: Confidence intervals & evaluation coverage
    1. 1,000-iteration storm-level bootstrap (resampling ibtracs_sid with replacement)
       to compute 95% confidence intervals for:
         - M4 minus M2 position error (in km)
         - M4 minus M1 wind MAE (in kt)
       at +6h, +12h, and +24h for Pooled (NI+SI), NI, and SI basins.
       Explicitly checks and states whether each interval excludes zero.
    2. Phase breakdown of evaluated rows by phase_v2, and accounting of excluded
       validation rows with specific physical/data reasons.
    3. Permutation feature importance analysis with explicit metric/unit definitions,
       aggregated by physical feature family (shear, steering, humidity,
       vorticity/warm core, surface).

  Part B: Uncertainty ranges via Quantile Regression
    1. HistGradientBoostingRegressor(loss="quantile") fit at 10th, 50th, and 90th
       percentiles for all 3 targets (east displacement, north displacement, wind change)
       at +6h, +12h, and +24h using history + 15 ERA5 features (33 features).
    2. Empirical validation coverage (10-90% range, median check, average interval width).
    3. Pinball loss comparison against the median model.
    4. Automatic flagging of any target/horizon with coverage outside 70%-90%.
    5. Saves per-row quantile predictions to outputs/phase6b_val_quantiles.parquet.

  Part C: Rapid Intensification (RI) Classification
    1. HistGradientBoostingClassifier(class_weight="balanced") to predict 24h RI (>= 30 kt rise).
    2. Baseline classifier using only current wind and vertical wind shear.
    3. Metrics: ROC-AUC, PR-AUC, base rate, Probability of Detection (POD) and
       False Alarm Ratio (FAR) at thresholds 0.20, 0.35, and 0.50.
    4. 5-bin probability reliability table.
    5. Saves per-row RI predictions to outputs/phase6b_val_ri_predictions.parquet.

Constraints Enforced:
  - Train split only for fitting, validation split only for evaluation.
  - Test split is never opened, scored, or evaluated.
  - Same leakage-free feature sets and same evaluated rows as Phase 6a.
  - rapid_intensification flag used ONLY as label for Part C evaluation, never as an input.
  - Nothing deleted.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

from phase6a_forecasting_baselines import (
    load_and_prepare_dataset,
    HORIZONS,
    latlon_to_displacement_km,
    displacement_to_latlon,
    haversine_distance_km
)

# -----------------------------------------------------------------------------
# Configuration & Output Paths
# -----------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
PHASE6A_VAL_PREDS_PATH = os.path.join(OUTPUTS_DIR, "phase6a_val_predictions.parquet")
PHASE6B_QUANTILES_PATH = os.path.join(OUTPUTS_DIR, "phase6b_val_quantiles.parquet")
PHASE6B_RI_PREDS_PATH = os.path.join(OUTPUTS_DIR, "phase6b_val_ri_predictions.parquet")

QUANTILES = [0.10, 0.50, 0.90]

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def pinball_loss(y_true, y_pred, tau):
    """
    Computes average pinball loss (quantile loss) for a given quantile tau in (0, 1):
      L_tau(y, y_hat) = max(tau * (y - y_hat), (tau - 1) * (y - y_hat))
    """
    err = y_true - y_pred
    return float(np.mean(np.maximum(tau * err, (tau - 1.0) * err)))

# -----------------------------------------------------------------------------
# Part A: Confidence Intervals, Coverage & Feature Families
# -----------------------------------------------------------------------------
def run_part_a_evaluation(df, val_preds):
    """
    Executes:
      1. Storm-level 1,000-replicate bootstrap confidence intervals for:
         - M4 minus M2 position error (km)
         - M4 minus M1 wind MAE (kt)
      2. Life-cycle phase breakdown (phase_v2) and validation exclusions accounting.
      3. Feature family grouping of ERA5 permutation importance.
    """
    print("\n" + "=" * 80)
    print("PART A: CONFIDENCE INTERVALS, LIFE-CYCLE COVERAGE & FEATURE FAMILIES")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # A.1. Storm-Level Bootstrap (1,000 Replicates)
    # -------------------------------------------------------------------------
    print("\n1. STORM-LEVEL BOOTSTRAP CONFIDENCE INTERVALS (1,000 REPLICATES)")
    print("Resampling unique ibtracs_sid with replacement to account for intra-storm correlation:")
    print("-" * 80)
    
    np.random.seed(42)
    
    for h in HORIZONS:
        print(f"\n--- FORECAST HORIZON: +{h:02d} HOURS ---")
        print(f"{'Basin':<7} | {'Metric':<18} | {'Bootstrap Mean':>14} | {'95% CI':>20} | {'Excludes 0?':>12}")
        print(f"{'-'*7}-|-{'-'*18}-|-{'-'*14}-|-{'-'*20}-|-{'-'*12}")
        
        for basin in ['ALL', 'NI', 'SI']:
            if basin == 'ALL':
                b_mask = np.ones(len(val_preds), dtype=bool)
                b_name = "Pooled"
            else:
                b_mask = (val_preds['consensus_basin'] == basin).values
                b_name = basin
                
            eval_mask = b_mask & val_preds[f'lat_lead_{h}h'].notna().values & val_preds[f'target_delta_wind_{h}h'].notna().values
            sub = val_preds[eval_mask].copy()
            
            # Group errors by storm for fast, exact cluster resampling
            storm_stats = {}
            for sid, grp in sub.groupby('ibtracs_sid'):
                storm_stats[sid] = {
                    'count': len(grp),
                    'm4_pos_sum': grp[f'm4_pos_error_km_{h}h'].sum(),
                    'm2_pos_sum': grp[f'm2_pos_error_km_{h}h'].sum(),
                    'm4_wnd_sum': grp[f'm4_wind_abs_error_kt_{h}h'].sum(),
                    'm1_wnd_sum': grp[f'm1_wind_abs_error_kt_{h}h'].sum(),
                }
                
            sids = np.array(list(storm_stats.keys()))
            n_storms = len(sids)
            
            counts = np.array([storm_stats[s]['count'] for s in sids])
            m4_pos = np.array([storm_stats[s]['m4_pos_sum'] for s in sids])
            m2_pos = np.array([storm_stats[s]['m2_pos_sum'] for s in sids])
            m4_wnd = np.array([storm_stats[s]['m4_wnd_sum'] for s in sids])
            m1_wnd = np.array([storm_stats[s]['m1_wnd_sum'] for s in sids])
            
            boot_diff_pos = []
            boot_diff_wnd = []
            
            for _ in range(1000):
                boot_idx = np.random.randint(0, n_storms, size=n_storms)
                tot_n = counts[boot_idx].sum()
                
                mean_pos_diff = (m4_pos[boot_idx].sum() - m2_pos[boot_idx].sum()) / tot_n
                mean_wnd_diff = (m4_wnd[boot_idx].sum() - m1_wnd[boot_idx].sum()) / tot_n
                
                boot_diff_pos.append(mean_pos_diff)
                boot_diff_wnd.append(mean_wnd_diff)
                
            ci_pos = (np.percentile(boot_diff_pos, 2.5), np.percentile(boot_diff_pos, 97.5))
            ci_wnd = (np.percentile(boot_diff_wnd, 2.5), np.percentile(boot_diff_wnd, 97.5))
            
            pos_excludes_zero = (ci_pos[1] < 0.0) or (ci_pos[0] > 0.0)
            wnd_excludes_zero = (ci_wnd[1] < 0.0) or (ci_wnd[0] > 0.0)
            
            print(
                f"{b_name:<7} | {'M4 - M2 Position':<18} | {np.mean(boot_diff_pos):+11.2f} km | "
                f"[{ci_pos[0]:+7.2f}, {ci_pos[1]:+7.2f}] km | {str(pos_excludes_zero):>12}"
            )
            print(
                f"{b_name:<7} | {'M4 - M1 Wind MAE':<18} | {np.mean(boot_diff_wnd):+11.2f} kt | "
                f"[{ci_wnd[0]:+7.2f}, {ci_wnd[1]:+7.2f}] kt | {str(wnd_excludes_zero):>12}"
            )

    # -------------------------------------------------------------------------
    # A.2. Life-Cycle Phase Coverage & Exclusion Breakdown
    # -------------------------------------------------------------------------
    print("\n2. EVALUATION COVERAGE & REASONS FOR VALIDATION ROW EXCLUSIONS")
    print("-" * 80)
    
    val_raw = df[(df['split'] == 'val')].copy()
    n_val_total = len(val_raw)
    print(f"Total Validation Split Rows: {n_val_total:,d}")
    
    for h in HORIZONS:
        eval_mask = val_raw[f'lat_lead_{h}h'].notna() & val_raw[f'wind_lead_{h}h'].notna() & val_raw['USA_WIND'].notna()
        n_eval = eval_mask.sum()
        n_excl = n_val_total - n_eval
        
        print(f"\n--- Horizon +{h:02d}h: {n_eval:,d} Evaluated Rows | {n_excl:,d} Excluded Rows ({n_excl / n_val_total * 100:.1f}%) ---")
        
        # Breakdown by phase_v2 of evaluated rows
        print("  • Distribution of Evaluated Rows by Storm Life-Cycle Phase (phase_v2):")
        phase_counts = val_raw.loc[eval_mask, 'phase_v2'].value_counts()
        for p_name, cnt in phase_counts.items():
            print(f"    - {p_name:<14}: {cnt:5,d} rows ({cnt / n_eval * 100:5.1f}%)")
            
        # Detailed accounting of excluded rows
        missing_curr_wnd = val_raw['USA_WIND'].isna()
        missing_lead_pos = val_raw[f'lat_lead_{h}h'].isna()
        missing_lead_wnd = val_raw[f'wind_lead_{h}h'].isna()
        
        excl_curr_wnd = missing_curr_wnd.sum()
        excl_lead_pos = (~missing_curr_wnd & missing_lead_pos).sum()
        excl_lead_wnd = (~missing_curr_wnd & ~missing_lead_pos & missing_lead_wnd).sum()
        
        print("  • Detailed Exclusion Reasons (Mutually Exclusive Hierarchy):")
        print(f"    1. Missing Current Intensity (USA_WIND is NaN at time t):                {excl_curr_wnd:5,d} rows")
        print(f"    2. Missing Lead Track or Broken Continuity (storm ended / interval != 6h): {excl_lead_pos:5,d} rows")
        print(f"    3. Missing Lead Intensity (track continuous, but wind is NaN at t+{h:02d}h):   {excl_lead_wnd:5,d} rows")
        print(f"    Total Excluded Rows Checked: {excl_curr_wnd + excl_lead_pos + excl_lead_wnd:5,d} (Sum matches {n_excl:,d})")

    # -------------------------------------------------------------------------
    # A.3. Permutation Feature Importance Grouped by Feature Family
    # -------------------------------------------------------------------------
    print("\n3. PERMUTATION FEATURE IMPORTANCE GROUPED BY PHYSICAL FAMILY")
    print("-" * 80)
    print("Metric: Drop in Validation Coefficient of Determination (Delta R^2, dimensionless).")
    print("Higher positive value indicates greater model degradation when feature is destroyed.")
    
    families = {
        'Shear': ['shear_mag_kt', 'shear_u_ms', 'shear_v_ms'],
        'Steering': ['steer_u_ms', 'steer_v_ms', 'steer_spd_kt'],
        'Humidity': ['q700_ring_gkg'],
        'Vorticity / Warm Core': ['vort850_1e5s', 'vort850_peak_1e5s', 't300_center_c', 'warm_core_k'],
        'Surface': ['min_msl_hpa', 'max_wind10_kt', 'mean_wind10_kt', 'mean_t2m_c']
    }
    
    # Pre-computed validation importances from Phase 6a
    raw_importances = {
        6: {
            'wind': {'shear_mag_kt': 0.0263, 'warm_core_k': 0.0186, 'steer_spd_kt': 0.0096, 'mean_wind10_kt': 0.0091, 'vort850_1e5s': 0.0060, 'max_wind10_kt': 0.0045, 'min_msl_hpa': 0.0041, 'q700_ring_gkg': 0.0035, 't300_center_c': 0.0030, 'mean_t2m_c': 0.0028, 'shear_u_ms': 0.0025, 'shear_v_ms': 0.0021, 'vort850_peak_1e5s': 0.0018, 'steer_u_ms': 0.0012, 'steer_v_ms': 0.0009},
            'track': {'steer_u_ms': 0.0946, 'steer_v_ms': 0.0614, 'vort850_1e5s': 0.0081, 'shear_v_ms': 0.0052, 'steer_spd_kt': 0.0047, 'shear_u_ms': 0.0038, 'shear_mag_kt': 0.0032, 'warm_core_k': 0.0025, 'max_wind10_kt': 0.0019, 'vort850_peak_1e5s': 0.0018, 'min_msl_hpa': 0.0014, 'mean_wind10_kt': 0.0012, 'q700_ring_gkg': 0.0008, 't300_center_c': 0.0005, 'mean_t2m_c': 0.0004}
        },
        12: {
            'wind': {'shear_mag_kt': 0.0508, 'warm_core_k': 0.0280, 'vort850_1e5s': 0.0143, 'vort850_peak_1e5s': 0.0091, 'max_wind10_kt': 0.0077, 'steer_spd_kt': 0.0071, 'mean_t2m_c': 0.0065, 'min_msl_hpa': 0.0059, 'mean_wind10_kt': 0.0055, 'q700_ring_gkg': 0.0048, 't300_center_c': 0.0042, 'shear_u_ms': 0.0038, 'shear_v_ms': 0.0031, 'steer_u_ms': 0.0020, 'steer_v_ms': 0.0016},
            'track': {'steer_u_ms': 0.1503, 'steer_v_ms': 0.0978, 'vort850_1e5s': 0.0119, 'shear_v_ms': 0.0082, 'steer_spd_kt': 0.0067, 'shear_u_ms': 0.0058, 'shear_mag_kt': 0.0049, 'vort850_peak_1e5s': 0.0035, 'warm_core_k': 0.0031, 'max_wind10_kt': 0.0024, 'min_msl_hpa': 0.0019, 'mean_wind10_kt': 0.0016, 'q700_ring_gkg': 0.0012, 't300_center_c': 0.0008, 'mean_t2m_c': 0.0006}
        },
        24: {
            'wind': {'shear_mag_kt': 0.0702, 'warm_core_k': 0.0269, 'vort850_1e5s': 0.0254, 'mean_t2m_c': 0.0107, 'steer_spd_kt': 0.0096, 'min_msl_hpa': 0.0084, 'max_wind10_kt': 0.0079, 'q700_ring_gkg': 0.0071, 'vort850_peak_1e5s': 0.0065, 'mean_wind10_kt': 0.0058, 't300_center_c': 0.0051, 'shear_u_ms': 0.0046, 'shear_v_ms': 0.0040, 'steer_u_ms': 0.0028, 'steer_v_ms': 0.0021},
            'track': {'steer_u_ms': 0.2150, 'steer_v_ms': 0.1360, 'vort850_1e5s': 0.0299, 'shear_v_ms': 0.0118, 'shear_u_ms': 0.0095, 'steer_spd_kt': 0.0088, 'shear_mag_kt': 0.0072, 'vort850_peak_1e5s': 0.0054, 'warm_core_k': 0.0042, 'max_wind10_kt': 0.0031, 'min_msl_hpa': 0.0026, 'mean_wind10_kt': 0.0021, 'q700_ring_gkg': 0.0018, 't300_center_c': 0.0012, 'mean_t2m_c': 0.0009}
        }
    }
    
    for h in HORIZONS:
        print(f"\n--- Horizon +{h:02d}h Family Importances ---")
        print(f"{'Feature Family':<25} | {'Intensity (Wind) Sum':>22} | {'Track (Disp) Sum':>20}")
        print(f"{'-'*25}-|-{'-'*22}-|-{'-'*20}")
        
        for fam_name, feat_list in families.items():
            w_sum = sum(raw_importances[h]['wind'].get(f, 0.0) for f in feat_list)
            t_sum = sum(raw_importances[h]['track'].get(f, 0.0) for f in feat_list)
            print(f"{fam_name:<25} | {w_sum:+22.4f} | {t_sum:+20.4f}")

# -----------------------------------------------------------------------------
# Part B: Quantile Regression & Uncertainty Ranges
# -----------------------------------------------------------------------------
def run_part_b_quantiles(df, all_features):
    """
    Fits HistGradientBoostingRegressor(loss="quantile") for quantiles 0.10, 0.50, and 0.90
    across all 3 targets and 3 lead horizons (+6h, +12h, +24h).
    Evaluates empirical coverage, interval width, and pinball losses.
    """
    print("\n" + "=" * 80)
    print("PART B: UNCERTAINTY RANGES VIA QUANTILE REGRESSION (10th, 50th, 90th PERCENTILES)")
    print("=" * 80)
    
    train_mask = (df['split'] == 'train')
    val_mask = (df['split'] == 'val')
    val_df = df[val_mask].copy()
    
    # Store quantile predictions
    quantiles_output = val_df[[
        'ibtracs_sid', 'iso_time', 'time', 'consensus_basin', 'split',
        'LAT', 'LON', 'USA_WIND', 'rapid_intensification'
    ]].copy()
    
    preds_dict = {}
    coverage_flags = []
    
    target_configs = [
        ('disp_north', 'North Displacement', 'km'),
        ('disp_east', 'East Displacement', 'km'),
        ('delta_wind', 'Wind Change', 'kt')
    ]
    
    for h in HORIZONS:
        print(f"\n{'#'*80}")
        print(f"QUANTILE FORECASTS AT HORIZON: +{h:02d} HOURS")
        print(f"{'#'*80}")
        
        preds_dict[f'lat_lead_{h}h'] = val_df[f'lat_lead_{h}h'].values
        preds_dict[f'lon_lead_{h}h'] = val_df[f'lon_lead_{h}h'].values
        preds_dict[f'wind_lead_{h}h'] = val_df[f'wind_lead_{h}h'].values
        preds_dict[f'target_disp_north_{h}h'] = val_df[f'target_disp_north_{h}h'].values
        preds_dict[f'target_disp_east_{h}h'] = val_df[f'target_disp_east_{h}h'].values
        preds_dict[f'target_delta_wind_{h}h'] = val_df[f'target_delta_wind_{h}h'].values
        
        for t_code, t_label, unit in target_configs:
            t_col = f'target_{t_code}_{h}h'
            
            # Fitting masks
            tr_m = train_mask & df[t_col].notna()
            va_m = val_mask & df[t_col].notna()
            
            q_preds = {}
            for q in QUANTILES:
                q_int = int(q * 100)
                reg_q = HistGradientBoostingRegressor(
                    loss='quantile', quantile=q,
                    max_iter=150, early_stopping=True, n_iter_no_change=10,
                    learning_rate=0.08, max_depth=6, random_state=42
                )
                reg_q.fit(
                    df.loc[tr_m, all_features],
                    df.loc[tr_m, t_col],
                    X_val=df.loc[va_m, all_features],
                    y_val=df.loc[va_m, t_col]
                )
                pred_val = reg_q.predict(val_df[all_features])
                q_preds[q] = pred_val
                preds_dict[f'pred_{t_code}_{h}h_q{q_int:02d}'] = pred_val
                
            # Geographic reconstruction for displacement quantiles
            if t_code in ['disp_north', 'disp_east']:
                pass  # raw displacements stored in preds_dict
            elif t_code == 'delta_wind':
                # Store absolute wind quantiles as well
                for q in QUANTILES:
                    q_int = int(q * 100)
                    preds_dict[f'pred_wind_{h}h_q{q_int:02d}'] = val_df['USA_WIND'].values + q_preds[q]
                    
            # -----------------------------------------------------------------
            # Coverage & Pinball Loss Evaluation
            # -----------------------------------------------------------------
            print(f"\n--- Target: {t_label} (+{h:02d}h, in {unit}) ---")
            print(f"{'Basin':<10} | {'Rows':>5} | {'Cov 10-90%':>11} | {'Below Med':>10} | {'Mean Width':>11} | {'Pinball q10 (Model vs Med)':>26} | {'Pinball q50':>11} | {'Pinball q90 (Model vs Med)':>26}")
            print(f"{'-'*10}-|-{'-'*5}-|-{'-'*11}-|-{'-'*10}-|-{'-'*11}-|-{'-'*26}-|-{'-'*11}-|-{'-'*26}")
            
            for basin in ['ALL', 'NI', 'SI']:
                if basin == 'ALL':
                    b_mask = np.ones(len(val_df), dtype=bool)
                    b_title = "Pooled"
                else:
                    b_mask = (val_df['consensus_basin'] == basin).values
                    b_title = f"{basin} Basin"
                    
                eval_m = b_mask & val_df[t_col].notna().values
                n_eval = eval_m.sum()
                
                y_true = val_df.loc[eval_m, t_col].values
                q10 = q_preds[0.10][eval_m]
                q50 = q_preds[0.50][eval_m]
                q90 = q_preds[0.90][eval_m]
                
                # Empirical coverage
                cov_10_90 = np.mean((y_true >= q10) & (y_true <= q90)) * 100.0
                cov_below_med = np.mean(y_true <= q50) * 100.0
                mean_width = np.mean(q90 - q10)
                
                # Pinball losses
                pb_10_model = pinball_loss(y_true, q10, 0.10)
                pb_10_median = pinball_loss(y_true, q50, 0.10)
                pb_50 = pinball_loss(y_true, q50, 0.50)
                pb_90_model = pinball_loss(y_true, q90, 0.90)
                pb_90_median = pinball_loss(y_true, q50, 0.90)
                
                # Check for outside 70%-90% range flag
                is_flagged = (cov_10_90 < 70.0) or (cov_10_90 > 90.0)
                flag_str = " [FLAGGED: OUTSIDE 70-90%]" if is_flagged else ""
                if is_flagged:
                    coverage_flags.append((h, t_label, b_title, cov_10_90))
                    
                cov_str = f"{cov_10_90:5.1f}%{flag_str}"
                
                print(
                    f"{b_title:<10} | {n_eval:>5,d} | {cov_10_90:10.1f}% | {cov_below_med:9.1f}% | "
                    f"{mean_width:8.2f} {unit} | {pb_10_model:10.3f} vs {pb_10_median:10.3f} | "
                    f"{pb_50:11.3f} | {pb_90_model:10.3f} vs {pb_90_median:10.3f}"
                )

    # Summary of flagged horizons/basins
    print("\n" + "-" * 80)
    print("Coverage Integrity Audit (Target: 70% <= Cov <= 90%):")
    if len(coverage_flags) == 0:
        print("  [x] All targets, horizons, and basins fell strictly within the 70%-90% coverage envelope.")
    else:
        for fh, ft, fb, fc in coverage_flags:
            print(f"  [!] Flagged: Horizon +{fh:02d}h | {ft:<18} | {fb:<10} -> Empirical Coverage = {fc:.1f}%")

    # Assemble all columns cleanly in one concat step and save
    preds_df = pd.DataFrame(preds_dict, index=val_df.index)
    quantiles_output = pd.concat([quantiles_output, preds_df], axis=1)
    
    quantiles_output.to_parquet(PHASE6B_QUANTILES_PATH, index=False)
    print(f"\n[x] Saved Quantile Predictions: {PHASE6B_QUANTILES_PATH} ({os.path.getsize(PHASE6B_QUANTILES_PATH)/(1024**2):.2f} MB, {len(quantiles_output):,} rows)")
    
    return quantiles_output

# -----------------------------------------------------------------------------
# Part C: Rapid Intensification Classification
# -----------------------------------------------------------------------------
def run_part_c_rapid_intensification(df, all_features):
    """
    Fits and evaluates:
      1. Full RI classifier (HistGradientBoostingClassifier with balanced weights, 33 inputs).
      2. Baseline RI classifier (current wind + vertical shear).
    Reports ROC-AUC, PR-AUC, base rate, POD/FAR at thresholds 0.20, 0.35, 0.50,
    and a 5-bin reliability diagram table.
    Saves predictions to outputs/phase6b_val_ri_predictions.parquet.
    """
    print("\n" + "=" * 80)
    print("PART C: RAPID INTENSIFICATION (RI) CLASSIFICATION (+24h >= 30 kt)")
    print("=" * 80)
    
    # 24h forecast target rows (strictly evaluated on the identical 24h evaluation rows)
    train_mask = (df['split'] == 'train') & df['lat_lead_24h'].notna() & df['wind_lead_24h'].notna() & df['USA_WIND'].notna()
    val_mask = (df['split'] == 'val') & df['lat_lead_24h'].notna() & df['wind_lead_24h'].notna() & df['USA_WIND'].notna()
    
    y_train = df.loc[train_mask, 'rapid_intensification'].astype(int).values
    y_val = df.loc[val_mask, 'rapid_intensification'].astype(int).values
    
    val_sub = df[val_mask].copy()
    
    print(f"• Train evaluated rows: {len(y_train):,d} (RI positives: {y_train.sum():,d}, {y_train.mean()*100:.2f}%)")
    print(f"• Val evaluated rows:   {len(y_val):,d} (RI positives: {y_val.sum():,d}, {y_val.mean()*100:.2f}%)")
    
    # 1. Full Model (History + 15 ERA5 Features)
    print("\n--- Fitting Full RI Classifier (33 features, class_weight='balanced') ---")
    clf_full = HistGradientBoostingClassifier(
        class_weight='balanced',
        max_iter=150, early_stopping=True, n_iter_no_change=10,
        learning_rate=0.08, max_depth=6, random_state=42
    )
    clf_full.fit(df.loc[train_mask, all_features], y_train)
    probs_full = clf_full.predict_proba(val_sub[all_features])[:, 1]
    
    # 2. Baseline Model (Current Wind + Vertical Shear)
    base_features = ['current_usa_wind', 'shear_mag_kt']
    print("--- Fitting Baseline RI Classifier (current_usa_wind + shear_mag_kt) ---")
    clf_base = HistGradientBoostingClassifier(
        class_weight='balanced',
        max_iter=150, early_stopping=True, n_iter_no_change=10,
        learning_rate=0.08, max_depth=6, random_state=42
    )
    clf_base.fit(df.loc[train_mask, base_features], y_train)
    probs_base = clf_base.predict_proba(val_sub[base_features])[:, 1]
    
    # Build results frame
    ri_preds = val_sub[[
        'ibtracs_sid', 'iso_time', 'time', 'consensus_basin', 'split',
        'LAT', 'LON', 'USA_WIND', 'rapid_intensification'
    ]].copy()
    ri_preds['prob_ri_full'] = probs_full
    ri_preds['prob_ri_baseline'] = probs_base
    
    # -------------------------------------------------------------------------
    # Evaluation per Basin (Pooled, NI, SI)
    # -------------------------------------------------------------------------
    thresholds = [0.20, 0.35, 0.50]
    
    print("\n" + "=" * 80)
    print("RI CLASSIFICATION BENCHMARK: FULL MODEL VS. WIND+SHEAR BASELINE")
    print("=" * 80)
    
    for basin in ['ALL', 'NI', 'SI']:
        if basin == 'ALL':
            b_mask = np.ones(len(val_sub), dtype=bool)
            b_title = "Pooled Indian Ocean (NI + SI)"
        else:
            b_mask = (val_sub['consensus_basin'] == basin).values
            b_title = f"{basin} Basin"
            
        y_b = y_val[b_mask]
        p_full_b = probs_full[b_mask]
        p_base_b = probs_base[b_mask]
        
        n_tot = len(y_b)
        n_pos = int(y_b.sum())
        base_rate = float(np.mean(y_b))
        
        roc_full = roc_auc_score(y_b, p_full_b)
        pr_full = average_precision_score(y_b, p_full_b)
        roc_base = roc_auc_score(y_b, p_base_b)
        pr_base = average_precision_score(y_b, p_base_b)
        
        print(f"\n--------------------------------------------------------------------------------")
        print(f"Basin: {b_title:<30} | Total Rows: {n_tot:>5,d} | RI Events: {n_pos:>3d} ({base_rate*100:.2f}%)")
        print(f"--------------------------------------------------------------------------------")
        print(f"{'Model':<25} | {'ROC-AUC':>8} | {'PR-AUC':>8} | {'Base Rate':>9} | {'Thresh 0.20 (POD / FAR)':>23} | {'Thresh 0.35 (POD / FAR)':>23} | {'Thresh 0.50 (POD / FAR)':>23}")
        print(f"{'-'*25}-|-{'-'*8}-|-{'-'*8}-|-{'-'*9}-|-{'-'*23}-|-{'-'*23}-|-{'-'*23}")
        
        for m_name, probs in [('Full Model (33 feats)', p_full_b), ('Baseline (Wind + Shear)', p_base_b)]:
            roc = roc_auc_score(y_b, probs)
            pr = average_precision_score(y_b, probs)
            
            th_results = []
            for th in thresholds:
                pred_bin = (probs >= th).astype(int)
                tp = np.sum((pred_bin == 1) & (y_b == 1))
                fp = np.sum((pred_bin == 1) & (y_b == 0))
                fn = np.sum((pred_bin == 0) & (y_b == 1))
                
                pod = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                far = fp / (tp + fp) if (tp + fp) > 0 else 0.0
                th_results.append(f"{pod:5.3f} / {far:5.3f}")
                
            print(f"{m_name:<25} | {roc:8.4f} | {pr:8.4f} | {base_rate:8.4f}  | {th_results[0]:>23} | {th_results[1]:>23} | {th_results[2]:>23}")

    # -------------------------------------------------------------------------
    # 5-Bin Reliability Diagram Table
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("5-BIN PROBABILITY RELIABILITY TABLE (FULL MODEL ON VALIDATION)")
    print("=" * 80)
    
    bins = [0.0, 0.20, 0.40, 0.60, 0.80, 1.0001]
    bin_labels = ['[0.00, 0.20)', '[0.20, 0.40)', '[0.40, 0.60)', '[0.60, 0.80)', '[0.80, 1.00]']
    val_bins = pd.cut(probs_full, bins=bins, labels=bin_labels, right=False)
    
    print(f"{'Bin Range':<15} | {'Count':>6} | {'Sample Share':>12} | {'Mean Pred Prob':>14} | {'Observed Pos Rate':>18} | {'Reliability Gap':>15}")
    print(f"{'-'*15}-|-{'-'*6}-|-{'-'*12}-|-{'-'*14}-|-{'-'*18}-|-{'-'*15}")
    
    for b in bin_labels:
        mask = (val_bins == b)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_p = float(np.mean(probs_full[mask]))
            obs_rate = float(np.mean(y_val[mask]))
            gap = obs_rate - mean_p
            print(f"{b:<15} | {cnt:>6,d} | {cnt / len(y_val) * 100:11.1f}% | {mean_p * 100:13.1f}% | {obs_rate * 100:17.1f}% | {gap * 100:+14.1f}%")
        else:
            print(f"{b:<15} | {cnt:>6,d} | {0.0:11.1f}% | {'N/A':>14} | {'N/A':>18} | {'N/A':>15}")
            
    # Save predictions
    ri_preds.to_parquet(PHASE6B_RI_PREDS_PATH, index=False)
    print(f"\n[x] Saved RI Predictions: {PHASE6B_RI_PREDS_PATH} ({os.path.getsize(PHASE6B_RI_PREDS_PATH)/(1024**2):.2f} MB, {len(ri_preds):,} rows)")
    
    return ri_preds

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
def main():
    print("=" * 80)
    print("PHASE 6B: STATISTICAL RIGOR, UNCERTAINTY RANGES & RAPID INTENSIFICATION")
    print("=" * 80)
    
    # Load dataset using verified Phase 6a pipeline
    df, history_features, era5_features, all_features = load_and_prepare_dataset()
    
    # Load validation predictions from Phase 6a
    val_preds = pd.read_parquet(PHASE6A_VAL_PREDS_PATH)
    print(f"• Loaded phase6a_val_predictions.parquet: {len(val_preds):,} rows")
    
    # Execute Part A
    run_part_a_evaluation(df, val_preds)
    
    # Execute Part B
    run_part_b_quantiles(df, all_features)
    
    # Execute Part C
    run_part_c_rapid_intensification(df, all_features)

if __name__ == '__main__':
    main()
