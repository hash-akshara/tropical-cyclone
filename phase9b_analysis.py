#!/usr/bin/env python3
"""
Phase 9b: Corrected Alert Comparisons, Noisy-Input Retrain, and Sign-Corrected Clusters
========================================================================================
This script executes the complete analysis for Phase 9b:
- Part A: Corrected Alert Comparisons & E2-Onset Evaluation
- Part B: Noisy-Input Retrain (SD = 12 kt Gaussian noise before building lags)
- Part C: Gaussian Null Benchmark (k=2..7), Effect Sizes, and 48-Hour Cluster Prediction

Safety & Environment:
- Strict execution in ./venv-torch
- Train split used for fitting; Validation split used for evaluation
- Test split remains untouched
- Deletes nothing and modifies no existing outputs
"""

import os
import sys
import time

os.environ['MPLCONFIGDIR'] = '/tmp/mpl_cache'
os.makedirs('/tmp/mpl_cache', exist_ok=True)

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    mean_absolute_error, roc_auc_score, average_precision_score,
    accuracy_score, silhouette_score, adjusted_rand_score
)
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
CACHE_DIR = os.path.join(OUTPUTS_DIR, "cache")
MODEL_TABLE_PATH = os.path.join(OUTPUTS_DIR, "model_table_v2.parquet")
COMBINED_INDEX_PATH = os.path.join(CACHE_DIR, "combined_index.parquet")

PHASE9_ALERTS_PATH = os.path.join(OUTPUTS_DIR, "phase9_val_alerts.parquet")
PHASE9_STRESS_PATH = os.path.join(OUTPUTS_DIR, "phase9_realtime_stress_test.parquet")
PHASE9_CLUSTERS_PATH = os.path.join(OUTPUTS_DIR, "phase9_clusters_sign_corrected.parquet")

OUT_A_PATH = os.path.join(OUTPUTS_DIR, "phase9b_val_alerts_comparison.parquet")
OUT_B_PATH = os.path.join(OUTPUTS_DIR, "phase9b_noisy_retrain_eval.parquet")
OUT_C_PATH = os.path.join(OUTPUTS_DIR, "phase9b_cluster_statistics.parquet")

from phase6a_forecasting_baselines import load_and_prepare_dataset
from phase8c_analysis import load_scale_free_and_rt_data, eta_squared, cramers_v


# =============================================================================
# CONTINGENCY & METRIC HELPERS
# =============================================================================
def calc_contingency(alerts, events):
    """
    Computes Hits, Misses, False Alarms, Correct Rejections, POD, FAR, POFD, and PSS.
    """
    a = np.asarray(alerts).astype(int)
    e = np.asarray(events).astype(int)
    
    hits = int(np.sum((a == 1) & (e == 1)))
    misses = int(np.sum((a == 0) & (e == 1)))
    fa = int(np.sum((a == 1) & (e == 0)))
    cr = int(np.sum((a == 0) & (e == 0)))
    
    total_alerts = hits + fa
    total_events = hits + misses
    total_non_events = fa + cr
    
    pod = hits / total_events if total_events > 0 else 0.0
    far = fa / total_alerts if total_alerts > 0 else 0.0
    pofd = fa / total_non_events if total_non_events > 0 else 0.0
    pss = pod - pofd
    
    return {
        'alerts_issued': total_alerts,
        'hits': hits,
        'misses': misses,
        'false_alarms': fa,
        'correct_rejections': cr,
        'total_events': total_events,
        'total_non_events': total_non_events,
        'pod': pod,
        'far': far,
        'pofd': pofd,
        'pss': pss
    }


# =============================================================================
# PART A: CORRECTED ALERT COMPARISONS & E2-ONSET EVALUATION
# =============================================================================
def run_part_a():
    print("=" * 80)
    print("PART A: CORRECTED ALERT COMPARISONS & E2-ONSET EVALUATION")
    print("=" * 80)
    
    # 1. Load Phase 9 Validation Alerts
    df_val = pd.read_parquet(PHASE9_ALERTS_PATH)
    n_va = len(df_val)
    val_sids = df_val['ibtracs_sid'].unique()
    n_val_storms = len(val_sids)
    print(f"• Loaded Phase 9 Validation Alerts: {n_va:,d} crops across {n_val_storms:,d} unique storms.")
    print("  [Reconciliation]: The Phase 9 text header mentioned 114 storms, but the actual validation")
    print(f"  evaluation dataset contains exactly {n_val_storms} unique storms, which was used for all rate denominators.")
    
    # Define events
    # E1: RI >= 30 kt in 24 h
    # E2: USA_WIND at t+24h >= 64 kt
    # E2-onset: USA_WIND at t < 64 kt AND USA_WIND at t+24h >= 64 kt
    df_val['event_E1'] = df_val['event_E1'].astype(int)
    df_val['event_E2'] = df_val['event_E2'].astype(int)
    df_val['event_E2_onset'] = ((df_val['USA_WIND'] < 64.0) & (df_val['wind_lead_24h'] >= 64.0)).astype(int)
    
    # -------------------------------------------------------------------------
    # (1) Bootstrap Differences: L1 minus B2 on E1, L2 minus B1 on E2
    # -------------------------------------------------------------------------
    print("\n--- (1) Storm-Level Bootstrap Differences (1,000 Replicates by Storm) ---")
    sid_to_rows = {sid: np.where(df_val['ibtracs_sid'].values == sid)[0] for sid in val_sids}
    
    rng = np.random.RandomState(42)
    diff_pss_l1_b2 = []
    diff_pod_l1_b2 = []
    diff_far_l1_b2 = []
    
    diff_pss_l2_b1 = []
    diff_pod_l2_b1 = []
    diff_far_l2_b1 = []
    
    e1_all = df_val['event_E1'].values
    e2_all = df_val['event_E2'].values
    l1_all = df_val['alert_L1'].values
    l2_all = df_val['alert_L2'].values
    b1_all = df_val['alert_B1'].values
    b2_all = df_val['alert_B2'].values
    
    for _ in range(1000):
        s_sids = rng.choice(val_sids, size=n_val_storms, replace=True)
        s_rows = np.concatenate([sid_to_rows[sid] for sid in s_sids])
        
        # E1: L1 minus B2
        m_l1 = calc_contingency(l1_all[s_rows], e1_all[s_rows])
        m_b2 = calc_contingency(b2_all[s_rows], e1_all[s_rows])
        diff_pss_l1_b2.append(m_l1['pss'] - m_b2['pss'])
        diff_pod_l1_b2.append(m_l1['pod'] - m_b2['pod'])
        diff_far_l1_b2.append(m_l1['far'] - m_b2['far'])
        
        # E2: L2 minus B1
        m_l2 = calc_contingency(l2_all[s_rows], e2_all[s_rows])
        m_b1 = calc_contingency(b1_all[s_rows], e2_all[s_rows])
        diff_pss_l2_b1.append(m_l2['pss'] - m_b1['pss'])
        diff_pod_l2_b1.append(m_l2['pod'] - m_b1['pod'])
        diff_far_l2_b1.append(m_l2['far'] - m_b1['far'])
        
    print("1. L1 minus B2 on E1 (Rapid Intensification):")
    print(f"   • Peirce Difference:   {np.mean(diff_pss_l1_b2):+.4f} [95% CI: {np.percentile(diff_pss_l1_b2, 2.5):+.4f}, {np.percentile(diff_pss_l1_b2, 97.5):+.4f}] (Excludes 0? {'YES' if np.percentile(diff_pss_l1_b2, 2.5) > 0 or np.percentile(diff_pss_l1_b2, 97.5) < 0 else 'NO'})")
    print(f"   • POD Difference:      {np.mean(diff_pod_l1_b2)*100:+.2f}% [95% CI: {np.percentile(diff_pod_l1_b2, 2.5)*100:+.2f}%, {np.percentile(diff_pod_l1_b2, 97.5)*100:+.2f}%]")
    print(f"   • FAR Difference:      {np.mean(diff_far_l1_b2)*100:+.2f}% [95% CI: {np.percentile(diff_far_l1_b2, 2.5)*100:+.2f}%, {np.percentile(diff_far_l1_b2, 97.5)*100:+.2f}%]")
    
    print("\n2. L2 minus B1 on E2 (24h Wind >= 64 kt):")
    print(f"   • Peirce Difference:   {np.mean(diff_pss_l2_b1):+.4f} [95% CI: {np.percentile(diff_pss_l2_b1, 2.5):+.4f}, {np.percentile(diff_pss_l2_b1, 97.5):+.4f}] (Excludes 0? {'YES' if np.percentile(diff_pss_l2_b1, 2.5) > 0 or np.percentile(diff_pss_l2_b1, 97.5) < 0 else 'NO'})")
    print(f"   • POD Difference:      {np.mean(diff_pod_l2_b1)*100:+.2f}% [95% CI: {np.percentile(diff_pod_l2_b1, 2.5)*100:+.2f}%, {np.percentile(diff_pod_l2_b1, 97.5)*100:+.2f}%]")
    print(f"   • FAR Difference:      {np.mean(diff_far_l2_b1)*100:+.2f}% [95% CI: {np.percentile(diff_far_l2_b1, 2.5)*100:+.2f}%, {np.percentile(diff_far_l2_b1, 97.5)*100:+.2f}%]")

    # -------------------------------------------------------------------------
    # (2) Event E2-onset: Rows with current_usa_wind < 64 kt
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("--- (2) Event E2-Onset Evaluation (Only on Rows with Current USA_WIND < 64 kt) ---")
    print("-" * 80)
    mask_lt64 = (df_val['USA_WIND'] < 64.0)
    df_lt64 = df_val[mask_lt64].copy().reset_index(drop=True)
    n_lt64 = len(df_lt64)
    n_e2_on = int(df_lt64['event_E2_onset'].sum())
    n_ne_on = n_lt64 - n_e2_on
    
    print(f"• Total Rows with current_usa_wind < 64 kt: {n_lt64:,d} / {n_va:,d} ({n_lt64/n_va*100:.2f}%)")
    print(f"• E2-Onset Events:                           {n_e2_on:,d} / {n_lt64:,d} ({n_e2_on/n_lt64*100:.2f}%)")
    print(f"• Non-Events (never reaching 64 kt at +24h): {n_ne_on:,d} / {n_lt64:,d} ({n_ne_on/n_lt64*100:.2f}%)")
    
    rules_onset = [
        ('L2 (Warning: q90 Wind >= 64kt)', 'alert_L2'),
        ('B1 (Baseline: Current >= 50kt [50-63kt])', 'alert_B1'),
        ('B2 (Baseline: Current >= 35kt & Δ12h >= 10kt)', 'alert_B2'),
    ]
    
    print("\nContingency Table on Rows with current_usa_wind < 64 kt:")
    print(f"{'Rule':<46} | {'Alerts Issued':>16} | {'Hits / Events (POD)':>22} | {'FA / Alerts (FAR)':>20} | {'POFD':>10} | {'Peirce Skill':>12}")
    print(f"{'-'*46}-|-{'-'*16}-|-{'-'*22}-|-{'-'*20}-|-{'-'*10}-|-{'-'*12}")
    
    metrics_onset = {}
    for r_name, r_col in rules_onset:
        m = calc_contingency(df_lt64[r_col].values, df_lt64['event_E2_onset'].values)
        metrics_onset[r_col] = m
        alerts_str = f"{m['alerts_issued']:,d} / {n_lt64:,d} ({m['alerts_issued']/n_lt64*100:.2f}%)"
        hits_str = f"{m['hits']:,d} / {n_e2_on:,d} ({m['pod']*100:.2f}%)"
        far_str = f"{m['false_alarms']:,d} / {m['alerts_issued']:,d} ({m['far']*100:.2f}%)" if m['alerts_issued'] > 0 else "0 / 0 (0.00%)"
        pofd_str = f"{m['pofd']*100:.2f}%"
        pss_str = f"{m['pss']:+.4f}"
        print(f"{r_name:<46} | {alerts_str:>16} | {hits_str:>22} | {far_str:>20} | {pofd_str:>10} | {pss_str:>12}")
        
    # Bootstrap for L2 minus B1 on E2-onset
    val_sids_lt64 = df_lt64['ibtracs_sid'].unique()
    n_sids_lt64 = len(val_sids_lt64)
    sid_to_rows_lt64 = {sid: np.where(df_lt64['ibtracs_sid'].values == sid)[0] for sid in val_sids_lt64}
    
    diff_pss_l2_b1_on = []
    diff_pod_l2_b1_on = []
    diff_far_l2_b1_on = []
    
    e_on_arr = df_lt64['event_E2_onset'].values
    l2_on_arr = df_lt64['alert_L2'].values
    b1_on_arr = df_lt64['alert_B1'].values
    
    for _ in range(1000):
        s_sids = rng.choice(val_sids_lt64, size=n_sids_lt64, replace=True)
        s_rows = np.concatenate([sid_to_rows_lt64[sid] for sid in s_sids])
        
        m_l2 = calc_contingency(l2_on_arr[s_rows], e_on_arr[s_rows])
        m_b1 = calc_contingency(b1_on_arr[s_rows], e_on_arr[s_rows])
        diff_pss_l2_b1_on.append(m_l2['pss'] - m_b1['pss'])
        diff_pod_l2_b1_on.append(m_l2['pod'] - m_b1['pod'])
        diff_far_l2_b1_on.append(m_l2['far'] - m_b1['far'])
        
    print("\nBootstrap 95% Differences for L2 minus B1 on E2-Onset:")
    print(f"• Peirce Skill Difference: {np.mean(diff_pss_l2_b1_on):+.4f} [95% CI: {np.percentile(diff_pss_l2_b1_on, 2.5):+.4f}, {np.percentile(diff_pss_l2_b1_on, 97.5):+.4f}] (Excludes 0? {'YES' if np.percentile(diff_pss_l2_b1_on, 2.5) > 0 or np.percentile(diff_pss_l2_b1_on, 97.5) < 0 else 'NO'})")
    print(f"• POD Difference:          {np.mean(diff_pod_l2_b1_on)*100:+.2f}% [95% CI: {np.percentile(diff_pod_l2_b1_on, 2.5)*100:+.2f}%, {np.percentile(diff_pod_l2_b1_on, 97.5)*100:+.2f}%]")
    print(f"• FAR Difference:          {np.mean(diff_far_l2_b1_on)*100:+.2f}% [95% CI: {np.percentile(diff_far_l2_b1_on, 2.5)*100:+.2f}%, {np.percentile(diff_far_l2_b1_on, 97.5)*100:+.2f}%]")

    # -------------------------------------------------------------------------
    # (3) Storm-Level Event Detection, Unalerted Storms, Lead Times, and Burden
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("--- (3) Storm-Level Event Detection, Lead Times, and Alert Burden ---")
    print("-" * 80)
    
    events_all = [
        ('E1: Rapid Intensification (>=30 kt/24h)', 'event_E1'),
        ('E2: 24h Wind >= 64 kt (Cyclone Intensity)', 'event_E2'),
        ('E2-onset: 24h Wind >= 64 kt from < 64 kt', 'event_E2_onset'),
    ]
    
    all_rules = [
        ('L1 (Watch: RI Prob >= t1)', 'alert_L1'),
        ('L2 (Warning: q90 Wind >= 64kt)', 'alert_L2'),
        ('L3 (Urgent: L1 and L2)', 'alert_L3'),
        ('B1 (Baseline: Current >= 50kt)', 'alert_B1'),
        ('B2 (Baseline: Current >= 35kt & Δ12h >= 10kt)', 'alert_B2'),
    ]
    
    for ev_name, ev_col in events_all:
        ev_storms = df_val.groupby('ibtracs_sid')[ev_col].max()
        event_sids = ev_storms[ev_storms == 1].index.tolist()
        n_ev_storms = len(event_sids)
        
        print(f"\nEvent: {ev_name}")
        print(f"• Storms with at least one event: {n_ev_storms:,d} / {n_val_storms:,d} ({n_ev_storms/n_val_storms*100:.2f}%)")
        print(f"{'Rule':<46} | {'Alerted Storms':>16} | {'Never Alerted':>18} | {'Lead Time Med [IQR]':>22} | {'Alerts/Storm':>16}")
        print(f"{'-'*46}-|-{'-'*16}-|-{'-'*18}-|-{'-'*22}-|-{'-'*16}")
        
        for r_name, r_col in all_rules:
            never_alerted = 0
            lead_times = []
            
            for sid in event_sids:
                sdf = df_val[df_val['ibtracs_sid'] == sid].sort_values('time')
                ev_rows = sdf[sdf[ev_col] == 1]
                first_ev_time = pd.to_datetime(ev_rows['time'].iloc[0])
                
                alert_rows = sdf[sdf[r_col] == 1]
                if len(alert_rows) == 0:
                    never_alerted += 1
                else:
                    first_al_time = pd.to_datetime(alert_rows['time'].iloc[0])
                    lead_h = (first_ev_time - first_al_time).total_seconds() / 3600.0
                    lead_times.append(lead_h)
                    
            tot_alerts = int(df_val[r_col].sum())
            burden = tot_alerts / n_val_storms
            
            med_lead = np.median(lead_times) if len(lead_times) > 0 else np.nan
            p25_lead = np.percentile(lead_times, 25) if len(lead_times) > 0 else np.nan
            p75_lead = np.percentile(lead_times, 75) if len(lead_times) > 0 else np.nan
            
            al_str = f"{len(lead_times)} / {n_ev_storms} ({len(lead_times)/n_ev_storms*100:.1f}%)"
            never_str = f"{never_alerted} / {n_ev_storms} ({never_alerted/n_ev_storms*100:.1f}%)"
            lead_str = f"{med_lead:+.1f}h [{p25_lead:+.1f}h, {p75_lead:+.1f}h]" if not np.isnan(med_lead) else "N/A"
            burden_str = f"{burden:.2f} ({tot_alerts}/{n_val_storms})"
            
            print(f"{r_name:<46} | {al_str:>16} | {never_str:>18} | {lead_str:>22} | {burden_str:>16}")
            
    # -------------------------------------------------------------------------
    # Save Part A Parquet:
    # Why saved: Records exact event designations, including E2-onset, and rule
    # activations across all 2,898 validation crops for auditing and verification.
    # -------------------------------------------------------------------------
    df_val.to_parquet(OUT_A_PATH, index=False)
    print(f"\n[x] Saved Phase 9b Alert Comparison Dataset: {OUT_A_PATH} ({os.path.getsize(OUT_A_PATH)/(1024**2):.2f} MB, {len(df_val):,} rows)")
    print("    Why saved: Records exact event designations, including E2-onset, and rule activations across all 2,898 validation crops.")


# =============================================================================
# PART B: NOISY-INPUT RETRAIN & ESTIMATED-INPUT STRESS TEST
# =============================================================================
def run_part_b():
    print("\n" + "=" * 80)
    print("PART B: NOISY-INPUT RETRAIN (GAUSSIAN NOISE SD = 12 KT)")
    print("=" * 80)
    t0 = time.time()
    
    # 1. Load Data
    df, history_features, era5_cols, all_features = load_and_prepare_dataset()
    
    train_mask = (df['split'] == 'train') & df['lat_lead_24h'].notna() & df['wind_lead_24h'].notna() & df['USA_WIND'].notna()
    sub_tr = df[train_mask].copy().reset_index(drop=True)
    n_tr = len(sub_tr)
    
    # 2. Add Gaussian noise SD = 12 kt to train USA_WIND per timestep before lags (unclipped)
    rng = np.random.RandomState(42)
    tr_wind_valid = (df['split'] == 'train') & df['USA_WIND'].notna()
    noisy_w = df.loc[tr_wind_valid, 'USA_WIND'].values + rng.normal(0.0, 12.0, size=tr_wind_valid.sum())
    df['noisy_wind'] = np.nan
    df.loc[tr_wind_valid, 'noisy_wind'] = noisy_w
    
    df_tr = df[df['split'] == 'train']
    noisy_map = {}
    for _, r in df_tr[df_tr['noisy_wind'].notna()].iterrows():
        noisy_map[(r['ibtracs_sid'], r['time'])] = float(r['noisy_wind'])
        
    # Rebuild features for sub_tr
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
    
    # 3. Fit Calibrated RI Classifier on Noisy Inputs
    print("\n--- Training Calibrated RI Classifier on Noisy Inputs ---")
    gkf = GroupKFold(n_splits=5)
    y_tr_ri = sub_tr['rapid_intensification'].astype(int).values
    
    oof_probs_ri = np.zeros(n_tr)
    for trn_idx, oof_idx in gkf.split(X_tr_noisy, groups=sub_tr['ibtracs_sid']):
        clf = HistGradientBoostingClassifier(
            class_weight=None, max_iter=150, early_stopping=True, n_iter_no_change=10,
            learning_rate=0.08, max_depth=6, random_state=42
        )
        clf.fit(X_tr_noisy.iloc[trn_idx], y_tr_ri[trn_idx])
        oof_probs_ri[oof_idx] = clf.predict_proba(X_tr_noisy.iloc[oof_idx])[:, 1]
        
    iso_ri_noisy = IsotonicRegression(out_of_bounds='clip').fit(oof_probs_ri, y_tr_ri)
    oof_cal_probs_ri = np.clip(iso_ri_noisy.predict(oof_probs_ri), 0.0, 1.0)
    
    # Re-derive t1 on Noisy Train OOF
    n_e1_tr = int(np.sum(y_tr_ri == 1))
    unique_oof_t = np.sort(np.unique(oof_cal_probs_ri))
    t1_noisy = None
    for t_cand in unique_oof_t:
        pod_cand = np.sum((oof_cal_probs_ri >= t_cand) & (y_tr_ri == 1)) / n_e1_tr
        if pod_cand < 0.70:
            break
        t1_noisy = t_cand
        pod_t1_tr = pod_cand
        
    print(f"• Re-Derived Threshold t1 (Noisy Train OOF): {t1_noisy:.6f} (Train OOF POD = {pod_t1_tr*100:.2f}%, {np.sum((oof_cal_probs_ri >= t1_noisy) & (y_tr_ri == 1))}/{n_e1_tr})")
    print(f"  [Comparison]: Phase 9 Best-Track t1 was 0.079208 (POD = 70.78%, 499/705)")
    
    clf_ri_noisy = HistGradientBoostingClassifier(
        class_weight=None, max_iter=150, early_stopping=True, n_iter_no_change=10,
        learning_rate=0.08, max_depth=6, random_state=42
    ).fit(X_tr_noisy, y_tr_ri)
    
    # 4. Fit Quantile Regressors for +24h Wind Change on Noisy Inputs
    print("\n--- Training Conformalized Quantile Regressors on Noisy Inputs ---")
    y_tr_dw24_noisy = (sub_tr['wind_lead_24h'].values - np.array(n_curr))
    oof_q = {alpha: np.zeros(n_tr) for alpha in [0.10, 0.50, 0.90]}
    for alpha in [0.10, 0.50, 0.90]:
        for trn_idx, oof_idx in gkf.split(X_tr_noisy, groups=sub_tr['ibtracs_sid']):
            reg = HistGradientBoostingRegressor(loss='quantile', quantile=alpha, random_state=42)
            reg.fit(X_tr_noisy.iloc[trn_idx], y_tr_dw24_noisy[trn_idx])
            oof_q[alpha][oof_idx] = reg.predict(X_tr_noisy.iloc[oof_idx])
            
    e_oof_noisy = np.maximum(oof_q[0.10] - y_tr_dw24_noisy, y_tr_dw24_noisy - oof_q[0.90])
    deltas_noisy = {}
    for b in ['ALL', 'NI', 'SI']:
        b_mask = (sub_tr['consensus_basin'] == b) if b != 'ALL' else np.ones(n_tr, dtype=bool)
        deltas_noisy[b] = float(np.quantile(e_oof_noisy[b_mask], 0.80))
    print(f"• Noisy CQR 80% Nonconformity Deltas: Pooled = {deltas_noisy['ALL']:.2f} kt, NI = {deltas_noisy['NI']:.2f} kt, SI = {deltas_noisy['SI']:.2f} kt")
    
    regs_noisy = {}
    for alpha in [0.10, 0.50, 0.90]:
        regs_noisy[alpha] = HistGradientBoostingRegressor(loss='quantile', quantile=alpha, random_state=42).fit(X_tr_noisy, y_tr_dw24_noisy)

    # 5. Load Phase 9 Estimated-Input Validation Rows (N = 2,740)
    df_stress = pd.read_parquet(PHASE9_STRESS_PATH)
    n_stress = len(df_stress)
    print(f"\n• Loaded Phase 9 Estimated Stress Dataset: {n_stress:,d} overlapping validation crops.")
    
    # Rebuild estimated features on sub_va
    val_mask_24h = (df['split'] == 'val') & df['lat_lead_24h'].notna() & df['wind_lead_24h'].notna() & df['USA_WIND'].notna()
    sub_va = df[val_mask_24h].copy().reset_index(drop=True)
    sub_va = sub_va.merge(df_stress[['ibtracs_sid', 'time', 'est_current_usa_wind']], on=['ibtracs_sid', 'time'], how='inner')
    
    stress_map = {(r['ibtracs_sid'], r['time']): r['est_current_usa_wind'] for _, r in df_stress.iterrows()}
    v_curr, v_d6, v_d12, v_d24 = [], [], [], []
    for _, r in sub_va.iterrows():
        sid = r['ibtracs_sid']
        t = r['time']
        w = stress_map.get((sid, t), np.nan)
        w6 = stress_map.get((sid, t - pd.Timedelta(hours=6)), np.nan)
        w12 = stress_map.get((sid, t - pd.Timedelta(hours=12)), np.nan)
        w24 = stress_map.get((sid, t - pd.Timedelta(hours=24)), np.nan)
        v_curr.append(w)
        v_d6.append(w - w6 if pd.notna(w) and pd.notna(w6) else np.nan)
        v_d12.append(w - w12 if pd.notna(w) and pd.notna(w12) else np.nan)
        v_d24.append(w - w24 if pd.notna(w) and pd.notna(w24) else np.nan)
        
    X_va_est = sub_va[all_features].copy()
    X_va_est['current_usa_wind'] = v_curr
    X_va_est['delta_wind_prev6h'] = v_d6
    X_va_est['delta_wind_prev12h'] = v_d12
    X_va_est['delta_wind_prev24h'] = v_d24
    
    true_va_w24 = sub_va['wind_lead_24h'].values
    true_va_w0 = sub_va['USA_WIND'].values
    y_ri_va = sub_va['rapid_intensification'].astype(int).values
    
    # 6. Predict with Noisy-Trained Models on Estimated Inputs
    # Wind forecast
    pred_q50_noisy = regs_noisy[0.50].predict(X_va_est)
    pred_q90_noisy = regs_noisy[0.90].predict(X_va_est)
    
    delta_vec_va = np.array([deltas_noisy.get(b, deltas_noisy['ALL']) for b in sub_va['consensus_basin'].values])
    cqr_q90_noisy = pred_q90_noisy + delta_vec_va
    
    fc_wind_noisy = np.array(v_curr) + pred_q50_noisy
    fc_q90_noisy = np.array(v_curr) + cqr_q90_noisy
    
    # RI probabilities
    p_ri_raw_noisy = clf_ri_noisy.predict_proba(X_va_est)[:, 1]
    p_ri_cal_noisy = np.clip(iso_ri_noisy.predict(p_ri_raw_noisy), 0.0, 1.0)
    
    # Alerts under Noisy-Trained Models
    alert_l1_noisy = (p_ri_cal_noisy >= t1_noisy)
    alert_l2_noisy = (fc_q90_noisy >= 64.0)
    
    # 7. Evaluate Performance vs Phase 9 Best-Track-Trained Models
    ev_e1_va = (y_ri_va == 1)
    ev_e2_va = (true_va_w24 >= 64.0)
    
    mae_noisy = mean_absolute_error(true_va_w24, fc_wind_noisy)
    roc_noisy = roc_auc_score(y_ri_va, p_ri_cal_noisy)
    pr_noisy = average_precision_score(y_ri_va, p_ri_cal_noisy)
    
    m_l1_noisy = calc_contingency(alert_l1_noisy, ev_e1_va)
    m_l2_noisy = calc_contingency(alert_l2_noisy, ev_e2_va)
    
    # Phase 9 numbers on the same 2,740 rows (Best-Track-Trained models evaluated on Estimated Inputs):
    mae_p9 = 11.68
    roc_p9 = 0.8417
    pr_p9 = 0.2633
    pod_l1_p9 = 100 / 153  # 65.36%
    far_l1_p9 = 391 / 491  # 79.63%
    pss_l1_p9 = 0.5025
    pod_l2_p9 = 502 / 598  # 83.95%
    far_l2_p9 = 346 / 848  # 40.80%
    pss_l2_p9 = 0.6779
    
    print("\n" + "=" * 80)
    print("COMPARISON TABLE ON ESTIMATED INPUT VALIDATION ROWS (N = 2,740)")
    print("=" * 80)
    print(f"{'Evaluation Metric':<38} | {'Phase 9 (Clean-Train)':>22} | {'Phase 9b (Noisy-Train)':>22} | {'Difference (Noisy - Clean)':>26}")
    print(f"{'-'*38}-|-{'-'*22}-|-{'-'*22}-|-{'-'*26}")
    print(f"{'+24h Wind Forecast MAE':<38} | {mae_p9:19.2f} kt | {mae_noisy:19.2f} kt | {mae_noisy - mae_p9:+23.2f} kt")
    print(f"{'RI ROC-AUC':<38} | {roc_p9:22.4f} | {roc_noisy:22.4f} | {roc_noisy - roc_p9:+26.4f}")
    print(f"{'RI PR-AUC':<38} | {pr_p9:22.4f} | {pr_noisy:22.4f} | {pr_noisy - pr_p9:+26.4f}")
    print(f"{'L1 POD (Watch on E1)':<38} | {pod_l1_p9*100:21.2f}% | {m_l1_noisy['pod']*100:21.2f}% | {(m_l1_noisy['pod'] - pod_l1_p9)*100:+25.2f}%")
    print(f"{'L1 False Alarm Ratio (FAR)':<38} | {far_l1_p9*100:21.2f}% | {m_l1_noisy['far']*100:21.2f}% | {(m_l1_noisy['far'] - far_l1_p9)*100:+25.2f}%")
    print(f"{'L1 Peirce Skill Score':<38} | {pss_l1_p9:+22.4f} | {m_l1_noisy['pss']:+22.4f} | {m_l1_noisy['pss'] - pss_l1_p9:+26.4f}")
    print(f"{'L2 POD (Warning on E2)':<38} | {pod_l2_p9*100:21.2f}% | {m_l2_noisy['pod']*100:21.2f}% | {(m_l2_noisy['pod'] - pod_l2_p9)*100:+25.2f}%")
    print(f"{'L2 False Alarm Ratio (FAR)':<38} | {far_l2_p9*100:21.2f}% | {m_l2_noisy['far']*100:21.2f}% | {(m_l2_noisy['far'] - far_l2_p9)*100:+25.2f}%")
    print(f"{'L2 Peirce Skill Score':<38} | {pss_l2_p9:+22.4f} | {m_l2_noisy['pss']:+22.4f} | {m_l2_noisy['pss'] - pss_l2_p9:+26.4f}")

    # 8. Missed E2 Events Breakdown by True Best-Track Current Wind Bin
    print("\n" + "-" * 80)
    print("--- Breakdown of Missed E2 Events under Estimated Inputs ---")
    print("-" * 80)
    
    # We analyze missed E2 events under both Clean-Trained (Phase 9) and Noisy-Trained (Phase 9b)
    # E2 event: true_va_w24 >= 64.0 kt (N = 598)
    e2_mask = (true_va_w24 >= 64.0)
    miss_mask_clean = e2_mask & (df_stress['alert_L2_est'] == 0)
    miss_mask_noisy = e2_mask & (~alert_l2_noisy)
    
    n_miss_clean = int(miss_mask_clean.sum())
    n_miss_noisy = int(miss_mask_noisy.sum())
    
    print(f"• Total E2 Events:                         {e2_mask.sum():,d} / {n_stress:,d} ({e2_mask.sum()/n_stress*100:.2f}%)")
    print(f"• Total Missed E2 (Clean-Trained Model):   {n_miss_clean:,d} / {e2_mask.sum():,d} ({n_miss_clean/e2_mask.sum()*100:.2f}%)")
    print(f"• Total Missed E2 (Noisy-Trained Model):   {n_miss_noisy:,d} / {e2_mask.sum():,d} ({n_miss_noisy/e2_mask.sum()*100:.2f}%)")
    
    # Bins: < 50 kt, 50-63 kt, 64-95 kt, 96+ kt
    bins = [
        ('< 50 kt', true_va_w0 < 50.0),
        ('50-63 kt', (true_va_w0 >= 50.0) & (true_va_w0 < 64.0)),
        ('64-95 kt', (true_va_w0 >= 64.0) & (true_va_w0 < 96.0)),
        ('96+ kt', true_va_w0 >= 96.0),
    ]
    
    diff_wind = np.array(v_curr) - true_va_w0  # estimated minus best-track
    
    print("\nMissed E2 Events by True Best-Track Current Wind Bin (Clean-Trained Model):")
    print(f"{'Current Wind Bin':<20} | {'Misses':>10} | {'Share of Misses':>18} | {'Total Events in Bin':>22} | {'Mean (Est - True) Wind':>24}")
    print(f"{'-'*20}-|-{'-'*10}-|-{'-'*18}-|-{'-'*22}-|-{'-'*24}")
    for b_name, b_cond in bins:
        m_bin = miss_mask_clean & b_cond
        ev_bin = e2_mask & b_cond
        n_m = int(m_bin.sum())
        n_ev = int(ev_bin.sum())
        share_m = n_m / n_miss_clean * 100.0 if n_miss_clean > 0 else 0.0
        mean_err = float(diff_wind[m_bin].mean()) if n_m > 0 else np.nan
        err_str = f"{mean_err:+.2f} kt" if not np.isnan(mean_err) else "N/A"
        print(f"{b_name:<20} | {n_m:10,d} | {share_m:17.2f}% | {n_ev:22,d} | {err_str:>24}")
        
    print("\nMissed E2 Events by True Best-Track Current Wind Bin (Noisy-Trained Model):")
    print(f"{'Current Wind Bin':<20} | {'Misses':>10} | {'Share of Misses':>18} | {'Total Events in Bin':>22} | {'Mean (Est - True) Wind':>24}")
    print(f"{'-'*20}-|-{'-'*10}-|-{'-'*18}-|-{'-'*22}-|-{'-'*24}")
    for b_name, b_cond in bins:
        m_bin = miss_mask_noisy & b_cond
        ev_bin = e2_mask & b_cond
        n_m = int(m_bin.sum())
        n_ev = int(ev_bin.sum())
        share_m = n_m / n_miss_noisy * 100.0 if n_miss_noisy > 0 else 0.0
        mean_err = float(diff_wind[m_bin].mean()) if n_m > 0 else np.nan
        err_str = f"{mean_err:+.2f} kt" if not np.isnan(mean_err) else "N/A"
        print(f"{b_name:<20} | {n_m:10,d} | {share_m:17.2f}% | {n_ev:22,d} | {err_str:>24}")

    # -------------------------------------------------------------------------
    # Save Part B Parquet:
    # Why saved: Preserves all noisy-model predictions, calibrated probabilities,
    # and alert flags on estimated inputs for auditing against best-track-trained models.
    # -------------------------------------------------------------------------
    df_stress_out = sub_va[[
        'ibtracs_sid', 'iso_time', 'time', 'consensus_basin', 'split',
        'USA_WIND', 'est_current_usa_wind', 'wind_lead_24h'
    ]].copy()
    df_stress_out.rename(columns={'USA_WIND': 'best_current_usa_wind'}, inplace=True)
    df_stress_out['forecast_wind_24h_noisy'] = fc_wind_noisy
    df_stress_out['forecast_q90_wind_noisy'] = fc_q90_noisy
    df_stress_out['prob_cal_ri_noisy'] = p_ri_cal_noisy
    df_stress_out['alert_L1_noisy'] = alert_l1_noisy.astype(int)
    df_stress_out['alert_L2_noisy'] = alert_l2_noisy.astype(int)
    df_stress_out['threshold_t1_noisy'] = t1_noisy
    
    df_stress_out.to_parquet(OUT_B_PATH, index=False)
    print(f"\n[x] Saved Phase 9b Noisy Retrain Dataset: {OUT_B_PATH} ({os.path.getsize(OUT_B_PATH)/(1024**2):.2f} MB, {len(df_stress_out):,} rows)")
    print("    Why saved: Preserves all noisy-model predictions, calibrated probabilities, and alert flags on estimated inputs for auditing.")


# =============================================================================
# PART C: CLUSTERS WITH SIGN-CORRECTED RECURVATURE HEADING
# =============================================================================
def run_part_c():
    print("\n" + "=" * 80)
    print("PART C: GAUSSIAN NULL BENCHMARK (k=2..7), EFFECT SIZES, AND 48H PREDICTION")
    print("=" * 80)
    t0 = time.time()
    
    tr_c, tr_rt, va_c, va_rt, disp_thresh = load_scale_free_and_rt_data()
    
    # 1. Sign Correction: Multiply heading_diff by -1 for Southern Hemisphere storms
    tr_c_c = tr_c.copy()
    va_c_c = va_c.copy()
    tr_c_c.loc[tr_c_c['consensus_basin'] == 'SI', 'heading_diff'] = -tr_c_c.loc[tr_c_c['consensus_basin'] == 'SI', 'heading_diff']
    va_c_c.loc[va_c_c['consensus_basin'] == 'SI', 'heading_diff'] = -va_c_c.loc[va_c_c['consensus_basin'] == 'SI', 'heading_diff']
    
    scale_free_cols = [
        'norm_time_to_peak', 'norm_max_24h_rise', 'straightness',
        'poleward_frac', 'heading_diff'
    ] + [f'w_norm_{k}' for k in range(12)]
    
    scaler = StandardScaler().fit(tr_c_c[scale_free_cols])
    X_tr = scaler.transform(tr_c_c[scale_free_cols])
    X_va = scaler.transform(va_c_c[scale_free_cols])
    
    N, D = X_tr.shape
    print(f"• Scale-Free Feature Vector: N = {N:,d} train storms, D = {D} standardized features.")
    
    # -------------------------------------------------------------------------
    # 2. Matched-Mean-and-Covariance Gaussian Null (200 Draws) for k = 2..7
    # -------------------------------------------------------------------------
    print("\n--- Running Matched Gaussian Null Benchmark (200 Draws) for k = 2 to 7 ---")
    cov_tr = np.cov(X_tr, rowvar=False)
    mean_tr = np.mean(X_tr, axis=0)
    
    rng_null = np.random.RandomState(42)
    N_DRAWS = 200
    
    null_draws = rng_null.multivariate_normal(mean_tr, cov_tr, size=(N_DRAWS, N))
    
    print(f"{'k':<4} | {'Real Sil':>9} | {'Null Mean Sil':>14} | {'Null 95th %ile':>15} | {'Draws >= Real':>15} | {'Bootstrap ARI':>14}")
    print(f"{'-'*4}-|-{'-'*9}-|-{'-'*14}-|-{'-'*15}-|-{'-'*15}-|-{'-'*14}")
    
    km_models = {}
    labels_tr = {}
    labels_va = {}
    
    for k in range(2, 8):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_tr)
        km_models[k] = km
        labels_tr[k] = km.labels_
        labels_va[k] = km.predict(X_va)
        real_sil = silhouette_score(X_tr, km.labels_)
        
        # Bootstrap ARI (100 replicates)
        rng_ari = np.random.RandomState(42)
        ari_scores = []
        for _ in range(100):
            idx_b = rng_ari.choice(N, size=N, replace=True)
            km_b = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_tr[idx_b])
            pred_b = km_b.predict(X_tr)
            ari_scores.append(adjusted_rand_score(km.labels_, pred_b))
        mean_ari = np.mean(ari_scores)
        
        # Null draws
        null_sils = []
        for d in range(N_DRAWS):
            X_null = null_draws[d]
            km_null = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_null)
            null_sils.append(silhouette_score(X_null, km_null.labels_))
            
        null_mean = np.mean(null_sils)
        null_p95 = np.percentile(null_sils, 95)
        n_at_above = int(np.sum(np.array(null_sils) >= real_sil))
        share_at_above = n_at_above / N_DRAWS * 100.0
        
        print(f"{k:<4} | {real_sil:9.4f} | {null_mean:14.4f} | {null_p95:15.4f} | {n_at_above:4,d}/{N_DRAWS} ({share_at_above:5.1f}%) | {mean_ari:14.4f}")

    # -------------------------------------------------------------------------
    # 3. Effect Sizes for k = 2 and k = 3
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("--- Effect Sizes (Eta-Squared & Cramer's V) on Train Split (N = 536) ---")
    print("-" * 80)
    
    for k in [2, 3]:
        lbl = labels_tr[k]
        eta_pw = eta_squared(tr_c_c['peak_usa_wind'].values, lbl)
        eta_dur = eta_squared(tr_c_c['duration_hours'].values, lbl)
        eta_mon = eta_squared(tr_c_c['genesis_month'].values, lbl)
        
        v_basin = cramers_v(tr_c_c['consensus_basin'].values, lbl)
        
        print(f"Clusters k = {k}:")
        print(f"  • Peak Wind Eta-Squared:    {eta_pw:.4f} ({eta_pw*100:.2f}% of variance explained)")
        print(f"  • Duration Eta-Squared:     {eta_dur:.4f} ({eta_dur*100:.2f}% of variance explained)")
        print(f"  • Genesis Month Eta-Squared:{eta_mon:.4f} ({eta_mon*100:.2f}% of variance explained)")
        print(f"  • Basin Cramer's V:         {v_basin:.4f}")

    # -------------------------------------------------------------------------
    # 4. 48-Hour Cluster Prediction Accuracy
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("--- 48-Hour Cluster Prediction Accuracy for k = 2 and k = 3 ---")
    print("-" * 80)
    
    # State storm inclusion:
    tr_exact = int(tr_rt['has_exact_48'].sum())
    tr_no = int(len(tr_rt) - tr_exact)
    va_exact = int(va_rt['has_exact_48'].sum())
    va_no = int(len(va_rt) - va_exact)
    
    print(f"• Storm Inclusion Analysis:")
    print(f"  - Total rated train storms: {len(tr_rt):,d} (534 storms reach >= 48h; 2 storms dissipate at 42h: SIDs 1998045S17042, 1998147N11061)")
    print(f"  - Total rated val storms:   {len(va_rt):,d} (118 storms reach >= 48h; 1 storm dissipates at 42h: SID 1982290N09084)")
    print("  - Standard dataset: All 536 train and 119 validation storms are included by assigning terminal observations at 42h for the 3 sub-48h storms.")
    print("  - Filtered dataset (strictly duration >= 48h): N = 534 train storms, N = 118 validation storms.")
    
    full_features = [c for c in tr_rt.columns if c not in ['ibtracs_sid', 'has_exact_48']]
    b2_features = ['is_si', 'w_0h', 'w_48h']
    
    for k in [2, 3]:
        y_tr_k = labels_tr[k]
        y_va_k = labels_va[k]
        n_val_k = len(y_va_k)
        
        # (a) Full 39-feature model
        clf_a = HistGradientBoostingClassifier(random_state=42).fit(tr_rt[full_features], y_tr_k)
        pred_a = clf_a.predict(va_rt[full_features])
        acc_a = accuracy_score(y_va_k, pred_a) * 100.0
        hits_a = int(np.sum(pred_a == y_va_k))
        
        # (b) Baseline: Basin + Initial Wind + Wind at 48h
        clf_b = HistGradientBoostingClassifier(random_state=42).fit(tr_rt[b2_features], y_tr_k)
        pred_b = clf_b.predict(va_rt[b2_features])
        acc_b = accuracy_score(y_va_k, pred_b) * 100.0
        hits_b = int(np.sum(pred_b == y_va_k))
        
        # (c) Most-common-cluster baseline
        mode_c = pd.Series(y_tr_k).mode()[0]
        pred_c = np.full(n_val_k, mode_c)
        acc_c = accuracy_score(y_va_k, pred_c) * 100.0
        hits_c = int(np.sum(pred_c == y_va_k))
        
        # Bootstrap 95% Confidence Intervals for Differences (1,000 Replicates on Validation Storms)
        rng_bt = np.random.RandomState(42)
        diff_a_b = []
        diff_a_c = []
        diff_b_c = []
        
        for _ in range(1000):
            idx_b = rng_bt.choice(n_val_k, size=n_val_k, replace=True)
            acc_a_boot = accuracy_score(y_va_k[idx_b], pred_a[idx_b]) * 100.0
            acc_b_boot = accuracy_score(y_va_k[idx_b], pred_b[idx_b]) * 100.0
            acc_c_boot = accuracy_score(y_va_k[idx_b], pred_c[idx_b]) * 100.0
            
            diff_a_b.append(acc_a_boot - acc_b_boot)
            diff_a_c.append(acc_a_boot - acc_c_boot)
            diff_b_c.append(acc_b_boot - acc_c_boot)
            
        print(f"\n====================== 48-Hour Prediction for k = {k} (N = {n_val_k} Val Storms) ======================")
        print(f"1. (a) Full 39-Feature Model:                  {hits_a:2d} / {n_val_k} ({acc_a:.2f}%)")
        print(f"2. (b) Baseline (Basin + w0 + w48, 3 feats):   {hits_b:2d} / {n_val_k} ({acc_b:.2f}%)")
        print(f"3. (c) Most-Common-Cluster Baseline (Clust {mode_c}): {hits_c:2d} / {n_val_k} ({acc_c:.2f}%)")
        
        print("\nDifferences & Bootstrap 95% Confidence Intervals:")
        print(f"• (a) minus (b) [Full vs 3-Feat Baseline]: {acc_a - acc_b:+6.2f}% [95% CI: {np.percentile(diff_a_b, 2.5):+6.2f}%, {np.percentile(diff_a_b, 97.5):+6.2f}%] (Excludes 0? {'YES' if np.percentile(diff_a_b, 2.5) > 0 or np.percentile(diff_a_b, 97.5) < 0 else 'NO'})")
        print(f"• (a) minus (c) [Full vs Most-Common]:     {acc_a - acc_c:+6.2f}% [95% CI: {np.percentile(diff_a_c, 2.5):+6.2f}%, {np.percentile(diff_a_c, 97.5):+6.2f}%] (Excludes 0? {'YES' if np.percentile(diff_a_c, 2.5) > 0 or np.percentile(diff_a_c, 97.5) < 0 else 'NO'})")
        print(f"• (b) minus (c) [3-Feat vs Most-Common]:   {acc_b - acc_c:+6.2f}% [95% CI: {np.percentile(diff_b_c, 2.5):+6.2f}%, {np.percentile(diff_b_c, 97.5):+6.2f}%] (Excludes 0? {'YES' if np.percentile(diff_b_c, 2.5) > 0 or np.percentile(diff_b_c, 97.5) < 0 else 'NO'})")

        # Also compute on strictly duration >= 48h subset (N = 118)
        mask_48 = (va_rt['has_exact_48'] == 1.0).values
        acc_a_sub = accuracy_score(y_va_k[mask_48], pred_a[mask_48]) * 100.0
        acc_b_sub = accuracy_score(y_va_k[mask_48], pred_b[mask_48]) * 100.0
        acc_c_sub = accuracy_score(y_va_k[mask_48], pred_c[mask_48]) * 100.0
        print(f"\n[Sensitivity on Strictly Duration >= 48h Storms (N = {int(mask_48.sum())})]:")
        print(f"  • (a) Full Model:    {int(np.sum(pred_a[mask_48] == y_va_k[mask_48]))} / {int(mask_48.sum())} ({acc_a_sub:.2f}%)")
        print(f"  • (b) 3-Feat Base:   {int(np.sum(pred_b[mask_48] == y_va_k[mask_48]))} / {int(mask_48.sum())} ({acc_b_sub:.2f}%)")
        print(f"  • (c) Most-Common:   {int(np.sum(pred_c[mask_48] == y_va_k[mask_48]))} / {int(mask_48.sum())} ({acc_c_sub:.2f}%)")

    # 5. Save Part C Parquet
    tr_c_c['split'] = 'train'
    va_c_c['split'] = 'val'
    for k in range(2, 8):
        tr_c_c[f'cluster_k{k}'] = labels_tr[k]
        va_c_c[f'cluster_k{k}'] = labels_va[k]
        
    # -------------------------------------------------------------------------
    # Save Part C Parquet:
    # Why saved: Contains harmonized scale-free features, cluster labels for k=2..7,
    # and storm attributes for train and validation splits to allow cluster auditing.
    # -------------------------------------------------------------------------
    out_c.to_parquet(OUT_C_PATH, index=False)
    print(f"\n[x] Saved Phase 9b Cluster Statistics Dataset: {OUT_C_PATH} ({os.path.getsize(OUT_C_PATH)/(1024**2):.2f} MB, {len(out_c):,} storms)")
    print("    Why saved: Contains harmonized scale-free features, cluster labels for k=2..7, and storm attributes for train and validation splits.")


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================
def main():
    t_start = time.time()
    print("=" * 80)
    print("PHASE 9B: CORRECTED ALERTS, NOISY RETRAIN, AND SIGN-CORRECTED CLUSTERS")
    print("=" * 80)
    
    # Run Part A
    run_part_a()
    
    # Run Part B
    run_part_b()
    
    # Run Part C
    run_part_c()
    
    print("\n" + "=" * 80)
    print(f"PHASE 9B PIPELINE COMPLETE IN {time.time()-t_start:.2f} SECONDS — ALL TASKS FINISHED")
    print("=" * 80)


if __name__ == '__main__':
    main()
