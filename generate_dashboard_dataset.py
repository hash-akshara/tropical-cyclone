#!/usr/bin/env python3
"""
Generate Pre-Computed Dashboard Dataset for Streamlit + Folium Warning System
=============================================================================
Computes and saves consolidated evaluation parquets for the test split:
- outputs/dashboard_test_crops.parquet (per-crop forecasting, intensity, phase, alerts)
- outputs/dashboard_test_storms.parquet (storm metadata, lifetime stats, clusters)
"""

import os
os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib_cache'
import time
import json
import numpy as np
import pandas as pd
import joblib
import torch

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
CACHE_DIR = os.path.join(OUTPUTS_DIR, "cache")
FROZEN_DIR = os.path.join(OUTPUTS_DIR, "frozen")
MODEL_TABLE_PATH = os.path.join(OUTPUTS_DIR, "model_table_v2.parquet")
COMBINED_INDEX_PATH = os.path.join(CACHE_DIR, "combined_index.parquet")

from phase6a_forecasting_baselines import (
    displacement_to_latlon,
    latlon_to_displacement_km,
    HORIZONS
)
from phase7c_advanced_intensity import FusionIntensityModel, IntensityCNN
from phase10_final_eval import (
    haversine_km,
    bearing_deg,
    extract_scale_free_and_rt_from_df,
    PHASES_4,
    PHASE_MAP
)

def main():
    t0 = time.time()
    print("=" * 80)
    print("PRE-COMPUTING DASHBOARD DATASET (TEST SPLIT)")
    print("=" * 80)
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"• PyTorch Compute Device: {device}")
    
    # 1. Load Model Table and Merge Index
    model_df = pd.read_parquet(MODEL_TABLE_PATH)
    model_df['orig_model_idx'] = np.arange(len(model_df))
    
    df = model_df[model_df['split'] == 'test'].copy()
    print(f"• Loaded {len(df):,d} test crops across {df['ibtracs_sid'].nunique():,d} test storms.")
    
    # Exclude unlocated crops
    df = df[df['LAT'].notna()].copy().reset_index(drop=True)
    df['time'] = pd.to_datetime(df['iso_time'])
    df['storm_name'] = df['NAME'].fillna('UNNAMED')
    
    # Temporal & basin features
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
    
    # Storm lookups for lags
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
        
    # Merge ERA5 & QC features via combined_index
    ci = pd.read_parquet(COMBINED_INDEX_PATH)
    ci = ci[ci['model_row_idx'].isin(df['orig_model_idx'])].copy()
    era5_cols = [
        'shear_mag_kt', 'shear_u_ms', 'shear_v_ms', 'steer_u_ms', 'steer_v_ms',
        'steer_spd_kt', 'q700_ring_gkg', 'min_msl_hpa', 'max_wind10_kt', 'mean_wind10_kt',
        'mean_t2m_c', 't300_center_c', 'warm_core_k', 'vort850_1e5s', 'vort850_peak_1e5s'
    ]
    era5_dfs, qc_dfs = [], []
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
    
    history_features = [
        'LAT', 'LON', 'hour_sin', 'hour_cos', 'doy_sin', 'doy_cos', 'is_si',
        'current_usa_wind', 'storm_age_hours',
        'disp_north_prev6h', 'disp_east_prev6h', 'delta_wind_prev6h',
        'disp_north_prev12h', 'disp_east_prev12h', 'delta_wind_prev12h',
        'disp_north_prev24h', 'disp_east_prev24h', 'delta_wind_prev24h'
    ]
    all_features = history_features + era5_cols
    
    # 2. Extract IR Summary Stats for Phase Classifier Model 4
    print("• Computing 7 IR frame stats for Phase Classification...")
    df['df_pos'] = np.arange(len(df))
    ci_valid = df[df['ir_all_missing'] == False].copy()
    ir_stats_arr = np.full((len(df), 7), np.nan, dtype=np.float32)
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
        df[c] = ir_stats_arr[:, idx]
        
    # Phase Classification (Model 4)
    feats_m4_phase = history_features + era5_cols + ir_stat_cols
    clf_phase = joblib.load(os.path.join(FROZEN_DIR, "phase_classifier_m4_full.joblib"))
    phase_preds_num = clf_phase.predict(df[feats_m4_phase])
    inv_phase_map = {i: p for p, i in PHASE_MAP.items()}
    df['pred_phase'] = [inv_phase_map.get(k, 'unknown') for k in phase_preds_num]
    
    # 3. Satellite Intensity Estimation
    print("• Computing Satellite Intensity (Fusion Ensemble, CNN Ensemble, ERA5-Only)...")
    usable_ir_mask = (~df['ir_all_missing']) & (df['ir_nan_fraction_raw'] <= 0.05)
    usable_crops = df[usable_ir_mask].copy().reset_index(drop=True)
    
    norm_df = pd.read_parquet(os.path.join(FROZEN_DIR, "ir_normalization.parquet"))
    train_mean_ir = float(norm_df['train_mean_k'].iloc[0])
    train_std_ir = float(norm_df['train_std_k'].iloc[0])
    
    with open(os.path.join(FROZEN_DIR, "era5_standardization.json"), 'r') as f:
        era5_stats = json.load(f)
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
    
    # Fusion Ensemble
    fusion_ckpts = ['intensity_fusion_seed42.pt', 'intensity_fusion_seed1.pt', 'intensity_fusion_seed2.pt']
    f_preds = []
    with torch.no_grad():
        for ckpt in fusion_ckpts:
            m = FusionIntensityModel(dropout_rate=0.3).to(device)
            m.load_state_dict(torch.load(os.path.join(FROZEN_DIR, ckpt), map_location=device))
            m.eval()
            b_list = []
            for b in range(0, len(usable_crops), 128):
                bx = X_norm[b:b+128].to(device)
                be = X_era5[b:b+128].to(device)
                b_list.append((m(bx, be) * 100.0).cpu().numpy().flatten())
            f_preds.append(np.concatenate(b_list))
    usable_crops['fusion_intensity_kt'] = np.mean(f_preds, axis=0)
    
    # CNN Ensemble
    cnn_ckpts = ['intensity_cnn_seed42.pt', 'intensity_cnn_seed1.pt', 'intensity_cnn_seed2.pt']
    c_preds = []
    with torch.no_grad():
        for ckpt in cnn_ckpts:
            m = IntensityCNN(dropout_rate=0.3).to(device)
            m.load_state_dict(torch.load(os.path.join(FROZEN_DIR, ckpt), map_location=device))
            m.eval()
            b_list = []
            for b in range(0, len(usable_crops), 128):
                bx = X_norm[b:b+128].to(device)
                b_list.append((m(bx) * 100.0).cpu().numpy().flatten())
            c_preds.append(np.concatenate(b_list))
    usable_crops['cnn_intensity_kt'] = np.mean(c_preds, axis=0)
    
    # ERA5 Regressor
    reg_era5 = joblib.load(os.path.join(FROZEN_DIR, "intensity_era5_only_regressor.joblib"))
    usable_crops['era5_intensity_kt'] = reg_era5.predict(usable_crops[era5_cols])
    
    # Map back to main df
    df = df.merge(
        usable_crops[['orig_model_idx', 'fusion_intensity_kt', 'cnn_intensity_kt', 'era5_intensity_kt']],
        on='orig_model_idx', how='left'
    )
    
    # 4. Forecasting Position & Wind (+6h, +12h, +24h)
    print("• Computing M4 Forecasting and Conformal Uncertainty Ranges...")
    with open(os.path.join(FROZEN_DIR, "cqr_deltas.json"), 'r') as f:
        cqr_deltas = json.load(f)
        
    for h in HORIZONS:
        # Load M4 Regressors
        reg_dn_m4 = joblib.load(os.path.join(FROZEN_DIR, f"forecast_m4_era5_disp_north_{h}h.joblib"))
        reg_de_m4 = joblib.load(os.path.join(FROZEN_DIR, f"forecast_m4_era5_disp_east_{h}h.joblib"))
        reg_dw_m4 = joblib.load(os.path.join(FROZEN_DIR, f"forecast_m4_era5_delta_wind_{h}h.joblib"))
        
        pred_dn = reg_dn_m4.predict(df[all_features])
        pred_de = reg_de_m4.predict(df[all_features])
        pred_dw = reg_dw_m4.predict(df[all_features])
        
        plat, plon = displacement_to_latlon(df['LAT'].values, df['LON'].values, pred_dn, pred_de)
        df[f'pred_lat_{h}h'] = plat
        df[f'pred_lon_{h}h'] = plon
        df[f'pred_wind_{h}h'] = df['current_usa_wind'] + pred_dw
        
        # Conformal wind quantiles
        reg_q10 = joblib.load(os.path.join(FROZEN_DIR, f"cqr_reg_delta_wind_{h}h_q10.joblib"))
        reg_q50 = joblib.load(os.path.join(FROZEN_DIR, f"cqr_reg_delta_wind_{h}h_q50.joblib"))
        reg_q90 = joblib.load(os.path.join(FROZEN_DIR, f"cqr_reg_delta_wind_{h}h_q90.joblib"))
        
        delta_w_vec = np.array([cqr_deltas[str(h)]['delta_wind'].get(b, cqr_deltas[str(h)]['delta_wind']['ALL']) for b in df['consensus_basin'].values])
        
        raw_q10 = reg_q10.predict(df[all_features])
        raw_q50 = reg_q50.predict(df[all_features])
        raw_q90 = reg_q90.predict(df[all_features])
        
        cqr_q10 = np.maximum(0.0, df['current_usa_wind'] + raw_q10 - delta_w_vec)
        cqr_q50 = np.maximum(0.0, df['current_usa_wind'] + raw_q50)
        cqr_q90 = np.maximum(0.0, df['current_usa_wind'] + raw_q90 + delta_w_vec)
        # Why: the three quantile models are fitted independently and can cross; sort per row
        q_sorted = np.sort(np.column_stack([cqr_q10, cqr_q50, cqr_q90]), axis=1)
        cqr_q10, cqr_q50, cqr_q90 = q_sorted[:, 0], q_sorted[:, 1], q_sorted[:, 2]
        
        df[f'fc_wind_q10_{h}h'] = cqr_q10
        df[f'fc_wind_q50_{h}h'] = cqr_q50
        df[f'fc_wind_q90_{h}h'] = cqr_q90
        
        # Approximate position uncertainty radius in km. HEURISTIC: combines the separate 80%
        # north and east intervals into one radius; it is NOT a calibrated 80% region.
        delta_dn_vec = np.array([cqr_deltas[str(h)]['disp_north'].get(b, cqr_deltas[str(h)]['disp_north']['ALL']) for b in df['consensus_basin'].values])
        delta_de_vec = np.array([cqr_deltas[str(h)]['disp_east'].get(b, cqr_deltas[str(h)]['disp_east']['ALL']) for b in df['consensus_basin'].values])
        reg_dn_q10 = joblib.load(os.path.join(FROZEN_DIR, f"cqr_reg_disp_north_{h}h_q10.joblib"))
        reg_dn_q90 = joblib.load(os.path.join(FROZEN_DIR, f"cqr_reg_disp_north_{h}h_q90.joblib"))
        reg_de_q10 = joblib.load(os.path.join(FROZEN_DIR, f"cqr_reg_disp_east_{h}h_q10.joblib"))
        reg_de_q90 = joblib.load(os.path.join(FROZEN_DIR, f"cqr_reg_disp_east_{h}h_q90.joblib"))
        
        w_dn = (reg_dn_q90.predict(df[all_features]) + delta_dn_vec) - (reg_dn_q10.predict(df[all_features]) - delta_dn_vec)
        w_de = (reg_de_q90.predict(df[all_features]) + delta_de_vec) - (reg_de_q10.predict(df[all_features]) - delta_de_vec)
        df[f'cqr_pos_radius_km_{h}h'] = np.maximum(10.0, 0.5 * np.sqrt(w_dn**2 + w_de**2) / np.sqrt(2.0))
        
    # 5. RI Probability & Operational Alert Badges
    print("• Computing Calibrated RI Probabilities and Operational Alert Rules...")
    clf_ri = joblib.load(os.path.join(FROZEN_DIR, "ri_classifier_full_clean.joblib"))
    iso_ri = joblib.load(os.path.join(FROZEN_DIR, "ri_isotonic_calibrator_clean.joblib"))
    with open(os.path.join(FROZEN_DIR, "alert_thresholds.json"), 'r') as f:
        thresh = json.load(f)
    t1 = float(thresh.get('t1_clean', thresh.get('t1', 0.079208)))
    
    raw_ri_prob = clf_ri.predict_proba(df[all_features])[:, 1]
    p_cal_ri = np.clip(iso_ri.predict(raw_ri_prob), 0.0, 1.0)
    df['ri_prob_cal'] = p_cal_ri
    df['threshold_t1'] = t1
    
    # Alert rules: L1 (Watch), L2 (Warning), L3 (Urgent)
    df['alert_L1'] = (df['ri_prob_cal'] >= t1)
    df['alert_L2'] = (df['fc_wind_q90_24h'] >= 64.0)
    df['alert_L3'] = (df['alert_L1'] & df['alert_L2'])
    
    # Priority alert level badge
    alert_badge = []
    for _, r in df.iterrows():
        if r['alert_L3']:
            alert_badge.append("L3 Urgent")
        elif r['alert_L2']:
            alert_badge.append("L2 Warning")
        elif r['alert_L1']:
            alert_badge.append("L1 Watch")
        else:
            alert_badge.append("None")
    df['alert_level'] = alert_badge
    
    # 6. Scale-Free Clusters & Storm Metadata
    print("• Computing Scale-Free Storm Profiles and Cluster Assignments...")
    c_records, rt_records = extract_scale_free_and_rt_from_df(df, era5_cols)
    
    # Sign Correction for SI heading diff
    c_df = c_records.copy()
    c_df.loc[c_df['consensus_basin'] == 'SI', 'heading_diff'] = -c_df.loc[c_df['consensus_basin'] == 'SI', 'heading_diff']
    
    scale_free_cols = [
        'norm_time_to_peak', 'norm_max_24h_rise', 'straightness',
        'poleward_frac', 'heading_diff'
    ] + [f'w_norm_{k}' for k in range(12)]
    
    scaler = joblib.load(os.path.join(FROZEN_DIR, "cluster_scale_free_scaler.joblib"))
    X_sf = scaler.transform(c_df[scale_free_cols])
    
    km_k2 = joblib.load(os.path.join(FROZEN_DIR, "cluster_kmeans_k2.joblib"))
    km_k3 = joblib.load(os.path.join(FROZEN_DIR, "cluster_kmeans_k3.joblib"))
    c_df['cluster_k2'] = km_k2.predict(X_sf)
    c_df['cluster_k3'] = km_k3.predict(X_sf)
    
    # Descriptive cluster labels from empirical profiles
    # Why: descriptions use TRAIN-storm medians (frozen scaler + KMeans applied to the 536
    # train storms), never test-storm statistics. Heading turn is sign-corrected (+ = recurving).
    k2_labels = {
        0: "Cluster 0: Intense, long-lived, curving track (train median 90 kt, 228 h, straightness 0.69, turn +34°)",
        1: "Cluster 1: Weak, short-lived, little turning (train median 40 kt, 138 h, straightness 0.78, turn -3°)"
    }
    k3_labels = {
        0: "Cluster 0: Most intense, longest-lived, moderate turn (train median 100 kt, 258 h, straightness 0.69, turn +16°)",
        1: "Cluster 1: Moderate intensity, strongest turn / recurving, late peak (train median 70 kt, 186 h, straightness 0.75, turn +40°)",
        2: "Cluster 2: Weak, short-lived, little turning (train median 40 kt, 150 h, straightness 0.76, turn -3°)"
    }
    c_df['cluster_k2_desc'] = [k2_labels.get(c, f"Cluster {c}") for c in c_df['cluster_k2']]
    c_df['cluster_k3_desc'] = [k3_labels.get(c, f"Cluster {c}") for c in c_df['cluster_k3']]
    
    # Storm-level summary table
    storm_stats = df.groupby('ibtracs_sid').agg(
        storm_name=('storm_name', 'first'),
        consensus_basin=('consensus_basin', 'first'),
        start_time=('time', 'min'),
        end_time=('time', 'max'),
        duration_hours=('storm_age_hours', 'max'),
        max_usa_wind=('USA_WIND', 'max'),
        n_crops=('orig_model_idx', 'count')
    ).reset_index()
    
    storm_summary = storm_stats.merge(
        c_df[['ibtracs_sid', 'peak_usa_wind', 'straightness', 'heading_diff', 'cluster_k2', 'cluster_k3', 'cluster_k2_desc', 'cluster_k3_desc']],
        on='ibtracs_sid', how='left'
    )
    
    # Merge storm cluster info back onto crops table
    df = df.merge(
        storm_summary[['ibtracs_sid', 'cluster_k2', 'cluster_k3', 'cluster_k2_desc', 'cluster_k3_desc']],
        on='ibtracs_sid', how='left'
    )
    
    # Save outputs
    crops_path = os.path.join(OUTPUTS_DIR, "dashboard_test_crops.parquet")
    storms_path = os.path.join(OUTPUTS_DIR, "dashboard_test_storms.parquet")
    
    df.to_parquet(crops_path, index=False)
    storm_summary.to_parquet(storms_path, index=False)
    
    print("\n" + "=" * 80)
    print(f"[x] Successfully generated dashboard dataset in {time.time()-t0:.2f}s:")
    print(f"    • Crops table:  {crops_path} ({len(df):,d} crops, {os.path.getsize(crops_path)/1024/1024:.2f} MB)")
    print(f"    • Storms table: {storms_path} ({len(storm_summary):,d} storms, {os.path.getsize(storms_path)/1024:.2f} KB)")
    print("=" * 80)

if __name__ == '__main__':
    main()
