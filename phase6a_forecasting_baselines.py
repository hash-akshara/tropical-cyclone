#!/usr/bin/env python3
"""
Phase 6a: Multi-Horizon Forecasting Baselines (Track & Intensity)
================================================================
Models evaluated on the VALIDATION split:
  1. Persistence: Position stays put (0 km motion), wind unchanged (0 kt change).
  2. Constant Velocity: Extrapolates last 6h motion, wind unchanged;
     falls back to persistence when no previous 6h point exists.
  3. HistGradientBoostingRegressor (History-Only):
     Learns non-linear motion and intensity trends purely from past observations at time t.
  4. HistGradientBoostingRegressor (History + 15 ERA5 Physical Features):
     Integrates atmospheric reanalysis (deep-layer shear, steering flow, humidity,
     surface wind/pressure, warm core, low-level vorticity) alongside track history.

Forecast Horizons:
  +6h, +12h, +24h

Constraints Enforced:
  - Strict temporal causality: only information available at time t is used.
  - No future leakage or lifetime-derived columns (phase_v2, has_ri, reached_64kt,
    rapid_intensification, IBTrACS STORM_SPEED/STORM_DIR are strictly forbidden as inputs).
  - 34 unlocated pre-advisory rows (missing IBTrACS LAT) are excluded.
  - Test split is untouched and never scored.
  - Predictions saved to outputs/phase6a_val_predictions.parquet.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

# -----------------------------------------------------------------------------
# Configuration & Paths
# -----------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
CACHE_BASE_DIR = os.path.join(OUTPUTS_DIR, "cache")
MODEL_TABLE_PATH = os.path.join(OUTPUTS_DIR, "model_table_v2.parquet")
COMBINED_INDEX_PATH = os.path.join(CACHE_BASE_DIR, "combined_index.parquet")
VAL_PREDICTIONS_PATH = os.path.join(OUTPUTS_DIR, "phase6a_val_predictions.parquet")

HORIZONS = [6, 12, 24]

# -----------------------------------------------------------------------------
# Spherical Geometry & Coordinate Transformations
# -----------------------------------------------------------------------------
def haversine_distance_km(lat1, lon1, lat2, lon2):
    """
    Computes great-circle distance in kilometers using the Haversine formula.
    Handles longitude wrap-around across the antimeridian (-180 / +180).
    """
    R = 6371.0  # Earth mean radius in km
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians((lon2 - lon1 + 180.0) % 360.0 - 180.0)
    
    a = np.sin(dphi / 2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0)**2
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * R * np.arcsin(np.sqrt(a))

def latlon_to_displacement_km(lat_curr, lon_curr, lat_lead, lon_lead):
    """
    Converts lead coordinates to (north, east) displacement in km from current position.
    Accounts for latitude cosine distortion in the zonal (east-west) dimension.
    """
    dlat = lat_lead - lat_curr
    dlon = (lon_lead - lon_curr + 180.0) % 360.0 - 180.0
    disp_north = dlat * 111.139
    disp_east = dlon * 111.139 * np.cos(np.radians(lat_curr))
    return disp_north, disp_east

def displacement_to_latlon(lat_curr, lon_curr, disp_north, disp_east):
    """
    Converts predicted (north, east) displacement in km back to geographic (lat, lon).
    """
    lat_pred = lat_curr + disp_north / 111.139
    cos_lat = np.cos(np.radians(lat_curr))
    # Safeguard against zero division at poles
    cos_lat = np.where(np.abs(cos_lat) < 1e-4, 1e-4, cos_lat)
    lon_pred = lon_curr + disp_east / (111.139 * cos_lat)
    lon_pred = (lon_pred + 180.0) % 360.0 - 180.0
    return lat_pred, lon_pred

# -----------------------------------------------------------------------------
# Data Loading & Feature Engineering
# -----------------------------------------------------------------------------
def load_and_prepare_dataset():
    """
    Loads model_table_v2 and merges ERA5 physical features from cache via combined_index.
    Builds strictly causal history features via timestamp lookups within each storm.
    """
    print("=" * 80)
    print("1. LOADING & PREPARING DATASET")
    print("=" * 80)
    
    # 1. Load model table
    model_df = pd.read_parquet(MODEL_TABLE_PATH)
    print(f"• Loaded model_table_v2.parquet: {len(model_df):,} rows")
    
    # Exclude 34 rows with no IBTrACS latitude
    missing_lat = model_df['LAT'].isna().sum()
    print(f"• Excluded unlocated rows (missing IBTrACS LAT): {missing_lat} rows")
    assert missing_lat == 34, f"Expected 34 missing LAT rows, found {missing_lat}"
    df = model_df[model_df['LAT'].notna()].copy()
    df['time'] = pd.to_datetime(df['iso_time'])
    print(f"• Working dataset size after exclusion: {len(df):,} rows")
    
    # 2. Load ERA5 features from cache folders mapped via combined_index.parquet
    ci = pd.read_parquet(COMBINED_INDEX_PATH)
    cache_folders = sorted(ci['cache_folder'].unique())
    era5_dfs = []
    for fldr in cache_folders:
        p = os.path.join(CACHE_BASE_DIR, fldr, "era5_features.parquet")
        edf = pd.read_parquet(p)
        edf['cache_folder'] = fldr
        era5_dfs.append(edf)
    all_era5 = pd.concat(era5_dfs, ignore_index=True)
    
    # Merge on cache_folder and cache_row_idx to ensure zero row-order assumptions
    ci_merged = ci[['model_row_idx', 'cache_folder', 'cache_row_idx']].merge(
        all_era5,
        left_on=['cache_folder', 'cache_row_idx'],
        right_on=['cache_folder', 'row_idx'],
        how='left'
    ).sort_values('model_row_idx').reset_index(drop=True)
    
    # Attach ERA5 columns to original model_df index
    # We join back to df using model_df's original index
    df_indices = df.index
    era5_aligned = ci_merged.loc[df_indices].copy()
    assert len(era5_aligned) == len(df), "Aligned ERA5 row count mismatch!"
    
    # Verify exact timestamp and SID match
    assert (era5_aligned['ibtracs_sid'].values == df['ibtracs_sid'].values).all(), "ERA5 SID alignment failed!"
    assert (era5_aligned['iso_time'].values == df['iso_time'].values).all(), "ERA5 timestamp alignment failed!"
    print("  [x] Confirmed: ERA5 physical features aligned seamlessly to model table via combined_index.")
    
    # Define the 15 ERA5 physical features
    # Note: era5_features.parquet stores 16 columns from extract_era5_15_features.
    # Since warm_core_k = t300_center_c - t300_ring_c, t300_ring_c is linearly redundant.
    # We select the 15 unique physical features representing vertical shear, steering flow,
    # moisture, pressure, surface winds, boundary layer temperature, upper warm core, and vorticity.
    era5_15_features = [
        'shear_mag_kt', 'shear_u_ms', 'shear_v_ms',
        'steer_u_ms', 'steer_v_ms', 'steer_spd_kt',
        'q700_ring_gkg', 'min_msl_hpa',
        'max_wind10_kt', 'mean_wind10_kt', 'mean_t2m_c',
        't300_center_c', 'warm_core_k',
        'vort850_1e5s', 'vort850_peak_1e5s'
    ]
    for col in era5_15_features:
        df[col] = era5_aligned[col].values
        
    # 3. Compute History Features via Timestamp Lookups (Never Row Shifting)
    print("\n2. COMPUTING STRICTLY CAUSAL HISTORY FEATURES (TIMESTAMP LOOKUP)")
    print("=" * 80)
    
    # Build storm timelines dictionary: sid -> {time: (lat, lon, usa_wind)}
    storm_lookups = {}
    for sid, grp in df.groupby('ibtracs_sid'):
        storm_lookups[sid] = grp.set_index('time')[['LAT', 'LON', 'USA_WIND']].to_dict('index')
        
    first_times = df.groupby('ibtracs_sid')['time'].transform('min')
    df['storm_age_hours'] = (df['time'] - first_times).dt.total_seconds() / 3600.0
    
    # Temporal coordinates
    df['hour'] = df['time'].dt.hour
    df['hour_sin'] = np.sin(2.0 * np.pi * df['hour'] / 24.0)
    df['hour_cos'] = np.cos(2.0 * np.pi * df['hour'] / 24.0)
    df['doy'] = df['time'].dt.dayofyear
    df['doy_sin'] = np.sin(2.0 * np.pi * df['doy'] / 365.25)
    df['doy_cos'] = np.cos(2.0 * np.pi * df['doy'] / 365.25)
    
    # Basin indicator (1 for SI, 0 for NI)
    df['is_si'] = (df['consensus_basin'] == 'SI').astype(float)
    
    # Current wind (NaN allowed)
    df['current_usa_wind'] = df['USA_WIND']
    
    # Previous 6, 12, 24 h displacement and wind changes
    lags = [6, 12, 24]
    hist_arrays = {f'disp_north_prev{h}h': [] for h in lags}
    hist_arrays.update({f'disp_east_prev{h}h': [] for h in lags})
    hist_arrays.update({f'delta_wind_prev{h}h': [] for h in lags})
    
    for _, row in df[['ibtracs_sid', 'time', 'LAT', 'LON', 'USA_WIND']].iterrows():
        sid = row['ibtracs_sid']
        t = row['time']
        lat_t = row['LAT']
        lon_t = row['LON']
        w_t = row['USA_WIND']
        smap = storm_lookups[sid]
        
        for h in lags:
            t_prev = t - pd.Timedelta(hours=h)
            if t_prev in smap:
                rec_prev = smap[t_prev]
                lat_p = rec_prev['LAT']
                lon_p = rec_prev['LON']
                w_p = rec_prev['USA_WIND']
                
                dn, de = latlon_to_displacement_km(lat_p, lon_p, lat_t, lon_t)
                dw = (w_t - w_p) if (pd.notna(w_t) and pd.notna(w_p)) else np.nan
                hist_arrays[f'disp_north_prev{h}h'].append(dn)
                hist_arrays[f'disp_east_prev{h}h'].append(de)
                hist_arrays[f'delta_wind_prev{h}h'].append(dw)
            else:
                hist_arrays[f'disp_north_prev{h}h'].append(np.nan)
                hist_arrays[f'disp_east_prev{h}h'].append(np.nan)
                hist_arrays[f'delta_wind_prev{h}h'].append(np.nan)
                
    for col_name, values in hist_arrays.items():
        df[col_name] = values
        print(f"• {col_name:<20}: valid = {df[col_name].notna().sum():>5,d} ({df[col_name].notna().mean()*100:5.1f}%)")

    # 4. Compute Regression Targets
    print("\n3. COMPUTING FORECAST TARGETS FOR LEAD HORIZONS (+6h, +12h, +24h)")
    print("=" * 80)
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
        print(f"• +{h:2d}h Targets: valid pos disp = {df[f'target_disp_north_{h}h'].notna().sum():,d} | valid delta wind = {df[f'target_delta_wind_{h}h'].notna().sum():,d}")
        
    # 5. Define Feature Sets & Assert No Leakage
    history_features = [
        'LAT', 'LON', 'hour_sin', 'hour_cos', 'doy_sin', 'doy_cos', 'is_si',
        'current_usa_wind', 'storm_age_hours',
        'disp_north_prev6h', 'disp_east_prev6h', 'delta_wind_prev6h',
        'disp_north_prev12h', 'disp_east_prev12h', 'delta_wind_prev12h',
        'disp_north_prev24h', 'disp_east_prev24h', 'delta_wind_prev24h'
    ]
    
    all_features = history_features + era5_15_features
    
    print("\n" + "=" * 80)
    print("4. FEATURE INTEGRITY & NEGATIVE CONSTRAINT ASSERTIONS")
    print("=" * 80)
    print(f"• History-Only Feature Count: {len(history_features)}")
    print(f"• ERA5 Feature Count:         {len(era5_15_features)}")
    print(f"• Total Features for Model 4: {len(all_features)}")
    print("\nFinal Feature List for Model 4:")
    for idx, f in enumerate(all_features, 1):
        src = "History" if f in history_features else "ERA5"
        print(f"  [{idx:02d}] {f:<22} ({src})")
        
    FORBIDDEN = [
        'phase_v2', 'phase', 'has_ri', 'reached_64kt',
        'STORM_SPEED', 'STORM_DIR', 'rapid_intensification',
        'stage_7class', 'stage_4class', 'is_conflict_variant',
        'is_conflict_extension', 'split'
    ]
    for col in FORBIDDEN:
        assert col not in history_features, f"VIOLATION: Forbidden column '{col}' in history_features!"
        assert col not in era5_15_features, f"VIOLATION: Forbidden column '{col}' in era5_15_features!"
    print("\n  [x] Confirmed: Zero forbidden or future-leaking features present in feature lists.")
    
    return df, history_features, era5_15_features, all_features

# -----------------------------------------------------------------------------
# Model Training & Inference
# -----------------------------------------------------------------------------
def run_phase6a_baselines(df, history_features, era5_features, all_features):
    """
    Trains and evaluates Models 1 to 4 on train and validation splits.
    Strictly preserves test split un-evaluated.
    """
    print("\n" + "=" * 80)
    print("5. MODEL TRAINING & VALIDATION EVALUATION")
    print("=" * 80)
    
    # Split filtering
    train_mask = (df['split'] == 'train')
    val_mask = (df['split'] == 'val')
    
    print(f"• Train split sample count:      {train_mask.sum():,d}")
    print(f"• Validation split sample count: {val_mask.sum():,d}")
    print(f"• Test split sample count:       {(df['split'] == 'test').sum():,d} (Untouched & Unscored)")
    
    val_df = df[val_mask].copy()
    
    # Dictionary to hold predictions per row for validation split
    val_preds = val_df[[
        'ibtracs_sid', 'iso_time', 'time', 'consensus_basin', 'split',
        'LAT', 'LON', 'USA_WIND', 'rapid_intensification'
    ]].copy()
    
    # Dictionary to hold all new prediction columns across horizons
    preds_dict = {}
    era5_importances = {}
    
    for h in HORIZONS:
        print(f"\n{'='*35} HORIZON +{h:02d}h {'='*35}")
        
        # Ground truth leads
        preds_dict[f'lat_lead_{h}h'] = val_df[f'lat_lead_{h}h'].values
        preds_dict[f'lon_lead_{h}h'] = val_df[f'lon_lead_{h}h'].values
        preds_dict[f'wind_lead_{h}h'] = val_df[f'wind_lead_{h}h'].values
        preds_dict[f'target_disp_north_{h}h'] = val_df[f'target_disp_north_{h}h'].values
        preds_dict[f'target_disp_east_{h}h'] = val_df[f'target_disp_east_{h}h'].values
        preds_dict[f'target_delta_wind_{h}h'] = val_df[f'target_delta_wind_{h}h'].values
        
        # ---------------------------------------------------------------------
        # Model 1: Persistence
        # ---------------------------------------------------------------------
        # Position stays put (0 displacement), wind unchanged (0 delta wind)
        preds_dict[f'm1_disp_north_{h}h'] = np.zeros(len(val_df))
        preds_dict[f'm1_disp_east_{h}h'] = np.zeros(len(val_df))
        preds_dict[f'm1_pred_lat_{h}h'] = val_df['LAT'].values
        preds_dict[f'm1_pred_lon_{h}h'] = val_df['LON'].values
        preds_dict[f'm1_pred_delta_wind_{h}h'] = np.zeros(len(val_df))
        preds_dict[f'm1_pred_wind_{h}h'] = val_df['USA_WIND'].values
        
        # ---------------------------------------------------------------------
        # Model 2: Constant Velocity
        # ---------------------------------------------------------------------
        # Extrapolate last 6h motion: displacement = (h / 6.0) * prev_6h_displacement
        # If no previous point exists, fall back to persistence (0 displacement)
        step_factor = float(h) / 6.0
        prev_dn = val_df['disp_north_prev6h'].values
        prev_de = val_df['disp_east_prev6h'].values
        
        m2_dn = np.where(np.isnan(prev_dn), 0.0, step_factor * prev_dn)
        m2_de = np.where(np.isnan(prev_de), 0.0, step_factor * prev_de)
        m2_lat, m2_lon = displacement_to_latlon(val_df['LAT'].values, val_df['LON'].values, m2_dn, m2_de)
        
        preds_dict[f'm2_disp_north_{h}h'] = m2_dn
        preds_dict[f'm2_disp_east_{h}h'] = m2_de
        preds_dict[f'm2_pred_lat_{h}h'] = m2_lat
        preds_dict[f'm2_pred_lon_{h}h'] = m2_lon
        preds_dict[f'm2_pred_delta_wind_{h}h'] = np.zeros(len(val_df))
        preds_dict[f'm2_pred_wind_{h}h'] = val_df['USA_WIND'].values
        
        # ---------------------------------------------------------------------
        # Model 3: HistGradientBoostingRegressor (History-Only)
        # ---------------------------------------------------------------------
        print(f"--- Fitting Model 3 (History-Only, {len(history_features)} features) ---")
        tr_pos_mask = train_mask & df[f'target_disp_north_{h}h'].notna()
        va_pos_mask = val_mask & df[f'target_disp_north_{h}h'].notna()
        tr_wnd_mask = train_mask & df[f'target_delta_wind_{h}h'].notna()
        va_wnd_mask = val_mask & df[f'target_delta_wind_{h}h'].notna()
        
        # 3a. Disp North
        reg_dn_m3 = HistGradientBoostingRegressor(
            max_iter=150, early_stopping=True, n_iter_no_change=10,
            learning_rate=0.08, max_depth=6, random_state=42
        )
        reg_dn_m3.fit(
            df.loc[tr_pos_mask, history_features],
            df.loc[tr_pos_mask, f'target_disp_north_{h}h'],
            X_val=df.loc[va_pos_mask, history_features],
            y_val=df.loc[va_pos_mask, f'target_disp_north_{h}h']
        )
        m3_dn = reg_dn_m3.predict(val_df[history_features])
        
        # 3b. Disp East
        reg_de_m3 = HistGradientBoostingRegressor(
            max_iter=150, early_stopping=True, n_iter_no_change=10,
            learning_rate=0.08, max_depth=6, random_state=42
        )
        reg_de_m3.fit(
            df.loc[tr_pos_mask, history_features],
            df.loc[tr_pos_mask, f'target_disp_east_{h}h'],
            X_val=df.loc[va_pos_mask, history_features],
            y_val=df.loc[va_pos_mask, f'target_disp_east_{h}h']
        )
        m3_de = reg_de_m3.predict(val_df[history_features])
        m3_lat, m3_lon = displacement_to_latlon(val_df['LAT'].values, val_df['LON'].values, m3_dn, m3_de)
        
        preds_dict[f'm3_disp_north_{h}h'] = m3_dn
        preds_dict[f'm3_disp_east_{h}h'] = m3_de
        preds_dict[f'm3_pred_lat_{h}h'] = m3_lat
        preds_dict[f'm3_pred_lon_{h}h'] = m3_lon
        
        # 3c. Delta Wind
        reg_dw_m3 = HistGradientBoostingRegressor(
            max_iter=150, early_stopping=True, n_iter_no_change=10,
            learning_rate=0.08, max_depth=6, random_state=42
        )
        reg_dw_m3.fit(
            df.loc[tr_wnd_mask, history_features],
            df.loc[tr_wnd_mask, f'target_delta_wind_{h}h'],
            X_val=df.loc[va_wnd_mask, history_features],
            y_val=df.loc[va_wnd_mask, f'target_delta_wind_{h}h']
        )
        m3_dw = reg_dw_m3.predict(val_df[history_features])
        preds_dict[f'm3_pred_delta_wind_{h}h'] = m3_dw
        preds_dict[f'm3_pred_wind_{h}h'] = val_df['USA_WIND'].values + m3_dw
        
        # ---------------------------------------------------------------------
        # Model 4: HistGradientBoostingRegressor (History + 15 ERA5 Features)
        # ---------------------------------------------------------------------
        print(f"--- Fitting Model 4 (History + 15 ERA5, {len(all_features)} features) ---")
        
        # 4a. Disp North
        reg_dn_m4 = HistGradientBoostingRegressor(
            max_iter=150, early_stopping=True, n_iter_no_change=10,
            learning_rate=0.08, max_depth=6, random_state=42
        )
        reg_dn_m4.fit(
            df.loc[tr_pos_mask, all_features],
            df.loc[tr_pos_mask, f'target_disp_north_{h}h'],
            X_val=df.loc[va_pos_mask, all_features],
            y_val=df.loc[va_pos_mask, f'target_disp_north_{h}h']
        )
        m4_dn = reg_dn_m4.predict(val_df[all_features])
        
        # 4b. Disp East
        reg_de_m4 = HistGradientBoostingRegressor(
            max_iter=150, early_stopping=True, n_iter_no_change=10,
            learning_rate=0.08, max_depth=6, random_state=42
        )
        reg_de_m4.fit(
            df.loc[tr_pos_mask, all_features],
            df.loc[tr_pos_mask, f'target_disp_east_{h}h'],
            X_val=df.loc[va_pos_mask, all_features],
            y_val=df.loc[va_pos_mask, f'target_disp_east_{h}h']
        )
        m4_de = reg_de_m4.predict(val_df[all_features])
        m4_lat, m4_lon = displacement_to_latlon(val_df['LAT'].values, val_df['LON'].values, m4_dn, m4_de)
        
        preds_dict[f'm4_disp_north_{h}h'] = m4_dn
        preds_dict[f'm4_disp_east_{h}h'] = m4_de
        preds_dict[f'm4_pred_lat_{h}h'] = m4_lat
        preds_dict[f'm4_pred_lon_{h}h'] = m4_lon
        
        # 4c. Delta Wind
        reg_dw_m4 = HistGradientBoostingRegressor(
            max_iter=150, early_stopping=True, n_iter_no_change=10,
            learning_rate=0.08, max_depth=6, random_state=42
        )
        reg_dw_m4.fit(
            df.loc[tr_wnd_mask, all_features],
            df.loc[tr_wnd_mask, f'target_delta_wind_{h}h'],
            X_val=df.loc[va_wnd_mask, all_features],
            y_val=df.loc[va_wnd_mask, f'target_delta_wind_{h}h']
        )
        m4_dw = reg_dw_m4.predict(val_df[all_features])
        preds_dict[f'm4_pred_delta_wind_{h}h'] = m4_dw
        preds_dict[f'm4_pred_wind_{h}h'] = val_df['USA_WIND'].values + m4_dw
        
        # ---------------------------------------------------------------------
        # Permutation Importance for Model 4 on Validation
        # ---------------------------------------------------------------------
        print(f"--- Computing Permutation Importance for Model 4 (Horizon +{h}h) ---")
        pi_w = permutation_importance(
            reg_dw_m4, df.loc[va_wnd_mask, all_features], df.loc[va_wnd_mask, f'target_delta_wind_{h}h'],
            n_repeats=5, random_state=42, n_jobs=-1
        )
        pi_dn = permutation_importance(
            reg_dn_m4, df.loc[va_pos_mask, all_features], df.loc[va_pos_mask, f'target_disp_north_{h}h'],
            n_repeats=5, random_state=42, n_jobs=-1
        )
        pi_de = permutation_importance(
            reg_de_m4, df.loc[va_pos_mask, all_features], df.loc[va_pos_mask, f'target_disp_east_{h}h'],
            n_repeats=5, random_state=42, n_jobs=-1
        )
        
        era5_importances[h] = {
            'wind': {feat: pi_w.importances_mean[all_features.index(feat)] for feat in era5_features},
            'track': {feat: 0.5 * (pi_dn.importances_mean[all_features.index(feat)] + pi_de.importances_mean[all_features.index(feat)]) for feat in era5_features}
        }
        
        # ---------------------------------------------------------------------
        # Errors per Model
        # ---------------------------------------------------------------------
        t_lat = preds_dict[f'lat_lead_{h}h']
        t_lon = preds_dict[f'lon_lead_{h}h']
        t_dw = preds_dict[f'target_delta_wind_{h}h']
        
        for m in ['m1', 'm2', 'm3', 'm4']:
            # Great-circle error in km
            preds_dict[f'{m}_pos_error_km_{h}h'] = haversine_distance_km(
                t_lat, t_lon,
                preds_dict[f'{m}_pred_lat_{h}h'],
                preds_dict[f'{m}_pred_lon_{h}h']
            )
            # Wind absolute error and signed error
            p_dw = preds_dict[f'{m}_pred_delta_wind_{h}h']
            preds_dict[f'{m}_wind_abs_error_kt_{h}h'] = np.abs(p_dw - t_dw)
            preds_dict[f'{m}_wind_signed_error_kt_{h}h'] = p_dw - t_dw

    # Assemble all columns cleanly in one concat step
    preds_df = pd.DataFrame(preds_dict, index=val_df.index)
    val_preds = pd.concat([val_preds, preds_df], axis=1)

    # Save validation predictions to parquet
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    val_preds.to_parquet(VAL_PREDICTIONS_PATH, index=False)
    print(f"\n[x] Saved Validation Predictions: {VAL_PREDICTIONS_PATH} ({os.path.getsize(VAL_PREDICTIONS_PATH)/(1024**2):.2f} MB, {len(val_preds):,} rows)")
    
    return val_preds, era5_importances

# -----------------------------------------------------------------------------
# Comprehensive Validation Reporting
# -----------------------------------------------------------------------------
def report_validation_metrics(val_preds, era5_importances):
    """
    Computes and formats validation metrics per horizon (+6h, +12h, +24h) and per basin (ALL, NI, SI).
    Evaluates all models on the EXACT same rows for fair scientific benchmarking.
    """
    print("\n" + "=" * 80)
    print("6. VALIDATION BENCHMARK EVALUATION (IDENTICAL ROW SETS ACROSS ALL MODELS)")
    print("=" * 80)
    
    model_labels = {
        'm1': 'M1: Persistence',
        'm2': 'M2: Constant Velocity',
        'm3': 'M3: HistGB (History Only)',
        'm4': 'M4: HistGB (History + 15 ERA5)'
    }
    
    for h in HORIZONS:
        print(f"\n{'#'*80}")
        print(f"FORECAST HORIZON: +{h:02d} HOURS")
        print(f"{'#'*80}")
        
        for basin in ['ALL', 'NI', 'SI']:
            if basin == 'ALL':
                b_mask = np.ones(len(val_preds), dtype=bool)
                basin_name = "Pooled Indian Ocean (NI + SI)"
            else:
                b_mask = (val_preds['consensus_basin'] == basin).values
                basin_name = f"{basin} Basin"
                
            # Unified row mask where both position and wind targets are valid
            eval_mask = b_mask & val_preds[f'lat_lead_{h}h'].notna().values & val_preds[f'target_delta_wind_{h}h'].notna().values
            n_eval = eval_mask.sum()
            
            # Rapid Intensification mask within the evaluated rows
            ri_mask = eval_mask & val_preds['rapid_intensification'].values
            n_ri = ri_mask.sum()
            
            print(f"\n--------------------------------------------------------------------------------")
            print(f"Basin: {basin_name:<30} | Evaluated Rows: {n_eval:>5,d} (RI Rows: {n_ri:>3d})")
            print(f"--------------------------------------------------------------------------------")
            print(f"{'Model':<30} | {'Pos Mean':>10} {'Pos Med':>9} | {'Wnd MAE':>9} {'Wnd Bias':>9} | {'RI MAE':>8} | {'Imp Pos':>8} {'Imp Wnd':>8}")
            print(f"{'-'*30}-|-{'-'*10}-{'-'*9}-|-{'-'*9}-{'-'*9}-|-{'-'*8}-|-{'-'*8}-{'-'*8}")
            
            metrics = {}
            for m in ['m1', 'm2', 'm3', 'm4']:
                pos_errs = val_preds.loc[eval_mask, f'{m}_pos_error_km_{h}h'].values
                wnd_errs = val_preds.loc[eval_mask, f'{m}_wind_abs_error_kt_{h}h'].values
                wnd_bias = val_preds.loc[eval_mask, f'{m}_wind_signed_error_kt_{h}h'].values
                
                pos_mean = np.mean(pos_errs)
                pos_med = np.median(pos_errs)
                wnd_mae = np.mean(wnd_errs)
                bias = np.mean(wnd_bias)
                
                if n_ri > 0:
                    ri_mae = np.mean(val_preds.loc[ri_mask, f'{m}_wind_abs_error_kt_{h}h'].values)
                else:
                    ri_mae = np.nan
                    
                metrics[m] = {
                    'pos_mean': pos_mean, 'pos_med': pos_med,
                    'wnd_mae': wnd_mae, 'wnd_bias': bias, 'ri_mae': ri_mae
                }
                
            # Best baseline
            best_base_pos = min(metrics['m1']['pos_mean'], metrics['m2']['pos_mean'])
            best_base_wnd = metrics['m1']['wnd_mae']  # Persistence and ConstVel have identical wind (0 delta)
            
            for m in ['m1', 'm2', 'm3', 'm4']:
                m_info = metrics[m]
                
                # Relative improvements
                imp_pos = ((best_base_pos - m_info['pos_mean']) / best_base_pos) * 100.0
                imp_wnd = ((best_base_wnd - m_info['wnd_mae']) / best_base_wnd) * 100.0
                
                imp_pos_str = f"{imp_pos:+6.1f}%" if m in ['m3', 'm4'] else "  base  "
                imp_wnd_str = f"{imp_wnd:+6.1f}%" if m in ['m3', 'm4'] else "  base  "
                
                print(
                    f"{model_labels[m]:<30} | {m_info['pos_mean']:7.1f} km {m_info['pos_med']:6.1f} km | "
                    f"{m_info['wnd_mae']:6.2f} kt {m_info['wnd_bias']:+6.2f} kt | {m_info['ri_mae']:5.2f} kt | "
                    f"{imp_pos_str:>8} {imp_wnd_str:>8}"
                )
                
    # -------------------------------------------------------------------------
    # Top ERA5 Features Permutation Importance
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("7. ERA5 FEATURE IMPORTANCE ON VALIDATION (PERMUTATION IMPORTANCE)")
    print("=" * 80)
    for h in HORIZONS:
        print(f"\n--- Horizon +{h:02d}h Top ERA5 Features ---")
        w_imp = era5_importances[h]['wind']
        t_imp = era5_importances[h]['track']
        
        sorted_w = sorted(w_imp.items(), key=lambda x: x[1], reverse=True)[:5]
        sorted_t = sorted(t_imp.items(), key=lambda x: x[1], reverse=True)[:5]
        
        print("  • Intensity (Wind Change Target):")
        for rank, (feat, score) in enumerate(sorted_w, 1):
            print(f"    {rank}. {feat:<20}: {score:+.4f} drop in validation score")
            
        print("  • Track (Position Displacement Target):")
        for rank, (feat, score) in enumerate(sorted_t, 1):
            print(f"    {rank}. {feat:<20}: {score:+.4f} drop in validation score")

def main():
    df, history_features, era5_features, all_features = load_and_prepare_dataset()
    val_preds, era5_importances = run_phase6a_baselines(df, history_features, era5_features, all_features)
    report_validation_metrics(val_preds, era5_importances)

if __name__ == '__main__':
    main()
