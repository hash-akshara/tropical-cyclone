#!/usr/bin/env python3
"""
Phase 12a: One Global Table + New Storm-Level Split
===================================================
Phase 12 retrains every model on storms from all basins. This script builds the single
row table every later Phase 12 step reads, and writes the new train/val/test split.

Inputs (all already on disk, nothing is re-extracted from SETCD here):
  - Indian Ocean (IO):  outputs/model_table_v2.parquet + outputs/cache/<zip>/ (ERA5 features,
    QC, IR crops) + outputs/split_assignment.parquet (the Phase 4a split).
  - Other basins:       outputs/cross_basin/labels.parquet + rows/*.parquet (Phase 11).

Split rules (approved plan, same rules as Phase 4a):
  - Always by storm (ibtracs_sid), never by timestamp.
  - IO storms keep their Phase 4a split. Their test storms were scored once in Phase 10 but
    never trained on, so keeping them as test keeps them unseen and comparable to Phase 10.
  - Non-IO storms get a fresh, seeded 70/15/15 split stratified by
    basin x reached RI x reached 64 kt. The 2 South Atlantic storms go to train (too few to score).

Feature changes vs. the Indian-Ocean freeze (FREEZE_MANIFEST.md errata 2/4/5 + new basins):
  - `is_si` is replaced by a basin one-hot (basin_NI ... basin_SP, SA folded into SP) and an
    `is_sh` southern-hemisphere flag, because `is_si` has no meaning outside the Indian Ocean.
  - `vort850_1e5s` is replaced by `vort850_cyc_1e5s` = vorticity x sign(latitude), so a
    cyclonic circulation is positive in both hemispheres (errata 5).
  - Longitudes are wrapped to -180..180 everywhere, the convention the live map uses.

This step opens no model and scores nothing. Test rows are carried in the table only so the
split column exists in one place; Phase 12c-12f must filter them out before fitting/scoring.

Outputs (outputs/global/):
  global_table.parquet             one row per located fix, all basins, with `split`
  split_assignment_global.parquet  one row per storm
  phase12a_summary.json            counts per basin/split + split SHA-256
  phase12a_log_<time>.txt

Usage (from the project folder):
  ./venv-torch/bin/python phase12a_global_table.py
"""

import os
import sys
import json
import time
import hashlib
import numpy as np
import pandas as pd

from phase6a_forecasting_baselines import latlon_to_displacement_km, HORIZONS

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
CACHE_DIR = os.path.join(OUTPUTS_DIR, "cache")
CROSS_DIR = os.path.join(OUTPUTS_DIR, "cross_basin")
OUT_DIR = os.path.join(OUTPUTS_DIR, "global")

MODEL_TABLE_PATH = os.path.join(OUTPUTS_DIR, "model_table_v2.parquet")
COMBINED_INDEX_PATH = os.path.join(CACHE_DIR, "combined_index.parquet")
IO_SPLIT_PATH = os.path.join(OUTPUTS_DIR, "split_assignment.parquet")

SEED = 42
VAL_FRAC, TEST_FRAC = 0.15, 0.15
BASINS = ['NI', 'SI', 'WP', 'EP', 'NA', 'SP']          # one-hot columns; SA -> SP (both southern, east-of-dateline-ish, 2 storms)

ERA5_RAW = [
    'shear_mag_kt', 'shear_u_ms', 'shear_v_ms', 'steer_u_ms', 'steer_v_ms',
    'steer_spd_kt', 'q700_ring_gkg', 'min_msl_hpa', 'max_wind10_kt', 'mean_wind10_kt',
    'mean_t2m_c', 't300_center_c', 'warm_core_k', 'vort850_1e5s', 'vort850_peak_1e5s'
]
# Global feature lists that Phase 12c+ import from here, so every step uses the same columns
BASIN_FEATURES = [f'basin_{b}' for b in BASINS] + ['is_sh']
HISTORY_FEATURES_GLOBAL = [
    'LAT', 'LON', 'hour_sin', 'hour_cos', 'doy_sin', 'doy_cos'] + BASIN_FEATURES + [
    'current_usa_wind', 'storm_age_hours',
    'disp_north_prev6h', 'disp_east_prev6h', 'delta_wind_prev6h',
    'disp_north_prev12h', 'disp_east_prev12h', 'delta_wind_prev12h',
    'disp_north_prev24h', 'disp_east_prev24h', 'delta_wind_prev24h'
]
ERA5_FEATURES_GLOBAL = [c if c != 'vort850_1e5s' else 'vort850_cyc_1e5s' for c in ERA5_RAW]
ALL_FEATURES_GLOBAL = HISTORY_FEATURES_GLOBAL + ERA5_FEATURES_GLOBAL
IR_STAT_COLS = [
    'ir_stat_min', 'ir_stat_center_mean', 'ir_stat_frac_lt_220', 'ir_stat_frac_lt_240',
    'ir_stat_center_frac_lt_220', 'ir_stat_center_frac_lt_240', 'ir_stat_std'
]

LABEL_COLS = ['USA_WIND', 'rapid_intensification', 'phase_v2', 'stage_4class', 'stage_7class'] + \
    [f'{v}_lead_{h}h' for h in HORIZONS for v in ('lat', 'lon', 'wind')] + \
    [f'target_{t}_{h}h' for h in HORIZONS for t in ('disp_north', 'disp_east', 'delta_wind')]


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


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def ir_stats_batch(crops):
    """The 7 IR summary statistics (same windows as phase10 / phase11.ir_stats), vectorised."""
    a = crops.astype(np.float32)
    c24 = a[:, 24:72, 24:72]
    return pd.DataFrame({
        'ir_stat_min': a.min(axis=(1, 2)),
        'ir_stat_center_mean': a[:, 36:60, 36:60].mean(axis=(1, 2)),
        'ir_stat_frac_lt_220': (a < 220.0).mean(axis=(1, 2)),
        'ir_stat_frac_lt_240': (a < 240.0).mean(axis=(1, 2)),
        'ir_stat_center_frac_lt_220': (c24 < 220.0).mean(axis=(1, 2)),
        'ir_stat_center_frac_lt_240': (c24 < 240.0).mean(axis=(1, 2)),
        'ir_stat_std': a.std(axis=(1, 2)),
    })


def add_history_features(df):
    """History features with the same definitions as phase10/phase11 (vectorised phase11 form)."""
    df['hour_sin'] = np.sin(2 * np.pi * df['time'].dt.hour / 24.0)
    df['hour_cos'] = np.cos(2 * np.pi * df['time'].dt.hour / 24.0)
    df['doy_sin'] = np.sin(2 * np.pi * df['time'].dt.dayofyear / 365.25)
    df['doy_cos'] = np.cos(2 * np.pi * df['time'].dt.dayofyear / 365.25)
    df['current_usa_wind'] = df['USA_WIND']
    df['storm_age_hours'] = (df['time'] - df.groupby('ibtracs_sid')['time'].transform('min')).dt.total_seconds() / 3600.0
    base = df[['ibtracs_sid', 'time', 'LAT', 'LON', 'USA_WIND']]
    for h in [6, 12, 24]:
        prev = base.rename(columns={'LAT': 'p_lat', 'LON': 'p_lon', 'USA_WIND': 'p_w'}).copy()
        prev['time'] = prev['time'] + pd.Timedelta(hours=h)
        m = base.merge(prev, on=['ibtracs_sid', 'time'], how='left')
        assert len(m) == len(df), "Duplicate (storm, time) rows would misalign the lag join"
        dn, de = latlon_to_displacement_km(m['p_lat'].values, m['p_lon'].values, m['LAT'].values, m['LON'].values)
        df[f'disp_north_prev{h}h'] = np.where(m['p_lat'].notna(), dn, np.nan)
        df[f'disp_east_prev{h}h'] = np.where(m['p_lat'].notna(), de, np.nan)
        df[f'delta_wind_prev{h}h'] = (m['USA_WIND'] - m['p_w']).values
    return df


def add_targets(df):
    for h in HORIZONS:
        dn, de = latlon_to_displacement_km(df['LAT'], df['LON'], df[f'lat_lead_{h}h'], df[f'lon_lead_{h}h'])
        df[f'target_disp_north_{h}h'] = np.where(df[f'lat_lead_{h}h'].notna(), dn, np.nan)
        df[f'target_disp_east_{h}h'] = np.where(df[f'lon_lead_{h}h'].notna(), de, np.nan)
        df[f'target_delta_wind_{h}h'] = np.where(df[f'wind_lead_{h}h'].notna() & df['USA_WIND'].notna(),
                                                 df[f'wind_lead_{h}h'] - df['USA_WIND'], np.nan)
    return df


# =============================================================================
# 1. INDIAN OCEAN ROWS
# =============================================================================
def load_io():
    print("\n" + "=" * 80)
    print("1. INDIAN OCEAN ROWS (model_table_v2 + outputs/cache)")
    print("=" * 80)
    mt = pd.read_parquet(MODEL_TABLE_PATH)
    mt['orig_model_idx'] = np.arange(len(mt))
    df = mt[mt['LAT'].notna()].copy().reset_index(drop=True)
    df['time'] = pd.to_datetime(df['iso_time'])
    df['basin'] = df['consensus_basin']
    df['LON'] = (df['LON'] + 180.0) % 360.0 - 180.0
    for h in HORIZONS:
        df[f'lon_lead_{h}h'] = (df[f'lon_lead_{h}h'] + 180.0) % 360.0 - 180.0
    df = df.sort_values(['ibtracs_sid', 'time']).reset_index(drop=True)
    df = add_history_features(df)
    df = add_targets(df)

    # ERA5 features, QC and crop pointers via combined_index (joined on the unfiltered position)
    ci = pd.read_parquet(COMBINED_INDEX_PATH)
    missing = [f for f in sorted(ci['cache_folder'].unique())
               if not all(os.path.exists(os.path.join(CACHE_DIR, f, n)) for n in ('era5_features.parquet', 'qc.parquet', 'ir.npy'))]
    if missing:
        raise FileNotFoundError(f"IO cache incomplete under {CACHE_DIR}: {missing}")
    e_parts, q_parts = [], []
    for fldr in sorted(ci['cache_folder'].unique()):
        e = pd.read_parquet(os.path.join(CACHE_DIR, fldr, 'era5_features.parquet'))
        e['cache_folder'], e['cache_row_idx'] = fldr, np.arange(len(e))
        e_parts.append(e[['cache_folder', 'cache_row_idx'] + ERA5_RAW])
        q = pd.read_parquet(os.path.join(CACHE_DIR, fldr, 'qc.parquet'))
        q['cache_folder'], q['cache_row_idx'] = fldr, q['row_idx']
        q_parts.append(q[['cache_folder', 'cache_row_idx', 'ir_nan_fraction_raw']])
    ci = ci.merge(pd.concat(e_parts), on=['cache_folder', 'cache_row_idx'], how='left')
    ci = ci.merge(pd.concat(q_parts), on=['cache_folder', 'cache_row_idx'], how='left')
    df = df.merge(ci[['model_row_idx', 'cache_folder', 'cache_row_idx', 'ir_all_missing', 'ir_nan_fraction_raw'] + ERA5_RAW],
                  left_on='orig_model_idx', right_on='model_row_idx', how='left')
    assert (df['ibtracs_sid'].values == mt.loc[df['orig_model_idx'], 'ibtracs_sid'].values).all()
    df['ir_all_missing'] = df['ir_all_missing'].fillna(True).astype(bool)

    # IR stats from the cached 96x96 crops (NaN when the IR channel is missing, as phase10 does)
    stats = pd.DataFrame(np.nan, index=df.index, columns=IR_STAT_COLS)
    ok = df[~df['ir_all_missing'] & df['cache_folder'].notna()]
    for fldr, g in ok.groupby('cache_folder'):
        mm = np.load(os.path.join(CACHE_DIR, fldr, 'ir.npy'), mmap_mode='r')
        s = ir_stats_batch(np.asarray(mm[g['cache_row_idx'].astype(int).values]))
        stats.loc[g.index, IR_STAT_COLS] = s[IR_STAT_COLS].values
    for c in IR_STAT_COLS:
        df[c] = stats[c].astype(float)

    df['crop_source'] = 'io_cache'
    df['row_key'] = df['ibtracs_sid'] + '|' + df['time'].dt.strftime('%Y-%m-%d %H:%M')
    df['gridsat_path'] = df['gridsat_path'].astype(object)
    print(f"• IO rows: {len(df):,} located fixes, {df['ibtracs_sid'].nunique():,} storms "
          f"({', '.join(f'{b} {n}' for b, n in df.groupby('basin')['ibtracs_sid'].nunique().items())})")
    print(f"• IO rows with usable IR: {(~df['ir_all_missing']).mean():.1%}")
    return df


# =============================================================================
# 2. OTHER-BASIN ROWS (PHASE 11)
# =============================================================================
def load_other():
    print("\n" + "=" * 80)
    print("2. OTHER-BASIN ROWS (outputs/cross_basin, Phase 11)")
    print("=" * 80)
    lab = pd.read_parquet(os.path.join(CROSS_DIR, 'labels.parquet'))
    rows_dir = os.path.join(CROSS_DIR, 'rows')
    parts = [pd.read_parquet(os.path.join(rows_dir, f)) for f in sorted(os.listdir(rows_dir)) if f.endswith('.parquet')]
    feats = pd.concat(parts, ignore_index=True)
    # The old frozen models' satellite-intensity predictions are Phase 11 outputs, not inputs: drop them
    feats = feats.drop(columns=['fusion_intensity_kt', 'cnn_intensity_kt'], errors='ignore')
    df = lab.merge(feats, on='row_key', how='left', validate='one_to_one')
    n_missing = df['shear_mag_kt'].isna().sum() if 'shear_mag_kt' in df else len(df)
    if df[ERA5_RAW[0]].isna().all():
        raise SystemExit("Phase 11 rows/*.parquet not found or empty: run phase11 --stage extract first")
    print(f"• Labelled rows: {len(lab):,}; rows without Phase 11 features: {n_missing:,}")
    df['time'] = pd.to_datetime(df['time'])
    df['basin'] = df['consensus_basin']
    df['ir_all_missing'] = df['ir_all_missing'].fillna(True).astype(bool)
    df['cache_folder'], df['cache_row_idx'] = None, np.nan       # filled by Phase 12b
    df['crop_source'] = 'global_cache'
    print(f"• Other-basin rows: {len(df):,} fixes, {df['ibtracs_sid'].nunique():,} storms "
          f"({', '.join(f'{b} {n}' for b, n in df.groupby('basin')['ibtracs_sid'].nunique().items())})")
    return df


# =============================================================================
# 3. SPLIT
# =============================================================================
def make_split(io, other):
    print("\n" + "=" * 80)
    print("3. STORM-LEVEL SPLIT (IO kept from Phase 4a, other basins new 70/15/15)")
    print("=" * 80)
    io_split = pd.read_parquet(IO_SPLIT_PATH)[['ibtracs_sid', 'split']]
    io_storms = (io.groupby('ibtracs_sid')
                 .agg(basin=('basin', 'first'), has_ri=('rapid_intensification', 'max'),
                      max_wind=('USA_WIND', 'max'), n_rows=('row_key', 'size'), min_year=('time', lambda t: t.dt.year.min()))
                 .reset_index().merge(io_split, on='ibtracs_sid', how='left'))
    assert io_storms['split'].notna().all(), "IO storm without a Phase 4a split"
    io_storms['split_origin'] = 'phase4a'

    st = (other.groupby('ibtracs_sid')
          .agg(basin=('basin', 'first'), has_ri=('rapid_intensification', 'max'),
               max_wind=('USA_WIND', 'max'), n_rows=('row_key', 'size'), min_year=('time', lambda t: t.dt.year.min()))
          .reset_index().sort_values('ibtracs_sid').reset_index(drop=True))
    st['has_ri'] = st['has_ri'].fillna(0).astype(bool)
    st['reached_64kt'] = st['max_wind'].fillna(0) >= 64
    st['strat_class'] = st['basin'] + '_RI=' + st['has_ri'].astype(str) + '_64kt=' + st['reached_64kt'].astype(str)
    st['split'] = 'train'
    rng = np.random.default_rng(SEED)
    for cls, g in st[st['basin'] != 'SA'].groupby('strat_class', sort=True):
        idx = rng.permutation(g.index.values)
        n_val, n_test = int(round(VAL_FRAC * len(idx))), int(round(TEST_FRAC * len(idx)))
        st.loc[idx[:n_test], 'split'] = 'test'
        st.loc[idx[n_test:n_test + n_val], 'split'] = 'val'
    st['split_origin'] = 'phase12a'

    io_storms['has_ri'] = io_storms['has_ri'].fillna(0).astype(bool)
    io_storms['reached_64kt'] = io_storms['max_wind'].fillna(0) >= 64
    io_storms['strat_class'] = io_storms['basin'] + '_RI=' + io_storms['has_ri'].astype(str) + '_64kt=' + io_storms['reached_64kt'].astype(str)
    split = pd.concat([io_storms, st], ignore_index=True)[
        ['ibtracs_sid', 'basin', 'has_ri', 'reached_64kt', 'max_wind', 'n_rows', 'min_year', 'strat_class', 'split', 'split_origin']]
    assert split['ibtracs_sid'].is_unique, "A storm appears in both IO and other-basin tables"
    return split


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log_path = os.path.join(OUT_DIR, f"phase12a_log_{time.strftime('%Y%m%d_%H%M%S')}.txt")
    log_f = open(log_path, 'w')
    sys.stdout = _Tee(sys.__stdout__, log_f)
    t0 = time.time()
    print(f"Phase 12a global table · {time.strftime('%Y-%m-%d %H:%M:%S')}")

    io = load_io()
    other = load_other()
    overlap = set(io['ibtracs_sid']) & set(other['ibtracs_sid'])
    assert not overlap, f"{len(overlap)} storms are in both tables"

    keep = (['ibtracs_sid', 'basin', 'zip_name', 'era5_path', 'gridsat_path', 'time', 'row_key', 'LAT', 'LON'] +
            LABEL_COLS + [c for c in HISTORY_FEATURES_GLOBAL if not c.startswith('basin_') and c != 'is_sh'] +
            ERA5_RAW + IR_STAT_COLS + ['ir_all_missing', 'ir_nan_fraction_raw', 'crop_source', 'cache_folder', 'cache_row_idx'])
    keep = list(dict.fromkeys(keep))   # LAT/LON appear in both lists
    df = pd.concat([io[keep], other[keep]], ignore_index=True)

    # Basin one-hot + hemisphere flag + hemisphere-corrected vorticity
    df['basin_model'] = df['basin'].replace({'SA': 'SP'})
    for b in BASINS:
        df[f'basin_{b}'] = (df['basin_model'] == b).astype(float)
    df['is_sh'] = (df['LAT'] < 0).astype(float)
    df['vort850_cyc_1e5s'] = df['vort850_1e5s'] * np.where(df['LAT'] < 0, -1.0, 1.0)

    split = make_split(io, other)
    df = df.merge(split[['ibtracs_sid', 'split']], on='ibtracs_sid', how='left', validate='many_to_one')
    assert df['split'].notna().all()
    df = df.sort_values(['ibtracs_sid', 'time']).reset_index(drop=True)
    df['global_row_idx'] = np.arange(len(df))

    split_path = os.path.join(OUT_DIR, 'split_assignment_global.parquet')
    table_path = os.path.join(OUT_DIR, 'global_table.parquet')
    split.to_parquet(split_path, index=False)
    df.to_parquet(table_path, index=False)

    # ---- summary ----
    print("\n" + "=" * 80)
    print("4. SUMMARY")
    print("=" * 80)
    storms = pd.crosstab(split['basin'], split['split'], margins=True)
    rows = pd.crosstab(df['basin'], df['split'], margins=True)
    print("Storms by basin and split:\n" + storms.to_string())
    print("\nFixes by basin and split:\n" + rows.to_string())
    ri_rate = df.groupby('split')['rapid_intensification'].mean()
    print("\nRI rate (fix level) by split:\n" + ri_rate.round(4).to_string())
    print(f"\nUsable IR (fix level): {(~df['ir_all_missing']).mean():.1%}; "
          f"missing ERA5: {df['shear_mag_kt'].isna().mean():.2%}")
    split_sha = sha256_file(split_path)
    summary = {
        'generated': time.strftime('%Y-%m-%d %H:%M:%S'),
        'seed': SEED, 'val_frac': VAL_FRAC, 'test_frac': TEST_FRAC,
        'split_assignment_global_sha256': split_sha,
        'io_split_source_sha256': sha256_file(IO_SPLIT_PATH),
        'storms_by_basin_split': {k: {kk: int(vv) for kk, vv in v.items()} for k, v in storms.to_dict('index').items()},
        'rows_by_basin_split': {k: {kk: int(vv) for kk, vv in v.items()} for k, v in rows.to_dict('index').items()},
        'features': {'history': HISTORY_FEATURES_GLOBAL, 'era5': ERA5_FEATURES_GLOBAL, 'ir_stats': IR_STAT_COLS},
    }
    with open(os.path.join(OUT_DIR, 'phase12a_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n• Split SHA-256: {split_sha}")
    print(f"• Saved {table_path} ({len(df):,} rows) and {split_path} ({len(split):,} storms)")
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Log: {log_path}")


if __name__ == '__main__':
    main()
