#!/usr/bin/env python3
"""
Phase 12 shared helpers: paths, feature lists and the one loader every Phase 12 step uses.

Why one loader: the test split must stay locked until the approved one-time run. Every
Phase 12 script reads outputs/global/global_table.parquet through load_global_table(),
which drops test rows unless the caller passes allow_test=True; only phase12_final_eval.py
does that, and only after its approval file exists.
"""

import os
import sys
import hashlib
import numpy as np
import pandas as pd

from phase12a_global_table import (
    HISTORY_FEATURES_GLOBAL, ERA5_FEATURES_GLOBAL, ALL_FEATURES_GLOBAL, IR_STAT_COLS, BASINS
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
GLOBAL_DIR = os.path.join(OUTPUTS_DIR, "global")
MODELS_DIR = os.path.join(GLOBAL_DIR, "models")          # 12c/12d write here; 12e freezes from here
FROZEN_GLOBAL_DIR = os.path.join(OUTPUTS_DIR, "frozen_global")
TABLE_PATH = os.path.join(GLOBAL_DIR, "global_table.parquet")
SPLIT_PATH = os.path.join(GLOBAL_DIR, "split_assignment_global.parquet")
CROP_INDEX_PATH = os.path.join(GLOBAL_DIR, "crop_index.parquet")

HORIZONS = [6, 12, 24]
TARGETS = ['disp_north', 'disp_east', 'delta_wind']
QUANTILES = [0.10, 0.50, 0.90]
PHASES_4 = ['formation', 'developing', 'mature', 'decaying']
PHASE_MAP = {p: i for i, p in enumerate(PHASES_4)}
DELTA_GROUPS = ['ALL'] + BASINS                          # CQR widening per basin (SA uses SP)
PHASE_M4_FEATURES = ALL_FEATURES_GLOBAL + IR_STAT_COLS

# Section 2 of FREEZE_MANIFEST.md, now used for every model (errata 2)
HGB_REG = dict(max_iter=150, early_stopping=True, n_iter_no_change=10, learning_rate=0.08, max_depth=6, random_state=42)
HGB_RI = dict(class_weight=None, max_iter=150, early_stopping=True, n_iter_no_change=10, learning_rate=0.08, max_depth=6, random_state=42)
HGB_PHASE = dict(class_weight='balanced', max_iter=150, early_stopping=True, n_iter_no_change=10, random_state=42)
NOISE_SD_KT = 12.0
POD_TARGET = 0.70


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def start_log(name):
    import time
    os.makedirs(GLOBAL_DIR, exist_ok=True)
    path = os.path.join(GLOBAL_DIR, f"{name}_log_{time.strftime('%Y%m%d_%H%M%S')}.txt")
    sys.stdout = Tee(sys.__stdout__, open(path, 'w'))
    return path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_global_table(allow_test=False):
    if not os.path.exists(TABLE_PATH):
        raise SystemExit("outputs/global/global_table.parquet missing: run phase12a_global_table.py first")
    df = pd.read_parquet(TABLE_PATH)
    if not allow_test:
        df = df[df['split'] != 'test'].reset_index(drop=True)
        assert 'test' not in set(df['split']), "Test rows must never be loaded before the approved final run"
    df['time'] = pd.to_datetime(df['time'])
    return df


def noisy_wind_features(df, seed=42, sd=NOISE_SD_KT):
    """Real-time stress-test inputs (Phase 9b rule): add N(0, 12 kt) noise to every best-track
    wind once, then rebuild current wind and the 6/12/24 h wind changes from the noisy series,
    so lags stay internally consistent the way a satellite-estimated series would."""
    rng = np.random.RandomState(seed)
    base = df[['ibtracs_sid', 'time', 'USA_WIND']].copy()
    ok = base['USA_WIND'].notna().values
    base['nw'] = np.nan
    base.loc[ok, 'nw'] = base.loc[ok, 'USA_WIND'].values + rng.normal(0.0, sd, size=ok.sum())
    out = pd.DataFrame(index=df.index)
    out['current_usa_wind'] = base['nw'].values
    for h in [6, 12, 24]:
        prev = base[['ibtracs_sid', 'time', 'nw']].rename(columns={'nw': 'pw'}).copy()
        prev['time'] = prev['time'] + pd.Timedelta(hours=h)
        m = base[['ibtracs_sid', 'time', 'nw']].merge(prev, on=['ibtracs_sid', 'time'], how='left')
        out[f'delta_wind_prev{h}h'] = (m['nw'] - m['pw']).values
    return out


def usable_ir_mask(df):
    """Same crop filter as Phase 7b: IR present, <=5% NaN filled, best-track wind known."""
    return (~df['ir_all_missing'].astype(bool)) & (df['ir_nan_fraction_raw'] <= 0.05) & df['USA_WIND'].notna()


def load_crops(df, channel='ir'):
    """Stack the cached crops for the rows of df (float16), from outputs/cache or outputs/cache_global."""
    if not os.path.exists(CROP_INDEX_PATH):
        raise SystemExit("outputs/global/crop_index.parquet missing: run phase12b_global_crops.py to completion first")
    ci = pd.read_parquet(CROP_INDEX_PATH)
    m = df[['row_key']].merge(ci, on='row_key', how='left', validate='one_to_one')
    assert m['cache_folder'].notna().all(), "Rows without a cached crop"
    shape = (96, 96) if channel == 'ir' else (64, 64)
    out = np.empty((len(df),) + shape, dtype=np.float16)
    m['_pos'] = np.arange(len(m))
    for (root, fldr), g in m.groupby(['crop_root', 'cache_folder']):
        mm = np.load(os.path.join(PROJECT_ROOT, root, fldr, f'{channel}.npy'), mmap_mode='r')
        order = np.argsort(g['cache_row_idx'].values)
        rows = g['cache_row_idx'].values[order]
        out[g['_pos'].values[order]] = mm[rows]
    return out
