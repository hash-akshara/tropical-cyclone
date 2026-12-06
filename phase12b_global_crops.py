#!/usr/bin/env python3
"""
Phase 12b: Satellite Crop Cache for the Other Basins
====================================================
Phase 11 only kept IR summary stats for the 3,014 non-Indian-Ocean storms. Retraining the
intensity CNN and Fusion model needs the crops themselves, so this script streams GridSat
from the SETCD zips (in memory, never unzipped, raw data read-only) and caches them in the
same format as Phase 5b:
  IR  channel 0 -> 96x96 float16,  WV channel 1 -> 64x64 float16, same NaN fill rule
  (phase5b_cache_pipeline.process_channel_with_fill_rule), so IO and non-IO crops match.

ERA5 is not re-read: Phase 11 already extracted the 15 ERA5 features for these rows.

Check built in: the 7 IR stats recomputed from the new crops must match the Phase 11 values
in global_table.parquet (same crop, same windows). A mismatch stops the run.

Outputs:
  outputs/cache_global/<zip>/ir.npy, wv.npy, index.parquet   (one folder per zip, resumable)
  outputs/global/crop_index.parquet   row_key -> crop file + row, for ALL rows (IO rows point
                                      at the existing outputs/cache/ folders)
  outputs/global/phase12b_log_<time>.txt

Usage (from the project folder):
  ./venv-torch/bin/python phase12b_global_crops.py                       # all zips (~20-40 min)
  ./venv-torch/bin/python phase12b_global_crops.py --zips 2015.zip       # one zip
"""

import os
import io
import sys
import time
import shutil
import zipfile
import argparse
import numpy as np
import pandas as pd

from phase5b_cache_pipeline import process_channel_with_fill_rule, IR_TARGET_SHAPE, WV_TARGET_SHAPE

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
SETCD_DIR = os.path.expanduser("~/Downloads/SETCD")
GLOBAL_DIR = os.path.join(OUTPUTS_DIR, "global")
CACHE_GLOBAL_DIR = os.path.join(OUTPUTS_DIR, "cache_global")
IO_CACHE_DIR = os.path.join(OUTPUTS_DIR, "cache")
TABLE_PATH = os.path.join(GLOBAL_DIR, "global_table.parquet")
MIN_FREE_DISK_GB = 10.0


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


def ir_stats_batch(crops):
    """Same 7 stats as phase12a / phase11.ir_stats."""
    a = crops.astype(np.float32)
    c24 = a[:, 24:72, 24:72]
    return np.column_stack([
        a.min(axis=(1, 2)), a[:, 36:60, 36:60].mean(axis=(1, 2)),
        (a < 220.0).mean(axis=(1, 2)), (a < 240.0).mean(axis=(1, 2)),
        (c24 < 220.0).mean(axis=(1, 2)), (c24 < 240.0).mean(axis=(1, 2)), a.std(axis=(1, 2)),
    ])


IR_STAT_COLS = ['ir_stat_min', 'ir_stat_center_mean', 'ir_stat_frac_lt_220', 'ir_stat_frac_lt_240',
                'ir_stat_center_frac_lt_220', 'ir_stat_center_frac_lt_240', 'ir_stat_std']


def folder_name(zip_name):
    return zip_name.replace('.zip', '')


def cache_one_zip(zip_name, rows):
    """Stream one zip; write ir.npy / wv.npy / index.parquet atomically into cache_global/<zip>/."""
    out = os.path.join(CACHE_GLOBAL_DIR, folder_name(zip_name))
    idx_path = os.path.join(out, 'index.parquet')
    if os.path.exists(idx_path):
        done = pd.read_parquet(idx_path, columns=['row_key'])
        if len(done) == len(rows) and set(done['row_key']) == set(rows['row_key']):
            return None
    n = len(rows)
    ir = np.zeros((n,) + IR_TARGET_SHAPE, dtype=np.float16)
    wv = np.zeros((n,) + WV_TARGET_SHAPE, dtype=np.float16)
    recs, off_size = [], []
    with zipfile.ZipFile(os.path.join(SETCD_DIR, zip_name), 'r') as z:
        for i, r in enumerate(rows.itertuples(index=False)):
            rec = {'cache_row_idx': i, 'row_key': r.row_key, 'ibtracs_sid': r.ibtracs_sid}
            if isinstance(r.gridsat_path, str) and r.gridsat_path:
                grid = np.load(io.BytesIO(z.read(r.gridsat_path)))
                # A few SETCD frames are off-size (e.g. 3x276x286, clipped at the data edge). Phase 11 read
                # them through the same area-average + fill rule, so do the same here and log them; the
                # IR-stats check below confirms the result matches Phase 11 exactly.
                assert grid.ndim == 3 and grid.shape[0] >= 2, f"Unusable GridSat shape {grid.shape} in {zip_name}:{r.gridsat_path}"
                if grid.shape != (3, 286, 286):
                    off_size.append(f"{r.gridsat_path} {grid.shape}")
                ir[i], ir_miss, _, _, ir_nan = process_channel_with_fill_rule(grid[0], IR_TARGET_SHAPE)
                wv[i], wv_miss, _, _, wv_nan = process_channel_with_fill_rule(grid[1], WV_TARGET_SHAPE)
            else:
                ir_miss = wv_miss = True
                ir_nan = wv_nan = 1.0
            rec.update(ir_all_missing=bool(ir_miss), wv_all_missing=bool(wv_miss),
                       ir_nan_fraction_raw=round(float(ir_nan), 5), wv_nan_fraction_raw=round(float(wv_nan), 5))
            recs.append(rec)
    idx = pd.DataFrame(recs)
    if off_size:
        print(f"    {zip_name}: {len(off_size)} off-size GridSat frame(s) area-averaged as in Phase 11, e.g. {off_size[0]}")

    # Consistency check against the Phase 11 IR stats carried in global_table
    ok = ~idx['ir_all_missing'].values
    if ok.any():
        new = ir_stats_batch(ir[ok])
        old = rows.loc[ok, IR_STAT_COLS].values
        both = ~np.isnan(old).any(axis=1)
        diff = np.abs(new[both] - old[both]).max(axis=0) if both.any() else np.zeros(7)
        # Same crop + same windows as Phase 11, so only float rounding may differ
        tol = np.array([0.01, 0.01, 1e-4, 1e-4, 1e-4, 1e-4, 0.01])
        if (diff > tol).any():
            raise SystemExit(f"{zip_name}: crops disagree with Phase 11 IR stats (max abs diff {dict(zip(IR_STAT_COLS, diff.round(4)))})")
    miss_mismatch = (idx['ir_all_missing'].values != rows['ir_all_missing'].values).sum()
    if miss_mismatch:
        raise SystemExit(f"{zip_name}: {miss_mismatch} rows disagree with Phase 11 on IR missing")

    tmp = out + '.tmp'
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    np.save(os.path.join(tmp, 'ir.npy'), ir)
    np.save(os.path.join(tmp, 'wv.npy'), wv)
    idx.to_parquet(os.path.join(tmp, 'index.parquet'), index=False)
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.replace(tmp, out)
    return idx


def build_crop_index(table):
    """row_key -> (crop_root, cache_folder, cache_row_idx) for every row, IO and non-IO."""
    io_rows = table[table['crop_source'] == 'io_cache'][['row_key', 'cache_folder', 'cache_row_idx', 'ir_all_missing']].copy()
    io_rows['crop_root'] = 'outputs/cache'
    io_rows['wv_all_missing'] = np.nan
    parts = [io_rows]
    for zn in sorted(table.loc[table['crop_source'] == 'global_cache', 'zip_name'].unique()):
        idx = pd.read_parquet(os.path.join(CACHE_GLOBAL_DIR, folder_name(zn), 'index.parquet'))
        idx['cache_folder'] = folder_name(zn)
        idx['crop_root'] = 'outputs/cache_global'
        parts.append(idx[['row_key', 'cache_folder', 'cache_row_idx', 'ir_all_missing', 'wv_all_missing', 'crop_root']])
    ci = pd.concat(parts, ignore_index=True)
    ci['cache_row_idx'] = ci['cache_row_idx'].astype(int)
    assert ci['row_key'].is_unique and len(ci) == len(table), "Crop index does not cover every table row exactly once"
    return ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zips', nargs='*', help='only these zips (e.g. 2015.zip)')
    args = ap.parse_args()

    os.makedirs(CACHE_GLOBAL_DIR, exist_ok=True)
    log_path = os.path.join(GLOBAL_DIR, f"phase12b_log_{time.strftime('%Y%m%d_%H%M%S')}.txt")
    sys.stdout = _Tee(sys.__stdout__, open(log_path, 'w'))
    print(f"Phase 12b crop cache · {time.strftime('%Y-%m-%d %H:%M:%S')}")
    if not os.path.isdir(SETCD_DIR):
        raise SystemExit(f"SETCD folder not found at {SETCD_DIR}")
    if not os.path.exists(TABLE_PATH):
        raise SystemExit("Run phase12a_global_table.py first")

    table = pd.read_parquet(TABLE_PATH)
    other = table[table['crop_source'] == 'global_cache']
    zips = sorted(other['zip_name'].unique())
    if args.zips:
        zips = [z for z in zips if z in set(args.zips)]
    print(f"• {len(other):,} non-IO rows in {len(zips)} zips; free disk {shutil.disk_usage(OUTPUTS_DIR).free / 1e9:.1f} GB")

    t_all = time.time()
    for i, zn in enumerate(zips, 1):
        if shutil.disk_usage(OUTPUTS_DIR).free / 1e9 < MIN_FREE_DISK_GB:
            raise SystemExit(f"Stopping: less than {MIN_FREE_DISK_GB} GB free")
        rows = other[other['zip_name'] == zn].sort_values('global_row_idx').reset_index(drop=True)
        t0 = time.time()
        res = cache_one_zip(zn, rows)
        if res is None:
            print(f"[{i}/{len(zips)}] {zn}: already cached ({len(rows):,} rows), skipping")
            continue
        dt = time.time() - t0
        print(f"[{i}/{len(zips)}] {zn}: {len(res):,} crops in {dt:.0f}s, IR missing {res['ir_all_missing'].mean():.1%}, "
              f"WV missing {res['wv_all_missing'].mean():.1%}, IR stats match Phase 11, elapsed {(time.time() - t_all) / 60:.1f} min")

    all_zips = sorted(other['zip_name'].unique())
    if all(os.path.exists(os.path.join(CACHE_GLOBAL_DIR, folder_name(z), 'index.parquet')) for z in all_zips):
        ci = build_crop_index(table)
        ci.to_parquet(os.path.join(GLOBAL_DIR, 'crop_index.parquet'), index=False)
        size_gb = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(CACHE_GLOBAL_DIR) for f in fs) / 1e9
        print(f"\n• Crop index for all {len(ci):,} rows saved; usable IR {(~ci['ir_all_missing']).mean():.1%}; "
              f"cache_global size {size_gb:.2f} GB")
    else:
        print("\n• Some zips not cached yet; crop_index.parquet will be written once all are done")
    print(f"Done in {(time.time() - t_all) / 60:.1f} min. Log: {log_path}")


if __name__ == '__main__':
    main()
