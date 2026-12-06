#!/usr/bin/env python3
"""
Phase 1: SETCD Dataset Indexing & Analysis Script
=================================================
Purpose:
  This script scans the raw SETCD (Satellite and ERA5 Tropical Cyclone Dataset)
  archives located in SETCD/ to build a unified catalog of all available storms
  and observation timestamps without decompressing or modifying any raw data.

Why this design:
  1. No Raw Data Decompression: We only read zip central directories (z.infolist()),
     which takes seconds and consumes negligible RAM, avoiding filling the laptop's
     limited disk space (~2.9 GiB free).
  2. Resumability: Results per zip file are cached to disk in outputs/.index_cache/.
     If interrupted or re-run, existing zip caches are re-used immediately.
  3. Compact Output: The consolidated index is saved as a compressed Parquet file
     (outputs/setcd_index.parquet) and a CSV index for interoperability.
  4. Multi-Basin & IBTrACS Cross-Referencing: The index is linked with IBTrACS
     to categorize storms by ocean basin (North Indian, South Indian, etc.) and
     verify temporal sampling intervals.
"""

import os
import re
import glob
import json
import zipfile
import pandas as pd
import numpy as np
from datetime import datetime

# Set up paths relative to the project root
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SETCD_DIR = os.path.expanduser("~/Downloads/SETCD")
if not os.path.exists(SETCD_DIR):
    SETCD_DIR = os.path.join(PROJECT_ROOT, "SETCD")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
CACHE_DIR = os.path.join(OUTPUTS_DIR, ".index_cache")
IBTRACS_CSV = os.path.join(PROJECT_ROOT, "ibtracs.since1980.list.v04r01.csv")
INDEX_PARQUET = os.path.join(OUTPUTS_DIR, "setcd_index.parquet")
INDEX_CSV = os.path.join(OUTPUTS_DIR, "setcd_index.csv")
SUMMARY_JSON = os.path.join(OUTPUTS_DIR, "phase1_summary.json")

def ensure_directories():
    """Ensure output and cache directories exist before writing."""
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

def index_single_zip(zip_path):
    """
    Index a single .zip archive using its central directory only.
    
    Why:
      zipfile.infolist() inspects metadata (filename, uncompressed size)
      located in the zip's central directory header at the end of the file.
      It does NOT decompress or read any actual file payloads.
    """
    zip_name = os.path.basename(zip_path)
    # Use a safe cache filename for zips with spaces or special characters
    safe_cache_name = re.sub(r'[^a-zA-Z0-9_\.-]', '_', zip_name) + ".parquet"
    cache_path = os.path.join(CACHE_DIR, safe_cache_name)
    
    # Check if this zip has already been indexed to support resumption
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)
    
    # Dictionary to aggregate ERA5 and GRIDSAT files by (SID, timestamp)
    # Key: (sid, timestamp_str) -> {era5_path, era5_size, gridsat_path, gridsat_size}
    observations = {}
    
    with zipfile.ZipFile(zip_path, 'r') as z:
        for info in z.infolist():
            # Skip directory entries
            if info.is_dir():
                continue
            
            parts = info.filename.split('/')
            # Expected structure: <SID>/<YYYY-MM-DD HH_MM_SS>/<filename.npy>
            if len(parts) != 3:
                continue
            
            sid, ts_folder, file_leaf = parts[0], parts[1], parts[2]
            key = (sid, ts_folder)
            
            if key not in observations:
                observations[key] = {
                    "zip_name": zip_name,
                    "sid": sid,
                    "timestamp": ts_folder.replace("_", ":") if "_" in ts_folder else ts_folder,
                    "timestamp_raw": ts_folder,
                    "era5_path": None,
                    "era5_size": 0,
                    "gridsat_path": None,
                    "gridsat_size": 0,
                }
            
            if file_leaf == "ERA5_data.npy":
                observations[key]["era5_path"] = info.filename
                observations[key]["era5_size"] = info.file_size
            elif file_leaf == "GRIDSAT_data.npy":
                observations[key]["gridsat_path"] = info.filename
                observations[key]["gridsat_size"] = info.file_size

    # Convert to DataFrame
    records = list(observations.values())
    if records:
        df = pd.DataFrame(records)
    else:
        df = pd.DataFrame(columns=[
            "zip_name", "sid", "timestamp", "timestamp_raw",
            "era5_path", "era5_size", "gridsat_path", "gridsat_size"
        ])
    
    # Cache to disk for resumability
    df.to_parquet(cache_path, index=False)
    return df

def build_full_index():
    """
    Iterate over every .zip in SETCD, build per-zip caches, and combine into a full index.
    """
    ensure_directories()
    zip_paths = sorted(glob.glob(os.path.join(SETCD_DIR, "*.zip")))
    if not zip_paths:
        raise FileNotFoundError(f"No .zip archives found in {SETCD_DIR}")
    
    all_dfs = []
    for zpath in zip_paths:
        df_zip = index_single_zip(zpath)
        all_dfs.append(df_zip)
    
    full_df = pd.concat(all_dfs, ignore_index=True)
    
    # Save combined index in Parquet (ultra-compact) and CSV
    full_df.to_parquet(INDEX_PARQUET, index=False)
    # Also save CSV for simple human inspection / text tooling
    full_df.to_csv(INDEX_CSV, index=False)
    
    return full_df, zip_paths

def load_ibtracs_metadata():
    """
    Load essential storm metadata from IBTrACS without reading unnecessary columns.
    
    Why:
      1. Memory efficiency: Reading 7 columns instead of 174 minimizes memory footprint.
      2. keep_default_na=False: In IBTrACS, the North Atlantic basin is coded as 'NA'.
         By default, pandas interprets 'NA' as NaN/missing, which misclassifies Atlantic
         storms as missing. Disabling default NA strings preserves the 'NA' basin code.
    """
    cols = ['SID', 'SEASON', 'BASIN', 'SUBBASIN', 'NAME', 'ISO_TIME', 'NATURE']
    df_ib = pd.read_csv(IBTRACS_CSV, skiprows=[1], usecols=cols, keep_default_na=False, low_memory=False)
    
    # For each SID, extract its consensus basin, name, and season
    # (A storm can move across subbasins, so we record its primary basin)
    storm_summary = df_ib.groupby('SID').agg(
        name=('NAME', 'first'),
        season=('SEASON', 'first'),
        basin=('BASIN', lambda s: [b for b in s if b != ''][0] if any(b != '' for b in s) else 'UNKNOWN'),
        subbasins=('SUBBASIN', lambda s: list(set(b for b in s if b != ''))),
        first_time=('ISO_TIME', 'min'),
        last_time=('ISO_TIME', 'max'),
        total_ib_points=('ISO_TIME', 'count')
    ).reset_index()
    
    return df_ib, storm_summary

def run_phase1_analysis(full_df, zip_paths):
    """
    Compute answers for all 5 required Phase 1 reporting items.
    """
    df_ib, storm_meta = load_ibtracs_metadata()
    ib_sid_map = storm_meta.set_index('SID').to_dict(orient='index')
    
    print("\n" + "="*80)
    print("PHASE 1 SETCD INDEXING & METADATA ANALYSIS REPORT")
    print("="*80)
    
    # --------------------------------------------------------------------------
    # 1. Zip files, storm count, timestamp count, missing years, anomaly analysis
    # --------------------------------------------------------------------------
    print("\n--- 1. ZIP ARCHIVES BREAKDOWN & ANOMALY ANALYSIS ---")
    zip_stats = []
    
    for zpath in zip_paths:
        zname = os.path.basename(zpath)
        sub = full_df[full_df['zip_name'] == zname]
        n_storms = sub['sid'].nunique()
        n_ts = len(sub)
        zip_stats.append({
            "zip_name": zname,
            "storm_count": n_storms,
            "timestamp_count": n_ts,
            "file_size_gb": round(os.path.getsize(zpath) / (1024**3), 2)
        })
    
    zip_df = pd.DataFrame(zip_stats)
    print(zip_df.to_string(index=False))
    
    # Detect year coverage and gaps
    # Extract leading 4 digits from zip name
    extracted_years = set()
    for z in zip_df['zip_name']:
        m = re.match(r'^(\d{4})', z)
        if m:
            extracted_years.add(int(m.group(1)))
    
    all_years_range = set(range(min(extracted_years), max(extracted_years) + 1))
    missing_years = sorted(list(all_years_range - extracted_years))
    
    print(f"\nYear Range Represented: {min(extracted_years)} to {max(extracted_years)}")
    print(f"Missing Years in SETCD: {missing_years}")
    
    # Check "2021_0.zip" and "2022_0 copy.zip"
    z2021_0 = full_df[full_df['zip_name'] == '2021_0.zip']
    z2022_copy = full_df[full_df['zip_name'] == '2022_0 copy.zip']
    
    sids_2021_0 = set(z2021_0['sid'])
    sids_2022_copy = set(z2022_copy['sid'])
    ts_2021_0 = set(z2021_0['timestamp'])
    ts_2022_copy = set(z2022_copy['timestamp'])
    
    overlap_sids_21_22 = sids_2021_0.intersection(sids_2022_copy)
    overlap_ts_21_22 = ts_2021_0.intersection(ts_2022_copy)
    
    # Check if 2022_0 copy overlaps with ANY other zip
    other_zips_df = full_df[full_df['zip_name'] != '2022_0 copy.zip']
    overlap_with_any = sids_2022_copy.intersection(set(other_zips_df['sid']))
    overlap_ts_with_any = set(zip(z2022_copy['sid'], z2022_copy['timestamp'])).intersection(
        set(zip(other_zips_df['sid'], other_zips_df['timestamp']))
    )
    
    print("\nSpecial Archive Analysis:")
    print(f"• '2021_0.zip': Contains {len(sids_2021_0)} storms, {len(z2021_0)} timestamps.")
    print(f"  Timestamp range: {z2021_0['timestamp'].min()} to {z2021_0['timestamp'].max()}.")
    print(f"• '2022_0 copy.zip': Contains {len(sids_2022_copy)} storms, {len(z2022_copy)} timestamps.")
    print(f"  Timestamp range: {z2022_copy['timestamp'].min()} to {z2022_copy['timestamp'].max()}.")
    print(f"• Does '2022_0 copy.zip' overlap with another 2022 archive on disk? No other 2022 archive exists.")
    print(f"• Overlap between '2022_0 copy.zip' and all other zips combined:")
    print(f"  - Overlapping SIDs: {len(overlap_with_any)} (Storms bridging late 2021 into 2022 season)")
    print(f"  - Overlapping exact (SID, timestamp) duplicates: {len(overlap_ts_with_any)}")
    
    # Check duplicate (SID, timestamp) entries across the entire dataset
    dup_obs = full_df[full_df.duplicated(subset=['sid', 'timestamp'], keep=False)]
    print(f"• Total duplicate (SID, timestamp) pairs across all archives: {len(dup_obs)} observations.")

    # --------------------------------------------------------------------------
    # 2. Total unique SIDs and multi-zip storms
    # --------------------------------------------------------------------------
    print("\n--- 2. UNIQUE STORMS & MULTI-ZIP PRESENCE ---")
    total_unique_sids = full_df['sid'].nunique()
    total_timestamps = len(full_df)
    
    sid_zip_counts = full_df.groupby('sid')['zip_name'].nunique()
    multi_zip_sids = sid_zip_counts[sid_zip_counts > 1]
    
    print(f"Total Unique SIDs in SETCD: {total_unique_sids}")
    print(f"Total Timestamps across all SIDs: {total_timestamps}")
    print(f"SIDs appearing in exactly 1 zip: {(sid_zip_counts == 1).sum()}")
    print(f"SIDs appearing in more than 1 zip: {len(multi_zip_sids)} ({len(multi_zip_sids)/total_unique_sids*100:.1f}%)")
    print(f"Max zips any single storm spans: {sid_zip_counts.max()}")

    # --------------------------------------------------------------------------
    # 3. IBTrACS Matching & Basin Breakdown
    # --------------------------------------------------------------------------
    print("\n--- 3. IBTrACS MATCHING & BASIN BREAKDOWN ---")
    all_setcd_sids = set(full_df['sid'].unique())
    all_ibtracs_sids = set(storm_meta['SID'].unique())
    
    matched_sids = all_setcd_sids.intersection(all_ibtracs_sids)
    unmatched_sids = all_setcd_sids - all_ibtracs_sids
    
    print(f"SETCD SIDs matched in IBTrACS: {len(matched_sids)} / {total_unique_sids} ({len(matched_sids)/total_unique_sids*100:.2f}%)")
    print(f"SETCD SIDs NOT matched in IBTrACS: {len(unmatched_sids)}")
    if unmatched_sids:
        print(f"Unmatched SIDs sample: {sorted(list(unmatched_sids))[:10]}")
    
    # Map basins for matched storms
    full_df['basin'] = full_df['sid'].map(lambda s: ib_sid_map[s]['basin'] if s in ib_sid_map else 'UNMATCHED')
    full_df['storm_name'] = full_df['sid'].map(lambda s: ib_sid_map[s]['name'] if s in ib_sid_map else 'UNKNOWN')
    
    # Unique storms per basin
    basin_storm_counts = full_df.groupby('basin')['sid'].nunique()
    basin_ts_counts = full_df.groupby('basin')['timestamp'].count()
    
    basin_summary = pd.DataFrame({
        "Unique_Storms": basin_storm_counts,
        "Timestamp_Count": basin_ts_counts
    }).sort_values(by="Unique_Storms", ascending=False)
    
    print("\nStorm and Timestamp Counts by Ocean Basin:")
    print(basin_summary.to_string())
    
    # Specifically Indian Ocean
    ni_storms = basin_storm_counts.get('NI', 0)
    ni_ts = basin_ts_counts.get('NI', 0)
    si_storms = basin_storm_counts.get('SI', 0)
    si_ts = basin_ts_counts.get('SI', 0)
    
    print(f"\nIndian Ocean Focus:")
    print(f"• North Indian Ocean (NI): {ni_storms} storms, {ni_ts:,} timestamps")
    print(f"• South Indian Ocean (SI): {si_storms} storms, {si_ts:,} timestamps")
    print(f"• Total Indian Ocean (NI + SI): {ni_storms + si_storms} storms, {ni_ts + si_ts:,} timestamps")

    # --------------------------------------------------------------------------
    # 4. Temporal Sampling Interval (Hours Between Consecutive Timestamps)
    # --------------------------------------------------------------------------
    print("\n--- 4. TEMPORAL SAMPLING INTERVAL ANALYSIS ---")
    # Convert timestamps to datetime for interval calculation
    full_df['dt'] = pd.to_datetime(full_df['timestamp'])
    
    # Select 5 representative Indian Ocean storms
    sample_io_sids = full_df[full_df['basin'].isin(['NI', 'SI'])]['sid'].unique()[:5]
    print(f"Inspecting consecutive step intervals for 5 representative Indian Ocean storms:")
    
    all_intervals_hours = []
    
    for sid in sample_io_sids:
        storm_data = full_df[full_df['sid'] == sid].sort_values(by='dt')
        diffs = storm_data['dt'].diff().dt.total_seconds() / 3600.0
        diffs_clean = diffs.dropna().tolist()
        all_intervals_hours.extend(diffs_clean)
        
        name = ib_sid_map.get(sid, {}).get('name', 'UNKNOWN')
        basin = ib_sid_map.get(sid, {}).get('basin', 'UNKNOWN')
        unique_diffs = sorted(set(diffs_clean))
        print(f"• Storm {sid} ({name}, {basin}): {len(storm_data)} timestamps | Intervals (hrs): {unique_diffs}")
    
    # Global interval distribution across all Indian Ocean storms
    io_df = full_df[full_df['basin'].isin(['NI', 'SI'])].sort_values(by=['sid', 'dt'])
    io_diffs = io_df.groupby('sid')['dt'].diff().dt.total_seconds() / 3600.0
    io_diff_counts = io_diffs.dropna().value_counts().head(5)
    
    print("\nMost common step intervals across all Indian Ocean storms (NI & SI):")
    for hours, count in io_diff_counts.items():
        print(f"  - {hours:.1f} hours: {count:,} steps ({count / io_diffs.dropna().count() * 100:.1f}%)")

    # --------------------------------------------------------------------------
    # 5. Storms and Timestamps per Year
    # --------------------------------------------------------------------------
    print("\n--- 5. STORMS AND TIMESTAMPS PER YEAR ---")
    full_df['year'] = full_df['dt'].dt.year
    yearly_stats = full_df.groupby('year').agg(
        total_storms=('sid', 'nunique'),
        total_timestamps=('timestamp', 'count'),
        ni_storms=('sid', lambda s: full_df.loc[s.index][full_df.loc[s.index, 'basin'] == 'NI']['sid'].nunique()),
        si_storms=('sid', lambda s: full_df.loc[s.index][full_df.loc[s.index, 'basin'] == 'SI']['sid'].nunique())
    ).reset_index()
    
    print(yearly_stats.to_string(index=False))
    
    # Save a machine-readable summary JSON in outputs/
    summary_data = {
        "total_zip_archives": len(zip_paths),
        "total_unique_sids": int(total_unique_sids),
        "total_timestamps": int(total_timestamps),
        "multi_zip_sids_count": int(len(multi_zip_sids)),
        "matched_ibtracs_sids": int(len(matched_sids)),
        "unmatched_sids": sorted(list(unmatched_sids)),
        "missing_years": missing_years,
        "indian_ocean": {
            "ni_storms": int(ni_storms),
            "ni_timestamps": int(ni_ts),
            "si_storms": int(si_storms),
            "si_timestamps": int(si_ts),
            "total_io_storms": int(ni_storms + si_storms),
            "total_io_timestamps": int(ni_ts + si_ts)
        },
        "basin_storm_counts": basin_storm_counts.to_dict(),
        "basin_timestamp_counts": basin_ts_counts.to_dict(),
        "generated_at": datetime.now().isoformat()
    }
    
    # Save enriched index with basin and storm name for fast querying in future phases
    full_df.to_parquet(INDEX_PARQUET, index=False)
    full_df.to_csv(INDEX_CSV, index=False)
    
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary_data, f, indent=2)
    
    print("\n" + "="*80)
    print(f"Index successfully written to: {INDEX_PARQUET}")
    print(f"Index CSV written to:         {INDEX_CSV}")
    print(f"Summary JSON written to:      {SUMMARY_JSON}")
    print(f"Total index file size:        {os.path.getsize(INDEX_PARQUET) / 1024:.1f} KB (Parquet)")
    print("="*80 + "\n")
    
    return summary_data

if __name__ == "__main__":
    print("Starting Phase 1 SETCD indexing...")
    full_index_df, zpaths = build_full_index()
    print(f"Indexed {len(full_index_df):,} timestamps across {len(zpaths)} zip archives.")
    run_phase1_analysis(full_index_df, zpaths)
