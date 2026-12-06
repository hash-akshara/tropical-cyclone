#!/usr/bin/env python3
"""
Phase 2: Label Alignment & Storm Rescue Pipeline
================================================
Purpose:
  This script aligns SETCD satellite and reanalysis observations with ground-truth
  best-track labels from IBTrACS v04r01 for all Indian Ocean tropical cyclones
  (North Indian 'NI' and South Indian 'SI').

Why this design:
  1. No Raw Array Decompression: Operates strictly on catalog indices and IBTrACS
     CSV metadata. SETCD .zip files remain 100% read-only and un-extracted.
  2. Storm Rescue Mechanism: Provisional or alternative storm identifiers in SETCD
     are matched to IBTrACS records using the spatio-temporal coordinates embedded
     in the SID (first record within <= 3 days and <= 3 degrees).
  3. Strict Ambiguity Separation: IBTrACS storms that already have an exact match
     in SETCD, or cases with multiple candidates, are isolated as ambiguous/conflict
     cases to avoid spurious label joins or duplicate rows.
  4. Precise 1-to-1 Time Alignment: Joins SETCD 6-hourly observations with IBTrACS
     at exact matching timestamps (ISO_TIME == timestamp).
  5. Multi-Agency Intensity Assessment: Catalogs all agency wind and pressure columns,
     quantifies their missing-value rates per basin, and documents their wind averaging
     periods without prematurely choosing an intensity source.
"""

import os
import json
import re
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
SETCD_INDEX_PATH = os.path.join(OUTPUTS_DIR, "setcd_index.parquet")
IBTRACS_CSV_PATH = os.path.join(PROJECT_ROOT, "ibtracs.since1980.list.v04r01.csv")
MASTER_TABLE_PATH = os.path.join(OUTPUTS_DIR, "master_table.parquet")
SUMMARY_JSON_PATH = os.path.join(OUTPUTS_DIR, "phase2_summary.json")

# Wind and pressure columns present in IBTrACS v04r01
WIND_COLS = [
    'WMO_WIND', 'USA_WIND', 'NEWDELHI_WIND', 'REUNION_WIND', 'BOM_WIND',
    'TOKYO_WIND', 'CMA_WIND', 'HKO_WIND', 'KMA_WIND', 'NADI_WIND',
    'WELLINGTON_WIND', 'DS824_WIND', 'TD9636_WIND', 'TD9635_WIND',
    'NEUMANN_WIND', 'MLC_WIND'
]

PRES_COLS = [
    'WMO_PRES', 'USA_PRES', 'NEWDELHI_PRES', 'REUNION_PRES', 'BOM_PRES',
    'TOKYO_PRES', 'CMA_PRES', 'HKO_PRES', 'KMA_PRES', 'NADI_PRES',
    'WELLINGTON_PRES', 'DS824_PRES', 'TD9636_PRES', 'TD9635_PRES',
    'NEUMANN_PRES', 'MLC_PRES'
]

# Standard agency wind averaging periods according to WMO Technical Documents
AGENCY_AVERAGING_PERIODS = {
    "USA_WIND": "1-minute sustained wind (Joint Typhoon Warning Center / JTWC, NHC)",
    "NEWDELHI_WIND": "3-minute sustained wind (India Meteorological Department / IMD, RSMC New Delhi)",
    "REUNION_WIND": "10-minute sustained wind (Météo-France La Réunion, RSMC La Réunion)",
    "BOM_WIND": "10-minute sustained wind (Bureau of Meteorology Australia, TCWC Perth/Darwin)",
    "WMO_WIND": "Variable / Official consensus (typically 10-minute in SI via Météo-France/BOM; 3-minute in NI via IMD)",
    "TOKYO_WIND": "10-minute sustained wind (Japan Meteorological Agency / JMA, RSMC Tokyo)",
    "CMA_WIND": "2-minute sustained wind (China Meteorological Administration)",
    "HKO_WIND": "10-minute sustained wind (Hong Kong Observatory)",
    "KMA_WIND": "10-minute sustained wind (Korea Meteorological Administration)",
    "NADI_WIND": "10-minute sustained wind (Fiji Meteorological Service, RSMC Nadi)",
    "WELLINGTON_WIND": "10-minute sustained wind (MetService New Zealand, TCWC Wellington)",
    "DS824_WIND": "Historical / Archive compilation wind (variable periods)",
    "TD9636_WIND": "Historical / Archive compilation wind (variable periods)",
    "TD9635_WIND": "Historical / Archive compilation wind (variable periods)",
    "NEUMANN_WIND": "Historical / Archive reanalysis wind (Neumann database)",
    "MLC_WIND": "Historical / Archive reanalysis wind"
}

def parse_sid_coordinates(sid):
    """
    Deconstruct an IBTrACS/SETCD SID string into initial spatio-temporal coordinates.
    
    Why:
      IBTrACS SID convention encodes:
        - Characters 0-3: 4-digit genesis year (e.g. 1980)
        - Characters 4-6: 3-digit day of year (e.g. 001 for Jan 1)
        - Character 7: Hemisphere ('N' or 'S')
        - Characters 8-9: 2-digit initial latitude magnitude in integer degrees
        - Characters 10-12: 3-digit initial longitude in degrees East (000 to 360)
    """
    m = re.match(r'^(\d{4})(\d{3})([NS])(\d{2})(\d{3})$', sid)
    if not m:
        return None
    year = int(m.group(1))
    day = int(m.group(2))
    hemi = m.group(3)
    lat_mag = int(m.group(4))
    lon_360 = int(m.group(5))
    
    lat = float(lat_mag if hemi == 'N' else -lat_mag)
    lon = float(lon_360 if lon_360 <= 180 else lon_360 - 360)
    approx_time = datetime(year, 1, 1) + timedelta(days=day - 1)
    
    return {
        'sid': sid,
        'year': year,
        'day': day,
        'hemi': hemi,
        'lat': lat,
        'lon': lon,
        'approx_time': approx_time
    }

def run_rescue_matching(setcd_sids, df_ib):
    """
    Attempt to rescue unmatched SETCD SIDs by searching for IBTrACS storms
    whose first recorded advisory is within <= 3 days and <= 3 degrees.
    
    Why:
      Some storms in SETCD (especially provisional 2022 tracks or early reanalyses)
      use operational SIDs that differ by 1 degree or 1 day from the final consensus
      IBTrACS best track. We search for these matches while strictly isolating
      ambiguous or conflict cases (e.g., storms matching an already-claimed IBTrACS SID).
    """
    # 1. Identify direct matches (exact SID match)
    all_ib_sids = set(df_ib['SID'].unique())
    direct_matched_sids = setcd_sids.intersection(all_ib_sids)
    unmatched_setcd_sids = sorted(list(setcd_sids - all_ib_sids))
    
    # Unclaimed IBTrACS storms: storms not yet paired with any exact SETCD match
    unclaimed_ib_sids = all_ib_sids - direct_matched_sids
    
    # Extract first record for each IBTrACS storm
    ib_first = df_ib.sort_values(['SID', 'dt']).groupby('SID').first().reset_index()
    ib_first['LAT_num'] = pd.to_numeric(ib_first['LAT'], errors='coerce')
    ib_first['LON_num'] = pd.to_numeric(ib_first['LON'], errors='coerce')
    
    rescued_matches = []
    conflict_matches = []
    ambiguous_matches = []
    remain_unmatched = []
    
    for sid in unmatched_setcd_sids:
        p = parse_sid_coordinates(sid)
        if not p:
            remain_unmatched.append(sid)
            continue
        
        # Search window: same season or adjacent season (+/- 1 year to cover cross-boundary storms)
        cands = ib_first[ib_first['SEASON'].between(p['year'] - 1, p['year'] + 1)].copy()
        
        # Time distance in days
        time_diff_days = (cands['dt'] - p['approx_time']).abs().dt.total_seconds() / 86400.0
        
        # Spatial distance in latitude and longitude (handling 360-degree wraparound)
        dlat = (cands['LAT_num'] - p['lat']).abs()
        dlon_raw = (cands['LON_num'] - p['lon']).abs()
        dlon = dlon_raw.apply(lambda d: min(d, 360.0 - d))
        
        mask = (time_diff_days <= 3.0) & (dlat <= 3.0) & (dlon <= 3.0)
        matched_cands = cands[mask]
        
        if len(matched_cands) == 0:
            remain_unmatched.append(sid)
        elif len(matched_cands) > 1:
            ambiguous_matches.append({
                'setcd_sid': sid,
                'candidates': matched_cands['SID'].tolist(),
                'reason': 'Multiple IBTrACS storms qualify within threshold'
            })
        else:
            row = matched_cands.iloc[0]
            matched_ib_sid = row['SID']
            match_info = {
                'setcd_sid': sid,
                'ibtracs_sid': matched_ib_sid,
                'name': row['NAME'],
                'basin': row['BASIN'],
                'season': row['SEASON'],
                'time_diff_days': round(time_diff_days.loc[row.name], 2),
                'dlat': round(dlat.loc[row.name], 2),
                'dlon': round(dlon.loc[row.name], 2)
            }
            
            # Check if this IBTrACS storm is already claimed by an exact SETCD match
            if matched_ib_sid in direct_matched_sids:
                match_info['reason'] = f"IBTrACS SID {matched_ib_sid} already claimed by exact match in SETCD"
                conflict_matches.append(match_info)
            else:
                rescued_matches.append(match_info)
    
    return direct_matched_sids, rescued_matches, conflict_matches, ambiguous_matches, remain_unmatched

def main():
    print("=" * 80)
    print("PHASE 2: LABEL ALIGNMENT & STORM RESCUE PIPELINE")
    print("=" * 80)
    
    # --------------------------------------------------------------------------
    # 1. Load Data
    # --------------------------------------------------------------------------
    print("\n1. Loading SETCD Index and IBTrACS Best-Track...")
    setcd_df = pd.read_parquet(SETCD_INDEX_PATH)
    setcd_sids = set(setcd_df['sid'].unique())
    print(f"• Loaded {len(setcd_df):,} SETCD timestamps across {len(setcd_sids):,} unique storms.")
    
    # Load IBTrACS with skiprows=[1] and keep_default_na=False per specification
    df_ib = pd.read_csv(IBTRACS_CSV_PATH, skiprows=[1], keep_default_na=False, low_memory=False)
    df_ib['dt'] = pd.to_datetime(df_ib['ISO_TIME'])
    df_ib['SEASON'] = pd.to_numeric(df_ib['SEASON'], errors='coerce')
    print(f"• Loaded {len(df_ib):,} IBTrACS rows across {df_ib['SID'].nunique():,} storms.")
    
    # --------------------------------------------------------------------------
    # 2. Rescue Unmatched Storms
    # --------------------------------------------------------------------------
    print("\n2. Executing Storm Rescue Matching Algorithm...")
    direct_sids, rescued, conflicts, ambiguous, unmatched = run_rescue_matching(setcd_sids, df_ib)
    
    rescued_df = pd.DataFrame(rescued)
    ni_rescued = rescued_df[rescued_df['basin'] == 'NI'] if len(rescued_df) > 0 else pd.DataFrame()
    si_rescued = rescued_df[rescued_df['basin'] == 'SI'] if len(rescued_df) > 0 else pd.DataFrame()
    
    print(f"• Total SETCD SIDs:                {len(setcd_sids):,}")
    print(f"• Direct Exact Matches in IBTrACS: {len(direct_sids):,} ({len(direct_sids)/len(setcd_sids)*100:.2f}%)")
    print(f"• Unmatched SETCD SIDs Evaluated:  {len(setcd_sids) - len(direct_sids)}")
    print(f"• Successfully Rescued Storms:     {len(rescued)} (Clean 1-to-1 matches with unclaimed IBTrACS tracks)")
    print(f"  - Rescued in North Indian (NI):  {len(ni_rescued)}")
    print(f"  - Rescued in South Indian (SI):  {len(si_rescued)}")
    print(f"  - Rescued in Other Basins:       {len(rescued) - len(ni_rescued) - len(si_rescued)}")
    print(f"• Ambiguous / Conflict Matches:    {len(conflicts) + len(ambiguous)} (Isolated; not forced)")
    print(f"  - Conflicts (already claimed):   {len(conflicts)}")
    print(f"  - Multi-candidate ambiguous:     {len(ambiguous)}")
    print(f"• Remaining Truly Unmatched:       {len(unmatched)}")
    
    print("\nTen Example Rescued Matches (SETCD SID vs IBTrACS SID side-by-side):")
    cols_show = ['setcd_sid', 'ibtracs_sid', 'name', 'basin', 'season', 'time_diff_days', 'dlat', 'dlon']
    print(rescued_df[cols_show].head(10).to_string(index=False))
    
    if conflicts:
        print("\nSample Ambiguous / Conflict Cases (pointing to already-claimed IBTrACS storms):")
        for c in conflicts[:5]:
            print(f"  - SETCD {c['setcd_sid']} -> IBTrACS {c['ibtracs_sid']} ({c['name']}, {c['basin']}) | {c['reason']}")
    
    # --------------------------------------------------------------------------
    # 3. Build Full SID Mapping & Re-Report Indian Ocean Population
    # --------------------------------------------------------------------------
    print("\n3. Re-Reporting Indian Ocean Population (Post-Rescue)...")
    
    # Create master lookup dictionary: setcd_sid -> {ibtracs_sid, match_type}
    sid_to_ib = {}
    for sid in direct_sids:
        sid_to_ib[sid] = {'ibtracs_sid': sid, 'match_type': 'exact_match'}
    for r in rescued:
        sid_to_ib[r['setcd_sid']] = {'ibtracs_sid': r['ibtracs_sid'], 'match_type': 'rescued'}
    
    # IBTrACS consensus primary basin per storm
    ib_basin_map = df_ib.groupby('SID')['BASIN'].first().to_dict()
    
    # Filter for all Indian Ocean storms in SETCD
    io_setcd_sids = {sid: d['ibtracs_sid'] for sid, d in sid_to_ib.items() if ib_basin_map.get(d['ibtracs_sid']) in ['NI', 'SI']}
    
    setcd_df['ibtracs_sid'] = setcd_df['sid'].map(io_setcd_sids)
    setcd_df['match_type'] = setcd_df['sid'].map(lambda s: sid_to_ib[s]['match_type'] if s in sid_to_ib else 'unmatched')
    
    # Indian Ocean subset
    io_setcd_df = setcd_df[setcd_df['sid'].isin(io_setcd_sids.keys())].copy()
    io_setcd_df['basin'] = io_setcd_df['ibtracs_sid'].map(ib_basin_map)
    io_setcd_df['dt'] = pd.to_datetime(io_setcd_df['timestamp'])
    io_setcd_df['year'] = io_setcd_df['dt'].dt.year
    
    # Summary by basin
    io_basin_storms = io_setcd_df.groupby('basin')['sid'].nunique()
    io_basin_ts = io_setcd_df.groupby('basin')['timestamp'].count()
    
    print("\nTarget Indian Ocean Population Summary:")
    print(f"• North Indian Ocean (NI): {io_basin_storms.get('NI', 0)} storms | {io_basin_ts.get('NI', 0):,} timestamps (includes {len(ni_rescued)} rescued storms)")
    print(f"• South Indian Ocean (SI): {io_basin_storms.get('SI', 0)} storms | {io_basin_ts.get('SI', 0):,} timestamps (includes {len(si_rescued)} rescued storms)")
    print(f"• Total Indian Ocean:      {len(io_setcd_sids)} storms | {len(io_setcd_df):,} timestamps")
    
    # Annual breakdown
    annual_io = io_setcd_df.groupby('year').agg(
        ni_storms=('sid', lambda s: io_setcd_df.loc[s.index][io_setcd_df.loc[s.index, 'basin'] == 'NI']['sid'].nunique()),
        ni_ts=('timestamp', lambda s: (io_setcd_df.loc[s.index, 'basin'] == 'NI').sum()),
        si_storms=('sid', lambda s: io_setcd_df.loc[s.index][io_setcd_df.loc[s.index, 'basin'] == 'SI']['sid'].nunique()),
        si_ts=('timestamp', lambda s: (io_setcd_df.loc[s.index, 'basin'] == 'SI').sum()),
        total_storms=('sid', 'nunique'),
        total_ts=('timestamp', 'count')
    ).reset_index()
    
    print("\nStorms and Timestamps per Year for Indian Ocean (NI & SI):")
    for _, row in annual_io.iterrows():
        yr = int(row['year'])
        flag = " <--- HIGHLIGHT (2022 Post-Rescue)" if yr == 2022 else ""
        print(f"  {yr:4d} | NI: {row['ni_storms']:2d} storms ({row['ni_ts']:4d} ts) | SI: {row['si_storms']:2d} storms ({row['si_ts']:4d} ts) | Total: {row['total_storms']:2d} storms ({row['total_ts']:4d} ts){flag}")

    # --------------------------------------------------------------------------
    # 4. Build Master Table & Left Join with IBTrACS
    # --------------------------------------------------------------------------
    print("\n4. Building outputs/master_table.parquet...")
    
    # Columns to extract from IBTrACS for join
    ib_extract_cols = [
        'SID', 'ISO_TIME', 'NAME', 'BASIN', 'SUBBASIN', 'LAT', 'LON',
        'WMO_WIND', 'WMO_PRES', 'USA_WIND', 'USA_PRES', 'USA_SSHS',
        'STORM_SPEED', 'STORM_DIR'
    ] + WIND_COLS + PRES_COLS
    
    # Drop duplicates in column list while preserving order
    ib_extract_cols = list(dict.fromkeys(ib_extract_cols))
    
    # Filter IBTrACS to the required Indian Ocean storms and columns
    needed_ib_sids = set(io_setcd_sids.values())
    sub_ib = df_ib[df_ib['SID'].isin(needed_ib_sids)][ib_extract_cols].copy()
    
    # Perform exact timestamp left join: (ibtracs_sid, timestamp) == (SID, ISO_TIME)
    master_df = io_setcd_df[[
        'zip_name', 'sid', 'ibtracs_sid', 'match_type', 'timestamp',
        'era5_path', 'era5_size', 'gridsat_path', 'gridsat_size'
    ]].merge(
        sub_ib,
        left_on=['ibtracs_sid', 'timestamp'],
        right_on=['SID', 'ISO_TIME'],
        how='left'
    )
    
    # Rename columns for clarity and consistency
    master_df.rename(columns={
        'sid': 'setcd_sid',
        'timestamp': 'iso_time'
    }, inplace=True)
    master_df.drop(columns=['SID', 'ISO_TIME'], inplace=True, errors='ignore')
    
    # Count missing IBTrACS rows
    missing_ib_mask = master_df['LAT'].isna() | (master_df['LAT'] == '')
    missing_ib_count = missing_ib_mask.sum()
    
    print(f"• Total Indian Ocean SETCD Timestamps: {len(master_df):,}")
    print(f"• Timestamps with Matching IBTrACS Row:  {(~missing_ib_mask).sum():,} ({(~missing_ib_mask).sum()/len(master_df)*100:.2f}%)")
    print(f"• Timestamps with NO IBTrACS Row:       {missing_ib_count:,} ({missing_ib_count/len(master_df)*100:.2f}%)")
    print("  (Note: Missing timestamps occur because SETCD reanalysis tracking often extends")
    print("   12-24 hours prior to the storm's official genesis advisory in best-track records).")
    
    # Clean numeric columns to float32/float64 to keep parquet small and standardized
    numeric_cols = [
        'LAT', 'LON', 'WMO_WIND', 'WMO_PRES', 'USA_WIND', 'USA_PRES', 'USA_SSHS',
        'STORM_SPEED', 'STORM_DIR'
    ] + [c for c in WIND_COLS if c in master_df.columns] + [c for c in PRES_COLS if c in master_df.columns]
    
    for c in set(numeric_cols):
        if c in master_df.columns:
            master_df[c] = pd.to_numeric(master_df[c].astype(str).str.strip(), errors='coerce')
    
    # Save master table
    master_df.to_parquet(MASTER_TABLE_PATH, index=False)
    print(f"• Master table saved to: {MASTER_TABLE_PATH} ({os.path.getsize(MASTER_TABLE_PATH) / (1024**2):.2f} MB)")

    # --------------------------------------------------------------------------
    # 5. Missing-Value Rates & Wind Averaging Periods
    # --------------------------------------------------------------------------
    print("\n5. Missing-Value Rates Analysis (NI vs SI)...")
    
    ni_df = master_df[master_df['BASIN'] == 'NI']
    si_df = master_df[master_df['BASIN'] == 'SI']
    
    print(f"\nAnalyzing {len(ni_df):,} matched NI rows and {len(si_df):,} matched SI rows:")
    
    rate_records = []
    
    # Evaluate all wind columns
    for col in WIND_COLS:
        if col in master_df.columns:
            ni_missing = ni_df[col].isna().sum() / len(ni_df) * 100 if len(ni_df) > 0 else 100.0
            si_missing = si_df[col].isna().sum() / len(si_df) * 100 if len(si_df) > 0 else 100.0
            rate_records.append({
                "Parameter": "WIND",
                "Column": col,
                "NI_Missing_Pct": round(ni_missing, 2),
                "SI_Missing_Pct": round(si_missing, 2),
                "Averaging_Period": AGENCY_AVERAGING_PERIODS.get(col, "Unknown")
            })
            
    # Evaluate all pressure columns
    for col in PRES_COLS:
        if col in master_df.columns:
            ni_missing = ni_df[col].isna().sum() / len(ni_df) * 100 if len(ni_df) > 0 else 100.0
            si_missing = si_df[col].isna().sum() / len(si_df) * 100 if len(si_df) > 0 else 100.0
            rate_records.append({
                "Parameter": "PRES",
                "Column": col,
                "NI_Missing_Pct": round(ni_missing, 2),
                "SI_Missing_Pct": round(si_missing, 2),
                "Averaging_Period": "Central Pressure (hPa/mb)"
            })
    
    rates_table = pd.DataFrame(rate_records)
    
    print("\nWind Columns Missing-Value Rates & Averaging Periods:")
    wind_table = rates_table[rates_table['Parameter'] == 'WIND'][['Column', 'NI_Missing_Pct', 'SI_Missing_Pct', 'Averaging_Period']]
    print(wind_table.to_string(index=False))
    
    print("\nPressure Columns Missing-Value Rates:")
    pres_table = rates_table[rates_table['Parameter'] == 'PRES'][['Column', 'NI_Missing_Pct', 'SI_Missing_Pct']]
    print(pres_table.to_string(index=False))
    
    # Save Phase 2 summary JSON
    summary_data = {
        "total_setcd_sids": len(setcd_sids),
        "direct_matches": len(direct_sids),
        "rescued_matches": len(rescued),
        "rescued_ni": len(ni_rescued),
        "rescued_si": len(si_rescued),
        "ambiguous_or_conflict_matches": len(conflicts) + len(ambiguous),
        "remaining_unmatched": len(unmatched),
        "target_indian_ocean_storms": len(io_setcd_sids),
        "target_indian_ocean_timestamps": len(master_df),
        "timestamps_with_ibtracs": int((~missing_ib_mask).sum()),
        "timestamps_missing_ibtracs": int(missing_ib_count),
        "missing_value_rates": rate_records,
        "generated_at": datetime.now().isoformat()
    }
    
    with open(SUMMARY_JSON_PATH, "w") as f:
        json.dump(summary_data, f, indent=2)
    
    print("\n" + "=" * 80)
    print(f"Phase 2 complete. Master table created at: {MASTER_TABLE_PATH}")
    print(f"Summary JSON saved to:                     {SUMMARY_JSON_PATH}")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()
