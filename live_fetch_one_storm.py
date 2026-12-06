#!/usr/bin/env python3
"""
Live-Data Proof of Concept: Run the Frozen Models on One Active Storm
=====================================================================
First step toward the live cyclone map. For one active Indian Ocean storm this script:

  1. Gets the storm's recent track (position + wind) from the IBTrACS ACTIVE file, which
     uses the same columns as ibtracs.since1980.list.v04r01.csv (or takes a manual position),
     then adds any newer fixes from the JTWC / NHC working best track (ATCF b-deck), because
     IBTrACS ACTIVE usually lags by 1-2 days.
  2. Downloads live GFS 0.25 deg analysis fields from NOAA's public AWS bucket and rebuilds
     the same 15 "ERA5" features (same formulas, via phase5b_cache_pipeline).
  3. Downloads the live geostationary IR mosaic (NOAA GMGSI, Meteosat-9 IODC over the Indian
     Ocean) and builds the same 96x96 north-up IR crop the intensity models were trained on.
  4. Runs the frozen M4 forecast models, CQR wind ranges, calibrated RI probability, alert
     rules, and (if torch is installed) the Fusion / CNN satellite intensity ensembles.
  5. Saves everything to outputs/live/<storm>_<time>.json (+ the IR crop as .npy).

Why GFS and GMGSI instead of ERA5 and GridSat: ERA5 is published ~5 days late and GridSat is
an archive product. GFS and GMGSI are free, need no account, and update every 6 h / 1 h.
They are NOT identical to the training data (different model, 8-bit IR), so treat outputs as
a plumbing test until the models are checked/retrained on these sources (roadmap step 3).

Usage:
    python live_fetch_one_storm.py                      # most recently updated NI/SI storm
    python live_fetch_one_storm.py --sid 2026305N12088  # a specific IBTrACS SID (any basin)
    python live_fetch_one_storm.py --all-basins         # most recent storm anywhere (skill outside NI/SI from Phase 11)
    python live_fetch_one_storm.py --lat 14.5 --lon 88.0 --time "2026-11-08 00:00" --wind 45
"""

import os
os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib_cache'
import io
import sys
import json
import time
import argparse
import tempfile
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import joblib

from phase5b_cache_pipeline import extract_era5_15_features, area_average_2d, IR_TARGET_SHAPE
from phase6a_forecasting_baselines import latlon_to_displacement_km, displacement_to_latlon, HORIZONS

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
FROZEN_DIR = os.path.join(OUTPUTS_DIR, "frozen")
LIVE_DIR = os.path.join(OUTPUTS_DIR, "live")

IBTRACS_ACTIVE_URL = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
                      "v04r01/access/csv/ibtracs.ACTIVE.list.v04r01.csv")
GFS_BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
GMGSI_BUCKET = "https://noaa-gmgsi-pds.s3.amazonaws.com"

# Basins the frozen models were trained on (SETCD: North + South Indian Ocean, 1980s onward).
# Storms in every other basin still get predictions, labelled with their measured skill from
# Phase 11 (outputs/cross_basin/basin_skill.json); see model_coverage().
TRAINED_BASINS = ('NI', 'SI')
BASIN_NAMES = {'NI': 'North Indian Ocean', 'SI': 'South Indian Ocean', 'WP': 'Western North Pacific',
               'EP': 'Eastern North Pacific', 'NA': 'North Atlantic', 'SP': 'South Pacific',
               'SA': 'South Atlantic', 'OTHER': 'region outside the Indian Ocean'}

HISTORY_FEATURES = [
    'LAT', 'LON', 'hour_sin', 'hour_cos', 'doy_sin', 'doy_cos', 'is_si',
    'current_usa_wind', 'storm_age_hours',
    'disp_north_prev6h', 'disp_east_prev6h', 'delta_wind_prev6h',
    'disp_north_prev12h', 'disp_east_prev12h', 'delta_wind_prev12h',
    'disp_north_prev24h', 'disp_east_prev24h', 'delta_wind_prev24h'
]
ERA5_COLS = [
    'shear_mag_kt', 'shear_u_ms', 'shear_v_ms', 'steer_u_ms', 'steer_v_ms',
    'steer_spd_kt', 'q700_ring_gkg', 'min_msl_hpa', 'max_wind10_kt', 'mean_wind10_kt',
    'mean_t2m_c', 't300_center_c', 'warm_core_k', 'vort850_1e5s', 'vort850_peak_1e5s'
]
ALL_FEATURES = HISTORY_FEATURES + ERA5_COLS

# GFS message -> SETCD ERA5 channel index (see extract_era5_15_features docstring).
# Only the channels the 15 features read are filled; the rest stay NaN.
GFS_TO_ERA5_CHANNEL = {
    ('UGRD', '10 m above ground'): 0, ('VGRD', '10 m above ground'): 1,
    ('TMP', '2 m above ground'): 2, ('PRMSL', 'mean sea level'): 3,
    ('SPFH', '700 mb'): 26,
    ('UGRD', '200 mb'): 33, ('UGRD', '300 mb'): 35, ('UGRD', '400 mb'): 36, ('UGRD', '500 mb'): 37,
    ('UGRD', '600 mb'): 38, ('UGRD', '700 mb'): 39, ('UGRD', '850 mb'): 40,
    ('VGRD', '200 mb'): 46, ('VGRD', '300 mb'): 48, ('VGRD', '400 mb'): 49, ('VGRD', '500 mb'): 50,
    ('VGRD', '600 mb'): 51, ('VGRD', '700 mb'): 52, ('VGRD', '850 mb'): 53,
    ('TMP', '300 mb'): 61,
}


def _ssl_context():
    """python.org macOS builds ship without system CA certificates, so prefer certifi's bundle."""
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


_SSL_CTX = _ssl_context()


def http_get(url, byte_range=None, retries=3):
    """GET with simple retry; byte_range=(start, end) for partial GRIB downloads."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'heping-cyclone-poc/0.1'})
            if byte_range is not None:
                start, end = byte_range
                req.add_header('Range', f"bytes={start}-{'' if end is None else end}")
            with urllib.request.urlopen(req, timeout=120, context=_SSL_CTX) as r:
                return r.read()
        except Exception as e:
            if attempt == retries - 1:
                raise RuntimeError(f"Download failed: {url} ({e})") from e
            time.sleep(2 ** (attempt + 1))


# =============================================================================
# 1. STORM TRACK
# =============================================================================
# Phase 11 per-basin skill of the frozen models on past storms (phase11_cross_basin_eval.py)
CROSS_BASIN_SKILL = os.path.join(OUTPUTS_DIR, "cross_basin", "basin_skill.json")


def _load_cross_basin_skill():
    try:
        with open(CROSS_BASIN_SKILL) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def model_coverage(basin):
    """How the frozen models are known to perform in this basin.

    status: 'trained'       Indian Ocean, where the models were trained
            'tested'        scored on past storms of this basin, skill comparable to the Indian Ocean
            'tested_weaker' scored on past storms of this basin, skill clearly lower (numbers in the note)
            'limited'       too few past storms in this basin for a reliable test
            'untested'      no Phase 11 results for this basin (run phase11_cross_basin_eval.py)
    """
    name = BASIN_NAMES.get(basin, basin)
    if basin in TRAINED_BASINS:
        return {'status': 'trained', 'note': "Region the models were trained on (Indian Ocean)."}
    skill = _load_cross_basin_skill()
    b = (skill or {}).get('basins', {}).get(basin)
    if not b:
        return {'status': 'untested',
                'note': (f"UNTESTED: the models were trained only on Indian Ocean storms and have no "
                         f"evaluation results for the {name} yet (run phase11_cross_basin_eval.py).")}
    if b.get('status') == 'limited':
        return {'status': 'limited',
                'note': (f"NOT RELIABLY TESTED: only {b['storms']} past {name} storm(s) are in the archive, "
                         f"too few to measure skill. Treat this forecast as an extrapolation."),
                'storms_tested': b['storms']}

    f = b['forecast'].get('+24h', {})
    ref = ((skill.get('indian_ocean_reference') or {}).get('ALL_IO_VAL') or {}).get('forecast', {}).get('+24h', {})
    ri, ri_ref = b.get('ri_alerts', {}), ((skill.get('indian_ocean_reference') or {}).get('ALL_IO_VAL') or {}).get('ri_alerts', {})

    def vs(key, unit, d=0):
        v, r = f.get(key), ref.get(key)
        txt = f"{v:.{d}f} {unit}"
        return txt + (f" (Indian Ocean {r:.{d}f} {unit})" if r is not None else "")

    track = f"track error {vs('m4_track_km', 'km')}"
    if f.get('m4_track_skill_vs_cv_pct', 0) < 0:
        track += f", no better than extending the recent motion in a straight line ({f['const_velocity_track_km']:.0f} km)"
    wind = f"wind error {vs('map_wind_mae_kt', 'kt', 1)}"
    bias = f.get('map_wind_bias_kt', 0)
    if abs(bias) >= 3:
        wind += f", forecasts run {abs(bias):.0f} kt too {'low' if bias < 0 else 'high'}"
    cover = f"the 80% wind range held {f['cqr80_coverage_delta_wind_pct']:.0f}% of the time"
    ri_txt = (f"rapid-intensification ROC-AUC {ri['roc_auc']:.2f}" +
              (f" (Indian Ocean {ri_ref['roc_auc']:.2f})" if ri_ref.get('roc_auc') is not None else "")) if ri.get('roc_auc') is not None else ""
    head = ("TESTED, LOWER SKILL" if b['status'] == 'tested_weaker' else "TESTED")
    note = (f"{head}: the models were trained on Indian Ocean storms and checked on {b['storms']:,} past {name} "
            f"storms ({b['rows']:,} time steps, same ERA5 + GridSat inputs as training). At +24 h: {track}; "
            f"{wind}; {cover}" + (f"; {ri_txt}" if ri_txt else "") + ".")
    return {'status': b['status'], 'note': note, 'storms_tested': b['storms'],
            'skill_24h': {k: f.get(k) for k in ('m4_track_km', 'const_velocity_track_km', 'map_wind_mae_kt',
                                               'map_wind_bias_kt', 'cqr80_coverage_delta_wind_pct')},
            'source': os.path.relpath(CROSS_BASIN_SKILL, PROJECT_ROOT)}


def load_active_storms(csv_path=None, basins=TRAINED_BASINS):
    """All fixes of currently active storms from IBTrACS ACTIVE (one row per fix).
    basins=None keeps every basin (world map); the default keeps the trained NI/SI basins."""
    if csv_path:
        raw = open(csv_path, 'rb').read()
    else:
        print(f"• Downloading IBTrACS ACTIVE: {IBTRACS_ACTIVE_URL}")
        raw = http_get(IBTRACS_ACTIVE_URL)
    # Row 1 holds units, as in the historical file
    df = pd.read_csv(io.BytesIO(raw), skiprows=[1], keep_default_na=False, na_values=[' ', ''], low_memory=False)
    if basins is not None:
        df = df[df['BASIN'].isin(list(basins))].copy()
    if df.empty:
        where = "anywhere" if basins is None else f"in basin(s) {', '.join(basins)}"
        raise SystemExit(f"No active storms {where} in IBTrACS ACTIVE right now. "
                         "Re-run with --lat/--lon/--time to test on a manual position.")
    df['time'] = pd.to_datetime(df['ISO_TIME'])
    for c in ['LAT', 'LON', 'USA_WIND']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    # Why: keep longitudes in -180..180 so tracks near the dateline are handled one way everywhere
    df['LON'] = (df['LON'] + 180.0) % 360.0 - 180.0
    df = df.dropna(subset=['LAT', 'LON'])
    return df


# IBTrACS ACTIVE is usually 1-2 days behind. JTWC / NHC "b-deck" best-track files (the ATCF
# working best track, mirrored publicly by UCAR RAL) are updated every few hours, so newer fixes
# are taken from there. GFS and the GMGSI satellite image are then fetched for that newer time.
BDECK_URL = "https://hurricanes.ral.ucar.edu/repository/data/bdecks_open/{year}/b{basin}{num}{year}.dat"
BDECK_DIR_URL = "https://hurricanes.ral.ucar.edu/repository/data/bdecks_open/{year}/"
# A storm whose newest best-track fix is older than this is treated as over (dissipated / inland)
ACTIVE_MAX_AGE_H = 36


def _bdeck_coord(v):
    """'184N' -> 18.4, '0840E' -> 84.0, '1205W' -> -120.5"""
    v = v.strip()
    x = round(float(v[:-1]) / 10.0, 1)
    return -x if v[-1] in 'SW' else x


def parse_bdeck(text):
    """Best-track fixes from an ATCF b-deck: one row per synoptic time (00/06/12/18 UTC)."""
    rows, name = {}, ''
    for line in text.splitlines():
        f = [c.strip() for c in line.split(',')]
        if len(f) < 9 or f[4] != 'BEST' or not f[2]:
            continue
        t = pd.to_datetime(f[2], format='%Y%m%d%H', errors='coerce')
        if pd.isna(t) or t.hour % 6:
            continue
        try:
            lat, lon = _bdeck_coord(f[6]), _bdeck_coord(f[7])
        except ValueError:
            continue
        wind = pd.to_numeric(f[8], errors='coerce')
        if len(f) > 27 and f[27]:
            name = f[27]
        # several lines per time (one per wind radius); the position and wind are the same
        rows.setdefault(t, {'time': t, 'LAT': lat, 'LON': (lon + 180.0) % 360.0 - 180.0,
                            'USA_WIND': float(wind) if pd.notna(wind) and wind > 0 else np.nan})
    out = pd.DataFrame(sorted(rows.values(), key=lambda r: r['time']))
    out.attrs['name'] = name
    return out


def extend_with_bdeck(track, atcf_id):
    """Append b-deck fixes newer than the last IBTrACS fix. Returns (track, n_added, source_text).
    Any problem (no ATCF id, file not found, offline) leaves the IBTrACS track unchanged."""
    atcf_id = str(atcf_id or '').strip().upper()
    if len(atcf_id) != 8 or not atcf_id[2:].isdigit():
        return track, 0, 'IBTrACS ACTIVE'
    url = BDECK_URL.format(year=atcf_id[4:], basin=atcf_id[:2].lower(), num=atcf_id[2:4])
    try:
        bd = parse_bdeck(http_get(url, retries=2).decode('utf-8', 'replace'))
    except Exception as e:
        print(f"  [!] No newer fixes for {atcf_id} ({e}); using IBTrACS ACTIVE only")
        return track, 0, 'IBTrACS ACTIVE'
    if bd.empty:
        return track, 0, 'IBTrACS ACTIVE'
    track.attrs['bdeck_last'] = bd['time'].max()
    newer = bd[bd['time'] > track['time'].max()].copy()
    if newer.empty:
        return track, 0, 'IBTrACS ACTIVE'
    newer['BASIN'] = track['BASIN'].iloc[-1]
    out = pd.concat([track, newer[track.columns]], ignore_index=True)
    out.attrs['bdeck_last'] = bd['time'].max()
    agency = 'NHC' if atcf_id[:2] in ('AL', 'EP', 'CP') else 'JTWC'
    print(f"  + {len(newer)} newer fix(es) for {atcf_id} from the {agency} best track, "
          f"latest {newer['time'].max():%Y-%m-%d %H:%M}Z (IBTrACS stopped at {track['time'].max():%Y-%m-%d %H:%M}Z)")
    return out, len(newer), f"IBTrACS ACTIVE + {agency} best track (ATCF b-deck via UCAR RAL), {len(newer)} newer fix(es)"


def load_active_track(sid=None, csv_path=None, df=None, fresher=True):
    """Return (track_df, sid, name) for one active storm from IBTrACS ACTIVE, extended with newer
    JTWC/NHC best-track fixes when fresher=True. track_df.attrs['source'] says where fixes came from."""
    if df is None:
        df = load_active_storms(csv_path)
    if sid is None:
        sid = df.sort_values('time').iloc[-1]['SID']
        print(f"• Active storms: {', '.join(sorted(df['SID'].unique()))} -> using most recent {sid}")
    track = df[df['SID'] == sid].sort_values('time').reset_index(drop=True)
    if track.empty:
        raise SystemExit(f"SID {sid} not found among the active storms loaded.")
    name = str(track['NAME'].iloc[-1])
    atcf = None
    if 'USA_ATCF_ID' in track.columns:
        ids = track['USA_ATCF_ID'].dropna().astype(str).str.strip()
        ids = ids[ids != '']
        atcf = ids.iloc[-1] if len(ids) else None
    track = track[['time', 'LAT', 'LON', 'USA_WIND', 'BASIN']].copy()
    source = 'IBTrACS ACTIVE'
    if fresher:
        track, _, source = extend_with_bdeck(track, atcf)
    track.attrs['source'] = source
    track.attrs['atcf_id'] = atcf
    return track, sid, name


def is_over(track, now=None, max_age_h=ACTIVE_MAX_AGE_H):
    """True when the JTWC/NHC best track was read and its newest fix is older than max_age_h:
    the agencies have stopped tracking it, even if IBTrACS ACTIVE still lists it.
    Without a best track (download failed) the storm is kept, since IBTrACS alone can lag 2 days."""
    last = track.attrs.get('bdeck_last')
    if last is None:
        return False
    now = now or pd.Timestamp.now(tz='UTC').tz_localize(None)
    return (now - max(last, track['time'].max())) > pd.Timedelta(hours=max_age_h)


def _atcf_basin(code, lat, lon):
    """ATCF basin letters -> IBTrACS basin code used by the models and the map."""
    if code == 'IO':
        return 'NI'
    if code == 'SH':
        return 'SI' if 25.0 <= (lon % 360.0) < 135.0 else 'SP'
    return {'WP': 'WP', 'AL': 'NA', 'EP': 'EP', 'CP': 'EP'}.get(code, 'OTHER')


def discover_bdeck_storms(known_atcf=(), basins=None, max_age_h=ACTIVE_MAX_AGE_H, invests=True, now=None):
    """Storms the JTWC / NHC are tracking right now that IBTrACS ACTIVE does not list yet
    (new storms, and with invests=True the 90-99 'invest' disturbances being watched).
    Returns a list of (track_df, sid, name). Any network problem just returns what was found."""
    import re
    now = now or pd.Timestamp.now(tz='UTC').tz_localize(None)
    known = {str(a).upper() for a in known_atcf if a}
    found = []
    # Southern-hemisphere seasons run July-June and are filed under the following year
    for year in sorted({now.year, now.year + 1}):
        try:
            listing = http_get(BDECK_DIR_URL.format(year=year), retries=2).decode('utf-8', 'replace')
        except Exception as e:
            print(f"  [!] Could not list JTWC/NHC best tracks for {year} ({e})")
            continue
        wanted = []
        for fname, num in sorted(set(re.findall(r'href="(b(?:io|sh|wp|al|ep|cp)(\d\d)\d{4}\.dat)"', listing))):
            atcf = f"{fname[1:3].upper()}{num}{year}"
            if atcf in known or int(num) >= 80 and (not invests or int(num) < 90):
                continue
            wanted.append((fname, num, atcf))

        def fetch(item):
            try:
                return item, parse_bdeck(http_get(BDECK_DIR_URL.format(year=year) + item[0], retries=2).decode('utf-8', 'replace'))
            except Exception:
                return item, None
        # Why threads: ~150 small files a year; fetching them one by one would take minutes
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as pool:
            fetched = list(pool.map(fetch, wanted))
        for (fname, num, atcf), bd in fetched:
            if bd is None or bd.empty or now - bd['time'].max() > pd.Timedelta(hours=max_age_h):
                continue
            last = bd.iloc[-1]
            basin = _atcf_basin(atcf[:2], last['LAT'], last['LON'])
            if basins is not None and basin not in basins:
                continue
            bd['BASIN'] = basin
            invest = int(num) >= 90
            suffix = {'IO': 'B' if last['LON'] >= 78 else 'A', 'SH': 'S', 'WP': 'W', 'AL': 'L', 'EP': 'E', 'CP': 'C'}[atcf[:2]]
            name = f"Invest {num}{suffix}" if invest else (bd.attrs.get('name') or atcf).title()
            agency = 'NHC' if atcf[:2] in ('AL', 'EP', 'CP') else 'JTWC'
            track = bd[['time', 'LAT', 'LON', 'USA_WIND', 'BASIN']].reset_index(drop=True)
            track.attrs.update(source=f"{agency} best track (ATCF b-deck via UCAR RAL); not in IBTrACS ACTIVE yet"
                               + ("; invest = disturbance being watched, not yet a cyclone" if invest else ""),
                               atcf_id=atcf, bdeck_last=bd['time'].max(), invest=invest)
            print(f"  + {name} ({atcf}) from the {agency} best track, latest {bd['time'].max():%Y-%m-%d %H:%M}Z")
            found.append((track, f"ATCF_{atcf}", name))
    return found


def build_history_row(track):
    """Same 18 history features as phase6a / phase10, for the latest fix of the track."""
    cur = track.iloc[-1]
    t = cur['time']
    lookup = track.set_index('time')[['LAT', 'LON', 'USA_WIND']].to_dict('index')
    row = {
        'LAT': float(cur['LAT']), 'LON': float(cur['LON']),
        'hour_sin': np.sin(2 * np.pi * t.hour / 24.0), 'hour_cos': np.cos(2 * np.pi * t.hour / 24.0),
        'doy_sin': np.sin(2 * np.pi * t.dayofyear / 365.25), 'doy_cos': np.cos(2 * np.pi * t.dayofyear / 365.25),
        # Training only had NI (north) and SI (south), so is_si effectively means "southern
        # hemisphere"; the other southern basins (SP, SA) are mapped to 1 for the same reason
        # (Phase 11 scored those basins with this same rule).
        'is_si': float(cur['BASIN'] == 'SI' or (cur['BASIN'] not in TRAINED_BASINS and cur['LAT'] < 0)),
        'current_usa_wind': float(cur['USA_WIND']) if pd.notna(cur['USA_WIND']) else np.nan,
        # Why: training measured age from the first available fix, so do the same here
        'storm_age_hours': (t - track['time'].min()).total_seconds() / 3600.0,
    }
    for h in [6, 12, 24]:
        p = lookup.get(t - pd.Timedelta(hours=h))
        if p is not None:
            dn, de = latlon_to_displacement_km(p['LAT'], p['LON'], row['LAT'], row['LON'])
            dw = row['current_usa_wind'] - p['USA_WIND'] if pd.notna(p['USA_WIND']) else np.nan
        else:
            dn = de = dw = np.nan
        row[f'disp_north_prev{h}h'], row[f'disp_east_prev{h}h'], row[f'delta_wind_prev{h}h'] = dn, de, dw
    return row


# =============================================================================
# 2. GFS FIELDS -> 15 ERA5-STYLE FEATURES
# =============================================================================
def pick_gfs_cycle(valid_time):
    """Latest GFS cycle at or before valid_time whose 0.25 deg file exists; returns (cycle, fhour)."""
    base = valid_time.floor('6h')
    for back in range(0, 5):
        cyc = base - pd.Timedelta(hours=6 * back)
        fh = int((valid_time - cyc).total_seconds() // 3600)
        key = f"gfs.{cyc:%Y%m%d}/{cyc:%H}/atmos/gfs.t{cyc:%H}z.pgrb2.0p25.f{fh:03d}"
        try:
            http_get(f"{GFS_BUCKET}/{key}.idx", byte_range=(0, 100))
            return cyc, fh, key
        except RuntimeError:
            continue
    raise RuntimeError(f"No GFS cycle found for {valid_time}")


_GFS_CACHE = {}


def fetch_gfs_era5_like(valid_time, lat_c, lon_c):
    """Build a (69, 80, 80) array laid out like SETCD ERA5_data.npy (north-up, 0.25 deg)."""
    import xarray as xr
    cyc, fh, key = pick_gfs_cycle(valid_time)
    print(f"• GFS cycle {cyc:%Y-%m-%d %H}Z, +{fh} h  ({key})")
    idx_lines = http_get(f"{GFS_BUCKET}/{key}.idx").decode().strip().split('\n')
    entries = []
    for i, line in enumerate(idx_lines):
        parts = line.split(':')
        start = int(parts[1])
        end = int(idx_lines[i + 1].split(':')[1]) - 1 if i + 1 < len(idx_lines) else None
        entries.append((parts[3], parts[4], start, end))

    # Target grid: 80x80 at 0.25 deg, centre between cells 39 and 40 (as SETCD), rows north->south
    offs = (39.5 - np.arange(80)) * 0.25
    tgt_lat = lat_c + offs                 # row 0 = northernmost
    tgt_lon = lon_c - offs                 # col 0 = westernmost
    era = np.full((69, 80, 80), np.nan, dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        for (var, level, start, end) in entries:
            ch = GFS_TO_ERA5_CHANNEL.get((var, level))
            if ch is None:
                continue
            ck = (key, var, level)
            if ck not in _GFS_CACHE:
                # Why cache: each message is a global field, so storms at the same time share it
                path = os.path.join(tmp, f"{var}_{level.replace(' ', '_')}.grib2")
                with open(path, 'wb') as f:
                    f.write(http_get(f"{GFS_BUCKET}/{key}", byte_range=(start, end)))
                ds = xr.open_dataset(path, engine='cfgrib', backend_kwargs={'indexpath': ''})
                _GFS_CACHE[ck] = ds[list(ds.data_vars)[0]].load()
                ds.close()
            da = _GFS_CACHE[ck]
            # GFS: latitude 90 -> -90, longitude 0 -> 359.75; sample the nearest grid points
            field = da.sel(latitude=xr.DataArray(tgt_lat, dims='y'),
                           longitude=xr.DataArray(tgt_lon % 360.0, dims='x'), method='nearest').values
            era[ch] = field.astype(np.float32)
    missing = [k for k, ch in GFS_TO_ERA5_CHANNEL.items() if np.isnan(era[ch]).all()]
    if missing:
        raise RuntimeError(f"GFS fields not found: {missing}")
    return era, f"{cyc:%Y-%m-%d %H}Z+{fh:03d}h"


# =============================================================================
# 3. LIVE IR (GMGSI) -> 96x96 CROP
# =============================================================================
def gmgsi_counts_to_kelvin(c):
    """Standard McIDAS 8-bit IR mapping (assumed for GMGSI LW; verify against a known scene).
    Counts <= 176: T = 330 - c/2 ; counts > 176: T = 418 - c. Count 0 = no data."""
    c = c.astype(np.float32)
    t = np.where(c <= 176, 330.0 - c / 2.0, 418.0 - c)
    t[c <= 0] = np.nan
    return t


_GMGSI_CACHE = {}


def fetch_gmgsi_ir_crop(valid_time, lat_c, lon_c):
    import xarray as xr
    prefix = f"GMGSI_LW/{valid_time:%Y/%m/%d/%H}/"
    listing = http_get(f"{GMGSI_BUCKET}/?list-type=2&prefix={prefix}").decode()
    ns = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}
    keys = [e.text for e in ET.fromstring(listing).findall('.//s3:Key', ns)]
    if not keys:
        raise RuntimeError(f"No GMGSI IR file for {valid_time:%Y-%m-%d %H}Z")
    key = sorted(keys)[0]
    print(f"• GMGSI IR: {key}")
    if key not in _GMGSI_CACHE:
        # Why cache: one ~7 MB global image serves every storm at the same hour
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'gmgsi.nc')
            with open(path, 'wb') as f:
                f.write(http_get(f"{GMGSI_BUCKET}/{key}"))
            ds = xr.open_dataset(path)
            _GMGSI_CACHE[key] = (ds['lat'].values[:, 0], ds['lon'].values[0, :], ds['data'].values[0])
            ds.close()
    lat1d, lon1d, counts = _GMGSI_CACHE[key]   # lat descending

    # Rebuild the GridSat-style 286x286 box at 0.07 deg (north-up), then area-average to 96x96
    offs = (142.5 - np.arange(286)) * 0.07
    tgt_lat = lat_c + offs
    tgt_lon = ((lon_c - offs) + 180.0) % 360.0 - 180.0
    i_idx = np.abs(lat1d[:, None] - tgt_lat[None, :]).argmin(axis=0)
    j_idx = np.abs(((lon1d[:, None] - tgt_lon[None, :]) + 180.0) % 360.0 - 180.0).argmin(axis=0)
    raw = gmgsi_counts_to_kelvin(counts[np.ix_(i_idx, j_idx)])
    nan_frac = float(np.isnan(raw).mean())
    crop = area_average_2d(raw, IR_TARGET_SHAPE)
    if np.isnan(crop).any():
        crop[np.isnan(crop)] = np.nanmedian(crop)
    return crop.astype(np.float32), nan_frac, key


# =============================================================================
# 4. FROZEN MODELS
# =============================================================================
def run_models(row, ir_crop, ir_nan_frac, basin):
    X = pd.DataFrame([row])[ALL_FEATURES]
    deltas = json.load(open(os.path.join(FROZEN_DIR, "cqr_deltas.json")))
    out = {'forecast': {}}
    w0 = row['current_usa_wind']
    for h in HORIZONS:
        dn = joblib.load(os.path.join(FROZEN_DIR, f"forecast_m4_era5_disp_north_{h}h.joblib")).predict(X)[0]
        de = joblib.load(os.path.join(FROZEN_DIR, f"forecast_m4_era5_disp_east_{h}h.joblib")).predict(X)[0]
        plat, plon = displacement_to_latlon(row['LAT'], row['LON'], dn, de)
        q = [joblib.load(os.path.join(FROZEN_DIR, f"cqr_reg_delta_wind_{h}h_q{k}.joblib")).predict(X)[0]
             for k in ('10', '50', '90')]
        d = deltas[str(h)]['delta_wind'].get(basin, deltas[str(h)]['delta_wind']['ALL'])
        winds = np.sort([w0 + q[0] - d, w0 + q[1], w0 + q[2] + d]) if pd.notna(w0) else [np.nan] * 3
        # Approximate position uncertainty radius: same HEURISTIC as the dashboard (combines the
        # separate 80% north/east CQR intervals; not a calibrated 80% region)
        widths = []
        for targ in ('disp_north', 'disp_east'):
            lo = joblib.load(os.path.join(FROZEN_DIR, f"cqr_reg_{targ}_{h}h_q10.joblib")).predict(X)[0]
            hi = joblib.load(os.path.join(FROZEN_DIR, f"cqr_reg_{targ}_{h}h_q90.joblib")).predict(X)[0]
            dd = deltas[str(h)][targ].get(basin, deltas[str(h)][targ]['ALL'])
            widths.append((hi + dd) - (lo - dd))
        radius_km = max(10.0, 0.5 * float(np.hypot(*widths)) / np.sqrt(2.0))
        out['forecast'][f'+{h}h'] = {
            'lat': round(float(plat), 3), 'lon': round(float(plon), 3), 'approx_radius_km': round(radius_km, 1),
            'wind_q10_kt': round(float(max(winds[0], 0)), 1), 'wind_q50_kt': round(float(max(winds[1], 0)), 1),
            'wind_q90_kt': round(float(max(winds[2], 0)), 1),
        }

    clf = joblib.load(os.path.join(FROZEN_DIR, "ri_classifier_full_clean.joblib"))
    iso = joblib.load(os.path.join(FROZEN_DIR, "ri_isotonic_calibrator_clean.joblib"))
    t1 = json.load(open(os.path.join(FROZEN_DIR, "alert_thresholds.json")))['t1_clean']
    p_ri = float(np.clip(iso.predict(clf.predict_proba(X)[:, 1]), 0, 1)[0])
    l1 = p_ri >= t1
    q90_24 = out['forecast']['+24h']['wind_q90_kt']
    l2 = bool(pd.notna(q90_24) and q90_24 >= 64.0)
    out['ri_probability'] = round(p_ri, 4)
    out['alert_level'] = ("L3 Urgent" if (l1 and l2) else "L2 Warning" if l2 else "L1 Watch" if l1
                          else ("No Data" if pd.isna(w0) else "None"))

    # Life-cycle phase: corrected refit (outputs/frozen_v2) if present, else the frozen model
    ir_stats = {
        'ir_stat_min': float(ir_crop.min()), 'ir_stat_center_mean': float(ir_crop[36:60, 36:60].mean()),
        'ir_stat_frac_lt_220': float((ir_crop < 220).mean()), 'ir_stat_frac_lt_240': float((ir_crop < 240).mean()),
        'ir_stat_center_frac_lt_220': float((ir_crop[24:72, 24:72] < 220).mean()),
        'ir_stat_center_frac_lt_240': float((ir_crop[24:72, 24:72] < 240).mean()),
        'ir_stat_std': float(ir_crop.std()),
    }
    v2 = os.path.join(OUTPUTS_DIR, "frozen_v2", "phase_classifier_m4_full.joblib")
    phase_path = v2 if os.path.exists(v2) else os.path.join(FROZEN_DIR, "phase_classifier_m4_full.joblib")
    Xp = pd.DataFrame([{**row, **ir_stats}])[ALL_FEATURES + list(ir_stats)]
    phase_idx = int(joblib.load(phase_path).predict(Xp)[0])
    out['phase'] = ['formation', 'developing', 'mature', 'decaying'][phase_idx]
    out['phase_model'] = os.path.relpath(phase_path, PROJECT_ROOT)

    # Satellite intensity (optional: needs torch + phase7c)
    try:
        out['satellite_intensity'] = run_satellite_intensity(row, ir_crop)
        if ir_nan_frac > 0.05:
            out['satellite_intensity']['warning'] = f"IR crop {ir_nan_frac:.0%} missing (training used <= 5%)"
    except ImportError as e:
        out['satellite_intensity'] = {'skipped': f"intensity models need torch + phase7c dependencies ({e})"}
    return out


# Live correction for the satellite estimate (see calibrate_satellite_intensity.py). Why: live,
# the Fusion model's weather features come from GFS, which draws storms much stronger than the
# ERA5 it was trained on, so the raw Fusion wind runs ~+4-5 kt high (57 kt for a 35 kt AKVAN).
# The frozen models are unchanged; this is a 3-input linear fix fitted on 2023+ storms.
CALIBRATION_PATH = os.path.join(OUTPUTS_DIR, "calibration", "satellite_intensity_calibration.json")
_SI_MODELS = {}


def run_satellite_intensity(row, ir_crop, raw_only=False):
    """Frozen Fusion / CNN ensembles on one 96x96 IR crop + the 15 weather features in row.
    Returns raw ensemble winds and, if the calibration file exists, the corrected estimate."""
    import torch
    from phase7c_advanced_intensity import FusionIntensityModel, IntensityCNN
    if not _SI_MODELS:
        for name, cls, files in [('fusion', FusionIntensityModel, ['intensity_fusion_seed42.pt', 'intensity_fusion_seed1.pt', 'intensity_fusion_seed2.pt']),
                                 ('cnn', IntensityCNN, ['intensity_cnn_seed42.pt', 'intensity_cnn_seed1.pt', 'intensity_cnn_seed2.pt'])]:
            ms = []
            for fn in files:
                m = cls(dropout_rate=0.3)
                m.load_state_dict(torch.load(os.path.join(FROZEN_DIR, fn), map_location='cpu'))
                m.eval()
                ms.append(m)
            _SI_MODELS[name] = ms
    norm = pd.read_parquet(os.path.join(FROZEN_DIR, "ir_normalization.parquet"))
    x_ir = torch.from_numpy((ir_crop - float(norm['train_mean_k'].iloc[0])) / float(norm['train_std_k'].iloc[0]))[None, None]
    st = json.load(open(os.path.join(FROZEN_DIR, "era5_standardization.json")))
    e = np.array([(row[c] - st['mean'][c]) / st['std'][c] for c in ERA5_COLS], dtype=np.float32)
    x_e = torch.from_numpy(e)[None]
    preds = {}
    with torch.no_grad():
        preds['fusion_intensity_kt'] = round(float(np.mean([m(x_ir, x_e).item() for m in _SI_MODELS['fusion']]) * 100.0), 1)
        preds['cnn_intensity_kt'] = round(float(np.mean([m(x_ir).item() for m in _SI_MODELS['cnn']]) * 100.0), 1)
    if raw_only or not os.path.exists(CALIBRATION_PATH):
        return preds
    cal = json.load(open(CALIBRATION_PATH))
    vals = {'fusion_kt': preds['fusion_intensity_kt'],
            **{f'gfs_{c}': row.get(c) for c in ERA5_COLS}}
    x = [vals.get(k) for k in cal['inputs']]
    if any(v is None or pd.isna(v) for v in x):
        return preds
    w = max(cal['min_kt'], cal['intercept'] + float(np.dot(cal['coef'], x)))
    lo, hi = cal['range80_offsets_kt']
    preds['calibrated_intensity_kt'] = round(w, 1)
    preds['calibrated_range80_kt'] = [round(max(cal['min_kt'], w + lo), 1), round(w + hi, 1)]
    v = cal['validation']['all']
    preds['calibration_note'] = (f"Corrected for GFS-vs-ERA5 bias; checked on {cal['fitted_on']['storms']} Indian Ocean storms "
                                 f"{cal['fitted_on']['from'][:4]}-{cal['fitted_on']['to'][:4]}: typical error "
                                 f"{v['calibrated_cv']['mae_kt']:.0f} kt (uncorrected {v['raw_fusion']['mae_kt']:.0f} kt).")
    return preds


def process_storm(track, sid, name, track_source):
    """Fetch live inputs for the latest fix of one storm, run all models, save JSON + IR crop."""
    row = build_history_row(track)
    cur = track.iloc[-1]
    basin = cur['BASIN']
    print(f"• Storm {name} ({sid}) at {cur['time']:%Y-%m-%d %H:%M}Z: {row['LAT']:.2f}, {row['LON']:.2f}, "
          f"wind {row['current_usa_wind']} kt, {len(track)} fixes")

    era, gfs_label = fetch_gfs_era5_like(cur['time'], row['LAT'], row['LON'])
    feats = extract_era5_15_features(era, row['LAT'])
    row.update(feats)
    ir_crop, ir_nan_frac, ir_key = fetch_gmgsi_ir_crop(cur['time'], row['LAT'], row['LON'])
    print(f"• IR crop: min {np.nanmin(ir_crop):.1f} K, centre mean {ir_crop[36:60, 36:60].mean():.1f} K, raw missing {ir_nan_frac:.1%}")

    results = run_models(row, ir_crop, ir_nan_frac, basin)

    os.makedirs(LIVE_DIR, exist_ok=True)
    stem = f"{sid}_{cur['time']:%Y%m%d%H%M}"
    np.save(os.path.join(LIVE_DIR, f"{stem}_ir.npy"), ir_crop)
    record = {
        'storm': {'sid': sid, 'name': name, 'basin': basin, 'basin_name': BASIN_NAMES.get(basin, basin), 'time_utc': f"{cur['time']:%Y-%m-%d %H:%M}",
                  'lat': row['LAT'], 'lon': row['LON'], 'wind_kt': row['current_usa_wind'], 'n_fixes': int(len(track))},
        'sources': {'track': track_source, 'weather': f"GFS 0.25 {gfs_label}",
                    'ir': ir_key, 'ir_missing_frac': round(ir_nan_frac, 4)},
        'track': [{'time_utc': f"{r.time:%Y-%m-%d %H:%M}", 'lat': float(r.LAT), 'lon': float(r.LON),
                   'wind_kt': None if pd.isna(r.USA_WIND) else float(r.USA_WIND)} for r in track.itertuples()],
        'ir_crop_file': f"{stem}_ir.npy",
        'features': {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in row.items()},
        **results,
        'model_coverage': model_coverage(basin),
        'caveat': "Proof of concept: models were trained on ERA5 + GridSat, not GFS + GMGSI. Not for operational use.",
    }
    out_path = os.path.join(LIVE_DIR, f"{stem}.json")
    with open(out_path, 'w') as f:
        json.dump(record, f, indent=2, default=lambda o: None if pd.isna(o) else float(o))

    return record, out_path


# =============================================================================
# MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Run the frozen cyclone models on one live storm")
    ap.add_argument('--sid', help="IBTrACS SID of an active storm (default: most recent NI/SI storm)")
    ap.add_argument('--all-basins', action='store_true',
                    help="Allow storms outside the Indian Ocean (labelled with Phase 11 per-basin skill)")
    ap.add_argument('--ibtracs-csv', help="Local copy of ibtracs.ACTIVE.list.v04r01.csv (skips download)")
    ap.add_argument('--lat', type=float, help="Manual mode: storm latitude (deg N, negative = south)")
    ap.add_argument('--lon', type=float, help="Manual mode: storm longitude (deg E)")
    ap.add_argument('--time', help="Manual mode: fix time UTC, e.g. '2026-11-08 00:00'")
    ap.add_argument('--wind', type=float, help="Manual mode: current 1-min wind in kt (optional)")
    args = ap.parse_args()
    t0 = time.time()

    if args.lat is not None:
        if args.lon is None or args.time is None:
            ap.error("--lat needs --lon and --time")
        t = pd.Timestamp(args.time)
        track = pd.DataFrame([{'time': t, 'LAT': args.lat, 'LON': args.lon,
                               'USA_WIND': args.wind if args.wind is not None else np.nan,
                               'BASIN': ('SI' if args.lat < 0 else 'NI') if 25 <= args.lon <= 135 else 'OTHER'}])
        sid, name = f"MANUAL_{args.lat:+.1f}_{args.lon:.1f}", "MANUAL"
        print("• Manual mode: no track history, so the 6/12/24 h history features are empty (NaN)")
    else:
        df = load_active_storms(args.ibtracs_csv, basins=None if (args.all_basins or args.sid) else TRAINED_BASINS)
        track, sid, name = load_active_track(args.sid, df=df)

    record, out_path = process_storm(track, sid, name, 'manual' if args.lat is not None else track.attrs.get('source', 'IBTrACS ACTIVE'))
    print("\n" + json.dumps({k: record[k] for k in ['storm', 'model_coverage', 'forecast', 'ri_probability', 'alert_level', 'satellite_intensity']}, indent=2, default=str))
    print(f"\n[x] Saved {out_path} in {time.time() - t0:.1f}s")


if __name__ == '__main__':
    main()
