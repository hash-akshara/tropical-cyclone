#!/usr/bin/env python3
"""
Live Cyclone Map (world)
========================
Runs the live pipeline (live_fetch_one_storm.process_storm) for EVERY active tropical cyclone
in the world and writes one self-contained web page:

    outputs/live/map.html   - open it in any browser (double-click, or `open` on macOS)
    outputs/live/latest.json - the same data as JSON, for a future web app / API

On the map:
  - each active storm at its latest fix, coloured by intensity category, with its past track
  - the +6 / +12 / +24 h forecast track inside a smooth 24 h uncertainty cone (landfall_impact.py)
  - landfall impact: forecast landfall time and place, and the districts / states and cities inside
    the cone, coloured by how soon the cone reaches them (details in the storm's panel)
  - the live infrared cloud image of the whole world (GMGSI, 60S-60N), like a satellite layer
  - the models were trained only on North / South Indian Ocean storms; every other basin was
    scored on its past storms in Phase 11 (outputs/cross_basin/basin_skill.json). A storm's panel
    shows that basin's measured skill, and basins where skill is clearly lower than in the Indian
    Ocean (or too few past storms to test) are drawn with a dashed amber ring
  - tap/click a storm for its details: wind, satellite intensity estimate, life-cycle phase,
    forecast table with 80% wind ranges, rapid-intensification probability and alert level

Not yet included (see roadmap): formation (genesis) risk areas, 48-120 h forecasts, and a
faster storm-position feed for storms that IBTrACS ACTIVE has not listed yet (known storms get
newer fixes from the JTWC / NHC best track).

Usage:
    python live_map.py                       # all active storms, whole world
    python live_map.py --indian-only         # only the trained NI/SI basins
    python live_map.py --ibtracs-csv FILE    # use a local IBTrACS ACTIVE csv
"""

import os
os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib_cache'
import io
import json
import time
import base64
import argparse
import traceback

import numpy as np
import pandas as pd

import live_fetch_one_storm as live
try:
    import landfall_impact
except ImportError:
    landfall_impact = None

LIVE_DIR = live.LIVE_DIR


def ir_to_png_b64(ir_k, overlay):
    """Render a 96x96 IR crop (K) as a PNG. overlay=True: white clouds on transparent
    background for the map; False: colour-enhanced thumbnail for the details panel."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    turbo = matplotlib.colormaps['turbo']
    t = np.clip(ir_k, 190.0, 300.0)
    if overlay:
        # Cold cloud tops bright and opaque, warm clear sky transparent
        v = (300.0 - t) / 110.0
        rgba = np.zeros(t.shape + (4,), dtype=np.float32)
        rgba[..., :3] = 0.55 + 0.45 * v[..., None]
        rgba[..., 3] = np.clip((295.0 - t) / 70.0, 0.0, 0.9)
        cold = t < 220.0                                   # deep convection tinted
        rgba[cold, :3] = turbo(np.clip((220.0 - t[cold]) / 30.0, 0, 1) * 0.35 + 0.65)[:, :3]
    else:
        rgba = turbo((300.0 - t) / 110.0)
    buf = io.BytesIO()
    plt.imsave(buf, rgba, format='png')
    return base64.b64encode(buf.getvalue()).decode()


WORLD_BOUNDS = (-60.0, 60.0, -180.0, 180.0)       # lat_min, lat_max, lon_min, lon_max
INDIAN_BOUNDS = (-45.0, 35.0, 25.0, 125.0)
LAND_GEOJSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "basemap_world_countries_50m.geojson")


def latest_gmgsi_key(max_hours_back=8):
    """Most recent hourly GMGSI IR mosaic on NOAA's public bucket."""
    import xml.etree.ElementTree as ET
    ns = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}
    now = pd.Timestamp.now(tz='UTC').tz_localize(None).floor('h')
    for back in range(max_hours_back + 1):
        t = now - pd.Timedelta(hours=back)
        listing = live.http_get(f"{live.GMGSI_BUCKET}/?list-type=2&prefix=GMGSI_LW/{t:%Y/%m/%d/%H}/").decode()
        keys = [e.text for e in ET.fromstring(listing).findall('.//s3:Key', ns)]
        if keys:
            return sorted(keys)[-1], t
    raise RuntimeError("No recent GMGSI IR mosaic found")


def basin_ir_overlay(bounds=WORLD_BOUNDS, width=2400):
    """Live IR cloud image over `bounds`, resampled to Web-Mercator rows so it lines up on the map."""
    import tempfile
    import xarray as xr
    key, t = latest_gmgsi_key()
    print(f"• Cloud layer: {key}")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'gmgsi.nc')
        with open(path, 'wb') as f:
            f.write(live.http_get(f"{live.GMGSI_BUCKET}/{key}"))
        ds = xr.open_dataset(path)
        lat1d, lon1d, counts = ds['lat'].values[:, 0], ds['lon'].values[0, :], ds['data'].values[0]
        ds.close()
    lat_min, lat_max, lon_min, lon_max = bounds
    merc = lambda la: np.log(np.tan(np.pi / 4 + np.radians(la) / 2))
    y_top, y_bot = merc(lat_max), merc(lat_min)
    height = int(round(width * (y_top - y_bot) / np.radians(lon_max - lon_min)))
    ys = np.linspace(y_top, y_bot, height)
    lats = np.degrees(2 * np.arctan(np.exp(ys)) - np.pi / 2)        # row centres, north -> south
    lons = np.linspace(lon_min, lon_max, width)
    i_idx = np.abs(lat1d[:, None] - lats[None, :]).argmin(axis=0)
    j_idx = np.abs(((lon1d[:, None] - lons[None, :]) + 180.0) % 360.0 - 180.0).argmin(axis=0)
    ir = live.gmgsi_counts_to_kelvin(counts[np.ix_(i_idx, j_idx)])
    ir = np.where(np.isnan(ir), 300.0, ir)
    return {'png': ir_to_png_b64(ir, overlay=True), 'time_utc': f"{t:%Y-%m-%d %H:00}",
            'bounds': [[lat_min, lon_min], [lat_max, lon_max]]}


def clean(o):
    """Make a record JSON-safe: NaN -> None, numpy scalars -> Python numbers."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def add_forecast_times(record):
    """Valid time (UTC) of each forecast point, for the map labels."""
    t0 = pd.Timestamp(record['storm']['time_utc'])
    for h, f in (record.get('forecast') or {}).items():
        f['time_utc'] = f"{t0 + pd.Timedelta(hours=int(h.strip('+h'))):%Y-%m-%d %H:%M}"


def category(w):
    if w is None or pd.isna(w):
        return "Unrated", "#90a4ae"
    for lim, lab, col in [(34, "Tropical depression", "#4fc3f7"), (64, "Tropical storm", "#66bb6a"),
                          (83, "Category 1", "#ffee58"), (96, "Category 2", "#ffa726"),
                          (113, "Category 3", "#ef5350"), (137, "Category 4", "#ec407a")]:
        if w < lim:
            return lab, col
    return "Category 5", "#ab47bc"


def build_map_html(storms, generated_utc, basin_ir=None, land_geojson=None):
    # Why: escape '</' so text inside the data can never close the <script> tag
    data_json = json.dumps(clean(storms), default=str).replace('</', '<\\/')
    basin_json = json.dumps(basin_ir).replace('</', '<\\/')
    land_json = land_geojson or 'null'
    impact_css = landfall_impact.IMPACT_CSS if landfall_impact else ""
    impact_js = (
        landfall_impact.IMPACT_JS
        if landfall_impact
        else "function impactPanel() { return ''; } function drawImpact() {} function drawForecastPoint() {} function whenLocal(u) { return u ? u + ' UTC' : ''; }"
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Live Cyclone Map</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body {{ margin:0; height:100%; background:#0b0f14; font-family:-apple-system,Segoe UI,Roboto,sans-serif; }}
  #map {{ position:absolute; inset:0; background:#0e1a26; }}
  #panel {{ position:absolute; top:12px; right:12px; width:340px; max-height:calc(100% - 24px); overflow:auto;
           background:rgba(18,24,32,.94); color:#e6edf3; border-radius:12px; padding:16px; z-index:1000;
           box-shadow:0 8px 24px rgba(0,0,0,.4); display:none; }}
  #panel h2 {{ margin:0 0 4px; font-size:20px; }}
  #panel .sub {{ color:#9aa7b4; font-size:13px; margin-bottom:12px; }}
  #panel table {{ width:100%; border-collapse:collapse; font-size:13px; margin:8px 0; }}
  #panel td, #panel th {{ padding:4px 6px; border-bottom:1px solid #263241; text-align:left; }}
  #panel .row {{ display:flex; justify-content:space-between; font-size:14px; padding:3px 0; }}
  #panel .k {{ color:#9aa7b4; }}
  #panel img {{ width:100%; border-radius:8px; image-rendering:pixelated; margin-top:8px; }}
  #panel .close {{ float:right; cursor:pointer; color:#9aa7b4; font-size:18px; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:6px; font-weight:600; font-size:12px; }}
  #header {{ position:absolute; top:12px; left:56px; z-index:1000; color:#e6edf3; background:rgba(18,24,32,.85);
            padding:8px 12px; border-radius:10px; font-size:13px; }}
  #header b {{ font-size:15px; }}
  .cname {{ color:#c9d3dc; font-size:11px; letter-spacing:.06em; text-transform:uppercase; text-align:center; white-space:nowrap;
            text-shadow:0 0 3px #0b0f14, 0 0 6px #0b0f14; pointer-events:none; }}
  #jump {{ display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; max-width:420px; }}
  #jump button {{ font:inherit; font-size:12px; color:#e6edf3; background:#263241; border:1px solid #3a4a5c; border-radius:999px; padding:3px 10px; cursor:pointer; }}
  #jump button:hover {{ border-color:#c4a46e; }}
  #jump button.alt {{ background:transparent; color:#9aa7b4; }}
  .note {{ color:#9aa7b4; font-size:11px; margin-top:10px; }}
  .legend {{ color:#9aa7b4; font-size:11px; margin-top:4px; }}
  .dot {{ display:inline-block; width:9px; height:9px; border-radius:50%; border:2px solid #fff; vertical-align:middle; }}
  .dot.flagged {{ border:2px dashed #ffca28; }}
  .warn {{ background:#4e3b00; color:#ffe082; border-radius:8px; padding:8px 10px; font-size:12px; margin:8px 0; }}
  .info {{ background:#0d3349; color:#b3e5fc; border-radius:8px; padding:8px 10px; font-size:12px; margin:8px 0; }}
{impact_css}
  @media (max-width:600px) {{ #panel {{ left:8px; right:8px; width:auto; top:auto; bottom:8px; max-height:60%; }} }}
</style></head>
<body>
<div id="map"></div>
<div id="header"><a href="index.html" style="color:#c4a46e;font-size:12px;text-decoration:none">← About this project</a><br><b>Live Tropical Cyclones</b><br><span id="hdr"></span>
  <div class="legend"><span class="dot"></span> Trained here, or tested with similar skill &nbsp;
  <span class="dot flagged"></span> Tested, lower skill (or too few past storms)</div>
  <div id="jump"></div></div>
<div id="panel"></div>
<script>
const STORMS = {data_json};
const GENERATED = "{generated_utc}";
const BASIN_IR = {basin_json};
const LAND = {land_json};
const map = L.map('map', {{ worldCopyJump:true, minZoom:2, zoomSnap:0.5 }}).setView([10, 80], 2);
// Why: the built-in outline map is embedded in the page, so the map is never blank even if
// online tile servers are slow, blocked, or refuse pages opened from a file.
const outline = L.layerGroup();
// Why: draw the land and clouds three times (shifted by 360 deg) so panning past the dateline never shows an empty world
const SHIFTS = [-360, 0, 360];
if (LAND) for (const dx of SHIFTS) L.geoJSON(LAND, {{ style: {{ color:'#4a5a6e', weight:0.8, fillColor:'#1f2a36', fillOpacity:1 }}, interactive:false,
  coordsToLatLng: c => L.latLng(c[1], c[0] + dx) }}).addTo(outline);
// (the outline map is the offline fallback; the default map below is CARTO with place names)
// Country names, from the same embedded outline map (bigger countries first; small ones appear as you zoom in)
const names = L.layerGroup().addTo(map);
const labels = [];
if (LAND) for (const f of LAND.features) {{
  const nm = f.properties && f.properties.name; if (!nm) continue;
  const polys = f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.type === 'MultiPolygon' ? f.geometry.coordinates : [];
  let best = null, total = 0;
  for (const poly of polys) {{
    const ring = poly[0]; let a = 0, cx = 0, cy = 0;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {{
      const c = ring[j][0] * ring[i][1] - ring[i][0] * ring[j][1];
      a += c; cx += (ring[j][0] + ring[i][0]) * c; cy += (ring[j][1] + ring[i][1]) * c;
    }}
    a /= 2; if (!a) continue; total += Math.abs(a);
    if (!best || Math.abs(a) > best.a) best = {{ a: Math.abs(a), lon: cx / (6 * a), lat: cy / (6 * a) }};
  }}
  if (best) for (const dx of SHIFTS) labels.push({{ nm, area: total, ll: [best.lat, best.lon + dx] }});
}}
function drawNames() {{
  names.clearLayers();
  const z = map.getZoom(), minArea = z < 3 ? 150 : z < 3.5 ? 40 : z < 4 ? 15 : z < 5 ? 4 : 0.4;
  for (const l of labels) if (l.area >= minArea)
    L.marker(l.ll, {{ interactive:false, keyboard:false, icon: L.divIcon({{ className:'cname', html: esc(l.nm), iconSize:[140,16], iconAnchor:[70,8] }}) }}).addTo(names);
}}
map.on('zoomend', drawNames);
const esriDark = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{ attribution:'Esri', maxZoom:16 }});
const esriSat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{ attribution:'Esri, Maxar, Earthstar Geographics', maxZoom:16 }});
const day = (STORMS.length ? STORMS[0].storm.time_utc.slice(0,10) : GENERATED.slice(0,10));
const trueColor = L.tileLayer('https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_SNPP_CorrectedReflectance_TrueColor/default/' + day + '/GoogleMapsCompatible_Level9/{{z}}/{{y}}/{{x}}.jpg',
  {{ attribution:'NASA GIBS', maxZoom:9 }});
// Default map: Esri dark grey base + Esri city/town names (more appear as you zoom in), plus the
// country names above. Esri tiles need no API key, so they also load in a page opened from a file
// (CARTO now answers such pages with "API key required" tiles).
// The city names sit in their own pane above the cloud image and below the storm markers.
map.createPane('labels'); map.getPane('labels').style.zIndex = 450; map.getPane('labels').style.pointerEvents = 'none';
const baseMap = esriDark;
const placeNames = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{ pane:'labels', maxZoom:16 }});
baseMap.addTo(map); placeNames.addTo(map);
// Why: if the online tiles can't load (offline, blocked), fall back to the built-in outline map
let tilesLoaded = 0; baseMap.on('tileload', () => tilesLoaded++);
setTimeout(() => {{
  if (tilesLoaded || !map.hasLayer(baseMap)) return;
  map.removeLayer(baseMap); map.removeLayer(placeNames); outline.addTo(map);
}}, 8000);
const clouds = L.layerGroup().addTo(map);
if (BASIN_IR) {{
  const [[s0, w0], [n0, e0]] = BASIN_IR.bounds, url = 'data:image/png;base64,' + BASIN_IR.png;
  const shifts = (e0 - w0) >= 359 ? SHIFTS : [0];
  for (const dx of shifts) L.imageOverlay(url, [[s0, w0 + dx], [n0, e0 + dx]], {{ opacity:.9, interactive:false }}).addTo(clouds);
}}
// Why: keep each track continuous across the dateline (e.g. 179E -> -179E) instead of a line around the world
function unwrap(pts, anchorEnd=false) {{
  if (anchorEnd) return unwrap([...pts].reverse()).reverse();   // keep the latest fix in -180..180
  const out = [];
  for (const [la, lo] of pts) {{
    let l = lo;
    if (out.length) {{ const prev = out[out.length-1][1]; while (l - prev > 180) l -= 360; while (prev - l > 180) l += 360; }}
    out.push([la, l]);
  }}
  return out;
}}
const layerCtl = L.control.layers(
  {{ 'Dark map (Esri)': esriDark, 'Outline map (offline)': outline,
     'Satellite imagery (Esri)': esriSat, 'Satellite true colour (NASA, daily)': trueColor }},
  {{ 'Country names': names, 'City and town names': placeNames, 'Live infrared clouds': clouds }}, {{ position:'bottomleft', collapsed:true }}).addTo(map);
const latest = STORMS.map(s => s.storm.time_utc).sort().pop();
document.getElementById('hdr').textContent = (STORMS.length ? STORMS.length + ' active storm(s) · positions as of ' + latest + ' UTC' : 'No active storms')
  + (BASIN_IR ? ' · clouds ' + BASIN_IR.time_utc + ' UTC' : '');

const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));
const fmt = (v, d=0, u='') => (v === null || v === undefined || Number.isNaN(v)) ? '—' : Number(v).toFixed(d) + u;
const alertColour = {{ 'L3 Urgent':'#c62828', 'L2 Warning':'#ef6c00', 'L1 Watch':'#f9a825', 'None':'#2e7d32', 'No Data':'#546e7a' }};

function showPanel(s) {{
  const st = s.storm, p = document.getElementById('panel');
  const lat = st.lat >= 0 ? fmt(st.lat,2)+'°N' : fmt(-st.lat,2)+'°S';
  const lon = st.lon >= 0 ? fmt(st.lon,2)+'°E' : fmt(-st.lon,2)+'°W';
  const cov = s.model_coverage || {{}};
  let rows = '';
  for (const h of ['+6h','+12h','+24h']) {{
    const f = s.forecast[h];
    rows += `<tr><td>${{h}}</td><td>${{fmt(f.wind_q50_kt)}} kt</td><td>${{fmt(f.wind_q10_kt)}}–${{fmt(f.wind_q90_kt)}} kt</td><td>≈${{fmt(f.approx_radius_km)}} km</td></tr>`;
  }}
  const si = s.satellite_intensity || {{}};
  p.innerHTML = `<span class="close" onclick="this.parentNode.style.display='none'">✕</span>
    <h2>${{esc(st.name === 'UNNAMED' ? 'Unnamed storm' : st.name)}}</h2>
    <div class="sub">${{esc(st.sid)}} · ${{esc(st.basin_name || st.basin)}} · ${{esc(st.time_utc)}} UTC</div>
    ${{cov.status && cov.status !== 'trained' ? `<div class="${{cov.status === 'tested' ? 'info' : 'warn'}}">${{cov.status === 'tested' ? 'ℹ' : '⚠'}} ${{esc(cov.note)}}</div>` : ''}}
    <div class="row"><span class="k">Position</span><span>${{lat}}, ${{lon}}</span></div>
    <div class="row"><span class="k">Wind (agency)</span><span>${{fmt(st.wind_kt)}} kt · ${{esc(s.category)}}</span></div>
    <div class="row"><span class="k">Satellite estimate</span><span>${{si.calibrated_intensity_kt != null ? fmt(si.calibrated_intensity_kt,0) + ' kt <span class="k">(' + fmt(si.calibrated_range80_kt[0],0) + '–' + fmt(si.calibrated_range80_kt[1],0) + ')</span>' : fmt(si.fusion_intensity_kt,0) + ' kt (uncorrected)'}}</span></div>
    <div class="row"><span class="k">Life-cycle phase</span><span>${{esc(s.phase)}}</span></div>
    <div class="row"><span class="k">Rapid-intensification chance</span><span>${{fmt(s.ri_probability*100,1)}}%</span></div>
    <div class="row"><span class="k">Alert</span><span class="badge" style="background:${{alertColour[s.alert_level]||'#546e7a'}}">${{esc(s.alert_level)}}</span></div>
    <table><tr><th>Lead</th><th>Wind</th><th>80% range</th><th>Position ±</th></tr>${{rows}}</table>
    ${{impactPanel(s)}}
    ${{s.ir_thumb ? `<img src="data:image/png;base64,${{s.ir_thumb}}" alt="Infrared image around the storm">` : ''}}
    <div class="note">Infrared, 20°×20° around the centre (colder = higher cloud tops).<br>
    Sources: ${{esc(s.sources.track)}}, ${{esc(s.sources.weather)}}, NOAA GMGSI.<br>
    ${{si.calibration_note ? 'Satellite estimate: ' + esc(si.calibration_note) + ' Range in brackets holds the agency wind about 80% of the time.<br>' : ''}}
    Experimental: models trained on Indian Ocean ERA5 + GridSat history (skill elsewhere measured on past ERA5 + GridSat storms), not these live feeds. Not for operational use.</div>`;
  p.style.display = 'block';
}}

{impact_js}
const bounds = [], focus = [];
for (const s of STORMS) {{
  const st = s.storm;
  const status = (s.model_coverage || {{}}).status;
  // Why: flag basins where measured skill is clearly lower than in the Indian Ocean, or can't be measured
  const flagged = !['trained', 'tested'].includes(status);
  const flagText = status === 'tested_weaker' ? ' · lower skill here' : ' · not reliably tested here';
  const past = unwrap(s.track.map(t => [t.lat, t.lon]), true);
  const here = past[past.length-1];
  L.polyline(past, {{ color:'#cfd8dc', weight:2, opacity:.8 }}).addTo(map);
  const fc = unwrap([here, ...['+6h','+12h','+24h'].map(h => [s.forecast[h].lat, s.forecast[h].lon])]);
  const fcol = flagged ? '#ffca28' : '#ff8a65';
  // Why: with a cone (landfall_impact.py) the separate circles are replaced by the smooth 24 h cone
  if (s.impact && s.impact.cone && s.impact.cone.length) drawImpact(s, fcol);
  L.polyline(fc, {{ color:fcol, weight:2.5, dashArray:'6 6' }}).addTo(map);
  ['+6h','+12h','+24h'].forEach((h, i) => {{
    const f = s.forecast[h], pt = fc[i+1];
    const tip = `${{h}} (${{esc(whenLocal(f.time_utc || ''))}}): ${{fmt(f.wind_q50_kt)}} kt, 80% ${{fmt(f.wind_q10_kt)}}–${{fmt(f.wind_q90_kt)}} kt · ±${{fmt(f.approx_radius_km)}} km${{flagged ? flagText : ''}}`;
    if (s.impact && s.impact.cone && s.impact.cone.length) {{ drawForecastPoint(pt, h, f, fcol, s, tip); return; }}
    L.circle(pt, {{ radius:f.approx_radius_km*1000, color:fcol, weight:1, dashArray:'4 4', fillOpacity:.08 }}).addTo(map);
    L.circleMarker(pt, {{ radius:4, color:fcol, fillOpacity:1 }})
      .bindTooltip(`${{h}}: ${{fmt(f.wind_q50_kt)}} kt${{flagged ? flagText : ''}}`).on('click', () => showPanel(s)).addTo(map);
  }});
  if (s.ir_overlay && !BASIN_IR) {{
    const half = 143 * 0.07;
    L.imageOverlay('data:image/png;base64,' + s.ir_overlay, [[here[0]-half, here[1]-half], [here[0]+half, here[1]+half]], {{ opacity:.85 }}).addTo(clouds);
  }}
  const icon = L.divIcon({{ className:'', iconSize:[30,30], iconAnchor:[15,15],
    html:`<div style="width:30px;height:30px;border-radius:50%;background:${{s.colour}};border:3px ${{flagged ? 'dashed #ffca28' : 'solid #fff'}};box-shadow:0 0 12px ${{s.colour}};display:flex;align-items:center;justify-content:center;font-size:16px;cursor:pointer">🌀</div>` }});
  L.marker(here, {{ icon }}).bindTooltip(`${{esc(st.name)}} · ${{fmt(st.wind_kt)}} kt${{flagged ? flagText : ''}}`).on('click', () => showPanel(s)).addTo(map);
  bounds.push(...fc);
  const conePts = s.impact ? s.impact.cone.flat() : [];
  focus.push({{ name: st.name === 'UNNAMED' ? 'Unnamed storm' : st.name, wind: st.wind_kt, basin: st.basin,
               pts: [...past.slice(-4), ...fc, ...conePts] }});
}}
// Why: open zoomed in, not on the whole world. Indian Ocean storms first (the basins the models were
// trained on), otherwise the strongest storm; with no active storms, the Indian Ocean itself.
const INDIAN_VIEW = [[-38, 40], [28, 112]];
// The storm(s) plus about 1000-1300 km around them, so the nearby coast and its cities are in view
const zoomTo = pts => {{
  const la = pts.map(p => p[0]), lo = pts.map(p => p[1]);
  map.fitBounds([[Math.min(...la) - 9, Math.min(...lo) - 12], [Math.max(...la) + 9, Math.max(...lo) + 12]], {{ maxZoom:6 }});
}};
focus.sort((a, b) => (b.wind || 0) - (a.wind || 0));
const indian = focus.filter(f => f.basin === 'NI' || f.basin === 'SI');
if (indian.length) zoomTo(indian.flatMap(f => f.pts));
else if (focus.length) zoomTo(focus[0].pts);
else map.fitBounds(INDIAN_VIEW);
drawNames();
// Storm shortcuts in the header: jump to any storm, or out to the whole world
const jump = document.getElementById('jump');
focus.forEach(f => {{
  const b = document.createElement('button'); b.textContent = f.name + (f.wind ? ' ' + Math.round(f.wind) + ' kt' : '');
  b.onclick = () => zoomTo(f.pts); jump.appendChild(b);
}});
[['Indian Ocean', () => map.fitBounds(INDIAN_VIEW)], ['World', () => map.setView([10, 80], 2)]].forEach(([t, fn]) => {{
  const b = document.createElement('button'); b.textContent = t; b.className = 'alt'; b.onclick = fn; jump.appendChild(b);
}});
</script></body></html>"""


LANDING_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'landing', 'landing.html')


def build_landing_html(storms, generated_utc):
    """Animated landing page (landing/landing.html) that leads into map.html, with a live-storm line.
    Returns None if the landing page has not been built."""
    if not os.path.exists(LANDING_HTML):
        return None
    with open(LANDING_HTML, encoding='utf-8') as f:
        page = f.read()
    ordered = sorted(storms, key=lambda r: -(r['storm'].get('wind_kt') or 0))
    site = {
        'href': 'map.html',
        'short': 'Live map',
        'long': 'Open the live map',
        'closeH2': 'See every storm <em>active right now</em>.',
        'closeLede': 'The live map runs the same models on every active tropical cyclone, with forecast tracks, '
                     'uncertainty circles and the latest infrared clouds.',
        'live': {
            'n': len(storms),
            'asof': max((r['storm']['time_utc'] for r in storms), default=generated_utc),
            'storms': [{'name': ('Unnamed' if str(r['storm'].get('name', '')).upper() in ('UNNAMED', 'NOT_NAMED', '')
                                 else str(r['storm']['name']).title()),
                        'wind': r['storm'].get('wind_kt')} for r in ordered],
        },
    }
    site_json = json.dumps(clean(site), default=str).replace('</', '<\\/')
    return page.replace('/*__SITE__*/null', site_json, 1)


def main():
    ap = argparse.ArgumentParser(description="Build the live world cyclone map")
    ap.add_argument('--ibtracs-csv', help="Local copy of ibtracs.ACTIVE.list.v04r01.csv (skips download)")
    ap.add_argument('--indian-only', action='store_true',
                    help="Only North / South Indian Ocean storms and clouds (the basins the models were trained on)")
    ap.add_argument('--no-invests', action='store_true',
                    help="Leave out invests (disturbances the agencies are watching that are not cyclones yet)")
    ap.add_argument('--no-new-storms', action='store_true',
                    help="Only storms listed in IBTrACS ACTIVE (skip the JTWC / NHC best-track search)")
    args = ap.parse_args()
    t0 = time.time()

    try:
        df = live.load_active_storms(args.ibtracs_csv, basins=live.TRAINED_BASINS if args.indian_only else None)
        sids = sorted(df['SID'].unique())
    except (SystemExit, Exception) as e:
        # No active storms (or IBTrACS ACTIVE 404 when empty): fall back to JTWC/NHC best tracks + live clouds
        print(f"• IBTrACS ACTIVE unavailable/empty ({e}); checking JTWC/NHC best tracks")
        df, sids = None, []
    print(f"• {len(sids)} active storm(s): {', '.join(sids)}")
    if df is not None:
        other = sorted(df.loc[~df['BASIN'].isin(live.TRAINED_BASINS), 'SID'].unique())
        if other:
            print(f"  [!] {len(other)} outside the Indian Ocean (skill from Phase 11 shown on the map): {', '.join(other)}")

    # IBTrACS storms, brought up to date with the JTWC / NHC best track; storms the agencies
    # stopped tracking more than a day and a half ago are dropped (IBTrACS ACTIVE keeps them for days)
    todo, known_atcf = [], []
    for sid in sids:
        try:
            track, sid, name = live.load_active_track(sid, df=df)
        except Exception:
            print(f"  [!] Skipped {sid}:\n{traceback.format_exc()}")
            continue
        known_atcf.append(track.attrs.get('atcf_id'))
        if live.is_over(track):
            print(f"  - {name} ({sid}): last best-track fix {track['time'].max():%Y-%m-%d %H:%M}Z, "
                  f"no longer tracked, left off the map")
            continue
        todo.append((track, sid, name))
    # Storms (and invests) the agencies are tracking that IBTrACS ACTIVE has not listed yet
    if not args.no_new_storms:
        todo += live.discover_bdeck_storms(known_atcf, basins=live.TRAINED_BASINS if args.indian_only else None,
                                           invests=not args.no_invests)
    print(f"• {len(todo)} storm(s) on the map")

    storms = []
    for track, sid, name in todo:
        try:
            record, _ = live.process_storm(track, sid, name, track.attrs.get('source', 'IBTrACS ACTIVE'))
            record['storm']['invest'] = bool(track.attrs.get('invest'))
            ir = np.load(os.path.join(LIVE_DIR, record['ir_crop_file']))
            record['ir_overlay'] = ir_to_png_b64(ir, overlay=True)
            record['ir_thumb'] = ir_to_png_b64(ir, overlay=False)
            record['category'], record['colour'] = category(record['storm']['wind_kt'])
            add_forecast_times(record)
            if landfall_impact is not None:
                try:
                    record['impact'] = landfall_impact.compute_impact(record)
                except Exception:
                    # Why: the cone / impact layer is an extra; the storm still goes on the map without it
                    print(f"  [!] Landfall impact skipped for {sid}:\n{traceback.format_exc()}")
            if record.get('impact'):
                im = record['impact']
                lf = im['landfall']
                print(f"  - {name}: " + (f"landfall ~{lf['time_utc']}Z near {(lf.get('near') or {}).get('name', '?')}, "
                                         if lf else f"{im['status'].replace('_', ' ')}, ")
                      + f"{len(im['regions'])} district(s)/region(s) and {len(im['places'])} city(ies) in the 24 h cone")
            record.pop('features', None)
            storms.append(record)
        except Exception:
            # Why: one storm's missing data should not stop the map for the others
            print(f"  [!] Skipped {sid}:\n{traceback.format_exc()}")

    # Running accuracy record: log this run's forecasts and score earlier ones (see live_verify.py)
    accuracy = None
    try:
        import live_verify
        accuracy = live_verify.update(storms, todo)
    except Exception:
        print(f"  [!] Accuracy record skipped:\n{traceback.format_exc()}")

    try:
        basin_ir = basin_ir_overlay(INDIAN_BOUNDS, 1100) if args.indian_only else basin_ir_overlay()
    except Exception:
        print(f"  [!] Basin cloud layer skipped:\n{traceback.format_exc()}")
        basin_ir = None
    land = open(LAND_GEOJSON).read() if os.path.exists(LAND_GEOJSON) else None

    generated = pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M')
    os.makedirs(LIVE_DIR, exist_ok=True)
    with open(os.path.join(LIVE_DIR, 'latest.json'), 'w') as f:
        json.dump(clean({'generated_utc': generated,
                         'storms': [{k: v for k, v in s.items() if k not in ('ir_overlay', 'ir_thumb')} for s in storms]}),
                  f, indent=2, default=str)
    html_path = os.path.join(LIVE_DIR, 'map.html')
    with open(html_path, 'w') as f:
        f.write(build_map_html(storms, generated, basin_ir, land))
    if accuracy:
        try:
            live_verify.add_map_badge(html_path, accuracy)
        except Exception:
            print(f"  [!] Accuracy card not added to the map:\n{traceback.format_exc()}")
    landing = build_landing_html(storms, generated)
    if landing:
        with open(os.path.join(LIVE_DIR, 'index.html'), 'w', encoding='utf-8') as f:
            f.write(landing)
    print(f"\n[x] Map with {len(storms)} storm(s): {html_path}  ({time.time() - t0:.1f}s)")
    if landing:
        print("    Start page:    open outputs/live/index.html   (animated landing page -> live map)")
    print("    Open it with:  open outputs/live/map.html")


if __name__ == '__main__':
    main()
