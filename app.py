#!/usr/bin/env python3
"""
Indian Ocean Cyclone AI - Operational Warning Dashboard (Streamlit + Folium)
=============================================================================
Phase 11a: Interactive Operational Warning System

Displays multi-modal satellite intensity estimates (Fusion Ensemble),
M4 Model life-cycle phase classification, scale-free track clustering,
operational multi-tier early warning alert levels (L1/L2/L3), and conformal
intensity/track forecast uncertainty cones (+6h, +12h, +24h).

All records are loaded from pre-computed test split evaluation parquets in outputs/.
"""

import os
import folium
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from streamlit_folium import st_folium

# =============================================================================
# Streamlit Page Configuration
# =============================================================================
st.set_page_config(
    page_title="Indian Ocean Cyclone AI - Operational Warning System",
    page_icon="🌀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for crisp operational styling
st.markdown("""
<style>
    /* Metric Card Container */
    .metric-card {
        background-color: #f8f9fa;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .metric-title {
        font-size: 0.85rem;
        font-weight: 600;
        color: #555555;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1a1a1a;
        line-height: 1.2;
    }
    .metric-sub {
        font-size: 0.85rem;
        color: #777777;
        margin-top: 4px;
    }
    
    /* Alert Badges */
    .badge-alert {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 1.05rem;
        letter-spacing: 0.5px;
        text-align: center;
        width: 100%;
        margin-bottom: 10px;
    }
    .alert-L3 {
        background-color: #ffebee;
        color: #c62828;
        border: 2px solid #ef5350;
    }
    .alert-L2 {
        background-color: #fff3e0;
        color: #e65100;
        border: 2px solid #ff9800;
    }
    .alert-L1 {
        background-color: #fffde7;
        color: #f57f17;
        border: 2px solid #fbc02d;
    }
    .alert-None {
        background-color: #e8f5e9;
        color: #2e7d32;
        border: 2px solid #81c784;
    }
    .alert-NoData {
        background-color: #eceff1;
        color: #455a64;
        border: 2px dashed #90a4ae;
    }
    
    /* Phase Badges */
    .phase-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
        text-transform: uppercase;
    }
    .phase-formation { background-color: #e3f2fd; color: #1565c0; }
    .phase-developing { background-color: #e0f2f1; color: #00695c; }
    .phase-mature { background-color: #f3e5f5; color: #6a1b9a; }
    .phase-decaying { background-color: #eceff1; color: #455a64; }
    
    /* Header Banner */
    .status-banner {
        background-color: #ffffff;
        border-left: 5px solid #1976d2;
        padding: 10px 18px;
        margin-bottom: 16px;
        border-radius: 4px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    
    /* SSHS Badges */
    .sshs-pill {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 700;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Helper Utilities & Constants
# =============================================================================
OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
CROPS_PATH = os.path.join(OUTPUTS_DIR, "dashboard_test_crops.parquet")
STORMS_PATH = os.path.join(OUTPUTS_DIR, "dashboard_test_storms.parquet")

def get_sshs_color(wind_kt):
    """Return SSHS category color hex code based on 1-min sustained wind in kt."""
    if wind_kt is None or pd.isna(wind_kt):
        return "#7f8c8d"  # Slate gray
    if wind_kt < 34:
        return "#3498db"  # TD (Tropical Depression) - Blue
    elif wind_kt < 64:
        return "#2ecc71"  # TS (Tropical Storm) - Green
    elif wind_kt < 83:
        return "#f1c40f"  # Category 1 - Yellow
    elif wind_kt < 96:
        return "#e67e22"  # Category 2 - Orange
    elif wind_kt < 113:
        return "#e74c3c"  # Category 3 - Red
    elif wind_kt < 137:
        return "#9b59b6"  # Category 4 - Purple
    else:
        return "#8e44ad"  # Category 5 - Magenta/Violet

def get_sshs_label(wind_kt):
    """Return Saffir-Simpson category label."""
    if wind_kt is None or pd.isna(wind_kt):
        return "Unrated"
    if wind_kt < 34:
        return f"TD ({wind_kt:.0f} kt)"
    elif wind_kt < 64:
        return f"TS ({wind_kt:.0f} kt)"
    elif wind_kt < 83:
        return f"Cat 1 ({wind_kt:.0f} kt)"
    elif wind_kt < 96:
        return f"Cat 2 ({wind_kt:.0f} kt)"
    elif wind_kt < 113:
        return f"Cat 3 ({wind_kt:.0f} kt)"
    elif wind_kt < 137:
        return f"Cat 4 ({wind_kt:.0f} kt)"
    else:
        return f"Cat 5 ({wind_kt:.0f} kt)"


# =============================================================================
# Data Loading (Cached)
# =============================================================================
# Cluster descriptions from train-storm medians (n = 536 train storms; frozen KMeans k=2/k=3):
# peak wind, duration, straightness, heading turn (sign-corrected, + = poleward/recurving turn).
CLUSTER_K2_LABELS = {
    0: "Cluster 0: Intense, long-lived, curving track (train median 90 kt, 228 h, straightness 0.69, turn +34°)",
    1: "Cluster 1: Weak, short-lived, little turning (train median 40 kt, 138 h, straightness 0.78, turn -3°)",
}
CLUSTER_K3_LABELS = {
    0: "Cluster 0: Most intense, longest-lived, moderate turn (train median 100 kt, 258 h, straightness 0.69, turn +16°)",
    1: "Cluster 1: Moderate intensity, strongest turn / recurving, late peak (train median 70 kt, 186 h, straightness 0.75, turn +40°)",
    2: "Cluster 2: Weak, short-lived, little turning (train median 40 kt, 150 h, straightness 0.76, turn -3°)",
}


@st.cache_data(show_spinner=False)
def load_dashboard_data():
    if not os.path.exists(CROPS_PATH) or not os.path.exists(STORMS_PATH):
        raise FileNotFoundError(
            f"Pre-computed tables not found. Please run generate_dashboard_dataset.py first.\n"
            f"Missing: {CROPS_PATH} or {STORMS_PATH}"
        )
    crops_df = pd.read_parquet(CROPS_PATH)
    storms_df = pd.read_parquet(STORMS_PATH)
    
    crops_df['time'] = pd.to_datetime(crops_df['time'])
    storms_df['start_time'] = pd.to_datetime(storms_df['start_time'])
    storms_df['end_time'] = pd.to_datetime(storms_df['end_time'])
    
    # Why: q10/q50/q90 come from three independently fitted regressors and can cross,
    # so sort them per row; the plotted median is then always inside its own 80% band.
    for h in [6, 12, 24]:
        q_cols = [f'fc_wind_q10_{h}h', f'fc_wind_q50_{h}h', f'fc_wind_q90_{h}h']
        crops_df[q_cols] = np.sort(crops_df[q_cols].values, axis=1)
    
    # Why: cluster descriptions are taken from TRAIN-storm medians (frozen scaler + KMeans
    # applied to train storms), not from the test storms shown here.
    for df_ in (crops_df, storms_df):
        df_['cluster_k2_desc'] = df_['cluster_k2'].map(CLUSTER_K2_LABELS)
        df_['cluster_k3_desc'] = df_['cluster_k3'].map(CLUSTER_K3_LABELS)
    
    # Sort crops chronologically
    crops_df = crops_df.sort_values(by=['ibtracs_sid', 'time']).reset_index(drop=True)
    return crops_df, storms_df


# =============================================================================
# Trajectory Chart Builder (Altair)
# =============================================================================
def build_trajectory_chart(storm_crops, current_time):
    """Build Altair time series chart with historical intensity and +24h forecast cone."""
    past_crops = storm_crops[storm_crops['time'] <= current_time].copy()
    current_crop = past_crops.iloc[-1]
    
    # Historical observations
    hist_records = []
    for _, row in past_crops.iterrows():
        t = row['time']
        if pd.notna(row['USA_WIND']):
            hist_records.append({'time': t, 'Intensity (kt)': float(row['USA_WIND']), 'Source': 'Agency Best-Track'})
        if pd.notna(row['fusion_intensity_kt']):
            hist_records.append({'time': t, 'Intensity (kt)': float(row['fusion_intensity_kt']), 'Source': 'AI Fusion Satellite'})
            
    hist_df = pd.DataFrame(hist_records)
    
    # Forecast cone points
    cur_wind = current_crop['USA_WIND']
    if pd.isna(cur_wind):
        cur_wind = current_crop['fusion_intensity_kt']
    if pd.isna(cur_wind):
        cur_wind = 30.0
        
    fc_records = [
        {'time': current_time, 'fc_wind': float(cur_wind), 'q10': float(cur_wind), 'q90': float(cur_wind), 'Horizon': '0h'}
    ]
    for h in [6, 12, 24]:
        w = current_crop.get(f'fc_wind_q50_{h}h')
        q10 = current_crop.get(f'fc_wind_q10_{h}h')
        q90 = current_crop.get(f'fc_wind_q90_{h}h')
        t_lead = current_time + pd.Timedelta(hours=h)
        if pd.notna(w) and pd.notna(q10) and pd.notna(q90):
            fc_records.append({
                'time': t_lead,
                'fc_wind': float(w),
                'q10': float(q10),
                'q90': float(q90),
                'Horizon': f'+{h}h'
            })
    fc_df = pd.DataFrame(fc_records)
    
    # Determine Y-axis max
    max_w = 80.0
    if not hist_df.empty:
        max_w = max(max_w, hist_df['Intensity (kt)'].max())
    if not fc_df.empty:
        max_w = max(max_w, fc_df['q90'].max())
    y_max = float(np.ceil((max_w + 15) / 20.0) * 20.0)
    
    chart_layers = []
    
    # Threshold lines (64 kt Cyclone / Hurricane threshold)
    thresh_df = pd.DataFrame([{'threshold': 64.0, 'label': '64 kt (Hurricane-force / Severe Cyclonic Storm)'}])
    rule_64 = alt.Chart(thresh_df).mark_rule(
        strokeDash=[4, 4], color='#e74c3c', strokeWidth=1.2, opacity=0.8
    ).encode(y='threshold:Q')
    chart_layers.append(rule_64)
    
    # Historical lines
    if not hist_df.empty:
        line_hist = alt.Chart(hist_df).mark_line(point=True).encode(
            x=alt.X('time:T', title='Time (UTC)', axis=alt.Axis(format='%b %d %H:%M')),
            y=alt.Y('Intensity (kt):Q', title='Wind Speed (kt)', scale=alt.Scale(domain=[0, y_max])),
            color=alt.Color('Source:N', scale=alt.Scale(
                domain=['Agency Best-Track', 'AI Fusion Satellite'],
                range=['#2c3e50', '#2980b9']
            ), legend=alt.Legend(title=None, orient='top-left')),
            tooltip=[alt.Tooltip('time:T', format='%Y-%m-%d %H:%M UTC'), 'Source:N', alt.Tooltip('Intensity (kt):Q', format='.1f')]
        )
        chart_layers.append(line_hist)
        
    # Forecast cone
    if len(fc_df) > 1:
        # Uncertainty band
        band = alt.Chart(fc_df).mark_area(
            opacity=0.25, color='#e67e22'
        ).encode(
            x='time:T',
            y='q10:Q',
            y2='q90:Q',
            tooltip=[alt.Tooltip('time:T', format='%Y-%m-%d %H:%M UTC'), alt.Tooltip('q10:Q', title='q10 (kt)', format='.1f'), alt.Tooltip('q90:Q', title='q90 (kt)', format='.1f')]
        )
        # Forecast median/point line
        line_fc = alt.Chart(fc_df).mark_line(
            strokeDash=[5, 5], color='#d35400', strokeWidth=2.5, point=True
        ).encode(
            x='time:T',
            y='fc_wind:Q',
            tooltip=[alt.Tooltip('time:T', format='%Y-%m-%d %H:%M UTC'), alt.Tooltip('fc_wind:Q', title='Median (q50) Wind (kt)', format='.1f'), 'Horizon:N']
        )
        chart_layers.append(band)
        chart_layers.append(line_fc)
        
    # Vertical rule for current observation time
    curr_rule_df = pd.DataFrame([{'curr_time': current_time}])
    rule_curr = alt.Chart(curr_rule_df).mark_rule(
        strokeDash=[2, 2], color='#333333', strokeWidth=1.5
    ).encode(x='curr_time:T')
    chart_layers.append(rule_curr)
    
    chart = alt.layer(*chart_layers).properties(
        height=260,
        title="Intensity Trajectory & +24h Forecast: median (q50) with conformal 80% band [q10, q90]"
    ).interactive(bind_y=False)
    
    return chart


# =============================================================================
# Interactive Folium Map Builder
# =============================================================================
def build_operational_map(storm_crops, current_idx):
    """Build Folium map with past trajectory, current eye, forecast positions and conformal radii."""
    past_crops = storm_crops.iloc[:current_idx + 1].copy()
    current_crop = storm_crops.iloc[current_idx]
    
    cur_lat = float(current_crop['LAT'])
    cur_lon = float(current_crop['LON'])
    
    # Initialize Folium Map
    m = folium.Map(
        location=[cur_lat, cur_lon],
        zoom_start=6,
        tiles="OpenStreetMap",
        control_scale=True
    )
    
    # 1. Historical Track Polyline
    past_coords = [[float(r['LAT']), float(r['LON'])] for _, r in past_crops.iterrows()]
    if len(past_coords) > 1:
        folium.PolyLine(
            locations=past_coords,
            color="#2c3e50",
            weight=3.5,
            opacity=0.75,
            tooltip=f"Track History: {current_crop['storm_name']}"
        ).add_to(m)
        
    # 2. Historical Fix Markers
    for _, row in past_crops.iterrows():
        p_lat = float(row['LAT'])
        p_lon = float(row['LON'])
        p_wind = row['USA_WIND']
        p_fus = row['fusion_intensity_kt']
        p_time_str = row['time'].strftime('%Y-%m-%d %H:%M UTC')
        p_color = get_sshs_color(p_wind)
        p_label = get_sshs_label(p_wind)
        
        wind_txt = f"{p_wind:.0f} kt" if pd.notna(p_wind) else "N/A"
        fus_txt = f"{p_fus:.1f} kt" if pd.notna(p_fus) else "N/A"
        
        popup_html = f"""
        <div style="font-family: sans-serif; font-size: 12px; width: 170px;">
            <b>{row['storm_name']}</b> ({p_time_str})<br>
            <b>Position:</b> {p_lat:.2f}°N, {p_lon:.2f}°E<br>
            <b>Agency Wind:</b> {wind_txt} ({p_label})<br>
            <b>AI Fusion:</b> {fus_txt}<br>
            <b>Phase:</b> {row.get('pred_phase', 'N/A')}
        </div>
        """
        folium.CircleMarker(
            location=[p_lat, p_lon],
            radius=4.5,
            color="#2c3e50",
            weight=1,
            fill=True,
            fill_color=p_color,
            fill_opacity=0.9,
            tooltip=f"{p_time_str} | {p_label} | AI: {fus_txt}",
            popup=folium.Popup(popup_html, max_width=200)
        ).add_to(m)
        
    # 3. Current Position Eyewall Marker
    c_time_str = current_crop['time'].strftime('%Y-%m-%d %H:%M UTC')
    c_wind = current_crop['USA_WIND']
    c_fus = current_crop['fusion_intensity_kt']
    c_wind_txt = f"{c_wind:.0f} kt" if pd.notna(c_wind) else "N/A"
    c_fus_txt = f"{c_fus:.1f} kt" if pd.notna(c_fus) else "N/A"
    
    current_icon_html = f"""
    <div style="
        font-size: 24px;
        line-height: 24px;
        text-shadow: 0 0 6px #ffffff, 0 0 10px #ff0000;
        transform: translate(-12px, -12px);
        cursor: pointer;
    ">🌀</div>
    """
    folium.Marker(
        location=[cur_lat, cur_lon],
        icon=folium.DivIcon(html=current_icon_html),
        tooltip=f"<b>CURRENT EYE ({c_time_str})</b><br>Lat: {cur_lat:.2f}°, Lon: {cur_lon:.2f}°<br>Agency: {c_wind_txt} | AI: {c_fus_txt}"
    ).add_to(m)
    
    # 4. Forecast Positions (+6h, +12h, +24h) & Conformal Uncertainty Radii
    fc_points = [[cur_lat, cur_lon]]
    has_valid_fc = False
    
    for h in [6, 12, 24]:
        f_lat = current_crop.get(f'pred_lat_{h}h')
        f_lon = current_crop.get(f'pred_lon_{h}h')
        f_wind = current_crop.get(f'fc_wind_q50_{h}h')
        f_q10 = current_crop.get(f'fc_wind_q10_{h}h')
        f_q90 = current_crop.get(f'fc_wind_q90_{h}h')
        f_rad = current_crop.get(f'cqr_pos_radius_km_{h}h', 50.0)
        
        if pd.notna(f_lat) and pd.notna(f_lon):
            has_valid_fc = True
            f_lat = float(f_lat)
            f_lon = float(f_lon)
            f_rad = float(f_rad)
            fc_points.append([f_lat, f_lon])
            
            w_txt = f"{f_wind:.1f} kt" if pd.notna(f_wind) else "N/A"
            q_txt = f"[{f_q10:.1f}, {f_q90:.1f}] kt" if pd.notna(f_q10) and pd.notna(f_q90) else "N/A"
            
            # Conformal uncertainty radius (Circle in meters)
            folium.Circle(
                location=[f_lat, f_lon],
                radius=f_rad * 1000.0,
                color="#2980b9",
                weight=1.5,
                dash_array="5, 5",
                fill=True,
                fill_color="#3498db",
                fill_opacity=0.18,
                tooltip=f"+{h}h Approx. position uncertainty radius: {f_rad:.1f} km (heuristic, not a calibrated 80% region)"
            ).add_to(m)
            
            # Forecast Fix Point
            folium.CircleMarker(
                location=[f_lat, f_lon],
                radius=6.0,
                color="#c0392b",
                weight=2,
                fill=True,
                fill_color="#e74c3c",
                fill_opacity=0.95,
                tooltip=f"<b>+{h}h Forecast</b><br>Wind: {w_txt}<br>80% Range: {q_txt}<br>Approx. radius: {f_rad:.1f} km",
                popup=folium.Popup(f"""
                <div style="font-family: sans-serif; font-size: 12px; width: 170px;">
                    <b>+{h}h Forecast Fix</b><br>
                    <b>Position:</b> {abs(f_lat):.2f}°{'N' if f_lat >= 0 else 'S'}, {f_lon:.2f}°E<br>
                    <b>Wind:</b> {w_txt}<br>
                    <b>80% Range:</b> {q_txt}<br>
                    <b>Approx. radius:</b> {f_rad:.1f} km
                </div>
                """, max_width=200)
            ).add_to(m)
            
    # Draw forecast dashed polyline
    if has_valid_fc and len(fc_points) > 1:
        folium.PolyLine(
            locations=fc_points,
            color="#e74c3c",
            weight=3,
            dash_array="6, 6",
            opacity=0.9,
            tooltip="M4 History+ERA5 Forecast Trajectory (+6h, +12h, +24h)"
        ).add_to(m)
        
    return m


# =============================================================================
# Main Application Flow
# =============================================================================
def main():
    crops_df, storms_df = load_dashboard_data()
    
    # -------------------------------------------------------------------------
    # Sidebar: Navigation & Controls
    # -------------------------------------------------------------------------
    st.sidebar.title("🌪️ Cyclone AI Ops")
    st.sidebar.caption("Indian Ocean AI Cyclone Tracking & Alert System")
    st.sidebar.markdown("---")
    
    # 1. Basin Filter
    basin_options = ["All Basins", "North Indian Ocean (NI)", "South Indian Ocean (SI)"]
    selected_basin_label = st.sidebar.selectbox("Filter Basin", basin_options, index=0)
    
    filtered_storms = storms_df.copy()
    if selected_basin_label == "North Indian Ocean (NI)":
        filtered_storms = filtered_storms[filtered_storms['consensus_basin'] == 'NI']
    elif selected_basin_label == "South Indian Ocean (SI)":
        filtered_storms = filtered_storms[filtered_storms['consensus_basin'] == 'SI']
        
    # Sort storms by peak wind descending
    filtered_storms = filtered_storms.sort_values(by=['peak_usa_wind', 'start_time'], ascending=[False, False]).reset_index(drop=True)
    
    # 2. Storm Selector
    storm_labels = []
    for _, s in filtered_storms.iterrows():
        year = s['start_time'].year
        name = s['storm_name']
        sid = s['ibtracs_sid']
        p_w = s['peak_usa_wind']
        p_w_str = f"{p_w:.0f} kt" if pd.notna(p_w) else "Unrated"
        storm_labels.append(f"{name} ({sid}) | Peak: {p_w_str} [{year}]")
        
    # Default to FANI if present in list, else first
    default_idx = 0
    for idx, lbl in enumerate(storm_labels):
        if "FANI" in lbl:
            default_idx = idx
            break
            
    selected_storm_idx = st.sidebar.selectbox(
        "Select Test Cyclone",
        range(len(storm_labels)),
        format_func=lambda i: storm_labels[i],
        index=default_idx
    )
    selected_sid = filtered_storms.iloc[selected_storm_idx]['ibtracs_sid']
    selected_storm_meta = filtered_storms[filtered_storms['ibtracs_sid'] == selected_sid].iloc[0]
    
    # Filter crops for selected storm
    storm_crops = crops_df[crops_df['ibtracs_sid'] == selected_sid].sort_values(by='time').reset_index(drop=True)
    n_steps = len(storm_crops)
    
    # 3. Timestamp Slider & Stepper
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⏱️ Storm Lifecycle Timeline")
    
    # Why: the slider's own session-state key is the single source of truth; the buttons
    # change it in on_click callbacks, which run before the slider is drawn on the rerun.
    slider_key = f"slider_{selected_sid}"
    if slider_key not in st.session_state:
        st.session_state[slider_key] = 0
        
    def _step(delta):
        st.session_state[slider_key] = int(min(max(st.session_state[slider_key] + delta, 0), n_steps - 1))
        
    # Step stepper buttons
    col_prev, col_next = st.sidebar.columns(2)
    with col_prev:
        st.button("◀ Prev Step", use_container_width=True, on_click=_step, args=(-1,))
    with col_next:
        st.button("Next Step ▶", use_container_width=True, on_click=_step, args=(1,))
                
    # Step Slider
    if n_steps > 1:
        step_idx = st.sidebar.slider(
            "Observation Fix",
            min_value=0,
            max_value=n_steps - 1,
            format="Fix %d",
            key=slider_key
        )
    else:
        step_idx = 0
    
    current_crop = storm_crops.iloc[step_idx]
    current_time = current_crop['time']
    current_time_str = current_time.strftime('%Y-%m-%d %H:%M UTC')
    
    st.sidebar.info(f"**Valid Time:** `{current_time_str}`\n\n**Fix Progress:** `{step_idx + 1} of {n_steps}` fixes")
    
    # Storm Lifetime Profile Expander
    with st.sidebar.expander("ℹ️ Storm Lifetime Characteristics", expanded=False):
        st.markdown(f"**SID:** `{selected_sid}`")
        st.markdown(f"**Basin:** `{selected_storm_meta['consensus_basin']}`")
        st.markdown(f"**Lifetime:** `{selected_storm_meta['duration_hours']:.0f} hours`")
        st.markdown(f"**Lifetime Peak:** `{selected_storm_meta['peak_usa_wind']:.0f} kt`")
        if pd.notna(selected_storm_meta['straightness']):
            st.markdown(f"**Straightness:** `{selected_storm_meta['straightness']:.2f}`")
        if pd.notna(selected_storm_meta['heading_diff']):
            st.markdown(f"**Heading Turn:** `{selected_storm_meta['heading_diff']:.1f}°`")
            
    # -------------------------------------------------------------------------
    # Main Dashboard Header Banner
    # -------------------------------------------------------------------------
    st.title("🌀 Operational Cyclone Early Warning Console")
    
    basin_full = "North Indian Ocean (NI)" if current_crop['consensus_basin'] == 'NI' else "South Indian Ocean (SI)"
    
    st.markdown(f"""
    <div class="status-banner">
        <span style="font-size: 1.25rem; font-weight: 700; color: #0d47a1;">{current_crop['storm_name']}</span>
        <span style="font-size: 0.95rem; color: #555; margin-left: 10px;">SID: <code>{selected_sid}</code></span>
        <span style="margin: 0 10px; color: #ccc;">|</span>
        <span style="font-size: 0.95rem; font-weight: 600; color: #333;">{basin_full}</span>
        <span style="margin: 0 10px; color: #ccc;">|</span>
        <span style="font-size: 0.95rem; color: #444;">Valid: <b>{current_time_str}</b></span>
        <span style="margin: 0 10px; color: #ccc;">|</span>
        <span style="font-size: 0.95rem; color: #444;">Coordinates: <b>{current_crop['LAT']:.2f}°N, {current_crop['LON']:.2f}°E</b></span>
    </div>
    """, unsafe_allow_html=True)
    
    # -------------------------------------------------------------------------
    # Top 3 Dashboard Cards (3 Columns)
    # -------------------------------------------------------------------------
    col1, col2, col3 = st.columns([1.1, 1.1, 1.3], gap="medium")
    
    # -------------------------------------------------------------------------
    # CARD 1: Storm Current Status & Intensity Estimation
    # -------------------------------------------------------------------------
    with col1:
        st.markdown("#### 1. Current Status & Intensity")
        
        # Intensity Comparison Container
        w_agency = current_crop['USA_WIND']
        w_fusion = current_crop['fusion_intensity_kt']
        w_cnn = current_crop['cnn_intensity_kt']
        w_era5 = current_crop['era5_intensity_kt']
        
        agency_str = f"{w_agency:.1f} kt" if pd.notna(w_agency) else "Unrated"
        fusion_str = f"{w_fusion:.1f} kt" if pd.notna(w_fusion) else "N/A"
        
        # Error delta if agency wind is available
        delta_str = ""
        if pd.notna(w_agency) and pd.notna(w_fusion):
            diff = w_fusion - w_agency
            sign = "+" if diff > 0 else ""
            delta_str = f"({sign}{diff:.1f} kt vs best-track)"
            
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Multi-Modal AI Fusion Intensity</div>
            <div class="metric-value" style="color: #1976d2;">{fusion_str}</div>
            <div class="metric-sub">Agency <code>USA_WIND</code>: <b>{agency_str}</b> {delta_str}</div>
            <div style="margin-top: 8px; font-size: 0.8rem; color: #666;">
                CNN Image: <b>{w_cnn:.1f} kt</b> | ERA5 Thermo: <b>{w_era5:.1f} kt</b>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Life-Cycle Phase & Scale-Free Cluster
        phase = current_crop.get('pred_phase', 'unrated')
        phase_colors = {
            'formation': '#1976d2',
            'developing': '#00796b',
            'mature': '#7b1fa2',
            'decaying': '#546e7a'
        }
        phase_col = phase_colors.get(phase, '#555555')
        
        k2_desc = current_crop.get('cluster_k2_desc')
        if pd.isna(k2_desc) or not k2_desc:
            k2_desc = "Unclustered (<8 rated fixes)"
        k3_desc = current_crop.get('cluster_k3_desc')
        if pd.isna(k3_desc) or not k3_desc:
            k3_desc = "Unclustered (<8 rated fixes)"
            
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Model 4 Life-Cycle Phase</div>
            <div style="margin: 6px 0;">
                <span class="phase-badge phase-{phase}" style="border: 1px solid {phase_col}; font-size: 0.95rem;">
                    {phase}
                </span>
            </div>
            <hr style="margin: 10px 0; border: none; border-top: 1px solid #eeeeee;">
            <div class="metric-title">Scale-Free Behavior Clusters</div>
            <div style="font-size: 0.8rem; line-height: 1.35; color: #333; margin-top: 4px;">
                <b>k=2:</b> {k2_desc}<br>
                <b>k=3:</b> {k3_desc}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # CARD 2: Operational Early Warning Badges & RI Probabilities
    # -------------------------------------------------------------------------
    with col2:
        st.markdown("#### 2. Operational Alert Status")
        
        alert_lvl = current_crop.get('alert_level', 'None')
        # Why: with no best-track wind there is no wind forecast, so L2 cannot fire;
        # show that explicitly instead of a reassuring green "None".
        no_wind_input = pd.isna(current_crop.get('USA_WIND')) or pd.isna(current_crop.get('fc_wind_q90_24h'))
        if alert_lvl == 'None' and no_wind_input:
            alert_lvl = 'No Data'
        alert_icons = {
            "L3 Urgent": "🚨",
            "L2 Warning": "⚠️",
            "L1 Watch": "👁️",
            "None": "🟢",
            "No Data": "⚪"
        }
        icon = alert_icons.get(alert_lvl, "⚪")
        
        # Dynamic Alert Badge Card
        st.markdown(f"""
        <div class="badge-alert alert-{alert_lvl.replace(' ', '')}">
            {icon} OPERATIONAL BADGE: {alert_lvl.upper()}
        </div>
        """, unsafe_allow_html=True)
        
        # Calibrated RI Probability
        p_ri = current_crop.get('ri_prob_cal', 0.0)
        t1 = current_crop.get('threshold_t1', 0.079208)
        ri_triggered = (p_ri >= t1)
        
        ri_status_text = "ALERT ACTIVE (≥ t₁)" if ri_triggered else "Normal (< t₁)"
        ri_status_color = "#c62828" if ri_triggered else "#2e7d32"
        
        # 24h hurricane-force (64 kt) warning status (q90 >= 64 kt); gale force is 34-47 kt
        q90_24 = current_crop.get('fc_wind_q90_24h', np.nan)
        l2_triggered = (q90_24 >= 64.0) if pd.notna(q90_24) else False
        l2_status_text = "HURRICANE-FORCE RISK (≥ 64 kt)" if l2_triggered else "Below 64 kt"
        l2_status_color = "#e65100" if l2_triggered else "#2e7d32"
        q90_str = f"{q90_24:.1f} kt" if pd.notna(q90_24) else "N/A"
        
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Calibrated RI Probability (24h)</div>
            <div class="metric-value" style="color: {ri_status_color}; font-size: 1.6rem;">
                {p_ri * 100:.2f}%
                <span style="font-size: 0.85rem; font-weight: normal; color: #666; margin-left: 6px;">
                    (t₁ = {t1 * 100:.2f}%)
                </span>
            </div>
            <div class="metric-sub" style="font-weight: 600; color: {ri_status_color};">
                Status: {ri_status_text}
            </div>
            <hr style="margin: 10px 0; border: none; border-top: 1px solid #eeeeee;">
            <div class="metric-title">24-h High-Wind Forecast (q90)</div>
            <div class="metric-value" style="color: {l2_status_color}; font-size: 1.6rem;">
                {q90_str}
                <span style="font-size: 0.85rem; font-weight: normal; color: #666; margin-left: 6px;">
                    (Threshold = 64.0 kt)
                </span>
            </div>
            <div class="metric-sub" style="font-weight: 600; color: {l2_status_color};">
                Status: {l2_status_text}
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Rule criteria notes
        st.caption(
            "**Rules:** **L1 (Watch):** Calibrated RI Prob ≥ 7.92% | "
            "**L2 (Warning):** +24h q90 Wind ≥ 64 kt (also stays on while a storm is already at or above 64 kt) | "
            "**L3 (Urgent):** Both L1 and L2 active."
        )

    # -------------------------------------------------------------------------
    # CARD 3: Intensity Forecast & Conformal Uncertainty Ranges
    # -------------------------------------------------------------------------
    with col3:
        st.markdown("#### 3. Intensity Forecast & Conformal Ranges")
        
        # Metric Table for +6h, +12h, +24h
        f_cols = st.columns(3)
        for idx_h, h in enumerate([6, 12, 24]):
            with f_cols[idx_h]:
                w_fc = current_crop.get(f'fc_wind_q50_{h}h')
                q10 = current_crop.get(f'fc_wind_q10_{h}h')
                q90 = current_crop.get(f'fc_wind_q90_{h}h')
                rad = current_crop.get(f'cqr_pos_radius_km_{h}h')
                
                w_str = f"{w_fc:.1f} kt" if pd.notna(w_fc) else "N/A"
                range_str = f"[{q10:.1f}, {q90:.1f}] kt" if pd.notna(q10) and pd.notna(q90) else "N/A"
                rad_str = f"≈±{rad:.0f} km" if pd.notna(rad) else "N/A"
                
                st.markdown(f"""
                <div style="background-color: #f1f3f4; border-radius: 6px; padding: 8px; text-align: center;">
                    <div style="font-size: 0.8rem; font-weight: 700; color: #555;">+{h}h FORECAST</div>
                    <div style="font-size: 1.25rem; font-weight: 700; color: #d35400;">{w_str}</div>
                    <div style="font-size: 0.72rem; color: #333; margin-top: 2px;">80% Range:</div>
                    <div style="font-size: 0.75rem; font-weight: 600; color: #1a1a1a;">{range_str}</div>
                    <div style="font-size: 0.7rem; color: #666; margin-top: 2px;">Pos: <b>{rad_str}</b></div>
                </div>
                """, unsafe_allow_html=True)
                
        # Altair Intensity Trajectory Plot
        traj_chart = build_trajectory_chart(storm_crops, current_time)
        st.altair_chart(traj_chart, use_container_width=True)

    # -------------------------------------------------------------------------
    # Interactive Folium Map Section
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.markdown("### 🗺️ Operational Cyclone Tracking & Forecast Map")
    st.caption(
        "Interactive geospatial track: Historical track (color-coded by SSHS intensity), "
        "current cyclone center (🌀), M4 forecast trajectory (+6h, +12h, +24h dashed line), "
        "and approximate position uncertainty circles (a heuristic built from the 80% north/east intervals, not a calibrated 80% region)."
    )
    
    # Render Folium Map
    folium_map = build_operational_map(storm_crops, step_idx)
    st_folium(
        folium_map,
        width=None,
        height=540,
        use_container_width=True,
        returned_objects=[]
    )
    
    # Visual Legend Bar
    st.markdown("""
    <div style="background-color: #f8f9fa; border: 1px solid #e0e0e0; border-radius: 6px; padding: 8px 16px; margin-top: 8px; font-size: 0.82rem; display: flex; flex-wrap: wrap; gap: 14px; align-items: center;">
        <span style="font-weight: 700; color: #333;">Map Legend:</span>
        <span><span style="display:inline-block; width:10px; height:10px; border-radius:50%; background-color:#3498db; margin-right:4px;"></span>TD (&lt;34 kt)</span>
        <span><span style="display:inline-block; width:10px; height:10px; border-radius:50%; background-color:#2ecc71; margin-right:4px;"></span>TS (34-63 kt)</span>
        <span><span style="display:inline-block; width:10px; height:10px; border-radius:50%; background-color:#f1c40f; margin-right:4px;"></span>Cat 1 (64-82 kt)</span>
        <span><span style="display:inline-block; width:10px; height:10px; border-radius:50%; background-color:#e67e22; margin-right:4px;"></span>Cat 2 (83-95 kt)</span>
        <span><span style="display:inline-block; width:10px; height:10px; border-radius:50%; background-color:#e74c3c; margin-right:4px;"></span>Cat 3 (96-112 kt)</span>
        <span><span style="display:inline-block; width:10px; height:10px; border-radius:50%; background-color:#9b59b6; margin-right:4px;"></span>Cat 4 (113-136 kt)</span>
        <span><span style="display:inline-block; width:10px; height:10px; border-radius:50%; background-color:#8e44ad; margin-right:4px;"></span>Cat 5 (&ge;137 kt)</span>
        <span style="border-left: 1px solid #ccc; padding-left: 10px;"><span style="color:#e74c3c; font-weight:bold;">- - -</span> Forecast Track (+6h, +12h, +24h)</span>
        <span><span style="display:inline-block; width:10px; height:10px; border-radius:50%; background-color:rgba(52, 152, 219, 0.3); border:1px dashed #2980b9; margin-right:4px;"></span>Approx. position uncertainty (heuristic)</span>
    </div>
    """, unsafe_allow_html=True)
    
    # -------------------------------------------------------------------------
    # Expandable Operational Caveats & Footnotes
    # -------------------------------------------------------------------------
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("⚠️ Operational Caveats, Sensor Limitations & Verification Protocol", expanded=False):
        st.markdown("""
        **Operational System Caveats & Technical Footnotes**:
        1. **Best-track smoothed labels**: IBTrACS / JTWC best-track intensities and positions represent post-season expert-smoothed reanalysis labels rather than real-time operational sensor measurements. They incorporate delayed scatterometry, radar, and post-storm reconnaissance not available at operational cycle time.
        2. **SETCD ~83% census**: Saffir-Simpson intensity distributions and satellite data completeness reflect the Satellite Enhanced Tropical Cyclone Dataset availability (~83% census coverage in the Indian Ocean basin). Cloud top obscuration and geostationary orbital drift may affect specific temporal slices.
        3. **Strong-storm underestimation bias in C3-C5 storms**: Satellite infrared brightness temperature regression exhibits systematic conservative shrinkage at extreme wind regimes (≥ 100 kt), where optical cloud-top temperatures reach saturation (-80°C to -90°C) and do not linearly track core pressure drops.
        4. **Conformal Uncertainty Guarantees**: Track and wind intervals are calibrated via distribution-free Conformal Quantile Regression (CQR) using 5-fold storm-grouped out-of-fold training residuals. This targets approximately 80% marginal coverage; it is not an exact guarantee, because residuals within a storm are correlated and best-track winds are rounded to 5 kt. The map's position circles are a heuristic radius, not a calibrated 80% region.
        5. **Operational Verification**: All model predictions shown in this console are generated from the frozen, unblinded Test Split evaluated under the Phase 10b protocol without parameter re-tuning or data leakage.
        """)

if __name__ == '__main__':
    main()
