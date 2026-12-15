#!/usr/bin/env python3
"""
Score the saved Indian Ocean test-storm forecasts against simple baselines.

Reads the predictions already stored in outputs/dashboard_test_crops.parquet. It loads no model and refits nothing.

  python score_dashboard_test.py

Baselines
  Track: constant velocity (repeat the last 6 h of motion; no motion if there is no earlier fix)
  Wind:  persistence (the wind does not change)
"""
import os

import numpy as np
import pandas as pd

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "dashboard_test_crops.parquet")
KM_PER_DEG = 111.139


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlon = np.radians((lon2 - lon1 + 180.0) % 360.0 - 180.0)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def main():
    df = pd.read_parquet(PATH)
    assert set(df["split"]) == {"test"}, "expected test-split rows only"
    print(f"{df['ibtracs_sid'].nunique()} test storms, {len(df):,} fixes\n")
    print("| Horizon | Track error | Constant velocity | Skill | Wind MAE | Persistence | Skill | Wind 80% range coverage |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for h in (6, 12, 24):
        t = df[df[f"lat_lead_{h}h"].notna() & df[f"pred_lat_{h}h"].notna()]
        true = t[f"lat_lead_{h}h"], t[f"lon_lead_{h}h"]
        model = haversine_km(t[f"pred_lat_{h}h"], t[f"pred_lon_{h}h"], *true).mean()
        north, east = (t[c].fillna(0) * h / 6 for c in ("disp_north_prev6h", "disp_east_prev6h"))
        cv_lat = t["LAT"] + north / KM_PER_DEG
        cv_lon = t["LON"] + east / (KM_PER_DEG * np.cos(np.radians(t["LAT"])))
        cv = haversine_km(cv_lat, cv_lon, *true).mean()

        w = df[df[f"wind_lead_{h}h"].notna() & df["USA_WIND"].notna() & df[f"fc_wind_q50_{h}h"].notna()]
        obs = w[f"wind_lead_{h}h"]
        mae = (w[f"fc_wind_q50_{h}h"] - obs).abs().mean()
        pers = (w["USA_WIND"] - obs).abs().mean()
        cover = obs.between(w[f"fc_wind_q10_{h}h"], w[f"fc_wind_q90_{h}h"]).mean()
        print(f"| +{h} h | {model:.1f} km | {cv:.1f} km | {1 - model / cv:.1%} | {mae:.1f} kt | {pers:.1f} kt "
              f"| {1 - mae / pers:.1%} | {cover:.1%} |")


if __name__ == "__main__":
    main()
