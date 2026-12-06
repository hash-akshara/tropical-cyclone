#!/usr/bin/env python3
"""
Phase 12 inference: run every global model the live map uses on a table of rows.

Produces the same output columns as phase11_cross_basin_eval.predict_all (m3_/m4_/cv_ lat, lon,
wind; cqr_* ranges; map_radius/map_wind; ri_prob; alert_L1/L2/B1/B2; phase_m2/m4;
era5_only/cnn/fusion intensity), so phase11.score_group can score old and new models the same way.
Differences from the Indian-Ocean version: global feature lists, CQR widening by the storm's own
basin (all six are trained now), and t1 re-derived in 12c.
"""

import os
import json
import numpy as np
import pandas as pd
import joblib

from phase6a_forecasting_baselines import displacement_to_latlon
from phase12_common import (
    HORIZONS, TARGETS, HISTORY_FEATURES_GLOBAL, ALL_FEATURES_GLOBAL, ERA5_FEATURES_GLOBAL, PHASE_M4_FEATURES,
)


class GlobalIntensityRunner:
    """CNN + Fusion ensembles (seeds 42/1/2) from a Phase 12 models folder."""

    def __init__(self, mdir):
        import torch
        from phase7c_advanced_intensity import FusionIntensityModel, IntensityCNN
        self.torch = torch
        norm = pd.read_parquet(os.path.join(mdir, "ir_normalization.parquet"))
        self.ir_mean, self.ir_std = float(norm['train_mean_k'].iloc[0]), float(norm['train_std_k'].iloc[0])
        st = json.load(open(os.path.join(mdir, "era5_standardization.json")))
        self.e_cols = st['features']
        self.e_mean = np.array([st['mean'][c] for c in self.e_cols], dtype=np.float32)
        self.e_std = np.array([st['std'][c] for c in self.e_cols], dtype=np.float32)
        self.models = {}
        for name, cls in [('fusion', FusionIntensityModel), ('cnn', IntensityCNN)]:
            ms = []
            for seed in [42, 1, 2]:
                m = cls(dropout_rate=0.3)
                m.load_state_dict(torch.load(os.path.join(mdir, f"intensity_{name}_seed{seed}.pt"), map_location='cpu'))
                m.eval()
                ms.append(m)
            self.models[name] = ms

    def predict(self, crops_f16, df):
        torch = self.torch
        x_e = torch.from_numpy((df[self.e_cols].values.astype(np.float32) - self.e_mean) / self.e_std)
        out = {}
        with torch.no_grad():
            for name, ms in self.models.items():
                seeds = []
                for m in ms:
                    p = []
                    for b in range(0, len(crops_f16), 256):
                        x = torch.from_numpy((crops_f16[b:b + 256].astype(np.float32) - self.ir_mean) / self.ir_std).unsqueeze(1)
                        y = m(x, x_e[b:b + 256]) if name == 'fusion' else m(x)
                        p.append(y.numpy().ravel() * 100.0)
                    seeds.append(np.concatenate(p))
                out[f'{name}_intensity_kt'] = np.mean(seeds, axis=0)
        return out


def predict_global(df, mdir, crops=None):
    """df: rows from global_table. crops: float16 IR crops aligned with df (None skips the networks)."""
    df = df.copy()
    ld = lambda n: joblib.load(os.path.join(mdir, n))
    deltas = json.load(open(os.path.join(mdir, "cqr_deltas.json")))
    X = df[ALL_FEATURES_GLOBAL]
    basins = df['basin_model'].values
    lat0, lon0, w0 = df['LAT'].values, df['LON'].values, df['USA_WIND'].values
    for h in HORIZONS:
        for tag, pref, feats in [('m3', 'forecast_m3_hist', HISTORY_FEATURES_GLOBAL), ('m4', 'forecast_m4_era5', ALL_FEATURES_GLOBAL)]:
            dn = ld(f"{pref}_disp_north_{h}h.joblib").predict(df[feats])
            de = ld(f"{pref}_disp_east_{h}h.joblib").predict(df[feats])
            dw = ld(f"{pref}_delta_wind_{h}h.joblib").predict(df[feats])
            df[f'{tag}_lat_{h}h'], df[f'{tag}_lon_{h}h'] = displacement_to_latlon(lat0, lon0, dn, de)
            df[f'{tag}_wind_{h}h'] = w0 + dw
        step = h / 6.0
        df[f'cv_lat_{h}h'], df[f'cv_lon_{h}h'] = displacement_to_latlon(
            lat0, lon0, np.nan_to_num(df['disp_north_prev6h'].values) * step, np.nan_to_num(df['disp_east_prev6h'].values) * step)
        widths = []
        for targ in TARGETS:
            q = [ld(f"cqr_reg_{targ}_{h}h_q{k}.joblib").predict(X) for k in ('10', '50', '90')]
            dt = deltas[str(h)][targ]
            d = np.array([dt.get(b) if dt.get(b) is not None else dt['ALL'] for b in basins])
            m = np.sort(np.column_stack([q[0] - d, q[1], q[2] + d]), axis=1)
            df[f'cqr_{targ}_{h}h_q10'], df[f'cqr_{targ}_{h}h_q50'], df[f'cqr_{targ}_{h}h_q90'] = m[:, 0], m[:, 1], m[:, 2]
            if targ != 'delta_wind':
                widths.append(m[:, 2] - m[:, 0])
        df[f'map_radius_km_{h}h'] = np.maximum(10.0, 0.5 * np.hypot(widths[0], widths[1]) / np.sqrt(2.0))
        df[f'map_wind_q50_{h}h'] = np.maximum(w0 + df[f'cqr_delta_wind_{h}h_q50'].values, 0)

    clf, iso = ld("ri_classifier_full_clean.joblib"), ld("ri_isotonic_calibrator_clean.joblib")
    df['ri_prob'] = np.clip(iso.predict(clf.predict_proba(X)[:, 1]), 0, 1)
    thr = json.load(open(os.path.join(mdir, "alert_thresholds.json")))
    df['alert_L1'] = (df['ri_prob'] >= thr['t1_clean']).astype(int)
    df['alert_L2'] = (np.maximum(w0 + df['cqr_delta_wind_24h_q90'].values, 0) >= thr['l2_threshold_wind_kt']).astype(int)
    df['alert_B1'] = (df['USA_WIND'] >= 50.0).astype(int)
    df['alert_B2'] = ((df['USA_WIND'] >= 35.0) & (df['delta_wind_prev12h'] >= 10.0)).astype(int)
    df['phase_m2'] = ld("phase_classifier_m2_hist.joblib").predict(df[HISTORY_FEATURES_GLOBAL])
    df['phase_m4'] = ld("phase_classifier_m4_full.joblib").predict(df[PHASE_M4_FEATURES])
    df['era5_only_intensity_kt'] = ld("intensity_era5_only_regressor.joblib").predict(df[ERA5_FEATURES_GLOBAL])
    if crops is not None:
        for k, v in GlobalIntensityRunner(mdir).predict(crops, df).items():
            df[k] = np.where(df['ir_all_missing'].astype(bool), np.nan, v)
    return df
