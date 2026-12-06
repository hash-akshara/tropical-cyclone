#!/usr/bin/env python3
"""
Phase 12c: Fit the Tabular Models on All Basins (train split only)
==================================================================
Same model families, targets and hyperparameters as the Indian-Ocean freeze (phase10a), now
fitted on the global train split with the global feature lists from phase12a:
  1. Forecast regressors   M3 (history) and M4 (history + ERA5): 3 targets x 3 horizons each
  2. CQR quantile models   q10/q50/q90 x 3 targets x 3 horizons + 80% widening deltas from
                           5-fold storm-grouped out-of-fold scores, per basin and pooled
  3. RI (+24 h)            classifier + isotonic calibrator (clean and noisy-input) and the
                           noisy +24 h wind quantile models with their deltas
                           t1 watch thresholds are RE-DERIVED here from train OOF with the
                           Phase 9 rule (largest threshold keeping POD >= 0.70), errata 4
  4. Life-cycle phase      Model 2 (history) and Model 4 (history + ERA5 + IR stats), majority class
  5. ERA5-only intensity   HistGB on the 15 ERA5 features, on usable-IR train rows (as phase10a)
                           + ERA5 standardization stats for the Fusion network (12d)

Not refitted in Phase 12: the scale-free clusters and 48 h cluster classifiers. They only feed
the Indian-Ocean dashboard (app.py), not the live map, and their features are IO-specific.

Leakage guards: test rows are dropped on load (phase12_common.load_global_table); every fit
below also asserts it only sees split == 'train'. Validation rows are not used here at all.

Outputs: outputs/global/models/*.joblib, *.json, phase12c_summary.json, log
Usage:   ./venv-torch/bin/python phase12c_fit_tabular.py          (~30-60 min on CPU)
"""

import os
import json
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression

from phase12_common import (
    MODELS_DIR, HORIZONS, TARGETS, QUANTILES, PHASES_4, PHASE_MAP, DELTA_GROUPS, PHASE_M4_FEATURES,
    HISTORY_FEATURES_GLOBAL, ERA5_FEATURES_GLOBAL, ALL_FEATURES_GLOBAL,
    HGB_REG, HGB_RI, HGB_PHASE, POD_TARGET, NOISE_SD_KT,
    start_log, load_global_table, noisy_wind_features, usable_ir_mask,
)

GKF = GroupKFold(n_splits=5)
saved = []


def dump(obj, name):
    p = os.path.join(MODELS_DIR, name)
    if name.endswith('.json'):
        with open(p, 'w') as f:
            json.dump(obj, f, indent=2)
    else:
        joblib.dump(obj, p)
    saved.append(name)
    return p


def basin_deltas(scores, basins):
    """80th percentile of OOF nonconformity scores, pooled and per basin (SA counted with SP)."""
    out = {}
    for g in DELTA_GROUPS:
        m = np.ones(len(scores), bool) if g == 'ALL' else (basins == g)
        out[g] = float(np.quantile(scores[m], 0.80)) if m.sum() >= 50 else None
    return out


def oof_quantiles(X, y, groups, params):
    oof = {q: np.zeros(len(y)) for q in QUANTILES}
    for q in QUANTILES:
        for tr, te in GKF.split(X, groups=groups):
            reg = HistGradientBoostingRegressor(loss='quantile', quantile=q, **params)
            reg.fit(X.iloc[tr], y[tr])
            oof[q][te] = reg.predict(X.iloc[te])
    return oof


def pick_t1(cal_oof, y):
    """Phase 9 rule: walk thresholds upward, keep the last one whose train-OOF POD is still >= 0.70."""
    n_ev = int(y.sum())
    t1, pod = None, None
    for t in np.sort(np.unique(cal_oof)):
        p = float(((cal_oof >= t) & (y == 1)).sum() / n_ev)
        if p < POD_TARGET:
            break
        t1, pod = float(t), p
    return t1, pod


# -----------------------------------------------------------------------------
def fit_forecast(tr):
    print("\n" + "=" * 80 + "\n1. FORECAST REGRESSORS M3 / M4\n" + "=" * 80)
    for h in HORIZONS:
        for targ in TARGETS:
            col = f'target_{targ}_{h}h'
            sub = tr[tr[col].notna()]
            for tag, feats in [('m3_hist', HISTORY_FEATURES_GLOBAL), ('m4_era5', ALL_FEATURES_GLOBAL)]:
                reg = HistGradientBoostingRegressor(**HGB_REG).fit(sub[feats], sub[col])
                dump(reg, f"forecast_{tag}_{targ}_{h}h.joblib")
            print(f"  • +{h}h {targ}: {len(sub):,} train rows, M3 + M4 saved")


def fit_cqr(tr):
    print("\n" + "=" * 80 + "\n2. CONFORMAL QUANTILE MODELS + PER-BASIN DELTAS\n" + "=" * 80)
    deltas = {}
    for h in HORIZONS:
        deltas[str(h)] = {}
        for targ in TARGETS:
            col = f'target_{targ}_{h}h'
            sub = tr[tr[col].notna()].reset_index(drop=True)
            X, y = sub[ALL_FEATURES_GLOBAL], sub[col].values
            oof = oof_quantiles(X, y, sub['ibtracs_sid'], HGB_REG)
            e = np.maximum(oof[0.10] - y, y - oof[0.90])
            deltas[str(h)][targ] = basin_deltas(e, sub['basin_model'].values)
            for q in QUANTILES:
                reg = HistGradientBoostingRegressor(loss='quantile', quantile=q, **HGB_REG).fit(X, y)
                dump(reg, f"cqr_reg_{targ}_{h}h_q{int(q * 100):02d}.joblib")
            d = deltas[str(h)][targ]
            print(f"  • +{h}h {targ}: deltas " + ", ".join(f"{k} {v:.1f}" for k, v in d.items() if v is not None))
    dump(deltas, "cqr_deltas.json")
    return deltas


def fit_ri(tr):
    print("\n" + "=" * 80 + "\n3. RAPID INTENSIFICATION (CLEAN + NOISY INPUTS) AND t1\n" + "=" * 80)
    noisy_all = noisy_wind_features(tr)               # noise drawn once over all train rows, as phase10a
    m = tr['lat_lead_24h'].notna() & tr['wind_lead_24h'].notna() & tr['USA_WIND'].notna()
    sub = tr[m].reset_index(drop=True)
    nz = noisy_all[m.values].reset_index(drop=True)
    y = sub['rapid_intensification'].astype(int).values
    groups = sub['ibtracs_sid']
    print(f"  • {len(sub):,} train rows, {y.sum():,} RI events ({y.mean():.1%})")

    thresholds = {'l2_threshold_wind_kt': 64.0}
    for mode in ['clean', 'noisy']:
        X = sub[ALL_FEATURES_GLOBAL].copy()
        if mode == 'noisy':
            for c in nz.columns:
                X[c] = nz[c].values
        oof = np.zeros(len(y))
        for a, b in GKF.split(X, groups=groups):
            clf = HistGradientBoostingClassifier(**HGB_RI).fit(X.iloc[a], y[a])
            oof[b] = clf.predict_proba(X.iloc[b])[:, 1]
        iso = IsotonicRegression(out_of_bounds='clip').fit(oof, y)
        t1, pod = pick_t1(np.clip(iso.predict(oof), 0, 1), y)
        thresholds[f't1_{mode}'] = t1
        clf = HistGradientBoostingClassifier(**HGB_RI).fit(X, y)
        dump(clf, f"ri_classifier_full_{mode}.joblib")
        dump(iso, f"ri_isotonic_calibrator_{mode}.joblib")
        from sklearn.metrics import roc_auc_score
        print(f"  • {mode}: train-OOF ROC-AUC {roc_auc_score(y, oof):.3f}; t1 = {t1:.6f} (OOF POD {pod:.1%})")

        if mode == 'noisy':
            # Noisy +24 h wind quantiles: target measured from the noisy current wind (phase10a rule)
            yq = sub['wind_lead_24h'].values - nz['current_usa_wind'].values
            ok = ~np.isnan(yq)
            Xq, yq, gq = X[ok].reset_index(drop=True), yq[ok], groups[ok].reset_index(drop=True)
            oofq = oof_quantiles(Xq, yq, gq, HGB_REG)
            e = np.maximum(oofq[0.10] - yq, yq - oofq[0.90])
            dump(basin_deltas(e, sub.loc[ok, 'basin_model'].values), "noisy_cqr_deltas_24h.json")
            for q in QUANTILES:
                reg = HistGradientBoostingRegressor(loss='quantile', quantile=q, **HGB_REG).fit(Xq, yq)
                dump(reg, f"noisy_cqr_reg_delta_wind_24h_q{int(q * 100):02d}.joblib")
            print(f"  • noisy +24 h wind quantiles saved ({len(yq):,} rows, noise SD {NOISE_SD_KT} kt)")
    dump(thresholds, "alert_thresholds.json")
    return thresholds


def fit_phase(tr):
    print("\n" + "=" * 80 + "\n4. LIFE-CYCLE PHASE CLASSIFIERS\n" + "=" * 80)
    sub = tr[tr['phase_v2'].isin(PHASES_4)].reset_index(drop=True)
    y = sub['phase_v2'].map(PHASE_MAP).values
    dump(HistGradientBoostingClassifier(**HGB_PHASE).fit(sub[HISTORY_FEATURES_GLOBAL], y), "phase_classifier_m2_hist.joblib")
    dump(HistGradientBoostingClassifier(**HGB_PHASE).fit(sub[PHASE_M4_FEATURES], y), "phase_classifier_m4_full.joblib")
    maj = str(sub['phase_v2'].mode()[0])
    dump({'majority_class': maj, 'class_index': PHASE_MAP[maj]}, "phase_majority_class.json")
    print(f"  • {len(sub):,} rated train rows; class shares " +
          ", ".join(f"{p} {s:.1%}" for p, s in sub['phase_v2'].value_counts(normalize=True).items()))


def fit_era5_intensity(tr):
    print("\n" + "=" * 80 + "\n5. ERA5-ONLY INTENSITY REGRESSOR + ERA5 STANDARDIZATION\n" + "=" * 80)
    sub = tr[usable_ir_mask(tr)].reset_index(drop=True)
    reg = HistGradientBoostingRegressor(max_iter=200, early_stopping=True, n_iter_no_change=10,
                                        learning_rate=0.08, max_depth=6, random_state=42)
    dump(reg.fit(sub[ERA5_FEATURES_GLOBAL], sub['USA_WIND'].values), "intensity_era5_only_regressor.joblib")
    st = {'mean': {c: float(sub[c].mean()) for c in ERA5_FEATURES_GLOBAL},
          'std': {c: (float(sub[c].std()) if sub[c].std() >= 1e-6 else 1.0) for c in ERA5_FEATURES_GLOBAL},
          'features': ERA5_FEATURES_GLOBAL}
    dump(st, "era5_standardization.json")
    print(f"  • {len(sub):,} usable-IR train rows")


def main():
    t0 = time.time()
    log = start_log('phase12c')
    print(f"Phase 12c tabular fits · {time.strftime('%Y-%m-%d %H:%M:%S')}")
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = load_global_table()
    tr = df[df['split'] == 'train'].reset_index(drop=True)
    assert set(tr['split']) == {'train'}
    print(f"• Train: {len(tr):,} fixes, {tr['ibtracs_sid'].nunique():,} storms "
          f"({', '.join(f'{b} {n}' for b, n in tr.groupby('basin')['ibtracs_sid'].nunique().items())})")

    steps = [fit_forecast, fit_cqr, fit_ri, fit_phase, fit_era5_intensity]
    for f in steps:
        t = time.time()
        f(tr)
        print(f"  [{f.__name__} done in {(time.time() - t) / 60:.1f} min]")

    with open(os.path.join(MODELS_DIR, 'phase12c_summary.json'), 'w') as f:
        json.dump({'generated': time.strftime('%Y-%m-%d %H:%M:%S'), 'n_train_rows': int(len(tr)),
                   'n_train_storms': int(tr['ibtracs_sid'].nunique()), 'artifacts': saved}, f, indent=2)
    print(f"\n• {len(saved)} artifacts in {MODELS_DIR}")
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Log: {log}")


if __name__ == '__main__':
    main()
