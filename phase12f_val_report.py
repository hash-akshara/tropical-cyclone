#!/usr/bin/env python3
"""
Phase 12f: Validation Report, Global Models vs the Indian-Ocean Models
======================================================================
Scores the frozen global models (outputs/frozen_global/) and, on the very same rows, the old
Indian-Ocean frozen models (outputs/frozen/, exactly as Phase 11 / the live map ran them), on the
VALIDATION split only, per basin. Test rows are never loaded.

Caveats printed in the report:
  - Val was used to pick the CNN/Fusion epoch, so intensity val scores are optimistic.
  - For the old models, non-IO val storms are out-of-sample (as in Phase 11); IO val is their own val.

Outputs: outputs/global/phase12f_val_report.md, phase12f_val_skill.json, phase12f_val_predictions.parquet, log
Usage:   ./venv-torch/bin/python phase12f_val_report.py      (~5 min)
"""

import os
import json
import time
import numpy as np
import pandas as pd

import phase11_cross_basin_eval as p11
from phase12_common import FROZEN_GLOBAL_DIR, GLOBAL_DIR, start_log, load_global_table, load_crops
from phase12_predict import predict_global

GROUPS = ['NI', 'SI', 'WP', 'EP', 'NA', 'SP']


def old_predictions(df, crops):
    """Old IO-only models, with the inputs the live map gives them (Phase 11 rules)."""
    o = df.copy()
    o['consensus_basin'] = o['basin']
    o['is_si'] = ((o['basin'] == 'SI') | (~o['basin'].isin(['NI', 'SI']) & (o['LAT'] < 0))).astype(float)
    o, _ = p11.predict_all(o)
    for k, v in p11.IntensityRunner().predict(crops, o).items():
        o[k] = np.where(o['ir_all_missing'].astype(bool), np.nan, v)
    return o


def score(df):
    out = {}
    for g in GROUPS:
        sub = df[df['basin_model'] == g]
        if len(sub):
            out[g] = p11.score_group(sub)
    out['NON_IO'] = p11.score_group(df[~df['basin'].isin(['NI', 'SI'])])
    out['IO'] = p11.score_group(df[df['basin'].isin(['NI', 'SI'])])
    out['ALL'] = p11.score_group(df)
    return out


def fmt(v, d=1, pct=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '—'
    return f"{v:.{d}f}{'%' if pct else ''}"


def write_report(new, old, path, meta):
    L = ["# Phase 12f: validation, global models vs Indian-Ocean models", "",
         f"Generated {meta['generated']}. Validation split only, test locked. Same rows for both model sets.", "",
         "- **New** = `outputs/frozen_global/` (trained on all basins).",
         "- **Old** = `outputs/frozen/` (trained on Indian Ocean only), run the way the live map runs it.",
         "- Intensity: the networks' epoch was picked on this val split, so those numbers are optimistic.", ""]
    keys = list(new.keys())
    L += ["## Coverage", "", "| Group | Storms | Fixes |", "|---|---:|---:|"]
    L += [f"| {k} | {new[k]['storms']:,} | {new[k]['rows']:,} |" for k in keys]
    for h in ['+6h', '+12h', '+24h']:
        L += ["", f"## {h} forecast (old → new)", "",
              "| Group | Track M4 km | Const. vel. km | Skill vs CV | Map wind MAE kt | Persistence kt | Wind bias kt | Wind 80% cover | Inside map circle |",
              "|---|---|---:|---|---|---:|---|---|---|"]
        for k in keys:
            n, o = new[k]['forecast'].get(h), old[k]['forecast'].get(h)
            if not n:
                continue
            L.append(f"| {k} | {fmt(o['m4_track_km'])} → **{fmt(n['m4_track_km'])}** | {fmt(n['const_velocity_track_km'])} | "
                     f"{fmt(o['m4_track_skill_vs_cv_pct'], pct=True)} → **{fmt(n['m4_track_skill_vs_cv_pct'], pct=True)}** | "
                     f"{fmt(o['map_wind_mae_kt'])} → **{fmt(n['map_wind_mae_kt'])}** | {fmt(n['persistence_wind_mae_kt'])} | "
                     f"{fmt(o['map_wind_bias_kt'])} → **{fmt(n['map_wind_bias_kt'])}** | "
                     f"{fmt(o['cqr80_coverage_delta_wind_pct'], pct=True)} → **{fmt(n['cqr80_coverage_delta_wind_pct'], pct=True)}** | "
                     f"{fmt(o['map_circle_hit_pct'], pct=True)} → **{fmt(n['map_circle_hit_pct'], pct=True)}** |")
    L += ["", "## Rapid intensification and alerts, +24h (old → new)", "",
          "| Group | RI events | ROC-AUC | PR-AUC | L1 POD / FAR | L2 POD / FAR (onset ≥64 kt) |", "|---|---:|---|---|---|---|"]
    for k in keys:
        n, o = new[k]['ri_alerts'], old[k]['ri_alerts']
        L.append(f"| {k} | {n['events']:,} | {fmt(o.get('roc_auc'), 3)} → **{fmt(n.get('roc_auc'), 3)}** | "
                 f"{fmt(o.get('pr_auc'), 3)} → **{fmt(n.get('pr_auc'), 3)}** | "
                 f"{fmt(o['L1_on_RI']['pod'], 2)} / {fmt(o['L1_on_RI']['far'], 2)} → **{fmt(n['L1_on_RI']['pod'], 2)} / {fmt(n['L1_on_RI']['far'], 2)}** | "
                 f"{fmt(o['L2_on_hurricane_onset']['pod'], 2)} / {fmt(o['L2_on_hurricane_onset']['far'], 2)} → "
                 f"**{fmt(n['L2_on_hurricane_onset']['pod'], 2)} / {fmt(n['L2_on_hurricane_onset']['far'], 2)}** |")
    L += ["", "## Life-cycle phase and satellite intensity (old → new)", "",
          "| Group | Phase M4 acc | Phase M4 macro-F1 | Fusion MAE kt | Fusion bias kt | CNN MAE kt | ERA5-only MAE kt |", "|---|---|---|---|---|---|---|"]
    for k in keys:
        n, o = new[k], old[k]
        pn, po, i_n, i_o = n.get('phase', {}), o.get('phase', {}), n.get('intensity', {}), o.get('intensity', {})
        L.append(f"| {k} | {fmt(po.get('phase_m4_accuracy_pct'), pct=True)} → **{fmt(pn.get('phase_m4_accuracy_pct'), pct=True)}** | "
                 f"{fmt(po.get('phase_m4_macro_f1'), 3)} → **{fmt(pn.get('phase_m4_macro_f1'), 3)}** | "
                 f"{fmt(i_o.get('fusion_mae_kt'))} → **{fmt(i_n.get('fusion_mae_kt'))}** | {fmt(i_o.get('fusion_bias_kt'))} → **{fmt(i_n.get('fusion_bias_kt'))}** | "
                 f"{fmt(i_o.get('cnn_mae_kt'))} → **{fmt(i_n.get('cnn_mae_kt'))}** | {fmt(i_o.get('era5_only_mae_kt'))} → **{fmt(i_n.get('era5_only_mae_kt'))}** |")
    with open(path, 'w') as f:
        f.write("\n".join(L) + "\n")


def main():
    t0 = time.time()
    log = start_log('phase12f')
    print(f"Phase 12f validation report · {time.strftime('%Y-%m-%d %H:%M:%S')}")
    if not os.path.exists(os.path.join(FROZEN_GLOBAL_DIR, 'alert_thresholds.json')):
        raise SystemExit("outputs/frozen_global/ not found: run phase12e_freeze_global.py first")
    df = load_global_table()
    va = df[df['split'] == 'val'].reset_index(drop=True)
    assert set(va['split']) == {'val'}
    print(f"• Val: {len(va):,} fixes, {va['ibtracs_sid'].nunique():,} storms")
    crops = load_crops(va)
    new = predict_global(va, FROZEN_GLOBAL_DIR, crops)
    old = old_predictions(va, crops)
    s_new, s_old = score(new), score(old)
    meta = {'generated': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(os.path.join(GLOBAL_DIR, 'phase12f_val_skill.json'), 'w') as f:
        json.dump(p11.clean_json({'meta': meta, 'new_global': s_new, 'old_io': s_old}), f, indent=2)
    keep = ['row_key', 'ibtracs_sid', 'basin', 'time', 'LAT', 'LON', 'USA_WIND'] + \
        [c for c in new.columns if c.startswith(('m4_', 'map_', 'ri_prob', 'alert_', 'phase_m', 'fusion_int', 'cnn_int', 'era5_only_int'))]
    new[keep].to_parquet(os.path.join(GLOBAL_DIR, 'phase12f_val_predictions.parquet'), index=False)
    rp = os.path.join(GLOBAL_DIR, 'phase12f_val_report.md')
    write_report(s_new, s_old, rp, meta)
    print(open(rp).read())
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Log: {log}")


if __name__ == '__main__':
    main()
