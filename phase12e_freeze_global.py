#!/usr/bin/env python3
"""
Phase 12e: Freeze the Global Models
===================================
Copies every Phase 12c/12d artifact from outputs/global/models/ into outputs/frozen_global/,
hashes each file, and writes FREEZE_MANIFEST_GLOBAL.md (split hash, package versions, feature
lists, inventory, pre-registered test protocol). This happens BEFORE the test split is opened.

The Indian-Ocean freeze (outputs/frozen/, FREEZE_MANIFEST.md) is not touched, so it stays
available as a fallback. Re-freezing over an existing outputs/frozen_global/ is refused.

Usage: ./venv-torch/bin/python phase12e_freeze_global.py
"""

import os
import sys
import json
import shutil
import platform
import numpy as np
import pandas as pd

from phase12_common import (
    MODELS_DIR, FROZEN_GLOBAL_DIR, SPLIT_PATH, TABLE_PATH, PROJECT_ROOT, HORIZONS, TARGETS,
    HISTORY_FEATURES_GLOBAL, ERA5_FEATURES_GLOBAL, IR_STAT_COLS, PHASE_M4_FEATURES, HGB_REG, HGB_RI, HGB_PHASE,
    sha256_file,
)

MANIFEST = os.path.join(PROJECT_ROOT, "FREEZE_MANIFEST_GLOBAL.md")


def expected_artifacts():
    names = []
    for h in HORIZONS:
        for t in TARGETS:
            names += [f"forecast_m3_hist_{t}_{h}h.joblib", f"forecast_m4_era5_{t}_{h}h.joblib"]
            names += [f"cqr_reg_{t}_{h}h_q{q}.joblib" for q in ('10', '50', '90')]
    names += ["cqr_deltas.json", "alert_thresholds.json", "noisy_cqr_deltas_24h.json"]
    names += [f"ri_classifier_full_{m}.joblib" for m in ('clean', 'noisy')]
    names += [f"ri_isotonic_calibrator_{m}.joblib" for m in ('clean', 'noisy')]
    names += [f"noisy_cqr_reg_delta_wind_24h_q{q}.joblib" for q in ('10', '50', '90')]
    names += ["phase_classifier_m2_hist.joblib", "phase_classifier_m4_full.joblib", "phase_majority_class.json"]
    names += ["intensity_era5_only_regressor.joblib", "era5_standardization.json", "ir_normalization.parquet"]
    names += [f"intensity_{k}_seed{s}.pt" for k in ('cnn', 'fusion') for s in (42, 1, 2)]
    return names


def versions():
    out = {'python': sys.version.split()[0], 'platform': platform.platform()}
    for mod in ['numpy', 'pandas', 'sklearn', 'scipy', 'torch', 'joblib']:
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = 'not installed'
    return out


def main():
    if os.path.exists(FROZEN_GLOBAL_DIR):
        raise SystemExit(f"{FROZEN_GLOBAL_DIR} already exists; a freeze is one-shot. Move it aside yourself if you really mean to refreeze.")
    names = expected_artifacts()
    missing = [n for n in names if not os.path.exists(os.path.join(MODELS_DIR, n))]
    if missing:
        raise SystemExit(f"Missing {len(missing)} artifacts in {MODELS_DIR} (run 12c and 12d first): {missing[:8]}")
    not_done = [n for n in names if n.endswith('.pt') and not os.path.exists(os.path.join(MODELS_DIR, n + '.done.json'))]
    if not_done:
        raise SystemExit(f"Networks still training or interrupted: {not_done}")

    os.makedirs(FROZEN_GLOBAL_DIR)
    rows = []
    for n in names:
        dst = os.path.join(FROZEN_GLOBAL_DIR, n)
        shutil.copy2(os.path.join(MODELS_DIR, n), dst)
        rows.append((n, os.path.getsize(dst), sha256_file(dst)))
    train_info = {n: json.load(open(os.path.join(MODELS_DIR, n + '.done.json'))) for n in names if n.endswith('.pt')}

    split = pd.read_parquet(SPLIT_PATH)
    storms = pd.crosstab(split['basin'], split['split'], margins=True)
    thr = json.load(open(os.path.join(FROZEN_GLOBAL_DIR, 'alert_thresholds.json')))
    v = versions()

    L = ["# Phase 12 Global Model Freeze Manifest", "",
         "All models below were fitted on the **global train split only** (all basins). The test split was not "
         "opened, loaded, scored or inspected before this freeze. The Indian-Ocean freeze (`outputs/frozen/`, "
         "`FREEZE_MANIFEST.md`) is unchanged.", "",
         f"Frozen: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}", "",
         "## 1. Split & environment", "",
         f"- Split table: `outputs/global/split_assignment_global.parquet`, SHA-256 `{sha256_file(SPLIT_PATH)}`",
         f"- Row table: `outputs/global/global_table.parquet`, SHA-256 `{sha256_file(TABLE_PATH)}`",
         "- Indian Ocean storms keep their Phase 4a split; other basins: seeded (42) 70/15/15 split stratified by "
         "basin x reached RI x reached 64 kt; the 2 South Atlantic storms are in train.",
         "- Phase 11 scored the old frozen models on all non-IO storms (including today's test storms). Nothing "
         "was fitted or tuned on those scores.",
         "- Refreeze note (2026-11-19): a first freeze (kept in `outputs/frozen_global_v0_cnn42_1epoch/`) wrongly "
         "included the 1-epoch timing-check CNN for seed 42. That CNN was retrained in full and everything refrozen "
         "here. The test split was still locked; only the validation report had been run." if os.path.isdir(
             os.path.join(PROJECT_ROOT, 'outputs', 'frozen_global_v0_cnn42_1epoch')) else "", "",
         "Storms by basin and split:", "", "```", storms.to_string(), "```", "",
         "Package versions: " + ", ".join(f"`{k}` {val}" for k, val in v.items()), "",
         "## 2. Hyperparameters & thresholds", "",
         f"- Forecast / CQR / noisy regressors: `{HGB_REG}`",
         f"- RI classifiers: `{HGB_RI}`",
         f"- Phase classifiers: `{HGB_PHASE}`",
         "- ERA5-only intensity: max_iter=200, otherwise as forecast regressors",
         "- CNN: up to 40 epochs, patience 7; Fusion: up to 60 epochs, patience 15; seeds 42/1/2; epoch picked on val MAE",
         f"- t1_clean = `{thr['t1_clean']:.6f}`, t1_noisy = `{thr['t1_noisy']:.6f}` (re-derived on train OOF, POD >= 0.70); "
         f"L2: +24 h q90 wind >= {thr['l2_threshold_wind_kt']} kt; B1: V >= 50 kt; B2: V >= 35 kt and 12 h change >= 10 kt",
         "- CQR widening deltas are per basin (NI, SI, WP, EP, NA, SP; SA uses SP) plus pooled ALL", "",
         "## 3. Feature lists", "",
         f"- History ({len(HISTORY_FEATURES_GLOBAL)}): `{HISTORY_FEATURES_GLOBAL}`",
         f"- ERA5 ({len(ERA5_FEATURES_GLOBAL)}): `{ERA5_FEATURES_GLOBAL}` (`vort850_cyc_1e5s` = vorticity x sign(lat))",
         f"- IR stats ({len(IR_STAT_COLS)}): `{IR_STAT_COLS}`",
         f"- Phase Model 4: history + ERA5 + IR stats ({len(PHASE_M4_FEATURES)})", "",
         "## 4. Artifact inventory", "", "| File | Bytes | SHA-256 |", "|---|---:|---|"]
    L += [f"| `{n}` | {s:,} | `{h}` |" for n, s, h in rows]
    L += ["", "Network training record (best epoch on val):", ""]
    L += [f"- `{n}`: {info}" for n, info in train_info.items()]
    L += ["", "## 5. Pre-registered test protocol (one run, needs approval file)", "",
          "Reported pooled, per basin (NI, SI, WP, EP, NA, SP) and for the IO-only subset (comparable to Phase 10):",
          "1. Track error (mean, median km) and wind MAE / bias at +6/+12/+24 h for persistence, constant velocity, M3, M4 and the map's CQR median.",
          "2. CQR 80% coverage and mean width per target and horizon.",
          "3. RI (+24 h): ROC-AUC, PR-AUC, Brier skill; L1 vs B2 on RI events; L2 vs B1 on 64 kt onset (POD, FAR, PSS).",
          "4. Satellite intensity: Fusion and CNN ensembles and ERA5-only regressor, MAE / bias / 4-stage accuracy.",
          "5. Life-cycle phase: Model 2 and Model 4 accuracy and macro-F1.",
          "6. Side by side, the old Indian-Ocean frozen models on the same test rows.",
          "The live map's basin labels (`basin_skill.json`) are rebuilt from these test results.", "",
          "## 6. Not refrozen", "",
          "- Scale-free clusters and 48 h cluster classifiers (IO dashboard only) stay in `outputs/frozen/`."]
    with open(MANIFEST, 'w') as f:
        f.write("\n".join(L) + "\n")
    print(f"Frozen {len(rows)} artifacts into {FROZEN_GLOBAL_DIR}")
    print(f"Manifest: {MANIFEST}")


if __name__ == '__main__':
    main()
