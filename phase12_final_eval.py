#!/usr/bin/env python3
"""
Phase 12g: One-Time Locked Test Evaluation of the Global Models
===============================================================
Runs the pre-registered protocol in FREEZE_MANIFEST_GLOBAL.md Section 5 exactly once:
  - refuses to run unless outputs/global/FINAL_TEST_RUN_GLOBAL_APPROVED.txt exists (you create it)
  - refuses to run if outputs/global/FINAL_TEST_RUN_GLOBAL_DONE.lock exists (already run)
  - re-hashes every artifact in outputs/frozen_global/ against the manifest before scoring
  - scores the global models AND the old Indian-Ocean models on the same test rows, per basin
  - writes the lock file at the end, so the test split cannot be re-scored after tuning

Outputs (outputs/global/): phase12_test_report.md, phase12_test_skill.json (also the live map's
new basin file), phase12_test_predictions.parquet, log, FINAL_TEST_RUN_GLOBAL_DONE.lock

Usage:
  touch outputs/global/FINAL_TEST_RUN_GLOBAL_APPROVED.txt
  ./venv-torch/bin/python phase12_final_eval.py
"""

import os
import re
import json
import time
import pandas as pd

import phase11_cross_basin_eval as p11
from phase12_common import FROZEN_GLOBAL_DIR, GLOBAL_DIR, PROJECT_ROOT, start_log, load_global_table, load_crops, sha256_file
from phase12_predict import predict_global
from phase12f_val_report import old_predictions, score, write_report

APPROVAL = os.path.join(GLOBAL_DIR, "FINAL_TEST_RUN_GLOBAL_APPROVED.txt")
LOCK = os.path.join(GLOBAL_DIR, "FINAL_TEST_RUN_GLOBAL_DONE.lock")
MANIFEST = os.path.join(PROJECT_ROOT, "FREEZE_MANIFEST_GLOBAL.md")
MIN_TEST_STORMS = 20


def verify_hashes():
    rows = re.findall(r"\| `([^`]+)` \| [\d,]+ \| `([0-9a-f]{64})` \|", open(MANIFEST).read())
    assert rows, "No artifact hashes found in FREEZE_MANIFEST_GLOBAL.md"
    bad = [n for n, h in rows if sha256_file(os.path.join(FROZEN_GLOBAL_DIR, n)) != h]
    if bad:
        raise SystemExit(f"Frozen artifacts changed since the freeze: {bad}")
    split_hash = re.search(r"split_assignment_global\.parquet`, SHA-256 `([0-9a-f]{64})`", open(MANIFEST).read()).group(1)
    if sha256_file(os.path.join(GLOBAL_DIR, 'split_assignment_global.parquet')) != split_hash:
        raise SystemExit("Split table changed since the freeze")
    print(f"• {len(rows)} frozen artifacts and the split table match the manifest hashes")


def main():
    if os.path.exists(LOCK):
        raise SystemExit(f"Test run already done ({open(LOCK).read().strip()}). The test split is locked.")
    if not os.path.exists(APPROVAL):
        raise SystemExit(f"Not approved: create {APPROVAL} to run the one-time test evaluation.")
    t0 = time.time()
    log = start_log('phase12_final_eval')
    print(f"Phase 12 final test evaluation · {time.strftime('%Y-%m-%d %H:%M:%S')}")
    verify_hashes()
    df = load_global_table(allow_test=True)
    te = df[df['split'] == 'test'].reset_index(drop=True)
    print(f"• Test: {len(te):,} fixes, {te['ibtracs_sid'].nunique():,} storms")
    crops = load_crops(te)
    new = predict_global(te, FROZEN_GLOBAL_DIR, crops)
    old = old_predictions(te, crops)
    s_new, s_old = score(new), score(old)
    for b, r in s_new.items():
        r['status'] = 'trained' if r['storms'] >= MIN_TEST_STORMS else 'limited'
    meta = {'generated': time.strftime('%Y-%m-%d %H:%M:%S'), 'split': 'test', 'models': 'outputs/frozen_global',
            'min_test_storms': MIN_TEST_STORMS}
    with open(os.path.join(GLOBAL_DIR, 'phase12_test_skill.json'), 'w') as f:
        json.dump(p11.clean_json({'meta': meta, 'basins': s_new, 'old_io_models': s_old}), f, indent=2)
    keep = ['row_key', 'ibtracs_sid', 'basin', 'time', 'LAT', 'LON', 'USA_WIND'] + \
        [c for c in new.columns if c.startswith(('m4_', 'map_', 'ri_prob', 'alert_', 'phase_m', 'fusion_int', 'cnn_int', 'era5_only_int'))]
    new[keep].to_parquet(os.path.join(GLOBAL_DIR, 'phase12_test_predictions.parquet'), index=False)
    rp = os.path.join(GLOBAL_DIR, 'phase12_test_report.md')
    write_report(s_new, s_old, rp, meta)
    txt = open(rp).read().replace("validation, global models", "LOCKED TEST, global models").replace(
        "Validation split only, test locked.", "Test split, one-time run.")
    open(rp, 'w').write(txt)
    with open(LOCK, 'w') as f:
        f.write(f"Phase 12 global test run completed {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    print(txt)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Lock written: {LOCK}. Log: {log}")


if __name__ == '__main__':
    main()
