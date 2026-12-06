#!/usr/bin/env python3
"""
Refit Life-Cycle Phase Classifiers with Corrected Feature Join (v2)
===================================================================
The frozen phase_classifier_m4_full.joblib was fitted with ERA5 / IR-stat features joined
by position after unlocated rows were dropped, so ~17% of train rows carried another row's
features (see FREEZE_MANIFEST.md Section 6, item 3). phase10a_freeze_models.py is fixed;
this script refits the phase models with that fix WITHOUT touching outputs/frozen/:

- Writes phase_classifier_m2_hist.joblib, phase_classifier_m4_full.joblib and
  phase_majority_class.json to outputs/frozen_v2/ (train split only, same hyperparameters).
- Compares frozen vs v2 on the VALIDATION split only. The test split is never loaded,
  and the one-shot Phase 10 test lock is left alone.

Usage:
    python refit_phase_m4_v2.py
"""

import os
os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib_cache'
import time

import phase10a_freeze_models as freeze
import phase10_final_eval as final_eval

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
FROZEN_DIR = os.path.join(PROJECT_ROOT, "outputs", "frozen")
FROZEN_V2_DIR = os.path.join(PROJECT_ROOT, "outputs", "frozen_v2")


def main():
    t0 = time.time()
    os.makedirs(FROZEN_V2_DIR, exist_ok=True)

    # 1. Refit Models 2 & 4 on train only, redirected to the v2 folder
    # Why: freeze_phase_models() writes to its module-level FROZEN_DIR, so point that at v2
    freeze.FROZEN_DIR = FROZEN_V2_DIR
    saved = freeze.freeze_phase_models()
    print("\n• v2 artifacts (SHA-256):")
    for p in saved:
        print(f"  {os.path.relpath(p, PROJECT_ROOT)}  {freeze.sha256_file(p)}")

    # 2. Validation-only comparison: frozen vs v2
    eval_df, _, _, _ = final_eval.load_evaluation_data('val')
    for label, folder in [("FROZEN (misaligned M4)", FROZEN_DIR), ("V2 (corrected join)", FROZEN_V2_DIR)]:
        print("\n" + "#" * 80)
        print(f"# VALIDATION PHASE METRICS: {label}")
        print("#" * 80)
        final_eval.FROZEN_DIR = folder
        final_eval.evaluate_phases(eval_df)

    print(f"\n[x] Done in {time.time() - t0:.1f}s. outputs/frozen/ was not modified.")


if __name__ == '__main__':
    main()
