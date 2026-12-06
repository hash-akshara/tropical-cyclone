#!/usr/bin/env python3
"""
Phase 12d: Train the Satellite-Intensity Networks on All Basins
===============================================================
Retrains the two network families the live map uses, with the exact architectures and
training recipe of Phase 7b/7c/7d, now on global train crops:
  CNN     IR crop only,           seeds 42, 1, 2, up to 40 epochs, early-stop patience 7
  Fusion  IR crop + 15 ERA5,      seeds 42, 1, 2, up to 60 epochs, early-stop patience 15
  Adam lr 1e-3, wd 1e-4, cosine schedule, Huber(delta 0.1) on wind/100, batch 128,
  random 90-degree rotation + up to 4 px shift augmentation (phase7c.apply_gpu_augmentation).

Crops: same filter as Phase 7b (IR present, <= 5% NaN filled, best-track wind known).
IR normalization (pixel mean/std) and ERA5 standardization come from TRAIN rows only; the
ERA5 stats are the ones phase12c saved (run 12c first).

Kept on purpose (FREEZE_MANIFEST errata 1): the saved epoch is the one with the best
validation MAE, so validation intensity scores are optimistic. The locked test is unaffected.

Memory: crops are held as float16 (~1.6 GB for train) and converted per batch.
Resumable: a finished model (checkpoint + .done.json) is skipped on the next run.

Outputs: outputs/global/models/intensity_{cnn,fusion}_seed{42,1,2}.pt (+ .done.json),
         ir_normalization.parquet, outputs/global/phase12d_val_intensity.parquet, log
Usage:   ./venv-torch/bin/python phase12d_train_intensity.py                 # all 6 networks
         ./venv-torch/bin/python phase12d_train_intensity.py --only cnn42    # one network
         ./venv-torch/bin/python phase12d_train_intensity.py --only cnn42 --max-epochs 1   # timing check
"""

import os
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from phase7c_advanced_intensity import IntensityCNN, FusionIntensityModel, apply_gpu_augmentation
from phase12_common import (
    MODELS_DIR, GLOBAL_DIR, ERA5_FEATURES_GLOBAL, start_log, load_global_table, usable_ir_mask, load_crops
)

RUNS = {
    'cnn42': ('cnn', 42, 40, 7), 'cnn1': ('cnn', 1, 40, 7), 'cnn2': ('cnn', 2, 40, 7),
    'fusion42': ('fusion', 42, 60, 15), 'fusion1': ('fusion', 1, 60, 15), 'fusion2': ('fusion', 2, 60, 15),
}
BATCH = 128


def predict(model, kind, X, E, mean, std, device):
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(X), 512):
            bx = ((torch.from_numpy(X[b:b + 512]).float() - mean) / std).unsqueeze(1).to(device)
            y = model(bx, torch.from_numpy(E[b:b + 512]).to(device)) if kind == 'fusion' else model(bx)
            out.append(y.float().cpu().numpy().ravel() * 100.0)
    return np.concatenate(out)


def train_one(name, kind, seed, max_epochs, patience, data, device, smoke=False):
    ckpt = os.path.join(MODELS_DIR, f"intensity_{kind}_seed{seed}.pt")
    done = ckpt + '.done.json'
    Xtr, Etr, ytr, Xva, Eva, yva, mean, std = data
    if os.path.exists(ckpt) and os.path.exists(done):
        print(f"• {name}: already trained ({json.load(open(done))}), skipping")
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = (FusionIntensityModel if kind == 'fusion' else IntensityCNN)(dropout_rate=0.3).to(device)
    crit = nn.HuberLoss(delta=0.1)
    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)
    ytr_t = torch.from_numpy((ytr / 100.0).astype(np.float32)).unsqueeze(1)
    best, best_ep, wait, hist = np.inf, -1, 0, []
    print(f"\n--- {name}: {kind} seed {seed}, up to {max_epochs} epochs, patience {patience}, "
          f"{len(Xtr):,} train / {len(Xva):,} val crops, device {device} ---")
    for ep in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(Xtr)).numpy()
        for b in range(0, len(perm), BATCH):
            idx = np.sort(perm[b:b + BATCH])
            bx = ((torch.from_numpy(Xtr[idx]).float() - mean) / std).unsqueeze(1).to(device)
            bx = apply_gpu_augmentation(bx)
            by = ytr_t[idx].to(device)
            opt.zero_grad(set_to_none=True)
            out = model(bx, torch.from_numpy(Etr[idx]).to(device)) if kind == 'fusion' else model(bx)
            loss = crit(out, by)
            loss.backward()
            opt.step()
        sched.step()
        mae = float(np.mean(np.abs(predict(model, kind, Xva, Eva, mean, std, device) - yva)))
        hist.append({'epoch': ep, 'val_mae': mae, 'sec': round(time.time() - t0, 1)})
        tag = ''
        if mae < best:
            best, best_ep, wait = mae, ep, 0
            torch.save(model.state_dict(), ckpt)
            tag = ' [best]'
        else:
            wait += 1
        print(f"  epoch {ep:2d}: val MAE {mae:5.2f} kt (best {best:5.2f} @ {best_ep}) [{time.time() - t0:5.0f}s]{tag}")
        if wait >= patience:
            print(f"  early stop at epoch {ep}")
            break
    if smoke:
        print(f"  [smoke run: {name} not marked finished; the full run will retrain it from scratch]")
        return
    with open(done, 'w') as f:
        json.dump({'best_epoch': best_ep, 'best_val_mae': round(best, 3), 'epochs_run': len(hist)}, f)
    with open(ckpt.replace('.pt', '_history.json'), 'w') as f:
        json.dump(hist, f)
    print(f"  [x] {name}: best epoch {best_ep}, val MAE {best:.2f} kt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', choices=list(RUNS), help='train only these networks')
    ap.add_argument('--max-epochs', type=int, help='timing/smoke check only: cap epochs and do NOT mark the networks finished')
    args = ap.parse_args()
    t_all = time.time()
    log = start_log('phase12d')
    print(f"Phase 12d intensity networks · {time.strftime('%Y-%m-%d %H:%M:%S')}")
    st_path = os.path.join(MODELS_DIR, 'era5_standardization.json')
    if not os.path.exists(st_path):
        raise SystemExit("Run phase12c_fit_tabular.py first (it saves the ERA5 standardization)")
    st = json.load(open(st_path))
    assert st['features'] == ERA5_FEATURES_GLOBAL

    df = load_global_table()
    df = df[usable_ir_mask(df) & df['split'].isin(['train', 'val'])].reset_index(drop=True)
    tr, va = df[df['split'] == 'train'].reset_index(drop=True), df[df['split'] == 'val'].reset_index(drop=True)
    print(f"• Usable crops: train {len(tr):,}, val {len(va):,}")
    t = time.time()
    Xtr, Xva = load_crops(tr), load_crops(va)
    print(f"• Loaded crops in {time.time() - t:.0f}s ({(Xtr.nbytes + Xva.nbytes) / 1e9:.2f} GB as float16)")

    # IR normalization on train pixels only (Phase 7b rule)
    s, ss, n = 0.0, 0.0, 0
    for i in range(0, len(Xtr), 4000):
        c = Xtr[i:i + 4000].astype(np.float64)
        s += c.sum(); ss += (c ** 2).sum(); n += c.size
    mean = s / n
    std = float(np.sqrt(ss / n - mean ** 2))
    pd.DataFrame([{'train_mean_k': mean, 'train_std_k': std}]).to_parquet(os.path.join(MODELS_DIR, 'ir_normalization.parquet'))
    print(f"• IR pixel mean {mean:.3f} K, std {std:.3f} K (train only)")

    em = np.array([st['mean'][c] for c in ERA5_FEATURES_GLOBAL], dtype=np.float32)
    es = np.array([st['std'][c] for c in ERA5_FEATURES_GLOBAL], dtype=np.float32)
    Etr = ((tr[ERA5_FEATURES_GLOBAL].values.astype(np.float32) - em) / es)
    Eva = ((va[ERA5_FEATURES_GLOBAL].values.astype(np.float32) - em) / es)
    ytr, yva = tr['USA_WIND'].values.astype(np.float32), va['USA_WIND'].values.astype(np.float32)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    data = (Xtr, Etr, ytr, Xva, Eva, yva, float(mean), std)

    for name in (args.only or list(RUNS)):
        kind, seed, ep, pat = RUNS[name]
        ep = min(ep, args.max_epochs) if args.max_epochs else ep
        train_one(name, kind, seed, ep, pat, data, device, smoke=bool(args.max_epochs))

    # Validation predictions for the 12f report (ensemble = mean of the 3 seeds)
    if all(os.path.exists(os.path.join(MODELS_DIR, f"intensity_{k}_seed{s}.pt.done.json")) for k, s, _, _ in RUNS.values()):
        out = va[['row_key', 'ibtracs_sid', 'basin', 'USA_WIND']].copy()
        for kind in ['cnn', 'fusion']:
            preds = []
            for seed in [42, 1, 2]:
                m = (FusionIntensityModel if kind == 'fusion' else IntensityCNN)(dropout_rate=0.3).to(device)
                m.load_state_dict(torch.load(os.path.join(MODELS_DIR, f"intensity_{kind}_seed{seed}.pt"), map_location=device))
                preds.append(predict(m, kind, Xva, Eva, float(mean), std, device))
            out[f'{kind}_intensity_kt'] = np.mean(preds, axis=0)
        out.to_parquet(os.path.join(GLOBAL_DIR, 'phase12d_val_intensity.parquet'), index=False)
        print("\n• Validation MAE (ensemble of 3 seeds, epoch picked on val so optimistic):")
        for kind in ['cnn', 'fusion']:
            e = (out[f'{kind}_intensity_kt'] - out['USA_WIND']).abs()
            print(f"  {kind:6s}: pooled {e.mean():.2f} kt | " + ", ".join(f"{b} {g.mean():.2f}" for b, g in e.groupby(out['basin'])))
    print(f"Done in {(time.time() - t_all) / 60:.1f} min. Log: {log}")


if __name__ == '__main__':
    main()
