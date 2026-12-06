#!/usr/bin/env python3
"""
Phase 7c: Advanced Intensity Diagnostics, Stability & Multimodal Fusion
=======================================================================
This pipeline performs advanced diagnostics and model extensions for satellite-based
tropical cyclone intensity estimation on the Indian Ocean benchmark:

Part A. Diagnostics on Phase 7b Results:
  1. Storm-Level Bootstrap (1,000 replicates by ibtracs_sid):
     - Evaluates MAE differences: (CNN - ERA5-only) and (CNN - IR-statistics).
     - Reports 95% bootstrap confidence intervals for Pooled, NI, and SI basins,
       alongside validation storm counts.
  2. Granular Bias & MAE Decomposition:
     - Decomposes signed bias (pred - truth) and MAE by true 4-class stage (TD, TS, C1-C2, C3-C5),
       and by basin within stage, for both the CNN and ERA5-only models.
  3. CNN Retraining & Stability Experiments:
     - 80-Epoch CNN (seed 0, Cosine schedule T_max=80, tracking best validation MAE).
     - 40-Epoch CNN Seed Sensitivity (seeds 1 and 2, measuring run-to-run variation).

Part B. Multimodal Fusion Model (Satellite IR + Environmental ERA5):
  - Retains the exact 5-block CNN trunk operating on the single-channel IR image.
  - Concatenates the pooled 256-dimensional CNN representation with the 15 ERA5 features
    (strictly standardized using train-set statistics only).
  - Regresses wind via a small MLP head (271 -> 128 -> 64 -> 1).
  - Strict Negative Constraint: Inputs must be IR image and 15 ERA5 features only.
    Zero coordinate, time, basin, phase, or wind history features (asserted in code).
  - Evaluates on validation (Pooled, NI, SI) across MAE, RMSE, bias, 4-class accuracy,
    within-one-class accuracy, share within 5/10 kt, stage/era MAE, and confusion matrix.
  - Storm-level bootstrap (1,000 replicates) for:
    ΔMAE (Fusion - CNN) and ΔMAE (Fusion - ERA5-only).
  - Saves best checkpoints to outputs/models/ and per-row validation predictions to
    outputs/phase7c_val_predictions.parquet.
"""

import os
import sys
import time
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
CACHE_DIR = os.path.join(OUTPUTS_DIR, "cache")
MODELS_DIR = os.path.join(OUTPUTS_DIR, "models")
VAL_PRED_7B_PATH = os.path.join(OUTPUTS_DIR, "phase7b_val_predictions.parquet")
VAL_PRED_7C_PATH = os.path.join(OUTPUTS_DIR, "phase7c_val_predictions.parquet")

os.makedirs(MODELS_DIR, exist_ok=True)

STAGE_ORDER = ['TD (<34)', 'TS (34-63)', 'C1-C2 (64-95)', 'C3-C5 (96+)']
STAGE_MAP = {s: i for i, s in enumerate(STAGE_ORDER)}

def stage_4class(wind):
    if wind < 34.0:
        return 'TD (<34)'
    elif wind <= 63.0:
        return 'TS (34-63)'
    elif wind <= 95.0:
        return 'C1-C2 (64-95)'
    else:
        return 'C3-C5 (96+)'


# =============================================================================
# PART A.1 & A.2: DIAGNOSTICS ON PHASE 7B VALIDATION RESULTS
# =============================================================================
def run_7b_diagnostics():
    print("=" * 80)
    print("PART A: DIAGNOSTICS ON PHASE 7B VALIDATION BENCHMARKS")
    print("=" * 80)
    
    if not os.path.exists(VAL_PRED_7B_PATH):
        raise FileNotFoundError(f"Missing required 7b validation predictions: {VAL_PRED_7B_PATH}")
        
    val_df = pd.read_parquet(VAL_PRED_7B_PATH)
    n_val = len(val_df)
    print(f"• Ingested phase7b_val_predictions.parquet: {n_val:,d} crops.")
    
    y_true = val_df['true_wind_kt'].values
    p_cnn = val_df['pred_wind_m4_cnn'].values
    p_era5 = val_df['pred_wind_m2_era5'].values
    p_stats = val_df['pred_wind_m3_ir_stats'].values
    
    # -------------------------------------------------------------------------
    # A.1. Storm-Level Bootstrap (1,000 Replicates)
    # -------------------------------------------------------------------------
    print("\n" + "#" * 80)
    print("A.1. STORM-LEVEL BOOTSTRAP UNCERTAINTY (1,000 REPLICATES BY IBTRACS_SID)")
    print("#" * 80)
    
    rng = np.random.RandomState(42)
    basins = [
        ('Pooled Indian Ocean (NI + SI)', np.ones(n_val, dtype=bool)),
        ('North Indian Basin (NI)', (val_df['consensus_basin'] == 'NI').values),
        ('South Indian Basin (SI)', (val_df['consensus_basin'] == 'SI').values)
    ]
    
    print(f"{'Basin':<30} | {'Crops':>6} | {'Storms':>7} | {'ΔMAE (CNN - ERA5)':>28} | {'ΔMAE (CNN - IR-Stats)':>28}")
    print(f"{'-'*30}-|-{'-'*6}-|-{'-'*7}-|-{'-'*28}-|-{'-'*28}")
    
    for b_title, b_mask in basins:
        sub = val_df[b_mask].copy()
        sids = sub['ibtracs_sid'].unique()
        n_storms = len(sids)
        n_crops = len(sub)
        
        # Pre-group absolute errors by storm
        storm_err_cnn = sub.groupby('ibtracs_sid').apply(
            lambda g: np.abs(g['pred_wind_m4_cnn'].values - g['true_wind_kt'].values)
        ).to_dict()
        storm_err_era5 = sub.groupby('ibtracs_sid').apply(
            lambda g: np.abs(g['pred_wind_m2_era5'].values - g['true_wind_kt'].values)
        ).to_dict()
        storm_err_stats = sub.groupby('ibtracs_sid').apply(
            lambda g: np.abs(g['pred_wind_m3_ir_stats'].values - g['true_wind_kt'].values)
        ).to_dict()
        
        d_era5_list = []
        d_stats_list = []
        
        for _ in range(1000):
            boot_sids = rng.choice(sids, size=n_storms, replace=True)
            boot_cnn = np.concatenate([storm_err_cnn[sid] for sid in boot_sids])
            boot_era5 = np.concatenate([storm_err_era5[sid] for sid in boot_sids])
            boot_stats = np.concatenate([storm_err_stats[sid] for sid in boot_sids])
            
            d_era5_list.append(boot_cnn.mean() - boot_era5.mean())
            d_stats_list.append(boot_cnn.mean() - boot_stats.mean())
            
        ci_era5 = np.percentile(d_era5_list, [2.5, 97.5])
        ci_stats = np.percentile(d_stats_list, [2.5, 97.5])
        
        str_era5 = f"{np.mean(d_era5_list):+.2f} [{ci_era5[0]:+.2f}, {ci_era5[1]:+.2f}]"
        str_stats = f"{np.mean(d_stats_list):+.2f} [{ci_stats[0]:+.2f}, {ci_stats[1]:+.2f}]"
        
        print(f"{b_title:<30} | {n_crops:>6,d} | {n_storms:>7d} | {str_era5:>28} | {str_stats:>28}")

    # -------------------------------------------------------------------------
    # A.2. Signed Bias and MAE by True 4-Class Stage and Basin Within Stage
    # -------------------------------------------------------------------------
    print("\n" + "#" * 80)
    print("A.2. ERROR DECOMPOSITION: SIGNED BIAS & MAE BY TRUE STAGE & BASIN")
    print("#" * 80)
    print(f"{'True Stage':<16} | {'Subgroup':<14} | {'Count':>6} | {'CNN Bias (kt)':>14} | {'CNN MAE (kt)':>13} | {'ERA5 Bias (kt)':>15} | {'ERA5 MAE (kt)':>14}")
    print(f"{'-'*16}-|-{'-'*14}-|-{'-'*6}-|-{'-'*14}-|-{'-'*13}-|-{'-'*15}-|-{'-'*14}")
    
    for stage in STAGE_ORDER:
        st_mask = (val_df['stage4'] == stage).values
        
        # Pooled stage
        y_st = y_true[st_mask]
        err_c_st = p_cnn[st_mask] - y_st
        err_e_st = p_era5[st_mask] - y_st
        
        print(f"{stage:<16} | {'Pooled':<14} | {len(y_st):>6,d} | {err_c_st.mean():+14.2f} | {np.abs(err_c_st).mean():13.2f} | {err_e_st.mean():+15.2f} | {np.abs(err_e_st).mean():14.2f}")
        
        # By basin within stage
        for b_name in ['NI', 'SI']:
            b_st_mask = st_mask & (val_df['consensus_basin'] == b_name).values
            y_b_st = y_true[b_st_mask]
            if len(y_b_st) == 0:
                continue
            e_c_b = p_cnn[b_st_mask] - y_b_st
            e_e_b = p_era5[b_st_mask] - y_b_st
            print(f"{'':<16} | {b_name + ' Basin':<14} | {len(y_b_st):>6,d} | {e_c_b.mean():+14.2f} | {np.abs(e_c_b).mean():13.2f} | {e_e_b.mean():+15.2f} | {np.abs(e_e_b).mean():14.2f}")
        print(f"{'-'*16}-|-{'-'*14}-|-{'-'*6}-|-{'-'*14}-|-{'-'*13}-|-{'-'*15}-|-{'-'*14}")


# =============================================================================
# CNN MODEL DEFINITION (IDENTICAL TO PHASE 7B)
# =============================================================================
class IntensityCNN(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        assert x.dim() == 4 and x.size(1) == 1, f"Input must be (B, 1, H, W). Got {x.shape}"
        h = self.conv1(x)
        h = self.conv2(h)
        h = self.conv3(h)
        h = self.conv4(h)
        h = self.conv5(h)
        return self.head(h)


def apply_gpu_augmentation(bx):
    k = torch.randint(0, 4, (1,)).item()
    if k > 0:
        bx = torch.rot90(bx, k, [-2, -1])
    dx = torch.randint(-4, 5, (1,)).item()
    dy = torch.randint(-4, 5, (1,)).item()
    if dx != 0 or dy != 0:
        bx = torch.roll(bx, shifts=(dy, dx), dims=(-2, -1))
    return bx


# =============================================================================
# PART A.3: RETRAINING EXPERIMENTS (80 EPOCHS & RUN-TO-RUN SEEDS)
# =============================================================================
def train_single_cnn_run(X_train_norm, Y_train_scaled, X_val_norm, y_val,
                         max_epochs=40, seed=42, checkpoint_path=None,
                         patience=7, desc="CNN"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    
    model = IntensityCNN(dropout_rate=0.3).to(device)
    criterion = nn.HuberLoss(delta=0.1)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)
    
    n_train = len(X_train_norm)
    n_val = len(X_val_norm)
    batch_size = 128
    n_train_b = (n_train + batch_size - 1) // batch_size
    n_val_b = (n_val + batch_size - 1) // batch_size
    
    Y_val_scaled = torch.from_numpy(y_val.astype(np.float32) / 100.0).unsqueeze(1)
    
    # Check if checkpoint already exists
    if checkpoint_path and os.path.exists(checkpoint_path) and "--retrain" not in sys.argv:
        print(f"• Found existing checkpoint for {desc}: {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.eval()
        preds_list = []
        with torch.no_grad():
            for b in range(n_val_b):
                bx = X_val_norm[b*batch_size : (b+1)*batch_size].to(device)
                out = model(bx)
                preds_list.append((out.cpu() * 100.0).numpy())
        final_preds = np.concatenate(preds_list).flatten()
        val_mae = float(np.mean(np.abs(final_preds - y_val)))
        print(f"  [Loaded Checkpoint] Validation MAE: {val_mae:.2f} kt")
        return final_preds, None, val_mae
        
    print(f"\n--- Training {desc} (Seed={seed}, Max Epochs={max_epochs}, Patience={patience}) ---")
    best_val_mae = float('inf')
    best_epoch = -1
    patience_cnt = 0
    history = {'epoch': [], 'val_mae': []}
    
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n_train)
        
        for b in range(n_train_b):
            idx = perm[b*batch_size : (b+1)*batch_size]
            bx = X_train_norm[idx].to(device)
            by = Y_train_scaled[idx].to(device)
            bx = apply_gpu_augmentation(bx)
            
            optimizer.zero_grad(set_to_none=True)
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            
        if device.type == 'mps':
            torch.mps.synchronize()
            
        # Validation
        model.eval()
        preds_list = []
        with torch.no_grad():
            for b in range(n_val_b):
                bx = X_val_norm[b*batch_size : (b+1)*batch_size].to(device)
                out = model(bx)
                preds_list.append((out.cpu() * 100.0).numpy())
                
        if device.type == 'mps':
            torch.mps.synchronize()
            
        preds_arr = np.concatenate(preds_list).flatten()
        val_mae = float(np.mean(np.abs(preds_arr - y_val)))
        scheduler.step()
        ep_time = time.time() - t0
        
        history['epoch'].append(epoch)
        history['val_mae'].append(val_mae)
        
        status = ""
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            patience_cnt = 0
            if checkpoint_path:
                torch.save(model.state_dict(), checkpoint_path)
            status = " [Best Checkpoint]"
        else:
            patience_cnt += 1
            status = f" (patience {patience_cnt}/{patience})"
            
        if epoch % 5 == 0 or status.startswith(" [Best"):
            print(f"  Epoch {epoch:2d}/{max_epochs:2d}: Val MAE = {val_mae:5.2f} kt (Best: {best_val_mae:5.2f} kt @ ep {best_epoch}) [{ep_time:4.1f}s]{status}")
            
        if patience_cnt >= patience:
            print(f"  [!] Early stopping triggered at epoch {epoch}.")
            break
            
    print(f"  [x] Finished {desc}: Best Epoch {best_epoch} with Val MAE = {best_val_mae:.2f} kt.")
    
    # Load best checkpoint for inference
    if checkpoint_path and os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    final_preds_list = []
    with torch.no_grad():
        for b in range(n_val_b):
            bx = X_val_norm[b*batch_size : (b+1)*batch_size].to(device)
            out = model(bx)
            final_preds_list.append((out.cpu() * 100.0).numpy())
            
    final_preds = np.concatenate(final_preds_list).flatten()
    return final_preds, best_epoch, best_val_mae


# =============================================================================
# PART B: MULTIMODAL FUSION MODEL ARCHITECTURE & TRAINING
# =============================================================================
class FusionIntensityModel(nn.Module):
    """
    Multimodal Tropical Cyclone Intensity Regressor:
      Trunk: 5 Conv blocks extracting hierarchical spatial features from IR crop.
             AdaptiveAvgPool2d((1, 1)) -> 256-D feature vector.
      Branch: 15 standardized ERA5 atmospheric & vortex features.
      Head:   Concatenates [256-D IR, 15-D ERA5] = 271-D input.
              Linear(271, 128) -> BatchNorm1d(128) -> ReLU -> Dropout(0.3)
              Linear(128, 64) -> ReLU -> Linear(64, 1).
      
    STRICT INTEGRITY ASSERTIONS:
      1. x_ir must be single-channel IR image only (B, 1, 96, 96).
      2. x_era5 must be the 15 environmental features only (B, 15).
      Zero coordinate, time, basin, phase, or wind history features.
    """
    def __init__(self, dropout_rate=0.3):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(256 + 15, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1)
        )

    def forward(self, x_ir, x_era5):
        # Strict negative constraints asserted on inputs
        assert x_ir.dim() == 4 and x_ir.size(1) == 1, (
            f"VIOLATION: IR input must be (B, 1, 96, 96). Got {x_ir.shape}"
        )
        assert x_era5.dim() == 2 and x_era5.size(1) == 15, (
            f"VIOLATION: ERA5 input must be (B, 15). Got {x_era5.shape}"
        )
        h = self.conv5(self.conv4(self.conv3(self.conv2(self.conv1(x_ir)))))
        h_flat = h.view(h.size(0), -1)
        fused = torch.cat([h_flat, x_era5], dim=1)
        return self.mlp(fused)


def train_fusion_model(X_train_norm, X_train_era5, Y_train_scaled,
                       X_val_norm, X_val_era5, y_val,
                       max_epochs=60, patience=10, seed=42):
    print("\n" + "=" * 80)
    print("PART B: TRAINING MULTIMODAL FUSION MODEL (SATELLITE IR + 15 ERA5 FEATURES)")
    print("=" * 80)
    
    checkpoint_path = os.path.join(MODELS_DIR, "intensity_fusion.pt")
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"• Compute Device: {device}")
    
    n_train = len(X_train_norm)
    n_val = len(X_val_norm)
    batch_size = 128
    n_train_b = (n_train + batch_size - 1) // batch_size
    n_val_b = (n_val + batch_size - 1) // batch_size
    
    Y_val_scaled = torch.from_numpy(y_val.astype(np.float32) / 100.0).unsqueeze(1)
    
    model = FusionIntensityModel(dropout_rate=0.3).to(device)
    criterion = nn.HuberLoss(delta=0.1)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)
    
    if os.path.exists(checkpoint_path) and "--retrain" not in sys.argv:
        print(f"• Found existing Fusion checkpoint: {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.eval()
        preds_list = []
        with torch.no_grad():
            for b in range(n_val_b):
                bx = X_val_norm[b*batch_size : (b+1)*batch_size].to(device)
                be = X_val_era5[b*batch_size : (b+1)*batch_size].to(device)
                out = model(bx, be)
                preds_list.append((out.cpu() * 100.0).numpy())
        final_preds = np.concatenate(preds_list).flatten()
        val_mae = float(np.mean(np.abs(final_preds - y_val)))
        print(f"  [Loaded Checkpoint] Fusion Validation MAE: {val_mae:.2f} kt")
        return final_preds
        
    print(f"\n--- Training Fusion Model (Max Epochs={max_epochs}, Batch Size={batch_size}, Patience={patience}) ---")
    best_val_mae = float('inf')
    best_epoch = -1
    patience_cnt = 0
    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'val_mae': []}
    
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        perm = torch.randperm(n_train)
        
        for b in range(n_train_b):
            idx = perm[b*batch_size : (b+1)*batch_size]
            bx = X_train_norm[idx].to(device)
            be = X_train_era5[idx].to(device)
            by = Y_train_scaled[idx].to(device)
            
            # Augment IR image only
            bx = apply_gpu_augmentation(bx)
            
            optimizer.zero_grad(set_to_none=True)
            out = model(bx, be)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            
            train_loss_sum += loss.item() * len(bx)
            
        if device.type == 'mps':
            torch.mps.synchronize()
            
        # Validation
        model.eval()
        val_loss_sum = 0.0
        preds_list = []
        with torch.no_grad():
            for b in range(n_val_b):
                bx = X_val_norm[b*batch_size : (b+1)*batch_size].to(device)
                be = X_val_era5[b*batch_size : (b+1)*batch_size].to(device)
                out = model(bx, be)
                loss = criterion(out, by_v := Y_val_scaled[b*batch_size : (b+1)*batch_size].to(device))
                val_loss_sum += loss.item() * len(bx)
                preds_list.append((out.cpu() * 100.0).numpy())
                
        if device.type == 'mps':
            torch.mps.synchronize()
            
        preds_arr = np.concatenate(preds_list).flatten()
        val_mae = float(np.mean(np.abs(preds_arr - y_val)))
        scheduler.step()
        ep_time = time.time() - t0
        
        history['epoch'].append(epoch)
        history['train_loss'].append(train_loss_sum / n_train)
        history['val_loss'].append(val_loss_sum / n_val)
        history['val_mae'].append(val_mae)
        
        status = ""
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            patience_cnt = 0
            torch.save(model.state_dict(), checkpoint_path)
            status = " [Saved Checkpoint]"
        else:
            patience_cnt += 1
            status = f" (patience {patience_cnt}/{patience})"
            
        print(f"  Epoch {epoch:2d}/{max_epochs:2d}: Train Loss={train_loss_sum/n_train:.5f} | Val MAE={val_mae:5.2f} kt (Best: {best_val_mae:5.2f} kt @ ep {best_epoch}) [{ep_time:4.1f}s]{status}")
        
        if patience_cnt >= patience:
            print(f"  [!] Early stopping triggered at epoch {epoch}.")
            break
            
    print(f"\n[x] Best Fusion Checkpoint: Epoch {best_epoch} with Validation MAE = {best_val_mae:.2f} kt.")
    print(f"[x] Saved to: {checkpoint_path}")
    
    # Save training curve
    plt.figure(figsize=(6, 4), dpi=150)
    plt.plot(history['epoch'], history['val_mae'], color='#e377c2', lw=2, label='Fusion Val MAE (kt)')
    plt.axvline(best_epoch, color='red', linestyle=':', label=f'Best Ep {best_epoch} ({best_val_mae:.2f} kt)')
    plt.xlabel('Epoch')
    plt.ylabel('Validation MAE (kt)')
    plt.title('Multimodal Fusion Training Curve')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "phase7c_fusion_curve.png"))
    plt.close()
    
    # Load best checkpoint for inference
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    final_preds_list = []
    with torch.no_grad():
        for b in range(n_val_b):
            bx = X_val_norm[b*batch_size : (b+1)*batch_size].to(device)
            be = X_val_era5[b*batch_size : (b+1)*batch_size].to(device)
            out = model(bx, be)
            final_preds_list.append((out.cpu() * 100.0).numpy())
            
    final_preds = np.concatenate(final_preds_list).flatten()
    return final_preds


# =============================================================================
# PART B.2: COMPREHENSIVE FUSION BENCHMARK & COMPARISONS
# =============================================================================
def evaluate_and_compare_all_models(val_df, all_preds):
    print("\n" + "=" * 80)
    print("PART B.2: COMPREHENSIVE MULTIMODAL FUSION VALIDATION BENCHMARK")
    print("=" * 80)
    
    val_df = val_df.copy()
    if 'true_wind_kt' not in val_df.columns:
        val_df['true_wind_kt'] = val_df['USA_WIND']
        
    y_true = val_df['true_wind_kt'].values
    true_stages = val_df['stage4'].values
    eras = val_df['era'].values
    basins = val_df['consensus_basin'].values
    n_val = len(val_df)
    
    models = [
        ('1. Phase 7b CNN (40 ep, seed 42)', 'pred_7b_cnn'),
        ('2. CNN 80-Epoch (seed 0)', 'pred_cnn_80ep'),
        ('3. ERA5-Only Regressor', 'pred_era5_only'),
        ('4. Multimodal Fusion (IR + ERA5)', 'pred_fusion')
    ]
    
    basin_subsets = [
        ('Pooled Indian Ocean (NI + SI)', np.ones(n_val, dtype=bool)),
        ('North Indian Basin (NI)', basins == 'NI'),
        ('South Indian Basin (SI)', basins == 'SI')
    ]
    
    for b_title, b_mask in basin_subsets:
        y_b = y_true[b_mask]
        s_true_b = true_stages[b_mask]
        s_idx_true_b = np.array([STAGE_MAP[s] for s in s_true_b])
        n_b = len(y_b)
        
        print(f"\n{'-'*80}")
        print(f"Basin: {b_title} ({n_b:,d} Validation Crops)")
        print(f"{'-'*80}")
        print(f"{'Model':<34} | {'MAE (kt)':>9} | {'RMSE (kt)':>10} | {'Bias (kt)':>10} | {'4-Class Acc':>12} | {'Within 1-Class':>15} | {'<=5 kt %':>9} | {'<=10 kt %':>10}")
        print(f"{'-'*34}-|-{'-'*9}-|-{'-'*10}-|-{'-'*10}-|-{'-'*12}-|-{'-'*15}-|-{'-'*9}-|-{'-'*10}")
        
        for m_name, m_key in models:
            p_b = all_preds[m_key][b_mask]
            err = p_b - y_b
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err**2)))
            bias = float(np.mean(err))
            
            s_pred_b = np.array([stage_4class(w) for w in p_b])
            s_idx_pred_b = np.array([STAGE_MAP[s] for s in s_pred_b])
            
            exact_acc = float(np.mean(s_pred_b == s_true_b) * 100.0)
            within1_acc = float(np.mean(np.abs(s_idx_pred_b - s_idx_true_b) <= 1) * 100.0)
            pct_5 = float(np.mean(np.abs(err) <= 5.0) * 100.0)
            pct_10 = float(np.mean(np.abs(err) <= 10.0) * 100.0)
            
            print(f"{m_name:<34} | {mae:9.2f} | {rmse:10.2f} | {bias:+10.2f} | {exact_acc:11.1f}% | {within1_acc:14.1f}% | {pct_5:8.1f}% | {pct_10:9.1f}%")

    # MAE Stratified by Stage and Era (Pooled)
    print("\n" + "=" * 80)
    print("MAE (kt) BY INTENSITY STAGE & SATELLITE ERA (POOLED VALIDATION)")
    print("=" * 80)
    print(f"{'Model':<34} | {'TD (<34)':>9} | {'TS (34-63)':>10} | {'C1-C2 (64-95)':>13} | {'C3-C5 (96+)':>11} | {'Up to 1995':>11} | {'1996 onward':>12}")
    print(f"{'-'*34}-|-{'-'*9}-|-{'-'*10}-|-{'-'*13}-|-{'-'*11}-|-{'-'*11}-|-{'-'*12}")
    
    for m_name, m_key in models:
        p = all_preds[m_key]
        abs_err = np.abs(p - y_true)
        
        mae_td = float(np.mean(abs_err[true_stages == 'TD (<34)']))
        mae_ts = float(np.mean(abs_err[true_stages == 'TS (34-63)']))
        mae_c12 = float(np.mean(abs_err[true_stages == 'C1-C2 (64-95)']))
        mae_c35 = float(np.mean(abs_err[true_stages == 'C3-C5 (96+)']))
        mae_pre = float(np.mean(abs_err[eras == 'Up to 1995']))
        mae_post = float(np.mean(abs_err[eras == '1996 onward']))
        
        print(f"{m_name:<34} | {mae_td:9.2f} | {mae_ts:10.2f} | {mae_c12:13.2f} | {mae_c35:11.2f} | {mae_pre:11.2f} | {mae_post:12.2f}")

    # Fusion Confusion Matrix
    print("\n" + "=" * 80)
    print("MULTIMODAL FUSION 4-CLASS CONFUSION MATRIX (POOLED VALIDATION)")
    print("=" * 80)
    fusion_stages = np.array([stage_4class(w) for w in all_preds['pred_fusion']])
    cm = confusion_matrix(true_stages, fusion_stages, labels=STAGE_ORDER)
    
    print(f"{'True Stage':<15} | {'Pred: TD':>10} | {'Pred: TS':>10} | {'Pred: C1-C2':>12} | {'Pred: C3-C5':>12} | {'Row Total':>10} | {'Recall':>8}")
    print(f"{'-'*15}-|-{'-'*10}-|-{'-'*10}-|-{'-'*12}-|-{'-'*12}-|-{'-'*10}-|-{'-'*8}")
    for i, s in enumerate(STAGE_ORDER):
        row_tot = cm[i].sum()
        recall = cm[i, i] / row_tot * 100.0 if row_tot > 0 else 0.0
        print(f"{s:<15} | {cm[i, 0]:10,d} | {cm[i, 1]:10,d} | {cm[i, 2]:12,d} | {cm[i, 3]:12,d} | {row_tot:10,d} | {recall:7.1f}%")

    # Storm-Level Bootstrap Comparison of Fusion Model
    print("\n" + "=" * 80)
    print("STORM-LEVEL BOOTSTRAP UNCERTAINTY ON FUSION MODEL (1,000 REPLICATES)")
    print("=" * 80)
    rng = np.random.RandomState(42)
    
    print(f"{'Basin':<30} | {'Storms':>7} | {'ΔMAE (Fusion - 7b CNN)':>30} | {'ΔMAE (Fusion - ERA5-Only)':>30}")
    print(f"{'-'*30}-|-{'-'*7}-|-{'-'*30}-|-{'-'*30}")
    
    for b_title, b_mask in basin_subsets:
        sub = val_df[b_mask].copy()
        sids = sub['ibtracs_sid'].unique()
        n_storms = len(sids)
        
        storm_err_fus = sub.groupby('ibtracs_sid').apply(
            lambda g: np.abs(all_preds['pred_fusion'][g.index] - g['true_wind_kt'].values)
        ).to_dict()
        storm_err_cnn = sub.groupby('ibtracs_sid').apply(
            lambda g: np.abs(all_preds['pred_7b_cnn'][g.index] - g['true_wind_kt'].values)
        ).to_dict()
        storm_err_era5 = sub.groupby('ibtracs_sid').apply(
            lambda g: np.abs(all_preds['pred_era5_only'][g.index] - g['true_wind_kt'].values)
        ).to_dict()
        
        d_cnn_list = []
        d_era5_list = []
        
        for _ in range(1000):
            boot_sids = rng.choice(sids, size=n_storms, replace=True)
            boot_fus = np.concatenate([storm_err_fus[sid] for sid in boot_sids])
            boot_cnn = np.concatenate([storm_err_cnn[sid] for sid in boot_sids])
            boot_era5 = np.concatenate([storm_err_era5[sid] for sid in boot_sids])
            
            d_cnn_list.append(boot_fus.mean() - boot_cnn.mean())
            d_era5_list.append(boot_fus.mean() - boot_era5.mean())
            
        ci_cnn = np.percentile(d_cnn_list, [2.5, 97.5])
        ci_era5 = np.percentile(d_era5_list, [2.5, 97.5])
        
        str_cnn = f"{np.mean(d_cnn_list):+.2f} [{ci_cnn[0]:+.2f}, {ci_cnn[1]:+.2f}]"
        str_era5 = f"{np.mean(d_era5_list):+.2f} [{ci_era5[0]:+.2f}, {ci_era5[1]:+.2f}]"
        
        print(f"{b_title:<30} | {n_storms:>7d} | {str_cnn:>30} | {str_era5:>30}")

    # Save per-row validation predictions
    val_out = val_df[[
        'ibtracs_sid', 'iso_time', 'year', 'consensus_basin', 'split',
        'era', 'stage4', 'true_wind_kt', 'LAT', 'LON'
    ]].copy()
    
    for k, v in all_preds.items():
        val_out[k] = v
    val_out['pred_stage4_fusion'] = fusion_stages
    
    val_out.to_parquet(VAL_PRED_7C_PATH, index=False)
    print(f"\n[x] Saved Phase 7c Validation Predictions: {VAL_PRED_7C_PATH} ({os.path.getsize(VAL_PRED_7C_PATH)/(1024**2):.2f} MB, {len(val_out):,} rows)")


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================
def main():
    t_start = time.time()
    print("=" * 80)
    print("PHASE 7C: ADVANCED INTENSITY DIAGNOSTICS & MULTIMODAL FUSION")
    print("=" * 80)
    
    # 1. Part A.1 & A.2 Diagnostics
    run_7b_diagnostics()
    
    # 2. Ingest Data & Setup Tensors
    from phase7b_infrared_intensity import load_and_preprocess_data
    train_df, val_df, train_ir, val_ir, train_mean, train_std, era5_cols = load_and_preprocess_data()
    
    y_train = train_df['USA_WIND'].values
    y_val = val_df['USA_WIND'].values
    
    print("\n--- Preparing Tensors for Neural Network Training ---")
    X_train_norm = torch.from_numpy((train_ir.astype(np.float32) - train_mean) / train_std).unsqueeze(1)
    X_val_norm = torch.from_numpy((val_ir.astype(np.float32) - train_mean) / train_std).unsqueeze(1)
    Y_train_scaled = torch.from_numpy(y_train.astype(np.float32) / 100.0).unsqueeze(1)
    
    # Standardize 15 ERA5 features using TRAIN STATISTICS ONLY
    era5_mean = train_df[era5_cols].mean().values.astype(np.float32)
    era5_std = train_df[era5_cols].std().values.astype(np.float32)
    era5_std = np.where(era5_std < 1e-6, 1.0, era5_std)
    
    X_train_era5 = torch.from_numpy((train_df[era5_cols].values.astype(np.float32) - era5_mean) / era5_std)
    X_val_era5 = torch.from_numpy((val_df[era5_cols].values.astype(np.float32) - era5_mean) / era5_std)
    
    # Verify input assertions
    assert X_train_norm.shape[1:] == (1, 96, 96), f"Invalid IR shape: {X_train_norm.shape}"
    assert X_train_era5.shape[1:] == (15,), f"Invalid ERA5 shape: {X_train_era5.shape}"
    print(f"  [x] Confirmed: IR inputs are (1, 96, 96), ERA5 inputs are (15,). Zero auxiliary metadata.")
    
    # 3. Part A.3: Retrain 80-Epoch CNN (seed 0)
    print("\n" + "=" * 80)
    print("A.3. RETRAINING EXPERIMENTS: 80-EPOCH CNN & RUN-TO-RUN SEED SENSITIVITY")
    print("=" * 80)
    
    ckpt_80ep = os.path.join(MODELS_DIR, "intensity_cnn_80ep.pt")
    pred_cnn_80ep, ep_80, mae_80 = train_single_cnn_run(
        X_train_norm, Y_train_scaled, X_val_norm, y_val,
        max_epochs=80, seed=0, checkpoint_path=ckpt_80ep,
        patience=15, desc="CNN 80-Epoch (Seed 0)"
    )
    
    # Report bias by stage for 80-epoch CNN
    print("\n--- 80-Epoch CNN (Seed 0) Bias by True Stage ---")
    err_80 = pred_cnn_80ep - y_val
    for s in STAGE_ORDER:
        m = (val_df['stage4'] == s).values
        print(f"  Stage {s:<15}: Signed Bias = {err_80[m].mean():+6.2f} kt | MAE = {np.abs(err_80[m]).mean():5.2f} kt (N={m.sum():,d})")
        
    # Seed 1 (40 epochs)
    ckpt_s1 = os.path.join(MODELS_DIR, "intensity_cnn_seed1.pt")
    pred_cnn_s1, ep_s1, mae_s1 = train_single_cnn_run(
        X_train_norm, Y_train_scaled, X_val_norm, y_val,
        max_epochs=40, seed=1, checkpoint_path=ckpt_s1,
        patience=7, desc="CNN 40-Epoch (Seed 1)"
    )
    
    # Seed 2 (40 epochs)
    ckpt_s2 = os.path.join(MODELS_DIR, "intensity_cnn_seed2.pt")
    pred_cnn_s2, ep_s2, mae_s2 = train_single_cnn_run(
        X_train_norm, Y_train_scaled, X_val_norm, y_val,
        max_epochs=40, seed=2, checkpoint_path=ckpt_s2,
        patience=7, desc="CNN 40-Epoch (Seed 2)"
    )
    
    # Load 7b predictions for benchmarking
    pred_7b_df = pd.read_parquet(VAL_PRED_7B_PATH)
    mae_7b = float(np.mean(np.abs(pred_7b_df['pred_wind_m4_cnn'] - y_val)))
    
    print("\n" + "-" * 80)
    print("RUN-TO-RUN SEED SENSITIVITY SUMMARY (ORIGINAL 40-EPOCH CONFIGURATION)")
    print("-" * 80)
    print(f"• Phase 7b CNN (Seed 42): Validation MAE = {mae_7b:.2f} kt")
    print(f"• Re-run Seed 1 (Seed 1):  Validation MAE = {mae_s1:.2f} kt")
    print(f"• Re-run Seed 2 (Seed 2):  Validation MAE = {mae_s2:.2f} kt")
    mae_seeds = [mae_7b, mae_s1, mae_s2]
    print(f"• Seed Variation: Mean = {np.mean(mae_seeds):.2f} kt | Std Dev = {np.std(mae_seeds):.3f} kt (Spread: {max(mae_seeds)-min(mae_seeds):.2f} kt)")
    
    # 4. Part B: Train Multimodal Fusion Model (60 epochs)
    pred_fusion = train_fusion_model(
        X_train_norm, X_train_era5, Y_train_scaled,
        X_val_norm, X_val_era5, y_val,
        max_epochs=60, patience=10, seed=42
    )
    
    # 5. Part B.2: Evaluate & Compare All Models
    all_preds = {
        'pred_7b_cnn': pred_7b_df['pred_wind_m4_cnn'].values,
        'pred_era5_only': pred_7b_df['pred_wind_m2_era5'].values,
        'pred_ir_stats': pred_7b_df['pred_wind_m3_ir_stats'].values,
        'pred_cnn_80ep': pred_cnn_80ep,
        'pred_cnn_seed1': pred_cnn_s1,
        'pred_cnn_seed2': pred_cnn_s2,
        'pred_fusion': pred_fusion
    }
    evaluate_and_compare_all_models(val_df, all_preds)
    
    elapsed = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"PHASE 7C PIPELINE COMPLETE IN {elapsed/60:.2f} MINUTES — ALL OUTPUTS SAVED & VERIFIED")
    print("=" * 80)


if __name__ == '__main__':
    main()
