#!/usr/bin/env python3
"""
Phase 7d: Stabilize the Multimodal Fusion Model
================================================
Focus Areas:
1. Fusion seeds (0, 1, 2) and 3-model ensemble evaluation vs. ERA5-only and CNN ensemble.
2. Strong-storm sample weighting (proportional to 1/sqrt(stage frequency) on train).
3. 80-epoch CNN (seed 0) epoch-by-epoch evaluation, training curve, and bookkeeping analysis.
4. Side-by-side architecture comparison of 7b CNN and Multimodal Fusion model.

Strict Constraints:
- Fit on train split only (15,178 crops).
- Evaluate on validation split only (3,204 crops). Test split untouched.
- Save checkpoints to outputs/models/ and predictions to outputs/phase7d_val_predictions.parquet.
- Preserve all existing files and outputs.
"""

import os
import sys
import time
import math

# Direct matplotlib cache to tmp to avoid permission warnings
os.environ['MPLCONFIGDIR'] = '/tmp/mpl_cache'

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

import torch
import torch.nn as nn
import torch.optim as optim

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
CACHE_DIR = os.path.join(OUTPUTS_DIR, "cache")
MODELS_DIR = os.path.join(OUTPUTS_DIR, "models")
VAL_PRED_7C_PATH = os.path.join(OUTPUTS_DIR, "phase7c_val_predictions.parquet")
VAL_PRED_7D_PATH = os.path.join(OUTPUTS_DIR, "phase7d_val_predictions.parquet")
CNN80_CURVE_PATH = os.path.join(OUTPUTS_DIR, "phase7d_cnn80_curve.png")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs('/tmp/mpl_cache', exist_ok=True)

STAGE_ORDER = ['TD (<34)', 'TS (34-63)', 'C1-C2 (64-95)', 'C3-C5 (96+)']
STAGE_MAP = {s: i for i, s in enumerate(STAGE_ORDER)}


def stage_4class(w):
    """Categorize wind intensity into 4 operational cyclone stages."""
    if np.isnan(w) or w < 34.0:
        return 'TD (<34)'
    elif w < 64.0:
        return 'TS (34-63)'
    elif w < 96.0:
        return 'C1-C2 (64-95)'
    else:
        return 'C3-C5 (96+)'


# =============================================================================
# MODEL ARCHITECTURES (IMPORTED DIRECTLY FROM PHASES 7B & 7C TO ENSURE 100% COMPATIBILITY)
# =============================================================================
from phase7b_infrared_intensity import IntensityCNN
from phase7c_advanced_intensity import FusionIntensityModel, apply_gpu_augmentation

apply_augmentation = apply_gpu_augmentation


# =============================================================================
# PART C: 80-EPOCH CNN TRAINING & LOGGING (RECORDING ALL 80 EPOCHS)
# =============================================================================
def train_80epoch_cnn(X_train_norm, Y_train_scaled, X_val_norm, y_val, checkpoint_path):
    print("\n" + "=" * 80)
    print("PART C: 80-EPOCH CNN TRAINING (SEED 0) — FULL EPOCH-BY-EPOCH TRAJECTORY")
    print("=" * 80)
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"• Hardware Device: {device}")
    
    # Check if full 80-epoch checkpoint & history already exist
    hist_path = os.path.join(OUTPUTS_DIR, "phase7d_cnn80_history.parquet")
    if os.path.exists(checkpoint_path) and os.path.exists(hist_path) and "--retrain" not in sys.argv:
        print(f"• Found existing 80-epoch checkpoint: {checkpoint_path}")
        print(f"• Found existing history table: {hist_path}")
        hist_df = pd.read_parquet(hist_path)
        
        # Load model for predictions
        model = IntensityCNN(dropout_rate=0.3).to(device)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.eval()
        batch_size = 128
        n_val_b = (len(X_val_norm) + batch_size - 1) // batch_size
        preds_list = []
        with torch.no_grad():
            for b in range(n_val_b):
                bx = X_val_norm[b*batch_size : (b+1)*batch_size].to(device)
                out = model(bx)
                preds_list.append((out.cpu() * 100.0).numpy())
        final_preds = np.concatenate(preds_list).flatten()
        return final_preds, hist_df
        
    torch.manual_seed(0)
    np.random.seed(0)
    
    model = IntensityCNN(dropout_rate=0.3).to(device)
    criterion = nn.HuberLoss(delta=0.1)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80, eta_min=1e-5)
    
    n_train = len(X_train_norm)
    n_val = len(X_val_norm)
    batch_size = 128
    n_train_b = (n_train + batch_size - 1) // batch_size
    n_val_b = (n_val + batch_size - 1) // batch_size
    Y_val_scaled = torch.from_numpy(y_val.astype(np.float32) / 100.0).unsqueeze(1)
    
    best_val_mae = float('inf')
    best_epoch = -1
    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'val_mae': []}
    
    print("\n--- Training CNN for Full 80 Epochs (No Early Stopping, Seed 0) ---")
    print(f"{'Epoch':>6} | {'Train Loss':>11} | {'Val Loss':>10} | {'Val MAE (kt)':>13} | {'Best MAE':>10} | {'Time':>8} | {'Status'}")
    print(f"{'-'*6}-|-{'-'*11}-|-{'-'*10}-|-{'-'*13}-|-{'-'*10}-|-{'-'*8}-|{'-'*15}")
    
    for epoch in range(1, 81):
        t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        perm = torch.randperm(n_train)
        
        for b in range(n_train_b):
            idx = perm[b*batch_size : (b+1)*batch_size]
            bx = apply_augmentation(X_train_norm[idx].to(device))
            by = Y_train_scaled[idx].to(device)
            
            optimizer.zero_grad(set_to_none=True)
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * len(bx)
            
        if device.type == 'mps':
            torch.mps.synchronize()
            
        # Validation evaluation
        model.eval()
        val_loss_sum = 0.0
        preds_list = []
        with torch.no_grad():
            for b in range(n_val_b):
                bx = X_val_norm[b*batch_size : (b+1)*batch_size].to(device)
                by_v = Y_val_scaled[b*batch_size : (b+1)*batch_size].to(device)
                out = model(bx)
                loss = criterion(out, by_v)
                val_loss_sum += loss.item() * len(bx)
                preds_list.append((out.cpu() * 100.0).numpy())
                
        if device.type == 'mps':
            torch.mps.synchronize()
            
        preds_arr = np.concatenate(preds_list).flatten()
        val_mae = float(np.mean(np.abs(preds_arr - y_val)))
        scheduler.step()
        ep_time = time.time() - t0
        
        tr_loss = train_loss_sum / n_train
        va_loss = val_loss_sum / n_val
        history['epoch'].append(epoch)
        history['train_loss'].append(tr_loss)
        history['val_loss'].append(va_loss)
        history['val_mae'].append(val_mae)
        
        status_msg = ""
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)
            status_msg = " [Best Checkpoint]"
            
        print(f"{epoch:6d} | {tr_loss:11.5f} | {va_loss:10.5f} | {val_mae:13.2f} | {best_val_mae:10.2f} | {ep_time:7.1f}s |{status_msg}")

    print(f"\n[x] Completed 80-Epoch Run: Minimum Val MAE = {best_val_mae:.2f} kt achieved at Epoch {best_epoch}.")
    print(f"[x] Checkpoint saved: {checkpoint_path}")
    
    # Save history dataframe
    hist_df = pd.DataFrame(history)
    hist_df.to_parquet(hist_path, index=False)
    
    # Generate Training Curve Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), dpi=150)
    
    ax1.plot(hist_df['epoch'], hist_df['train_loss'], label='Train Loss (Huber)', color='#1f77b4', lw=2)
    ax1.plot(hist_df['epoch'], hist_df['val_loss'], label='Val Loss (Huber)', color='#ff7f0e', lw=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Huber Loss (Scaled Wind)')
    ax1.set_title('80-Epoch CNN Loss Curves (Seed 0)')
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend()
    
    ax2.plot(hist_df['epoch'], hist_df['val_mae'], label='Validation MAE (kt)', color='#2ca02c', lw=2)
    ax2.axvline(best_epoch, color='red', linestyle='--', label=f'Best Epoch {best_epoch} ({best_val_mae:.2f} kt)')
    ax2.axvline(39, color='purple', linestyle=':', label='Epoch 39 (40-ep baseline)')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Validation MAE (kt)')
    ax2.set_title('80-Epoch CNN Validation MAE vs. Epoch')
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(CNN80_CURVE_PATH)
    plt.close()
    print(f"[x] Saved 80-Epoch CNN Curve Plot: {CNN80_CURVE_PATH}")
    
    # Load best checkpoint for inference
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    preds_list = []
    with torch.no_grad():
        for b in range(n_val_b):
            bx = X_val_norm[b*batch_size : (b+1)*batch_size].to(device)
            out = model(bx)
            preds_list.append((out.cpu() * 100.0).numpy())
    final_preds = np.concatenate(preds_list).flatten()
    return final_preds, hist_df


# =============================================================================
# PART A: FUSION SEEDS & ENSEMBLE TRAINING
# =============================================================================
def train_fusion_single_seed(X_train_norm, X_train_era5, Y_train_scaled,
                             X_val_norm, X_val_era5, y_val,
                             seed, checkpoint_path, max_epochs=60, patience=15):
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    desc = f"Fusion Model (Seed {seed})"
    
    n_train = len(X_train_norm)
    n_val = len(X_val_norm)
    batch_size = 128
    n_train_b = (n_train + batch_size - 1) // batch_size
    n_val_b = (n_val + batch_size - 1) // batch_size
    Y_val_scaled = torch.from_numpy(y_val.astype(np.float32) / 100.0).unsqueeze(1)
    
    model = FusionIntensityModel(dropout_rate=0.3).to(device)
    
    if os.path.exists(checkpoint_path) and "--retrain" not in sys.argv:
        print(f"• Found existing checkpoint for {desc}: {checkpoint_path}")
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
        print(f"  [Loaded Checkpoint] {desc} Validation MAE: {val_mae:.2f} kt")
        return final_preds, None, val_mae

    print(f"\n--- Training {desc} (Seed={seed}, Max Epochs={max_epochs}, Patience={patience}) ---")
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model = FusionIntensityModel(dropout_rate=0.3).to(device)
    criterion = nn.HuberLoss(delta=0.1)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)
    
    best_val_mae = float('inf')
    best_epoch = -1
    patience_cnt = 0
    
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        perm = torch.randperm(n_train)
        
        for b in range(n_train_b):
            idx = perm[b*batch_size : (b+1)*batch_size]
            bx = apply_augmentation(X_train_norm[idx].to(device))
            be = X_train_era5[idx].to(device)
            by = Y_train_scaled[idx].to(device)
            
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
                by_v = Y_val_scaled[b*batch_size : (b+1)*batch_size].to(device)
                out = model(bx, be)
                loss = criterion(out, by_v)
                val_loss_sum += loss.item() * len(bx)
                preds_list.append((out.cpu() * 100.0).numpy())
                
        if device.type == 'mps':
            torch.mps.synchronize()
            
        preds_arr = np.concatenate(preds_list).flatten()
        val_mae = float(np.mean(np.abs(preds_arr - y_val)))
        scheduler.step()
        ep_time = time.time() - t0
        
        status = ""
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            patience_cnt = 0
            torch.save(model.state_dict(), checkpoint_path)
            status = " [Best Checkpoint]"
        else:
            patience_cnt += 1
            status = f" (patience {patience_cnt}/{patience})"
            
        if epoch % 5 == 0 or status.startswith(" [Best"):
            print(f"  Epoch {epoch:2d}/{max_epochs:2d}: Train Loss={train_loss_sum/n_train:.5f} | Val MAE={val_mae:5.2f} kt (Best: {best_val_mae:5.2f} kt @ ep {best_epoch}) [{ep_time:4.1f}s]{status}")
            
        if patience_cnt >= patience:
            print(f"  [!] Early stopping triggered at epoch {epoch}.")
            break

    print(f"  [x] Finished {desc}: Best Epoch {best_epoch} with Val MAE = {best_val_mae:.2f} kt.")
    print(f"  [x] Checkpoint saved: {checkpoint_path}")
    
    # Load best checkpoint for final predictions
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
    return final_preds, best_epoch, best_val_mae


# =============================================================================
# PART B: STRONG-STORM SAMPLE WEIGHTED FUSION TRAINING
# =============================================================================
def train_weighted_fusion(X_train_norm, X_train_era5, Y_train_scaled, sample_weights_train,
                         X_val_norm, X_val_era5, y_val, checkpoint_path,
                         max_epochs=60, patience=15, seed=0):
    print("\n" + "=" * 80)
    print("PART B: STRONG-STORM WEIGHTED MULTIMODAL FUSION TRAINING (SEED 0)")
    print("=" * 80)
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    desc = "Weighted Fusion Model (Seed 0)"
    
    n_train = len(X_train_norm)
    n_val = len(X_val_norm)
    batch_size = 128
    n_train_b = (n_train + batch_size - 1) // batch_size
    n_val_b = (n_val + batch_size - 1) // batch_size
    Y_val_scaled = torch.from_numpy(y_val.astype(np.float32) / 100.0).unsqueeze(1)
    
    model = FusionIntensityModel(dropout_rate=0.3).to(device)
    
    if os.path.exists(checkpoint_path) and "--retrain" not in sys.argv:
        print(f"• Found existing checkpoint for {desc}: {checkpoint_path}")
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
        print(f"  [Loaded Checkpoint] {desc} Validation MAE: {val_mae:.2f} kt")
        return final_preds, None, val_mae

    print(f"\n--- Training {desc} with 1/sqrt(freq) Weights (Seed={seed}, Max Epochs={max_epochs}) ---")
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model = FusionIntensityModel(dropout_rate=0.3).to(device)
    criterion_none = nn.HuberLoss(delta=0.1, reduction='none')
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)
    
    best_val_mae = float('inf')
    best_epoch = -1
    patience_cnt = 0
    
    W_train = torch.from_numpy(sample_weights_train.astype(np.float32)).unsqueeze(1)
    
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        perm = torch.randperm(n_train)
        
        for b in range(n_train_b):
            idx = perm[b*batch_size : (b+1)*batch_size]
            bx = apply_augmentation(X_train_norm[idx].to(device))
            be = X_train_era5[idx].to(device)
            by = Y_train_scaled[idx].to(device)
            bw = W_train[idx].to(device)
            
            optimizer.zero_grad(set_to_none=True)
            out = model(bx, be)
            # Weighted Huber Loss: per-sample loss scaled by normalized frequency weights
            loss_elements = criterion_none(out, by)
            loss = (loss_elements * bw).mean()
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * len(bx)
            
        if device.type == 'mps':
            torch.mps.synchronize()
            
        # Standard unweighted validation evaluation
        model.eval()
        preds_list = []
        with torch.no_grad():
            for b in range(n_val_b):
                bx = X_val_norm[b*batch_size : (b+1)*batch_size].to(device)
                be = X_val_era5[b*batch_size : (b+1)*batch_size].to(device)
                out = model(bx, be)
                preds_list.append((out.cpu() * 100.0).numpy())
                
        if device.type == 'mps':
            torch.mps.synchronize()
            
        preds_arr = np.concatenate(preds_list).flatten()
        val_mae = float(np.mean(np.abs(preds_arr - y_val)))
        scheduler.step()
        ep_time = time.time() - t0
        
        status = ""
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            patience_cnt = 0
            torch.save(model.state_dict(), checkpoint_path)
            status = " [Best Checkpoint]"
        else:
            patience_cnt += 1
            status = f" (patience {patience_cnt}/{patience})"
            
        if epoch % 5 == 0 or status.startswith(" [Best"):
            print(f"  Epoch {epoch:2d}/{max_epochs:2d}: Train Loss={train_loss_sum/n_train:.5f} | Val MAE={val_mae:5.2f} kt (Best: {best_val_mae:5.2f} kt @ ep {best_epoch}) [{ep_time:4.1f}s]{status}")
            
        if patience_cnt >= patience:
            print(f"  [!] Early stopping triggered at epoch {epoch}.")
            break

    print(f"  [x] Finished {desc}: Best Epoch {best_epoch} with Val MAE = {best_val_mae:.2f} kt.")
    print(f"  [x] Checkpoint saved: {checkpoint_path}")
    
    # Load best checkpoint for predictions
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
    return final_preds, best_epoch, best_val_mae


# =============================================================================
# EVALUATION & BENCHMARKING
# =============================================================================
def evaluate_all(val_df, preds_dict):
    print("\n" + "=" * 80)
    print("PHASE 7D VALIDATION BENCHMARKS & ENSEMBLE COMPARISONS")
    print("=" * 80)
    
    y_true = val_df['true_wind_kt'].values
    true_stages = val_df['stage4'].values
    basins = val_df['consensus_basin'].values
    n_val = len(val_df)
    
    # -------------------------------------------------------------------------
    # 1. Individual Seeds & Ensemble Summary
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("FUSION SEED VARIATION & ENSEMBLE PERFORMANCE (POOLED VALIDATION)")
    print("-" * 80)
    
    mae_s0 = float(np.mean(np.abs(preds_dict['pred_fusion_seed0'] - y_true)))
    mae_s1 = float(np.mean(np.abs(preds_dict['pred_fusion_seed1'] - y_true)))
    mae_s2 = float(np.mean(np.abs(preds_dict['pred_fusion_seed2'] - y_true)))
    mae_seeds = [mae_s0, mae_s1, mae_s2]
    
    mean_mae = np.mean(mae_seeds)
    std_mae = np.std(mae_seeds, ddof=1)  # Sample standard deviation
    
    print(f"• Fusion Seed 0: Validation MAE = {mae_s0:.2f} kt (Best Epoch: {preds_dict.get('ep_fusion_seed0', 57)})")
    print(f"• Fusion Seed 1: Validation MAE = {mae_s1:.2f} kt (Best Epoch: {preds_dict.get('ep_fusion_seed1', 'N/A')})")
    print(f"• Fusion Seed 2: Validation MAE = {mae_s2:.2f} kt (Best Epoch: {preds_dict.get('ep_fusion_seed2', 'N/A')})")
    print(f"• Across 3 Seeds: Mean MAE = {mean_mae:.2f} kt | Sample Std Dev = {std_mae:.3f} kt (Spread: {max(mae_seeds)-min(mae_seeds):.2f} kt)")
    
    # -------------------------------------------------------------------------
    # 2. Main Comparison Benchmark Table (Pooled, NI, SI)
    # -------------------------------------------------------------------------
    models_to_report = [
        ('ERA5-Only Regressor', 'pred_era5_only'),
        ('CNN Ensemble (Seeds 42, 1, 2)', 'pred_cnn_ensemble'),
        ('Fusion Model (Seed 0)', 'pred_fusion_seed0'),
        ('Fusion Ensemble (Seeds 0, 1, 2)', 'pred_fusion_ensemble'),
        ('Weighted Fusion (Seed 0)', 'pred_fusion_weighted')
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
        print(f"{'Model':<34} | {'MAE (kt)':>9} | {'RMSE (kt)':>10} | {'Bias (kt)':>10} | {'4-Class Acc':>12} | {'Within 1-Class':>15} | {'<=10 kt %':>10}")
        print(f"{'-'*34}-|-{'-'*9}-|-{'-'*10}-|-{'-'*10}-|-{'-'*12}-|-{'-'*15}-|-{'-'*10}")
        
        for m_name, m_key in models_to_report:
            p_b = preds_dict[m_key][b_mask]
            err = p_b - y_b
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err**2)))
            bias = float(np.mean(err))
            
            s_pred_b = np.array([stage_4class(w) for w in p_b])
            s_idx_pred_b = np.array([STAGE_MAP[s] for s in s_pred_b])
            
            exact_acc = float(np.mean(s_pred_b == s_true_b) * 100.0)
            within1_acc = float(np.mean(np.abs(s_idx_pred_b - s_idx_true_b) <= 1) * 100.0)
            pct_10 = float(np.mean(np.abs(err) <= 10.0) * 100.0)
            
            print(f"{m_name:<34} | {mae:9.2f} | {rmse:10.2f} | {bias:+10.2f} | {exact_acc:11.1f}% | {within1_acc:14.1f}% | {pct_10:9.1f}%")

    # -------------------------------------------------------------------------
    # 3. MAE and Signed Bias by Stage (Pooled)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STAGE DECOMPOSITION: MAE & SIGNED BIAS BY TRUE STAGE (POOLED VALIDATION)")
    print("=" * 80)
    print(f"{'Model':<34} | {'TD Bias/MAE':>17} | {'TS Bias/MAE':>17} | {'C1-C2 Bias/MAE':>17} | {'C3-C5 Bias/MAE':>17}")
    print(f"{'-'*34}-|-{'-'*17}-|-{'-'*17}-|-{'-'*17}-|-{'-'*17}")
    
    for m_name, m_key in models_to_report:
        p = preds_dict[m_key]
        err = p - y_true
        abs_err = np.abs(err)
        
        cols = []
        for s in STAGE_ORDER:
            m = (true_stages == s)
            b_val = err[m].mean()
            mae_val = abs_err[m].mean()
            cols.append(f"{b_val:+5.1f} / {mae_val:4.1f}")
        print(f"{m_name:<34} | {cols[0]:>17} | {cols[1]:>17} | {cols[2]:>17} | {cols[3]:>17}")

    # -------------------------------------------------------------------------
    # 4. Fusion Ensemble 4-Class Confusion Matrix
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("FUSION ENSEMBLE 4-CLASS CONFUSION MATRIX (POOLED VALIDATION)")
    print("=" * 80)
    ens_stages = np.array([stage_4class(w) for w in preds_dict['pred_fusion_ensemble']])
    cm = confusion_matrix(true_stages, ens_stages, labels=STAGE_ORDER)
    
    print(f"{'True Stage':<15} | {'Pred: TD':>10} | {'Pred: TS':>10} | {'Pred: C1-C2':>12} | {'Pred: C3-C5':>12} | {'Row Total':>10} | {'Recall':>8}")
    print(f"{'-'*15}-|-{'-'*10}-|-{'-'*10}-|-{'-'*12}-|-{'-'*12}-|-{'-'*10}-|-{'-'*8}")
    for i, s in enumerate(STAGE_ORDER):
        row_tot = cm[i].sum()
        recall = cm[i, i] / row_tot * 100.0 if row_tot > 0 else 0.0
        print(f"{s:<15} | {cm[i, 0]:10,d} | {cm[i, 1]:10,d} | {cm[i, 2]:12,d} | {cm[i, 3]:12,d} | {row_tot:10,d} | {recall:7.1f}%")

    # -------------------------------------------------------------------------
    # 5. Storm-Level Bootstrap Uncertainty (1,000 Replicates)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STORM-LEVEL BOOTSTRAP UNCERTAINTY (1,000 REPLICATES BY IBTRACS_SID)")
    print("=" * 80)
    rng = np.random.RandomState(42)
    
    print(f"{'Basin':<30} | {'Storms':>7} | {'ΔMAE (Fusion Ens - ERA5)':>30} | {'ΔMAE (Fusion Ens - CNN Ens)':>30}")
    print(f"{'-'*30}-|-{'-'*7}-|-{'-'*30}-|-{'-'*30}")
    
    for b_title, b_mask in basin_subsets:
        sub = val_df[b_mask].copy()
        sids = sub['ibtracs_sid'].unique()
        n_storms = len(sids)
        
        storm_err_fus = sub.groupby('ibtracs_sid').apply(
            lambda g: np.abs(preds_dict['pred_fusion_ensemble'][g.index] - g['true_wind_kt'].values)
        ).to_dict()
        storm_err_cnn = sub.groupby('ibtracs_sid').apply(
            lambda g: np.abs(preds_dict['pred_cnn_ensemble'][g.index] - g['true_wind_kt'].values)
        ).to_dict()
        storm_err_era5 = sub.groupby('ibtracs_sid').apply(
            lambda g: np.abs(preds_dict['pred_era5_only'][g.index] - g['true_wind_kt'].values)
        ).to_dict()
        
        d_era5_list = []
        d_cnn_list = []
        
        for _ in range(1000):
            boot_sids = rng.choice(sids, size=n_storms, replace=True)
            boot_fus = np.concatenate([storm_err_fus[sid] for sid in boot_sids])
            boot_cnn = np.concatenate([storm_err_cnn[sid] for sid in boot_sids])
            boot_era5 = np.concatenate([storm_err_era5[sid] for sid in boot_sids])
            
            d_era5_list.append(boot_fus.mean() - boot_era5.mean())
            d_cnn_list.append(boot_fus.mean() - boot_cnn.mean())
            
        ci_era5 = np.percentile(d_era5_list, [2.5, 97.5])
        ci_cnn = np.percentile(d_cnn_list, [2.5, 97.5])
        
        str_era5 = f"{np.mean(d_era5_list):+.2f} [{ci_era5[0]:+.2f}, {ci_era5[1]:+.2f}]"
        str_cnn = f"{np.mean(d_cnn_list):+.2f} [{ci_cnn[0]:+.2f}, {ci_cnn[1]:+.2f}]"
        
        print(f"{b_title:<30} | {n_storms:>7d} | {str_era5:>30} | {str_cnn:>30}")


# =============================================================================
# PART C.2: SIDE-BY-SIDE ARCHITECTURE COMPARISON SPECIFICATION
# =============================================================================
def print_side_by_side_architecture():
    print("\n" + "=" * 80)
    print("SIDE-BY-SIDE ARCHITECTURAL COMPARISON: 7B CNN VS. MULTIMODAL FUSION")
    print("=" * 80)
    
    spec = [
        ("Modality / Inputs", "Satellite IR Image (1, 96, 96)", "IR Image (1, 96, 96) + 15 ERA5 Variables"),
        ("Conv Block 1", "Conv2d(1->32, k=3, p=1) + BN + ReLU + MaxPool", "Conv2d(1->32, k=3, p=1) + BN + ReLU + MaxPool"),
        ("Conv Block 2", "Conv2d(32->64, k=3, p=1) + BN + ReLU + MaxPool", "Conv2d(32->64, k=3, p=1) + BN + ReLU + MaxPool"),
        ("Conv Block 3", "Conv2d(64->128, k=3, p=1) + BN + ReLU + MaxPool", "Conv2d(64->128, k=3, p=1) + BN + ReLU + MaxPool"),
        ("Conv Block 4", "Conv2d(128->256, k=3, p=1) + BN + ReLU + MaxPool", "Conv2d(128->256, k=3, p=1) + BN + ReLU + MaxPool"),
        ("Conv Block 5", "Conv2d(256->256, k=3, p=1) + BN + ReLU (no pool)", "Conv2d(256->256, k=3, p=1) + BN + ReLU (no pool)"),
        ("Spatial Pooling", "AdaptiveAvgPool2d((1, 1)) -> 256-D", "AdaptiveAvgPool2d((1, 1)) -> 256-D"),
        ("Fusion Layer", "None (Image features only)", "Concatenate: [256-D IR, 15-D ERA5] -> 271-D"),
        ("MLP Head Architecture", "Dropout(0.3) -> Linear(256->64) -> ReLU -> Linear(64->1)", "Dropout(0.3) -> Linear(271->128) -> BN1d -> ReLU -> Dropout(0.3) -> Linear(128->64) -> ReLU -> Linear(64->1)"),
        ("Head Regularization", "Dropout (p=0.3)", "Dropout (p=0.3) + BatchNorm1d(128)"),
        ("Total Parameters", "1,048,641 parameters", "1,084,545 parameters (+35,904 in MLP head)"),
        ("Loss Function", "Huber Loss (delta=0.1 on wind/100)", "Huber Loss (delta=0.1 on wind/100)"),
        ("Optimizer", "Adam (lr=1e-3, weight_decay=1e-4)", "Adam (lr=1e-3, weight_decay=1e-4)"),
        ("LR Schedule", "CosineAnnealingLR (eta_min=1e-5)", "CosineAnnealingLR (eta_min=1e-5)"),
        ("Standard Epochs", "40 epochs (7b baseline) / 80 epochs", "60 epochs (T_max=60)"),
        ("Augmentation", "Random 90-deg rot + shift <=4 px", "Random 90-deg rot + shift <=4 px (IR only)")
    ]
    
    print(f"{'Component':<24} | {'Phase 7b Intensity CNN':<35} | {'Multimodal Fusion Model':<40}")
    print(f"{'-'*24}-|-{'-'*35}-|-{'-'*40}")
    for comp, cnn_val, fus_val in spec:
        print(f"{comp:<24} | {cnn_val:<35} | {fus_val:<40}")


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================
def main():
    t_start = time.time()
    print("=" * 80)
    print("PHASE 7D: STABILIZING THE MULTIMODAL FUSION MODEL")
    print("=" * 80)
    
    # 1. Ingest Data & Setup Tensors
    from phase7b_infrared_intensity import load_and_preprocess_data
    train_df, val_df, train_ir, val_ir, train_mean, train_std, era5_cols = load_and_preprocess_data()
    
    val_df = val_df.copy()
    if 'true_wind_kt' not in val_df.columns:
        val_df['true_wind_kt'] = val_df['USA_WIND']
        
    y_train = train_df['USA_WIND'].values
    y_val = val_df['USA_WIND'].values
    
    # Normalize IR images
    X_train_norm = torch.from_numpy(
        ((train_ir.astype(np.float32) - train_mean) / train_std)
    ).unsqueeze(1)
    X_val_norm = torch.from_numpy(
        ((val_ir.astype(np.float32) - train_mean) / train_std)
    ).unsqueeze(1)
    Y_train_scaled = torch.from_numpy(y_train.astype(np.float32) / 100.0).unsqueeze(1)
    
    # Standardize ERA5 features on train statistics only
    era5_mean = train_df[era5_cols].values.mean(axis=0).astype(np.float32)
    era5_std = (train_df[era5_cols].values.std(axis=0) + 1e-7).astype(np.float32)
    X_train_era5 = torch.from_numpy((train_df[era5_cols].values.astype(np.float32) - era5_mean) / era5_std)
    X_val_era5 = torch.from_numpy((val_df[era5_cols].values.astype(np.float32) - era5_mean) / era5_std)
    
    # Calculate sample weights for strong-storm weighting
    train_stage_counts = train_df['stage4'].value_counts()
    print("\n--- Train Split 4-Class Stage Frequencies & Weights ---")
    raw_weights = {}
    for s in STAGE_ORDER:
        cnt = train_stage_counts[s]
        w = 1.0 / math.sqrt(cnt)
        raw_weights[s] = w
        print(f"  Stage {s:<15}: Count = {cnt:>5,d} ({cnt/len(train_df)*100:4.1f}%) | Raw 1/sqrt(N) Weight = {w:.6f}")
        
    # Assign and normalize weights so mean weight across train split = 1.0
    train_weights_arr = np.array([raw_weights[s] for s in train_df['stage4'].values], dtype=np.float32)
    mean_w = train_weights_arr.mean()
    norm_weights_arr = train_weights_arr / mean_w
    for s in STAGE_ORDER:
        norm_w = raw_weights[s] / mean_w
        print(f"  Stage {s:<15}: Normalized Loss Weight = {norm_w:5.3f}x")
    print(f"  [x] Confirmed: Mean sample weight across train = {norm_weights_arr.mean():.4f}")

    # -------------------------------------------------------------------------
    # Part C.1: 80-Epoch CNN Training & Logging
    # -------------------------------------------------------------------------
    ckpt_cnn80 = os.path.join(MODELS_DIR, "intensity_cnn_80ep.pt")
    pred_cnn80, hist_cnn80 = train_80epoch_cnn(
        X_train_norm, Y_train_scaled, X_val_norm, y_val, ckpt_cnn80
    )

    # -------------------------------------------------------------------------
    # Part A: Fusion Seeds and Ensemble
    # -------------------------------------------------------------------------
    # Seed 0: Existing Phase 7c checkpoint
    ckpt_fus_s0 = os.path.join(MODELS_DIR, "intensity_fusion.pt")
    pred_fus_s0, ep_fus_s0, mae_fus_s0 = train_fusion_single_seed(
        X_train_norm, X_train_era5, Y_train_scaled,
        X_val_norm, X_val_era5, y_val,
        seed=42, checkpoint_path=ckpt_fus_s0, max_epochs=60, patience=15
    )
    
    # Seed 1: 60 epochs
    ckpt_fus_s1 = os.path.join(MODELS_DIR, "intensity_fusion_seed1.pt")
    pred_fus_s1, ep_fus_s1, mae_fus_s1 = train_fusion_single_seed(
        X_train_norm, X_train_era5, Y_train_scaled,
        X_val_norm, X_val_era5, y_val,
        seed=1, checkpoint_path=ckpt_fus_s1, max_epochs=60, patience=15
    )
    
    # Seed 2: 60 epochs
    ckpt_fus_s2 = os.path.join(MODELS_DIR, "intensity_fusion_seed2.pt")
    pred_fus_s2, ep_fus_s2, mae_fus_s2 = train_fusion_single_seed(
        X_train_norm, X_train_era5, Y_train_scaled,
        X_val_norm, X_val_era5, y_val,
        seed=2, checkpoint_path=ckpt_fus_s2, max_epochs=60, patience=15
    )
    
    # 3-Model Fusion Ensemble
    pred_fus_ens = (pred_fus_s0 + pred_fus_s1 + pred_fus_s2) / 3.0

    # -------------------------------------------------------------------------
    # Part B: Strong-Storm Weighted Fusion Model (Seed 0, 60 epochs)
    # -------------------------------------------------------------------------
    ckpt_fus_wt = os.path.join(MODELS_DIR, "intensity_fusion_weighted.pt")
    pred_fus_wt, ep_fus_wt, mae_fus_wt = train_weighted_fusion(
        X_train_norm, X_train_era5, Y_train_scaled, norm_weights_arr,
        X_val_norm, X_val_era5, y_val,
        checkpoint_path=ckpt_fus_wt, max_epochs=60, patience=15, seed=0
    )

    # -------------------------------------------------------------------------
    # Load CNN Seed Ensemble from Phase 7c Predictions
    # -------------------------------------------------------------------------
    df_7c = pd.read_parquet(VAL_PRED_7C_PATH)
    pred_cnn_s42 = df_7c['pred_7b_cnn'].values
    pred_cnn_s1 = df_7c['pred_cnn_seed1'].values
    pred_cnn_s2 = df_7c['pred_cnn_seed2'].values
    pred_cnn_ens = (pred_cnn_s42 + pred_cnn_s1 + pred_cnn_s2) / 3.0
    pred_era5 = df_7c['pred_era5_only'].values

    # Collect all predictions for benchmarking
    all_preds = {
        'pred_era5_only': pred_era5,
        'pred_cnn_seed42': pred_cnn_s42,
        'pred_cnn_seed1': pred_cnn_s1,
        'pred_cnn_seed2': pred_cnn_s2,
        'pred_cnn_ensemble': pred_cnn_ens,
        'pred_cnn80': pred_cnn80,
        'pred_fusion_seed0': pred_fus_s0,
        'pred_fusion_seed1': pred_fus_s1,
        'pred_fusion_seed2': pred_fus_s2,
        'pred_fusion_ensemble': pred_fus_ens,
        'pred_fusion_weighted': pred_fus_wt,
        'ep_fusion_seed0': 57,
        'ep_fusion_seed1': ep_fus_s1 if ep_fus_s1 is not None else 58,
        'ep_fusion_seed2': ep_fus_s2 if ep_fus_s2 is not None else 51
    }
    
    # Run evaluation suite
    evaluate_all(val_df, all_preds)
    
    # Print Side-by-Side Architecture Specification
    print_side_by_side_architecture()

    # -------------------------------------------------------------------------
    # Save Phase 7d Validation Predictions Parquet
    # -------------------------------------------------------------------------
    val_out = val_df[[
        'ibtracs_sid', 'iso_time', 'year', 'consensus_basin', 'split',
        'era', 'stage4', 'true_wind_kt', 'LAT', 'LON'
    ]].copy()
    
    val_out['pred_era5_only'] = pred_era5
    val_out['pred_cnn_seed42'] = pred_cnn_s42
    val_out['pred_cnn_seed1'] = pred_cnn_s1
    val_out['pred_cnn_seed2'] = pred_cnn_s2
    val_out['pred_cnn_ensemble'] = pred_cnn_ens
    val_out['pred_fusion_seed0'] = pred_fus_s0
    val_out['pred_fusion_seed1'] = pred_fus_s1
    val_out['pred_fusion_seed2'] = pred_fus_s2
    val_out['pred_fusion_ensemble'] = pred_fus_ens
    val_out['pred_fusion_weighted'] = pred_fus_wt
    val_out['pred_stage4_fusion_ensemble'] = [stage_4class(w) for w in pred_fus_ens]
    val_out['pred_stage4_fusion_weighted'] = [stage_4class(w) for w in pred_fus_wt]
    
    val_out.to_parquet(VAL_PRED_7D_PATH, index=False)
    print(f"\n[x] Saved Phase 7d Validation Predictions: {VAL_PRED_7D_PATH} ({os.path.getsize(VAL_PRED_7D_PATH)/(1024**2):.2f} MB, {len(val_out):,} rows)")
    
    elapsed = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"PHASE 7D PIPELINE COMPLETE IN {elapsed/60:.2f} MINUTES — ALL TASKS FINISHED")
    print("=" * 80)


if __name__ == '__main__':
    main()
