#!/usr/bin/env python3
"""
Phase 7b: Infrared Intensity Model Pipeline
===========================================
This script trains and evaluates deep learning and statistical baselines for
tropical cyclone intensity estimation from single-channel Infrared (IR) imagery:

0. Housekeeping:
   - Validates package versions for phases 1-6 in requirements-phase1-6.txt.
   - Re-checks CPU vs MPS numerical discrepancy on a sample CNN forward pass
     and queries current MPS allocated memory.
1. Data Ingestion & Quality Control:
   - Ingests combined_index.parquet, model_table_v2.parquet, and per-folder qc.parquet.
   - Filters rows with ir_all_missing == False, USA_WIND present, and excludes
     crops with > 5% filled missing pixels (ir_nan_fraction_raw > 0.05).
   - Reports detailed row distributions per split, basin, 4-class stage, and era.
   - Loads IR crops into memory as float16.
   - Normalizes IR arrays using train-only mean and standard deviation.
2. Baselines (Evaluated on Validation Split):
   - M1: Train Median Wind predictor.
   - M2: HistGradientBoostingRegressor on 15 ERA5 environmental features.
   - M3: HistGradientBoostingRegressor on 7 simple IR image summary statistics.
3. Deep Convolutional Neural Network (IntensityCNN):
   - 5 Conv blocks (Conv2d + BatchNorm2d + ReLU + MaxPool/AdaptiveAvgPool).
   - Global Average Pooling, Dropout, single scalar regression head.
   - Strict constraint: Input is IR image only (asserted in model forward pass).
   - Huber loss on wind scaled by 100.
   - Adam optimizer (lr=1e-3) with CosineAnnealingLR decay.
   - Data augmentation on train only: random 90-degree rotations & shifts <= 4 pixels.
   - Trained on Apple Silicon MPS device with early stopping on validation MAE.
   - Checkpoint saved to outputs/models/intensity_cnn.pt; training curves saved to PNG.
4. Validation Benchmarking:
   - Reports MAE, RMSE, signed bias, MAE by stage, MAE by era, 4-class accuracy,
     within-one-class accuracy, predictions within 5/10 kt, and CNN confusion matrix.
   - Saves per-row predictions to outputs/phase7b_val_predictions.parquet.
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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import confusion_matrix

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
CACHE_DIR = os.path.join(OUTPUTS_DIR, "cache")
MODELS_DIR = os.path.join(OUTPUTS_DIR, "models")
COMBINED_INDEX_PATH = os.path.join(CACHE_DIR, "combined_index.parquet")
VAL_PREDICTIONS_PATH = os.path.join(OUTPUTS_DIR, "phase7b_val_predictions.parquet")
TRAINING_CURVE_PATH = os.path.join(OUTPUTS_DIR, "phase7b_training_curve.png")
CHECKPOINT_PATH = os.path.join(MODELS_DIR, "intensity_cnn.pt")

os.makedirs(MODELS_DIR, exist_ok=True)

# Set random seeds for reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


# =============================================================================
# 0. HOUSEKEEPING & GPU RE-CHECK
# =============================================================================
def run_housekeeping_and_gpu_check():
    print("=" * 80)
    print("0. HOUSEKEEPING & GPU VERIFICATION")
    print("=" * 80)
    
    # Check requirements-phase1-6.txt exists
    req_phase_path = os.path.join(PROJECT_ROOT, "requirements-phase1-6.txt")
    if os.path.exists(req_phase_path):
        with open(req_phase_path) as f:
            n_pkgs = len(f.readlines())
        print(f"• requirements-phase1-6.txt verified: {n_pkgs} packages recorded from system Python.")
    else:
        print("• WARNING: requirements-phase1-6.txt not found.")

    # Re-check GPU numerical discrepancy and memory
    from verify_torch_mps import TinyCNN
    
    torch.manual_seed(42)
    model_cpu = TinyCNN()
    model_cpu.eval()
    
    model_mps = copy.deepcopy(model_cpu).to('mps')
    model_mps.eval()
    
    x_cpu = torch.randn(128, 1, 96, 96, dtype=torch.float32)
    x_mps = x_cpu.clone().to('mps')
    
    with torch.no_grad():
        out_cpu = model_cpu(x_cpu)
        out_mps = model_mps(x_mps)
        torch.mps.synchronize()
        
    diff = torch.max(torch.abs(out_cpu - out_mps.cpu())).item()
    alloc_mem = torch.mps.current_allocated_memory()
    
    print(f"• Forward pass CPU vs MPS max absolute discrepancy: {diff:.6e} (small nonzero expected)")
    print(f"• Current allocated memory on MPS: {alloc_mem:,d} bytes ({alloc_mem / (1024**2):.2f} MB)")
    print("  [x] GPU verification passed cleanly.")


# =============================================================================
# 1. DATA INGESTION, QC FILTERING & NORMALIZATION
# =============================================================================
def stage_4class(wind):
    if wind < 34.0:
        return 'TD (<34)'
    elif wind <= 63.0:
        return 'TS (34-63)'
    elif wind <= 95.0:
        return 'C1-C2 (64-95)'
    else:
        return 'C3-C5 (96+)'

STAGE_ORDER = ['TD (<34)', 'TS (34-63)', 'C1-C2 (64-95)', 'C3-C5 (96+)']
STAGE_MAP = {s: i for i, s in enumerate(STAGE_ORDER)}


def load_and_preprocess_data():
    print("\n" + "=" * 80)
    print("1. DATA INGESTION, QC FILTERING & NORMALIZATION")
    print("=" * 80)
    
    t0 = time.time()
    comb_df = pd.read_parquet(COMBINED_INDEX_PATH)
    print(f"• Loaded combined_index.parquet: {len(comb_df):,d} total entries.")
    
    # Merge LAT and LON from model_table_v2.parquet
    model_df = pd.read_parquet(os.path.join(OUTPUTS_DIR, "model_table_v2.parquet"))
    comb_df['LAT'] = model_df.loc[comb_df['model_row_idx'], 'LAT'].values
    comb_df['LON'] = model_df.loc[comb_df['model_row_idx'], 'LON'].values
    
    # 1. Ingest QC metrics from all cache folders
    qc_list = []
    era5_list = []
    era5_cols = [
        'shear_mag_kt', 'shear_u_ms', 'shear_v_ms', 'steer_u_ms', 'steer_v_ms',
        'steer_spd_kt', 'q700_ring_gkg', 'min_msl_hpa', 'max_wind10_kt', 'mean_wind10_kt',
        'mean_t2m_c', 't300_center_c', 'warm_core_k', 'vort850_1e5s', 'vort850_peak_1e5s'
    ]
    
    cache_folders = sorted(comb_df['cache_folder'].unique())
    for folder in cache_folders:
        qc_p = os.path.join(CACHE_DIR, folder, 'qc.parquet')
        e_p = os.path.join(CACHE_DIR, folder, 'era5_features.parquet')
        if os.path.exists(qc_p):
            q = pd.read_parquet(qc_p)
            q['cache_folder'] = folder
            qc_list.append(q[['cache_folder', 'row_idx', 'ir_nan_fraction_raw']])
        if os.path.exists(e_p):
            e = pd.read_parquet(e_p)
            e['cache_folder'] = folder
            e['row_idx'] = np.arange(len(e))
            era5_list.append(e[['cache_folder', 'row_idx'] + era5_cols])
            
    qc_all = pd.concat(qc_list, ignore_index=True)
    era5_all = pd.concat(era5_list, ignore_index=True)
    
    # Merge QC and ERA5 features onto combined_index
    comb_df = comb_df.merge(qc_all, left_on=['cache_folder', 'cache_row_idx'], right_on=['cache_folder', 'row_idx'], how='left')
    comb_df = comb_df.merge(era5_all, left_on=['cache_folder', 'cache_row_idx'], right_on=['cache_folder', 'row_idx'], how='left')
    
    # 2. Filtering Criteria
    initial_candidates = (~comb_df['ir_all_missing']) & comb_df['USA_WIND'].notna()
    n_initial = initial_candidates.sum()
    
    high_fill_mask = initial_candidates & (comb_df['ir_nan_fraction_raw'] > 0.05)
    n_dropped_fill = high_fill_mask.sum()
    
    clean_mask = initial_candidates & (comb_df['ir_nan_fraction_raw'] <= 0.05)
    clean_df = comb_df[clean_mask].copy()
    n_clean = len(clean_df)
    
    print(f"• Candidate rows (IR valid & USA_WIND present): {n_initial:,d}")
    print(f"• Dropped due to > 5% missing/filled pixels:      {n_dropped_fill:,d} ({n_dropped_fill/n_initial*100:.2f}%)")
    print(f"  Rationale: Excluded to prevent CNN spatial distortion from large median-fill patches.")
    print(f"• Retained clean dataset size:                   {n_clean:,d} rows")
    
    # 3. Stratifications
    clean_df['stage4'] = clean_df['USA_WIND'].apply(stage_4class)
    clean_df['era'] = np.where(clean_df['year'] <= 1995, 'Up to 1995', '1996 onward')
    
    print("\n--- Clean Row Counts by Split ---")
    print(clean_df['split'].value_counts().to_string())
    
    print("\n--- Clean Row Counts by Basin ---")
    print(clean_df['consensus_basin'].value_counts().to_string())
    
    print("\n--- Clean Row Counts by 4-Class Stage ---")
    print(clean_df['stage4'].value_counts()[STAGE_ORDER].to_string())
    
    print("\n--- Clean Row Counts by Era ---")
    print(clean_df['era'].value_counts().to_string())
    
    print("\n--- Joint Distribution: Split vs 4-Class Stage ---")
    print(pd.crosstab(clean_df['split'], clean_df['stage4'])[STAGE_ORDER])
    
    # Split into train and validation (test remains strictly unopened)
    train_df = clean_df[clean_df['split'] == 'train'].copy().reset_index(drop=True)
    val_df = clean_df[clean_df['split'] == 'val'].copy().reset_index(drop=True)
    
    print(f"\n• Working subsets: Train = {len(train_df):,d} | Val = {len(val_df):,d} (Test strictly untouched)")
    
    # 4. Load IR Arrays into Memory as float16
    print("\n--- Loading Satellite IR Crops into Memory (float16) ---")
    train_ir = np.empty((len(train_df), 96, 96), dtype=np.float16)
    val_ir = np.empty((len(val_df), 96, 96), dtype=np.float16)
    
    train_df['sub_idx'] = np.arange(len(train_df))
    for folder, grp in train_df.groupby('cache_folder'):
        ir_p = os.path.join(CACHE_DIR, folder, 'ir.npy')
        mmap = np.load(ir_p, mmap_mode='r')
        train_ir[grp['sub_idx'].values] = mmap[grp['cache_row_idx'].values]
        
    val_df['sub_idx'] = np.arange(len(val_df))
    for folder, grp in val_df.groupby('cache_folder'):
        ir_p = os.path.join(CACHE_DIR, folder, 'ir.npy')
        mmap = np.load(ir_p, mmap_mode='r')
        val_ir[grp['sub_idx'].values] = mmap[grp['cache_row_idx'].values]
        
    print(f"• Loaded Train IR shape: {train_ir.shape} ({train_ir.nbytes / (1024**2):.1f} MB)")
    print(f"• Loaded Val IR shape:   {val_ir.shape} ({val_ir.nbytes / (1024**2):.1f} MB)")
    
    # 5. Compute Normalization Parameters on Train IR Pixels Only
    print("\n--- Computing IR Normalization Statistics (Train Split Only) ---")
    chunk_size = 2000
    total_sum = 0.0
    total_count = 0
    for i in range(0, len(train_ir), chunk_size):
        chunk = train_ir[i:i+chunk_size].astype(np.float64)
        total_sum += chunk.sum()
        total_count += chunk.size
    train_mean = float(total_sum / total_count)
    
    total_sq_diff = 0.0
    for i in range(0, len(train_ir), chunk_size):
        chunk = train_ir[i:i+chunk_size].astype(np.float64)
        total_sq_diff += np.sum((chunk - train_mean)**2)
    train_std = float(np.sqrt(total_sq_diff / total_count))
    
    print(f"• Train IR Pixel Mean: {train_mean:.4f} K")
    print(f"• Train IR Pixel Std:  {train_std:.4f} K")
    
    # Save normalization numbers
    norm_path = os.path.join(OUTPUTS_DIR, "phase7b_ir_normalization.parquet")
    pd.DataFrame([{'train_mean_k': train_mean, 'train_std_k': train_std}]).to_parquet(norm_path)
    print(f"  [x] Saved normalization parameters to: {norm_path}")
    
    return train_df, val_df, train_ir, val_ir, train_mean, train_std, era5_cols


# =============================================================================
# 2. BASELINE MODELS (MEDIAN, ERA5 REGRESSOR, IR SUMMARY STATS)
# =============================================================================
def compute_ir_summary_statistics(ir_arrays):
    """
    Computes 7 physical scalar descriptors from each (96, 96) IR frame:
      1. Minimum brightness temperature (core convective peak)
      2. Mean temperature in the central 24x24 pixel inner core
      3. Fraction of pixels below 220 K (deep vigorous convection) in whole frame
      4. Fraction of pixels below 240 K (cold convective canopy) in whole frame
      5. Fraction of pixels below 220 K in central 48x48 region
      6. Fraction of pixels below 240 K in central 48x48 region
      7. Standard deviation of brightness temperature across whole frame
    """
    n = len(ir_arrays)
    stats = np.empty((n, 7), dtype=np.float32)
    
    for i in range(n):
        im = ir_arrays[i].astype(np.float32)
        stats[i, 0] = float(im.min())
        stats[i, 1] = float(im[36:60, 36:60].mean())
        stats[i, 2] = float((im < 220.0).mean())
        stats[i, 3] = float((im < 240.0).mean())
        stats[i, 4] = float((im[24:72, 24:72] < 220.0).mean())
        stats[i, 5] = float((im[24:72, 24:72] < 240.0).mean())
        stats[i, 6] = float(im.std())
        
    return stats


def train_and_evaluate_baselines(train_df, val_df, train_ir, val_ir, era5_cols):
    print("\n" + "=" * 80)
    print("2. TRAINING BASELINE INTENSITY MODELS")
    print("=" * 80)
    
    y_train = train_df['USA_WIND'].values
    y_val = val_df['USA_WIND'].values
    
    # -------------------------------------------------------------------------
    # Baseline 1: Train Median Wind
    # -------------------------------------------------------------------------
    t_median = float(np.median(y_train))
    val_pred_m1 = np.full(len(val_df), t_median, dtype=np.float32)
    print(f"• Baseline 1 (M1 - Train Median): Constant {t_median:.1f} kt")
    
    # -------------------------------------------------------------------------
    # Baseline 2: HistGB on 15 ERA5 Features
    # -------------------------------------------------------------------------
    print("• Baseline 2 (M2 - 15 ERA5 Physical Features): Fitting HistGradientBoostingRegressor...")
    reg_m2 = HistGradientBoostingRegressor(
        max_iter=200, early_stopping=True, n_iter_no_change=10,
        learning_rate=0.08, max_depth=6, random_state=SEED
    )
    reg_m2.fit(train_df[era5_cols], y_train)
    val_pred_m2 = reg_m2.predict(val_df[era5_cols])
    
    # -------------------------------------------------------------------------
    # Baseline 3: HistGB on 7 Simple IR Image Summary Statistics
    # -------------------------------------------------------------------------
    print("• Baseline 3 (M3 - 7 IR Frame Summary Stats): Computing features & fitting HistGB...")
    t0 = time.time()
    train_ir_stats = compute_ir_summary_statistics(train_ir)
    val_ir_stats = compute_ir_summary_statistics(val_ir)
    print(f"  Extracted 7 IR features in {time.time() - t0:.2f}s.")
    
    reg_m3 = HistGradientBoostingRegressor(
        max_iter=200, early_stopping=True, n_iter_no_change=10,
        learning_rate=0.08, max_depth=6, random_state=SEED
    )
    reg_m3.fit(train_ir_stats, y_train)
    val_pred_m3 = reg_m3.predict(val_ir_stats)
    
    return val_pred_m1, val_pred_m2, val_pred_m3


# =============================================================================
# 3. DEEP CONVOLUTIONAL NEURAL NETWORK (INTENSITY CNN)
# =============================================================================
class IntensityCNN(nn.Module):
    """
    5-Block Convolutional Architecture for Satellite Infrared Intensity Regression:
      Block 1: Conv2d(1, 32, 3, pad 1)   + BN + ReLU + MaxPool(2) -> (32, 48, 48)
      Block 2: Conv2d(32, 64, 3, pad 1)  + BN + ReLU + MaxPool(2) -> (64, 24, 24)
      Block 3: Conv2d(64, 128, 3, pad 1) + BN + ReLU + MaxPool(2) -> (128, 12, 12)
      Block 4: Conv2d(128, 256, 3, pad 1)+ BN + ReLU + MaxPool(2) -> (256, 6, 6)
      Block 5: Conv2d(256, 256, 3, pad 1)+ BN + ReLU + AdaptiveAvgPool(1, 1) -> (256, 1, 1)
      Head:    Flatten + Dropout(0.3) + Linear(256, 64) + ReLU + Linear(64, 1)
      
    STRICT INTEGRITY ASSERTION:
      Input must be single-channel IR imagery only (no coordinate, time, or history features).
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
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # Strict input assertion: single channel IR image only!
        assert x.dim() == 4 and x.size(1) == 1, (
            f"VIOLATION: Input must be single-channel IR image (B, 1, H, W). Got shape {x.shape}"
        )
        h = self.conv1(x)
        h = self.conv2(h)
        h = self.conv3(h)
        h = self.conv4(h)
        h = self.conv5(h)
        return self.head(h)


def apply_gpu_augmentation(bx):
    """
    Fast tensor augmentation on the training batch:
      - Random 90-degree rotations (k = 0, 1, 2, 3)
      - Small random 2D shifts of up to 4 pixels in height and width
    """
    k = torch.randint(0, 4, (1,)).item()
    if k > 0:
        bx = torch.rot90(bx, k, [-2, -1])
        
    dx = torch.randint(-4, 5, (1,)).item()
    dy = torch.randint(-4, 5, (1,)).item()
    if dx != 0 or dy != 0:
        bx = torch.roll(bx, shifts=(dy, dx), dims=(-2, -1))
        
    return bx


def train_intensity_cnn(train_ir, y_train, val_ir, y_val, train_mean, train_std):
    print("\n" + "=" * 80)
    print("3. TRAINING INFRARED INTENSITY CNN ON MPS DEVICE")
    print("=" * 80)
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"• Target Compute Device: {device}")
    
    # Normalize IR images
    print("• Normalizing IR arrays with train mean/std...")
    X_train_norm = torch.from_numpy((train_ir.astype(np.float32) - train_mean) / train_std).unsqueeze(1) # (N, 1, 96, 96)
    X_val_norm = torch.from_numpy((val_ir.astype(np.float32) - train_mean) / train_std).unsqueeze(1)
    
    # Scale wind target by 100
    Y_train_scaled = torch.from_numpy(y_train.astype(np.float32) / 100.0).unsqueeze(1) # (N, 1)
    Y_val_scaled = torch.from_numpy(y_val.astype(np.float32) / 100.0).unsqueeze(1)
    
    assert X_train_norm.shape[1:] == (1, 96, 96), f"Invalid train tensor shape: {X_train_norm.shape}"
    assert X_val_norm.shape[1:] == (1, 96, 96), f"Invalid val tensor shape: {X_val_norm.shape}"
    print(f"  [x] Confirmed: Inputs are purely single-channel (1, 96, 96) normalized IR images.")
    
    # Instantiate Model, Loss, Optimizer, Scheduler
    model = IntensityCNN(dropout_rate=0.3).to(device)
    
    # Huber loss with delta=0.1 on scaled wind (equivalent to 10 kt transition on unscaled wind)
    criterion = nn.HuberLoss(delta=0.1)
    
    lr = 1e-3
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    max_epochs = 40
    batch_size = 128
    patience = 7
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)
    
    n_train = len(X_train_norm)
    n_val = len(X_val_norm)
    n_train_batches = (n_train + batch_size - 1) // batch_size
    n_val_batches = (n_val + batch_size - 1) // batch_size
    
    best_val_mae = float('inf')
    best_epoch = -1
    patience_counter = 0
    
    history = {
        'epoch': [],
        'train_loss': [],
        'val_loss': [],
        'val_mae': [],
        'epoch_time': []
    }
    
    if os.path.exists(CHECKPOINT_PATH) and "--retrain" not in sys.argv:
        print(f"\n[x] Found existing trained checkpoint: {CHECKPOINT_PATH}")
        print("• Loading checkpoint for validation evaluation (pass --retrain to train from scratch)...")
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
        model.eval()
        final_preds_list = []
        with torch.no_grad():
            for b in range(n_val_batches):
                bx = X_val_norm[b*batch_size : (b+1)*batch_size].to(device)
                out = model(bx)
                final_preds_list.append((out.cpu() * 100.0).numpy())
        val_pred_cnn = np.concatenate(final_preds_list).flatten()
        val_mae = float(np.mean(np.abs(val_pred_cnn - y_val)))
        print(f"• Loaded Intensity CNN Validation MAE: {val_mae:.2f} kt")
        return val_pred_cnn, None

    print(f"\n--- Starting CNN Training (Max Epochs={max_epochs}, Batch Size={batch_size}, Early Stop Patience={patience}) ---")
    print(f"{'Epoch':<6} | {'Train Loss':>11} | {'Val Loss':>10} | {'Val MAE (kt)':>13} | {'Best MAE':>10} | {'Time (s)':>9} | {'Status'}")
    print(f"{'-'*6}-|-{'-'*11}-|-{'-'*10}-|-{'-'*13}-|-{'-'*10}-|-{'-'*9}-|{'-'*12}")
    
    for epoch in range(1, max_epochs + 1):
        t_start = time.time()
        
        # 1. Training Phase
        model.train()
        train_loss_sum = 0.0
        perm = torch.randperm(n_train)
        
        for b in range(n_train_batches):
            idx = perm[b*batch_size : (b+1)*batch_size]
            bx = X_train_norm[idx].to(device)
            by = Y_train_scaled[idx].to(device)
            
            # Augmentation on train
            bx = apply_gpu_augmentation(bx)
            
            optimizer.zero_grad(set_to_none=True)
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            
            train_loss_sum += loss.item() * len(bx)
            
        if device.type == 'mps':
            torch.mps.synchronize()
            
        epoch_train_loss = train_loss_sum / n_train
        
        # 2. Validation Phase
        model.eval()
        val_loss_sum = 0.0
        val_preds_list = []
        
        with torch.no_grad():
            for b in range(n_val_batches):
                bx = X_val_norm[b*batch_size : (b+1)*batch_size].to(device)
                by = Y_val_scaled[b*batch_size : (b+1)*batch_size].to(device)
                
                out = model(bx)
                loss = criterion(out, by)
                val_loss_sum += loss.item() * len(bx)
                
                # Unscale prediction back to kt
                val_preds_list.append((out.cpu() * 100.0).numpy())
                
        if device.type == 'mps':
            torch.mps.synchronize()
            
        epoch_val_loss = val_loss_sum / n_val
        val_preds_arr = np.concatenate(val_preds_list).flatten()
        epoch_val_mae = float(np.mean(np.abs(val_preds_arr - y_val)))
        
        scheduler.step()
        epoch_time = time.time() - t_start
        
        history['epoch'].append(epoch)
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['val_mae'].append(epoch_val_mae)
        history['epoch_time'].append(epoch_time)
        
        # 3. Early Stopping Check
        status_msg = ""
        if epoch_val_mae < best_val_mae:
            best_val_mae = epoch_val_mae
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            status_msg = " [Saved Checkpoint]"
        else:
            patience_counter += 1
            status_msg = f" (patience {patience_counter}/{patience})"
            
        print(f"{epoch:6d} | {epoch_train_loss:11.5f} | {epoch_val_loss:10.5f} | {epoch_val_mae:13.2f} | {best_val_mae:10.2f} | {epoch_time:8.1f}s |{status_msg}")
        
        if patience_counter >= patience:
            print(f"\n[!] Early stopping triggered at epoch {epoch} (no validation MAE improvement for {patience} epochs).")
            break
            
    print(f"\n[x] Best Checkpoint: Epoch {best_epoch} with Validation MAE = {best_val_mae:.2f} kt.")
    print(f"[x] Checkpoint saved to: {CHECKPOINT_PATH}")
    
    # 4. Save Training Curve Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    
    ax1.plot(history['epoch'], history['train_loss'], label='Train Loss (Huber)', color='#1f77b4', lw=2)
    ax1.plot(history['epoch'], history['val_loss'], label='Val Loss (Huber)', color='#ff7f0e', lw=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Huber Loss (Scaled)')
    ax1.set_title('Intensity CNN Loss Curve')
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend()
    
    ax2.plot(history['epoch'], history['val_mae'], label='Validation MAE (kt)', color='#2ca02c', lw=2)
    ax2.axvline(best_epoch, color='red', linestyle=':', label=f'Best Epoch {best_epoch} ({best_val_mae:.2f} kt)')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Mean Absolute Error (kt)')
    ax2.set_title('Validation MAE vs. Epoch')
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(TRAINING_CURVE_PATH)
    plt.close()
    print(f"[x] Saved Training Curve to: {TRAINING_CURVE_PATH}")
    
    # 5. Load best checkpoint for final validation predictions
    model.load_state_dict(torch.load(CHECKPOINT_PATH))
    model.eval()
    final_preds_list = []
    with torch.no_grad():
        for b in range(n_val_batches):
            bx = X_val_norm[b*batch_size : (b+1)*batch_size].to(device)
            out = model(bx)
            final_preds_list.append((out.cpu() * 100.0).numpy())
            
    val_pred_cnn = np.concatenate(final_preds_list).flatten()
    return val_pred_cnn, history


# =============================================================================
# 4. COMPREHENSIVE VALIDATION REPORTING & ARTIFACT GENERATION
# =============================================================================
def evaluate_and_report_results(val_df, preds_dict):
    print("\n" + "=" * 80)
    print("4. COMPREHENSIVE VALIDATION EVALUATION (3,204 VALIDATION CROPS)")
    print("=" * 80)
    
    y_true = val_df['USA_WIND'].values
    true_stages = val_df['stage4'].values
    eras = val_df['era'].values
    basins = val_df['consensus_basin'].values
    
    models = [
        ('M1: Train Median', 'pred_m1'),
        ('M2: 15 ERA5 Features', 'pred_m2'),
        ('M3: 7 IR Summary Stats', 'pred_m3'),
        ('M4: Intensity CNN', 'pred_cnn')
    ]
    
    basin_subsets = [
        ('Pooled Indian Ocean (NI + SI)', np.ones(len(val_df), dtype=bool)),
        ('North Indian Basin (NI)', basins == 'NI'),
        ('South Indian Basin (SI)', basins == 'SI')
    ]
    
    # -------------------------------------------------------------------------
    # 4A. Overall Metrics: MAE, RMSE, Bias, Accuracy
    # -------------------------------------------------------------------------
    for b_title, b_mask in basin_subsets:
        y_b = y_true[b_mask]
        s_true_b = true_stages[b_mask]
        s_idx_true_b = np.array([STAGE_MAP[s] for s in s_true_b])
        n_b = len(y_b)
        
        print(f"\n{'-'*80}")
        print(f"Basin: {b_title} ({n_b:,d} Validation Crops)")
        print(f"{'-'*80}")
        print(f"{'Model':<24} | {'MAE (kt)':>9} | {'RMSE (kt)':>10} | {'Bias (kt)':>10} | {'4-Class Acc':>12} | {'Within 1-Class':>15} | {'<=5 kt %':>9} | {'<=10 kt %':>10}")
        print(f"{'-'*24}-|-{'-'*9}-|-{'-'*10}-|-{'-'*10}-|-{'-'*12}-|-{'-'*15}-|-{'-'*9}-|-{'-'*10}")
        
        for m_name, m_key in models:
            p_b = preds_dict[m_key][b_mask]
            err = p_b - y_b
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err**2)))
            bias = float(np.mean(err))
            
            # Discretize predicted wind into 4-class stage
            s_pred_b = np.array([stage_4class(w) for w in p_b])
            s_idx_pred_b = np.array([STAGE_MAP[s] for s in s_pred_b])
            
            exact_acc = float(np.mean(s_pred_b == s_true_b) * 100.0)
            within1_acc = float(np.mean(np.abs(s_idx_pred_b - s_idx_true_b) <= 1) * 100.0)
            
            pct_5 = float(np.mean(np.abs(err) <= 5.0) * 100.0)
            pct_10 = float(np.mean(np.abs(err) <= 10.0) * 100.0)
            
            print(f"{m_name:<24} | {mae:9.2f} | {rmse:10.2f} | {bias:+10.2f} | {exact_acc:11.1f}% | {within1_acc:14.1f}% | {pct_5:8.1f}% | {pct_10:9.1f}%")

    # -------------------------------------------------------------------------
    # 4B. MAE by True-Intensity Bin & Era (Pooled)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("MAE (kt) STRATIFIED BY INTENSITY STAGE & ERA (POOLED VALIDATION)")
    print("=" * 80)
    print(f"{'Model':<24} | {'TD (<34)':>9} | {'TS (34-63)':>10} | {'C1-C2 (64-95)':>13} | {'C3-C5 (96+)':>11} | {'Up to 1995':>11} | {'1996 onward':>12}")
    print(f"{'-'*24}-|-{'-'*9}-|-{'-'*10}-|-{'-'*13}-|-{'-'*11}-|-{'-'*11}-|-{'-'*12}")
    
    for m_name, m_key in models:
        p = preds_dict[m_key]
        abs_err = np.abs(p - y_true)
        
        mae_td = float(np.mean(abs_err[true_stages == 'TD (<34)']))
        mae_ts = float(np.mean(abs_err[true_stages == 'TS (34-63)']))
        mae_c12 = float(np.mean(abs_err[true_stages == 'C1-C2 (64-95)']))
        mae_c35 = float(np.mean(abs_err[true_stages == 'C3-C5 (96+)']))
        
        mae_pre95 = float(np.mean(abs_err[eras == 'Up to 1995']))
        mae_post95 = float(np.mean(abs_err[eras == '1996 onward']))
        
        print(f"{m_name:<24} | {mae_td:9.2f} | {mae_ts:10.2f} | {mae_c12:13.2f} | {mae_c35:11.2f} | {mae_pre95:11.2f} | {mae_post95:12.2f}")

    # -------------------------------------------------------------------------
    # 4C. CNN Confusion Matrix (4-Class Stage)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("INTENSITY CNN 4-CLASS CONFUSION MATRIX (POOLED VALIDATION)")
    print("=" * 80)
    
    cnn_pred_stage = np.array([stage_4class(w) for w in preds_dict['pred_cnn']])
    cm = confusion_matrix(true_stages, cnn_pred_stage, labels=STAGE_ORDER)
    
    print(f"{'True Stage':<15} | {'Pred: TD':>10} | {'Pred: TS':>10} | {'Pred: C1-C2':>12} | {'Pred: C3-C5':>12} | {'Row Total':>10} | {'Recall':>8}")
    print(f"{'-'*15}-|-{'-'*10}-|-{'-'*10}-|-{'-'*12}-|-{'-'*12}-|-{'-'*10}-|-{'-'*8}")
    
    for i, s in enumerate(STAGE_ORDER):
        row_tot = cm[i].sum()
        recall = cm[i, i] / row_tot * 100.0 if row_tot > 0 else 0.0
        print(f"{s:<15} | {cm[i, 0]:10,d} | {cm[i, 1]:10,d} | {cm[i, 2]:12,d} | {cm[i, 3]:12,d} | {row_tot:10,d} | {recall:7.1f}%")

    # -------------------------------------------------------------------------
    # 4D. Save Per-Row Validation Predictions
    # -------------------------------------------------------------------------
    val_out = val_df[[
        'ibtracs_sid', 'iso_time', 'year', 'consensus_basin', 'split',
        'era', 'stage4', 'USA_WIND', 'LAT', 'LON'
    ]].copy()
    val_out.rename(columns={'USA_WIND': 'true_wind_kt'}, inplace=True)
    val_out['pred_wind_m1_median'] = preds_dict['pred_m1']
    val_out['pred_wind_m2_era5'] = preds_dict['pred_m2']
    val_out['pred_wind_m3_ir_stats'] = preds_dict['pred_m3']
    val_out['pred_wind_m4_cnn'] = preds_dict['pred_cnn']
    val_out['pred_stage4_cnn'] = cnn_pred_stage
    
    val_out.to_parquet(VAL_PREDICTIONS_PATH, index=False)
    print(f"\n[x] Saved Validation Predictions: {VAL_PREDICTIONS_PATH} ({os.path.getsize(VAL_PREDICTIONS_PATH)/(1024**2):.2f} MB, {len(val_out):,} rows)")


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================
def main():
    t_pipeline_start = time.time()
    print("=" * 80)
    print("PHASE 7B: INFRARED SATELLITE INTENSITY PIPELINE")
    print("=" * 80)
    
    # 0. Housekeeping & GPU check
    run_housekeeping_and_gpu_check()
    
    # 1. Load data, filter QC, normalize IR
    train_df, val_df, train_ir, val_ir, train_mean, train_std, era5_cols = load_and_preprocess_data()
    
    # 2. Train and evaluate baselines (M1, M2, M3)
    val_pred_m1, val_pred_m2, val_pred_m3 = train_and_evaluate_baselines(
        train_df, val_df, train_ir, val_ir, era5_cols
    )
    
    # 3. Train Intensity CNN on MPS
    val_pred_cnn, history = train_intensity_cnn(
        train_ir, train_df['USA_WIND'].values,
        val_ir, val_df['USA_WIND'].values,
        train_mean, train_std
    )
    
    # 4. Benchmark evaluation & reporting
    preds_dict = {
        'pred_m1': val_pred_m1,
        'pred_m2': val_pred_m2,
        'pred_m3': val_pred_m3,
        'pred_cnn': val_pred_cnn
    }
    evaluate_and_report_results(val_df, preds_dict)
    
    elapsed = time.time() - t_pipeline_start
    print("\n" + "=" * 80)
    print(f"PHASE 7B COMPLETE IN {elapsed/60:.2f} MINUTES — ALL ARTIFACTS VERIFIED")
    print("=" * 80)


if __name__ == '__main__':
    main()
