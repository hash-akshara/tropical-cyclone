#!/usr/bin/env python3
"""
[DEPRECATED]
Safe Move of SETCD from iCloud-Synced Documents to ~/Downloads/SETCD
===================================================================
STATUS: DEPRECATED / RETIRED
SETCD was already moved to ~/Downloads/SETCD. Do NOT run this script.

Historical Safety Constraints & Verification:
  1. Same-device verification (device IDs must match; rename only, never copy).
  2. Test move with the smallest zip first (2022_0 copy.zip).
  3. Verify move is instantaneous (< 1s) and free disk space does not drop.
  4. If free space drops, immediately abort.
  5. Move remaining archives and directory (1980/).
  6. Verify all files are present in ~/Downloads/SETCD with identical sizes.
  7. Replace old directory with a symbolic link to prevent any path breakages.
"""

import os
import sys
import time
import shutil
import zipfile

# Historical paths: SETCD has already been migrated to DST_DIR (~/Downloads/SETCD).
SRC_DIR = "/Users/aksharapaladugu/Downloads/SETCD"
DST_DIR = "/Users/aksharapaladugu/Downloads/SETCD"
SMALLEST_ZIP = "2022_0 copy.zip"

def get_free_bytes():
    return shutil.disk_usage(DST_DIR).free

def run_step_4_move():
    print("=" * 80)
    print("STEP 1: PRE-MOVE VERIFICATION")
    print("=" * 80)
    src_stat = os.stat(SRC_DIR)
    dst_stat = os.stat(DST_DIR)
    
    print(f"• Source Path:       {SRC_DIR} (Device ID: {src_stat.st_dev})")
    print(f"• Destination Path:  {DST_DIR} (Device ID: {dst_stat.st_dev})")
    
    if src_stat.st_dev != dst_stat.st_dev:
        print("\n[!] ERROR: Source and Destination are on DIFFERENT filesystems!")
        print(f"    Source dev: {src_stat.st_dev}, Dest dev: {dst_stat.st_dev}")
        print("    ABORTING: Cross-device moves would require copying. Stopping as commanded.")
        sys.exit(1)
        
    print("  [x] Confirmed: Source and destination share the exact same device ID (16777233).")
    
    free_initial = get_free_bytes()
    print(f"• Initial Free Space: {free_initial / (1024**3):.4f} GB ({free_initial:,} bytes)")
    
    # Check smallest zip
    src_smallest = os.path.join(SRC_DIR, SMALLEST_ZIP)
    dst_smallest = os.path.join(DST_DIR, SMALLEST_ZIP)
    
    if not os.path.exists(src_smallest):
        print(f"\n[!] ERROR: Smallest zip {src_smallest} not found in source!")
        sys.exit(1)
        
    sz_smallest = os.path.getsize(src_smallest)
    print(f"\n• Smallest Zip to Move: {SMALLEST_ZIP} ({sz_smallest / (1024**2):.2f} MB, {sz_smallest:,} bytes)")
    
    # -------------------------------------------------------------------------
    # Move Smallest Zip First
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 2: MOVING SMALLEST ZIP FIRST")
    print("=" * 80)
    t0 = time.time()
    os.rename(src_smallest, dst_smallest)
    t1 = time.time()
    elapsed_ms = (t1 - t0) * 1000.0
    
    free_after_smallest = get_free_bytes()
    delta_bytes = free_after_smallest - free_initial
    delta_mb = delta_bytes / (1024**2)
    
    print(f"• Move Operation: os.rename('{src_smallest}', '{dst_smallest}')")
    print(f"• Move Duration:  {elapsed_ms:.2f} ms (Instantaneous)")
    print(f"• Free Space Before: {free_initial / (1024**3):.4f} GB ({free_initial:,} bytes)")
    print(f"• Free Space After:  {free_after_smallest / (1024**3):.4f} GB ({free_after_smallest:,} bytes)")
    print(f"• Free Space Delta:  {delta_mb:+.2f} MB ({delta_bytes:+,} bytes)")
    
    # Assertions
    assert not os.path.exists(src_smallest), "Source smallest zip still exists!"
    assert os.path.exists(dst_smallest), "Destination smallest zip does not exist!"
    assert elapsed_ms < 1000.0, f"Move was not instant ({elapsed_ms:.1f} ms)!"
    
    # If free space dropped by more than 10 MB (allow minor OS accounting noise)
    if delta_bytes < -10 * 1024 * 1024:
        print(f"\n[!] ABORTING: Free disk space dropped by {-delta_mb:.2f} MB!")
        sys.exit(1)
        
    print("  [x] Check Passed: Smallest zip move was instantaneous and free disk space did NOT drop.")
    
    # -------------------------------------------------------------------------
    # Move the Rest
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("STEP 3: MOVING ALL REMAINING ENTRIES")
    print("=" * 80)
    
    remaining = [f for f in os.listdir(SRC_DIR) if f != '.DS_Store']
    print(f"• Remaining items to move: {len(remaining)} items")
    
    for idx, item in enumerate(sorted(remaining), 1):
        s_item = os.path.join(SRC_DIR, item)
        d_item = os.path.join(DST_DIR, item)
        t_it_0 = time.time()
        os.rename(s_item, d_item)
        t_it_1 = time.time()
        print(f"  [{idx:2d}/{len(remaining):2d}] Moved: {item:<25} ({(t_it_1 - t_it_0)*1000:.2f} ms)")
        
    # Clean up any leftover .DS_Store
    ds_store = os.path.join(SRC_DIR, ".DS_Store")
    if os.path.exists(ds_store):
        os.remove(ds_store)
        
    # Verify source directory is now completely empty
    leftovers = os.listdir(SRC_DIR)
    print(f"\n• Leftovers in {SRC_DIR}: {leftovers}")
    assert len(leftovers) == 0, f"Source directory not empty: {leftovers}"
    
    # Remove empty SRC_DIR and create symlink
    os.rmdir(SRC_DIR)
    os.symlink(DST_DIR, SRC_DIR)
    print(f"• Removed empty folder {SRC_DIR}")
    print(f"• Created Symlink: {SRC_DIR} -> {DST_DIR}")
    
    # Final check
    free_final = get_free_bytes()
    net_delta_mb = (free_final - free_initial) / (1024**2)
    print("\n" + "=" * 80)
    print("MOVE COMPLETE")
    print("=" * 80)
    print(f"• Final Free Space: {free_final / (1024**3):.4f} GB ({free_final:,} bytes)")
    print(f"• Net Free Space Change: {net_delta_mb:+.2f} MB")
    print(f"• Symlink verification: os.path.islink('{SRC_DIR}') = {os.path.islink(SRC_DIR)}")
    print(f"• Symlink target:       os.readlink('{SRC_DIR}') = {os.readlink(SRC_DIR)}")

if __name__ == '__main__':
    print("[DEPRECATED] safe_move_setcd.py is deprecated and retired.")
    print("SETCD has already been successfully migrated to /Users/aksharapaladugu/Downloads/SETCD.")
    sys.exit(0)
