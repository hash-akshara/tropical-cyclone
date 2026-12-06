#!/usr/bin/env python3
"""
Phase 7a: PyTorch & Apple Silicon MPS Verification and Benchmark
================================================================
1. Verifies PyTorch installation, MPS build status, and MPS availability.
2. Performs a numerical verification tensor operation on MPS and checks against CPU.
3. Benchmarks a 4-layer CNN (batch size 128, 1x96x96 input) over 10 batches of
   forward + backward training passes on both CPU and MPS.
"""

import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision

# -----------------------------------------------------------------------------
# 1. Verification of PyTorch & MPS Environment
# -----------------------------------------------------------------------------
def verify_environment():
    print("=" * 80)
    print("1. PYTORCH & APPLE SILICON MPS VERIFICATION")
    print("=" * 80)
    print(f"• Python executable:      {sys.executable}")
    print(f"• Python version:         {sys.version.split()[0]}")
    print(f"• PyTorch version:        {torch.__version__}")
    print(f"• Torchvision version:    {torchvision.__version__}")
    
    is_built = torch.backends.mps.is_built()
    is_avail = torch.backends.mps.is_available()
    print(f"• MPS Backend Built:      {is_built}")
    print(f"• MPS Backend Available:  {is_avail}")
    
    assert is_built, "ERROR: PyTorch MPS backend is not built in this wheel!"
    assert is_avail, "ERROR: Apple Silicon MPS device is not available!"
    print("  [x] Confirmed: PyTorch is successfully linked to Apple Silicon MPS backend.")


# -----------------------------------------------------------------------------
# 2. Small Tensor Operation on MPS
# -----------------------------------------------------------------------------
def test_tensor_operation():
    print("\n" + "=" * 80)
    print("2. NUMERICAL VERIFICATION TENSOR OPERATION ON MPS")
    print("=" * 80)
    device = torch.device("mps")
    
    # Create two random float32 tensors on MPS
    dim = 1024
    torch.manual_seed(42)
    a_mps = torch.randn(dim, dim, device=device, dtype=torch.float32)
    b_mps = torch.randn(dim, dim, device=device, dtype=torch.float32)
    
    # Perform matrix multiplication on MPS
    c_mps = torch.matmul(a_mps, b_mps)
    torch.mps.synchronize()
    
    # Ground truth reference on CPU
    a_cpu = a_mps.cpu()
    b_cpu = b_mps.cpu()
    c_cpu_ref = torch.matmul(a_cpu, b_cpu)
    
    c_mps_cpu = c_mps.cpu()
    diff_max = torch.max(torch.abs(c_mps_cpu - c_cpu_ref)).item()
    is_close = torch.allclose(c_mps_cpu, c_cpu_ref, atol=1e-3, rtol=1e-3)
    
    print(f"• Matrix multiplication shape: ({dim}x{dim}) @ ({dim}x{dim}) on {device}")
    print(f"• Maximum absolute discrepancy vs CPU reference: {diff_max:.2e}")
    print(f"• Tensor allclose(atol=1e-3, rtol=1e-3) check:    {is_close}")
    assert is_close, "ERROR: MPS tensor operation result differs from CPU reference!"
    print("  [x] Confirmed: MPS device accurately executed matrix multiplication.")


# -----------------------------------------------------------------------------
# 3. Tiny CNN Architecture
# -----------------------------------------------------------------------------
class TinyCNN(nn.Module):
    """
    4 Convolutional Layers for single-channel 96x96 inputs.
    Architecture:
      Conv1: 1 -> 32  (3x3, pad 1) + BN + ReLU + MaxPool(2) -> 48x48
      Conv2: 32 -> 64 (3x3, pad 1) + BN + ReLU + MaxPool(2) -> 24x24
      Conv3: 64 -> 128 (3x3, pad 1) + BN + ReLU + MaxPool(2) -> 12x12
      Conv4: 128 -> 256 (3x3, pad 1) + BN + ReLU + AdaptiveAvgPool(1, 1) -> 1x1
      FC:    256 -> 1
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(256, 1)
        
    def forward(self, x):
        feat = self.features(x)
        feat = feat.view(feat.size(0), -1)
        return self.fc(feat)


# -----------------------------------------------------------------------------
# 4. Benchmark Function: Forward + Backward
# -----------------------------------------------------------------------------
def benchmark_device(device_name, n_batches=10, warmup_batches=2, batch_size=128):
    device = torch.device(device_name)
    torch.manual_seed(42)
    
    model = TinyCNN().to(device)
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    # Generate random synthetic data: (batch_size, 1, 96, 96)
    inputs = torch.randn(batch_size, 1, 96, 96, device=device, dtype=torch.float32)
    targets = torch.randn(batch_size, 1, device=device, dtype=torch.float32)
    
    # Warmup passes to trigger compilation / lazy graph init
    for _ in range(warmup_batches):
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
    if device.type == 'mps':
        torch.mps.synchronize()
        
    # Timed benchmark over n_batches
    t_start = time.perf_counter()
    for _ in range(n_batches):
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        if device.type == 'mps':
            torch.mps.synchronize()
            
    t_end = time.perf_counter()
    
    total_time_s = t_end - t_start
    time_per_batch_ms = (total_time_s / n_batches) * 1000.0
    throughput_img_s = (batch_size * n_batches) / total_time_s
    
    return {
        'device': device_name.upper(),
        'total_time_s': total_time_s,
        'time_per_batch_ms': time_per_batch_ms,
        'time_per_batch_s': total_time_s / n_batches,
        'throughput_img_s': throughput_img_s
    }


def run_cnn_benchmark():
    print("\n" + "=" * 80)
    print("3. BENCHMARK: TINY CNN (4 CONV LAYERS, 96x96x1, BATCH=128, 10 BATCHES)")
    print("=" * 80)
    
    print("• Benchmarking on CPU...")
    cpu_res = benchmark_device("cpu", n_batches=10, warmup_batches=2, batch_size=128)
    
    print("• Benchmarking on MPS (Apple Silicon GPU)...")
    mps_res = benchmark_device("mps", n_batches=10, warmup_batches=2, batch_size=128)
    
    speedup = cpu_res['time_per_batch_ms'] / mps_res['time_per_batch_ms']
    
    print("\n" + "-" * 80)
    print(f"{'Device':<8} | {'Total Time (10 batches)':>25} | {'Time per Batch':>18} | {'Throughput':>18}")
    print(f"{'-'*8}-|-{'-'*25}-|-{'-'*18}-|-{'-'*18}")
    print(f"{cpu_res['device']:<8} | {cpu_res['total_time_s']:23.4f} s | {cpu_res['time_per_batch_ms']:13.2f} ms | {cpu_res['throughput_img_s']:11.1f} img/s")
    print(f"{mps_res['device']:<8} | {mps_res['total_time_s']:23.4f} s | {mps_res['time_per_batch_ms']:13.2f} ms | {mps_res['throughput_img_s']:11.1f} img/s")
    print(f"{'-'*8}-|-{'-'*25}-|-{'-'*18}-|-{'-'*18}")
    print(f"• MPS Speedup over CPU: {speedup:.2f}x faster ({mps_res['time_per_batch_ms']:.2f} ms vs {cpu_res['time_per_batch_ms']:.2f} ms per batch)")
    print("=" * 80)


if __name__ == '__main__':
    verify_environment()
    test_tensor_operation()
    run_cnn_benchmark()
