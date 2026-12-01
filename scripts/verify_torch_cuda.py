"""Verify PyTorch and CUDA installation on NVIDIA RTX 3050.

Checks:
- PyTorch version and compilation flags
- CUDA availability and recognized CUDA runtime version
- GPU device properties, Compute Capability, and VRAM breakdown
- Live CUDA tensor allocation and matrix multiplication test
- Torchaudio version and backend availability
"""

import sys
import time

def main():
    print("=" * 70)
    print("Bhojpuri Voice AI — PyTorch & CUDA Verification")
    print("=" * 70)

    try:
        import torch
    except ImportError as e:
        print(f"[FAIL] PyTorch is not installed in this environment: {e}")
        sys.exit(1)

    print(f"\n[1] PyTorch Core:")
    print(f"  PyTorch Version:       {torch.__version__}")
    print(f"  PyTorch Debug Build:   {torch.version.debug}")
    print(f"  CUDA Available:        {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("\n[CRITICAL ERROR] CUDA is NOT available to PyTorch!")
        print("  Possible causes:")
        print("  1. CPU-only PyTorch wheel installed instead of CUDA wheel.")
        print("  2. Driver or runtime incompatibility.")
        sys.exit(1)

    print(f"\n[2] CUDA Environment recognized by PyTorch:")
    print(f"  CUDA Version (PyTorch):{torch.version.cuda}")
    print(f"  cuDNN Version:         {torch.backends.cudnn.version()}")
    print(f"  cuDNN Enabled:         {torch.backends.cudnn.enabled}")
    print(f"  Device Count:          {torch.cuda.device_count()}")

    device_idx = 0
    dev_name = torch.cuda.get_device_name(device_idx)
    props = torch.cuda.get_device_properties(device_idx)
    major, minor = props.major, props.minor
    total_mem_gb = props.total_memory / (1024 ** 3)

    free_mem_bytes, total_mem_bytes = torch.cuda.mem_get_info(device_idx)
    free_mem_gb = free_mem_bytes / (1024 ** 3)
    used_mem_gb = (total_mem_bytes - free_mem_bytes) / (1024 ** 3)

    print(f"\n[3] Active GPU Device:")
    print(f"  Device Index:          cuda:{device_idx}")
    print(f"  Device Name:           {dev_name}")
    print(f"  Compute Capability:    sm_{major}{minor} (Ampere architecture)")
    print(f"  Total VRAM:            {total_mem_gb:.2f} GB ({props.total_memory / (1024**2):.0f} MiB)")
    print(f"  Currently Free VRAM:   {free_mem_gb:.2f} GB ({free_mem_bytes / (1024**2):.0f} MiB)")
    print(f"  Currently Used VRAM:   {used_mem_gb:.2f} GB ({used_mem_gb * 1024:.0f} MiB)")
    print(f"  Multi-Processors:      {props.multi_processor_count}")

    print(f"\n[4] Live CUDA Tensor Execution Test:")
    device = torch.device(f"cuda:{device_idx}")
    try:
        # Reset memory stats
        torch.cuda.reset_peak_memory_stats(device)
        start_time = time.perf_counter()

        # Matrix multiplication test
        dim = 2048
        a = torch.randn(dim, dim, device=device, dtype=torch.float32)
        b = torch.randn(dim, dim, device=device, dtype=torch.float32)
        torch.cuda.synchronize(device)

        compute_start = time.perf_counter()
        c = torch.matmul(a, b)
        torch.cuda.synchronize(device)
        compute_time_ms = (time.perf_counter() - compute_start) * 1000

        # Verification of properties
        assert c.device.type == "cuda", f"Output tensor device is {c.device}, expected cuda"
        assert c.shape == (dim, dim), f"Unexpected shape {c.shape}"
        assert not torch.isnan(c).any(), "NaN values detected in output tensor"

        peak_allocated_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

        print(f"  Tensor Dimensions:     ({dim}, {dim}) x ({dim}, {dim}) -> ({dim}, {dim})")
        print(f"  Matrix Mult Latency:   {compute_time_ms:.2f} ms")
        print(f"  Peak VRAM Allocated:   {peak_allocated_mb:.2f} MiB")
        print(f"  Peak VRAM Reserved:    {peak_reserved_mb:.2f} MiB")
        print(f"  Tensor Device Check:   {c.device} (PASSED)")
        print(f"  Numerical Check:       Sum={float(c.sum().item()):.4e} (PASSED)")
        print("  CUDA Tensor Test:      SUCCESS")
    except Exception as e:
        print(f"[FAIL] CUDA Tensor Execution failed: {e}")
        sys.exit(1)

    print(f"\n[5] Torchaudio Verification:")
    try:
        import torchaudio
        print(f"  Torchaudio Version:    {torchaudio.__version__}")
        try:
            backends = torchaudio.list_audio_backends()
            print(f"  Audio Backends:        {backends}")
        except Exception:
            pass
        print("  Torchaudio Status:     SUCCESS")
    except ImportError as e:
        print(f"  Torchaudio Status:     NOT INSTALLED ({e})")

    print("\n" + "=" * 70)
    print("Hardware & PyTorch CUDA verification completed successfully.")
    print("=" * 70)

if __name__ == "__main__":
    main()
