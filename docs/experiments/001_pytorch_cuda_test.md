# Experiment 001 — PyTorch & CUDA Verification Test

- **Date:** 2026-11-26
- **Script:** [`scripts/verify_torch_cuda.py`](../../scripts/verify_torch_cuda.py)
- **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM, `sm_86`), AMD Ryzen 7 6800H
- **Status:** **PASSED** (CUDA tensor execution verified; TorchAudio audio backends unverified)

---

## 1. Purpose

Verify that PyTorch `2.6.0+cu124` and TorchAudio `2.6.0+cu124` installed in `D:\Dev\projects\bhojpuri-voice-ai\.venv` detect the RTX 3050 Laptop GPU, report accurate CUDA/cuDNN versions and VRAM availability, and execute a live `(2048, 2048)` `float32` matrix multiplication on `cuda:0`.

---

## 2. Command Executed

```powershell
.\.venv\Scripts\python.exe scripts\verify_torch_cuda.py
```

---

## 3. Observed Terminal Output

```text
======================================================================
Bhojpuri Voice AI — PyTorch & CUDA Verification
======================================================================

[1] PyTorch Core:
  PyTorch Version:       2.6.0+cu124
  PyTorch Debug Build:   False
  CUDA Available:        True

[2] CUDA Environment recognized by PyTorch:
  CUDA Version (PyTorch):12.4
  cuDNN Version:         90100
  cuDNN Enabled:         True
  Device Count:          1

[3] Active GPU Device:
  Device Index:          cuda:0
  Device Name:           NVIDIA GeForce RTX 3050 Laptop GPU
  Compute Capability:    sm_86 (Ampere architecture)
  Total VRAM:            4.00 GB (4096 MiB)
  Currently Free VRAM:   3.23 GB (3306 MiB)
  Currently Used VRAM:   0.77 GB (790 MiB)
  Multi-Processors:      16

[4] Live CUDA Tensor Execution Test:
  Tensor Dimensions:     (2048, 2048) x (2048, 2048) -> (2048, 2048)
  Matrix Mult Latency:   165.81 ms
  Peak VRAM Allocated:   60.13 MiB
  Peak VRAM Reserved:    70.00 MiB
  Tensor Device Check:   cuda:0 (PASSED)
  Numerical Check:       Sum=3.1167e+04 (PASSED)
  CUDA Tensor Test:      SUCCESS

[5] Torchaudio Verification:
  Torchaudio Version:    2.6.0+cu124
  Audio Backends:        []
  Torchaudio Status:     SUCCESS

======================================================================
Hardware & PyTorch CUDA verification completed successfully.
======================================================================
```

---

## 4. Technical Observations

### 1. Asynchronous CUDA Execution & `torch.cuda.synchronize()`
CUDA kernel launches are **asynchronous**: when Python calls `torch.matmul(a, b)`, PyTorch queues the work onto the GPU stream and immediately returns control to Python *before* the GPU finishes computing.
- If we measured elapsed time without synchronizing, we would only measure Python's kernel-launch overhead (microseconds), not actual GPU execution time.
- Calling `torch.cuda.synchronize(device)` before `compute_start` and immediately after `torch.matmul(a, b)` forces the CPU to wait until all queued GPU work completes, giving an accurate latency measurement (**165.81 ms**, which on this first call also includes one-time cuBLAS context initialization).

### 2. Memory Measurements (Allocated vs. Reserved)
- **Three `(2048, 2048)` `float32` tensors** ($A, B, C$) require $3 \times 16.00\text{ MiB} = 48.00\text{ MiB}$.
- **Peak VRAM Allocated (`60.13 MiB`):** Includes the tensors plus temporary CUDA workspace memory used during execution.
- **Peak VRAM Reserved (`70.00 MiB`):** Total block pool claimed by PyTorch's caching allocator from the NVIDIA driver.
- **Available Headroom:** Out of `4096 MiB` total VRAM, Windows desktop apps used `790 MiB`, leaving `3306 MiB` (`3.23 GB`) free.

### 3. TorchAudio Backend Observation (Unverified Audio I/O)
- `torchaudio.__version__` is `2.6.0+cu124`, confirming the package imports cleanly.
- However, `torchaudio.list_audio_backends()` returned `[]` (empty list), meaning no audio file I/O backend (such as `soundfile` or `sox`) was active in `.venv` during this check. Audio file reading/writing has **not** been verified yet and will be addressed when we install `soundfile` for the Waveforms & Visualization module.

---

## 5. Conclusions

- PyTorch `2.6.0+cu124` with CUDA `12.4` and cuDNN `9.1.0` is operational on `cuda:0` (`NVIDIA GeForce RTX 3050 Laptop GPU`, `sm_86`).
- Device assertions and `torch.cuda.synchronize()` work as expected for benchmarking and memory profiling.
- Related learning notes: [00 — Environment and PyTorch](../learning/00_environment_and_pytorch.md).
