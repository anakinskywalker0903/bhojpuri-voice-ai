# Hardware Specifications & Compute Constraints

## 1. Environment Audit Summary

| Component | Specification | Current Status / Measured Result |
| :--- | :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop GPU | 4096 MiB (4.00 GiB) GDDR6 VRAM, Compute Capability 8.6 (Ampere GA107) |
| **GPU Driver** | NVIDIA Display Driver 621.24 | CUDA Driver / UMD 13.5 runtime |
| **CUDA (PyTorch)** | CUDA 12.4 with cuDNN 9.1.0 | Initialized and functional (`torch.cuda.is_available() == True`) |
| **CPU** | AMD Ryzen 7 6800H with Radeon Graphics | 8 Physical Cores, 16 Logical Threads (3.2 GHz base, up to 4.7 GHz boost) |
| **System RAM** | 16 GB DDR5 (15.19 GB visible) | ~1.6 - 3.5 GB free physical memory depending on desktop apps |
| **Storage** | Local Drive D: (NVMe SSD partition) | ~164.5 GB Free (after PyTorch installation) — All project artifacts stay here |
| **OS** | Windows 11 (Build 26300) | Native Windows execution environment |
| **Python** | Python 3.11.9 (64-bit) | Local `.venv` at `D:\Dev\projects\bhojpuri-voice-ai\.venv\` |
| **PyTorch & Audio** | `torch==2.6.0+cu124`, `torchaudio==2.6.0+cu124` | Installed via official CUDA 12.4 wheel index |
| **NumPy** | `numpy==2.4.6` | Installed in `.venv` |
| **Jupyter** | Scheduled in `.venv` | To be installed as needed for notebook exploration |

---

## 2. Hardware Verification Script Output

### A. General Hardware Verification (`scripts/verify_hardware.py`)

```text
======================================================================
Bhojpuri Voice AI — Hardware & Environment Verification
======================================================================

[1] Python Environment:
  Python Version:     3.11.9 (D:\Dev\projects\bhojpuri-voice-ai\.venv\Scripts\python.exe)
  Platform:           Windows-10-10.0.26300-SP0

[2] CPU Information:
  Processor:          AMD Ryzen 7 6800H with Radeon Graphics
  Physical Cores:     8
  Logical Processors: 16

[3] System Memory (RAM):
  Total RAM:          15.19 GB
  Available RAM:      1.59 GB

[4] NVIDIA Driver & Hardware (nvidia-smi):
  GPU Name:           NVIDIA GeForce RTX 3050 Laptop GPU
  Total VRAM:         4096 MiB (4.00 GiB)
  Current Free VRAM:  2779 MiB (2.71 GiB)
  Driver Version:     621.24

[5] PyTorch & CUDA Verification:
  PyTorch Version:    2.6.0+cu124
  CUDA Available:     True
  CUDA Version (Torch): 12.4
  Device Count:       1
  Device Name:        NVIDIA GeForce RTX 3050 Laptop GPU
  Total VRAM:         4.00 GB
  Free VRAM:          3.23 GB

[6] CUDA Tensor Execution Test:
  Executing float32 matrix multiplication on cuda:0...
  Tensor Shape:       (1024, 1024) x (1024, 1024) -> (1024, 1024)
  Result Sum Check:   3.1479e+04
  Peak Memory Used:   20.12 MB
  CUDA Tensor Test:   SUCCESS (Device functional for neural compute)

======================================================================
```

### B. Deep PyTorch & CUDA Audit (`scripts/verify_torch_cuda.py`)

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

## 3. Measured Results: First CUDA Training Experiment

The miniature training experiment (`scripts/first_training_experiment.py`) executed on `cuda:0` without falling back to CPU:

```text
======================================================================
Bhojpuri Voice AI — First CUDA Training Experiment
======================================================================

[1] Hardware Device Selected:
  Target Device:         cuda:0
  GPU Name:              NVIDIA GeForce RTX 3050 Laptop GPU
  Available VRAM:        3305.7 MiB / 4095.5 MiB

[2] Training Data (Target: y = 2x):
  x_train device:        cuda:0 (verified)
  y_train device:        cuda:0 (verified)

[3] Model Definition & Initial Parameters:
  Parameter 'weight': shape=[1, 1], device=cuda:0, initial_val=-0.2161
  Parameter 'bias': shape=[1], device=cuda:0, initial_val=0.0503

[4] Training Loop (400 epochs, lr=0.02):
  Epoch [  1/400] | Loss: 5.335530e+01 | Weight: 0.75295 (target: 2.0) | Bias: 0.31422 (target: 0.0) | VRAM: 16644.0 KiB
  Epoch [100/400] | Loss: 1.807065e-02 | Weight: 1.91332 (target: 2.0) | Bias: 0.31296 (target: 0.0) | VRAM: 16644.0 KiB
  Epoch [200/400] | Loss: 4.652065e-03 | Weight: 1.95602 (target: 2.0) | Bias: 0.15879 (target: 0.0) | VRAM: 16644.0 KiB
  Epoch [300/400] | Loss: 1.197623e-03 | Weight: 1.97768 (target: 2.0) | Bias: 0.08057 (target: 0.0) | VRAM: 16644.0 KiB
  Epoch [400/400] | Loss: 3.083098e-04 | Weight: 1.98868 (target: 2.0) | Bias: 0.04088 (target: 0.0) | VRAM: 16644.0 KiB

[5] Training Results & Metrics:
  Total Duration:        1038.01 ms
  Final Loss:            3.083098e-04
  Learned Weight:        1.98868 (Error: 0.01132)
  Learned Bias:          0.04088 (Error: 0.04088)
  Peak VRAM Used:        16645.0 KiB

[6] Inference on Unseen Test Points:
  Input:  6.0 | Expected:  12.0 | Predicted: 11.97 | Absolute Error: 0.0271
  Input: 10.0 | Expected:  20.0 | Predicted: 19.93 | Absolute Error: 0.0723
  Input: 25.0 | Expected:  50.0 | Predicted: 49.76 | Absolute Error: 0.2422

======================================================================
SUCCESS: Model converged and verified on NVIDIA RTX 3050.
======================================================================
```

---

## 4. Strict 4GB VRAM Optimization Strategy

Operating neural acoustic and vocoder models within 4GB VRAM demands disciplined memory budgeting:

1. **Mixed Precision Training (AMP):**
   - The RTX 3050 is based on the Ampere GA107 architecture with Compute Capability 8.6, supporting native FP16 and BF16 tensor cores.
   - Use `torch.cuda.amp.autocast(dtype=torch.float16)` for forward passes and `torch.cuda.amp.GradScaler()` to prevent underflow. This cuts activation memory by roughly 50%.

2. **Micro-Batching + Gradient Accumulation:**
   - Keep training micro-batch sizes low: $B = 4$ to $B = 8$ for acoustic models (e.g., FastSpeech 2) and small audio chunk windows ($N_{samples} = 8192$ or $16384$) for vocoder discriminators.
   - Accumulate gradients over $N = 4$ or $8$ steps to maintain effective batch sizes of 32 or 64 without VRAM spikes.

3. **Gradient Checkpointing:**
   - Apply gradient checkpointing (`torch.utils.checkpoint`) on Transformer encoder/decoder layers. Rather than storing all intermediate activations during forward passes, they are recomputed during backward passes, trading modest CPU/GPU compute for massive VRAM savings.

4. **Offload Preprocessing to CPU:**
   - Decouple audio processing from training: Mel-spectrogram computation, pitch extraction (pysptk / pyworld / CREPE), energy extraction, and alignment generation must be run ahead of time on the AMD Ryzen 7 6800H (16 worker threads).
   - Preprocessed features are serialized to disk (`.pt` or `.npy`) on the D: drive and loaded directly into memory or memory-mapped during training with `pin_memory=True` and multiple CPU `num_workers`.

5. **No Silent Fallback Policy:**
   - Training scripts must strictly assert GPU tensor residency:
     ```python
     if not torch.cuda.is_available():
         raise RuntimeError("CUDA is required for training! CPU execution is disallowed for experiments.")
     ```
   - Explicitly report device name, allocated VRAM, and reserved VRAM at the start of each epoch.

6. **Memory Hygiene:**
   - Call `torch.cuda.empty_cache()` between validation passes and epochs.
   - Avoid keeping tensor references across iterations (detach loss scalars via `.item()` before logging).
