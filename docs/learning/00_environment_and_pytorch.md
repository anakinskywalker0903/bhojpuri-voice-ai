# 00 — Environment and PyTorch

> **Prerequisites:** None (starting from zero).  
> **Related Experiment:** [Experiment 001: PyTorch & CUDA Verification Test](../experiments/001_pytorch_cuda_test.md)  
> **Hardware Reference:** [Hardware Specifications & Compute Constraints](../hardware.md)

---

## 1. Concept

Before we can process Bhojpuri speech or train neural networks, we need a reproducible software environment that connects Python to our NVIDIA GPU. This module covers how Python virtual environments isolate project dependencies, how `pip` installs pre-built machine learning packages, and how **PyTorch**, **TorchAudio**, **CUDA**, and **cuDNN** work together on our **RTX 3050 Laptop GPU**.

---

## 2. Explanation

### Python Virtual Environments (`.venv`) and `pip`
- **Virtual Environment (`.venv`):** An isolated directory containing its own Python interpreter and `site-packages` folder. Installing packages inside `D:\Dev\projects\bhojpuri-voice-ai\.venv` prevents version conflicts with system-wide Python tools and keeps all large binaries (~2.5 GB+ for PyTorch) on the **D: drive**.
- **`pip`:** Python's package installer. Because PyTorch includes compiled C++ and CUDA GPU kernels, we pass `--index-url https://download.pytorch.org/whl/cu124` so `pip` downloads the **CUDA 12.4** GPU-enabled wheels instead of a CPU-only build.
- **Python Version (`3.11.9`):** Selected over newer Python releases (such as `3.14.2` also present on the system) because speech and deep learning ecosystems (PyTorch, TorchAudio, forced aligners) provide pre-built wheels and tested compatibility for Python 3.11.

### PyTorch (`2.6.0+cu124`) and TorchAudio (`2.6.0+cu124`)
- **PyTorch:** An open-source deep learning framework that provides multidimensional arrays (**tensors**), automatic differentiation (**Autograd**), neural network building blocks (`torch.nn`), and GPU acceleration (`torch.cuda`).
- **TorchAudio:** PyTorch's companion audio library designed for loading, transforming, and computing features (such as spectrograms) on audio waveforms using PyTorch tensors.

### CUDA (`12.4`), cuDNN (`9.1`), and Compute Capability (`sm_86`)
- **CUDA (Compute Unified Device Architecture):** NVIDIA's parallel computing platform and programming model. PyTorch does not require us to write raw CUDA C++ code; instead, PyTorch dispatches tensor operations to optimized CUDA libraries (such as cuBLAS for matrix multiplication).
- **cuDNN (CUDA Deep Neural Network library):** NVIDIA's GPU-accelerated library of primitives for deep neural networks (convolutions, normalization, activation functions). PyTorch `2.6.0+cu124` bundles CUDA `12.4` and reports cuDNN version `90100` (**cuDNN 9.1.0**).
- **Compute Capability (`sm_86`):** Identifies the hardware generation and instruction set of the GPU. Our **NVIDIA GeForce RTX 3050 Laptop GPU** uses the **Ampere** architecture (`sm_86`), which supports FP32, FP16, and BF16 Tensor Core operations.

### CPU vs. GPU Workloads
| Hardware | Strengths | Role in Bhojpuri Voice AI |
| :--- | :--- | :--- |
| **CPU (AMD Ryzen 7 6800H)** | 8 physical cores / 16 threads; fast at sequential logic, I/O, and branching. | Audio decoding, resampling, silence trimming, text normalization, G2P, and feature extraction. |
| **GPU (RTX 3050 Laptop, 4 GB VRAM)** | 16 Streaming Multiprocessors; designed for massive parallel matrix and tensor math. | Neural network forward passes, backpropagation, weight updates, and neural vocoder synthesis. |

### VRAM Allocation vs. VRAM Reservation
PyTorch uses a **caching memory allocator** on CUDA to avoid slow OS-level GPU memory allocations (`cudaMalloc` / `cudaFree`) on every tensor operation:
- **Allocated Memory (`torch.cuda.memory_allocated`):** Memory actively occupied by live PyTorch tensors.
- **Reserved Memory (`torch.cuda.memory_reserved`):** Total memory currently claimed from the GPU driver by PyTorch's caching allocator (includes allocated memory plus cached free blocks ready for reuse).
- **Host / OS Overhead:** On Windows 11, the Desktop Window Manager (DWM) and open GUI apps also consume VRAM (~790 MiB in our audit), leaving ~3.23 GiB of the 4.00 GiB total VRAM free for PyTorch.

---

## 3. Mathematics

### VRAM Capacity Budget (4 GB = 4096 MiB)
To estimate how much memory tensors consume, multiply the number of elements by the bytes per element:

$$\text{Memory (bytes)} = N_{\text{elements}} \times \text{bytes per element}$$

For a square `float32` (4 bytes/element) matrix of dimension $2048 \times 2048$:

$$N_{\text{elements}} = 2048 \times 2048 = 4{,}194{,}304$$

$$\text{Memory per matrix} = 4{,}194{,}304 \times 4\text{ bytes} = 16{,}777{,}216\text{ bytes} = 16.00\text{ MiB}$$

When computing $C = A \times B$ on the GPU with inputs $A, B$ and output $C$ all live simultaneously, the three matrices alone require:

$$3 \times 16.00\text{ MiB} = 48.00\text{ MiB}$$

Plus temporary workspace/summation buffers, which explains why our verified $(2048, 2048)$ CUDA test measured **60.13 MiB** peak allocated and **70.00 MiB** peak reserved VRAM.

---

## 4. Examples

1. **Verifying GPU Availability Without Silent Fallback:**
   In our project, we never allow a training script to silently fall back to CPU if CUDA fails, because training speech models on CPU would take orders of magnitude longer without warning.
2. **Managing 4 GB VRAM on Windows:**
   In our verified audit (`scripts/verify_torch_cuda.py`), total VRAM was `4096 MiB` (`4.00 GB`), Windows/desktop apps used `790 MiB` (`0.77 GB`), and `3306 MiB` (`3.23 GB`) was free for compute.

---

## 5. Python Implementation

The following pattern (verified in [`scripts/verify_torch_cuda.py`](../../scripts/verify_torch_cuda.py)) checks PyTorch, CUDA, cuDNN, and VRAM:

```python
import torch

print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required; refusing silent CPU fallback.")

print("CUDA Version (PyTorch):", torch.version.cuda)
print("cuDNN Version:", torch.backends.cudnn.version())

props = torch.cuda.get_device_properties(0)
free_bytes, total_bytes = torch.cuda.mem_get_info(0)
print(f"GPU: {props.name} (sm_{props.major}{props.minor})")
print(f"Free VRAM: {free_bytes / (1024**2):.0f} MiB / {total_bytes / (1024**2):.0f} MiB")
```

### Verified Environment Snapshot (from `scripts/verify_torch_cuda.py` and `scripts/verify_hardware.py`)
- **Python:** `3.11.9` (`D:\Dev\projects\bhojpuri-voice-ai\.venv\Scripts\python.exe`)
- **PyTorch:** `2.6.0+cu124`
- **TorchAudio:** `2.6.0+cu124` (Note: `torchaudio.list_audio_backends()` returned `[]` — audio file loading has not yet been tested)
- **CUDA (PyTorch):** `12.4` | **cuDNN:** `90100` (9.1.0), enabled
- **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU`, `sm_86`, 16 Multi-Processors, `4.00 GB` (`4096 MiB`) total VRAM

> [!IMPORTANT]
> **Not Yet Verified:**
> - FP16 / BF16 Automatic Mixed Precision (`autocast`) training has **not** been tested yet.
> - Loading or saving `.wav` files with `torchaudio` or `soundfile` has **not** been tested yet.

---

## 6. Project Connection

- **Strict D: Drive Isolation:** Keeping `.venv` on `D:\Dev\projects\bhojpuri-voice-ai\.venv` ensures OS drive space is preserved and project dependencies stay self-contained.
- **4 GB VRAM Discipline:** Knowing the exact free VRAM (`~3.23 GB`) and understanding the difference between *allocated* and *reserved* memory prepares us for profiling FastSpeech 2 and HiFi-GAN later.
- **CPU Offloading:** Because our Ryzen 7 6800H has 16 logical threads, all audio preprocessing and Bhojpuri text normalization will stay on CPU so the RTX 3050 is reserved strictly for neural network training and inference.

---

## 7. Key Takeaways

- Always activate or invoke `D:\Dev\projects\bhojpuri-voice-ai\.venv\Scripts\python.exe` so you run inside the isolated Python `3.11.9` environment.
- `torch==2.6.0+cu124` and `torchaudio==2.6.0+cu124` are installed with CUDA `12.4` and cuDNN `9.1.0`.
- Our RTX 3050 Laptop GPU has Compute Capability `sm_86` (Ampere) and `4096 MiB` total VRAM (~`3306 MiB` free under Windows desktop load).
- `memory_allocated` tracks active tensor memory; `memory_reserved` tracks the total pool held by PyTorch's caching allocator.
- Training scripts must explicitly assert `torch.cuda.is_available()` and never silently fall back to CPU.

---

## 8. Knowledge Check

1. Why did we create a `.venv` inside `D:\Dev\projects\bhojpuri-voice-ai` using Python `3.11.9` instead of using the global Python `3.14.2`?
2. What does the `+cu124` suffix in `torch==2.6.0+cu124` mean, and why did we pass `--index-url` to `pip`?
3. What is the difference between **CUDA** and **cuDNN**?
4. What does Compute Capability `sm_86` tell us about the RTX 3050 Laptop GPU?
5. Why is `torch.cuda.memory_reserved()` usually larger than `torch.cuda.memory_allocated()`?
6. Which tasks in our Bhojpuri Voice AI pipeline belong on the Ryzen 7 6800H CPU vs. the RTX 3050 GPU?

---

## 9. References

- [PyTorch Official Documentation](https://pytorch.org/docs/stable/index.html)
- [PyTorch CUDA Semantics & Memory Management](https://pytorch.org/docs/stable/notes/cuda.html)
- [NVIDIA CUDA Zone](https://developer.nvidia.com/cuda-zone)
- [NVIDIA cuDNN Documentation](https://docs.nvidia.com/deeplearning/cudnn/)
- [Project Hardware Audit](../hardware.md)
