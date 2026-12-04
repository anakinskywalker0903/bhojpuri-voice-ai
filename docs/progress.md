# Project Progress & Experiment Tracker

## 1. Milestone Status Overview

| Milestone | Title | Status | Completion Date | Key Outputs |
| :--- | :--- | :--- | :--- | :--- |
| **Milestone 0** | Environment and Project Foundation | **COMPLETED** | 2026-11-16 | Hardware audit, `verify_hardware.py`, directory structure, `.venv` setup on D:, initial docs |
| **Milestone 0.1** | PyTorch, Tensors & GPU Computing Fundamentals | **COMPLETED** | 2026-11-26 | `torch==2.6.0+cu124` & `torchaudio==2.6.0+cu124` installed, CUDA execution verified, linear model trained on RTX 3050 |
| **Milestone 1.2** | Waveforms and Audio Visualization | **COMPLETED** | 2026-12-01 | `matplotlib`, `soundfile`, `jupyter` installed in `.venv`; `notebooks/01_audio_fundamentals.ipynb` executed; `03_waveforms_and_visualization.md` added |
| **Milestone 1.3** | Audio Preprocessing Pipeline | **COMPLETED** | 2026-12-03 | `notebooks/02_audio_preprocessing.ipynb` executed; stereo/mono, peak norm, silence trim, `torchaudio` resampling (`44.1 kHz` $\rightarrow$ `16 kHz`); `04_audio_preprocessing.md` added |
| **Milestone 1.4** | Spectrograms and Mel-Spectrograms | **COMPLETED** | 2026-12-03 | `notebooks/03_spectrograms.ipynb` executed; `rfft`, `stft`, `n_fft`/`hop_length` sweep, log-dB, 80-band `MelSpectrogram`; `05_spectrograms.md` added |
| **Milestone 1.5** | Text Processing, Unicode & Devanagari | **COMPLETED** | 2026-12-03 | `regex==2026.12.2` installed; `notebooks/04_text_processing.ipynb` executed with 4 plots; `06_text_processing.md` added |
| **Milestone 1** | Dialect & Dataset Investigation | **PENDING** | - | IISc SYSPIN analysis, dialect validation, license verification, dataset audit script |
| **Milestone 2** | Text Normalization & Bhojpuri G2P | **PLANNED** | - | Bhojpuri phoneme inventory, rule-based/statistical G2P, phoneme unit tests |
| **Milestone 3** | Audio Preprocessing & Feature Extraction | **PLANNED** | - | CPU-based Mel extraction, $F_0$ (pyworld), energy, MFA duration alignments |
| **Milestone 4** | Neural Vocoder Exploration (HiFi-GAN) | **PLANNED** | - | HiFi-GAN baseline, VRAM profiling under 4GB, audio reconstruction metrics |
| **Milestone 5** | Acoustic Model Training (FastSpeech 2) | **PLANNED** | - | FastSpeech 2 training with AMP & gradient accumulation, MCD evaluation |
| **Milestone 6** | Conversational Voice Agent & Bhojpuri ASR | **PLANNED** | - | Low-latency local loop: ASR + quantized LLM + Bhojpuri TTS |

---

## 2. Activity & Milestone Execution Log

### Milestone 0: Environment & Project Foundation
**Execution Date:** 2026-11-16  
**Agent:** ML Engineering Implementation Agent

#### Step 0.1: Environment Inspection & Hardware Audit
- **Purpose:** Audit the local machine's Python environments, GPU, CPU, RAM, storage, and CUDA toolchain.
- **Commands / Tools Run:**
  - `python --version`, `py -0`
  - `nvidia-smi`
  - WMI processor and memory queries (`Get-CimInstance Win32_Processor`, `Win32_OperatingSystem`)
  - PSDrive disk query on D: and C:
- **Findings:**
  - **Operating System:** Windows 11 (Build 26300).
  - **Python Versions:** Python 3.11.9 (default system install) and Python 3.14.2. Python 3.11.9 selected for stability with speech synthesis toolchains and PyTorch CUDA builds.
  - **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB / 4.00 GiB VRAM, Ampere GA107, Compute Capability 8.6).
  - **NVIDIA Driver:** 621.24 (CUDA UMD Version 13.5).
  - **Current GPU Memory State:** ~793 MiB utilized by Windows desktop; ~3.25 GiB dynamically available for compute.
  - **CPU:** AMD Ryzen 7 6800H with Radeon Graphics (8 Physical Cores, 16 Logical Threads).
  - **System RAM:** 15.19 GB visible DDR5.
  - **Disk Space (D: Drive):** ~164.5 GB free space on partition `D:\Dev\projects\bhojpuri-voice-ai`. Strictly abiding by the "use d drive only" constraint.

#### Step 0.2: Diagnostic Tooling Implementation (`scripts/verify_hardware.py`)
- **Purpose:** Provide a reproducible, standalone Python verification script reporting GPU, CPU, RAM, PyTorch, CUDA, and executing a CUDA tensor test when available.
- **Implementation:** Created [scripts/verify_hardware.py](file:///d:/Dev/projects/bhojpuri-voice-ai/scripts/verify_hardware.py) using `ctypes` Win32 API, `nvidia-smi` parser, and dynamic `torch` inspection.

#### Step 0.3: Virtual Environment Provisioning on D: Drive
- **Purpose:** Isolate project dependencies strictly on the D: drive using Python 3.11.
- **Command:** `python -m venv .venv` in `d:\Dev\projects\bhojpuri-voice-ai\.venv`.
- **Test:** Verified `.\.venv\Scripts\python.exe --version` $\rightarrow$ `Python 3.11.9`.

#### Step 0.4: Project Directory Structure Setup
- **Directories Initialized:** `configs/`, `data/raw/`, `data/processed/`, `data/metadata/`, `docs/`, `notebooks/`, `scripts/`, `src/bhojpuri_voice/` (`asr/`, `tts/`, `text/`, `utils/`), `tests/`.

#### Step 0.5: Documentation Initialization
- **Files Created:** `docs/hardware.md`, `docs/roadmap.md`, `docs/architecture.md`, `docs/research_notes.md`, `docs/progress.md`.

---

### Milestone 0.1: PyTorch, Tensors & GPU Computing Fundamentals
**Execution Dates:** 2026-11-23 to 2026-11-26  
**Agent:** ML Engineering Implementation Agent

#### Step 0.1.1: Installation of PyTorch and CUDA Toolchain
- **Purpose:** Provision official CUDA-accelerated PyTorch and Torchaudio builds inside the local `.venv`.
- **Command:** `.\.venv\Scripts\pip.exe install torch torchaudio --index-url https://download.pytorch.org/whl/cu124`
- **Installed Packages:**
  - `torch==2.6.0+cu124` (includes CUDA 12.4 runtime and cuDNN 9.1.0)
  - `torchaudio==2.6.0+cu124`
  - `numpy==2.4.6`
- **Result:** Successful installation; all packages reside strictly on the D: drive (`D:\Dev\projects\bhojpuri-voice-ai\.venv\Lib\site-packages\`).

#### Step 0.1.2: Hardware & CUDA Verification (`scripts/verify_torch_cuda.py`)
- **Purpose:** Verify PyTorch recognizing the RTX 3050 Laptop GPU, query VRAM breakdown, and benchmark float32 matrix multiplication on `cuda:0`.
- **Implementation:** Created [scripts/verify_torch_cuda.py](file:///d:/Dev/projects/bhojpuri-voice-ai/scripts/verify_torch_cuda.py).
- **Results:**
  - GPU Device: `NVIDIA GeForce RTX 3050 Laptop GPU` (sm_86 Ampere, 16 SMs).
  - VRAM: 4.00 GB total, 3.23 GB free, 0.77 GB used by Windows DWM.
  - CUDA Matrix Multiplication Test: $(2048, 2048) \times (2048, 2048) \rightarrow (2048, 2048)$ float32 completed in **165.81 ms** on `cuda:0`. Peak allocated VRAM: 60.13 MiB.
  - Device assertion: Confirmed tensor residency strictly on `cuda:0`.

#### Step 0.1.3: First Live Training Experiment (`scripts/first_training_experiment.py`)
- **Purpose:** Validate complete neural network training cycle (forward pass, MSE loss calculation, Autograd backward pass, SGD optimizer step) executed strictly in GPU VRAM without CPU fallback.
- **Implementation:** Created [scripts/first_training_experiment.py](file:///d:/Dev/projects/bhojpuri-voice-ai/scripts/first_training_experiment.py).
- **Target Function:** $y = 2x$ (synthetic dataset $x \in \{1, 2, 3, 4, 5\}$, targets $y \in \{2, 4, 6, 8, 10\}$).
- **Execution & Measured Metrics:**
  - Device: `cuda:0` (NVIDIA GeForce RTX 3050 Laptop GPU).
  - Initial parameters: weight $=-0.2161$, bias $=0.0503$, initial loss $=53.36$.
  - Optimization: SGD with $lr = 0.02$, 400 epochs.
  - Training duration: **1038.01 ms** on GPU.
  - Final loss: **$3.083 \times 10^{-4}$**.
  - Learned parameters: weight $=1.98868$ (error: $0.01132$), bias $=0.04088$ (error: $0.04088$).
  - Peak VRAM allocated: **16.25 KiB** (clean memory footprint).
  - Generalization test on unseen inputs:
    - Input $6.0 \rightarrow$ Predicted $11.97$ (expected $12.0$, error $0.027$)
    - Input $10.0 \rightarrow$ Predicted $19.93$ (expected $20.0$, error $0.072$)
    - Input $25.0 \rightarrow$ Predicted $49.76$ (expected $50.0$, error $0.242$)
  - Result: Convergence assertion and device residency checks passed with exit code 0.

#### Step 0.1.4: Learning Handbook & Experiment Log Organization
- **Purpose:** Organize all verified environment, deep learning, and digital audio theory alongside reproducible experiment logs.
- **Files Created:**
  - `docs/learning/README.md` — Learning handbook index.
  - `docs/learning/00_environment_and_pytorch.md` — Environment, Python `.venv`, PyTorch `2.6.0+cu124`, CUDA `12.4`, cuDNN `9.1`, `sm_86`, VRAM allocation vs. reservation.
  - `docs/learning/01_deep_learning_fundamentals.md` — Tensors, layers, Autograd, backpropagation, SGD, training vs. inference, generalization vs. extrapolation.
  - `docs/learning/02_digital_audio_fundamentals.md` — Sound waves, ADC, sampling rate, Nyquist-Shannon theorem, aliasing, quantization, PCM, WAV, storage math.
  - `docs/experiments/README.md` — Experiment log index.
  - `docs/experiments/001_pytorch_cuda_test.md` — Verified `(2048, 2048)` CUDA matmul benchmark and `torch.cuda.synchronize()` explanation.
  - `docs/experiments/002_first_training_experiment.md` — Verified $y = 2x$ training run on `cuda:0` and extrapolation vs. held-out validation analysis.
- **Files Updated:** `README.md`, `docs/progress.md`.

---

### Milestone 1.2: Waveforms and Audio Visualization
**Execution Date:** 2026-12-01  
**Agent:** ML Engineering Implementation Agent

- **Purpose:** Teach and verify synthetic waveform generation, Matplotlib visualization, discrete vs. continuous sampling, sampling rate comparisons, and WAV file I/O.
- **Packages Installed in `.venv`:** `matplotlib==3.11.2`, `soundfile==0.14.0`, `jupyter==1.1.1`, `ipykernel==7.4.0` (existing `torch==2.6.0+cu124` and `torchaudio==2.6.0+cu124` untouched).
- **Implementation & Execution:**
  - Created and executed [`notebooks/01_audio_fundamentals.ipynb`](file:///d:/Dev/projects/bhojpuri-voice-ai/notebooks/01_audio_fundamentals.ipynb) using the `.venv` kernel (`bhojpuri-venv`). All 8 code cells executed cleanly (exit code 0) with 5 embedded Matplotlib figures.
  - Verified `torchaudio.list_audio_backends()` updated from `[]` to `['soundfile']` once `soundfile` was installed.
  - Created and read back a **synthetic** 1.0 s mono WAV (`data/processed/synthetic_test_tone.wav`, 16,000 Hz, 16,000 samples, amplitude range `[-0.6936, 0.6936]`).
- **Documentation Updated:** `docs/learning/03_waveforms_and_visualization.md`, `docs/learning/README.md`, `docs/progress.md`.

---

### Milestone 1.3: Audio Preprocessing Pipeline
**Execution Date:** 2026-12-03  
**Agent:** ML Engineering Implementation Agent

- **Purpose:** Demonstrate and verify CPU-side audio preprocessing: `soundfile` loading into PyTorch `(channels, samples)`, stereo-to-mono averaging & phase cancellation, peak normalization, threshold-based leading/trailing silence trimming, and `torchaudio.transforms.Resample` (`44.1 kHz` $\rightarrow$ `16 kHz`).
- **Dependencies Used:** Existing `.venv` (`torch==2.6.0+cu124`, `torchaudio==2.6.0+cu124`, `soundfile==0.14.0`, `numpy==2.4.6`, `matplotlib==3.11.2`). No packages reinstalled.
- **Implementation & Execution:**
  - Created and executed [`notebooks/02_audio_preprocessing.ipynb`](file:///d:/Dev/projects/bhojpuri-voice-ai/notebooks/02_audio_preprocessing.ipynb) using kernel `bhojpuri-venv`. All 8 code cells executed cleanly (exit code 0) with 3 embedded Matplotlib figures.
  - Verified saved & reloaded synthetic preprocessed WAV (`data/processed/synthetic_preprocessed_demo.wav`): `16000 Hz`, `1.0000 s`, `16000` samples, `1` channel, amplitude `[-0.9500, 0.9500]`.
- **Documentation Updated:** `docs/learning/04_audio_preprocessing.md`, `docs/learning/README.md`, `docs/progress.md`.

---

### Milestone 1.4: Spectrograms and Mel-Spectrograms
**Execution Date:** 2026-12-03  
**Agent:** ML Engineering Implementation Agent

- **Purpose:** Implement and verify Fourier Transform (`rfft`), Short-Time Fourier Transform (`stft`), `n_fft`/`hop_length` parameter sweeps, log-magnitude (dB) scaling, and 80-band `MelSpectrogram` extraction using synthetic signals.
- **Implementation & Execution:**
  - Created and executed [`notebooks/03_spectrograms.ipynb`](file:///d:/Dev/projects/bhojpuri-voice-ai/notebooks/03_spectrograms.ipynb) using kernel `bhojpuri-venv` (`.venv`). All 8 code cells executed cleanly (exit code 0) with 6 embedded Matplotlib figures.
  - Verified `rfft` peaks at `440.0 Hz` and `880.0 Hz` (`torch.Size([8001])`).
  - Verified `stft` (`n_fft=400`, `hop_length=160`, `win_length=400`, Hann window) output shape `torch.Size([201, 101])` (`complex64`) and `MelSpectrogram` output shape `torch.Size([1, 80, 101])`.
- **Documentation Updated:** `docs/learning/05_spectrograms.md`, `docs/learning/README.md`, `docs/progress.md`.

---

### Milestone 1.5: Text Processing, Unicode & Devanagari
**Execution Date:** 2026-12-03  
**Agent:** ML Engineering Implementation Agent

- **Purpose:** Implement and verify Unicode inspection, Devanagari matra/nasalization/conjunct analysis, `NFC`/`NFD` normalization, `regex` `\X` grapheme clustering, safe text cleaning, tokenization experiments, and illustrative text-to-time alignment.
- **Packages Installed in `.venv`:** `regex==2026.12.2` (existing PyTorch/TorchAudio untouched).
- **Implementation & Execution:**
  - Created and executed [`notebooks/04_text_processing.ipynb`](file:///d:/Dev/projects/bhojpuri-voice-ai/notebooks/04_text_processing.ipynb) using kernel `bhojpuri-venv`. All 11 non-exercise code cells (plus 2 exercise workspace cells) executed cleanly with exit code 0 and 4 embedded Matplotlib figures.
  - Caught and fixed Devanagari word regex tokenization (`[\p{L}\p{M}]+` instead of `\p{L}+` so combining matras stay attached to words).
- **Documentation Updated:** `docs/learning/06_text_processing.md`, `docs/learning/README.md`, `docs/progress.md`.

---

## 3. Next Steps (Milestone 1 — Dialect & Dataset Investigation)
1. **Audit IISc SYSPIN Bhojpuri Dataset:**
   - Inspect licensing terms, copyright, and distribution constraints.
   - Investigate speaker profile: gender, native district (Ara/Buxar/Chhapra vs Eastern UP), recording setup, acoustic sampling rate.
   - Analyze transcript samples for dialect-specific grammar (e.g. *-ba* future tense, *रउआ* honorific, definite clitics *-wa/-iya*).
2. **Examine Secondary Corpora:**
   - Review OpenSLR 89 and IndicTTS for supplementary Bhojpuri data.
3. **Draft Dialect Acceptance Criteria:**
   - Establish phonological and lexical benchmarks before requesting approval for any data acquisition.
