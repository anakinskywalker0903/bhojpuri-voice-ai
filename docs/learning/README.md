# Bhojpuri Voice AI — Learning Handbook

Welcome to the **Bhojpuri Voice AI Learning Handbook**. This directory serves as a structured revision reference documenting the theory, mathematics, and PyTorch implementations behind every stage of building a local **Western Bihar Bhojpuri** conversational voice AI.

> [!NOTE]
> Every document here separates **verified experimental observations** (run on our local RTX 3050 Laptop GPU) from **theoretical explanations**. Topics are added only as we study and verify them.

---

## Learning Modules

| # | Topic | Status | Summary |
| :--- | :--- | :--- | :--- |
| **00** | [Environment and PyTorch](00_environment_and_pytorch.md) | **Completed** | Python `.venv`, `pip`, PyTorch `2.6.0+cu124`, TorchAudio, CUDA `12.4`, cuDNN `9.1`, `sm_86`, CPU vs GPU workloads, VRAM allocation vs reservation. |
| **01** | [Deep Learning Fundamentals](01_deep_learning_fundamentals.md) | **Completed** | Tensors, shapes, devices, `nn.Linear`, weights & biases, forward pass, MSE loss, gradients, Autograd, backpropagation, SGD, epochs, training vs inference, generalization. |
| **02** | [Digital Audio Fundamentals](02_digital_audio_fundamentals.md) | **Completed** (Theory) | Mechanical pressure waves, voice production, microphones, waveforms, amplitude, frequency, pitch, wavelength, ADC, sampling rate, Nyquist-Shannon theorem, aliasing, bit depth, quantization, PCM, mono/stereo, WAV, audio tensors, storage math. |
| **03** | [Waveforms and Visualization](03_waveforms_and_visualization.md) | **Completed** | Generating synthetic sine waves, `np.linspace` vs `np.arange`, plotting waveforms, discrete sampling overlay, comparing 8/16/44.1 kHz, WAV I/O via `soundfile` in [`notebooks/01_audio_fundamentals.ipynb`](../../notebooks/01_audio_fundamentals.ipynb). |
| **04** | [Audio Preprocessing](04_audio_preprocessing.md) | **Completed** | Loading (`soundfile` $\rightarrow$ PyTorch `(channels, samples)`), mono/stereo & phase cancellation, peak normalization, threshold silence trimming, `torchaudio.transforms.Resample` (`44.1 kHz` $\rightarrow$ `16 kHz`) in [`notebooks/02_audio_preprocessing.ipynb`](../../notebooks/02_audio_preprocessing.ipynb). |
| **05** | [Spectrograms and Mel-Spectrograms](05_spectrograms.md) | **Completed** | `torch.fft.rfft`, `torch.stft` with Hann window, `n_fft`/`hop_length` trade-offs, log-magnitude (dB), and 80-band `MelSpectrogram` in [`notebooks/03_spectrograms.ipynb`](../../notebooks/03_spectrograms.ipynb). |
| **06** | [Text Processing, Unicode & Devanagari](06_text_processing.md) | **Completed** | Unicode code points, UTF-8, Devanagari matras/conjuncts, `NFC`/`NFD`, `regex` `\X` graphemes, cleaning, tokenization, and illustrative alignment in [`notebooks/04_text_processing.ipynb`](../../notebooks/04_text_processing.ipynb). |
| **07** | *Neural Networks for Audio* | *Up Next* | Layers, embeddings, training, validation, evaluation. |
| **07** | *Speech Recognition (ASR)* | *Planned* | Speech-to-text concepts and architectures. |
| **08** | *Text-to-Speech (TTS)* | *Planned* | Acoustic models (FastSpeech 2) and neural vocoders (HiFi-GAN). |

---

## Related Documentation

- **Experiment Logs:** [docs/experiments/README.md](../experiments/README.md) — Reproducible commands, configurations, raw outputs, and observations.
- **Hardware & VRAM Strategy:** [docs/hardware.md](../hardware.md) — RTX 3050 4 GB VRAM budget and optimization strategy.
- **System Architecture:** [docs/architecture.md](../architecture.md) — End-to-end ASR $\rightarrow$ LLM $\rightarrow$ TTS design.
- **Project Roadmap:** [docs/roadmap.md](../roadmap.md) — Phased milestones from M0 to M6.
- **Dialect & Dataset Research:** [docs/research_notes.md](../research_notes.md) — Western Bihar Bhojpuri linguistics and IISc SYSPIN investigation plan.
- **Progress Tracker:** [docs/progress.md](../progress.md) — Chronological log of project milestones.
