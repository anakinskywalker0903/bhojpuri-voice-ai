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
| **03** | *Waveforms and Visualization* | *Up Next* | Generating synthetic signals, plotting waveforms, reading/inspecting WAV files in `notebooks/01_audio_fundamentals.ipynb`. |
| **04** | *Audio Preprocessing* | *Planned* | Loading, resampling, normalization, silence trimming, audio formats. |
| **05** | *Spectrograms and Mel-Spectrograms* | *Planned* | STFT, frequency-time representation, mel scale, mel-spectrograms. |
| **06** | *Neural Networks for Audio* | *Planned* | Layers, embeddings, training, validation, evaluation. |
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
