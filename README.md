# Bhojpuri Voice AI

An applied research project to build a locally running conversational voice AI understanding and speaking **Western Bihar Bhojpuri** (Ara, Buxar, Chhapra dialect region of the Shahabad and Saran divisions).

The primary research objective is to investigate speech-model architectures (evaluating FastSpeech 2 and HiFi-GAN against contemporary alternatives) and train a custom Bhojpuri TTS system on local hardware with tight resource constraints.

## Hardware Environment & Compute Budget
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4GB GDDR6 VRAM, Ampere Compute Capability 8.6)
- **CPU:** AMD Ryzen 7 6800H (8 Physical Cores, 16 Logical Threads)
- **RAM:** 16 GB DDR5
- **Storage:** Local Drive D: (167 GB free partition)
- **OS:** Windows 11

## Architecture Overview
1. **Linguistic Front-End:** Western Bihar Bhojpuri text normalizer & phoneme-specific G2P engine (preserving vowel length and flapped consonants, avoiding standard Hindi schwa-deletion errors).
2. **Acoustic Model:** Non-autoregressive Transformer architecture (FastSpeech 2 under evaluation) trained with FP16 mixed precision, micro-batching, and gradient accumulation.
3. **Neural Vocoder:** High-fidelity waveform synthesis (HiFi-GAN under evaluation).
4. **Conversational Engine & ASR:** Local low-latency voice loop with Bhojpuri ASR and a quantized conversational LLM.

## Project Structure
```text
bhojpuri-voice-ai/
├── configs/               # Model and training YAML configurations
├── data/                  # Local audio datasets and precomputed features (gitignored)
│   ├── raw/               # Pristine audio corpora
│   ├── processed/         # Mel-spectrograms, F0, energy tensors
│   └── metadata/          # Transcripts and alignment files
├── docs/                  # Comprehensive project documentation
│   ├── architecture.md    # System architecture and dataflow
│   ├── hardware.md        # Hardware specifications and 4GB VRAM strategy
│   ├── progress.md        # Detailed milestone progress tracker
│   ├── research_notes.md  # Dialect linguistics & dataset analysis
│   ├── roadmap.md         # Phased roadmap from Milestone 0 to 6
│   ├── learning/          # Structured Learning Handbook (revision notes)
│   └── experiments/       # Reproducible experiment logs & measured outputs
├── notebooks/             # Exploratory audio and linguistic analysis
├── scripts/               # Utility and diagnostic scripts
│   └── verify_hardware.py # Standalone hardware & CUDA verification script
├── src/bhojpuri_voice/    # Core Python library
│   ├── asr/               # Speech-to-text components
│   ├── tts/               # Acoustic and vocoder components
│   ├── text/              # Text normalization & G2P engine
│   └── utils/             # Device assertions and audio utilities
├── tests/                 # Automated unit tests
├── .gitignore
├── requirements.txt
└── README.md
```

## Quick Verification
Run the hardware diagnostic script using the isolated project environment on D: drive:
```bash
python scripts/verify_hardware.py
```

## Documentation & Learning Handbook
- **[Learning Handbook](docs/learning/README.md):** Structured revision notes covering PyTorch, CUDA, deep learning fundamentals, and digital audio theory.
- **[Experiment Logs](docs/experiments/README.md):** Reproducible commands, configurations, and verified GPU outputs.
- **[Hardware & VRAM Strategy](docs/hardware.md):** RTX 3050 (4 GB VRAM) compute budget and optimization plan.
- **[System Architecture](docs/architecture.md):** End-to-end Bhojpuri ASR $\rightarrow$ LLM $\rightarrow$ TTS architecture.
- **[Roadmap](docs/roadmap.md)** | **[Research Notes](docs/research_notes.md)** | **[Progress Tracker](docs/progress.md)**
