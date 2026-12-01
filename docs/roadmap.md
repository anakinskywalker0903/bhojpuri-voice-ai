# Project Roadmap: Bhojpuri Voice AI

## Vision & Objective

Build a locally running conversational AI capable of understanding and speaking **Western Bihar Bhojpuri** (specifically the Ara, Buxar, and Chhapra dialect region of the Shahabad and Saran divisions). 

The primary research objective is to investigate speech-model architectures and train an authentic, dialect-accurate Bhojpuri Text-to-Speech (TTS) system on local hardware (NVIDIA RTX 3050 Laptop GPU, 4GB VRAM).

```mermaid
flowchart LR
    A["M0: Foundation & Environment"] --> B["M1: Dialect & Dataset Research"]
    B --> C["M2: Bhojpuri Text Normalization & G2P"]
    C --> D["M3: Audio Preprocessing & Feature Extraction"]
    D --> E["M4: Vocoder Exploration (HiFi-GAN)"]
    E --> F["M5: Acoustic Model Training (FastSpeech 2)"]
    F --> G["M6: End-to-End Voice Integration & ASR"]
```

---

## Phased Milestones

### Milestone 0: Environment & Project Foundation (Current)
- [x] Hardware audit: GPU, driver, VRAM, CPU cores, system RAM, D: drive disk space.
- [x] Environment verification: Python versions, CUDA runtime check, Jupyter status.
- [x] Diagnostic tooling: Create standalone hardware verification script (`scripts/verify_hardware.py`).
- [x] Project workspace initialization: Directory structure and repository organization strictly on D: drive.
- [x] Core documentation initialization: Architecture, hardware constraints, roadmap, research notes, progress tracker.
- [ ] Environment provisioning: Setup isolated Python 3.11 virtual environment with PyTorch CUDA 12.x and Jupyter.

### Milestone 1: Dialect & Dataset Investigation
- [ ] Dialect linguistic profiling: Document phonetic, lexical, and morphosyntactic markers of Western Bihar Bhojpuri (Ara/Buxar/Chhapra) vs Eastern UP Bhojpuri (Varanasi/Gorakhpur) and Standard Hindi.
- [ ] IISc SYSPIN Bhojpuri dataset audit:
  - Verify license, terms of use, and distribution conditions.
  - Analyze speaker demographics: single speaker vs multi-speaker, native district/region of the speaker(s), studio recording conditions, audio sampling rate and bit depth.
  - Determine dialect authenticity: check transcript samples to verify whether the text and pronunciation represent authentic Western Bihar Bhojpuri or standard Hindi-influenced Bhojpuri.
- [ ] Secondary dataset landscape review (OpenSLR 89, IndicTTS, Common Voice Bhojpuri).
- [ ] Dialect alignment assessment: Define dialect acceptance criteria before any dataset is acquired.

### Milestone 2: Text Processing & Bhojpuri Phonetics Pipeline
- [ ] Bhojpuri text normalizer: Handle Devanagari orthographic variations, numbers, dates, punctuation, and loanwords.
- [ ] Bhojpuri phoneme inventory definition:
  - Map vowels (short vs long contrasts: /i/, /iː/, /u/, /uː/, /e/, /eː/, /o/, /oː/, /a/, /aː/).
  - Map consonants, including dental/retroflex plosives, aspirated plosives, and retroflex flaps (/ɽ/, /ɽʱ/).
- [ ] Bhojpuri G2P (Grapheme-to-Phoneme) engine:
  - Contrast Bhojpuri phonological rules against Hindi schwa deletion.
  - Formulate deterministic or neural G2P rules preserving authentic vowel duration and terminal sounds.
- [ ] Unit test suite for phonetic fidelity.

### Milestone 3: Audio Preprocessing & Feature Extraction
- [ ] CPU-driven audio preparation pipeline:
  - Resampling to target rate (e.g., 22.05 kHz or 24 kHz).
  - Silence trimming and loudness normalization (EBU R128 or peak).
- [ ] Mel-spectrogram feature extraction (80-band filterbank, matching vocoder configuration).
- [ ] Pitch ($F_0$) and energy extraction using CPU workers (pyworld / CREPE / harvest).
- [ ] Phoneme duration alignment (Montreal Forced Aligner or CTC segmentation).
- [ ] Serialization to memory-mapped or compressed float16 tensors on D: drive.

### Milestone 4: Neural Vocoder Exploration (HiFi-GAN Baseline)
- [ ] Investigate vocoder options under 4GB VRAM:
  - Candidate 1: Pretrained HiFi-GAN universal vocoder (fine-tuned on Bhojpuri speech).
  - Candidate 2: Lightweight vocoder alternatives (e.g., HiFi-GAN V2 / UnivNet / BigVGAN-v2 light).
- [ ] VRAM profiling for discriminator vs generator steps.
- [ ] Synthesis quality and artifact evaluation on unseen Mel-spectrograms.

### Milestone 5: Acoustic Model Exploration & Training
- [ ] FastSpeech 2 architecture evaluation:
  - Transformer encoder, variance adaptor (duration, pitch, energy predictors), Transformer decoder.
  - Assess memory footprint: self-attention cache vs memory constraints.
- [ ] Exploration of modern alternatives (e.g., Matcha-TTS flow-matching, VITS end-to-end).
- [ ] Training execution with:
  - Mixed precision (FP16 AMP).
  - Gradient accumulation ($N=4$ or $8$) with micro-batches ($B=4$ or $8$).
  - Gradient checkpointing enabled.
- [ ] Objective evaluation (Mel-Cepstral Distortion - MCD, $F_0$ RMSE) and dialect listening evaluations.

### Milestone 6: Conversational Agent Integration & Bhojpuri ASR
- [ ] Bhojpuri ASR evaluation: Whisper fine-tuning vs Conformer-CTC on Western Bihar Bhojpuri.
- [ ] Conversational LLM reasoning: Evaluate local quantized models (e.g., Qwen 2.5 3B/7B 4-bit) for Bhojpuri comprehension and dialogue generation.
- [ ] Real-time local inference pipeline: Speech In $\rightarrow$ ASR $\rightarrow$ LLM $\rightarrow$ TTS $\rightarrow$ Audio Out.
