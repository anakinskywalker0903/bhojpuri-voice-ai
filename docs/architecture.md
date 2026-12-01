# Bhojpuri Voice AI: System Architecture

## 1. High-Level Conversational Architecture

The long-term objective of the Bhojpuri Voice AI project is a locally running, low-latency conversational pipeline designed to interact in **Western Bihar Bhojpuri** (Ara, Buxar, Chhapra dialect region):

```mermaid
sequenceDiagram
    autonumber
    actor User as Bhojpuri Speaker (Ara / Buxar / Chhapra)
    participant AudioIn as Microphone / Audio Stream
    participant ASR as Bhojpuri ASR (Whisper / Conformer)
    participant LLM as Conversational Engine (Quantized Local LLM)
    participant TTS_Text as Bhojpuri Text Norm & G2P
    participant TTS_Acoustic as Acoustic Model (FastSpeech 2)
    participant TTS_Vocoder as Neural Vocoder (HiFi-GAN)
    participant AudioOut as Audio Output Device

    User->>AudioIn: Spoken Bhojpuri Utterance
    AudioIn->>ASR: Raw Audio Waveform (16 kHz)
    Note over ASR: Transcribes spoken Bhojpuri into Devanagari text
    ASR->>LLM: Bhojpuri Text Prompt
    Note over LLM: Interprets dialect idioms and generates response
    LLM->>TTS_Text: Bhojpuri Response String
    Note over TTS_Text: Normalizes numbers/abbreviations & runs Bhojpuri G2P
    TTS_Text->>TTS_Acoustic: Phoneme Sequence + Prosody Targets
    Note over TTS_Acoustic: Predicts Mel-Spectrogram with Variance Adaptor
    TTS_Acoustic->>TTS_Vocoder: Mel-Spectrogram (80-band)
    Note over TTS_Vocoder: Synthesizes high-fidelity waveform
    TTS_Vocoder->>AudioOut: 22.05 / 24 kHz Waveform
    AudioOut->>User: Spoken Western Bihar Bhojpuri Response
```

---

## 2. TTS Research Architecture (Primary Focus)

Our research focus centers on designing and training a custom Bhojpuri TTS system capable of authentic regional prosody and dialect-specific pronunciation.

### Two-Stage Pipeline vs End-to-End

```mermaid
flowchart TD
    subgraph Stage1["Stage 1: Linguistic Front-End (CPU)"]
        RawText["Raw Bhojpuri Text (Devanagari)"]
        TextNorm["Text Normalizer (Numbers, Colloquialisms)"]
        G2P["Bhojpuri G2P Engine (Bhojpuri Phone Map & Schwa Rules)"]
        RawText --> TextNorm --> G2P
    end

    subgraph Stage2["Stage 2: Acoustic Synthesis (GPU - RTX 3050)"]
        PhoneTokens["Phoneme Tokens"]
        Encoder["Phoneme Encoder (FFT Blocks)"]
        VarAdaptor["Variance Adaptor (Duration, Pitch, Energy Predictors)"]
        Decoder["Mel Decoder (FFT Blocks)"]
        MelSpec["Predicted Mel-Spectrogram (80 bins)"]

        G2P --> PhoneTokens --> Encoder --> VarAdaptor --> Decoder --> MelSpec
    end

    subgraph Stage3["Stage 3: Neural Vocoding (GPU - RTX 3050)"]
        Vocoder["HiFi-GAN Generator (MRF + Transposed Convolutions)"]
        Audio["Audio Waveform (22.05 kHz / 24 kHz)"]
        MelSpec --> Vocoder --> Audio
    end
```

### Architectural Component Breakdown

#### A. Linguistic Front-End (CPU-bound)
1. **Devanagari Normalization:** Standardizes dialectal spelling variants, handles regional numbers (e.g., ४२ -> बयालीस / बेयालीस), and preserves phonetic clitics (जैसे: `बाटे`, `हवे`, `गइले`).
2. **Bhojpuri Phoneme Inventory & G2P:**
   - Standard Hindi G2P models drop terminal short vowels based on Modern Standard Hindi schwa-deletion heuristics, which ruins Bhojpuri rhythm and syllable cadence.
   - Bhojpuri retains distinct syllable structures, short and long vowel contrasts (/i/, /iː/, /u/, /uː/), and flapped retroflexes (`ड़` /ɽ/, `ढ़` /ɽʱ/).
   - The front-end generates phone sequences with explicit stress and length annotations.

#### B. Acoustic Model: FastSpeech 2 (Candidate Under Evaluation)
- **Why FastSpeech 2?**
  - **Non-autoregressive:** Fast inference speed, robust to word-skipping and repeating errors common in autoregressive models (Tacotron 2).
  - **Explicit Variance Modeling:** Direct prediction of duration, fundamental frequency ($F_0$), and energy allows controllable speech synthesis and explicit modeling of regional intonation contours.
  - **Memory Efficiency:** Feed-forward Transformer (FFT) blocks have a predictable memory footprint, making it amenable to micro-batching and gradient checkpointing on 4GB VRAM.
- **Investigation criteria:** We will evaluate FastSpeech 2 against newer lightweight architectures (e.g., Matcha-TTS flow matching, VITS) to compare training stability, parameter efficiency, and VRAM utilization during training.

#### C. Neural Vocoder: HiFi-GAN (Candidate Under Evaluation)
- **Generator:** Uses transposed 1D convolutions followed by Multi-Receptive Field Fusion (MRF) modules, which observe periodic patterns at varying kernel sizes in parallel.
- **Discriminators:** Multi-Period Discriminator (MPD) captures periodic speech structures, while Multi-Scale Discriminator (MSD) evaluates consecutive audio samples at multiple downsampled scales.
- **4GB VRAM Considerations:**
  - Training both MPD and MSD simultaneously with the generator is notoriously memory-heavy.
  - Initial research path: Investigate using a pre-trained universal HiFi-GAN or BigVGAN vocoder checkpoint and fine-tuning only the generator, or fine-tuning with small segment sizes ($L=8192$ samples).

---

## 3. Compute Budget & Device Allocation

To satisfy the strict 4GB VRAM constraint and leverage the 8-core / 16-thread AMD Ryzen 7 6800H CPU:

```mermaid
flowchart LR
    subgraph HostCPU["AMD Ryzen 7 6800H (16 Threads, 16 GB DDR5)"]
        direction TB
        c1["Audio Resampling & Audio I/O"]
        c2["Silence Trimming & Loudness Normalization"]
        c3["G2P & Text Normalization"]
        c4["F0 Extraction (pyworld / CREPE)"]
        c5["Montreal Forced Aligner (MFA) Alignment"]
        c6["DataLoader with pin_memory & Multi-processing"]
    end

    subgraph TargetGPU["NVIDIA RTX 3050 Laptop (4GB GDDR6 VRAM)"]
        direction TB
        g1["FastSpeech 2 Forward & Backward Graphs"]
        g2["FP16 Mixed Precision Autocast"]
        g3["Gradient Accumulation Buffer"]
        g4["HiFi-GAN Synthesis Inference"]
        g5["Model Weight Parameters (~30M - 50M params)"]
    end

    HostCPU -->|"Precomputed Tensors (.pt / .npy on D: Drive)"| TargetGPU
```

---

## 4. Architectural Invariants
1. **No Silent CPU Fallback:** Neural training must fail fast if CUDA is unavailable.
2. **Decoupled Preprocessing:** Feature extraction (Mel, $F_0$, energy) must never be computed dynamically inside the training loop on the GPU; all features are pre-extracted on the CPU and stored on D: drive.
3. **Dialect Integrity First:** Models must not borrow Hindi phonetic mappings without explicit validation against Western Bihar speech corpora.
