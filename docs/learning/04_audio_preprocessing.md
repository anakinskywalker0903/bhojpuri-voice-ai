# 04 — Audio Preprocessing

> **Prerequisites:** [03 — Waveforms and Visualization](03_waveforms_and_visualization.md)  
> **Interactive Notebook:** [`notebooks/02_audio_preprocessing.ipynb`](../../notebooks/02_audio_preprocessing.ipynb)  
> **Verification Status:** All code cells, plots, resampling, and synthetic WAV I/O were executed and verified on CPU in `.venv`.

---

## 1. Concept

Raw audio recordings come in different file formats, sampling rates, channel layouts (mono vs. stereo), loudness levels, and with leading/trailing silences. Before feeding audio into an ASR or TTS pipeline, we standardize every clip through **audio preprocessing**: loading, channel conversion, amplitude normalization, silence trimming, and resampling. All of these operations run on the **CPU** (AMD Ryzen 7 6800H), keeping our 4 GB RTX 3050 VRAM free for neural network training.

---

## 2. Explanation

### 1. Audio Loading & Shape Conventions (`soundfile` vs. PyTorch)
- **`soundfile.read(path, dtype="float32", always_2d=True)`** returns a NumPy array of shape **`(num_samples, num_channels)`** (time-first).
- **PyTorch / TorchAudio** expects tensors of shape **`(num_channels, num_samples)`** (channel-first, e.g., `(1, 16000)` for mono or `(2, 16000)` for stereo).
- Transposing (`.T.copy()`) and wrapping with `torch.from_numpy(...)` converts cleanly to a contiguous `torch.float32` CPU tensor.

### 2. Mono vs. Stereo & Phase Cancellation
- Speech recognition and single-speaker TTS require **mono** `(1, N)` audio.
- Converting stereo `(2, N)` to mono by averaging (`stereo.mean(dim=0, keepdim=True)`) preserves the original stereo file/tensor untouched, but has two key limitations:
  - **Phase Cancellation:** If Left and Right channels are $180^\circ$ out of phase ($x_R[n] = -x_L[n]$), their average is $0$ across all samples—erasing the signal completely.
  - **Channel Imbalance:** If one channel is dead or noisy, averaging reduces the clean channel's amplitude by half (`-6 dB`) or mixes noise into the mono track.

### 3. Peak Amplitude Normalization
- Scales all samples by a single constant so the maximum absolute amplitude equals a chosen target (e.g., `0.95` to leave headroom below `1.0`).
- **Important Limitation:** Peak normalization **does not remove background noise** and **does not automatically improve recording quality**. Both signal and noise are scaled by the same factor, so the Signal-to-Noise Ratio (SNR) stays identical.

### 4. Threshold-Based Silence Trimming
- Finds the first and last sample index where $|x[n]| > \text{threshold}$ (e.g., `0.01`) and slices `waveform[:, first_idx : last_idx + 1]`.
- Internal pauses between words are **preserved** because only leading and trailing regions are trimmed.
- **Limitation:** Simple amplitude thresholding is an introductory demonstration, **not** a production speech Voice Activity Detection (VAD) system—real speech has quiet fricatives, breaths, and varying room noise floors that require energy/spectral or neural VAD.

### 5. Resampling & Anti-Aliasing (`torchaudio.transforms.Resample`)
- Converts audio from one sampling rate to another (e.g., `44,100 Hz` $\rightarrow$ `16,000 Hz` for ASR) while preserving signal duration ($T = N / f_s$).
- Downsampling lowers the Nyquist frequency ($f_N = f_s / 2$, e.g., from $22{,}050\text{ Hz}$ down to $8{,}000\text{ Hz}$). Without a low-pass **anti-aliasing filter**, frequencies above $8{,}000\text{ Hz}$ fold back as distortion.
- `torchaudio.transforms.Resample` (verified working on CPU in `.venv`) applies windowed sinc interpolation with built-in anti-aliasing filtering.

---

## 3. Mathematics

### Stereo-to-Mono Averaging
$$x_{\text{mono}}[n] = \frac{x_L[n] + x_R[n]}{2}$$

### Peak Normalization
$$x_{\text{norm}}[n] = x[n] \cdot \frac{P_{\text{target}}}{\max_k |x[k]|}$$

### Resampled Sample Count
$$N_{\text{new}} \approx \text{round}\!\left(N_{\text{orig}} \cdot \frac{f_{s,\text{new}}}{f_{s,\text{orig}}}\right), \qquad T = \frac{N_{\text{orig}}}{f_{s,\text{orig}}} \approx \frac{N_{\text{new}}}{f_{s,\text{new}}}$$

---

## 4. Examples (Verified in `notebooks/02_audio_preprocessing.ipynb`)

All results below were measured in `.venv` using **synthetic** audio signals (no human speech):

1. **Loading (`synthetic_test_tone.wav`):**
   - SoundFile NumPy shape: `(16000, 1)`, `float32` $\rightarrow$ PyTorch shape: `torch.Size([1, 16000])`, `torch.float32`, `cpu`, amplitude `[-0.6936, 0.6936]`.
2. **Stereo $\rightarrow$ Mono & Phase Cancellation (`synthetic_stereo_demo.wav`):**
   - Original stereo: `torch.Size([2, 8000])` (preserved) $\rightarrow$ Mono: `torch.Size([1, 8000])`.
   - Phase-inverted test (`Left` + `-Left` averaged): max amplitude `0.000000` (complete cancellation).
3. **Peak Normalization:**
   - Original peak `0.6936` $\rightarrow$ Target `0.9500` $\rightarrow$ Normalized range `[-0.9500, 0.9500]`, clipping `False`.
4. **Silence Trimming (`synthetic_silence_trim_demo.wav`):**
   - Threshold `0.01`: `24000` samples (`1.500 s`) $\rightarrow$ `9599` samples (`0.600 s`); `14401` samples removed (`leading=6401`, `trailing=8000`).
5. **Resampling (`44,100 Hz` $\rightarrow$ `16,000 Hz`):**
   - `(1, 44100)` (`1.0000 s`) $\rightarrow$ `(1, 16000)` (`1.0000 s`).
6. **Saved & Reloaded Verification (`synthetic_preprocessed_demo.wav`):**
   - Sampling rate: `16000 Hz`, Duration: `1.0000 s`, Samples: `16000`, Channels: `1`, Amplitude: `[-0.9500, 0.9500]`.

---

## 5. Python Implementation

Excerpt from [`notebooks/02_audio_preprocessing.ipynb`](../../notebooks/02_audio_preprocessing.ipynb) (verified on CPU in `.venv`):

```python
import torch
import torchaudio
import soundfile as sf

# 1. Load (samples, channels) -> (channels, samples)
audio_np, sr = sf.read("../data/processed/synthetic_test_tone.wav", dtype="float32", always_2d=True)
waveform = torch.from_numpy(audio_np.T.copy()).to(dtype=torch.float32)

# 2. Peak normalize to 0.95
norm_waveform = waveform * (0.95 / waveform.abs().max())

# 3. Resample 44,100 Hz -> 16,000 Hz
resampler = torchaudio.transforms.Resample(orig_freq=44100, new_freq=16000)
wave_16k = resampler(norm_waveform)
```

---

## 6. Project Connection

- **Standardizing Corpus Audio:** Real datasets (such as IISc SYSPIN at 48 kHz or crowdsourced clips at 44.1 kHz) must be resampled to `16,000 Hz` for Bhojpuri ASR and `22,050 / 24,000 Hz` for FastSpeech 2 / HiFi-GAN TTS.
- **Keeping Training Clean:** Trimming dead leading/trailing silence prevents wasted sequence length in Transformer attention and avoids alignment drift during forced alignment.
- **CPU Offloading:** Running all preprocessing on the Ryzen 7 6800H saves GPU VRAM and compute for training.

---

## 7. Key Takeaways

- SoundFile uses `(samples, channels)`; PyTorch audio uses `(channels, samples)`.
- Stereo averaging can cause **phase cancellation** if channels are inverted.
- Peak normalization scales amplitude to a target ceiling without changing SNR or removing noise.
- Simple threshold trimming is only a basic edge trimmer, not a speech VAD.
- Downsampling requires low-pass anti-aliasing filtering; `torchaudio.transforms.Resample` handles this cleanly while preserving duration.

---

## 8. Knowledge Check

1. Why do we transpose `audio_np.T` after calling `soundfile.read(..., always_2d=True)` before creating a PyTorch audio tensor?
2. Under what condition does stereo-to-mono averaging produce complete silence (`0.0`)?
3. Does peak normalizing a noisy Bhojpuri recording to `0.95` reduce background fan noise? Why or why not?
4. Why is `threshold = 0.01` insufficient as a production Voice Activity Detector (VAD) for real human speech?
5. If you resample a `2.0`-second audio clip from `48,000 Hz` to `16,000 Hz`, what happens to the sample count and what happens to the duration?
6. Why is an anti-aliasing low-pass filter required when downsampling from `44,100 Hz` to `16,000 Hz`?

---

## 9. References

- [TorchAudio `Resample` Documentation](https://pytorch.org/audio/stable/generated/torchaudio.transforms.Resample.html)
- [Python `soundfile` Documentation](https://python-soundfile.readthedocs.io/)
- [Notebook: `02_audio_preprocessing.ipynb`](../../notebooks/02_audio_preprocessing.ipynb)
