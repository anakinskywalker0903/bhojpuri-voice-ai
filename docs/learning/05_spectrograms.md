# 05 — Spectrograms and Mel-Spectrograms

> **Prerequisites:** [04 — Audio Preprocessing](04_audio_preprocessing.md)  
> **Interactive Notebook:** [`notebooks/03_spectrograms.ipynb`](../../notebooks/03_spectrograms.ipynb)  
> **Verification Status:** All Fourier Transform, STFT, parameter sweep, log-magnitude, and Mel-spectrogram cells and plots were executed and verified in `.venv`.

---

## 1. Concept

A 1D waveform shows how air pressure changes over time, but neural speech models need to see **which frequencies are active at each moment**. By moving from the **time domain** to the **time–frequency domain** via the **Short-Time Fourier Transform (STFT)** and compressing frequencies onto the **Mel scale**, we turn raw audio into a compact 2D image-like tensor (**Mel-spectrogram**) that acoustic models like FastSpeech 2 predict and vocoders like HiFi-GAN convert back to speech.

---

## 2. Explanation

### 1. Real Fast Fourier Transform (`torch.fft.rfft`)
- The Discrete Fourier Transform (DFT) decomposes a signal into sinusoids at discrete frequency bins.
- For a **real-valued** audio signal of length $N$, the negative-frequency bins are exact complex-conjugate mirror images of the positive-frequency bins ($X[-k] = X[k]^*$). Therefore, `torch.fft.rfft` omits redundant negative frequencies and returns only the $\lfloor N/2 \rfloor + 1$ non-negative bins from $0\text{ Hz}$ (DC) up to $f_s / 2$ (Nyquist).

### 2. Short-Time Fourier Transform (`torch.stft`) & Hann Window
- A global `rfft` loses all timing information (it cannot tell *when* a phoneme occurred).
- `torch.stft` slices the waveform into short overlapping frames of length `win_length`, multiplies each frame by a **Hann window** (which tapers frame edges smoothly to zero to suppress spectral leakage), and runs `rfft` on each frame.
- With `return_complex=True`, `torch.stft` outputs a `complex64` tensor of shape `(freq_bins, num_frames)`, where each complex entry $a + bi$ stores both **magnitude** ($\sqrt{a^2 + b^2}$) and **phase** ($\text{atan2}(b, a)$).

### 3. Time–Frequency Resolution Trade-off (`n_fft` and `hop_length`)
- **`n_fft` (FFT size / window length):** Larger `n_fft` gives finer frequency resolution ($\Delta f = f_s / n_{\text{fft}}$) but wider time windows (blurring rapid transients). Smaller `n_fft` gives sharper time resolution but coarser frequency bins.
- **`hop_length` (stride between frames):** Smaller `hop_length` produces more overlapping frames ($N_{\text{frames}}$) and finer time resolution at higher memory/compute cost.

### 4. Log-Magnitude Spectrogram (Decibels)
- Linear STFT magnitudes span several orders of magnitude; a few strong peaks dominate the color scale while quieter harmonics disappear.
- Taking $20 \log_{10}(\max(|X|, \epsilon))$ with a numerically safe floor $\epsilon = 10^{-6}$ converts magnitude to **decibels (dB)**, matching human logarithmic loudness perception.

### 5. Mel-Spectrogram & Mel Filter Banks
- Human hearing resolves low frequencies much more finely than high frequencies.
- The **Mel scale** warps Hertz into perceptual Mel units, and a **Mel filter bank** applies `n_mels = 80` overlapping triangular bandpass filters (narrow at low Hz, wide at high Hz) to the power spectrogram.
- This compresses `201` linear frequency bins (`n_fft=400`) down to `80` perceptually meaningful Mel channels—the standard acoustic target for TTS.

---

## 3. Mathematics

### Frequency-Bin Spacing & Count
$$\Delta f = \frac{f_s}{n_{\text{fft}}}, \qquad N_{\text{freq}} = \left\lfloor \frac{n_{\text{fft}}}{2} \right\rfloor + 1$$

### Window Duration, Hop Duration & Frame Count (`center=True`)
$$T_{\text{win}} = \frac{\text{win\_length}}{f_s}, \qquad T_{\text{hop}} = \frac{\text{hop\_length}}{f_s}, \qquad N_{\text{frames}} = 1 + \left\lfloor \frac{N_{\text{samples}}}{\text{hop\_length}} \right\rfloor$$

### Log-Magnitude (dB) & Mel Frequency Scale
$$S_{\text{dB}} = 20 \log_{10}(\max(|X|, \epsilon)), \qquad m(f) = 2595 \log_{10}\!\left(1 + \frac{f}{700}\right)$$

---

## 4. Examples (Verified in `notebooks/03_spectrograms.ipynb`)

All measurements below were executed on synthetic `16,000 Hz`, `1.0`-second (`16,000`-sample) signals in `.venv`:

1. **`torch.fft.rfft` (440 Hz + 880 Hz):**
   - Input: `torch.Size([16000])` $\rightarrow$ Output: `torch.Size([8001])` (`complex64`, `0.0 Hz` to `8000.0 Hz`).
   - Top 2 peaks detected: `440.0 Hz` (`0.6000`) and `880.0 Hz` (`0.4000`).
2. **`torch.stft` (`n_fft=400`, `hop_length=160`, `win_length=400`, Hann window):**
   - Complex output: `torch.Size([201, 101])` (`complex64`), Magnitude: `torch.Size([201, 101])` (`float32`).
3. **Parameter Sweep:**
   - `n_fft=256` (`16.0 ms`, $\Delta f = 62.50\text{ Hz}$) $\rightarrow$ `(129, 101)`
   - `n_fft=400` (`25.0 ms`, $\Delta f = 40.00\text{ Hz}$) $\rightarrow$ `(201, 101)`
   - `n_fft=512` (`32.0 ms`, $\Delta f = 31.25\text{ Hz}$) $\rightarrow$ `(257, 101)`
   - `n_fft=1024` (`64.0 ms`, $\Delta f = 15.62\text{ Hz}$) $\rightarrow$ `(513, 101)`
   - `hop_length=80` (`5.0 ms`) $\rightarrow$ `(201, 201)`; `160` (`10.0 ms`) $\rightarrow$ `(201, 101)`; `320` (`20.0 ms`) $\rightarrow$ `(201, 51)`.
4. **Log-Magnitude & Mel-Spectrogram:**
   - Linear magnitude range `[5.5134e-07, 80.0001]` $\rightarrow$ Log dB range `[-120.00 dB, 38.06 dB]`.
   - `MelSpectrogram(16000, n_fft=400, win_length=400, hop_length=160, n_mels=80)` $\rightarrow$ `torch.Size([1, 80, 101])`, Mel dB range `[-60.00 dB, 38.75 dB]`.

---

## 5. Python Implementation

Excerpt from [`notebooks/03_spectrograms.ipynb`](../../notebooks/03_spectrograms.ipynb) (executed cleanly in `.venv`):

```python
import torch
import torchaudio

# STFT with Hann window
stft_complex = torch.stft(
    waveform_1d,
    n_fft=400,
    hop_length=160,
    win_length=400,
    window=torch.hann_window(400),
    return_complex=True,
)
stft_mag = torch.abs(stft_complex)
log_mag_db = 20.0 * torch.log10(torch.clamp(stft_mag, min=1e-6))

# 80-band Mel-spectrogram
mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=16000, n_fft=400, win_length=400, hop_length=160, n_mels=80
)
mel_spec = mel_transform(waveform_1d.unsqueeze(0))  # (1, 80, 101)
```

---

## 6. Project Connection

- **Acoustic Model Target:** FastSpeech 2 predicts `(80, T_frames)` log Mel-spectrograms rather than raw waveforms or full 513-bin linear spectrograms, dramatically reducing output dimensionality and VRAM usage on our 4 GB RTX 3050.
- **Vocoder Alignment:** HiFi-GAN must be trained with the exact same `sample_rate`, `n_fft`, `win_length`, `hop_length`, and `n_mels` configuration used to extract Mel-spectrograms during preprocessing.

---

## 7. Key Takeaways

- `torch.fft.rfft` returns $\lfloor N/2 \rfloor + 1$ non-negative frequency bins because real signals have conjugate-symmetric spectra.
- `torch.stft` captures time-varying frequencies as `(freq_bins, num_frames)` complex tensors.
- Larger `n_fft` improves frequency resolution ($\Delta f = f_s / n_{\text{fft}}$) at the expense of time resolution; smaller `hop_length` increases frame count.
- Logarithmic (dB) scaling reveals quiet spectral details and matches human loudness perception.
- Mel-spectrograms apply 80 nonlinearly spaced triangular filters to compress linear spectra into a compact representation for speech models.

---

## 8. Knowledge Check

1. Why does `torch.fft.rfft` on a `16,000`-sample real signal return `8,001` bins instead of `16,000`?
2. What is the frequency-bin spacing $\Delta f$ when $f_s = 16{,}000\text{ Hz}$ and `n_fft = 400`?
3. Why do we multiply each STFT frame by a Hann window instead of taking a raw rectangular slice?
4. If you double `hop_length` from `160` to `320`, what happens to the number of time frames?
5. Why do we clamp magnitude with `eps = 1e-6` before computing `20 * torch.log10(...)`?
6. How does a Mel filter bank treat low frequencies (e.g., `200–500 Hz`) compared to high frequencies (e.g., `5,000–7,000 Hz`)?

---

## 9. References

- [PyTorch `torch.fft.rfft` Documentation](https://pytorch.org/docs/stable/generated/torch.fft.rfft.html)
- [PyTorch `torch.stft` Documentation](https://pytorch.org/docs/stable/generated/torch.stft.html)
- [TorchAudio `MelSpectrogram` Documentation](https://pytorch.org/audio/stable/generated/torchaudio.transforms.MelSpectrogram.html)
- [Notebook: `03_spectrograms.ipynb`](../../notebooks/03_spectrograms.ipynb)
