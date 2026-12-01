# 02 — Digital Audio Fundamentals

> **Prerequisites:** [01 — Deep Learning Fundamentals](01_deep_learning_fundamentals.md)  
> **Next Topic:** Waveforms and Audio Visualization (`notebooks/01_audio_fundamentals.ipynb` — upcoming)  
> **Verification Note:** This document covers **theoretical foundations**. Audio file loading, plotting, and resampling in Python have **not** been executed yet.

---

## 1. Concept

When someone speaks *"रउआ कइसन बानी?"*, sound travels through the air as continuous pressure waves. A computer cannot process continuous air pressure directly—it must convert those vibrations into discrete numbers using an **Analog-to-Digital Converter (ADC)** through **sampling** and **quantization**. Understanding digital audio fundamentals ensures we choose the right sampling rates, bit depths, and tensor formats for Bhojpuri ASR and TTS.

---

## 2. Explanation

### Sound, Voice Production, and Microphones
- **Sound as Mechanical Pressure Variations:** Sound is a longitudinal mechanical wave of alternating compressions (high pressure) and rarefactions (low pressure) traveling through a medium such as air.
- **Human Voice Production:** Air pushed from the lungs vibrates the vocal folds (creating a fundamental pitch and harmonics), which is then shaped by the vocal tract (pharynx, tongue, lips, nasal cavity) into recognizable speech sounds (vowels and consonants).
- **Microphone Operation:** A transducer that converts physical air-pressure variations into a continuous **analog electrical voltage** proportional to pressure over time.

### Waveform Properties
- **Waveform:** A plot of signal amplitude (pressure or voltage) as a function of time.
- **Amplitude ($A$):** The magnitude of pressure/voltage displacement from equilibrium (perceived roughly as loudness).
- **Frequency ($f$):** Number of complete oscillation cycles per second, measured in **Hertz (Hz)**.
  - **Pitch:** The human perceptual correlate of fundamental frequency ($F_0$). Typical adult speech $F_0$ ranges roughly from `85–180 Hz` (male) and `165–255 Hz` (female), while vocal tract resonances (formants) and fricatives extend up to `8,000+ Hz`.
- **Wavelength ($\lambda$):** The physical distance between two consecutive wave crests in a medium.

### Analog-to-Digital Conversion (ADC): Sampling & Quantization
To store an analog voltage in computer memory, an **ADC** performs two distinct discretization steps:
1. **Sampling (Discretizing Time):** Measures the signal amplitude at regular time intervals.
   - **Sampling Rate ($f_s$):** Number of samples captured per second (Hz). Common speech rates: `16,000 Hz` (16 kHz, standard for ASR) and `22,050 Hz` or `24,000 Hz` or `48,000 Hz` (TTS / studio audio).
2. **Quantization (Discretizing Amplitude):** Rounds each continuous sample to the nearest level on a finite integer grid.
   - **Bit Depth ($b$):** Number of bits used to represent each sample (e.g., `16-bit`, `24-bit`). Higher bit depth reduces **quantization noise** and increases dynamic range.

### Nyquist-Shannon Sampling Theorem & Aliasing
- **Nyquist-Shannon Sampling Theorem:** To capture and reconstruct a signal containing frequencies up to $f_{\max}$ without loss of information, the sampling rate $f_s$ must be strictly greater than twice the highest frequency:
  $$f_s > 2 f_{\max}$$
- **Nyquist Frequency ($f_N = f_s / 2$):** The highest frequency that can be unambiguously represented at sampling rate $f_s$.
- **Aliasing:** If frequencies above $f_s / 2$ are present during sampling, they "fold back" into lower frequencies and appear as audible distortion.
- **Anti-Aliasing Filter:** An analog low-pass filter applied *before* the ADC (or a digital low-pass filter before downsampling) that attenuates frequencies above $f_s / 2$ to prevent aliasing.

### PCM, Channels, WAV Files, and Audio Tensors
- **PCM (Pulse-Code Modulation):** The standard uncompressed digital representation of an analog signal, storing raw quantized samples sequentially in time (e.g., `16-bit signed integer PCM`, ranging from $-32{,}768$ to $+32{,}767$).
- **Mono vs. Stereo:**
  - **Mono (1 channel):** Single microphone / single waveform stream. Standard for speech recognition and single-speaker TTS.
  - **Stereo (2 channels):** Left and right channels (doubles storage size).
- **WAV (`.wav`) Files:** A lossless container format (RIFF) typically storing uncompressed PCM audio along with a small header (44 bytes for standard PCM WAV) specifying sampling rate, bit depth, and channel count.
- **Audio Tensor Representation:** In PyTorch, normalized floating-point audio is typically represented as a tensor of shape `(channels, num_samples)` (or `(num_samples,)` for 1D mono) with values scaled to $[-1.0, +1.0]$ in `float32`.

---

## 3. Mathematics

### Frequency, Period, and Wavelength
$$f = \frac{1}{T}, \qquad \lambda = \frac{v}{f}$$

Where $T$ is the period (seconds), $v \approx 343\text{ m/s}$ is the speed of sound in air at $20^\circ\text{C}$, and $\lambda$ is wavelength (meters).

### Nyquist Frequency
$$f_N = \frac{f_s}{2}$$

### Quantization Levels (Signed $b$-bit PCM)
$$\text{Levels} = 2^b, \qquad \text{Range} = [-2^{b-1},\; 2^{b-1} - 1]$$

For `16-bit` signed PCM ($b = 16$): $2^{16} = 65{,}536$ levels, from $-32{,}768$ to $+32{,}767$.

### Audio Storage Size Calculation (Uncompressed PCM)
$$\text{Size (bytes)} = f_s \times T_{\text{sec}} \times \frac{b}{8} \times C$$

Where $f_s$ = sampling rate (Hz), $T_{\text{sec}}$ = duration (seconds), $b$ = bit depth, and $C$ = number of channels.

---

## 4. Examples

1. **Nyquist Limit at 16 kHz vs. 22.05 kHz:**
   - At $f_s = 16{,}000\text{ Hz}$ (typical ASR), $f_N = 8{,}000\text{ Hz}$. Sufficient for intelligibility, as most speech formants are below 8 kHz.
   - At $f_s = 22{,}050\text{ Hz}$ (typical FastSpeech 2 / HiFi-GAN TTS), $f_N = 11{,}025\text{ Hz}$, preserving crispness in sibilants (`स`, `श`) and aspirated consonants (`ख`, `भ`, `ढ़`).
2. **Storage Calculation for 1 Hour of Mono Speech:**
   - Suppose we have 1 hour ($3{,}600\text{ s}$) of mono ($C = 1$), 16-bit ($2\text{ bytes/sample}$) WAV audio at $f_s = 22{,}050\text{ Hz}$:
     $$\text{Size} = 22{,}050 \times 3{,}600 \times 2 \times 1 = 158{,}760{,}000\text{ bytes} \approx 151.4\text{ MiB}$$
   - For a 20-hour corpus at 48 kHz, 16-bit mono:
     $$\text{Size} = 48{,}000 \times (20 \times 3{,}600) \times 2 = 6{,}912{,}000{,}000\text{ bytes} \approx 6.44\text{ GiB}$$
     This easily fits on our D: drive (~164.5 GB free).
3. **Audio Tensor Shape:**
   - A 2-second mono recording at $16{,}000\text{ Hz}$ has $2 \times 16{,}000 = 32{,}000$ samples, forming a 1D tensor of shape `(32000,)` or a 2D mono tensor of shape `(1, 32000)`.

---

## 5. Python Implementation (Illustrative — Not Yet Executed)

> [!NOTE]
> The snippet below illustrates how a digital waveform is represented as a PyTorch tensor. Actual audio loading, plotting, and `torchaudio` backend verification will be implemented and tested in the next module (**Waveforms and Visualization**).

```python
import torch

# Illustrative: 2 seconds of mono audio at 16,000 Hz
sample_rate = 16000
duration_sec = 2.0
num_samples = int(sample_rate * duration_sec)  # 32,000 samples

# Simulated normalized float32 audio tensor in [-1.0, 1.0]
waveform = torch.zeros((1, num_samples), dtype=torch.float32)
print("Shape:", waveform.shape)  # torch.Size([1, 32000])
print("Dtype:", waveform.dtype)  # torch.float32
```

---

## 6. Project Connection

- **ASR vs. TTS Sampling Rates:** Bhojpuri ASR models (e.g., Whisper) typically expect `16 kHz` mono audio, whereas neural TTS acoustic models and vocoders (FastSpeech 2 + HiFi-GAN) commonly operate at `22.05 kHz` or `24 kHz` for natural voice fidelity.
- **Preserving Western Bihar Phonetics:** Flapped retroflexes (`ड़`, `ढ़`) and subtle vowel-length contrasts require clean, unclipped recordings without aliasing artifacts when downsampling from studio rates (e.g., 48 kHz $\rightarrow$ 22.05 kHz).
- **4 GB VRAM Planning:** Knowing exact sample counts lets us calculate tensor sizes before loading batches onto the RTX 3050.

---

## 7. Key Takeaways

- Sound is a continuous mechanical pressure wave; microphones convert it to analog voltage, and ADCs convert it to discrete numbers via **sampling** and **quantization**.
- **Sampling rate ($f_s$)** sets time resolution; **Nyquist frequency ($f_s / 2$)** is the maximum representable frequency without **aliasing**.
- **Bit depth ($b$)** sets amplitude precision (16-bit PCM = $65{,}536$ levels).
- **WAV** is an uncompressed container storing **PCM** samples; PyTorch represents audio as `float32` tensors normalized to $[-1.0, 1.0]$.
- Uncompressed audio size grows linearly with $f_s \times T_{\text{sec}} \times (b/8) \times C$.

---

## 8. Knowledge Check

1. What are the two discretization steps performed by an Analog-to-Digital Converter (ADC)?
2. According to the Nyquist-Shannon sampling theorem, what is the highest frequency that can be accurately captured at a sampling rate of `22,050 Hz`?
3. What is **aliasing**, and how does an anti-aliasing filter prevent it?
4. Why does `16-bit` signed PCM have a range of $-32{,}768$ to $+32{,}767$?
5. Calculate the uncompressed file size (in MiB) of a 10-minute mono WAV recording at `16,000 Hz` and `16-bit` depth.
6. What is the difference between **PCM** and a **WAV** file?
7. What tensor shape would a 3-second **stereo** audio clip at `24,000 Hz` have in PyTorch `(channels, samples)` format?

---

## 9. References

- [Nyquist–Shannon Sampling Theorem (Wikipedia)](https://en.wikipedia.org/wiki/Nyquist%E2%80%93Shannon_sampling_theorem)
- [Pulse-Code Modulation (PCM)](https://en.wikipedia.org/wiki/Pulse-code_modulation)
- [TorchAudio Documentation](https://pytorch.org/audio/stable/index.html)
- [Project Architecture](../architecture.md)
