# 03 — Waveforms and Audio Visualization

> **Prerequisites:** [02 — Digital Audio Fundamentals](02_digital_audio_fundamentals.md)  
> **Interactive Notebook:** [`notebooks/01_audio_fundamentals.ipynb`](../../notebooks/01_audio_fundamentals.ipynb)  
> **Verification Status:** All code cells, plots, and synthetic WAV I/O were executed and verified in `.venv`.

---

## 1. Concept

Before feeding speech into an ASR or TTS model, we need to **generate, inspect, plot, and load** audio signals programmatically. A **waveform** is the time-domain view of an audio signal—showing how amplitude varies over discrete sample instants. Visualizing waveforms lets us verify frequency, loudness, clipping, silence, and sampling density before doing any machine learning.

---

## 2. Explanation

### Generating Time Axes: `np.linspace` vs. `np.arange`
To synthesize a digital audio signal of duration $T$ seconds at sampling rate $f_s$, we first compute the integer number of samples $N = \text{int}(f_s \cdot T)$, then create a discrete time vector $t$:
- **`np.linspace(0, duration, num_samples, endpoint=False)`:** Generates *exactly* `num_samples` evenly spaced points from $0$ up to (excluding) `duration`. Excluding the endpoint prevents an extra sample at $t = T$ and keeps $\Delta t = 1/f_s$ exact.
- **`np.arange(num_samples) / fs`:** Generates integers $0, 1, \dots, N-1$ and divides by $f_s$. Avoid `np.arange(0, duration, 1/fs)` because floating-point rounding can occasionally add or drop a sample.

### Frequency, Amplitude, and Visual Oscillations
- **Frequency ($f$):** Higher frequency packs more complete cycles into the same time window ($N_{\text{cycles}} = f \cdot T$).
- **Amplitude ($A$):** Scales the vertical peak height of the wave without changing the spacing of zero-crossings or the oscillation rate.

### Discrete Sampling vs. Continuous Reference
Physical sound pressure is continuous, but a computer stores only discrete snapshots every $\Delta t = 1/f_s$ seconds:
- At `8,000 Hz`, $\Delta t = 0.1250\text{ ms}$
- At `16,000 Hz`, $\Delta t = 0.0625\text{ ms}$
- At `44,100 Hz`, $\Delta t = 0.0227\text{ ms}$

Higher sampling rates capture finer time detail and support higher frequencies (Nyquist limit $f_s / 2$), at the cost of proportionally more samples.

### Audio File I/O (`soundfile` & `torchaudio`)
- Previously, `torchaudio.list_audio_backends()` returned `[]` when no backend library was installed.
- After installing **`soundfile==0.14.0`** in `.venv`, `torchaudio.list_audio_backends()` now reports **`['soundfile']`**.
- Using `soundfile.read(path, always_2d=True)` returns `(audio_array, sample_rate)` where `audio_array` has shape `(num_samples, num_channels)`.

---

## 3. Mathematics

### Discrete-Time Sine Wave
For sample index $n \in \{0, 1, \dots, N-1\}$ at sampling rate $f_s$:

$$t_n = \frac{n}{f_s}, \qquad y[n] = A \sin(2\pi f t_n) = A \sin\!\left(2\pi f \frac{n}{f_s}\right)$$

### Sample Count and Duration
$$N = f_s \cdot T, \qquad T = \frac{N}{f_s}, \qquad \Delta t = \frac{1}{f_s}$$

### Cycles in Window $T$
$$N_{\text{cycles}} = f \cdot T$$

---

## 4. Examples (Verified in `notebooks/01_audio_fundamentals.ipynb`)

1. **Sine Waves at $f_s = 16{,}000\text{ Hz}$, $T = 0.05\text{ s}$ ($800$ samples):**
   - `100 Hz` $\rightarrow$ $5.0$ cycles in $0.05\text{ s}$ (`shape=(800,)`, min `-1.000`, max `1.000`)
   - `440 Hz` $\rightarrow$ $22.0$ cycles in $0.05\text{ s}$ (`shape=(800,)`, min `-1.000`, max `1.000`)
   - `1000 Hz` $\rightarrow$ $50.0$ cycles in $0.05\text{ s}$ (`shape=(800,)`, min `-1.000`, max `1.000`)
2. **Sampling Rate Comparison for `440 Hz` over $0.05\text{ s}$:**
   - `8,000 Hz` $\rightarrow$ `400` samples ($\Delta t = 0.1250\text{ ms}$)
   - `16,000 Hz` $\rightarrow$ `800` samples ($\Delta t = 0.0625\text{ ms}$)
   - `44,100 Hz` $\rightarrow$ `2,205` samples ($\Delta t = 0.0227\text{ ms}$)
3. **Synthetic WAV File Verification (`data/processed/synthetic_test_tone.wav`):**
   - Created a **synthetic** 1.0-second two-tone signal (`440 Hz` + `880 Hz`, *not human speech*) saved as `PCM_16` mono WAV.
   - Loaded back via `soundfile.read()`:
     - Sampling rate: `16,000 Hz`
     - Number of samples: `16,000`
     - Duration: `1.000 seconds`
     - Number of channels: `1`
     - Amplitude range: `[-0.6936, +0.6936]`

---

## 5. Python Implementation

Excerpt from [`notebooks/01_audio_fundamentals.ipynb`](../../notebooks/01_audio_fundamentals.ipynb) (executed cleanly in `.venv`):

```python
import numpy as np
import soundfile as sf

# 1. Generate synthetic sine wave
fs = 16000
duration = 0.05
num_samples = int(fs * duration)
t = np.linspace(0, duration, num_samples, endpoint=False)
wave_440 = 1.0 * np.sin(2 * np.pi * 440 * t)

# 2. Load a WAV file and compute duration
audio, sr = sf.read("../data/processed/synthetic_test_tone.wav", always_2d=True)
n_samples, n_channels = audio.shape
duration_sec = n_samples / sr
```

---

## 6. Project Connection

- **Sanity-Checking Datasets:** When we later inspect IISc SYSPIN Bhojpuri recordings, waveform inspection will immediately reveal clipping ($\pm 1.0$ flat tops), DC offset, long leading/trailing silences, or unexpected sample rates.
- **Audio Backend Ready:** Installing `soundfile` enabled both `soundfile` I/O and `torchaudio`'s `'soundfile'` backend in `.venv`, unblocking future preprocessing scripts.

---

## 7. Key Takeaways

- Use `np.linspace(0, duration, int(fs * duration), endpoint=False)` to avoid off-by-one sample counts.
- Frequency controls cycles per second; amplitude controls vertical peak scale.
- Computers store discrete samples spaced by $\Delta t = 1 / f_s$, not continuous curves.
- `soundfile.read(..., always_2d=True)` consistently returns `(num_samples, num_channels)` and `sample_rate`.
- Always verify audio I/O backends empirically rather than assuming they are active.

---

## 8. Knowledge Check

1. Why do we pass `endpoint=False` to `np.linspace(0, duration, num_samples, endpoint=False)` when building a time vector?
2. How many cycles does a `440 Hz` sine wave complete in `0.05` seconds?
3. If you double the amplitude of a sine wave from `0.4` to `0.8`, what happens to the locations of its zero-crossings?
4. At `44,100 Hz`, what is the time step $\Delta t$ (in milliseconds) between two consecutive samples?
5. Why did `torchaudio.list_audio_backends()` change from `[]` to `['soundfile']` after installing `soundfile`?
6. Given an audio array of shape `(48000, 1)` loaded at `16,000 Hz`, what is its duration and channel count?

---

## 9. References

- [NumPy `linspace` Documentation](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html)
- [Matplotlib Pyplot Tutorial](https://matplotlib.org/stable/tutorials/pyplot.html)
- [Python `soundfile` Documentation](https://python-soundfile.readthedocs.io/)
- [Notebook: `01_audio_fundamentals.ipynb`](../../notebooks/01_audio_fundamentals.ipynb)
