# Experiment 002 — First CUDA Training Experiment ($y = 2x$)

- **Date:** 2026-11-26
- **Script:** [`scripts/first_training_experiment.py`](../../scripts/first_training_experiment.py)
- **Hardware:** `cuda:0` — NVIDIA GeForce RTX 3050 Laptop GPU (3305.7 MiB free / 4095.5 MiB total)
- **Status:** **PASSED** (Converged on GPU without CPU fallback)

---

## 1. Purpose

Validate a complete end-to-end PyTorch training loop on the RTX 3050 GPU—including strict CUDA device enforcement, `nn.Linear(1, 1)` parameter placement in VRAM, MSE loss calculation, Autograd backpropagation, SGD updates, and inference with `torch.no_grad()`—using the synthetic linear relationship $y = 2x$.

---

## 2. Configuration

- **Target Function:** $y = 2x$
- **Training Data:** $x_{\text{train}} = [[1.0], [2.0], [3.0], [4.0], [5.0]]$, $y_{\text{train}} = [[2.0], [4.0], [6.0], [8.0], [10.0]]$ (placed on `cuda:0`, `float32`)
- **Model:** `torch.nn.Linear(in_features=1, out_features=1, bias=True)` moved to `cuda:0`
- **Loss Function:** `torch.nn.MSELoss()`
- **Optimizer:** `torch.optim.SGD(model.parameters(), lr=0.02)`
- **Epochs:** `400`
- **No-Silent-Fallback Policy:** Raises `RuntimeError` if `torch.cuda.is_available()` is `False`; asserts `device.type == "cuda"` on data and parameters.

---

## 3. Command Executed

```powershell
.\.venv\Scripts\python.exe scripts\first_training_experiment.py
```

---

## 4. Observed Terminal Output

```text
======================================================================
Bhojpuri Voice AI — First CUDA Training Experiment
======================================================================

[1] Hardware Device Selected:
  Target Device:         cuda:0
  GPU Name:              NVIDIA GeForce RTX 3050 Laptop GPU
  Available VRAM:        3305.7 MiB / 4095.5 MiB

[2] Training Data (Target: y = 2x):
  x_train device:        cuda:0 (verified)
  y_train device:        cuda:0 (verified)

[3] Model Definition & Initial Parameters:
  Parameter 'weight': shape=[1, 1], device=cuda:0, initial_val=-0.2161
  Parameter 'bias': shape=[1], device=cuda:0, initial_val=0.0503

[4] Training Loop (400 epochs, lr=0.02):
  Epoch [  1/400] | Loss: 5.335530e+01 | Weight: 0.75295 (target: 2.0) | Bias: 0.31422 (target: 0.0) | VRAM: 16644.0 KiB
  Epoch [100/400] | Loss: 1.807065e-02 | Weight: 1.91332 (target: 2.0) | Bias: 0.31296 (target: 0.0) | VRAM: 16644.0 KiB
  Epoch [200/400] | Loss: 4.652065e-03 | Weight: 1.95602 (target: 2.0) | Bias: 0.15879 (target: 0.0) | VRAM: 16644.0 KiB
  Epoch [300/400] | Loss: 1.197623e-03 | Weight: 1.97768 (target: 2.0) | Bias: 0.08057 (target: 0.0) | VRAM: 16644.0 KiB
  Epoch [400/400] | Loss: 3.083098e-04 | Weight: 1.98868 (target: 2.0) | Bias: 0.04088 (target: 0.0) | VRAM: 16644.0 KiB

[5] Training Results & Metrics:
  Total Duration:        1038.01 ms
  Final Loss:            3.083098e-04
  Learned Weight:        1.98868 (Error: 0.01132)
  Learned Bias:          0.04088 (Error: 0.04088)
  Peak VRAM Used:        16645.0 KiB

[6] Inference on Unseen Test Points:
  Input:  6.0 | Expected:  12.0 | Predicted: 11.97 | Absolute Error: 0.0271
  Input: 10.0 | Expected:  20.0 | Predicted: 19.93 | Absolute Error: 0.0723
  Input: 25.0 | Expected:  50.0 | Predicted: 49.76 | Absolute Error: 0.2422

======================================================================
SUCCESS: Model converged and verified on NVIDIA RTX 3050.
======================================================================
```

---

## 5. Observations & Limitations

### Loss & Parameter Convergence
- Initial random parameters (`weight = -0.2161`, `bias = 0.0503`) produced an initial MSE loss of `53.3553`.
- Over 400 epochs of SGD (`lr = 0.02`), loss decreased monotonically by over five orders of magnitude to **`3.083098e-04`**.
- Final parameters (`weight = 1.98868`, `bias = 0.04088`) closely approached the true relationship ($w = 2.0, b = 0.0$).
- Total training duration was `1038.01 ms` with peak allocated VRAM of `16645.0 KiB` (~16.25 MiB, including PyTorch CUDA context overhead).

### Important Limitation: Extrapolation vs. Held-Out Validation
- The model was trained on $x \in [1.0, 5.0]$ and evaluated on $x \in \{6.0, 10.0, 25.0\}$.
- Because $\{6.0, 10.0, 25.0\}$ lie **outside** the training domain $[1.0, 5.0]$ on a noiseless synthetic formula, this check demonstrated **extrapolation** of a simple linear equation—it is **not** a proper held-out validation or test evaluation.
- In real speech modeling (Bhojpuri ASR and TTS), there is no exact noiseless formula; we must evaluate on a proper held-out validation/test split of real audio utterances (e.g., unseen speakers or unseen Bhojpuri sentences) to measure genuine generalization.

---

## 6. Conclusions

- The full PyTorch training cycle (`forward` $\rightarrow$ `MSELoss` $\rightarrow$ `zero_grad` $\rightarrow$ `backward` $\rightarrow$ `step`) is verified end-to-end on `cuda:0`.
- Related learning notes: [01 — Deep Learning Fundamentals](../learning/01_deep_learning_fundamentals.md).
