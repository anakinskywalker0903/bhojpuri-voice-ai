# 01 — Deep Learning Fundamentals

> **Prerequisites:** [00 — Environment and PyTorch](00_environment_and_pytorch.md)  
> **Practical Reference:** [Experiment 002: First Training Experiment](../experiments/002_first_training_experiment.md)  
> **Code Reference:** [`scripts/first_training_experiment.py`](../../scripts/first_training_experiment.py)

---

## 1. Concept

Neural networks do not understand text or sound directly; they learn mathematical transformations over numbers. This module explains **tensors**, **layers**, **weights and biases**, **forward propagation**, **loss functions (MSE)**, **gradients**, **Autograd**, **backpropagation**, **optimizers (SGD)**, **epochs**, **training vs. inference**, and **generalization vs. overfitting**—grounded in our first verified PyTorch training experiment ($y = 2x$ on `cuda:0`).

---

## 2. Explanation

### Tensors, Shapes, and Devices
- **Tensor:** A multidimensional numerical array, generalizing scalars (0D), vectors (1D), and matrices (2D) to $N$ dimensions.
- **Shape (`.shape`):** A tuple describing the size of each dimension. For example, `x_train` in our experiment has shape `(5, 1)` — 5 examples, each with 1 feature.
- **Data Type (`.dtype`):** Numerical precision (e.g., `torch.float32`, 32 bits per number).
- **Device (`.device`):** Where the tensor's memory buffer resides (`cpu` or `cuda:0`). Operations require all participating tensors to live on the **same device**.

### Neural Network Layers, Weights, and Biases
- **Layer (`torch.nn.Linear(1, 1)`):** A building block that transforms input tensors into output tensors. A linear layer has learnable parameters:
  - **Weight ($w$):** Scales the input (determines slope/importance).
  - **Bias ($b$):** Shifts the output (an offset independent of the input).
- In `scripts/first_training_experiment.py`, PyTorch randomly initialized `weight = -0.2161` and `bias = 0.0503` on `cuda:0`.

### Forward Propagation and Loss Functions (MSE)
- **Forward Propagation:** Passing input data $x$ through the model layers to produce a prediction $\hat{y}$.
- **Loss Function:** A mathematical score measuring how wrong the model's predictions are compared to the true targets $y$.
- **Mean Squared Error (MSE):** Averages the squared differences between predictions and targets across all $N$ examples. Squaring penalizes large errors more heavily and keeps the error non-negative.

### Gradients, Autograd, and Backpropagation
- **Gradient:** The derivative (slope) of the loss with respect to a parameter ($\frac{\partial L}{\partial w}$ and $\frac{\partial L}{\partial b}$). It tells us which direction to adjust each parameter to reduce the loss, and how steep that slope is.
- **Autograd:** PyTorch's automatic differentiation engine. When tensors have `requires_grad=True` (all `nn.Parameter` weights and biases do by default), PyTorch records operations in a dynamic computation graph during the forward pass.
- **Backpropagation (`loss.backward()`):** Traverses the computation graph backward from the loss using the chain rule of calculus to compute gradients and store them in `param.grad`. Note: `loss.backward()` *computes* gradients; it does **not** update weights.

### Optimizers, SGD, Learning Rate, and Epochs
- **Optimizer (`torch.optim.SGD`):** Uses the computed gradients to update parameters. **Stochastic Gradient Descent (SGD)** steps each parameter in the opposite direction of its gradient.
- **Learning Rate ($\eta$):** A small multiplier controlling step size (e.g., `lr = 0.02` in our experiment). Too large causes instability/divergence; too small makes learning slow.
- **Zeroing Gradients (`optimizer.zero_grad()`):** PyTorch *accumulates* gradients by default across `.backward()` calls. Calling `zero_grad()` clears old gradients before each new step.
- **Epoch:** One complete pass through the entire training dataset (we ran `400` epochs).

### Training vs. Inference
- **Training Mode:** Builds the Autograd computation graph, tracks gradients, and updates weights (`loss.backward()`, `optimizer.step()`).
- **Inference Mode:** Evaluates a trained model on new inputs without updating weights. Using `with torch.no_grad():` disables gradient tracking, saving VRAM and compute. (For larger models with Dropout or BatchNorm, `model.eval()` and `model.train()` also toggle layer behavior.)

### Training, Validation, and Test Datasets; Generalization and Overfitting
- **Training Set:** Data the model learns from (updates weights on).
- **Validation Set:** Held-out data used during development to tune hyperparameters (like learning rate) and monitor for overfitting without touching the final test set.
- **Test Set:** Completely unseen data drawn from the target distribution used to measure final performance.
- **Generalization:** The model's ability to make accurate predictions on unseen data, not just memorize training examples.
- **Overfitting:** When a model memorizes noise or quirks of the training set and performs poorly on new data.
- **Extrapolation vs. Held-Out Validation:** In Experiment 002, we trained on $x \in \{1, 2, 3, 4, 5\}$ and checked predictions on $\{6.0, 10.0, 25.0\}$. Because these points lie outside the training range on a noiseless synthetic line, that check demonstrated **extrapolation** of a learned linear rule—not a proper held-out validation test on real-world data.

---

## 3. Mathematics

### Linear Layer Forward Pass
$$\hat{y} = w x + b$$

### Mean Squared Error (MSE) Loss
For $N$ training examples $(x_i, y_i)$:

$$L = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2 = \frac{1}{N} \sum_{i=1}^{N} (w x_i + b - y_i)^2$$

### Gradients via Chain Rule
$$\frac{\partial L}{\partial w} = \frac{2}{N} \sum_{i=1}^{N} (w x_i + b - y_i) x_i, \qquad \frac{\partial L}{\partial b} = \frac{2}{N} \sum_{i=1}^{N} (w x_i + b - y_i)$$

### SGD Parameter Update Rule
With learning rate $\eta$:

$$w_{\text{new}} = w_{\text{old}} - \eta \frac{\partial L}{\partial w}, \qquad b_{\text{new}} = b_{\text{old}} - \eta \frac{\partial L}{\partial b}$$

---

## 4. Examples

### Worked Example from Experiment 002 (`y = 2x`)
- **Dataset:** $x_{\text{train}} = [1, 2, 3, 4, 5]^T$, $y_{\text{train}} = [2, 4, 6, 8, 10]^T$
- **Initial State (random initialization on `cuda:0`):** $w = -0.2161$, $b = 0.0503$, initial MSE loss $= 53.3553$.
- **After 100 epochs ($\eta = 0.02$):** $w = 1.91332$, $b = 0.31296$, loss $= 1.807 \times 10^{-2}$.
- **After 400 epochs:** $w = 1.98868$ (target $2.0$), $b = 0.04088$ (target $0.0$), final loss $= 3.083 \times 10^{-4}$.
- **Extrapolation Check (`torch.no_grad()`):**
  - $x = 6.0 \rightarrow \hat{y} = 11.97$ (expected $12.0$, error $0.0271$)
  - $x = 10.0 \rightarrow \hat{y} = 19.93$ (expected $20.0$, error $0.0723$)
  - $x = 25.0 \rightarrow \hat{y} = 49.76$ (expected $50.0$, error $0.2422$)

Notice how the small residual bias ($+0.04088$) and weight error ($-0.01132$) compound slightly as $x$ grows further from the training range $[1, 5]$.

---

## 5. Python Implementation

Core training loop from [`scripts/first_training_experiment.py`](../../scripts/first_training_experiment.py) (verified on `cuda:0`):

```python
import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device("cuda:0")
x_train = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]], device=device)
y_train = torch.tensor([[2.0], [4.0], [6.0], [8.0], [10.0]], device=device)

model = nn.Linear(in_features=1, out_features=1, bias=True).to(device)
optimizer = optim.SGD(model.parameters(), lr=0.02)
criterion = nn.MSELoss()

for epoch in range(1, 401):
    predictions = model(x_train)          # 1. Forward pass
    loss = criterion(predictions, y_train) # 2. Loss calculation
    optimizer.zero_grad()                  # 3. Clear old gradients
    loss.backward()                        # 4. Backpropagation (Autograd)
    optimizer.step()                       # 5. Update weights & bias

# Inference without gradient tracking
x_test = torch.tensor([[6.0], [10.0], [25.0]], device=device)
with torch.no_grad():
    y_pred = model(x_test)
```

---

## 6. Project Connection

- **Same Core Loop for Bhojpuri TTS:** Whether training a 2-parameter linear model or a multi-million-parameter FastSpeech 2 acoustic model, the PyTorch loop is identical: *Forward pass $\rightarrow$ Loss $\rightarrow$ `zero_grad()` $\rightarrow$ `backward()` $\rightarrow$ `step()`*.
- **Dialect Generalization:** When training Bhojpuri ASR/TTS, we must split speakers/utterances cleanly into training, validation, and test sets so we measure genuine dialect generalization rather than memorization of specific sentences.
- **Inference Efficiency:** Wrapping speech synthesis in `with torch.no_grad():` avoids storing activation graphs in our 4 GB VRAM during live voice generation.

---

## 7. Key Takeaways

- Tensors are multidimensional arrays bound to a `shape`, `dtype`, and `device`.
- A linear layer computes $\hat{y} = Wx + b$ using learnable weights and biases.
- `loss.backward()` computes gradients via Autograd; `optimizer.step()` updates parameters.
- Always call `optimizer.zero_grad()` before `loss.backward()` unless intentionally accumulating gradients.
- Use `torch.no_grad()` during inference to reduce memory usage.
- Testing on values outside the training range of a synthetic formula tests **extrapolation**, not real-world held-out validation.

---

## 8. Knowledge Check

1. What happens if `x_train` is on `cpu` and `model` is on `cuda:0` during `model(x_train)`?
2. Why do we call `optimizer.zero_grad()` before `loss.backward()` in each epoch?
3. What is the difference between `loss.backward()` and `optimizer.step()`?
4. In Experiment 002, why did the absolute error grow from `0.0271` at $x=6.0$ to `0.2422` at $x=25.0$?
5. Why does `with torch.no_grad():` save VRAM during inference?
6. Why was testing $x \in \{6.0, 10.0, 25.0\}$ in Experiment 002 an *extrapolation* check rather than a proper held-out validation test?
7. What could happen if we set the SGD learning rate $\eta$ to `10.0` instead of `0.02`?

---

## 9. References

- [PyTorch Autograd Mechanics](https://pytorch.org/docs/stable/notes/autograd.html)
- [PyTorch `torch.nn.Linear`](https://pytorch.org/docs/stable/generated/torch.nn.Linear.html)
- [PyTorch `torch.optim.SGD`](https://pytorch.org/docs/stable/generated/torch.optim.SGD.html)
- [Experiment 002 Log](../experiments/002_first_training_experiment.md)
