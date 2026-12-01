"""Milestone 0.1 First Training Experiment on NVIDIA RTX 3050.

Validates:
- Explicit CUDA device assignment and assertion
- Parameter initialization on GPU VRAM
- Forward pass, Loss calculation, Autograd backward pass, and Optimizer step
- Device memory allocation tracking (initial vs peak vs post-cleanup)
- Verification that weights converge to the expected target function (y = 2x)
- Strict failure if executed on CPU (no silent fallback policy)
"""

import sys
import time

def main():
    print("=" * 70)
    print("Bhojpuri Voice AI — First CUDA Training Experiment")
    print("=" * 70)

    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
    except ImportError as e:
        print(f"[FAIL] Missing dependency: {e}")
        sys.exit(1)

    # 1. Enforce No Silent Fallback Policy
    if not torch.cuda.is_available():
        raise RuntimeError(
            "[POLICY VIOLATION] CUDA is NOT available! Experiments must never "
            "silently fall back to CPU."
        )

    device = torch.device("cuda:0")
    dev_name = torch.cuda.get_device_name(device)
    print(f"\n[1] Hardware Device Selected:")
    print(f"  Target Device:         {device}")
    print(f"  GPU Name:              {dev_name}")

    free_mem_init, total_mem = torch.cuda.mem_get_info(device)
    print(f"  Available VRAM:        {free_mem_init / (1024**2):.1f} MiB / {total_mem / (1024**2):.1f} MiB")

    # 2. Synthetic Dataset (Learning y = 2x)
    print(f"\n[2] Training Data (Target: y = 2x):")
    x_train = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]], device=device, dtype=torch.float32)
    y_train = torch.tensor([[2.0], [4.0], [6.0], [8.0], [10.0]], device=device, dtype=torch.float32)

    # Assert tensor residency on CUDA
    assert x_train.device.type == "cuda", f"x_train device {x_train.device} is not CUDA!"
    assert y_train.device.type == "cuda", f"y_train device {y_train.device} is not CUDA!"
    print(f"  x_train device:        {x_train.device} (verified)")
    print(f"  y_train device:        {y_train.device} (verified)")

    # 3. Model Definition & Device Placement
    print(f"\n[3] Model Definition & Initial Parameters:")
    model = nn.Linear(in_features=1, out_features=1, bias=True).to(device)

    # Assert model weights are residing in VRAM
    for name, param in model.named_parameters():
        assert param.device.type == "cuda", f"Parameter {name} is on {param.device}, not CUDA!"
        print(f"  Parameter '{name}': shape={list(param.shape)}, device={param.device}, initial_val={param.data.squeeze().item():.4f}")

    # 4. Optimization Setup
    learning_rate = 0.02
    epochs = 400
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    print(f"\n[4] Training Loop ({epochs} epochs, lr={learning_rate}):")
    torch.cuda.reset_peak_memory_stats(device)
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        # Forward pass
        predictions = model(x_train)

        # Loss calculation
        loss = criterion(predictions, y_train)

        # Clear previous gradients
        optimizer.zero_grad()

        # Backward pass (Autograd gradient calculation)
        loss.backward()

        # Optimizer parameter update
        optimizer.step()

        if epoch == 1 or epoch % 100 == 0 or epoch == epochs:
            w_val = model.weight.data.item()
            b_val = model.bias.data.item()
            curr_alloc = torch.cuda.memory_allocated(device) / 1024
            print(f"  Epoch [{epoch:3d}/{epochs}] | Loss: {loss.item():.6e} | Weight: {w_val:.5f} (target: 2.0) | Bias: {b_val:.5f} (target: 0.0) | VRAM: {curr_alloc:.1f} KiB")

    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start_time) * 1000

    # 5. Verification of Learning Results
    final_w = model.weight.data.item()
    final_b = model.bias.data.item()
    final_loss = loss.item()
    peak_vram_kb = torch.cuda.max_memory_allocated(device) / 1024

    print(f"\n[5] Training Results & Metrics:")
    print(f"  Total Duration:        {elapsed_ms:.2f} ms")
    print(f"  Final Loss:            {final_loss:.6e}")
    print(f"  Learned Weight:        {final_w:.5f} (Error: {abs(final_w - 2.0):.5f})")
    print(f"  Learned Bias:          {final_b:.5f} (Error: {abs(final_b - 0.0):.5f})")
    print(f"  Peak VRAM Used:        {peak_vram_kb:.1f} KiB")

    # Evaluation on unseen test inputs
    x_test = torch.tensor([[6.0], [10.0], [25.0]], device=device, dtype=torch.float32)
    with torch.no_grad():
        y_pred = model(x_test)

    print(f"\n[6] Inference on Unseen Test Points:")
    for x_val, pred_val in zip(x_test.squeeze().tolist(), y_pred.squeeze().tolist()):
        expected = 2.0 * x_val
        print(f"  Input: {x_val:4.1f} | Expected: {expected:5.1f} | Predicted: {pred_val:5.2f} | Absolute Error: {abs(pred_val - expected):.4f}")

    # Convergence assertion
    assert abs(final_w - 2.0) < 0.05, f"Weight failed to converge: {final_w}"
    assert abs(final_b - 0.0) < 0.10, f"Bias failed to converge: {final_b}"
    assert final_loss < 1e-2, f"Final loss too high: {final_loss}"

    print("\n" + "=" * 70)
    print("SUCCESS: Model converged and verified on NVIDIA RTX 3050.")
    print("=" * 70)

if __name__ == "__main__":
    main()
