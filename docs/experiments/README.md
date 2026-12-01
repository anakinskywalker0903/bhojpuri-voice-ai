# Bhojpuri Voice AI — Experiment Logs

This directory records every practical experiment executed on the local hardware (`NVIDIA GeForce RTX 3050 Laptop GPU`, 4 GB VRAM, `AMD Ryzen 7 6800H`, Windows 11).

Each experiment log documents:
- Exact commands and script paths
- Environment and dependency versions
- Full observed terminal output (never fabricated)
- Memory usage and timing observations
- Limitations and next steps

---

## Experiment Index

| ID | Experiment | Script | Hardware / Device | Status |
| :--- | :--- | :--- | :--- | :--- |
| **001** | [PyTorch & CUDA Verification Test](001_pytorch_cuda_test.md) | [`scripts/verify_torch_cuda.py`](../../scripts/verify_torch_cuda.py) | `cuda:0` (RTX 3050 Laptop GPU) | **Passed** |
| **002** | [First CUDA Training Experiment ($y = 2x$)](002_first_training_experiment.md) | [`scripts/first_training_experiment.py`](../../scripts/first_training_experiment.py) | `cuda:0` (RTX 3050 Laptop GPU) | **Passed** |

---

## Related Links

- [Learning Handbook](../learning/README.md)
- [Hardware Audit & 4 GB VRAM Strategy](../hardware.md)
- [Progress Tracker](../progress.md)
