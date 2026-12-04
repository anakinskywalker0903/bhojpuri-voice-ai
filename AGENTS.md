# AGENTS.md — Bhojpuri Voice AI Project Rules

This file defines the engineering, research, documentation, and Git workflow rules for AI agents and contributors working in `D:\Dev\projects\bhojpuri-voice-ai`.

---

## 1. Git & Version Control Rules

1. **Repository Scope:**
   - Work strictly inside the standalone Git repository at `D:\Dev\projects\bhojpuri-voice-ai` (branch `main`).
   - Never initialize nested repos or accidentally commit to any parent directory.
2. **Strict `.gitignore` Hygiene (Never Commit Large/Private Files):**
   - Never stage or force-add `.venv/`, `data/raw/*`, `data/processed/*`, `data/metadata/*`, audio files (`*.wav`, `*.mp3`, `*.flac`, `*.m4a`), model weights (`*.pt`, `*.pth`, `*.ckpt`, `*.bin`, `*.onnx`), or training logs.
   - Always check `git status` before committing to verify no datasets, virtual environments, or temporary artifacts are staged.
3. **Commit Workflow (Learn $\rightarrow$ Implement $\rightarrow$ Experiment $\rightarrow$ Document $\rightarrow$ Commit):**
   - Commit only after code/notebooks have been executed, verified, and documented in `docs/progress.md`, `docs/learning/`, or `docs/experiments/`.
   - Use clear, descriptive commit messages scoped to the milestone (e.g., `m1.2: add waveforms notebook and learning notes`).
   - Never force-push (`git push --force`), rewrite published history, or push to remote without explicit user approval.
4. **Data & Licensing Ethics:**
   - Never download large datasets or commit/publish personal or third-party audio recordings without explicit user approval and verified licensing.

---

## 2. Environment & Hardware Rules

1. **D: Drive Only:**
   - All project files, virtual environments (`.venv`), datasets, and checkpoints must stay on the `D:` drive inside `D:\Dev\projects\bhojpuri-voice-ai`.
2. **Python Environment:**
   - Always use `D:\Dev\projects\bhojpuri-voice-ai\.venv\Scripts\python.exe` (Python `3.11.9`) and Jupyter kernel `bhojpuri-venv`.
   - Do not recreate `.venv` or reinstall `torch`/`torchaudio` (`2.6.0+cu124`) unnecessarily.
3. **GPU & 4 GB VRAM Discipline (NVIDIA RTX 3050 Laptop GPU):**
   - **No silent CPU fallback:** Training scripts must fail fast (`RuntimeError`) if `torch.cuda.is_available()` is `False` and always report the active device.
   - Keep audio decoding, preprocessing, text normalization, and feature extraction on CPU (Ryzen 7 6800H).
   - Design training for 4 GB VRAM (micro-batching, gradient accumulation, mixed precision, gradient checkpointing where appropriate).

---

## 3. Research & Documentation Rules

1. **Dialect Target:**
   - Target **Western Bihar Bhojpuri** (Ara, Buxar, Chhapra region), not Modern Standard Hindi or Eastern UP Bhojpuri.
   - Do not assume Hindi G2P or Hindi TTS models produce authentic Bhojpuri.
2. **Honesty & Verification:**
   - Never fabricate test results, benchmarks, or hardware capabilities.
   - Clearly separate **verified execution results** from **theoretical explanations** or **untested features**.
   - Never claim a notebook or script succeeded unless it was actually executed in `.venv`.
3. **Living Documentation:**
   - Maintain `docs/progress.md`, `docs/hardware.md`, `docs/learning/`, and `docs/experiments/` alongside implementation—never leave documentation for the end.
