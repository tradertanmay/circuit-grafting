# Paper-to-Code Reproduction Guide (`arXiv:2611.26450`)

Every theorem, table, and audit in *A CPU Inside an LLM: Zero-Gradient Compilation of Exact Circuits into Pretrained Weights* maps directly to a reproducible command via [`reproduce.py`](../reproduce.py).

---

## Environment Setup

```bash
# Standard install (bundles both ~43 MB SHA-256-verified patches inside the wheel)
pip install .

# Optional: exact tested dependency lockfile
pip install -r requirements-lock.txt

# Optional: Gradio UI and pytest
pip install -e ".[app,dev]"
```

- **Tested environments:** Python `3.11–3.12`, PyTorch `2.8.0+cu128` / `2.13.0` (`mps` & `cu130`), `transformers>=5.0.0` (tested on `5.22.2` & `5.24.1`), `safetensors>=0.4.3`.
- **Offline mode:** If `ibm-granite/granite-4.2-3b` and `Qwen/Qwen3.5-4B` are already cached locally, omit `--allow-download` or set `HF_HUB_OFFLINE=1`.

---

## Fast CPU Verification (< 15 seconds, no GPU)

```bash
# Run all CPU verification suites
python reproduce.py --cpu

# Run unit + clean wheel packaging tests
pytest -v

# Validate saved A100/MPS evaluation JSON logs
python reproduce.py --suite archived_logs
```

List all named suites at any time:

```bash
python reproduce.py --list
```

---

## Complete Paper-to-Code Matrix

| Paper Section / Table | What It Verifies | Hardware | Command |
| :--- | :--- | :--- | :--- |
| **Table 17** (App. F) | SHA-256 manifest of frozen primitives & `.safetensors` patches | CPU (`< 1s`) | `python eval/verify_sha256_manifest.py` |
| **Theorems 3.2–3.4, App. A** | Mellin-GLU `256×` invariance, Indef-RoPE, GatedDeltaNet shift, 50-digit proofs, GEMM tree bound & counterexample | CPU (`< 15s`) | `python reproduce.py --cpu` |
| **Table 22, App. G.1–G.2** | 5-bit Majority/Parity voter (`64/64`) & 8-layer $\mathsf{TC}^0$ 6-digit division (`10,000/10,000`) | CPU (`< 3s`) | `python demo_minimal.py --mode circuits` |
| **Table 16** (MPS, App. F) | Zero-compiler-import blind patch replication on Apple Silicon | MPS (48 GB) | `python reproduce.py --suite blind_mps --extra --allow-download` |
| **Table 16** (CUDA, App. F) | Zero-compiler-import blind patch replication on NVIDIA A100 | A100-40GB+ | `python reproduce.py --suite blind_cuda --extra --allow-download` |
| **Table 18** (App. G.1) | Automated 5-stage compiler across `D ∈ {4, 6, 8}` (Granite) & `D = 6` (Qwen) | MPS / CUDA | `python eval/verify_declarative_arithmetic.py` |
| **Tables 7, 19 & 23** | 3-literal Boolean circuits (`N = 1,728`) & pre-registered expanded retention (`N = 4,392`, >2K-tok Tango) | MPS / A100 | `python reproduce.py --suite composability_retention` *(or `retention_cuda`)* |
| **Tables 20 & 22** | Wire-reuse coloring, 5-bit voter, GELU/SiLU sensitivity, **42L Gemma 4 E4B** audit, 8L $\mathsf{TC}^0$ division | MPS / CUDA | `python eval/run_extended_local_suite.py` |
| **Tables 3, 5, 6, 21 & 24** | `SparseSidecar` VRAM/latency, Hybrid `INT8/INT4 + FP32` PTQ, `TorchInductor`/SDPA/`FP16`/`TF32`, 5-primitive LOO ablations, LoRA SFT, tokenization, `IFEval`/safety | A100-80GB | `python eval/run_a100_benchmark_suite.py` |

See [`eval/README.md`](../eval/README.md) for a full breakdown of all scripts vs. archived JSON logs.

---

## Reproducing the README Visuals & Trace

```bash
# 1. Capture Granite 4.2 3B Base vs. SparseSidecar FP32 step-by-step trace
python scripts/capture_hero_trace.py --device mps   # writes assets/real_granite_trace.json

# 2. Render the 4 animated GIFs and 3 vector SVGs (mirrors to docs/assets/)
python scripts/generate_readme_visuals.py

# 3. Regenerate the static browser spec simulator & blueprint explorer
python scripts/visualize_circuit.py --out docs/circuit_explorer.html
```

---

## Optional Hugging Face Hub Mirror

The ~43 MB `.safetensors` patches ship inside the Python wheel (`circuit_grafting/_patches/`). To mirror them to a Hugging Face Hub repository:

```bash
hf auth login
python scripts/publish_hf_patches.py --repo-id tradertanmay/circuit-grafting-patches
```

SHA-256 digests are checked before upload; repository visibility defaults to `private=True` (pass `--public` for public).
