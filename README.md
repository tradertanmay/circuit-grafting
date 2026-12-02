<div align="center">

# A CPU Inside an LLM
### Zero-Gradient Compilation of Exact Circuits into Pretrained Weights

[![arXiv](https://img.shields.io/badge/arXiv-2611.26450-1e4d8c?labelColor=efece4&style=flat-square)](https://arxiv.org/abs/2611.26450)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3d3c38?labelColor=efece4&style=flat-square)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%2B-3d3c38?labelColor=efece4&style=flat-square)](https://pytorch.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-275940?labelColor=efece4&style=flat-square)](LICENSE)

**Tanmay Sah** · [Paper](https://arxiv.org/abs/2611.26450) · [Quickstart](#quickstart) · [How It Works](#how-it-works) · [Exact Silence](#exact-silence) · [Benchmarks](#benchmarks) · [Code Map](#repository-map)

<br />

<img src="assets/hero_circuit_demo.gif" alt="IBM Granite 4.2 3B Base vs. SparseSidecar FP32 step-by-step trace" width="100%" />
<br />
<sub><i>IBM Granite 4.2 3B Base vs. <code>SparseSidecar FP32</code> step-by-step outputs and <code>|Δz_circ|</code> from <a href="assets/real_granite_trace.json"><code>assets/real_granite_trace.json</code></a> (<a href="scripts/capture_hero_trace.py">reproduce</a>).</i></sub>

</div>

<br />

**Circuit-Grafting compiles exact algorithms directly into pretrained LLM weights without training data, gradient updates, or external tools.**

We append a sparse circuit (`≤ 0.057%` extra active weights) alongside unmodified pretrained weights (`W_NL ⊕ W_circ`). When **IBM Granite 4.2 3B** or **Qwen 3.5 4B** encounters an in-scope arithmetic expression, the compiled circuit computes the answer in a standard forward pass and returns to `0.0000` readout delta so normal language generation continues undisturbed.

| 6-Digit Exact ALU | Added Active Weights | Pre-Registered NL Retention | Out-of-Domain False Triggers |
| :---: | :---: | :---: | :---: |
| **`99.2% – 100%`**<br><sub>`100%` w/ FP32 sidecar</sub> | **`≤ 0.057%`**<br><sub>`0` training data · `0` gradients</sub> | **`14 / 14 Pass`**<br><sub>`N = 4,392` Tango + SWE-bench NLL</sub> | **`0 / 11,134`**<br><sub>bit-exact `0.0000` silence</sub> |

---

## Quickstart

### 1. Verify on CPU (no GPU, ~15 seconds)

```bash
pip install .                     # bundles both SHA-256-verified patches (~43 MB)
python reproduce.py --cpu         # SHA-256 manifest, analytical proofs & TC^0 circuits
circuit-graft-inspect             # inspect compiled layers in your terminal
```

### 2. Run Real Model Weights (Granite 4.2 3B or Qwen 3.5 4B)

```bash
# Standard greedy decode (use --device cuda on NVIDIA GPUs, or --device mps on Apple Silicon)
python demo_minimal.py --mode granite --sidecar-fp32 --device mps --allow-download

# Calculator mode (stops as soon as |Δz_circ| drops to 0.0000)
python demo_minimal.py --mode granite --sidecar-fp32 --device mps --stop-on-disengage
```

> **Offline mode:** Omit `--allow-download` (or set `HF_HUB_OFFLINE=1`) if the base weights are already cached locally. Tested on Python `3.11–3.12`, PyTorch `2.8+`, `transformers>=5.0.0`, and `safetensors>=0.4.3` (exact pins in [`requirements-lock.txt`](requirements-lock.txt)).

### 3. Python API

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from circuit_grafting import SparseSidecarGranite, resolve_patch_path

patch = resolve_patch_path("granite")  # loads bundled, SHA-256-verified patch offline
tok = AutoTokenizer.from_pretrained("ibm-granite/granite-4.2-3b")
base = AutoModelForCausalLM.from_pretrained(
    "ibm-granite/granite-4.2-3b", dtype=torch.bfloat16
).to("cuda").eval()

sidecar = SparseSidecarGranite(base, str(patch), sidecar_fp32=True, device="cuda")

ids = tok(
    "Warehouse audit: Combining both regional offices gives 482913 + 194827 = ",
    return_tensors="pt",
).input_ids.to("cuda")

# Inspect exact per-step circuit readout delta (0.0000 when inactive)
logits, max_abs_dz = sidecar.forward_logits(ids, logits_to_keep=1, return_circuit_delta=True)

# Standard greedy decode (set stop_on_circuit_disengage=True for calculator mode)
gen_ids, step_deltas = sidecar.generate_greedy(ids, max_new_tokens=16)
```

---

## How It Works

<p align="center">
  <img src="assets/architecture_flow.gif" alt="Parallel W_NL backbone and W_circ compiled circuit forward pass" width="100%" />
</p>

<p align="center">
  <img src="assets/three_primitives.svg" alt="Zero-gradient circuit compilation primitives: Mellin-GLU, cross-token routing, and SparseSidecar" width="100%" />
</p>

<p align="center">
  <img src="assets/circuit_blueprint.svg" alt="Compiled In-Weight Circuit Topology parsed directly from frozen Granite 4.2 3B and Qwen 3.5 4B .safetensors patches" width="100%" />
</p>

See [`src/README.md`](src/README.md) for a module-by-module overview of the primitives, runtime, and compilers.

---

## Exact Silence

<p align="center">
  <img src="assets/guards_and_abstention.gif" alt="Granite 4.2 3B currency ($) and MUL_OVF abstention guard traces" width="100%" />
</p>

Operating envelope & decode behavior (full traces in **[`docs/KNOWN_BEHAVIOR.md`](docs/KNOWN_BEHAVIOR.md)**):

- **Bare prompts vs. inline prose:** Once the exact answer finishes emitting, `|Δz_circ|` returns to `0.0000` and control hands back to the unmodified base LM. Inline prose resumes cleanly (`98.25%` Granite / `100%` Qwen); on **bare prompts** without surrounding text, base Granite often appends a trailing digit or follow-up question (`10000001? Actually...`, `-797215? Wait compute:`). `demo_minimal.py` reports `Circuit-Out`, `Strict-ND`, and `Clean-Cont`.
- **Optional `--stop-on-disengage` mode:** Standard greedy decoding (`stop_on_circuit_disengage=False`) is the default. Passing `--stop-on-disengage` halts generation once `|Δz_circ|` returns to `0.0000`.
- **Multiplication envelope (`deg(A) + deg(B) ≤ 5`):** Products above range (e.g., `1000 * 1000 =`) trigger the in-weight `MUL_OVF` guard (`0.0000` silence) and fall back to the base LM (`1e6, which is fine.`). Currency-prefixed expressions (`$125 + $340 =`) abstain identically at `0.0000`.
- **Pure `BF16` vs. `FP32` sidecar:** Pure `BF16` (`7`-bit mantissa) has ~`0.8%` carry-threshold rounding misses on Granite multi-digit products (e.g., `759 * -727 =`). Running only the `< 0.04%` sidecar in `FP32` (`--sidecar-fp32`) eliminates them (`100%`).

---

## Benchmarks

<p align="center">
  <img src="assets/benchmark_results.gif" alt="6-digit ALU accuracy and 4.60 GiB SparseSidecar VRAM benchmarks" width="100%" />
</p>

<p align="center">
  <img src="assets/benchmark_datasheet.svg" alt="Benchmark datasheet: ALU accuracy, SparseSidecar VRAM footprint, and Mellin-GLU quadrature" width="100%" />
</p>

| Model | Base (`BF16`) | `SparseSidecar` (`BF16`) | `INT4` + `FP32` Sidecar | Sparse Patch |
| :--- | :---: | :---: | :---: | :---: |
| **`ibm-granite/granite-4.2-3b`** | `6.83 GiB` | `7.89 GiB` (`2.67×` prefill vs. dense) | **`4.60 GiB`** (`5/5` `G3–G7`) | `15.2 MB` (`≤ 0.036%` nnz) |
| **`Qwen/Qwen3.5-4B`** | `7.94 GiB` | `10.65 GiB` (`1.96×` prefill vs. dense) | **`8.14 GiB`** (`100%` ALU) | `27.9 MB` (`≤ 0.057%` nnz) |

<details>
<summary><b>Paper Figures: Mellin/RoPE Geometry, Subspace KL, & 5-Primitive Ablations vs. LoRA</b></summary>

<p align="center"><img src="assets/fig1_mellin_and_rope.png" alt="Figure 1: Mellin-GLU quadrature and Indefinite-RoPE kernel" width="95%" /></p>
<p align="center"><img src="assets/fig3_kl_and_accuracy.png" alt="Figure 3: Subspace KL geometry and capability profile" width="95%" /></p>
<p align="center"><img src="assets/tab5_ablations_vs_lora.png" alt="Table 5: 5-primitive ablations and LoRA comparison" width="95%" /></p>

</details>

---

## Interactive Tools

| Tool | What It Runs | Launch |
| :--- | :--- | :--- |
| **Spec Simulator & Blueprint Explorer** | Static browser UI: simulates the circuit spec over the real `.safetensors` layer schedule + live Mellin-GLU math in JS (Light / Dark) | `open docs/circuit_explorer.html` |
| **Terminal Circuit Inspector** | Parses real `.safetensors` patches into a layer-by-layer terminal bar chart and live-wire sparkline (no GPU) | `circuit-graft-inspect` |
| **Live Gradio Playground** | Side-by-side Base vs. Grafted inference with real Granite/Qwen weights and per-token `\|Δz_circ\|` telemetry (`--share` requires `--auth`) | `pip install -e ".[app]" && python app.py --model granite --sidecar-fp32` |
| **Colab / Jupyter Notebook** | Notebook with `4.60 GiB` `INT4 + FP32 Sidecar` mode (fits on a free T4 GPU) | [`notebooks/quickstart_colab.ipynb`](notebooks/quickstart_colab.ipynb) |

---

## Repository Map

| Path | Contents | Reference |
| :--- | :--- | :--- |
| **[`src/`](src/README.md)** | Public API, SHA-256 primitives, automated compilers & `SparseSidecar` | [`src/README.md`](src/README.md) |
| **[`eval/`](eval/README.md)** | CPU math proofs, MPS/A100 replication suites & saved JSON logs | [`eval/README.md`](eval/README.md) |
| **[`scripts/`](scripts/README.md)** | Trace capture, visualizers, calibration & HF Hub uploader | [`scripts/README.md`](scripts/README.md) |
| **[`patches/`](patches/HF_MODEL_CARD.md)** | Frozen SHA-256-verified `.safetensors` patches (`Granite` & `Qwen`) | [`patches/HF_MODEL_CARD.md`](patches/HF_MODEL_CARD.md) |
| **[`docs/`](docs/REPRODUCTION.md)** | Reproduction matrix, known behavior & static HTML pages | [Reproduction](docs/REPRODUCTION.md) · [Known Behavior](docs/KNOWN_BEHAVIOR.md) |
| **[`tests/`](tests/)** | CPU `pytest` suite (`9` tests, including clean wheel packaging) | `pytest -v` |
| **Root CLIs** | [`reproduce.py`](reproduce.py) · [`demo_minimal.py`](demo_minimal.py) · [`app.py`](app.py) | `python reproduce.py --list` |

---

## Beyond Arithmetic: Programming LLMs Directly

The 6-digit ALU is one concrete example. The underlying question is wider: what if new capabilities could be programmed directly into an LLM's weights without retraining?

- **Logic and computation:** Exact Boolean circuits, majority voters, parity checkers, and multi-digit arithmetic inside the weights (Boolean circuits, 5-bit voters, and 8-layer division are already included in this repo).
- **Built-in rules and guardrails:** Deterministic rules, format validators, and constraint checkers that run natively in the forward pass.
- **Multiple capabilities in one model:** Independent computational modules added to the same pretrained backbone without fine-tuning its original weights.
- **Neural and symbolic computation together:** Exact computation and natural language reasoning in a single model, without relying only on external tools.

Taken together, these primitives point toward treating pretrained LLMs as general programmable substrates.

---

## Other Work

- **[EnterpriseSim](https://github.com/EnterpriseSim/enterprisesim):** A transactional gym and benchmark for training and evaluating AI agents in enterprise environments (83 tasks across six connected departments with real database transactions).

---

## Citation & License

If you build on this paper, code, or compiled patches, please cite the work (and consider starring the repository):

```bibtex
@article{sah2026cpuinsidellm,
  title   = {A CPU Inside an LLM: Zero-Gradient Compilation of Exact Circuits into Pretrained Weights},
  author  = {Sah, Tanmay},
  journal = {arXiv preprint arXiv:2611.26450},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.26450}
}
```

Released under the [Apache License 2.0](LICENSE).
