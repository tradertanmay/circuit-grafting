---
license: apache-2.0
tags:
  - circuit-grafting
  - mechanistic-interpretability
  - zero-gradient
  - sparse-sidecar
  - safetensors
  - arithmetic
base_model:
  - ibm-granite/granite-4.2-3b
  - Qwen/Qwen3.5-4B
library_name: safetensors
---

# Circuit Grafting Sparse Patches (`arXiv:2611.26450`)

Frozen SHA-256-pinned sparse COO `.safetensors` circuit patches accompanying:

> **A CPU Inside an LLM: Zero-Gradient Compilation of Exact Circuits into Pretrained Weights**
> **Tanmay Sah** — [arXiv:2611.26450](https://arxiv.org/abs/2611.26450)

## Included Artifacts

| File | Base Backbone | Width $K$ | Active `nnz` | Size | SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `granite_4_2_3b_v2_patch.safetensors` | `ibm-granite/granite-4.2-3b` | `1,140` | `1,327,398` (`0.036%`) | `15.2 MB` | `21482b08bf0cc0a41fc1822b88c09f3b581b013294b51d31e6bf4c0821b83c20` |
| `qwen_3_5_4b_v2_patch.safetensors` | `Qwen/Qwen3.5-4B` | `2,555` | `2,386,234` (`0.057%`) | `27.9 MB` | `5dc4f8bc51d7b742ba833693b440cca9d92f4eb9c4484e9c2dd7f96a21de89df` |
| `patch_manifest.json` | Manifest & SHA-256 digests | — | — | `<1 KB` | — |

## Usage with `circuit-grafting`

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from circuit_grafting import SparseSidecarGranite, resolve_patch_path

patch_path = resolve_patch_path("granite", hf_repo_id="tradertanmay/circuit-grafting-patches")
tok = AutoTokenizer.from_pretrained("ibm-granite/granite-4.2-3b")
base = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-4.2-3b", dtype=torch.bfloat16).to("cuda").eval()

model = SparseSidecarGranite(base, str(patch_path), sidecar_fp32=True, device="cuda")
```

## License

Apache License 2.0. Base model weights remain subject to their respective upstream Apache 2.0 licenses (`ibm-granite/granite-4.2-3b`, `Qwen/Qwen3.5-4B`).
