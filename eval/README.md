# Evaluation Scripts & Archived Audit Logs (`eval/`)

This folder contains both **runnable verification/replication scripts** and **archived JSON audit outputs** from the paper's Apple Silicon (`arm64` MPS) and NVIDIA A100 (`x86_64` CUDA) runs.

For quick entry points, prefer the unified runner at the repo root:

```bash
python reproduce.py --list    # list all named suites
python reproduce.py --cpu     # run all live CPU verification suites (< 15s)
```

---

## 1. CPU Verification Scripts (no GPU, < 15s total)

| File | Verifies |
| :--- | :--- |
| [`verify_sha256_manifest.py`](verify_sha256_manifest.py) | Table 17 SHA-256 digests of the 2 frozen primitives and 2 frozen `.safetensors` patches |
| [`verify_math_proofs_and_constants.py`](verify_math_proofs_and_constants.py) | Live 50-digit `mpmath` proofs & exhaustive `65,536`-pattern `BF16` checks (Theorems 3.2–3.4, App. A) |
| [`verify_gemm_tree_bounds.py`](verify_gemm_tree_bounds.py) | Arbitrary binary-tree tied-GEMM reduction bounds & interleaved FP32 counterexample (Theorem 3.4(2)) |
| [`verify_kernel_numerical_audit.py`](verify_kernel_numerical_audit.py) | Range-split sigmoid kernel thresholds (`K1/K2/K3`), formal FP32 carry bound, and FMA drift (App. F.1) |
| [`check_archived_audits.py`](check_archived_audits.py) | Schema and consistency check for the saved evaluation JSON logs below |

---

## 2. Full Model Evaluation & Replication Scripts (MPS / NVIDIA A100)

Public benchmark splits (ARC-C, GSM8K, MMLU-Pro, LogiQA, PubMedQA, SWE-bench Lite) are loaded directly via Hugging Face `datasets` at runtime.

| File | Paper Tables | Hardware |
| :--- | :--- | :--- |
| [`run_blind_replication.py`](run_blind_replication.py) | Table 16 (zero-compiler-import blind patch audit on Apple Silicon) | MPS (48 GB) |
| [`run_external_cuda_replication.py`](run_external_cuda_replication.py) | Table 16 (zero-compiler-import blind patch audit on Linux CUDA) | A100-40GB+ |
| [`verify_declarative_arithmetic.py`](verify_declarative_arithmetic.py) | Table 18 (automated 5-stage compiler across `D ∈ {4, 6, 8}`) | MPS / CUDA |
| [`run_expanded_composability_and_retention.py`](run_expanded_composability_and_retention.py) | Tables 7, 19 & 23 (3-literal Boolean circuits + `N = 4,392` Tango retention) | MPS / CUDA |
| [`run_expanded_retention_cuda.py`](run_expanded_retention_cuda.py) | Table 23 (standalone CUDA runner for `N = 4,392` retention & >2K-tok Tango) | A100 CUDA |
| [`run_extended_local_suite.py`](run_extended_local_suite.py) | Tables 20 & 22 (wire-reuse coloring, 5-bit voter, GELU/SiLU, **42L Gemma 4 E4B**, 8L $\mathsf{TC}^0$ division) | MPS / CUDA |
| [`run_a100_benchmark_suite.py`](run_a100_benchmark_suite.py) | Tables 3, 5, 6, 21 & 24 (`SparseSidecar` VRAM/latency, Hybrid PTQ, `TorchInductor`, LOO ablations, LoRA, `IFEval`/safety) | A100-80GB |

---

## 3. Shared Helpers

- [`boundary_and_multiseed_suites.py`](boundary_and_multiseed_suites.py): Carry-boundary and multi-seed evaluation prompt generators.
- [`noninferiority_stats.py`](noninferiority_stats.py): Paired Tango non-inferiority confidence interval and p-value calculations.

---

## 4. Saved Evaluation Logs

Saved JSON outputs from completed MPS and A100 hardware runs:

- [`PREREGISTERED_RETENTION_PROTOCOL.json`](PREREGISTERED_RETENTION_PROTOCOL.json): Pre-registered non-inferiority margins and statistical protocol.
- [`clean_room_audit.json`](clean_room_audit.json) & [`external_cuda_a100_audit.json`](external_cuda_a100_audit.json): MPS & CUDA blind patch replication logs (Table 16).
- [`declarative_arithmetic_audit.json`](declarative_arithmetic_audit.json): Automated 5-stage compiler audit (Table 18).
- [`expanded_composability_and_retention_audit.json`](expanded_composability_and_retention_audit.json): Boolean composability & `N = 4,392` retention results (Tables 7, 19, 23).
- [`extended_local_audit.json`](extended_local_audit.json), [`a100_benchmark_audit.json`](a100_benchmark_audit.json), & [`qwen_all6heads_ablation_supplement.json`](qwen_all6heads_ablation_supplement.json): Extended local, Gemma 4 E4B, and A100-80GB logs (Tables 3, 5, 6, 20–24).
