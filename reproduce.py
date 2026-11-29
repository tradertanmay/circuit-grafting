#!/usr/bin/env python3
"""Unified Reproduction CLI for 'A CPU Inside an LLM' (arXiv:2611.26450).

Usage:
  python reproduce.py --list
  python reproduce.py --cpu
  python reproduce.py --suite primitives
  python reproduce.py --suite blind_cuda --extra --device cuda --allow-download
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent

SUITES: Dict[str, Tuple[str, str, List[str]]] = {
    "sha256": (
        "CPU (<1s)",
        "Verify SHA-256 digests of frozen primitives and sparse patches (Table 17)",
        [sys.executable, "eval/verify_sha256_manifest.py"],
    ),
    "primitives": (
        "CPU (<3s)",
        "Verify Mellin-GLU, Indefinite-RoPE, GatedDeltaNet shift, and GEMM tree bound (Theorems 3.2-3.4)",
        [sys.executable, "demo_minimal.py", "--mode", "primitives"],
    ),
    "circuits": (
        "CPU (<3s)",
        "Execute 5-bit Majority/Parity voter (64/64) & 8-layer TC^0 6-digit division (10,000/10,000) (Table 22)",
        [sys.executable, "demo_minimal.py", "--mode", "circuits"],
    ),
    "math_proofs": (
        "CPU (<5s, live)",
        "Live 50-digit mpmath & 65,536-pattern BF16 proofs of Theorems 3.2-3.4 (Appendix A)",
        [sys.executable, "eval/verify_math_proofs_and_constants.py"],
    ),
    "archived_logs": (
        "Static (<1s)",
        "Validate saved A100 & MPS evaluation JSON logs",
        [sys.executable, "eval/check_archived_audits.py"],
    ),
    "gemm_audit": (
        "CPU (<5s)",
        "Verify arbitrary binary evaluation-tree tied-GEMM bounds and counterexample (Theorem 3.4(2))",
        [sys.executable, "eval/verify_gemm_tree_bounds.py"],
    ),
    "kernel_audit": (
        "CPU (<5s)",
        "Verify numerical audit & range-split sigmoid kernel thresholds (Appendix F.1)",
        [sys.executable, "eval/verify_kernel_numerical_audit.py"],
    ),
    "auto_compile": (
        "CPU (~15s, tokenizers)",
        "Automated 5-stage compiler across D=4,6,8 digits on Granite 4.2 & Qwen 3.5 (Table 18 / App. G.1)",
        [sys.executable, "demo_minimal.py", "--mode", "auto_compile"],
    ),
    "demo_granite": (
        "MPS/CUDA/CPU",
        "Side-by-side Base vs. SparseSidecar Grafted Granite 4.2 3B demo (supports --sidecar-fp32)",
        [sys.executable, "demo_minimal.py", "--mode", "granite"],
    ),
    "demo_qwen": (
        "MPS/CUDA/CPU",
        "Side-by-side Base vs. SparseSidecar Grafted Qwen 3.5 4B demo (supports --sidecar-fp32)",
        [sys.executable, "demo_minimal.py", "--mode", "qwen"],
    ),
    "blind_mps": (
        "Apple Silicon MPS",
        "Zero-compiler-import blind patch reproducibility on MPS (Table 16)",
        [sys.executable, "eval/run_blind_replication.py", "--patches-dir", "patches", "--device", "mps"],
    ),
    "blind_cuda": (
        "NVIDIA CUDA",
        "Zero-compiler-import blind patch reproducibility on Linux CUDA (Table 16)",
        [sys.executable, "eval/run_external_cuda_replication.py", "--patches-dir", "patches", "--device", "cuda"],
    ),
    "auto_arith_eval": (
        "MPS/CUDA",
        "End-to-end automated 5-stage arithmetic compiler evaluation across D=4,6,8 (Table 18)",
        [sys.executable, "eval/verify_declarative_arithmetic.py"],
    ),
    "composability_retention": (
        "MPS/CUDA",
        "Declarative 3-literal Boolean circuits (Table 19) + Pre-registered expanded retention (Tables 7, 23)",
        [sys.executable, "eval/run_expanded_composability_and_retention.py"],
    ),
    "retention_cuda": (
        "NVIDIA A100 CUDA",
        "Standalone CUDA runner for pre-registered N=4,392 expanded retention & >2K-token Tango splits (Table 23)",
        [sys.executable, "eval/run_expanded_retention_cuda.py"],
    ),
    "extended_local": (
        "MPS/CUDA",
        "Wire-reuse coloring, 5-bit voter, GELU/SiLU sensitivity, 42L Gemma 4 E4B (Table 20), 8L TC^0 division (Table 22)",
        [sys.executable, "eval/run_extended_local_suite.py"],
    ),
    "a100_benchmarks": (
        "NVIDIA A100-80GB",
        "SparseSidecar VRAM/latency (Table 3), Hybrid PTQ, TorchInductor/SDPA/FP16 (Table 21), LOO (Table 5), LoRA/IFEval/Safety (Table 24)",
        [sys.executable, "eval/run_a100_benchmark_suite.py"],
    ),
}

CPU_SUITES = ["sha256", "primitives", "circuits", "math_proofs", "gemm_audit", "kernel_audit"]


def run_suite(name: str, extra: List[str]) -> int:
    hw, desc, cmd = SUITES[name]
    full_cmd = cmd + extra
    print("=" * 78)
    print(f"[SUITE: {name}] ({hw}) — {desc}")
    print(f"  $ {' '.join(full_cmd)}")
    print("=" * 78)
    proc = subprocess.run(full_cmd, cwd=str(REPO_ROOT))
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce experiments from arXiv:2611.26450.")
    parser.add_argument("--list", action="store_true", help="List all available reproduction suites.")
    parser.add_argument("--cpu", action="store_true", help="Run all fast CPU-only verification suites (<20s).")
    parser.add_argument("--suite", choices=sorted(SUITES.keys()), help="Run a single named suite.")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="Extra CLI flags passed to the underlying script.")
    args = parser.parse_args()

    if args.list or (not args.cpu and not args.suite):
        print("Available reproduction suites (arXiv:2611.26450):\n")
        for k, (hw, desc, cmd) in SUITES.items():
            print(f"  {k:<28} [{hw:<20}]  {desc}")
        print("\nExamples:")
        print("  python reproduce.py --cpu")
        print("  python reproduce.py --suite demo_granite --extra --device mps --allow-download")
        print("  python reproduce.py --suite a100_benchmarks")
        return 0

    if args.cpu:
        for s in CPU_SUITES:
            rc = run_suite(s, [])
            if rc != 0:
                return rc
        print("\nAll CPU verification suites passed.")
        return 0

    return run_suite(args.suite, args.extra)


if __name__ == "__main__":
    raise SystemExit(main())
