#!/usr/bin/env python3
"""Schema & consistency check for saved A100/MPS evaluation JSON logs.

Validates the saved evaluation logs in `eval/*.json` (NVIDIA A100-80GB and Apple Silicon MPS).
Run `eval/verify_math_proofs_and_constants.py` for CPU proofs or `reproduce.py --suite a100_benchmarks`
/ `blind_cuda` for GPU benchmarks.
"""
from __future__ import annotations

import json
from pathlib import Path


def check_archived_audits() -> dict:
    eval_dir = Path(__file__).resolve().parent
    cr = json.loads((eval_dir / "clean_room_audit.json").read_text(encoding="utf-8"))
    ec = json.loads((eval_dir / "external_cuda_a100_audit.json").read_text(encoding="utf-8"))

    mps_granite = cr["models"]["granite_4_2_3b_v2"]["arithmetic_N600"]["graft"]["whole_token_prefix_acc"]
    mps_qwen = cr["models"]["qwen_3_5_4b_v2"]["arithmetic_N600"]["graft"]["whole_token_prefix_acc"]
    a100_granite_bf16 = ec["models"]["granite_4_2_3b"]["arith_N600_graft"]["alu_prefix_acc"]
    a100_granite_fp32 = ec["models"]["granite_4_2_3b"]["ieee_fp32_no_tf32_audit"]["blind_mul60_alu_prefix_acc"]
    a100_qwen_bf16 = ec["models"]["qwen_3_5_4b"]["arith_N600_graft"]["alu_prefix_acc"]

    assert mps_granite == 1.0, f"Unexpected archived MPS Granite prefix acc: {mps_granite}"
    assert mps_qwen == 1.0, f"Unexpected archived MPS Qwen prefix acc: {mps_qwen}"
    assert a100_granite_fp32 == 1.0, f"Unexpected archived A100 FP32 mul60 acc: {a100_granite_fp32}"
    assert a100_qwen_bf16 == 1.0, f"Unexpected archived A100 Qwen prefix acc: {a100_qwen_bf16}"

    return {
        "note": "Saved evaluation log consistency check",
        "mps_granite_alu_prefix": mps_granite,
        "mps_qwen35_alu_prefix": mps_qwen,
        "a100_granite_bf16_alu_prefix": a100_granite_bf16,
        "a100_granite_fp32_mul60_alu_prefix": a100_granite_fp32,
        "a100_qwen35_bf16_alu_prefix": a100_qwen_bf16,
    }


if __name__ == "__main__":
    print(json.dumps(check_archived_audits(), indent=2))
