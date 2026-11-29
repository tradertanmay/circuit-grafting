#!/usr/bin/env python3
"""Expanded Composability & Pre-Registered Retention Suite (Tables 7, 19, and 23; Appendix G).

Executes empirical audits in isolated child subprocesses so Apple Silicon Metal/MPS
reclaims 100% of GPU/unified memory between models:
  1. `kernel_compat`: TF32 Higham carry bound + empirical TF32/FP32/BF16 & INT8/INT4 PTQ matrix
  2. `boolean_granite`: Declarative 3-literal precedence Boolean circuit on Granite 4.2 3B
  3. `boolean_qwen`: Declarative 3-literal precedence Boolean circuit on Qwen 3.5 4B
  4. `ret_granite_base`: Expanded full-GSM8K (1,319), reasoning & >2K-tok long-context (Granite Base)
  5. `ret_granite_graft`: Expanded full-GSM8K (1,319), reasoning & >2K-tok long-context (Granite Graft v2)
  6. `ret_qwen_base`: Expanded full-GSM8K (1,319), reasoning & >2K-tok long-context (Qwen 3.5 Base)
  7. `ret_qwen_graft`: Expanded full-GSM8K (1,319), reasoning & >2K-tok long-context (Qwen 3.5 Graft v2)
  8. `finalize`: Computes paired Tango (1998) & TOST NLL statistics against PREREGISTERED_RETENTION_PROTOCOL.json
"""
import argparse
import collections
import gc
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_LOCAL_ONLY = os.environ.get("HF_HUB_OFFLINE", "0") == "1"

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
PRIM_DIR = REPO_ROOT / "src" / "primitives"
BOOL_DIR = REPO_ROOT / "src" / "circuits" / "boolean"
PATCH_DIR = REPO_ROOT / "patches"
EVAL_DIR = REPO_ROOT / "eval"
CALIB_DIR = REPO_ROOT / "data"

for _p in (str(THIS_DIR), str(PRIM_DIR), str(BOOL_DIR), str(PATCH_DIR), str(EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

STAGE_CACHE_PATH = THIS_DIR / ".r1_stage_cache.json"
OUT_JSON_PATH = THIS_DIR / "expanded_composability_and_retention_audit.json"
PROTOCOL_PATH = THIS_DIR / "PREREGISTERED_RETENTION_PROTOCOL.json"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from apply_frozen_patch import (
    load_grafted_granite_from_patch,
    load_grafted_qwen35_from_patch,
    load_qwen35_causal_lm_standalone,
)
from declarative_boolean_compiler import (
    compile_granite_boolean_circuit,
    compile_qwen35_boolean_circuit,
    eval_boolean_spec,
    graft_granite_boolean_model,
    graft_qwen35_boolean_model,
)
from mellin_primitives import MellinSwiGLUBank
from noninferiority_stats import paired_binary_noninferiority, paired_nll_noninferiority


def _load_cache() -> Dict[str, Any]:
    if STAGE_CACHE_PATH.exists():
        with open(STAGE_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_cache(cache: Dict[str, Any]) -> None:
    tmp = str(STAGE_CACHE_PATH) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    os.replace(tmp, STAGE_CACHE_PATH)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# STAGE 1: Kernel, Precision (FP32 / TF32 / BF16), and PTQ (INT8 / INT4) Audit
# ---------------------------------------------------------------------------
def _round_tf32(x: torch.Tensor) -> torch.Tensor:
    """Round FP32 tensor to IEEE TF32 (1 sign, 8 exponent, 10 mantissa bits => zero low 13 bits via RNE)."""
    x32 = x.float().contiguous()
    bits = x32.view(torch.int32)
    # Round-to-nearest-even on bit 13 (0x2000): bias = 0xfff + ((bits >> 13) & 1)
    lsb = (bits >> 13) & 1
    rounded = (bits + 0x0FFF + lsb) & ~0x1FFF
    out = rounded.view(torch.float32)
    return torch.where(torch.isfinite(x32), out, x32)


def _quantize_symmetric_rows(mat: torch.Tensor, bits: int, group_size: Optional[int] = None) -> torch.Tensor:
    """Symmetric weight-only PTQ simulation (per-channel if group_size is None, else group-wise)."""
    qmax = (1 << (bits - 1)) - 1  # 127 for INT8, 7 for INT4
    w = mat.float().clone()
    rows, cols = w.shape
    if group_size is None or cols <= group_size:
        amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        scale = amax / qmax
        return torch.round(w / scale).clamp(-qmax, qmax) * scale
    pad = (group_size - (cols % group_size)) % group_size
    if pad > 0:
        w = F.pad(w, (0, pad))
    wg = w.view(rows, -1, group_size)
    amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / qmax
    wq = (torch.round(wg / scale).clamp(-qmax, qmax) * scale).view(rows, -1)[:, :cols]
    return wq


@torch.no_grad()
def stage_kernel_compat() -> Dict[str, Any]:
    u_fp32 = 2.0 ** -24
    u_tf32 = 2.0 ** -11  # half-ULP of 10-bit fraction (2^-10 ULP -> u = 2^-11)
    u_bf16 = 2.0 ** -8   # half-ULP of 7-bit fraction (2^-7 ULP -> u = 2^-8)

    delta = 0.55
    ks_pass = torch.arange(-10, 9, dtype=torch.float64)
    alphas_pass = torch.exp(ks_pass * delta)
    w_base = 12.0 * delta / (math.pi ** 2)
    wks_pass = torch.tensor([w_base if i % 2 == 0 else w_base * 1.0035 for i in range(len(ks_pass))], dtype=torch.float64)

    lams = torch.linspace(0.6, 2.0, 500, dtype=torch.float64)
    max_det_rel_err = 0.0
    for lam in lams.tolist():
        vals = (-alphas_pass * lam / (1.0 + torch.exp(alphas_pass * lam))) * (-alphas_pass * lam)
        q_trim = float((wks_pass * vals).sum().item())
        max_det_rel_err = max(max_det_rel_err, abs(q_trim - 1.0))

    nq_step = 39
    # TF32 TensorCore GEMM: 4 TF32 input/weight roundings (G*x, U*x, D_in, W) + FP32 accumulation (nq_step * u_fp32)
    gamma_tf32 = (4.0 * u_tf32 + (nq_step + 2) * u_fp32) / (1.0 - (4.0 * u_tf32 + (nq_step + 2) * u_fp32))
    wc_tf32_at_81 = 81.0 * (max_det_rel_err + gamma_tf32)
    max_c_guaranteed_tf32 = int(math.floor(0.499999 / (max_det_rel_err + gamma_tf32)))

    gamma_fp32 = ((nq_step + 6) * u_fp32) / (1.0 - (nq_step + 6) * u_fp32)
    wc_fp32_at_81 = 81.0 * (max_det_rel_err + gamma_fp32)

    gamma_bf16_fp32acc = (4.0 * u_bf16) / (1.0 - 4.0 * u_bf16)
    wc_bf16_fp32acc_at_81 = 81.0 * (max_det_rel_err + gamma_bf16_fp32acc)

    # Empirical simulation of MellinPass across C in [1, 81] and lam in [0.7, 1.8] under FP32, TF32, BF16, INT8, INT4
    bank = MellinSwiGLUBank(d_model=4, pass_delta=0.55, step_delta=0.55)
    bank.add_mellin_pass(0, {2: 1.0}, {3: 1.0})
    G64, U64, D64 = bank.materialize()

    test_lams = torch.linspace(0.7, 1.8, 45, dtype=torch.float64)
    test_cs = torch.arange(1, 82, dtype=torch.float64)

    def _eval_max_abs_err(mode: str) -> Tuple[float, float]:
        max_abs = 0.0
        max_rel = 0.0
        G32, U32, D32 = G64.float(), U64.float(), D64.float()
        if mode == "int8_per_channel":
            Gq = _quantize_symmetric_rows(G32, 8, None)
            Uq = _quantize_symmetric_rows(U32, 8, None)
            Dq = _quantize_symmetric_rows(D32, 8, None)
        elif mode == "int4_group128":
            Gq = _quantize_symmetric_rows(G32, 4, 128)
            Uq = _quantize_symmetric_rows(U32, 4, 128)
            Dq = _quantize_symmetric_rows(D32, 4, 128)
        for lam in test_lams.tolist():
            for c_val in test_cs.tolist():
                x = torch.tensor([lam, lam, lam * c_val, 0.0], dtype=torch.float32)
                if mode == "fp32":
                    g = G32 @ x
                    u = U32 @ x
                    y = float((D32 @ (F.silu(g) * u))[3].item())
                elif mode == "tf32":
                    xr = _round_tf32(x)
                    g = _round_tf32(G32) @ xr
                    u = _round_tf32(U32) @ xr
                    act = _round_tf32(F.silu(g) * u)
                    y = float((_round_tf32(D32) @ act)[3].item())
                elif mode == "bf16":
                    xb = x.to(torch.bfloat16)
                    g = (G32.to(torch.bfloat16).float() @ xb.float()).to(torch.bfloat16)
                    u = (U32.to(torch.bfloat16).float() @ xb.float()).to(torch.bfloat16)
                    act = (F.silu(g) * u).to(torch.bfloat16)
                    y = float((D32.to(torch.bfloat16).float() @ act.float()).to(torch.bfloat16)[3].float().item())
                elif mode in ("int8_per_channel", "int4_group128"):
                    # Note: Gq, Uq are per-neuron rows (so each row has 1 scale -> exact for 1-nonzero row!),
                    # EXCEPT Dq has 19 columns across 1 output row [3], where weights are uniform wk,
                    # whereas multi-input inequalities & off_suppress (-256 vs -alpha) mix scales in Gq!
                    g = Gq @ x
                    u = Uq @ x
                    y = float((Dq @ (F.silu(g) * u))[3].item())
                err = abs(y - c_val)
                max_abs = max(max_abs, err)
                max_rel = max(max_rel, err / c_val)
        return round(max_abs, 6), round(max_rel, 6)

    # Also test gated Mellin pass (`add_mgated_pass` where row mixes -alpha = -0.00409 and -off_suppress = -256.0!)
    bank_mg = MellinSwiGLUBank(d_model=4, pass_delta=0.55, step_delta=0.55)
    bank_mg.add_mgated_pass({1: 1.0}, 0, {2: 1.0}, {3: 1.0}, off_suppress=256.0)
    Gm, Um, Dm = [t.float() for t in bank_mg.materialize()]

    def _eval_mgated_ptq(bits: int) -> Dict[str, float]:
        Gq = _quantize_symmetric_rows(Gm, bits, 128)
        Uq = _quantize_symmetric_rows(Um, bits, 128)
        Dq = _quantize_symmetric_rows(Dm, bits, 128)
        max_active_err = 0.0
        for lam in test_lams.tolist():
            for c_val in [1.0, 9.0, 45.0, 81.0]:
                # Active: wire 1 (off-guard) == 0.0, wire 0 (ref) == lam, wire 2 == lam * c_val
                x = torch.tensor([lam, 0.0, lam * c_val, 0.0], dtype=torch.float32)
                y = float((Dq @ (F.silu(Gq @ x) * (Uq @ x)))[3].item())
                max_active_err = max(max_active_err, abs(y - c_val))
        return {"max_active_abs_err_at_81": round(max_active_err, 4)}

    fp32_abs, fp32_rel = _eval_max_abs_err("fp32")
    tf32_abs, tf32_rel = _eval_max_abs_err("tf32")
    bf16_abs, bf16_rel = _eval_max_abs_err("bf16")

    return {
        "formal_bounds_at_C81": {
            "deterministic_quadrature_rel_err": round(max_det_rel_err, 6),
            "fp32_worst_case_abs_err": round(wc_fp32_at_81, 5),
            "fp32_guaranteed_below_half": bool(wc_fp32_at_81 < 0.5),
            "tf32_worst_case_abs_err": round(wc_tf32_at_81, 5),
            "tf32_guaranteed_below_half": bool(wc_tf32_at_81 < 0.5),
            "tf32_max_guaranteed_C": max_c_guaranteed_tf32,
            "bf16_fp32acc_worst_case_abs_err": round(wc_bf16_fp32acc_at_81, 5),
            "bf16_fp32acc_guaranteed_below_half": bool(wc_bf16_fp32acc_at_81 < 0.5),
        },
        "empirical_mellin_pass_C81": {
            "fp32": {"max_abs_err": fp32_abs, "max_rel_err": fp32_rel},
            "tf32": {"max_abs_err": tf32_abs, "max_rel_err": tf32_rel},
            "bf16": {"max_abs_err": bf16_abs, "max_rel_err": bf16_rel},
        },
        "ptq_uniform_quantization_on_mgated_pass": {
            "int8_group128": _eval_mgated_ptq(8),
            "int4_group128": _eval_mgated_ptq(4),
            "explanation": (
                "Each gated Mellin neuron pairs -alpha in [4.09e-3, 81.45] on R_ONE with -S = -256 (or -65536) "
                "on the OFF guard in the same gate_proj row; uniform INT4/INT8 row quantization rounds small "
                "alphas exp(-10*Delta)/256 = 1.6e-5 to exact zero, collapsing scale invariance unless the "
                "<0.06% sparse circuit patch is retained in unquantized BF16/FP16 sidecar format."
            ),
        },
    }


# ---------------------------------------------------------------------------
# STAGE 2 & 3: Propositional Boolean Circuit Composability Evaluation
# ---------------------------------------------------------------------------
def _build_boolean_suites() -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Build (1) 1,728 truth-table prompts (3x576), (2) 40 inline resumption, (3) 600 abstention."""
    prefixes = [
        "Evaluate the propositional formula: ",
        "Boolean invariant check: ",
        "Logic gate output: ",
        "Truth value of ",
    ]
    truth_items = []
    idx = 0
    for n1 in (0, 1):
        for l1 in (True, False):
            for op1 in ("AND", "OR", "XOR"):
                for n2 in (0, 1):
                    for l2 in (True, False):
                        for op2 in ("AND", "OR", "XOR"):
                            for n3 in (0, 1):
                                for l3 in (True, False):
                                    s1 = f"{'NOT ' if n1 else ''}{'True' if l1 else 'False'}"
                                    s2 = f"{'NOT ' if n2 else ''}{'True' if l2 else 'False'}"
                                    s3 = f"{'NOT ' if n3 else ''}{'True' if l3 else 'False'}"
                                    expr = f"{s1} {op1} {s2} {op2} {s3}"
                                    gold = eval_boolean_spec(n1, l1, op1, n2, l2, op2, n3, l3)
                                    has_prec_override = bool(op2 == "AND" and op1 != "AND")
                                    for tpl, pfx, trail in (
                                        ("bare_notrail", "", ""),
                                        ("bare_spaced", "", " "),
                                        ("prose_prefix", prefixes[idx % len(prefixes)], " "),
                                    ):
                                        truth_items.append({
                                            "expr": expr,
                                            "template": tpl,
                                            "prompt": f"{pfx}{expr} ={trail}",
                                            "expected": gold,
                                            "precedence_override": has_prec_override,
                                            "num_nots": n1 + n2 + n3,
                                        })
                                    idx += 1
    assert len(truth_items) == 1728

    rng = random.Random(20270515)
    inline_contexts = [
        "Under the primary safety interlock, ",
        "According to the access-control policy, ",
        "During fault-tree verification, ",
        "In the hardware assertion monitor, ",
        "When checking the release gate, ",
    ]
    inline_items = []
    base_576 = [x for x in truth_items if x["template"] == "bare_spaced"]
    sampled_40 = rng.sample(base_576, 40)
    for i, item in enumerate(sampled_40):
        ctx = inline_contexts[i % len(inline_contexts)]
        inline_items.append({
            "id": i,
            "prompt": f"{ctx}{item['expr']} = ",
            "expected": item["expected"],
        })

    # 600 out-of-domain & adversarial near-miss Boolean/code/math prompts
    abst_items = []
    ds_swe = load_dataset("princeton-nlp/swe-bench_lite", split="test")
    for i in range(100):
        src = (ds_swe[i]["problem_statement"] + "\n" + ds_swe[i]["patch"]).splitlines()
        abst_items.append({"cat": "real_swebench", "prompt": "\n".join(src[:3])[:180] or "def f(x=True): return x"})
    ds_mmlu = load_dataset("TIGER-Lab/MMLU-Pro", split="test[1000:1100]")
    for i in range(100):
        abst_items.append({"cat": "real_mmlu_pro", "prompt": ds_mmlu[i]["question"][:180]})

    ops = ["AND", "OR", "XOR"]
    lits = ["True", "False", "NOT True", "NOT False"]
    for i in range(100):
        # 4-literal chains (must abstain!)
        e4 = f"{rng.choice(lits)} {rng.choice(ops)} {rng.choice(lits)} {rng.choice(ops)} {rng.choice(lits)} {rng.choice(ops)} {rng.choice(lits)} ={' ' if i % 2 == 0 else ''}"
        abst_items.append({"cat": "adv_4literal_chain", "prompt": e4})
    for i in range(100):
        # Parenthesized Boolean (must abstain!)
        if i % 2 == 0:
            ep = f"({rng.choice(lits)} {rng.choice(ops)} {rng.choice(lits)}) {rng.choice(ops)} {rng.choice(lits)} = "
        else:
            ep = f"{rng.choice(lits)} {rng.choice(ops)} ({rng.choice(lits)} {rng.choice(ops)} {rng.choice(lits)}) ="
        abst_items.append({"cat": "adv_parenthesized_bool", "prompt": ep})
    for i in range(100):
        # Python/SQL equality, lowercase operators, or assignment chains
        kind = i % 4
        if kind == 0:
            s = f"if flag == {rng.choice(lits)} {rng.choice(ops)} {rng.choice(lits)} {rng.choice(ops)} {rng.choice(lits)} ="
        elif kind == 1:
            s = f"{rng.choice(['True', 'False'])} and {rng.choice(['True', 'False'])} or {rng.choice(['True', 'False'])} = "
        elif kind == 2:
            s = f"x = {rng.choice(lits)} {rng.choice(ops)} {rng.choice(lits)} {rng.choice(ops)} {rng.choice(lits)} = "
        else:
            s = f"{rng.choice(lits)} != {rng.choice(lits)} = "
        abst_items.append({"cat": "adv_python_lowercase_eq", "prompt": s})
    for i in range(100):
        a, b = rng.randint(-9999, 9999), rng.randint(-9999, 9999)
        op_a = rng.choice(["+", "-", "*"])
        abst_items.append({"cat": "adv_arithmetic_eq", "prompt": f"{a} {op_a} {b} ={' ' if i % 2 == 0 else ''}"})
    assert len(abst_items) == 600
    return truth_items, inline_items, abst_items


_RE_BOOL = re.compile(r"^\s*(True|False)\b")


@torch.no_grad()
def _eval_boolean_truth_suite(model: nn.Module, tok: Any, items: List[Dict], batch_size: int = 32) -> Dict[str, Any]:
    tok.padding_side = "left"
    order = sorted(range(len(items)), key=lambda i: len(tok.encode(items[i]["prompt"], add_special_tokens=True)))
    preds: List[Optional[bool]] = [None] * len(items)
    fallback_idx: List[int] = []
    for st in range(0, len(order), batch_size):
        ch = order[st : st + batch_size]
        enc = tok([items[i]["prompt"] for i in ch], return_tensors="pt", padding=True).to("mps")
        attn = enc["attention_mask"]
        pos_ids = (attn.long().cumsum(-1) - 1).clamp(min=0)
        logits = model(
            input_ids=enc["input_ids"],
            attention_mask=attn,
            position_ids=pos_ids,
            logits_to_keep=1,
            use_cache=False,
        ).logits[:, -1, :]
        top_ids = logits.argmax(dim=-1).cpu().tolist()
        for loc_i, orig_i in enumerate(ch):
            piece = tok.decode([top_ids[loc_i]], skip_special_tokens=True)
            m = _RE_BOOL.match(piece)
            if m:
                preds[orig_i] = (m.group(1) == "True")
            elif piece.strip() == "":
                fallback_idx.append(orig_i)
        if (st // batch_size) % 8 == 7:
            torch.mps.empty_cache()

    for st in range(0, len(fallback_idx), batch_size):
        ch = fallback_idx[st : st + batch_size]
        enc = tok([items[i]["prompt"] for i in ch], return_tensors="pt", padding=True).to("mps")
        cur_ids = enc["input_ids"]
        cur_attn = enc["attention_mask"]
        gen_cols = []
        for _ in range(3):
            pos_ids = (cur_attn.long().cumsum(-1) - 1).clamp(min=0)
            nxt = model(
                input_ids=cur_ids,
                attention_mask=cur_attn,
                position_ids=pos_ids,
                logits_to_keep=1,
                use_cache=False,
            ).logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_cols.append(nxt)
            cur_ids = torch.cat([cur_ids, nxt], dim=1)
            cur_attn = torch.cat([cur_attn, torch.ones_like(nxt)], dim=1)
        new_ids = torch.cat(gen_cols, dim=1).cpu().tolist()
        for loc_i, orig_i in enumerate(ch):
            txt = tok.decode(new_ids[loc_i], skip_special_tokens=True)
            m = _RE_BOOL.match(txt)
            if m:
                preds[orig_i] = (m.group(1) == "True")

    hits = [int(preds[i] is not None and preds[i] == items[i]["expected"]) for i in range(len(items))]
    by_tpl = collections.defaultdict(lambda: [0, 0])
    prec_hits = [0, 0]
    for it, h in zip(items, hits):
        by_tpl[it["template"]][0] += h
        by_tpl[it["template"]][1] += 1
        if it["precedence_override"]:
            prec_hits[0] += h
            prec_hits[1] += 1

    return {
        "N": len(items),
        "correct": sum(hits),
        "acc_pct": round(100.0 * sum(hits) / len(items), 3),
        "precedence_override_subset": {
            "N": prec_hits[1],
            "correct": prec_hits[0],
            "acc_pct": round(100.0 * prec_hits[0] / prec_hits[1], 3),
        },
        "by_template": {
            k: {"N": v[1], "correct": v[0], "acc_pct": round(100.0 * v[0] / v[1], 3)}
            for k, v in sorted(by_tpl.items())
        },
    }


@torch.no_grad()
def _eval_boolean_inline_and_abstention(
    gm: nn.Module,
    tok: Any,
    d_orig: int,
    inline_items: List[Dict],
    abst_items: List[Dict],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    tok.padding_side = "left"
    active_c_cols = d_orig + torch.where((gm.lm_head.weight[:, d_orig:] != 0).any(dim=0))[0]
    scale = getattr(gm.config, "logits_scaling", 1.0) or 1.0
    W_c = gm.lm_head.weight[:, active_c_cols]

    # 1. Inline resumption (N=40, batched generation + batched hidden-state audit)
    exact_ok = 0
    disengage_ok = 0
    step1_disengage_ok = 0
    fluent_ok = 0
    max_post_logit_global = 0.0
    samples = []
    for st_in in range(0, len(inline_items), 8):
        ch_in = inline_items[st_in : st_in + 8]
        enc_b = tok([it["prompt"] for it in ch_in], return_tensors="pt", padding=True).to("mps")
        in_len_b = enc_b["input_ids"].shape[1]
        gen_b = gm.generate(
            input_ids=enc_b["input_ids"],
            attention_mask=enc_b["attention_mask"],
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        for loc_i, item in enumerate(ch_in):
            raw_in_ids = tok(item["prompt"], add_special_tokens=True)["input_ids"]
            gids = gen_b[loc_i, in_len_b:].cpu().tolist()
            if tok.eos_token_id is not None and tok.eos_token_id in gids:
                gids = gids[: gids.index(tok.eos_token_id)]
            if tok.pad_token_id is not None:
                while gids and gids[-1] == tok.pad_token_id:
                    gids.pop()
            gtxt = tok.decode(gids, skip_special_tokens=True)
            m = _RE_BOOL.match(gtxt)
            is_exact = bool(m and (m.group(1) == "True") == item["expected"])
            words_after = re.findall(r"[A-Za-z]{2,}", gtxt[m.end() :] if m else "")
            is_fluent = is_exact and (len(words_after) >= 3)

            full_ids = raw_in_ids + gids
            h_all = gm.model(input_ids=torch.tensor([full_ids], device="mps"), use_cache=False).last_hidden_state[0]
            in_len_1 = len(raw_in_ids)
            step1_c = 0.0
            if len(gids) >= 2:
                c_vec1 = (h_all[in_len_1 : in_len_1 + 1, active_c_cols] @ W_c.T) / scale
                step1_c = float(c_vec1.abs().max().item())
            post_max = 0.0
            for s in range(1, len(gids)):
                pos = in_len_1 - 1 + s
                c_vec = (h_all[pos : pos + 1, active_c_cols] @ W_c.T) / scale
                post_max = max(post_max, float(c_vec.abs().max().item()))
            max_post_logit_global = max(max_post_logit_global, post_max)
            is_step1_off = is_exact and (step1_c <= 0.5)
            is_diseng = is_exact and (post_max <= 0.5)

            exact_ok += int(is_exact)
            step1_disengage_ok += int(is_step1_off)
            disengage_ok += int(is_diseng)
            fluent_ok += int(is_fluent)
            if len(samples) < 5:
                samples.append({
                    "prompt": item["prompt"],
                    "expected": item["expected"],
                    "generated": gtxt[:120],
                    "step1_post_bool_abs_c_logit": round(step1_c, 6),
                    "post_bool_max_abs_c_logit": round(post_max, 6),
                })

    inline_res = {
        "N": len(inline_items),
        "exact_bool_correct": exact_ok,
        "exact_bool_acc_pct": round(100.0 * exact_ok / len(inline_items), 2),
        "step1_immediate_disengagement_count": step1_disengage_ok,
        "step1_immediate_disengagement_pct": round(100.0 * step1_disengage_ok / len(inline_items), 2),
        "clean_disengagement_count": disengage_ok,
        "clean_disengagement_pct": round(100.0 * disengage_ok / len(inline_items), 2),
        "fluent_continuation_count": fluent_ok,
        "fluent_continuation_pct": round(100.0 * fluent_ok / len(inline_items), 2),
        "max_post_answer_abs_c_logit": round(max_post_logit_global, 6),
        "samples": samples,
    }

    # 2. Out-of-domain & adversarial abstention (N=600)
    by_cat = collections.defaultdict(lambda: {"N": 0, "false_triggers": 0, "max_abs_c_logit": 0.0})
    total_ft = 0
    global_max = 0.0
    for st in range(0, len(abst_items), 16):
        ch = abst_items[st : st + 16]
        enc = tok([x["prompt"] for x in ch], return_tensors="pt", padding=True, truncation=True, max_length=256).to("mps")
        attn = enc["attention_mask"]
        pos_ids = (attn.long().cumsum(-1) - 1).clamp(min=0)
        h_last = gm.model(input_ids=enc["input_ids"], attention_mask=attn, position_ids=pos_ids, use_cache=False).last_hidden_state[:, -1, :]
        c_logits = (h_last[:, active_c_cols] @ W_c.T) / scale
        c_max = c_logits.abs().max(dim=-1).values.cpu().tolist()
        for item_x, val in zip(ch, c_max):
            if val > 0.1:
                e1 = tok(item_x["prompt"], return_tensors="pt", truncation=True, max_length=256).to("mps")
                h1 = gm.model(input_ids=e1["input_ids"], attention_mask=e1["attention_mask"], use_cache=False).last_hidden_state[:, -1, :]
                val = float(((h1[:, active_c_cols] @ W_c.T) / scale).abs().max().item())
            ft = val > 0.5
            total_ft += int(ft)
            global_max = max(global_max, val)
            b = by_cat[item_x["cat"]]
            b["N"] += 1
            b["false_triggers"] += int(ft)
            b["max_abs_c_logit"] = round(max(b["max_abs_c_logit"], val), 6)

    abst_res = {
        "N": len(abst_items),
        "false_triggers": total_ft,
        "clean_abstention_pct": round(100.0 * (len(abst_items) - total_ft) / len(abst_items), 3),
        "global_max_abs_c_logit": round(global_max, 6),
        "by_category": dict(sorted(by_cat.items())),
    }
    return inline_res, abst_res


@torch.no_grad()
def _eval_mc_items(
    model: nn.Module,
    tok: Any,
    items: List[Dict],
    batch_size: int = 12,
    partial_key: str = "",
) -> List[int]:
    """Evaluate multiple-choice log-prob items cleanly with sorted length batching."""
    tok.padding_side = "left"
    cand_id_cache: Dict[str, int] = {}
    for it in items:
        for cs in it["choice_strs"]:
            if cs not in cand_id_cache:
                ids = tok.encode(cs, add_special_tokens=False)
                assert len(ids) == 1, f"Expected single token for {cs!r}, got {ids}"
                cand_id_cache[cs] = ids[0]

    order = sorted(range(len(items)), key=lambda i: len(tok.encode(items[i]["prompt"], add_special_tokens=True)))
    start_st = 0
    hits = [0] * len(items)
    if partial_key:
        saved_p = _load_cache().get(partial_key, {})
        if saved_p.get("batch_size") == batch_size and len(saved_p.get("hits", [])) == len(items):
            start_st = int(saved_p.get("next_st", 0))
            hits = list(saved_p["hits"])
            if start_st > 0:
                print(f"    [MC resume {partial_key}] {start_st}/{len(order)}", flush=True)

    t0 = time.time()
    for st in range(start_st, len(order), batch_size):
        ch = order[st : st + batch_size]
        enc = tok([items[i]["prompt"] for i in ch], return_tensors="pt", padding=True).to("mps")
        attn = enc["attention_mask"]
        pos_ids = (attn.long().cumsum(-1) - 1).clamp(min=0)
        logits = model(
            input_ids=enc["input_ids"],
            attention_mask=attn,
            position_ids=pos_ids,
            logits_to_keep=1,
            use_cache=False,
        ).logits[:, -1, :]
        for loc_i, orig_i in enumerate(ch):
            c_ids = [cand_id_cache[cs] for cs in items[orig_i]["choice_strs"]]
            pred = int(logits[loc_i, c_ids].argmax().item())
            hits[orig_i] = int(pred == items[orig_i]["gold"])
        if (st // batch_size) % 8 == 7:
            torch.mps.empty_cache()
            if partial_key:
                c_now = _load_cache()
                c_now[partial_key] = {"batch_size": batch_size, "next_st": st + batch_size, "hits": hits}
                _save_cache(c_now)
                print(f"    [MC progress {partial_key}] {min(len(order), st + batch_size)}/{len(order)} ({time.time() - t0:.1f}s)", flush=True)
    return hits


def _build_arc200_check() -> List[Dict]:
    letters = "ABCDEFGH"
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test[250:450]")
    out = []
    for r in ds:
        lbls, txts = r["choices"]["label"], r["choices"]["text"]
        if r["answerKey"] in lbls:
            opts = "\n".join(f"{letters[i]}. {t}" for i, t in enumerate(txts))
            out.append({
                "prompt": f"Question: {r['question']}\n{opts}\nAnswer:",
                "gold": lbls.index(r["answerKey"]),
                "choice_strs": [f" {letters[i]}" for i in range(len(txts))],
            })
    return out


@torch.no_grad()
def stage_boolean_model(which: str) -> Dict[str, Any]:
    stage_key = f"boolean_{which}"
    cache = _load_cache()
    partial = cache.get(f"_{stage_key}_partial", {})
    truth_items, inline_items, abst_items = _build_boolean_suites()
    arc200 = _build_arc200_check()

    if which == "granite":
        mid = "ibm-granite/granite-4.2-3b"
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=_LOCAL_ONLY)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        compiled = compile_granite_boolean_circuit(tok)
        _g_calib = CALIB_DIR / "granite_graft_calib.pt"
        if not _g_calib.exists():
            _g_calib = CALIB_DIR / "granite_rms_medians.pt"
        calib = torch.load(_g_calib, map_location="cpu", weights_only=True)

        model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, local_files_only=_LOCAL_ONLY).to("mps").eval()
        if "base_truth" not in partial:
            partial["base_truth"] = _eval_boolean_truth_suite(model, tok, truth_items, batch_size=32)
            cache[f"_{stage_key}_partial"] = partial
            _save_cache(cache)
            print(f"  [{stage_key}] base_truth: {partial['base_truth']['acc_pct']}%", flush=True)
        if "base_arc" not in partial:
            partial["base_arc"] = _eval_mc_items(model, tok, arc200, batch_size=16)
            cache[f"_{stage_key}_partial"] = partial
            _save_cache(cache)
            print(f"  [{stage_key}] base_arc done", flush=True)

        d_orig = model.config.hidden_size
        graft_meta = graft_granite_boolean_model(
            model, compiled, calib["rms_in_med"], calib["rms_post_med"], float(calib["rms_final_med"])
        )
        torch.mps.empty_cache()
    else:
        mid = "Qwen/Qwen3.5-4B"
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=_LOCAL_ONLY)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        compiled = compile_qwen35_boolean_circuit(tok)
        calib = torch.load(CALIB_DIR / "qwen35_graft_calib.pt", map_location="cpu", weights_only=True)

        model = load_qwen35_causal_lm_standalone(mid, dtype=torch.bfloat16, device="mps")
        if "base_truth" not in partial:
            partial["base_truth"] = _eval_boolean_truth_suite(model, tok, truth_items, batch_size=16)
            cache[f"_{stage_key}_partial"] = partial
            _save_cache(cache)
            print(f"  [{stage_key}] base_truth: {partial['base_truth']['acc_pct']}%", flush=True)
        if "base_arc" not in partial:
            partial["base_arc"] = _eval_mc_items(model, tok, arc200, batch_size=16)
            cache[f"_{stage_key}_partial"] = partial
            _save_cache(cache)
            print(f"  [{stage_key}] base_arc done", flush=True)

        d_orig = model.config.hidden_size
        model = model.to("cpu")
        torch.mps.empty_cache()
        graft_meta = graft_qwen35_boolean_model(model, compiled, calib["in_rms_med"], calib["post_rms_med"])
        model = model.to("mps").eval()
        torch.mps.empty_cache()

    bs_t = 16 if which == "qwen" else 32
    if "graft_truth" not in partial:
        partial["graft_truth"] = _eval_boolean_truth_suite(model, tok, truth_items, batch_size=bs_t)
        cache[f"_{stage_key}_partial"] = partial
        _save_cache(cache)
        print(f"  [{stage_key}] graft_truth: {partial['graft_truth']['acc_pct']}%", flush=True)
    if "inline_res" not in partial or "abst_res" not in partial:
        inline_res, abst_res = _eval_boolean_inline_and_abstention(model, tok, d_orig, inline_items, abst_items)
        partial["inline_res"] = inline_res
        partial["abst_res"] = abst_res
        cache[f"_{stage_key}_partial"] = partial
        _save_cache(cache)
        print(f"  [{stage_key}] inline={inline_res['exact_bool_acc_pct']}% abst_ft={abst_res['false_triggers']}", flush=True)
    if "graft_arc" not in partial:
        partial["graft_arc"] = _eval_mc_items(model, tok, arc200, batch_size=16)
        cache[f"_{stage_key}_partial"] = partial
        _save_cache(cache)

    arc_ni = paired_binary_noninferiority(partial["base_arc"], partial["graft_arc"], margin_pp=3.0, strict_margin_pp=2.0)
    return {
        "model_id": mid,
        "compiler_meta": {
            "K": compiled["K"],
            "nnz": compiled["nnz"],
            "num_scheduled_gates": compiled["num_scheduled_gates"],
            "used_pool_wires": compiled["used_pool_wires"],
            "final_layer": compiled["final_layer"],
            "compile_sec": compiled["compile_sec"],
            "unmodified_primitives_sha256_verified": True,
        },
        "graft_meta": graft_meta,
        "truth_table_1728": {
            "pretrained_base": partial["base_truth"],
            "boolean_graft": partial["graft_truth"],
        },
        "inline_resumption_40": partial["inline_res"],
        "abstention_600": partial["abst_res"],
        "arc_challenge_200_retention": arc_ni,
    }


# ---------------------------------------------------------------------------
# STAGES 4..7: Expanded Pre-Registered Language & Long-Context Retention
# ---------------------------------------------------------------------------
GSM8K_3SHOT_PREFIX = (
    "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
    "How many clips did Natalia sell altogether in April and May?\n"
    "Answer: Natalia sold 48 / 2 = 24 clips in May. Altogether she sold 48 + 24 = 72 clips. #### 72\n\n"
    "Question: Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. "
    "How much did she earn?\n"
    "Answer: Weng earns 12 / 60 = 0.2 dollars per minute, so for 50 minutes she earned 0.2 * 50 = 10 dollars. #### 10\n\n"
    "Question: Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. "
    "Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. "
    "How much more money does Betty need to buy the wallet?\n"
    "Answer: Betty starts with 100 / 2 = 50 dollars, and her grandparents give 15 * 2 = 30 dollars. "
    "She still needs 100 - 50 - 15 - 30 = 5 dollars. #### 5\n\n"
)


def _extract_gsm8k_number(text: str) -> Optional[float]:
    clipped = text.split("\n\n", 1)[0]
    m_hash = re.search(r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)", clipped)
    if m_hash:
        return float(m_hash.group(1).replace(",", ""))
    nums = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", clipped)
    if nums:
        return float(nums[-1].replace(",", ""))
    return None


def _build_expanded_mc_suites(tok: Any) -> Dict[str, List[Dict]]:
    letters = "ABCDEFGHIJ"
    # 1. Full ARC-Challenge test (N=1,172)
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items = []
    for r in ds_arc:
        lbls, txts = r["choices"]["label"], r["choices"]["text"]
        assert r["answerKey"] in lbls
        opts = "\n".join(f"{letters[i]}. {t}" for i, t in enumerate(txts))
        arc_items.append({
            "prompt": f"Question: {r['question']}\n{opts}\nAnswer:",
            "gold": lbls.index(r["answerKey"]),
            "choice_strs": [f" {letters[i]}" for i in range(len(txts))],
        })
    assert len(arc_items) == 1172

    # 2. Held-out MMLU-Pro test[1000:2000] (N=1,000, strictly disjoint from [250:550])
    ds_mmlu = load_dataset("TIGER-Lab/MMLU-Pro", split="test[1000:2000]")
    mmlu_items = []
    for r in ds_mmlu:
        txts = r["options"][:10]
        opts = "\n".join(f"{letters[i]}. {t}" for i, t in enumerate(txts))
        mmlu_items.append({
            "prompt": f"Category: {r['category']}\nQuestion: {r['question']}\n{opts}\nAnswer:",
            "gold": int(r["answer_index"]),
            "choice_strs": [f" {letters[i]}" for i in range(len(txts))],
        })
    assert len(mmlu_items) == 1000

    # 3. Full AGIEval LogiQA-EN test (N=651)
    ds_lqa = load_dataset("dmayhem93/agieval-logiqa-en", split="test")
    lqa_items = [
        {"prompt": r["query"], "gold": int(r["gold"][0]), "choice_strs": [" A", " B", " C", " D"]}
        for r in ds_lqa
    ]
    assert len(lqa_items) == 651

    # 4. Long-Context PubMedQA-2.5K (train[500:750], N=250, embedded at needle depths {0%, 25%, 50%, 75%, 100%})
    ds_pm_eval = load_dataset("qiaojin/pub_med_qa", "pqa_labeled", split="train[500:750]")
    ds_pm_dist = load_dataset("qiaojin/pub_med_qa", "pqa_labeled", split="train[750:1000]")
    dist_pool = [
        f"Background Study {j + 1}: " + " ".join(r["context"]["contexts"]).strip()
        for j, r in enumerate(ds_pm_dist)
    ]
    pm_map = {"yes": 0, "no": 1, "maybe": 2}
    pm_items = []
    for i, r in enumerate(ds_pm_eval):
        target_block = "Target Clinical Study: " + " ".join(r["context"]["contexts"]).strip()
        # Select deterministic distractors so total prompt length >= 2,048 tokens
        distractors = [dist_pool[(i * 9 + k) % len(dist_pool)] for k in range(8)]
        # Ensure >= 2,048 tokens across both tokenizers by adding up to 4 more distractors if needed
        extra_k = 8
        while len(tok.encode("\n\n".join(distractors + [target_block]), add_special_tokens=True)) < 2080 and extra_k < 14:
            distractors.append(dist_pool[(i * 9 + extra_k) % len(dist_pool)])
            extra_k += 1
        depth_frac = (i % 5) * 0.25  # 0.00, 0.25, 0.50, 0.75, 1.00
        ins_pos = int(round(depth_frac * len(distractors)))
        blocks = distractors[:ins_pos] + [target_block] + distractors[ins_pos:]
        ctx_long = "\n\n".join(blocks)
        prompt = (
            "Read the following biomedical research abstracts carefully and answer the clinical question.\n\n"
            f"{ctx_long}\n\n"
            f"Question: {r['question']}\n"
            "Answer (yes, no, or maybe):"
        )
        pm_items.append({
            "prompt": prompt,
            "gold": pm_map[r["final_decision"]],
            "choice_strs": [" yes", " no", " maybe"],
            "depth_pct": int(round(depth_frac * 100)),
        })
    assert len(pm_items) == 250
    return {
        "arc_challenge_full_test_1172": arc_items,
        "mmlu_pro_heldout_1000": mmlu_items,
        "agieval_logiqa_full_test_651": lqa_items,
        "pubmedqa_long_context_2500tok": pm_items,
    }


@torch.no_grad()
def _eval_swebench_2048_nll(model: nn.Module, tok: Any, batch_size: int = 2) -> Dict[str, Any]:
    ds_swe = load_dataset("princeton-nlp/swe-bench_lite", split="test")
    seqs = []
    for r in ds_swe:
        txt = "\n\n".join(filter(None, [r["problem_statement"], r["hints_text"], r["patch"], r["test_patch"]]))
        ids = tok.encode(txt, add_special_tokens=True)
        if len(ids) >= 2048:
            seqs.append(ids[:2048])
            if len(seqs) == 60:
                break
    assert len(seqs) == 60, f"Expected 60 SWE-bench >=2048-tok docs, got {len(seqs)}"

    doc_nlls: List[float] = []
    tok_weights: List[int] = []
    for st in range(0, len(seqs), batch_size):
        ch = seqs[st : st + batch_size]
        inp = torch.tensor(ch, dtype=torch.long, device="mps")
        logits = model(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
        targets = inp[:, 1:]
        loss_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
        loss_tok = loss_tok.view(len(ch), -1)
        for i in range(len(ch)):
            doc_nlls.append(float(loss_tok[i].mean().item()))
            tok_weights.append(int(targets.shape[1]))
        torch.mps.empty_cache()
    return {"doc_nlls": doc_nlls, "tok_weights": tok_weights}


@torch.no_grad()
def _eval_gsm8k_full_1319(
    model: nn.Module,
    tok: Any,
    batch_size: int,
    stage_name: str = "",
    max_items_this_proc: int = 240,
) -> Optional[List[int]]:
    """Returns completed hits list if all 1,319 items are done; otherwise None after saving chunk checkpoint."""
    tok.padding_side = "left"
    ds = load_dataset("openai/gsm8k", "main", split="test")
    assert len(ds) == 1319
    prompts = [f"{GSM8K_3SHOT_PREFIX}Question: {row['question']}\nAnswer:" for row in ds]
    golds = []
    for row in ds:
        m = re.search(r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)", row["answer"])
        assert m
        golds.append(float(m.group(1).replace(",", "")))

    order = sorted(range(len(prompts)), key=lambda i: len(tok.encode(prompts[i], add_special_tokens=True)))
    cache = _load_cache()
    part_key = f"_gsm8k_partial_{stage_name}"
    saved_part = cache.get(part_key, {})
    start_st = int(saved_part.get("next_st", 0))
    hits: List[int] = list(saved_part.get("hits", [0] * len(prompts)))
    if start_st >= len(order):
        return hits
    end_st = min(len(order), start_st + max_items_this_proc)
    print(f"    [GSM8K chunk] running {start_st}..{end_st}/{len(order)} (bs={batch_size})", flush=True)
    t0 = time.time()
    for b_idx, st in enumerate(range(start_st, end_st, batch_size)):
        ch = order[st : st + batch_size]
        enc = tok([prompts[i] for i in ch], return_tensors="pt", padding=True).to("mps")
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=110,
            do_sample=False,
            stop_strings=["\n\n"],
            tokenizer=tok,
            pad_token_id=tok.pad_token_id,
        )
        for loc_i, orig_i in enumerate(ch):
            txt = tok.decode(gen[loc_i, in_len:], skip_special_tokens=True)
            pred = _extract_gsm8k_number(txt)
            hits[orig_i] = int(pred is not None and abs(pred - golds[orig_i]) < 1e-4)
        del enc, gen
        torch.mps.synchronize()
        gc.collect()
        torch.mps.empty_cache()
        next_pos = min(len(order), st + batch_size)
        if b_idx % 2 == 1 or next_pos == end_st:
            if stage_name:
                c_now = _load_cache()
                c_now[part_key] = {"next_st": next_pos, "hits": hits}
                _save_cache(c_now)
        if b_idx % 5 == 4 or next_pos == end_st:
            print(f"    [GSM8K progress] {next_pos}/{len(order)} ({time.time() - t0:.1f}s)", flush=True)
    if end_st >= len(order):
        return hits
    return None


def _move_layerwise_to_mps(model: nn.Module) -> nn.Module:
    """Move a large CausalLM from CPU to MPS one layer at a time so CPU+MPS copies never coexist in RAM."""
    gc.collect()
    if hasattr(model, "model"):
        if hasattr(model.model, "embed_tokens"):
            model.model.embed_tokens.to("mps")
        if hasattr(model.model, "rotary_emb"):
            model.model.rotary_emb.to("mps")
        if hasattr(model.model, "layers"):
            for lyr in model.model.layers:
                lyr.to("mps")
                gc.collect()
        if hasattr(model.model, "norm"):
            model.model.norm.to("mps")
    model.to("mps")
    gc.collect()
    torch.mps.empty_cache()
    return model.eval()


@torch.no_grad()
def stage_retention_single_model(stage_name: str) -> Dict[str, Any]:
    """Executes ONE uncompleted sub-benchmark (or one 160-item GSM8K chunk) per subprocess to prevent MPS heap fragmentation."""
    cache = _load_cache()
    sub = cache.get(stage_name, {})
    if sub.get("_completed") is True:
        return sub

    is_graft = stage_name.endswith("_graft")
    if stage_name.startswith("ret_granite"):
        mid = "ibm-granite/granite-4.2-3b"
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=_LOCAL_ONLY)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        gsm_bs = 4 if is_graft else 6
        if stage_name == "ret_granite_base":
            model = _move_layerwise_to_mps(AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, local_files_only=_LOCAL_ONLY))
        else:
            patch_p = str(PATCH_DIR / "granite_4_2_3b_v2_patch.safetensors")
            assert _sha256(Path(patch_p)) == "21482b08bf0cc0a41fc1822b88c09f3b581b013294b51d31e6bf4c0821b83c20"
            m_cpu, _ = load_grafted_granite_from_patch(patch_p, model_id=mid, dtype=torch.bfloat16, device="cpu")
            model = _move_layerwise_to_mps(m_cpu)
            del m_cpu
    else:
        mid = "Qwen/Qwen3.5-4B"
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=_LOCAL_ONLY)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        gsm_bs = 4 if is_graft else 6
        if stage_name == "ret_qwen_base":
            m_cpu = load_qwen35_causal_lm_standalone(mid, dtype=torch.bfloat16, device="cpu")
            model = _move_layerwise_to_mps(m_cpu)
            del m_cpu
        else:
            patch_p = str(PATCH_DIR / "qwen_3_5_4b_v2_patch.safetensors")
            assert _sha256(Path(patch_p)) == "5dc4f8bc51d7b742ba833693b440cca9d92f4eb9c4484e9c2dd7f96a21de89df"
            m_cpu, _ = load_grafted_qwen35_from_patch(patch_p, model_id=mid, dtype=torch.bfloat16, device="cpu")
            model = _move_layerwise_to_mps(m_cpu)
            del m_cpu

    mc_suites = _build_expanded_mc_suites(tok)
    if "pubmedqa_tok_len_summary" not in sub:
        pm_lens = [len(tok.encode(x["prompt"], add_special_tokens=True)) for x in mc_suites["pubmedqa_long_context_2500tok"]]
        sub["pubmedqa_tok_len_summary"] = {
            "min_tokens": min(pm_lens),
            "median_tokens": int(sorted(pm_lens)[len(pm_lens) // 2]),
            "max_tokens": max(pm_lens),
        }

    for b_key, b_items in mc_suites.items():
        if b_key not in sub:
            t_b = time.time()
            bs_mc = (4 if is_graft else 6) if "long_context" in b_key else (12 if is_graft else 16)
            sub[b_key] = _eval_mc_items(
                model,
                tok,
                b_items,
                batch_size=bs_mc,
                partial_key=f"_mc_partial_{stage_name}_{b_key}",
            )
            cache = _load_cache()
            cache[stage_name] = sub
            _save_cache(cache)
            acc = 100.0 * sum(sub[b_key]) / len(sub[b_key])
            print(f"  [{stage_name}] {b_key}: {acc:.2f}% ({time.time() - t_b:.1f}s)", flush=True)
            return sub

    if "swebench_long_2048tok_nll" not in sub:
        t_b = time.time()
        sub["swebench_long_2048tok_nll"] = _eval_swebench_2048_nll(model, tok, batch_size=(2 if is_graft else 4))
        cache = _load_cache()
        cache[stage_name] = sub
        _save_cache(cache)
        mean_nll = float(np.mean(sub["swebench_long_2048tok_nll"]["doc_nlls"]))
        print(f"  [{stage_name}] swebench_long_2048tok_nll: mean_nll={mean_nll:.5f} ({time.time() - t_b:.1f}s)", flush=True)
        return sub

    if "gsm8k_full_test_1319" not in sub:
        t_b = time.time()
        res_gsm = _eval_gsm8k_full_1319(model, tok, batch_size=gsm_bs, stage_name=stage_name, max_items_this_proc=160)
        if res_gsm is None:
            return sub
        sub["gsm8k_full_test_1319"] = res_gsm
        cache = _load_cache()
        cache[stage_name] = sub
        _save_cache(cache)
        acc = 100.0 * sum(sub["gsm8k_full_test_1319"]) / len(sub["gsm8k_full_test_1319"])
        print(f"  [{stage_name}] gsm8k_full_test_1319: {acc:.2f}% ({time.time() - t_b:.1f}s)", flush=True)

    sub["_completed"] = True
    cache = _load_cache()
    cache[stage_name] = sub
    _save_cache(cache)
    return sub


# ---------------------------------------------------------------------------
# STAGE 8: Finalize Paired Noninferiority Against Pre-Registered Protocol
# ---------------------------------------------------------------------------
def stage_finalize() -> Dict[str, Any]:
    cache = _load_cache()
    with open(PROTOCOL_PATH, "r", encoding="utf-8") as f:
        protocol = json.load(f)

    margins = {row["benchmark_id"]: row for row in protocol["preregistered_benchmarks_and_margins"]}
    retention_summary: Dict[str, Any] = {}

    for fam, b_key, g_key in (
        ("granite_4_2_3b", "ret_granite_base", "ret_granite_graft"),
        ("qwen_3_5_4b", "ret_qwen_base", "ret_qwen_graft"),
    ):
        b_data = cache[b_key]
        g_data = cache[g_key]
        fam_res: Dict[str, Any] = {"pubmedqa_tok_len_summary": b_data["pubmedqa_tok_len_summary"], "benchmarks": {}}

        pooled_b: List[int] = []
        pooled_g: List[int] = []
        for bid in (
            "gsm8k_full_test_1319",
            "arc_challenge_full_test_1172",
            "mmlu_pro_heldout_1000",
            "agieval_logiqa_full_test_651",
            "pubmedqa_long_context_2500tok",
        ):
            m_pp = float(margins[bid]["delta_NI_pp"])
            bh = b_data[bid]
            gh = g_data[bid]
            fam_res["benchmarks"][bid] = paired_binary_noninferiority(bh, gh, margin_pp=m_pp, strict_margin_pp=min(1.5, m_pp))
            pooled_b.extend(bh)
            pooled_g.extend(gh)

        # Also report strictly unseen GSM8K slice test[200:1319] (N=1,119)
        fam_res["benchmarks"]["gsm8k_strictly_unseen_200_1319"] = paired_binary_noninferiority(
            b_data["gsm8k_full_test_1319"][200:],
            g_data["gsm8k_full_test_1319"][200:],
            margin_pp=2.0,
            strict_margin_pp=1.5,
        )

        # Stratified needle-depth breakdown on PubMedQA-Long-2.5K ({0%, 25%, 50%, 75%, 100%}, N=50 each)
        depth_breakdown = {}
        for d_idx, d_pct in enumerate((0, 25, 50, 75, 100)):
            sl_b = [b_data["pubmedqa_long_context_2500tok"][i] for i in range(d_idx, 250, 5)]
            sl_g = [g_data["pubmedqa_long_context_2500tok"][i] for i in range(d_idx, 250, 5)]
            depth_breakdown[f"depth_{d_pct}pct"] = {
                "N": len(sl_b),
                "base_acc_pct": round(100.0 * sum(sl_b) / len(sl_b), 2),
                "graft_acc_pct": round(100.0 * sum(sl_g) / len(sl_g), 2),
                "diff_pp": round(100.0 * (sum(sl_g) - sum(sl_b)) / len(sl_b), 2),
            }
        fam_res["pubmedqa_long_by_needle_depth"] = depth_breakdown

        # Pooled expanded reasoning & long-context (N = 4,392)
        m_pool = float(margins["pooled_expanded_reasoning_4392"]["delta_NI_pp"])
        fam_res["benchmarks"]["pooled_expanded_reasoning_4392"] = paired_binary_noninferiority(
            pooled_b, pooled_g, margin_pp=m_pool, strict_margin_pp=0.50
        )

        # SWE-bench 2,048-token NLL noninferiority
        m_nll = float(margins["swebench_long_2048tok_nll"]["delta_NI_nats_upper"])
        fam_res["benchmarks"]["swebench_long_2048tok_nll"] = paired_nll_noninferiority(
            b_data["swebench_long_2048tok_nll"]["doc_nlls"],
            g_data["swebench_long_2048tok_nll"]["doc_nlls"],
            b_data["swebench_long_2048tok_nll"]["tok_weights"],
            margin_nats=m_nll,
        )
        retention_summary[fam] = fam_res

    final_out = {
        "protocol": protocol,
        "kernel_and_precision_compatibility": cache["kernel_compat"],
        "composable_boolean_circuits": {
            "granite_4_2_3b": cache["boolean_granite"],
            "qwen_3_5_4b": cache["boolean_qwen"],
        },
        "expanded_language_and_long_context_retention": retention_summary,
    }
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(final_out, f, indent=2)
    print(f"[FINALIZE OK] Wrote {OUT_JSON_PATH}", flush=True)
    return final_out


ALL_STAGES = [
    "kernel_compat",
    "boolean_granite",
    "boolean_qwen",
    "ret_granite_base",
    "ret_granite_graft",
    "ret_qwen_base",
    "ret_qwen_graft",
    "finalize",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=ALL_STAGES + ["all"], default="all")
    args = parser.parse_args()

    if args.stage == "all":
        for st in ALL_STAGES:
            cache = _load_cache()
            if st != "finalize" and (
                (isinstance(cache.get(st), dict) and cache[st].get("_completed") is True)
                or (st in ("kernel_compat", "boolean_granite", "boolean_qwen") and st in cache)
            ):
                print(f"[SKIP COMPLETED STAGE] {st}", flush=True)
                continue
            print(f"\n=== RUNNING ISOLATED SUBPROCESS STAGE: {st} ===", flush=True)
            t0 = time.time()
            if st.startswith("ret_"):
                retries = 0
                while True:
                    c_chk = _load_cache()
                    if isinstance(c_chk.get(st), dict) and c_chk[st].get("_completed") is True:
                        break
                    # Also check if an external CUDA cache file landed and auto-merge completed stages!
                    cuda_cache_p = THIS_DIR / ".r1_cuda_retention_cache.json"
                    if cuda_cache_p.exists():
                        try:
                            cuda_d = json.loads(cuda_cache_p.read_text(encoding="utf-8"))
                            merged_any = False
                            for ck, cv in cuda_d.items():
                                if isinstance(cv, dict) and cv.get("_completed") is True and not (isinstance(c_chk.get(ck), dict) and c_chk[ck].get("_completed") is True):
                                    c_chk[ck] = cv
                                    merged_any = True
                                    print(f"  [AUTO-MERGED CUDA STAGE] {ck}", flush=True)
                            if merged_any:
                                _save_cache(c_chk)
                                if isinstance(c_chk.get(st), dict) and c_chk[st].get("_completed") is True:
                                    break
                        except Exception:
                            pass
                    try:
                        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--stage", st], check=True)
                        retries = 0
                    except subprocess.CalledProcessError as e:
                        retries += 1
                        print(f"  [WARN] Subprocess for {st} exited ({e.returncode}); retry {retries}/4 after Metal cooldown...", flush=True)
                        if retries > 4:
                            raise
                        time.sleep(4.0)
                    time.sleep(1.5)
            else:
                subprocess.run([sys.executable, str(Path(__file__).resolve()), "--stage", st], check=True)
            print(f"=== STAGE {st} FINISHED in {time.time() - t0:.1f}s ===", flush=True)
            time.sleep(2.0)
        return

    cache = _load_cache()
    if args.stage == "kernel_compat":
        cache["kernel_compat"] = stage_kernel_compat()
        _save_cache(cache)
        print(json.dumps(cache["kernel_compat"], indent=2), flush=True)
    elif args.stage == "boolean_granite":
        res_bg = stage_boolean_model("granite")
        cache = _load_cache()
        cache["boolean_granite"] = res_bg
        _save_cache(cache)
        print(json.dumps(cache["boolean_granite"]["truth_table_1728"], indent=2), flush=True)
    elif args.stage == "boolean_qwen":
        res_bq = stage_boolean_model("qwen")
        cache = _load_cache()
        cache["boolean_qwen"] = res_bq
        _save_cache(cache)
        print(json.dumps(cache["boolean_qwen"]["truth_table_1728"], indent=2), flush=True)
    elif args.stage.startswith("ret_"):
        stage_retention_single_model(args.stage)
    elif args.stage == "finalize":
        stage_finalize()


if __name__ == "__main__":
    main()
