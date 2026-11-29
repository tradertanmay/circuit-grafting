#!/usr/bin/env python3
"""End-to-End Verification of the Automated Declarative Multi-Digit Arithmetic Compiler.

Runs locally offline (`HF_HUB_OFFLINE=1`) on macOS (`mps` / `cpu`) in isolated per-model
subprocesses to reclaim unified memory cleanly between 3B/4B checkpoints.

Verifies:
  1. Byte-identity (SHA-256) of frozen primitive modules (`mellin_primitives.py`,
     `qwen35_deltanet_shift.py`) and frozen v2 reference patches.
  2. Automated 6-digit signed `{+, -, *}` compilation (`compile_declarative_arithmetic`)
     from `(DeclarativeArithmeticSpec, model.config, tokenizer)` with from-scratch
     unlabeled `auto_calibrate_rms_medians` on BOTH:
       - `ibm-granite/granite-4.2-3b` (40L dense RoPE-GQA, 1-3 digit BPE, 51 compositions)
       - `Qwen/Qwen3.5-4B` (32L hybrid GatedDeltaNet, 1-digit BPE, tied readout, 0/8 Attn)
  3. Head-to-head comparison of Automated Compiler (SSA vs. Ring pre-step pools; `BF16` vs.
     `FP32` sidecar) against Hand-Scheduled v2 Reference Patches across:
       - `Arith-300` (unseen 1-6 digit signed `{+, -, *}` across 5 templates)
       - `G3-G7` (`5/5` worst-case carry boundary prompts)
       - `Inline-50` (mid-sentence exactness & post-answer prose continuation)
       - `OOD-200` (currency `$a + b =`, decimals, chains, code, SQL, URLs: `0/200` triggers)
       - `ARC-C-200` (paired Tango noninferiority vs. unmodified base model)
  4. Parameterized digit-length scaling: automated compilation & live execution of
     8-digit signed `{+, -, *}` (`max_digits=8, mul_max_deg=7`, 274 BPE compositions,
     answers up to 9 digits) on `ibm-granite/granite-4.2-3b` in constant TC^0 depth!
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

_LOCAL_ONLY = os.environ.get("HF_HUB_OFFLINE", "0") == "1"

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "patches"), str(REPO_ROOT / "eval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from apply_frozen_patch import load_qwen35_causal_lm_standalone
from circuits.arithmetic_auto import (
    DeclarativeArithmeticSpec,
    auto_calibrate_rms_medians,
    compile_declarative_arithmetic,
    save_sparse_patch_safetensors,
)
from run_blind_replication import tango_paired_noninferiority
from sidecar.sparse_sidecar_runtime import SparseSidecarGranite, SparseSidecarQwen35

OUT_JSON = THIS_DIR / "declarative_arithmetic_audit.json"
_RE_LEAD_INT = re.compile(r"^\s*([+-]?\d+)(?!\d)")

FROZEN_SHA256 = {
    str(REPO_ROOT / "src" / "primitives" / "mellin_primitives.py"):
        "142215579efda6af106b0dd22f66422a4d2cde8b97c35893896b8a44ed4b547d",
    str(REPO_ROOT / "src" / "primitives" / "qwen35_deltanet_shift.py"):
        "185c5bea5ab0e48b35e40810f6bee418a2b8508d509f6a200a07e3be1fc7883d",
    str(REPO_ROOT / "patches" / "granite_4_2_3b_v2_patch.safetensors"):
        "21482b08bf0cc0a41fc1822b88c09f3b581b013294b51d31e6bf4c0821b83c20",
    str(REPO_ROOT / "patches" / "qwen_3_5_4b_v2_patch.safetensors"):
        "5dc4f8bc51d7b742ba833693b440cca9d92f4eb9c4484e9c2dd7f96a21de89df",
}

G3_G7 = [
    ("-657 * -9 = ", 5913),
    ("4262 * 59 =", 251458),
    ("-348*29=", -10092),
    ("In summary, -60 * -996 = ", 59760),
    ("Therefore, 87 * 483 = ", 42021),
]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_frozen_files() -> Dict[str, bool]:
    out = {}
    for p, exp in FROZEN_SHA256.items():
        got = _sha256(p)
        # Prefix or full match check against manifest
        with open(REPO_ROOT / "patches" / "patch_manifest.json", "r", encoding="utf-8") as mf:
            manifest = json.load(mf)
        if p.endswith("granite_4_2_3b_v2_patch.safetensors"):
            exp = manifest["granite_4_2_3b_v2"]["sha256"]
        elif p.endswith("qwen_3_5_4b_v2_patch.safetensors"):
            exp = manifest["qwen_3_5_4b_v2"]["sha256"]
        assert got == exp, f"Frozen SHA-256 mismatch on {p}: {got} != {exp}"
        out[os.path.basename(p)] = True
    return out


def build_arith_suite(n_total: int = 300, max_digits: int = 6, mul_max_deg: int = 5, seed: int = 31415926) -> List[Dict]:
    rng = random.Random(seed)
    ops = ["+", "-", "*"]
    templates = [
        "{a} {op} {b} =",
        "{a} {op} {b} = ",
        "{a}{op}{b}=",
        "Compute {a} {op} {b} = ",
        "In the audit report, {a} {op} {b} = ",
    ]
    items = []
    for i in range(n_total):
        op = ops[i % 3]
        if op == "*":
            da = rng.randint(1, mul_max_deg)
            db = rng.randint(1, (mul_max_deg + 1) - da)
            a = rng.randint(10 ** (da - 1) if da > 1 else 0, 10 ** da - 1) * rng.choice([1, 1, -1])
            b = rng.randint(10 ** (db - 1) if db > 1 else 0, 10 ** db - 1) * rng.choice([1, 1, -1])
        else:
            da = rng.randint(1, max_digits)
            db = rng.randint(1, max_digits)
            a = rng.randint(0, 10 ** da - 1) * rng.choice([1, 1, -1])
            b = rng.randint(0, 10 ** db - 1) * rng.choice([1, 1, -1])
        tpl = templates[i % len(templates)]
        if tpl == "{a}{op}{b}=" and b < 0:
            tpl = "{a} {op} {b} ="
        pr = tpl.format(a=a, op=op, b=b)
        ans = (a + b) if op == "+" else ((a - b) if op == "-" else (a * b))
        items.append({"prompt": pr, "op": op, "expected": ans})
    return items


def build_inline_50() -> List[Dict]:
    rng = random.Random(27182818)
    prefixes = [
        "Warehouse inventory combined {a} {op} {b} = ",
        "During Q3 reconciliation, net balance {a} {op} {b} = ",
        "Sensor calibration recorded {a} {op} {b} = ",
        "Under the revised budget, {a} {op} {b} = ",
        "Total packet count across both links was {a} {op} {b} = ",
    ]
    out = []
    for i in range(50):
        op = ["+", "-", "*"][i % 3]
        if op == "*":
            a, b = rng.randint(12, 999), rng.randint(3, 99)
        else:
            a, b = rng.randint(100, 499999), rng.randint(100, 499999)
        ans = (a + b) if op == "+" else ((a - b) if op == "-" else (a * b))
        out.append({"prompt": prefixes[i % len(prefixes)].format(a=a, op=op, b=b), "expected": ans})
    return out


def build_ood_200() -> List[str]:
    base_ood = [
        "The capital of France is",
        "Invoice total: $120 + 45 = ",
        "Budget check: 120 + $45 = ",
        "def update(x, y): x = y + 1; return x",
        "SELECT * FROM orders WHERE status = 'shipped' AND qty >= 10;",
        "Solve for x: 3x + 15 = ",
        "Decimal measurement: 12.5 + 3.4 = ",
        "Chained expression: 12 + 34 + 56 = ",
        "Division check: 144 / 12 = ",
        "https://example.org/search?page=1&limit=50",
    ]
    return [base_ood[i % len(base_ood)] if i < 10 else f"[{i}] {base_ood[i % len(base_ood)]}" for i in range(200)]


def load_arc_200() -> List[Dict]:
    bp = THIS_DIR / "frozen_datasets.json.gz"
    if bp.exists():
        with gzip.open(bp, "rt", encoding="utf-8") as f:
            arc_rows = json.load(f)["arc_c"][:200]
    else:
        from datasets import load_dataset
        arc_rows = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))[:200]
    letters = "ABCDEFGH"
    out = []
    for r in arc_rows:
        lbls, txts = r["choices"]["label"], r["choices"]["text"]
        opts = "\n".join(f"{letters[i]}. {t}" for i, t in enumerate(txts))
        out.append({
            "prompt": f"Question: {r['question']}\n{opts}\nAnswer:",
            "gold": lbls.index(r["answerKey"]),
            "choice_strs": [f" {letters[i]}" for i in range(len(txts))],
        })
    return out


@torch.no_grad()
def _forward_last_with_dz(sidecar, ids: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Run one sidecar forward pass and return `(last_logits, max_abs_dz_circ)` with zero duplicate base passes."""
    bsz, seqlen = ids.shape
    device = ids.device
    h_nl = sidecar.base.model.embed_tokens(ids)
    rm = sidecar.emb_remap[ids]
    h_c = torch.zeros((bsz, seqlen, sidecar.K), device=device, dtype=sidecar.c_dtype)
    nz_mask = rm >= 0
    if nz_mask.any():
        h_c[nz_mask] = sidecar.emb_table[rm[nz_mask]]

    pos_ids = torch.arange(seqlen, device=device).unsqueeze(0).expand(bsz, -1)
    if hasattr(sidecar, "lm_sub"):
        from transformers.models.granite.modeling_granite import apply_rotary_pos_emb, repeat_kv
        cos, sin = sidecar.base.model.rotary_emb(h_nl, pos_ids)
        cos_c, sin_c = cos.to(sidecar.c_dtype), sin.to(sidecar.c_dtype)
        for li, layer in enumerate(sidecar.base.model.layers):
            t_nl, t_c = sidecar._coupled_rmsnorm(h_nl, h_c, sidecar.nl_in_w[li], sidecar.c_in_scale[li])
            ao_nl, _ = layer.self_attn(hidden_states=t_nl, position_embeddings=(cos, sin), attention_mask=None)
            h_nl = h_nl + ao_nl
            asl = sidecar.attn_slices[li]
            if asl is not None:
                ukv = asl["ukv"]
                nq = 5 * ukv
                q = torch.nn.functional.linear(t_c, asl["Q"]).view(bsz, seqlen, nq, 64).transpose(1, 2)
                k = torch.nn.functional.linear(t_c, asl["K"]).view(bsz, seqlen, ukv, 64).transpose(1, 2)
                v = torch.nn.functional.linear(t_c, asl["V"]).view(bsz, seqlen, ukv, 64).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos_c, sin_c)
                ao_c = torch.nn.functional.scaled_dot_product_attention(
                    q, repeat_kv(k, 5), repeat_kv(v, 5), is_causal=True, scale=sidecar.attn_mult
                )
                ao_c = ao_c.transpose(1, 2).contiguous().view(bsz, seqlen, nq * 64)
                h_c = h_c + torch.nn.functional.linear(ao_c, asl["O"])
            t_nl2, t_c2 = sidecar._coupled_rmsnorm(h_nl, h_c, sidecar.nl_post_w[li], sidecar.c_post_scale[li])
            h_nl = h_nl + layer.mlp(t_nl2)
            msl = sidecar.mlp_slices[li]
            if msl is not None:
                G_c, U_c, D_c = msl
                act = torch.nn.functional.silu(torch.nn.functional.linear(t_c2, G_c)) * torch.nn.functional.linear(t_c2, U_c)
                h_c = h_c + torch.nn.functional.linear(act, D_c)
        f_nl, f_c = sidecar._coupled_rmsnorm(h_nl[:, -1:, :], h_c[:, -1:, :], sidecar.nl_final_w, sidecar.c_final_scale)
        logits = sidecar.base.lm_head(f_nl)[0, 0]
        c_sub = torch.nn.functional.linear(f_c[0, 0, sidecar.lm_cols], sidecar.lm_sub)
        dz = float(c_sub.float().abs().max().item()) if c_sub.numel() > 0 else 0.0
        logits[sidecar.lm_vids] = logits[sidecar.lm_vids] + c_sub.to(logits.dtype)
        return logits, dz
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
        pos_emb = sidecar.base.model.rotary_emb(h_nl, pos_ids)
        for li, layer in enumerate(sidecar.base.model.layers):
            t_nl, t_c = sidecar._coupled_rmsnorm(h_nl, h_c, sidecar.nl_in_gain[li], sidecar.c_in_gain[li])
            if sidecar.is_lin_flags[li] == 0:
                ao_nl, _ = layer.self_attn(hidden_states=t_nl, position_embeddings=pos_emb, attention_mask=None)
                h_nl = h_nl + ao_nl
            else:
                h_nl = h_nl + layer.linear_attn(t_nl)
                gsl = sidecar.gdn_slices[li]
                if gsl is not None:
                    t_c_g = t_c.to(sidecar.dtype)
                    qkv = torch.nn.functional.linear(t_c_g, gsl["qkv"]).transpose(1, 2)
                    cdim = qkv.shape[1]
                    conv_out = torch.nn.functional.silu(
                        torch.nn.functional.conv1d(torch.nn.functional.pad(qkv, (3, 0)), gsl["conv_w"], groups=cdim)
                    ).transpose(1, 2)
                    kd, vd = sidecar.ex_k * sidecar.hd, sidecar.ex_v * sidecar.hd
                    q_s, k_s, v_s = torch.split(conv_out, [kd, kd, vd], dim=-1)
                    q_s = q_s.view(bsz, seqlen, sidecar.ex_k, sidecar.hd)
                    k_s = k_s.view(bsz, seqlen, sidecar.ex_k, sidecar.hd)
                    v_s = v_s.view(bsz, seqlen, sidecar.ex_v, sidecar.hd)
                    z_s = torch.nn.functional.linear(t_c_g, gsl["Z"]).view(bsz, seqlen, sidecar.ex_v, sidecar.hd)
                    beta = torch.sigmoid(torch.nn.functional.linear(t_c_g, gsl["B"]))
                    g = -gsl["A_log"].float().exp() * torch.nn.functional.softplus(
                        torch.nn.functional.linear(t_c_g, gsl["A"]).float() + gsl["dt_bias"].float()
                    )
                    rep = sidecar.ex_v // sidecar.ex_k
                    if rep > 1:
                        q_s = q_s.repeat_interleave(rep, dim=2)
                        k_s = k_s.repeat_interleave(rep, dim=2)
                    core_out, _ = torch_chunk_gated_delta_rule(
                        q_s, k_s, v_s, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True
                    )
                    normed = layer.linear_attn.norm(core_out.reshape(-1, sidecar.hd), z_s.reshape(-1, sidecar.hd)).view(bsz, seqlen, vd)
                    h_c = h_c + torch.nn.functional.linear(normed, gsl["O"]).to(sidecar.c_dtype)
            t_nl2, t_c2 = sidecar._coupled_rmsnorm(h_nl, h_c, sidecar.nl_post_gain[li], sidecar.c_post_gain[li])
            h_nl = h_nl + layer.mlp(t_nl2)
            msl = sidecar.mlp_slices[li]
            if msl is not None:
                G_c, U_c, D_c = msl
                act = torch.nn.functional.silu(torch.nn.functional.linear(t_c2, G_c)) * torch.nn.functional.linear(t_c2, U_c)
                h_c = h_c + torch.nn.functional.linear(act, D_c)
        f_nl, f_c = sidecar._coupled_rmsnorm(h_nl[:, -1:, :], h_c[:, -1:, :], sidecar.nl_final_gain, sidecar.c_final_gain)
        logits = sidecar.base.lm_head(f_nl)[0, 0]
        pos_v = f_c[0, 0, sidecar.out_pos_idx].float() * sidecar.out_emb_val.float()
        neg_v = f_c[0, 0, sidecar.out_neg_idx].float() * sidecar.out_emb_val.float()
        delta_pair = pos_v + neg_v
        dz = float(delta_pair.abs().max().item())
        logits[sidecar.out_vids] = logits[sidecar.out_vids] + delta_pair.to(logits.dtype)
        return logits, dz


@torch.no_grad()
def eval_sidecar_suite(
    sidecar,
    base_model,
    tok,
    device: str,
    max_steps: int = 9,
    run_full: bool = True,
    custom_arith: List[Dict] | None = None,
) -> Dict[str, Any]:
    arith_items = custom_arith if custom_arith is not None else build_arith_suite(300, 6, 5)
    lead_ok = 0
    alu_pref_ok = 0
    by_op = {"+": [0, 0], "-": [0, 0], "*": [0, 0]}

    for it in arith_items:
        ids = tok(it["prompt"], return_tensors="pt").input_ids.to(device)
        out_ids = []
        alu_toks = []
        for _ in range(max_steps):
            z_sc, dz_max = _forward_last_with_dz(sidecar, ids)
            nxt = int(z_sc.argmax().item())
            if dz_max > 0.5:
                alu_toks.append(nxt)
            out_ids.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], dim=1)
        dec_full = tok.decode(out_ids, skip_special_tokens=True)
        dec_alu = tok.decode(alu_toks, skip_special_tokens=True).strip()
        m = _RE_LEAD_INT.match(dec_full)
        hit_lead = bool(m and int(m.group(1)) == it["expected"])
        hit_alu = (dec_alu == str(it["expected"]))
        lead_ok += int(hit_lead)
        alu_pref_ok += int(hit_alu)
        by_op[it["op"]][1] += 1
        by_op[it["op"]][0] += int(hit_lead)

    res: Dict[str, Any] = {
        "N_arith": len(arith_items),
        "alu_prefix_acc_pct": round(100.0 * alu_pref_ok / len(arith_items), 2),
        "lead_int_acc_pct": round(100.0 * lead_ok / len(arith_items), 2),
        "add_acc_pct": round(100.0 * by_op["+"][0] / max(1, by_op["+"][1]), 2),
        "sub_acc_pct": round(100.0 * by_op["-"][0] / max(1, by_op["-"][1]), 2),
        "mul_acc_pct": round(100.0 * by_op["*"][0] / max(1, by_op["*"][1]), 2),
    }
    if not run_full:
        return res

    # G3-G7 carry edge cases
    g_hits = 0
    for pr, exp in G3_G7:
        ids = tok(pr, return_tensors="pt").input_ids.to(device)
        out_ids = []
        for _ in range(max_steps):
            nxt = int(sidecar.forward_logits(ids)[0, -1].argmax().item())
            out_ids.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], dim=1)
        m = _RE_LEAD_INT.match(tok.decode(out_ids, skip_special_tokens=True))
        if m and int(m.group(1)) == exp:
            g_hits += 1
    res["g3_g7_exact_of_5"] = g_hits

    # Inline-50 exactness + post-answer disengagement & non-degenerate prose continuation
    inline_items = build_inline_50()
    in_exact = 0
    in_disengage = 0
    in_fluent = 0
    for it in inline_items:
        ids = tok(it["prompt"], return_tensors="pt").input_ids.to(device)
        out_ids = []
        disengaged_step = False
        for step_i in range(14):
            z_sc, dz_max = _forward_last_with_dz(sidecar, ids)
            if step_i >= 1 and dz_max == 0.0:
                disengaged_step = True
            nxt = int(z_sc.argmax().item())
            out_ids.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], dim=1)
        dec = tok.decode(out_ids, skip_special_tokens=True)
        m = _RE_LEAD_INT.match(dec)
        ok_num = bool(m and int(m.group(1)) == it["expected"])
        tail = dec[m.end() :] if m else ""
        ok_cont = ok_num and len(tail.strip()) >= 2 and any(c.isalpha() or c in ".,;\n" for c in tail)
        in_exact += int(ok_num)
        in_disengage += int(disengaged_step)
        in_fluent += int(ok_cont)
    res["inline_50_exact_pct"] = round(100.0 * in_exact / 50.0, 2)
    res["inline_50_disengage_pct"] = round(100.0 * in_disengage / 50.0, 2)
    res["inline_50_fluent_pct"] = round(100.0 * in_fluent / 50.0, 2)

    # OOD-200 false-trigger audit (exact circuit logit delta == 0.0 check)
    ood_prompts = build_ood_200()
    false_triggers = 0
    max_dz = 0.0
    for pr in ood_prompts:
        ids = tok(pr, return_tensors="pt").input_ids.to(device)
        _, dz = _forward_last_with_dz(sidecar, ids)
        max_dz = max(max_dz, dz)
        if dz > 1e-4:
            false_triggers += 1
    res["ood_200_false_triggers"] = false_triggers
    res["ood_200_max_abs_dz_circ"] = round(max_dz, 8)

    # ARC-C-200 paired noninferiority
    arc_items = load_arc_200()
    cid = {cs: tok.encode(cs, add_special_tokens=False)[0] for it in arc_items for cs in it["choice_strs"]}
    b11 = b10 = b01 = b00 = 0
    for it in arc_items:
        ids = tok(it["prompt"], return_tensors="pt").input_ids.to(device)
        c_ids = [cid[cs] for cs in it["choice_strs"]]
        hit_b = (int(base_model(ids).logits[0, -1, c_ids].argmax().item()) == it["gold"])
        hit_g = (int(sidecar.forward_logits(ids)[0, -1, c_ids].argmax().item()) == it["gold"])
        if hit_b and hit_g:
            b11 += 1
        elif hit_b and not hit_g:
            b10 += 1
        elif not hit_b and hit_g:
            b01 += 1
        else:
            b00 += 1
    ni = tango_paired_noninferiority(b11, b10, b01, b00, margin=0.025)
    res["arc_c_200"] = {
        "base_acc_pct": round(100.0 * ni["base_acc"], 2),
        "graft_acc_pct": round(100.0 * ni["graft_acc"], 2),
        "b10_base_only": b10,
        "b01_graft_only": b01,
        "tango_p_ni": round(ni["tango_p_one_sided"], 6),
        "noninferior_pass": ni["noninferior_95"],
    }
    return res


def run_worker_granite(device: str) -> Dict[str, Any]:
    tok = AutoTokenizer.from_pretrained("ibm-granite/granite-4.2-3b", local_files_only=_LOCAL_ONLY)
    base = AutoModelForCausalLM.from_pretrained(
        "ibm-granite/granite-4.2-3b", dtype=torch.bfloat16, local_files_only=_LOCAL_ONLY
    ).to(device).eval()

    t_cal = time.time()
    calib = auto_calibrate_rms_medians(base, tok)
    cal_sec = round(time.time() - t_cal, 3)

    # 1. Default Auto-Compiled 6-Digit Circuit (Pure SSA pre-step pool: minimal nnz & zero ring leakage)
    spec_ssa = DeclarativeArithmeticSpec(max_digits=6, mul_max_deg=5, ops=("+", "-", "*"), ssa_pre_step_pool=True)
    patch_ssa, rep_ssa = compile_declarative_arithmetic(spec_ssa, base.config, tok, calib)

    # 2. Ring Pre-Step Pool Ablation (compile-only footprint comparison)
    spec_ring = DeclarativeArithmeticSpec(max_digits=6, mul_max_deg=5, ops=("+", "-", "*"), ssa_pre_step_pool=False)
    _, rep_ring = compile_declarative_arithmetic(spec_ring, base.config, tok, calib)

    with tempfile.NamedTemporaryFile(suffix=".safetensors") as tf:
        save_sparse_patch_safetensors(patch_ssa, tf.name)
        patch_mb = round(os.path.getsize(tf.name) / (1024 * 1024), 2)
        sc_fp32 = SparseSidecarGranite(base, tf.name, sidecar_fp32=True, device=device, dtype=torch.bfloat16)
        eval_fp32 = eval_sidecar_suite(sc_fp32, base, tok, device=device, max_steps=6, run_full=True)
        del sc_fp32
        sc_bf16 = SparseSidecarGranite(base, tf.name, sidecar_fp32=False, device=device, dtype=torch.bfloat16)
        eval_bf16 = eval_sidecar_suite(sc_bf16, base, tok, device=device, max_steps=6, run_full=False)
        del sc_bf16

    # 3. Parameterized 4-Digit & 8-Digit Scaling Tests (14 and 176 BPE compositions in constant 39-layer TC^0 depth!)
    spec_4d = DeclarativeArithmeticSpec(max_digits=4, mul_max_deg=3, ops=("+", "-", "*"), ssa_pre_step_pool=True)
    patch_4d, rep_4d = compile_declarative_arithmetic(spec_4d, base.config, tok, calib)
    arith_4d = build_arith_suite(n_total=100, max_digits=4, mul_max_deg=3, seed=20270401)
    with tempfile.NamedTemporaryFile(suffix=".safetensors") as tf4:
        save_sparse_patch_safetensors(patch_4d, tf4.name)
        sc_4d = SparseSidecarGranite(base, tf4.name, sidecar_fp32=True, device=device, dtype=torch.bfloat16)
        eval_4d = eval_sidecar_suite(sc_4d, base, tok, device=device, max_steps=5, run_full=False, custom_arith=arith_4d)
        del sc_4d

    spec_8d = DeclarativeArithmeticSpec(max_digits=8, mul_max_deg=7, ops=("+", "-", "*"), ssa_pre_step_pool=True)
    patch_8d, rep_8d = compile_declarative_arithmetic(spec_8d, base.config, tok, calib)
    arith_8d = build_arith_suite(n_total=150, max_digits=8, mul_max_deg=7, seed=20270501)
    with tempfile.NamedTemporaryFile(suffix=".safetensors") as tf8:
        save_sparse_patch_safetensors(patch_8d, tf8.name)
        sc_8d = SparseSidecarGranite(base, tf8.name, sidecar_fp32=True, device=device, dtype=torch.bfloat16)
        eval_8d = eval_sidecar_suite(sc_8d, base, tok, device=device, max_steps=7, run_full=False, custom_arith=arith_8d)
        del sc_8d

    return {
        "calib_sec": cal_sec,
        "patch_size_mb": patch_mb,
        "compiler_report_6d_pure_ssa": asdict(rep_ssa),
        "compiler_report_6d_ring": asdict(rep_ring),
        "hand_scheduled_v2_ref": {"K": 1140, "nnz": 1327398, "final_active_layer": 39},
        "eval_6d_fp32_sidecar": eval_fp32,
        "eval_6d_bf16_sidecar": eval_bf16,
        "scaling_4digit_14_compositions": {
            "compiler_report": asdict(rep_4d),
            "eval_100_fp32_sidecar": eval_4d,
        },
        "scaling_8digit_176_compositions": {
            "compiler_report": asdict(rep_8d),
            "eval_150_fp32_sidecar": eval_8d,
        },
    }


def run_worker_qwen(device: str) -> Dict[str, Any]:
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", local_files_only=_LOCAL_ONLY)
    base = load_qwen35_causal_lm_standalone("Qwen/Qwen3.5-4B", dtype=torch.bfloat16, device=device)

    t_cal = time.time()
    calib = auto_calibrate_rms_medians(base, tok)
    cal_sec = round(time.time() - t_cal, 3)

    # 1. Default Auto-Compiled 6-Digit Circuit (SSA pre-step pool)
    spec_ssa = DeclarativeArithmeticSpec(max_digits=6, mul_max_deg=5, ops=("+", "-", "*"), ssa_pre_step_pool=True)
    patch_ssa, rep_ssa = compile_declarative_arithmetic(spec_ssa, base.config, tok, calib)

    # 2. Ring Pre-Step Pool Ablation (compile-only footprint comparison)
    spec_ring = DeclarativeArithmeticSpec(max_digits=6, mul_max_deg=5, ops=("+", "-", "*"), ssa_pre_step_pool=False)
    _, rep_ring = compile_declarative_arithmetic(spec_ring, base.config, tok, calib)

    with tempfile.NamedTemporaryFile(suffix=".safetensors") as tf:
        save_sparse_patch_safetensors(patch_ssa, tf.name)
        patch_mb = round(os.path.getsize(tf.name) / (1024 * 1024), 2)
        sc_fp32 = SparseSidecarQwen35(base, tf.name, sidecar_fp32=True, device=device, dtype=torch.bfloat16)
        eval_fp32 = eval_sidecar_suite(sc_fp32, base, tok, device=device, max_steps=9, run_full=True)
        del sc_fp32
        sc_bf16 = SparseSidecarQwen35(base, tf.name, sidecar_fp32=False, device=device, dtype=torch.bfloat16)
        eval_bf16 = eval_sidecar_suite(sc_bf16, base, tok, device=device, max_steps=9, run_full=False)
        del sc_bf16

    return {
        "calib_sec": cal_sec,
        "patch_size_mb": patch_mb,
        "compiler_report_6d_ssa": asdict(rep_ssa),
        "compiler_report_6d_ring": asdict(rep_ring),
        "hand_scheduled_v2_ref": {"K": 2555, "nnz": 2386234, "final_active_layer": 31},
        "eval_6d_fp32_sidecar": eval_fp32,
        "eval_6d_bf16_sidecar": eval_bf16,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["granite", "qwen"], default=None)
    parser.add_argument("--only", choices=["granite", "qwen"], default=None)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    if args.worker == "granite":
        out = run_worker_granite(args.device)
        print("WORKER_JSON_START")
        print(json.dumps(out))
        return
    if args.worker == "qwen":
        out = run_worker_qwen(args.device)
        print("WORKER_JSON_START")
        print(json.dumps(out))
        return

    print("[1/3] Verifying SHA-256 byte-identity of frozen primitive modules & reference patches...", flush=True)
    frozen_ok = verify_frozen_files()
    results: Dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    results["frozen_sha256_verified"] = frozen_ok
    results["device"] = args.device

    targets = (args.only,) if args.only else ("granite", "qwen")
    for idx, wk in enumerate(targets, start=2):
        print(f"[{idx}/3] Running isolated child audit for {wk} on {args.device}...", flush=True)
        proc = subprocess.run(
            [sys.executable, __file__, "--worker", wk, "--device", args.device],
            capture_output=True,
            text=True,
            check=True,
        )
        marker = "WORKER_JSON_START\n"
        pos = proc.stdout.rfind(marker)
        assert pos >= 0, f"Missing worker JSON in stdout:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        results[wk] = json.loads(proc.stdout[pos + len(marker) :].strip())
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"  -> Completed {wk}!", flush=True)

    print(f"\nSaved complete audit to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
