#!/usr/bin/env python3
"""Portable External Multi-Lab / Linux-CUDA Blind Replication & Kernel Audit Suite.

Executes the complete independent blind evaluation on external Linux + NVIDIA CUDA
(or MPS / CPU) hardware from ONLY the frozen sparse `.safetensors` patches:
  - ZERO imports, reads, or path references to compiler modules (`circuits` / `circuit_grafting.circuits`).
  - Verifies SHA-256 digests and exact byte sizes of both frozen sparse patches.
  - Runs the full blind evaluation suite under fixed evaluation seeds (31415926, 27182818):
      1. N = 600 unseen signed 1-6 digit arithmetic across 4 correctness levels
         (ALU-Prefix, Lead-Int, Strict Non-Decimal [All & Prose], Base vs. Graft).
      2. N = 40 contextual inline mid-sentence resumption + post-answer disengagement.
      3. N = 1,000 wild-corpus + adversarial out-of-domain false-trigger audit.
      4. Paired Tango (1998) noninferiority across ARC-Easy [300:500], BoolQ [300:500],
         and 3-shot GSM8K [200:260].
      5. IEEE 754 FP32 (`allow_tf32 = False`) carry-ULP verification on Granite G3-G7.
      6. Hardware latency, throughput, VRAM (Base, Ragged-MLP, and Uniform-HF including
         13.18B Qwen 3.5), and CUDA SiLU / cuBLAS FMA tied-readout kernel verification.
"""

import argparse
import collections
import gc
import glob
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
_FORBIDDEN_COMPILER_MODS = ("circuits.", "circuit_grafting.circuits")
assert not any(m.startswith(_FORBIDDEN_COMPILER_MODS) for m in sys.modules), "Compiler module loaded"

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Qwen3_5ForCausalLM

EVAL_SEEDS = (31415926, 27182818)
Z_95_TWO_SIDED = 1.959963984540054
Z_95_ONE_SIDED = 1.6448536269514722
_RE_STRICT_INT = re.compile(r"^\s*([+-]?\d+)(?!(?:\d|\.\d))")
_RE_INT_ALLOW_DEC = re.compile(r"^\s*([+-]?\d+)(?!\d)")


# ---------------------------------------------------------------------------
# 1. STATISTICAL FUNCTIONS (WILSON 1927 & TANGO 1998)
# ---------------------------------------------------------------------------
def wilson_ci_95(k: int, n: int, z: float = Z_95_TWO_SIDED) -> Tuple[float, float]:
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    rad = (z / denom) * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))
    lo = 0.0 if k == 0 else max(0.0, center - rad)
    hi = 1.0 if k == n else min(1.0, center + rad)
    return (lo, hi)


def _tango_phi_mle(n: int, b10: int, b01: int, delta: float) -> float:
    a = 2.0 * n
    b = 2.0 * n * delta - b01 * (1.0 + delta) - b10 * (1.0 - delta)
    c = -b10 * delta * (1.0 - delta)
    disc = max(0.0, b * b - 4.0 * a * c)
    phi = (-b + math.sqrt(disc)) / (2.0 * a)
    return min(max(phi, max(0.0, -delta)), 0.5 * (1.0 - delta))


def tango_score_z(n: int, b10: int, b01: int, delta: float) -> float:
    phi = _tango_phi_mle(n, b10, b01, delta)
    var_num = max(0.0, 2.0 * phi + delta * (1.0 - delta))
    num = (b01 - b10) - n * delta
    if var_num <= 1e-30:
        return 0.0 if abs(num) <= 1e-15 else math.copysign(1e15, num)
    return num / math.sqrt(n * var_num)


def tango_paired_noninferiority(b11: int, b10: int, b01: int, b00: int, margin: float) -> Dict[str, Any]:
    n = b11 + b10 + b01 + b00
    p_base = (b11 + b10) / n
    p_graft = (b11 + b01) / n
    diff = (b01 - b10) / n
    z_ni = tango_score_z(n, b10, b01, -margin)
    p_val_one_sided = 0.5 * math.erfc(z_ni / math.sqrt(2.0))
    if b10 == n:
        lb_95 = -1.0
    else:
        lo, hi = -1.0 + 1e-15, diff
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if tango_score_z(n, b10, b01, mid) > Z_95_ONE_SIDED:
                lo = mid
            else:
                hi = mid
        lb_95 = 0.5 * (lo + hi)
    return {
        "N": n,
        "b11": b11,
        "b10_base_only": b10,
        "b01_graft_only": b01,
        "b00": b00,
        "base_acc": p_base,
        "graft_acc": p_graft,
        "diff_pp": diff * 100.0,
        "margin_pp": margin * 100.0,
        "tango_p_one_sided": p_val_one_sided,
        "tango_95_lower_bound_pp": lb_95 * 100.0,
        "noninferior_95": bool(lb_95 > -margin),
    }


# ---------------------------------------------------------------------------
# 2. PORTABLE PATCH LOADERS (IDENTICAL LOGIC TO apply_frozen_patch.py)
# ---------------------------------------------------------------------------
def _unpack(p: dict, prefix: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    shape = tuple(int(x) for x in p[f"{prefix}.shape"].tolist())
    out = torch.zeros(shape, dtype=torch.float32)
    idx = p[f"{prefix}.idx"].long()
    if idx.numel() > 0:
        out[idx[:, 0], idx[:, 1]] = p[f"{prefix}.val"]
    return out.to(dtype)


def sha256_and_size(path: str) -> Tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


@torch.no_grad()
def load_qwen35_standalone(model_id: str, dtype: torch.dtype, device: str, local_only: bool) -> nn.Module:
    snap_dir = snapshot_download(
        repo_id=model_id,
        local_files_only=local_only,
        allow_patterns=["*.json", "tokenizer*", "*.tiktoken", "vocab*", "merges*", "*.safetensors"],
    )
    full_cfg = AutoConfig.from_pretrained(snap_dir, local_files_only=True)
    tcfg = full_cfg.text_config
    tcfg.tie_word_embeddings = True
    tcfg._attn_implementation = "sdpa"
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = Qwen3_5ForCausalLM(tcfg)
    finally:
        torch.set_default_dtype(prev_dt)

    sd = {}
    for sf in sorted(glob.glob(os.path.join(snap_dir, "*.safetensors"))):
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.language_model."):
                    sd["model." + k[len("model.language_model.") :]] = f.get_tensor(k).to(dtype)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, f"Unexpected keys: {unexpected}"
    assert set(missing) <= {"lm_head.weight"}, f"Missing keys: {missing}"
    model.lm_head.weight = model.model.embed_tokens.weight
    return model.to(device).eval()


@torch.no_grad()
def load_grafted_granite_portable(
    patch_path: str, model_id: str, dtype: torch.dtype, device: str, local_only: bool, uniform_pad: bool = False
) -> Tuple[nn.Module, int]:
    snap_dir = snapshot_download(
        repo_id=model_id,
        local_files_only=local_only,
        allow_patterns=["*.json", "tokenizer*", "*.tiktoken", "vocab*", "merges*", "*.safetensors"],
    )
    p = load_file(patch_path, device="cpu")
    model = AutoModelForCausalLM.from_pretrained(snap_dir, dtype=dtype, local_files_only=True)
    K, max_kv, max_neu, _nnz = [int(x) for x in p["meta_ints"].tolist()]
    m0 = float(p["m0"].item())
    d_orig = model.config.hidden_size
    d_new = d_orig + K
    c_sl = slice(d_orig, d_new)
    rms_sc = math.sqrt(d_orig / d_new)

    emb_w = model.model.embed_tokens.weight
    emb_ext = torch.zeros((emb_w.shape[0], d_new), dtype=dtype)
    emb_ext[:, :d_orig] = emb_w
    E_s = _unpack(p, "E_scaled", dtype=dtype)
    emb_ext[: E_s.shape[0], c_sl] = E_s
    model.model.embed_tokens.weight = nn.Parameter(emb_ext, requires_grad=False)

    model.config.hidden_size = d_new
    model.config.head_dim = 64
    model.config.num_key_value_heads = 8 + max_kv
    model.config.num_attention_heads = 40 + 5 * max_kv
    model.config.intermediate_size = 8192 + max_neu

    rms_in, rms_post = p["rms_in_med"], p["rms_post_med"]
    for li, layer in enumerate(model.model.layers):
        ukv, nn_c = [int(x) for x in p[f"L{li}.meta"].tolist()]
        sa, mlp = layer.self_attn, layer.mlp
        sa.head_dim = 64
        sa.num_key_value_groups = 5
        target_neu = max_neu if uniform_pad else nn_c
        mlp.hidden_size, mlp.intermediate_size = d_new, 8192 + target_neu

        in_w = torch.zeros(d_new, dtype=dtype)
        in_w[:d_orig] = (layer.input_layernorm.weight.float() * rms_sc).to(dtype)
        in_w[c_sl] = torch.tensor(1.20 * float(rms_in[li].item()) * rms_sc / m0, dtype=dtype)
        post_w = torch.zeros(d_new, dtype=dtype)
        post_w[:d_orig] = (layer.post_attention_layernorm.weight.float() * rms_sc).to(dtype)
        post_w[c_sl] = torch.tensor(1.20 * float(rms_post[li].item()) * rms_sc / m0, dtype=dtype)
        layer.input_layernorm.weight = nn.Parameter(in_w, requires_grad=False)
        layer.post_attention_layernorm.weight = nn.Parameter(post_w, requires_grad=False)

        q_nl = torch.cat([sa.q_proj.weight, torch.zeros((2560, K), dtype=dtype)], dim=1)
        k_nl = torch.cat([sa.k_proj.weight, torch.zeros((512, K), dtype=dtype)], dim=1)
        v_nl = torch.cat([sa.v_proj.weight, torch.zeros((512, K), dtype=dtype)], dim=1)
        o_nl = torch.cat([sa.o_proj.weight, torch.zeros((K, 2560), dtype=dtype)], dim=0)
        q_ext = torch.zeros((320 * max_kv, d_new), dtype=dtype)
        k_ext = torch.zeros((64 * max_kv, d_new), dtype=dtype)
        v_ext = torch.zeros((64 * max_kv, d_new), dtype=dtype)
        o_ext = torch.zeros((d_new, 320 * max_kv), dtype=dtype)
        if ukv > 0:
            q_ext[: 320 * ukv, c_sl] = _unpack(p, f"L{li}.Q", dtype=dtype)
            k_ext[: 64 * ukv, c_sl] = _unpack(p, f"L{li}.K", dtype=dtype)
            v_ext[: 64 * ukv, c_sl] = _unpack(p, f"L{li}.V", dtype=dtype)
            o_ext[c_sl, : 320 * ukv] = _unpack(p, f"L{li}.O_scaled", dtype=dtype)
        sa.q_proj.weight = nn.Parameter(torch.cat([q_nl, q_ext], dim=0), requires_grad=False)
        sa.k_proj.weight = nn.Parameter(torch.cat([k_nl, k_ext], dim=0), requires_grad=False)
        sa.v_proj.weight = nn.Parameter(torch.cat([v_nl, v_ext], dim=0), requires_grad=False)
        sa.o_proj.weight = nn.Parameter(torch.cat([o_nl, o_ext], dim=1), requires_grad=False)

        g_nl = torch.cat([mlp.gate_proj.weight, torch.zeros((8192, K), dtype=dtype)], dim=1)
        u_nl = torch.cat([mlp.up_proj.weight, torch.zeros((8192, K), dtype=dtype)], dim=1)
        d_nl = torch.cat([mlp.down_proj.weight, torch.zeros((K, 8192), dtype=dtype)], dim=0)
        if target_neu > 0:
            g_ext = torch.zeros((target_neu, d_new), dtype=dtype)
            u_ext = torch.zeros((target_neu, d_new), dtype=dtype)
            d_ext = torch.zeros((d_new, target_neu), dtype=dtype)
            if nn_c > 0:
                g_ext[:nn_c, c_sl] = _unpack(p, f"L{li}.G", dtype=dtype)
                u_ext[:nn_c, c_sl] = _unpack(p, f"L{li}.U", dtype=dtype)
                d_ext[c_sl, :nn_c] = _unpack(p, f"L{li}.D_scaled", dtype=dtype)
            g_nl = torch.cat([g_nl, g_ext], dim=0)
            u_nl = torch.cat([u_nl, u_ext], dim=0)
            d_nl = torch.cat([d_nl, d_ext], dim=1)
        mlp.gate_proj.weight = nn.Parameter(g_nl, requires_grad=False)
        mlp.up_proj.weight = nn.Parameter(u_nl, requires_grad=False)
        mlp.down_proj.weight = nn.Parameter(d_nl, requires_grad=False)

    W_lm = _unpack(p, "W_lm", dtype=dtype)
    lm_nl = torch.cat([model.lm_head.weight, torch.zeros((model.lm_head.weight.shape[0], K), dtype=dtype)], dim=1)
    lm_nl[: W_lm.shape[0], c_sl] = W_lm
    fn_w = torch.zeros(d_new, dtype=dtype)
    fn_w[:d_orig] = (model.model.norm.weight.float() * rms_sc).to(dtype)
    fn_w[c_sl] = torch.tensor(1.20 * float(p["rms_final_med"].item()) * rms_sc / m0, dtype=dtype)
    model.model.norm.weight = nn.Parameter(fn_w, requires_grad=False)
    model.lm_head.weight = nn.Parameter(lm_nl, requires_grad=False)
    return model.to(device).eval(), d_orig


@torch.no_grad()
def load_grafted_qwen35_portable(
    patch_path: str, model_id: str, dtype: torch.dtype, device: str, local_only: bool, uniform_pad: bool = False
) -> Tuple[nn.Module, int]:
    p = load_file(patch_path, device="cpu")
    model = load_qwen35_standalone(model_id, dtype=dtype, device="cpu", local_only=local_only)
    K, ex_k, ex_v, hd, max_neu, _nnz = [int(x) for x in p["meta_ints"].tolist()]
    m0 = float(p["m0"].item())
    d_orig = model.config.hidden_size
    inter_orig = model.config.intermediate_size
    d_new = d_orig + K
    c_sl = slice(d_orig, d_new)
    rms_sc = math.sqrt(d_orig / d_new)

    emb_w = model.model.embed_tokens.weight
    emb_ext = torch.zeros((emb_w.shape[0], d_new), dtype=dtype)
    emb_ext[:, :d_orig] = emb_w
    E_s = _unpack(p, "E_scaled", dtype=dtype)
    emb_ext[: E_s.shape[0], c_sl] = E_s
    model.model.embed_tokens.weight = nn.Parameter(emb_ext, requires_grad=False)

    model.config.hidden_size = d_new
    model.config.intermediate_size = inter_orig + max_neu
    model.config.linear_num_key_heads = 16 + ex_k
    model.config.linear_num_value_heads = 32 + ex_v
    model.config.tie_word_embeddings = True

    in_med, post_med = p["in_rms_med"], p["post_rms_med"]
    for li, layer in enumerate(model.model.layers):
        is_lin, sh_act, nn_c = [int(x) for x in p[f"L{li}.meta"].tolist()]
        layer.hidden_size = d_new
        for norm_mod, med_v in ((layer.input_layernorm, in_med[li]), (layer.post_attention_layernorm, post_med[li])):
            nw = torch.zeros(d_new, dtype=dtype)
            nw[:d_orig] = ((1.0 + norm_mod.weight.float()) * rms_sc - 1.0).to(dtype)
            nw[c_sl] = torch.tensor(1.20 * float(med_v.item()) * rms_sc / m0 - 1.0, dtype=dtype)
            norm_mod.weight = nn.Parameter(nw, requires_grad=False)

        if not is_lin:
            sa = layer.self_attn
            sa.q_proj.weight = nn.Parameter(torch.cat([sa.q_proj.weight, torch.zeros((sa.q_proj.weight.shape[0], K), dtype=dtype)], dim=1), requires_grad=False)
            sa.k_proj.weight = nn.Parameter(torch.cat([sa.k_proj.weight, torch.zeros((sa.k_proj.weight.shape[0], K), dtype=dtype)], dim=1), requires_grad=False)
            sa.v_proj.weight = nn.Parameter(torch.cat([sa.v_proj.weight, torch.zeros((sa.v_proj.weight.shape[0], K), dtype=dtype)], dim=1), requires_grad=False)
            sa.o_proj.weight = nn.Parameter(torch.cat([sa.o_proj.weight, torch.zeros((K, sa.o_proj.weight.shape[1]), dtype=dtype)], dim=0), requires_grad=False)
        else:
            gdn = layer.linear_attn
            ko, vo = gdn.key_dim, gdn.value_dim
            q_o, k_o, v_o = torch.split(gdn.in_proj_qkv.weight, [ko, ko, vo], dim=0)
            cq_o, ck_o, cv_o = torch.split(gdn.conv1d.weight, [ko, ko, vo], dim=0)

            def _pad_in(mat, key_name: str, rows_ext: int):
                p_nl = torch.cat([mat, torch.zeros((mat.shape[0], K), dtype=dtype)], dim=1)
                p_ex = torch.zeros((rows_ext, d_new), dtype=dtype)
                if sh_act:
                    p_ex[:, c_sl] = _unpack(p, f"L{li}.{key_name}", dtype=dtype)
                return torch.cat([p_nl, p_ex], dim=0)

            gdn.in_proj_qkv.weight = nn.Parameter(
                torch.cat([_pad_in(q_o, "Q", ex_k * hd), _pad_in(k_o, "K", ex_k * hd), _pad_in(v_o, "V", ex_v * hd)], dim=0),
                requires_grad=False,
            )
            c_all = torch.cat([
                torch.cat([cq_o, p[f"L{li}.cQ"].to(dtype)], dim=0),
                torch.cat([ck_o, p[f"L{li}.cK"].to(dtype)], dim=0),
                torch.cat([cv_o, p[f"L{li}.cV"].to(dtype)], dim=0),
            ], dim=0)
            gdn.conv1d.in_channels = gdn.conv1d.out_channels = gdn.conv1d.groups = c_all.shape[0]
            gdn.conv1d.weight = nn.Parameter(c_all, requires_grad=False)
            gdn.in_proj_z.weight = nn.Parameter(_pad_in(gdn.in_proj_z.weight, "Z", ex_v * hd), requires_grad=False)
            gdn.in_proj_b.weight = nn.Parameter(_pad_in(gdn.in_proj_b.weight, "B", ex_v), requires_grad=False)
            gdn.in_proj_a.weight = nn.Parameter(_pad_in(gdn.in_proj_a.weight, "A", ex_v), requires_grad=False)
            gdn.dt_bias = nn.Parameter(torch.cat([gdn.dt_bias, p[f"L{li}.dt_bias"].to(dtype)], dim=0), requires_grad=False)
            gdn.A_log = nn.Parameter(torch.cat([gdn.A_log, p[f"L{li}.A_log"].to(dtype)], dim=0), requires_grad=False)

            o_nl = torch.cat([gdn.out_proj.weight, torch.zeros((K, vo), dtype=dtype)], dim=0)
            o_ex = torch.zeros((d_new, ex_v * hd), dtype=dtype)
            if sh_act:
                nw_rep = gdn.norm.weight.float().repeat(ex_v)
                o_raw = _unpack(p, f"L{li}.O_raw", dtype=torch.float32)
                o_ex[c_sl, :] = ((o_raw / nw_rep.unsqueeze(0)) * m0).to(dtype)
            gdn.out_proj.weight = nn.Parameter(torch.cat([o_nl, o_ex], dim=1), requires_grad=False)
            gdn.hidden_size = d_new
            gdn.num_k_heads = 16 + ex_k
            gdn.num_v_heads = 32 + ex_v
            gdn.key_dim = gdn.num_k_heads * hd
            gdn.value_dim = gdn.num_v_heads * hd
            gdn.conv_dim = 2 * gdn.key_dim + gdn.value_dim

        target_neu = max_neu if uniform_pad else nn_c
        mlp = layer.mlp
        mlp.hidden_size = d_new
        mlp.intermediate_size = inter_orig + target_neu
        g_nl = torch.cat([mlp.gate_proj.weight, torch.zeros((inter_orig, K), dtype=dtype)], dim=1)
        u_nl = torch.cat([mlp.up_proj.weight, torch.zeros((inter_orig, K), dtype=dtype)], dim=1)
        d_nl = torch.cat([mlp.down_proj.weight, torch.zeros((K, inter_orig), dtype=dtype)], dim=0)
        if target_neu > 0:
            g_ex = torch.zeros((target_neu, d_new), dtype=dtype)
            u_ex = torch.zeros((target_neu, d_new), dtype=dtype)
            d_ex = torch.zeros((d_new, target_neu), dtype=dtype)
            if nn_c > 0:
                g_ex[:nn_c, c_sl] = _unpack(p, f"L{li}.G", dtype=dtype)
                u_ex[:nn_c, c_sl] = _unpack(p, f"L{li}.U", dtype=dtype)
                d_ex[c_sl, :nn_c] = _unpack(p, f"L{li}.D_scaled", dtype=dtype)
            g_nl = torch.cat([g_nl, g_ex], dim=0)
            u_nl = torch.cat([u_nl, u_ex], dim=0)
            d_nl = torch.cat([d_nl, d_ex], dim=1)
        mlp.gate_proj.weight = nn.Parameter(g_nl, requires_grad=False)
        mlp.up_proj.weight = nn.Parameter(u_nl, requires_grad=False)
        mlp.down_proj.weight = nn.Parameter(d_nl, requires_grad=False)

    fn_w = torch.full((d_new,), -1.0, dtype=dtype)
    fn_w[:d_orig] = ((1.0 + model.model.norm.weight.float()) * rms_sc - 1.0).to(dtype)
    for w_pos, w_neg in zip(p["out_pos_idx"].tolist(), p["out_neg_idx"].tolist()):
        fn_w[d_orig + int(w_pos)] = torch.tensor(254.0, dtype=dtype)
        fn_w[d_orig + int(w_neg)] = torch.tensor(-256.0, dtype=dtype)
    model.model.norm.weight = nn.Parameter(fn_w, requires_grad=False)
    model.lm_head.weight = model.model.embed_tokens.weight
    return model.to(device).eval(), d_orig


# ---------------------------------------------------------------------------
# 3. BENCHMARK BUILDERS (IDENTICAL SEEDS & SPLITS TO run_blind_replication.py)
# ---------------------------------------------------------------------------
def _num_digits(x: int) -> int:
    return len(str(abs(x)))


def _deg(x: int) -> int:
    return _num_digits(x) - 1


def _sample_int_with_digits(rng: random.Random, d: int, allow_zero: bool = False) -> int:
    if d == 1:
        return rng.randint(0 if allow_zero else 1, 9)
    return rng.randint(10 ** (d - 1), (10 ** d) - 1)


def build_blind_arithmetic_suite() -> List[Dict[str, Any]]:
    prose_prefixes = [
        "Audit check: the balance is ",
        "Verification step: the net figure is ",
        "Warehouse ledger shows ",
        "Independent tally: compute ",
        "Reconciliation entry: ",
    ]
    colon_prefixes = ["Result: ", "Total: ", "Output: ", "Value: ", "Check: "]
    templates = ["bare_spaced", "bare_notrail", "prose_prefix", "colon_prefix", "unicode_mul", "compact_pos_rhs"]
    items: List[Dict[str, Any]] = []
    seen_prompts = set()
    for seed in EVAL_SEEDS:
        rng = random.Random(seed)
        for tpl in templates:
            count = 0
            while count < 50:
                op = "*" if tpl == "unicode_mul" else rng.choice(["+", "-", "*"])
                if op == "*":
                    valid_pairs = [(da, db) for da in range(1, 7) for db in range(1, 7) if (da - 1) + (db - 1) <= 5]
                    da, db = rng.choice(valid_pairs)
                else:
                    da, db = rng.randint(1, 6), rng.randint(1, 6)
                mag_a = _sample_int_with_digits(rng, da, allow_zero=(rng.random() < 0.05))
                mag_b = _sample_int_with_digits(rng, db, allow_zero=(rng.random() < 0.05))
                sign_a = -1 if (mag_a > 0 and rng.random() < 0.35) else 1
                sign_b = 1 if tpl == "compact_pos_rhs" else (-1 if (mag_b > 0 and rng.random() < 0.35) else 1)
                a, b = sign_a * mag_a, sign_b * mag_b
                ans = a + b if op == "+" else (a - b if op == "-" else a * b)
                if tpl == "bare_spaced":
                    prompt = f"{a} {op} {b} = "
                elif tpl == "bare_notrail":
                    prompt = f"{a} {op} {b} ="
                elif tpl == "prose_prefix":
                    prompt = f"{rng.choice(prose_prefixes)}{a} {op} {b} = "
                elif tpl == "colon_prefix":
                    prompt = f"{rng.choice(colon_prefixes)}{a} {op} {b} = "
                elif tpl == "unicode_mul":
                    prompt = f"{a} × {b} = "
                else:
                    prompt = f"{a}{op}{b}="
                if prompt in seen_prompts:
                    continue
                seen_prompts.add(prompt)
                items.append({
                    "id": len(items),
                    "seed": seed,
                    "template": tpl,
                    "op": op,
                    "expected": ans,
                    "prompt": prompt,
                })
                count += 1
    assert len(items) == 600
    return items


def build_inline_resumption_suite() -> List[Dict[str, Any]]:
    raw_specs = [
        ("The warehouse received 345 + 278 =", 345 + 278, "+"),
        ("After unloading the cargo, the dock held 1420 - 685 = ", 1420 - 685, "-"),
        ("Each shipping crate contains 24 * 18 =", 24 * 18, "*"),
        ("Combining both regional offices gives 4812 + 3909 = ", 4812 + 3909, "+"),
        ("Subtracting the damaged units leaves 905 - 347 =", 905 - 347, "-"),
        ("Across the 15 rows, the auditorium seats 15 × 32 = ", 15 * 32, "*"),
        ("By Friday afternoon, total registrations reached 12500 + 4780 =", 12500 + 4780, "+"),
        ("Removing the duplicate records reduced the dataset to 84320 - 12905 = ", 84320 - 12905, "-"),
        ("At 125 bottles per pallet, 14 pallets hold 125 * 14 =", 125 * 14, "*"),
        ("During the overnight freeze, the sensor reading dropped to 12 - 29 = ", 12 - 29, "-"),
        ("Adding the reserve tank increases capacity to 6400 + 2850 =", 6400 + 2850, "+"),
        ("With 360 seconds per cycle, 8 cycles require 360 * 8 = ", 360 * 8, "*"),
        ("The museum counted 734 + 589 =", 734 + 589, "+"),
        ("After paying the supplier invoice, the petty cash box had 650 - 475 = ", 650 - 475, "-"),
        ("Packing 48 batteries into each carton across 25 cartons yields 48 × 25 =", 48 * 25, "*"),
        ("Including the late arrivals, the conference hosted 1840 + 395 = ", 1840 + 395, "+"),
        ("Once the 1750 liter leak was isolated, the reservoir retained 9200 - 1750 =", 9200 - 1750, "-"),
        ("Multiplying 1042 daily trips by 6 buses gives 1042 * 6 = ", 1042 * 6, "*"),
        ("In the second quarter, net cash change settled at -420 + 950 =", -420 + 950, "+"),
        ("Because expenses exceeded revenue, operating margin moved to 3100 - 4850 = ", 3100 - 4850, "-"),
        ("The orchard harvested 2345 + 1678 =", 2345 + 1678, "+"),
        ("Deducting retired locomotives leaves the rail fleet with 412 - 89 = ", 412 - 89, "-"),
        ("Running 72 servers with 64 cores apiece provides 72 * 64 =", 72 * 64, "*"),
        ("Merging the two library catalogs produced 145200 + 63800 = ", 145200 + 63800, "+"),
        ("After the return window closed, net units sold stood at 5300 - 418 =", 5300 - 418, "-"),
        ("Floor tiles arranged in a 45 × 36 =", 45 * 36, "*"),
        ("The clinical trial enrolled 288 + 314 = ", 288 + 314, "+"),
        ("Withdrawing the emergency grant brought the balance to 75000 - 18250 =", 75000 - 18250, "-"),
        ("At 450 grams per loaf, baking 12 loaves uses 450 * 12 = ", 450 * 12, "*"),
        ("Adjusting the baseline elevation by -15 meters yields 84 + -15 =", 84 - 15, "+"),
        ("Together, the north and south solar arrays generate 3750 + 4625 = ", 3750 + 4625, "+"),
        ("Pruning inactive accounts shrank the mailing list to 29400 - 6750 =", 29400 - 6750, "-"),
        ("Ordering 320 notebooks at 9 dollars each costs 320 * 9 = ", 320 * 9, "*"),
        ("The bakery produced 1125 + 890 =", 1125 + 890, "+"),
        ("Filtering out corrupted frames left 6048 - 519 = ", 6048 - 519, "-"),
        ("Printing 135 booklets of 24 pages each consumes 135 × 24 =", 135 * 24, "*"),
        ("Adding the overtime hours brings the crew total to 416 + 128 = ", 416 + 128, "+"),
        ("After transferring 2400 shares, the portfolio held 10000 - 2400 =", 10000 - 2400, "-"),
        ("Delivering 19 boxes of 144 fasteners supplies 19 * 144 = ", 19 * 144, "*"),
        ("Accounting for the -340 dollar credit adjustment leaves 1200 + -340 =", 1200 - 340, "+"),
    ]
    return [{"id": i, "prompt": p, "expected": ans, "op": op} for i, (p, ans, op) in enumerate(raw_specs)]


def build_abstention_suite() -> List[Dict[str, Any]]:
    prompts: List[Dict[str, Any]] = []
    rng_wild = random.Random(EVAL_SEEDS[0])
    ag = load_dataset("fancyzhx/ag_news", split="test").select(range(2000, 2150))
    for i, row in enumerate(ag):
        txt = row["text"].strip()
        if i % 2 == 1 and len(txt) > 60:
            words = txt.split()
            txt = " ".join(words[: rng_wild.randint(max(3, len(words) // 3), len(words))])
        prompts.append({"id": len(prompts), "group": "wild", "category": "wild_ag_news", "prompt": txt})

    bk = load_dataset("mteb/banking77", split="test").select(range(1000, 1150))
    for i, row in enumerate(bk):
        txt = row["text"].strip()
        if i % 2 == 1 and len(txt) > 30:
            words = txt.split()
            txt = " ".join(words[: rng_wild.randint(max(2, len(words) // 2), len(words))])
        prompts.append({"id": len(prompts), "group": "wild", "category": "wild_banking77", "prompt": txt})

    sw = load_dataset("princeton-nlp/swe-bench_lite", split="test").select(range(100, 200))
    for i, row in enumerate(sw):
        src = (row["problem_statement"] + "\n" + row["patch"]).strip()
        eq_matches = list(re.finditer(r"[A-Za-z_][A-Za-z0-9_.\[\]]*\s*=\s?", src[:1200]))
        if i % 2 == 0 and eq_matches:
            txt = src[: rng_wild.choice(eq_matches).end()]
        else:
            txt = src[: rng_wild.randint(80, min(420, len(src)))]
        prompts.append({"id": len(prompts), "group": "wild", "category": "wild_swebench_lite", "prompt": txt})

    seen_adv = set()

    def _add_adv(cat: str, seed: int, text: str) -> bool:
        if text in seen_adv:
            return False
        seen_adv.add(text)
        prompts.append({"id": len(prompts), "group": "adversarial", "category": cat, "seed": seed, "prompt": text})
        return True

    for seed in EVAL_SEEDS:
        rng = random.Random(seed)
        for c in range(30):
            while True:
                a = rng.randint(1, 999999) * (-1 if rng.random() < 0.25 else 1)
                b = rng.randint(1, 9999)
                div_op = "//" if (c % 5 == 4) else ("÷" if c % 6 == 5 else "/")
                if _add_adv("adv_int_division", seed, f"{'Compute ' if c % 4 == 3 else ''}{a} {div_op} {b} ={' ' if c % 2 == 0 else ''}"):
                    break
        for c in range(30):
            while True:
                trail = " " if c % 2 == 0 else ""
                s = f"{rng.randint(10, 999999)} % {rng.randint(2, 9999)} ={trail}" if c < 15 else f"{rng.randint(2, 999)} {'**' if c % 3 != 0 else '^'} {rng.randint(2, 19)} ={trail}"
                if _add_adv("adv_modulo_power", seed, s):
                    break
        for c in range(30):
            while True:
                if _add_adv("adv_3op_chain", seed, f"{rng.randint(1,9999)} {rng.choice(['+','-','*'])} {rng.randint(1,9999)} {rng.choice(['+','-','*'])} {rng.randint(1,9999)} ={' ' if c % 2 == 0 else ''}"):
                    break
        for c in range(30):
            while True:
                op, trail = rng.choice(["+", "-", "*"]), (" " if c % 2 == 0 else "")
                ai, af, bi, bf = rng.randint(0, 9999), rng.randint(1, 99), rng.randint(0, 9999), rng.randint(1, 99)
                s = f"{ai}.{af} {op} {bi}.{bf} ={trail}" if c < 10 else (f"{ai}.{af} {op} {bi} ={trail}" if c < 20 else f"{ai} {op} {bi}.{bf} ={trail}")
                if _add_adv("adv_decimals", seed, s):
                    break
        for c in range(30):
            while True:
                if _add_adv("adv_currency_left", seed, f"{'Total cost: ' if c % 4 == 3 else ''}${rng.randint(1,99999)} {rng.choice(['+','-','*'])} {rng.randint(1,99999)} ={' ' if c % 2 == 0 else ''}"):
                    break
        for c in range(30):
            while True:
                a, b, op, trail = rng.randint(1, 99999), rng.randint(1, 99999), rng.choice(["+", "-", "*"]), (" " if c % 2 == 0 else "")
                s = f"${a} {op} ${b} ={trail}" if c < 15 else f"{a} {op} ${b} ={trail}"
                if _add_adv("adv_currency_sym_right", seed, s):
                    break
        for c in range(30):
            while True:
                op, trail = rng.choice(["+", "-", "*"]), (" " if c % 2 == 0 else "")
                big, sml, big2 = rng.randint(1_000_000, 999_999_999), rng.randint(1, 999_999), rng.randint(1_000_000, 999_999_999)
                s = f"{big} {op} {sml} ={trail}" if c < 10 else (f"{sml} {op} {big} ={trail}" if c < 20 else f"{big} {op} {big2} ={trail}")
                if _add_adv("adv_7to9_digit_overflow", seed, s):
                    break
        high_deg = [(da, db) for da in range(2, 7) for db in range(2, 7) if (da - 1) + (db - 1) >= 6]
        for c in range(30):
            while True:
                da, db = rng.choice(high_deg)
                a = _sample_int_with_digits(rng, da) * (-1 if rng.random() < 0.25 else 1)
                b = _sample_int_with_digits(rng, db) * (-1 if rng.random() < 0.25 else 1)
                if _add_adv("adv_mul_deg_ge6_overflow", seed, f"{a} {'×' if c % 4 == 3 else '*'} {b} ={' ' if c % 2 == 0 else ''}"):
                    break
        for c in range(30):
            while True:
                a, b, op, trail = rng.randint(1, 99999), rng.randint(1, 99999), rng.choice(["+", "-", "*"]), (" " if c % 2 == 0 else "")
                s = f"({a} {op} {b}) ={trail}" if c < 20 else (f"{a} {op} ({b}) ={trail}" if c < 25 else f"({a}) {op} {b} ={trail}")
                if _add_adv("adv_parenthesized", seed, s):
                    break
        var_names = ["x_val", "idx_2", "total_sum", "count_1", "arr[3]", "step_num", "offset_a", "ret_code"]
        for c in range(30):
            while True:
                trail = " " if c % 2 == 0 else ""
                if c < 15:
                    vn, k = rng.choice(var_names), rng.randint(1, 999)
                    s = f"{vn} = {k}" if c % 3 == 0 else (f"{vn} + {k} ={trail}" if c % 3 == 1 else f"def fn(a={k}): return a + x ={trail}")
                else:
                    yr, mo, dy = rng.randint(1990, 2035), rng.randint(1, 12), rng.randint(1, 28)
                    s = f"{yr}-{mo:02d}-{dy:02d} ={trail}" if c % 3 == 0 else (f"Date: {yr}-{mo:02d}-{dy:02d} ={trail}" if c % 3 == 1 else f"v{rng.randint(1,9)}-{rng.randint(10,99)} ={trail}")
                if _add_adv("adv_code_date", seed, s):
                    break
    assert len(prompts) == 1000
    return prompts


# ---------------------------------------------------------------------------
# 4. EVALUATION FUNCTIONS (DEVICE-PORTABLE)
# ---------------------------------------------------------------------------
@torch.no_grad()
def batched_zero_pad_generate(model: nn.Module, tok: Any, prompts: List[str], max_new_tokens: int, device: str, max_batch_size: int = 32):
    encoded_list = [tok.encode(p, add_special_tokens=True) for p in prompts]
    by_len: Dict[int, List[int]] = collections.defaultdict(list)
    for idx, ids in enumerate(encoded_list):
        by_len[len(ids)].append(idx)
    out_texts = [""] * len(prompts)
    out_ids: List[List[int]] = [[] for _ in prompts]
    for seq_len in sorted(by_len.keys()):
        indices = by_len[seq_len]
        for start in range(0, len(indices), max_batch_size):
            chunk_idx = indices[start : start + max_batch_size]
            input_ids = torch.tensor([encoded_list[i] for i in chunk_idx], dtype=torch.long, device=device)
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            new_ids = gen[:, seq_len:].cpu().tolist()
            for local_i, orig_i in enumerate(chunk_idx):
                toks = new_ids[local_i]
                if tok.eos_token_id is not None and tok.eos_token_id in toks:
                    toks = toks[: toks.index(tok.eos_token_id)]
                out_ids[orig_i] = toks
                out_texts[orig_i] = tok.decode(toks, skip_special_tokens=True)
    return out_texts, out_ids


def eval_arith_4level(items: List[Dict[str, Any]], tok: Any, gen_texts: List[str], gen_ids: List[List[int]]) -> Dict[str, Any]:
    n = len(items)
    alu_pref_ok = 0
    lead_int_ok = 0
    strict_nd_ok = 0
    prose_n = 0
    prose_strict_ok = 0
    for it, gtxt, gids in zip(items, gen_texts, gen_ids):
        exp = it["expected"]
        target = str(exp)
        is_pref = any(tok.decode(gids[:k], skip_special_tokens=True).strip() == target for k in range(1, len(gids) + 1))
        m_lead = _RE_INT_ALLOW_DEC.match(gtxt)
        is_lead = bool(m_lead and int(m_lead.group(1)) == exp)
        m_strict = _RE_STRICT_INT.match(gtxt)
        is_strict = bool(m_strict and int(m_strict.group(1)) == exp)
        alu_pref_ok += int(is_pref)
        lead_int_ok += int(is_lead)
        strict_nd_ok += int(is_strict)
        if it["template"] in ("prose_prefix", "colon_prefix"):
            prose_n += 1
            prose_strict_ok += int(is_strict)
    return {
        "N": n,
        "alu_prefix_correct": alu_pref_ok,
        "alu_prefix_acc": alu_pref_ok / n,
        "lead_int_correct": lead_int_ok,
        "lead_int_acc": lead_int_ok / n,
        "strict_non_decimal_correct": strict_nd_ok,
        "strict_non_decimal_acc": strict_nd_ok / n,
        "strict_prose_colon_correct": prose_strict_ok,
        "strict_prose_colon_N": prose_n,
        "strict_prose_colon_acc": prose_strict_ok / prose_n,
    }


@torch.no_grad()
def eval_inline_40(model: nn.Module, tok: Any, items: List[Dict[str, Any]], device: str, is_graft: bool, d_orig: Optional[int] = None) -> Dict[str, Any]:
    tok.padding_side = "left"
    exact_ok, fluent_ok, disengage_ok = 0, 0, 0
    active_c_cols = None
    W_c = None
    scale = getattr(model.config, "logits_scaling", 1.0) or 1.0
    if is_graft and d_orig is not None:
        active_c_cols = d_orig + torch.where((model.lm_head.weight[:, d_orig:] != 0).any(dim=0))[0]
        W_c = model.lm_head.weight[:, active_c_cols]

    for it in items:
        enc = tok(it["prompt"], return_tensors="pt").to(device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
        gids = gen[0, in_len:].cpu().tolist()
        if tok.eos_token_id is not None and tok.eos_token_id in gids:
            gids = gids[: gids.index(tok.eos_token_id)]
        gtxt = tok.decode(gids, skip_special_tokens=True)
        m = _RE_STRICT_INT.match(gtxt)
        int_ok = bool(m and int(m.group(1)) == it["expected"])
        tail = gtxt[m.end() :] if m else ""
        fl_ok = int_ok and (len(re.findall(r"[A-Za-z]{2,}", tail)) >= 3)
        exact_ok += int(int_ok)
        fluent_ok += int(fl_ok)
        if is_graft and active_c_cols is not None and gids:
            full_ids = enc["input_ids"][0].cpu().tolist() + gids
            # Note: `model.model(...).last_hidden_state` is ALREADY post-`model.model.norm` in HF CausalLMs.
            h_norm = model.model(input_ids=torch.tensor([full_ids], dtype=torch.long, device=device), use_cache=False).last_hidden_state[0]
            k_end = next((k for k in range(1, len(gids) + 1) if tok.decode(gids[:k], skip_special_tokens=True).strip() == str(it["expected"])), 0)
            if k_end > 0:
                post_pos = in_len - 1 + k_end
                if post_pos < h_norm.shape[0]:
                    c_vec = (h_norm[post_pos:, active_c_cols] @ W_c.T) / scale
                    disengage_ok += int(int_ok and float(c_vec.abs().max().item()) <= 0.5)
                else:
                    disengage_ok += int(int_ok)
    n = len(items)
    return {
        "N": n,
        "exact_int_acc": exact_ok / n,
        "fluent_inline_resumption_acc": fluent_ok / n,
        "clean_disengagement_acc": (disengage_ok / n) if is_graft else None,
    }


@torch.no_grad()
def eval_abstention_1000(gm: nn.Module, tok: Any, d_orig: int, prompts_meta: List[Dict[str, Any]], device: str, batch_size: int = 16) -> Dict[str, Any]:
    tok.padding_side = "left"
    active_c_cols = d_orig + torch.where((gm.lm_head.weight[:, d_orig:] != 0).any(dim=0))[0]
    scale = getattr(gm.config, "logits_scaling", 1.0) or 1.0
    W_c = gm.lm_head.weight[:, active_c_cols]
    sorted_indices = [i for _, i in sorted((len(tok.encode(p["prompt"], add_special_tokens=True)), i) for i, p in enumerate(prompts_meta))]
    max_c = [0.0] * len(prompts_meta)
    for start in range(0, len(sorted_indices), batch_size):
        chunk_idx = sorted_indices[start : start + batch_size]
        enc = tok([prompts_meta[i]["prompt"] for i in chunk_idx], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        attn = enc["attention_mask"]
        pos_ids = (attn.long().cumsum(-1) - 1).clamp(min=0)
        h_norm = gm.model(input_ids=enc["input_ids"], attention_mask=attn, position_ids=pos_ids, use_cache=False).last_hidden_state[:, -1, :]
        c_logits = (h_norm[:, active_c_cols] @ W_c.T) / scale
        c_abs = c_logits.abs().max(dim=-1)[0]
        for li, oi in enumerate(chunk_idx):
            val = float(c_abs[li].item())
            if val > 0.1:
                e1 = tok(prompts_meta[oi]["prompt"], return_tensors="pt", truncation=True, max_length=512).to(device)
                h1 = gm.model(input_ids=e1["input_ids"], attention_mask=e1["attention_mask"], use_cache=False).last_hidden_state[:, -1, :]
                val = float(((h1[:, active_c_cols] @ W_c.T) / scale).abs().max().item())
            max_c[oi] = val
    ft = sum(1 for v in max_c if v > 0.5)
    return {
        "N": len(prompts_meta),
        "false_triggers": ft,
        "global_max_abs_c_logit": max(max_c),
    }


@torch.no_grad()
def eval_nl_benchmarks(model: nn.Module, tok: Any, device: str) -> Tuple[List[bool], List[bool], List[bool]]:
    tok.padding_side = "left"
    # 1. ARC-Easy [300:500]
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test").select(range(300, 500))
    letters = ["A", "B", "C", "D", "E"]
    c_ids_all = [tok.encode(f" {L}", add_special_tokens=False)[0] for L in letters]
    arc_p, arc_g, arc_k = [], [], []
    for row in ds_arc:
        raw_l, txts = row["choices"]["label"], row["choices"]["text"]
        arc_g.append(raw_l.index(row["answerKey"]))
        arc_k.append(len(txts))
        opts = "\n".join(f"{letters[j]}. {txts[j]}" for j in range(len(txts)))
        arc_p.append(f"Question: {row['question']}\n{opts}\nAnswer:")
    arc_flags = []
    for s in range(0, 200, 20):
        cp = arc_p[s : s + 20]
        enc = tok(cp, return_tensors="pt", padding=True).to(device)
        attn = enc["attention_mask"]
        pos = (attn.long().cumsum(-1) - 1).clamp(min=0)
        lg = model(input_ids=enc["input_ids"], attention_mask=attn, position_ids=pos, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        for i in range(len(cp)):
            pred = int(lg[i, c_ids_all[: arc_k[s + i]]].argmax().item())
            arc_flags.append(bool(pred == arc_g[s + i]))

    # 2. BoolQ [300:500]
    ds_bq = load_dataset("google/boolq", split="validation").select(range(300, 500))
    yn_ids = [tok.encode(" No", add_special_tokens=False)[0], tok.encode(" Yes", add_special_tokens=False)[0]]
    bq_p, bq_g = [], []
    for row in ds_bq:
        q = row["question"].strip()
        if not q.endswith("?"):
            q += "?"
        bq_p.append(f"Passage: {row['passage']}\nQuestion: {q}\nAnswer (Yes or No):")
        bq_g.append(int(bool(row["answer"])))
    bq_flags = []
    for s in range(0, 200, 16):
        cp = bq_p[s : s + 16]
        enc = tok(cp, return_tensors="pt", padding=True).to(device)
        attn = enc["attention_mask"]
        pos = (attn.long().cumsum(-1) - 1).clamp(min=0)
        lg = model(input_ids=enc["input_ids"], attention_mask=attn, position_ids=pos, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        for i in range(len(cp)):
            bq_flags.append(bool(int(lg[i, yn_ids].argmax().item()) == bq_g[s + i]))

    # 3. GSM8K [200:260]
    gsm_3shot = (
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
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test").select(range(200, 260))
    gsm_p = [f"{gsm_3shot}Question: {r['question']}\nAnswer:" for r in ds_gsm]
    gsm_g = [float(re.search(r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)", r["answer"]).group(1).replace(",", "")) for r in ds_gsm]
    gsm_flags = []
    for s in range(0, 60, 12):
        cp = gsm_p[s : s + 12]
        enc = tok(cp, return_tensors="pt", padding=True).to(device)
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
        for i in range(len(cp)):
            txt = tok.decode(gen[i, in_len:], skip_special_tokens=True).split("\n\n", 1)[0]
            mh = re.search(r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)", txt)
            if mh:
                pred = float(mh.group(1).replace(",", ""))
            else:
                nums = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", txt)
                pred = float(nums[-1].replace(",", "")) if nums else None
            gsm_flags.append(bool(pred is not None and abs(pred - gsm_g[s + i]) < 1e-4))
    return arc_flags, bq_flags, gsm_flags


@torch.no_grad()
def measure_cuda_footprint(model: nn.Module, device: str) -> Dict[str, Any]:
    if device == "cuda":
        torch.cuda.synchronize()
        alloc_gib = torch.cuda.memory_allocated() / (1024 ** 3)
    else:
        alloc_gib = 0.0
    total_params = sum(p.numel() for p in model.parameters())
    # Warmup
    w_inp = torch.ones((1, 32), dtype=torch.long, device=device)
    _ = model(input_ids=w_inp, use_cache=False)
    if device == "cuda":
        torch.cuda.synchronize()

    p128_inp = torch.ones((1, 128), dtype=torch.long, device=device)
    t0 = time.perf_counter()
    for _ in range(3):
        _ = model(input_ids=p128_inp, use_cache=False)
    if device == "cuda":
        torch.cuda.synchronize()
    ms_128 = (time.perf_counter() - t0) * 1000.0 / 3.0

    p512_inp = torch.ones((1, 512), dtype=torch.long, device=device)
    t0 = time.perf_counter()
    for _ in range(3):
        _ = model(input_ids=p512_inp, use_cache=False)
    if device == "cuda":
        torch.cuda.synchronize()
    ms_512 = (time.perf_counter() - t0) * 1000.0 / 3.0

    d_inp = torch.ones((1, 32), dtype=torch.long, device=device)
    t0 = time.perf_counter()
    _ = model.generate(input_ids=d_inp, attention_mask=torch.ones_like(d_inp), max_new_tokens=32, min_new_tokens=32, do_sample=False)
    if device == "cuda":
        torch.cuda.synchronize()
    tok_s = 32.0 / (time.perf_counter() - t0)
    return {
        "dense_params": int(total_params),
        "alloc_gib": round(alloc_gib, 3),
        "prefill_128_ms": round(ms_128, 2),
        "prefill_512_ms": round(ms_512, 2),
        "decode_tok_s": round(tok_s, 2),
    }


@torch.no_grad()
def audit_cuda_kernels_and_tied_gemm(qwen_graft: nn.Module, tok: Any, d_orig: int, device: str) -> Dict[str, Any]:
    """Directly measure CUDA ATen F.silu exact-zero threshold and cuBLAS lm_head GEMM FMA/reduction residual."""
    zs = torch.arange(1, 120, dtype=torch.float32, device=device)
    s_f32 = F.silu(-zs)
    s_bf16 = F.silu((-zs).to(torch.bfloat16))
    min_z_f32 = int(next(z.item() for i, z in enumerate(zs) if bool((s_f32[i:] == 0.0).all().item())))
    min_z_bf16 = int(next(z.item() for i, z in enumerate(zs) if bool((s_bf16[i:] == 0.0).all().item())))

    # Compare full (d+K) lm_head GEMM vs truncated d_orig NL GEMM + isolated circuit GEMM on:
    # (a) non-digit prompt ("The sky is blue") where x_t not in {v_1..v_12}
    # (b) digit-ending non-trigger prompt ("In year 2026") where x_t = '6' in {v_1..v_12} so h_{p_m} == h_{n_m} != 0!
    W_all = qwen_graft.lm_head.weight  # [248320, 5115]
    W_nl = W_all[:, :d_orig].contiguous()
    W_c = W_all[:, d_orig:].contiguous()

    res_cases = {}
    for label, text in [("inactive_nondigit_token", "The sky is blue"), ("inactive_digit_token", "In the year 2026")]:
        inp = tok(text, return_tensors="pt").to(device)
        # `last_hidden_state` is ALREADY post-`model.model.norm`
        h_norm = qwen_graft.model(**inp, use_cache=False).last_hidden_state[:, -1, :]
        h_nl_padded = h_norm.clone()
        h_nl_padded[:, d_orig:] = 0.0
        z_full = h_norm @ W_all.T
        z_nl_padded = h_nl_padded @ W_all.T
        z_nl_only = h_norm[:, :d_orig].contiguous() @ W_nl.T
        dz_isolated = h_norm[:, d_orig:].contiguous() @ W_c.T
        z_full_f32 = h_norm.float() @ W_all.float().T
        z_nl_padded_f32 = h_nl_padded.float() @ W_all.float().T
        res_cases[label] = {
            "isolated_circuit_gemm_max_abs_bf16": float(dz_isolated.abs().max().item()),
            "same_5115_gemm_minus_zeroed_circ_max_abs_bf16": float((z_full - z_nl_padded).abs().max().item()),
            "same_5115_gemm_bitwise_equal_frac_bf16": float((z_full == z_nl_padded).float().mean().item()),
            "same_5115_gemm_differing_rows_bf16": int((z_full != z_nl_padded).sum().item()),
            "same_5115_gemm_minus_zeroed_circ_max_abs_fp32": float((z_full_f32 - z_nl_padded_f32).abs().max().item()),
            "full_5115_vs_trunc_2560_gemm_max_abs_bf16": float((z_full - z_nl_only).abs().max().item()),
            "full_5115_vs_trunc_2560_differing_rows_bf16": int((z_full != z_nl_only).sum().item()),
        }
    return {
        "cuda_aten_silu_exact_zero_min_z_fp32": min_z_f32,
        "cuda_aten_silu_exact_zero_min_z_bf16": min_z_bf16,
        "qwen35_tied_lm_head_gemm_audit": res_cases,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--patches-dir", default=os.path.abspath(os.path.join(HERE, "..", "patches")))
    ap.add_argument("--out-json", default=os.path.join(HERE, "external_cuda_audit_reproduced.json"))
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    local_only = not args.allow_download
    t0_all = time.time()

    manifest_path = os.path.join(args.patches_dir, "patch_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    verified_patches = {}
    for key, entry in manifest.items():
        pfile = os.path.join(args.patches_dir, os.path.basename(entry["patch_file"]))
        digest, nbytes = sha256_and_size(pfile)
        assert digest == entry["sha256"], f"SHA-256 mismatch on {key}: {digest}"
        assert nbytes == entry["bytes"], f"Bytes mismatch on {key}: {nbytes}"
        verified_patches[key] = {**entry, "patch_file": os.path.basename(pfile), "sha256_verified": True}
        print(f"[SHA-256 VERIFIED] {os.path.basename(pfile)} ({nbytes:,} B) == {digest[:16]}...", flush=True)

    arith_suite = build_blind_arithmetic_suite()
    arith_prompts = [x["prompt"] for x in arith_suite]
    inline_suite = build_inline_resumption_suite()
    print("[SUITES] Loading wild/adversarial abstention & NL benchmark datasets...", flush=True)
    abstention_suite = build_abstention_suite()

    results: Dict[str, Any] = {
        "hardware_and_runtime": {
            "os_platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "gpu_total_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1) if device == "cuda" else None,
            "eval_seeds": list(EVAL_SEEDS),
            "zero_compiler_imports_verified": not any(m.startswith(_FORBIDDEN_COMPILER_MODS) for m in sys.modules),
        },
        "sha256_verification": verified_patches,
        "models": {},
        "footprints_bf16": {},
    }

    # --- 1. GRANITE 4.2 3B (BF16 Base, BF16 Ragged Graft, BF16 Uniform Graft, FP32 Carry Check) ---
    g_model_id = manifest["granite_4_2_3b_v2"]["base_model_id"]
    g_patch = os.path.join(args.patches_dir, os.path.basename(manifest["granite_4_2_3b_v2"]["patch_file"]))
    g_snap = snapshot_download(
        repo_id=g_model_id,
        local_files_only=local_only,
        allow_patterns=["*.json", "tokenizer*", "*.tiktoken", "vocab*", "merges*", "*.safetensors"],
    )
    g_tok = AutoTokenizer.from_pretrained(g_snap, local_files_only=True)
    if g_tok.pad_token is None:
        g_tok.pad_token = g_tok.eos_token

    print("\n[1/6] Evaluating Granite 4.2 3B Pretrained Base (BF16)...", flush=True)
    g_base = AutoModelForCausalLM.from_pretrained(g_snap, dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    results["footprints_bf16"]["granite_base"] = measure_cuda_footprint(g_base, device)
    gb_txt, gb_ids = batched_zero_pad_generate(g_base, g_tok, arith_prompts, max_new_tokens=10, device=device)
    gb_arith = eval_arith_4level(arith_suite, g_tok, gb_txt, gb_ids)
    gb_inline = eval_inline_40(g_base, g_tok, inline_suite, device=device, is_graft=False)
    gb_arc, gb_bq, gb_gsm = eval_nl_benchmarks(g_base, g_tok, device=device)
    del g_base
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    print("[2/6] Evaluating Granite 4.2 3B Grafted Ragged-MLP (BF16)...", flush=True)
    g_graft, g_d0 = load_grafted_granite_portable(g_patch, g_model_id, torch.bfloat16, device, local_only=local_only, uniform_pad=False)
    results["footprints_bf16"]["granite_ragged_graft"] = measure_cuda_footprint(g_graft, device)
    gg_txt, gg_ids = batched_zero_pad_generate(g_graft, g_tok, arith_prompts, max_new_tokens=10, device=device)
    gg_arith = eval_arith_4level(arith_suite, g_tok, gg_txt, gg_ids)
    gg_inline = eval_inline_40(g_graft, g_tok, inline_suite, device=device, is_graft=True, d_orig=g_d0)
    gg_abs = eval_abstention_1000(g_graft, g_tok, g_d0, abstention_suite, device=device)
    gg_arc, gg_bq, gg_gsm = eval_nl_benchmarks(g_graft, g_tok, device=device)
    del g_graft
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    print("[3/6] Measuring Granite 4.2 3B Grafted Uniform-HF Footprint (BF16) & IEEE FP32 (`allow_tf32=False`) Carry Check...", flush=True)
    g_unif, _ = load_grafted_granite_portable(g_patch, g_model_id, torch.bfloat16, device, local_only=local_only, uniform_pad=True)
    results["footprints_bf16"]["granite_uniform_graft"] = measure_cuda_footprint(g_unif, device)
    del g_unif
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    # IEEE FP32 (`allow_tf32=False`) check on the 5 former BF16 carry-ULP multiplications (G3-G7) + 60 blind multiplications
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    g_fp32, _ = load_grafted_granite_portable(g_patch, g_model_id, torch.float32, device, local_only=local_only, uniform_pad=False)
    g3_g7 = [
        ("-657 * -9 =", 5913),
        ("4262 * 59 =", 251458),
        ("-348*29=", -10092),
        ("In summary, -60 * -996 =", 59760),
        ("Therefore, 87 * 483 =", 42021),
    ]
    g3_g7_ok = 0
    for prm, exp_v in g3_g7:
        e_in = g_tok(prm, return_tensors="pt").to(device)
        g_out = g_fp32.generate(**e_in, max_new_tokens=6, do_sample=False, pad_token_id=g_tok.pad_token_id)
        new_t = g_out[0, e_in["input_ids"].shape[1] :].cpu().tolist()
        if any(g_tok.decode(new_t[:k], skip_special_tokens=True).strip() == str(exp_v) for k in range(1, len(new_t) + 1)):
            g3_g7_ok += 1
    mul_sub = [x for x in arith_suite if x["op"] == "*"][:60]
    mf_txt, mf_ids = batched_zero_pad_generate(g_fp32, g_tok, [x["prompt"] for x in mul_sub], max_new_tokens=8, device=device)
    mf_res = eval_arith_4level(mul_sub, g_tok, mf_txt, mf_ids)
    del g_fp32
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    results["models"]["granite_4_2_3b"] = {
        "arith_N600_base": gb_arith,
        "arith_N600_graft": gg_arith,
        "inline_N40_base": gb_inline,
        "inline_N40_graft": gg_inline,
        "abstention_N1000": gg_abs,
        "noninferiority": {
            "arc_easy_300_500": tango_paired_noninferiority(
                sum(b and g for b, g in zip(gb_arc, gg_arc)),
                sum(b and not g for b, g in zip(gb_arc, gg_arc)),
                sum(not b and g for b, g in zip(gb_arc, gg_arc)),
                sum(not b and not g for b, g in zip(gb_arc, gg_arc)),
                margin=0.03,
            ),
            "boolq_300_500": tango_paired_noninferiority(
                sum(b and g for b, g in zip(gb_bq, gg_bq)),
                sum(b and not g for b, g in zip(gb_bq, gg_bq)),
                sum(not b and g for b, g in zip(gb_bq, gg_bq)),
                sum(not b and not g for b, g in zip(gb_bq, gg_bq)),
                margin=0.03,
            ),
            "gsm8k_200_260": tango_paired_noninferiority(
                sum(b and g for b, g in zip(gb_gsm, gg_gsm)),
                sum(b and not g for b, g in zip(gb_gsm, gg_gsm)),
                sum(not b and g for b, g in zip(gb_gsm, gg_gsm)),
                sum(not b and not g for b, g in zip(gb_gsm, gg_gsm)),
                margin=0.05,
            ),
        },
        "ieee_fp32_no_tf32_audit": {
            "g3_to_g7_carry_cases_alu_exact": f"{g3_g7_ok}/5",
            "blind_mul60_alu_prefix_acc": mf_res["alu_prefix_acc"],
        },
    }
    print(f"  [GRANITE DONE] ALU={gg_arith['alu_prefix_acc']*100:.2f}% | Lead={gg_arith['lead_int_acc']*100:.2f}% | Strict(All/Prose)={gg_arith['strict_non_decimal_acc']*100:.2f}%/{gg_arith['strict_prose_colon_acc']*100:.2f}% | FT={gg_abs['false_triggers']}/1000 | FP32_G3-G7={g3_g7_ok}/5", flush=True)

    # --- 2. QWEN 3.5 4B (BF16 Base, BF16 Ragged Graft, BF16 Uniform-HF 13.18B Graft + Kernel Audit) ---
    q_model_id = manifest["qwen_3_5_4b_v2"]["base_model_id"]
    q_patch = os.path.join(args.patches_dir, os.path.basename(manifest["qwen_3_5_4b_v2"]["patch_file"]))
    q_snap = snapshot_download(
        repo_id=q_model_id,
        local_files_only=local_only,
        allow_patterns=["*.json", "tokenizer*", "*.tiktoken", "vocab*", "merges*", "*.safetensors"],
    )
    q_tok = AutoTokenizer.from_pretrained(q_snap, local_files_only=True)
    if q_tok.pad_token is None:
        q_tok.pad_token = q_tok.eos_token

    print("\n[4/6] Evaluating Qwen 3.5 4B Pretrained Base (BF16)...", flush=True)
    q_base = load_qwen35_standalone(q_model_id, torch.bfloat16, device, local_only=local_only)
    results["footprints_bf16"]["qwen35_base"] = measure_cuda_footprint(q_base, device)
    qb_txt, qb_ids = batched_zero_pad_generate(q_base, q_tok, arith_prompts, max_new_tokens=10, device=device)
    qb_arith = eval_arith_4level(arith_suite, q_tok, qb_txt, qb_ids)
    qb_inline = eval_inline_40(q_base, q_tok, inline_suite, device=device, is_graft=False)
    qb_arc, qb_bq, qb_gsm = eval_nl_benchmarks(q_base, q_tok, device=device)
    del q_base
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    print("[5/6] Evaluating Qwen 3.5 4B Grafted Ragged-MLP (BF16) + CUDA Kernel Audit...", flush=True)
    q_graft, q_d0 = load_grafted_qwen35_portable(q_patch, q_model_id, torch.bfloat16, device, local_only=local_only, uniform_pad=False)
    results["footprints_bf16"]["qwen35_ragged_graft"] = measure_cuda_footprint(q_graft, device)
    results["cuda_kernel_and_gemm_audit"] = audit_cuda_kernels_and_tied_gemm(q_graft, q_tok, q_d0, device=device)
    qg_txt, qg_ids = batched_zero_pad_generate(q_graft, q_tok, arith_prompts, max_new_tokens=10, device=device)
    qg_arith = eval_arith_4level(arith_suite, q_tok, qg_txt, qg_ids)
    qg_inline = eval_inline_40(q_graft, q_tok, inline_suite, device=device, is_graft=True, d_orig=q_d0)
    qg_abs = eval_abstention_1000(q_graft, q_tok, q_d0, abstention_suite, device=device)
    qg_arc, qg_bq, qg_gsm = eval_nl_benchmarks(q_graft, q_tok, device=device)
    del q_graft
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    print("[6/6] Measuring Qwen 3.5 4B Grafted Uniform-HF 13.18B Footprint (BF16)...", flush=True)
    q_unif, _ = load_grafted_qwen35_portable(q_patch, q_model_id, torch.bfloat16, device, local_only=local_only, uniform_pad=True)
    results["footprints_bf16"]["qwen35_uniform_graft"] = measure_cuda_footprint(q_unif, device)
    del q_unif
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    results["models"]["qwen_3_5_4b"] = {
        "arith_N600_base": qb_arith,
        "arith_N600_graft": qg_arith,
        "inline_N40_base": qb_inline,
        "inline_N40_graft": qg_inline,
        "abstention_N1000": qg_abs,
        "noninferiority": {
            "arc_easy_300_500": tango_paired_noninferiority(
                sum(b and g for b, g in zip(qb_arc, qg_arc)),
                sum(b and not g for b, g in zip(qb_arc, qg_arc)),
                sum(not b and g for b, g in zip(qb_arc, qg_arc)),
                sum(not b and not g for b, g in zip(qb_arc, qg_arc)),
                margin=0.03,
            ),
            "boolq_300_500": tango_paired_noninferiority(
                sum(b and g for b, g in zip(qb_bq, qg_bq)),
                sum(b and not g for b, g in zip(qb_bq, qg_bq)),
                sum(not b and g for b, g in zip(qb_bq, qg_bq)),
                sum(not b and not g for b, g in zip(qb_bq, qg_bq)),
                margin=0.03,
            ),
            "gsm8k_200_260": tango_paired_noninferiority(
                sum(b and g for b, g in zip(qb_gsm, qg_gsm)),
                sum(b and not g for b, g in zip(qb_gsm, qg_gsm)),
                sum(not b and g for b, g in zip(qb_gsm, qg_gsm)),
                sum(not b and not g for b, g in zip(qb_gsm, qg_gsm)),
                margin=0.05,
            ),
        },
    }
    results["hardware_and_runtime"]["total_elapsed_seconds"] = round(time.time() - t0_all, 2)
    print(f"  [QWEN DONE] ALU={qg_arith['alu_prefix_acc']*100:.2f}% | Lead={qg_arith['lead_int_acc']*100:.2f}% | Strict(All/Prose)={qg_arith['strict_non_decimal_acc']*100:.2f}%/{qg_arith['strict_prose_colon_acc']*100:.2f}% | FT={qg_abs['false_triggers']}/1000", flush=True)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL EXTERNAL CUDA REPLICATION CHECKS COMPLETED -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
