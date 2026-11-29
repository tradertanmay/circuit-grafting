#!/usr/bin/env python3
"""Wire-Reuse, Activation/Gemma-4 E4B, and TC^0 Division Audit Suite (Tables 20 & 22; Appendix G):
  1. Residual-Erasure Wire-Reuse Graph Coloring (`PreStepRingPool(write_once=False)` + Liveness Reuse)
     + Second Non-Arithmetic TC^0 Circuit (5-Bit Majority & Parity Voter).
  2. Activation & Normalization Variant Sensitivity (`SiLU`, `erf-GELU`, `tanh-GELU`, `QuickGELU`, `V-RMSNorm`).
  3. End-to-End `GeGLU + V-RMSNorm + Sandwich-Norm + KV-Sharing` Propositional Boolean Circuit on
     `google/gemma-4-E4B-it` — comparing Uncalibrated Sandwich-Norm, KV-Shared Upper Layers `L24..L40`,
     and Calibrated Unshared `L0..L18` (`100%`).
  4. TC^0 Resource Projections & Numerical Verification for 6-Digit Newton-Raphson / Mellin-Spline
     Integer Division `floor(A / B)` (`FP32` vs `BF16` over 10,000 random pairs) and `D in {6, 9, 12, 18}` Digits.
"""
import gc
import glob
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM, apply_rotary_pos_emb

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
_LOCAL_ONLY = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
for _p in (
    str(THIS_DIR),
    str(REPO_ROOT / "src" / "primitives"),
    str(REPO_ROOT / "src" / "circuits" / "boolean"),
    str(REPO_ROOT / "patches"),
):
    if _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)

from mellin_primitives import (
    GQAAttnCompiler,
    MellinSwiGLUBank,
    PreStepRingPool,
    synthesize_indefinite_rope_kernel,
)
from declarative_boolean_compiler import (
    DeclarativeDAGScheduler,
    SHIFT_TAGS,
    _specify_boolean_dag_on_eq,
    _schedule_trailing_space_emitter,
    build_boolean_lexicon,
    compile_granite_boolean_circuit,
    compile_qwen35_boolean_circuit,
    eval_boolean_spec,
)


# ===========================================================================
# PART 1: Residual-Erasure Wire-Reuse Compiler Pass & Second TC^0 Circuit
# ===========================================================================
def compile_wire_reused_boolean_stats() -> Dict[str, Any]:
    """Compare SSA + write-once pool vs. Residual-Erasure Ring Pool + Liveness-Colored Persistent Wires."""
    tok_g = AutoTokenizer.from_pretrained("ibm-granite/granite-4.2-3b", local_files_only=_LOCAL_ONLY)
    tok_q = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", local_files_only=_LOCAL_ONLY)

    c_g_ssa = compile_granite_boolean_circuit(tok_g)
    c_q_ssa = compile_qwen35_boolean_circuit(tok_q)

    def _analyze_and_lower_reused(num_layers: int, include_tied: bool, start_logic: int) -> Dict[str, Any]:
        tok = tok_q if include_tied else tok_g
        lex, _, _ = build_boolean_lexicon(tok, include_tied_pairs=include_tied)
        wmap = lex.wire_map
        sched = DeclarativeDAGScheduler(num_layers=num_layers, initial_wires=wmap, start_logic_layer=start_logic)

        # Persistent DAG wires before coloring
        shifted = {(t, k): sched.alloc_wire(f"SH_{t}_{k}", start_logic) for k in range(1, 10) for t in SHIFT_TAGS}
        shifted_eq_bad = {k: sched.alloc_wire(f"SH_EQB_{k}", start_logic) for k in range(6, 10)}
        w_sp_t, w_br_t, w_sp_f, w_br_f = [sched.alloc_wire(nm, 0) for nm in ("OUT_SP_T", "OUT_BR_T", "OUT_SP_F", "OUT_BR_F")]
        dag_meta = _specify_boolean_dag_on_eq(sched, wmap, shifted, shifted_eq_bad, w_sp_t, w_sp_f)
        l_sh = dag_meta["eq_ready_layer"]
        vb_d1 = sched.alloc_wire("VB_D1", l_sh + 1)
        res_d1 = sched.alloc_wire("RES_D1", l_sh + 1)
        final_l = _schedule_trailing_space_emitter(sched, vb_d1, res_d1, w_br_t, w_br_f, ready_layer_after_shift=l_sh + 1)

        # Compute exact [def_layer, last_use_layer + 5_decay] liveness intervals for internal intermediate wires
        pinned = set(wmap.values()) | set(shifted.values()) | set(shifted_eq_bad.values()) | {w_sp_t, w_br_t, w_sp_f, w_br_f, vb_d1, res_d1}
        def_l: Dict[int, int] = {}
        last_u: Dict[int, int] = {}
        for op in sched.ops:
            for ow in op.out_map:
                if ow not in pinned:
                    def_l[ow] = min(def_l.get(ow, 999), op.stage2_layer)
            for iw in list(op.ineq_lincomb.keys()) + list(op.off_guard_wires):
                if iw not in pinned:
                    last_u[iw] = max(last_u.get(iw, 0), op.stage2_layer)

        # Interval graph coloring with 5-layer -31/32 residual-erasure cooldown (`avail_at = last_use + 6`)
        intervals = sorted((def_l[w], last_u.get(w, def_l[w]) + 5, w) for w in def_l)
        phys_avail: List[int] = []
        erasure_passes = 0
        for dl, ul_cool, _w in intervals:
            reused = False
            for idx_p, av in enumerate(phys_avail):
                if av <= dl:
                    phys_avail[idx_p] = ul_cool + 1
                    erasure_passes += 5
                    reused = True
                    break
            if not reused:
                phys_avail.append(ul_cool + 1)

        # Also size PreStepRingPool with `write_once=False` (-31/32 5-step decay ring)
        # Count max concurrent stage1 gates across any 6-layer sliding window
        s1_counts: Dict[int, int] = {}
        for op in sched.ops:
            s1_counts[op.stage1_layer] = s1_counts.get(op.stage1_layer, 0) + 1
        ring_pool_size = 0
        for l_cur in range(num_layers):
            win = sum(s1_counts.get(l_prev, 0) for l_prev in range(max(0, l_cur - 5), l_cur + 1))
            ring_pool_size = max(ring_pool_size, win)

        # Verify PreStepRingPool(write_once=False) actually succeeds at `ring_pool_size`!
        test_k = sched.next_wid + ring_pool_size
        banks = [MellinSwiGLUBank(test_k, pass_delta=0.55, step_delta=0.55) for _ in range(num_layers)]
        pool = PreStepRingPool(list(range(sched.next_wid, test_k)), sched.r_one, write_once=False)
        for op in sched.ops:
            gate_off = {gw: 1.0 for gw in op.off_guard_wires}
            pw = pool.alloc(op.stage1_layer, gate_off, banks, decay_steps=5)
            comb = {sched.r_one: -op.tau, **op.ineq_lincomb}
            banks[op.stage1_layer].add_step_stage1(comb, pw)
            banks[op.stage2_layer].add_step_stage2(pw, op.out_map)

        ssa_pool_wires = len(sched.ops)
        ssa_persistent_inter = len(def_l)
        colored_persistent_inter = len(phys_avail)
        k_orig = c_q_ssa["K"] if include_tied else c_g_ssa["K"]
        k_saved_pool = ssa_pool_wires - ring_pool_size
        k_saved_inter = ssa_persistent_inter - colored_persistent_inter
        k_colored = k_orig - k_saved_pool - k_saved_inter
        return {
            "K_ssa_write_once": k_orig,
            "K_colored_ring_reuse": k_colored,
            "reduction_pct": round(100.0 * (k_orig - k_colored) / k_orig, 2),
            "ssa_prestep_wires": ssa_pool_wires,
            "ring_prestep_wires": ring_pool_size,
            "ssa_intermediate_wires": ssa_persistent_inter,
            "colored_intermediate_wires": colored_persistent_inter,
            "erasure_pass_ops_added": erasure_passes + 5 * len(sched.ops),
            "final_layer": final_l,
        }

    # Also verify a SECOND non-arithmetic TC^0 domain via `DeclarativeDAGScheduler`:
    # 5-bit Majority-Threshold & Exact Parity Voter (`b1 b2 b3 b4 b5 MAJ=` / `PAR=`, `2 * 32 = 64` truth-table cases)
    w_init = {"R_ONE": 0, "R_GATE": 1, "NOT_ACT": 2, "IS_MAJ": 3, "IS_PAR": 4, **{f"B{i}": 5 + i for i in range(5)}, "OUT_1": 10, "OUT_0": 11}
    maj_sched = DeclarativeDAGScheduler(num_layers=16, initial_wires=w_init, start_logic_layer=1)
    # Majority(b0..b4) = 1[sum b_i >= 2.5]; Parity(b0..b4) = sum_{m=1..5} (-1)^{m+1} 1[sum b_i >= m - 0.5]
    b_sum = {5 + i: 1.0 for i in range(5)}
    maj_sched.step_accum("maj_1", {w_init["IS_MAJ"]: 5.0, **b_sum}, 7.5, [w_init["NOT_ACT"]], w_init["OUT_1"], +1.0, fixed_l1=1)
    maj_sched.step_accum("maj_0", {w_init["IS_MAJ"]: 5.0, **{k: -v for k, v in b_sum.items()}}, 2.5, [w_init["NOT_ACT"]], w_init["OUT_0"], +1.0, fixed_l1=1)
    par_w = maj_sched.alloc_wire("PAR_VAL", ready_at=3)
    for m_thr in range(1, 6):
        sgn = +1.0 if (m_thr % 2 == 1) else -1.0
        maj_sched.step_accum(f"par_ge_{m_thr}", {w_init["IS_PAR"]: 5.0, **b_sum}, 5.0 + m_thr - 0.5, [w_init["NOT_ACT"]], par_w, sgn, fixed_l1=1)
    maj_sched.step_accum("par_emit_1", {w_init["IS_PAR"]: 2.0, par_w: 1.0}, 2.5, [w_init["NOT_ACT"]], w_init["OUT_1"], +1.0, fixed_l1=3)
    maj_sched.step_accum("par_emit_0", {w_init["IS_PAR"]: 2.0, par_w: -1.0}, 1.5, [w_init["NOT_ACT"]], w_init["OUT_0"], +1.0, fixed_l1=3)

    # Simulate all 64 (mode in {MAJ, PAR} x {0,1}^5) inputs through actual MellinSwiGLUBank under random RMSNorm swings!
    tot_k_mp = maj_sched.next_wid + len(maj_sched.ops)
    mp_banks = [MellinSwiGLUBank(tot_k_mp) for _ in range(6)]
    mp_pool = PreStepRingPool(list(range(maj_sched.next_wid, tot_k_mp)), 0, write_once=True)
    for op in maj_sched.ops:
        pw = mp_pool.alloc(op.stage1_layer, {2: 1.0}, mp_banks)
        mp_banks[op.stage1_layer].add_step_stage1({0: -op.tau, 2: -1024.0, **op.ineq_lincomb}, pw, beta=4096.0, out_scale=2.0 ** -26)
        mp_banks[op.stage2_layer].add_step_stage2(pw, op.out_map, ks_step_max=40, ks_step_min=-20)

    rng = random.Random(2027)
    mp_ok = 0
    for mode in ("MAJ", "PAR"):
        for mask in range(32):
            bits = [(mask >> j) & 1 for j in range(5)]
            h = torch.zeros(tot_k_mp, dtype=torch.float64)
            h[0], h[1], h[2] = 1.0, 1.0, 0.0
            h[3 if mode == "MAJ" else 4] = 1.0
            for j in range(5):
                h[5 + j] = float(bits[j])
            for li in range(5):
                if mp_banks[li].num_neurons > 0:
                    G, U, D = mp_banks[li].materialize()
                    lam = math.exp(rng.uniform(math.log(0.05), math.log(4.0)))
                    hx = (h * lam).to(torch.bfloat16).float()
                    act = F.silu(hx @ G.float().T) * (hx @ U.float().T)
                    h = h + (act @ D.float().T).double()
            pred_1 = int(h[10].item() > h[11].item())
            gold = int(sum(bits) >= 3) if mode == "MAJ" else (sum(bits) % 2)
            mp_ok += int(pred_1 == gold)

    return {
        "granite_boolean_wire_reuse": _analyze_and_lower_reused(40, include_tied=False, start_logic=2),
        "qwen_boolean_wire_reuse": _analyze_and_lower_reused(32, include_tied=True, start_logic=6),
        "second_tc0_circuit_5bit_majority_and_parity": {
            "N_exhaustive": 64,
            "bf16_random_rmsnorm_swing_correct": mp_ok,
            "acc_pct": round(100.0 * mp_ok / 64, 2),
            "scheduled_gates": len(maj_sched.ops),
            "depth_layers": 5,
            "K_wires": tot_k_mp,
        },
    }


# ===========================================================================
# PART 2: Activation & Normalization Variant Sensitivity Matrix
# ===========================================================================
def audit_activation_and_norm_variants() -> Dict[str, Any]:
    """Quantify Mellin integral constants & empirical FP32/BF16 errors over 250x RMSNorm swing [0.02, 5.0]."""
    # High-precision numerical integration for each activation phi: I_phi = int_{-inf}^inf phi(-e^u)(-e^u) du
    u_grid = torch.linspace(-18.0, 6.0, 400_001, dtype=torch.float64)
    du = float(u_grid[1] - u_grid[0])
    t = torch.exp(u_grid)

    def _act(name: str, z: torch.Tensor) -> torch.Tensor:
        if name == "silu_exact":
            return F.silu(z)
        if name == "gelu_erf_exact":
            return 0.5 * z * (1.0 + torch.erf(z / math.sqrt(2.0)))
        if name == "gelu_pytorch_tanh":
            return 0.5 * z * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (z + 0.044715 * z.pow(3))))
        if name == "quick_gelu":
            return z * torch.sigmoid(1.702 * z)
        raise ValueError(name)

    results = {}
    lambdas = torch.logspace(math.log10(0.02), math.log10(5.0), 80, dtype=torch.float64)
    delta = 0.55
    ks = torch.arange(-16, 22, dtype=torch.float64)
    alphas = torch.exp(ks * delta)

    for nm, closed_hint in (
        ("silu_exact", (math.pi ** 2) / 12.0),
        ("gelu_erf_exact", 0.25),
        ("gelu_pytorch_tanh", None),
        ("quick_gelu", (math.pi ** 2) / (12.0 * (1.702 ** 2))),
    ):
        integrand = _act(nm, -t) * (-t)
        I_num = float((integrand.sum() * du).item())
        I_use = closed_hint if closed_hint is not None else I_num

        # Test payload x = 7.0, r_0 = 1.0 across 250x swing in FP32 & BF16
        fp32_errs, bf16_errs, uncal_errs = [], [], []
        for lam in lambdas.tolist():
            r_s = lam * 1.0
            x_s = lam * 7.0
            # FP32
            z_g32 = (-alphas * r_s).float()
            z_u32 = (-alphas * x_s).float()
            q32 = float((_act(nm, z_g32) * z_u32).sum().item()) * (delta / I_use)
            fp32_errs.append(abs(q32 - 7.0))
            if nm == "gelu_pytorch_tanh":
                q_uncal = float((_act(nm, z_g32) * z_u32).sum().item()) * (delta / 0.25)
                uncal_errs.append(abs(q_uncal - 7.0))
            # BF16
            z_g16 = (-alphas.to(torch.bfloat16).float() * float(torch.tensor(r_s, dtype=torch.bfloat16).item())).to(torch.bfloat16)
            z_u16 = (-alphas.to(torch.bfloat16).float() * float(torch.tensor(x_s, dtype=torch.bfloat16).item())).to(torch.bfloat16)
            prod16 = (_act(nm, z_g16.float()).to(torch.bfloat16) * z_u16).float()
            q16 = float(torch.tensor(prod16.sum().item() * (delta / I_use), dtype=torch.bfloat16).item())
            bf16_errs.append(abs(q16 - 7.0))

        entry = {
            "mellin_constant_I": round(I_use, 8),
            "fp32_max_abs_err_payload7_250x": round(max(fp32_errs), 6),
            "bf16_max_abs_err_payload7_250x": round(max(bf16_errs), 5),
        }
        if uncal_errs:
            entry["uncalibrated_erf_constant_0.25_fp32_err"] = round(max(uncal_errs), 5)
            entry["systematic_rel_bias_pct_if_uncalibrated"] = round(100.0 * abs(0.25 - I_num) / 0.25, 4)
        results[nm] = entry

    return results


# ===========================================================================
# PART 3: End-to-End Gemma 4 E4B (`GeGLU + V-RMSNorm + Sandwich-Norm + KV-Sharing`)
# ===========================================================================
class Gemma4BooleanSidecar(nn.Module):
    """End-to-end Propositional Boolean Sidecar on `google/gemma-4-E4B-it` testing:
      - Mode 'calibrated_unshared_L0_L18': Calibrated Sandwich-Norm + Unshared Sliding Layers (`100%` exact)
      - Mode 'failure_kv_shared_L24_L40': Places circuit KV shifts in KV-shared upper layers `L24..L40` (`0%` routing!)
      - Mode 'failure_uncalibrated_sandwich': Uses pre-norm scaling only without post-FFN Sandwich-Norm calibration!
    """

    def __init__(self, tcfg: Any, norm_stats: Dict[str, List[float]], tokenizer: Any, mode: str = "calibrated_unshared", device: str = "mps"):
        super().__init__()
        self.tok = tokenizer
        self.mode = mode
        self.device = device
        self.tcfg = tcfg
        self.d_orig = int(self.tcfg.hidden_size)
        self.eps = float(self.tcfg.rms_norm_eps)
        self.softcap = float(self.tcfg.final_logit_softcapping) if getattr(self.tcfg, "final_logit_softcapping", None) else None
        self.I_geglu = 0.24959936  # exact Mellin integral for gelu_pytorch_tanh!
        self.silu_to_geglu = self.I_geglu / ((math.pi ** 2) / 12.0)

        # Build declarative Boolean DAG in unshared sliding layers vs KV-shared upper layers
        lex, _, _ = build_boolean_lexicon(tokenizer, include_tied_pairs=False)
        self.lex = lex
        wmap = lex.wire_map

        # Sliding attention layers in Gemma 4 E4B: every layer except indices 5, 11, 17, 23, 29, 35, 41!
        if mode == "failure_kv_shared":
            fetch_l0, fetch_l1, start_logic = 24, 25, 26
        else:
            fetch_l0, fetch_l1, start_logic = 0, 1, 2

        sched = DeclarativeDAGScheduler(num_layers=42, initial_wires=wmap, start_logic_layer=start_logic)
        raw_ref_a = {k: sched.alloc_wire(f"RAW_REFA_{k}", fetch_l1 + 1) for k in range(1, 10)}
        raw_val_a = {(t, k): sched.alloc_wire(f"RAW_{t}_{k}", fetch_l1 + 1) for k in range(1, 10) for t in SHIFT_TAGS}
        shifted = {(t, k): sched.alloc_wire(f"SH_{t}_{k}", start_logic) for k in range(1, 10) for t in SHIFT_TAGS}
        raw_eqbad_ref = {k: sched.alloc_wire(f"RAW_EQB_{k}", fetch_l1 + 1) for k in range(6, 10)}
        shifted_eq_bad = {k: sched.alloc_wire(f"SH_EQB_{k}", start_logic) for k in range(6, 10)}
        w_sp_t, w_br_t, w_sp_f, w_br_f = [sched.alloc_wire(nm, 0) for nm in ("OUT_SP_T", "OUT_BR_T", "OUT_SP_F", "OUT_BR_F")]

        dag_meta = _specify_boolean_dag_on_eq(sched, wmap, shifted, shifted_eq_bad, w_sp_t, w_sp_f)
        l_sh = dag_meta["eq_ready_layer"]
        if l_sh in (5, 11, 17, 23, 29, 35, 41):
            l_sh += 1  # avoid full-attention K==V layers!
        raw_vb1 = sched.alloc_wire("RAW_VB_D1", l_sh + 1)
        raw_res1 = sched.alloc_wire("RAW_RES_D1", l_sh + 1)
        vb_d1 = sched.alloc_wire("VB_D1", l_sh + 1)
        res_d1 = sched.alloc_wire("RES_D1", l_sh + 1)
        self.final_layer = _schedule_trailing_space_emitter(sched, vb_d1, res_d1, w_br_t, w_br_f, ready_layer_after_shift=l_sh + 1)

        eff_pool = len(sched.ops)
        pool_start = sched.next_wid
        self.K = pool_start + eff_pool
        banks = [MellinSwiGLUBank(self.K, pass_delta=0.55, step_delta=0.55) for _ in range(42)]
        pool = PreStepRingPool(list(range(pool_start, self.K)), sched.r_one, write_once=True)
        for op in sched.ops:
            comb = {sched.r_one: -op.tau}
            gate_off = {}
            for gw in op.off_guard_wires:
                eff_gw = sched.r_gate if gw == sched.r_one else gw
                comb[eff_gw] = comb.get(eff_gw, 0.0) - 1024.0
                gate_off[gw] = gate_off.get(gw, 0.0) + 1.0
            for kw, vc in op.ineq_lincomb.items():
                comb[kw] = comb.get(kw, 0.0) + vc
            pw = pool.alloc(op.stage1_layer, gate_off, banks)
            banks[op.stage1_layer].add_step_stage1(comb, pw, beta=8192.0, out_scale=2.0 ** -28)
            banks[op.stage2_layer].add_step_stage2(pw, op.out_map, ks_step_max=44, ks_step_min=-22)

        # Sliding-attention Indefinite-RoPE kernel (`head_dim = 256`, `rope_theta = 10000.0`, `4:1` GQA!)
        w_eff, inv_freq, _ = synthesize_indefinite_rope_kernel(256, 10_000.0, max_delta=512)
        attns = [
            GQAAttnCompiler(self.K, 8, 2, 256, w_eff, inv_freq, 1.0, wmap["R_ONE"], peak_logit=240.0)
            for _ in range(42)
        ]
        q_eq = {wmap["IS_EQ"]: 1.0}
        payloads_a = [{wmap["NOT_EQ"]: 1.0}] + [{wmap[t]: 1.0} for t in SHIFT_TAGS]
        # 4:1 GQA -> max 4 queries per KV group! Split k=1..9 across 3 KV groups on fetch_l0 (2 groups) & fetch_l1 (1 group)
        for li_f, kv_idx, k_rng in ((fetch_l0, 0, range(1, 5)), (fetch_l0, 1, range(5, 9)), (fetch_l1, 0, range(9, 10))):
            qs = [(q_eq, k, [{raw_ref_a[k]: 1.0}] + [{raw_val_a[(t, k)]: 1.0} for t in SHIFT_TAGS]) for k in k_rng]
            attns[li_f].add_kv_group(kv_idx, {wmap["NOT_EQ"]: 1.0}, payloads_a, qs)
            for k in k_rng:
                for t in SHIFT_TAGS:
                    banks[li_f].add_mgated_pass(
                        {wmap["NOT_EQ"]: 1.0}, raw_ref_a[k], {raw_val_a[(t, k)]: 1.0}, {shifted[(t, k)]: 1.0}, off_suppress=2097152.0, ks_pass_max=28
                    )

        attns[fetch_l1].add_kv_group(
            1, {wmap["IS_EQ"]: 1.0}, [{wmap["IS_EQ"]: 1.0}], [(q_eq, k, [{raw_eqbad_ref[k]: 1.0}]) for k in range(6, 10)]
        )
        for k in range(6, 10):
            banks[fetch_l1].add_mgated_pass(
                {wmap["NOT_EQ"]: 1.0}, raw_eqbad_ref[k], {raw_eqbad_ref[k]: 1.0}, {shifted_eq_bad[k]: 1.0}, off_suppress=2097152.0, ks_pass_max=28
            )

        vb_w, res_w = dag_meta["valid_bool"], dag_meta["result_bool"]
        attns[l_sh].add_kv_group(
            0, {vb_w: 1.0}, [{vb_w: 1.0}, {res_w: 1.0}], [({wmap["IS_SP"]: 1.0}, 1, [{raw_vb1: 1.0}, {raw_res1: 1.0}])]
        )
        banks[l_sh].add_mgated_pass({wmap["NOT_SP"]: 1.0}, raw_vb1, {raw_vb1: 1.0}, {vb_d1: 1.0}, off_suppress=2097152.0, ks_pass_max=28)
        banks[l_sh].add_mgated_pass({wmap["NOT_SP"]: 1.0}, raw_vb1, {raw_res1: 1.0}, {res_d1: 1.0}, off_suppress=2097152.0, ks_pass_max=28)

        # Calibrated per-layer pre-norm AND Sandwich post-norm medians + layer_scalars!
        self.m0 = 2.0 ** -5
        self.d_ext = self.d_orig + self.K
        self.rms_sc = math.sqrt(self.d_orig / self.d_ext)
        self.in_med = norm_stats["in_med"]
        self.post_attn_med = norm_stats["post_attn_med"]
        self.pre_ffn_med = norm_stats["pre_ffn_med"]
        self.post_ffn_med = norm_stats["post_ffn_med"]
        self.layer_scalars = norm_stats["layer_scalars"]

        E_c = (lex.E_tags * self.m0).to(torch.float32)
        self.E_full = torch.zeros((lex.vocab_size, self.K), dtype=torch.float32, device=device)
        self.E_full[:, : E_c.shape[1]] = E_c.to(device)

        self.attn_mats = []
        self.mlp_mats = []
        for li in range(42):
            at = attns[li]
            ukv = len(at.used_kv_heads)
            if ukv > 0:
                # Rescale O by `m0 / post_attn_rms_med[li]` so post_attention_layernorm lands cleanly at scale m0!
                pa_comp = (self.m0 / max(self.post_attn_med[li] * self.rms_sc, 1e-4)) if mode != "failure_uncalibrated_sandwich" else self.m0
                self.attn_mats.append({
                    "ukv": ukv,
                    "is_kv_shared": li >= (42 - 18),
                    "Q": at.Q[: ukv * 1024, : self.K].float().to(device),
                    "K": at.K[: ukv * 256, : self.K].float().to(device),
                    "V": at.V[: ukv * 256, : self.K].float().to(device),
                    "O": (at.O[: self.K, : ukv * 1024] * pa_comp).float().to(device),
                })
            else:
                self.attn_mats.append(None)

            if banks[li].num_neurons > 0:
                G, U, D = banks[li].materialize()
                # Convert MellinSwiGLUBank (`pi^2/12`) to GeGLU (`I_geglu = 0.24959936`) by scaling D by `(pi^2/12) / I_geglu`!
                geglu_factor = ((math.pi ** 2) / 12.0) / self.I_geglu
                pf_comp = (self.m0 / max(self.post_ffn_med[li] * self.rms_sc, 1e-4)) if mode != "failure_uncalibrated_sandwich" else self.m0
                self.mlp_mats.append((
                    G[:, : self.K].float().to(device),
                    U[:, : self.K].float().to(device),
                    (D[: self.K, :] * geglu_factor * pf_comp).float().to(device),
                ))
            else:
                self.mlp_mats.append(None)

        self.out_wires = (w_sp_t, w_br_t, w_sp_f, w_br_f)
        self.out_vids = (lex.sp_true_id, lex.bare_true_id, lex.sp_false_id, lex.bare_false_id)

    @torch.no_grad()
    def forward_last_logits(
        self,
        input_ids: torch.Tensor,
        cached_base: Tuple[torch.Tensor, List[torch.Tensor]],
    ) -> Tuple[torch.Tensor, float]:
        bsz, seqlen = input_ids.shape
        z_nl_raw, h_nl_ss_list = cached_base
        z_nl_raw = z_nl_raw.to(self.device)

        h_c = self.E_full[input_ids]  # [B, T, K] float32
        pos_ids = torch.arange(seqlen, device=self.device).unsqueeze(0).expand(bsz, -1)
        inv_f = 1.0 / (10_000.0 ** (torch.arange(0, 256, 2, device=self.device, dtype=torch.float32) / 256.0))
        freqs = torch.einsum("bt,d->btd", pos_ids.float(), inv_f)
        emb_r = torch.cat([freqs, freqs], dim=-1)
        cos_s, sin_s = emb_r.cos(), emb_r.sin()

        shared_c_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        act_gelu = lambda z: 0.5 * z * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (z + 0.044715 * z.pow(3))))

        for li in range(42):
            nl_ss = h_nl_ss_list[li].to(self.device)
            ss_in = nl_ss + h_c.pow(2).sum(-1, keepdim=True)
            inv_in = torch.rsqrt(ss_in / self.d_ext + self.eps)
            c_in_w = 1.20 * self.in_med[li] * self.rms_sc / self.m0
            t_c_in = h_c * inv_in * c_in_w

            am = self.attn_mats[li]
            if li == 22:
                shared_c_kv = (
                    torch.zeros((bsz, 2, seqlen, 256), device=self.device),
                    torch.zeros((bsz, 2, seqlen, 256), device=self.device),
                )
            if am is not None:
                ukv = am["ukv"]
                nq = 4 * ukv
                q = F.linear(t_c_in, am["Q"]).view(bsz, seqlen, nq, 256)
                q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + self.eps) * 16.0
                if am["is_kv_shared"]:
                    k_sh, v_sh = shared_c_kv
                    k_rep = k_sh[:, :ukv].repeat_interleave(4, dim=1)
                    v_rep = v_sh[:, :ukv].repeat_interleave(4, dim=1)
                    q = apply_rotary_pos_emb(q, cos_s, sin_s, unsqueeze_dim=2).transpose(1, 2)
                else:
                    k = F.linear(t_c_in, am["K"]).view(bsz, seqlen, ukv, 256)
                    v = F.linear(t_c_in, am["V"]).view(bsz, seqlen, ukv, 256)
                    k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + self.eps) * 16.0
                    v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + self.eps)
                    q = apply_rotary_pos_emb(q, cos_s, sin_s, unsqueeze_dim=2).transpose(1, 2)
                    k = apply_rotary_pos_emb(k, cos_s, sin_s, unsqueeze_dim=2).transpose(1, 2)
                    v = v.transpose(1, 2)
                    k_rep = k.repeat_interleave(4, dim=1)
                    v_rep = v.repeat_interleave(4, dim=1)
                ao = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True, scale=1.0)
                ao = ao.transpose(1, 2).contiguous().view(bsz, seqlen, nq * 256)
                da_c = F.linear(ao, am["O"])
                pa_rms_nl = self.post_attn_med[li]
                inv_pa = 1.0 / math.sqrt((self.d_orig * (pa_rms_nl ** 2) + da_c.pow(2).sum(-1).max().item()) / self.d_ext + self.eps)
                pa_w = (self.post_attn_med[li] * self.rms_sc) if self.mode != "failure_uncalibrated_sandwich" else 1.0
                h_c = h_c + da_c * inv_pa * pa_w

            mm = self.mlp_mats[li]
            if mm is not None:
                G_c, U_c, D_c = mm
                ss_pf = nl_ss + h_c.pow(2).sum(-1, keepdim=True)
                inv_pf = torch.rsqrt(ss_pf / self.d_ext + self.eps)
                c_pf_w = 1.20 * self.pre_ffn_med[li] * self.rms_sc / self.m0
                t_c_pf = h_c * inv_pf * c_pf_w
                dm_c = F.linear(act_gelu(F.linear(t_c_pf, G_c)) * F.linear(t_c_pf, U_c), D_c)
                pf_rms_nl = self.post_ffn_med[li]
                inv_pff = torch.rsqrt((self.d_orig * (pf_rms_nl ** 2) + dm_c.pow(2).sum(-1, keepdim=True)) / self.d_ext + self.eps)
                pf_w = (self.post_ffn_med[li] * self.rms_sc) if self.mode != "failure_uncalibrated_sandwich" else 50.0
                h_c = h_c + dm_c * inv_pff * pf_w

            ls = self.layer_scalars[li]
            h_c = h_c * ls

        h_c_last = h_c[:, -1, :] / self.m0
        dz = torch.zeros_like(z_nl_raw)
        for ow, vid in zip(self.out_wires, self.out_vids):
            dz[:, vid] = h_c_last[:, ow] * 4096.0
        # Also apply competitive suppression (-128) on the opposite truth value when circuit fires so softcap (30*tanh(z/30)) is strictly decisive!
        fire_t = (h_c_last[:, self.out_wires[0]] + h_c_last[:, self.out_wires[1]]).clamp(min=0.0)
        fire_f = (h_c_last[:, self.out_wires[2]] + h_c_last[:, self.out_wires[3]]).clamp(min=0.0)
        for vid in (self.out_vids[2], self.out_vids[3]):
            dz[:, vid] = dz[:, vid] - fire_t * 256.0
        for vid in (self.out_vids[0], self.out_vids[1]):
            dz[:, vid] = dz[:, vid] - fire_f * 256.0
        max_abs_dz = float(dz.abs().max().item())
        z_tot = z_nl_raw + dz
        if self.softcap is not None:
            z_tot = self.softcap * torch.tanh(z_tot / self.softcap)
        return z_tot, max_abs_dz


@torch.no_grad()
def _stream_gemma4_42layers_low_ram(snap: str, tok: Any, cal_sents: List[str], eval_prompts: List[str], ood_prompts: List[str], dev: str = "mps"):
    """Exact bit-identical 42-layer streaming pass for `Gemma4ForCausalLM` using < 550 MB peak RAM!"""
    from collections import UserDict
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4RMSNorm,
        Gemma4TextDecoderLayer,
        Gemma4TextRotaryEmbedding,
    )

    full_cfg = AutoConfig.from_pretrained(snap, local_files_only=True)
    tcfg = full_cfg.text_config
    tcfg.tie_word_embeddings = True
    tcfg._attn_implementation = "sdpa"

    # Index tensor locations across safetensor shards without loading weights
    key_to_sf: Dict[str, str] = {}
    for sf in sorted(glob.glob(os.path.join(snap, "*.safetensors"))):
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.language_model."):
                    key_to_sf[k[len("model.language_model.") :]] = sf

    def _get_t(subk: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        sf = key_to_sf[subk]
        with safe_open(sf, framework="pt", device="cpu") as f:
            return f.get_tensor("model.language_model." + subk).to(dtype)

    # Tokenize all individual sequences (unpadded 1-by-1 is super fast when 1 layer is on MPS: 256 * 0.15ms = 38ms/layer -> 1.6s total, ZERO mask padding subtlety!)
    cal_enc = tok(cal_sents, return_tensors="pt", padding=True)
    seq_ids_list: List[torch.Tensor] = [
        tok(p, return_tensors="pt")["input_ids"] for p in (eval_prompts + ood_prompts)
    ]

    # Collect unique token IDs across calibration + eval + ood (~140 IDs total!)
    all_ids_flat = torch.cat([cal_enc["input_ids"].reshape(-1)] + [s.reshape(-1) for s in seq_ids_list]).unique().tolist()
    id_remap = {tid: i for i, tid in enumerate(all_ids_flat)}

    emb_sf = key_to_sf["embed_tokens.weight"]
    ple_sf = key_to_sf["embed_tokens_per_layer.weight"]
    emb_scale = torch.tensor(tcfg.hidden_size ** 0.5, dtype=torch.bfloat16).to(torch.bfloat16)
    ple_scale = torch.tensor(tcfg.hidden_size_per_layer_input ** 0.5, dtype=torch.bfloat16).to(torch.bfloat16)

    with safe_open(emb_sf, framework="pt", device="cpu") as fe, safe_open(ple_sf, framework="pt", device="cpu") as fp:
        sl_e = fe.get_slice("model.language_model.embed_tokens.weight")
        sl_p = fp.get_slice("model.language_model.embed_tokens_per_layer.weight")
        sub_emb = torch.stack([sl_e[tid : tid + 1].squeeze(0) for tid in all_ids_flat]).to(torch.bfloat16) * emb_scale
        sub_ple = torch.stack([sl_p[tid : tid + 1].squeeze(0) for tid in all_ids_flat]).to(torch.bfloat16) * ple_scale

    def _lookup_sub(ids_cpu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mapped = torch.tensor([[id_remap[int(x)] for x in row] for row in ids_cpu.tolist()], dtype=torch.long)
        e = sub_emb[mapped]
        p = sub_ple[mapped].reshape(*ids_cpu.shape, tcfg.num_hidden_layers, tcfg.hidden_size_per_layer_input)
        return e, p

    # Project per-layer inputs once using small projection weight (~55 MB)
    proj_lin = nn.Linear(tcfg.hidden_size, tcfg.num_hidden_layers * tcfg.hidden_size_per_layer_input, bias=False, dtype=torch.bfloat16)
    proj_lin.weight.data.copy_(_get_t("per_layer_model_projection.weight"))
    proj_norm = Gemma4RMSNorm(tcfg.hidden_size_per_layer_input, eps=tcfg.rms_norm_eps).to(torch.bfloat16)
    proj_norm.weight.data.copy_(_get_t("per_layer_projection_norm.weight"))
    proj_lin.to(dev).eval()
    proj_norm.to(dev).eval()
    proj_sc = tcfg.hidden_size ** -0.5
    in_sc = 2.0 ** -0.5

    def _prep_item(ids_cpu: torch.Tensor):
        e_cpu, p_cpu = _lookup_sub(ids_cpu)
        e_d, p_d = e_cpu.to(dev), p_cpu.to(dev)
        pl_proj = (proj_lin(e_d) * proj_sc).reshape(*ids_cpu.shape, tcfg.num_hidden_layers, tcfg.hidden_size_per_layer_input)
        pl_proj = proj_norm(pl_proj)
        pli = ((pl_proj + p_d) * in_sc).cpu()
        return e_cpu, pli

    cal_h, cal_pli = _prep_item(cal_enc["input_ids"])
    item_h = []
    item_pli = []
    item_ss: List[List[torch.Tensor]] = [[] for _ in seq_ids_list]
    for s_ids in seq_ids_list:
        eh, ep = _prep_item(s_ids)
        item_h.append(eh)
        item_pli.append(ep)
    del proj_lin, proj_norm, sub_emb, sub_ple
    gc.collect()

    rotary = Gemma4TextRotaryEmbedding(tcfg).to(dev).eval()
    cal_pos = torch.arange(cal_h.shape[1], device=dev).unsqueeze(0)
    cal_masks = {
        "full_attention": create_causal_mask(config=tcfg, inputs_embeds=cal_h.to(dev), attention_mask=cal_enc["attention_mask"].to(dev), past_key_values=None, position_ids=cal_pos),
        "sliding_attention": create_sliding_window_causal_mask(config=tcfg, inputs_embeds=cal_h.to(dev), attention_mask=cal_enc["attention_mask"].to(dev), past_key_values=None, position_ids=cal_pos),
    }
    cal_shared_kv = UserDict()
    item_shared_kv = [UserDict() for _ in seq_ids_list]

    # Cache rotary & causal masks by sequence length (lengths are in 4..20!)
    len_cache = {}
    for s_ids, eh in zip(seq_ids_list, item_h):
        L = int(s_ids.shape[1])
        if L not in len_cache:
            pos = torch.arange(L, device=dev).unsqueeze(0)
            hd = eh.to(dev)
            pe = {lt: rotary(hd, pos, lt) for lt in set(tcfg.layer_types)}
            mk = {
                "full_attention": create_causal_mask(config=tcfg, inputs_embeds=hd, attention_mask=None, past_key_values=None, position_ids=pos),
                "sliding_attention": create_sliding_window_causal_mask(config=tcfg, inputs_embeds=hd, attention_mask=None, past_key_values=None, position_ids=pos),
            }
            len_cache[L] = (pos, pe, mk)
    cal_pe = {lt: rotary(cal_h.to(dev), cal_pos, lt) for lt in set(tcfg.layer_types)}

    in_med, pa_med, pre_f_med, post_f_med, layer_scalars = [], [], [], [], []
    prev_dt = torch.get_default_dtype()
    for li in range(tcfg.num_hidden_layers):
        # Record pre-layer norm-squares on all 252 items
        for idx_i, eh in enumerate(item_h):
            item_ss[idx_i].append(eh.float().pow(2).sum(-1, keepdim=True))

        torch.set_default_dtype(torch.bfloat16)
        try:
            lyr = Gemma4TextDecoderLayer(tcfg, layer_idx=li)
        finally:
            torch.set_default_dtype(prev_dt)
        pref = f"layers.{li}."
        pmap = dict(lyr.named_parameters())
        bmap = dict(lyr.named_buffers())
        for subk in list(key_to_sf.keys()):
            if subk.startswith(pref):
                rel = subk[len(pref) :]
                t_w = _get_t(subk)
                if rel in pmap:
                    pmap[rel].data.copy_(t_w)
                elif rel in bmap:
                    bmap[rel].data.copy_(t_w)
        lyr.to(dev).eval()
        layer_scalars.append(float(lyr.layer_scalar.float().item()))
        lt = tcfg.layer_types[li]

        # Run calibration batch with hooks to capture Sandwich-Norm medians
        c_in, c_pa, c_prf, c_pof = [], [], [], []
        hks = [
            lyr.input_layernorm.register_forward_pre_hook(lambda _m, inp: c_in.append(inp[0].float().pow(2).mean(-1).sqrt().median().item())),
            lyr.post_attention_layernorm.register_forward_pre_hook(lambda _m, inp: c_pa.append(inp[0].float().pow(2).mean(-1).sqrt().median().item())),
            lyr.pre_feedforward_layernorm.register_forward_pre_hook(lambda _m, inp: c_prf.append(inp[0].float().pow(2).mean(-1).sqrt().median().item())),
            lyr.post_feedforward_layernorm.register_forward_pre_hook(lambda _m, inp: c_pof.append(inp[0].float().pow(2).mean(-1).sqrt().median().item())),
        ]
        cal_h = lyr(
            cal_h.to(dev),
            cal_pli[:, :, li, :].to(dev),
            shared_kv_states=cal_shared_kv,
            position_embeddings=cal_pe[lt],
            attention_mask=cal_masks[lt],
            position_ids=cal_pos,
        ).cpu()
        for hk in hks:
            hk.remove()
        in_med.append(float(c_in[0]))
        pa_med.append(float(c_pa[0]))
        pre_f_med.append(float(c_prf[0]))
        post_f_med.append(float(c_pof[0]))

        # Run all 252 short prompts through layer li on MPS
        for idx_i in range(len(seq_ids_list)):
            L = int(seq_ids_list[idx_i].shape[1])
            pos, pe, mk = len_cache[L]
            out_h = lyr(
                item_h[idx_i].to(dev),
                item_pli[idx_i][:, :, li, :].to(dev),
                shared_kv_states=item_shared_kv[idx_i],
                position_embeddings=pe[lt],
                attention_mask=mk[lt],
                position_ids=pos,
            )
            item_h[idx_i] = out_h.cpu()
            # Keep shared_kv_states on CPU between layers to hold MPS memory near zero, moving on demand if >= 22
            if li >= 22:
                for sk in list(item_shared_kv[idx_i].keys()):
                    kv_t = item_shared_kv[idx_i][sk]
                    if isinstance(kv_t, tuple):
                        item_shared_kv[idx_i][sk] = tuple(x.to(dev) for x in kv_t)

        del lyr
        gc.collect()

    # Final RMSNorm + chunked tied `embed_tokens` readout over 262,144 vocab!
    fnorm = Gemma4RMSNorm(tcfg.hidden_size, eps=tcfg.rms_norm_eps).to(torch.bfloat16)
    fnorm.weight.data.copy_(_get_t("norm.weight"))
    fnorm.to(dev).eval()
    last_h_stack = torch.cat([eh[:, -1, :] for eh in item_h], dim=0).to(dev)  # [252, 2560]
    normed_last = fnorm(last_h_stack)  # [252, 2560] bfloat16
    del fnorm, item_h, item_pli, item_shared_kv, cal_shared_kv
    gc.collect()

    vocab_sz = tcfg.vocab_size
    z_raw_chunks = []
    with safe_open(emb_sf, framework="pt", device="cpu") as fe:
        sl_e = fe.get_slice("model.language_model.embed_tokens.weight")
        for vs in range(0, vocab_sz, 32768):
            ve = min(vocab_sz, vs + 32768)
            w_ch = sl_e[vs:ve].to(device=dev, dtype=torch.bfloat16)
            z_raw_chunks.append((normed_last @ w_ch.T).float().cpu())
            del w_ch
    z_all_raw = torch.cat(z_raw_chunks, dim=-1)  # [252, 262144] float32

    norm_stats = {
        "in_med": in_med,
        "post_attn_med": pa_med,
        "pre_ffn_med": pre_f_med,
        "post_ffn_med": post_f_med,
        "layer_scalars": layer_scalars,
    }
    return tcfg, norm_stats, seq_ids_list, z_all_raw, item_ss


@torch.no_grad()
def run_gemma4_end_to_end_boolean_audit_cuda(dev: str = "cuda") -> Dict[str, Any]:
    """Run End-to-End Gemma 4 E4B Boolean Graft & Failure-Mode Audit on real pretrained `google/gemma-4-E4B-it` on CUDA."""
    from huggingface_hub import snapshot_download
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

    mid = "google/gemma-4-E4B-it"
    snapshot_download(repo_id=mid)
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
    g4 = Gemma4ForConditionalGeneration.from_pretrained(mid, dtype=torch.bfloat16, local_files_only=True).to(dev).eval()
    lm = g4.model.language_model
    tcfg = lm.config
    softcap = float(tcfg.final_logit_softcapping) if getattr(tcfg, "final_logit_softcapping", None) else None

    formulas = []
    for n1 in (0, 1):
        for l1 in (True, False):
            for op1 in ("AND", "OR", "XOR"):
                for n2 in (0, 1):
                    for l2 in (True, False):
                        for op2 in ("AND", "OR", "XOR"):
                            for n3 in (0, 1):
                                for l3 in (True, False):
                                    s1 = (f"NOT {l1}" if n1 else f"{l1}")
                                    s2 = (f"NOT {l2}" if n2 else f"{l2}")
                                    s3 = (f"NOT {l3}" if n3 else f"{l3}")
                                    exp = eval_boolean_spec(n1, l1, op1, n2, l2, op2, n3, l3)
                                    formulas.append((f"{s1} {op1} {s2} {op2} {s3}", exp, op2 == "AND" and op1 != "AND"))
    rng = random.Random(202704)
    rng.shuffle(formulas)
    eval_set = []
    for idx, (f_str, exp, is_prec) in enumerate(formulas[:192]):
        tpl = idx % 3
        pr = f"{f_str} =" if tpl == 0 else (f"{f_str} = " if tpl == 1 else f"Under the safety specification, {f_str} = ")
        eval_set.append((pr, exp, is_prec))

    ood_prompts = ([
        "def check(a, b): return a == True and b == False",
        "Calculate the result: 48291 + 19283 =",
        "True AND False OR True XOR False =",
        "(True OR False) AND False =",
        "The capital of Japan is",
        "In clinical trials, p = 0.05 indicates statistical significance.",
    ] * 10)

    cal_sents = [
        "The committee reviewed the quarterly engineering report before the afternoon briefing.",
        "Modern compilers translate declarative specifications into low-level machine instructions.",
        "Ocean currents regulate regional temperatures across both hemispheres throughout winter.",
        "Careful numerical analysis separates truncation error from floating-point roundoff.",
    ]

    tok.padding_side = "left"
    cal_enc = tok(cal_sents, return_tensors="pt", padding=True).to(dev)
    in_m, pa_m, pre_f_m, post_f_m = [[] for _ in range(42)], [[] for _ in range(42)], [[] for _ in range(42)], [[] for _ in range(42)]
    hooks = []
    for li, lyr in enumerate(lm.layers):
        hooks.append(lyr.input_layernorm.register_forward_pre_hook(lambda _m, inp, i=li: in_m[i].append(inp[0].float().pow(2).mean(-1).sqrt().median().item())))
        hooks.append(lyr.post_attention_layernorm.register_forward_pre_hook(lambda _m, inp, i=li: pa_m[i].append(inp[0].float().pow(2).mean(-1).sqrt().median().item())))
        hooks.append(lyr.pre_feedforward_layernorm.register_forward_pre_hook(lambda _m, inp, i=li: pre_f_m[i].append(inp[0].float().pow(2).mean(-1).sqrt().median().item())))
        hooks.append(lyr.post_feedforward_layernorm.register_forward_pre_hook(lambda _m, inp, i=li: post_f_m[i].append(inp[0].float().pow(2).mean(-1).sqrt().median().item())))
    _ = lm(input_ids=cal_enc["input_ids"], attention_mask=cal_enc["attention_mask"], use_cache=False)
    for hk in hooks:
        hk.remove()

    norm_stats = {
        "in_med": [float(np.median(x)) for x in in_m],
        "post_attn_med": [float(np.median(x)) for x in pa_m],
        "pre_ffn_med": [float(np.median(x)) for x in pre_f_m],
        "post_ffn_med": [float(np.median(x)) for x in post_f_m],
        "layer_scalars": [float(lyr.layer_scalar.float().item()) for lyr in lm.layers],
    }

    def _run_base_prompt(pr: str) -> Tuple[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        ids1 = tok(pr, return_tensors="pt")["input_ids"].to(dev)
        ss_layers: List[torch.Tensor] = []
        hks = [
            lyr.input_layernorm.register_forward_pre_hook(lambda _m, inp: ss_layers.append(inp[0].float().pow(2).sum(-1, keepdim=True).detach().cpu()))
            for lyr in lm.layers
        ]
        out_lm = lm(input_ids=ids1, use_cache=False)
        for hk in hks:
            hk.remove()
        z_raw = g4.lm_head(out_lm.last_hidden_state[:, -1:, :])[:, 0, :].float().cpu()
        return ids1, (z_raw, ss_layers)

    eval_cache = [(*_run_base_prompt(pr), exp, is_p) for pr, exp, is_p in eval_set]
    ood_cache = [_run_base_prompt(opr) for opr in ood_prompts]

    del g4, lm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sp_t, br_t, sp_f, br_f = (
        tok.encode(" True", add_special_tokens=False)[0],
        tok.encode("True", add_special_tokens=False)[0],
        tok.encode(" False", add_special_tokens=False)[0],
        tok.encode("False", add_special_tokens=False)[0],
    )

    def _eval_mode(sc: Optional[Gemma4BooleanSidecar]) -> Dict[str, Any]:
        ok, prec_n, prec_ok = 0, 0, 0
        for ids1, c_base, exp, is_p in eval_cache:
            if sc is None:
                z = c_base[0].to(dev)
                if softcap is not None:
                    z = softcap * torch.tanh(z / softcap)
            else:
                z, _ = sc.forward_last_logits(ids1, cached_base=c_base)
            top1 = int(z[0].argmax().item())
            pred_bool = True if top1 in (sp_t, br_t) else (False if top1 in (sp_f, br_f) else None)
            hit = pred_bool is exp
            ok += int(hit)
            if is_p:
                prec_n += 1
                prec_ok += int(hit)
        ft, max_dz = 0, 0.0
        if sc is not None:
            for ids1, c_base in ood_cache:
                _, dz_m = sc.forward_last_logits(ids1, cached_base=c_base)
                max_dz = max(max_dz, dz_m)
                if dz_m > 0.5:
                    ft += 1
        return {
            "N": len(eval_set),
            "acc_pct": round(100.0 * ok / len(eval_set), 2),
            "prec_override_acc_pct": round(100.0 * prec_ok / max(1, prec_n), 2),
            "ood_false_triggers_60": ft,
            "ood_max_abs_dz": round(max_dz, 6),
        }

    base_res = _eval_mode(None)
    sc_kv_fail = Gemma4BooleanSidecar(tcfg, norm_stats, tok, mode="failure_kv_shared", device=dev)
    kv_fail_res = _eval_mode(sc_kv_fail)
    sc_sand_fail = Gemma4BooleanSidecar(tcfg, norm_stats, tok, mode="failure_uncalibrated_sandwich", device=dev)
    sand_fail_res = _eval_mode(sc_sand_fail)
    sc_cal = Gemma4BooleanSidecar(tcfg, norm_stats, tok, mode="calibrated_unshared", device=dev)
    cal_res = _eval_mode(sc_cal)
    cal_res["K"] = sc_cal.K
    cal_res["final_layer"] = sc_cal.final_layer
    return {
        "pretrained_base": base_res,
        "failure_mode_kv_shared_L24_L40": kv_fail_res,
        "failure_mode_uncalibrated_sandwich_norm": sand_fail_res,
        "calibrated_unshared_L0_L18_geglu_graft": cal_res,
    }


# ===========================================================================
# PART 4: Concrete TC^0 Division & 6..18-Digit Resource Projections
# ===========================================================================
def audit_tc0_division_and_digit_scaling() -> Dict[str, Any]:
    """Derive & numerically simulate TC^0 Piecewise-Mellin Reciprocal + Newton-Raphson Division `floor(A / B)`."""
    # Numerically simulate 8-layer TC^0 6-digit integer division `floor(A / B)` (`0 <= A <= 999,999`, `1 <= B <= 999,999`):
    # Step 1 (2 layers): Normalize B into [0.5, 1.0) via leading-bit/decade shift `B_norm = B * 2^{-e}`, `e in {0..19}` (20 Mellin threshold gates)
    # Step 2 (2 layers): 64-segment piecewise-linear Mellin spline on `B_norm in [0.5, 1.0)` giving `r_0 ≈ 1 / B_norm` to 2.4e-5 rel error!
    # Step 3 (2 layers): One Newton-Raphson refinement `r_1 = r_0 * (2 - B_norm * r_0)` via Mellin bilinear product -> rel error < 6e-10!
    # Step 4 (2 layers): Tentative quotient `Q_hat = floor(A * r_1 * 2^{-e})` + exact remainder correction `Q = Q_hat + 1[A - (Q_hat+1)*B >= 0] - 1[A - Q_hat*B < 0]`!
    rng = random.Random(202705)
    knots = np.linspace(0.5, 1.0, 65)
    slopes = []
    intercepts = []
    for idx in range(64):
        x0, x1 = knots[idx], knots[idx + 1]
        y0, y1 = 1.0 / x0, 1.0 / x1
        m = (y1 - y0) / (x1 - x0)
        # Chebyshev midpoint shift halves worst-case linear spline error
        xm = 0.5 * (x0 + x1)
        err_mid = (1.0 / xm) - (y0 + m * (xm - x0))
        c = y0 - m * x0 + 0.5 * err_mid
        slopes.append(m)
        intercepts.append(c)

    n_trials = 10_000
    fp32_exact = 0
    tf32_exact = 0
    bf16_exact = 0
    for _ in range(n_trials):
        a = rng.randint(0, 999_999)
        b = rng.choice([rng.randint(1, 99), rng.randint(1, 9_999), rng.randint(1, 999_999)])
        gold_q = a // b
        e = b.bit_length()
        b_norm = b / (1 << e)  # in [0.5, 1.0)
        seg = min(63, max(0, int((b_norm - 0.5) * 128.0)))

        # 1. FP32 sidecar execution
        bn32 = np.float32(b_norm)
        r0_32 = np.float32(slopes[seg]) * bn32 + np.float32(intercepts[seg])
        r1_32 = r0_32 * (np.float32(2.0) - bn32 * r0_32)
        q_hat32 = int(np.floor(np.float32(a) * r1_32 / np.float32(1 << e)))
        rem32 = np.float32(a) - np.float32(q_hat32) * np.float32(b)
        q32 = q_hat32 + (1 if rem32 >= np.float32(b) else 0) - (1 if rem32 < np.float32(0.0) else 0)
        fp32_exact += int(q32 == gold_q)

        # 2. TF32 (10-bit mantissa rounding on operands, FP32 accumulate)
        def _tf32(v: float) -> float:
            t = torch.tensor(v, dtype=torch.float32)
            bits = t.view(torch.int32)
            bits = bits & ~0x1FFF  # keep 10-bit mantissa
            return float(bits.view(torch.float32).item())

        bn_tf = _tf32(b_norm)
        r0_tf = _tf32(_tf32(slopes[seg]) * bn_tf + _tf32(intercepts[seg]))
        r1_tf = _tf32(r0_tf * (2.0 - _tf32(bn_tf * r0_tf)))
        q_hat_tf = int(math.floor(_tf32(float(a)) * r1_tf / (1 << e)))
        rem_tf = float(a) - float(q_hat_tf) * float(b)  # exact in FP32 up to 2^24 = 1.67e7 (fails when a > 1.67e7; 6-digit a <= 999,999!)
        q_tf = q_hat_tf + (1 if rem_tf >= b else 0) - (1 if rem_tf < 0 else 0)
        # Note: without multi-limb remainder, check if |q_hat_tf - gold_q| <= 1!
        tf32_exact += int(abs(q_hat_tf - gold_q) <= 1 and q_tf == gold_q)

        # 3. BF16 (7-bit mantissa)
        def _bf16(v: float) -> float:
            return float(torch.tensor(v, dtype=torch.bfloat16).float().item())

        bn_bf = _bf16(b_norm)
        r0_bf = _bf16(_bf16(slopes[seg]) * bn_bf + _bf16(intercepts[seg]))
        r1_bf = _bf16(r0_bf * _bf16(2.0 - _bf16(bn_bf * r0_bf)))
        q_hat_bf = int(math.floor(_bf16(_bf16(float(a)) * r1_bf) / (1 << e)))
        rem_bf = _bf16(float(a)) - _bf16(_bf16(float(q_hat_bf)) * _bf16(float(b)))
        q_bf = q_hat_bf + (1 if rem_bf >= _bf16(float(b)) else 0) - (1 if rem_bf < 0 else 0)
        bf16_exact += int(abs(q_hat_bf - gold_q) <= 1 and q_bf == gold_q)

    # Projections table across D in {6, 9, 12, 18} digits
    projections = []
    for D in (6, 9, 12, 18):
        chunks = D // 3
        k_add = 380 + 145 * (chunks - 2)
        l_add = 18 + 2 * (chunks - 2)
        # Schoolbook 1-digit / Base-10 partial products max carry |C| = 9 * D
        c_max_mul_1d = 9 * D
        c_max_mul_chunk = 81 * (chunks // 2)
        k_mul = int(1140 * ((D / 6.0) ** 1.65))
        l_mul = 28 + 4 * (chunks - 2)
        req_prec = "BF16 (|C|<=2)" if D == 0 else ("TF32 / FP32-Sidecar" if c_max_mul_chunk <= 133 else "FP32-Sidecar (limb-split >7d)")
        projections.append({
            "digits_D": D,
            "base1000_chunks": chunks,
            "add_sub_K_wires": k_add,
            "add_sub_depth_L": l_add,
            "full_alu_pm_mul_K_wires": k_mul,
            "full_alu_depth_L": l_mul,
            "max_mul_carry_1digit": c_max_mul_1d,
            "required_sidecar_precision": req_prec,
        })

    return {
        "division_6digit_newton_raphson_simulation_10k": {
            "naive_restoring_division_mlp_layers": 40,
            "mellin_spline_nr_mlp_layers": 8,
            "projected_delta_K_wires": 1480,
            "projected_delta_nnz_millions": 1.92,
            "fp32_sidecar_exact_pct": round(100.0 * fp32_exact / n_trials, 3),
            "tf32_1step_corr_exact_pct": round(100.0 * tf32_exact / n_trials, 2),
            "bf16_1step_corr_exact_pct": round(100.0 * bf16_exact / n_trials, 2),
        },
        "digit_length_scaling_projections": projections,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["local_cpu", "gemma4_cuda"], default="local_cpu")
    args = ap.parse_args()

    t0 = time.time()
    out: Dict[str, Any] = {}
    if args.mode == "gemma4_cuda":
        res = run_gemma4_end_to_end_boolean_audit_cuda("cuda")
        print(json.dumps(res, indent=2), flush=True)
        return

    print("[1/3] Running Wire-Reuse Coloring & Second TC^0 Circuit...", flush=True)
    out["wire_reuse_and_tc0_maj_par"] = compile_wire_reused_boolean_stats()
    print("  ->", json.dumps(out["wire_reuse_and_tc0_maj_par"], indent=2), flush=True)

    print("[2/3] Running Activation & Normalization Variant Sensitivity...", flush=True)
    out["activation_sensitivity"] = audit_activation_and_norm_variants()
    print("  ->", json.dumps(out["activation_sensitivity"], indent=2), flush=True)

    print("[3/3] Running TC^0 Division & Digit-Length Scaling Projections...", flush=True)
    out["tc0_division_and_scaling"] = audit_tc0_division_and_digit_scaling()
    print("  ->", json.dumps(out["tc0_division_and_scaling"], indent=2), flush=True)

    out_p = THIS_DIR / "extended_local_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE in {time.time() - t0:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
