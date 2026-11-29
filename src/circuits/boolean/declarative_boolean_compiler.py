#!/usr/bin/env python3
"""Declarative 5-Stage DAG Circuit Compiler Prototype & Propositional Boolean Circuit.

Demonstrates composability beyond arithmetic using unmodified analytical primitive
modules (`mellin_primitives.py` and `qwen35_deltanet_shift.py`):
  Stage 1: Token Lexer Specification -> Layer-0 embedding predicate tags
  Stage 2: Symbolic SSA Wire Allocator -> automatic wire IDs + PreStepRingPool management
  Stage 3: ASAP Topological Layer Scheduler -> automatic gate-to-layer lowering
  Stage 4: Backbone Routing Adapter -> RoPE-GQA (Granite 4.2) or GatedDeltaNet (Qwen 3.5)
  Stage 5: Canonical Readout & Sparse Patch Materializer -> untied W_lm or differential tied

Target non-arithmetic domain:
  Precedence-respecting 3-literal propositional Boolean evaluation with unary negation:
      [NOT ] L1  OP1  [NOT ] L2  OP2  [NOT ] L3  =[ ]
  where L_i in {True, False}, OP_j in {AND, OR, XOR}, with standard precedence
  (NOT > AND > OR, XOR; left-to-right for OR/XOR), variable token length (6..10 tokens),
  exact out-of-domain abstention (0.0 circuit logits), and inline prose resumption.
"""
import hashlib
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[3]
PRIM_DIR = Path(__file__).resolve().parents[2] / "primitives"
PATCH_DIR = REPO_ROOT / "patches"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


# Verify frozen Table-17 primitive checksums
assert _sha256(PRIM_DIR / "mellin_primitives.py") == "142215579efda6af106b0dd22f66422a4d2cde8b97c35893896b8a44ed4b547d"
assert _sha256(PRIM_DIR / "qwen35_deltanet_shift.py") == "185c5bea5ab0e48b35e40810f6bee418a2b8508d509f6a200a07e3be1fc7883d"

if (__package__ or "").startswith("circuit_grafting."):
    from ...primitives.mellin_primitives import (
        GQAAttnCompiler,
        MellinSwiGLUBank,
        PreStepRingPool,
        synthesize_indefinite_rope_kernel,
    )
    from ...primitives.qwen35_deltanet_shift import (
        EXTRA_K_HEADS,
        EXTRA_V_HEADS,
        GatedDeltaShiftCompiler,
        HEAD_DIM as GDN_HEAD_DIM,
    )
else:
    for _p in (str(PRIM_DIR), str(PATCH_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from mellin_primitives import (  # noqa: E402
        GQAAttnCompiler,
        MellinSwiGLUBank,
        PreStepRingPool,
        synthesize_indefinite_rope_kernel,
    )
    from qwen35_deltanet_shift import (  # noqa: E402
        EXTRA_K_HEADS,
        EXTRA_V_HEADS,
        GatedDeltaShiftCompiler,
        HEAD_DIM as GDN_HEAD_DIM,
    )


def eval_boolean_spec(n1: int, l1: bool, op1: str, n2: int, l2: bool, op2: str, n3: int, l3: bool) -> bool:
    """Reference truth-table specification with NOT > AND > {OR, XOR} (left-associative)."""
    v1 = (not l1) if n1 else l1
    v2 = (not l2) if n2 else l2
    v3 = (not l3) if n3 else l3

    def _apply(x: bool, op: str, y: bool) -> bool:
        if op == "AND":
            return x and y
        if op == "OR":
            return x or y
        if op == "XOR":
            return x != y
        raise ValueError(op)

    if op2 == "AND" and op1 != "AND":
        return _apply(v1, op1, _apply(v2, "AND", v3))
    return _apply(_apply(v1, op1, v2), op2, v3)


# ---------------------------------------------------------------------------
# Stage 1: Declarative Token Lexer Specification
# ---------------------------------------------------------------------------
@dataclass
class BooleanTokenLexicon:
    vocab_size: int
    sp_true_id: int
    bare_true_id: int
    sp_false_id: int
    bare_false_id: int
    E_tags: torch.Tensor
    wire_map: Dict[str, int]


def build_boolean_lexicon(tokenizer, include_tied_pairs: bool = False) -> Tuple[BooleanTokenLexicon, List[int], List[int]]:
    """Build Layer-0 predicate tags for propositional Boolean expressions."""
    vocab = tokenizer.get_vocab()
    vocab_size = max(max(vocab.values()) + 1, len(tokenizer))

    wmap = {
        "R_ONE": 0,
        "R_GATE": 1,
        "IS_TRUE": 2,
        "IS_FALSE": 3,
        "IS_NOT": 4,
        "IS_AND": 5,
        "IS_OR": 6,
        "IS_XOR": 7,
        "IS_EQ": 8,
        "IS_SP": 9,
        "NOT_EQ": 10,
        "NOT_SP": 11,
        "BAD_PRE": 12,
    }
    n_base = 13
    out_pos: List[int] = []
    out_neg: List[int] = []
    if include_tied_pairs:
        out_pos = [13, 14, 15, 16]
        out_neg = [17, 18, 19, 20]
        n_base = 21

    E = torch.zeros((vocab_size, n_base), dtype=torch.float64)
    E[:, wmap["R_ONE"]] = 1.0
    E[:, wmap["R_GATE"]] = 1.0
    E[:, wmap["NOT_EQ"]] = 1.0
    E[:, wmap["NOT_SP"]] = 1.0

    bad_set = {
        "True", " True", "False", " False", "NOT", " NOT",
        "AND", " AND", "OR", " OR", "XOR", " XOR",
        "and", " and", "or", " or", "not", " not", "xor", " xor",
        "=", " =", "==", " ==", "!=", " !=", "<=", " <=", ">=", " >=",
        "(", " (", ")", " )", "[", " [", "]", " ]",
        "+", " +", "-", " -", "*", " *", "/", " /",
    }

    for _tok_s, tid in vocab.items():
        dec = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        if dec in ("True", " True"):
            E[tid, wmap["IS_TRUE"]] = 1.0
        elif dec in ("False", " False"):
            E[tid, wmap["IS_FALSE"]] = 1.0
        elif dec in ("NOT", " NOT"):
            E[tid, wmap["IS_NOT"]] = 1.0
        elif dec in ("AND", " AND"):
            E[tid, wmap["IS_AND"]] = 1.0
        elif dec in ("OR", " OR"):
            E[tid, wmap["IS_OR"]] = 1.0
        elif dec in ("XOR", " XOR"):
            E[tid, wmap["IS_XOR"]] = 1.0
        elif dec in ("=", " ="):
            E[tid, wmap["IS_EQ"]] = 1.0
            E[tid, wmap["NOT_EQ"]] = 0.0
        elif dec == " ":
            E[tid, wmap["IS_SP"]] = 1.0
            E[tid, wmap["NOT_SP"]] = 0.0

        if dec in bad_set or any(ch.isdigit() for ch in dec):
            E[tid, wmap["BAD_PRE"]] = 1.0

    sp_true = tokenizer.encode(" True", add_special_tokens=False)
    bare_true = tokenizer.encode("True", add_special_tokens=False)
    sp_false = tokenizer.encode(" False", add_special_tokens=False)
    bare_false = tokenizer.encode("False", add_special_tokens=False)
    assert len(sp_true) == 1 and len(bare_true) == 1 and len(sp_false) == 1 and len(bare_false) == 1

    if include_tied_pairs:
        for idx_o, tid_o in enumerate([sp_true[0], bare_true[0], sp_false[0], bare_false[0]]):
            E[tid_o, out_pos[idx_o]] = 4.0
            E[tid_o, out_neg[idx_o]] = 4.0

    lex = BooleanTokenLexicon(
        vocab_size=vocab_size,
        sp_true_id=sp_true[0],
        bare_true_id=bare_true[0],
        sp_false_id=sp_false[0],
        bare_false_id=bare_false[0],
        E_tags=E,
        wire_map=wmap,
    )
    return lex, out_pos, out_neg


# ---------------------------------------------------------------------------
# Stage 2 & 3: Symbolic SSA Wire Allocator + ASAP Topological Layer Scheduler
# ---------------------------------------------------------------------------
@dataclass
class ScheduledStepOp:
    name: str
    off_guard_wires: List[int]
    ineq_lincomb: Dict[int, float]
    tau: float
    out_map: Dict[int, float]
    stage1_layer: int
    stage2_layer: int
    wide_sink_safe: bool = False


class DeclarativeDAGScheduler:
    """Automatic SSA wire allocator & ASAP topological layer scheduler over MellinSwiGLUBank."""

    def __init__(self, num_layers: int, initial_wires: Dict[str, int], start_logic_layer: int):
        self.num_layers = num_layers
        self.start_logic_layer = start_logic_layer
        self.name_to_id: Dict[str, int] = dict(initial_wires)
        self.next_wid: int = max(initial_wires.values()) + 1
        self.ready_layer: Dict[int, int] = {wid: 0 for wid in initial_wires.values()}
        self.ops: List[ScheduledStepOp] = []
        self.r_one = initial_wires["R_ONE"]
        self.r_gate = initial_wires["R_GATE"]

    def alloc_wire(self, name: str, ready_at: int) -> int:
        assert name not in self.name_to_id, f"Duplicate SSA wire {name}"
        wid = self.next_wid
        self.next_wid += 1
        self.name_to_id[name] = wid
        self.ready_layer[wid] = ready_at
        return wid

    def step_gt(
        self,
        name: str,
        lincomb: Dict[int, float],
        tau: float,
        off_guards: List[int],
        out_wire: Optional[int] = None,
        out_coeff: float = 1.0,
        min_layer: Optional[int] = None,
        wide_sink_safe: bool = True,
    ) -> int:
        deps = list(lincomb.keys()) + list(off_guards)
        dep_ready = max((self.ready_layer[w] for w in deps), default=0)
        l1 = max(dep_ready, self.start_logic_layer if min_layer is None else min_layer)
        l2 = l1 + 1
        assert l2 < self.num_layers, f"Topological schedule exceeded layer budget ({l2} >= {self.num_layers}) at {name}!"
        if out_wire is None:
            target_w = self.alloc_wire(name, ready_at=l2 + 1)
        else:
            target_w = out_wire
            self.ready_layer[target_w] = max(self.ready_layer.get(target_w, 0), l2 + 1)
        self.ops.append(
            ScheduledStepOp(name, list(off_guards), dict(lincomb), tau, {target_w: out_coeff}, l1, l2, wide_sink_safe)
        )
        return target_w

    def step_accum(
        self,
        name: str,
        lincomb: Dict[int, float],
        tau: float,
        off_guards: List[int],
        target_wire: int,
        coeff: float = 1.0,
        fixed_l1: Optional[int] = None,
        wide_sink_safe: bool = True,
    ) -> None:
        deps = list(lincomb.keys()) + list(off_guards)
        dep_ready = max((self.ready_layer[w] for w in deps), default=0)
        l1 = max(dep_ready, self.start_logic_layer) if fixed_l1 is None else fixed_l1
        assert l1 >= dep_ready, f"Fixed layer {l1} precedes dependency {dep_ready} for {name}"
        l2 = l1 + 1
        assert l2 < self.num_layers
        self.ready_layer[target_wire] = max(self.ready_layer.get(target_wire, 0), l2 + 1)
        self.ops.append(
            ScheduledStepOp(name, list(off_guards), dict(lincomb), tau, {target_wire: coeff}, l1, l2, wide_sink_safe)
        )


# ---------------------------------------------------------------------------
# Stage 4 & 5: High-Level Propositional Boolean Specification -> Lowered Matrices
# ---------------------------------------------------------------------------
SHIFT_TAGS = ["IS_TRUE", "IS_FALSE", "IS_NOT", "IS_AND", "IS_OR", "IS_XOR", "BAD_PRE"]


def _specify_boolean_dag_on_eq(
    sched: DeclarativeDAGScheduler,
    wmap: Dict[str, int],
    shifted: Dict[Tuple[str, int], int],
    shifted_eq_bad: Dict[int, int],
    w_sp_t: int,
    w_sp_f: int,
) -> Dict[str, int]:
    """Evaluate 3-literal precedence Boolean formula cleanly on `t_eq` (`IS_EQ == 1`, `k = 1..9`)."""
    not_eq = wmap["NOT_EQ"]
    is_eq0 = wmap["IS_EQ"]

    # 1. Match all 8 mutually exclusive negation patterns pi = (n1, n2, n3) in {0, 1}^3 on t_eq
    l_pat = sched.start_logic_layer
    match_wires: Dict[Tuple[int, int, int], int] = {}
    valid_bool = sched.alloc_wire("VALID_BOOL", ready_at=l_pat + 2)

    for n1 in (0, 1):
        for n2 in (0, 1):
            for n3 in (0, 1):
                p_l3 = 1
                p_op2 = 2 + n3
                p_l2 = 3 + n3
                p_op1 = 4 + n3 + n2
                p_l1 = 5 + n3 + n2
                p_pre = 6 + n3 + n2 + n1

                lc: Dict[int, float] = {is_eq0: 1.0}
                for p_lit in (p_l3, p_l2, p_l1):
                    lc[shifted[("IS_TRUE", p_lit)]] = lc.get(shifted[("IS_TRUE", p_lit)], 0.0) + 1.0
                    lc[shifted[("IS_FALSE", p_lit)]] = lc.get(shifted[("IS_FALSE", p_lit)], 0.0) + 1.0
                for p_op in (p_op2, p_op1):
                    for op_t in ("IS_AND", "IS_OR", "IS_XOR"):
                        lc[shifted[(op_t, p_op)]] = lc.get(shifted[(op_t, p_op)], 0.0) + 1.0
                if n3:
                    lc[shifted[("IS_NOT", 2)]] = lc.get(shifted[("IS_NOT", 2)], 0.0) + 1.0
                if n2:
                    lc[shifted[("IS_NOT", 4 + n3)]] = lc.get(shifted[("IS_NOT", 4 + n3)], 0.0) + 1.0
                if n1:
                    lc[shifted[("IS_NOT", 6 + n3 + n2)]] = lc.get(shifted[("IS_NOT", 6 + n3 + n2)], 0.0) + 1.0

                # Subtract any forbidden pre-delimiter or earlier '=' at p_pre
                lc[shifted[("BAD_PRE", p_pre)]] = lc.get(shifted[("BAD_PRE", p_pre)], 0.0) - 1.0
                lc[shifted_eq_bad[p_pre]] = lc.get(shifted_eq_bad[p_pre], 0.0) - 1.0

                max_sum = 6 + n1 + n2 + n3
                mw = sched.step_gt(f"MATCH_{n1}{n2}{n3}", lc, max_sum - 0.5, [not_eq], min_layer=l_pat)
                match_wires[(n1, n2, n3)] = mw
                sched.step_accum(f"valid_acc_{n1}{n2}{n3}", lc, max_sum - 0.5, [not_eq], valid_bool, 1.0, fixed_l1=l_pat)

    # Pure complement wire OFF_VALID = STEP(0.5 - VALID_BOOL > 0) == 0x0000 iff VALID_BOOL == 1
    off_valid = sched.step_gt("OFF_VALID", {valid_bool: -1.0}, -0.5, [], wide_sink_safe=True)
    l_ext = sched.ready_layer[off_valid]

    # 2. Extract negated literal values (v1, v2, v3) & operator one-hots (op1, op2)
    v1 = sched.alloc_wire("V1", ready_at=l_ext + 2)
    v2 = sched.alloc_wire("V2", ready_at=l_ext + 2)
    v3 = sched.alloc_wire("V3", ready_at=l_ext + 2)
    op1_w = {o: sched.alloc_wire(f"OP1_{o}", ready_at=l_ext + 2) for o in ("AND", "OR", "XOR")}
    op2_w = {o: sched.alloc_wire(f"OP2_{o}", ready_at=l_ext + 2) for o in ("AND", "OR", "XOR")}

    for (n1, n2, n3), mw in match_wires.items():
        p_l3, p_op2, p_l2, p_op1, p_l1 = 1, 2 + n3, 3 + n3, 4 + n3 + n2, 5 + n3 + n2
        t1 = "IS_FALSE" if n1 else "IS_TRUE"
        t2 = "IS_FALSE" if n2 else "IS_TRUE"
        t3 = "IS_FALSE" if n3 else "IS_TRUE"
        sched.step_accum(f"v1_{n1}{n2}{n3}", {mw: 1.0, shifted[(t1, p_l1)]: 1.0}, 1.5, [off_valid], v1, 1.0, fixed_l1=l_ext)
        sched.step_accum(f"v2_{n1}{n2}{n3}", {mw: 1.0, shifted[(t2, p_l2)]: 1.0}, 1.5, [off_valid], v2, 1.0, fixed_l1=l_ext)
        sched.step_accum(f"v3_{n1}{n2}{n3}", {mw: 1.0, shifted[(t3, p_l3)]: 1.0}, 1.5, [off_valid], v3, 1.0, fixed_l1=l_ext)
        for o in ("AND", "OR", "XOR"):
            sched.step_accum(f"op1_{o}_{n1}{n2}{n3}", {mw: 1.0, shifted[(f"IS_{o}", p_op1)]: 1.0}, 1.5, [off_valid], op1_w[o], 1.0, fixed_l1=l_ext)
            sched.step_accum(f"op2_{o}_{n1}{n2}{n3}", {mw: 1.0, shifted[(f"IS_{o}", p_op2)]: 1.0}, 1.5, [off_valid], op2_w[o], 1.0, fixed_l1=l_ext)

    # 3. Pairwise Boolean evaluation (u12 = op1(v1, v2), u23 = op2(v2, v3))
    l_pair = sched.ready_layer[v1]
    u12 = sched.alloc_wire("U12", ready_at=l_pair + 2)
    u23 = sched.alloc_wire("U23", ready_at=l_pair + 2)

    for tag_u, out_u, op_dict, xa, xb in (("12", u12, op1_w, v1, v2), ("23", u23, op2_w, v2, v3)):
        sched.step_accum(f"u{tag_u}_and", {op_dict["AND"]: 2.0, xa: 1.0, xb: 1.0}, 3.5, [off_valid], out_u, +1.0, fixed_l1=l_pair)
        sched.step_accum(f"u{tag_u}_or", {op_dict["OR"]: 2.0, xa: 1.0, xb: 1.0}, 2.5, [off_valid], out_u, +1.0, fixed_l1=l_pair)
        sched.step_accum(f"u{tag_u}_xor_ge1", {op_dict["XOR"]: 2.0, xa: 1.0, xb: 1.0}, 2.5, [off_valid], out_u, +1.0, fixed_l1=l_pair)
        sched.step_accum(f"u{tag_u}_xor_ge2", {op_dict["XOR"]: 2.0, xa: 1.0, xb: 1.0}, 3.5, [off_valid], out_u, -1.0, fixed_l1=l_pair)

    # 4. Precedence-aware combination (NOT > AND > {OR, XOR})
    l_fin = sched.ready_layer[u12]
    res = sched.alloc_wire("RESULT_BOOL", ready_at=l_fin + 2)

    sched.step_accum("fin_r_or", {op2_w["AND"]: 2.0, op1_w["OR"]: 2.0, v1: 1.0, u23: 1.0}, 4.5, [off_valid], res, +1.0, fixed_l1=l_fin)
    sched.step_accum("fin_r_xor1", {op2_w["AND"]: 2.0, op1_w["XOR"]: 2.0, v1: 1.0, u23: 1.0}, 4.5, [off_valid], res, +1.0, fixed_l1=l_fin)
    sched.step_accum("fin_r_xor2", {op2_w["AND"]: 2.0, op1_w["XOR"]: 2.0, v1: 1.0, u23: 1.0}, 5.5, [off_valid], res, -1.0, fixed_l1=l_fin)

    sched.step_accum("fin_l_and_and", {op1_w["AND"]: 2.0, op2_w["AND"]: 2.0, u12: 1.0, v3: 1.0}, 5.5, [off_valid], res, +1.0, fixed_l1=l_fin)
    sched.step_accum("fin_l_or", {op2_w["OR"]: 2.0, u12: 1.0, v3: 1.0}, 2.5, [off_valid], res, +1.0, fixed_l1=l_fin)
    sched.step_accum("fin_l_xor1", {op2_w["XOR"]: 2.0, u12: 1.0, v3: 1.0}, 2.5, [off_valid], res, +1.0, fixed_l1=l_fin)
    sched.step_accum("fin_l_xor2", {op2_w["XOR"]: 2.0, u12: 1.0, v3: 1.0}, 3.5, [off_valid], res, -1.0, fixed_l1=l_fin)

    # 5. Immediate emission on `t_eq` (' True' / ' False' when prompt ends without trailing space)
    l_out_eq = sched.ready_layer[res]
    sched.step_accum("emit_sp_true", {is_eq0: 2.0, res: 1.0}, 2.5, [off_valid], w_sp_t, 1.0, fixed_l1=l_out_eq, wide_sink_safe=True)
    sched.step_accum("emit_sp_false", {is_eq0: 2.0, res: -1.0}, 1.5, [off_valid], w_sp_f, 1.0, fixed_l1=l_out_eq, wide_sink_safe=True)

    return {
        "valid_bool": valid_bool,
        "off_valid": off_valid,
        "result_bool": res,
        "eq_ready_layer": l_out_eq,  # both VALID_BOOL and RESULT_BOOL are settled in residual stream at l_out_eq!
    }


def _schedule_trailing_space_emitter(
    sched: DeclarativeDAGScheduler,
    vb_d1: int,
    res_d1: int,
    w_br_t: int,
    w_br_f: int,
    ready_layer_after_shift: int,
) -> int:
    """Emit bare 'True'/'False' on trailing space `t = t_eq + 1` using attention-sink-safe Mellin gates."""
    off_vb_d1 = sched.step_gt(
        "OFF_VALID_D1", {vb_d1: -1.0}, -0.5, [], min_layer=ready_layer_after_shift, wide_sink_safe=True
    )
    l_emit = sched.ready_layer[off_vb_d1]
    sched.step_accum("emit_br_true", {vb_d1: 2.0, res_d1: 1.0}, 2.5, [off_vb_d1], w_br_t, 1.0, fixed_l1=l_emit, wide_sink_safe=True)
    sched.step_accum("emit_br_false", {vb_d1: 2.0, res_d1: -1.0}, 1.5, [off_vb_d1], w_br_f, 1.0, fixed_l1=l_emit, wide_sink_safe=True)
    return l_emit + 1


def _lower_scheduled_ops_into_banks(
    sched: DeclarativeDAGScheduler,
    num_layers: int,
    pool_size: Optional[int] = None,
) -> Tuple[int, List[MellinSwiGLUBank], int]:
    """Allocate write-once pre-step pool wires and lower all scheduled gates into MellinSwiGLUBank."""
    eff_pool = len(sched.ops) if pool_size is None else max(pool_size, len(sched.ops))
    pool_start = sched.next_wid
    pool_wires = list(range(pool_start, pool_start + eff_pool))
    total_k = pool_start + eff_pool
    banks = [MellinSwiGLUBank(total_k, pass_delta=0.55, step_delta=0.55) for _ in range(num_layers)]
    pool = PreStepRingPool(pool_wires, sched.r_one, write_once=True)

    for op in sched.ops:
        comb: Dict[int, float] = {sched.r_one: -op.tau}
        gate_off_pure: Dict[int, float] = {}
        for gw in op.off_guard_wires:
            eff_gw = sched.r_gate if gw == sched.r_one else gw
            comb[eff_gw] = comb.get(eff_gw, 0.0) - 1024.0
            gate_off_pure[gw] = gate_off_pure.get(gw, 0.0) + 1.0
        for k_w, v_c in op.ineq_lincomb.items():
            comb[k_w] = comb.get(k_w, 0.0) + v_c
        pw = pool.alloc(op.stage1_layer, gate_off_pure, banks)
        if op.wide_sink_safe:
            banks[op.stage1_layer].add_step_stage1(comb, pw, beta=8192.0, out_scale=2.0 ** -30)
            banks[op.stage2_layer].add_step_stage2(pw, op.out_map, ks_step_max=48, ks_step_min=-24)
        else:
            banks[op.stage1_layer].add_step_stage1(comb, pw)
            banks[op.stage2_layer].add_step_stage2(pw, op.out_map)

    used_pool = [w for w, av in pool.avail_at.items() if av > 0]
    actual_k = (max(used_pool) + 1) if used_pool else pool_start
    return actual_k, banks, len(used_pool)


# ---------------------------------------------------------------------------
# Backbone 1: IBM Granite 4.2 3B (40-Layer Dense RoPE GQA, Untied W_lm)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compile_granite_boolean_circuit(tokenizer, logit_boost: float = 4096.0) -> Dict:
    t0 = time.time()
    lex, _, _ = build_boolean_lexicon(tokenizer, include_tied_pairs=False)
    wmap = lex.wire_map
    sched = DeclarativeDAGScheduler(num_layers=40, initial_wires=wmap, start_logic_layer=2)

    # Allocate shifted wires for k=1..9 on t_eq (L0 fetches k=1..5, L1 fetches k=6..9)
    raw_ref_a = {k: sched.alloc_wire(f"RAW_REFA_{k}", 1) for k in range(1, 10)}
    raw_val_a = {(t, k): sched.alloc_wire(f"RAW_{t}_{k}", 1) for k in range(1, 10) for t in SHIFT_TAGS}
    shifted = {(t, k): sched.alloc_wire(f"SH_{t}_{k}", 2) for k in range(1, 10) for t in SHIFT_TAGS}

    raw_eqbad_ref = {k: sched.alloc_wire(f"RAW_EQB_{k}", 1) for k in range(6, 10)}
    shifted_eq_bad = {k: sched.alloc_wire(f"SH_EQB_{k}", 2) for k in range(6, 10)}

    w_sp_t, w_br_t, w_sp_f, w_br_f = [sched.alloc_wire(nm, 0) for nm in ("OUT_SP_T", "OUT_BR_T", "OUT_SP_F", "OUT_BR_F")]
    dag_meta = _specify_boolean_dag_on_eq(sched, wmap, shifted, shifted_eq_bad, w_sp_t, w_sp_f)

    # Shift [VALID_BOOL, RESULT_BOOL] by d=1 onto trailing space `t = t_eq + 1` at l_sh = eq_ready_layer
    l_sh = dag_meta["eq_ready_layer"]
    raw_vb1 = sched.alloc_wire("RAW_VB_D1", l_sh + 1)
    raw_res1 = sched.alloc_wire("RAW_RES_D1", l_sh + 1)
    vb_d1 = sched.alloc_wire("VB_D1", l_sh + 1)
    res_d1 = sched.alloc_wire("RES_D1", l_sh + 1)
    final_layer = _schedule_trailing_space_emitter(sched, vb_d1, res_d1, w_br_t, w_br_f, ready_layer_after_shift=l_sh + 1)

    actual_k, banks, used_pw = _lower_scheduled_ops_into_banks(sched, num_layers=40)

    w_eff, inv_freq, rope_info = synthesize_indefinite_rope_kernel(64, 10_000_000.0, max_delta=1024)
    attns = [
        GQAAttnCompiler(actual_k, 40, 8, 64, w_eff, inv_freq, 0.015625, wmap["R_ONE"], peak_logit=16384.0)
        for _ in range(40)
    ]
    q_eq = {wmap["IS_EQ"]: 1.0}
    payloads_a = [{wmap["NOT_EQ"]: 1.0}] + [{wmap[t]: 1.0} for t in SHIFT_TAGS]

    for li_fetch, k_range in ((0, range(1, 6)), (1, range(6, 10))):
        queries_a = []
        for k in k_range:
            outs_k = [{raw_ref_a[k]: 1.0}] + [{raw_val_a[(t, k)]: 1.0} for t in SHIFT_TAGS]
            queries_a.append((q_eq, k, outs_k))
        attns[li_fetch].add_kv_group(0, {wmap["NOT_EQ"]: 1.0}, payloads_a, queries_a)
        for k in k_range:
            for t in SHIFT_TAGS:
                banks[li_fetch].add_mgated_pass(
                    {wmap["NOT_EQ"]: 1.0},
                    raw_ref_a[k],
                    {raw_val_a[(t, k)]: 1.0},
                    {shifted[(t, k)]: 1.0},
                    off_suppress=2097152.0,
                    ks_pass_max=28,
                )

    attns[1].add_kv_group(
        1,
        {wmap["IS_EQ"]: 1.0},
        [{wmap["IS_EQ"]: 1.0}],
        [(q_eq, k, [{raw_eqbad_ref[k]: 1.0}]) for k in range(6, 10)],
    )
    for k in range(6, 10):
        banks[1].add_mgated_pass(
            {wmap["NOT_EQ"]: 1.0},
            raw_eqbad_ref[k],
            {raw_eqbad_ref[k]: 1.0},
            {shifted_eq_bad[k]: 1.0},
            off_suppress=2097152.0,
            ks_pass_max=28,
        )

    # d=1 shift of [VALID_BOOL, RESULT_BOOL] onto trailing space at layer l_sh
    vb_w, res_w = dag_meta["valid_bool"], dag_meta["result_bool"]
    attns[l_sh].add_kv_group(
        0,
        {vb_w: 1.0},
        [{vb_w: 1.0}, {res_w: 1.0}],
        [({wmap["IS_SP"]: 1.0}, 1, [{raw_vb1: 1.0}, {raw_res1: 1.0}])],
    )
    banks[l_sh].add_mgated_pass(
        {wmap["NOT_SP"]: 1.0}, raw_vb1, {raw_vb1: 1.0}, {vb_d1: 1.0}, off_suppress=2097152.0, ks_pass_max=28
    )
    banks[l_sh].add_mgated_pass(
        {wmap["NOT_SP"]: 1.0}, raw_vb1, {raw_res1: 1.0}, {res_d1: 1.0}, off_suppress=2097152.0, ks_pass_max=28
    )

    E_ext = torch.zeros((lex.vocab_size, actual_k), dtype=torch.float64)
    E_ext[:, : lex.E_tags.shape[1]] = lex.E_tags
    W_lm = torch.zeros((lex.vocab_size, actual_k), dtype=torch.float64)
    W_lm[lex.sp_true_id, w_sp_t] = logit_boost
    W_lm[lex.bare_true_id, w_br_t] = logit_boost
    W_lm[lex.sp_false_id, w_sp_f] = logit_boost
    W_lm[lex.bare_false_id, w_br_f] = logit_boost

    nnz = int((E_ext != 0).sum().item()) + int((W_lm != 0).sum().item())
    layer_mats = []
    for li in range(40):
        G, U, D = banks[li].materialize()
        at = attns[li]
        ukv = len(at.used_kv_heads)
        lm = {
            "used_kv": ukv,
            "Q": at.Q[: ukv * 320, :actual_k].contiguous(),
            "K": at.K[: ukv * 64, :actual_k].contiguous(),
            "V": at.V[: ukv * 64, :actual_k].contiguous(),
            "O": at.O[:actual_k, : ukv * 320].contiguous(),
            "G": G[:, :actual_k].contiguous(),
            "U": U[:, :actual_k].contiguous(),
            "D": D[:actual_k, :].contiguous(),
            "neurons": banks[li].num_neurons,
        }
        for key in ("Q", "K", "V", "O", "G", "U", "D"):
            nnz += int((lm[key] != 0).sum().item())
        layer_mats.append(lm)

    return {
        "lex": lex,
        "E": E_ext,
        "W_lm": W_lm,
        "layer_mats": layer_mats,
        "K": actual_k,
        "nnz": nnz,
        "num_scheduled_gates": len(sched.ops),
        "used_pool_wires": used_pw,
        "final_layer": final_layer,
        "compile_sec": round(time.time() - t0, 3),
        "rope_info": rope_info,
    }


@torch.no_grad()
def graft_granite_boolean_model(model, compiled: Dict, rms_in, rms_post, rms_final: float) -> Dict:
    m0 = 0.0625
    dtype = next(model.parameters()).dtype
    dev = next(model.parameters()).device
    d_orig = model.config.hidden_size
    K = compiled["K"]
    d_new = d_orig + K
    c_sl = slice(d_orig, d_new)
    rms_sc = math.sqrt(d_orig / d_new)
    layer_mats = compiled["layer_mats"]
    max_kv = max(m["used_kv"] for m in layer_mats)
    max_neu = max(m["neurons"] for m in layer_mats)

    emb_w = model.model.embed_tokens.weight
    emb_ext = torch.zeros((emb_w.shape[0], d_new), dtype=dtype, device=dev)
    emb_ext[:, :d_orig] = emb_w
    E = compiled["E"]
    emb_ext[: E.shape[0], c_sl] = (E.float().to(dev) * m0).to(dtype)
    model.model.embed_tokens.weight = nn.Parameter(emb_ext, requires_grad=False)

    model.config.hidden_size = d_new
    model.config.head_dim = 64
    model.config.num_key_value_heads = 8 + max_kv
    model.config.num_attention_heads = 40 + 5 * max_kv
    model.config.intermediate_size = 8192 + max_neu

    for li, layer in enumerate(model.model.layers):
        lm = layer_mats[li]
        sa, mlp = layer.self_attn, layer.mlp
        sa.head_dim = 64
        sa.num_key_value_groups = 5
        nn_c = lm["neurons"]
        mlp.hidden_size, mlp.intermediate_size = d_new, 8192 + nn_c

        in_w = torch.zeros(d_new, dtype=dtype, device=dev)
        in_w[:d_orig] = (layer.input_layernorm.weight.float() * rms_sc).to(dtype)
        in_w[c_sl] = torch.tensor(1.20 * float(rms_in[li]) * rms_sc / m0, dtype=dtype, device=dev)
        post_w = torch.zeros(d_new, dtype=dtype, device=dev)
        post_w[:d_orig] = (layer.post_attention_layernorm.weight.float() * rms_sc).to(dtype)
        post_w[c_sl] = torch.tensor(1.20 * float(rms_post[li]) * rms_sc / m0, dtype=dtype, device=dev)
        layer.input_layernorm.weight = nn.Parameter(in_w, requires_grad=False)
        layer.post_attention_layernorm.weight = nn.Parameter(post_w, requires_grad=False)

        q_nl = torch.cat([sa.q_proj.weight, torch.zeros((2560, K), dtype=dtype, device=dev)], dim=1)
        k_nl = torch.cat([sa.k_proj.weight, torch.zeros((512, K), dtype=dtype, device=dev)], dim=1)
        v_nl = torch.cat([sa.v_proj.weight, torch.zeros((512, K), dtype=dtype, device=dev)], dim=1)
        o_nl = torch.cat([sa.o_proj.weight, torch.zeros((K, 2560), dtype=dtype, device=dev)], dim=0)
        ukv = lm["used_kv"]
        q_ext = torch.zeros((320 * max_kv, d_new), dtype=dtype, device=dev)
        k_ext = torch.zeros((64 * max_kv, d_new), dtype=dtype, device=dev)
        v_ext = torch.zeros((64 * max_kv, d_new), dtype=dtype, device=dev)
        o_ext = torch.zeros((d_new, 320 * max_kv), dtype=dtype, device=dev)
        if ukv > 0:
            q_ext[: 320 * ukv, c_sl] = lm["Q"].float().to(dev).to(dtype)
            k_ext[: 64 * ukv, c_sl] = lm["K"].float().to(dev).to(dtype)
            v_ext[: 64 * ukv, c_sl] = lm["V"].float().to(dev).to(dtype)
            o_ext[c_sl, : 320 * ukv] = (lm["O"].float().to(dev) * m0).to(dtype)
        sa.q_proj.weight = nn.Parameter(torch.cat([q_nl, q_ext], dim=0), requires_grad=False)
        sa.k_proj.weight = nn.Parameter(torch.cat([k_nl, k_ext], dim=0), requires_grad=False)
        sa.v_proj.weight = nn.Parameter(torch.cat([v_nl, v_ext], dim=0), requires_grad=False)
        sa.o_proj.weight = nn.Parameter(torch.cat([o_nl, o_ext], dim=1), requires_grad=False)

        g_nl = torch.cat([mlp.gate_proj.weight, torch.zeros((8192, K), dtype=dtype, device=dev)], dim=1)
        u_nl = torch.cat([mlp.up_proj.weight, torch.zeros((8192, K), dtype=dtype, device=dev)], dim=1)
        d_nl = torch.cat([mlp.down_proj.weight, torch.zeros((K, 8192), dtype=dtype, device=dev)], dim=0)
        if nn_c > 0:
            g_ext = torch.zeros((nn_c, d_new), dtype=dtype, device=dev)
            u_ext = torch.zeros((nn_c, d_new), dtype=dtype, device=dev)
            d_ext = torch.zeros((d_new, nn_c), dtype=dtype, device=dev)
            g_ext[:, c_sl] = lm["G"].float().to(dev).to(dtype)
            u_ext[:, c_sl] = lm["U"].float().to(dev).to(dtype)
            d_ext[c_sl, :] = (lm["D"].float().to(dev) * m0).to(dtype)
            mlp.gate_proj.weight = nn.Parameter(torch.cat([g_nl, g_ext], dim=0), requires_grad=False)
            mlp.up_proj.weight = nn.Parameter(torch.cat([u_nl, u_ext], dim=0), requires_grad=False)
            mlp.down_proj.weight = nn.Parameter(torch.cat([d_nl, d_ext], dim=1), requires_grad=False)
        else:
            mlp.gate_proj.weight = nn.Parameter(g_nl, requires_grad=False)
            mlp.up_proj.weight = nn.Parameter(u_nl, requires_grad=False)
            mlp.down_proj.weight = nn.Parameter(d_nl, requires_grad=False)

    W_lm = compiled["W_lm"]
    lm_nl = torch.cat([model.lm_head.weight, torch.zeros((model.lm_head.weight.shape[0], K), dtype=dtype, device=dev)], dim=1)
    lm_nl[: W_lm.shape[0], c_sl] = W_lm.float().to(dev).to(dtype)
    fn_w = torch.zeros(d_new, dtype=dtype, device=dev)
    fn_w[:d_orig] = (model.model.norm.weight.float() * rms_sc).to(dtype)
    fn_w[c_sl] = torch.tensor(1.20 * float(rms_final) * rms_sc / m0, dtype=dtype, device=dev)
    model.model.norm.weight = nn.Parameter(fn_w, requires_grad=False)
    model.lm_head.weight = nn.Parameter(lm_nl, requires_grad=False)
    return {"d_orig": d_orig, "K": K, "d_new": d_new, "nnz": compiled["nnz"]}


# ---------------------------------------------------------------------------
# Backbone 2: Alibaba Qwen 3.5 4B (32-Layer Hybrid GatedDeltaNet + Tied Head)
# ---------------------------------------------------------------------------
QWEN_FULL_ATTN_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31}


@torch.no_grad()
def compile_qwen35_boolean_circuit(tokenizer) -> Dict:
    t0 = time.time()
    lex, out_pos, out_neg = build_boolean_lexicon(tokenizer, include_tied_pairs=True)
    wmap = lex.wire_map
    init_wires = dict(wmap)
    for idx_o, nm in enumerate(("OUT_SP_T", "OUT_BR_T", "OUT_SP_F", "OUT_BR_F")):
        init_wires[nm] = out_pos[idx_o]
        init_wires[nm + "_NEG"] = out_neg[idx_o]

    # Shifts cascade across GatedDeltaNet layers L0 (d=1,2,3), L1 (d=4,5,6), L2 (d=7,8,9) -> ready at L3!
    sched = DeclarativeDAGScheduler(num_layers=32, initial_wires=init_wires, start_logic_layer=3)

    all_shift_names = SHIFT_TAGS + ["IS_EQ"]
    raw_ref: Dict[Tuple[int, int], int] = {}
    raw_val: Dict[Tuple[str, int], int] = {}
    shifted_all: Dict[Tuple[str, int], int] = {}

    cascade_plan = [
        (0, [(1, 0), (2, 0), (3, 0)]),  # L0 -> delays 1, 2, 3
        (1, [(1, 3), (2, 3), (3, 3)]),  # L1 -> delays 4, 5, 6
        (2, [(1, 6), (2, 6), (3, 6)]),  # L2 -> delays 7, 8, 9
    ]
    for li_sh, delta_specs in cascade_plan:
        for d_step, base_k in delta_specs:
            k = base_k + d_step
            raw_ref[(li_sh, d_step)] = sched.alloc_wire(f"GDN_REF_L{li_sh}_d{d_step}", li_sh + 1)
            for t in all_shift_names:
                raw_val[(t, k)] = sched.alloc_wire(f"GDN_RAW_{t}_{k}", li_sh + 1)
                shifted_all[(t, k)] = sched.alloc_wire(f"SH_{t}_{k}", li_sh + 1)

    shifted = {(t, k): shifted_all[(t, k)] for k in range(1, 10) for t in SHIFT_TAGS}
    shifted_eq_bad = {k: shifted_all[("IS_EQ", k)] for k in range(6, 10)}

    w_sp_t, w_br_t, w_sp_f, w_br_f = out_pos
    dag_meta = _specify_boolean_dag_on_eq(sched, wmap, shifted, shifted_eq_bad, w_sp_t, w_sp_f)

    # Choose next linear (GatedDeltaNet) layer >= eq_ready_layer to shift [VALID_BOOL, RESULT_BOOL] by d=1
    l_sh = dag_meta["eq_ready_layer"]
    while l_sh in QWEN_FULL_ATTN_LAYERS:
        l_sh += 1
    raw_vb1_ref = sched.alloc_wire("GDN_VB1_REF", l_sh + 1)
    raw_vb1 = sched.alloc_wire("GDN_RAW_VB1", l_sh + 1)
    raw_res1 = sched.alloc_wire("GDN_RAW_RES1", l_sh + 1)
    vb_d1 = sched.alloc_wire("VB_D1", l_sh + 1)
    res_d1 = sched.alloc_wire("RES_D1", l_sh + 1)
    final_layer = _schedule_trailing_space_emitter(sched, vb_d1, res_d1, w_br_t, w_br_f, ready_layer_after_shift=l_sh + 1)

    # Scale final tied readout boost by 51200.0 (+51200 * 2^-9 = +100 physical -> ~+170 nats via (+254,-256) norm & +4*2^-9 tied E)
    for op in sched.ops:
        for wo in list(op.out_map.keys()):
            if wo in out_pos:
                op.out_map[wo] = 51200.0

    actual_k, banks, used_pw = _lower_scheduled_ops_into_banks(sched, num_layers=32)
    shifts = [
        GatedDeltaShiftCompiler(actual_k, wmap["R_ONE"], is_linear_layer=(li not in QWEN_FULL_ATTN_LAYERS))
        for li in range(32)
    ]

    for li_sh, delta_specs in cascade_plan:
        for d_step, base_k in delta_specs:
            k = base_k + d_step
            pairs = []
            for t in all_shift_names:
                src_w = wmap[t] if base_k == 0 else shifted_all[(t, base_k)]
                pairs.append(({src_w: 1.0}, {raw_val[(t, k)]: 1.0}))
            shifts[li_sh].add_shift_group(d_step, raw_ref[(li_sh, d_step)], pairs)
            for t in all_shift_names:
                if k in (3, 6):
                    banks[li_sh].add_mellin_pass(
                        raw_ref[(li_sh, d_step)], {raw_val[(t, k)]: 1.0}, {shifted_all[(t, k)]: 1.0}, ks_pass_max=22
                    )
                else:
                    banks[li_sh].add_mgated_pass(
                        {wmap["NOT_EQ"]: 1.0},
                        raw_ref[(li_sh, d_step)],
                        {raw_val[(t, k)]: 1.0},
                        {shifted_all[(t, k)]: 1.0},
                        off_suppress=65536.0,
                        ks_pass_max=22,
                    )

    # d=1 GatedDeltaNet shift of [VALID_BOOL, RESULT_BOOL] onto trailing space at linear layer l_sh
    vb_w, res_w = dag_meta["valid_bool"], dag_meta["result_bool"]
    shifts[l_sh].add_shift_group(1, raw_vb1_ref, [({vb_w: 1.0}, {raw_vb1: 1.0}), ({res_w: 1.0}, {raw_res1: 1.0})])
    banks[l_sh].add_mgated_pass(
        {wmap["NOT_SP"]: 1.0}, raw_vb1_ref, {raw_vb1: 1.0}, {vb_d1: 1.0}, off_suppress=2097152.0, ks_pass_max=28
    )
    banks[l_sh].add_mgated_pass(
        {wmap["NOT_SP"]: 1.0}, raw_vb1_ref, {raw_res1: 1.0}, {res_d1: 1.0}, off_suppress=2097152.0, ks_pass_max=28
    )

    E_ext = torch.zeros((lex.vocab_size, actual_k), dtype=torch.float64)
    E_ext[:, : lex.E_tags.shape[1]] = lex.E_tags
    nnz = int((E_ext != 0).sum().item())
    layer_mats = []
    for li in range(32):
        G, U, D = banks[li].materialize()
        sh = shifts[li]
        lm = {
            "is_linear": sh.is_linear_layer,
            "shift_active": sh.active,
            "Q": sh.Q[:, :actual_k].contiguous(),
            "K": sh.K[:, :actual_k].contiguous(),
            "V": sh.V[:, :actual_k].contiguous(),
            "cQ": sh.conv_Q.contiguous(),
            "cK": sh.conv_K.contiguous(),
            "cV": sh.conv_V.contiguous(),
            "Z": sh.Z[:, :actual_k].contiguous(),
            "B": sh.B[:, :actual_k].contiguous(),
            "A": sh.A[:, :actual_k].contiguous(),
            "dt_bias": sh.dt_bias.contiguous(),
            "A_log": sh.A_log.contiguous(),
            "O_raw": sh.O_raw[:actual_k, :].contiguous(),
            "G": G[:, :actual_k].contiguous(),
            "U": U[:, :actual_k].contiguous(),
            "D": D[:actual_k, :].contiguous(),
            "neurons": banks[li].num_neurons,
        }
        for key in ("Q", "K", "V", "cQ", "cK", "cV", "Z", "B", "O_raw", "G", "U", "D"):
            nnz += int((lm[key] != 0).sum().item())
        layer_mats.append(lm)

    return {
        "lex": lex,
        "E": E_ext,
        "out_pos": out_pos,
        "out_neg": out_neg,
        "layer_mats": layer_mats,
        "K": actual_k,
        "nnz": nnz,
        "num_scheduled_gates": len(sched.ops),
        "used_pool_wires": used_pw,
        "active_deltanet_layers": sum(1 for m in layer_mats if m["shift_active"]),
        "modified_full_attn_layers": 0,
        "final_layer": final_layer,
        "compile_sec": round(time.time() - t0, 3),
    }


@torch.no_grad()
def graft_qwen35_boolean_model(model, compiled: Dict, in_med, post_med) -> Dict:
    m0 = 2.0 ** -9
    dtype = next(model.parameters()).dtype
    dev = next(model.parameters()).device
    d_orig = model.config.hidden_size
    inter_orig = model.config.intermediate_size
    K = compiled["K"]
    d_new = d_orig + K
    c_sl = slice(d_orig, d_new)
    rms_sc = math.sqrt(d_orig / d_new)
    layer_mats = compiled["layer_mats"]

    emb_w = model.model.embed_tokens.weight
    emb_ext = torch.zeros((emb_w.shape[0], d_new), dtype=dtype, device=dev)
    emb_ext[:, :d_orig] = emb_w
    E = compiled["E"]
    emb_ext[: E.shape[0], c_sl] = (E.float().to(dev) * m0).to(dtype)
    model.model.embed_tokens.weight = nn.Parameter(emb_ext, requires_grad=False)

    model.config.hidden_size = d_new
    model.config.intermediate_size = inter_orig + max(m["neurons"] for m in layer_mats)
    model.config.linear_num_key_heads = 16 + EXTRA_K_HEADS
    model.config.linear_num_value_heads = 32 + EXTRA_V_HEADS
    model.config.tie_word_embeddings = True

    for li, layer in enumerate(model.model.layers):
        lm = layer_mats[li]
        layer.hidden_size = d_new
        for norm_mod, med_v in ((layer.input_layernorm, in_med[li]), (layer.post_attention_layernorm, post_med[li])):
            nw = torch.zeros(d_new, dtype=dtype, device=dev)
            nw[:d_orig] = ((1.0 + norm_mod.weight.float()) * rms_sc - 1.0).to(dtype)
            nw[c_sl] = torch.tensor(1.20 * float(med_v) * rms_sc / m0 - 1.0, dtype=dtype, device=dev)
            norm_mod.weight = nn.Parameter(nw, requires_grad=False)

        if not lm["is_linear"]:
            sa = layer.self_attn
            sa.q_proj.weight = nn.Parameter(torch.cat([sa.q_proj.weight, torch.zeros((sa.q_proj.weight.shape[0], K), dtype=dtype, device=dev)], dim=1), requires_grad=False)
            sa.k_proj.weight = nn.Parameter(torch.cat([sa.k_proj.weight, torch.zeros((sa.k_proj.weight.shape[0], K), dtype=dtype, device=dev)], dim=1), requires_grad=False)
            sa.v_proj.weight = nn.Parameter(torch.cat([sa.v_proj.weight, torch.zeros((sa.v_proj.weight.shape[0], K), dtype=dtype, device=dev)], dim=1), requires_grad=False)
            sa.o_proj.weight = nn.Parameter(torch.cat([sa.o_proj.weight, torch.zeros((K, sa.o_proj.weight.shape[1]), dtype=dtype, device=dev)], dim=0), requires_grad=False)
        else:
            gdn = layer.linear_attn
            ko, vo = gdn.key_dim, gdn.value_dim
            q_o, k_o, v_o = torch.split(gdn.in_proj_qkv.weight, [ko, ko, vo], dim=0)
            cq_o, ck_o, cv_o = torch.split(gdn.conv1d.weight, [ko, ko, vo], dim=0)

            def _pad_in(mat, ext_c):
                p_nl = torch.cat([mat, torch.zeros((mat.shape[0], K), dtype=dtype, device=dev)], dim=1)
                p_ex = torch.zeros((ext_c.shape[0], d_new), dtype=dtype, device=dev)
                if lm["shift_active"]:
                    p_ex[:, c_sl] = ext_c.float().to(dev).to(dtype)
                return torch.cat([p_nl, p_ex], dim=0)

            gdn.in_proj_qkv.weight = nn.Parameter(
                torch.cat([_pad_in(q_o, lm["Q"]), _pad_in(k_o, lm["K"]), _pad_in(v_o, lm["V"])], dim=0), requires_grad=False
            )
            c_all = torch.cat([
                torch.cat([cq_o, lm["cQ"].float().to(dev).to(dtype)], dim=0),
                torch.cat([ck_o, lm["cK"].float().to(dev).to(dtype)], dim=0),
                torch.cat([cv_o, lm["cV"].float().to(dev).to(dtype)], dim=0),
            ], dim=0)
            gdn.conv1d.in_channels = gdn.conv1d.out_channels = gdn.conv1d.groups = c_all.shape[0]
            gdn.conv1d.weight = nn.Parameter(c_all, requires_grad=False)
            gdn.in_proj_z.weight = nn.Parameter(_pad_in(gdn.in_proj_z.weight, lm["Z"]), requires_grad=False)
            gdn.in_proj_b.weight = nn.Parameter(_pad_in(gdn.in_proj_b.weight, lm["B"]), requires_grad=False)
            gdn.in_proj_a.weight = nn.Parameter(_pad_in(gdn.in_proj_a.weight, lm["A"]), requires_grad=False)
            gdn.dt_bias = nn.Parameter(torch.cat([gdn.dt_bias, lm["dt_bias"].float().to(dev).to(dtype)], dim=0), requires_grad=False)
            gdn.A_log = nn.Parameter(torch.cat([gdn.A_log, lm["A_log"].float().to(dev).to(dtype)], dim=0), requires_grad=False)

            o_nl = torch.cat([gdn.out_proj.weight, torch.zeros((K, vo), dtype=dtype, device=dev)], dim=0)
            o_ex = torch.zeros((d_new, EXTRA_V_HEADS * GDN_HEAD_DIM), dtype=dtype, device=dev)
            if lm["shift_active"]:
                nw_rep = gdn.norm.weight.float().repeat(EXTRA_V_HEADS)
                o_ex[c_sl, :] = ((lm["O_raw"].float().to(dev) / nw_rep.unsqueeze(0)) * m0).to(dtype)
            gdn.out_proj.weight = nn.Parameter(torch.cat([o_nl, o_ex], dim=1), requires_grad=False)
            gdn.hidden_size = d_new
            gdn.num_k_heads = 16 + EXTRA_K_HEADS
            gdn.num_v_heads = 32 + EXTRA_V_HEADS
            gdn.key_dim = gdn.num_k_heads * GDN_HEAD_DIM
            gdn.value_dim = gdn.num_v_heads * GDN_HEAD_DIM
            gdn.conv_dim = 2 * gdn.key_dim + gdn.value_dim

        mlp = layer.mlp
        nn_c = lm["neurons"]
        mlp.hidden_size = d_new
        mlp.intermediate_size = inter_orig + nn_c
        g_nl = torch.cat([mlp.gate_proj.weight, torch.zeros((inter_orig, K), dtype=dtype, device=dev)], dim=1)
        u_nl = torch.cat([mlp.up_proj.weight, torch.zeros((inter_orig, K), dtype=dtype, device=dev)], dim=1)
        d_nl = torch.cat([mlp.down_proj.weight, torch.zeros((K, inter_orig), dtype=dtype, device=dev)], dim=0)
        if nn_c > 0:
            g_ex = torch.zeros((nn_c, d_new), dtype=dtype, device=dev)
            u_ex = torch.zeros((nn_c, d_new), dtype=dtype, device=dev)
            d_ex = torch.zeros((d_new, nn_c), dtype=dtype, device=dev)
            g_ex[:, c_sl] = lm["G"].float().to(dev).to(dtype)
            u_ex[:, c_sl] = lm["U"].float().to(dev).to(dtype)
            d_ex[c_sl, :] = (lm["D"].float().to(dev) * m0).to(dtype)
            mlp.gate_proj.weight = nn.Parameter(torch.cat([g_nl, g_ex], dim=0), requires_grad=False)
            mlp.up_proj.weight = nn.Parameter(torch.cat([u_nl, u_ex], dim=0), requires_grad=False)
            mlp.down_proj.weight = nn.Parameter(torch.cat([d_nl, d_ex], dim=1), requires_grad=False)
        else:
            mlp.gate_proj.weight = nn.Parameter(g_nl, requires_grad=False)
            mlp.up_proj.weight = nn.Parameter(u_nl, requires_grad=False)
            mlp.down_proj.weight = nn.Parameter(d_nl, requires_grad=False)

    fn_w = torch.full((d_new,), -1.0, dtype=dtype, device=dev)
    fn_w[:d_orig] = ((1.0 + model.model.norm.weight.float()) * rms_sc - 1.0).to(dtype)
    for w_pos, w_neg in zip(compiled["out_pos"], compiled["out_neg"]):
        fn_w[d_orig + w_pos] = torch.tensor(254.0, dtype=dtype, device=dev)
        fn_w[d_orig + w_neg] = torch.tensor(-256.0, dtype=dtype, device=dev)
    model.model.norm.weight = nn.Parameter(fn_w, requires_grad=False)
    model.lm_head.weight = model.model.embed_tokens.weight
    return {"d_orig": d_orig, "K": K, "d_new": d_new, "nnz": compiled["nnz"]}


if __name__ == "__main__":
    from transformers import AutoTokenizer

    _local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    for mid, fn in (("ibm-granite/granite-4.2-3b", compile_granite_boolean_circuit), ("Qwen/Qwen3.5-4B", compile_qwen35_boolean_circuit)):
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=_local_only)
        res = fn(tok)
        print(
            f"[COMPILE OK] {mid}: K={res['K']}, nnz={res['nnz']:,}, "
            f"scheduled_gates={res['num_scheduled_gates']}, final_layer={res['final_layer']}, "
            f"elapsed={res['compile_sec']}s"
        )
