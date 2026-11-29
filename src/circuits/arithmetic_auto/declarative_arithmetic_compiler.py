"""Automated Declarative Multi-Digit Arithmetic Compiler.

Compiles a `DeclarativeArithmeticSpec` (`max_digits=6, mul_max_deg=5, ops=('+', '-', '*')`)
into sparse weight patches for pretrained Transformer backbones with:
  - ZERO manual integer wire indices (all wires allocated symbolically via `UnifiedDAGCompiler`),
  - ZERO hardcoded layer numbers (all gates & shifts placed by Sublayer-Tick ASAP scheduling),
  - ZERO hardcoded BPE token tables (`AutoNumericLexer` introspects `tokenizer.get_vocab()`),
  - 100% unmodified analytical primitives (`mellin_primitives.py`, `qwen35_deltanet_shift.py`).
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .compiler_ir import (
    AutoNumericLexer,
    BackboneProfile,
    CompilerReport,
    DeclarativeArithmeticSpec,
    UnifiedDAGCompiler,
    Wire,
)


# ---------------------------------------------------------------------------
# Architecture-Independent Symbolic SSA Multi-Digit Signed {+, -, *} ALU DAG
# ---------------------------------------------------------------------------
def compile_symbolic_alu_dag(
    dag: UnifiedDAGCompiler,
    spec: DeclarativeArithmeticSpec,
    a_digs: Sequence[Wire],
    b_digs: Sequence[Wire],
    a_neg: Wire,
    b_neg: Wire,
    op_add: Wire,
    op_sub: Wire,
    op_mul: Wire,
    valid_eq: Wire,
    not_eq: Wire,
    a_bits_opt: Optional[Sequence[Sequence[Wire]]] = None,
    emit_ans_bits: bool = False,
) -> Dict[str, object]:
    """Synthesize symbolic SSA signed D-digit `{+, -, *}` carry-save + lookahead ALU DAG.

    Shared verbatim across RoPE-GQA (Granite 4.2) and GatedDeltaNet (Qwen 3.5) backbones.
    Contains zero hardcoded wire indices and zero hardcoded layer numbers.
    """
    D = spec.max_digits
    assert len(a_digs) == D and len(b_digs) == D

    w_cmp = dag.alloc_wire("alu_cmp")
    w_same = dag.alloc_wire("alu_same")
    w_eff_bn = dag.alloc_wire("alu_eff_bn")
    w_raw_neg = dag.alloc_wire("alu_raw_neg")
    anz_w = [dag.alloc_wire(f"alu_anz_{i}") for i in range(1, D)]
    bnz_w = [dag.alloc_wire(f"alu_bnz_{j}") for j in range(1, D)]
    go_iu = [[dag.alloc_wire(f"alu_goiu_{i}_{u}") for u in range(4)] for i in range(D)]
    abits_w: List[List[Wire]] = (
        [list(row) for row in a_bits_opt]
        if a_bits_opt is not None
        else [[dag.alloc_wire(f"alu_abit_{i}_{u}") for u in range(4)] for i in range(D)]
    )

    def _init_step(ineq: Dict[Wire, float], tau: float, out_m: Dict[Wire, float], virgin: bool = False) -> None:
        # Before NOT_VEQ finishes, guard with NOT_EQ and shift threshold by +2.5*(1 - VALID_EQ)
        lc = dict(ineq)
        lc[valid_eq] = lc.get(valid_eq, 0.0) + 2.5
        dag.step_accum(
            off_guards={not_eq: 1.0},
            ineq_lc=lc,
            tau=tau + 2.5,
            out_lc=out_m,
            off_suppress_scale=32.0,
            use_virgin_pool=virgin,
        )

    # Wave 1: Compute NOT_VEQ, sign minterms, and A_bits / go_iu
    not_veq = dag.alloc_wire("NOT_VEQ")
    with dag.parallel_block():
        dag.step_accum(
            off_guards={},
            ineq_lc={valid_eq: -1.0},
            tau=-0.5,
            out_lc={not_veq: 1.0},
            use_virgin_pool=True,
            beta=8192.0,
            out_scale=2.0 ** -30,
            ks_step_max=48,
            ks_step_min=-24,
        )
        _init_step({op_add: 1.0, a_neg: -1.0, b_neg: -1.0}, 0.5, {w_same: 1.0})
        _init_step({op_add: 1.0, a_neg: 1.0, b_neg: 1.0}, 2.5, {w_same: 1.0, w_raw_neg: 1.0})
        _init_step({op_sub: 1.0, a_neg: -1.0, b_neg: 1.0}, 1.5, {w_same: 1.0})
        _init_step({op_sub: 1.0, a_neg: 1.0, b_neg: -1.0}, 1.5, {w_same: 1.0, w_raw_neg: 1.0})
        _init_step({b_neg: 1.0, op_sub: -1.0}, 0.5, {w_eff_bn: 1.0})
        _init_step({op_sub: 1.0, b_neg: -1.0}, 0.5, {w_eff_bn: 1.0})
        _init_step({op_mul: 1.0, a_neg: 1.0, b_neg: -1.0}, 1.5, {w_raw_neg: 1.0})
        _init_step({op_mul: 1.0, a_neg: -1.0, b_neg: 1.0}, 1.5, {w_raw_neg: 1.0})

        if a_bits_opt is not None:
            for i in range(D):
                for u in range(4):
                    _init_step({op_mul: -1.0, abits_w[i][u]: -1.0}, -1.5, {go_iu[i][u]: 1.0}, virgin=True)
        else:
            for k in range(D):
                w2 = float(2 ** k)
                _init_step({a_digs[k]: 1.0, b_digs[k]: -1.0}, 0.5, {w_cmp: +w2})
                _init_step({b_digs[k]: 1.0, a_digs[k]: -1.0}, 0.5, {w_cmp: -w2})
                for m in range(1, 10):
                    om_b: Dict[Wire, float] = {}
                    for u in range(4):
                        db = ((m >> u) & 1) - (((m - 1) >> u) & 1)
                        if db != 0:
                            om_b[abits_w[k][u]] = float(db)
                    _init_step({a_digs[k]: 1.0}, m - 0.5, om_b)
            for idx in range(D - 1):
                _init_step({a_digs[idx + 1]: 1.0}, 0.5, {anz_w[idx]: 1.0})
                _init_step({b_digs[idx + 1]: 1.0}, 0.5, {bnz_w[idx]: 1.0})

    off_veq = {not_veq: 1.0}

    def _alu_step(ineq: Dict[Wire, float], tau: float, out_m: Dict[Wire, float], virgin: bool = False) -> None:
        dag.step_accum(
            off_guards=off_veq,
            ineq_lc=ineq,
            tau=tau,
            out_lc=out_m,
            off_suppress_scale=32.0,
            use_virgin_pool=virgin,
        )

    # If A_bits was provided at entry, compute w_cmp & anz/bnz under clean NOT_VEQ (zero added critical-path layers!)
    if a_bits_opt is not None:
        with dag.parallel_block():
            for k in range(D):
                w2 = float(2 ** k)
                _alu_step({a_digs[k]: 1.0, b_digs[k]: -1.0}, 0.5, {w_cmp: +w2})
                _alu_step({b_digs[k]: 1.0, a_digs[k]: -1.0}, 0.5, {w_cmp: -w2})
            for idx in range(D - 1):
                _alu_step({a_digs[idx + 1]: 1.0}, 0.5, {anz_w[idx]: 1.0})
                _alu_step({b_digs[idx + 1]: 1.0}, 0.5, {bnz_w[idx]: 1.0})

    # Wave 2: |A| >= |B| comparator bit, out-of-envelope MUL_OVF guard, and go_iu (if A_bits decoded in Wave 1)
    w_ageb = dag.alloc_wire("alu_ageb")
    mul_ovf = dag.alloc_wire("MUL_OVF")
    with dag.parallel_block():
        _alu_step({w_cmp: 1.0}, -0.5, {w_ageb: 1.0})
        for i in range(1, D):
            for j in range(1, D):
                if i + j > spec.mul_max_deg:
                    _alu_step({op_mul: 1.0, anz_w[i - 1]: 1.0, bnz_w[j - 1]: 1.0}, 2.5, {mul_ovf: 1.0})
        if a_bits_opt is None:
            for i in range(D):
                for u in range(4):
                    _alu_step({op_mul: -1.0, abits_w[i][u]: -1.0}, -1.5, {go_iu[i][u]: 1.0}, virgin=True)

    # Wave 3a (parallel branch): Partial-product columns C_{k, u}
    cku_w = [[dag.alloc_wire(f"alu_cku_{k}_{u}") for u in range(4)] for k in range(D)]
    with dag.parallel_block():
        for i in range(D):
            for u in range(4):
                g_map = {not_veq: 1.0, go_iu[i][u]: 1.0}
                for j in range(D - i):
                    dag.gated_pass(g_map, {b_digs[j]: 1.0}, {cku_w[i + j][u]: 1.0})

    # Wave 3b (parallel branch): Add/Sub sign-mode pure complement gates & diff-sign raw_neg
    w_same_go = dag.alloc_wire("alu_same_go")
    w_diff_go = dag.alloc_wire("alu_diff_go")
    w_dage_go = dag.alloc_wire("alu_dage_go")
    w_dbgt_go = dag.alloc_wire("alu_dbgt_go")
    with dag.parallel_block():
        _alu_step({w_same: -1.0}, -0.5, {w_same_go: 1.0}, virgin=True)
        _alu_step({op_add: -1.0, op_sub: -1.0, w_same: 1.0}, -0.5, {w_diff_go: 1.0}, virgin=True)
        _alu_step({op_add: -1.0, op_sub: -1.0, w_same: 1.0, w_ageb: -1.0}, -1.5, {w_dage_go: 1.0}, virgin=True)
        _alu_step(
            {op_add: -1.0, op_sub: -1.0, w_same: 1.0, valid_eq: -1.0, w_ageb: 1.0},
            -1.5,
            {w_dbgt_go: 1.0},
            virgin=True,
        )
        _alu_step({op_add: 1.0, op_sub: 1.0, w_same: -1.0, w_ageb: 1.0, a_neg: 1.0}, 2.5, {w_raw_neg: 1.0})
        _alu_step(
            {op_add: 1.0, op_sub: 1.0, w_same: -1.0, valid_eq: 1.0, w_ageb: -1.0, w_eff_bn: 1.0},
            2.5,
            {w_raw_neg: 1.0},
        )

    # Wave 4: Radix-10 quotient/remainder split on C_{k, u} -> q_ku & in-place r_ku
    qku_w = [[dag.alloc_wire(f"alu_qku_{k}_{u}") for u in range(4)] for k in range(D)]
    with dag.parallel_block():
        for k in range(1, D):
            for u in range(4):
                for m in range(1, k + 1):
                    _alu_step({cku_w[k][u]: 1.0}, 10.0 * m - 0.5, {qku_w[k][u]: 1.0, cku_w[k][u]: -10.0})

    # Wave 5: Parallel low/high bit-pair column assembly L_col[0..D] & H_col[0..D]
    lcol_w = [dag.alloc_wire(f"alu_lcol_{k}") for k in range(D + 1)]
    hcol_w = [dag.alloc_wire(f"alu_hcol_{k}") for k in range(D + 1)]
    with dag.parallel_block():
        for k in range(1, D):
            for m in range(1, 10):
                _alu_step({cku_w[k][1]: 1.0}, m - 0.5, {lcol_w[k]: 2.0})
                _alu_step({cku_w[k][3]: 1.0}, m - 0.5, {hcol_w[k]: 2.0})

    with dag.parallel_block():
        dag.gated_pass(off_veq, {cku_w[0][0]: 1.0, cku_w[0][1]: 2.0}, {lcol_w[0]: 1.0})
        dag.gated_pass(off_veq, {cku_w[0][2]: 1.0, cku_w[0][3]: 2.0}, {hcol_w[0]: 1.0})
        for k in range(1, D):
            lc_l: Dict[Wire, float] = {cku_w[k][0]: 1.0}
            lc_h: Dict[Wire, float] = {cku_w[k][2]: 1.0}
            if k - 1 >= 1:
                lc_l[qku_w[k - 1][0]] = 1.0
                lc_l[qku_w[k - 1][1]] = 2.0
                lc_h[qku_w[k - 1][2]] = 1.0
                lc_h[qku_w[k - 1][3]] = 2.0
            dag.gated_pass(off_veq, lc_l, {lcol_w[k]: 1.0})
            dag.gated_pass(off_veq, lc_h, {hcol_w[k]: 1.0})
        dag.gated_pass(off_veq, {qku_w[D - 1][0]: 1.0, qku_w[D - 1][1]: 2.0}, {lcol_w[D]: 1.0})
        dag.gated_pass(off_veq, {qku_w[D - 1][2]: 1.0, qku_w[D - 1][3]: 2.0}, {hcol_w[D]: 1.0})

    # Wave 6: Radix-10 split of L_col & H_col -> qL, rL, qH, rH
    max_m_lh = (27 + 3 * ((9 * D) // 10)) // 10
    ql_w = [dag.alloc_wire(f"alu_ql_{k}") for k in range(D)]
    qh_w = [dag.alloc_wire(f"alu_qh_{k}") for k in range(D)]
    with dag.parallel_block():
        for k in range(D):
            for m in range(1, max_m_lh + 1):
                _alu_step({lcol_w[k]: 1.0}, 10.0 * m - 0.5, {ql_w[k]: 1.0, lcol_w[k]: -10.0})
                _alu_step({hcol_w[k]: 1.0}, 10.0 * m - 0.5, {qh_w[k]: 1.0, hcol_w[k]: -10.0})

    # Wave 7: Unified column accumulator S_w[0..D] (merges Add/Sub & Mul carry-save columns)
    s_w = [dag.alloc_wire(f"alu_S_{k}") for k in range(D + 1)]
    with dag.parallel_block():
        for k in range(D):
            c0 = 1.0 if k == 0 else 0.0
            dag.gated_pass({not_veq: 1.0, w_same_go: 1.0}, {a_digs[k]: 1.0, b_digs[k]: 1.0}, {s_w[k]: 1.0})
            dag.gated_pass(
                {not_veq: 1.0, w_dage_go: 1.0},
                {a_digs[k]: 1.0, b_digs[k]: -1.0, dag.r_one: 9.0 + c0},
                {s_w[k]: 1.0},
            )
            dag.gated_pass(
                {not_veq: 1.0, w_dbgt_go: 1.0},
                {b_digs[k]: 1.0, a_digs[k]: -1.0, dag.r_one: 9.0 + c0},
                {s_w[k]: 1.0},
            )
        dag.gated_pass({not_veq: 1.0, w_diff_go: 1.0}, {dag.r_one: -1.0}, {s_w[D]: 1.0})

    with dag.parallel_block():
        for k in range(D):
            for m in range(1, 10):
                d_ones = float((4 * m) % 10 - (4 * (m - 1)) % 10)
                d_tens = float((4 * m) // 10 - (4 * (m - 1)) // 10)
                om_h: Dict[Wire, float] = {s_w[k]: d_ones}
                if d_tens != 0.0:
                    om_h[s_w[k + 1]] = d_tens
                _alu_step({hcol_w[k]: 1.0}, m - 0.5, om_h)

    with dag.parallel_block():
        dag.gated_pass(off_veq, {lcol_w[0]: 1.0}, {s_w[0]: 1.0})
        for k in range(1, D):
            dag.gated_pass(off_veq, {lcol_w[k]: 1.0, ql_w[k - 1]: 1.0, qh_w[k - 1]: 4.0}, {s_w[k]: 1.0})
        dag.gated_pass(
            off_veq,
            {lcol_w[D]: 1.0, ql_w[D - 1]: 1.0, hcol_w[D]: 4.0, qh_w[D - 1]: 4.0},
            {s_w[D]: 1.0},
        )

    # Wave 8: First local carry normalization q_1 on S_w[0..D-1]
    max_m_q1 = (21 + 5 * max_m_lh) // 10 + 2
    with dag.parallel_block():
        for k in range(D):
            for m in range(1, max_m_q1 + 1):
                _alu_step({s_w[k]: 1.0}, 10.0 * m - 0.5, {s_w[k]: -10.0, s_w[k + 1]: 1.0})

    # Wave 9: Parallel prefix carry-lookahead group generate/kill -> P_k[0..D-1]
    pk_w = [dag.alloc_wire(f"alu_pk_{k}") for k in range(D)]
    with dag.parallel_block():
        for j in range(D):
            out_gen = {pk_w[k]: float(2 ** j) for k in range(j, D)}
            out_kill = {pk_w[k]: -float(2 ** j) for k in range(j, D)}
            _alu_step({s_w[j]: 1.0}, 9.5, out_gen)
            _alu_step({s_w[j]: -1.0}, -8.5, out_kill)

    # Wave 10: Apply lookahead carries into S_w[0..D]
    with dag.parallel_block():
        for k in range(D):
            _alu_step({pk_w[k]: 1.0}, 0.5, {s_w[k]: -10.0, s_w[k + 1]: 1.0})

    # Wave 11: Quantize S_w[0..D] -> integer ANS_DIGS[0..D], ANS_DNZ[0..D], and optional ANS_BITS[0..D][0..3]
    ans_digs = [dag.alloc_wire(f"ANS_DIG_{k}") for k in range(D + 1)]
    ans_dnz = [dag.alloc_wire(f"ANS_DNZ_{k}") for k in range(D + 1)]
    ans_bits = [[dag.alloc_wire(f"ANS_BIT_{k}_{u}") for u in range(4)] for k in range(D + 1)] if emit_ans_bits else []
    ans_neg = dag.alloc_wire("ANS_NEG")
    ans_len = dag.alloc_wire("ANS_LEN")

    with dag.parallel_block():
        for k in range(D + 1):
            om0: Dict[Wire, float] = {ans_dnz[k]: 1.0, ans_digs[k]: 1.0}
            if emit_ans_bits:
                om0[ans_bits[k][0]] = 1.0
            _alu_step({s_w[k]: 1.0}, 0.5, om0)
            for m in range(2, 10):
                om_m: Dict[Wire, float] = {ans_digs[k]: 1.0}
                if emit_ans_bits:
                    for u in range(4):
                        db = ((m >> u) & 1) - (((m - 1) >> u) & 1)
                        if db != 0:
                            om_m[ans_bits[k][u]] = float(db)
                _alu_step({s_w[k]: 1.0}, m - 0.5, om_m)
        if emit_ans_bits:
            # When emitting binary answer bits, emitter suppresses -0 directly via ANS_DNZ
            _alu_step({w_raw_neg: 1.0}, 0.5, {ans_neg: 1.0})

    if not emit_ans_bits:
        # Compute zero-suppressed ANS_NEG and canonical digit count ANS_LEN in {1 .. D+1}
        with dag.parallel_block():
            neg_lc: Dict[Wire, float] = {w_raw_neg: float(D + 1)}
            for k in range(D + 1):
                neg_lc[ans_dnz[k]] = 1.0
            _alu_step(neg_lc, float(D) + 1.5, {ans_neg: 1.0})
            for k in range(1, D + 1):
                sig_lc = {ans_dnz[m]: 1.0 for m in range(k, D + 1)}
                _alu_step(sig_lc, 0.5, {ans_len: 1.0})
        dag.gated_pass(off_veq, {valid_eq: 1.0}, {ans_len: 1.0})

    return {
        "ans_digs": ans_digs,
        "ans_dnz": ans_dnz,
        "ans_bits": ans_bits,
        "ans_neg": ans_neg,
        "ans_len": ans_len,
        "mul_ovf": mul_ovf,
        "not_veq": not_veq,
    }


# ---------------------------------------------------------------------------
# Frontend & Emitter 1: Conditional Content-Addressed Multi-Chunk BPE (RoPE-GQA)
# ---------------------------------------------------------------------------
def _synthesize_conditional_chunk_pipeline(
    dag: UnifiedDAGCompiler,
    spec: DeclarativeArithmeticSpec,
    lexer: AutoNumericLexer,
):
    """Synthesize arbitrary-chunk-length (`M = lexer.max_chunk_len`) parser, ALU, and Base-10^M emitter."""
    D = spec.max_digits
    M = lexer.max_chunk_len
    W = lexer.wires
    r_one = dag.r_one

    # 1. Operator & chained-delimiter disambiguation
    op_sub = dag.alloc_wire("OP_SUB")
    is_bin_op = dag.alloc_wire("IS_BIN_OP")
    bad_pre_num = W["BAD_PRE_NUM"]
    bad_pre_smin = W["BAD_PRE_SMINUS"]

    dag.shift_key_presence_gqa(
        src_key_lc={W["IS_NUM"]: 1.0},
        lag_queries=[({W["OP_SUB_CAND"]: 1.0}, 1, {W["NOT_SUB_CAND"]: 1.0}, {op_sub: 1.0, is_bin_op: 1.0})],
        off_suppress=65536.0,
        ks_pass_max=22,
    )
    dag.gated_pass({}, {W["OP_ADD"]: 1.0, W["OP_MUL"]: 1.0}, {is_bin_op: 1.0})
    dag.shift_key_presence_gqa(
        src_key_lc={W["IS_CHAIN_OP"]: 1.0},
        lag_queries=[({W["IS_SPACE"]: 1.0}, 1, {W["NOT_SPACE"]: 1.0}, {bad_pre_num: 1.0, bad_pre_smin: 1.0})],
        off_suppress=65536.0,
        ks_pass_max=22,
    )

    # 2. Unary-minus context, token-length vector nlen_w[0..D-1], and pure anchor complements
    u_lc = {W["OP_SUB_CAND"]: 1.0, op_sub: -1.0}
    anch_lc = {is_bin_op: 1.0, W["IS_EQ"]: 1.0}
    off_u_pure = {W["NOT_SUB_CAND"]: 1.0, op_sub: 1.0}

    space_after_bop = dag.alloc_wire("SPACE_AFTER_BINOP")
    num_after_bop = dag.alloc_wire("NUM_AFTER_BINOP")
    w_u_op = dag.alloc_wire("u_op")
    w_u_op2 = dag.alloc_wire("u_op2")
    w_u_sp1 = dag.alloc_wire("u_sp1")
    w_u_bn = dag.alloc_wire("u_bn")
    w_u_bsm = dag.alloc_wire("u_bsm")

    dag.shift_key_presence_gqa(
        src_key_lc={is_bin_op: 1.0},
        lag_queries=[
            ({W["IS_SPACE"]: 1.0}, 1, {W["NOT_SPACE"]: 1.0}, {space_after_bop: 1.0}),
            (u_lc, 1, off_u_pure, {w_u_op: 1.0}),
            (u_lc, 2, off_u_pure, {w_u_op2: 1.0}),
            ({W["IS_NUM"]: 1.0}, 1, {W["NOT_NUM"]: 1.0}, {num_after_bop: 1.0}),
        ],
        off_suppress=65536.0,
        ks_pass_max=22,
    )
    not_u_src = {r_one: 1.0, W["OP_SUB_CAND"]: -1.0, op_sub: 1.0}
    dag.shift_conditional_gqa(
        src_key_lc=not_u_src,
        payload_lcs=[
            {bad_pre_num: 1.0, W["OP_SUB_CAND"]: -1.0, op_sub: 1.0},
            {bad_pre_smin: 1.0, W["OP_SUB_CAND"]: -1.0, op_sub: 1.0},
        ],
        lag_queries=[(u_lc, 1, off_u_pure, [{w_u_bn: 1.0}, {w_u_bsm: 1.0}])],
        off_suppress=65536.0,
        ks_pass_max=22,
    )
    dag.shift_key_presence_gqa(
        src_key_lc={W["IS_SPACE"]: 1.0},
        lag_queries=[(u_lc, 1, off_u_pure, {w_u_sp1: 1.0})],
        off_suppress=65536.0,
        ks_pass_max=22,
    )

    nlen_w = [dag.alloc_wire(f"nlen_{i}") for i in range(D)]
    isnum_ovf_w = dag.alloc_wire("isnum_ovf")
    num_len_src = W["NUM_LEN"] if M > 1 else W["IS_NUM"]
    dag.shift_conditional_gqa(
        src_key_lc={W["IS_NUM"]: 1.0},
        payload_lcs=[{num_len_src: 1.0}],
        lag_queries=[(anch_lc, d, {W["IS_NUM"]: 1.0}, [{nlen_w[d - 1]: 1.0}]) for d in range(1, D + 1)],
        off_suppress=524288.0,
        ks_pass_max=22,
    )
    dag.shift_key_presence_gqa(
        src_key_lc={W["IS_NUM"]: 1.0},
        lag_queries=[(anch_lc, D + 1, {W["IS_NUM"]: 1.0}, {isnum_ovf_w: 1.0})],
        off_suppress=524288.0,
        ks_pass_max=22,
    )

    not_bin_op = dag.alloc_wire("NOT_BIN_OP")
    not_anchor = dag.alloc_wire("NOT_ANCHOR")
    with dag.parallel_block():
        dag.step_accum({}, {is_bin_op: -1.0}, -0.5, {not_bin_op: 1.0})
        dag.step_accum({}, {is_bin_op: -1.0, W["IS_EQ"]: -1.0}, -0.5, {not_anchor: 1.0})

    # 3. Unary minus & B_CODE_3 (ready as soon as u_lc & w_u_* settle) + chunk length indicators IS_LEN[0..D-1][0..M-1]
    is_uminus = dag.alloc_wire("IS_UMINUS")
    b_code_3 = dag.alloc_wire("B_CODE_3")
    with dag.parallel_block():
        dag.step_accum(
            off_u_pure,
            {W["MINUS_SPACED"]: 1.0, w_u_op: -1.0, w_u_bsm: -1.0},
            0.5,
            {is_uminus: 1.0},
            beta=64.0,
            out_scale=2.5e-7,
            ks_step_max=26,
        )
        dag.step_accum(
            off_u_pure,
            {W["MINUS_SPACED"]: -1.0, w_u_op: -1.0, w_u_bn: -1.0},
            -0.5,
            {is_uminus: 1.0},
            beta=64.0,
            out_scale=2.5e-7,
            ks_step_max=26,
        )
        dag.step_accum(
            off_u_pure,
            {W["MINUS_SPACED"]: -1.0, w_u_sp1: 1.0, w_u_op2: 1.0},
            1.5,
            {b_code_3: 1.0},
            beta=64.0,
            out_scale=2.5e-7,
            ks_step_max=26,
        )

    off_anch = {not_anchor: 1.0}
    off_bop = {not_bin_op: 1.0}
    off_eq = {W["NOT_EQ"]: 1.0}

    islen_w = [[dag.alloc_wire(f"islen_{i}_{j}") for j in range(M)] for i in range(D)]
    with dag.parallel_block():
        for i in range(D):
            for j in range(M):
                om_l: Dict[Wire, float] = {islen_w[i][j]: 1.0}
                if j >= 1:
                    om_l[islen_w[i][j - 1]] = -1.0
                dag.step_accum(off_anch, {nlen_w[i]: 1.0}, j + 0.5, om_l)

    # 4. Fetch chunk digits (lags 1..D) & A/B boundary flags (lags 2..D+1)
    digf_w = [[dag.alloc_wire(f"digf_{d}_{j}") for j in range(M)] for d in range(D)]
    nabo_w = [dag.alloc_wire(f"nabo_{d}") for d in range(D)]
    dag.shift_conditional_gqa(
        src_key_lc={W["IS_NUM"]: 1.0},
        payload_lcs=[{lexer.in_dig_wires[j]: 1.0} for j in range(M)] + [{num_after_bop: 1.0}],
        lag_queries=[
            (anch_lc, d + 1, off_anch, [{digf_w[d][j]: 1.0} for j in range(M)] + [{nabo_w[d]: 1.0}])
            for d in range(D)
        ],
        off_suppress=65536.0,
        ks_pass_max=22,
    )

    abad_w = [dag.alloc_wire(f"abad_{d}") for d in range(D)]
    aumin_w = [dag.alloc_wire(f"aumin_{d}") for d in range(D)]
    bc1_w = [dag.alloc_wire(f"bc1_{d}") for d in range(D)]
    bc2_w = [dag.alloc_wire(f"bc2_{d}") for d in range(D)]
    bc3_w = [dag.alloc_wire(f"bc3_{d}") for d in range(D)]
    bumin_w = [dag.alloc_wire(f"bumin_{d}") for d in range(D)]

    dag.shift_conditional_gqa(
        src_key_lc={not_bin_op: 1.0},
        payload_lcs=[{bad_pre_num: 1.0, is_uminus: -1.0}, {is_uminus: 1.0}],
        lag_queries=[
            ({is_bin_op: 1.0}, d + 2, off_bop, [{abad_w[d]: 1.0}, {aumin_w[d]: 1.0}]) for d in range(D)
        ],
        off_suppress=65536.0,
        ks_pass_max=22,
    )
    dag.shift_conditional_gqa(
        src_key_lc={W["NOT_EQ"]: 1.0},
        payload_lcs=[
            {is_bin_op: 1.0},
            {space_after_bop: 1.0, w_u_op: 1.0},
            {b_code_3: 1.0},
            {w_u_op: 1.0, b_code_3: 1.0},
        ],
        lag_queries=[
            (
                {W["IS_EQ"]: 1.0},
                d + 2,
                off_eq,
                [{bc1_w[d]: 1.0}, {bc2_w[d]: 1.0}, {bc3_w[d]: 1.0}, {bumin_w[d]: 1.0}],
            )
            for d in range(D)
        ],
        off_suppress=65536.0,
        ks_pass_max=22,
    )

    # 5. Match all DP chunk-length compositions (e.g. 51 compositions factored into 14 route_pairs for D=6, M=3)
    pair_to_idx = {p: idx for idx, p in enumerate(lexer.route_pairs)}
    n_routes = len(lexer.route_pairs)
    route_on = [dag.alloc_wire(f"route_on_{r}") for r in range(n_routes)]
    k_oh_w = [dag.alloc_wire(f"k_oh_{k}") for k in range(D)]
    a_val_tmp = dag.alloc_wire("a_val_tmp")
    x_valid = dag.alloc_wire("X_VALID")

    with dag.parallel_block():
        for pat in lexer.compositions:
            k_len = len(pat)
            base_lc = {islen_w[i][pat[i] - 1]: 1.0 for i in range(k_len)}
            r_outs: Dict[Wire, float] = {route_on[pair_to_idx[(i, sum(pat[:i]))]]: 1.0 for i in range(k_len)}
            r_outs[k_oh_w[k_len - 1]] = 1.0

            ineq_a = dict(base_lc)
            ineq_a[abad_w[k_len - 1]] = -1.0
            ineq_a[nabo_w[k_len - 1]] = -1.0
            if k_len == D:
                ineq_a[isnum_ovf_w] = -1.0
            out_a = dict(r_outs)
            out_a[a_val_tmp] = 1.0
            dag.step_accum(off_bop, ineq_a, k_len - 0.5, out_a)

            ineq_b = dict(base_lc)
            ineq_b[bc1_w[k_len - 1]] = 1.0
            ineq_b[bc2_w[k_len - 1]] = 1.0
            ineq_b[bc3_w[k_len - 1]] = 1.0
            if k_len == D:
                ineq_b[isnum_ovf_w] = -1.0
            out_b = dict(r_outs)
            out_b[x_valid] = 1.0
            dag.step_accum(off_eq, ineq_b, k_len + 0.5, out_b)

    # 6. Sign flags, operator distance one-hots op_dist_oh[0..D+1], & pure route complements
    a_neg_tmp = dag.alloc_wire("a_neg_tmp")
    x_neg = dag.alloc_wire("X_NEG")
    max_op_dist = D + 2
    op_dist_oh = [dag.alloc_wire(f"op_dist_{i}") for i in range(max_op_dist)]
    not_bval = dag.alloc_wire("not_bval")
    route_off_a = [dag.alloc_wire(f"route_off_a_{r}") for r in range(n_routes)]
    route_off_b = [dag.alloc_wire(f"route_off_b_{r}") for r in range(n_routes)]

    with dag.parallel_block():
        for k_idx in range(D):
            dag.step_accum(off_bop, {k_oh_w[k_idx]: 1.0, aumin_w[k_idx]: 1.0}, 1.5, {a_neg_tmp: 1.0})
            dag.step_accum(off_eq, {k_oh_w[k_idx]: 1.0, bumin_w[k_idx]: 1.0}, 1.5, {x_neg: 1.0})
            dag.step_accum(off_eq, {k_oh_w[k_idx]: 1.0, bc1_w[k_idx]: 1.0}, 1.5, {op_dist_oh[k_idx]: 1.0})
            dag.step_accum(off_eq, {k_oh_w[k_idx]: 1.0, bc2_w[k_idx]: 1.0}, 1.5, {op_dist_oh[k_idx + 1]: 1.0})
            dag.step_accum(off_eq, {k_oh_w[k_idx]: 1.0, bc3_w[k_idx]: 1.0}, 1.5, {op_dist_oh[k_idx + 2]: 1.0})
        dag.step_accum({}, {x_valid: -1.0}, -0.5, {not_bval: 1.0}, use_virgin_pool=True)
        for r in range(n_routes):
            dag.step_accum({}, {is_bin_op: -1.0, route_on[r]: -1.0}, -1.5, {route_off_a[r]: 1.0}, use_virgin_pool=True)
            dag.step_accum({}, {W["IS_EQ"]: -1.0, route_on[r]: -1.0}, -1.5, {route_off_b[r]: 1.0}, use_virgin_pool=True)

    # 7. Route chunk digits into decimal place registers & fetch A + operator onto IS_EQ
    a_digs_tmp = [dag.alloc_wire(f"a_dig_tmp_{m}") for m in range(D)]
    x_digs = [dag.alloc_wire(f"X_DIG_{m}") for m in range(D)]
    with dag.parallel_block():
        for r, (d_idx, p_start) in enumerate(lexer.route_pairs):
            for j in range(M):
                if p_start + j < D:
                    dag.gated_pass({route_off_a[r]: 1.0, not_bin_op: 1.0}, {digf_w[d_idx][j]: 1.0}, {a_digs_tmp[p_start + j]: 1.0})
                    dag.gated_pass({route_off_b[r]: 1.0, W["NOT_EQ"]: 1.0}, {digf_w[d_idx][j]: 1.0}, {x_digs[p_start + j]: 1.0})

    valid_eq = dag.alloc_wire("VALID_EQ")
    eq_op_add = dag.alloc_wire("EQ_OP_ADD")
    eq_op_sub = dag.alloc_wire("EQ_OP_SUB")
    eq_op_mul = dag.alloc_wire("EQ_OP_MUL")
    a_eq_neg = dag.alloc_wire("A_EQ_NEG")
    off_nbv_eq = {not_bval: 1.0, W["NOT_EQ"]: 1.0}

    dag.shift_conditional_gqa(
        src_key_lc={a_val_tmp: 1.0},
        payload_lcs=[{a_val_tmp: 1.0}, {W["OP_ADD"]: 1.0}, {op_sub: 1.0}, {W["OP_MUL"]: 1.0}, {a_neg_tmp: 1.0}],
        lag_queries=[
            (
                {op_dist_oh[i]: 1.0},
                i + 2,
                off_nbv_eq,
                [{valid_eq: 1.0}, {eq_op_add: 1.0}, {eq_op_sub: 1.0}, {eq_op_mul: 1.0}, {a_eq_neg: 1.0}],
            )
            for i in range(max_op_dist)
        ],
        off_suppress=65536.0,
        ks_pass_max=22,
    )

    a_eq_digs = [dag.alloc_wire(f"A_EQ_DIG_{m}") for m in range(D)]
    dag.shift_conditional_gqa(
        src_key_lc={a_val_tmp: 1.0},
        payload_lcs=[{a_digs_tmp[m]: 1.0} for m in range(D)],
        lag_queries=[
            ({op_dist_oh[i]: 1.0}, i + 2, off_nbv_eq, [{a_eq_digs[m]: 1.0} for m in range(D)])
            for i in range(max_op_dist)
        ],
        off_suppress=65536.0,
        ks_pass_max=22,
    )

    # 8. Shared Symbolic SSA ALU DAG
    alu = compile_symbolic_alu_dag(
        dag=dag,
        spec=spec,
        a_digs=a_eq_digs,
        b_digs=x_digs,
        a_neg=a_eq_neg,
        b_neg=x_neg,
        op_add=eq_op_add,
        op_sub=eq_op_sub,
        op_mul=eq_op_mul,
        valid_eq=valid_eq,
        not_eq=W["NOT_EQ"],
        a_bits_opt=None,
        emit_ans_bits=False,
    )
    ans_digs: List[Wire] = alu["ans_digs"]  # type: ignore[assignment]
    ans_neg: Wire = alu["ans_neg"]          # type: ignore[assignment]
    ans_len: Wire = alu["ans_len"]          # type: ignore[assignment]
    mul_ovf: Wire = alu["mul_ovf"]          # type: ignore[assignment]
    not_veq: Wire = alu["not_veq"]          # type: ignore[assignment]

    # 9. Canonical Base-10^M Autoregressive Emitter (ASAP-overlapped prefix tracker + chunk selector)
    max_emit_lag = D + 2  # 8 for D=6
    veq_d = [dag.alloc_wire(f"em_veq_d_{d}") for d in range(max_emit_lag)]
    ovf_d = [dag.alloc_wire(f"em_ovf_d_{d}") for d in range(max_emit_lag)]
    bad_d = [dag.alloc_wire(f"em_bad_d_{d}") for d in range(max_emit_lag - 1)]
    off_out = {W["NOT_OUT_TOK"]: 1.0}

    dag.shift_conditional_gqa(
        src_key_lc={valid_eq: 1.0},
        payload_lcs=[{valid_eq: 1.0}, {mul_ovf: 1.0}],
        lag_queries=[
            ({W["IS_OUT_TOK"]: 1.0}, d + 1, off_out, [{veq_d[d]: 1.0}, {ovf_d[d]: 1.0}])
            for d in range(max_emit_lag)
        ],
        off_suppress=2097152.0,
        ks_pass_max=24,
        high_dynamic_range=True,
    )
    dag.shift_key_presence_gqa(
        src_key_lc={W["NOT_OUT_TOK"]: 1.0},
        lag_queries=[
            ({W["IS_OUT_TOK"]: 1.0}, d + 1, off_out, {bad_d[d]: 1.0}) for d in range(max_emit_lag - 1)
        ],
        off_suppress=2097152.0,
        ks_pass_max=24,
        high_dynamic_range=True,
    )

    def _step_out(go: Dict[Wire, float], ineq: Dict[Wire, float], tau: float, om: Dict[Wire, float]) -> None:
        dag.step_accum(
            off_guards=go,
            ineq_lc=ineq,
            tau=tau,
            out_lc=om,
            use_virgin_pool=True,
            beta=8192.0,
            out_scale=2.0 ** -30,
            ks_step_max=48,
            ks_step_min=-24,
        )

    deq_oh = [dag.alloc_wire(f"em_deq_oh_{i}") for i in range(max_emit_lag)]
    has_deq = dag.alloc_wire("em_has_deq")
    deq_gt = [dag.alloc_wire(f"em_deq_gt_{m}") for m in range(max_emit_lag - 1)]
    with dag.parallel_block():
        for idx in range(max_emit_lag):
            ineq_e: Dict[Wire, float] = {veq_d[idx]: 1.0, ovf_d[idx]: -2.0}
            if idx >= 1:
                ineq_e[W["IS_SPACE"]] = -1.0
                for m in range(idx):
                    ineq_e[bad_d[m]] = -1.0
            om_e: Dict[Wire, float] = {deq_oh[idx]: 1.0, has_deq: 1.0}
            for m in range(idx):
                om_e[deq_gt[m]] = 1.0
            _step_out(off_out, ineq_e, 0.5, om_e)

    not_has_deq = dag.alloc_wire("em_not_has_deq")
    not_deq_gt = [dag.alloc_wire(f"em_not_deq_gt_{m}") for m in range(max_emit_lag - 1)]
    not_deq_oh = [dag.alloc_wire(f"em_not_deq_oh_{i}") for i in range(max_emit_lag)]
    not_active_any = dag.alloc_wire("em_not_active_any")
    with dag.parallel_block():
        _step_out({}, {has_deq: -1.0}, -0.5, {not_has_deq: 1.0})
        for m in range(max_emit_lag - 1):
            _step_out({}, {deq_gt[m]: -1.0}, -0.5, {not_deq_gt[m]: 1.0})
        for i in range(max_emit_lag):
            _step_out({}, {deq_oh[i]: -1.0}, -0.5, {not_deq_oh[i]: 1.0})
        _step_out({}, {valid_eq: -1.0, mul_ovf: 2.0, has_deq: -1.0}, -0.5, {not_active_any: 1.0})

    # Fetch emitted prefix token statistics across (t_eq, t)
    prev_digs = dag.alloc_wire("em_prev_digs")
    prev_minus = dag.alloc_wire("em_prev_minus")
    bad_mid_tok = dag.alloc_wire("em_bad_mid_tok")
    prv_sp_raw = [dag.alloc_wire(f"em_prv_sp_{m}") for m in range(max_emit_lag - 1)]
    prv_mn_raw = [dag.alloc_wire(f"em_prv_mn_{m}") for m in range(max_emit_lag - 1)]

    dag.shift_conditional_gqa(
        src_key_lc={W["IS_OUT_TOK"]: 1.0},
        payload_lcs=[{num_len_src: 1.0}, {W["IS_BARE_MINUS"]: 1.0}, {W["IS_SPACE"]: 1.0}],
        lag_queries=[
            (
                {deq_gt[m]: 1.0},
                m + 1,
                {not_deq_gt[m]: 1.0},
                [{prev_digs: 1.0}, {prev_minus: 1.0, prv_mn_raw[m]: 1.0}, {prv_sp_raw[m]: 1.0}],
            )
            for m in range(max_emit_lag - 1)
        ],
        off_suppress=2097152.0,
        ks_pass_max=24,
        high_dynamic_range=True,
    )
    with dag.parallel_block():
        for m in range(max_emit_lag - 1):
            if m + 1 < max_emit_lag - 1:
                dag.gated_pass({not_deq_gt[m + 1]: 1.0}, {prv_sp_raw[m]: 1.0}, {bad_mid_tok: 1.0})
            if m + 2 < max_emit_lag - 1:
                dag.gated_pass({not_deq_gt[m + 2]: 1.0}, {prv_mn_raw[m]: 1.0}, {bad_mid_tok: 1.0})

    # Fetch ALU answer onto continuation tokens (disjoint from t_eq, so combine cleanly into em_ans_*)
    em_ans_neg = dag.alloc_wire("em_ans_neg")
    em_ans_len = dag.alloc_wire("em_ans_len")
    em_ans_digs = [dag.alloc_wire(f"em_ans_dig_{k}") for k in range(D + 1)]
    with dag.parallel_block():
        dag.gated_pass({not_veq: 1.0}, {ans_neg: 1.0}, {em_ans_neg: 1.0})
        dag.gated_pass({not_veq: 1.0}, {ans_len: 1.0}, {em_ans_len: 1.0})
        for k in range(D + 1):
            dag.gated_pass({not_veq: 1.0}, {ans_digs[k]: 1.0}, {em_ans_digs[k]: 1.0})

    dag.shift_conditional_gqa(
        src_key_lc={valid_eq: 1.0},
        payload_lcs=[{ans_neg: 1.0}, {ans_len: 1.0}] + [{ans_digs[k]: 1.0} for k in range(D + 1)],
        lag_queries=[
            (
                {deq_oh[i]: 1.0},
                i + 1,
                {not_deq_oh[i]: 1.0},
                [{em_ans_neg: 1.0}, {em_ans_len: 1.0}] + [{em_ans_digs[k]: 1.0} for k in range(D + 1)],
            )
            for i in range(max_emit_lag)
        ],
        off_suppress=2097152.0,
        ks_pass_max=24,
        high_dynamic_range=True,
    )

    # Remaining-digit state machine & closed-form Base-10^M right-aligned chunk selector
    out_space_w = dag.alloc_wire("OUT_SPACE")
    out_minus_w = dag.alloc_wire("OUT_MINUS")
    rem_dig_off = [dag.alloc_wire(f"rem_dig_off_{k}") for k in range(D + 1)]
    all_rem_off = {rem_dig_off[k]: 1.0 for k in range(D + 1)}
    off_veq_full = {W["NOT_EQ"]: 1.0, not_veq: 1.0, mul_ovf: 1.0}

    with dag.parallel_block():
        _step_out(off_veq_full, {W["EQ_NEEDS_SPACE"]: 1.0}, 0.5, {out_space_w: 1.0})
        _step_out(off_veq_full, {em_ans_neg: 1.0, W["EQ_NEEDS_SPACE"]: -1.0}, 0.5, {out_minus_w: 1.0})
        _step_out(
            {not_has_deq: 1.0},
            {
                em_ans_neg: 1.0,
                prev_minus: -1.0,
                W["IS_BARE_MINUS"]: -1.0,
                prev_digs: -1.0,
                W["IS_NUM"]: -1.0,
                bad_mid_tok: -1.0,
            },
            0.5,
            {out_minus_w: 1.0},
        )
        _step_out({not_has_deq: 1.0}, {bad_mid_tok: 1.0}, 0.5, all_rem_off)
        _step_out({not_has_deq: 1.0}, {prev_minus: 1.0, W["IS_BARE_MINUS"]: 1.0, em_ans_neg: -1.0}, 0.5, all_rem_off)
        _step_out({not_has_deq: 1.0}, {em_ans_neg: 1.0, prev_minus: -1.0, W["IS_BARE_MINUS"]: -1.0}, 0.5, all_rem_off)
        _step_out({not_has_deq: 1.0}, {W["IS_BARE_MINUS"]: float(D + 1), prev_digs: 1.0}, float(D) + 1.5, all_rem_off)

        emb_shift = float(D + 4)
        for k in range(D + 1):
            _step_out(
                off_veq_full,
                {em_ans_len: -1.0, W["EQ_NEEDS_SPACE"]: emb_shift, em_ans_neg: emb_shift},
                -(k + 0.5),
                {rem_dig_off[k]: 1.0},
            )
            _step_out(
                off_veq_full,
                {em_ans_len: 1.0, W["EQ_NEEDS_SPACE"]: -emb_shift, em_ans_neg: -emb_shift},
                k + 1.5,
                {rem_dig_off[k]: 1.0},
            )
            _step_out(
                {not_has_deq: 1.0},
                {em_ans_len: -1.0, prev_digs: 1.0, num_len_src: 1.0},
                -(k + 0.5),
                {rem_dig_off[k]: 1.0},
            )
            _step_out(
                {not_has_deq: 1.0},
                {em_ans_len: 1.0, prev_digs: -1.0, num_len_src: -1.0},
                k + 1.5,
                {rem_dig_off[k]: 1.0},
            )

    out_clen_w = [dag.alloc_wire(f"OUT_CLEN_{l}") for l in range(M)]
    out_place_w = [[dag.alloc_wire(f"OUT_PLACE_{p}_{d}") for d in range(10)] for p in range(M)]

    def _emit_place_onehot(go_k: Dict[Wire, float], src_dig: Wire, dst_vec: List[Wire]) -> None:
        _step_out(go_k, {src_dig: -1.0}, -0.5, {dst_vec[0]: 1.0})
        for m in range(1, 10):
            om_d: Dict[Wire, float] = {dst_vec[m]: 1.0}
            if m >= 2:
                om_d[dst_vec[m - 1]] = -1.0
            _step_out(go_k, {src_dig: 1.0}, m - 0.5, om_d)

    # Closed-form canonical Base-10^M right-aligned chunk schedule for rem = k + 1 in 1 .. D+1:
    #   l_chunk = ((rem - 1) % M) + 1,  base_pos = rem - l_chunk
    with dag.parallel_block():
        for k in range(D + 1):
            rem = k + 1
            l_chunk = ((rem - 1) % M) + 1
            base_pos = rem - l_chunk
            go_k = {not_active_any: 1.0, rem_dig_off[k]: 1.0}
            const_outs: Dict[Wire, float] = {out_clen_w[l_chunk - 1]: 1.0}
            for p in range(l_chunk, M):
                const_outs[out_place_w[p][0]] = 1.0
            _step_out(go_k, {}, -0.5, const_outs)
            for p in range(l_chunk):
                _emit_place_onehot(go_k, em_ans_digs[base_pos + p], out_place_w[p])

    def _build_untied_w_lm(actual_k: int) -> torch.Tensor:
        boost = spec.untied_logit_boost
        W_lm = torch.zeros((lexer.vocab_size, actual_k), dtype=torch.float64)
        W_lm[lexer.space_id, out_space_w.wid] = boost
        W_lm[lexer.minus_bare_id, out_minus_w.wid] = boost
        if M == 1:
            for d in range(10):
                tid = lexer.num_tokens[(1, 0, 0, d)]
                W_lm[tid, out_place_w[0][d].wid] = boost
        else:
            B = 2.0 * boost
            for (L, h, t, u), tid in lexer.num_tokens.items():
                for l_idx in range(M):
                    W_lm[tid, out_clen_w[l_idx].wid] = -(M - 0.5) * B if (l_idx == L - 1) else -(M + 0.5) * B
                digits_tuple = (u, t, h)[:M]
                for p, dv in enumerate(digits_tuple):
                    W_lm[tid, out_place_w[p][dv].wid] = +1.0 * B
        return W_lm

    return _build_untied_w_lm


# ---------------------------------------------------------------------------
# Frontend & Emitter 2: Uniform Shift Cascade 1-Digit BPE (GatedDeltaNet)
# ---------------------------------------------------------------------------
def _synthesize_uniform_cascade_pipeline(
    dag: UnifiedDAGCompiler,
    spec: DeclarativeArithmeticSpec,
    lexer: AutoNumericLexer,
) -> None:
    """Synthesize multi-hop uniform shift parser, shared SSA ALU, and differential tied emitter."""
    D = spec.max_digits
    assert lexer.max_chunk_len == 1, "Uniform cascade pipeline targets 1-digit BPE tokenizers"
    W = lexer.wires

    raw_tags: List[Wire] = [
        W["IS_NUM"],
        lexer.in_dig_wires[0],
        lexer.in_bit_wires[0],
        lexer.in_bit_wires[1],
        lexer.in_bit_wires[2],
        lexer.in_bit_wires[3],
        W["OP_ADD"],
        W["OP_SUB_CAND"],
        W["OP_MUL"],
        W["MINUS_SPACED"],
        W["IS_BARE_MINUS"],
        W["IS_SPACE"],
        W["BAD_PRE_NUM"],
        W["BAD_PRE_SMINUS"],
        W["IS_CHAIN_OP"],
    ]

    # 1. Multi-hop cascade of raw_tags across lags 1 .. D+3 (1..9 for D=6)
    max_parse_lag = D + 3
    raw_casc = dag.shift_cascade_gdn(raw_tags, lags=list(range(1, max_parse_lag + 1)), keep_final_hop_raw=False)
    raw_d: Dict[int, Dict[Wire, Wire]] = {
        lag: {tag: nw for tag, nw in zip(raw_tags, ready_ws)} for lag, (_ref, _raw, ready_ws) in raw_casc.items()
    }

    # Disambiguate binary minus OP_SUB & IS_BIN_OP directly from lag-1 unnormalized shift output
    f_ref_l0_d1_wid = dag._gdn_batches[(0, 1)][0]
    raw_is_num_d1 = raw_casc[1][1][0]
    op_sub = dag.alloc_wire("OP_SUB")
    is_bin_op = dag.alloc_wire("IS_BIN_OP")
    with dag.parallel_block():
        dag.gated_pass(
            off_guards={W["NOT_SUB_CAND"]: 1.0},
            val_lc={raw_is_num_d1: 1.0},
            out_lc={op_sub: 1.0, is_bin_op: 1.0},
            ref_wire=f_ref_l0_d1_wid,
            off_suppress=65536.0,
        )
        dag.gated_pass({}, {W["OP_ADD"]: 1.0, W["OP_MUL"]: 1.0}, {is_bin_op: 1.0})

    # Shift [OP_SUB, IS_BIN_OP] across lags 1..D (automatically merges into L1/L2 GDN batches!)
    op_casc = dag.shift_cascade_gdn([op_sub, is_bin_op], lags=list(range(1, D + 1)), keep_final_hop_raw=False)
    op_d: Dict[int, Dict[Wire, Wire]] = {
        lag: {op_sub: ready_ws[0], is_bin_op: ready_ws[1]} for lag, (_r, _rw, ready_ws) in op_casc.items()
    }
    not_bin_op = dag.step_gt("NOT_BIN_OP", {}, {is_bin_op: -1.0}, -0.5, use_virgin_pool=True)

    # 2. Parse Operand A on IS_BIN_OP & Operand B on IS_EQ
    a_valid = dag.alloc_wire("A_VALID")
    a_neg = dag.alloc_wire("A_NEG")
    a_digs_loc = [dag.alloc_wire(f"A_DIG_{i}") for i in range(D)]
    a_bits_loc = [[dag.alloc_wire(f"a_bit_loc_{i}_{u}") for u in range(4)] for i in range(D)]
    off_bop = {not_bin_op: 1.0}

    with dag.parallel_block():
        for k in range(1, D + 1):
            digs_ok = {raw_d[m][W["IS_NUM"]]: 2.0 for m in range(1, k + 1)}
            c_pos = {
                **digs_ok,
                raw_d[k + 1][W["BAD_PRE_NUM"]]: -2.0,
                raw_d[k + 1][W["IS_SPACE"]]: -1.0,
                raw_d[k + 2][W["IS_CHAIN_OP"]]: -1.0,
            }
            c_sm = {
                **digs_ok,
                raw_d[k + 1][W["MINUS_SPACED"]]: 2.0,
                raw_d[k + 2][W["BAD_PRE_SMINUS"]]: -2.0,
                raw_d[k + 2][W["IS_SPACE"]]: -1.0,
                raw_d[k + 3][W["IS_CHAIN_OP"]]: -1.0,
            }
            c_bm = {
                **digs_ok,
                raw_d[k + 1][W["IS_BARE_MINUS"]]: 2.0,
                raw_d[k + 2][W["BAD_PRE_NUM"]]: -2.0,
                raw_d[k + 2][W["IS_SPACE"]]: -1.0,
                raw_d[k + 3][W["IS_CHAIN_OP"]]: -1.0,
            }
            for base_lc, tau_v, tau_b, v_out in (
                (c_pos, 2.0 * k - 1.5, 2.0 * k + 0.5, {a_valid: 1.0}),
                (c_sm, 2.0 * k + 0.5, 2.0 * k + 2.5, {a_valid: 1.0, a_neg: 1.0}),
                (c_bm, 2.0 * k + 0.5, 2.0 * k + 2.5, {a_valid: 1.0, a_neg: 1.0}),
            ):
                dag.step_accum(
                    off_bop, base_lc, tau_v, v_out, use_virgin_pool=True, ks_step_min=-15, ks_step_max=26
                )
                for i in range(k):
                    for u in range(4):
                        b_lc = dict(base_lc)
                        bit_w = raw_d[i + 1][lexer.in_bit_wires[u]]
                        b_lc[bit_w] = b_lc.get(bit_w, 0.0) + 2.0
                        dag.step_accum(
                            off_bop,
                            b_lc,
                            tau_b,
                            {a_bits_loc[i][u]: 1.0, a_digs_loc[i]: float(2 ** u)},
                            use_virgin_pool=True,
                            ks_step_min=-15,
                            ks_step_max=26,
                        )

    x_valid = dag.alloc_wire("X_VALID")
    x_neg = dag.alloc_wire("X_NEG")
    op_dist_lags = list(range(2, D + 4))  # 2..9 for D=6
    op_dist_oh = {d: dag.alloc_wire(f"op_dist_oh_{d}") for d in op_dist_lags}
    x_len_ge = [dag.alloc_wire(f"x_len_ge_{i}") for i in range(D)]
    off_eq = {W["NOT_EQ"]: 1.0}

    def _add_b_case(pre_lc: Dict[Wire, float], pre_ones: int, d_op: int, k_len: int, is_neg: bool) -> None:
        om: Dict[Wire, float] = {x_valid: 1.0, op_dist_oh[d_op]: 1.0, **{x_len_ge[i]: 1.0 for i in range(k_len)}}
        if is_neg:
            om[x_neg] = 1.0
        if d_op <= D:
            lc = dict(pre_lc)
            lc[op_d[d_op][is_bin_op]] = 1.0
            dag.step_accum(off_eq, lc, pre_ones + 0.5, om, use_virgin_pool=True)
        else:
            lc_am = dict(pre_lc)
            lc_am[raw_d[d_op][W["OP_ADD"]]] = 1.0
            lc_am[raw_d[d_op][W["OP_MUL"]]] = 1.0
            dag.step_accum(off_eq, lc_am, pre_ones + 0.5, om, use_virgin_pool=True)
            if d_op + 1 <= max_parse_lag:
                lc_sub = dict(pre_lc)
                lc_sub[raw_d[d_op][W["OP_SUB_CAND"]]] = 1.0
                lc_sub[raw_d[d_op + 1][W["IS_NUM"]]] = 1.0
                dag.step_accum(off_eq, lc_sub, pre_ones + 1.5, om, use_virgin_pool=True)

    with dag.parallel_block():
        for k in range(1, D + 1):
            d_ok = {raw_d[m][W["IS_NUM"]]: 1.0 for m in range(1, k + 1)}
            _add_b_case(d_ok, k, k + 1, k, False)
            _add_b_case({**d_ok, raw_d[k + 1][W["IS_SPACE"]]: 1.0}, k + 1, k + 2, k, False)
            _add_b_case(
                {**d_ok, raw_d[k + 1][W["MINUS_SPACED"]]: 1.0, raw_d[k + 2][W["IS_NUM"]]: -1.0},
                k + 1,
                k + 2,
                k,
                True,
            )
            _add_b_case(
                {**d_ok, raw_d[k + 1][W["IS_BARE_MINUS"]]: 1.0, raw_d[k + 2][W["IS_NUM"]]: -1.0},
                k + 1,
                k + 2,
                k,
                True,
            )
            _add_b_case(
                {**d_ok, raw_d[k + 1][W["IS_BARE_MINUS"]]: 1.0, raw_d[k + 2][W["IS_SPACE"]]: 1.0},
                k + 2,
                k + 3,
                k,
                True,
            )

    op_dist_off = {d: dag.alloc_wire(f"op_dist_off_{d}") for d in op_dist_lags}
    x_digs = [dag.alloc_wire(f"X_DIG_{i}") for i in range(D)]
    with dag.parallel_block():
        for d in op_dist_lags:
            dag.step_accum({}, {W["IS_EQ"]: -1.0, op_dist_oh[d]: -1.0}, -1.5, {op_dist_off[d]: 1.0}, use_virgin_pool=True)
        for i in range(D):
            for u in range(4):
                dag.step_accum(
                    off_eq,
                    {x_len_ge[i]: 1.0, raw_d[i + 1][lexer.in_bit_wires[u]]: 1.0},
                    1.5,
                    {x_digs[i]: float(2 ** u)},
                    use_virgin_pool=True,
                )

    # 3. Shift A_PACK across lags 2 .. D+3 onto IS_EQ (final hop unnormalized -> routed in SAME MLP layer!)
    a_pack = [a_valid, W["OP_ADD"], op_sub, W["OP_MUL"], a_neg] + [
        a_bits_loc[i][u] for i in range(D) for u in range(4)
    ]
    a_casc = dag.shift_cascade_gdn(a_pack, lags=op_dist_lags, keep_final_hop_raw=True)

    valid_eq = dag.alloc_wire("VALID_EQ")
    eq_op_add = dag.alloc_wire("EQ_OP_ADD")
    eq_op_sub = dag.alloc_wire("EQ_OP_SUB")
    eq_op_mul = dag.alloc_wire("EQ_OP_MUL")
    a_eq_neg = dag.alloc_wire("A_EQ_NEG")
    a_eq_digs = [dag.alloc_wire(f"A_EQ_DIG_{i}") for i in range(D)]
    a_eq_bits = [[dag.alloc_wire(f"A_EQ_BIT_{i}_{u}") for u in range(4)] for i in range(D)]

    targets: List[Dict[Wire, float]] = [
        {valid_eq: 1.0},
        {eq_op_add: 1.0},
        {eq_op_sub: 1.0},
        {eq_op_mul: 1.0},
        {a_eq_neg: 1.0},
    ] + [{a_eq_bits[i][u]: 1.0, a_eq_digs[i]: float(2 ** u) * 1.01} for i in range(D) for u in range(4)]

    with dag.parallel_block():
        for d in op_dist_lags:
            ref_w, _raw_ws, ready_ws = a_casc[d]
            for src_w, om_t in zip(ready_ws, targets):
                dag.gated_pass({op_dist_off[d]: 1.0}, {src_w: 1.0}, om_t, ref_wire=ref_w, off_suppress=65536.0)

    # 4. Shared Symbolic SSA ALU DAG
    alu = compile_symbolic_alu_dag(
        dag=dag,
        spec=spec,
        a_digs=a_eq_digs,
        b_digs=x_digs,
        a_neg=a_eq_neg,
        b_neg=x_neg,
        op_add=eq_op_add,
        op_sub=eq_op_sub,
        op_mul=eq_op_mul,
        valid_eq=valid_eq,
        not_eq=W["NOT_EQ"],
        a_bits_opt=a_eq_bits,
        emit_ans_bits=True,
    )
    ans_dnz: List[Wire] = alu["ans_dnz"]    # type: ignore[assignment]
    ans_bits: List[List[Wire]] = alu["ans_bits"]  # type: ignore[assignment]
    ans_neg: Wire = alu["ans_neg"]          # type: ignore[assignment]
    mul_ovf: Wire = alu["mul_ovf"]          # type: ignore[assignment]

    # 5. Prefix-continuation validator & differential (+254, -256) tied readout emitter
    veq_clean = dag.alloc_wire("VEQ_CLEAN")
    veq_sp = dag.alloc_wire("VEQ_SP")
    with dag.parallel_block():
        dag.step_accum(off_eq, {valid_eq: 1.0, mul_ovf: -2.0}, 0.5, {veq_clean: 1.0}, use_virgin_pool=True)
        dag.step_accum(
            off_eq, {valid_eq: 1.0, W["EQ_NEEDS_SPACE"]: 1.0, mul_ovf: -2.0}, 1.5, {veq_sp: 1.0}, use_virgin_pool=True
        )
    not_veq_clean = dag.step_gt("not_veq_clean", {}, {veq_clean: -1.0}, -0.5, use_virgin_pool=True)

    em_tags = [veq_clean, veq_sp, W["IS_SPACE"], W["IS_BARE_MINUS"], W["IS_NUM"]]
    max_emit_lag = D + 2  # 8 for D=6
    em_casc = dag.shift_cascade_gdn(em_tags, lags=list(range(1, max_emit_lag + 1)), keep_final_hop_raw=False)
    em_d: Dict[int, Dict[Wire, Wire]] = {0: {t: t for t in em_tags}}
    for lag, (_r, _rw, ready_ws) in em_casc.items():
        em_d[lag] = {t: nw for t, nw in zip(em_tags, ready_ws)}

    def _eq_sig(d_lag: int, sigma: int) -> Dict[Wire, float]:
        if sigma == 1:
            return {em_d[d_lag][veq_sp]: 1.0}
        return {em_d[d_lag][veq_clean]: 1.0, em_d[d_lag][veq_sp]: -2.0}

    cont_specs: List[Tuple[int, str, int, Dict[Wire, float], float]] = [
        (1, "sp_only", 0, {em_d[1][veq_sp]: 1.0, em_d[0][W["IS_SPACE"]]: 1.0}, 1.5)
    ]
    for sigma in (0, 1):
        for n_dig in range(1, D + 1):
            d_lag = sigma + n_dig
            lc = dict(_eq_sig(d_lag, sigma))
            if sigma == 1:
                lc[em_d[d_lag - 1][W["IS_SPACE"]]] = 1.0
            for r in range(n_dig):
                lc[em_d[r][W["IS_NUM"]]] = 1.0
            cont_specs.append((d_lag, "pos", n_dig, lc, d_lag + 0.5))
        for n_dig in range(0, D + 1):
            d_lag = sigma + 1 + n_dig
            lc = dict(_eq_sig(d_lag, sigma))
            if sigma == 1:
                lc[em_d[d_lag - 1][W["IS_SPACE"]]] = 1.0
            lc[em_d[n_dig][W["IS_BARE_MINUS"]]] = 1.0
            for r in range(n_dig):
                lc[em_d[r][W["IS_NUM"]]] = 1.0
            cont_specs.append((d_lag, "neg", n_dig, lc, d_lag + 0.5))

    off_out = {W["NOT_OUT_TOK"]: 1.0}
    pat_w = [dag.alloc_wire(f"em_pat_{p}") for p in range(len(cont_specs))]
    not_pat_w = [dag.alloc_wire(f"em_not_pat_{p}") for p in range(len(cont_specs))]
    with dag.parallel_block():
        for p, (_d, _m, _nd, lc, tau) in enumerate(cont_specs):
            dag.step_accum(off_out, lc, tau, {pat_w[p]: 1.0}, use_virgin_pool=True)
    with dag.parallel_block():
        for p in range(len(cont_specs)):
            dag.step_accum({}, {pat_w[p]: -1.0}, -0.5, {not_pat_w[p]: 1.0}, use_virgin_pool=True)

    # Shift ANS_PACK across lags 1 .. D+2 (final hop kept raw so final emission runs in L_{N-2} -> L_{N-1}!)
    ans_pack = [ans_neg] + list(ans_dnz) + [ans_bits[k][u] for k in range(D + 1) for u in range(4)]
    ans_casc = dag.shift_cascade_gdn(ans_pack, lags=list(range(1, max_emit_lag + 1)), keep_final_hop_raw=True)
    ans_d: Dict[int, Tuple[Wire, List[Wire]]] = {0: (dag.r_one, ans_pack)}
    for lag, (ref_w, _raw_ws, ready_ws) in ans_casc.items():
        ans_d[lag] = (ref_w, ready_ws)

    # Collect disjunctive Stage-1 clauses per output token j in 0..11 (space, minus, '0'..'9')
    or_clauses: List[List[Tuple[Wire, Dict[Wire, float], Dict[Wire, float], float]]] = [[] for _ in range(12)]

    def _emit_minus(off_w: Wire, d_lag: int, extra_zero: Optional[Wire] = None) -> None:
        ref_w, vec = ans_d[d_lag]
        rneg_w = vec[0]
        dnz = vec[1 : D + 2]
        for k_top in range(D + 1):
            lc: Dict[Wire, float] = {rneg_w: 1.0, dnz[k_top]: 1.0}
            for m in range(k_top + 1, D + 1):
                lc[dnz[m]] = -1.0
            if extra_zero is not None:
                lc[extra_zero] = -1.0
            or_clauses[1].append((ref_w, {off_w: 1.0}, lc, 1.5))

    def _emit_digits(off_w: Wire, d_lag: int, req_neg: int, n_dig: int, extra_zero: Optional[Wire] = None) -> None:
        ref_w, vec = ans_d[d_lag]
        rneg_w = vec[0]
        dnz = vec[1 : D + 2]
        bits = [vec[(D + 2) + 4 * k : (D + 2) + 4 * (k + 1)] for k in range(D + 1)]
        for L_len in range(n_dig + 1, D + 2):
            k_pos = L_len - 1 - n_dig
            for v in range(10):
                if L_len == 1 and v == 0 and req_neg == 1:
                    continue
                lc: Dict[Wire, float] = {}
                ones = 0
                if not (L_len == 1 and v == 0 and req_neg == 0):
                    lc[rneg_w] = 1.0 if req_neg == 1 else -1.0
                    ones += req_neg
                if L_len >= 2:
                    lc[dnz[L_len - 1]] = 1.0
                    ones += 1
                for m in range(L_len, D + 1):
                    lc[dnz[m]] = -1.0
                if extra_zero is not None:
                    lc[extra_zero] = -1.0
                for u in range(4):
                    b = (v >> u) & 1
                    lc[bits[k_pos][u]] = 1.0 if b == 1 else -1.0
                    ones += b
                or_clauses[2 + v].append((ref_w, {off_w: 1.0}, lc, ones - 0.5))

    or_clauses[0].append((dag.r_one, {not_veq_clean: 1.0}, {W["EQ_NEEDS_SPACE"]: 1.0}, 0.5))
    _emit_minus(not_veq_clean, 0, extra_zero=W["EQ_NEEDS_SPACE"])
    _emit_digits(not_veq_clean, 0, req_neg=0, n_dig=0, extra_zero=W["EQ_NEEDS_SPACE"])

    for p, (d_lag, mode, n_dig, _lc, _tau) in enumerate(cont_specs):
        off_w = not_pat_w[p]
        if mode == "sp_only":
            _emit_minus(off_w, d_lag)
            _emit_digits(off_w, d_lag, req_neg=0, n_dig=0)
        elif mode == "pos":
            _emit_digits(off_w, d_lag, req_neg=0, n_dig=n_dig)
        else:
            _emit_digits(off_w, d_lag, req_neg=1, n_dig=n_dig)

    for j in range(12):
        dag.add_shared_or_group(
            clauses=or_clauses[j],
            out_lc={lexer.out_pos_wires[j]: 25600.0},
            beta=512.0,
            out_scale=2.0 ** -22,
            ks_step_min=-20,
            ks_step_max=36,
        )


# ---------------------------------------------------------------------------
# Unlabeled RMS Calibration Helper & Unified Public Entry Point
# ---------------------------------------------------------------------------
_DEFAULT_NEUTRAL_PROBES = [
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "In modern computer architecture, cache coherence protocols maintain memory consistency.",
    "Photosynthesis converts light energy into chemical energy stored in carbohydrate molecules.",
    "A symphony orchestra typically includes strings, woodwinds, brass, and percussion sections.",
    "Ocean currents regulate global climate by redistributing heat from equatorial regions.",
    "Plate tectonics explains continental drift, mountain building, and seismic activity.",
    "Thermodynamics governs heat transfer, entropy production, and energy conservation.",
    "Libraries preserve historical manuscripts and provide public access to literature.",
]


@torch.no_grad()
def auto_calibrate_rms_medians(model, tokenizer, probes: Sequence[str] = _DEFAULT_NEUTRAL_PROBES) -> Dict[str, torch.Tensor]:
    """Measure unlabeled layerwise pre-RMSNorm medians on neutral English sentences (<0.5s)."""
    profile = BackboneProfile.from_config(model.config)
    dev = next(model.parameters()).device
    in_vals: List[List[float]] = [[] for _ in range(profile.num_layers)]
    post_vals: List[List[float]] = [[] for _ in range(profile.num_layers)]
    final_vals: List[float] = []

    hooks = []
    for li, layer in enumerate(model.model.layers):
        def _mk_in(idx: int):
            def _fn(_mod, inp, _out):
                x = inp[0].float()
                rms = x.pow(2).mean(dim=-1).sqrt().median().item()
                in_vals[idx].append(rms)
            return _fn

        def _mk_post(idx: int):
            def _fn(_mod, inp, _out):
                x = inp[0].float()
                rms = x.pow(2).mean(dim=-1).sqrt().median().item()
                post_vals[idx].append(rms)
            return _fn

        hooks.append(layer.input_layernorm.register_forward_hook(_mk_in(li)))
        hooks.append(layer.post_attention_layernorm.register_forward_hook(_mk_post(li)))

    def _fn_final(_mod, inp, _out):
        x = inp[0].float()
        final_vals.append(x.pow(2).mean(dim=-1).sqrt().median().item())

    hooks.append(model.model.norm.register_forward_hook(_fn_final))
    try:
        for text in probes:
            ids = tokenizer(text, return_tensors="pt").input_ids.to(dev)
            model(ids)
    finally:
        for h in hooks:
            h.remove()

    in_med = torch.tensor([float(torch.tensor(v).median().item()) for v in in_vals], dtype=torch.float32)
    post_med = torch.tensor([float(torch.tensor(v).median().item()) for v in post_vals], dtype=torch.float32)
    fin_med = torch.tensor(float(torch.tensor(final_vals).median().item()), dtype=torch.float32)

    if profile.routing_kind == "rope_gqa":
        return {"rms_in_med": in_med, "rms_post_med": post_med, "rms_final_med": fin_med}
    return {"in_rms_med": in_med, "post_rms_med": post_med}


@torch.no_grad()
def compile_declarative_arithmetic(
    spec: DeclarativeArithmeticSpec,
    model_config,
    tokenizer,
    calib_medians: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], CompilerReport]:
    """Compile a declarative multi-digit arithmetic specification automatically for any supported backbone.

    Inspects `model_config` and `tokenizer` automatically, allocates all symbolic wires and
    pre-step pools, schedules all routing and Mellin-SwiGLU gates via Sublayer-Tick ASAP
    topological levelization, and returns `(sparse_coo_patch_dict, CompilerReport)`.
    """
    t0 = time.time()
    profile = BackboneProfile.from_config(model_config)
    dag = UnifiedDAGCompiler(spec=spec, profile=profile)
    lexer = AutoNumericLexer.from_tokenizer(tokenizer=tokenizer, dag=dag, spec=spec, profile=profile)

    if profile.routing_kind == "rope_gqa":
        w_lm_builder = _synthesize_conditional_chunk_pipeline(dag=dag, spec=spec, lexer=lexer)
    elif profile.routing_kind == "gated_deltanet":
        _synthesize_uniform_cascade_pipeline(dag=dag, spec=spec, lexer=lexer)
        w_lm_builder = None
    else:
        raise ValueError(f"Unsupported routing_kind: {profile.routing_kind}")

    patch_tensors, report, _ = dag.materialize_circuit(lexer=lexer, w_lm_builder=w_lm_builder)
    for k, v in calib_medians.items():
        patch_tensors[k] = v.detach().cpu().to(torch.float32).contiguous()

    report.compile_sec = round(time.time() - t0, 3)
    return patch_tensors, report
