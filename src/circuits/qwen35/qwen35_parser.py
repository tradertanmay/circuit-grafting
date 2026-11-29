"""9-layer (L0..L8) GatedDeltaNet + Mellin-SwiGLU Parser for Qwen 3.5 4B (strict 1-digit BPE)."""
import os as _os
import sys as _sys
from typing import Callable, Dict, List

if (__package__ or "").startswith("circuit_grafting."):
    from ...primitives.mellin_primitives import MellinSwiGLUBank, PreStepRingPool
    from ...primitives.qwen35_deltanet_shift import GatedDeltaShiftCompiler
    from . import qwen35_wires as qw
else:
    _REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
    for _d in (
        _os.path.join(_REPO_ROOT, "src", "primitives"),
        _os.path.join(_REPO_ROOT, "src", "circuits", "granite"),
        _os.path.dirname(_os.path.abspath(__file__)),
    ):
        if _d not in _sys.path:
            _sys.path.insert(0, _d)
    from mellin_primitives import MellinSwiGLUBank, PreStepRingPool
    from qwen35_deltanet_shift import GatedDeltaShiftCompiler
    import qwen35_wires as qw

RAW_TAGS = [
    qw.IS_NUM, qw.IN_D0, qw.IN_BIT[0], qw.IN_BIT[1], qw.IN_BIT[2], qw.IN_BIT[3],
    qw.OP_ADD, qw.OP_SUB_CAND, qw.OP_MUL,
    qw.MINUS_SPACED, qw.IS_BARE_MINUS, qw.IS_SPACE, qw.BAD_PRE_NUM, qw.BAD_PRE_SMINUS, qw.IS_CHAIN_OP,
]  # 15 wires


def step_gated_qwen(
    li: int,
    gate_off_pure: Dict[int, float],
    ineq: Dict[int, float],
    tau: float,
    out_map: Dict[int, float],
    banks: List[MellinSwiGLUBank],
    pool: PreStepRingPool,
    ref_w: int = qw.R_CIRC,
    beta: float | None = None,
    out_scale: float | None = None,
    ks_step_max: int | None = None,
    ks_step_min: int = -18,
) -> None:
    comb: Dict[int, float] = {ref_w: -tau}
    for k, v in gate_off_pure.items():
        eff_k = qw.R_GATE if k == ref_w else k
        comb[eff_k] = comb.get(eff_k, 0.0) - 1024.0 * v
    for k, v in ineq.items():
        comb[k] = comb.get(k, 0.0) + v
    pw = pool.alloc(li, gate_off_pure, banks)
    banks[li].add_step_stage1(comb, pw, beta=beta, out_scale=out_scale)
    banks[li + 1].add_step_stage2(pw, out_map, ks_step_max=ks_step_max, ks_step_min=ks_step_min)


def compile_qwen35_parser(
    shifts: List[GatedDeltaShiftCompiler],
    banks: List[MellinSwiGLUBank],
    parser_pool: PreStepRingPool,
    next_fr: Callable[[], int],
    next_rv: Callable[[], int],
) -> None:
    S = qw.SCRATCH
    a_bits_loc = [[S[102 + 4 * i + u] for u in range(4)] for i in range(6)]
    op_dist_oh = {d: S[126 + (d - 2)] for d in range(2, 10)}
    x_len_ge = [S[134 + i] for i in range(6)]
    op_dist_off = {d: S[140 + (d - 2)] for d in range(2, 10)}
    x_pos_off = [S[148 + i] for i in range(6)]

    raw_d: Dict[int, Dict[int, int]] = {}
    op_d: Dict[int, Dict[int, int]] = {}

    def _shift_and_norm(li: int, delta: int, src_wires: List[int]) -> tuple[int, List[int], List[int]]:
        fr = next_fr()
        r_ws = [next_rv() for _ in src_wires]
        n_ws = [next_rv() for _ in src_wires]
        shifts[li].add_shift_group(delta, fr, [({sw: 1.0}, {rw: 1.0}) for sw, rw in zip(src_wires, r_ws)])
        for rw, nw in zip(r_ws, n_ws):
            banks[li].add_mellin_pass(fr, {rw: 1.0}, {nw: 1.0})
        return fr, r_ws, n_ws

    # L0: shift RAW_TAGS to d=1..3 + disambiguate OP_SUB & IS_BIN_OP
    for d in (1, 2, 3):
        fr, r_ws, n_ws = _shift_and_norm(0, d, RAW_TAGS)
        raw_d[d] = {tag: nw for tag, nw in zip(RAW_TAGS, n_ws)}
        if d == 1:
            banks[0].add_mgated_pass(
                {qw.NOT_SUB_CAND: 1.0}, fr, {r_ws[0]: 1.0},
                {qw.OP_SUB: 1.0, qw.IS_BIN_OP: 1.0}, off_suppress=65536.0,
            )
    banks[0].add_mellin_pass(qw.R_CIRC, {qw.OP_ADD: 1.0, qw.OP_MUL: 1.0}, {qw.IS_BIN_OP: 1.0})

    # L1: shift [OP_SUB, IS_BIN_OP] -> d=1..3 and raw_d[3] -> d=4..6; L1->L2: NOT_BIN_OP
    src_l1 = [qw.OP_SUB, qw.IS_BIN_OP] + [raw_d[3][t] for t in RAW_TAGS]
    for d in (1, 2, 3):
        _, _, n_ws = _shift_and_norm(1, d, src_l1)
        op_d[d] = {qw.OP_SUB: n_ws[0], qw.IS_BIN_OP: n_ws[1]}
        raw_d[3 + d] = {tag: nw for tag, nw in zip(RAW_TAGS, n_ws[2:])}
    step_gated_qwen(1, {}, {qw.IS_BIN_OP: -1.0}, -0.5, {qw.NOT_BIN_OP: 1.0}, banks, parser_pool)

    # L2: shift op_d[3] -> d=4..6 and raw_d[6] -> d=7..9 (ALL ready at END OF L2!)
    src_l2 = [op_d[3][qw.OP_SUB], op_d[3][qw.IS_BIN_OP]] + [raw_d[6][t] for t in RAW_TAGS]
    for d in (1, 2, 3):
        _, _, n_ws = _shift_and_norm(2, d, src_l2)
        op_d[3 + d] = {qw.OP_SUB: n_ws[0], qw.IS_BIN_OP: n_ws[1]}
        raw_d[6 + d] = {tag: nw for tag, nw in zip(RAW_TAGS, n_ws[2:])}

    # L3 -> L4: Parse Operand A on IS_BIN_OP (ready at END OF L4!)
    off_bop = {qw.NOT_BIN_OP: 1.0}
    for k in range(1, 7):
        digs_ok = {raw_d[m][qw.IS_NUM]: 2.0 for m in range(1, k + 1)}
        c_pos = {**digs_ok, raw_d[k + 1][qw.BAD_PRE_NUM]: -2.0, raw_d[k + 1][qw.IS_SPACE]: -1.0, raw_d[k + 2][qw.IS_CHAIN_OP]: -1.0}
        c_sm = {**digs_ok, raw_d[k + 1][qw.MINUS_SPACED]: 2.0, raw_d[k + 2][qw.BAD_PRE_SMINUS]: -2.0, raw_d[k + 2][qw.IS_SPACE]: -1.0, raw_d[k + 3][qw.IS_CHAIN_OP]: -1.0}
        c_bm = {**digs_ok, raw_d[k + 1][qw.IS_BARE_MINUS]: 2.0, raw_d[k + 2][qw.BAD_PRE_NUM]: -2.0, raw_d[k + 2][qw.IS_SPACE]: -1.0, raw_d[k + 3][qw.IS_CHAIN_OP]: -1.0}
        for base_lc, tau_v, tau_b, v_out in [
            (c_pos, 2.0 * k - 1.5, 2.0 * k + 0.5, {qw.A_VALID: 1.0}),
            (c_sm, 2.0 * k + 0.5, 2.0 * k + 2.5, {qw.A_VALID: 1.0, qw.A_NEG: 1.0}),
            (c_bm, 2.0 * k + 0.5, 2.0 * k + 2.5, {qw.A_VALID: 1.0, qw.A_NEG: 1.0}),
        ]:
            step_gated_qwen(3, off_bop, base_lc, tau_v, v_out, banks, parser_pool, ks_step_min=-15, ks_step_max=18)
            for i in range(k):
                for u in range(4):
                    b_lc = dict(base_lc)
                    b_lc[raw_d[i + 1][qw.IN_BIT[u]]] = b_lc.get(raw_d[i + 1][qw.IN_BIT[u]], 0.0) + 2.0
                    step_gated_qwen(
                        3, off_bop, b_lc, tau_b,
                        {a_bits_loc[i][u]: 1.0, qw.A_DIGS[i]: float(2 ** u)},
                        banks, parser_pool, ks_step_min=-15, ks_step_max=18,
                    )

    # L4 -> L5: Parse Operand B & d_op in 2..9 on IS_EQ (ready at END OF L5!)
    off_eq = {qw.NOT_EQ: 1.0}

    def _add_b_case(pre_lc: Dict[int, float], pre_ones: int, d_op: int, k: int, is_neg: bool) -> None:
        om: Dict[int, float] = {qw.X_VALID: 1.0, op_dist_oh[d_op]: 1.0, **{x_len_ge[i]: 1.0 for i in range(k)}}
        if is_neg:
            om[qw.X_NEG] = 1.0
        if d_op <= 6:
            lc = dict(pre_lc); lc[op_d[d_op][qw.IS_BIN_OP]] = 1.0
            step_gated_qwen(4, off_eq, lc, pre_ones + 0.5, om, banks, parser_pool)
        else:
            lc_am = dict(pre_lc); lc_am[raw_d[d_op][qw.OP_ADD]] = 1.0; lc_am[raw_d[d_op][qw.OP_MUL]] = 1.0
            step_gated_qwen(4, off_eq, lc_am, pre_ones + 0.5, om, banks, parser_pool)
            if d_op + 1 <= 9:
                lc_sub = dict(pre_lc); lc_sub[raw_d[d_op][qw.OP_SUB_CAND]] = 1.0; lc_sub[raw_d[d_op + 1][qw.IS_NUM]] = 1.0
                step_gated_qwen(4, off_eq, lc_sub, pre_ones + 1.5, om, banks, parser_pool)

    for k in range(1, 7):
        d_ok = {raw_d[m][qw.IS_NUM]: 1.0 for m in range(1, k + 1)}
        _add_b_case(d_ok, k, k + 1, k, False)
        _add_b_case({**d_ok, raw_d[k + 1][qw.IS_SPACE]: 1.0}, k + 1, k + 2, k, False)
        _add_b_case({**d_ok, raw_d[k + 1][qw.MINUS_SPACED]: 1.0, raw_d[k + 2][qw.IS_NUM]: -1.0}, k + 1, k + 2, k, True)
        _add_b_case({**d_ok, raw_d[k + 1][qw.IS_BARE_MINUS]: 1.0, raw_d[k + 2][qw.IS_NUM]: -1.0}, k + 1, k + 2, k, True)
        _add_b_case({**d_ok, raw_d[k + 1][qw.IS_BARE_MINUS]: 1.0, raw_d[k + 2][qw.IS_SPACE]: 1.0}, k + 2, k + 3, k, True)

    # L6 -> L7: Pure complements op_dist_off[2..9] & exact binary step-quantized X_DIGS[0..5] (ready at END OF L7!)
    for d in range(2, 10):
        step_gated_qwen(6, {}, {qw.IS_EQ: -1.0, op_dist_oh[d]: -1.0}, -1.5, {op_dist_off[d]: 1.0}, banks, parser_pool)
    for i in range(6):
        for u in range(4):
            step_gated_qwen(
                6, off_eq, {x_len_ge[i]: 1.0, raw_d[i + 1][qw.IN_BIT[u]]: 1.0}, 1.5,
                {qw.X_DIGS[i]: float(2 ** u)}, banks, parser_pool,
            )

    # L5, L6, L8: Shift 29-wire A_PACK across d=2..9 and route via op_dist_off[d] at L8.mlp!
    a_pack = [qw.A_VALID, qw.OP_ADD, qw.OP_SUB, qw.OP_MUL, qw.A_NEG] + [a_bits_loc[i][u] for i in range(6) for u in range(4)]
    a_sh: Dict[int, List[int]] = {}
    for d in (2, 3):
        _, _, a_sh[d] = _shift_and_norm(5, d, a_pack)
    for d in (1, 2, 3):
        _, _, a_sh[3 + d] = _shift_and_norm(6, d, a_sh[3])

    def _route_a(off_w: int, ref_w: int, vec: List[int]) -> None:
        targets: List[Dict[int, float]] = [
            {qw.VALID_EQ: 1.0}, {qw.OP_ADD: 1.0}, {qw.OP_SUB: 1.0}, {qw.OP_MUL: 1.0}, {qw.A_EQ_NEG: 1.0},
        ] + [{qw.A_EQ_BITS[i][u]: 1.0, qw.A_EQ_DIGS[i]: float(2 ** u) * 1.01} for i in range(6) for u in range(4)]
        for src_w, om in zip(vec, targets):
            banks[8].add_mgated_pass({off_w: 1.0}, ref_w, {src_w: 1.0}, om, off_suppress=65536.0)

    for d in range(2, 7):
        _route_a(op_dist_off[d], qw.R_CIRC, a_sh[d])
    for d in (1, 2, 3):
        fr = next_fr()
        r_ws = [next_rv() for _ in a_pack]
        shifts[8].add_shift_group(d, fr, [({sw: 1.0}, {rw: 1.0}) for sw, rw in zip(a_sh[6], r_ws)])
        _route_a(op_dist_off[6 + d], fr, r_ws)
