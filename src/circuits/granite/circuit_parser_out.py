"""100% BF16 complement-pure Parser (L0..L10) and Outputter (L31..L39 + lm_head) compiler."""
import os as _os
import sys as _sys
from typing import Dict, List
import torch

if (__package__ or "").startswith("circuit_grafting."):
    from ...primitives.mellin_primitives import GQAAttnCompiler, MellinSwiGLUBank, PreStepRingPool
    from .granite_token_map import TokenSpec
    from . import circuit_wires as cw
else:
    _REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
    for _d in (_os.path.join(_REPO_ROOT, "src", "primitives"), _os.path.dirname(_os.path.abspath(__file__))):
        if _d not in _sys.path:
            _sys.path.insert(0, _d)
    from mellin_primitives import GQAAttnCompiler, MellinSwiGLUBank, PreStepRingPool
    from granite_token_map import TokenSpec
    import circuit_wires as cw


def _step_gated(
    li: int,
    gate_wire_lc: Dict[int, float],
    gate_off_pure: Dict[int, float],
    ineq: Dict[int, float],
    tau: float,
    out_map: Dict[int, float],
    banks: List[MellinSwiGLUBank],
    pool: PreStepRingPool,
    beta: float | None = None,
    out_scale: float | None = None,
    ks_step_max: int | None = None,
    ks_step_min: int = -18,
) -> None:
    """2-layer Mellin step gated by pure 0.000000 complement gate_off_pure (zero +512/-512 BF16 cancellation!)."""
    comb: Dict[int, float] = {cw.R_CIRC: -tau}
    for k, v in gate_off_pure.items():
        eff_k = cw.R_GATE if k == cw.R_CIRC else k
        comb[eff_k] = comb.get(eff_k, 0.0) - 1024.0 * v
    for k, v in ineq.items():
        comb[k] = comb.get(k, 0.0) + v
    pw = pool.alloc(li, gate_off_pure, banks)
    banks[li].add_step_stage1(comb, pw, beta=beta, out_scale=out_scale)
    banks[li + 1].add_step_stage2(pw, out_map, ks_step_max=ks_step_max, ks_step_min=ks_step_min)


def compile_parser_layers(
    attns: List[GQAAttnCompiler],
    banks: List[MellinSwiGLUBank],
    pool_all: PreStepRingPool,
    pool_binop: PreStepRingPool,
    pool_eq: PreStepRingPool,
) -> None:
    S = cw.SCRATCH
    FR = cw.FR_WIRES
    RV = cw.RAW_FETCH
    fr_cur = [0]
    rv_cur = [0]

    def next_fr() -> int:
        w = FR[fr_cur[0]]
        fr_cur[0] += 1
        return w

    def next_rv() -> int:
        w = RV[rv_cur[0]]
        rv_cur[0] += 1
        return w

    u_lc = {cw.OP_SUB_CAND: 1.0, cw.OP_SUB: -1.0}
    anch_lc = {cw.IS_BIN_OP: 1.0, cw.IS_EQ: 1.0}
    off_u_pure = {cw.NOT_SUB_CAND: 1.0, cw.OP_SUB: 1.0}  # 0.000000 on U==1, >=1.0 elsewhere!

    # --- L0: OP_SUB, IS_BIN_OP, and chained-space blocking ---
    f0, f1 = next_fr(), next_fr()
    attns[0].add_kv_group(0, {cw.IS_NUM: 1.0}, [{cw.IS_NUM: 1.0}], [({cw.OP_SUB_CAND: 1.0}, 1, [{f0: 1.0}])])
    attns[0].add_kv_group(1, {cw.IS_CHAIN_OP: 1.0}, [{cw.IS_CHAIN_OP: 1.0}], [({cw.IS_SPACE: 1.0}, 1, [{f1: 1.0}])])
    banks[0].add_mgated_pass({cw.NOT_SUB_CAND: 1.0}, f0, {f0: 1.0}, {cw.OP_SUB: 1.0, cw.IS_BIN_OP: 1.0}, off_suppress=65536.0, ks_pass_max=14)
    banks[0].add_mellin_pass(cw.R_CIRC, {cw.OP_ADD: 1.0, cw.OP_MUL: 1.0}, {cw.IS_BIN_OP: 1.0})
    banks[0].add_mgated_pass({cw.NOT_SPACE: 1.0}, f1, {f1: 1.0}, {cw.BAD_PRE_NUM: 1.0, cw.BAD_PRE_SMINUS: 1.0}, off_suppress=65536.0, ks_pass_max=14)

    # --- L1: SPACE_AFTER_BINOP, NUM_AFTER_BINOP, w_u_*, NLEN[1..6] & IS_NUM_7 + Stage 1 NOT_BIN_OP/NOT_ANCHOR ---
    w_u_op, w_u_bn, w_u_bsm, w_u_op2, w_u_sp1 = S[85], S[86], S[87], S[88], S[89]
    f_sp, f_uo, f_uo2, f_no, f_ur, f_usp1 = [next_fr() for _ in range(6)]
    f_ubn, f_ubsm = next_rv(), next_rv()
    attns[1].add_kv_group(
        0, {cw.IS_BIN_OP: 1.0}, [{cw.IS_BIN_OP: 1.0}],
        [
            ({cw.IS_SPACE: 1.0}, 1, [{f_sp: 1.0}]),
            (u_lc, 1, [{f_uo: 1.0}]),
            (u_lc, 2, [{f_uo2: 1.0}]),
            ({cw.IS_NUM: 1.0}, 1, [{f_no: 1.0}]),
        ],
    )
    not_u_src = {cw.R_CIRC: 1.0, cw.OP_SUB_CAND: -1.0, cw.OP_SUB: 1.0}
    attns[1].add_kv_group(
        1, not_u_src,
        [not_u_src, {cw.BAD_PRE_NUM: 1.0, cw.OP_SUB_CAND: -1.0, cw.OP_SUB: 1.0}, {cw.BAD_PRE_SMINUS: 1.0, cw.OP_SUB_CAND: -1.0, cw.OP_SUB: 1.0}],
        [(u_lc, 1, [{f_ur: 1.0}, {f_ubn: 1.0}, {f_ubsm: 1.0}])],
    )
    attns[1].add_kv_group(
        4, {cw.IS_SPACE: 1.0}, [{cw.IS_SPACE: 1.0}],
        [(u_lc, 1, [{f_usp1: 1.0}])],
    )
    banks[1].add_mgated_pass({cw.NOT_SPACE: 1.0}, f_sp, {f_sp: 1.0}, {cw.SPACE_AFTER_BINOP: 1.0}, off_suppress=65536.0, ks_pass_max=14)
    banks[1].add_mgated_pass({cw.NOT_NUM: 1.0}, f_no, {f_no: 1.0}, {cw.NUM_AFTER_BINOP: 1.0}, off_suppress=65536.0, ks_pass_max=14)
    banks[1].add_mgated_pass(off_u_pure, f_uo, {f_uo: 1.0}, {w_u_op: 1.0}, off_suppress=65536.0, ks_pass_max=14)
    banks[1].add_mgated_pass(off_u_pure, f_uo2, {f_uo2: 1.0}, {w_u_op2: 1.0}, off_suppress=65536.0, ks_pass_max=14)
    banks[1].add_mgated_pass(off_u_pure, f_usp1, {f_usp1: 1.0}, {w_u_sp1: 1.0}, off_suppress=65536.0, ks_pass_max=14)
    banks[1].add_mgated_pass(off_u_pure, f_ur, {f_ubn: 1.0}, {w_u_bn: 1.0}, off_suppress=65536.0, ks_pass_max=14)
    banks[1].add_mgated_pass(off_u_pure, f_ur, {f_ubsm: 1.0}, {w_u_bsm: 1.0}, off_suppress=65536.0, ks_pass_max=14)

    # L1 KV2..3: Fetch (IS_NUM, NUM_LEN) for d0 = 1..7 onto IS_ANCHOR (gated by {IS_NUM: 1.0} == 0.000000 on anchors!)
    nlen_w = [S[i] for i in range(6)]
    isnum7_w = S[6]
    f_nr = [next_fr() for _ in range(7)]
    f_nl = [next_rv() for _ in range(7)]
    attns[1].add_kv_group(
        2, {cw.IS_NUM: 1.0}, [{cw.IS_NUM: 1.0}, {cw.NUM_LEN: 1.0}],
        [(anch_lc, d, [{f_nr[d - 1]: 1.0}, {f_nl[d - 1]: 1.0}]) for d in range(1, 6)],
    )
    attns[1].add_kv_group(
        3, {cw.IS_NUM: 1.0}, [{cw.IS_NUM: 1.0}, {cw.NUM_LEN: 1.0}],
        [(anch_lc, d, [{f_nr[d - 1]: 1.0}, {f_nl[d - 1]: 1.0}]) for d in range(6, 8)],
    )
    for i in range(6):
        banks[1].add_mgated_pass({cw.IS_NUM: 1.0}, f_nr[i], {f_nl[i]: 1.0}, {nlen_w[i]: 1.0}, off_suppress=65536.0, ks_pass_max=14)
    banks[1].add_mgated_pass({cw.IS_NUM: 1.0}, f_nr[6], {f_nr[6]: 1.0}, {isnum7_w: 1.0}, off_suppress=65536.0, ks_pass_max=14)

    # L1 -> L2: Compute exact 0.000000 complement wires NOT_BIN_OP & NOT_ANCHOR
    pw_nbo = pool_all.alloc(1, {}, banks)
    banks[1].add_step_stage1({cw.R_CIRC: 0.5, cw.IS_BIN_OP: -1.0}, pw_nbo)
    banks[2].add_step_stage2(pw_nbo, {cw.NOT_BIN_OP: 1.0})

    pw_nan = pool_all.alloc(1, {}, banks)
    banks[1].add_step_stage1({cw.R_CIRC: 0.5, cw.IS_BIN_OP: -1.0, cw.IS_EQ: -1.0}, pw_nan)
    banks[2].add_step_stage2(pw_nan, {cw.NOT_ANCHOR: 1.0})

    _compile_parser_l2_l10(
        attns, banks, pool_all, next_fr, next_rv, nlen_w, isnum7_w,
        w_u_op, w_u_bn, w_u_bsm, w_u_op2, w_u_sp1,
    )


def _compile_parser_l2_l10(
    attns: List[GQAAttnCompiler],
    banks: List[MellinSwiGLUBank],
    pool_all: PreStepRingPool,
    next_fr,
    next_rv,
    nlen_w: List[int],
    isnum7_w: int,
    w_u_op: int,
    w_u_bn: int,
    w_u_bsm: int,
    w_u_op2: int,
    w_u_sp1: int,
) -> None:
    S = cw.SCRATCH
    u_lc = {cw.OP_SUB_CAND: 1.0, cw.OP_SUB: -1.0}
    anch_lc = {cw.IS_BIN_OP: 1.0, cw.IS_EQ: 1.0}
    off_u_pure = {cw.NOT_SUB_CAND: 1.0, cw.OP_SUB: 1.0}
    off_anch = {cw.NOT_ANCHOR: 1.0}
    off_bop = {cw.NOT_BIN_OP: 1.0}
    off_eq = {cw.NOT_EQ: 1.0}

    # --- L2 -> L3: IS_UMINUS (widened for t=0 RMS growth!), B_CODE_3, and IS_LEN[0..5][0..2] ---
    _step_gated(2, u_lc, off_u_pure, {cw.MINUS_SPACED: 1.0, w_u_op: -1.0, w_u_bsm: -1.0}, 0.5, {cw.IS_UMINUS: 1.0}, banks, pool_all, beta=64.0, out_scale=2.5e-7, ks_step_max=26)
    _step_gated(2, u_lc, off_u_pure, {cw.MINUS_SPACED: -1.0, w_u_op: -1.0, w_u_bn: -1.0}, -0.5, {cw.IS_UMINUS: 1.0}, banks, pool_all, beta=64.0, out_scale=2.5e-7, ks_step_max=26)
    _step_gated(2, u_lc, off_u_pure, {cw.MINUS_SPACED: -1.0, w_u_sp1: 1.0, w_u_op2: 1.0}, 1.5, {cw.B_CODE_3: 1.0}, banks, pool_all, beta=64.0, out_scale=2.5e-7, ks_step_max=26)

    islen_w = [[S[49 + 3 * i + j] for j in range(3)] for i in range(6)]
    for i in range(6):
        _step_gated(2, anch_lc, off_anch, {nlen_w[i]: 1.0}, 0.5, {islen_w[i][0]: 1.0}, banks, pool_all)
        _step_gated(2, anch_lc, off_anch, {nlen_w[i]: 1.0}, 1.5, {islen_w[i][0]: -1.0, islen_w[i][1]: 1.0}, banks, pool_all)
        _step_gated(2, anch_lc, off_anch, {nlen_w[i]: 1.0}, 2.5, {islen_w[i][1]: -1.0, islen_w[i][2]: 1.0}, banks, pool_all)

    # --- L3: DIG_FETCH + NUM_AFTER_BINOP (d0 = 1..6) onto anchors; clear nlen_w & temp u wires ---
    nabo_w = [S[7 + i] for i in range(6)]
    digf_w = [[S[67 + 3 * i + j] for j in range(3)] for i in range(6)]
    f_dr = [next_fr() for _ in range(6)]
    rv_d = [[next_rv() for _ in range(4)] for _ in range(6)]
    pay_d = [{cw.IS_NUM: 1.0}, {cw.IN_D0: 1.0}, {cw.IN_D1: 1.0}, {cw.IN_D2: 1.0}, {cw.NUM_AFTER_BINOP: 1.0}]
    attns[3].add_kv_group(0, {cw.IS_NUM: 1.0}, pay_d, [(anch_lc, d + 1, [{f_dr[d]: 1.0}] + [{rv_d[d][j]: 1.0} for j in range(4)]) for d in range(5)])
    attns[3].add_kv_group(1, {cw.IS_NUM: 1.0}, pay_d, [(anch_lc, 6, [{f_dr[5]: 1.0}] + [{rv_d[5][j]: 1.0} for j in range(4)])])
    for d in range(6):
        for j in range(3):
            banks[3].add_mgated_pass(off_anch, f_dr[d], {rv_d[d][j]: 1.0}, {digf_w[d][j]: 1.0}, off_suppress=65536.0, ks_pass_max=14)
        banks[3].add_mgated_pass(off_anch, f_dr[d], {rv_d[d][3]: 1.0}, {nabo_w[d]: 1.0}, off_suppress=65536.0, ks_pass_max=14)
    for w in nlen_w:
        banks[3].add_mgated_pass(off_anch, cw.R_CIRC, {w: -1.0}, {w: 1.0})
    for w in (w_u_bn, w_u_bsm, w_u_op2, w_u_sp1):
        banks[3].add_mgated_pass(off_u_pure, cw.R_CIRC, {w: -1.0}, {w: 1.0})

    # --- L4: Fetch A boundary (d0 = 2..7) onto IS_BIN_OP & B boundary (d0 = 2..7) onto IS_EQ ---
    abad_w = [S[13 + i] for i in range(6)]
    aumin_w = [S[19 + i] for i in range(6)]
    bc1_w = [S[25 + i] for i in range(6)]
    bc2_w = [S[31 + i] for i in range(6)]
    bc3_w = [S[37 + i] for i in range(6)]
    bumin_w = [S[43 + i] for i in range(6)]
    f_ar = [next_fr() for _ in range(6)]
    f_br = [next_fr() for _ in range(6)]
    rv_a = [[next_rv() for _ in range(2)] for _ in range(6)]
    rv_b = [[next_rv() for _ in range(4)] for _ in range(6)]
    pay_a = [{cw.NOT_BIN_OP: 1.0}, {cw.BAD_PRE_NUM: 1.0, cw.IS_UMINUS: -1.0}, {cw.IS_UMINUS: 1.0}]
    pay_b = [{cw.NOT_EQ: 1.0}, {cw.IS_BIN_OP: 1.0}, {cw.SPACE_AFTER_BINOP: 1.0, w_u_op: 1.0}, {cw.B_CODE_3: 1.0}, {w_u_op: 1.0, cw.B_CODE_3: 1.0}]
    attns[4].add_kv_group(0, {cw.NOT_BIN_OP: 1.0}, pay_a, [({cw.IS_BIN_OP: 1.0}, d + 2, [{f_ar[d]: 1.0}, {rv_a[d][0]: 1.0}, {rv_a[d][1]: 1.0}]) for d in range(5)])
    attns[4].add_kv_group(1, {cw.NOT_BIN_OP: 1.0}, pay_a, [({cw.IS_BIN_OP: 1.0}, 7, [{f_ar[5]: 1.0}, {rv_a[5][0]: 1.0}, {rv_a[5][1]: 1.0}])])
    attns[4].add_kv_group(2, {cw.NOT_EQ: 1.0}, pay_b, [({cw.IS_EQ: 1.0}, d + 2, [{f_br[d]: 1.0}] + [{rv_b[d][j]: 1.0} for j in range(4)]) for d in range(5)])
    attns[4].add_kv_group(3, {cw.NOT_EQ: 1.0}, pay_b, [({cw.IS_EQ: 1.0}, 7, [{f_br[5]: 1.0}] + [{rv_b[5][j]: 1.0} for j in range(4)])])
    for d in range(6):
        banks[4].add_mgated_pass(off_bop, f_ar[d], {rv_a[d][0]: 1.0}, {abad_w[d]: 1.0}, off_suppress=65536.0, ks_pass_max=14)
        banks[4].add_mgated_pass(off_bop, f_ar[d], {rv_a[d][1]: 1.0}, {aumin_w[d]: 1.0}, off_suppress=65536.0, ks_pass_max=14)
        banks[4].add_mgated_pass(off_eq, f_br[d], {rv_b[d][0]: 1.0}, {bc1_w[d]: 1.0}, off_suppress=65536.0, ks_pass_max=14)
        banks[4].add_mgated_pass(off_eq, f_br[d], {rv_b[d][1]: 1.0}, {bc2_w[d]: 1.0}, off_suppress=65536.0, ks_pass_max=14)
        banks[4].add_mgated_pass(off_eq, f_br[d], {rv_b[d][2]: 1.0}, {bc3_w[d]: 1.0}, off_suppress=65536.0, ks_pass_max=14)
        banks[4].add_mgated_pass(off_eq, f_br[d], {rv_b[d][3]: 1.0}, {bumin_w[d]: 1.0}, off_suppress=65536.0, ks_pass_max=14)
    banks[4].add_mgated_pass(off_u_pure, cw.R_CIRC, {w_u_op: -1.0}, {w_u_op: 1.0})

    _compile_parser_l5_l10(
        attns, banks, pool_all, next_fr, next_rv, isnum7_w, nabo_w, islen_w, digf_w,
        abad_w, aumin_w, bc1_w, bc2_w, bc3_w, bumin_w,
    )


def _compile_parser_l5_l10(
    attns: List[GQAAttnCompiler],
    banks: List[MellinSwiGLUBank],
    pool_all: PreStepRingPool,
    next_fr,
    next_rv,
    isnum7_w: int,
    nabo_w: List[int],
    islen_w: List[List[int]],
    digf_w: List[List[int]],
    abad_w: List[int],
    aumin_w: List[int],
    bc1_w: List[int],
    bc2_w: List[int],
    bc3_w: List[int],
    bumin_w: List[int],
) -> None:
    S = cw.SCRATCH
    off_anch = {cw.NOT_ANCHOR: 1.0}
    off_bop = {cw.NOT_BIN_OP: 1.0}
    off_eq = {cw.NOT_EQ: 1.0}

    # --- L5 -> L6: Match all 51 integer BPE length compositions (factored into 14 (d_idx, p_start) pairs + k_oh[6]) ---
    pats = cw.enumerate_num_length_patterns(6, 3)
    route_pairs = sorted({(i, sum(pat[:i])) for pat in pats for i in range(len(pat))})
    assert len(route_pairs) == 14
    pair_to_idx = {p: idx for idx, p in enumerate(route_pairs)}

    route_on = [S[85 + r] for r in range(14)]
    k_oh_w = [S[99 + k] for k in range(6)]
    a_val_tmp = S[105]
    a_neg_tmp = S[106]
    op_dist_oh = [S[107 + i] for i in range(8)]
    route_off_a = [S[115 + r] for r in range(14)]
    route_off_b = [S[129 + r] for r in range(14)]
    not_bval = S[143]

    for pat in pats:
        k = len(pat)
        base_lc = {islen_w[i][pat[i] - 1]: 1.0 for i in range(k)}
        r_outs = {route_on[pair_to_idx[(i, sum(pat[:i]))]]: 1.0 for i in range(k)}
        r_outs[k_oh_w[k - 1]] = 1.0

        ineq_a = dict(base_lc)
        ineq_a[abad_w[k - 1]] = -1.0
        ineq_a[nabo_w[k - 1]] = -1.0
        if k == 6:
            ineq_a[isnum7_w] = -1.0
        out_a = dict(r_outs)
        out_a[a_val_tmp] = 1.0
        _step_gated(5, {cw.IS_BIN_OP: 1.0}, off_bop, ineq_a, k - 0.5, out_a, banks, pool_all)

        ineq_b = dict(base_lc)
        ineq_b[bc1_w[k - 1]] = 1.0
        ineq_b[bc2_w[k - 1]] = 1.0
        ineq_b[bc3_w[k - 1]] = 1.0
        if k == 6:
            ineq_b[isnum7_w] = -1.0
        out_b = dict(r_outs)
        out_b[cw.X_VALID] = 1.0
        _step_gated(5, {cw.IS_EQ: 1.0}, off_eq, ineq_b, k + 0.5, out_b, banks, pool_all)

    for w in [isnum7_w] + nabo_w + abad_w + [w for row in islen_w for w in row]:
        banks[6].add_mgated_pass(off_anch, cw.R_CIRC, {w: -1.0}, {w: 1.0})

    # --- L7 -> L8: Sign flags, op_dist_oh[0..7], not_bval, and pure 0.000000 route_off_a / route_off_b ---
    for k_idx in range(6):
        _step_gated(7, {cw.IS_BIN_OP: 1.0}, off_bop, {k_oh_w[k_idx]: 1.0, aumin_w[k_idx]: 1.0}, 1.5, {a_neg_tmp: 1.0}, banks, pool_all)
        _step_gated(7, {cw.IS_EQ: 1.0}, off_eq, {k_oh_w[k_idx]: 1.0, bumin_w[k_idx]: 1.0}, 1.5, {cw.X_NEG: 1.0}, banks, pool_all)
        _step_gated(7, {cw.IS_EQ: 1.0}, off_eq, {k_oh_w[k_idx]: 1.0, bc1_w[k_idx]: 1.0}, 1.5, {op_dist_oh[k_idx]: 1.0}, banks, pool_all)
        _step_gated(7, {cw.IS_EQ: 1.0}, off_eq, {k_oh_w[k_idx]: 1.0, bc2_w[k_idx]: 1.0}, 1.5, {op_dist_oh[k_idx + 1]: 1.0}, banks, pool_all)
        _step_gated(7, {cw.IS_EQ: 1.0}, off_eq, {k_oh_w[k_idx]: 1.0, bc3_w[k_idx]: 1.0}, 1.5, {op_dist_oh[k_idx + 2]: 1.0}, banks, pool_all)

    pw_nbv = pool_all.alloc(7, {}, banks)
    banks[7].add_step_stage1({cw.R_CIRC: 0.5, cw.X_VALID: -1.0}, pw_nbv)
    banks[8].add_step_stage2(pw_nbv, {not_bval: 1.0})

    for r in range(14):
        pw_ra = pool_all.alloc(7, {}, banks)
        banks[7].add_step_stage1({cw.R_CIRC: 1.5, cw.IS_BIN_OP: -1.0, route_on[r]: -1.0}, pw_ra)
        banks[8].add_step_stage2(pw_ra, {route_off_a[r]: 1.0})
        pw_rb = pool_all.alloc(7, {}, banks)
        banks[7].add_step_stage1({cw.R_CIRC: 1.5, cw.IS_EQ: -1.0, route_on[r]: -1.0}, pw_rb)
        banks[8].add_step_stage2(pw_rb, {route_off_b[r]: 1.0})

    for w in aumin_w + bc1_w + bc2_w + bc3_w + bumin_w + route_on + k_oh_w:
        banks[8].add_mgated_pass(off_anch, cw.R_CIRC, {w: -1.0}, {w: 1.0})

    # --- L9: Route digits -> a_digs_tmp[0..5] & X_DIGS[0..5]; fetch (a_val_tmp, OP_*, a_neg_tmp) onto IS_EQ ---
    a_digs_tmp = [S[m] for m in range(6)]
    for r, (d_idx, p_start) in enumerate(route_pairs):
        for j in range(3):
            if p_start + j < 6:
                banks[9].add_mgated_pass({route_off_a[r]: 1.0, cw.NOT_BIN_OP: 1.0}, cw.R_CIRC, {digf_w[d_idx][j]: 1.0}, {a_digs_tmp[p_start + j]: 1.0})
                banks[9].add_mgated_pass({route_off_b[r]: 1.0, cw.NOT_EQ: 1.0}, cw.R_CIRC, {digf_w[d_idx][j]: 1.0}, {cw.X_DIGS[p_start + j]: 1.0})
    for w in [w for row in digf_w for w in row]:
        banks[9].add_mgated_pass(off_anch, cw.R_CIRC, {w: -1.0}, {w: 1.0})
    for w in route_off_a + route_off_b:
        banks[9].add_mellin_pass(cw.R_CIRC, {w: -1.0}, {w: 1.0})

    f_op1 = [next_fr() for _ in range(8)]
    rv_op1 = [[next_rv() for _ in range(4)] for _ in range(8)]
    pay_op1 = [{a_val_tmp: 1.0}, {cw.OP_ADD: 1.0}, {cw.OP_SUB: 1.0}, {cw.OP_MUL: 1.0}, {a_neg_tmp: 1.0}]
    attns[9].add_kv_group(0, {a_val_tmp: 1.0}, pay_op1, [({op_dist_oh[i]: 1.0}, i + 2, [{f_op1[i]: 1.0}] + [{rv_op1[i][j]: 1.0} for j in range(4)]) for i in range(5)])
    attns[9].add_kv_group(1, {a_val_tmp: 1.0}, pay_op1, [({op_dist_oh[i]: 1.0}, i + 2, [{f_op1[i]: 1.0}] + [{rv_op1[i][j]: 1.0} for j in range(4)]) for i in range(5, 8)])
    off_nbv_eq = {not_bval: 1.0, cw.NOT_EQ: 1.0}
    for i in range(8):
        banks[9].add_mgated_pass(off_nbv_eq, f_op1[i], {f_op1[i]: 1.0}, {cw.VALID_EQ: 1.0}, off_suppress=65536.0, ks_pass_max=14)
        for j, dst in enumerate((cw.OP_ADD, cw.OP_SUB, cw.OP_MUL, cw.A_EQ_NEG)):
            banks[9].add_mgated_pass(off_nbv_eq, f_op1[i], {rv_op1[i][j]: 1.0}, {dst: 1.0}, off_suppress=65536.0, ks_pass_max=14)

    # --- L10: Fetch a_digs_tmp[0..5] onto IS_EQ -> A_EQ_DIGS[0..5]; compute NOT_VEQ (L10 -> L11) ---
    f_op2 = [next_fr() for _ in range(8)]
    rv_op2 = [[next_rv() for _ in range(6)] for _ in range(8)]
    pay_op2 = [{a_val_tmp: 1.0}] + [{a_digs_tmp[m]: 1.0} for m in range(6)]
    attns[10].add_kv_group(0, {a_val_tmp: 1.0}, pay_op2, [({op_dist_oh[i]: 1.0}, i + 2, [{f_op2[i]: 1.0}] + [{rv_op2[i][m]: 1.0} for m in range(6)]) for i in range(5)])
    attns[10].add_kv_group(1, {a_val_tmp: 1.0}, pay_op2, [({op_dist_oh[i]: 1.0}, i + 2, [{f_op2[i]: 1.0}] + [{rv_op2[i][m]: 1.0} for m in range(6)]) for i in range(5, 8)])
    for i in range(8):
        for m in range(6):
            banks[10].add_mgated_pass(off_nbv_eq, f_op2[i], {rv_op2[i][m]: 1.0}, {cw.A_EQ_DIGS[m]: 1.0}, off_suppress=65536.0, ks_pass_max=14)
    for w in a_digs_tmp + [a_val_tmp, a_neg_tmp]:
        banks[10].add_mgated_pass(off_bop, cw.R_CIRC, {w: -1.0}, {w: 1.0})
    for w in op_dist_oh:
        banks[10].add_mgated_pass(off_eq, cw.R_CIRC, {w: -1.0}, {w: 1.0})
    banks[10].add_mellin_pass(cw.R_CIRC, {not_bval: -1.0}, {not_bval: 1.0})

    pw_nveq = cw.OUT_POOL_WIRES[-1]
    banks[10].add_step_stage1({cw.R_CIRC: 0.5, cw.VALID_EQ: -1.0}, pw_nveq, beta=8192.0, out_scale=2.0 ** -30)
    banks[11].add_step_stage2(pw_nveq, {cw.NOT_VEQ: 1.0}, ks_step_max=48, ks_step_min=-24)

    # --- L21..L24: Pure complement out-of-envelope multiplication guard (cw.MUL_OVF = 0x0000 in-range, >=1.0 if deg(A)+deg(B)>=6) ---
    anz_w = [S[100 + i] for i in range(5)]
    bnz_w = [S[105 + j] for j in range(5)]
    for i in range(5):
        _step_gated(21, {cw.VALID_EQ: 1.0}, {cw.NOT_VEQ: 1.0}, {cw.A_EQ_DIGS[i + 1]: 1.0}, 0.5, {anz_w[i]: 1.0}, banks, pool_all)
        _step_gated(21, {cw.VALID_EQ: 1.0}, {cw.NOT_VEQ: 1.0}, {cw.X_DIGS[i + 1]: 1.0}, 0.5, {bnz_w[i]: 1.0}, banks, pool_all)
    for i in range(1, 6):
        for j in range(1, 6):
            if i + j >= 6:
                _step_gated(23, {cw.VALID_EQ: 1.0}, {cw.NOT_VEQ: 1.0}, {cw.OP_MUL: 1.0, anz_w[i - 1]: 1.0, bnz_w[j - 1]: 1.0}, 2.5, {cw.MUL_OVF: 1.0}, banks, pool_all)
    for w in anz_w + bnz_w:
        banks[24].add_mgated_pass({cw.NOT_VEQ: 1.0}, cw.R_CIRC, {w: -1.0}, {w: 1.0})


def compile_outputter_layers(
    attns: List[GQAAttnCompiler],
    banks: List[MellinSwiGLUBank],
    pool_all: PreStepRingPool,
    pool_out: PreStepRingPool,
) -> None:
    """Compile BF16-exact autoregressive multi-token emitter & auto-disengage into L30..L39 (100% virgin OUT_SCRATCH & pool_out)."""
    OS = cw.OUT_SCRATCH
    FR = cw.FR_WIRES
    RV = cw.OUT_RAW_FETCH
    fr_cur = [55]

    def next_fr() -> int:
        w = FR[fr_cur[0]]
        fr_cur[0] += 1
        return w

    off_out = {cw.NOT_OUT_TOK: 1.0}
    off_veq = {cw.NOT_EQ: 1.0, cw.NOT_VEQ: 1.0, cw.MUL_OVF: 1.0}

    def _step_out(li: int, gw: Dict[int, float], go: Dict[int, float], ineq: Dict[int, float], tau: float, om: Dict[int, float]):
        _step_gated(li, gw, go, ineq, tau, om, banks, pool_out, beta=8192.0, out_scale=2.0 ** -30, ks_step_max=48, ks_step_min=-24)

    # --- L30: Fetch (VALID_EQ, MUL_OVF) (d0 = 1..8) and NOT_OUT_TOK (d0 = 1..7) onto IS_OUT_TOK ---
    veq_d = [OS[0 + i] for i in range(8)]
    ovf_d = [OS[50 + i] for i in range(8)]
    bad_d = [OS[8 + i] for i in range(7)]
    f_veq = [next_fr() for _ in range(8)]
    rv_ovf = [RV[93 + i] for i in range(8)]
    f_bad = [next_fr() for _ in range(7)]

    attns[30].add_kv_group(0, {cw.VALID_EQ: 1.0}, [{cw.VALID_EQ: 1.0}, {cw.MUL_OVF: 1.0}], [({cw.IS_OUT_TOK: 1.0}, d + 1, [{f_veq[d]: 1.0}, {rv_ovf[d]: 1.0}]) for d in range(5)])
    attns[30].add_kv_group(1, {cw.VALID_EQ: 1.0}, [{cw.VALID_EQ: 1.0}, {cw.MUL_OVF: 1.0}], [({cw.IS_OUT_TOK: 1.0}, d + 1, [{f_veq[d]: 1.0}, {rv_ovf[d]: 1.0}]) for d in range(5, 8)])
    attns[30].add_kv_group(2, {cw.NOT_OUT_TOK: 1.0}, [{cw.NOT_OUT_TOK: 1.0}], [({cw.IS_OUT_TOK: 1.0}, d + 1, [{f_bad[d]: 1.0}]) for d in range(5)])
    attns[30].add_kv_group(3, {cw.NOT_OUT_TOK: 1.0}, [{cw.NOT_OUT_TOK: 1.0}], [({cw.IS_OUT_TOK: 1.0}, d + 1, [{f_bad[d]: 1.0}]) for d in range(5, 7)])

    for d in range(8):
        banks[30].add_mgated_pass(off_out, f_veq[d], {f_veq[d]: 1.0}, {veq_d[d]: 1.0}, off_suppress=2097152.0, ks_pass_max=24)
        banks[30].add_mgated_pass(off_out, f_veq[d], {rv_ovf[d]: 1.0}, {ovf_d[d]: 1.0}, off_suppress=2097152.0, ks_pass_max=24)
    for d in range(7):
        banks[30].add_mgated_pass(off_out, f_bad[d], {f_bad[d]: 1.0}, {bad_d[d]: 1.0}, off_suppress=2097152.0, ks_pass_max=24)

    # --- L31 -> L32: Unique nearest VALID_EQ distance deq_oh[0..7], has_deq, and deq_gt[0..6] ---
    deq_oh = [OS[15 + i] for i in range(8)]
    has_deq = OS[23]
    deq_gt = [OS[24 + m] for m in range(7)]
    not_has_deq = OS[31]
    not_deq_gt = [OS[32 + m] for m in range(7)]
    not_deq_oh = [OS[42 + i] for i in range(8)]

    for idx in range(8):
        ineq: Dict[int, float] = {veq_d[idx]: 1.0, ovf_d[idx]: -2.0}
        if idx >= 1:
            ineq[cw.IS_SPACE] = -1.0
            for m in range(idx):
                ineq[bad_d[m]] = -1.0
        out_m: Dict[int, float] = {deq_oh[idx]: 1.0, has_deq: 1.0}
        for m in range(idx):
            out_m[deq_gt[m]] = 1.0
        _step_out(31, {cw.IS_OUT_TOK: 1.0}, off_out, ineq, 0.5, out_m)

    # --- L33 -> L34: Exact 0.000000 complement gates not_has_deq, not_deq_gt[0..6], and not_deq_oh[0..7] ---
    pw_nhd = pool_out.alloc(33, {}, banks)
    banks[33].add_step_stage1({cw.R_CIRC: 0.5, has_deq: -1.0}, pw_nhd, beta=8192.0, out_scale=2.0 ** -30)
    banks[34].add_step_stage2(pw_nhd, {not_has_deq: 1.0}, ks_step_max=48, ks_step_min=-24)

    for m in range(7):
        pw_ng = pool_out.alloc(33, {}, banks)
        banks[33].add_step_stage1({cw.R_CIRC: 0.5, deq_gt[m]: -1.0}, pw_ng, beta=8192.0, out_scale=2.0 ** -30)
        banks[34].add_step_stage2(pw_ng, {not_deq_gt[m]: 1.0}, ks_step_max=48, ks_step_min=-24)

    for i in range(8):
        pw_no = pool_out.alloc(33, {}, banks)
        banks[33].add_step_stage1({cw.R_CIRC: 0.5, deq_oh[i]: -1.0}, pw_no, beta=8192.0, out_scale=2.0 ** -30)
        banks[34].add_step_stage2(pw_no, {not_deq_oh[i]: 1.0}, ks_step_max=48, ks_step_min=-24)

    # --- L35: Fetch ALU answer (ANS_*) from t_eq (d0 = 1..8) & emitted prefix stats (d0 = 1..7) ---
    prev_digs = OS[39]
    prev_minus = OS[40]
    bad_mid_tok = OS[41]
    f_eqa = [next_fr() for _ in range(8)]
    rv_eqa = [[RV[9 * i + j] for j in range(9)] for i in range(8)]
    pay_eqa = [{cw.VALID_EQ: 1.0}, {cw.ANS_NEG: 1.0}, {cw.ANS_LEN: 1.0}] + [{cw.ANS_DIGS[k]: 1.0} for k in range(7)]
    attns[35].add_kv_group(0, {cw.VALID_EQ: 1.0}, pay_eqa, [({deq_oh[i]: 1.0}, i + 1, [{f_eqa[i]: 1.0}] + [{rv_eqa[i][j]: 1.0} for j in range(9)]) for i in range(5)])
    attns[35].add_kv_group(1, {cw.VALID_EQ: 1.0}, pay_eqa, [({deq_oh[i]: 1.0}, i + 1, [{f_eqa[i]: 1.0}] + [{rv_eqa[i][j]: 1.0} for j in range(9)]) for i in range(5, 8)])

    f_prv = [next_fr() for _ in range(7)]
    rv_prv = [[RV[72 + 3 * m + j] for j in range(3)] for m in range(7)]
    pay_prv = [{cw.IS_OUT_TOK: 1.0}, {cw.IS_1DIG: 1.0}, {cw.IS_BARE_MINUS: 1.0}, {cw.IS_SPACE: 1.0}]
    attns[35].add_kv_group(2, {cw.IS_OUT_TOK: 1.0}, pay_prv, [({deq_gt[m]: 1.0}, m + 1, [{f_prv[m]: 1.0}] + [{rv_prv[m][j]: 1.0} for j in range(3)]) for m in range(5)])
    attns[35].add_kv_group(3, {cw.IS_OUT_TOK: 1.0}, pay_prv, [({deq_gt[m]: 1.0}, m + 1, [{f_prv[m]: 1.0}] + [{rv_prv[m][j]: 1.0} for j in range(3)]) for m in range(5, 7)])

    ans_dsts = [cw.ANS_NEG, cw.ANS_LEN] + cw.ANS_DIGS
    for i in range(8):
        for j, dst in enumerate(ans_dsts):
            banks[35].add_mgated_pass({not_deq_oh[i]: 1.0}, f_eqa[i], {rv_eqa[i][j]: 1.0}, {dst: 1.0}, off_suppress=2097152.0, ks_pass_max=24)
    for m in range(7):
        banks[35].add_mgated_pass({not_deq_gt[m]: 1.0}, f_prv[m], {rv_prv[m][0]: 1.0}, {prev_digs: 1.0}, off_suppress=2097152.0, ks_pass_max=24)
        banks[35].add_mgated_pass({not_deq_gt[m]: 1.0}, f_prv[m], {rv_prv[m][1]: 1.0}, {prev_minus: 1.0}, off_suppress=2097152.0, ks_pass_max=24)
        if m + 1 < 7:
            banks[35].add_mgated_pass({not_deq_gt[m + 1]: 1.0}, f_prv[m], {rv_prv[m][2]: 1.0}, {bad_mid_tok: 1.0}, off_suppress=2097152.0, ks_pass_max=24)
        if m + 2 < 7:
            banks[35].add_mgated_pass({not_deq_gt[m + 2]: 1.0}, f_prv[m], {rv_prv[m][1]: 1.0}, {bad_mid_tok: 1.0}, off_suppress=2097152.0, ks_pass_max=24)

    # --- L35 -> L36: Compute virgin not_active_any (0.000000 when in-envelope VALID_EQ == 1 or has_deq == 1, 1.0 elsewhere) ---
    not_active_any = cw.GO_WIRES[28]
    pw_naa = pool_out.alloc(35, {}, banks)
    banks[35].add_step_stage1({cw.R_CIRC: 0.5, cw.VALID_EQ: -1.0, cw.MUL_OVF: 2.0, has_deq: -1.0}, pw_naa, beta=8192.0, out_scale=2.0 ** -30)
    banks[36].add_step_stage2(pw_naa, {not_active_any: 1.0}, ks_step_max=48, ks_step_min=-24)

    # --- L36 -> L37: OUT_SPACE_W, OUT_MINUS_W, and virgin 0.000000 complement rem_dig_off[0..6] ---
    rem_dig_off = [cw.GO_WIRES[29 + k] for k in range(7)]
    all_rem_off = {rem_dig_off[k]: 1.0 for k in range(7)}

    _step_out(36, {cw.VALID_EQ: 1.0}, off_veq, {cw.EQ_NEEDS_SPACE: 1.0}, 0.5, {cw.OUT_SPACE_W: 1.0})
    _step_out(36, {cw.VALID_EQ: 1.0}, off_veq, {cw.ANS_NEG: 1.0, cw.EQ_NEEDS_SPACE: -1.0}, 0.5, {cw.OUT_MINUS_W: 1.0})
    _step_out(
        36, {has_deq: 1.0}, {not_has_deq: 1.0},
        {cw.ANS_NEG: 1.0, prev_minus: -1.0, cw.IS_BARE_MINUS: -1.0, prev_digs: -1.0, cw.IS_1DIG: -1.0, bad_mid_tok: -1.0},
        0.5, {cw.OUT_MINUS_W: 1.0},
    )

    _step_out(36, {has_deq: 1.0}, {not_has_deq: 1.0}, {bad_mid_tok: 1.0}, 0.5, all_rem_off)
    _step_out(36, {has_deq: 1.0}, {not_has_deq: 1.0}, {prev_minus: 1.0, cw.IS_BARE_MINUS: 1.0, cw.ANS_NEG: -1.0}, 0.5, all_rem_off)
    _step_out(36, {has_deq: 1.0}, {not_has_deq: 1.0}, {cw.ANS_NEG: 1.0, prev_minus: -1.0, cw.IS_BARE_MINUS: -1.0}, 0.5, all_rem_off)
    _step_out(36, {has_deq: 1.0}, {not_has_deq: 1.0}, {cw.IS_BARE_MINUS: 7.0, prev_digs: 1.0}, 7.5, all_rem_off)

    for k in range(7):
        _step_out(36, {cw.VALID_EQ: 1.0}, off_veq, {cw.ANS_LEN: -1.0, cw.EQ_NEEDS_SPACE: 10.0, cw.ANS_NEG: 10.0}, -(k + 0.5), {rem_dig_off[k]: 1.0})
        _step_out(36, {cw.VALID_EQ: 1.0}, off_veq, {cw.ANS_LEN: 1.0, cw.EQ_NEEDS_SPACE: -10.0, cw.ANS_NEG: -10.0}, k + 1.5, {rem_dig_off[k]: 1.0})
        _step_out(36, {has_deq: 1.0}, {not_has_deq: 1.0}, {cw.ANS_LEN: -1.0, prev_digs: 1.0, cw.IS_1DIG: 1.0}, -(k + 0.5), {rem_dig_off[k]: 1.0})
        _step_out(36, {has_deq: 1.0}, {not_has_deq: 1.0}, {cw.ANS_LEN: 1.0, prev_digs: -1.0, cw.IS_1DIG: -1.0}, k + 1.5, {rem_dig_off[k]: 1.0})

    # --- L38 -> L39: Pure complement-gated digit selection (not_active_any == 0 & rem_dig_off[k] == 0) -> OUT_DIGIT_W[d] ---
    for k in range(7):
        go_k = {not_active_any: 1.0, rem_dig_off[k]: 1.0}
        _step_out(38, {cw.R_CIRC: 1.0}, go_k, {cw.ANS_DIGS[k]: -1.0}, -0.5, {cw.OUT_DIGIT_W[0]: 1.0})
        for m in range(1, 10):
            out_dm: Dict[int, float] = {cw.OUT_DIGIT_W[m]: 1.0}
            if m >= 2:
                out_dm[cw.OUT_DIGIT_W[m - 1]] = -1.0
            _step_out(38, {cw.R_CIRC: 1.0}, go_k, {cw.ANS_DIGS[k]: 1.0}, m - 0.5, out_dm)


def build_lm_head_circuit(vocab_size: int, actual_k: int, spec: TokenSpec, logit_boost: float = 80.0) -> torch.Tensor:
    """Build [vocab_size, actual_k] circuit slice of lm_head reading ONLY write-once OUT_* wires."""
    W = torch.zeros((vocab_size, actual_k), dtype=torch.float64)
    W[spec.space_id, cw.OUT_SPACE_W] = logit_boost
    W[spec.minus_bare_id, cw.OUT_MINUS_W] = logit_boost
    for d in range(10):
        tid = spec.num_tokens[(1, 0, 0, d)]
        W[tid, cw.OUT_DIGIT_W[d]] = logit_boost
    return W
