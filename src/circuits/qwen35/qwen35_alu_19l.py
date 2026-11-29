"""19-layer (L8..L26) BF16-exact 6-digit (+, -, *) virgin-wire Mellin-SwiGLU ALU for Qwen 3.5 4B."""
import os as _os
import sys as _sys
from typing import Dict, List

if (__package__ or "").startswith("circuit_grafting."):
    from ...primitives.mellin_primitives import MellinSwiGLUBank, PreStepRingPool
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
    import qwen35_wires as qw


def _alu_step(
    li: int,
    ineq: Dict[int, float],
    tau: float,
    out_map: Dict[int, float],
    banks: List[MellinSwiGLUBank],
    pool: PreStepRingPool,
    s0: int = 8,
) -> None:
    """2-layer Mellin step active ONLY when VALID_EQ == 1."""
    if li < s0 + 2:
        # Before NOT_VEQ finishes at end of s0+1, all s0 inequalities have (ineq - tau) <= 1.5 when VALID_EQ == 0!
        comb: Dict[int, float] = {qw.R_CIRC: -(tau + 2.5), qw.VALID_EQ: 2.5, qw.NOT_EQ: -32.0}
        off_gate = {qw.NOT_EQ: 1.0}
    else:
        comb = {qw.R_CIRC: -tau, qw.NOT_VEQ: -32.0}
        off_gate = {qw.NOT_VEQ: 1.0}
    for k, v in ineq.items():
        comb[k] = comb.get(k, 0.0) + v
    pw = pool.alloc(li, off_gate, banks)
    banks[li].add_step_stage1(comb, pw)
    banks[li + 1].add_step_stage2(pw, out_map)


def compile_qwen35_alu_19l(banks: List[MellinSwiGLUBank], pool: PreStepRingPool, s0: int = 8) -> None:
    """Compile exact 6-digit (+, -, *) ALU into banks[8..26] (completing ANS_DIGS, ANS_NEG, ANS_LEN before L27 attn!)."""
    not_veq = {qw.NOT_VEQ: 1.0}
    A = qw.A_EQ_DIGS
    AB = qw.A_EQ_BITS
    B = qw.X_DIGS
    S = qw.SCRATCH

    w_cmp, w_same, w_eff_bn, w_ageb, w_raw_neg = S[0], S[1], S[2], S[3], S[4]
    w_same_go, w_diff_go, w_dage_go, w_dbgt_go = qw.GO_WIRES[0], qw.GO_WIRES[1], qw.GO_WIRES[2], qw.GO_WIRES[3]
    goiu_w = [[qw.GO_WIRES[4 + 4 * i + u] for u in range(4)] for i in range(6)]

    cku_w = [[S[5 + 4 * i + u] for u in range(4)] for i in range(6)]    # 5..28 (virgin!)
    qku_w = [[S[29 + 4 * i + u] for u in range(4)] for i in range(6)]   # 29..52 (virgin!)
    addsub_w = [S[53 + k] for k in range(7)]                             # 53..59 (virgin!)
    lcol_w = [S[60 + k] for k in range(7)]                               # 60..66 (virgin!)
    hcol_w = [S[67 + k] for k in range(7)]                               # 67..73 (virgin!)
    ql_w = [S[74 + k] for k in range(6)]                                 # 74..79 (virgin!)
    qh_w = [S[80 + k] for k in range(6)]                                 # 80..85 (virgin!)
    pk_w = [S[86 + k] for k in range(6)]                                 # 86..91 (virgin!)
    anz_w = [S[92 + i] for i in range(5)]                                # 92..96 (virgin!)
    bnz_w = [S[97 + j] for j in range(5)]                                # 97..101 (virgin!)

    # L8 -> L9: NOT_VEQ + w_cmp + goiu_w (directly from tag-fetched A_EQ_BITS!) + sign minterms
    pw_nveq = qw.OUT_POOL_WIRES[-1]
    banks[s0].add_step_stage1({qw.R_CIRC: 0.5, qw.VALID_EQ: -1.0}, pw_nveq, beta=8192.0, out_scale=2.0 ** -30)
    banks[s0 + 1].add_step_stage2(pw_nveq, {qw.NOT_VEQ: 1.0}, ks_step_max=48, ks_step_min=-24)

    for k in range(6):
        for u in range(4):
            _alu_step(s0, {qw.OP_MUL: -1.0, AB[k][u]: -1.0}, -1.5, {goiu_w[k][u]: 1.0}, banks, pool, s0)

    _alu_step(s0, {qw.OP_ADD: 1.0, qw.A_EQ_NEG: -1.0, qw.X_NEG: -1.0}, 0.5, {w_same: 1.0}, banks, pool, s0)
    _alu_step(s0, {qw.OP_ADD: 1.0, qw.A_EQ_NEG: 1.0, qw.X_NEG: 1.0}, 2.5, {w_same: 1.0, w_raw_neg: 1.0}, banks, pool, s0)
    _alu_step(s0, {qw.OP_SUB: 1.0, qw.A_EQ_NEG: -1.0, qw.X_NEG: 1.0}, 1.5, {w_same: 1.0}, banks, pool, s0)
    _alu_step(s0, {qw.OP_SUB: 1.0, qw.A_EQ_NEG: 1.0, qw.X_NEG: -1.0}, 1.5, {w_same: 1.0, w_raw_neg: 1.0}, banks, pool, s0)
    _alu_step(s0, {qw.X_NEG: 1.0, qw.OP_SUB: -1.0}, 0.5, {w_eff_bn: 1.0}, banks, pool, s0)
    _alu_step(s0, {qw.OP_SUB: 1.0, qw.X_NEG: -1.0}, 0.5, {w_eff_bn: 1.0}, banks, pool, s0)
    _alu_step(s0, {qw.OP_MUL: 1.0, qw.A_EQ_NEG: 1.0, qw.X_NEG: -1.0}, 1.5, {w_raw_neg: 1.0}, banks, pool, s0)
    _alu_step(s0, {qw.OP_MUL: 1.0, qw.A_EQ_NEG: -1.0, qw.X_NEG: 1.0}, 1.5, {w_raw_neg: 1.0}, banks, pool, s0)

    # s0+2: C_ku partial products (1 layer!) + s0+2 -> s0+3: w_cmp & anz/bnz (under clean NOT_VEQ!)
    for k in range(6):
        w2 = float(2 ** k)
        _alu_step(s0 + 2, {A[k]: 1.0, B[k]: -1.0}, 0.5, {w_cmp: +w2}, banks, pool, s0)
        _alu_step(s0 + 2, {B[k]: 1.0, A[k]: -1.0}, 0.5, {w_cmp: -w2}, banks, pool, s0)
    for i in range(6):
        for u in range(4):
            go_map = {qw.NOT_VEQ: 1.0, goiu_w[i][u]: 1.0}
            for j in range(6 - i):
                banks[s0 + 2].add_mgated_pass(go_map, qw.R_CIRC, {B[j]: 1.0}, {cku_w[i + j][u]: 1.0})
    for i in range(5):
        _alu_step(s0 + 2, {A[i + 1]: 1.0}, 0.5, {anz_w[i]: 1.0}, banks, pool, s0)
        _alu_step(s0 + 2, {B[i + 1]: 1.0}, 0.5, {bnz_w[i]: 1.0}, banks, pool, s0)

    # s0+3 -> s0+4: q_ku (from cku_w ready at end of s0+2!)
    for k in range(1, 6):
        for u in range(4):
            for m in range(1, k + 1):
                _alu_step(s0 + 3, {cku_w[k][u]: 1.0}, 10.0 * m - 0.5, {qku_w[k][u]: 1.0, cku_w[k][u]: -10.0}, banks, pool, s0)

    # s0+4 -> s0+5: w_ageb (from w_cmp) & MUL_OVF (finishes at L14, before L15 emitter!)
    _alu_step(s0 + 4, {w_cmp: 1.0}, -0.5, {w_ageb: 1.0}, banks, pool, s0)
    for i in range(1, 6):
        for j in range(1, 6):
            if i + j >= 6:
                _alu_step(s0 + 4, {qw.OP_MUL: 1.0, anz_w[i - 1]: 1.0, bnz_w[j - 1]: 1.0}, 2.5, {qw.MUL_OVF: 1.0}, banks, pool, s0)

    # s0+6 -> s0+7: w_*_go & DAGE/DBGT w_raw_neg; s0+8: addsub_w (ready at end of L17, before S_w Stage at L19..20!)
    _alu_step(s0 + 6, {w_same: -1.0}, -0.5, {w_same_go: 1.0}, banks, pool, s0)
    _alu_step(s0 + 6, {qw.OP_ADD: -1.0, qw.OP_SUB: -1.0, w_same: 1.0}, -0.5, {w_diff_go: 1.0}, banks, pool, s0)
    _alu_step(s0 + 6, {qw.OP_ADD: -1.0, qw.OP_SUB: -1.0, w_same: 1.0, w_ageb: -1.0}, -1.5, {w_dage_go: 1.0}, banks, pool, s0)
    _alu_step(s0 + 6, {qw.OP_ADD: -1.0, qw.OP_SUB: -1.0, w_same: 1.0, qw.VALID_EQ: -1.0, w_ageb: 1.0}, -1.5, {w_dbgt_go: 1.0}, banks, pool, s0)
    _alu_step(s0 + 6, {qw.OP_ADD: 1.0, qw.OP_SUB: 1.0, w_same: -1.0, w_ageb: 1.0, qw.A_EQ_NEG: 1.0}, 2.5, {w_raw_neg: 1.0}, banks, pool, s0)
    _alu_step(s0 + 6, {qw.OP_ADD: 1.0, qw.OP_SUB: 1.0, w_same: -1.0, qw.VALID_EQ: 1.0, w_ageb: -1.0, w_eff_bn: 1.0}, 2.5, {w_raw_neg: 1.0}, banks, pool, s0)

    # s0+5 -> s0+6: Parallel L_col AND H_col (on virgin lcol_w & hcol_w!) + addsub_w at s0+8!
    for k in range(1, 6):
        for m in range(1, 10):
            _alu_step(s0 + 5, {cku_w[k][1]: 1.0}, m - 0.5, {lcol_w[k]: 2.0}, banks, pool, s0)
            _alu_step(s0 + 5, {cku_w[k][3]: 1.0}, m - 0.5, {hcol_w[k]: 2.0}, banks, pool, s0)
    banks[s0 + 6].add_mgated_pass(not_veq, qw.R_CIRC, {cku_w[0][0]: 1.0, cku_w[0][1]: 2.0}, {lcol_w[0]: 1.0})
    banks[s0 + 6].add_mgated_pass(not_veq, qw.R_CIRC, {cku_w[0][2]: 1.0, cku_w[0][3]: 2.0}, {hcol_w[0]: 1.0})
    for k in range(1, 6):
        lc: Dict[int, float] = {cku_w[k][0]: 1.0}
        hc: Dict[int, float] = {cku_w[k][2]: 1.0}
        if k - 1 >= 1:
            lc[qku_w[k - 1][0]], lc[qku_w[k - 1][1]] = 1.0, 2.0
            hc[qku_w[k - 1][2]], hc[qku_w[k - 1][3]] = 1.0, 2.0
        banks[s0 + 6].add_mgated_pass(not_veq, qw.R_CIRC, lc, {lcol_w[k]: 1.0})
        banks[s0 + 6].add_mgated_pass(not_veq, qw.R_CIRC, hc, {hcol_w[k]: 1.0})
    banks[s0 + 6].add_mgated_pass(not_veq, qw.R_CIRC, {qku_w[5][0]: 1.0, qku_w[5][1]: 2.0}, {lcol_w[6]: 1.0})
    banks[s0 + 6].add_mgated_pass(not_veq, qw.R_CIRC, {qku_w[5][2]: 1.0, qku_w[5][3]: 2.0}, {hcol_w[6]: 1.0})

    for k in range(6):
        c0 = 1.0 if k == 0 else 0.0
        banks[s0 + 8].add_mgated_pass({qw.NOT_VEQ: 1.0, w_same_go: 1.0}, qw.R_CIRC, {A[k]: 1.0, B[k]: 1.0}, {addsub_w[k]: 1.0})
        banks[s0 + 8].add_mgated_pass({qw.NOT_VEQ: 1.0, w_dage_go: 1.0}, qw.R_CIRC, {A[k]: 1.0, B[k]: -1.0, qw.R_CIRC: 9.0 + c0}, {addsub_w[k]: 1.0})
        banks[s0 + 8].add_mgated_pass({qw.NOT_VEQ: 1.0, w_dbgt_go: 1.0}, qw.R_CIRC, {B[k]: 1.0, A[k]: -1.0, qw.R_CIRC: 9.0 + c0}, {addsub_w[k]: 1.0})
    banks[s0 + 8].add_mgated_pass({qw.NOT_VEQ: 1.0, w_diff_go: 1.0}, qw.R_CIRC, {qw.R_CIRC: -1.0}, {addsub_w[6]: 1.0})

    # L15 -> L16: qL & qH; L17 -> L18: S_w; L19 -> L20: q1; L21 -> L22: P_k; L23 -> L24: carry; L25 -> L26: ANS_*
    for k in range(6):
        for m in range(1, 5):
            _alu_step(s0 + 7, {lcol_w[k]: 1.0}, 10.0 * m - 0.5, {ql_w[k]: 1.0, lcol_w[k]: -10.0}, banks, pool, s0)
            _alu_step(s0 + 7, {hcol_w[k]: 1.0}, 10.0 * m - 0.5, {qh_w[k]: 1.0, hcol_w[k]: -10.0}, banks, pool, s0)

    S_w = addsub_w
    for k in range(6):
        for m in range(1, 10):
            d_ones = float((4 * m) % 10 - (4 * (m - 1)) % 10)
            d_tens = float((4 * m) // 10 - (4 * (m - 1)) // 10)
            om_h: Dict[int, float] = {S_w[k]: d_ones}
            if d_tens != 0.0:
                om_h[S_w[k + 1]] = d_tens
            _alu_step(s0 + 9, {hcol_w[k]: 1.0}, m - 0.5, om_h, banks, pool, s0)
    banks[s0 + 10].add_mgated_pass(not_veq, qw.R_CIRC, {lcol_w[0]: 1.0}, {S_w[0]: 1.0})
    for k in range(1, 6):
        banks[s0 + 10].add_mgated_pass(not_veq, qw.R_CIRC, {lcol_w[k]: 1.0, ql_w[k - 1]: 1.0, qh_w[k - 1]: 4.0}, {S_w[k]: 1.0})
    banks[s0 + 10].add_mgated_pass(not_veq, qw.R_CIRC, {lcol_w[6]: 1.0, ql_w[5]: 1.0, hcol_w[6]: 4.0, qh_w[5]: 4.0}, {S_w[6]: 1.0})

    for k in range(6):
        for m in range(1, 7):
            _alu_step(s0 + 11, {S_w[k]: 1.0}, 10.0 * m - 0.5, {S_w[k]: -10.0, S_w[k + 1]: 1.0}, banks, pool, s0)

    for j in range(6):
        _alu_step(s0 + 13, {S_w[j]: 1.0}, 9.5, {pk_w[k]: float(2 ** j) for k in range(j, 6)}, banks, pool, s0)
        _alu_step(s0 + 13, {S_w[j]: -1.0}, -8.5, {pk_w[k]: -float(2 ** j) for k in range(j, 6)}, banks, pool, s0)

    for k in range(6):
        _alu_step(s0 + 15, {pk_w[k]: 1.0}, 0.5, {S_w[k]: -10.0, S_w[k + 1]: 1.0}, banks, pool, s0)

    # s0+17 -> s0+18: Quantize S_w[0..6] -> exact binary dnz (in ANS_LEN_OH[0..6]), ANS_DIGS, ANS_BITS, and binary rneg (in ANS_NEG)!
    for k in range(7):
        _alu_step(s0 + 17, {S_w[k]: 1.0}, 0.5, {qw.ANS_LEN_OH[k]: 1.0, qw.ANS_DIGS[k]: 1.0, qw.ANS_BITS[k][0]: 1.0}, banks, pool, s0)
        for m in range(2, 10):
            om_d: Dict[int, float] = {qw.ANS_DIGS[k]: 1.0}
            for u in range(4):
                db = ((m >> u) & 1) - (((m - 1) >> u) & 1)
                if db != 0:
                    om_d[qw.ANS_BITS[k][u]] = float(db)
            _alu_step(s0 + 17, {S_w[k]: 1.0}, m - 0.5, om_d, banks, pool, s0)
    _alu_step(s0 + 17, {w_raw_neg: 1.0}, 0.5, {qw.ANS_NEG: 1.0}, banks, pool, s0)
