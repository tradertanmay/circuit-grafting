"""24-layer (L11..L34) BF16-exact 6-digit (+, -, *) Mellin-SwiGLU ALU compiler."""
import os as _os
import sys as _sys
from typing import Dict, List

if (__package__ or "").startswith("circuit_grafting."):
    from ...primitives.mellin_primitives import MellinSwiGLUBank, PreStepRingPool
    from . import circuit_wires as cw
else:
    _REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
    for _d in (_os.path.join(_REPO_ROOT, "src", "primitives"), _os.path.dirname(_os.path.abspath(__file__))):
        if _d not in _sys.path:
            _sys.path.insert(0, _d)
    from mellin_primitives import MellinSwiGLUBank, PreStepRingPool
    import circuit_wires as cw


def _alu_step(
    li: int,
    ineq: Dict[int, float],
    tau: float,
    out_map: Dict[int, float],
    banks: List[MellinSwiGLUBank],
    pool: PreStepRingPool,
) -> None:
    """2-layer Mellin step active ONLY when VALID_EQ == 1, using pure 0.000000 complement gating (zero BF16 cancellation!)."""
    s1_off_wire = cw.NOT_EQ if li == 11 else cw.NOT_VEQ
    comb: Dict[int, float] = {cw.R_CIRC: -tau, s1_off_wire: -16.0}
    for k, v in ineq.items():
        comb[k] = comb.get(k, 0.0) + v
    pw = pool.alloc(li, {s1_off_wire: 1.0}, banks)
    banks[li].add_step_stage1(comb, pw)
    banks[li + 1].add_step_stage2(pw, out_map)


def compile_alu_layers(banks: List[MellinSwiGLUBank], pool: PreStepRingPool, s0: int = 11) -> None:
    """Compile exact 6-digit (+, -, *) ALU into banks[s0 .. s0 + 23] (layers 11..34)."""
    not_veq = {cw.NOT_VEQ: 1.0}
    A = cw.A_EQ_DIGS   # [6]
    B = cw.X_DIGS      # [6]

    # Scratch wire allocation inside cw.SCRATCH (64 wires: 48..111) — zero collisions on IS_EQ!
    w_cmp = cw.SCRATCH[0]
    w_same = cw.SCRATCH[1]
    w_same_neg = cw.SCRATCH[2]
    w_eff_bn = cw.SCRATCH[3]
    w_mul_neg = cw.SCRATCH[4]
    w_ageb = cw.SCRATCH[5]
    w_same_go = cw.GO_WIRES[0]
    w_diff_go = cw.GO_WIRES[1]
    w_dage_go = cw.GO_WIRES[2]
    w_dbgt_go = cw.GO_WIRES[3]
    w_raw_neg = cw.SCRATCH[8]
    # 24 wires (9..32): first used for A_bits (L12..L13), cleared at L14; reused for L_col/H_col/S/S1/P_k/d_nz!
    abits_w = [[cw.SCRATCH[9 + 4 * i + u] for u in range(4)] for i in range(6)]
    # Virgin write-once complement gates for go_iu (GO_WIRES[4..27]): guaranteed 0x0000 in BF16 when ON!
    goiu_w = [[cw.GO_WIRES[4 + 4 * i + u] for u in range(4)] for i in range(6)]
    # 24 scratch wires (33..56) for q_ku / hcol_w:
    qku_scratch = [[cw.SCRATCH[33 + 4 * i + u] for u in range(4)] for i in range(6)]
    # For C_ku (written at L15): abits_w (9..32) was cleared at L14 -> 100% FREE at L15!
    cku_w = abits_w  # [6][4] in SCRATCH[9..32]!
    # 7 wires (57..63): ADD_SUB_S[0..6]
    addsub_w = [cw.SCRATCH[57 + k] for k in range(7)]
    # Ensure SCRATCH[0..63] has 0 leftover from parser? Note parser cleared S[0..63] to <=0.004, safe for linear value wires!

    # --- L11 -> L12: Comparator gt/lt -> w_cmp, A thermo -> A_bits, Sign minterms ---
    for k in range(6):
        w2 = float(2 ** k)
        _alu_step(s0, {A[k]: 1.0, B[k]: -1.0}, 0.5, {w_cmp: +w2}, banks, pool)
        _alu_step(s0, {B[k]: 1.0, A[k]: -1.0}, 0.5, {w_cmp: -w2}, banks, pool)
        for m in range(1, 10):
            out_m: Dict[int, float] = {}
            for u in range(4):
                dm = ((m >> u) & 1) - (((m - 1) >> u) & 1)
                if dm != 0:
                    out_m[abits_w[k][u]] = float(dm)
            _alu_step(s0, {A[k]: 1.0}, m - 0.5, out_m, banks, pool)

    # Exact sign minterms in L11 -> L12:
    _alu_step(s0, {cw.OP_ADD: 1.0, cw.A_EQ_NEG: -1.0, cw.X_NEG: -1.0}, 0.5, {w_same: 1.0}, banks, pool)
    _alu_step(s0, {cw.OP_ADD: 1.0, cw.A_EQ_NEG: 1.0, cw.X_NEG: 1.0}, 2.5, {w_same: 1.0, w_raw_neg: 1.0}, banks, pool)
    _alu_step(s0, {cw.OP_SUB: 1.0, cw.A_EQ_NEG: -1.0, cw.X_NEG: 1.0}, 1.5, {w_same: 1.0}, banks, pool)
    _alu_step(s0, {cw.OP_SUB: 1.0, cw.A_EQ_NEG: 1.0, cw.X_NEG: -1.0}, 1.5, {w_same: 1.0, w_raw_neg: 1.0}, banks, pool)
    _alu_step(s0, {cw.X_NEG: 1.0, cw.OP_SUB: -1.0}, 0.5, {w_eff_bn: 1.0}, banks, pool)
    _alu_step(s0, {cw.OP_SUB: 1.0, cw.X_NEG: -1.0}, 0.5, {w_eff_bn: 1.0}, banks, pool)
    _alu_step(s0, {cw.OP_MUL: 1.0, cw.A_EQ_NEG: 1.0, cw.X_NEG: -1.0}, 1.5, {w_raw_neg: 1.0}, banks, pool)
    _alu_step(s0, {cw.OP_MUL: 1.0, cw.A_EQ_NEG: -1.0, cw.X_NEG: 1.0}, 1.5, {w_raw_neg: 1.0}, banks, pool)

    # --- L13 -> L14: a_ge_b & go_iu[6][4]; clear abits_w in L14 so cku_w is 0.000 entering L15! ---
    _alu_step(s0 + 2, {w_cmp: 1.0}, -0.5, {w_ageb: 1.0}, banks, pool)
    for i in range(6):
        for u in range(4):
            _alu_step(s0 + 2, {cw.OP_MUL: -1.0, abits_w[i][u]: -1.0}, -1.5, {goiu_w[i][u]: 1.0}, banks, pool)
            banks[s0 + 3].add_mgated_pass(not_veq, cw.R_CIRC, {abits_w[i][u]: -1.0}, {abits_w[i][u]: 1.0})

    # --- L15 -> L16: C_ku partial products (L15) + go_dage, go_dbgt, DAGE_NEG, DBGT_NEG (L15->L16) ---
    # diff_sign = OP_ADD + OP_SUB - w_same; b_gt_a = VALID_EQ - w_ageb
    _alu_step(s0 + 4, {w_same: -1.0}, -0.5, {w_same_go: 1.0}, banks, pool)
    _alu_step(s0 + 4, {cw.OP_ADD: -1.0, cw.OP_SUB: -1.0, w_same: 1.0}, -0.5, {w_diff_go: 1.0}, banks, pool)
    _alu_step(s0 + 4, {cw.OP_ADD: -1.0, cw.OP_SUB: -1.0, w_same: 1.0, w_ageb: -1.0}, -1.5, {w_dage_go: 1.0}, banks, pool)
    _alu_step(s0 + 4, {cw.OP_ADD: -1.0, cw.OP_SUB: -1.0, w_same: 1.0, cw.VALID_EQ: -1.0, w_ageb: 1.0}, -1.5, {w_dbgt_go: 1.0}, banks, pool)
    _alu_step(s0 + 4, {cw.OP_ADD: 1.0, cw.OP_SUB: 1.0, w_same: -1.0, w_ageb: 1.0, cw.A_EQ_NEG: 1.0}, 2.5, {w_raw_neg: 1.0}, banks, pool)
    _alu_step(s0 + 4, {cw.OP_ADD: 1.0, cw.OP_SUB: 1.0, w_same: -1.0, cw.VALID_EQ: 1.0, w_ageb: -1.0, w_eff_bn: 1.0}, 2.5, {w_raw_neg: 1.0}, banks, pool)

    for i in range(6):
        for u in range(4):
            go_map = {cw.NOT_VEQ: 1.0, goiu_w[i][u]: 1.0}
            for j in range(6 - i):
                banks[s0 + 4].add_mgated_pass(go_map, cw.R_CIRC, {B[j]: 1.0}, {cku_w[i + j][u]: 1.0})

    # --- L16 -> L17: Triangular q_ku (60 thresholds total!), in-place r_ku_raw in cku_w, q_ku in 33..56, + ADD_SUB_S in L17 ---
    qku_w = qku_scratch  # [6][4] in SCRATCH[33..56]
    for k in range(1, 6):
        for u in range(4):
            for m in range(1, k + 1):  # C_{k, u} <= 9*(k+1), so at most k thresholds 9.5..10k-0.5!
                _alu_step(s0 + 5, {cku_w[k][u]: 1.0}, 10.0 * m - 0.5, {qku_w[k][u]: 1.0, cku_w[k][u]: -10.0}, banks, pool)

    # ADD_SUB_S[0..6] in L17 using 100% BF16-exact 0.000000 complement gates:
    go_same_map = {cw.NOT_VEQ: 1.0, w_same_go: 1.0}
    go_dage_map = {cw.NOT_VEQ: 1.0, w_dage_go: 1.0}
    go_dbgt_map = {cw.NOT_VEQ: 1.0, w_dbgt_go: 1.0}
    go_diff_map = {cw.NOT_VEQ: 1.0, w_diff_go: 1.0}
    for k in range(6):
        c0 = 1.0 if k == 0 else 0.0
        banks[s0 + 6].add_mgated_pass(go_same_map, cw.R_CIRC, {A[k]: 1.0, B[k]: 1.0}, {addsub_w[k]: 1.0})
        banks[s0 + 6].add_mgated_pass(go_dage_map, cw.R_CIRC, {A[k]: 1.0, B[k]: -1.0, cw.VALID_EQ: 9.0 + c0}, {addsub_w[k]: 1.0})
        banks[s0 + 6].add_mgated_pass(go_dbgt_map, cw.R_CIRC, {B[k]: 1.0, A[k]: -1.0, cw.VALID_EQ: 9.0 + c0}, {addsub_w[k]: 1.0})
    banks[s0 + 6].add_mgated_pass(go_diff_map, cw.R_CIRC, {cw.VALID_EQ: -1.0}, {addsub_w[6]: 1.0})
    _compile_alu_tail(banks, pool, s0, not_veq, cku_w, qku_w, addsub_w, w_raw_neg)


def _compile_alu_tail(
    banks: List[MellinSwiGLUBank],
    pool: PreStepRingPool,
    s0: int,
    not_veq: Dict[int, float],
    cku_w: List[List[int]],
    qku_w: List[List[int]],
    addsub_w: List[int],
    w_raw_neg: int,
) -> None:
    # Clear SCRATCH[1..7] ({0, 1} sign flags) in L18 so L_col[0..6] is 0.000 entering L19!
    lcol_w = [cw.SCRATCH[1 + k] for k in range(7)]
    for w in lcol_w:
        banks[s0 + 7].add_mgated_pass(not_veq, cw.R_CIRC, {w: -1.0}, {w: 1.0})

    # --- L18 -> L19: Restore r_ku[:, 1] (k=1..5) and assemble L_col[0..6] in L19 ---
    for k in range(1, 6):
        for m in range(1, 10):
            _alu_step(s0 + 7, {cku_w[k][1]: 1.0}, m - 0.5, {lcol_w[k]: 2.0}, banks, pool)
    # Add cku_w[0..5][0], 2*cku_w[0][1], qku_w[1..5][0], 2*qku_w[1..5][1] into L_col[0..6] in L19:
    banks[s0 + 8].add_mgated_pass(not_veq, cw.R_CIRC, {cku_w[0][0]: 1.0, cku_w[0][1]: 2.0}, {lcol_w[0]: 1.0})
    for k in range(1, 6):
        lc: Dict[int, float] = {cku_w[k][0]: 1.0}
        if k - 1 >= 1:
            lc[qku_w[k - 1][0]] = 1.0
            lc[qku_w[k - 1][1]] = 2.0
        banks[s0 + 8].add_mgated_pass(not_veq, cw.R_CIRC, lc, {lcol_w[k]: 1.0})
    banks[s0 + 8].add_mgated_pass(not_veq, cw.R_CIRC, {qku_w[5][0]: 1.0, qku_w[5][1]: 2.0}, {lcol_w[6]: 1.0})

    # Clear qku_w[0..6 entries for u=0,1] (<= 5 each!) in L19 so hcol_w (7 wires) is 0.000 entering L20!
    hcol_w = [qku_w[0][0], qku_w[0][1], qku_w[0][2], qku_w[0][3], qku_w[1][0], qku_w[1][1], qku_w[2][0]]
    # Note qku_w[0][*] were NEVER written (0.000 already!); clear only qku_w[1][0], qku_w[1][1], qku_w[2][0] (<= 2 each!):
    for w in [qku_w[1][0], qku_w[1][1], qku_w[2][0]]:
        banks[s0 + 8].add_mgated_pass(not_veq, cw.R_CIRC, {w: -1.0}, {w: 1.0})

    # --- L19 -> L20: Restore r_ku[:, 3] (k=1..5) and assemble H_col[0..6] in L20 ---
    for k in range(1, 6):
        for m in range(1, 10):
            _alu_step(s0 + 8, {cku_w[k][3]: 1.0}, m - 0.5, {hcol_w[k]: 2.0}, banks, pool)
    banks[s0 + 9].add_mgated_pass(not_veq, cw.R_CIRC, {cku_w[0][2]: 1.0, cku_w[0][3]: 2.0}, {hcol_w[0]: 1.0})
    for k in range(1, 6):
        hc: Dict[int, float] = {cku_w[k][2]: 1.0}
        if k - 1 >= 1:
            hc[qku_w[k - 1][2]] = 1.0
            hc[qku_w[k - 1][3]] = 2.0
        banks[s0 + 9].add_mgated_pass(not_veq, cw.R_CIRC, hc, {hcol_w[k]: 1.0})
    banks[s0 + 9].add_mgated_pass(not_veq, cw.R_CIRC, {qku_w[5][2]: 1.0, qku_w[5][3]: 2.0}, {hcol_w[6]: 1.0})

    # Allocate 12 clean wires for qL[6] & qH[6] by clearing cku_w[0][0..3], cku_w[1][0..3], cku_w[2][0..3] (all <= 9!) in L21:
    ql_w = [cku_w[0][0], cku_w[0][1], cku_w[0][2], cku_w[0][3], cku_w[1][0], cku_w[1][1]]
    qh_w = [cku_w[1][2], cku_w[1][3], cku_w[2][0], cku_w[2][1], cku_w[2][2], cku_w[2][3]]
    for w in ql_w + qh_w:
        banks[s0 + 10].add_mgated_pass(not_veq, cw.R_CIRC, {w: -1.0}, {w: 1.0})

    # --- L21 -> L22: qL & qH (<= 42 -> 4 thresholds each); in-place rL in lcol_w, rH_raw in hcol_w ---
    for k in range(6):
        for m in range(1, 5):
            _alu_step(s0 + 10, {lcol_w[k]: 1.0}, 10.0 * m - 0.5, {ql_w[k]: 1.0, lcol_w[k]: -10.0}, banks, pool)
            _alu_step(s0 + 10, {hcol_w[k]: 1.0}, 10.0 * m - 0.5, {qh_w[k]: 1.0, hcol_w[k]: -10.0}, banks, pool)

    # --- L23 -> L24: Restore rH[0..5] split into ((4*rH)%10, (4*rH)//10) so S_w stays in low-ULP BF16 range! ---
    S_w = addsub_w
    for k in range(6):
        for m in range(1, 10):
            d_ones = float((4 * m) % 10 - (4 * (m - 1)) % 10)
            d_tens = float((4 * m) // 10 - (4 * (m - 1)) // 10)
            om_h: Dict[int, float] = {S_w[k]: d_ones}
            if d_tens != 0.0:
                om_h[S_w[k + 1]] = d_tens
            _alu_step(s0 + 12, {hcol_w[k]: 1.0}, m - 0.5, om_h, banks, pool)
    banks[s0 + 13].add_mgated_pass(not_veq, cw.R_CIRC, {lcol_w[0]: 1.0}, {S_w[0]: 1.0})
    for k in range(1, 6):
        banks[s0 + 13].add_mgated_pass(not_veq, cw.R_CIRC, {lcol_w[k]: 1.0, ql_w[k - 1]: 1.0, qh_w[k - 1]: 4.0}, {S_w[k]: 1.0})
    banks[s0 + 13].add_mgated_pass(not_veq, cw.R_CIRC, {lcol_w[6]: 1.0, ql_w[5]: 1.0, hcol_w[6]: 4.0, qh_w[5]: 4.0}, {S_w[6]: 1.0})

    # --- L25 -> L26: q1 on S[:6] (<= 61 -> 6 thresholds), updating S_w -> S1_w IN PLACE! ---
    for k in range(6):
        for m in range(1, 7):
            _alu_step(s0 + 14, {S_w[k]: 1.0}, 10.0 * m - 0.5, {S_w[k]: -10.0, S_w[k + 1]: 1.0}, banks, pool)

    # --- L27 -> L28: Carry-lookahead gen/kill -> P_k in 6 cleared wires (ql_w cleared in L27, <= 4 each!) ---
    pk_w = ql_w
    for w in pk_w:
        banks[s0 + 16].add_mgated_pass(not_veq, cw.R_CIRC, {w: -1.0}, {w: 1.0})
    for j in range(6):
        out_gen = {pk_w[k]: float(2 ** j) for k in range(j, 6)}
        out_kill = {pk_w[k]: -float(2 ** j) for k in range(j, 6)}
        _alu_step(s0 + 16, {S_w[j]: 1.0}, 9.5, out_gen, banks, pool)
        _alu_step(s0 + 16, {S_w[j]: -1.0}, -8.5, out_kill, banks, pool)

    # --- L29 -> L30: Apply carry c_out[0..5] into S_w[0..6] in-place ---
    for k in range(6):
        _alu_step(s0 + 18, {pk_w[k]: 1.0}, 0.5, {S_w[k]: -10.0, S_w[k + 1]: 1.0}, banks, pool)

    # --- L31 -> L32: Re-quantize S_w[0..6] -> exact integer cw.ANS_DIGS[0..6] & d_nz[0..6]! ---
    dnz_w = qh_w + [cku_w[3][0]]
    for w in dnz_w:
        banks[s0 + 20].add_mgated_pass(not_veq, cw.R_CIRC, {w: -1.0}, {w: 1.0})
    for k in range(7):
        _alu_step(s0 + 20, {S_w[k]: 1.0}, 0.5, {dnz_w[k]: 1.0, cw.ANS_DIGS[k]: 1.0}, banks, pool)
        for m in range(2, 10):
            _alu_step(s0 + 20, {S_w[k]: 1.0}, m - 0.5, {cw.ANS_DIGS[k]: 1.0}, banks, pool)

    # --- L33 -> L34: ANS_NEG (suppress -0!) & ANS_LEN (1..7) ---
    neg_lc = {w_raw_neg: 7.0}
    for k in range(7):
        neg_lc[dnz_w[k]] = 1.0
    _alu_step(s0 + 22, neg_lc, 7.5, {cw.ANS_NEG: 1.0}, banks, pool)
    banks[s0 + 23].add_mgated_pass(not_veq, cw.R_CIRC, {cw.VALID_EQ: 1.0}, {cw.ANS_LEN: 1.0})
    for k in range(1, 7):
        sig_lc = {dnz_w[m]: 1.0 for m in range(k, 7)}
        _alu_step(s0 + 22, sig_lc, 0.5, {cw.ANS_LEN: 1.0}, banks, pool)
