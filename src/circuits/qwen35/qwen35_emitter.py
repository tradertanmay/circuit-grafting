"""Emitter (L15..L31) for Qwen 3.5 4B: GatedDeltaNet prefix validator + differential tied-embedding readout."""
import os as _os
import sys as _sys
from typing import Callable, Dict, List, Tuple

if (__package__ or "").startswith("circuit_grafting."):
    from ...primitives.mellin_primitives import MellinSwiGLUBank, PreStepRingPool
    from ...primitives.qwen35_deltanet_shift import GatedDeltaShiftCompiler
    from .qwen35_parser import step_gated_qwen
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
    from qwen35_parser import step_gated_qwen
    import qwen35_wires as qw

EM_TAGS = [qw.VEQ_CLEAN, qw.VEQ_SP, qw.IS_SPACE, qw.IS_BARE_MINUS, qw.IS_NUM]


def compile_qwen35_emitter(
    shifts: List[GatedDeltaShiftCompiler],
    banks: List[MellinSwiGLUBank],
    out_pool: PreStepRingPool,
    next_fr: Callable[[], int],
    next_rv: Callable[[], int],
) -> None:
    OS = qw.OUT_SCRATCH
    not_veq_clean = OS[0]
    pat_w = [OS[1 + p] for p in range(27)]
    not_pat_w = [OS[28 + p] for p in range(27)]

    # L15 -> L16: VEQ_CLEAN & VEQ_SP on IS_EQ; L17 -> L18: pure 0x0000 complement not_veq_clean
    off_eq = {qw.NOT_EQ: 1.0}
    step_gated_qwen(15, off_eq, {qw.VALID_EQ: 1.0, qw.MUL_OVF: -2.0}, 0.5, {qw.VEQ_CLEAN: 1.0}, banks, out_pool)
    step_gated_qwen(15, off_eq, {qw.VALID_EQ: 1.0, qw.EQ_NEEDS_SPACE: 1.0, qw.MUL_OVF: -2.0}, 1.5, {qw.VEQ_SP: 1.0}, banks, out_pool)
    step_gated_qwen(17, {}, {qw.VEQ_CLEAN: -1.0}, -0.5, {not_veq_clean: 1.0}, banks, out_pool)

    # L20, L21, L22: Shift EM_TAGS across d = 1..8
    em_d: Dict[int, Dict[int, int]] = {0: {t: t for t in EM_TAGS}}

    def _shift_em(li: int, delta: int, src_vec: List[int]) -> Dict[int, int]:
        fr = next_fr()
        r_ws = [next_rv() for _ in src_vec]
        n_ws = [next_rv() for _ in src_vec]
        shifts[li].add_shift_group(delta, fr, [({sw: 1.0}, {rw: 1.0}) for sw, rw in zip(src_vec, r_ws)])
        for rw, nw in zip(r_ws, n_ws):
            banks[li].add_mellin_pass(fr, {rw: 1.0}, {nw: 1.0})
        return {tag: nw for tag, nw in zip(EM_TAGS, n_ws)}

    for d in (1, 2, 3):
        em_d[d] = _shift_em(20, d, EM_TAGS)
    for d in (1, 2, 3):
        em_d[3 + d] = _shift_em(21, d, [em_d[3][t] for t in EM_TAGS])
    for d in (1, 2):
        em_d[6 + d] = _shift_em(22, d, [em_d[6][t] for t in EM_TAGS])

    # Enumerate all 27 mutually-exclusive active continuation patterns (d in 1..8): (d, mode, n_dig, ineq, tau)
    # mode in {"sp_only", "pos", "neg"}
    specs: List[Tuple[int, str, int, Dict[int, float], float]] = []
    specs.append((1, "sp_only", 0, {em_d[1][qw.VEQ_SP]: 1.0, em_d[0][qw.IS_SPACE]: 1.0}, 1.5))

    def _eq_sig(d: int, sigma: int) -> Dict[int, float]:
        return {em_d[d][qw.VEQ_SP]: 1.0} if sigma == 1 else {em_d[d][qw.VEQ_CLEAN]: 1.0, em_d[d][qw.VEQ_SP]: -2.0}

    for sigma in (0, 1):
        for n_dig in range(1, 7):
            d = sigma + n_dig
            lc = dict(_eq_sig(d, sigma))
            if sigma == 1:
                lc[em_d[d - 1][qw.IS_SPACE]] = 1.0
            for r in range(n_dig):
                lc[em_d[r][qw.IS_NUM]] = 1.0
            specs.append((d, "pos", n_dig, lc, d + 0.5))

        for n_dig in range(0, 7):
            d = sigma + 1 + n_dig
            lc = dict(_eq_sig(d, sigma))
            if sigma == 1:
                lc[em_d[d - 1][qw.IS_SPACE]] = 1.0
            lc[em_d[n_dig][qw.IS_BARE_MINUS]] = 1.0
            for r in range(n_dig):
                lc[em_d[r][qw.IS_NUM]] = 1.0
            specs.append((d, "neg", n_dig, lc, d + 0.5))

    assert len(specs) == 27
    off_out = {qw.NOT_OUT_TOK: 1.0}
    for p, (_d, _m, _nd, lc, tau) in enumerate(specs):
        step_gated_qwen(23, off_out, lc, tau, {pat_w[p]: 1.0}, banks, out_pool)
        step_gated_qwen(25, {}, {pat_w[p]: -1.0}, -0.5, {not_pat_w[p]: 1.0}, banks, out_pool)

    # L28, L29, L30: Shift 36-wire ANS_PACK = [ANS_NEG, ANS_LEN_OH[0..6], ANS_BITS[0..6][0..3]] across d = 1..8
    ans_pack = [qw.ANS_NEG] + list(qw.ANS_LEN_OH) + [qw.ANS_BITS[k][u] for k in range(7) for u in range(4)]
    ans_d: Dict[int, Tuple[int, List[int]]] = {0: (qw.R_CIRC, ans_pack)}

    def _shift_ans_norm(li: int, delta: int, src_vec: List[int]) -> Tuple[int, List[int]]:
        fr = next_fr()
        r_ws = [next_rv() for _ in src_vec]
        n_ws = [next_rv() for _ in src_vec]
        shifts[li].add_shift_group(delta, fr, [({sw: 1.0}, {rw: 1.0}) for sw, rw in zip(src_vec, r_ws)])
        for rw, nw in zip(r_ws, n_ws):
            banks[li].add_mellin_pass(fr, {rw: 1.0}, {nw: 1.0})
        return qw.R_CIRC, n_ws

    for d in (1, 2, 3):
        ans_d[d] = _shift_ans_norm(28, d, ans_pack)
    for d in (1, 2, 3):
        ans_d[3 + d] = _shift_ans_norm(29, d, ans_d[3][1])
    for d in (1, 2):
        fr = next_fr()
        r_ws = [next_rv() for _ in ans_pack]
        shifts[30].add_shift_group(d, fr, [({sw: 1.0}, {rw: 1.0}) for sw, rw in zip(ans_d[6][1], r_ws)])
        ans_d[6 + d] = (fr, r_ws)

    # L30 -> L31: Shared 12-wire stage1->stage2 emission into OUT_POS[0..11] (+25600 * 2^-9 = +50.0 physical -> +85..100 nats!)
    pw_out = [qw.OUT_POOL_WIRES[-13 + j] for j in range(12)]
    for j in range(12):
        banks[31].add_step_stage2(pw_out[j], {qw.OUT_POS[j]: 25600.0}, ks_step_min=-20, ks_step_max=36)

    def _add_emit(off_w: int, ref_w: int, ineq: Dict[int, float], tau: float, out_j: int) -> None:
        comb: Dict[int, float] = {ref_w: -tau, (qw.R_GATE if off_w == ref_w else off_w): -1024.0}
        for k, val in ineq.items():
            comb[k] = comb.get(k, 0.0) + val
        banks[30].add_step_stage1(comb, pw_out[out_j], beta=512.0, out_scale=2.0 ** -22)

    def _emit_minus(off_w: int, d: int, extra_zero_w: int | None = None) -> None:
        ref_w, vec = ans_d[d]
        rneg_w = vec[0]
        dnz = vec[1:8]
        for k_top in range(7):
            lc: Dict[int, float] = {rneg_w: 1.0, dnz[k_top]: 1.0}
            for m in range(k_top + 1, 7):
                lc[dnz[m]] = -1.0
            if extra_zero_w is not None:
                lc[extra_zero_w] = -1.0
            _add_emit(off_w, ref_w, lc, 1.5, 1)

    def _emit_digits(off_w: int, d: int, req_neg: int, n_dig: int, extra_zero_w: int | None = None) -> None:
        ref_w, vec = ans_d[d]
        rneg_w = vec[0]
        dnz = vec[1:8]
        bits = [vec[8 + 4 * k : 8 + 4 * (k + 1)] for k in range(7)]
        for L_len in range(n_dig + 1, 8):
            k_pos = L_len - 1 - n_dig
            for v in range(10):
                if L_len == 1 and v == 0 and req_neg == 1:
                    continue
                lc: Dict[int, float] = {}
                ones = 0
                if not (L_len == 1 and v == 0 and req_neg == 0):
                    lc[rneg_w] = 1.0 if req_neg == 1 else -1.0
                    ones += req_neg
                if L_len >= 2:
                    lc[dnz[L_len - 1]] = 1.0
                    ones += 1
                for m in range(L_len, 7):
                    lc[dnz[m]] = -1.0
                if extra_zero_w is not None:
                    lc[extra_zero_w] = -1.0
                for u in range(4):
                    b = (v >> u) & 1
                    lc[bits[k_pos][u]] = 1.0 if b == 1 else -1.0
                    ones += b
                _add_emit(off_w, ref_w, lc, ones - 0.5, 2 + v)

    # d = 0 (on t_eq, gated by not_veq_clean)
    _add_emit(not_veq_clean, qw.R_CIRC, {qw.EQ_NEEDS_SPACE: 1.0}, 0.5, 0)  # OUT_SPACE_W
    _emit_minus(not_veq_clean, 0, extra_zero_w=qw.EQ_NEEDS_SPACE)
    _emit_digits(not_veq_clean, 0, req_neg=0, n_dig=0, extra_zero_w=qw.EQ_NEEDS_SPACE)

    # d = 1..8 (27 continuation patterns)
    for p, (d, mode, n_dig, _lc, _tau) in enumerate(specs):
        off_w = not_pat_w[p]
        if mode == "sp_only":
            _emit_minus(off_w, d)
            _emit_digits(off_w, d, req_neg=0, n_dig=0)
        elif mode == "pos":
            _emit_digits(off_w, d, req_neg=0, n_dig=n_dig)
        else:
            _emit_digits(off_w, d, req_neg=1, n_dig=n_dig)
