"""Zero-gradient v2 ALU compiler for IBM Granite 4.2 3B.

Preserves analytical zero-gradient compilation, single-checkpoint safetensors execution,
and the signed 6-digit `{+, -, *}` instruction set, with three updates over v1:
  1. Base-1000 Canonical Multi-Digit BPE Chunk Emitter (L30..L39 + 35-wire homogeneous W_lm):
     emits native 1-3 digit Granite BPE chunks ((1,), (2,), (3,), (1,3), (2,3), (3,3), (1,3,3))
     rather than off-manifold 1-digit splits that caused 18/19 GSM8K regressions.
  2. Symmetric Currency Delimiter Guard: removes '$' and ' $' from clean_delim_strs so '$a + b ='
     abstains cleanly (0/50 false triggers), matching '$a + $b =' and 'a + $b ='.
  3. Widened L1/L3/L4 Parser Mellin Passband (ks_pass_max=22 vs 14): prevents BOS-less position-0
     attention-sink RMS spikes (e.g. G2 '99939-3=') from attenuating NUM_LEN=3 at t=0.
"""
import math
import os as _os
import sys as _sys
import time
from typing import Dict, List
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))

if (__package__ or "").startswith("circuit_grafting."):
    from ...primitives.mellin_primitives import (
        GQAAttnCompiler,
        MellinSwiGLUBank,
        PreStepRingPool,
        synthesize_indefinite_rope_kernel,
    )
    from .granite_token_map import TokenSpec, build_token_spec
    from . import circuit_wires as cw
    from .circuit_alu import compile_alu_layers
    from .circuit_parser_out import _compile_parser_l2_l10, _step_gated
else:
    for _d in (_os.path.join(_REPO_ROOT, "src", "primitives"), _os.path.dirname(_os.path.abspath(__file__))):
        if _d not in _sys.path:
            _sys.path.insert(0, _d)
    from granite_token_map import TokenSpec, build_token_spec
    from mellin_primitives import (
        GQAAttnCompiler,
        MellinSwiGLUBank,
        PreStepRingPool,
        synthesize_indefinite_rope_kernel,
    )
    import circuit_wires as cw
    from circuit_alu import compile_alu_layers
    from circuit_parser_out import _compile_parser_l2_l10, _step_gated

MODEL_ID = "ibm-granite/granite-4.2-3b"
_DEFAULT_GRANITE_CALIB = _os.path.join(_REPO_ROOT, "data", "granite_graft_calib.pt")
if not _os.path.exists(_DEFAULT_GRANITE_CALIB):
    _DEFAULT_GRANITE_CALIB = _os.path.join(_REPO_ROOT, "data", "granite_rms_medians.pt")
CALIB_PT = _os.environ.get("GRANITE_CALIB_PT", _DEFAULT_GRANITE_CALIB)

# Dedicated virgin write-once multi-digit chunk readout wires (appended cleanly at 1050..1072)
# plus 67 virgin write-once outputter pre-step pool wires (1073..1139; total pool_out = 206 >= 197)
OUT_CLEN_W = [1050, 1051, 1052]             # L_chunk in {1, 2, 3}
OUT_H_W = list(range(1053, 1063))           # hundreds digit 0..9
OUT_T_W = list(range(1063, 1073))           # tens digit 0..9
OUT_U_W = list(cw.OUT_DIGIT_W)              # units digit 0..9 (reuses dedicated write-once 506..515)
OUT_POOL_EXT_W = list(range(1073, 1140))    # 100% virgin 0x0000 write-once outputter pre-step wires
K_DIRS_V2 = 1140


def build_embedding_tags_v2(tokenizer, spec: TokenSpec) -> torch.Tensor:
    vocab = tokenizer.get_vocab()
    vocab_size = max(max(vocab.values()) + 1, len(tokenizer))
    E = torch.zeros((vocab_size, K_DIRS_V2), dtype=torch.float64)

    E[:, cw.R_CIRC] = 1.0
    E[:, cw.R_GATE] = 1.0
    E[:, cw.BAD_PRE_NUM] = 1.0
    E[:, cw.NOT_SUB_CAND] = 1.0
    E[:, cw.NOT_SPACE] = 1.0
    E[:, cw.NOT_EQ] = 1.0
    E[:, cw.NOT_OUT_TOK] = 1.0
    E[:, cw.NOT_NUM] = 1.0

    # Symmetric currency handling: '$' and ' $' are NOT clean bare-integer delimiters
    clean_delim_strs = {
        " ", "\n", "\n\n", " \n", "\t", "(", " (", "[\n", "=", " =", ":", " :",
        "<|im_start|>", "<think>",
    }
    chain_op_strs = {
        "+", " +", "-", " -", "*", " *", "×", " ×", "/", " /", "÷", " ÷", "^", " ^", "%", " %",
    }
    bad_sminus_extra = {".", " ."}

    for tok_str, tid in vocab.items():
        dec = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        if dec in clean_delim_strs or tok_str in ("<|im_start|>", "<think>", "<|begin_of_text|>"):
            E[tid, cw.BAD_PRE_NUM] = 0.0
        if dec in chain_op_strs:
            E[tid, cw.IS_CHAIN_OP] = 1.0
            E[tid, cw.BAD_PRE_SMINUS] = 1.0
        if dec in bad_sminus_extra:
            E[tid, cw.BAD_PRE_SMINUS] = 1.0

    for tid, (L, d2, d1, d0) in spec.id_to_num.items():
        E[tid, cw.IS_NUM] = 1.0
        E[tid, cw.NOT_NUM] = 0.0
        E[tid, cw.NUM_LEN] = float(L)
        # All 1..3-digit canonical numeric tokens are valid output chunks in v2!
        E[tid, cw.IS_OUT_TOK] = 1.0
        E[tid, cw.NOT_OUT_TOK] = 0.0
        if L == 1:
            E[tid, cw.IN_D0] = float(d0)
            E[tid, cw.IS_1DIG] = 1.0
        elif L == 2:
            E[tid, cw.IN_D0] = float(d0)
            E[tid, cw.IN_D1] = float(d1)
        elif L == 3:
            E[tid, cw.IN_D0] = float(d0)
            E[tid, cw.IN_D1] = float(d1)
            E[tid, cw.IN_D2] = float(d2)
        E[tid, cw.BAD_PRE_NUM] = 1.0
        E[tid, cw.BAD_PRE_SMINUS] = 1.0

    for tid in spec.plus_ids:
        E[tid, cw.OP_ADD] = 1.0
    for tid in spec.minus_ids:
        E[tid, cw.OP_SUB_CAND] = 1.0
        E[tid, cw.NOT_SUB_CAND] = 0.0
        if tid == spec.minus_space_id:
            E[tid, cw.MINUS_SPACED] = 1.0
        if tid == spec.minus_bare_id:
            E[tid, cw.IS_BARE_MINUS] = 1.0
            E[tid, cw.IS_OUT_TOK] = 1.0
            E[tid, cw.NOT_OUT_TOK] = 0.0
    for tid in spec.mul_ids:
        E[tid, cw.OP_MUL] = 1.0
    for tid in spec.space_ids:
        if tid == spec.space_id:
            E[tid, cw.IS_SPACE] = 1.0
            E[tid, cw.NOT_SPACE] = 0.0
            E[tid, cw.IS_OUT_TOK] = 1.0
            E[tid, cw.NOT_OUT_TOK] = 0.0
    for tid in spec.eq_ids:
        E[tid, cw.IS_EQ] = 1.0
        E[tid, cw.NOT_EQ] = 0.0
        dec = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        if dec.startswith(" "):
            E[tid, cw.EQ_NEEDS_SPACE] = 1.0

    return E


def compile_parser_layers_v2(attns: List[GQAAttnCompiler], banks: List[MellinSwiGLUBank], pool_all: PreStepRingPool) -> None:
    """Identical to v1 parser except L1 NUM_LEN passband ks_pass_max=22 (fixes BOS-less t=0 sink attenuation G2)."""
    S = cw.SCRATCH
    FR = cw.FR_WIRES
    RV = cw.RAW_FETCH
    fr_cur, rv_cur = [0], [0]

    def next_fr() -> int:
        w = FR[fr_cur[0]]; fr_cur[0] += 1; return w

    def next_rv() -> int:
        w = RV[rv_cur[0]]; rv_cur[0] += 1; return w

    u_lc = {cw.OP_SUB_CAND: 1.0, cw.OP_SUB: -1.0}
    anch_lc = {cw.IS_BIN_OP: 1.0, cw.IS_EQ: 1.0}
    off_u_pure = {cw.NOT_SUB_CAND: 1.0, cw.OP_SUB: 1.0}

    f0, f1 = next_fr(), next_fr()
    attns[0].add_kv_group(0, {cw.IS_NUM: 1.0}, [{cw.IS_NUM: 1.0}], [({cw.OP_SUB_CAND: 1.0}, 1, [{f0: 1.0}])])
    attns[0].add_kv_group(1, {cw.IS_CHAIN_OP: 1.0}, [{cw.IS_CHAIN_OP: 1.0}], [({cw.IS_SPACE: 1.0}, 1, [{f1: 1.0}])])
    banks[0].add_mgated_pass({cw.NOT_SUB_CAND: 1.0}, f0, {f0: 1.0}, {cw.OP_SUB: 1.0, cw.IS_BIN_OP: 1.0}, off_suppress=65536.0, ks_pass_max=22)
    banks[0].add_mellin_pass(cw.R_CIRC, {cw.OP_ADD: 1.0, cw.OP_MUL: 1.0}, {cw.IS_BIN_OP: 1.0})
    banks[0].add_mgated_pass({cw.NOT_SPACE: 1.0}, f1, {f1: 1.0}, {cw.BAD_PRE_NUM: 1.0, cw.BAD_PRE_SMINUS: 1.0}, off_suppress=65536.0, ks_pass_max=22)

    w_u_op, w_u_bn, w_u_bsm, w_u_op2, w_u_sp1 = S[85], S[86], S[87], S[88], S[89]
    f_sp, f_uo, f_uo2, f_no, f_ur, f_usp1 = [next_fr() for _ in range(6)]
    f_ubn, f_ubsm = next_rv(), next_rv()
    attns[1].add_kv_group(
        0, {cw.IS_BIN_OP: 1.0}, [{cw.IS_BIN_OP: 1.0}],
        [({cw.IS_SPACE: 1.0}, 1, [{f_sp: 1.0}]), (u_lc, 1, [{f_uo: 1.0}]), (u_lc, 2, [{f_uo2: 1.0}]), ({cw.IS_NUM: 1.0}, 1, [{f_no: 1.0}])],
    )
    not_u_src = {cw.R_CIRC: 1.0, cw.OP_SUB_CAND: -1.0, cw.OP_SUB: 1.0}
    attns[1].add_kv_group(
        1, not_u_src,
        [not_u_src, {cw.BAD_PRE_NUM: 1.0, cw.OP_SUB_CAND: -1.0, cw.OP_SUB: 1.0}, {cw.BAD_PRE_SMINUS: 1.0, cw.OP_SUB_CAND: -1.0, cw.OP_SUB: 1.0}],
        [(u_lc, 1, [{f_ur: 1.0}, {f_ubn: 1.0}, {f_ubsm: 1.0}])],
    )
    attns[1].add_kv_group(4, {cw.IS_SPACE: 1.0}, [{cw.IS_SPACE: 1.0}], [(u_lc, 1, [{f_usp1: 1.0}])])
    banks[1].add_mgated_pass({cw.NOT_SPACE: 1.0}, f_sp, {f_sp: 1.0}, {cw.SPACE_AFTER_BINOP: 1.0}, off_suppress=65536.0, ks_pass_max=22)
    banks[1].add_mgated_pass({cw.NOT_NUM: 1.0}, f_no, {f_no: 1.0}, {cw.NUM_AFTER_BINOP: 1.0}, off_suppress=65536.0, ks_pass_max=22)
    banks[1].add_mgated_pass(off_u_pure, f_uo, {f_uo: 1.0}, {w_u_op: 1.0}, off_suppress=65536.0, ks_pass_max=22)
    banks[1].add_mgated_pass(off_u_pure, f_uo2, {f_uo2: 1.0}, {w_u_op2: 1.0}, off_suppress=65536.0, ks_pass_max=22)
    banks[1].add_mgated_pass(off_u_pure, f_usp1, {f_usp1: 1.0}, {w_u_sp1: 1.0}, off_suppress=65536.0, ks_pass_max=22)
    banks[1].add_mgated_pass(off_u_pure, f_ur, {f_ubn: 1.0}, {w_u_bn: 1.0}, off_suppress=65536.0, ks_pass_max=22)
    banks[1].add_mgated_pass(off_u_pure, f_ur, {f_ubsm: 1.0}, {w_u_bsm: 1.0}, off_suppress=65536.0, ks_pass_max=22)

    nlen_w = [S[i] for i in range(6)]
    isnum7_w = S[6]
    f_nr = [next_fr() for _ in range(7)]
    f_nl = [next_rv() for _ in range(7)]
    attns[1].add_kv_group(2, {cw.IS_NUM: 1.0}, [{cw.IS_NUM: 1.0}, {cw.NUM_LEN: 1.0}], [(anch_lc, d, [{f_nr[d - 1]: 1.0}, {f_nl[d - 1]: 1.0}]) for d in range(1, 6)])
    attns[1].add_kv_group(3, {cw.IS_NUM: 1.0}, [{cw.IS_NUM: 1.0}, {cw.NUM_LEN: 1.0}], [(anch_lc, d, [{f_nr[d - 1]: 1.0}, {f_nl[d - 1]: 1.0}]) for d in range(6, 8)])
    for i in range(6):
        banks[1].add_mgated_pass({cw.IS_NUM: 1.0}, f_nr[i], {f_nl[i]: 1.0}, {nlen_w[i]: 1.0}, off_suppress=524288.0, ks_pass_max=22)
    banks[1].add_mgated_pass({cw.IS_NUM: 1.0}, f_nr[6], {f_nr[6]: 1.0}, {isnum7_w: 1.0}, off_suppress=524288.0, ks_pass_max=22)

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


def compile_outputter_layers_v2(
    attns: List[GQAAttnCompiler],
    banks: List[MellinSwiGLUBank],
    pool_all: PreStepRingPool,
    pool_out: PreStepRingPool,
) -> None:
    """Base-1000 Canonical Multi-Digit BPE Chunk Emitter (L30..L39) with exact auto-disengagement."""
    OS = cw.OUT_SCRATCH
    FR = cw.FR_WIRES
    RV = cw.OUT_RAW_FETCH
    fr_cur = [55]

    def next_fr() -> int:
        w = FR[fr_cur[0]]; fr_cur[0] += 1; return w

    off_out = {cw.NOT_OUT_TOK: 1.0}
    off_veq = {cw.NOT_EQ: 1.0, cw.NOT_VEQ: 1.0, cw.MUL_OVF: 1.0}

    def _step_out(li: int, gw: Dict[int, float], go: Dict[int, float], ineq: Dict[int, float], tau: float, om: Dict[int, float]):
        _step_gated(li, gw, go, ineq, tau, om, banks, pool_out, beta=8192.0, out_scale=2.0 ** -30, ks_step_max=48, ks_step_min=-24)

    # L30: Fetch (VALID_EQ, MUL_OVF) (d0=1..8) and NOT_OUT_TOK (d0=1..7) onto IS_OUT_TOK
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

    # L31 -> L32: Nearest VALID_EQ distance deq_oh[0..7], has_deq, deq_gt[0..6]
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

    # L33 -> L34: Pure 0x0000 complements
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

    # L35: Fetch ANS_* from t_eq and emitted prefix NUM_LEN sum (prev_digs) across (t_eq, t)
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
    # Key v2 change: fetch NUM_LEN (1, 2, or 3 digits per emitted chunk) instead of IS_1DIG!
    pay_prv = [{cw.IS_OUT_TOK: 1.0}, {cw.NUM_LEN: 1.0}, {cw.IS_BARE_MINUS: 1.0}, {cw.IS_SPACE: 1.0}]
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

    # L35 -> L36: not_active_any
    not_active_any = cw.GO_WIRES[28]
    pw_naa = pool_out.alloc(35, {}, banks)
    banks[35].add_step_stage1({cw.R_CIRC: 0.5, cw.VALID_EQ: -1.0, cw.MUL_OVF: 2.0, has_deq: -1.0}, pw_naa, beta=8192.0, out_scale=2.0 ** -30)
    banks[36].add_step_stage2(pw_naa, {not_active_any: 1.0}, ks_step_max=48, ks_step_min=-24)

    # L36 -> L37: OUT_SPACE_W, OUT_MINUS_W, and rem_dig_off[k] (0x0000 iff remaining digits == k + 1)
    rem_dig_off = [cw.GO_WIRES[29 + k] for k in range(7)]
    all_rem_off = {rem_dig_off[k]: 1.0 for k in range(7)}

    _step_out(36, {cw.VALID_EQ: 1.0}, off_veq, {cw.EQ_NEEDS_SPACE: 1.0}, 0.5, {cw.OUT_SPACE_W: 1.0})
    _step_out(36, {cw.VALID_EQ: 1.0}, off_veq, {cw.ANS_NEG: 1.0, cw.EQ_NEEDS_SPACE: -1.0}, 0.5, {cw.OUT_MINUS_W: 1.0})
    _step_out(
        36, {has_deq: 1.0}, {not_has_deq: 1.0},
        {cw.ANS_NEG: 1.0, prev_minus: -1.0, cw.IS_BARE_MINUS: -1.0, prev_digs: -1.0, cw.IS_NUM: -1.0, bad_mid_tok: -1.0},
        0.5, {cw.OUT_MINUS_W: 1.0},
    )

    _step_out(36, {has_deq: 1.0}, {not_has_deq: 1.0}, {bad_mid_tok: 1.0}, 0.5, all_rem_off)
    _step_out(36, {has_deq: 1.0}, {not_has_deq: 1.0}, {prev_minus: 1.0, cw.IS_BARE_MINUS: 1.0, cw.ANS_NEG: -1.0}, 0.5, all_rem_off)
    _step_out(36, {has_deq: 1.0}, {not_has_deq: 1.0}, {cw.ANS_NEG: 1.0, prev_minus: -1.0, cw.IS_BARE_MINUS: -1.0}, 0.5, all_rem_off)
    _step_out(36, {has_deq: 1.0}, {not_has_deq: 1.0}, {cw.IS_BARE_MINUS: 7.0, prev_digs: 1.0}, 7.5, all_rem_off)

    for k in range(7):
        _step_out(36, {cw.VALID_EQ: 1.0}, off_veq, {cw.ANS_LEN: -1.0, cw.EQ_NEEDS_SPACE: 10.0, cw.ANS_NEG: 10.0}, -(k + 0.5), {rem_dig_off[k]: 1.0})
        _step_out(36, {cw.VALID_EQ: 1.0}, off_veq, {cw.ANS_LEN: 1.0, cw.EQ_NEEDS_SPACE: -10.0, cw.ANS_NEG: -10.0}, k + 1.5, {rem_dig_off[k]: 1.0})
        _step_out(36, {has_deq: 1.0}, {not_has_deq: 1.0}, {cw.ANS_LEN: -1.0, prev_digs: 1.0, cw.NUM_LEN: 1.0}, -(k + 0.5), {rem_dig_off[k]: 1.0})
        _step_out(36, {has_deq: 1.0}, {not_has_deq: 1.0}, {cw.ANS_LEN: 1.0, prev_digs: -1.0, cw.NUM_LEN: -1.0}, k + 1.5, {rem_dig_off[k]: 1.0})

    # L38 -> L39: Base-1000 Right-Aligned Chunk Selector (uses decayed pool_all at L38, zero extra pool wires!)
    # rem = k + 1 in {1..7}:
    #   rem=1 -> L=1, h=0,      t=0,      u=DIG[0]
    #   rem=2 -> L=2, h=0,      t=DIG[1], u=DIG[0]
    #   rem=3 -> L=3, h=DIG[2], t=DIG[1], u=DIG[0]
    #   rem=4 -> L=1, h=0,      t=0,      u=DIG[3]
    #   rem=5 -> L=2, h=0,      t=DIG[4], u=DIG[3]
    #   rem=6 -> L=3, h=DIG[5], t=DIG[4], u=DIG[3]
    #   rem=7 -> L=1, h=0,      t=0,      u=DIG[6]
    def _emit_digit_onehot(go_k: Dict[int, float], src_dig_w: int, dst_vec: List[int]):
        _step_out(38, {cw.R_CIRC: 1.0}, go_k, {src_dig_w: -1.0}, -0.5, {dst_vec[0]: 1.0})
        for m in range(1, 10):
            out_dm: Dict[int, float] = {dst_vec[m]: 1.0}
            if m >= 2:
                out_dm[dst_vec[m - 1]] = -1.0
            _step_out(38, {cw.R_CIRC: 1.0}, go_k, {src_dig_w: 1.0}, m - 0.5, out_dm)

    chunk_schedule = [
        (0, 1, None,           None,           cw.ANS_DIGS[0]),  # rem = 1
        (1, 2, None,           cw.ANS_DIGS[1], cw.ANS_DIGS[0]),  # rem = 2
        (2, 3, cw.ANS_DIGS[2], cw.ANS_DIGS[1], cw.ANS_DIGS[0]),  # rem = 3
        (3, 1, None,           None,           cw.ANS_DIGS[3]),  # rem = 4
        (4, 2, None,           cw.ANS_DIGS[4], cw.ANS_DIGS[3]),  # rem = 5
        (5, 3, cw.ANS_DIGS[5], cw.ANS_DIGS[4], cw.ANS_DIGS[3]),  # rem = 6
        (6, 1, None,           None,           cw.ANS_DIGS[6]),  # rem = 7
    ]
    for k, l_chunk, h_src, t_src, u_src in chunk_schedule:
        go_k = {not_active_any: 1.0, rem_dig_off[k]: 1.0}
        const_outs: Dict[int, float] = {OUT_CLEN_W[l_chunk - 1]: 1.0}
        if h_src is None:
            const_outs[OUT_H_W[0]] = 1.0
        if t_src is None:
            const_outs[OUT_T_W[0]] = 1.0
        _step_out(38, {cw.R_CIRC: 1.0}, go_k, {}, -0.5, const_outs)
        if h_src is not None:
            _emit_digit_onehot(go_k, h_src, OUT_H_W)
        if t_src is not None:
            _emit_digit_onehot(go_k, t_src, OUT_T_W)
        _emit_digit_onehot(go_k, u_src, OUT_U_W)


def build_lm_head_circuit_v2(vocab_size: int, actual_k: int, spec: TokenSpec, logit_boost: float = 12000.0) -> torch.Tensor:
    """Scale-homogeneous 35-wire readout over all 1,110 canonical 1-3 digit BPE tokens + ' ' + '-'."""
    W = torch.zeros((vocab_size, actual_k), dtype=torch.float64)
    W[spec.space_id, cw.OUT_SPACE_W] = logit_boost
    W[spec.minus_bare_id, cw.OUT_MINUS_W] = logit_boost
    # On target (L*, h*, t*, u*): (-2.5 + 1 + 1 + 1)*(2*logit_boost) = +1.0 * logit_boost!
    # On any other numeric token: <= (-0.5)*(2*logit_boost) = -1.0 * logit_boost << 0!
    B = 2.0 * logit_boost
    for (L, h, t, u), tid in spec.num_tokens.items():
        for l_idx in range(3):
            W[tid, OUT_CLEN_W[l_idx]] = -2.5 * B if (l_idx == L - 1) else -3.5 * B
        W[tid, OUT_H_W[h]] = +1.0 * B
        W[tid, OUT_T_W[t]] = +1.0 * B
        W[tid, OUT_U_W[u]] = +1.0 * B
    return W


@torch.no_grad()
def compile_granite_v2_circuit(tokenizer, pass_delta: float = 0.55, step_delta: float = 0.55, logit_boost: float = 12000.0):
    spec = build_token_spec(tokenizer)
    E_full = build_embedding_tags_v2(tokenizer, spec)
    w_eff, inv_freq, rope_info = synthesize_indefinite_rope_kernel(64, 10_000_000.0, max_delta=1024)

    banks = [MellinSwiGLUBank(K_DIRS_V2, pass_delta=pass_delta, step_delta=step_delta) for _ in range(40)]
    attns = [
        GQAAttnCompiler(
            K_DIRS_V2, 40, 8, 64, w_eff, inv_freq, 0.015625, cw.R_CIRC,
            peak_logit=16384.0 if li < 30 else 65536.0,
        )
        for li in range(40)
    ]
    pool_uni = PreStepRingPool(cw.POOL_WIRES, cw.R_CIRC)
    pool_out = PreStepRingPool(cw.OUT_POOL_WIRES[:-1] + OUT_POOL_EXT_W, cw.R_CIRC, write_once=True)

    compile_parser_layers_v2(attns, banks, pool_uni)
    compile_alu_layers(banks, pool_uni, s0=11)
    compile_outputter_layers_v2(attns, banks, pool_uni, pool_out)

    actual_k = K_DIRS_V2
    E = E_full[:, :actual_k].contiguous()
    W_lm = build_lm_head_circuit_v2(E.shape[0], actual_k, spec, logit_boost=logit_boost)
    layer_mats = []
    nnz = int((E != 0).sum().item()) + int((W_lm != 0).sum().item())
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
    return spec, E, W_lm, layer_mats, actual_k, rope_info, nnz


@torch.no_grad()
def graft_granite_v2_model(model: AutoModelForCausalLM, tokenizer, calib: dict, delta: float = 0.55) -> Dict:
    """Graft the v2 Base-1000 multi-digit BPE ALU into Granite 4.2 3B in-place (zero gradients, zero hooks)."""
    t0 = time.time()
    orig_params = sum(p.numel() for p in model.parameters())
    dtype = model.dtype
    dev = next(model.parameters()).device
    d_orig = model.config.hidden_size

    spec, E, W_lm, layer_mats, K, _rope_info, nnz = compile_granite_v2_circuit(
        tokenizer, pass_delta=delta, step_delta=delta, logit_boost=12000.0
    )
    max_kv = max(m["used_kv"] for m in layer_mats)
    max_neu = max(m["neurons"] for m in layer_mats)
    rms_in, rms_post = calib["rms_in_med"], calib["rms_post_med"]

    d_new = d_orig + K
    c_sl = slice(d_orig, d_new)
    rms_scale_nl = math.sqrt(d_orig / d_new)
    emb_w = model.model.embed_tokens.weight
    emb_ext = torch.zeros((emb_w.shape[0], d_new), dtype=dtype, device=dev)
    emb_ext[:, :d_orig] = emb_w
    emb_ext[: E.shape[0], c_sl] = (E.float().to(dev) * cw.M0).to(dtype)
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
        mlp.hidden_size, mlp.intermediate_size = d_new, 8192 + max_neu

        q_nl = torch.cat([sa.q_proj.weight, torch.zeros((2560, K), dtype=dtype, device=dev)], dim=1)
        k_nl = torch.cat([sa.k_proj.weight, torch.zeros((512, K), dtype=dtype, device=dev)], dim=1)
        v_nl = torch.cat([sa.v_proj.weight, torch.zeros((512, K), dtype=dtype, device=dev)], dim=1)
        o_nl = torch.cat([sa.o_proj.weight, torch.zeros((K, 2560), dtype=dtype, device=dev)], dim=0)
        g_nl = torch.cat([mlp.gate_proj.weight, torch.zeros((8192, K), dtype=dtype, device=dev)], dim=1)
        u_nl = torch.cat([mlp.up_proj.weight, torch.zeros((8192, K), dtype=dtype, device=dev)], dim=1)
        d_nl = torch.cat([mlp.down_proj.weight, torch.zeros((K, 8192), dtype=dtype, device=dev)], dim=0)

        in_w = torch.zeros(d_new, dtype=dtype, device=dev)
        in_w[:d_orig] = (layer.input_layernorm.weight.float() * rms_scale_nl).to(dtype)
        in_w[c_sl] = torch.tensor(1.20 * float(rms_in[li].item()) * rms_scale_nl / cw.M0, dtype=dtype, device=dev)
        post_w = torch.zeros(d_new, dtype=dtype, device=dev)
        post_w[:d_orig] = (layer.post_attention_layernorm.weight.float() * rms_scale_nl).to(dtype)
        post_w[c_sl] = torch.tensor(1.20 * float(rms_post[li].item()) * rms_scale_nl / cw.M0, dtype=dtype, device=dev)
        layer.input_layernorm.weight = nn.Parameter(in_w, requires_grad=False)
        layer.post_attention_layernorm.weight = nn.Parameter(post_w, requires_grad=False)

        ukv = lm["used_kv"]
        q_ext = torch.zeros((320 * max_kv, d_new), dtype=dtype, device=dev)
        k_ext = torch.zeros((64 * max_kv, d_new), dtype=dtype, device=dev)
        v_ext = torch.zeros((64 * max_kv, d_new), dtype=dtype, device=dev)
        o_ext = torch.zeros((d_new, 320 * max_kv), dtype=dtype, device=dev)
        if ukv > 0:
            q_ext[: 320 * ukv, c_sl] = lm["Q"].float().to(dev).to(dtype)
            k_ext[: 64 * ukv, c_sl] = lm["K"].float().to(dev).to(dtype)
            v_ext[: 64 * ukv, c_sl] = lm["V"].float().to(dev).to(dtype)
            o_ext[c_sl, : 320 * ukv] = (lm["O"].float().to(dev) * cw.M0).to(dtype)
        sa.q_proj.weight = nn.Parameter(torch.cat([q_nl, q_ext], dim=0), requires_grad=False)
        sa.k_proj.weight = nn.Parameter(torch.cat([k_nl, k_ext], dim=0), requires_grad=False)
        sa.v_proj.weight = nn.Parameter(torch.cat([v_nl, v_ext], dim=0), requires_grad=False)
        sa.o_proj.weight = nn.Parameter(torch.cat([o_nl, o_ext], dim=1), requires_grad=False)

        nn_c = lm["neurons"]
        g_ext = torch.zeros((max_neu, d_new), dtype=dtype, device=dev)
        u_ext = torch.zeros((max_neu, d_new), dtype=dtype, device=dev)
        d_ext = torch.zeros((d_new, max_neu), dtype=dtype, device=dev)
        if nn_c > 0:
            g_ext[:nn_c, c_sl] = lm["G"].float().to(dev).to(dtype)
            u_ext[:nn_c, c_sl] = lm["U"].float().to(dev).to(dtype)
            d_ext[c_sl, :nn_c] = (lm["D"].float().to(dev) * cw.M0).to(dtype)
        mlp.gate_proj.weight = nn.Parameter(torch.cat([g_nl, g_ext], dim=0), requires_grad=False)
        mlp.up_proj.weight = nn.Parameter(torch.cat([u_nl, u_ext], dim=0), requires_grad=False)
        mlp.down_proj.weight = nn.Parameter(torch.cat([d_nl, d_ext], dim=1), requires_grad=False)

    lm_nl = torch.cat([model.lm_head.weight, torch.zeros((model.lm_head.weight.shape[0], K), dtype=dtype, device=dev)], dim=1)
    lm_nl[: W_lm.shape[0], c_sl] = W_lm.float().to(dev).to(dtype)
    fn_w = torch.zeros(d_new, dtype=dtype, device=dev)
    fn_w[:d_orig] = (model.model.norm.weight.float() * rms_scale_nl).to(dtype)
    fn_w[c_sl] = torch.tensor(1.20 * float(calib["rms_final_med"]) * rms_scale_nl / cw.M0, dtype=dtype, device=dev)
    model.model.norm.weight = nn.Parameter(fn_w, requires_grad=False)
    model.lm_head.weight = nn.Parameter(lm_nl, requires_grad=False)

    new_params = sum(p.numel() for p in model.parameters())
    return {
        "regime": "regime2_ortho_v2_bpe_chunks",
        "d_orig": d_orig,
        "d_new": d_new,
        "K": K,
        "max_kv_added": max_kv,
        "max_neurons_added": max_neu,
        "total_circuit_kv_heads": sum(m["used_kv"] for m in layer_mats),
        "total_circuit_neurons": sum(m["neurons"] for m in layer_mats),
        "orig_total_params": orig_params,
        "new_total_params": new_params,
        "added_dense_params": new_params - orig_params,
        "circuit_nonzero_params": nnz,
        "circuit_nonzero_pct_of_orig": round(100.0 * nnz / orig_params, 5),
        "graft_elapsed_sec": round(time.time() - t0, 2),
    }
