"""Register layout and embedding tag builder for Qwen 3.5 4B (strict 1-digit BPE + differential tied-embedding readout)."""
import os as _os
import sys as _sys
import torch

if (__package__ or "").startswith("circuit_grafting."):
    from ..granite.granite_token_map import TokenSpec
else:
    _REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
    for _d in (
        _os.path.join(_REPO_ROOT, "src", "primitives"),
        _os.path.join(_REPO_ROOT, "src", "circuits", "granite"),
        _os.path.dirname(_os.path.abspath(__file__)),
    ):
        if _d not in _sys.path:
            _sys.path.insert(0, _d)
    from granite_token_map import TokenSpec

M0 = 2.0 ** -9  # 1/512 (~0.001953): perturbs Qwen 3.5 Layer-0 embedding RMS (0.0131) by < 0.015%!

# Group 1: Initial token tags & pure 0x0000 complement gates (0..24) written in embed_tokens
R_CIRC = 0
R_GATE = 1
IS_NUM = 2
IN_D0 = 3
IN_BIT = [4, 5, 6, 7]  # Binary bits 0..3 of single ASCII digit '0'..'9'!
OP_ADD = 8
OP_SUB_CAND = 9
OP_MUL = 10
MINUS_SPACED = 11
IS_BARE_MINUS = 12
IS_SPACE = 13
IS_EQ = 14
EQ_NEEDS_SPACE = 15
BAD_PRE_NUM = 16
BAD_PRE_SMINUS = 17
IS_CHAIN_OP = 18
IS_OUT_TOK = 19
NOT_SUB_CAND = 20
NOT_SPACE = 21
NOT_EQ = 22
NOT_OUT_TOK = 23
NOT_NUM = 24

# Group 2: Differential Tied-Embedding Readout Pairs (25..48)
# In embed_tokens, tid_k gets +1.0 on BOTH OUT_POS[k] and OUT_NEG[k]; final norm has (+G_final, -G_final) -> exact 0.000000 when inactive!
OUT_SPACE_W = 25
OUT_MINUS_W = 26
OUT_DIGIT_W = list(range(27, 37))  # 27..36
OUT_POS = [OUT_SPACE_W, OUT_MINUS_W] + OUT_DIGIT_W  # 12 positive readout wires (25..36)
OUT_NEG = list(range(37, 49))                       # 12 untouched reference wires (37..48)

# Group 3: Disambiguated operator/boundary, complements & parsed operands (49..105)
NUM_AFTER_BINOP = 49
OP_SUB = 50
IS_BIN_OP = 51
NOT_BIN_OP = 52
NOT_ANCHOR = 53
IS_UMINUS = 54
SPACE_AFTER_BINOP = 55
B_CODE_3 = 56
A_VALID = 57
A_NEG = 58
A_DIGS = [59, 60, 61, 62, 63, 64]
X_VALID = 65
X_NEG = 66
X_DIGS = [67, 68, 69, 70, 71, 72]
A_EQ_DIGS = [73, 74, 75, 76, 77, 78]
A_EQ_BITS = [[79 + 4 * i + u for u in range(4)] for i in range(6)]  # 79..102 (24 wires)
A_EQ_NEG = 103
VALID_EQ = 104
NOT_VEQ = 105

# Group 4: ALU answer & Emitter state (106..147)
ANS_DIGS = [106, 107, 108, 109, 110, 111, 112]
ANS_NEG = 113
ANS_LEN = 114
ANS_LEN_OH = list(range(115, 122))  # 115..121 (7 binary one-hot wires for ANS_LEN == 1..7)
ANS_BITS = [[122 + 4 * k + u for u in range(4)] for k in range(7)]  # 122..149 (28 binary bit wires)
VEQ_CLEAN = 150
VEQ_SP = 151
MUL_OVF = 152

# Group 5: Virgin write-once & scratch pools
SCRATCH = list(range(153, 313))              # 160 logic wires (ALU uses 0..101; Parser uses 105..155)
GO_WIRES = list(range(313, 363))             # 50 pure complement gates
FR_WIRES = list(range(363, 463))             # 100 virgin write-once fetch-ref wires
RAW_FETCH = list(range(463, 1763))           # 1300 virgin write-once shifted wires
OUT_SCRATCH = list(range(1763, 1863))        # 100 emitter scratch & complement wires
OUT_POOL_WIRES = list(range(1863, 1963))     # 100 emitter virgin write-once pre-step wires
PARSER_POOL_WIRES = list(range(1963, 2313))  # 350 parser virgin write-once pre-step wires
POOL_WIRES = list(range(2313, 2613))         # 300 ALU pre-step ring wires (trimmed to actual_k!)
K_DIRS = 2613


def build_qwen35_embedding_tags(tokenizer, spec: TokenSpec) -> torch.Tensor:
    vocab = tokenizer.get_vocab()
    vocab_size = max(max(vocab.values()) + 1, len(tokenizer))
    E = torch.zeros((vocab_size, K_DIRS), dtype=torch.float64)

    E[:, R_CIRC] = 1.0
    E[:, R_GATE] = 1.0
    E[:, BAD_PRE_NUM] = 1.0
    E[:, NOT_SUB_CAND] = 1.0
    E[:, NOT_SPACE] = 1.0
    E[:, NOT_EQ] = 1.0
    E[:, NOT_OUT_TOK] = 1.0
    E[:, NOT_NUM] = 1.0

    clean_delim_strs = {" ", "\n", "\n\n", " \n", "\t", "(", " (", "[\n", "=", " =", ":", " :", "$", " $", "<|im_start|>", "<think>"}
    chain_op_strs = {"+", " +", "-", " -", "*", " *", "×", " ×", "/", " /", "÷", " ÷", "^", " ^", "%", " %"}

    for tok_str, tid in vocab.items():
        dec = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        if dec in clean_delim_strs or tok_str in ("<|im_start|>", "<think>", "<|endoftext|>"):
            E[tid, BAD_PRE_NUM] = 0.0
        if dec in chain_op_strs:
            E[tid, IS_CHAIN_OP] = 1.0
            E[tid, BAD_PRE_SMINUS] = 1.0
        if dec in (".", " ."):
            E[tid, BAD_PRE_SMINUS] = 1.0

    for tid, (L, _d2, _d1, d0) in spec.id_to_num.items():
        assert L == 1, f"Expected strict 1-digit BPE, got L={L} for tid={tid}"
        E[tid, IS_NUM] = 1.0
        E[tid, NOT_NUM] = 0.0
        E[tid, IN_D0] = float(d0)
        for u in range(4):
            E[tid, IN_BIT[u]] = float((d0 >> u) & 1)
        E[tid, IS_OUT_TOK] = 1.0
        E[tid, NOT_OUT_TOK] = 0.0
        E[tid, BAD_PRE_NUM] = 1.0
        E[tid, BAD_PRE_SMINUS] = 1.0

    for tid in spec.plus_ids:
        E[tid, OP_ADD] = 1.0
    for tid in spec.minus_ids:
        E[tid, OP_SUB_CAND] = 1.0
        E[tid, NOT_SUB_CAND] = 0.0
        if tid == spec.minus_space_id:
            E[tid, MINUS_SPACED] = 1.0
        if tid == spec.minus_bare_id:
            E[tid, IS_BARE_MINUS] = 1.0
            E[tid, IS_OUT_TOK] = 1.0
            E[tid, NOT_OUT_TOK] = 0.0
    for tid in spec.mul_ids:
        E[tid, OP_MUL] = 1.0
    for tid in spec.space_ids:
        if tid == spec.space_id:
            E[tid, IS_SPACE] = 1.0
            E[tid, NOT_SPACE] = 0.0
            E[tid, IS_OUT_TOK] = 1.0
            E[tid, NOT_OUT_TOK] = 0.0
    for tid in spec.eq_ids:
        E[tid, IS_EQ] = 1.0
        E[tid, NOT_EQ] = 0.0
        if tokenizer.decode([tid], clean_up_tokenization_spaces=False).startswith(" "):
            E[tid, EQ_NEEDS_SPACE] = 1.0

    # Differential tied-embedding pairs (OUT_POS[k], OUT_NEG[k]) = (+4.0, +4.0) -> physical (+2^-7, +2^-7) on 12 output tokens!
    out_tids = [spec.space_id, spec.minus_bare_id] + [spec.num_tokens[(1, 0, 0, d)] for d in range(10)]
    for k, tid in enumerate(out_tids):
        E[tid, OUT_POS[k]] = 4.0
        E[tid, OUT_NEG[k]] = 4.0

    return E
