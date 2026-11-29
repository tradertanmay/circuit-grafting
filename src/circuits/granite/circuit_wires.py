"""Register layout, 51 integer BPE length compositions, and embedding tag builder (100% BF16 complement-pure)."""
import os as _os
import sys as _sys
from typing import List, Tuple
import torch

if (__package__ or "").startswith("circuit_grafting."):
    from .granite_token_map import TokenSpec
else:
    _THIS_DIR = _os.path.dirname(_os.path.abspath(__file__))
    if _THIS_DIR not in _sys.path:
        _sys.path.insert(0, _THIS_DIR)
    from granite_token_map import TokenSpec

M0 = 0.0625  # 1/16 physical residual scale: perturbs NL RMSNorm by < 0.05%

# Group 1: Initial token tags & exact complement gates (0..22) written in embed_tokens
R_CIRC = 0
R_GATE = 1
IS_NUM = 2
NUM_LEN = 3
IN_D0 = 4
IN_D1 = 5
IN_D2 = 6
OP_ADD = 7
OP_SUB_CAND = 8
OP_MUL = 9
MINUS_SPACED = 10
IS_SPACE = 11
IS_EQ = 12
EQ_NEEDS_SPACE = 13
BAD_PRE_NUM = 14
BAD_PRE_SMINUS = 15
IS_CHAIN_OP = 16
IS_1DIG = 17
IS_BARE_MINUS = 18
NOT_SUB_CAND = 19   # 0.000000 on OP_SUB_CAND, 1.0 elsewhere
NOT_SPACE = 20      # 0.000000 on IS_SPACE, 1.0 elsewhere
NOT_EQ = 21         # 0.000000 on IS_EQ, 1.0 elsewhere
NOT_OUT_TOK = 22    # 0.000000 on IS_OUT_TOK, 1.0 elsewhere
NOT_NUM = 23        # 0.000000 on IS_NUM, 1.0 elsewhere

# Group 2: Disambiguated operator/boundary, complement gates & parsed operands (24..53)
NUM_AFTER_BINOP = 24
OP_SUB = 25
IS_BIN_OP = 26
NOT_BIN_OP = 27     # 0.000000 on IS_BIN_OP (computed via mstep in L1->L2)
NOT_ANCHOR = 28     # 0.000000 on IS_BIN_OP or IS_EQ (computed via mstep in L1->L2)
IS_UMINUS = 29
SPACE_AFTER_BINOP = 30
A_BND_OK = 31
B_BND_ANY = 32
B_CODE_1 = 33
B_CODE_2 = 34
B_CODE_3 = 35
B_UMIN = 36
X_VALID = 37        # B_VALID on IS_EQ
X_NEG = 38          # B_NEG on IS_EQ
X_DIGS = [39, 40, 41, 42, 43, 44]      # B_0..5 on IS_EQ
A_EQ_DIGS = [45, 46, 47, 48, 49, 50]   # A_0..5 fetched onto IS_EQ in L10
A_EQ_NEG = 51
VALID_EQ = 52
NOT_VEQ = 53        # 0.000000 on VALID_EQ == 1, 1.0 elsewhere (computed via mstep in L10->L11)

# Group 3: ALU answer & outputter state (54..67)
ANS_DIGS = [54, 55, 56, 57, 58, 59, 60]
ANS_NEG = 61
ANS_LEN = 62
IS_OUT_TOK = 63
ACTIVE_OUT = 64
NOT_HEQ = 65        # 0.000000 on VALID_EQ + ACTIVE_OUT == 1, 1.0 elsewhere (computed via mstep in L35->L36)
EMITTED_DIGS = 66
EMITTED_MINUS = 67
MUL_OVF = 68        # 0.000000 when in-envelope, >=1.0 when OP_MUL & deg(A)+deg(B)>=6

# Group 4: Scratchpad (69..212 = 144 logic wires) + Virgin FR_WIRES (213..307 = 95) + Virgin GO_WIRES (308..347 = 40) + Virgin RAW_FETCH (348..503 = 156)
SCRATCH = list(range(69, 213))
FR_WIRES = list(range(213, 308))
GO_WIRES = list(range(308, 348))
RAW_FETCH = list(range(348, 504))

# Final output logit wires (504..515 = 12 dedicated write-once wires read ONLY by lm_head)
OUT_SPACE_W = 504
OUT_MINUS_W = 505
OUT_DIGIT_W = list(range(506, 516))

# Virgin Outputter scratch (516..575 = 60), virgin Outputter fetch (576..679 = 104), & virgin write-once Outputter pre-step pool (680..819 = 140)
OUT_SCRATCH = list(range(516, 576))
OUT_RAW_FETCH = list(range(576, 680))
OUT_POOL_WIRES = list(range(680, 820))

# Reusable positive-coherent pre-step pool for Parser+ALU (820..1049; trimmed to max_used_wire + 1 at compile time!)
POOL_WIRES = list(range(820, 1050))
K_DIRS = 1050


def enumerate_num_length_patterns(max_digits: int = 6, max_chunk: int = 3) -> List[Tuple[int, ...]]:
    pats: List[Tuple[int, ...]] = []

    def _rec(cur: List[int], total: int):
        if 1 <= total <= max_digits:
            pats.append(tuple(cur))
        if total == max_digits:
            return
        for c in range(1, min(max_chunk, max_digits - total) + 1):
            cur.append(c)
            _rec(cur, total + c)
            cur.pop()

    _rec([], 0)
    return pats


def build_embedding_tags(tokenizer, spec: TokenSpec) -> torch.Tensor:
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

    clean_delim_strs = {
        " ", "\n", "\n\n", " \n", "\t", "(", " (", "[\n", "=", " =", ":", " :",
        "$", " $", "<|im_start|>", "<think>",
    }
    chain_op_strs = {
        "+", " +", "-", " -", "*", " *", "×", " ×", "/", " /", "÷", " ÷", "^", " ^", "%", " %",
    }
    bad_sminus_extra = {".", " ."}

    for tok_str, tid in vocab.items():
        dec = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        if dec in clean_delim_strs or tok_str in ("<|im_start|>", "<think>", "<|begin_of_text|>"):
            E[tid, BAD_PRE_NUM] = 0.0
        if dec in chain_op_strs:
            E[tid, IS_CHAIN_OP] = 1.0
            E[tid, BAD_PRE_SMINUS] = 1.0
        if dec in bad_sminus_extra:
            E[tid, BAD_PRE_SMINUS] = 1.0

    for tid, (L, d2, d1, d0) in spec.id_to_num.items():
        E[tid, IS_NUM] = 1.0
        E[tid, NOT_NUM] = 0.0
        E[tid, NUM_LEN] = float(L)
        if L == 1:
            E[tid, IN_D0] = float(d0)
            E[tid, IS_1DIG] = 1.0
            E[tid, IS_OUT_TOK] = 1.0
            E[tid, NOT_OUT_TOK] = 0.0
        elif L == 2:
            E[tid, IN_D0] = float(d0)
            E[tid, IN_D1] = float(d1)
        elif L == 3:
            E[tid, IN_D0] = float(d0)
            E[tid, IN_D1] = float(d1)
            E[tid, IN_D2] = float(d2)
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
        dec = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        if dec.startswith(" "):
            E[tid, EQ_NEEDS_SPACE] = 1.0

    return E
