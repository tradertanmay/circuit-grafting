"""Unified deterministic numeric/operator vocabulary analyzer for Granite 4.2, Qwen 3.5, and Gemma 4."""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class TokenSpec:
    space_id: int
    minus_bare_id: int
    minus_space_id: Optional[int]
    num_tokens: Dict[Tuple[int, int, int, int], int]  # (length 1..3, d2, d1, d0) -> token_id
    id_to_num: Dict[int, Tuple[int, int, int, int]]   # token_id -> (length, d2, d1, d0)
    plus_ids: List[int]
    minus_ids: List[int]
    mul_ids: List[int]
    eq_ids: List[int]
    space_ids: List[int]
    max_chunk_len: int  # 3 for Granite 4.2 (1-3 digit BPE), 1 for Qwen 3.5 / Gemma 4 (1-digit BPE)


def build_token_spec(tokenizer) -> TokenSpec:
    vocab = tokenizer.get_vocab()
    num_tokens: Dict[Tuple[int, int, int, int], int] = {}
    id_to_num: Dict[int, Tuple[int, int, int, int]] = {}

    plus_ids, minus_ids, mul_ids, eq_ids, space_ids = [], [], [], [], []
    minus_bare_id = None
    minus_space_id = None
    space_id = None

    for tok_str, tid in vocab.items():
        # Decode single token cleanly via tokenizer to avoid ByteLevel / SentencePiece glyph mismatches
        decoded = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        # Strict ASCII check (exclude superscripts like ², fullwidth digits, etc.)
        if decoded and all("0" <= ch <= "9" for ch in decoded) and 1 <= len(decoded) <= 3:
            # Verify round-trip or canonical raw token (no leading space)
            if not tok_str.startswith(("Ġ", "▁", " ")):
                L = len(decoded)
                padded = decoded.zfill(3)
                key = (L, int(padded[0]), int(padded[1]), int(padded[2]))
                if key not in num_tokens:
                    num_tokens[key] = tid
                    id_to_num[tid] = key

        if decoded == " ":
            space_ids.append(tid)
            if tok_str in ("Ġ", "▁", " "):
                space_id = tid
        elif decoded in ("+", " +"):
            plus_ids.append(tid)
        elif decoded in ("-", " -"):
            minus_ids.append(tid)
            if decoded == "-" and not tok_str.startswith(("Ġ", "▁")):
                minus_bare_id = tid
            elif decoded == " -":
                minus_space_id = tid
        elif decoded in ("*", " *", "×", " ×"):
            mul_ids.append(tid)
        elif decoded in ("=", " ="):
            eq_ids.append(tid)

    if space_id is None and space_ids:
        space_id = space_ids[0]
    assert space_id is not None and minus_bare_id is not None, "Missing space or minus token!"

    has_3digit = all((3, i // 100, (i // 10) % 10, i % 10) in num_tokens for i in range(1000))
    has_2digit = all((2, 0, i // 10, i % 10) in num_tokens for i in range(100))
    has_1digit = all((1, 0, 0, i) in num_tokens for i in range(10))
    assert has_1digit, "Tokenizer missing single ASCII digits 0..9!"
    max_chunk_len = 3 if (has_3digit and has_2digit) else 1

    return TokenSpec(
        space_id=space_id,
        minus_bare_id=minus_bare_id,
        minus_space_id=minus_space_id,
        num_tokens=num_tokens,
        id_to_num=id_to_num,
        plus_ids=sorted(set(plus_ids)),
        minus_ids=sorted(set(minus_ids)),
        mul_ids=sorted(set(mul_ids)),
        eq_ids=sorted(set(eq_ids)),
        space_ids=sorted(set(space_ids)),
        max_chunk_len=max_chunk_len,
    )
