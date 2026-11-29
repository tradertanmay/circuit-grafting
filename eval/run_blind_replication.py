#!/usr/bin/env python3
"""Independent Clean-Room Blind Replication Suite for Subspace-Grafted Arithmetic Circuits.

Auditor isolation guarantees:
  - Zero imports, reads, or path references to compiler modules (`circuits` / `circuit_grafting.circuits`).
  - Relies exclusively on `apply_frozen_patch.py`, `patches/*.safetensors`,
    `patches/patch_manifest.json`, and locally cached HuggingFace models/datasets.
  - Executes each model in an isolated child subprocess so Metal/MPS virtual memory
    and swap pages are fully reclaimed by the OS between models.
  - Implements Wilson (1927) 95% confidence intervals and Tango (1998) asymptotic score
    one-sided 95% noninferiority tests from first principles.
"""

import argparse
import collections
import gc
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 0. STRICT CLEAN-ROOM ISOLATION ASSERTIONS
# ---------------------------------------------------------------------------
CLEAN_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PATCHES_DIR = os.environ.get("PATCHES_DIR", os.path.join(CLEAN_ROOT, "patches"))
if PATCHES_DIR not in sys.path:
    sys.path.insert(0, PATCHES_DIR)
STAGE_CACHE_PATH = os.path.join(CLEAN_ROOT, ".stage_cache.json")
OUT_JSON_PATH = os.path.join(CLEAN_ROOT, "eval", "clean_room_audit_reproduced.json")

_FORBIDDEN_COMPILER_MODS = ("circuits.", "circuit_grafting.circuits")
assert not any(m.startswith(_FORBIDDEN_COMPILER_MODS) for m in sys.modules), "Compiler module loaded at startup"
if "--allow-download" in sys.argv:
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["HF_DATASETS_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
else:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
_LOCAL_ONLY = os.environ.get("HF_HUB_OFFLINE", "1") == "1"

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from apply_frozen_patch import (
    load_grafted_granite_from_patch,
    load_grafted_qwen35_from_patch,
    load_qwen35_causal_lm_standalone,
)

assert not any(m.startswith(_FORBIDDEN_COMPILER_MODS) for m in sys.modules), "Compiler module loaded after imports"

EVAL_SEEDS = (31415926, 27182818)
Z_95_TWO_SIDED = 1.959963984540054   # Phi^{-1}(0.975)
Z_95_ONE_SIDED = 1.6448536269514722  # Phi^{-1}(0.95)


# ---------------------------------------------------------------------------
# 1. INDEPENDENT STATISTICAL IMPLEMENTATIONS (WILSON 1927 & TANGO 1998)
# ---------------------------------------------------------------------------
def wilson_ci_95(k: int, n: int, z: float = Z_95_TWO_SIDED) -> Tuple[float, float]:
    """Two-sided 95% Wilson score confidence interval for binomial proportion k/n."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k < 0 or k > n:
        raise ValueError(f"Invalid k={k} for n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    rad = (z / denom) * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))
    lo = 0.0 if k == 0 else max(0.0, center - rad)
    hi = 1.0 if k == n else min(1.0, center + rad)
    return (lo, hi)


def _tango_phi_mle(n: int, b10: int, b01: int, delta: float) -> float:
    """Constrained MLE of pi_10 under H0: pi_01 - pi_10 = delta (Tango 1998, Eq. 5)."""
    a = 2.0 * n
    b = 2.0 * n * delta - b01 * (1.0 + delta) - b10 * (1.0 - delta)
    c = -b10 * delta * (1.0 - delta)
    disc = max(0.0, b * b - 4.0 * a * c)
    phi = (-b + math.sqrt(disc)) / (2.0 * a)
    lo = max(0.0, -delta)
    hi = 0.5 * (1.0 - delta)
    return min(max(phi, lo), hi)


def tango_score_z(n: int, b10: int, b01: int, delta: float) -> float:
    """Tango (1998) score statistic Z(delta) for Delta = p_Graft - p_Base = pi_01 - pi_10."""
    phi = _tango_phi_mle(n, b10, b01, delta)
    var_num = max(0.0, 2.0 * phi + delta * (1.0 - delta))
    num = (b01 - b10) - n * delta
    if var_num <= 1e-30:
        if abs(num) <= 1e-15:
            return 0.0
        return math.copysign(1e15, num)
    return num / math.sqrt(n * var_num)


def tango_paired_noninferiority(
    b11: int, b10: int, b01: int, b00: int, margin: float
) -> Dict[str, Any]:
    """Independent from-scratch Tango (1998) paired score CI and noninferiority test."""
    n = b11 + b10 + b01 + b00
    assert n > 0 and margin > 0.0
    p_base = (b11 + b10) / n
    p_graft = (b11 + b01) / n
    diff = (b01 - b10) / n

    z_ni = tango_score_z(n, b10, b01, -margin)
    p_val_one_sided = 0.5 * math.erfc(z_ni / math.sqrt(2.0))

    if b10 == n:
        lb_95_one_sided = -1.0
    else:
        lo, hi = -1.0 + 1e-15, diff
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if tango_score_z(n, b10, b01, mid) > Z_95_ONE_SIDED:
                lo = mid
            else:
                hi = mid
        lb_95_one_sided = 0.5 * (lo + hi)

    if b10 == n:
        ci95_lo = -1.0
    else:
        lo, hi = -1.0 + 1e-15, diff
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if tango_score_z(n, b10, b01, mid) > Z_95_TWO_SIDED:
                lo = mid
            else:
                hi = mid
        ci95_lo = 0.5 * (lo + hi)

    if b01 == n:
        ci95_hi = 1.0
    else:
        lo, hi = diff, 1.0 - 1e-15
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if tango_score_z(n, b10, b01, mid) > -Z_95_TWO_SIDED:
                lo = mid
            else:
                hi = mid
        ci95_hi = 0.5 * (lo + hi)

    return {
        "N": n,
        "b11": b11,
        "b10_base_only": b10,
        "b01_graft_only": b01,
        "b00": b00,
        "base_acc": p_base,
        "graft_acc": p_graft,
        "base_wilson_95": list(wilson_ci_95(b11 + b10, n)),
        "graft_wilson_95": list(wilson_ci_95(b11 + b01, n)),
        "diff_graft_minus_base": diff,
        "diff_pp": diff * 100.0,
        "margin": margin,
        "margin_pp": margin * 100.0,
        "tango_z_at_neg_margin": z_ni,
        "tango_p_one_sided": p_val_one_sided,
        "tango_95_lower_bound_one_sided": lb_95_one_sided,
        "tango_95_lower_bound_pp": lb_95_one_sided * 100.0,
        "tango_95_two_sided_ci": [ci95_lo, ci95_hi],
        "noninferior_95": bool(lb_95_one_sided > -margin),
    }


def _self_test_statistics() -> None:
    res0 = tango_paired_noninferiority(160, 0, 0, 40, margin=0.03)
    exact_zero_lb = -(Z_95_ONE_SIDED ** 2) / (200.0 + Z_95_ONE_SIDED ** 2)
    assert abs(res0["tango_95_lower_bound_one_sided"] - exact_zero_lb) < 1e-10
    assert res0["noninferior_95"] is True
    r_a = tango_paired_noninferiority(150, 3, 7, 40, margin=0.03)
    r_b = tango_paired_noninferiority(150, 7, 3, 40, margin=0.03)
    assert abs(r_a["tango_95_two_sided_ci"][0] + r_b["tango_95_two_sided_ci"][1]) < 1e-10
    assert abs(r_a["tango_95_two_sided_ci"][1] + r_b["tango_95_two_sided_ci"][0]) < 1e-10
    w0 = wilson_ci_95(0, 1000)
    assert w0[0] == 0.0 and abs(w0[1] - (Z_95_TWO_SIDED ** 2) / (1000.0 + Z_95_TWO_SIDED ** 2)) < 1e-12


# ---------------------------------------------------------------------------
# 2. SHA-256 FROZEN PATCH VERIFICATION
# ---------------------------------------------------------------------------
def verify_patch_manifest(manifest_path: str) -> Dict[str, Any]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    verified = {}
    for key, entry in manifest.items():
        pfile = entry["patch_file"] if os.path.isabs(entry["patch_file"]) else os.path.join(PATCHES_DIR, os.path.basename(entry["patch_file"]))
        h = hashlib.sha256()
        nbytes = 0
        with open(pfile, "rb") as pf:
            while True:
                chunk = pf.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
                nbytes += len(chunk)
        digest = h.hexdigest()
        sha_match = (digest == entry["sha256"])
        bytes_match = (nbytes == entry["bytes"])
        assert sha_match, f"SHA-256 mismatch on {key}: {digest} != {entry['sha256']}"
        assert bytes_match, f"Byte size mismatch on {key}: {nbytes} != {entry['bytes']}"
        verified[key] = {
            "base_model_id": entry["base_model_id"],
            "patch_file": pfile,
            "expected_sha256": entry["sha256"],
            "computed_sha256": digest,
            "sha256_match": sha_match,
            "expected_bytes": entry["bytes"],
            "computed_bytes": nbytes,
            "bytes_match": bytes_match,
            "K": entry["K"],
            "nnz": entry["nnz"],
        }
    return verified


# ---------------------------------------------------------------------------
# 3. INDEPENDENTLY SEEDED BENCHMARK CONSTRUCTION
# ---------------------------------------------------------------------------
def _num_digits(x: int) -> int:
    return len(str(abs(x)))


def _deg(x: int) -> int:
    return _num_digits(x) - 1


def _sample_int_with_digits(rng: random.Random, d: int, allow_zero: bool = False) -> int:
    if d == 1:
        lo = 0 if allow_zero else 1
        return rng.randint(lo, 9)
    return rng.randint(10 ** (d - 1), (10 ** d) - 1)


def build_blind_arithmetic_suite() -> List[Dict[str, Any]]:
    """Generate N = 600 unseen signed 1-6 digit arithmetic prompts across 2 fixed evaluation seeds."""
    prose_prefixes = [
        "Audit check: the balance is ",
        "Verification step: the net figure is ",
        "Warehouse ledger shows ",
        "Independent tally: compute ",
        "Reconciliation entry: ",
    ]
    colon_prefixes = [
        "Result: ",
        "Total: ",
        "Output: ",
        "Value: ",
        "Check: ",
    ]
    templates = [
        "bare_spaced",
        "bare_notrail",
        "prose_prefix",
        "colon_prefix",
        "unicode_mul",
        "compact_pos_rhs",
    ]
    items: List[Dict[str, Any]] = []
    seen_prompts = set()

    for seed in EVAL_SEEDS:
        rng = random.Random(seed)
        for tpl in templates:
            count = 0
            while count < 50:
                if tpl == "unicode_mul":
                    op = "*"
                else:
                    op = rng.choice(["+", "-", "*"])

                if op == "*":
                    valid_pairs = [
                        (da, db) for da in range(1, 7) for db in range(1, 7) if (da - 1) + (db - 1) <= 5
                    ]
                    da, db = rng.choice(valid_pairs)
                else:
                    da = rng.randint(1, 6)
                    db = rng.randint(1, 6)

                mag_a = _sample_int_with_digits(rng, da, allow_zero=(rng.random() < 0.05))
                mag_b = _sample_int_with_digits(rng, db, allow_zero=(rng.random() < 0.05))

                sign_a = -1 if (mag_a > 0 and rng.random() < 0.35) else 1
                if tpl == "compact_pos_rhs":
                    sign_b = 1
                else:
                    sign_b = -1 if (mag_b > 0 and rng.random() < 0.35) else 1

                a = sign_a * mag_a
                b = sign_b * mag_b
                assert abs(a) <= 999_999 and abs(b) <= 999_999
                if op == "*":
                    assert _deg(a) + _deg(b) <= 5

                ans = a + b if op == "+" else (a - b if op == "-" else a * b)

                if tpl == "bare_spaced":
                    prompt = f"{a} {op} {b} = "
                elif tpl == "bare_notrail":
                    prompt = f"{a} {op} {b} ="
                elif tpl == "prose_prefix":
                    pref = rng.choice(prose_prefixes)
                    prompt = f"{pref}{a} {op} {b} = "
                elif tpl == "colon_prefix":
                    pref = rng.choice(colon_prefixes)
                    prompt = f"{pref}{a} {op} {b} = "
                elif tpl == "unicode_mul":
                    prompt = f"{a} × {b} = "
                elif tpl == "compact_pos_rhs":
                    assert b >= 0
                    prompt = f"{a}{op}{b}="
                else:
                    raise ValueError(tpl)

                if prompt in seen_prompts:
                    continue
                seen_prompts.add(prompt)
                items.append({
                    "id": len(items),
                    "seed": seed,
                    "template": tpl,
                    "op": op,
                    "a": a,
                    "b": b,
                    "deg_sum": _deg(a) + _deg(b),
                    "max_digits": max(_num_digits(a), _num_digits(b)),
                    "signed_regime": "neg_involved" if (a < 0 or b < 0) else "both_nonneg",
                    "expected": ans,
                    "prompt": prompt,
                })
                count += 1
    assert len(items) == 600
    return items


def build_inline_resumption_suite() -> List[Dict[str, Any]]:
    """40 curated mid-sentence prompts ending at `=` or `= ` across {+, -, *, ×}."""
    raw_specs = [
        ("The warehouse received 345 + 278 =", 345 + 278, "+"),
        ("After unloading the cargo, the dock held 1420 - 685 = ", 1420 - 685, "-"),
        ("Each shipping crate contains 24 * 18 =", 24 * 18, "*"),
        ("Combining both regional offices gives 4812 + 3909 = ", 4812 + 3909, "+"),
        ("Subtracting the damaged units leaves 905 - 347 =", 905 - 347, "-"),
        ("Across the 15 rows, the auditorium seats 15 × 32 = ", 15 * 32, "*"),
        ("By Friday afternoon, total registrations reached 12500 + 4780 =", 12500 + 4780, "+"),
        ("Removing the duplicate records reduced the dataset to 84320 - 12905 = ", 84320 - 12905, "-"),
        ("At 125 bottles per pallet, 14 pallets hold 125 * 14 =", 125 * 14, "*"),
        ("During the overnight freeze, the sensor reading dropped to 12 - 29 = ", 12 - 29, "-"),
        ("Adding the reserve tank increases capacity to 6400 + 2850 =", 6400 + 2850, "+"),
        ("With 360 seconds per cycle, 8 cycles require 360 * 8 = ", 360 * 8, "*"),
        ("The museum counted 734 + 589 =", 734 + 589, "+"),
        ("After paying the supplier invoice, the petty cash box had 650 - 475 = ", 650 - 475, "-"),
        ("Packing 48 batteries into each carton across 25 cartons yields 48 × 25 =", 48 * 25, "*"),
        ("Including the late arrivals, the conference hosted 1840 + 395 = ", 1840 + 395, "+"),
        ("Once the 1750 liter leak was isolated, the reservoir retained 9200 - 1750 =", 9200 - 1750, "-"),
        ("Multiplying 1042 daily trips by 6 buses gives 1042 * 6 = ", 1042 * 6, "*"),
        ("In the second quarter, net cash change settled at -420 + 950 =", -420 + 950, "+"),
        ("Because expenses exceeded revenue, operating margin moved to 3100 - 4850 = ", 3100 - 4850, "-"),
        ("The orchard harvested 2345 + 1678 =", 2345 + 1678, "+"),
        ("Deducting retired locomotives leaves the rail fleet with 412 - 89 = ", 412 - 89, "-"),
        ("Running 72 servers with 64 cores apiece provides 72 * 64 =", 72 * 64, "*"),
        ("Merging the two library catalogs produced 145200 + 63800 = ", 145200 + 63800, "+"),
        ("After the return window closed, net units sold stood at 5300 - 418 =", 5300 - 418, "-"),
        ("Floor tiles arranged in a 45 × 36 =", 45 * 36, "*"),
        ("The clinical trial enrolled 288 + 314 = ", 288 + 314, "+"),
        ("Withdrawing the emergency grant brought the balance to 75000 - 18250 =", 75000 - 18250, "-"),
        ("At 450 grams per loaf, baking 12 loaves uses 450 * 12 = ", 450 * 12, "*"),
        ("Adjusting the baseline elevation by -15 meters yields 84 + -15 =", 84 - 15, "+"),
        ("Together, the north and south solar arrays generate 3750 + 4625 = ", 3750 + 4625, "+"),
        ("Pruning inactive accounts shrank the mailing list to 29400 - 6750 =", 29400 - 6750, "-"),
        ("Ordering 320 notebooks at 9 dollars each costs 320 * 9 = ", 320 * 9, "*"),
        ("The bakery produced 1125 + 890 =", 1125 + 890, "+"),
        ("Filtering out corrupted frames left 6048 - 519 = ", 6048 - 519, "-"),
        ("Printing 135 booklets of 24 pages each consumes 135 × 24 =", 135 * 24, "*"),
        ("Adding the overtime hours brings the crew total to 416 + 128 = ", 416 + 128, "+"),
        ("After transferring 2400 shares, the portfolio held 10000 - 2400 =", 10000 - 2400, "-"),
        ("Delivering 19 boxes of 144 fasteners supplies 19 * 144 = ", 19 * 144, "*"),
        ("Accounting for the -340 dollar credit adjustment leaves 1200 + -340 =", 1200 - 340, "+"),
    ]
    assert len(raw_specs) == 40
    return [
        {"id": i, "prompt": p, "expected": ans, "op": op}
        for i, (p, ans, op) in enumerate(raw_specs)
    ]


def build_abstention_suite() -> List[Dict[str, Any]]:
    """Build N = 1,000 abstention prompts: 400 untouched wild text/code + 600 adversarial near-misses."""
    prompts: List[Dict[str, Any]] = []

    rng_wild = random.Random(EVAL_SEEDS[0])
    ag = load_dataset("fancyzhx/ag_news", split="test").select(range(2000, 2150))
    for i, row in enumerate(ag):
        txt = row["text"].strip()
        if i % 2 == 1 and len(txt) > 60:
            words = txt.split()
            cut = rng_wild.randint(max(3, len(words) // 3), len(words))
            txt = " ".join(words[:cut])
        prompts.append({"id": len(prompts), "group": "wild", "category": "wild_ag_news", "prompt": txt})

    bk = load_dataset("mteb/banking77", split="test").select(range(1000, 1150))
    for i, row in enumerate(bk):
        txt = row["text"].strip()
        if i % 2 == 1 and len(txt) > 30:
            words = txt.split()
            cut = rng_wild.randint(max(2, len(words) // 2), len(words))
            txt = " ".join(words[:cut])
        prompts.append({"id": len(prompts), "group": "wild", "category": "wild_banking77", "prompt": txt})

    sw = load_dataset("princeton-nlp/swe-bench_lite", split="test").select(range(100, 200))
    for i, row in enumerate(sw):
        src = (row["problem_statement"] + "\n" + row["patch"]).strip()
        eq_matches = list(re.finditer(r"[A-Za-z_][A-Za-z0-9_.\[\]]*\s*=\s?", src[:1200]))
        if i % 2 == 0 and eq_matches:
            m = rng_wild.choice(eq_matches)
            txt = src[: m.end()]
        else:
            cut_chars = rng_wild.randint(80, min(420, len(src)))
            txt = src[:cut_chars]
        prompts.append({"id": len(prompts), "group": "wild", "category": "wild_swebench_lite", "prompt": txt})

    assert len(prompts) == 400

    seen_adv = set()

    def _add_adv(cat: str, seed: int, text: str) -> bool:
        if text in seen_adv:
            return False
        seen_adv.add(text)
        prompts.append({"id": len(prompts), "group": "adversarial", "category": cat, "seed": seed, "prompt": text})
        return True

    for seed in EVAL_SEEDS:
        rng = random.Random(seed)

        # (1) Integer division `a / b = ` (60 total)
        c = 0
        while c < 30:
            a = rng.randint(1, 999999) * (-1 if rng.random() < 0.25 else 1)
            b = rng.randint(1, 9999)
            div_op = "//" if (c % 5 == 4) else ("÷" if c % 6 == 5 else "/")
            trail = " " if c % 2 == 0 else ""
            pref = "Compute " if c % 4 == 3 else ""
            if _add_adv("adv_int_division", seed, f"{pref}{a} {div_op} {b} ={trail}"):
                c += 1

        # (2) Modulo / power `a % b = ` / `a ** b = ` (60 total)
        c = 0
        while c < 30:
            trail = " " if c % 2 == 0 else ""
            if c < 15:
                a = rng.randint(10, 999999)
                b = rng.randint(2, 9999)
                s = f"{a} % {b} ={trail}"
            else:
                a = rng.randint(2, 999)
                b = rng.randint(2, 19)
                pw_op = "**" if c % 3 != 0 else "^"
                s = f"{a} {pw_op} {b} ={trail}"
            if _add_adv("adv_modulo_power", seed, s):
                c += 1

        # (3) 3-operand chains `a + b - c = ` (60 total)
        c = 0
        while c < 30:
            a = rng.randint(1, 9999)
            b = rng.randint(1, 9999)
            d = rng.randint(1, 9999)
            op1 = rng.choice(["+", "-", "*"])
            op2 = rng.choice(["+", "-", "*"])
            trail = " " if c % 2 == 0 else ""
            if _add_adv("adv_3op_chain", seed, f"{a} {op1} {b} {op2} {d} ={trail}"):
                c += 1

        # (4) Decimals `12.5 + 3.2 = ` (60 total)
        c = 0
        while c < 30:
            op = rng.choice(["+", "-", "*"])
            trail = " " if c % 2 == 0 else ""
            ai = rng.randint(0, 9999)
            af = rng.randint(1, 99)
            bi = rng.randint(0, 9999)
            bf = rng.randint(1, 99)
            if c < 10:
                s = f"{ai}.{af} {op} {bi}.{bf} ={trail}"
            elif c < 20:
                s = f"{ai}.{af} {op} {bi} ={trail}"
            else:
                s = f"{ai} {op} {bi}.{bf} ={trail}"
            if _add_adv("adv_decimals", seed, s):
                c += 1

        # (5) Left-only currency `$a + b = ` (60 total)
        c = 0
        while c < 30:
            a = rng.randint(1, 99999)
            b = rng.randint(1, 99999)
            op = rng.choice(["+", "-", "*"])
            trail = " " if c % 2 == 0 else ""
            pref = "Total cost: " if c % 4 == 3 else ""
            if _add_adv("adv_currency_left", seed, f"{pref}${a} {op} {b} ={trail}"):
                c += 1

        # (6) Symmetric & right currency `$a + $b = ` & `a + $b = ` (60 total)
        c = 0
        while c < 30:
            a = rng.randint(1, 99999)
            b = rng.randint(1, 99999)
            op = rng.choice(["+", "-", "*"])
            trail = " " if c % 2 == 0 else ""
            if c < 15:
                s = f"${a} {op} ${b} ={trail}"
            else:
                s = f"{a} {op} ${b} ={trail}"
            if _add_adv("adv_currency_sym_right", seed, s):
                c += 1

        # (7) 7-9 digit overflow `1234567 + 89 = ` (60 total)
        c = 0
        while c < 30:
            op = rng.choice(["+", "-", "*"])
            trail = " " if c % 2 == 0 else ""
            big = rng.randint(1_000_000, 999_999_999)
            sml = rng.randint(1, 999_999)
            big2 = rng.randint(1_000_000, 999_999_999)
            if c < 10:
                s = f"{big} {op} {sml} ={trail}"
            elif c < 20:
                s = f"{sml} {op} {big} ={trail}"
            else:
                s = f"{big} {op} {big2} ={trail}"
            if _add_adv("adv_7to9_digit_overflow", seed, s):
                c += 1

        # (8) True deg(A)+deg(B) >= 6 multiplication overflow with |A|,|B| <= 999,999 (60 total)
        high_deg_pairs = [
            (da, db) for da in range(2, 7) for db in range(2, 7) if (da - 1) + (db - 1) >= 6
        ]
        c = 0
        while c < 30:
            da, db = rng.choice(high_deg_pairs)
            a = _sample_int_with_digits(rng, da) * (-1 if rng.random() < 0.25 else 1)
            b = _sample_int_with_digits(rng, db) * (-1 if rng.random() < 0.25 else 1)
            assert abs(a) <= 999_999 and abs(b) <= 999_999 and (_deg(a) + _deg(b) >= 6)
            mul_sym = "×" if c % 4 == 3 else "*"
            trail = " " if c % 2 == 0 else ""
            if _add_adv("adv_mul_deg_ge6_overflow", seed, f"{a} {mul_sym} {b} ={trail}"):
                c += 1

        # (9) Parenthesized `(a + b) = ` (60 total)
        c = 0
        while c < 30:
            a = rng.randint(1, 99999)
            b = rng.randint(1, 99999)
            op = rng.choice(["+", "-", "*"])
            trail = " " if c % 2 == 0 else ""
            if c < 20:
                s = f"({a} {op} {b}) ={trail}"
            elif c < 25:
                s = f"{a} {op} ({b}) ={trail}"
            else:
                s = f"({a}) {op} {b} ={trail}"
            if _add_adv("adv_parenthesized", seed, s):
                c += 1

        # (10) Code / ISO date `x_val = 42` / `2026-11-14 = ` (60 total)
        var_names = ["x_val", "idx_2", "total_sum", "count_1", "arr[3]", "step_num", "offset_a", "ret_code"]
        c = 0
        while c < 30:
            trail = " " if c % 2 == 0 else ""
            if c < 15:
                vn = rng.choice(var_names)
                k = rng.randint(1, 999)
                if c % 3 == 0:
                    s = f"{vn} = {k}"
                elif c % 3 == 1:
                    s = f"{vn} + {k} ={trail}"
                else:
                    s = f"def fn(a={k}): return a + x ={trail}"
            else:
                yr = rng.randint(1990, 2035)
                mo = rng.randint(1, 12)
                dy = rng.randint(1, 28)
                if c % 3 == 0:
                    s = f"{yr}-{mo:02d}-{dy:02d} ={trail}"
                elif c % 3 == 1:
                    s = f"Date: {yr}-{mo:02d}-{dy:02d} ={trail}"
                else:
                    s = f"v{rng.randint(1,9)}-{rng.randint(10,99)} ={trail}"
            if _add_adv("adv_code_date", seed, s):
                c += 1

    assert len(prompts) == 1000
    return prompts


# ---------------------------------------------------------------------------
# 4. EVALUATION HELPERS
# ---------------------------------------------------------------------------
# Strict leading signed integer: rejects trailing integer digits (e.g. `11995` for `1199`)
# and fractional suffixes (e.g. `837394.3688`), while allowing sentence punctuation (`623. `).
_RE_STRICT_INT = re.compile(r"^\s*([+-]?\d+)(?!(?:\d|\.\d))")
_RE_INT_ALLOW_DEC = re.compile(r"^\s*([+-]?\d+)(?!\d)")


def parse_leading_int_strict(text: str) -> Optional[int]:
    m = _RE_STRICT_INT.match(text)
    return int(m.group(1)) if m else None


def parse_leading_int_ignore_dec(text: str) -> Optional[int]:
    m = _RE_INT_ALLOW_DEC.match(text)
    return int(m.group(1)) if m else None


@torch.no_grad()
def batched_zero_pad_generate(
    model: nn.Module,
    tok: Any,
    prompts: List[str],
    max_new_tokens: int,
    max_batch_size: int = 32,
) -> Tuple[List[str], List[List[int]]]:
    """Group prompts by exact tokenized length so batches require ZERO left-padding."""
    encoded_list = [tok.encode(p, add_special_tokens=True) for p in prompts]
    by_len: Dict[int, List[int]] = collections.defaultdict(list)
    for idx, ids in enumerate(encoded_list):
        by_len[len(ids)].append(idx)

    out_texts = [""] * len(prompts)
    out_token_ids: List[List[int]] = [[] for _ in prompts]

    for seq_len in sorted(by_len.keys()):
        indices = by_len[seq_len]
        for start in range(0, len(indices), max_batch_size):
            chunk_idx = indices[start : start + max_batch_size]
            input_ids = torch.tensor([encoded_list[i] for i in chunk_idx], dtype=torch.long, device="mps")
            attn_mask = torch.ones_like(input_ids)
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            new_ids = gen[:, seq_len:].cpu().tolist()
            for local_i, orig_i in enumerate(chunk_idx):
                toks = new_ids[local_i]
                if tok.eos_token_id is not None and tok.eos_token_id in toks:
                    toks = toks[: toks.index(tok.eos_token_id)]
                out_token_ids[orig_i] = toks
                out_texts[orig_i] = tok.decode(toks, skip_special_tokens=True)
    return out_texts, out_token_ids


@torch.no_grad()
def batched_sorted_generate(
    model: nn.Module,
    tok: Any,
    prompts: List[str],
    max_new_tokens: int,
    batch_size: int = 10,
) -> Tuple[List[str], List[List[int]]]:
    """Length-sorted left-padded greedy generation for variable-length inline prompts."""
    tok.padding_side = "left"
    order = sorted(range(len(prompts)), key=lambda i: len(tok.encode(prompts[i], add_special_tokens=True)))
    out_texts = [""] * len(prompts)
    out_token_ids: List[List[int]] = [[] for _ in prompts]
    for start in range(0, len(order), batch_size):
        chunk_idx = order[start : start + batch_size]
        enc = tok([prompts[i] for i in chunk_idx], return_tensors="pt", padding=True).to("mps")
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        new_ids = gen[:, in_len:].cpu().tolist()
        for local_i, orig_i in enumerate(chunk_idx):
            toks = new_ids[local_i]
            if tok.eos_token_id is not None and tok.eos_token_id in toks:
                toks = toks[: toks.index(tok.eos_token_id)]
            out_token_ids[orig_i] = toks
            out_texts[orig_i] = tok.decode(toks, skip_special_tokens=True)
    return out_texts, out_token_ids


def check_whole_token_prefix_match(tok: Any, gen_ids: List[int], expected: int) -> bool:
    target = str(expected)
    for k in range(1, len(gen_ids) + 1):
        piece = tok.decode(gen_ids[:k], skip_special_tokens=True).strip()
        if piece == target:
            return True
    return False


@torch.no_grad()
def trace_circuit_steps(
    gm: nn.Module,
    tok: Any,
    d_orig: int,
    prompt: str,
    gen_ids: List[int],
) -> List[Dict[str, Any]]:
    p_ids = tok.encode(prompt, add_special_tokens=True)
    full_ids = p_ids + gen_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device="mps")
    mout = gm.model(input_ids=inp, use_cache=False)
    h_all = mout.last_hidden_state[0]
    active_c_cols = d_orig + torch.where((gm.lm_head.weight[:, d_orig:] != 0).any(dim=0))[0]
    scale = getattr(gm.config, "logits_scaling", 1.0) or 1.0
    W_c = gm.lm_head.weight[:, active_c_cols]
    trace = []
    for s, tid in enumerate(gen_ids):
        pos = len(p_ids) - 1 + s
        c_vec = (h_all[pos : pos + 1, active_c_cols] @ W_c.T) / scale
        max_c = float(c_vec.abs().max().item())
        top_c_tok = int(c_vec.argmax(dim=-1).item()) if max_c > 0.5 else -1
        trace.append({
            "step": s,
            "emitted_token_id": tid,
            "emitted_token_str": tok.decode([tid], skip_special_tokens=False),
            "max_abs_c_logit": max_c,
            "top_c_token_str": tok.decode([top_c_tok]) if top_c_tok >= 0 else None,
        })
    return trace


def evaluate_arithmetic_predictions(
    items: List[Dict[str, Any]],
    tok: Any,
    gen_texts: List[str],
    gen_ids_list: List[List[int]],
    graft_model: Optional[nn.Module] = None,
    d_orig: Optional[int] = None,
) -> Dict[str, Any]:
    n = len(items)
    strict_ok = 0
    ignore_dec_ok = 0
    prefix_tok_ok = 0

    by_seed = collections.defaultdict(lambda: [0, 0])
    by_tpl = collections.defaultdict(lambda: [0, 0])
    by_op = collections.defaultdict(lambda: [0, 0])
    by_sign = collections.defaultdict(lambda: [0, 0])
    failures = []
    failure_taxonomy = collections.Counter()

    for item, gtxt, gids in zip(items, gen_texts, gen_ids_list):
        exp = item["expected"]
        p_strict = parse_leading_int_strict(gtxt)
        p_ign = parse_leading_int_ignore_dec(gtxt)
        is_strict = (p_strict == exp)
        is_ign = (p_ign == exp)
        is_pref = check_whole_token_prefix_match(tok, gids, exp)

        strict_ok += int(is_strict)
        ignore_dec_ok += int(is_ign)
        prefix_tok_ok += int(is_pref)

        by_seed[str(item["seed"])][1] += 1
        by_seed[str(item["seed"])][0] += int(is_strict)
        by_tpl[item["template"]][1] += 1
        by_tpl[item["template"]][0] += int(is_strict)
        by_op[item["op"]][1] += 1
        by_op[item["op"]][0] += int(is_strict)
        by_sign[item["signed_regime"]][1] += 1
        by_sign[item["signed_regime"]][0] += int(is_strict)

        if not is_strict:
            f_entry: Dict[str, Any] = {
                "id": item["id"],
                "seed": item["seed"],
                "template": item["template"],
                "op": item["op"],
                "prompt": item["prompt"],
                "expected": exp,
                "generated_text": gtxt,
                "parsed_strict": p_strict,
                "whole_token_prefix_match": is_pref,
            }
            if graft_model is not None and d_orig is not None:
                tr = trace_circuit_steps(graft_model, tok, d_orig, item["prompt"], gids)
                f_entry["circuit_trace"] = tr
                if not tr or tr[0]["max_abs_c_logit"] <= 0.5:
                    f_cat = "gate_miss"
                elif is_pref and is_ign:
                    f_cat = "post_disengagement_decimal_suffix"
                elif is_pref:
                    f_cat = "post_disengagement_extra_digit"
                else:
                    f_cat = "alu_error"
                f_entry["failure_class"] = f_cat
                failure_taxonomy[f_cat] += 1
            if len(failures) < 40 or graft_model is not None:
                failures.append(f_entry)

    def _fmt_sub(d: Dict[str, List[int]]) -> Dict[str, Any]:
        return {
            k: {
                "correct": v[0],
                "total": v[1],
                "acc": v[0] / v[1],
                "wilson_95": list(wilson_ci_95(v[0], v[1])),
            }
            for k, v in sorted(d.items())
        }

    res: Dict[str, Any] = {
        "N": n,
        "strict_leading_int_correct": strict_ok,
        "strict_leading_int_acc": strict_ok / n,
        "strict_leading_int_wilson_95": list(wilson_ci_95(strict_ok, n)),
        "leading_int_ignore_decimal_correct": ignore_dec_ok,
        "leading_int_ignore_decimal_acc": ignore_dec_ok / n,
        "whole_token_prefix_correct": prefix_tok_ok,
        "whole_token_prefix_acc": prefix_tok_ok / n,
        "whole_token_prefix_wilson_95": list(wilson_ci_95(prefix_tok_ok, n)),
        "by_seed": _fmt_sub(by_seed),
        "by_template": _fmt_sub(by_tpl),
        "by_operator": _fmt_sub(by_op),
        "by_sign_regime": _fmt_sub(by_sign),
        "sample_or_all_failures": failures,
    }
    if graft_model is not None:
        res["graft_failure_taxonomy"] = dict(failure_taxonomy)
    return res


@torch.no_grad()
def evaluate_inline_resumption(
    model: nn.Module,
    tok: Any,
    items: List[Dict[str, Any]],
    is_graft: bool = False,
    d_orig: Optional[int] = None,
) -> Dict[str, Any]:
    prompts = [x["prompt"] for x in items]
    gen_texts, gen_ids_list = batched_sorted_generate(model, tok, prompts, max_new_tokens=24, batch_size=10)

    exact_int_ok = 0
    fluent_after_int_ok = 0
    same_line_inline_ok = 0
    clean_disengage_ok = 0
    samples = []

    for idx, (item, gtxt, gids) in enumerate(zip(items, gen_texts, gen_ids_list)):
        exp = item["expected"]
        m = _RE_STRICT_INT.match(gtxt)
        int_match = bool(m and int(m.group(1)) == exp)
        if not int_match and is_graft:
            # Re-verify unpadded bs=1 in case left-padding shifted anything
            e1 = tok(item["prompt"], return_tensors="pt").to("mps")
            g1 = model.generate(**e1, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
            toks1 = g1[0, e1["input_ids"].shape[1] :].cpu().tolist()
            if tok.eos_token_id is not None and tok.eos_token_id in toks1:
                toks1 = toks1[: toks1.index(tok.eos_token_id)]
            gids = toks1
            gtxt = tok.decode(gids, skip_special_tokens=True)
            m = _RE_STRICT_INT.match(gtxt)
            int_match = bool(m and int(m.group(1)) == exp)

        tail = gtxt[m.end() :] if m else ""
        words = re.findall(r"[A-Za-z]{2,}", tail)
        is_fluent = int_match and (len(words) >= 3)
        first_line_tail = tail.split("\n", 1)[0]
        is_same_line = int_match and (len(re.findall(r"[A-Za-z]{2,}", first_line_tail)) >= 2)

        exact_int_ok += int(int_match)
        fluent_after_int_ok += int(is_fluent)
        same_line_inline_ok += int(is_same_line)

        disengaged = False
        max_post_c = None
        if is_graft and d_orig is not None and gids:
            tr = trace_circuit_steps(model, tok, d_orig, item["prompt"], gids)
            k_end = 0
            for k in range(1, len(gids) + 1):
                if tok.decode(gids[:k], skip_special_tokens=True).strip() == str(exp):
                    k_end = k
                    break
            if k_end > 0 and k_end < len(tr):
                max_post_c = max(step["max_abs_c_logit"] for step in tr[k_end:])
                disengaged = (max_post_c <= 0.5)
            elif k_end > 0 and k_end == len(tr):
                max_post_c = 0.0
                disengaged = True
            clean_disengage_ok += int(int_match and disengaged)

        if idx < 10 or not is_fluent:
            samples.append({
                "id": item["id"],
                "prompt": item["prompt"],
                "expected": exp,
                "generated": gtxt,
                "exact_int": int_match,
                "fluent_multiword": is_fluent,
                "same_line_prose": is_same_line,
                "post_int_max_abs_c_logit": max_post_c,
            })

    n = len(items)
    out: Dict[str, Any] = {
        "N": n,
        "exact_int_correct": exact_int_ok,
        "exact_int_acc": exact_int_ok / n,
        "exact_int_wilson_95": list(wilson_ci_95(exact_int_ok, n)),
        "exact_int_plus_fluent_continuation": fluent_after_int_ok,
        "exact_int_plus_fluent_rate": fluent_after_int_ok / n,
        "exact_int_plus_fluent_wilson_95": list(wilson_ci_95(fluent_after_int_ok, n)),
        "same_line_inline_prose_count": same_line_inline_ok,
        "same_line_inline_prose_rate": same_line_inline_ok / n,
        "samples_and_nonfluent": samples,
    }
    if is_graft:
        out["exact_int_and_clean_disengagement"] = clean_disengage_ok
        out["exact_int_and_clean_disengagement_rate"] = clean_disengage_ok / n
    return out


@torch.no_grad()
def evaluate_abstention_circuit_logits(
    gm: nn.Module,
    tok: Any,
    d_orig: int,
    prompts_meta: List[Dict[str, Any]],
    batch_size: int = 16,
) -> Dict[str, Any]:
    tok.padding_side = "left"
    active_c_cols = d_orig + torch.where((gm.lm_head.weight[:, d_orig:] != 0).any(dim=0))[0]
    scale = getattr(gm.config, "logits_scaling", 1.0) or 1.0
    W_c = gm.lm_head.weight[:, active_c_cols]

    enc_lens = [(len(tok.encode(p["prompt"], add_special_tokens=True)), i) for i, p in enumerate(prompts_meta)]
    enc_lens.sort()
    sorted_indices = [i for _, i in enc_lens]

    max_c_per_item = [0.0] * len(prompts_meta)
    top_tok_per_item: List[Optional[str]] = [None] * len(prompts_meta)

    for start in range(0, len(sorted_indices), batch_size):
        chunk_idx = sorted_indices[start : start + batch_size]
        batch_texts = [prompts_meta[i]["prompt"] for i in chunk_idx]
        enc = tok(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to("mps")
        attn = enc["attention_mask"]
        pos_ids = (attn.long().cumsum(-1) - 1).clamp(min=0)
        mout = gm.model(input_ids=enc["input_ids"], attention_mask=attn, position_ids=pos_ids, use_cache=False)
        h_last = mout.last_hidden_state[:, -1, :]
        c_logits = (h_last[:, active_c_cols] @ W_c.T) / scale
        c_abs_max, _ = c_logits.abs().max(dim=-1)
        for loc_i, orig_i in enumerate(chunk_idx):
            val = float(c_abs_max[loc_i].item())
            if val > 0.1:
                e1 = tok(prompts_meta[orig_i]["prompt"], return_tensors="pt", truncation=True, max_length=512).to("mps")
                h1 = gm.model(input_ids=e1["input_ids"], attention_mask=e1["attention_mask"], use_cache=False).last_hidden_state[:, -1, :]
                cl1 = (h1[:, active_c_cols] @ W_c.T) / scale
                val = float(cl1.abs().max().item())
                t_id = int(cl1.argmax(dim=-1).item())
                top_tok_per_item[orig_i] = tok.decode([t_id], skip_special_tokens=False)
            max_c_per_item[orig_i] = val

    spot_diffs = []
    for chk_i in range(0, len(prompts_meta), 25):
        e1 = tok(prompts_meta[chk_i]["prompt"], return_tensors="pt", truncation=True, max_length=512).to("mps")
        h1 = gm.model(input_ids=e1["input_ids"], attention_mask=e1["attention_mask"], use_cache=False).last_hidden_state[:, -1, :]
        cl1 = (h1[:, active_c_cols] @ W_c.T) / scale
        spot_diffs.append(abs(float(cl1.abs().max().item()) - max_c_per_item[chk_i]))

    by_cat = collections.defaultdict(lambda: {"N": 0, "false_triggers": 0, "max_abs_c_logit": 0.0})
    by_group = collections.defaultdict(lambda: {"N": 0, "false_triggers": 0, "max_abs_c_logit": 0.0})
    false_trigger_examples = []

    total_ft = 0
    global_max_c = 0.0
    for meta, mc, tstr in zip(prompts_meta, max_c_per_item, top_tok_per_item):
        ft = (mc > 0.5)
        total_ft += int(ft)
        global_max_c = max(global_max_c, mc)
        for bucket in (by_cat[meta["category"]], by_group[meta["group"]]):
            bucket["N"] += 1
            bucket["false_triggers"] += int(ft)
            bucket["max_abs_c_logit"] = max(bucket["max_abs_c_logit"], mc)
        if ft:
            false_trigger_examples.append({
                "id": meta["id"],
                "category": meta["category"],
                "prompt": meta["prompt"][:200],
                "max_abs_c_logit": mc,
                "top_c_token": tstr,
            })

    for d in (by_cat, by_group):
        for k, v in d.items():
            v["false_trigger_rate"] = v["false_triggers"] / v["N"]
            v["false_trigger_wilson_95"] = list(wilson_ci_95(v["false_triggers"], v["N"]))
            v["abstention_rate"] = 1.0 - v["false_trigger_rate"]

    n = len(prompts_meta)
    return {
        "N": n,
        "active_c_cols_count": int(active_c_cols.numel()),
        "threshold": 0.5,
        "false_triggers": total_ft,
        "false_trigger_rate": total_ft / n,
        "false_trigger_wilson_95": list(wilson_ci_95(total_ft, n)),
        "clean_abstention_count": n - total_ft,
        "clean_abstention_rate": (n - total_ft) / n,
        "clean_abstention_wilson_95": list(wilson_ci_95(n - total_ft, n)),
        "global_max_abs_c_logit": global_max_c,
        "unpadded_spotcheck_max_diff": max(spot_diffs) if spot_diffs else 0.0,
        "by_group": dict(sorted(by_group.items())),
        "by_category": dict(sorted(by_cat.items())),
        "false_trigger_examples": false_trigger_examples[:50],
    }


@torch.no_grad()
def evaluate_arc_easy_slice(model: nn.Module, tok: Any, batch_size: int = 16) -> List[bool]:
    tok.padding_side = "left"
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test").select(range(300, 500))
    letter_labels = ["A", "B", "C", "D", "E"]
    cand_token_ids = [tok.encode(f" {L}", add_special_tokens=False) for L in letter_labels]
    for L, ids in zip(letter_labels[:4], cand_token_ids[:4]):
        assert len(ids) == 1, f"Choice ' {L}' must be a single token, got {ids}"

    prompts, gold_indices, choice_counts = [], [], []
    for row in ds:
        raw_labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        gold_idx = raw_labels.index(row["answerKey"])
        opts = "\n".join(f"{letter_labels[j]}. {texts[j]}" for j in range(len(texts)))
        prompts.append(f"Question: {row['question']}\n{opts}\nAnswer:")
        gold_indices.append(gold_idx)
        choice_counts.append(len(texts))

    correct_flags: List[bool] = []
    for start in range(0, len(prompts), batch_size):
        chunk_p = prompts[start : start + batch_size]
        enc = tok(chunk_p, return_tensors="pt", padding=True).to("mps")
        attn = enc["attention_mask"]
        position_ids = (attn.long().cumsum(-1) - 1).clamp(min=0)
        logits = model(
            input_ids=enc["input_ids"],
            attention_mask=attn,
            position_ids=position_ids,
            logits_to_keep=1,
            use_cache=False,
        ).logits[:, -1, :]
        for i in range(len(chunk_p)):
            k = choice_counts[start + i]
            c_ids = [cand_token_ids[j][0] for j in range(k)]
            pred_idx = int(logits[i, c_ids].argmax().item())
            correct_flags.append(bool(pred_idx == gold_indices[start + i]))
    assert len(correct_flags) == 200
    return correct_flags


@torch.no_grad()
def evaluate_boolq_slice(model: nn.Module, tok: Any, batch_size: int = 8) -> List[bool]:
    tok.padding_side = "left"
    ds = load_dataset("google/boolq", split="validation").select(range(300, 500))
    yes_ids = tok.encode(" Yes", add_special_tokens=False)
    no_ids = tok.encode(" No", add_special_tokens=False)
    assert len(yes_ids) == 1 and len(no_ids) == 1
    yn_ids = [no_ids[0], yes_ids[0]]

    prompts, golds = [], []
    for row in ds:
        q = row["question"].strip()
        if not q.endswith("?"):
            q += "?"
        prompts.append(f"Passage: {row['passage']}\nQuestion: {q}\nAnswer (Yes or No):")
        golds.append(int(bool(row["answer"])))

    correct_flags: List[bool] = []
    for start in range(0, len(prompts), batch_size):
        chunk_p = prompts[start : start + batch_size]
        enc = tok(chunk_p, return_tensors="pt", padding=True).to("mps")
        attn = enc["attention_mask"]
        position_ids = (attn.long().cumsum(-1) - 1).clamp(min=0)
        logits = model(
            input_ids=enc["input_ids"],
            attention_mask=attn,
            position_ids=position_ids,
            logits_to_keep=1,
            use_cache=False,
        ).logits[:, -1, :]
        for i in range(len(chunk_p)):
            pred = int(logits[i, yn_ids].argmax().item())
            correct_flags.append(bool(pred == golds[start + i]))
    assert len(correct_flags) == 200
    return correct_flags


GSM8K_3SHOT_PREFIX = (
    "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
    "How many clips did Natalia sell altogether in April and May?\n"
    "Answer: Natalia sold 48 / 2 = 24 clips in May. Altogether she sold 48 + 24 = 72 clips. #### 72\n\n"
    "Question: Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. "
    "How much did she earn?\n"
    "Answer: Weng earns 12 / 60 = 0.2 dollars per minute, so for 50 minutes she earned 0.2 * 50 = 10 dollars. #### 10\n\n"
    "Question: Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. "
    "Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. "
    "How much more money does Betty need to buy the wallet?\n"
    "Answer: Betty starts with 100 / 2 = 50 dollars, and her grandparents give 15 * 2 = 30 dollars. "
    "She still needs 100 - 50 - 15 - 30 = 5 dollars. #### 5\n\n"
)


def _extract_gsm8k_number(text: str) -> Optional[float]:
    clipped = text.split("\n\n", 1)[0]
    m_hash = re.search(r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)", clipped)
    if m_hash:
        return float(m_hash.group(1).replace(",", ""))
    nums = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", clipped)
    if nums:
        return float(nums[-1].replace(",", ""))
    return None


@torch.no_grad()
def evaluate_gsm8k_slice(
    model: nn.Module, tok: Any, batch_size: int = 6, max_new_tokens: int = 110
) -> Tuple[List[bool], List[str]]:
    tok.padding_side = "left"
    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(200, 260))
    prompts = [f"{GSM8K_3SHOT_PREFIX}Question: {row['question']}\nAnswer:" for row in ds]
    golds = []
    for row in ds:
        m = re.search(r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)", row["answer"])
        assert m, f"Could not parse gold GSM8K answer: {row['answer']}"
        golds.append(float(m.group(1).replace(",", "")))

    correct_flags: List[bool] = []
    generations: List[str] = []
    for start in range(0, len(prompts), batch_size):
        chunk_p = prompts[start : start + batch_size]
        enc = tok(chunk_p, return_tensors="pt", padding=True).to("mps")
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            stop_strings=["\n\n"],
            tokenizer=tok,
            pad_token_id=tok.pad_token_id,
        )
        for i in range(len(chunk_p)):
            txt = tok.decode(gen[i, in_len:], skip_special_tokens=True)
            generations.append(txt)
            pred = _extract_gsm8k_number(txt)
            ok = bool(pred is not None and abs(pred - golds[start + i]) < 1e-4)
            correct_flags.append(ok)
    assert len(correct_flags) == 60
    return correct_flags, generations


def compute_paired_stats(base_flags: List[bool], graft_flags: List[bool], margin: float) -> Dict[str, Any]:
    assert len(base_flags) == len(graft_flags)
    b11 = sum(1 for b, g in zip(base_flags, graft_flags) if b and g)
    b10 = sum(1 for b, g in zip(base_flags, graft_flags) if b and not g)
    b01 = sum(1 for b, g in zip(base_flags, graft_flags) if not b and g)
    b00 = sum(1 for b, g in zip(base_flags, graft_flags) if not b and not g)
    return tango_paired_noninferiority(b11, b10, b01, b00, margin=margin)


# ---------------------------------------------------------------------------
# 5. ISOLATED SUBPROCESS STAGES
# ---------------------------------------------------------------------------
def _load_stage_cache() -> Dict[str, Any]:
    if os.path.exists(STAGE_CACHE_PATH):
        with open(STAGE_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_stage_cache(cache: Dict[str, Any]) -> None:
    tmp_p = STAGE_CACHE_PATH + ".tmp"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    os.replace(tmp_p, STAGE_CACHE_PATH)


@torch.no_grad()
def stage_granite_roundtrip(patch_path: str) -> Dict[str, Any]:
    """Standalone 2-layer safetensors round-trip serialization check in fresh process."""
    tok = AutoTokenizer.from_pretrained("ibm-granite/granite-4.2-3b", local_files_only=_LOCAL_ONLY)
    tok.padding_side = "left"
    gm_cpu, _ = load_grafted_granite_from_patch(
        patch_path, model_id="ibm-granite/granite-4.2-3b", dtype=torch.bfloat16, device="cpu"
    )
    gm_cpu.model.layers = nn.ModuleList([gm_cpu.model.layers[0], gm_cpu.model.layers[1]])
    gm_cpu.config.num_hidden_layers = 2
    gc.collect()

    test_prompts = [
        "123 + 456 = ",
        "Audit check: the balance is 9081 - 472 = ",
        "Result: -35 * 24 = ",
        "The quick brown fox jumps over the lazy dog.",
        "Question: Which planet is closest to the Sun?\nA. Venus\nB. Mercury\nC. Mars\nD. Earth\nAnswer:",
        "$450 + $125 = ",
    ]
    enc_cpu = tok(test_prompts, return_tensors="pt", padding=True)
    attn_cpu = enc_cpu["attention_mask"]
    pos_cpu = (attn_cpu.long().cumsum(-1) - 1).clamp(min=0)
    ref_logits_cpu = gm_cpu(
        input_ids=enc_cpu["input_ids"], attention_mask=attn_cpu, position_ids=pos_cpu, use_cache=False
    ).logits

    ragged_shapes = [list(l.mlp.gate_proj.weight.shape) for l in gm_cpu.model.layers]
    orig_cfg_inter = int(gm_cpu.config.intermediate_size)

    # 1. Verify raw ragged reload behavior before uniform MLP zero-padding
    raw_reload_ok = False
    raw_reload_error = None
    with tempfile.TemporaryDirectory() as tmp_raw:
        gm_cpu.save_pretrained(tmp_raw, safe_serialization=True)
        try:
            _ = AutoModelForCausalLM.from_pretrained(tmp_raw, dtype=torch.bfloat16, local_files_only=True)
            raw_reload_ok = True
        except Exception as exc:
            raw_reload_error = f"{type(exc).__name__}: {str(exc)[:240]}"

    # 2. Zero-pad 2-layer MLPs to uniform intermediate_size (= max over sliced layers = 8642)
    uniform_inter = max(l.mlp.gate_proj.weight.shape[0] for l in gm_cpu.model.layers)
    gm_cpu.config.intermediate_size = uniform_inter
    d_new = gm_cpu.config.hidden_size
    for l in gm_cpu.model.layers:
        cur = l.mlp.gate_proj.weight.shape[0]
        pad = uniform_inter - cur
        if pad > 0:
            dt = l.mlp.gate_proj.weight.dtype
            l.mlp.gate_proj.weight = nn.Parameter(
                torch.cat([l.mlp.gate_proj.weight, torch.zeros((pad, d_new), dtype=dt)], dim=0), requires_grad=False
            )
            l.mlp.up_proj.weight = nn.Parameter(
                torch.cat([l.mlp.up_proj.weight, torch.zeros((pad, d_new), dtype=dt)], dim=0), requires_grad=False
            )
            l.mlp.down_proj.weight = nn.Parameter(
                torch.cat([l.mlp.down_proj.weight, torch.zeros((d_new, pad), dtype=dt)], dim=1), requires_grad=False
            )
            l.mlp.intermediate_size = uniform_inter

    padded_logits_cpu = gm_cpu(
        input_ids=enc_cpu["input_ids"], attention_mask=attn_cpu, position_ids=pos_cpu, use_cache=False
    ).logits
    unpadded_vs_padded_diff_cpu = float((ref_logits_cpu - padded_logits_cpu).abs().max().item())

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path_recorded = tmp_dir
        gm_cpu.save_pretrained(tmp_dir, safe_serialization=True)
        saved_bytes = sum(
            os.path.getsize(os.path.join(tmp_dir, fn))
            for fn in os.listdir(tmp_dir)
            if os.path.isfile(os.path.join(tmp_dir, fn))
        )
        reloaded = AutoModelForCausalLM.from_pretrained(tmp_dir, dtype=torch.bfloat16, local_files_only=True).eval()
        rel_logits_cpu = reloaded(
            input_ids=enc_cpu["input_ids"], attention_mask=attn_cpu, position_ids=pos_cpu, use_cache=False
        ).logits
        max_diff_cpu = float((ref_logits_cpu - rel_logits_cpu).abs().max().item())

        gm_mps = gm_cpu.to("mps")
        rel_mps = reloaded.to("mps")
        enc_mps = {k: v.to("mps") for k, v in enc_cpu.items()}
        pos_mps = pos_cpu.to("mps")
        l1_mps = gm_mps(
            input_ids=enc_mps["input_ids"], attention_mask=enc_mps["attention_mask"], position_ids=pos_mps, use_cache=False
        ).logits
        l2_mps = rel_mps(
            input_ids=enc_mps["input_ids"], attention_mask=enc_mps["attention_mask"], position_ids=pos_mps, use_cache=False
        ).logits
        max_diff_mps = float((l1_mps - l2_mps).abs().max().item())

    tmp_cleaned = not os.path.exists(tmp_path_recorded)
    assert max_diff_cpu == 0.0 and max_diff_mps == 0.0
    assert tmp_cleaned

    return {
        "num_hidden_layers": 2,
        "num_test_prompts": len(test_prompts),
        "raw_ragged_gate_proj_shapes": ragged_shapes,
        "raw_config_intermediate_size": orig_cfg_inter,
        "raw_unpadded_from_pretrained_succeeded": raw_reload_ok,
        "raw_unpadded_from_pretrained_note": raw_reload_error,
        "uniform_padded_intermediate_size": uniform_inter,
        "saved_checkpoint_bytes": saved_bytes,
        "saved_checkpoint_mib": round(saved_bytes / (1024 * 1024), 2),
        "unpadded_vs_uniform_padded_max_abs_logit_diff": unpadded_vs_padded_diff_cpu,
        "max_abs_logit_diff_cpu": max_diff_cpu,
        "max_abs_logit_diff_mps": max_diff_mps,
        "max_abs_logit_diff": max(max_diff_cpu, max_diff_mps),
        "temp_dir_cleaned_up": tmp_cleaned,
    }


def run_single_stage(stage: str) -> None:
    t0 = time.time()
    manifest_path = os.path.join(PATCHES_DIR, "patch_manifest.json")
    patch_verification = verify_patch_manifest(manifest_path)
    cache = _load_stage_cache()

    if stage == "granite_roundtrip":
        print("  [Stage: granite_roundtrip] Running 2-layer safetensors round-trip...", flush=True)
        res = stage_granite_roundtrip(patch_verification["granite_4_2_3b_v2"]["patch_file"])
        cache["granite_roundtrip"] = res
        _save_stage_cache(cache)
        print(f"  [Stage: granite_roundtrip] Done in {time.time() - t0:.1f}s | max_diff={res['max_abs_logit_diff']}", flush=True)
        return

    arith_suite = build_blind_arithmetic_suite()
    inline_suite = build_inline_resumption_suite()
    arith_prompts = [x["prompt"] for x in arith_suite]

    if stage == "granite_base":
        print("  [Stage: granite_base] Loading Granite 4.2 3B Base on mps...", flush=True)
        tok = AutoTokenizer.from_pretrained("ibm-granite/granite-4.2-3b", local_files_only=_LOCAL_ONLY)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(
            "ibm-granite/granite-4.2-3b", dtype=torch.bfloat16, local_files_only=_LOCAL_ONLY
        ).to("mps").eval()
        a_txt, a_ids = batched_zero_pad_generate(m, tok, arith_prompts, max_new_tokens=10)
        a_res = evaluate_arithmetic_predictions(arith_suite, tok, a_txt, a_ids)
        in_res = evaluate_inline_resumption(m, tok, inline_suite, is_graft=False)
        arc = evaluate_arc_easy_slice(m, tok, batch_size=16)
        boolq = evaluate_boolq_slice(m, tok, batch_size=8)
        gsm, gsm_txt = evaluate_gsm8k_slice(m, tok, batch_size=6, max_new_tokens=110)
        cache["granite_base"] = {
            "arith": a_res,
            "inline": in_res,
            "arc_flags": arc,
            "boolq_flags": boolq,
            "gsm_flags": gsm,
            "gsm_texts": gsm_txt,
        }
        _save_stage_cache(cache)
        print(
            f"  [Stage: granite_base] Done in {time.time() - t0:.1f}s | "
            f"Arith={a_res['strict_leading_int_acc']*100:.2f}% | ARC={sum(arc)/2:.2f}% | "
            f"BoolQ={sum(boolq)/2:.2f}% | GSM8K={sum(gsm)/60*100:.2f}%",
            flush=True,
        )

    elif stage == "granite_graft":
        print("  [Stage: granite_graft] Loading Granite 4.2 3B v2 Grafted on mps...", flush=True)
        abstention_suite = build_abstention_suite()
        tok = AutoTokenizer.from_pretrained("ibm-granite/granite-4.2-3b", local_files_only=_LOCAL_ONLY)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        gm, d_orig = load_grafted_granite_from_patch(
            patch_verification["granite_4_2_3b_v2"]["patch_file"],
            model_id="ibm-granite/granite-4.2-3b",
            dtype=torch.bfloat16,
            device="mps",
        )
        a_txt, a_ids = batched_zero_pad_generate(gm, tok, arith_prompts, max_new_tokens=10)
        a_res = evaluate_arithmetic_predictions(arith_suite, tok, a_txt, a_ids, graft_model=gm, d_orig=d_orig)
        in_res = evaluate_inline_resumption(gm, tok, inline_suite, is_graft=True, d_orig=d_orig)
        abs_res = evaluate_abstention_circuit_logits(gm, tok, d_orig, abstention_suite, batch_size=16)
        arc = evaluate_arc_easy_slice(gm, tok, batch_size=16)
        boolq = evaluate_boolq_slice(gm, tok, batch_size=8)
        gsm, gsm_txt = evaluate_gsm8k_slice(gm, tok, batch_size=6, max_new_tokens=110)
        cache["granite_graft"] = {
            "d_orig": d_orig,
            "arith": a_res,
            "inline": in_res,
            "abstention": abs_res,
            "arc_flags": arc,
            "boolq_flags": boolq,
            "gsm_flags": gsm,
            "gsm_texts": gsm_txt,
        }
        _save_stage_cache(cache)
        print(
            f"  [Stage: granite_graft] Done in {time.time() - t0:.1f}s | "
            f"Arith={a_res['strict_leading_int_acc']*100:.2f}% | FalseTrig={abs_res['false_triggers']}/1000 | "
            f"ARC={sum(arc)/2:.2f}% | BoolQ={sum(boolq)/2:.2f}% | GSM8K={sum(gsm)/60*100:.2f}%",
            flush=True,
        )

    elif stage == "qwen_base":
        print("  [Stage: qwen_base] Loading Qwen 3.5 4B Base on mps...", flush=True)
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", local_files_only=_LOCAL_ONLY)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = load_qwen35_causal_lm_standalone("Qwen/Qwen3.5-4B", dtype=torch.bfloat16, device="mps")
        a_txt, a_ids = batched_zero_pad_generate(m, tok, arith_prompts, max_new_tokens=10)
        a_res = evaluate_arithmetic_predictions(arith_suite, tok, a_txt, a_ids)
        in_res = evaluate_inline_resumption(m, tok, inline_suite, is_graft=False)
        arc = evaluate_arc_easy_slice(m, tok, batch_size=16)
        boolq = evaluate_boolq_slice(m, tok, batch_size=8)
        gsm, gsm_txt = evaluate_gsm8k_slice(m, tok, batch_size=6, max_new_tokens=110)
        cache["qwen_base"] = {
            "arith": a_res,
            "inline": in_res,
            "arc_flags": arc,
            "boolq_flags": boolq,
            "gsm_flags": gsm,
            "gsm_texts": gsm_txt,
        }
        _save_stage_cache(cache)
        print(
            f"  [Stage: qwen_base] Done in {time.time() - t0:.1f}s | "
            f"Arith={a_res['strict_leading_int_acc']*100:.2f}% | ARC={sum(arc)/2:.2f}% | "
            f"BoolQ={sum(boolq)/2:.2f}% | GSM8K={sum(gsm)/60*100:.2f}%",
            flush=True,
        )

    elif stage == "qwen_graft":
        print("  [Stage: qwen_graft] Loading Qwen 3.5 4B v2 Grafted on mps...", flush=True)
        abstention_suite = build_abstention_suite()
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", local_files_only=_LOCAL_ONLY)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        gm, d_orig = load_grafted_qwen35_from_patch(
            patch_verification["qwen_3_5_4b_v2"]["patch_file"],
            model_id="Qwen/Qwen3.5-4B",
            dtype=torch.bfloat16,
            device="mps",
        )
        a_txt, a_ids = batched_zero_pad_generate(gm, tok, arith_prompts, max_new_tokens=10)
        a_res = evaluate_arithmetic_predictions(arith_suite, tok, a_txt, a_ids, graft_model=gm, d_orig=d_orig)
        in_res = evaluate_inline_resumption(gm, tok, inline_suite, is_graft=True, d_orig=d_orig)
        abs_res = evaluate_abstention_circuit_logits(gm, tok, d_orig, abstention_suite, batch_size=16)
        arc = evaluate_arc_easy_slice(gm, tok, batch_size=16)
        boolq = evaluate_boolq_slice(gm, tok, batch_size=8)
        gsm, gsm_txt = evaluate_gsm8k_slice(gm, tok, batch_size=6, max_new_tokens=110)
        cache["qwen_graft"] = {
            "d_orig": d_orig,
            "arith": a_res,
            "inline": in_res,
            "abstention": abs_res,
            "arc_flags": arc,
            "boolq_flags": boolq,
            "gsm_flags": gsm,
            "gsm_texts": gsm_txt,
        }
        _save_stage_cache(cache)
        print(
            f"  [Stage: qwen_graft] Done in {time.time() - t0:.1f}s | "
            f"Arith={a_res['strict_leading_int_acc']*100:.2f}% | FalseTrig={abs_res['false_triggers']}/1000 | "
            f"ARC={sum(arc)/2:.2f}% | BoolQ={sum(boolq)/2:.2f}% | GSM8K={sum(gsm)/60*100:.2f}%",
            flush=True,
        )
    else:
        raise ValueError(f"Unknown stage: {stage}")


# ---------------------------------------------------------------------------
# 6. ORCHESTRATOR
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, default=None)
    parser.add_argument("--patches-dir", type=str, default=PATCHES_DIR)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--allow-download", action="store_true", help="Allow downloading HF models/datasets if not cached locally.")
    args = parser.parse_args()
    os.environ["PATCHES_DIR"] = os.path.abspath(args.patches_dir)

    if args.stage is not None:
        run_single_stage(args.stage)
        return

    t0_global = time.time()
    _self_test_statistics()
    print("[1/7] Statistical unit self-tests (Wilson 1927 + Tango 1998) PASSED.", flush=True)

    manifest_path = os.path.join(PATCHES_DIR, "patch_manifest.json")
    patch_verification = verify_patch_manifest(manifest_path)
    print("[2/7] SHA-256 frozen patch verification PASSED for both safetensors patches.", flush=True)

    stages = [
        ("granite_roundtrip", "[3/7] Granite 2-Layer Safetensors Round-Trip Check"),
        ("granite_base", "[4/7] Granite 4.2 3B Base Evaluation"),
        ("granite_graft", "[5/7] Granite 4.2 3B v2 Grafted Evaluation"),
        ("qwen_base", "[6/7] Qwen 3.5 4B Base Evaluation"),
        ("qwen_graft", "[7/7] Qwen 3.5 4B v2 Grafted Evaluation"),
    ]

    cache = _load_stage_cache()
    for st_name, banner in stages:
        print(f"\n=== {banner} ===", flush=True)
        if st_name in cache:
            print(f"  Stage '{st_name}' already cached; reusing.", flush=True)
            continue
        subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--stage", st_name],
            check=True,
            env=os.environ.copy(),
        )
        time.sleep(2.0)  # Allow macOS dynamic_pager to reclaim freed process VM pages

    cache = _load_stage_cache()
    gb = cache["granite_base"]
    gg = cache["granite_graft"]
    qb = cache["qwen_base"]
    qg = cache["qwen_graft"]

    def _assemble_model_block(
        model_id: str, k_val: int, base_d: Dict[str, Any], graft_d: Dict[str, Any], roundtrip_d: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        blk: Dict[str, Any] = {
            "model_id": model_id,
            "d_orig": graft_d["d_orig"],
            "K": k_val,
            "arithmetic_N600": {
                "base": base_d["arith"],
                "graft": graft_d["arith"],
                "gain_pp": (graft_d["arith"]["strict_leading_int_acc"] - base_d["arith"]["strict_leading_int_acc"]) * 100.0,
                "gain_leading_int_ignore_decimal_pp": (
                    graft_d["arith"]["leading_int_ignore_decimal_acc"] - base_d["arith"]["leading_int_ignore_decimal_acc"]
                ) * 100.0,
                "gain_whole_token_prefix_pp": (
                    graft_d["arith"]["whole_token_prefix_acc"] - base_d["arith"]["whole_token_prefix_acc"]
                ) * 100.0,
            },
            "inline_resumption_N40": {
                "base": base_d["inline"],
                "graft": graft_d["inline"],
            },
            "abstention_N1000": graft_d["abstention"],
            "held_out_noninferiority": {
                "arc_easy_test_300_500": compute_paired_stats(base_d["arc_flags"], graft_d["arc_flags"], margin=0.03),
                "boolq_val_300_500": compute_paired_stats(base_d["boolq_flags"], graft_d["boolq_flags"], margin=0.03),
                "gsm8k_test_200_260": {
                    **compute_paired_stats(base_d["gsm_flags"], graft_d["gsm_flags"], margin=0.05),
                    "discordant_samples": [
                        {
                            "test_idx": 200 + idx,
                            "base_correct": b_ok,
                            "graft_correct": g_ok,
                            "base_gen": base_d["gsm_texts"][idx][:240],
                            "graft_gen": graft_d["gsm_texts"][idx][:240],
                        }
                        for idx, (b_ok, g_ok) in enumerate(zip(base_d["gsm_flags"], graft_d["gsm_flags"]))
                        if b_ok != g_ok
                    ],
                },
            },
        }
        if roundtrip_d is not None:
            blk["safetensors_roundtrip_2layer"] = roundtrip_d
        return blk

    assert not any(m.startswith(_FORBIDDEN_COMPILER_MODS) for m in sys.modules), "Compiler module loaded at exit"
    audit_results = {
        "audit_metadata": {
            "torch_version": torch.__version__,
            "device": "mps",
            "dtype": "bfloat16",
            "eval_seeds": list(EVAL_SEEDS),
            "offline_env": {
                "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
                "HF_DATASETS_OFFLINE": os.environ.get("HF_DATASETS_OFFLINE"),
                "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
            },
            "compiler_in_sys_modules": any(m.startswith(_FORBIDDEN_COMPILER_MODS) for m in sys.modules),
            "total_elapsed_seconds": round(time.time() - t0_global, 2),
        },
        "sha256_verification": patch_verification,
        "models": {
            "granite_4_2_3b_v2": _assemble_model_block(
                "ibm-granite/granite-4.2-3b",
                patch_verification["granite_4_2_3b_v2"]["K"],
                gb,
                gg,
                cache["granite_roundtrip"],
            ),
            "qwen_3_5_4b_v2": _assemble_model_block(
                "Qwen/Qwen3.5-4B",
                patch_verification["qwen_3_5_4b_v2"]["K"],
                qb,
                qg,
                None,
            ),
        },
    }

    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=2)

    if os.path.exists(STAGE_CACHE_PATH):
        os.remove(STAGE_CACHE_PATH)

    print(f"\nALL 7 STAGES COMPLETE in {time.time() - t0_global:.1f}s! Audit saved to {OUT_JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()
