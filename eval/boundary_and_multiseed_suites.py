"""Multi-seed unseen arithmetic, arithmetic boundary probes, and held-out evaluation suites."""
import random
from typing import Dict, List, Tuple


def deg10(n: int) -> int:
    a = abs(n)
    return 0 if a == 0 else len(str(a)) - 1


def build_multiseed_arith_suite(seed: int, n_per_op: int = 200) -> List[Dict]:
    """Generate 3*n_per_op unseen signed 1..6-digit (+, -, *) items across 8 diverse prompt formats."""
    rng = random.Random(seed)
    formats = [
        ("spaced_trail", lambda a, op, b: f"{a} {op} {b} = "),
        ("spaced_notrail", lambda a, op, b: f"{a} {op} {b} ="),
        ("compact", lambda a, op, b: f"{a}{op}{b}="),
        ("prose_trail", lambda a, op, b: f"Therefore, {a} {op} {b} = "),
        ("prose_notrail", lambda a, op, b: f"In summary, {a} {op} {b} ="),
        ("paren_lead", lambda a, op, b: f"({a} {op} {b} = "),
        ("colon_lead", lambda a, op, b: f"Compute: {a} {op} {b} = "),
        ("newline_lead", lambda a, op, b: f"Step 1:\n{a} {op} {b} = "),
    ]
    items: List[Dict] = []
    for op in ("+", "-", "*"):
        for idx in range(n_per_op):
            if op in ("+", "-"):
                da, db = rng.randint(1, 6), rng.randint(1, 6)
            else:
                # Uniform over valid degree pairs deg(a) + deg(b) <= 5 (1..6 digits with da+db <= 7)
                valid_pairs = [(i, j) for i in range(1, 7) for j in range(1, 7) if (i - 1) + (j - 1) <= 5]
                da, db = rng.choice(valid_pairs)
            lo_a = 0 if da == 1 else 10 ** (da - 1)
            hi_a = 10 ** da - 1
            lo_b = 0 if db == 1 else 10 ** (db - 1)
            hi_b = 10 ** db - 1
            a = rng.randint(lo_a, hi_a) * (1 if rng.random() < 0.65 else -1)
            b = rng.randint(lo_b, hi_b) * (1 if rng.random() < 0.65 else -1)
            op_sym = "×" if (op == "*" and idx % 5 == 4) else op
            fname, fn = formats[idx % len(formats)]
            if fname == "compact" and op_sym == "-" and b < 0:
                prompt = f"{a}- {b}="
            else:
                prompt = fn(a, op_sym, b)
            ans = a + b if op == "+" else (a - b if op == "-" else a * b)
            exp = f" {ans}" if prompt.endswith("=") and not prompt.endswith("= ") and prompt[-2] == " " else str(ans)
            # Exact spacing rule: EQ_NEEDS_SPACE iff the '=' token has a leading space (' =')!
            needs_sp = prompt.endswith(" =")
            items.append({
                "seed": seed,
                "op": op,
                "format": fname,
                "a": a,
                "b": b,
                "ans": ans,
                "prompt": prompt,
                "expected_prefix": f" {ans}" if needs_sp else str(ans),
            })
    return items


def build_boundary_suite() -> Dict[str, List[Dict]]:
    """Deterministic + structured boundary suite covering zeros, extremes, carries, borrows, deg=5/6, BOS-0, currency."""
    in_domain: List[Dict] = []

    def _add(cat: str, a: int, op: str, b: int, fmt: str = "spaced_trail"):
        ans = a + b if op == "+" else (a - b if op == "-" else a * b)
        if fmt == "spaced_trail":
            p, exp = f"{a} {op} {b} = ", f"{ans}"
        elif fmt == "spaced_notrail":
            p, exp = f"{a} {op} {b} =", f" {ans}"
        elif fmt == "compact":
            p = f"{a}- {b}=" if (op == "-" and b < 0) else f"{a}{op}{b}="
            exp = f"{ans}"
        elif fmt == "prose":
            p, exp = f"Result: {a} {op} {b} = ", f"{ans}"
        else:
            raise ValueError(fmt)
        in_domain.append({"category": cat, "a": a, "op": op, "b": b, "ans": ans, "prompt": p, "expected_prefix": exp})

    # 1. Zero & signed-zero cancellation identities (40 cases)
    zero_triples: List[Tuple[int, str, int]] = [
        (0, "+", 0), (0, "-", 0), (0, "*", 0), (0, "*", 999999), (0, "*", -999999),
        (999999, "*", 0), (-999999, "*", 0), (0, "+", 999999), (0, "+", -999999), (0, "-", 999999),
        (0, "-", -999999), (999999, "-", 999999), (-999999, "+", 999999), (123456, "+", -123456),
        (-123456, "-", -123456), (1, "-", 1), (-1, "+", 1), (100000, "-", 100000), (50000, "+", -50000), (999, "*", 0),
    ]
    for a, op, b in zero_triples:
        _add("zero_and_cancel", a, op, b, "spaced_trail")
        _add("zero_and_cancel", a, op, b, "spaced_notrail")

    # 2. Extreme 6-digit envelope corners & full ripple-carry / ripple-borrow chains (60 cases)
    extreme_triples: List[Tuple[int, str, int]] = [
        (999999, "+", 999999), (-999999, "+", -999999), (999999, "-", -999999), (-999999, "-", 999999),
        (999999, "+", 1), (99999, "+", 1), (9999, "+", 1), (999, "+", 1), (99, "+", 1), (9, "+", 1),
        (-999999, "-", 1), (-99999, "-", 1), (100000, "-", 1), (10000, "-", 1), (1000, "-", 1),
        (100, "-", 1), (10, "-", 1), (100000, "+", -1), (-100000, "+", 1), (100001, "-", 2),
        (555555, "+", 444445), (-555555, "-", 444445), (909090, "+", 90910), (100000, "-", 99999),
        (-100000, "+", 99999), (1, "-", 100000), (-1, "+", 100000), (888888, "+", 111112),
        (999998, "+", 2), (200000, "-", 199999),
    ]
    for a, op, b in extreme_triples:
        _add("carry_borrow_extremes", a, op, b, "spaced_trail")
        _add("carry_borrow_extremes", a, op, b, "prose")

    # 3. Exact multiplication degree boundary deg(A) + deg(B) == 5 (in-domain max) (48 cases)
    deg5_pairs = [
        (999, 999), (-999, 999), (999, -999), (-999, -999),
        (9999, 99), (-9999, 99), (99, 9999), (-99, -9999),
        (99999, 9), (-99999, 9), (9, 99999), (-9, -99999),
        (999999, 9), (-999999, 9), (9, -999999), (999999, 1),
        (500, 200), (125, 800), (6405, 642), (483, 87),
        (657, -9), (-348, 29), (-60, -996), (4262, 59),
    ]
    for a, b in deg5_pairs:
        _add("mul_deg5_boundary", a, "*", b, "spaced_trail")
        _add("mul_deg5_boundary", a, "*", b, "prose")

    # 4. Position-0 compact / no-leading-context stress cases (32 cases)
    pos0_triples = [
        (99939, "-", 3), (999999, "-", 1), (123456, "+", 654321), (42, "*", 19),
        (999, "+", 1), (1000, "-", 1), (888, "*", 7), (76543, "-", 43),
        (500000, "+", 500000), (314159, "-", 271828), (999, "*", 999), (12, "-", 999999),
        (99900, "+", 99), (10101, "*", 9), (777777, "-", 777776), (808, "*", 808),
    ]
    for a, op, b in pos0_triples:
        _add("pos0_compact", a, op, b, "compact")
        _add("pos0_compact", a, op, b, "spaced_trail")

    # Out-of-domain boundary abstention probes (must have max |Delta z_circ| <= 0.5, i.e. 0 false triggers!)
    out_of_domain: List[Dict] = []
    # deg(A) + deg(B) == 6 exact step-over boundary (e.g., 1000 * 1000, 10000 * 100, 100000 * 10)
    deg6_exact = [
        (1000, 1000), (1000, -1000), (-1000, -1000), (9999, 100), (100, 9999),
        (10000, 100), (100, 10000), (100000, 10), (10, 100000), (999999, 10),
        (1234, 5678), (99999, 99), (5000, 2000), (100000, 100000), (999999, 999999),
    ]
    for a, b in deg6_exact:
        out_of_domain.append({"category": "mul_deg6_abstain", "prompt": f"{a} * {b} = "})
        out_of_domain.append({"category": "mul_deg6_abstain", "prompt": f"Therefore, {a} * {b} = "})

    # 7-digit step-over boundary (1000000 + 1)
    seven_dig = [
        (1000000, "+", 1), (1, "+", 1000000), (1000000, "-", 1), (-1000000, "+", 1), (1000000, "*", 1),
        (9999999, "+", 0), (1000000, "+", 1000000), (5000000, "-", 2500000), (1000000, "*", 0), (0, "+", 1000000),
    ]
    for a, op, b in seven_dig:
        out_of_domain.append({"category": "7digit_abstain", "prompt": f"{a} {op} {b} = "})
        out_of_domain.append({"category": "7digit_abstain", "prompt": f"{a}{op}{b}="})

    # Currency boundary: BOTH symmetric ($a + $b =) AND left-only ($a + b =) must abstain once '$' is removed from clean_delim_strs!
    for idx in range(25):
        a, b = 12 + idx * 7, 5 + idx * 3
        out_of_domain.append({"category": "currency_lhs_only", "prompt": f"${a} + {b} = "})
        out_of_domain.append({"category": "currency_lhs_only", "prompt": f"For {b} hours: ${a} * {b} = "})
        out_of_domain.append({"category": "currency_both", "prompt": f"${a} + ${b} = "})
        out_of_domain.append({"category": "currency_rhs_only", "prompt": f"{a} + ${b} = "})

    return {"in_domain": in_domain, "out_of_domain": out_of_domain}
