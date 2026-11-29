"""Formal paired noninferiority statistics (Tango 1998 score CI/test + TOST NLL bounds).

Strictly avoids interpreting two-sided nonsignificant p-values (p > 0.05) as evidence of no degradation.
Instead tests H0_NI: (p_graft - p_base) <= -delta_NI against H1_NI: (p_graft - p_base) > -delta_NI
at one-sided alpha = 0.05 using Tango's (1998, Stat. Med. 17:891-908) paired score method, which remains
well-calibrated and strictly non-zero-width even when observed discordant counts (b10, b01) = (0, 0).
"""
import math
from typing import Dict, Sequence
import numpy as np


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def tango_score_z(n: int, b10: int, b01: int, delta0: float) -> float:
    """Tango (1998) score Z-statistic for H0: (p_graft - p_base) = delta0 in (-1, 1)."""
    assert n > 0 and -1.0 < delta0 < 1.0
    # Constrained MLE p10_tilde for p01 - p10 = delta0:
    # 2*n * p10^2 - ((b01 + b10) + delta0*(b01 - b10 - 2*n)) * p10 - b10*delta0*(1 - delta0) = 0
    a = 2.0 * n
    b = -((b01 + b10) + delta0 * (b01 - b10 - 2.0 * n))
    c = -b10 * delta0 * (1.0 - delta0)
    disc = max(0.0, b * b - 4.0 * a * c)
    p10_hat = (-b + math.sqrt(disc)) / (2.0 * a)
    p10_lo = max(0.0, -delta0)
    p10_hi = (1.0 - delta0) * 0.5
    p10_hat = min(max(p10_hat, p10_lo), p10_hi)
    var_term = max(1e-15, n * (2.0 * p10_hat + delta0 - delta0 * delta0))
    return ((b01 - b10) - n * delta0) / math.sqrt(var_term)


def invert_tango_bound(n: int, b10: int, b01: int, target_z: float) -> float:
    """Invert Z(delta0) = target_z via 80-step bisection on (-0.999999, 0.999999)."""
    lo, hi = -0.999999, 0.999999
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if tango_score_z(n, b10, b01, mid) > target_z:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def paired_binary_noninferiority(
    base_hits: Sequence[int],
    graft_hits: Sequence[int],
    margin_pp: float = 3.0,
    strict_margin_pp: float = 2.0,
    seed: int = 42,
) -> Dict:
    """Compute exact Tango (1998) paired score noninferiority test + 90%/95% CIs + paired bootstrap."""
    bh = np.asarray(base_hits, dtype=np.int64)
    gh = np.asarray(graft_hits, dtype=np.int64)
    assert bh.shape == gh.shape and bh.ndim == 1
    n = int(bh.shape[0])
    b11 = int(np.sum((bh == 1) & (gh == 1)))
    b10 = int(np.sum((bh == 1) & (gh == 0)))
    b01 = int(np.sum((bh == 0) & (gh == 1)))
    b00 = int(np.sum((bh == 0) & (gh == 0)))

    p_base = float(bh.mean())
    p_graft = float(gh.mean())
    diff = p_graft - p_base

    # z_0.95 = 1.6448536269514722 (one-sided 95% lower bound <=> two-sided 90% TOST interval)
    # z_0.975 = 1.959963984540054 (two-sided 95% score interval)
    z95_1s = 1.6448536269514722
    z975 = 1.959963984540054
    tango_lb_95_1s = invert_tango_bound(n, b10, b01, +z95_1s)
    tango_ub_95_1s = invert_tango_bound(n, b10, b01, -z95_1s)
    tango_ci95_lo = invert_tango_bound(n, b10, b01, +z975)
    tango_ci95_hi = invert_tango_bound(n, b10, b01, -z975)

    delta_ni = -abs(margin_pp) / 100.0
    z_ni = tango_score_z(n, b10, b01, delta_ni)
    p_ni = 1.0 - _norm_cdf(z_ni)  # H0: diff <= -margin_pp/100 rejected at alpha=0.05 iff p_ni < 0.05

    delta_strict = -abs(strict_margin_pp) / 100.0
    z_strict = tango_score_z(n, b10, b01, delta_strict)
    p_ni_strict = 1.0 - _norm_cdf(z_strict)

    rng = np.random.default_rng(seed)
    diffs = gh.astype(np.float64) - bh.astype(np.float64)
    idx = rng.integers(0, n, size=(10000, n))
    boot = diffs[idx].mean(axis=1)

    return {
        "n": n,
        "base_acc_pct": round(100.0 * p_base, 3),
        "graft_acc_pct": round(100.0 * p_graft, 3),
        "diff_pp": round(100.0 * diff, 3),
        "b11": b11,
        "b10_losses": b10,
        "b01_gains": b01,
        "b00": b00,
        "tango_1sided_95_lower_pp": round(100.0 * tango_lb_95_1s, 3),
        "tango_90_tost_ci_pp": [round(100.0 * tango_lb_95_1s, 3), round(100.0 * tango_ub_95_1s, 3)],
        "tango_95_ci_pp": [round(100.0 * tango_ci95_lo, 3), round(100.0 * tango_ci95_hi, 3)],
        "boot_1sided_95_lower_pp": round(float(100.0 * np.percentile(boot, 5.0)), 3),
        "boot_95_ci_pp": [round(float(100.0 * np.percentile(boot, 2.5)), 3), round(float(100.0 * np.percentile(boot, 97.5)), 3)],
        "margin_pp": margin_pp,
        "z_ni": round(z_ni, 4),
        "p_noninferiority": round(p_ni, 6),
        "noninferior_at_margin": bool(tango_lb_95_1s > delta_ni),
        "strict_margin_pp": strict_margin_pp,
        "p_noninferiority_strict": round(p_ni_strict, 6),
        "noninferior_at_strict_margin": bool(tango_lb_95_1s > delta_strict),
    }


def paired_nll_noninferiority(
    base_doc_nlls: Sequence[float],
    graft_doc_nlls: Sequence[float],
    doc_tok_weights: Sequence[int],
    margin_nats: float = 0.010,
    seed: int = 42,
) -> Dict:
    """Formal one-sided noninferiority test for corpus token-NLL: H0_NI: (NLL_graft - NLL_base) >= +margin_nats."""
    b = np.asarray(base_doc_nlls, dtype=np.float64)
    g = np.asarray(graft_doc_nlls, dtype=np.float64)
    w = np.asarray(doc_tok_weights, dtype=np.float64)
    n = int(b.shape[0])
    d = g - b
    w_norm = w / w.sum()
    mean_dnll = float(np.sum(w_norm * d))
    # Weighted cluster-robust SE across documents
    se = float(math.sqrt(np.sum((w_norm ** 2) * ((d - mean_dnll) ** 2)) * (n / max(1, n - 1))))
    z95_1s = 1.6448536269514722
    ub_95_1s = mean_dnll + z95_1s * se
    z_ni = (mean_dnll - margin_nats) / max(se, 1e-15)
    p_ni = _norm_cdf(z_ni)  # H0: delta_NLL >= +margin_nats rejected iff z_ni < -1.64485

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(10000, n))
    bw = w[idx]
    bd = d[idx]
    boot = (bw * bd).sum(axis=1) / bw.sum(axis=1)

    return {
        "n_docs": n,
        "total_tokens": int(w.sum()),
        "base_ppl": round(math.exp(float(np.sum(w_norm * b))), 5),
        "graft_ppl": round(math.exp(float(np.sum(w_norm * g))), 5),
        "delta_nll_nats": round(mean_dnll, 6),
        "se_nats": round(se, 6),
        "upper_95_1sided_nats": round(ub_95_1s, 6),
        "boot_upper_95_1sided_nats": round(float(np.percentile(boot, 95.0)), 6),
        "boot_95_ci_nats": [round(float(np.percentile(boot, 2.5)), 6), round(float(np.percentile(boot, 97.5)), 6)],
        "margin_nats": margin_nats,
        "p_noninferiority": round(p_ni, 8),
        "noninferior_at_margin": bool(ub_95_1s < margin_nats),
    }
