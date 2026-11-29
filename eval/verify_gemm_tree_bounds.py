"""
Numerical & Counterexample Checks for Theorem 3.2 & Theorem 3.4(2) GEMM Reduction Bounds.
NOTE: Numerical checks validate constants, IEEE-754 edge cases, and constructive counterexamples.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch


def gamma(k: int, u: float) -> float:
    assert k * u < 1.0
    return (k * u) / (1.0 - k * u)


def fl32(x: float) -> float:
    return float(np.float32(x))


def verify_theorem34_gemm_trees() -> dict:
    u_fp32 = 2.0 ** -24
    eta_uf_fp32 = 2.0 ** -150

    # 1. Interleaved FP32 reduction example verifying Eq. (6) arbitrary evaluation-tree bound (Theorem 3.4(2))
    d_ce = 100
    p_ce = [np.float32(1.0) for _ in range(d_ce)]
    q_ce = np.float32(2.0 ** 24)  # 16,777,216.0 (ulp = 2.0)

    # Exact NL sum = 100.0
    z_nl_exact = 100.0

    # Interleaved order: [+q, p_1, ..., p_100, -q]
    acc = np.float32(0.0)
    acc = np.float32(acc + q_ce)
    for p in p_ce:
        acc = np.float32(acc + p)
    acc = np.float32(acc - q_ce)
    z_interleaved = float(acc)
    actual_interleaved_err = abs(z_interleaved - z_nl_exact)

    naive_two_step_bound = 2.0 * u_fp32 * (abs(z_nl_exact) + float(q_ce))
    # Sequential tree height over d_ce + 2 nonzero terms is h_T = d_ce + 1 = 101
    h_seq = d_ce + 1
    valid_tree_bound_seq = gamma(h_seq + 1, u_fp32) * (sum(abs(float(p)) for p in p_ce) + 2.0 * float(q_ce)) + (
        d_ce + 2
    ) * (1.0 + gamma(h_seq, u_fp32)) * eta_uf_fp32

    assert actual_interleaved_err == 100.0
    assert actual_interleaved_err > naive_two_step_bound, "Counterexample must violate naive 2-step bound!"
    assert actual_interleaved_err <= valid_tree_bound_seq, "Valid arbitrary-tree bound must hold!"

    # 2. Schedule S1 (Pairwise-first non-FMA + block split): bit-exact 0 error
    pair_sum = np.float32(q_ce + (-q_ce))
    acc_nl = np.float32(0.0)
    for p in p_ce:
        acc_nl = np.float32(acc_nl + p)
    z_sched_s1 = float(np.float32(acc_nl + pair_sum))
    assert z_sched_s1 == z_nl_exact

    # 3. Schedule S2 (Contiguous tail: NL reduced first to z_nl_hat, then +q, then -q)
    rng = np.random.default_rng(202701)
    max_s2_ratio = 0.0
    for _ in range(5000):
        s0 = np.float32(rng.normal(0.0, 20.0))
        q_val = np.float32(rng.normal(0.0, 500.0))
        s1 = np.float32(s0 + q_val)
        s2 = np.float32(s1 - q_val)
        err = abs(float(s2) - float(s0))
        bnd = gamma(2, u_fp32) * (abs(float(s0)) + abs(float(q_val))) + 2.0 * (1.0 + gamma(2, u_fp32)) * eta_uf_fp32
        assert err <= bnd + 1e-30
        if bnd > 0:
            max_s2_ratio = max(max_s2_ratio, err / bnd)

    # 4. Qwen 3.5 realistic scale (d=2560, K=2555, d+K=5115) under random permutations & tree reductions
    d_qwen, K_qwen = 2560, 2555
    e_nl = rng.normal(0.0, 0.02, size=d_qwen).astype(np.float32)
    h_nl = rng.normal(0.0, 1.0, size=d_qwen).astype(np.float32)
    # In Qwen 3.5, M0 = 2^-9, E_{v,p} = M0, |255 * E_{v,p} * h_hat_p| <= 0.5
    e_circ_p = np.float32(2.0 ** -9)
    h_tilde_p = np.float32(255.0 * (2.0 ** -9) / 0.0131)  # ~ 0.038
    q_qwen = float(e_circ_p) * float(h_tilde_p)

    nl_prods_exact = e_nl.astype(np.float64) * h_nl.astype(np.float64)
    z_nl_real_qwen = float(np.sum(nl_prods_exact))
    cond_nl = float(np.sum(np.abs(nl_prods_exact)))

    # Test 200 random permutations of all 5115 columns in sequential FP32 and pairwise binary tree FP32
    terms_a = np.zeros(d_qwen + K_qwen, dtype=np.float32)
    terms_b = np.zeros(d_qwen + K_qwen, dtype=np.float32)
    terms_a[:d_qwen] = e_nl
    terms_b[:d_qwen] = h_nl
    terms_a[d_qwen] = e_circ_p
    terms_b[d_qwen] = h_tilde_p
    terms_a[d_qwen + 1] = e_circ_p
    terms_b[d_qwen + 1] = -h_tilde_p

    max_seq_err_vs_real = 0.0
    max_tree_err_vs_real = 0.0
    for _ in range(200):
        perm = rng.permutation(d_qwen + K_qwen)
        pa = terms_a[perm]
        pb = terms_b[perm]
        prods = (pa * pb).astype(np.float32)
        # Sequential reduction
        acc_s = np.float32(0.0)
        for x in prods:
            acc_s = np.float32(acc_s + x)
        max_seq_err_vs_real = max(max_seq_err_vs_real, abs(float(acc_s) - z_nl_real_qwen))

        # Balanced pairwise tree reduction (height ceil(log2(5115)) = 13)
        cur = prods
        while len(cur) > 1:
            if len(cur) % 2 == 1:
                cur = np.concatenate([cur[:-1:2] + cur[1::2], cur[-1:]]).astype(np.float32)
            else:
                cur = (cur[0::2] + cur[1::2]).astype(np.float32)
        max_tree_err_vs_real = max(max_tree_err_vs_real, abs(float(cur[0]) - z_nl_real_qwen))

    h_bal = math.ceil(math.log2(d_qwen + K_qwen))  # 13
    bound_bal_qwen = gamma(h_bal + 1, u_fp32) * (cond_nl + 2.0 * abs(q_qwen))
    bound_seq_qwen = gamma(d_qwen + 2, u_fp32) * (cond_nl + 2.0 * abs(q_qwen))
    assert max_tree_err_vs_real <= bound_bal_qwen
    assert max_seq_err_vs_real <= bound_seq_qwen

    return {
        "interleaved_counterexample": {
            "d": d_ce,
            "q": float(q_ce),
            "z_nl_exact": z_nl_exact,
            "z_interleaved_fp32": z_interleaved,
            "actual_abs_err": actual_interleaved_err,
            "contiguous_two_step_bound": naive_two_step_bound,
            "arbitrary_tree_bound_h101": valid_tree_bound_seq,
            "schedule_s1_pairwise_err": abs(z_sched_s1 - z_nl_exact),
            "schedule_s2_max_err_to_bound_ratio": max_s2_ratio,
        },
        "qwen35_realistic_active_row": {
            "d_plus_K": d_qwen + K_qwen,
            "cond_nl_sum_abs": cond_nl,
            "q_exact_abs": abs(q_qwen),
            "balanced_tree_height": h_bal,
            "balanced_tree_theoretical_bound_fp32": bound_bal_qwen,
            "balanced_tree_empirical_max_err_200_perms": max_tree_err_vs_real,
            "sequential_theoretical_bound_fp32": bound_seq_qwen,
            "sequential_empirical_max_err_200_perms": max_seq_err_vs_real,
        },
    }


def verify_theorem32_mellin_bounds() -> dict:
    # 1. Monotonicity of t^2 * exp(-t) requires t >= 2
    ts_below = np.linspace(0.1, 1.99, 200)
    derivs_below = ts_below * (2.0 - ts_below) * np.exp(-ts_below)
    assert np.all(derivs_below > 0.0)
    ts_above = np.linspace(2.0, 50.0, 500)
    derivs_above = ts_above * (2.0 - ts_above) * np.exp(-ts_above)
    assert np.all(derivs_above <= 0.0)

    # 2. Mellin nonlinear SiLU conditioning constant: 18 * zeta(3) / pi^2
    zeta3 = sum(1.0 / (n ** 3) for n in range(1, 20000))
    mellin_cond_const = 18.0 * zeta3 / (math.pi ** 2)

    # 3. Full FP32 execution error on |C|=81 for both FP32-stored weights and BF16-stored weights
    u_fp32 = 2.0 ** -24
    N_q = 39
    eps_disc = 6.26e-6
    eps_tail = 1.0e-5
    eps_trim = 0.00178
    # Nonlinear gate + exp + div + weight rounding in FP32:
    # gate_input has <= gamma_2, amplified by mellin_cond_const <= 2.20, plus exp (<=2u), add/div/mul (<=3u), up_mul (<=2u), down_w (<=u)
    eps_elem_fp32 = 2.20 * gamma(2, u_fp32) + 8.0 * u_fp32
    eps_accum_fp32 = gamma(N_q, u_fp32) + u_fp32
    worst_fp32_at_81 = 81.0 * (eps_disc + eps_tail + eps_trim + eps_elem_fp32 + eps_accum_fp32)
    assert worst_fp32_at_81 < 0.15 < 0.5

    # Also measure exact supremum for BF16-quantized weights executed in FP32
    ks = torch.arange(-18, 21, dtype=torch.float64)
    delta = 0.55
    alphas = torch.exp(ks * delta)
    ws = torch.tensor([12.0 * delta / (math.pi ** 2) * (1.0 if i % 2 == 0 else 1.0035) for i in range(len(ks))], dtype=torch.float64)
    lams = torch.logspace(-2.0, 2.0, 40000, dtype=torch.float64)
    g_w = (-alphas).to(torch.bfloat16).to(torch.float32)
    u_w = (-alphas).to(torch.bfloat16).to(torch.float32)
    d_w = ws.to(torch.bfloat16).to(torch.float32)
    lf = lams.to(torch.float32)
    out = (torch.nn.functional.silu(lf[:, None] * g_w[None, :]) * (lf[:, None] * u_w[None, :])) @ d_w
    mask = (lams >= 0.05) & (lams <= 20.0)
    sup_bf16w_fp32exec_at_81 = 81.0 * float((out[mask].double() - 1.0).abs().max().item())
    assert sup_bf16w_fp32exec_at_81 < 0.25 < 0.5

    return {
        "stage1_monotonicity_threshold_z_min": 2.0,
        "mellin_gate_condition_constant_18zeta3_over_pi2": mellin_cond_const,
        "fp32_full_nonlinear_and_accum_bound_at_C81": worst_fp32_at_81,
        "bf16_weights_in_fp32_exec_sup_err_at_C81": sup_bf16w_fp32exec_at_81,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Theorem 3.2 & Theorem 3.4(2) GEMM tree-bound counterexample checks."
    )
    parser.add_argument(
        "--write-json",
        action="store_true",
        default=False,
        help="Write audit output JSON to disk (default: False, stdout only).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path(__file__).resolve().parent / "gemm_tree_bounds_audit.json",
        help="Destination path when --write-json is enabled.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    res = {
        "theorem_3_4_gemm_tree_bounds": verify_theorem34_gemm_trees(),
        "theorem_3_2_mellin_precision_bounds": verify_theorem32_mellin_bounds(),
    }
    print(json.dumps(res, indent=2))
    if args.write_json:
        out_path = args.out_json
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"\nALL GEMM TREE-BOUND & MATH CHECKS PASSED -> {out_path.name}")
    else:
        print("\nALL GEMM TREE-BOUND & MATH CHECKS PASSED (read-only; pass --write-json to write JSON)")


if __name__ == "__main__":
    main()
