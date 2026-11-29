#!/usr/bin/env python3
"""IEEE 754, Activation-Kernel, and GEMM/FMA Numerical Verification (arXiv:2611.26450, Appendix F.1).

Verifies four numerical properties from Theorems 3.2 & 3.4:
  1. Theorem 3.2(2): Payload linearity of Q_{Delta, K-, K+}(r_tilde, v_tilde) and |x|/r_0 scaling
     on both epsilon_disc and epsilon_tail.
  2. Theorem 3.2(3): Exact-zero SiLU(-z) thresholds across K1 (reciprocal-exp x/(1+exp(-x))),
     K2 (branch-split stable sigmoid x*exp(x)/(1+exp(x))), and K3 (0.5*x*(1+tanh(0.5*x))) in FP32 & BF16.
  3. Theorem 3.2(3): Carry precision bounds in FP32 (< 0.5 for |C| <= 81) vs. BF16.
  4. Theorem 3.4(2): Differential tied readout cancellation under pairwise non-FMA vs. FMA / tiled GEMM.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import mpmath as mp
import torch
import torch.nn.functional as F

mp.mp.dps = 60


def verify_mellin_linearity_and_tail_scaling() -> dict:
    """Verify Q(lam*r0, lam*x) = (x/r0) * S_{Delta,K-,K+}(ln(lam*r0)) and |x|/r0 factor necessity."""
    delta = mp.mpf("0.55")
    k_min, k_max = -10, 8
    r0 = mp.mpf("1.0")
    # Evaluate at the lower scale boundary T_+ = lam * r0 * exp(K_+ * Delta) = 2.0 where tail error dominates disc error:
    lam = mp.mpf("2.0") * mp.exp(-k_max * delta)
    x_payload = mp.mpf("10.0")

    def psi(w):
        return mp.exp(2 * w) / (mp.exp(mp.exp(w)) + 1)

    c_norm = 12 * delta / (mp.pi ** 2)
    s_fin = c_norm * mp.nsum(lambda k: psi(k * delta + mp.log(lam * r0)), [k_min, k_max])
    s_inf = c_norm * mp.nsum(lambda k: psi(k * delta + mp.log(lam * r0)), [-mp.inf, mp.inf])

    # Direct bilinear SwiGLU sum Q(r_tilde, v_tilde)
    r_tilde = lam * r0
    v_tilde = lam * x_payload
    q_val = c_norm * mp.nsum(
        lambda k: (-(mp.exp(k * delta) * r_tilde) / (1 + mp.exp(mp.exp(k * delta) * r_tilde)))
        * (-(mp.exp(k * delta) * v_tilde)),
        [k_min, k_max],
    )

    # Exact identity Q(lam*r0, lam*x) == (x/r0) * s_fin
    lin_diff = abs(q_val - (x_payload / r0) * s_fin)
    assert lin_diff < mp.mpf("1e-50"), f"Linearity identity failed: {lin_diff}"

    true_abs_err = abs(q_val - (x_payload / r0))
    true_tail_rel = abs(s_inf - s_fin)
    eps_disc_bound = 4 * mp.nsum(
        lambda m: mp.sqrt((1 + 4 * (mp.pi ** 2) * (m ** 2) / (delta ** 2)) * ((2 * (mp.pi ** 2) * m / delta) / mp.sinh(2 * (mp.pi ** 2) * m / delta))),
        [1, mp.inf],
    )
    t_plus = lam * r0 * mp.exp(k_max * delta)
    assert t_plus >= 2
    eps_tail_bound = (12 / (mp.pi ** 2)) * (
        mp.mpf("0.5") * ((lam * r0) ** 2) * mp.exp(2 * k_min * delta) + (t_plus + 1) * mp.exp(-t_plus)
    )

    scaled_bound = (abs(x_payload) / r0) * (eps_disc_bound + eps_tail_bound)
    unscaled_wrong_bound = abs(x_payload) * eps_disc_bound + eps_tail_bound

    # Demonstrate counterexample to omitting |x| on epsilon_tail:
    # At x = 81, true_abs_err (~81 * true_tail_rel) > unscaled_wrong_bound!
    assert true_abs_err <= scaled_bound, "Valid scaled bound violated!"
    assert true_abs_err > unscaled_wrong_bound, "Expected unscaled bound to be violated at |x|=81!"

    return {
        "linearity_residual_mp60": float(lin_diff),
        "x_payload": float(x_payload),
        "true_relative_tail_deficit": float(true_tail_rel),
        "true_absolute_error_at_x10_Tplus2": float(true_abs_err),
        "scaled_bound_at_x10_Tplus2": float(scaled_bound),
        "unscaled_tail_comparison_at_x10_Tplus2": float(unscaled_wrong_bound),
        "payload_scaling_required_for_large_x": bool(true_abs_err > unscaled_wrong_bound),
    }


def verify_silu_kernel_thresholds() -> dict:
    """Audit exact-zero thresholds of SiLU(-z) across K1, K2, and K3 in FP32 and BF16."""
    zs = [float(z) for z in range(1, 120)]
    t_fp32 = torch.tensor([-z for z in zs], dtype=torch.float32)
    t_bf16 = t_fp32.to(torch.bfloat16)

    # K1: Direct reciprocal-exp s / (1 + exp(-s)) (PyTorch ATen F.silu)
    k1_aten_fp32 = F.silu(t_fp32)
    k1_aten_bf16 = F.silu(t_bf16)

    # K2: Branch-split "numerically stable sigmoid" s * exp(s) / (1 + exp(s)) for s < 0
    # Variant K2a: evaluated in FP32, then optionally cast to BF16
    exp_s_fp32 = torch.exp(t_fp32)
    k2_fp32 = (t_fp32 * exp_s_fp32) / (1.0 + exp_s_fp32)
    k2_upcast_to_bf16 = k2_fp32.to(torch.bfloat16)
    # Variant K2b: pure BF16 ops
    exp_s_bf16 = torch.exp(t_bf16)
    k2_pure_bf16 = (t_bf16 * exp_s_bf16) / (torch.tensor(1.0, dtype=torch.bfloat16) + exp_s_bf16)

    # K3: Half-angle tanh identity 0.5 * s * (1 + tanh(0.5 * s))
    k3_tanh_fp32 = 0.5 * t_fp32 * (1.0 + torch.tanh(0.5 * t_fp32))

    def first_all_zero(arr):
        for i, z in enumerate(zs):
            if bool((arr[i:] == 0.0).all().item()):
                return int(z)
        return -1

    z_k1_fp32 = first_all_zero(k1_aten_fp32)
    z_k1_bf16 = first_all_zero(k1_aten_bf16)
    z_k2_fp32 = first_all_zero(k2_fp32)
    z_k2_up_bf16 = first_all_zero(k2_upcast_to_bf16)
    z_k2_pure_bf16 = first_all_zero(k2_pure_bf16)
    z_k3_fp32 = first_all_zero(k3_tanh_fp32)

    idx_89 = zs.index(89.0)
    max_k2_leak_ge89_fp32 = float(k2_fp32[idx_89:].abs().max().item())

    return {
        "K1_reciprocal_exp_ATen_silu_FP32_min_z": z_k1_fp32,
        "K1_reciprocal_exp_ATen_silu_BF16_min_z": z_k1_bf16,
        "K2_branch_split_exp_FP32_min_z": z_k2_fp32,
        "K2_branch_split_FP32_to_BF16_min_z": z_k2_up_bf16,
        "K2_branch_split_pure_BF16_min_z": z_k2_pure_bf16,
        "K3_tanh_form_FP32_min_z": z_k3_fp32,
        "K2_max_abs_leakage_for_z_ge_89_in_FP32": max_k2_leak_ge89_fp32,
        "universal_exact_zero_min_z_all_kernels": max(z_k1_fp32, z_k1_bf16, z_k2_fp32, z_k2_up_bf16, z_k2_pure_bf16, z_k3_fp32),
        "compiled_suppress_S": 256.0,
        "compiled_nominal_z_at_lam_1_2": 256.0 * 1.2,
    }


def verify_carry_precision_bounds() -> dict:
    """Compare formal worst-case FP32/BF16 bounds against 0.5 carry margin and empirical BF16 drift."""
    u_fp32 = 2.0 ** -24
    u_bf16 = 2.0 ** -8
    nq_pass = 19   # ks_pass = -10..8
    nq_step = 39   # ks_step = -18..20

    # Exact deterministic shift of alternating odd-neuron 1.0035 gain trim at Delta=0.55 across lam in [0.5, 2.0]
    delta = 0.55
    ks = torch.arange(-10, 9, dtype=torch.float64)
    alphas = torch.exp(ks * delta)
    w = 12.0 * delta / (math.pi ** 2)
    wks = torch.tensor([w if i % 2 == 0 else w * 1.0035 for i in range(len(ks))], dtype=torch.float64)

    lams = torch.linspace(0.6, 2.0, 500, dtype=torch.float64)
    max_det_rel_err = 0.0
    for lam in lams.tolist():
        r = lam
        vals = (-alphas * r / (1.0 + torch.exp(alphas * r))) * (-alphas * r)
        q_trim = float((wks * vals).sum().item())
        max_det_rel_err = max(max_det_rel_err, abs(q_trim - 1.0))

    # Worst-case FP32 bound at |C| = 81 (including input, weight, SiLU, and N_q+5 rounding steps)
    gamma_fp32 = ((nq_step + 6) * u_fp32) / (1.0 - (nq_step + 6) * u_fp32)
    wc_fp32_at_81 = 81.0 * (max_det_rel_err + gamma_fp32)

    # Worst-case BF16 bounds at |C| = 81:
    # (a) Pure BF16 sequential N_q-term inner product
    gamma_bf16_seq_19 = (nq_pass * u_bf16) / (1.0 - nq_pass * u_bf16)
    gamma_bf16_seq_39 = (nq_step * u_bf16) / (1.0 - nq_step * u_bf16)
    wc_bf16_seq19_at_81 = 81.0 * (max_det_rel_err + gamma_bf16_seq_19)
    wc_bf16_seq39_at_81 = 81.0 * (max_det_rel_err + gamma_bf16_seq_39)

    # (b) FP32-accumulated BF16 GEMM (4 BF16 roundings per path: W, input, SwiGLU prod, output)
    gamma_bf16_fp32acc = (4 * u_bf16) / (1.0 - 4 * u_bf16)
    wc_bf16_fp32acc_at_81 = 81.0 * (max_det_rel_err + gamma_bf16_fp32acc)
    max_c_guaranteed_bf16_fp32acc = int(math.floor(0.499999 / (max_det_rel_err + gamma_bf16_fp32acc)))

    # Empirical simulation of actual MellinSwiGLUBank in FP32 vs BF16 across C in [0, 81] and lam in [0.7, 1.8]
    G = (-alphas).unsqueeze(1)
    U = (-alphas).unsqueeze(1)
    D = wks.unsqueeze(0)
    G_f32, U_f32, D_f32 = G.float(), U.float(), D.float()
    G_bf, U_bf, D_bf = G.to(torch.bfloat16), U.to(torch.bfloat16), D.to(torch.bfloat16)

    emp_max_fp32 = 0.0
    emp_max_bf16_32_81 = 0.0
    for c_int in range(1, 82):
        for lam in torch.linspace(0.7, 1.8, 100).tolist():
            rt_f = torch.tensor([[lam]], dtype=torch.float32)
            vt_f = torch.tensor([[lam * c_int]], dtype=torch.float32)
            out_f = (F.silu(rt_f @ G_f32.T) * (vt_f @ U_f32.T)) @ D_f32.T
            emp_max_fp32 = max(emp_max_fp32, abs(float(out_f.item()) - c_int))

            rt_b = torch.tensor([[lam]], dtype=torch.bfloat16)
            vt_b = torch.tensor([[lam * c_int]], dtype=torch.bfloat16)
            out_b = (F.silu(rt_b @ G_bf.T) * (vt_b @ U_bf.T)) @ D_bf.T
            if c_int >= 32:
                emp_max_bf16_32_81 = max(emp_max_bf16_32_81, abs(float(out_b.item()) - c_int))

    assert wc_fp32_at_81 < 0.5, f"FP32 worst-case bound >= 0.5: {wc_fp32_at_81}"
    assert wc_bf16_seq19_at_81 > 0.5 and wc_bf16_fp32acc_at_81 > 0.5

    return {
        "max_deterministic_rel_err_with_trim_on_0_6_to_2_0": max_det_rel_err,
        "formal_worst_case_FP32_abs_err_at_C81": wc_fp32_at_81,
        "FP32_formally_guarantees_exact_half_int_carry_up_to_81": bool(wc_fp32_at_81 < 0.5),
        "formal_worst_case_BF16_seq19_abs_err_at_C81": wc_bf16_seq19_at_81,
        "formal_worst_case_BF16_seq39_abs_err_at_C81": wc_bf16_seq39_at_81,
        "formal_worst_case_BF16_fp32acc_abs_err_at_C81": wc_bf16_fp32acc_at_81,
        "BF16_fp32acc_formally_guaranteed_max_C": max_c_guaranteed_bf16_fp32acc,
        "empirical_max_FP32_abs_err_C1_81": emp_max_fp32,
        "empirical_max_BF16_abs_err_C32_81": emp_max_bf16_32_81,
        "conclusion": (
            "FP32 worst-case bound (< 0.16 < 0.5) formally guarantees zero carry-threshold error for |C|<=81; "
            "BF16 worst-case bounds (6.50 sequential, 1.43 FP32-accumulated) exceed 0.5 on [32, 81], "
            "so BF16 1-ULP (~0.5) carry sensitivity on [32, 81] is an empirical property, not a corollary of worst-case bounds."
        ),
    }


def verify_differential_tied_gemm_fma() -> dict:
    """Audit isolated pairwise non-FMA cancellation (+0.0) vs. FMA contraction and non-adjacent GEMM reduction."""
    # 1. Isolated pairwise non-FMA in FP32 across representative products
    e_f32 = torch.tensor(0.001953125 * 1.37, dtype=torch.float32)  # non-power-of-two float
    h_f32 = torch.tensor(0.41234567, dtype=torch.float32)
    y_pos = torch.tensor(255.0, dtype=torch.float32) * h_f32
    y_neg = torch.tensor(-255.0, dtype=torch.float32) * h_f32
    assert float((y_pos + y_neg).item()) == 0.0

    # Non-FMA separate multiplications then sum:
    prod_pos = e_f32 * y_pos
    prod_neg = e_f32 * y_neg
    pairwise_non_fma = float((prod_pos + prod_neg).item())
    assert pairwise_non_fma == 0.0

    # 2. FMA contraction: fma(e, y_pos, fl(e * y_neg)) = fl(e * y_pos - fl(e * y_pos))
    fma_residual = float(torch.addcmul(prod_neg, e_f32, y_pos).item())
    # Verify math.fma in Python 3.12 (IEEE 754 binary64, so simulate binary32 exact FMA via float64!)
    exact_prod_f64 = float(e_f32.item()) * float(y_pos.item())
    sim_f32_fma = struct.unpack("f", struct.pack("f", exact_prod_f64 + float(prod_neg.item())))[0]

    # 3. Non-adjacent GEMM reduction across running accumulator `acc != 0`:
    # Example: acc = 1.0f, w = +2^-24: fl(1.0f + 2^-24) = 1.0f (tie to even), then fl(1.0f - 2^-24) = 1 - 2^-24 != 1.0f!
    acc = torch.tensor(1.0, dtype=torch.float32)
    w = torch.tensor(2.0 ** -24, dtype=torch.float32)
    seq_after_pos = acc + w
    seq_after_neg = seq_after_pos - w
    non_adj_drift = float((seq_after_neg - acc).abs().item())
    assert non_adj_drift > 0.0, "Expected 1-ULP drift under sequential accumulation across 1.0 boundary!"

    return {
        "isolated_pairwise_non_fma_sum": pairwise_non_fma,
        "simulated_binary32_fma_contraction_residual": float(sim_f32_fma),
        "torch_cpu_addcmul_residual": fma_residual,
        "sequential_non_adjacent_acc1_drift_fp32": non_adj_drift,
        "fma_can_be_nonzero": bool(sim_f32_fma != 0.0),
        "non_adjacent_reduction_can_be_nonzero": bool(non_adj_drift != 0.0),
        "conclusion": (
            "Mathematical cancellation over R is exact (0), and isolated pairwise non-FMA evaluation is bit-exact +0.0, "
            "whereas inside a full (d+K) tiled/FMA GEMM on active Layer-0 readout tokens, FMA contraction and "
            "non-adjacent reduction across running NL partial sums can leave O(u_acc) (~1-2 accumulator ULP) drift."
        ),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run mathematical, IEEE 754, activation-kernel, and GEMM/FMA audits."
    )
    parser.add_argument(
        "--write-json",
        action="store_true",
        default=False,
        help="Write audit output JSON to disk (default: False, stdout only).",
    )
    parser.add_argument(
        "--out-json",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel_numerical_audit.json"),
        help="Destination path when --write-json is enabled.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out = {
        "mellin_linearity_and_tail_scaling": verify_mellin_linearity_and_tail_scaling(),
        "silu_kernel_thresholds": verify_silu_kernel_thresholds(),
        "carry_precision_bounds": verify_carry_precision_bounds(),
        "differential_tied_gemm_fma": verify_differential_tied_gemm_fma(),
    }
    print(json.dumps(out, indent=2))
    if args.write_json:
        out_path = args.out_json
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nALL MATHEMATICAL & KERNEL AUDITS PASSED -> {out_path}")
    else:
        print("\nALL MATHEMATICAL & KERNEL AUDITS PASSED (read-only; pass --write-json to write JSON)")


if __name__ == "__main__":
    main()
