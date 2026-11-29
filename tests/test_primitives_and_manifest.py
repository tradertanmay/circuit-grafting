"""Fast CPU-only unit and verification tests for arXiv:2611.26450."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
PRIM_DIR = REPO_ROOT / "src" / "primitives"
SRC_DIR = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(PRIM_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mellin_primitives import MellinSwiGLUBank, PreStepRingPool, synthesize_indefinite_rope_kernel  # noqa: E402
from qwen35_deltanet_shift import GatedDeltaShiftCompiler, forward_deltanet_shift_sim  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_frozen_sha256_manifest():
    manifest = json.loads((REPO_ROOT / "patches" / "patch_manifest.json").read_text(encoding="utf-8"))
    expected = {
        REPO_ROOT / "src" / "primitives" / "mellin_primitives.py":
            "142215579efda6af106b0dd22f66422a4d2cde8b97c35893896b8a44ed4b547d",
        REPO_ROOT / "src" / "primitives" / "qwen35_deltanet_shift.py":
            "185c5bea5ab0e48b35e40810f6bee418a2b8508d509f6a200a07e3be1fc7883d",
        REPO_ROOT / "patches" / "granite_4_2_3b_v2_patch.safetensors":
            manifest["granite_4_2_3b_v2"]["sha256"],
        REPO_ROOT / "patches" / "qwen_3_5_4b_v2_patch.safetensors":
            manifest["qwen_3_5_4b_v2"]["sha256"],
    }
    for path, exp in expected.items():
        assert path.exists(), f"Missing frozen artifact: {path}"
        assert _sha256(path) == exp, f"SHA-256 mismatch for {path}"


def test_mellin_swiglu_256x_scale_invariance():
    bank = MellinSwiGLUBank(d_model=3, pass_delta=0.55)
    alphas = torch.exp(torch.arange(-12, 13, dtype=torch.float64) * 0.55)
    w = 12.0 * 0.55 / (float(np.pi) ** 2)
    for alpha in alphas.tolist():
        bank.add_raw_neuron({0: -alpha}, {1: -alpha}, {2: w})
    G, U, D = bank.materialize()

    payload = 7.25
    errs = []
    for exp in range(-4, 5):  # 256x unknown RMSNorm swing
        lam = 2.0 ** exp
        h_tilde = torch.tensor([lam, payload * lam, 0.0], dtype=torch.float64)
        out = D @ (F.silu(G @ h_tilde) * (U @ h_tilde))
        errs.append(abs(float(out[2].item()) - payload) / payload)
    assert max(errs) < 1.60e-4


def test_indefinite_rope_kernel_minimax_separation():
    w_eff, inv_freq, info = synthesize_indefinite_rope_kernel(rotary_dim=64, rope_theta=10000.0, max_delta=1024)
    assert w_eff.shape == inv_freq.shape
    assert abs(info["S_0"] - 1.0) < 1e-6
    assert info["max_S_other"] < -0.30


def test_deltanet_memoryless_shift_scale_cancellation():
    gdn = GatedDeltaShiftCompiler(d_model=4, d_ref_all=0, is_linear_layer=True)
    gdn.add_shift_group(delta=2, f_ref_out=2, payload_pairs=[({1: 1.0}, {3: 1.0})])
    norm_w = torch.linspace(0.7, 1.4, 128, dtype=torch.float64).repeat(6)
    O_scaled = gdn.O_raw / norm_w.unsqueeze(0)

    x_seq = [3.0, 9.0, 4.0, 1.0, 8.0]
    s_seq = [0.42, 1.85, 0.73, 3.10, 1.15]
    h_in = torch.tensor([[s_t, x_t * s_t, 0.0, 0.0] for x_t, s_t in zip(x_seq, s_seq)], dtype=torch.float64)
    y_out = forward_deltanet_shift_sim(
        h_in, gdn.Q.T, gdn.K.T, gdn.V.T, gdn.conv_Q, gdn.conv_K, gdn.conv_V,
        gdn.Z.T, gdn.B.T, O_scaled.T, norm_w[:128],
    )
    for t in (2, 3, 4):
        recovered = float((y_out[t, 3] / y_out[t, 2]).item())
        assert abs(recovered - x_seq[t - 2]) < 1e-6


def test_compiler_and_sidecar_imports():
    from circuits.arithmetic_auto import DeclarativeArithmeticSpec, compile_declarative_arithmetic  # noqa: F401
    from circuits.boolean.declarative_boolean_compiler import eval_boolean_spec  # noqa: F401
    from sidecar.sparse_sidecar_runtime import GroupQuantLinear, SparseSidecarGranite, SparseSidecarQwen35  # noqa: F401

    # Verify Boolean precedence: NOT > AND > OR/XOR
    assert eval_boolean_spec(0, True, "OR", 0, False, "AND", 0, False) is True
    assert eval_boolean_spec(0, False, "OR", 0, True, "AND", 0, True) is True
    assert eval_boolean_spec(0, True, "XOR", 0, True, "AND", 0, False) is True
    assert PreStepRingPool is not None


def test_public_package_api_and_visualizer(tmp_path):
    import circuit_grafting as cg

    g_path = cg.resolve_patch_path("granite", verify_sha256=True)
    q_path = cg.resolve_patch_path("qwen", verify_sha256=True)
    assert g_path.exists() and q_path.exists()

    g_info = cg.inspect_patch(g_path, label="Granite")
    q_info = cg.inspect_patch(q_path, label="Qwen")
    assert g_info["width_K"] == 1140 and g_info["num_layers"] == 40
    assert q_info["width_K"] == 2555 and q_info["num_layers"] == 32
    assert q_info["untouched_full_attn_layers"] == 8

    out_html = cg.render_explorer_html([g_info, q_info], tmp_path / "explorer.html")
    assert out_html.exists() and out_html.stat().st_size > 5_000

    from circuit_grafting.cli_inspector import render_terminal_blueprint

    tui = render_terminal_blueprint(q_path, color=False)
    assert "8/8 UNTOUCHED" in tui and "2,386,234" in tui


def test_compiled_tc0_circuits_demo():
    import demo_minimal

    demo_minimal.run_circuits_demo()
