"""A CPU Inside an LLM: Zero-Gradient Compilation of Exact Circuits into Pretrained Weights.

Public Python API facade over the SHA-256-pinned analytical primitives, automated 5-stage
declarative compilers, factorized SparseSidecar runtime, Hub helpers, and circuit visualizer.
"""
from __future__ import annotations

try:
    from .circuits.arithmetic_auto import (
        AutoNumericLexer,
        BackboneProfile,
        CompilerReport,
        DeclarativeArithmeticSpec,
        UnifiedDAGCompiler,
        Wire,
        auto_calibrate_rms_medians,
        compile_declarative_arithmetic,
        compile_symbolic_alu_dag,
        enumerate_compositions,
        save_sparse_patch_safetensors,
    )
    from .primitives.mellin_primitives import (
        GQAAttnCompiler,
        MellinSwiGLUBank,
        PreStepRingPool,
        synthesize_indefinite_rope_kernel,
    )
    from .primitives.qwen35_deltanet_shift import (
        EXTRA_K_HEADS,
        EXTRA_V_HEADS,
        GatedDeltaShiftCompiler,
        forward_deltanet_shift_sim,
    )
    from .sidecar.sparse_sidecar_runtime import (
        GroupQuantLinear,
        SparseSidecarGranite,
        SparseSidecarQwen35,
        quantize_backbone_linear_layers,
    )
except ImportError:
    # Editable / PYTHONPATH=src checkout fallback (keeps Table-17 src/primitives/* paths intact)
    from circuits.arithmetic_auto import (
        AutoNumericLexer,
        BackboneProfile,
        CompilerReport,
        DeclarativeArithmeticSpec,
        UnifiedDAGCompiler,
        Wire,
        auto_calibrate_rms_medians,
        compile_declarative_arithmetic,
        compile_symbolic_alu_dag,
        enumerate_compositions,
        save_sparse_patch_safetensors,
    )
    from primitives.mellin_primitives import (
        GQAAttnCompiler,
        MellinSwiGLUBank,
        PreStepRingPool,
        synthesize_indefinite_rope_kernel,
    )
    from primitives.qwen35_deltanet_shift import (
        EXTRA_K_HEADS,
        EXTRA_V_HEADS,
        GatedDeltaShiftCompiler,
        forward_deltanet_shift_sim,
    )
    from sidecar.sparse_sidecar_runtime import (
        GroupQuantLinear,
        SparseSidecarGranite,
        SparseSidecarQwen35,
        quantize_backbone_linear_layers,
    )

from .hub import DEFAULT_HF_REPO_ID, KNOWN_PATCHES, resolve_patch_path, sha256_file
from .visualizer import inspect_patch, render_explorer_html

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # Analytical primitives (SHA-256 pinned to arXiv:2611.26450 Table 17)
    "MellinSwiGLUBank",
    "GQAAttnCompiler",
    "PreStepRingPool",
    "synthesize_indefinite_rope_kernel",
    "GatedDeltaShiftCompiler",
    "forward_deltanet_shift_sim",
    "EXTRA_K_HEADS",
    "EXTRA_V_HEADS",
    # Automated 5-stage arithmetic compiler
    "AutoNumericLexer",
    "BackboneProfile",
    "CompilerReport",
    "DeclarativeArithmeticSpec",
    "UnifiedDAGCompiler",
    "Wire",
    "auto_calibrate_rms_medians",
    "compile_declarative_arithmetic",
    "compile_symbolic_alu_dag",
    "enumerate_compositions",
    "save_sparse_patch_safetensors",
    # Factorized SparseSidecar & Hybrid PTQ runtime
    "GroupQuantLinear",
    "SparseSidecarGranite",
    "SparseSidecarQwen35",
    "quantize_backbone_linear_layers",
    # Hub & Visualizer helpers
    "DEFAULT_HF_REPO_ID",
    "KNOWN_PATCHES",
    "resolve_patch_path",
    "sha256_file",
    "inspect_patch",
    "render_explorer_html",
]
