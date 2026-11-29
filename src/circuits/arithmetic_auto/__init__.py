"""Automated Declarative Multi-Digit Arithmetic Circuit Compiler.

Synthesizes end-to-end Layer-0 embeddings, cross-token routing slices (Indefinite-RoPE GQA
or memoryless GatedDeltaNet cascades), Mellin-SwiGLU parser/ALU/emitter banks, and untied
or differential tied readouts directly from `(DeclarativeArithmeticSpec, model_config, tokenizer)`
with zero manual wire indices, zero hardcoded layer numbers, and zero hardcoded BPE tables.
"""
from .compiler_ir import (
    AutoNumericLexer,
    BackboneProfile,
    CompilerReport,
    DeclarativeArithmeticSpec,
    UnifiedDAGCompiler,
    Wire,
    enumerate_compositions,
    save_sparse_patch_safetensors,
)
from .declarative_arithmetic_compiler import (
    auto_calibrate_rms_medians,
    compile_declarative_arithmetic,
    compile_symbolic_alu_dag,
)

__all__ = [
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
]
