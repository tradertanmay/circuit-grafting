# Source Code Overview (`src/`)

Module layout for the analytical primitives, compilers, sidecar runtime, and inspection tools.

> **SHA-256 Frozen Files (Table 17 of `arXiv:2611.26450`):**
> `src/primitives/mellin_primitives.py` and `src/primitives/qwen35_deltanet_shift.py` are pinned to the paper's Table 17 manifest (`python eval/verify_sha256_manifest.py`). Do not modify or move them.

---

## Module Layout

### 1. Public API & Patch Loading (`src/circuit_grafting/`)
- [`circuit_grafting/__init__.py`](circuit_grafting/__init__.py): Top-level exports (`SparseSidecarGranite`, `SparseSidecarQwen35`, compilers, primitives, visualizers).
- [`circuit_grafting/hub.py`](circuit_grafting/hub.py): Offline-first patch resolver (`resolve_patch_path`) with SHA-256 verification.

### 2. Analytical Primitives (`src/primitives/`) *[SHA-256 Pinned]*
Core mathematical building blocks from Theorems 3.2 and 3.3 (463 lines total):
- [`primitives/mellin_primitives.py`](primitives/mellin_primitives.py) *(340 lines)*: `MellinSwiGLUBank` (`256×` RMSNorm scale cancellation), `PreStepRingPool`, and `synthesize_indefinite_rope_kernel` + `GQAAttnCompiler` for RoPE-GQA models.
- [`primitives/qwen35_deltanet_shift.py`](primitives/qwen35_deltanet_shift.py) *(123 lines)*: `GatedDeltaShiftCompiler` for memoryless SiLU-antisymmetric causal shifts on `Qwen3.5` hybrid linear-attention layers (`0/8` full-attention layers touched).

### 3. Sparse Sidecar Runtime (`src/sidecar/`)
Executes a compiled `.safetensors` patch alongside a frozen `BF16` or `INT4` backbone without allocating a dense `(d + K)` weight matrix:
- [`sidecar/sparse_sidecar_runtime.py`](sidecar/sparse_sidecar_runtime.py) *(540 lines)*: `SparseSidecarGranite`, `SparseSidecarQwen35`, `forward_logits(..., return_circuit_delta=True)`, `generate_greedy(..., stop_on_circuit_disengage=...)`, and `GroupQuantLinear` (`INT4`/`INT8` backbone + `FP32` circuit sidecar).

### 4. Circuit Compilers (`src/circuits/`)
Compiles circuit specifications into sparse layer matrices:
- **`circuits/arithmetic_auto/`**: Automated 5-stage multi-digit BPE compiler (`D = 4, 6, 8` digits):
  - [`compiler_ir.py`](circuits/arithmetic_auto/compiler_ir.py): Typed wire IR, liveness analysis, and graph-coloring register allocation.
  - [`declarative_arithmetic_compiler.py`](circuits/arithmetic_auto/declarative_arithmetic_compiler.py): Lexer, symbolic ALU DAG, emitter synthesis, and `.safetensors` export.
- **`circuits/boolean/`**: Automated 5-stage propositional Boolean DAG compiler:
  - [`declarative_boolean_compiler.py`](circuits/boolean/declarative_boolean_compiler.py): Compiles 3-literal Boolean expressions onto Granite & Qwen (`1,728/1,728` exact).
- **`circuits/granite/`**: Reference 40-layer IBM Granite 4.2 3B ALU compiler (`granite_token_map.py`, `circuit_wires.py`, `circuit_parser_out.py`, `circuit_alu.py`, `compile_granite_alu.py`, `granite_v2_compiler.py`).
- **`circuits/qwen35/`**: Reference 32-layer Qwen 3.5 4B hybrid GatedDeltaNet ALU compiler (`qwen35_wires.py`, `qwen35_parser.py`, `qwen35_alu_19l.py`, `qwen35_emitter.py`, `compile_qwen35_alu.py`, `qwen35_v2_compiler.py`).

### 5. Inspection & Visualization (`src/circuit_grafting/`)
- [`circuit_grafting/cli_inspector.py`](circuit_grafting/cli_inspector.py) *(126 lines)*: Zero-GPU terminal layer summary and live-wire sparkline (`circuit-graft-inspect`).
- [`circuit_grafting/visualizer.py`](circuit_grafting/visualizer.py): Parses `.safetensors` layer schedules and builds the static browser explorer (`docs/circuit_explorer.html`).
