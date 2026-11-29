# Utility Scripts (`scripts/`)

Standalone CLI utilities for inspecting patches, capturing model traces, regenerating visuals, calibrating RMSNorm medians, and uploading patches to Hugging Face Hub.

| Script | Purpose | Example Usage |
| :--- | :--- | :--- |
| [`inspect_circuit.py`](inspect_circuit.py) | Zero-GPU terminal layer summary & live-wire sparkline for `.safetensors` patches | `python scripts/inspect_circuit.py` *(or `circuit-graft-inspect`)* |
| [`visualize_circuit.py`](visualize_circuit.py) | Builds the static browser explorer (`docs/circuit_explorer.html`) from patch metadata | `python scripts/visualize_circuit.py --out docs/circuit_explorer.html` |
| [`capture_hero_trace.py`](capture_hero_trace.py) | Runs IBM Granite 4.2 3B Base vs. `SparseSidecar FP32` and saves `assets/real_granite_trace.json` | `python scripts/capture_hero_trace.py --device mps` |
| [`generate_readme_visuals.py`](generate_readme_visuals.py) | Renders the 4 animated GIFs and 3 vector SVGs into `assets/` and `docs/assets/` | `python scripts/generate_readme_visuals.py` |
| [`calibrate_granite_graft.py`](calibrate_granite_graft.py) | Calibrates per-layer `RMSNorm` medians for IBM Granite 4.2 3B (`data/granite_rms_medians.pt`) | `python scripts/calibrate_granite_graft.py` |
| [`calibrate_qwen35_graft.py`](calibrate_qwen35_graft.py) | Calibrates per-layer `RMSNorm` medians for Qwen 3.5 4B (`data/qwen35_graft_calib.pt`) | `python scripts/calibrate_qwen35_graft.py` |
| [`publish_hf_patches.py`](publish_hf_patches.py) | Uploads SHA-256-verified `.safetensors` patches to Hugging Face Hub (`private=True` default) | `python scripts/publish_hf_patches.py --repo-id <owner>/<repo>` |
