#!/usr/bin/env python3
"""Rich ANSI Terminal Circuit Visualizer for arXiv:2611.26450 sparse patches.

Renders a live, zero-dependency colored terminal blueprint of any compiled `.safetensors`
circuit patch — per-layer Mellin-SwiGLU & routing NNZ bars, untouched full-attention
markers, live wire sparkline, and RMSNorm calibration curve.

Usage:
    python scripts/inspect_circuit.py
    python scripts/inspect_circuit.py --model qwen
    circuit-graft-inspect --patch patches/granite_4_2_3b_v2_patch.safetensors
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .visualizer import inspect_patch

GOLD = "\033[38;5;179m"
ICE = "\033[38;5;110m"
SAGE = "\033[38;5;108m"
WHITE = "\033[97m"
GRAY = "\033[37m"
DIM = "\033[90m"
BOLD = "\033[1m"
RESET = "\033[0m"
SPARKS = "▁▂▃▄▅▆▇█"


def _sparkline(vals: list[float]) -> str:
    hi = max(vals) if vals else 1.0
    lo = min(vals) if vals else 0.0
    span = max(hi - lo, 1e-9)
    return "".join(SPARKS[min(7, int((v - lo) / span * 7.999))] for v in vals)


def render_terminal_blueprint(patch_path: str | Path, label: str | None = None, color: bool = True) -> str:
    info = inspect_patch(patch_path, label=label)
    c_gold = GOLD if color else ""
    c_ice = ICE if color else ""
    c_sage = SAGE if color else ""
    c_wht = WHITE if color else ""
    c_gry = GRAY if color else ""
    c_dim = DIM if color else ""
    c_bold = BOLD if color else ""
    c_rst = RESET if color else ""

    lines = []
    bar = "━" * 78
    lines.append(f"{c_dim}{bar}{c_rst}")
    lines.append(f"{c_gold}●{c_rst} {c_bold}{c_wht}{info['label']}{c_rst}")
    lines.append(
        f"  K={c_bold}{info['width_K']:,}{c_rst}  |  NNZ={c_bold}{info['declared_nnz']:,}{c_rst} "
        f"({info['patch_mb']} MB)  |  ROUTING={c_ice}{info['active_routing_layers']}/{info['num_layers']}{c_rst}  |  "
        f"PEAK LIVE={c_gold}{info['peak_live_wires']}w{c_rst}"
    )
    if info["untouched_full_attn_layers"]:
        lines.append(f"  FULL-ATTENTION: {c_sage}{info['untouched_full_attn_layers']}/8 UNTOUCHED (0 nnz){c_rst}")
    lines.append(f"  READOUT: {info['readout_desc']}  |  SHA-256: {c_dim}{info['sha256'][:16]}...{c_rst}")
    lines.append(f"{c_dim}{bar}{c_rst}")

    layers = info["layers"]
    max_nnz = max((l["total_nnz"] for l in layers), default=1)
    max_bar = 34

    lines.append(f"  {'LAYER':<5} {'NNZ (Silver=MLP, Ice=Routing)':<36} {'TOTAL':>7}  {'LIVE':>5}  {'ROUTING SUBLAYER'}")
    lines.append(f"  {c_dim}{'-' * 74}{c_rst}")

    for l in layers:
        mlp_w = int(round((l["mlp_nnz"] / max_nnz) * max_bar))
        rt_w = int(round((l["routing_nnz"] / max_nnz) * max_bar))
        if l["routing_nnz"] > 0 and rt_w == 0:
            rt_w = 1
        pad_w = max(0, max_bar - mlp_w - rt_w)
        bar_str = f"{c_gry}{'█' * mlp_w}{c_ice}{'█' * rt_w}{c_dim}{'·' * pad_w}{c_rst}"

        rk = l["routing_kind"]
        if rk == "full_attn_untouched":
            tag = f"{c_sage}[FULL-ATTN UNTOUCHED]{c_rst}"
        elif l["routing_nnz"] > 0:
            tag = f"{c_ice}{l['routing_detail']}{c_rst}"
        else:
            tag = f"{c_dim}MLP-only{c_rst}"

        lines.append(
            f"  L{l['layer']:02d}   {bar_str}  {l['total_nnz']:>7,}  {c_gold}{l['live_wires']:>4}w{c_rst}  {tag}"
        )

    live_sp = _sparkline([float(l["live_wires"]) for l in layers])
    rms_sp = _sparkline([float(l["rms_in_med"]) for l in layers])
    lines.append(f"{c_dim}  {'-' * 74}{c_rst}")
    lines.append(f"  LIVE WIRES L0→L{len(layers)-1}:  {c_gold}{live_sp}{c_rst}  (peak {info['peak_live_wires']}/{info['width_K']})")
    lines.append(f"  PRE-RMSNORM MED:   {c_ice}{rms_sp}{c_rst}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    from .hub import resolve_patch_path

    parser = argparse.ArgumentParser(description="Interactive ANSI terminal visualizer for compiled circuit patches.")
    parser.add_argument("--model", choices=["granite", "qwen", "both"], default="both")
    parser.add_argument("--patch", default=None, help="Inspect a custom .safetensors patch path.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI color escape codes.")
    args = parser.parse_args()

    use_color = (not args.no_color) and sys.stdout.isatty()
    if args.patch:
        print(render_terminal_blueprint(args.patch, color=use_color))
        return 0

    targets = []
    if args.model in ("granite", "both"):
        targets.append((resolve_patch_path("granite"), "IBM Granite 4.2 3B (40L Dense RoPE-GQA)"))
    if args.model in ("qwen", "both"):
        targets.append((resolve_patch_path("qwen"), "Alibaba Qwen 3.5 4B (32L Hybrid GatedDeltaNet)"))

    for path, lbl in targets:
        print(render_terminal_blueprint(path, label=lbl, color=use_color))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
