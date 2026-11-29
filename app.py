#!/usr/bin/env python3
"""Interactive Side-by-Side Playground for 'A CPU Inside an LLM' (arXiv:2611.26450).

Compares an unmodified Base LLM against the Factorized SparseSidecar Grafted LLM
(zero external tool calls, zero runtime hooks) and displays per-step circuit logit
activity `max |Δz_circ|` to demonstrate exact arithmetic firing AND bit-exact
0.0 abstention on normal natural language.

Install UI dependency:
    pip install -r requirements.txt -r requirements-app.txt

Launch:
    python app.py --model granite --device auto --sidecar-fp32
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT / "patches"), str(REPO_ROOT / "src" / "sidecar")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from apply_frozen_patch import load_qwen35_causal_lm_standalone  # noqa: E402
from sparse_sidecar_runtime import (  # noqa: E402
    SparseSidecarGranite,
    SparseSidecarQwen35,
    quantize_backbone_linear_layers,
)

PRESET_EXAMPLES = [
    ["987654 + 123456 = "],
    ["999999 + 1 = "],
    ["-657 * -9 = "],
    ["4262 * 59 ="],
    ["After the audit, the final balance of 482913 - 194827 = "],
    ["Warehouse audit: Combining both regional offices gives 4812 + 3909 = "],
    ["The capital of France is"],
    ["Price check: $125 + $340 = "],
    ["1000 * 1000 = "],
]


def _pick_device(req: str) -> str:
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class SidecarEngine:
    def __init__(self, model_key: str, device: str, sidecar_fp32: bool, quant_bits: int):
        self.model_key = model_key
        self.device = device
        self.sidecar_fp32 = sidecar_fp32
        self.quant_bits = quant_bits
        local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"

        if model_key == "granite":
            mid = "ibm-granite/granite-4.2-3b"
            patch_path = str(REPO_ROOT / "patches" / "granite_4_2_3b_v2_patch.safetensors")
            self.tok = AutoTokenizer.from_pretrained(mid, local_files_only=local_only)
            self.base = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, local_files_only=local_only).to(device).eval()
            if quant_bits in (4, 8):
                quantize_backbone_linear_layers(self.base, bits=quant_bits, group_size=128)
            self.sidecar = SparseSidecarGranite(self.base, patch_path, sidecar_fp32=sidecar_fp32, device=device, dtype=torch.bfloat16)
        else:
            mid = "Qwen/Qwen3.5-4B"
            patch_path = str(REPO_ROOT / "patches" / "qwen_3_5_4b_v2_patch.safetensors")
            self.tok = AutoTokenizer.from_pretrained(mid, local_files_only=local_only)
            self.base = load_qwen35_causal_lm_standalone(mid, dtype=torch.bfloat16, device=device, local_files_only=local_only)
            if quant_bits in (4, 8):
                quantize_backbone_linear_layers(self.base, bits=quant_bits, group_size=128)
            self.sidecar = SparseSidecarQwen35(self.base, patch_path, sidecar_fp32=sidecar_fp32, device=device, dtype=torch.bfloat16)

        self.model_id = mid

    @torch.no_grad()
    def compare(
        self,
        prompt: str,
        max_new_tokens: int = 24,
        stop_on_disengage: bool = False,
    ) -> Tuple[str, str, str]:
        if not prompt:
            return "", "", "Enter a prompt."

        inp = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)

        # Base greedy decode
        t0 = time.perf_counter()
        base_ids = inp.clone()
        for _ in range(max_new_tokens):
            logits_b = self.base(input_ids=base_ids, use_cache=False).logits[:, -1, :]
            nxt = logits_b.argmax(dim=-1, keepdim=True)
            base_ids = torch.cat([base_ids, nxt], dim=1)
            if self.tok.eos_token_id is not None and int(nxt.item()) == self.tok.eos_token_id:
                break
        base_ms = (time.perf_counter() - t0) * 1000.0
        base_gen = self.tok.decode(base_ids[0, inp.shape[1] :], skip_special_tokens=True)

        # Grafted SparseSidecar greedy decode + exact per-step max |dz_circ| readout trace
        t1 = time.perf_counter()
        graft_ids = inp.clone()
        step_logs: List[str] = []
        max_dz_all = 0.0
        circuit_was_active = False
        stopped_on_disengage = False
        for step in range(max_new_tokens):
            logits_g_full, dz = self.sidecar.forward_logits(
                graft_ids, logits_to_keep=1, return_circuit_delta=True
            )
            if stop_on_disengage and circuit_was_active and dz <= 0.5:
                stopped_on_disengage = True
                step_logs.append(
                    f"step {step+1:02d}: [STOP]       max|Δz_circ|={dz:10.4f}  [DISENGAGED (runtime stop)]"
                )
                break
            if dz > 0.5:
                circuit_was_active = True
            max_dz_all = max(max_dz_all, dz)
            nxt = logits_g_full[:, -1, :].argmax(dim=-1, keepdim=True)
            tok_str = repr(self.tok.decode([int(nxt.item())]))
            fired = "ALU ACTIVE" if dz > 0.5 else "SILENT (NL)"
            step_logs.append(f"step {step+1:02d}: token={tok_str:<12} max|Δz_circ|={dz:10.4f}  [{fired}]")
            graft_ids = torch.cat([graft_ids, nxt], dim=1)
            if self.tok.eos_token_id is not None and int(nxt.item()) == self.tok.eos_token_id:
                break
        graft_ms = (time.perf_counter() - t1) * 1000.0
        graft_gen = self.tok.decode(graft_ids[0, inp.shape[1] :], skip_special_tokens=True)

        decode_mode = (
            "Disengage-Stopped"
            if stop_on_disengage
            else "Greedy"
        )
        if stopped_on_disengage:
            decode_mode += " [halted on disengagement]"

        summary = (
            f"Model: {self.model_id} | Device: {self.device} | "
            f"Backbone: {'INT'+str(self.quant_bits) if self.quant_bits else 'BF16'} | "
            f"Sidecar: {'FP32' if self.sidecar_fp32 else 'BF16'} | "
            f"Decode: {decode_mode} | "
            f"Peak |Δz_circ|: {max_dz_all:.4f} | "
            f"Latency: Base {base_ms:.0f} ms / Graft {graft_ms:.0f} ms\n\n"
            + "\n".join(step_logs)
        )
        return base_gen, graft_gen, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Gradio Playground for A CPU Inside an LLM.")
    parser.add_argument("--model", choices=["granite", "qwen"], default="granite")
    parser.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    parser.add_argument("--sidecar-fp32", action="store_true", help="Evaluate the <0.06% circuit sidecar in FP32.")
    parser.add_argument("--quant-bits", type=int, choices=[0, 4, 8], default=0, help="Optional INT4/INT8 PTQ on W_NL.")
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio share link (requires --auth unless --allow-unauthenticated-share is set).")
    parser.add_argument("--auth", default=None, help="Optional Gradio basic auth credentials as USER:PASS (recommended with --share).")
    parser.add_argument("--allow-unauthenticated-share", action="store_true", help="Explicitly allow --share without --auth.")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    auth_tuple = None
    if args.auth:
        if ":" not in args.auth:
            raise SystemExit("--auth must be formatted as USER:PASS")
        user, pwd = args.auth.split(":", 1)
        auth_tuple = (user, pwd)
    if args.share and not auth_tuple and not args.allow_unauthenticated_share:
        raise SystemExit(
            "Refusing to launch an unauthenticated public Gradio share link. "
            "Pass --auth USER:PASS (recommended) or --allow-unauthenticated-share."
        )

    try:
        import gradio as gr
    except ImportError as exc:
        raise SystemExit("Gradio is not installed. Run: pip install -r requirements-app.txt") from exc

    dev = _pick_device(args.device)
    print(f"Loading {args.model} + SparseSidecar on {dev} (sidecar_fp32={args.sidecar_fp32}, quant_bits={args.quant_bits})...")
    engine = SidecarEngine(args.model, dev, args.sidecar_fp32, args.quant_bits)

    with gr.Blocks(title="A CPU Inside an LLM — Live Playground") as demo:
        gr.Markdown(
            "# A CPU Inside an LLM (`arXiv:2611.26450`)\n"
            "Zero-gradient compiled circuits running inside pretrained LLM weights via `SparseSidecar` "
            "(no external tools or runtime hooks). `max |Δz_circ|` activates during 6-digit "
            "`{+, -, *}` emission and returns to `0.0` for natural-language continuation."
        )
        with gr.Row():
            prompt_in = gr.Textbox(label="Prompt", value="Warehouse audit: Combining both regional offices gives 4812 + 3909 = ", lines=2)
            max_toks = gr.Slider(4, 48, value=20, step=1, label="Max new tokens")
        stop_disengage_cb = gr.Checkbox(
            label="Stop when circuit disengages (bare-prompt calculator mode)",
            value=False,
        )
        run_btn = gr.Button("Compare Base vs. Grafted", variant="primary")
        with gr.Row():
            base_out = gr.Textbox(label="Unmodified Base Model", lines=4)
            graft_out = gr.Textbox(label="Grafted Model (In-Weight ALU + NL)", lines=4)
        trace_out = gr.Textbox(label="Per-Token Circuit Logit Trace (exact max |Δz_circ|)", lines=12)

        gr.Examples(examples=PRESET_EXAMPLES, inputs=[prompt_in])
        run_btn.click(
            fn=engine.compare,
            inputs=[prompt_in, max_toks, stop_disengage_cb],
            outputs=[base_out, graft_out, trace_out],
        )

    demo.launch(server_port=args.port, share=args.share, auth=auth_tuple)


if __name__ == "__main__":
    main()
