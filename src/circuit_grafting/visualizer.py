#!/usr/bin/env python3
"""Interactive CPU Trace Simulator and Patch Blueprint Explorer (arXiv:2611.26450).

Generates a self-contained static HTML page (no external CDN dependencies) with:
  1. Spec Trace Simulator: step through 1-6 digit `{+, -, *}` arithmetic, 3-literal
     Boolean formulas (`NOT > AND > OR/XOR`), or OOD prose across Parser -> Mellin-GLU
     ALU -> Canonical BPE Emitter, plus an interactive 256x RMSNorm scale slider
     (`lambda in [0.06, 16.0]`) evaluating Theorem 3.2 Mellin-SwiGLU quadrature in JS.
  2. Patch Blueprint: parses frozen `.safetensors` sparse patches to show per-layer
     nnz, routing slices, untouched full-attention layers, live-wire counts, and
     pre-RMSNorm calibration curves with SVG export.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from safetensors import safe_open


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def inspect_patch(patch_path: str | Path, label: str | None = None) -> Dict[str, Any]:
    """Extract real per-layer circuit topology, nnz, routing, and wire liveness from a sparse patch."""
    p = Path(patch_path)
    if not p.exists():
        raise FileNotFoundError(f"Patch not found: {p}")

    with safe_open(str(p), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        meta_ints = [int(x) for x in f.get_tensor("meta_ints").tolist()]
        m0 = float(f.get_tensor("m0").item())

        is_qwen = "out_pos_idx" in keys
        arch = "qwen35_hybrid_deltanet" if is_qwen else "granite_dense_gqa"
        K = meta_ints[0]

        if is_qwen:
            ex_k, ex_v, hd, max_neu, declared_nnz = meta_ints[1:]
            rms_in = [float(x) for x in f.get_tensor("in_rms_med").tolist()]
            rms_post = [float(x) for x in f.get_tensor("post_rms_med").tolist()]
            rms_final = None
            n_layers = len(rms_in)
            out_pos = [int(x) for x in f.get_tensor("out_pos_idx").tolist()]
            out_neg = [int(x) for x in f.get_tensor("out_neg_idx").tolist()]
            readout_wires = sorted(set(out_pos + out_neg))
            readout_desc = f"Differential (+254, -256) tied ({len(out_pos)} pairs)"
            readout_nnz = len(out_pos) * 2
        else:
            max_kv, max_neu, declared_nnz = meta_ints[1:]
            ex_k, ex_v, hd = 0, 0, 64
            rms_in = [float(x) for x in f.get_tensor("rms_in_med").tolist()]
            rms_post = [float(x) for x in f.get_tensor("rms_post_med").tolist()]
            rms_final = float(f.get_tensor("rms_final_med").item())
            n_layers = len(rms_in)
            wlm_idx = f.get_tensor("W_lm.idx")
            readout_wires = sorted(set(wlm_idx[:, 1].tolist())) if wlm_idx.numel() > 0 else []
            readout_desc = f"Sparse untied W_lm ({int(wlm_idx.shape[0]):,} nnz)"
            readout_nnz = int(wlm_idx.shape[0])

        emb_idx = f.get_tensor("E_scaled.idx")
        emb_nnz = int(emb_idx.shape[0])
        emb_tokens = int(emb_idx[:, 0].unique().numel()) if emb_nnz > 0 else 0
        emb_wires = set(emb_idx[:, 1].tolist()) if emb_nnz > 0 else set()

        first_write: Dict[int, int] = {w: -1 for w in emb_wires}
        last_read: Dict[int, int] = {w: n_layers for w in readout_wires}

        layers: List[Dict[str, Any]] = []
        total_routing_nnz = 0
        total_mlp_nnz = 0
        active_routing_layers = 0
        untouched_full_attn_layers = 0

        for li in range(n_layers):
            lmeta = [int(x) for x in f.get_tensor(f"L{li}.meta").tolist()]
            read_wires = set()
            write_wires = set()
            routing_nnz = 0
            mlp_nnz = 0

            if is_qwen:
                is_lin, sh_act, nn_c = lmeta
                if not is_lin:
                    routing_kind = "full_attn_untouched"
                    routing_detail = "Full-Attn (untouched)"
                    untouched_full_attn_layers += 1
                elif sh_act:
                    routing_kind = "deltanet_shift"
                    routing_detail = f"GDN SHIFT (+{ex_k}K/+{ex_v}V)"
                    active_routing_layers += 1
                    for tk in ("Q", "K", "V", "Z", "A", "B"):
                        kname = f"L{li}.{tk}.idx"
                        if kname in keys:
                            t = f.get_tensor(kname)
                            routing_nnz += int(t.shape[0])
                            if t.numel() > 0:
                                read_wires.update(t[:, 1].tolist())
                    oname = f"L{li}.O_raw.idx"
                    if oname in keys:
                        t = f.get_tensor(oname)
                        routing_nnz += int(t.shape[0])
                        if t.numel() > 0:
                            write_wires.update(t[:, 0].tolist())
                else:
                    routing_kind = "deltanet_idle"
                    routing_detail = "GDN IDLE"
            else:
                ukv, nn_c = lmeta
                if ukv > 0:
                    routing_kind = "gqa_indef_rope"
                    routing_detail = f"INDEF-ROPE GQA (+{ukv}KV)"
                    active_routing_layers += 1
                    for tk in ("Q", "K", "V"):
                        kname = f"L{li}.{tk}.idx"
                        if kname in keys:
                            t = f.get_tensor(kname)
                            routing_nnz += int(t.shape[0])
                            if t.numel() > 0:
                                read_wires.update(t[:, 1].tolist())
                    oname = f"L{li}.O_scaled.idx"
                    if oname in keys:
                        t = f.get_tensor(oname)
                        routing_nnz += int(t.shape[0])
                        if t.numel() > 0:
                            write_wires.update(t[:, 0].tolist())
                else:
                    routing_kind = "gqa_idle"
                    routing_detail = "MLP ONLY"

            if nn_c > 0:
                for tk in ("G", "U"):
                    kname = f"L{li}.{tk}.idx"
                    if kname in keys:
                        t = f.get_tensor(kname)
                        mlp_nnz += int(t.shape[0])
                        if t.numel() > 0:
                            read_wires.update(t[:, 1].tolist())
                dname = f"L{li}.D_scaled.idx"
                if dname in keys:
                    t = f.get_tensor(dname)
                    mlp_nnz += int(t.shape[0])
                    if t.numel() > 0:
                        write_wires.update(t[:, 0].tolist())

            for w in write_wires:
                if w not in first_write:
                    first_write[w] = li
            for w in read_wires:
                prev = last_read.get(w, -2)
                if li > prev:
                    last_read[w] = li

            total_routing_nnz += routing_nnz
            total_mlp_nnz += mlp_nnz

            # Stage annotation matching paper Fig. 1 & Sections 4.1-4.2
            # Granite (40L): L0-L10 Parser, L11-L29 ALU, L30-L39 Base-1000 Emitter
            # Qwen (32L): L0-L8 Parser, L9-L27 ALU overlapping L15-L31 1-Digit Emitter
            if is_qwen:
                if li <= 8:
                    stage = "PARSER"
                elif li <= 14:
                    stage = "ALU"
                elif li <= 27:
                    stage = "ALU+EMIT"
                else:
                    stage = "EMITTER"
            else:
                stage = "PARSER" if li <= 10 else ("ALU" if li <= 29 else "EMITTER")

            layers.append(
                {
                    "layer": li,
                    "stage": stage,
                    "routing_kind": routing_kind,
                    "routing_detail": routing_detail,
                    "mlp_neurons": nn_c,
                    "routing_nnz": routing_nnz,
                    "mlp_nnz": mlp_nnz,
                    "total_nnz": routing_nnz + mlp_nnz,
                    "wires_read": len(read_wires),
                    "wires_written": len(write_wires),
                    "rms_in_med": round(rms_in[li], 5),
                    "rms_post_med": round(rms_post[li], 5),
                }
            )

        all_wires = set(first_write.keys()) | set(last_read.keys())
        peak_live = 0
        for li in range(n_layers):
            live = 0
            for w in all_wires:
                fw = first_write.get(w, 0)
                lr = last_read.get(w, fw)
                if fw <= li <= lr:
                    live += 1
            layers[li]["live_wires"] = live
            if live > peak_live:
                peak_live = live

        return {
            "label": label or p.stem,
            "patch_file": p.name,
            "patch_mb": round(p.stat().st_size / (1024 * 1024), 2),
            "sha256": _sha256(p),
            "architecture": arch,
            "num_layers": n_layers,
            "width_K": K,
            "m0": m0,
            "max_mlp_neurons": max_neu,
            "declared_nnz": declared_nnz,
            "emb_nnz": emb_nnz,
            "emb_active_tokens": emb_tokens,
            "emb_wires": len(emb_wires),
            "routing_nnz": total_routing_nnz,
            "mlp_nnz": total_mlp_nnz,
            "readout_nnz": readout_nnz,
            "readout_desc": readout_desc,
            "active_routing_layers": active_routing_layers,
            "untouched_full_attn_layers": untouched_full_attn_layers,
            "peak_live_wires": peak_live,
            "rms_final_med": round(rms_final, 5) if rms_final is not None else None,
            "layers": layers,
        }


def render_explorer_html(
    summaries: Sequence[Dict[str, Any]],
    output_path: str | Path,
    title: str = "Circuit-Grafting — Trace Simulator & Patch Blueprint",
) -> Path:
    """Render a standalone light/dark interactive CPU trace and patch blueprint HTML page."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload_json = json.dumps(list(summaries))

    html = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title}</title>
<style>
  :root, [data-theme="light"] {{
    --bg: #FAF9F5;
    --surface: #FFFFFF;
    --elevated: #EFECE4;
    --border: #E4E0D6;
    --border-hi: #D4CFC3;
    --grid-line: rgba(26, 25, 24, 0.024);
    --chart-grid: #EFECE4;
    --ink: #1A1918;
    --ink-2: #5C5A54;
    --ink-3: #8A877E;
    --primary: #1E4D8C;
    --primary-bg: #E6EFFA;
    --primary-bd: #B6CCE8;
    --secondary: #4C4386;
    --secondary-bg: #ECEAF7;
    --secondary-bd: #C8C3E2;
    --safe: #275940;
    --safe-bg: #E3F0E8;
    --safe-bd: #B5D2C1;
    --mlp-bar: #D9D5CA;
    --cta-bg: #1A1918;
    --cta-ink: #FAF9F5;
    --shadow: 0 2px 10px rgba(26, 25, 24, 0.035);
    --mono: "JetBrains Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Plus Jakarta Sans", "Segoe UI", sans-serif;
  }}
  [data-theme="dark"] {{
    --bg: #0D0E10;
    --surface: #15171A;
    --elevated: #1C1F24;
    --border: #262930;
    --border-hi: #363B45;
    --grid-line: rgba(255, 255, 255, 0.025);
    --chart-grid: #1F2229;
    --ink: #F3F4F6;
    --ink-2: #9CA3AF;
    --ink-3: #6B7280;
    --primary: #D4B468;
    --primary-bg: rgba(212, 180, 104, 0.12);
    --primary-bd: rgba(212, 180, 104, 0.38);
    --secondary: #7FA6C9;
    --secondary-bg: rgba(127, 166, 201, 0.13);
    --secondary-bd: rgba(127, 166, 201, 0.36);
    --safe: #6FB388;
    --safe-bg: rgba(111, 179, 136, 0.12);
    --safe-bd: rgba(111, 179, 136, 0.34);
    --mlp-bar: #B8C0CC;
    --cta-bg: #FFFFFF;
    --cta-ink: #0D0E10;
    --shadow: 0 1px 2px rgba(0, 0, 0, 0.35);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background-color: var(--bg);
    background-image:
      linear-gradient(to right, var(--grid-line) 1px, transparent 1px),
      linear-gradient(to bottom, var(--grid-line) 1px, transparent 1px);
    background-size: 32px 32px;
    color: var(--ink);
    font-family: var(--sans);
    -webkit-font-smoothing: antialiased;
    transition: background-color 180ms ease, color 180ms ease;
  }}
  .shell {{ max-width: 1260px; margin: 0 auto; padding: 26px 22px 64px; }}

  /* Header Bar */
  .topbar {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 18px;
    margin-bottom: 22px;
  }}
  .brand {{ display: flex; align-items: center; gap: 12px; }}
  .brand-mark {{
    width: 30px; height: 30px;
    border-radius: 7px;
    border: 1px solid var(--primary-bd);
    background: var(--primary-bg);
    display: grid;
    place-items: center;
    color: var(--primary);
    font-family: var(--mono);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: -0.02em;
  }}
  .brand-title {{
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--ink);
  }}
  .brand-sub {{
    font-size: 0.78rem;
    color: var(--ink-2);
    margin-top: 2px;
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .brand-sub .code-pill {{
    font-family: var(--mono);
    font-size: 0.72rem;
    color: var(--primary);
    background: var(--primary-bg);
    border: 1px solid var(--primary-bd);
    padding: 1px 6px;
    border-radius: 4px;
  }}

  /* Segmented Controls & Theme Toggle */
  .controls-bar {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }}
  .seg-group {{
    display: inline-flex;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 3px;
    gap: 3px;
  }}
  .seg-btn {{
    background: transparent;
    color: var(--ink-2);
    border: none;
    border-radius: 6px;
    padding: 6px 13px;
    font-family: var(--sans);
    font-size: 0.78rem;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.14s ease;
  }}
  .seg-btn:hover {{ color: var(--ink); }}
  .seg-btn.active {{
    background: var(--cta-bg);
    color: var(--cta-ink);
    font-weight: 600;
  }}
  .seg-btn.primary-tab.active {{
    background: var(--primary-bg);
    color: var(--primary);
    box-shadow: inset 0 0 0 1px var(--primary-bd);
    font-weight: 600;
  }}
  .theme-btn {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--surface);
    color: var(--ink-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 12px;
    font-family: var(--sans);
    font-size: 0.78rem;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.14s ease;
  }}
  .theme-btn:hover {{ color: var(--ink); border-color: var(--border-hi); }}

  /* Module Cards */
  .module {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-bottom: 16px;
    box-shadow: var(--shadow);
  }}
  .mod-bar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    padding: 11px 16px;
    border-bottom: 1px solid var(--border);
    font-size: 0.8rem;
    color: var(--ink-2);
  }}
  .mod-title {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-weight: 600;
    color: var(--ink);
  }}
  .mod-hint {{ font-size: 0.76rem; color: var(--ink-3); font-weight: 400; }}
  .mod-body {{ padding: 16px; }}

  /* Prompt & Transport Bar */
  .prompt-row {{
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 10px;
    margin-bottom: 12px;
  }}
  @media (max-width: 720px) {{ .prompt-row {{ grid-template-columns: 1fr; }} }}
  .prompt-input {{
    width: 100%;
    background: var(--bg);
    color: var(--ink);
    border: 1px solid var(--border-hi);
    border-radius: 8px;
    padding: 10px 14px;
    font-family: var(--mono);
    font-size: 0.96rem;
    outline: none;
    transition: border-color 0.14s ease, box-shadow 0.14s ease;
  }}
  .prompt-input:focus {{
    border-color: var(--primary);
    box-shadow: 0 0 0 3px var(--primary-bg);
  }}
  .transport {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .key-btn {{
    background: var(--elevated);
    color: var(--ink);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 14px;
    font-family: var(--sans);
    font-size: 0.8rem;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.14s ease;
  }}
  .key-btn:hover {{ border-color: var(--border-hi); background: var(--surface); }}
  .key-btn.primary {{
    background: var(--cta-bg);
    border-color: var(--cta-bg);
    color: var(--cta-ink);
    font-weight: 600;
  }}
  .key-btn.primary:hover {{ opacity: 0.9; }}

  .presets {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }}
  .chip {{
    background: var(--bg);
    color: var(--ink-2);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 5px 11px;
    font-family: var(--sans);
    font-size: 0.76rem;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.14s ease;
  }}
  .chip:hover {{ border-color: var(--primary-bd); color: var(--primary); background: var(--primary-bg); }}

  /* Token Strip */
  .token-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    padding: 12px 14px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    font-family: var(--mono);
    font-size: 0.84rem;
    font-variant-numeric: tabular-nums;
  }}
  .tok {{
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    padding: 5px 9px;
    border-radius: 6px;
    display: inline-flex;
    flex-direction: column;
    align-items: center;
  }}
  .tok small {{ font-size: 0.62rem; color: var(--ink-3); margin-top: 2px; letter-spacing: 0.04em; }}
  .tok.trigger {{
    border-color: var(--primary-bd);
    background: var(--primary-bg);
    color: var(--primary);
    font-weight: 600;
  }}
  .tok.trigger small {{ color: var(--primary); opacity: 0.85; }}
  .tok.emit {{
    border-color: var(--secondary-bd);
    background: var(--secondary-bg);
    color: var(--secondary);
    font-weight: 700;
  }}
  .tok.emit small {{ color: var(--secondary); opacity: 0.85; }}
  .tok.nl {{
    border-style: dashed;
    border-color: var(--safe-bd);
    background: var(--safe-bg);
    color: var(--safe);
  }}
  .tok.nl small {{ color: var(--safe); opacity: 0.82; }}

  /* Main Trace Grid */
  .trace-grid {{
    display: grid;
    grid-template-columns: 1.52fr 1fr;
    gap: 16px;
  }}
  @media (max-width: 960px) {{ .trace-grid {{ grid-template-columns: 1fr; }} }}

  /* Layer Matrix */
  .scrubber-row {{
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
    font-family: var(--mono);
    font-size: 0.76rem;
    color: var(--ink-2);
    font-variant-numeric: tabular-nums;
  }}
  input[type=range] {{
    -webkit-appearance: none;
    appearance: none;
    flex: 1;
    height: 4px;
    background: var(--border-hi);
    outline: none;
    border-radius: 999px;
  }}
  input[type=range]::-webkit-slider-thumb {{
    -webkit-appearance: none;
    width: 15px; height: 15px;
    background: var(--primary);
    border: 2px solid var(--bg);
    border-radius: 50%;
    cursor: pointer;
    box-shadow: 0 0 0 1px var(--primary-bd);
  }}
  .layer-matrix {{
    display: grid;
    grid-template-columns: repeat(8, 1fr);
    gap: 6px;
  }}
  @media (max-width: 600px) {{ .layer-matrix {{ grid-template-columns: repeat(4, 1fr); }} }}
  .cell {{
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 7px;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    cursor: pointer;
    transition: all 0.12s ease;
  }}
  .cell:hover {{ border-color: var(--border-hi); background: var(--elevated); }}
  .cell .cid {{ font-size: 0.72rem; font-weight: 600; color: var(--ink-2); display: flex; justify-content: space-between; }}
  .cell .cstg {{ font-size: 0.62rem; color: var(--ink-3); margin-top: 2px; }}
  .cell .cbar {{ height: 3px; background: var(--elevated); border-radius: 999px; margin-top: 6px; overflow: hidden; }}
  .cell .cbar > i {{ display: block; height: 100%; background: var(--ink-3); border-radius: 999px; }}
  .cell.bypass {{
    border-style: dashed;
    border-color: var(--safe-bd);
    background: var(--safe-bg);
  }}
  .cell.bypass .cstg {{ color: var(--safe); }}
  .cell.passed {{ border-color: var(--border-hi); }}
  .cell.passed .cid {{ color: var(--ink); }}
  .cell.passed .cbar > i {{ background: var(--secondary); }}
  .cell.active {{
    border-color: var(--primary);
    background: var(--primary-bg);
    box-shadow: 0 0 0 1px var(--primary-bd);
  }}
  .cell.active .cid {{ color: var(--primary); }}
  .cell.active .cstg {{ color: var(--primary); opacity: 0.85; }}
  .cell.active .cbar > i {{ background: var(--primary); }}

  /* Register Bus Readouts */
  .reg-list {{ display: grid; gap: 7px; }}
  .reg {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    padding: 8px 11px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 7px;
    font-size: 0.78rem;
  }}
  .reg .rk {{ color: var(--ink-2); font-size: 0.73rem; font-weight: 500; }}
  .reg .rv {{ color: var(--ink); font-family: var(--mono); font-variant-numeric: tabular-nums; font-weight: 600; text-align: right; }}
  .reg.hot {{ border-color: var(--primary-bd); background: var(--primary-bg); }}
  .reg.hot .rv {{ color: var(--primary); }}
  .reg.ice {{ border-color: var(--secondary-bd); background: var(--secondary-bg); }}
  .reg.ice .rv {{ color: var(--secondary); }}

  /* Telemetry KPI Row */
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 10px;
    margin-bottom: 16px;
  }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    box-shadow: var(--shadow);
  }}
  .kpi .kl {{ font-size: 0.72rem; color: var(--ink-2); font-weight: 500; }}
  .kpi .kv {{ font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 1.24rem; font-weight: 700; margin-top: 5px; color: var(--ink); }}
  .kpi .ks {{ font-family: var(--mono); font-size: 0.72rem; color: var(--ink-3); margin-top: 3px; }}

  /* Blueprint SVG & Table */
  svg {{ width: 100%; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 0.78rem; }}
  th, td {{ text-align: left; padding: 9px 12px; border-bottom: 1px solid var(--border); }}
  th {{ font-family: var(--sans); color: var(--ink-2); font-size: 0.74rem; font-weight: 600; background: var(--surface); position: sticky; top: 0; }}
  .tbl-wrap {{ max-height: 360px; overflow: auto; }}
  .tag {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 9px;
    border-radius: 999px;
    font-family: var(--mono);
    font-size: 0.71rem;
    font-weight: 500;
    border: 1px solid var(--border-hi);
    color: var(--ink-2);
    background: var(--elevated);
  }}
  .tag.sig {{ border-color: var(--primary-bd); color: var(--primary); background: var(--primary-bg); }}
  .tag.ice {{ border-color: var(--secondary-bd); color: var(--secondary); background: var(--secondary-bg); }}
  .tag.byp {{ border-style: dashed; border-color: var(--safe-bd); color: var(--safe); background: var(--safe-bg); }}
  .legend-row {{ display: flex; gap: 14px; align-items: center; flex-wrap: wrap; font-size: 0.75rem; color: var(--ink-2); }}
  .sw-dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }}
  .hidden {{ display: none; }}
  a {{ color: var(--primary); text-decoration: none; border-bottom: 1px solid var(--primary-bd); }}
  a:hover {{ opacity: 0.85; }}
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark">TC⁰</div>
      <div>
        <div class="brand-title">Circuit-Grafting Trace Console</div>
        <div class="brand-sub">
          <span class="code-pill">arXiv:2611.26450</span>
          <span>Browser Spec Simulator &amp; Real <code>.safetensors</code> Layer Schedule</span>
          <span>&middot;</span>
          <a href="index.html">Paper Page</a>
        </div>
      </div>
    </div>
    <div class="controls-bar">
      <div class="seg-group" id="view-tabs">
        <button class="seg-btn primary-tab active" data-view="trace">Trace Simulator</button>
        <button class="seg-btn primary-tab" data-view="blueprint">Patch Blueprint</button>
      </div>
      <div class="seg-group" id="model-tabs"></div>
      <button class="theme-btn" id="btn-theme" type="button" title="Switch Light / Dark mode">☾ Dark</button>
    </div>
  </header>

  <!-- Trace Simulator -->
  <div id="view-trace">
    <section class="module">
      <div class="mod-bar">
        <span class="mod-title">Input Bus <span class="mod-hint">Type 1–6 digit arithmetic, 3-literal Boolean, or normal prose</span></span>
        <span id="parse-badge" class="tag sig">ALU Active</span>
      </div>
      <div class="mod-body">
        <div class="prompt-row">
          <input id="prompt-input" class="prompt-input" value="Warehouse audit: Combining both regional offices gives 482913 + 194827 = " spellcheck="false" />
          <div class="transport">
            <button class="key-btn primary" id="btn-play">▶ Run</button>
            <button class="key-btn" id="btn-step">Step +1L</button>
            <button class="key-btn" id="btn-reset">Reset</button>
          </div>
        </div>
        <div class="presets">
          <button class="chip" data-p="After the audit, 482913 - 194827 = ">Inline Subtraction</button>
          <button class="chip" data-p="-657 * -9 = ">G3 Signed Multiply</button>
          <button class="chip" data-p="987654 + 123456 = ">6-Digit Carry Cascade</button>
          <button class="chip" data-p="1000 * 1000 = ">MUL_OVF Guard (deg ≥ 6)</button>
          <button class="chip" data-p="True OR False AND False = ">Boolean (Separate Patch)</button>
          <button class="chip" data-p="Price check: $125 + $340 = ">OOD Currency Guard ($)</button>
          <button class="chip" data-p="In the year 2026, researchers ">OOD Natural Prose</button>
        </div>
        <div class="token-strip" id="token-strip"></div>
      </div>
    </section>

    <div class="trace-grid">
      <!-- Left: Transformer Layer Matrix -->
      <section class="module">
        <div class="mod-bar">
          <span class="mod-title">Transformer Layer Propagation <span class="mod-hint">Click or scrub any block</span></span>
          <span id="layer-stage-lbl" style="font-family:var(--mono);font-size:0.74rem;">L00 / Parser</span>
        </div>
        <div class="mod-body">
          <div class="scrubber-row">
            <span>L00</span>
            <input type="range" id="layer-scrubber" min="0" max="39" value="39" />
            <span id="layer-max-lbl">L39</span>
          </div>
          <div class="layer-matrix" id="layer-matrix"></div>
        </div>
      </section>

      <!-- Right: Live Register Bus + 256x Mellin-GLU Knob -->
      <div style="display:flex;flex-direction:column;gap:16px;">
        <section class="module" style="margin-bottom:0;">
          <div class="mod-bar">
            <span class="mod-title">Wire Register Bus <span class="mod-hint">Spec-simulated state</span></span>
            <span id="dz-pill" class="tag sig">Δz ≈ +11,800 nats</span>
          </div>
          <div class="mod-body">
            <div class="reg-list" id="reg-list"></div>
          </div>
        </section>

        <section class="module" style="margin-bottom:0;">
          <div class="mod-bar">
            <span class="mod-title">Mellin-GLU Quadrature <span class="mod-hint">Exact live Thm 3.2 (N=25, Δ=0.55)</span></span>
            <span id="lam-val" style="font-family:var(--mono);color:var(--secondary);font-weight:700;">λ = 1.00×</span>
          </div>
          <div class="mod-body">
            <div class="scrubber-row" style="margin-bottom:10px;">
              <span>0.06×</span>
              <input type="range" id="lam-slider" min="-4" max="4" step="0.05" value="0" />
              <span>16.0×</span>
            </div>
            <div id="mellin-live-svg"></div>
            <div class="reg-list" style="margin-top:10px;" id="mellin-readout"></div>
          </div>
        </section>
      </div>
    </div>
  </div>

  <!-- Patch Blueprint -->
  <div id="view-blueprint" class="hidden">
    <section class="kpi-row" id="kpi-row"></section>
    <section class="module">
      <div class="mod-bar">
        <span class="mod-title">Per-Layer Active Non-Zeros &amp; Live Wire Occupancy <span class="mod-hint">Parsed from frozen .safetensors</span></span>
        <div class="legend-row">
          <span><i class="sw-dot" style="background:var(--mlp-bar);"></i>Mellin-GLU MLP</span>
          <span><i class="sw-dot" style="background:var(--secondary);"></i>Routing Shift</span>
          <span><i class="sw-dot" style="background:var(--primary);"></i>Live Wires</span>
          <span><i class="sw-dot" style="background:var(--safe);"></i>Full-Attn Bypass</span>
          <button class="key-btn" style="padding:5px 11px;font-size:0.74rem;" id="btn-export-svg">Export SVG</button>
        </div>
      </div>
      <div class="mod-body">
        <div id="blueprint-chart"></div>
      </div>
    </section>

    <section class="module">
      <div class="mod-bar">
        <span class="mod-title">Frozen Layer Manifest</span>
        <span id="sha-lbl" style="font-family:var(--mono);font-size:0.73rem;color:var(--ink-3);"></span>
      </div>
      <div class="mod-body" style="padding:0;">
        <div class="tbl-wrap">
          <table>
            <thead>
              <tr><th>Layer</th><th>Stage</th><th>Routing Sublayer</th><th>MLP Neurons</th><th>Routing NNZ</th><th>MLP NNZ</th><th>Live Wires</th><th>RMS (in/post)</th></tr>
            </thead>
            <tbody id="manifest-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>
  </div>
</div>

<script>
const PATCHES = {payload_json};
let modelIdx = 0;
let currentView = "trace";
let activeLayer = 39;
let playTimer = null;
let traceState = null;

function fmt(n) {{ return Number(n).toLocaleString("en-US"); }}
function escapeHtml(str) {{
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}}

function getThemeColors() {{
  const cs = getComputedStyle(document.documentElement);
  const v = k => cs.getPropertyValue(k).trim();
  return {{
    bg: v("--bg"),
    surface: v("--surface"),
    border: v("--border"),
    chartGrid: v("--chart-grid"),
    ink: v("--ink"),
    ink2: v("--ink-2"),
    ink3: v("--ink-3"),
    primary: v("--primary"),
    primaryBg: v("--primary-bg"),
    secondary: v("--secondary"),
    safe: v("--safe"),
    safeBg: v("--safe-bg"),
    safeBd: v("--safe-bd"),
    mlpBar: v("--mlp-bar"),
  }};
}}

function applyTheme(mode) {{
  document.documentElement.setAttribute("data-theme", mode);
  const btn = document.getElementById("btn-theme");
  btn.textContent = mode === "dark" ? "☀ Light" : "☾ Dark";
  try {{ localStorage.setItem("cg-theme-v2", mode); }} catch (_) {{}}
  renderMellinWidget();
  renderBlueprint();
}}

// Exact Mellin-SwiGLU quadrature (N=25, Delta=0.55, Theorem 3.2) evaluated live in JS
function silu(x) {{ return x / (1 + Math.exp(-x)); }}
function evalMellin(payload, lam) {{
  const delta = 0.55;
  const w = 12.0 * delta / (Math.PI * Math.PI);
  let acc = 0.0;
  for (let k = -12; k <= 12; k++) {{
    const alpha = Math.exp(k * delta);
    acc += w * silu(-alpha * lam) * (-alpha * payload * lam);
  }}
  return acc;
}}
function evalNaiveSwiGLU(payload, lam) {{
  return silu(lam) * (payload * lam) / silu(1.0);
}}

// Real specification simulator matching paper's Arithmetic (1-6d signed +, -, *, MUL_OVF deg>=6, $ guard) & separate 3-Literal Boolean circuit
function intDeg(n) {{
  const a = Math.abs(n);
  return a === 0 ? 0 : String(a).length - 1;
}}

function readoutMarginText(isQwen) {{
  return isQwen
    ? "~+68..+170 nats (tied ±255 norm) → 0.0000"
    : "~+11,800 nats (untied W_lm) → 0.0000";
}}

function readoutPillText(isQwen) {{
  return isQwen ? "Δz ≈ +68..+170 nats" : "Δz ≈ +11,800 nats";
}}

function analyzePrompt(raw) {{
  const txt = raw || "";
  const isQwen = PATCHES[modelIdx].architecture.includes("qwen");
  if (/\\$\\s*\\d/.test(txt)) {{
    return {{
      kind: "OOD Currency",
      separateCircuit: false,
      fires: false,
      reason: "CURR_SYM guard active ($ detected) — exact 0.0 abstention",
      tokens: tokenizeDisplay(txt, false),
      emitTokens: [],
      nlResume: ["(unmodified W_NL handles currency)"],
      regs: {{
        "Trigger State": "Abstain (CURR_SYM = 1)",
        "Operand A": "—",
        "Operand B": "—",
        "ALU Result": "Bypass → W_NL",
        "Max |Δz_circ|": "0.0000 nats",
      }},
    }};
  }}

  const bm = txt.match(/(?:^|\\s)(NOT\\s+)?(True|False)\\s+(AND|OR|XOR)\\s+(NOT\\s+)?(True|False)\\s+(AND|OR|XOR)\\s+(NOT\\s+)?(True|False)\\s*=\\s*$/);
  if (bm) {{
    const v1 = (bm[2] === "True") !== Boolean(bm[1]);
    const op1 = bm[3];
    const v2 = (bm[5] === "True") !== Boolean(bm[4]);
    const op2 = bm[6];
    const v3 = (bm[8] === "True") !== Boolean(bm[7]);
    const apply = (a, op, b) => op === "AND" ? (a && b) : (op === "OR" ? (a || b) : (a !== b));
    let res, orderNote;
    if (op2 === "AND" && op1 !== "AND") {{
      res = apply(v1, op1, apply(v2, op2, v3));
      orderNote = `Precedence: L1 ${{op1}} (L2 AND L3)`;
    }} else {{
      res = apply(apply(v1, op1, v2), op2, v3);
      orderNote = `Left-assoc: (L1 ${{op1}} L2) ${{op2}} L3`;
    }}
    const ans = res ? "True" : "False";
    const boolSpec = isQwen
      ? "Separate Boolean patch: K=311, 1.03M nnz (0/8 Attn, Table 19)"
      : "Separate Boolean patch: K=296, 0.44M nnz (Indef-RoPE, Table 19)";
    return {{
      kind: "Boolean",
      separateCircuit: true,
      fires: true,
      reason: orderNote,
      tokens: tokenizeDisplay(txt, true),
      emitTokens: [ans],
      nlResume: ["(step-1 off → W_NL prose)"],
      regs: {{
        "Compiled Circuit": boolSpec,
        "Trigger State": "VALID_BOOL = 1",
        "Literals": `(${{v1}}, ${{v2}}, ${{v3}})`,
        "Precedence DAG": orderNote,
        "Boolean Result": ans,
        "Max |Δz_circ|": isQwen ? "~+170 nats → 0.0000 next tok" : "~+11,800 nats → 0.0000 next tok",
      }},
    }};
  }}

  const am = txt.match(/(?:^|[,:\\s])([+-]?\\d{{1,6}})\\s*([+\\-*])\\s*([+-]?\\d{{1,6}})\\s*=\\s*$/);
  const hasDecimal = /\\d\\.\\d/.test(txt);
  const opCount = (txt.match(/\\d\\s*[+\\-*]\\s*[+-]?\\d/g) || []).length;
  if (am && !hasDecimal && opCount === 1) {{
    const a = parseInt(am[1], 10);
    const op = am[2];
    const b = parseInt(am[3], 10);
    // Paper Section 4.1 & circuit_parser_out.py: MUL_OVF abstains when OP_MUL and deg(A)+deg(B) >= 6
    if (op === "*" && (intDeg(a) + intDeg(b) >= 6)) {{
      return {{
        kind: "MUL_OVF Guard",
        separateCircuit: false,
        fires: false,
        reason: `MUL_OVF = 1 (deg(${{a}})+deg(${{b}}) = ${{intDeg(a) + intDeg(b)}} ≥ 6) — exact 0.0 abstention`,
        tokens: tokenizeDisplay(txt, false),
        emitTokens: [],
        nlResume: ["(MUL_OVF abstain → unmodified W_NL)"],
        regs: {{
          "Trigger State": `ABSTAIN (MUL_OVF = 1, deg ${{intDeg(a)}}+${{intDeg(b)}} ≥ 6)`,
          "Operand A": `${{a}} (deg = ${{intDeg(a)}})`,
          "Operand B": `${{b}} (deg = ${{intDeg(b)}})`,
          "ALU Guard": "5×5 envelope exceeded → emitter gated off",
          "Max |Δz_circ|": "0.0000 nats",
        }},
      }};
    }}
    const val = op === "+" ? (a + b) : (op === "-" ? (a - b) : (a * b));
    const sVal = String(val);
    let chunks = [];
    if (isQwen) {{
      chunks = sVal.split("");
    }} else {{
      const neg = sVal.startsWith("-");
      const digits = neg ? sVal.slice(1) : sVal;
      if (neg) chunks.push("-");
      const rem = digits.length % 3;
      let idx = 0;
      if (rem > 0) {{ chunks.push(digits.slice(0, rem)); idx = rem; }}
      while (idx < digits.length) {{ chunks.push(digits.slice(idx, idx + 3)); idx += 3; }}
    }}
    const carries = op === "*"
      ? `5×5 partial products (deg ${{intDeg(a)}}+${{intDeg(b)}}=${{intDeg(a)+intDeg(b)}} ≤ 5)`
      : "Signed 6-digit ripple-carry exact";
    return {{
      kind: "Arithmetic",
      separateCircuit: false,
      fires: true,
      reason: `Exact signed ${{op}} compiled in TC^0 depth`,
      tokens: tokenizeDisplay(txt, true),
      emitTokens: chunks,
      nlResume: ["which", "matches", "..."],
      regs: {{
        "Trigger State": "ALU_ACTIVE = 1",
        "Operand A": `${{a}} (triad-parsed)`,
        "Operand B": `${{b}} (op = '${{op}}')`,
        "ALU Stage": carries,
        "BPE Emission": chunks.map(c => `[${{c}}]`).join(" ") + (isQwen ? " (1-digit)" : " (right-aligned Base-1000)"),
        "Max |Δz_circ|": readoutMarginText(isQwen),
      }},
    }};
  }}

  return {{
    kind: "OOD Natural Prose",
    separateCircuit: false,
    fires: false,
    reason: "Non-trigger natural language — circuit stays silent across all layers",
    tokens: tokenizeDisplay(txt, false),
    emitTokens: [],
    nlResume: ["(100% unmodified W_NL decoding)"],
    regs: {{
      "Trigger State": "Silent (0.0)",
      "Routing Gates": "Self-sink parked (S(Δ) ≤ −0.355)",
      "Mellin Banks": "Suppressed (SiLU(−307.2) = −0.0)",
      "Circuit Readout": "0.0000 nats",
      "Max |Δz_circ|": "0.0000 nats",
    }},
  }};
}}

function tokenizeDisplay(txt, isTrigger) {{
  const parts = txt.trim().split(/\\s+/).filter(Boolean);
  return parts.map((tok, i) => ({{
    text: tok,
    isTrig: isTrigger && (i === parts.length - 1 || tok.endsWith("=")),
  }}));
}}

function renderHeaderTabs() {{
  document.querySelectorAll("#view-tabs .seg-btn").forEach(b => {{
    b.classList.toggle("active", b.dataset.view === currentView);
    b.onclick = () => {{
      currentView = b.dataset.view;
      document.getElementById("view-trace").classList.toggle("hidden", currentView !== "trace");
      document.getElementById("view-blueprint").classList.toggle("hidden", currentView !== "blueprint");
      renderAll();
    }};
  }});
  const mt = document.getElementById("model-tabs");
  mt.innerHTML = "";
  PATCHES.forEach((p, idx) => {{
    const btn = document.createElement("button");
    btn.className = "seg-btn" + (idx === modelIdx ? " active" : "");
    btn.textContent = p.architecture.includes("qwen") ? "Qwen 3.5 · 32L" : "Granite 4.2 · 40L";
    btn.onclick = () => {{
      modelIdx = idx;
      activeLayer = PATCHES[modelIdx].num_layers - 1;
      stopPlay();
      renderAll();
    }};
    mt.appendChild(btn);
  }});
}}

function renderTrace() {{
  const p = PATCHES[modelIdx];
  const raw = document.getElementById("prompt-input").value;
  traceState = analyzePrompt(raw);

  const scrub = document.getElementById("layer-scrubber");
  scrub.max = p.num_layers - 1;
  if (activeLayer >= p.num_layers) activeLayer = p.num_layers - 1;
  scrub.value = activeLayer;
  document.getElementById("layer-max-lbl").textContent = `L${{String(p.num_layers - 1).padStart(2, "0")}}`;

  const badge = document.getElementById("parse-badge");
  badge.textContent = traceState.separateCircuit
    ? `● Boolean · Separate Patch (Table 19)`
    : (traceState.fires ? `● ${{traceState.kind}} · Active` : `○ ${{traceState.kind}} · Silent (0.0)`);
  badge.className = traceState.fires ? "tag sig" : "tag byp";

  // Token strip
  const ts = document.getElementById("token-strip");
  const isFinal = activeLayer >= p.num_layers - 1;
  let html = traceState.tokens.map(t =>
    `<span class="tok ${{t.isTrig ? "trigger" : ""}}"><span>${{escapeHtml(t.text)}}</span><small>${{t.isTrig ? "TRIG" : "IN"}}</small></span>`
  ).join("");
  if (traceState.fires && isFinal) {{
    html += `<span style="color:var(--primary);font-weight:700;margin:0 4px;">→</span>`;
    html += traceState.emitTokens.map(c =>
      `<span class="tok emit"><span>${{escapeHtml(c)}}</span><small>${{traceState.separateCircuit ? "BOOL" : "ALU"}}</small></span>`
    ).join("");
  }}
  if (isFinal) {{
    html += traceState.nlResume.map(w =>
      `<span class="tok nl"><span>${{escapeHtml(w)}}</span><small>W_NL</small></span>`
    ).join("");
  }}
  ts.innerHTML = html;

  // Layer matrix
  const mat = document.getElementById("layer-matrix");
  const maxNnz = Math.max(...p.layers.map(l => l.total_nnz), 1);
  const curL = p.layers[activeLayer];
  document.getElementById("layer-stage-lbl").textContent = traceState.separateCircuit
    ? `Arithmetic .safetensors shown below · Boolean uses separate K=${{p.architecture.includes("qwen") ? "311" : "296"}} patch`
    : `L${{String(activeLayer).padStart(2, "0")}} · ${{curL.stage}} · ${{curL.routing_detail}}`;

  mat.innerHTML = p.layers.map(l => {{
    const isByp = l.routing_kind === "full_attn_untouched";
    const isAct = traceState.fires && !traceState.separateCircuit && l.layer === activeLayer;
    const isPass = traceState.fires && !traceState.separateCircuit && l.layer < activeLayer;
    const pct = Math.max(4, Math.round(100 * l.total_nnz / maxNnz));
    const cls = ["cell", isByp ? "bypass" : "", isAct ? "active" : (isPass ? "passed" : "")].join(" ");
    const stgTag = l.stage === "ALU+EMIT" ? "A+EM" : l.stage.slice(0, 4);
    const tag = isByp ? "ATTN 0" : (l.routing_nnz > 0 ? "ROUTE" : stgTag);
    return `<div class="${{cls}}" data-li="${{l.layer}}">
      <div class="cid"><span>L${{String(l.layer).padStart(2, "0")}}</span><span>${{l.live_wires}}w</span></div>
      <div class="cstg">${{tag}}</div>
      <div class="cbar"><i style="width:${{pct}}%"></i></div>
    </div>`;
  }}).join("");

  mat.querySelectorAll(".cell").forEach(el => {{
    el.onclick = () => {{
      stopPlay();
      activeLayer = Number(el.dataset.li);
      renderTrace();
    }};
  }});

  // Register bus readout
  const isQwen = p.architecture.includes("qwen");
  const dzPill = document.getElementById("dz-pill");
  const emitted = traceState.fires && isFinal;
  dzPill.textContent = emitted
    ? readoutPillText(isQwen)
    : (traceState.fires ? `Computing @ L${{String(activeLayer).padStart(2, "0")}}` : "Δz = 0.0000 nats");
  dzPill.className = traceState.fires ? "tag sig" : "tag byp";

  const layerRows = traceState.separateCircuit
    ? []
    : [
        ["Active Layer", `L${{String(curL.layer).padStart(2, "0")}} (${{curL.stage}}) · ${{fmt(curL.mlp_neurons)}} neurons · ${{fmt(curL.total_nnz)}} nnz`, traceState.fires ? "hot" : ""],
        ["Routing Slice", curL.routing_detail, (traceState.fires && curL.routing_nnz > 0) ? "ice" : ""],
      ];
  const regs = [
    ...layerRows,
    ...Object.entries(traceState.regs).map(([k, v]) => [
      k,
      v,
      traceState.fires ? (k.includes("Emission") || k.includes("Result") || k.includes("Compiled Circuit") ? "ice" : (k.includes("Δz") ? "hot" : "")) : "",
    ]),
  ];
  document.getElementById("reg-list").innerHTML = regs.map(([k, v, cls]) =>
    `<div class="reg ${{cls}}"><span class="rk">${{escapeHtml(k)}}</span><span class="rv">${{escapeHtml(v)}}</span></div>`
  ).join("");
}}

function renderMellinWidget() {{
  const c = getThemeColors();
  const log2Lam = parseFloat(document.getElementById("lam-slider").value);
  const lam = Math.pow(2.0, log2Lam);
  document.getElementById("lam-val").textContent = `λ = ${{lam.toFixed(2)}}×`;

  const payload = 7.25;
  const mOut = evalMellin(payload, lam);
  const nOut = evalNaiveSwiGLU(payload, lam);
  const mErr = Math.abs(mOut - payload) / payload;

  const W = 400, H = 114, pL = 34, pR = 12, pT = 10, pB = 22;
  const pw = W - pL - pR, ph = H - pT - pB;
  let ptsM = [], ptsN = [];
  for (let i = 0; i <= 48; i++) {{
    const u = i / 48;
    const lv = Math.pow(2.0, -4 + 8 * u);
    const gm = evalMellin(payload, lv) / payload;
    const gn = Math.min(2.2, evalNaiveSwiGLU(payload, lv) / payload);
    const x = pL + u * pw;
    ptsM.push(`${{x.toFixed(1)}},${{(pT + ph * (1 - gm / 2.2)).toFixed(1)}}`);
    ptsN.push(`${{x.toFixed(1)}},${{(pT + ph * (1 - gn / 2.2)).toFixed(1)}}`);
  }}
  const curX = pL + ((log2Lam + 4) / 8) * pw;
  const curY = pT + ph * (1 - (mOut / payload) / 2.2);

  document.getElementById("mellin-live-svg").innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}" xmlns="http://www.w3.org/2000/svg">
    <rect width="${{W}}" height="${{H}}" fill="${{c.bg}}" rx="6" stroke="${{c.border}}"/>
    <line x1="${{pL}}" y1="${{pT + ph*(1-1/2.2)}}" x2="${{W-pR}}" y2="${{pT + ph*(1-1/2.2)}}" stroke="${{c.chartGrid}}" stroke-dasharray="3,3"/>
    <text x="${{pL-6}}" y="${{pT + ph*(1-1/2.2)+3}}" fill="${{c.ink3}}" font-size="9" font-family="monospace" text-anchor="end">1.0</text>
    <polyline fill="none" stroke="${{c.ink3}}" stroke-width="1.5" stroke-dasharray="4,3" points="${{ptsN.join(" ")}}"/>
    <polyline fill="none" stroke="${{c.secondary}}" stroke-width="2.4" points="${{ptsM.join(" ")}}"/>
    <line x1="${{curX}}" y1="${{pT}}" x2="${{curX}}" y2="${{pT+ph}}" stroke="${{c.primary}}" stroke-opacity="0.45"/>
    <circle cx="${{curX}}" cy="${{curY}}" r="4" fill="${{c.bg}}" stroke="${{c.primary}}" stroke-width="2.2"/>
    <text x="${{pL}}" y="${{H-6}}" fill="${{c.ink3}}" font-size="8.5" font-family="monospace">1/16×</text>
    <text x="${{pL + pw/2}}" y="${{H-6}}" fill="${{c.ink3}}" font-size="8.5" font-family="monospace" text-anchor="middle">1×</text>
    <text x="${{W-pR}}" y="${{H-6}}" fill="${{c.ink3}}" font-size="8.5" font-family="monospace" text-anchor="end">16×</text>
  </svg>`;

  document.getElementById("mellin-readout").innerHTML = `
    <div class="reg ice"><span class="rk">Mellin-GLU (true = 7.25)</span><span class="rv">${{mOut.toFixed(5)}} (err ${{(mErr*100).toFixed(4)}}%)</span></div>
    <div class="reg"><span class="rk">Naive Single-Scale SwiGLU</span><span class="rv" style="color:var(--ink-2)">${{nOut.toFixed(2)}} (${{((Math.abs(nOut-payload)/payload)*100).toFixed(0)}}% err)</span></div>
  `;
}}

function renderBlueprint() {{
  const c = getThemeColors();
  const p = PATCHES[modelIdx];
  const kpis = [
    ["Width Extension K", fmt(p.width_K), `d → d + ${{p.width_K}} channels`],
    ["Active Non-Zeros", fmt(p.declared_nnz), `${{p.patch_mb}} MB sparse safetensors`],
    ["Routing Layers", `${{p.active_routing_layers}} / ${{p.num_layers}}`, p.untouched_full_attn_layers ? `${{p.untouched_full_attn_layers}}/8 Full-Attn Bypass` : "5:1 Indef-RoPE GQA"],
    ["Peak Live Wires", `${{fmt(p.peak_live_wires)}} / ${{fmt(p.width_K)}}`, `${{(100*p.peak_live_wires/p.width_K).toFixed(1)}}% peak occupancy`],
    ["Readout Head", `${{fmt(p.readout_nnz)}} nnz`, p.readout_desc],
  ];
  document.getElementById("kpi-row").innerHTML = kpis.map(([l, v, s]) =>
    `<div class="kpi"><div class="kl">${{l}}</div><div class="kv">${{v}}</div><div class="ks">${{s}}</div></div>`
  ).join("");
  document.getElementById("sha-lbl").textContent = `SHA-256: ${{p.sha256}}`;

  const W = 1200, H = 296, pL = 56, pR = 48, pT = 22, pB = 34;
  const pw = W - pL - pR, ph = H - pT - pB;
  const maxNNZ = Math.max(...p.layers.map(l => l.total_nnz), 1) * 1.1;
  const maxLive = Math.max(...p.layers.map(l => l.live_wires), 1) * 1.15;
  const bw = pw / p.layers.length;

  let grid = "";
  for (let i = 0; i <= 4; i++) {{
    const y = pT + ph * (1 - i / 4);
    grid += `<line x1="${{pL}}" y1="${{y}}" x2="${{W-pR}}" y2="${{y}}" stroke="${{c.chartGrid}}"/>`;
    grid += `<text x="${{pL-8}}" y="${{y+3}}" fill="${{c.ink3}}" font-size="10" font-family="monospace" text-anchor="end">${{Math.round(maxNNZ*i/4000)}}k</text>`;
    grid += `<text x="${{W-pR+8}}" y="${{y+3}}" fill="${{c.primary}}" font-size="10" font-family="monospace">${{Math.round(maxLive*i/4)}}w</text>`;
  }}

  let bars = "", lpts = [];
  p.layers.forEach((l, i) => {{
    const x = pL + i * bw + 3;
    const w = Math.max(bw - 6, 4);
    const hm = (l.mlp_nnz / maxNNZ) * ph;
    const hr = (l.routing_nnz / maxNNZ) * ph;
    if (l.routing_kind === "full_attn_untouched") {{
      bars += `<rect x="${{x}}" y="${{pT}}" width="${{w}}" height="${{ph}}" rx="2" fill="${{c.safeBg}}" stroke="${{c.safeBd}}" stroke-dasharray="3,3"/>`;
      bars += `<text x="${{x+w/2}}" y="${{pT+12}}" fill="${{c.safe}}" font-size="8" font-family="monospace" text-anchor="middle">ATTN</text>`;
    }}
    bars += `<rect x="${{x}}" y="${{pT+ph-hm}}" width="${{w}}" height="${{hm}}" rx="2" fill="${{c.mlpBar}}"/>`;
    if (hr > 0) {{
      bars += `<rect x="${{x}}" y="${{pT+ph-hm-hr}}" width="${{w}}" height="${{hr}}" rx="1.5" fill="${{c.secondary}}"/>`;
    }}
    const ly = pT + ph * (1 - l.live_wires / maxLive);
    lpts.push(`${{(x+w/2).toFixed(1)}},${{ly.toFixed(1)}}`);
    if (i % 2 === 0 || p.layers.length <= 32) {{
      bars += `<text x="${{x+w/2}}" y="${{H-12}}" fill="${{c.ink3}}" font-size="9.5" font-family="monospace" text-anchor="middle">L${{i}}</text>`;
    }}
  }});

  const dots = lpts.map(pt => {{
    const [cx, cy] = pt.split(",");
    return `<circle cx="${{cx}}" cy="${{cy}}" r="2.6" fill="${{c.bg}}" stroke="${{c.primary}}" stroke-width="1.6"/>`;
  }}).join("");
  const curve = `<polyline fill="none" stroke="${{c.primary}}" stroke-width="2" points="${{lpts.join(" ")}}"/>${{dots}}`;
  document.getElementById("blueprint-chart").innerHTML = `<svg id="bp-svg" viewBox="0 0 ${{W}} ${{H}}" xmlns="http://www.w3.org/2000/svg">
    <rect width="${{W}}" height="${{H}}" fill="${{c.bg}}" rx="6"/>${{grid}}${{bars}}${{curve}}
  </svg>`;

  document.getElementById("manifest-tbody").innerHTML = p.layers.map(l => {{
    const cls = l.routing_kind === "full_attn_untouched" ? "byp" : (l.routing_nnz > 0 ? "ice" : "");
    return `<tr>
      <td><strong>L${{String(l.layer).padStart(2, "0")}}</strong></td>
      <td>${{l.stage}}</td>
      <td><span class="tag ${{cls}}">${{l.routing_detail}}</span></td>
      <td>${{fmt(l.mlp_neurons)}}</td>
      <td>${{fmt(l.routing_nnz)}}</td>
      <td>${{fmt(l.mlp_nnz)}}</td>
      <td>${{fmt(l.live_wires)}}</td>
      <td>${{l.rms_in_med}} / ${{l.rms_post_med}}</td>
    </tr>`;
  }}).join("");
}}

function stopPlay() {{
  if (playTimer) {{ clearInterval(playTimer); playTimer = null; }}
  document.getElementById("btn-play").textContent = "▶ Run";
}}

function startPlay() {{
  stopPlay();
  activeLayer = 0;
  renderTrace();
  document.getElementById("btn-play").textContent = "■ Stop";
  playTimer = setInterval(() => {{
    const maxL = PATCHES[modelIdx].num_layers - 1;
    if (activeLayer >= maxL) {{ stopPlay(); return; }}
    activeLayer += 1;
    renderTrace();
  }}, 90);
}}

document.getElementById("btn-play").onclick = () => playTimer ? stopPlay() : startPlay();
document.getElementById("btn-step").onclick = () => {{
  stopPlay();
  activeLayer = (activeLayer + 1) % PATCHES[modelIdx].num_layers;
  renderTrace();
}};
document.getElementById("btn-reset").onclick = () => {{ stopPlay(); activeLayer = 0; renderTrace(); }};
document.getElementById("layer-scrubber").oninput = (e) => {{ stopPlay(); activeLayer = Number(e.target.value); renderTrace(); }};
document.getElementById("prompt-input").oninput = () => {{ stopPlay(); activeLayer = PATCHES[modelIdx].num_layers - 1; renderTrace(); }};
document.getElementById("lam-slider").oninput = renderMellinWidget;
document.getElementById("btn-theme").onclick = () => {{
  const cur = document.documentElement.getAttribute("data-theme") || "light";
  applyTheme(cur === "dark" ? "light" : "dark");
}};
document.querySelectorAll(".chip").forEach(c => {{
  c.onclick = () => {{
    document.getElementById("prompt-input").value = c.dataset.p;
    startPlay();
  }};
}});
document.getElementById("btn-export-svg").onclick = () => {{
  const svg = document.getElementById("bp-svg");
  if (!svg) return;
  const blob = new Blob([svg.outerHTML], {{ type: "image/svg+xml;charset=utf-8" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = PATCHES[modelIdx].patch_file.replace(".safetensors", "_blueprint.svg");
  a.click();
}};

function renderAll() {{
  renderHeaderTabs();
  renderTrace();
  renderMellinWidget();
  renderBlueprint();
}}

try {{
  const saved = localStorage.getItem("cg-theme-v2");
  if (saved === "light" || saved === "dark") {{
    document.documentElement.setAttribute("data-theme", saved);
    document.getElementById("btn-theme").textContent = saved === "dark" ? "☀ Light" : "☾ Dark";
  }}
}} catch (_) {{}}
renderAll();
</script>
</body>
</html>
"""
    out.write_text(html, encoding="utf-8")
    return out


def main() -> int:
    from .hub import resolve_patch_path

    repo_root = Path(__file__).resolve().parents[2]
    default_out = (repo_root / "docs" / "circuit_explorer.html") if (repo_root / "docs").exists() else (Path.cwd() / "circuit_explorer.html")
    parser = argparse.ArgumentParser(description="Generate interactive dual-theme CPU trace visualizer from sparse patches.")
    parser.add_argument(
        "--patches",
        nargs="+",
        default=None,
        help="One or more .safetensors sparse patch paths (defaults to bundled Granite + Qwen patches).",
    )
    parser.add_argument("--out", default=str(default_out), help="Output HTML file path.")
    parser.add_argument("--json-out", default=None, help="Optional JSON summary output path.")
    args = parser.parse_args()

    patch_paths = args.patches or [str(resolve_patch_path("granite")), str(resolve_patch_path("qwen"))]

    label_map = {
        "granite_4_2_3b_v2_patch.safetensors": "IBM Granite 4.2 3B (40L Dense RoPE-GQA)",
        "qwen_3_5_4b_v2_patch.safetensors": "Alibaba Qwen 3.5 4B (32L Hybrid GatedDeltaNet)",
    }

    summaries = []
    for p_str in patch_paths:
        p = Path(p_str)
        s = inspect_patch(p, label=label_map.get(p.name, p.stem))
        summaries.append(s)
        print(
            f"[INSPECTED] {s['label']}: K={s['width_K']}, nnz={s['declared_nnz']:,}, "
            f"routing_layers={s['active_routing_layers']}/{s['num_layers']}, "
            f"peak_live_wires={s['peak_live_wires']}"
        )

    out_path = render_explorer_html(summaries, args.out)
    print(f"[WROTE] Live CPU Trace Visualizer -> {out_path}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
