#!/usr/bin/env python3
"""Generate README and docs visuals (GIFs and SVGs) for Circuit-Grafting (arXiv:2611.26450).

Outputs (written to `assets/` and mirrored to `docs/assets/`):
  - hero_circuit_demo.gif    : IBM Granite 4.2 3B trace from assets/real_granite_trace.json
  - architecture_flow.gif    : Frozen granite_4_2_3b_v2_patch.safetensors metadata
  - guards_and_abstention.gif: IBM Granite 4.2 3B guard traces from assets/real_granite_trace.json
  - benchmark_results.gif    : Paper Tables 3 & 5 benchmarks
  - three_primitives.svg     : Analytical primitives (Theorems 3.2-3.4) + Mellin-GLU curve
  - circuit_blueprint.svg    : Parsed from frozen Granite 4.2 3B & Qwen 3.5 4B .safetensors
  - benchmark_datasheet.svg  : KPIs, SparseSidecar VRAM & Theorem 3.2 Mellin-GLU plot

Rendering pipeline:
  Each GIF frame is generated as SVG (1200x675), rasterized at 2x (2400x1350) via
  `rsvg-convert` (with headless Chrome fallback), downscaled with Pillow Lanczos, and
  encoded with a shared 128-color global palette.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import html
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
for _p in (str(REPO / "src"), str(REPO / "src" / "primitives")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from circuit_grafting.visualizer import inspect_patch  # noqa: E402
from mellin_primitives import MellinSwiGLUBank  # noqa: E402

ASSETS = REPO / "assets"
DOCS_ASSETS = REPO / "docs" / "assets"
TRACE_PATH = ASSETS / "real_granite_trace.json"
ASSETS.mkdir(parents=True, exist_ok=True)
DOCS_ASSETS.mkdir(parents=True, exist_ok=True)

# Typography
SANS = "Helvetica Neue, Inter, DejaVu Sans, Arial, sans-serif"
MONO = "Menlo, JetBrains Mono, DejaVu Sans Mono, monospace"
SERIF = "Georgia, DejaVu Serif, Times, serif"

# Palette
BG = "#FAF9F5"
FRAME_BD = "#E5E1D6"
CARD = "#FFFFFF"
CARD_BD = "#E2DDD1"
OAT = "#F2EFE7"
OAT_BD = "#DCD7CA"
INK = "#1A1918"
INK2 = "#5C5A54"
MUTED = "#8A877E"

COBALT = "#1E4D8C"
COBALT_BG = "#E8F0FA"
COBALT_BD = "#9BBBE2"
COBALT_INK = "#163B6E"

SAGE = "#275940"
SAGE_BG = "#E6F2EB"
SAGE_BD = "#9EC5AF"
SAGE_INK = "#1D4732"

LAV = "#4C4386"
LAV_BG = "#EEECF8"
LAV_BD = "#C4BEE0"

STONE_BAR = "#C8C3B6"
STONE_BG = "#EFECE4"
STONE_BD = "#D5D0C3"


# ---------------------------------------------------------------------------
# Helpers: trace loader and SVG -> GIF encoder
# ---------------------------------------------------------------------------
def _load_real_trace() -> dict:
    if not TRACE_PATH.exists():
        raise FileNotFoundError(
            f"Missing {TRACE_PATH}. Capture real Granite telemetry first with:\n"
            "  python scripts/capture_hero_trace.py --device mps"
        )
    return json.loads(TRACE_PATH.read_text(encoding="utf-8"))


def _find_rsvg() -> str | None:
    for cand in (shutil.which("rsvg-convert"), "/opt/homebrew/bin/rsvg-convert", "/usr/bin/rsvg-convert"):
        if cand and Path(cand).exists():
            return cand
    return None


def _find_chrome() -> str | None:
    for cand in (
        os.environ.get("CHROME_BIN"),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
    ):
        if cand and Path(cand).exists():
            return cand
    return None


def _ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _point_along_polyline(pts: List[Tuple[float, float]], frac: float) -> Tuple[float, float]:
    """Return interpolated (x, y) at fraction `frac` in [0, 1] along a polyline."""
    frac = max(0.0, min(1.0, frac))
    segs = []
    total = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        d = math.hypot(x1 - x0, y1 - y0)
        segs.append((x0, y0, x1, y1, d))
        total += d
    if total <= 1e-9:
        return pts[0]
    target = frac * total
    acc = 0.0
    for x0, y0, x1, y1, d in segs:
        if acc + d >= target or d == 0:
            u = 0.0 if d == 0 else (target - acc) / d
            return (_lerp(x0, x1, u), _lerp(y0, y1, u))
        acc += d
    return pts[-1]


def _svg_signal_dot(x: float, y: float, color: str = COBALT, halo: str = COBALT_BG) -> str:
    return (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{halo}" opacity="0.88"/>'
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{color}"/>'
    )


def _svg_pill(
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fill: str,
    stroke: str,
    ink: str,
    font_size: float = 12.0,
    mono: bool = True,
) -> str:
    ff = MONO if mono else SANS
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h/2:.1f}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>'
        f'<text x="{x + w/2:.1f}" y="{y + h/2 + font_size*0.35:.1f}" fill="{ink}" '
        f'font-family="{ff}" font-size="{font_size}" font-weight="700" text-anchor="middle">'
        f'{html.escape(text)}</text>'
    )


def _svg_frame_shell(
    eyebrow: str,
    headline: str,
    subtitle: str,
    stage_label: str,
    stage_color: str,
    progress: float,
    body_svg: str,
    footer_right: str = "arXiv:2611.26450",
) -> str:
    W, H = 1200, 675
    bar_w = max(8.0, 1104.0 * max(0.0, min(1.0, progress)))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <rect width="{W}" height="{H}" rx="18" fill="{BG}"/>
  <rect x="1" y="1" width="{W-2}" height="{H-2}" rx="17" fill="none" stroke="{FRAME_BD}" stroke-width="1.6"/>

  <!-- Header -->
  <text x="48" y="42" fill="{COBALT}" font-family="{MONO}" font-size="12.5" font-weight="700" letter-spacing="1.4">{html.escape(eyebrow)}</text>
  <text x="48" y="88" fill="{INK}" font-family="{SANS}" font-size="37" font-weight="700">{html.escape(headline)}</text>
  <text x="48" y="118" fill="{INK2}" font-family="{SANS}" font-size="18.5" font-weight="400">{html.escape(subtitle)}</text>
  <line x1="48" y1="138" x2="1152" y2="138" stroke="{FRAME_BD}" stroke-width="1.2"/>

  <!-- Body -->
  {body_svg}

  <!-- Bottom progress & live stage caption -->
  <text x="48" y="636" fill="{stage_color}" font-family="{SANS}" font-size="17" font-weight="700">{html.escape(stage_label)}</text>
  <text x="1152" y="636" fill="{MUTED}" font-family="{MONO}" font-size="12" font-weight="600" text-anchor="end">{html.escape(footer_right)}</text>
  <rect x="48" y="650" width="1104" height="5" rx="2.5" fill="#E6E2D8"/>
  <rect x="48" y="650" width="{bar_w:.1f}" height="5" rx="2.5" fill="{stage_color}"/>
</svg>
"""


def _encode_svg_frames_to_gif(
    frames: List[Tuple[float, str]],
    out_name: str,
    width: int = 1200,
    height: int = 675,
) -> None:
    """Rasterize (duration_sec, svg_str) frames at 2x and encode a global-palette GIF."""
    rsvg = _find_rsvg()
    chrome = None if rsvg else _find_chrome()
    if not rsvg and not chrome:
        raise RuntimeError("Need either `rsvg-convert` (librsvg) or Google Chrome to render GIF frames.")

    with tempfile.TemporaryDirectory(prefix=f"cg_{out_name}_") as td_str:
        td = Path(td_str)
        svg_paths: List[Path] = []
        png_paths: List[Path] = []
        for idx, (_dur, svg_str) in enumerate(frames):
            sp = td / f"f_{idx:03d}.svg"
            pp = td / f"f_{idx:03d}.png"
            sp.write_text(svg_str, encoding="utf-8")
            svg_paths.append(sp)
            png_paths.append(pp)

        def _render_one(idx: int) -> None:
            sp, pp = svg_paths[idx], png_paths[idx]
            if rsvg:
                subprocess.run(
                    [rsvg, "-w", str(width * 2), "-h", str(height * 2), "-o", str(pp), str(sp)],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            else:
                subprocess.run(
                    [
                        chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        "--force-device-scale-factor=2", f"--window-size={width},{height}",
                        f"--screenshot={pp}", sp.as_uri(),
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )

        workers = 8 if rsvg else 2
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_render_one, range(len(frames))))

        # 2x -> 1x Lanczos downscale for sharp text rendering
        rgbs: List[Image.Image] = []
        durs_ms: List[int] = []
        for (dur, _), pp in zip(frames, png_paths):
            with Image.open(pp) as im:
                rgb = im.convert("RGB")
                if rgb.size != (width, height):
                    rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
                rgbs.append(rgb)
            durs_ms.append(max(20, int(round(dur * 1000))))

        # Build a single shared 128-color global palette across 5 key frames so LZW diffing stays tiny
        sample_idxs = sorted({0, len(rgbs) // 4, len(rgbs) // 2, (3 * len(rgbs)) // 4, len(rgbs) - 1})
        mosaic = Image.new("RGB", (width, height * len(sample_idxs)))
        for row, s_idx in enumerate(sample_idxs):
            mosaic.paste(rgbs[s_idx], (0, row * height))
        pal = mosaic.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        p_frames = [r.quantize(palette=pal, dither=Image.Dither.NONE) for r in rgbs]

        out_gif = ASSETS / out_name
        p_frames[0].save(
            out_gif,
            save_all=True,
            append_images=p_frames[1:],
            duration=durs_ms,
            loop=0,
            optimize=True,
            disposal=1,
        )
        shutil.copy2(out_gif, DOCS_ASSETS / out_name)
        print(f"[OK] {out_name}: {len(frames)} frames, {out_gif.stat().st_size / 1024:.1f} KB")


# ---------------------------------------------------------------------------
# GIF 1 — "Same prompt. Exact answer." (Real Granite 4.2 3B trace)
# ---------------------------------------------------------------------------
def build_hero_demo_gif(trace: dict) -> None:
    c = {x["id"]: x for x in trace["cases"]}["inline_prose_6d"]
    prompt = c["prompt"].strip()
    expected = c["expected"]
    base_full = c["base_output"].strip()
    base_num = base_full.split()[0]            # "672640"
    base_tail = base_full[len(base_num):].strip()  # "employees. The audit is"
    tok0 = c["steps"][0]["token"]              # "677"
    dz0 = float(c["steps"][0]["dz_circ"])      # 37778.55
    tok1 = c["steps"][1]["token"]              # "740"
    dz1 = float(c["steps"][1]["dz_circ"])      # 43529.81
    graft_tail = "".join(s["token"] for s in c["steps"][2:]).strip()  # "employees. The audit is performed"

    stages = [
        ("01 / 04  ·  Same prompt enters both models — W_circ parses the operands", COBALT),
        (f"02 / 04  ·  Mellin-GLU ALU emits chunk 1: [{tok0}]  (+{dz0:,.0f} nats)", COBALT),
        (f"03 / 04  ·  Base-1000 emitter completes [{tok0}][{tok1}]  (+{dz1:,.0f} nats)", COBALT),
        ("04 / 04  ·  Circuit snaps to 0.0000 nats — unmodified prose continues cleanly", SAGE),
    ]
    subframes = 10
    frames: List[Tuple[float, str]] = []

    left_wire = [(600, 224), (600, 244), (315, 244), (315, 266)]
    right_wire = [(600, 224), (600, 244), (885, 244), (885, 266)]

    for k, (stage_txt, stage_col) in enumerate(stages):
        for j in range(subframes):
            p = (j + 1) / subframes
            pr = (k + p) / len(stages)
            dur = 0.09 if j < subframes - 1 else (2.2 if k == len(stages) - 1 else 0.85)

            # Right card appearance by stage
            r_active = k >= 1
            r_done = k == 3
            r_bg = SAGE_BG if r_done else (COBALT_BG if r_active else CARD)
            r_bd = SAGE if r_done else (COBALT if r_active else CARD_BD)
            r_sw = "2.2" if r_active else "1.3"

            # Left card (Base Granite)
            l_done = k >= 1
            l_parts = [
                f'<rect x="48" y="266" width="534" height="320" rx="14" fill="{CARD}" stroke="{CARD_BD}" stroke-width="1.4"/>',
                f'<text x="74" y="302" fill="{INK}" font-family="{SANS}" font-size="19" font-weight="700">Base Granite 4.2 3B</text>',
                f'<text x="74" y="324" fill="{MUTED}" font-family="{SANS}" font-size="13.5">Unmodified 3.66B weights  ·  no circuit</text>',
            ]
            if l_done:
                l_parts.append(_svg_pill(416, 282, 142, 28, "WRONG (-5,100)", STONE_BG, STONE_BD, INK2, 11.5))
                l_parts.append(
                    f'<rect x="74" y="352" width="194" height="62" rx="10" fill="{STONE_BG}" stroke="{STONE_BD}" stroke-width="1.2"/>'
                    f'<text x="171" y="396" fill="{INK2}" font-family="{MONO}" font-size="38" font-weight="700" text-anchor="middle">{html.escape(base_num)}</text>'
                    f'<line x1="92" y1="383" x2="250" y2="383" stroke="{INK2}" stroke-width="2.6" opacity="0.85"/>'
                )
                l_parts.append(
                    f'<text x="74" y="454" fill="{INK2}" font-family="{MONO}" font-size="18">{html.escape(base_tail)}</text>'
                )
            else:
                l_parts.append(_svg_pill(446, 282, 112, 28, "DECODING", STONE_BG, STONE_BD, INK2, 11.5))
                l_parts.append(
                    f'<text x="74" y="396" fill="{MUTED}" font-family="{MONO}" font-size="22">Forward pass running…</text>'
                )
            l_parts.append(f'<line x1="74" y1="530" x2="556" y2="530" stroke="#EFECE4" stroke-width="1.2"/>')
            l_parts.append(f'<text x="74" y="560" fill="{MUTED}" font-family="{SANS}" font-size="14">Misses multi-digit carry without external tools</text>')

            # Right card (Grafted Granite FP32 Sidecar)
            r_parts = [
                f'<rect x="618" y="266" width="534" height="320" rx="14" fill="{r_bg}" stroke="{r_bd}" stroke-width="{r_sw}"/>',
                f'<text x="644" y="302" fill="{INK}" font-family="{SANS}" font-size="19" font-weight="700">Grafted Granite (FP32 Sidecar)</text>',
                f'<text x="644" y="324" fill="{INK2}" font-family="{SANS}" font-size="13.5">W_NL ⊕ W_circ  ·  0.036% active nnz</text>',
            ]
            if k == 0:
                r_parts.append(_svg_pill(1018, 282, 110, 28, "PARSING", COBALT_BG, COBALT_BD, COBALT_INK, 11.5))
                r_parts.append(
                    f'<text x="644" y="396" fill="{COBALT}" font-family="{MONO}" font-size="22" font-weight="600">Routing operands into W_circ…</text>'
                )
                dz_pill = _svg_pill(936, 540, 192, 30, "L00–L10 Parser", COBALT, COBALT, "#FFFFFF", 12)
            elif k == 1:
                r_parts.append(_svg_pill(994, 282, 134, 28, "ALU ACTIVE", COBALT, COBALT, "#FFFFFF", 11.5))
                r_parts.append(
                    f'<rect x="644" y="352" width="114" height="62" rx="10" fill="#FFFFFF" stroke="{COBALT}" stroke-width="2"/>'
                    f'<text x="701" y="396" fill="{COBALT}" font-family="{MONO}" font-size="38" font-weight="700" text-anchor="middle">{html.escape(tok0)}</text>'
                )
                r_parts.append(f'<text x="776" y="392" fill="{COBALT}" font-family="{MONO}" font-size="17" font-weight="600">Step 1 · chunk 1</text>')
                dz_pill = _svg_pill(936, 540, 192, 30, f"+{dz0:,.0f} nats", COBALT, COBALT, "#FFFFFF", 12)
            elif k == 2:
                r_parts.append(_svg_pill(982, 282, 146, 28, f"EXACT {expected}", COBALT, COBALT, "#FFFFFF", 11.5))
                r_parts.append(
                    f'<rect x="644" y="352" width="114" height="62" rx="10" fill="#FFFFFF" stroke="{COBALT}" stroke-width="2"/>'
                    f'<text x="701" y="396" fill="{COBALT}" font-family="{MONO}" font-size="38" font-weight="700" text-anchor="middle">{html.escape(tok0)}</text>'
                    f'<rect x="768" y="352" width="114" height="62" rx="10" fill="#FFFFFF" stroke="{COBALT}" stroke-width="2"/>'
                    f'<text x="825" y="396" fill="{COBALT}" font-family="{MONO}" font-size="38" font-weight="700" text-anchor="middle">{html.escape(tok1)}</text>'
                )
                r_parts.append(f'<text x="898" y="392" fill="{COBALT}" font-family="{MONO}" font-size="16" font-weight="600">Step 2 · done</text>')
                dz_pill = _svg_pill(936, 540, 192, 30, f"+{dz1:,.0f} nats", COBALT, COBALT, "#FFFFFF", 12)
            else:
                r_parts.append(_svg_pill(978, 282, 150, 28, "EXACT + PROSE", SAGE, SAGE, "#FFFFFF", 11.5))
                r_parts.append(
                    f'<rect x="644" y="352" width="114" height="62" rx="10" fill="#FFFFFF" stroke="{COBALT_BD}" stroke-width="1.8"/>'
                    f'<text x="701" y="396" fill="{COBALT}" font-family="{MONO}" font-size="38" font-weight="700" text-anchor="middle">{html.escape(tok0)}</text>'
                    f'<rect x="768" y="352" width="114" height="62" rx="10" fill="#FFFFFF" stroke="{COBALT_BD}" stroke-width="1.8"/>'
                    f'<text x="825" y="396" fill="{COBALT}" font-family="{MONO}" font-size="38" font-weight="700" text-anchor="middle">{html.escape(tok1)}</text>'
                )
                r_parts.append(
                    f'<text x="644" y="454" fill="{SAGE_INK}" font-family="{MONO}" font-size="18" font-weight="600">{html.escape(graft_tail)}</text>'
                )
                dz_pill = _svg_pill(924, 540, 204, 30, "0.0000 nats (silent)", SAGE, SAGE, "#FFFFFF", 12)

            r_parts.append(f'<line x1="644" y1="528" x2="1126" y2="528" stroke="{"#C3DEC9" if r_done else "#D4DFEE" if r_active else "#EFECE4"}" stroke-width="1.2"/>')
            r_parts.append(f'<text x="644" y="560" fill="{INK2}" font-family="{MONO}" font-size="13.5" font-weight="600">Measured max |Δz_circ|</text>')
            r_parts.append(dz_pill)

            # Wires & animated signal dots
            wires = [
                f'<polyline points="600,224 600,244 315,244 315,266" fill="none" stroke="{STONE_BD}" stroke-width="2.2"/>',
                f'<polyline points="600,224 600,244 885,244 885,266" fill="none" stroke="{SAGE if r_done else COBALT}" stroke-width="2.4"/>',
            ]
            if k == 0:
                lx, ly = _point_along_polyline(left_wire, p)
                rx, ry = _point_along_polyline(right_wire, p)
                wires.append(_svg_signal_dot(lx, ly, INK2, STONE_BG))
                wires.append(_svg_signal_dot(rx, ry, COBALT, COBALT_BG))
            elif k in (1, 2):
                rx, ry = _point_along_polyline(right_wire, p)
                wires.append(_svg_signal_dot(rx, ry, COBALT, COBALT_BG))
            else:
                rx, ry = _point_along_polyline(right_wire, p)
                wires.append(_svg_signal_dot(rx, ry, SAGE, SAGE_BG))

            # Prompt bar
            prompt_bar = (
                f'<rect x="48" y="158" width="1104" height="66" rx="13" fill="{CARD}" stroke="{CARD_BD}" stroke-width="1.4"/>'
                + _svg_pill(68, 177, 78, 28, "PROMPT", LAV_BG, LAV_BD, LAV, 11.5)
                + f'<text x="162" y="197" fill="{INK}" font-family="{MONO}" font-size="16" font-weight="600">{html.escape(prompt)}</text>'
                + _svg_pill(978, 177, 154, 28, f"Expected {expected}", STONE_BG, STONE_BD, INK2, 11.5)
            )

            body = prompt_bar + "".join(wires) + "".join(l_parts) + "".join(r_parts)
            frames.append((
                dur,
                _svg_frame_shell(
                    eyebrow="CIRCUIT-GRAFTING  /  REAL IBM GRANITE 4.2 3B TRACE",
                    headline="Same prompt. Exact answer.",
                    subtitle="Measured SparseSidecar FP32 forward pass — zero tools, zero training data",
                    stage_label=stage_txt,
                    stage_color=stage_col,
                    progress=pr,
                    body_svg=body,
                    footer_right="assets/real_granite_trace.json  ·  arXiv:2611.26450",
                ),
            ))

    _encode_svg_frames_to_gif(frames, "hero_circuit_demo.gif")


# ---------------------------------------------------------------------------
# GIF 2 — "A CPU inside pretrained weights." (Real Granite 4.2 3B patch topology)
# ---------------------------------------------------------------------------
def build_architecture_flow_gif() -> None:
    g = inspect_patch(REPO / "patches" / "granite_4_2_3b_v2_patch.safetensors", "IBM Granite 4.2 3B")
    nnz_str = f"{g['declared_nnz']:,}"
    mb_str = f"{g['patch_mb']} MB"
    k_str = f"K = {g['width_K']:,}"
    route_str = f"{g['active_routing_layers']}/{g['num_layers']} RoPE shifts"

    stages = [
        ("01 / 05  ·  Tokens enter standard 40-layer Granite 4.2 3B forward pass", COBALT),
        (f"02 / 05  ·  Parser (L00–L10 · {route_str}) extracts signed digits", COBALT),
        ("03 / 05  ·  Mellin-GLU ALU (L11–L29) cancels 256× RMSNorm scale", COBALT),
        ("04 / 05  ·  Emitter (L30–L39) writes canonical Base-1000 BPE chunks", COBALT),
        ("05 / 05  ·  W_circ shuts off (0.0000 nats) — frozen W_NL continues prose", SAGE),
    ]
    subframes = 10
    frames: List[Tuple[float, str]] = []

    for k, (stage_txt, stage_col) in enumerate(stages):
        for j in range(subframes):
            p = (j + 1) / subframes
            pr = (k + p) / len(stages)
            dur = 0.09 if j < subframes - 1 else (2.0 if k == len(stages) - 1 else 0.75)

            nl_hot = k in (0, 4)
            circ_hot = k in (1, 2, 3)

            parts = []

            # Top input node
            parts.append(
                f'<rect x="330" y="156" width="540" height="54" rx="12" fill="{CARD}" '
                f'stroke="{COBALT if k == 0 else CARD_BD}" stroke-width="{"2" if k == 0 else "1.4"}"/>'
                f'<text x="600" y="189" fill="{INK}" font-family="{SANS}" font-size="18" font-weight="700" text-anchor="middle">'
                f'Input Tokens  ·  Standard Transformer Forward Pass</text>'
            )

            # Main coupled container
            parts.append(
                f'<rect x="48" y="238" width="1104" height="270" rx="16" fill="{OAT}" stroke="{OAT_BD}" stroke-width="1.4"/>'
                f'<text x="74" y="266" fill="{INK}" font-family="{SANS}" font-size="16" font-weight="700">IBM Granite 4.2 3B  (40 Layers)</text>'
                f'<text x="1126" y="266" fill="{INK2}" font-family="{MONO}" font-size="13" font-weight="600" text-anchor="end">W_ext = W_NL ⊕ W_circ  ·  {k_str}</text>'
            )

            # Top rail: Frozen Backbone W_NL
            parts.append(
                f'<rect x="74" y="280" width="1052" height="74" rx="12" fill="{SAGE_BG}" '
                f'stroke="{SAGE if nl_hot else SAGE_BD}" stroke-width="{"2.2" if nl_hot else "1.3"}"/>'
                f'<text x="98" y="311" fill="{SAGE_INK}" font-family="{SANS}" font-size="18" font-weight="700">Frozen Backbone  W_NL</text>'
                f'<text x="98" y="335" fill="{SAGE_INK}" font-family="{SANS}" font-size="14" opacity="0.85">'
                f'3.66B pretrained parameters  ·  0 weights modified  ·  14/14 pre-registered Tango splits PASS</text>'
                + _svg_pill(950, 302, 152, 30, "BF16 or INT4", "#FFFFFF", SAGE_BD, SAGE_INK, 12)
            )

            # Bottom rail: Compiled Circuit W_circ
            c_fill = COBALT_BG if circ_hot else CARD
            c_stroke = COBALT if circ_hot else CARD_BD
            parts.append(
                f'<rect x="74" y="366" width="1052" height="132" rx="12" fill="{c_fill}" '
                f'stroke="{c_stroke}" stroke-width="{"2.2" if circ_hot else "1.3"}"/>'
                f'<text x="98" y="392" fill="{COBALT_INK if circ_hot else INK}" font-family="{SANS}" font-size="17" font-weight="700">'
                f'Compiled Circuit  W_circ</text>'
                f'<text x="1102" y="392" fill="{INK2}" font-family="{MONO}" font-size="12.5" font-weight="600" text-anchor="end">'
                f'{nnz_str} active nnz (0.036%)  ·  {mb_str} sparse patch  ·  0 training data</text>'
            )

            # Three stage cards inside W_circ
            s_defs = [
                (98, "01  Parser", f"L00–L10  ·  {route_str}"),
                (442, "02  Mellin ALU", "L11–L29  ·  256× scale-safe"),
                (786, "03  Emitter", "L30–L39  ·  Base-1000 BPE"),
            ]
            for idx, (sx, title, desc) in enumerate(s_defs):
                active = (k == idx + 1)
                fill_s = COBALT if active else "#FFFFFF"
                stroke_s = COBALT if active else (COBALT_BD if circ_hot else CARD_BD)
                t_col = "#FFFFFF" if active else INK
                d_col = "#DCE7F5" if active else INK2
                parts.append(
                    f'<rect x="{sx}" y="406" width="316" height="62" rx="10" fill="{fill_s}" stroke="{stroke_s}" stroke-width="1.6"/>'
                    f'<text x="{sx+158}" y="433" fill="{t_col}" font-family="{SANS}" font-size="17" font-weight="700" text-anchor="middle">{html.escape(title)}</text>'
                    f'<text x="{sx+158}" y="454" fill="{d_col}" font-family="{MONO}" font-size="12.5" text-anchor="middle">{html.escape(desc)}</text>'
                )

            # Connectors between stages
            parts.append(f'<line x1="414" y1="437" x2="442" y2="437" stroke="{COBALT if circ_hot else STONE_BD}" stroke-width="2.4"/>')
            parts.append(f'<line x1="758" y1="437" x2="786" y2="437" stroke="{COBALT if circ_hot else STONE_BD}" stroke-width="2.4"/>')

            # Horizontal bus beneath stage boxes and rail along W_NL
            parts.append(f'<line x1="98" y1="484" x2="1102" y2="484" stroke="{"#B9CFE9" if circ_hot else "#E6E2D8"}" stroke-width="2.2"/>')
            parts.append(f'<line x1="98" y1="280" x2="1102" y2="280" stroke="{SAGE if nl_hot else SAGE_BD}" stroke-width="{"2.4" if nl_hot else "1.3"}"/>')

            # Input & output vertical connectors
            parts.append(f'<line x1="600" y1="210" x2="600" y2="238" stroke="{COBALT if k <= 3 else SAGE}" stroke-width="2.4"/>')
            parts.append(f'<line x1="600" y1="508" x2="600" y2="536" stroke="{SAGE if k == 4 else COBALT}" stroke-width="2.4"/>')

            # Bottom output node
            out_bg = SAGE_BG if k == 4 else (COBALT_BG if k == 3 else CARD)
            out_bd = SAGE if k == 4 else (COBALT if k == 3 else CARD_BD)
            parts.append(
                f'<rect x="210" y="536" width="780" height="64" rx="12" fill="{out_bg}" '
                f'stroke="{out_bd}" stroke-width="{"2.2" if k >= 3 else "1.4"}"/>'
                f'<text x="600" y="564" fill="{INK}" font-family="{SANS}" font-size="18" font-weight="700" text-anchor="middle">'
                f'Factorized Readout  (W_NL ⊕ W_circ)</text>'
                f'<text x="600" y="587" fill="{SAGE_INK if k == 4 else INK2}" font-family="{MONO}" font-size="13" font-weight="600" text-anchor="middle">'
                f'Active on arithmetic (+43.5K nats)   ·   Bit-exact 0.0000 silence on prose</text>'
            )

            # Animated signal indicator along bus tracks
            if k == 0:
                dx, dy = _point_along_polyline([(600, 210), (600, 238)], p)
                parts.append(_svg_signal_dot(dx, dy, COBALT, COBALT_BG))
            elif k == 1:
                dx, dy = _point_along_polyline([(98, 484), (442, 484)], p)
                parts.append(_svg_signal_dot(dx, dy, COBALT, COBALT_BG))
            elif k == 2:
                dx, dy = _point_along_polyline([(442, 484), (786, 484)], p)
                parts.append(_svg_signal_dot(dx, dy, COBALT, COBALT_BG))
            elif k == 3:
                dx, dy = _point_along_polyline([(786, 484), (1102, 484), (1102, 508), (600, 508), (600, 536)], p)
                parts.append(_svg_signal_dot(dx, dy, COBALT, COBALT_BG))
            else:
                dx, dy = _point_along_polyline([(98, 280), (1102, 280)], p)
                parts.append(_svg_signal_dot(dx, dy, SAGE, SAGE_BG))

            frames.append((
                dur,
                _svg_frame_shell(
                    eyebrow="CIRCUIT-GRAFTING  /  ZERO-GRADIENT COMPILATION",
                    headline="A CPU inside pretrained weights.",
                    subtitle="Frozen language backbone runs in parallel with a 0.036% compiled circuit",
                    stage_label=stage_txt,
                    stage_color=stage_col,
                    progress=pr,
                    body_svg="".join(parts),
                    footer_right="granite_4_2_3b_v2_patch.safetensors  ·  arXiv:2611.26450",
                ),
            ))

    _encode_svg_frames_to_gif(frames, "architecture_flow.gif")


# ---------------------------------------------------------------------------
# GIF 3 — "Exact silence outside scope." (Real Granite guard captures)
# ---------------------------------------------------------------------------
def build_guards_gif(trace: dict) -> None:
    cases = {x["id"]: x for x in trace["cases"]}
    c_curr = cases["ood_currency_guard"]
    c_ovf = cases["ood_mul_ovf_guard"]

    curr_prompt = c_curr["prompt"].strip()
    curr_out = c_curr["grafted_output"].splitlines()[0].strip()  # "465."
    curr_n = len(c_curr["steps"])
    curr_dz = float(c_curr["max_dz_circ"])

    ovf_prompt = c_ovf["prompt"].strip()
    ovf_out = c_ovf["grafted_output"].strip()  # "1e6, which is fine."
    ovf_n = len(c_ovf["steps"])
    ovf_dz = float(c_ovf["max_dz_circ"])

    stages = [
        ("01 / 04  ·  Near-miss currency prompt ($125 + $340 =) checked in-weight", COBALT),
        (f"02 / 04  ·  Currency guard holds exact {curr_dz:.4f} nats across all {curr_n} tokens", SAGE),
        (f"03 / 04  ·  MUL_OVF guard (deg 3+3 ≥ 6) holds exact {ovf_dz:.4f} nats on 1000 * 1000 =", SAGE),
        ("04 / 04  ·  Zero false triggers across 11,134 SWE-bench, MMLU-Pro & guard prompts", SAGE),
    ]
    subframes = 10
    frames: List[Tuple[float, str]] = []

    def _guard_card(
        x: int,
        title: str,
        sub: str,
        prompt_str: str,
        out_str: str,
        n_tok: int,
        dz_val: float,
        verified: bool,
        scanning: bool,
        scan_p: float,
    ) -> str:
        fill = SAGE_BG if verified else CARD
        bd = SAGE if verified else (COBALT if scanning else CARD_BD)
        sw = "2.2" if (verified or scanning) else "1.4"
        pill = (
            _svg_pill(x + 412, 180, 98, 28, "SILENT", SAGE, SAGE, "#FFFFFF", 11.5)
            if verified
            else _svg_pill(x + 394, 180, 116, 28, "CHECKING" if scanning else "READY", COBALT_BG if scanning else STONE_BG, COBALT_BD if scanning else STONE_BD, COBALT_INK if scanning else INK2, 11.5)
        )
        out = [
            f'<rect x="{x}" y="162" width="534" height="332" rx="14" fill="{fill}" stroke="{bd}" stroke-width="{sw}"/>',
            f'<text x="{x+26}" y="199" fill="{INK}" font-family="{SANS}" font-size="20" font-weight="700">{html.escape(title)}</text>',
            f'<text x="{x+26}" y="221" fill="{INK2}" font-family="{SANS}" font-size="13.5">{html.escape(sub)}</text>',
            pill,
            f'<rect x="{x+26}" y="242" width="482" height="50" rx="10" fill="#FFFFFF" stroke="{CARD_BD}" stroke-width="1.2"/>',
            f'<text x="{x+44}" y="273" fill="{INK}" font-family="{MONO}" font-size="17" font-weight="600">{html.escape(prompt_str)}</text>',
        ]
        if verified:
            out.append(
                f'<text x="{x+26}" y="324" fill="{INK2}" font-family="{MONO}" font-size="14">Base    : {html.escape(out_str)}</text>'
                f'<text x="{x+26}" y="348" fill="{SAGE_INK}" font-family="{MONO}" font-size="14" font-weight="700">Grafted : {html.escape(out_str)}   (IDENTICAL)</text>'
                f'<line x1="{x+26}" y1="370" x2="{x+508}" y2="370" stroke="#C3DEC9" stroke-width="1.2"/>'
                f'<text x="{x+267}" y="432" fill="{SAGE}" font-family="{MONO}" font-size="42" font-weight="700" text-anchor="middle">{dz_val:.4f} nats</text>'
                f'<text x="{x+267}" y="464" fill="{SAGE_INK}" font-family="{SANS}" font-size="14.5" text-anchor="middle">'
                f'Measured max |Δz_circ| across all {n_tok} captured tokens</text>'
            )
        else:
            bar_x = x + 26 + 440 * scan_p
            out.append(
                f'<text x="{x+267}" y="378" fill="{MUTED}" font-family="{MONO}" font-size="18" text-anchor="middle">'
                f'{"Evaluating in-weight guard…" if scanning else "Waiting for guard check…"}</text>'
            )
            if scanning:
                out.append(
                    f'<rect x="{x+26}" y="410" width="482" height="6" rx="3" fill="{COBALT_BG}"/>'
                    f'<rect x="{x+26}" y="410" width="{max(16.0, 482*scan_p):.1f}" height="6" rx="3" fill="{COBALT}"/>'
                    + _svg_signal_dot(bar_x, 413, COBALT, COBALT_BG)
                )
        return "".join(out)

    for k, (stage_txt, stage_col) in enumerate(stages):
        for j in range(subframes):
            p = (j + 1) / subframes
            pr = (k + p) / len(stages)
            dur = 0.09 if j < subframes - 1 else (2.2 if k == len(stages) - 1 else 0.8)

            left_card = _guard_card(
                48,
                "Currency Guard ($)",
                "Non-bare currency syntax abstains in-weight",
                curr_prompt, curr_out, curr_n, curr_dz,
                verified=(k >= 1), scanning=(k == 0), scan_p=p,
            )
            right_card = _guard_card(
                618,
                "Overflow Guard (MUL_OVF)",
                "Multiplication envelope deg(A) + deg(B) ≤ 5",
                ovf_prompt, ovf_out, ovf_n, ovf_dz,
                verified=(k >= 2), scanning=(k == 1), scan_p=p,
            )

            banner_hot = (k == 3)
            banner = (
                f'<rect x="48" y="514" width="1104" height="86" rx="14" fill="{SAGE_BG if banner_hot else CARD}" '
                f'stroke="{SAGE if banner_hot else CARD_BD}" stroke-width="{"2.2" if banner_hot else "1.4"}"/>'
                f'<text x="82" y="566" fill="{SAGE if banner_hot else INK}" font-family="{SERIF}" font-size="34" font-weight="700">0 / 11,134</text>'
                f'<text x="272" y="553" fill="{INK}" font-family="{SANS}" font-size="18" font-weight="700">'
                f'Zero false triggers across SWE-bench, MMLU-Pro, and adversarial near-miss guards</text>'
                f'<text x="272" y="579" fill="{INK2}" font-family="{MONO}" font-size="13.5">'
                f'Verified on IBM Granite 4.2 3B &amp; Qwen 3.5 4B  ·  max |Δz_circ| = 0.0000 nats</text>'
            )

            frames.append((
                dur,
                _svg_frame_shell(
                    eyebrow="CIRCUIT-GRAFTING  /  IN-WEIGHT ABSTENTION GUARDS",
                    headline="Exact silence outside scope.",
                    subtitle="Real Granite 4.2 3B captures — out-of-envelope prompts never trigger W_circ",
                    stage_label=stage_txt,
                    stage_color=stage_col,
                    progress=pr,
                    body_svg=left_card + right_card + banner,
                    footer_right="assets/real_granite_trace.json  ·  arXiv:2611.26450",
                ),
            ))

    _encode_svg_frames_to_gif(frames, "guards_and_abstention.gif")


# ---------------------------------------------------------------------------
# GIF 4 — "100% exact. Zero training data." (Real Paper Tables 3 & 5)
# ---------------------------------------------------------------------------
def build_benchmark_gif() -> None:
    rows = [
        ("Qwen 3.5 4B · Grafted ALU", 100.0, "100.0%", COBALT, ""),
        ("Granite 4.2 3B · FP32 Sidecar", 100.0, "100.0%", COBALT, "99.2% pure BF16"),
        ("Qwen 3.5 4B · Inline Prose", 100.0, "100.0%", SAGE, ""),
        ("Granite 4.2 3B · Inline Prose", 98.0, "98.0%", SAGE, ""),
        ("Qwen 3.5 4B · LoRA (6.0M)", 61.7, "61.7%", STONE_BAR, "0% inline prose"),
        ("Granite 4.2 3B · LoRA (6.9M)", 42.2, "42.2%", STONE_BAR, "0% inline prose"),
    ]

    frames: List[Tuple[float, str]] = []
    n_grow = 18
    n_hold = 18
    total = n_grow + n_hold

    for f_idx in range(total):
        growing = f_idx < n_grow
        e = _ease_out((f_idx + 1) / n_grow) if growing else 1.0
        pr = (f_idx + 1) / total
        callout_hot = not growing
        dur = 0.075 if f_idx < total - 1 else 2.4

        stage_txt = (
            "01 / 02  ·  6-digit ALU & inline prose accuracy — zero-gradient circuits vs. LoRA SFT"
            if growing
            else "02 / 02  ·  SparseSidecar INT4 + FP32 runs Granite 4.2 3B in 4.60 GiB VRAM (2.67× prefill)"
        )
        stage_col = COBALT if growing else SAGE

        # Left bars panel
        parts = [
            f'<rect x="48" y="162" width="836" height="436" rx="14" fill="{CARD}" stroke="{CARD_BD}" stroke-width="1.4"/>',
            f'<text x="76" y="198" fill="{INK2}" font-family="{MONO}" font-size="12.5" font-weight="700">'
            f'6-DIGIT EXACT ARITHMETIC &amp; INLINE PROSE  (PAPER TABLES 3 &amp; 5)</text>',
            f'<line x1="76" y1="214" x2="856" y2="214" stroke="#EFECE4" stroke-width="1.2"/>',
        ]
        bar_x = 342
        bar_max_w = 406
        for i, (label, val, vtxt, col, note) in enumerate(rows):
            y = 236 + i * 58
            cur_val = val * e
            bw = max(6.0, (cur_val / 100.0) * bar_max_w)
            val_col = INK2 if col == STONE_BAR else col
            parts.append(
                f'<text x="76" y="{y+17}" fill="{INK}" font-family="{SANS}" font-size="16" font-weight="600">{html.escape(label)}</text>'
            )
            if note:
                parts.append(
                    f'<text x="76" y="{y+35}" fill="{MUTED}" font-family="{MONO}" font-size="11.5">{html.escape(note)}</text>'
                )
            parts.append(f'<rect x="{bar_x}" y="{y+2}" width="{bar_max_w}" height="28" rx="6" fill="#F1EFE9"/>')
            parts.append(f'<rect x="{bar_x}" y="{y+2}" width="{bw:.1f}" height="28" rx="6" fill="{col}"/>')
            disp = f"{cur_val:.1f}%" if growing else vtxt
            parts.append(
                f'<text x="{bar_x + bar_max_w + 18}" y="{y+22}" fill="{val_col}" font-family="{MONO}" font-size="17" font-weight="700">{disp}</text>'
            )

        # Right hero callout card
        c_bg = SAGE_BG if callout_hot else OAT
        c_bd = SAGE if callout_hot else OAT_BD
        c_sw = "2.2" if callout_hot else "1.4"
        parts.append(
            f'<rect x="904" y="162" width="248" height="436" rx="14" fill="{c_bg}" stroke="{c_bd}" stroke-width="{c_sw}"/>'
            f'<text x="1028" y="200" fill="{SAGE_INK if callout_hot else INK2}" font-family="{MONO}" font-size="12" font-weight="700" text-anchor="middle">SPARSESIDECAR</text>'
            f'<text x="1028" y="264" fill="{SAGE if callout_hot else INK}" font-family="{SERIF}" font-size="44" font-weight="700" text-anchor="middle">4.60 GiB</text>'
            f'<text x="1028" y="290" fill="{INK2}" font-family="{SANS}" font-size="14.5" font-weight="600" text-anchor="middle">Granite INT4 + FP32</text>'
            f'<line x1="932" y1="316" x2="1124" y2="316" stroke="{"#B9D5C4" if callout_hot else "#DCD7CA"}" stroke-width="1.2"/>'
            f'<text x="1028" y="364" fill="{COBALT}" font-family="{SERIF}" font-size="32" font-weight="700" text-anchor="middle">2.67×</text>'
            f'<text x="1028" y="388" fill="{INK2}" font-family="{SANS}" font-size="13.5" text-anchor="middle">faster 2K prefill vs. dense</text>'
            f'<line x1="932" y1="412" x2="1124" y2="412" stroke="{"#B9D5C4" if callout_hot else "#DCD7CA"}" stroke-width="1.2"/>'
            f'<text x="1028" y="458" fill="{LAV}" font-family="{SERIF}" font-size="32" font-weight="700" text-anchor="middle">0</text>'
            f'<text x="1028" y="482" fill="{INK2}" font-family="{SANS}" font-size="13.5" text-anchor="middle">training examples used</text>'
            f'<line x1="932" y1="506" x2="1124" y2="506" stroke="{"#B9D5C4" if callout_hot else "#DCD7CA"}" stroke-width="1.2"/>'
            f'<text x="1028" y="550" fill="{SAGE}" font-family="{SERIF}" font-size="28" font-weight="700" text-anchor="middle">14 / 14</text>'
            f'<text x="1028" y="574" fill="{INK2}" font-family="{SANS}" font-size="13.5" text-anchor="middle">Tango retention PASS</text>'
        )

        frames.append((
            dur,
            _svg_frame_shell(
                eyebrow="CIRCUIT-GRAFTING  /  VERIFIED A100 & MPS BENCHMARKS",
                headline="100% exact. Zero training data.",
                subtitle="Compiled circuits achieve 100% ALU exactness while keeping inline prose intact",
                stage_label=stage_txt,
                stage_color=stage_col,
                progress=pr,
                body_svg="".join(parts),
                footer_right="NVIDIA A100-80GB & Apple MPS  ·  arXiv:2611.26450",
            ),
        ))

    _encode_svg_frames_to_gif(frames, "benchmark_results.gif")


# ---------------------------------------------------------------------------
# SVG 1: Three analytical primitives diagram
# ---------------------------------------------------------------------------
def build_three_primitives_svg() -> None:
    W, H = 1280, 456
    cw = 394
    cy0, ch = 82, 346

    # Compute real Theorem 3.2 Mellin-GLU curve for Card 1 mini-plot
    bank = MellinSwiGLUBank(d_model=3, pass_delta=0.55)
    alphas = torch.exp(torch.arange(-12, 13, dtype=torch.float64) * 0.55)
    wk = 12.0 * 0.55 / (float(np.pi) ** 2)
    for a in alphas.tolist():
        bank.add_raw_neuron({0: -a}, {1: -a}, {2: wk})
    G, U, D = bank.materialize()

    lams = np.geomspace(1.0 / 16.0, 16.0, 45)
    s1 = float(F.silu(torch.tensor(1.0, dtype=torch.float64)).item())

    x1, x2, x3 = 28, 28 + cw + 21, 28 + (cw + 21) * 2
    gx0, gx1 = x1 + 42, x1 + cw - 24
    gy0, gy1 = cy0 + 178, cy0 + ch - 44
    gw, gh = gx1 - gx0, gy1 - gy0
    m_pts, n_pts = [], []
    for lv in lams:
        ht = torch.tensor([lv, 7.25 * lv, 0.0], dtype=torch.float64)
        mg = float((D @ (F.silu(G @ ht) * (U @ ht)))[2].item()) / 7.25
        ng = min(2.2, float((F.silu(torch.tensor(lv, dtype=torch.float64)) * lv / s1).item()))
        ux = (math.log2(lv) + 4.0) / 8.0
        px = gx0 + ux * gw
        m_pts.append(f"{px:.1f},{gy1 - (mg / 2.2) * gh:.1f}")
        n_pts.append(f"{px:.1f},{gy1 - (ng / 2.2) * gh:.1f}")

    # Card 1: Mellin-GLU
    c1 = f"""
  <rect x="{x1}" y="{cy0}" width="{cw}" height="{ch}" rx="14" fill="{CARD}" stroke="{CARD_BD}"/>
  <text x="{x1+24}" y="{cy0+30}" fill="{COBALT}" font-family="{MONO}" font-size="11" font-weight="700">01  ·  THEOREM 3.2</text>
  <text x="{x1+24}" y="{cy0+62}" fill="{INK}" font-family="{SANS}" font-size="22" font-weight="700">Scale-Invariant Gates</text>
  <text x="{x1+24}" y="{cy0+88}" fill="{INK2}" font-family="{SANS}" font-size="13.5">Log-spaced Mellin-GLU banks cancel unknown</text>
  <text x="{x1+24}" y="{cy0+107}" fill="{INK2}" font-family="{SANS}" font-size="13.5">per-token RMSNorm scaling across 256× range.</text>
  <text x="{x1+24}" y="{cy0+146}" fill="{COBALT}" font-family="{SERIF}" font-size="26" font-weight="700">7.4e-5</text>
  <text x="{x1+cw-24}" y="{cy0+144}" fill="{MUTED}" font-family="{MONO}" font-size="11.5" text-anchor="end">max rel. err (256× range)</text>
  <rect x="{gx0}" y="{gy0}" width="{gw}" height="{gh}" rx="8" fill="{BG}" stroke="#E8E4DA"/>
  <line x1="{gx0}" y1="{gy1 - (1.0/2.2)*gh:.1f}" x2="{gx1}" y2="{gy1 - (1.0/2.2)*gh:.1f}" stroke="#E3DFD3"/>
  <polyline fill="none" stroke="#A6A195" stroke-width="2" stroke-dasharray="5,4" points="{' '.join(n_pts)}"/>
  <polyline fill="none" stroke="{COBALT}" stroke-width="2.8" points="{' '.join(m_pts)}"/>
  <text x="{gx0+10}" y="{gy0+18}" fill="{COBALT}" font-family="{MONO}" font-size="10.5" font-weight="700">Mellin-GLU (flat 1.0×)</text>
  <text x="{gx0+10}" y="{gy0+34}" fill="{MUTED}" font-family="{MONO}" font-size="10">Single-scale (explodes)</text>
  <text x="{gx0}" y="{gy1+18}" fill="{MUTED}" font-family="{MONO}" font-size="10">1/16×</text>
  <text x="{(gx0+gx1)/2:.1f}" y="{gy1+18}" fill="{MUTED}" font-family="{MONO}" font-size="10" text-anchor="middle">1×</text>
  <text x="{gx1}" y="{gy1+18}" fill="{MUTED}" font-family="{MONO}" font-size="10" text-anchor="end">16×</text>
"""

    # Card 2: Cross-Token Shifts
    c2 = f"""
  <rect x="{x2}" y="{cy0}" width="{cw}" height="{ch}" rx="14" fill="{CARD}" stroke="{CARD_BD}"/>
  <text x="{x2+24}" y="{cy0+30}" fill="{LAV}" font-family="{MONO}" font-size="11" font-weight="700">02  ·  THEOREM 3.3</text>
  <text x="{x2+24}" y="{cy0+62}" fill="{INK}" font-family="{SANS}" font-size="22" font-weight="700">Cross-Token Routing</text>
  <text x="{x2+24}" y="{cy0+88}" fill="{INK2}" font-family="{SANS}" font-size="13.5">Exact positional shifts move operand digits cleanly</text>
  <text x="{x2+24}" y="{cy0+107}" fill="{INK2}" font-family="{SANS}" font-size="13.5">on both dense RoPE and hybrid DeltaNet models.</text>
  <text x="{x2+24}" y="{cy0+146}" fill="{LAV}" font-family="{SERIF}" font-size="26" font-weight="700">8 / 8</text>
  <text x="{x2+cw-24}" y="{cy0+144}" fill="{MUTED}" font-family="{MONO}" font-size="11.5" text-anchor="end">Qwen full-attn untouched</text>

  <rect x="{x2+24}" y="{cy0+178}" width="{cw-48}" height="124" rx="10" fill="{BG}" stroke="#E8E4DA"/>
  <!-- Token tiles -->
  <rect x="{x2+44}" y="{cy0+226}" width="72" height="36" rx="7" fill="#FFFFFF" stroke="{CARD_BD}" stroke-width="1.4"/>
  <text x="{x2+80}" y="{cy0+249}" fill="{INK}" font-family="{MONO}" font-size="13" font-weight="700" text-anchor="middle">482913</text>
  <rect x="{x2+130}" y="{cy0+226}" width="34" height="36" rx="7" fill="#FFFFFF" stroke="{CARD_BD}" stroke-width="1.4"/>
  <text x="{x2+147}" y="{cy0+249}" fill="{INK2}" font-family="{MONO}" font-size="14" font-weight="700" text-anchor="middle">+</text>
  <rect x="{x2+178}" y="{cy0+226}" width="72" height="36" rx="7" fill="#FFFFFF" stroke="{CARD_BD}" stroke-width="1.4"/>
  <text x="{x2+214}" y="{cy0+249}" fill="{INK}" font-family="{MONO}" font-size="13" font-weight="700" text-anchor="middle">194827</text>
  <rect x="{x2+264}" y="{cy0+226}" width="84" height="36" rx="7" fill="{COBALT_BG}" stroke="{COBALT}" stroke-width="1.6"/>
  <text x="{x2+306}" y="{cy0+249}" fill="{COBALT}" font-family="{MONO}" font-size="13" font-weight="700" text-anchor="middle">= TRIG</text>

  <!-- Curved shift arcs -->
  <path d="M {x2+80} {cy0+224} Q {x2+193} {cy0+184} {x2+300} {cy0+222}" fill="none" stroke="{LAV}" stroke-width="2"/>
  <path d="M {x2+214} {cy0+224} Q {x2+260} {cy0+198} {x2+306} {cy0+222}" fill="none" stroke="{COBALT}" stroke-width="2"/>
  <text x="{x2+197}" y="{cy0+286}" fill="{INK2}" font-family="{MONO}" font-size="11" text-anchor="middle">Indef-RoPE GQA (Granite)  ·  GatedDeltaNet (Qwen)</text>
"""

    # Card 3: SparseSidecar
    c3 = f"""
  <rect x="{x3}" y="{cy0}" width="{cw}" height="{ch}" rx="14" fill="{CARD}" stroke="{CARD_BD}"/>
  <text x="{x3+24}" y="{cy0+30}" fill="{SAGE}" font-family="{MONO}" font-size="11" font-weight="700">03  ·  THEOREM 3.4</text>
  <text x="{x3+24}" y="{cy0+62}" fill="{INK}" font-family="{SANS}" font-size="22" font-weight="700">SparseSidecar Runtime</text>
  <text x="{x3+24}" y="{cy0+88}" fill="{INK2}" font-family="{SANS}" font-size="13.5">Circuit weights run alongside frozen backbone</text>
  <text x="{x3+24}" y="{cy0+107}" fill="{INK2}" font-family="{SANS}" font-size="13.5">channels: INT4 backbone + exact FP32 sidecar.</text>
  <text x="{x3+24}" y="{cy0+146}" fill="{SAGE}" font-family="{SERIF}" font-size="26" font-weight="700">4.60 GiB</text>
  <text x="{x3+cw-24}" y="{cy0+144}" fill="{MUTED}" font-family="{MONO}" font-size="11.5" text-anchor="end">Granite INT4 + FP32 SC</text>

  <rect x="{x3+24}" y="{cy0+178}" width="{cw-48}" height="124" rx="10" fill="{BG}" stroke="#E8E4DA"/>
  <rect x="{x3+40}" y="{cy0+194}" width="184" height="62" rx="9" fill="{SAGE_BG}" stroke="{SAGE_BD}" stroke-width="1.5"/>
  <text x="{x3+132}" y="{cy0+221}" fill="{SAGE_INK}" font-family="{SANS}" font-size="14" font-weight="700" text-anchor="middle">Frozen W_NL</text>
  <text x="{x3+132}" y="{cy0+241}" fill="{SAGE_INK}" font-family="{MONO}" font-size="11" text-anchor="middle">3.66B · INT4 / BF16</text>

  <text x="{x3+238}" y="{cy0+231}" fill="{INK}" font-family="{SANS}" font-size="20" font-weight="700" text-anchor="middle">⊕</text>

  <rect x="{x3+252}" y="{cy0+194}" width="102" height="62" rx="9" fill="{COBALT_BG}" stroke="{COBALT}" stroke-width="1.6"/>
  <text x="{x3+303}" y="{cy0+221}" fill="{COBALT_INK}" font-family="{SANS}" font-size="14" font-weight="700" text-anchor="middle">W_circ</text>
  <text x="{x3+303}" y="{cy0+241}" fill="{COBALT_INK}" font-family="{MONO}" font-size="11" text-anchor="middle">0.036% · FP32</text>

  <text x="{x3+197}" y="{cy0+286}" fill="{INK2}" font-family="{MONO}" font-size="11" text-anchor="middle">Fits on a free 16 GB T4 GPU  ·  0.0000 when inactive</text>
"""

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <rect width="{W}" height="{H}" rx="16" fill="{BG}"/>
  <rect x="1" y="1" width="{W-2}" height="{H-2}" rx="15" fill="none" stroke="{FRAME_BD}" stroke-width="1.5"/>
  <text x="32" y="30" fill="{COBALT}" font-family="{MONO}" font-size="11" font-weight="700" letter-spacing="1.1">HOW IT WORKS  ·  THREE ANALYTICAL PRIMITIVES</text>
  <text x="32" y="60" fill="{INK}" font-family="{SANS}" font-size="24" font-weight="700">Zero-Gradient Circuit Compilation</text>
  <text x="{W-32}" y="58" fill="{MUTED}" font-family="{MONO}" font-size="11.5" text-anchor="end">Theorems 3.2 – 3.4  ·  arXiv:2611.26450</text>
  {c1}
  {c2}
  {c3}
</svg>
"""
    (ASSETS / "three_primitives.svg").write_text(svg, encoding="utf-8")
    (DOCS_ASSETS / "three_primitives.svg").write_text(svg, encoding="utf-8")
    print(f"[OK] three_primitives.svg: {len(svg) / 1024:.1f} KB")


# ---------------------------------------------------------------------------
# SVG 2 — Compiled In-Weight Circuit Topology (Parsed from frozen .safetensors)
# ---------------------------------------------------------------------------
def build_blueprint_svg() -> None:
    g = inspect_patch(REPO / "patches" / "granite_4_2_3b_v2_patch.safetensors", "IBM Granite 4.2 3B  ·  40L Dense RoPE-GQA")
    q = inspect_patch(REPO / "patches" / "qwen_3_5_4b_v2_patch.safetensors", "Alibaba Qwen 3.5 4B  ·  32L Hybrid GatedDeltaNet")

    W, H = 1280, 664

    def panel_svg(info: dict, top_y: int, ph_box: int) -> str:
        layers = info["layers"]
        n = len(layers)
        px0, px1 = 80, W - 76
        py0, py1 = top_y + 74, top_y + ph_box - 32
        pw, ph = px1 - px0, py1 - py0
        max_nnz = max(l["total_nnz"] for l in layers) * 1.12
        max_live = max(l["live_wires"] for l in layers) * 1.15

        meta = (
            f"K = {info['width_K']:,}   ·   NNZ = {info['declared_nnz']:,} ({info['patch_mb']} MB)   ·   "
            f"Routing = {info['active_routing_layers']}/{info['num_layers']}   ·   "
            f"Peak live = {info['peak_live_wires']}w"
        )
        if info["untouched_full_attn_layers"]:
            meta += f"   ·   {info['untouched_full_attn_layers']}/8 Full-Attn Untouched"

        parts = [
            f'<rect x="28" y="{top_y}" width="{W-56}" height="{ph_box}" rx="14" fill="{CARD}" stroke="{CARD_BD}" stroke-width="1"/>',
            f'<text x="48" y="{top_y+28}" fill="{INK}" font-family="{SANS}" font-size="15.5" font-weight="700">{info["label"]}</text>',
            f'<text x="48" y="{top_y+47}" fill="{INK2}" font-family="{MONO}" font-size="11">{meta}</text>',
            f'<line x1="48" y1="{top_y+58}" x2="{W-48}" y2="{top_y+58}" stroke="#EFECE4"/>',
        ]

        for gi in range(5):
            gy = py1 - ph * gi / 4.0
            vk = int(round((max_nnz * gi / 4.0) / 1000.0))
            vl = int(round(max_live * gi / 4.0))
            parts.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px1}" y2="{gy:.1f}" stroke="#F1EFE9"/>')
            parts.append(f'<text x="{px0-10}" y="{gy+3.5:.1f}" fill="{MUTED}" font-family="{MONO}" font-size="10" text-anchor="end">{vk}k</text>')
            parts.append(f'<text x="{px1+10}" y="{gy+3.5:.1f}" fill="{LAV}" font-family="{MONO}" font-size="10">{vl}w</text>')

        bw = pw / n
        lpts = []
        for i, l in enumerate(layers):
            x = px0 + i * bw + 3.5
            w = max(bw - 7, 4)
            hm = (l["mlp_nnz"] / max_nnz) * ph
            hr = (l["routing_nnz"] / max_nnz) * ph
            if l["routing_kind"] == "full_attn_untouched":
                parts.append(f'<rect x="{x-1:.1f}" y="{py0}" width="{w+2:.1f}" height="{ph}" rx="3" fill="{SAGE_BG}" stroke="{SAGE_BD}" stroke-dasharray="3,3"/>')
                parts.append(f'<text x="{x+w/2:.1f}" y="{py0+13}" fill="{SAGE}" font-family="{MONO}" font-size="8.5" font-weight="700" text-anchor="middle">ATTN</text>')
            if hm > 0:
                parts.append(f'<rect x="{x:.1f}" y="{py1-hm:.1f}" width="{w:.1f}" height="{hm:.1f}" rx="2.5" fill="#D9D5CA"/>')
            if hr > 0:
                parts.append(f'<rect x="{x:.1f}" y="{py1-hm-hr:.1f}" width="{w:.1f}" height="{hr:.1f}" rx="2" fill="#2C5AA0"/>')
            ly = py1 - (l["live_wires"] / max_live) * ph
            lpts.append(f"{x+w/2:.1f},{ly:.1f}")
            if i % 2 == 0 or n <= 32:
                parts.append(f'<text x="{x+w/2:.1f}" y="{py1+17}" fill="{MUTED}" font-family="{MONO}" font-size="9.5" text-anchor="middle">L{i}</text>')

        parts.append(f'<polyline fill="none" stroke="{LAV}" stroke-width="2.1" points="{" ".join(lpts)}"/>')
        for pt in lpts:
            cx, cy = pt.split(",")
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="2.8" fill="#FFFFFF" stroke="{LAV}" stroke-width="1.8"/>')
        return "\n".join(parts)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <rect width="{W}" height="{H}" rx="16" fill="{BG}"/>
  <rect x="1" y="1" width="{W-2}" height="{H-2}" rx="15" fill="none" stroke="{FRAME_BD}" stroke-width="1.5"/>
  <text x="32" y="28" fill="{COBALT}" font-family="{MONO}" font-size="10.5" font-weight="700" letter-spacing="1.0">PARSED DIRECTLY FROM FROZEN .SAFETENSORS PATCHES</text>
  <text x="32" y="54" fill="{INK}" font-family="{SANS}" font-size="22" font-weight="700">Compiled In-Weight Circuit Topology</text>
  <rect x="688" y="42" width="11" height="11" rx="2.5" fill="#D9D5CA"/>
  <text x="705" y="51.5" fill="{INK2}" font-family="{SANS}" font-size="12">Mellin-GLU MLP</text>
  <rect x="822" y="42" width="11" height="11" rx="2.5" fill="#2C5AA0"/>
  <text x="839" y="51.5" fill="{INK2}" font-family="{SANS}" font-size="12">Routing Shift</text>
  <circle cx="944" cy="47.5" r="4" fill="#FFFFFF" stroke="{LAV}" stroke-width="2"/>
  <text x="955" y="51.5" fill="{INK2}" font-family="{SANS}" font-size="12">Live Wires</text>
  <rect x="1044" y="42" width="11" height="11" rx="2.5" fill="{SAGE_BG}" stroke="{SAGE_BD}" stroke-dasharray="2,2"/>
  <text x="1061" y="51.5" fill="{INK2}" font-family="{SANS}" font-size="12">Full-Attn Bypass (0)</text>
  {panel_svg(g, 74, 274)}
  {panel_svg(q, 366, 274)}
</svg>
"""
    (ASSETS / "circuit_blueprint.svg").write_text(svg, encoding="utf-8")
    (DOCS_ASSETS / "circuit_blueprint.svg").write_text(svg, encoding="utf-8")
    print(f"[OK] circuit_blueprint.svg: {len(svg) / 1024:.1f} KB")


# ---------------------------------------------------------------------------
# SVG 3 — Verified Benchmark & Mellin-GLU Quadrature Datasheet
# ---------------------------------------------------------------------------
def build_benchmark_svg() -> None:
    W, H = 1280, 448
    cw = 394
    cy0, ch = 74, 348

    bank = MellinSwiGLUBank(d_model=3, pass_delta=0.55)
    alphas = torch.exp(torch.arange(-12, 13, dtype=torch.float64) * 0.55)
    wk = 12.0 * 0.55 / (float(np.pi) ** 2)
    for a in alphas.tolist():
        bank.add_raw_neuron({0: -a}, {1: -a}, {2: wk})
    G, U, D = bank.materialize()

    lams = np.geomspace(1.0 / 16.0, 16.0, 65)
    s1 = float(F.silu(torch.tensor(1.0, dtype=torch.float64)).item())
    m_pts, n_pts = [], []
    p3x0 = 28 + (cw + 21) * 2
    gx0, gx1 = p3x0 + 50, p3x0 + cw - 20
    gy0, gy1 = cy0 + 106, cy0 + ch - 46
    gw, gh = gx1 - gx0, gy1 - gy0
    for lv in lams:
        ht = torch.tensor([lv, 7.25 * lv, 0.0], dtype=torch.float64)
        mg = float((D @ (F.silu(G @ ht) * (U @ ht)))[2].item()) / 7.25
        ng = min(2.3, float((F.silu(torch.tensor(lv, dtype=torch.float64)) * lv / s1).item()))
        ux = (math.log2(lv) + 4.0) / 8.0
        x = gx0 + ux * gw
        m_pts.append(f"{x:.1f},{gy1 - (mg / 2.3) * gh:.1f}")
        n_pts.append(f"{x:.1f},{gy1 - (ng / 2.3) * gh:.1f}")

    def bars_panel(
        px0: int,
        num: str,
        title: str,
        hero_stat: str,
        hero_col: str,
        hero_note: str,
        rows: List[Tuple[str, float, float, str, str]],
        foot: str,
    ) -> str:
        out = [
            f'<rect x="{px0}" y="{cy0}" width="{cw}" height="{ch}" rx="14" fill="{CARD}" stroke="{CARD_BD}"/>',
            f'<text x="{px0+20}" y="{cy0+24}" fill="{MUTED}" font-family="{MONO}" font-size="10.5" font-weight="700">{num}  ·  {title}</text>',
            f'<text x="{px0+20}" y="{cy0+62}" fill="{hero_col}" font-family="{SERIF}" font-size="31" font-weight="700">{hero_stat}</text>',
            f'<text x="{px0+cw-20}" y="{cy0+58}" fill="{INK2}" font-family="{SANS}" font-size="11.5" text-anchor="end">{hero_note}</text>',
            f'<line x1="{px0+20}" y1="{cy0+76}" x2="{px0+cw-20}" y2="{cy0+76}" stroke="#EFECE4"/>',
        ]
        y = cy0 + 100
        step = (ch - 134) / len(rows)
        for lbl, val, vmax, vtxt, col in rows:
            bw = max(5, (val / vmax) * (cw - 40))
            val_col = INK2 if col == "#CBC6BA" else col
            out.append(f'<text x="{px0+20}" y="{y:.1f}" fill="#3D3C38" font-family="{MONO}" font-size="10.5">{lbl}</text>')
            out.append(f'<text x="{px0+cw-20}" y="{y:.1f}" fill="{val_col}" font-family="{MONO}" font-size="10.5" font-weight="700" text-anchor="end">{vtxt}</text>')
            out.append(f'<rect x="{px0+20}" y="{y+6:.1f}" width="{cw-40}" height="8" rx="4" fill="#F1EFE9"/>')
            out.append(f'<rect x="{px0+20}" y="{y+6:.1f}" width="{bw:.1f}" height="8" rx="4" fill="{col}"/>')
            y += step
        out.append(f'<text x="{px0+20}" y="{cy0+ch-14}" fill="{MUTED}" font-family="{MONO}" font-size="9.5">{foot}</text>')
        return "\n".join(out)

    p1 = bars_panel(
        28, "01", "6-DIGIT ALU &amp; INLINE PROSE",
        "100%", COBALT, "FP32 sidecar · 0 training data",
        [
            ("GRANITE ALU-PREFIX", 100.0, 100.0, "99.2% / 100%*", COBALT),
            ("QWEN 3.5 ALU-PREFIX", 100.0, 100.0, "100.0%", COBALT),
            ("GRANITE INLINE PROSE", 98.0, 100.0, "98.0%", "#2E6F4E"),
            ("QWEN 3.5 INLINE PROSE", 100.0, 100.0, "100.0%", "#2E6F4E"),
            ("GRANITE LORA (6.9M)", 42.2, 100.0, "42.2% (0% prose)", "#CBC6BA"),
            ("QWEN LORA (6.0M)", 61.7, 100.0, "61.7% (0% prose)", "#CBC6BA"),
        ],
        "*100% with FP32 sidecar (99.17% pure BF16)",
    )
    p2 = bars_panel(
        28 + cw + 21, "02", "A100 SPARSESIDECAR VRAM",
        "4.60 GiB", SAGE, "-42% to -44% vs. dense",
        [
            ("GRANITE DENSE (d+K)", 13.55, 20.0, "13.55 GiB", "#CBC6BA"),
            ("GRANITE SPARSESIDECAR", 7.89, 20.0, "7.89 GiB (2.67x)", "#4E78A8"),
            ("GRANITE INT4 + FP32 SC", 4.60, 20.0, "4.60 GiB (5/5)", "#2E6F4E"),
            ("QWEN DENSE (d+K)", 19.09, 20.0, "19.09 GiB", "#CBC6BA"),
            ("QWEN SPARSESIDECAR", 10.65, 20.0, "10.65 GiB (1.96x)", "#4E78A8"),
            ("QWEN INT4 + FP32 SC", 8.14, 20.0, "8.14 GiB (100%)", "#2E6F4E"),
        ],
        "Base BF16: 6.83 GiB (Granite) / 7.94 GiB (Qwen)",
    )

    p3_lines = [
        f'<rect x="{p3x0}" y="{cy0}" width="{cw}" height="{ch}" rx="14" fill="{CARD}" stroke="{CARD_BD}"/>',
        f'<text x="{p3x0+20}" y="{cy0+24}" fill="{MUTED}" font-family="{MONO}" font-size="10.5" font-weight="700">03  ·  MELLIN-GLU 256x INVARIANCE</text>',
        f'<text x="{p3x0+20}" y="{cy0+62}" fill="{LAV}" font-family="{SERIF}" font-size="31" font-weight="700">7.4e-5</text>',
        f'<text x="{p3x0+cw-20}" y="{cy0+58}" fill="{INK2}" font-family="{SANS}" font-size="11.5" text-anchor="end">max rel. err (Thm 3.2)</text>',
        f'<line x1="{p3x0+20}" y1="{cy0+76}" x2="{p3x0+cw-20}" y2="{cy0+76}" stroke="#EFECE4"/>',
        f'<rect x="{gx0}" y="{gy0}" width="{gw}" height="{gh}" rx="8" fill="{BG}" stroke="#E8E4DA"/>',
    ]
    for gv in (0.0, 0.5, 1.0, 1.5, 2.0):
        yy = gy1 - (gv / 2.3) * gh
        col_g = "#DDD8CB" if gv == 1.0 else "#EFECE4"
        p3_lines.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx1}" y2="{yy:.1f}" stroke="{col_g}"/>')
        p3_lines.append(f'<text x="{gx0-7}" y="{yy+3:.1f}" fill="{MUTED}" font-family="{MONO}" font-size="9.5" text-anchor="end">{gv:.1f}x</text>')
    for lbl_x, lv in [("1/16", 1 / 16), ("1/4", 1 / 4), ("1x", 1.0), ("4x", 4.0), ("16x", 16.0)]:
        xx = gx0 + ((math.log2(lv) + 4.0) / 8.0) * gw
        p3_lines.append(f'<line x1="{xx:.1f}" y1="{gy0}" x2="{xx:.1f}" y2="{gy1}" stroke="#F1EFE9"/>')
        p3_lines.append(f'<text x="{xx:.1f}" y="{gy1+14}" fill="{MUTED}" font-family="{MONO}" font-size="9.5" text-anchor="middle">{lbl_x}</text>')
    p3_lines.append(f'<polyline fill="none" stroke="#A39F94" stroke-width="2" stroke-dasharray="5,4" points="{" ".join(n_pts)}"/>')
    p3_lines.append(f'<polyline fill="none" stroke="{COBALT}" stroke-width="2.8" points="{" ".join(m_pts)}"/>')
    p3_lines.append(f'<line x1="{gx0+12}" y1="{gy0+17}" x2="{gx0+28}" y2="{gy0+17}" stroke="{COBALT}" stroke-width="2.8"/>')
    p3_lines.append(f'<text x="{gx0+34}" y="{gy0+20.5}" fill="{INK}" font-family="{MONO}" font-size="10" font-weight="700">Mellin-GLU (flat 1.0x)</text>')
    p3_lines.append(f'<line x1="{gx0+12}" y1="{gy0+33}" x2="{gx0+28}" y2="{gy0+33}" stroke="#A39F94" stroke-width="2" stroke-dasharray="4,3"/>')
    p3_lines.append(f'<text x="{gx0+34}" y="{gy0+36.5}" fill="{INK2}" font-family="{MONO}" font-size="10">Single-scale (explodes)</text>')
    p3_lines.append(f'<text x="{p3x0+20}" y="{cy0+ch-14}" fill="{MUTED}" font-family="{MONO}" font-size="9.5">Unknown per-token RMSNorm scale λ ∈ [1/16, 16]</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <rect width="{W}" height="{H}" rx="16" fill="{BG}"/>
  <rect x="1" y="1" width="{W-2}" height="{H-2}" rx="15" fill="none" stroke="{FRAME_BD}" stroke-width="1.5"/>
  <text x="32" y="28" fill="{COBALT}" font-family="{MONO}" font-size="10.5" font-weight="700" letter-spacing="1.0">VERIFIED BENCHMARKS &amp; LIVE MELLIN-GLU QUADRATURE</text>
  <text x="32" y="54" fill="{INK}" font-family="{SANS}" font-size="22" font-weight="700">Accuracy, Memory Footprint &amp; Scale Invariance</text>
  <text x="{W-32}" y="52" fill="{MUTED}" font-family="{MONO}" font-size="11" text-anchor="end">NVIDIA A100-80GB  ·  Apple Silicon MPS  ·  arXiv:2611.26450</text>
  {p1}
  {p2}
  {"".join(p3_lines)}
</svg>
"""
    (ASSETS / "benchmark_datasheet.svg").write_text(svg, encoding="utf-8")
    (DOCS_ASSETS / "benchmark_datasheet.svg").write_text(svg, encoding="utf-8")
    print(f"[OK] benchmark_datasheet.svg: {len(svg) / 1024:.1f} KB")


def main() -> None:
    trace = _load_real_trace()
    build_hero_demo_gif(trace)
    build_architecture_flow_gif()
    build_guards_gif(trace)
    build_benchmark_gif()
    build_three_primitives_svg()
    build_blueprint_svg()
    build_benchmark_svg()


if __name__ == "__main__":
    main()
