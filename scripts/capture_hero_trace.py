#!/usr/bin/env python3
"""Capture reproducible per-step IBM Granite 4.2 3B SparseSidecar traces.

Runs unmodified `ibm-granite/granite-4.2-3b` (BF16) alongside the SHA-256-verified
frozen `SparseSidecarGranite(..., sidecar_fp32=True)` patch and records real
per-step tokens plus exact circuit readout deltas `max |Δz_circ|` from
`forward_logits(..., return_circuit_delta=True)` into `assets/real_granite_trace.json`.

Captured cases:
  1. `inline_prose_6d`    : 6-digit inline prose (`482913 + 194827 = `) comparing
                            Base Granite (`672640`) vs. Grafted (`677740` + prose
                            continuation at `0.0000`).
  2. `bare_prompt_carry`  : Bare `"999999 + 1 = "` under standard greedy decode
                            and `--stop-on-disengage` (`1000000`).
  3. `ood_currency_guard` : Currency guard (`Price check: $125 + $340 = `)
                            at `max |Δz_circ| == 0.0`.
  4. `ood_mul_ovf_guard`  : Multiplication overflow guard (`1000 * 1000 = `,
                            `deg(A)+deg(B) = 3+3 >= 6`) at `max |Δz_circ| == 0.0`.

Usage:
    python scripts/capture_hero_trace.py --device mps
    python scripts/generate_readme_visuals.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(REPO / "src" / "sidecar") not in sys.path:
    sys.path.insert(0, str(REPO / "src" / "sidecar"))

from sparse_sidecar_runtime import SparseSidecarGranite  # noqa: E402

ACTIVE_THRESHOLD = 0.5
DEFAULT_OUT = REPO / "assets" / "real_granite_trace.json"
DEFAULT_PATCHES_DIR = REPO / "patches"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pick_device(req: str) -> str:
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def greedy_decode_base(
    base_model: torch.nn.Module,
    tok: Any,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    ids = input_ids.clone()
    eos_id = tok.eos_token_id
    steps: List[Dict[str, Any]] = []
    for _ in range(max_new_tokens):
        logits = base_model(input_ids=ids, use_cache=False).logits[:, -1, :]
        nxt = logits.argmax(dim=-1, keepdim=True)
        tid = int(nxt.item())
        steps.append({"token": tok.decode([tid]), "token_id": tid})
        ids = torch.cat([ids, nxt], dim=1)
        if eos_id is not None and tid == eos_id:
            break
    out_text = tok.decode(ids[0, input_ids.shape[1] :], skip_special_tokens=True)
    return out_text, steps


def extract_circuit_output(tok: Any, steps: List[Dict[str, Any]], threshold: float = ACTIVE_THRESHOLD) -> str:
    active_ids: List[int] = []
    started = False
    for st in steps:
        if float(st["dz_circ"]) > threshold:
            started = True
            active_ids.append(int(st["token_id"]))
        elif started:
            break
    return tok.decode(active_ids, skip_special_tokens=True).strip()


@torch.no_grad()
def capture_case(
    base_model: torch.nn.Module,
    sidecar: SparseSidecarGranite,
    tok: Any,
    *,
    case_id: str,
    category: str,
    title: str,
    prompt: str,
    expected: Optional[str],
    max_new_tokens: int,
    capture_stop_on_disengage: bool,
    device: str,
) -> Dict[str, Any]:
    input_ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    prompt_len = input_ids.shape[1]

    # 1. Unmodified base model greedy decode
    base_out, base_steps = greedy_decode_base(base_model, tok, input_ids, max_new_tokens=max_new_tokens)

    # 2. SparseSidecar greedy decode with per-step readout delta
    raw_ids, raw_deltas = sidecar.generate_greedy(
        input_ids,
        max_new_tokens=max_new_tokens,
        eos_token_id=tok.eos_token_id,
        stop_on_circuit_disengage=False,
    )
    new_raw_ids = raw_ids[0, prompt_len:].tolist()
    steps: List[Dict[str, Any]] = []
    for tid, dz in zip(new_raw_ids, raw_deltas):
        dz_f = float(dz)
        steps.append(
            {
                "token": tok.decode([int(tid)]),
                "token_id": int(tid),
                "dz_circ": 0.0 if dz_f == 0.0 else round(dz_f, 4),
                "active": bool(dz_f > ACTIVE_THRESHOLD),
            }
        )

    grafted_out = tok.decode(new_raw_ids, skip_special_tokens=True)
    circuit_out = extract_circuit_output(tok, steps)
    max_dz = max((float(d) for d in raw_deltas), default=0.0)

    record: Dict[str, Any] = {
        "id": case_id,
        "category": category,
        "title": title,
        "prompt": prompt,
        "expected": expected,
        "base_output": base_out,
        "base_steps": base_steps,
        "grafted_output": grafted_out,
        "circuit_output": circuit_out,
        "max_dz_circ": 0.0 if max_dz == 0.0 else round(max_dz, 4),
        "steps": steps,
    }

    # 3. Optional runtime disengagement-stopped mode (stop_on_circuit_disengage=True)
    if capture_stop_on_disengage:
        stop_ids, stop_deltas = sidecar.generate_greedy(
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=tok.eos_token_id,
            stop_on_circuit_disengage=True,
        )
        new_stop_ids = stop_ids[0, prompt_len:].tolist()
        stop_steps = [
            {
                "token": tok.decode([int(tid)]),
                "token_id": int(tid),
                "dz_circ": 0.0 if float(dz) == 0.0 else round(float(dz), 4),
                "active": bool(float(dz) > ACTIVE_THRESHOLD),
            }
            for tid, dz in zip(new_stop_ids, stop_deltas)
        ]
        # Verify exact 0.0 disengagement delta on the stopped sequence itself
        _, disengage_dz = sidecar.forward_logits(stop_ids, logits_to_keep=1, return_circuit_delta=True)
        record["stop_on_disengage"] = {
            "output": tok.decode(new_stop_ids, skip_special_tokens=True),
            "disengage_step_dz_circ": 0.0 if float(disengage_dz) == 0.0 else round(float(disengage_dz), 4),
            "steps": stop_steps,
        }

    return record


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Capture reproducible real Granite 4.2 3B SparseSidecar FP32 traces into JSON."
    )
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--patches-dir", type=Path, default=DEFAULT_PATCHES_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading ibm-granite/granite-4.2-3b from Hugging Face Hub if not cached locally.",
    )
    args = parser.parse_args()

    if not args.allow_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    local_only = not args.allow_download

    manifest = json.loads((args.patches_dir / "patch_manifest.json").read_text(encoding="utf-8"))
    entry = manifest["granite_4_2_3b_v2"]
    patch_path = args.patches_dir / Path(entry["patch_file"]).name
    digest = sha256_file(patch_path)
    assert digest == entry["sha256"], f"SHA-256 mismatch on {patch_path}: {digest}"
    assert patch_path.stat().st_size == entry["bytes"], f"Byte-size mismatch on {patch_path}"

    device = pick_device(args.device)
    model_id = entry["base_model_id"]
    print(f"[capture_hero_trace] Verified {patch_path.name} (SHA-256={digest[:16]}...)")
    print(f"[capture_hero_trace] Loading {model_id} + SparseSidecarGranite(sidecar_fp32=True) on {device}...")

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, local_files_only=local_only
    ).to(device).eval()
    sidecar = SparseSidecarGranite(
        base_model, str(patch_path), sidecar_fp32=True, device=device, dtype=torch.bfloat16
    )

    case_specs = [
        dict(
            case_id="inline_prose_6d",
            category="inline_prose",
            title="6-Digit Inline Prose (Base LM Fails vs. Grafted Exact + Clean NL Resumption)",
            prompt="Warehouse audit: Combining both regional offices gives 482913 + 194827 = ",
            expected=str(482913 + 194827),
            max_new_tokens=8,
            capture_stop_on_disengage=True,
        ),
        dict(
            case_id="bare_prompt_carry",
            category="bare_prompt",
            title="Bare Prompt Carry (Greedy vs. Disengagement Stop)",
            prompt="999999 + 1 = ",
            expected=str(999999 + 1),
            max_new_tokens=10,
            capture_stop_on_disengage=True,
        ),
        dict(
            case_id="ood_currency_guard",
            category="ood_abstention",
            title="OOD Currency Guard ($) — Exact 0.0000 Circuit Silence",
            prompt="Price check: $125 + $340 = ",
            expected=None,
            max_new_tokens=6,
            capture_stop_on_disengage=False,
        ),
        dict(
            case_id="ood_mul_ovf_guard",
            category="ood_abstention",
            title="MUL_OVF Guard (deg(A)+deg(B)=3+3 >= 6) — Exact 0.0000 Circuit Silence",
            prompt="1000 * 1000 = ",
            expected=None,
            max_new_tokens=8,
            capture_stop_on_disengage=False,
        ),
    ]

    cases: List[Dict[str, Any]] = []
    for spec in case_specs:
        rec = capture_case(base_model, sidecar, tok, device=device, **spec)
        cases.append(rec)
        print(f"\n  [{rec['id']}] {rec['prompt']!r}")
        print(f"    Base LM : {rec['base_output']!r}")
        print(f"    Grafted : {rec['grafted_output']!r}  (Circuit-Out={rec['circuit_output']!r}, max|Δz|={rec['max_dz_circ']})")
        if "stop_on_disengage" in rec:
            sd = rec["stop_on_disengage"]
            print(f"    StopDis : {sd['output']!r}  (disengage step dz_circ={sd['disengage_step_dz_circ']})")

    # Verify captured outputs and exact 0.0 disengagement / abstention deltas
    c_prose = cases[0]
    assert c_prose["circuit_output"] == c_prose["expected"], f"Case 1 circuit mismatch: {c_prose}"
    assert not c_prose["base_output"].lstrip().startswith(c_prose["expected"]), (
        f"Case 1 base LM unexpectedly solved prompt: {c_prose['base_output']!r}"
    )
    assert any((not s["active"]) and s["dz_circ"] == 0.0 for s in c_prose["steps"]), (
        "Case 1 expected exact 0.0 post-disengagement NL continuation steps"
    )

    c_bare = cases[1]
    assert c_bare["circuit_output"] == c_bare["expected"], f"Case 2 circuit mismatch: {c_bare}"
    assert c_bare["stop_on_disengage"]["output"] == c_bare["expected"], f"Case 2 stop_on_disengage mismatch: {c_bare}"
    assert c_bare["stop_on_disengage"]["disengage_step_dz_circ"] == 0.0, "Case 2 disengagement step must be exact 0.0"
    inactive_bare = [s for s in c_bare["steps"] if not s["active"]]
    assert inactive_bare and all(s["dz_circ"] == 0.0 for s in inactive_bare), (
        "Case 2 post-disengagement continuation tokens must have exact dz_circ == 0.0"
    )

    for c_ood in cases[2:]:
        assert c_ood["max_dz_circ"] == 0.0, f"OOD abstention case {c_ood['id']} had nonzero dz_circ={c_ood['max_dz_circ']}"
        assert all(s["dz_circ"] == 0.0 and not s["active"] for s in c_ood["steps"])

    payload = {
        "schema_version": 2,
        "generator": "scripts/capture_hero_trace.py",
        "model": model_id,
        "patch": f"patches/{patch_path.name}",
        "patch_sha256": digest,
        "runtime": "SparseSidecarGranite (BF16 W_NL + FP32 W_circ)",
        "device": device,
        "active_threshold": ACTIVE_THRESHOLD,
        "cases": cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[OK] Wrote {args.out} ({args.out.stat().st_size:,} bytes, {len(cases)} verified cases)")


if __name__ == "__main__":
    main()
