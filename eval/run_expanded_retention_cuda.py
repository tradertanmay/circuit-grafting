#!/usr/bin/env python3
"""Standalone NVIDIA CUDA Runner for Pre-Registered Expanded Retention Stages (Tables 7 & 23).

Runs the exact same frozen prompts, splits, and scoring logic as
`run_expanded_composability_and_retention.py` on CUDA GPUs, producing
`.r1_cuda_retention_cache.json` ready to merge into the stage cache.
"""
import argparse
import gc
import gzip
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
_LOCAL_ONLY = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
for _cand in (
    str(THIS_DIR),
    str(REPO_ROOT / "patches"),
    str(THIS_DIR / "patches"),
    str(THIS_DIR / "frozen_patches"),
):
    if _cand not in sys.path and Path(_cand).exists():
        sys.path.insert(0, _cand)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from apply_frozen_patch import (
    load_grafted_granite_from_patch,
    load_grafted_qwen35_from_patch,
    load_qwen35_causal_lm_standalone,
)

DEVICE = "cuda" if torch.cuda.is_available() else "mps"


def _empty_cache() -> None:
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE == "mps":
        torch.mps.empty_cache()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _find_patch(fname: str) -> str:
    for d in (
        REPO_ROOT / "patches",
        THIS_DIR,
        THIS_DIR / "patches",
        THIS_DIR / "frozen_patches",
    ):
        p = d / fname
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"Could not find {fname} in {REPO_ROOT / 'patches'} or {THIS_DIR}")


GSM8K_3SHOT_PREFIX = (
    "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
    "How many clips did Natalia sell altogether in April and May?\n"
    "Answer: Natalia sold 48 / 2 = 24 clips in May. Altogether she sold 48 + 24 = 72 clips. #### 72\n\n"
    "Question: Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. "
    "How much did she earn?\n"
    "Answer: Weng earns 12 / 60 = 0.2 dollars per minute, so for 50 minutes she earned 0.2 * 50 = 10 dollars. #### 10\n\n"
    "Question: Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. "
    "Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. "
    "How much more money does Betty need to buy the wallet?\n"
    "Answer: Betty starts with 100 / 2 = 50 dollars, and her grandparents give 15 * 2 = 30 dollars. "
    "She still needs 100 - 50 - 15 - 30 = 5 dollars. #### 5\n\n"
)


def _extract_gsm8k_number(text: str) -> Optional[float]:
    clipped = text.split("\n\n", 1)[0]
    m_hash = re.search(r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)", clipped)
    if m_hash:
        return float(m_hash.group(1).replace(",", ""))
    nums = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", clipped)
    if nums:
        return float(nums[-1].replace(",", ""))
    return None


@torch.no_grad()
def _eval_mc_items(model: nn.Module, tok: Any, items: List[Dict], batch_size: int = 32) -> List[int]:
    tok.padding_side = "left"
    cand_id_cache: Dict[str, int] = {}
    for it in items:
        for cs in it["choice_strs"]:
            if cs not in cand_id_cache:
                ids = tok.encode(cs, add_special_tokens=False)
                assert len(ids) == 1, f"Expected single token for {cs!r}, got {ids}"
                cand_id_cache[cs] = ids[0]

    order = sorted(range(len(items)), key=lambda i: len(tok.encode(items[i]["prompt"], add_special_tokens=True)))
    hits = [0] * len(items)
    for st in range(0, len(order), batch_size):
        ch = order[st : st + batch_size]
        enc = tok([items[i]["prompt"] for i in ch], return_tensors="pt", padding=True).to(DEVICE)
        attn = enc["attention_mask"]
        pos_ids = (attn.long().cumsum(-1) - 1).clamp(min=0)
        logits = model(
            input_ids=enc["input_ids"],
            attention_mask=attn,
            position_ids=pos_ids,
            logits_to_keep=1,
            use_cache=False,
        ).logits[:, -1, :]
        for loc_i, orig_i in enumerate(ch):
            c_ids = [cand_id_cache[cs] for cs in items[orig_i]["choice_strs"]]
            pred = int(logits[loc_i, c_ids].argmax().item())
            hits[orig_i] = int(pred == items[orig_i]["gold"])
        if (st // batch_size) % 8 == 7:
            _empty_cache()
    return hits


_BUNDLE_CACHE: Optional[Dict[str, Any]] = None


def _get_bundle() -> Optional[Dict[str, Any]]:
    global _BUNDLE_CACHE
    if _BUNDLE_CACHE is not None:
        return _BUNDLE_CACHE
    for name in ("frozen_datasets.json.gz", ".frozen_datasets.json.gz"):
        bp = THIS_DIR / name
        if bp.exists():
            with gzip.open(bp, "rt", encoding="utf-8") as f:
                _BUNDLE_CACHE = json.load(f)
            return _BUNDLE_CACHE
    return None


def _build_expanded_mc_suites(tok: Any) -> Dict[str, List[Dict]]:
    b = _get_bundle()
    letters = "ABCDEFGHIJ"
    ds_arc = b["arc_c"] if b else load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items = []
    for r in ds_arc:
        lbls, txts = r["choices"]["label"], r["choices"]["text"]
        opts = "\n".join(f"{letters[i]}. {t}" for i, t in enumerate(txts))
        arc_items.append({
            "prompt": f"Question: {r['question']}\n{opts}\nAnswer:",
            "gold": lbls.index(r["answerKey"]),
            "choice_strs": [f" {letters[i]}" for i in range(len(txts))],
        })
    assert len(arc_items) == 1172

    ds_mmlu = b["mmlu_pro_1000_2000"] if b else load_dataset("TIGER-Lab/MMLU-Pro", split="test[1000:2000]")
    mmlu_items = []
    for r in ds_mmlu:
        txts = r["options"][:10]
        opts = "\n".join(f"{letters[i]}. {t}" for i, t in enumerate(txts))
        mmlu_items.append({
            "prompt": f"Category: {r['category']}\nQuestion: {r['question']}\n{opts}\nAnswer:",
            "gold": int(r["answer_index"]),
            "choice_strs": [f" {letters[i]}" for i in range(len(txts))],
        })
    assert len(mmlu_items) == 1000

    ds_lqa = b["logiqa"] if b else load_dataset("dmayhem93/agieval-logiqa-en", split="test")
    lqa_items = [
        {"prompt": r["query"], "gold": int(r["gold"][0]), "choice_strs": [" A", " B", " C", " D"]}
        for r in ds_lqa
    ]
    assert len(lqa_items) == 651

    ds_pm_eval = b["pm_eval"] if b else load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train[500:750]")
    ds_pm_dist = b["pm_dist"] if b else load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train[750:1000]")
    dist_pool = [
        f"Background Study {j + 1}: " + " ".join(r["context"]["contexts"]).strip()
        for j, r in enumerate(ds_pm_dist)
    ]
    pm_map = {"yes": 0, "no": 1, "maybe": 2}
    pm_items = []
    for i, r in enumerate(ds_pm_eval):
        target_block = "Target Clinical Study: " + " ".join(r["context"]["contexts"]).strip()
        distractors = [dist_pool[(i * 9 + k) % len(dist_pool)] for k in range(8)]
        extra_k = 8
        while len(tok.encode("\n\n".join(distractors + [target_block]), add_special_tokens=True)) < 2080 and extra_k < 14:
            distractors.append(dist_pool[(i * 9 + extra_k) % len(dist_pool)])
            extra_k += 1
        depth_frac = (i % 5) * 0.25
        ins_pos = int(round(depth_frac * len(distractors)))
        blocks = distractors[:ins_pos] + [target_block] + distractors[ins_pos:]
        ctx_long = "\n\n".join(blocks)
        prompt = (
            "Read the following biomedical research abstracts carefully and answer the clinical question.\n\n"
            f"{ctx_long}\n\n"
            f"Question: {r['question']}\n"
            "Answer (yes, no, or maybe):"
        )
        pm_items.append({
            "prompt": prompt,
            "gold": pm_map[r["final_decision"]],
            "choice_strs": [" yes", " no", " maybe"],
            "depth_pct": int(round(depth_frac * 100)),
        })
    assert len(pm_items) == 250
    return {
        "arc_challenge_full_test_1172": arc_items,
        "mmlu_pro_heldout_1000": mmlu_items,
        "agieval_logiqa_full_test_651": lqa_items,
        "pubmedqa_long_context_2500tok": pm_items,
    }


@torch.no_grad()
def _eval_swebench_2048_nll(model: nn.Module, tok: Any, batch_size: int = 4) -> Dict[str, Any]:
    b = _get_bundle()
    ds_swe = b["swebench_lite"] if b else load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    seqs = []
    for r in ds_swe:
        txt = "\n\n".join(filter(None, [r["problem_statement"], r["hints_text"], r["patch"], r["test_patch"]]))
        ids = tok.encode(txt, add_special_tokens=True)
        if len(ids) >= 2048:
            seqs.append(ids[:2048])
            if len(seqs) == 60:
                break
    assert len(seqs) == 60

    doc_nlls: List[float] = []
    tok_weights: List[int] = []
    for st in range(0, len(seqs), batch_size):
        ch = seqs[st : st + batch_size]
        inp = torch.tensor(ch, dtype=torch.long, device=DEVICE)
        logits = model(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
        targets = inp[:, 1:]
        loss_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
        loss_tok = loss_tok.view(len(ch), -1)
        for i in range(len(ch)):
            doc_nlls.append(float(loss_tok[i].mean().item()))
            tok_weights.append(int(targets.shape[1]))
        _empty_cache()
    return {"doc_nlls": doc_nlls, "tok_weights": tok_weights}


@torch.no_grad()
def _eval_gsm8k_full_1319(model: nn.Module, tok: Any, batch_size: int, cache_path: Path, stage_name: str) -> List[int]:
    tok.padding_side = "left"
    b = _get_bundle()
    ds = b["gsm8k"] if b else load_dataset("openai/gsm8k", "main", split="test")
    assert len(ds) == 1319
    prompts = [f"{GSM8K_3SHOT_PREFIX}Question: {row['question']}\nAnswer:" for row in ds]
    golds = []
    for row in ds:
        m = re.search(r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)", row["answer"])
        assert m
        golds.append(float(m.group(1).replace(",", "")))

    order = sorted(range(len(prompts)), key=lambda i: len(tok.encode(prompts[i], add_special_tokens=True)))
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    part_key = f"_gsm8k_partial_{stage_name}"
    saved_part = cache.get(part_key, {})
    start_st = int(saved_part.get("next_st", 0))
    hits: List[int] = list(saved_part.get("hits", [0] * len(prompts)))
    t0 = time.time()
    for st in range(start_st, len(order), batch_size):
        ch = order[st : st + batch_size]
        enc = tok([prompts[i] for i in ch], return_tensors="pt", padding=True).to(DEVICE)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=110,
            do_sample=False,
            stop_strings=["\n\n"],
            tokenizer=tok,
            pad_token_id=tok.pad_token_id,
        )
        for loc_i, orig_i in enumerate(ch):
            txt = tok.decode(gen[loc_i, in_len:], skip_special_tokens=True)
            pred = _extract_gsm8k_number(txt)
            hits[orig_i] = int(pred is not None and abs(pred - golds[orig_i]) < 1e-4)
        del enc, gen
        if (st // batch_size) % 5 == 4:
            _empty_cache()
            c_now = json.loads(cache_path.read_text()) if cache_path.exists() else {}
            c_now[part_key] = {"next_st": st + batch_size, "hits": hits}
            tmp = str(cache_path) + ".tmp"
            Path(tmp).write_text(json.dumps(c_now))
            os.replace(tmp, cache_path)
        if (st // batch_size) % 8 == 0:
            done = min(len(order), st + batch_size)
            print(f"    [GSM8K progress] {done}/{len(order)} ({time.time() - t0:.1f}s)", flush=True)
    return hits


@torch.no_grad()
def run_stage(stage_name: str, cache_path: Path) -> None:
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    sub = cache.get(stage_name, {})
    if sub.get("_completed") is True:
        print(f"[SKIP COMPLETED] {stage_name}", flush=True)
        return

    def _save(s: Dict[str, Any]) -> None:
        c = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        c[stage_name] = s
        tmp = str(cache_path) + ".tmp"
        Path(tmp).write_text(json.dumps(c))
        os.replace(tmp, cache_path)

    is_graft = stage_name.endswith("_graft")
    if stage_name.startswith("ret_granite"):
        mid = "ibm-granite/granite-4.2-3b"
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=_LOCAL_ONLY)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        gsm_bs = (24 if is_graft else 32) if DEVICE == "cuda" else 8
        if stage_name == "ret_granite_base":
            model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, local_files_only=_LOCAL_ONLY).to(DEVICE).eval()
        else:
            patch_p = _find_patch("granite_4_2_3b_v2_patch.safetensors")
            assert _sha256(Path(patch_p)) == "21482b08bf0cc0a41fc1822b88c09f3b581b013294b51d31e6bf4c0821b83c20"
            model, _ = load_grafted_granite_from_patch(patch_p, model_id=mid, dtype=torch.bfloat16, device=DEVICE)
    else:
        mid = "Qwen/Qwen3.5-4B"
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=_LOCAL_ONLY)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        gsm_bs = (24 if is_graft else 32) if DEVICE == "cuda" else 8
        if stage_name == "ret_qwen_base":
            model = load_qwen35_causal_lm_standalone(mid, dtype=torch.bfloat16, device=DEVICE)
        else:
            patch_p = _find_patch("qwen_3_5_4b_v2_patch.safetensors")
            assert _sha256(Path(patch_p)) == "5dc4f8bc51d7b742ba833693b440cca9d92f4eb9c4484e9c2dd7f96a21de89df"
            model, _ = load_grafted_qwen35_from_patch(patch_p, model_id=mid, dtype=torch.bfloat16, device=DEVICE)

    mc_suites = _build_expanded_mc_suites(tok)
    if "pubmedqa_tok_len_summary" not in sub:
        pm_lens = [len(tok.encode(x["prompt"], add_special_tokens=True)) for x in mc_suites["pubmedqa_long_context_2500tok"]]
        sub["pubmedqa_tok_len_summary"] = {
            "min_tokens": min(pm_lens),
            "median_tokens": int(sorted(pm_lens)[len(pm_lens) // 2]),
            "max_tokens": max(pm_lens),
        }

    for b_key, b_items in mc_suites.items():
        if b_key not in sub:
            t_b = time.time()
            bs_mc = ((6 if is_graft else 8) if DEVICE == "cuda" else 2) if "long_context" in b_key else (32 if DEVICE == "cuda" else 12)
            sub[b_key] = _eval_mc_items(model, tok, b_items, batch_size=bs_mc)
            _save(sub)
            acc = 100.0 * sum(sub[b_key]) / len(sub[b_key])
            print(f"  [{stage_name}] {b_key}: {acc:.2f}% ({time.time() - t_b:.1f}s)", flush=True)
            _empty_cache()

    if "swebench_long_2048tok_nll" not in sub:
        t_b = time.time()
        sub["swebench_long_2048tok_nll"] = _eval_swebench_2048_nll(model, tok, batch_size=((4 if not is_graft else 2) if DEVICE == "cuda" else 2))
        _save(sub)
        mean_nll = float(np.mean(sub["swebench_long_2048tok_nll"]["doc_nlls"]))
        print(f"  [{stage_name}] swebench_long_2048tok_nll: mean_nll={mean_nll:.5f} ({time.time() - t_b:.1f}s)", flush=True)
        _empty_cache()

    if "gsm8k_full_test_1319" not in sub:
        t_b = time.time()
        sub["gsm8k_full_test_1319"] = _eval_gsm8k_full_1319(model, tok, batch_size=gsm_bs, cache_path=cache_path, stage_name=stage_name)
        _save(sub)
        acc = 100.0 * sum(sub["gsm8k_full_test_1319"]) / len(sub["gsm8k_full_test_1319"])
        print(f"  [{stage_name}] gsm8k_full_test_1319: {acc:.2f}% ({time.time() - t_b:.1f}s)", flush=True)

    sub["_completed"] = True
    _save(sub)
    del model
    _empty_cache()


def main() -> None:
    import subprocess
    p = argparse.ArgumentParser()
    p.add_argument("--stages", nargs="+", default=["ret_granite_graft", "ret_qwen_base", "ret_qwen_graft"])
    p.add_argument("--single-stage", default="")
    p.add_argument("--cache-file", default=str(THIS_DIR / ".r1_cuda_retention_cache.json"))
    args = p.parse_args()
    cache_path = Path(args.cache_file)
    if args.single_stage:
        print(f"\n=== CUDA STAGE: {args.single_stage} on {DEVICE} ===", flush=True)
        t0 = time.time()
        run_stage(args.single_stage, cache_path)
        print(f"=== FINISHED {args.single_stage} in {time.time() - t0:.1f}s ===", flush=True)
        return
    for st in args.stages:
        subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--single-stage", st, "--cache-file", str(cache_path)], check=True)


if __name__ == "__main__":
    main()
