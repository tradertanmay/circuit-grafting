#!/usr/bin/env python3
"""Upload SHA-256-verified sparse patches and model card to Hugging Face Hub.

Creates or updates a model repository (private by default; pass `--public` for public).
Requires `hf auth login` or `HF_TOKEN` in the environment.

Example:
    python scripts/publish_hf_patches.py --repo-id tradertanmay/circuit-grafting-patches
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCH_DIR = REPO_ROOT / "patches"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_patches() -> None:
    manifest = json.loads((PATCH_DIR / "patch_manifest.json").read_text(encoding="utf-8"))
    for key, entry in manifest.items():
        p = PATCH_DIR / entry["patch_file"]
        assert p.exists(), f"Missing patch file: {p}"
        got = _sha256(p)
        assert got == entry["sha256"], f"SHA-256 mismatch for {key}: {got} != {entry['sha256']}"
        print(f"[OK] Verified {p.name} ({got[:16]}...)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload sparse patches to Hugging Face Hub.")
    parser.add_argument("--repo-id", default="tradertanmay/circuit-grafting-patches", help="Target HF Hub repo ID.")
    parser.add_argument(
        "--public",
        action="store_true",
        help="Set repository visibility to public (default: private).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Verify SHA-256 digests and print upload plan without uploading.")
    args = parser.parse_args()

    verify_patches()
    is_private = not args.public

    uploads = [
        (PATCH_DIR / "HF_MODEL_CARD.md", "README.md"),
        (PATCH_DIR / "patch_manifest.json", "patch_manifest.json"),
        (PATCH_DIR / "granite_4_2_3b_v2_patch.safetensors", "granite_4_2_3b_v2_patch.safetensors"),
        (PATCH_DIR / "qwen_3_5_4b_v2_patch.safetensors", "qwen_3_5_4b_v2_patch.safetensors"),
    ]

    print(f"\nTarget HF repo : {args.repo_id} (private={is_private})")
    for src, dst in uploads:
        print(f"  upload: {src.relative_to(REPO_ROOT)} -> {dst}")

    if args.dry_run:
        print("\n[DRY RUN] No files uploaded.")
        return 0

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    who = api.whoami()
    print(f"\nAuthenticated to HF Hub as: {who.get('name')}")
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=is_private, exist_ok=True)
    for src, dst in uploads:
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=dst,
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Upload {dst} (arXiv:2611.26450)",
        )
        print(f"[UPLOADED] {dst}")

    vis = "private" if is_private else "public"
    print(f"\nDone! https://huggingface.co/{args.repo_id} ({vis})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
