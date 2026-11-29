"""Helpers for locating, verifying, and optionally downloading sparse circuit patches.

Resolves local or wheel-bundled patches by default, with optional Hugging Face Hub download
via `token` or `HF_TOKEN`.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

from huggingface_hub import hf_hub_download

DEFAULT_HF_REPO_ID = "tradertanmay/circuit-grafting-patches"

KNOWN_PATCHES = {
    "granite": {
        "filename": "granite_4_2_3b_v2_patch.safetensors",
        "base_model_id": "ibm-granite/granite-4.2-3b",
        "sha256": "21482b08bf0cc0a41fc1822b88c09f3b581b013294b51d31e6bf4c0821b83c20",
    },
    "qwen": {
        "filename": "qwen_3_5_4b_v2_patch.safetensors",
        "base_model_id": "Qwen/Qwen3.5-4B",
        "sha256": "5dc4f8bc51d7b742ba833693b440cca9d92f4eb9c4484e9c2dd7f96a21de89df",
    },
}


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_patch_path(
    model_key: str,
    local_patches_dir: Optional[Path | str] = None,
    hf_repo_id: str = DEFAULT_HF_REPO_ID,
    token: Optional[str] = None,
    verify_sha256: bool = True,
    allow_hf_download: bool = False,
) -> Path:
    """Resolve a frozen sparse patch from local dir, wheel-bundled `_patches/`, or repo `patches/`.

    The `.safetensors` patches ship inside the wheel (`circuit_grafting/_patches/`), so
    standard `pip install` works offline. Pass `allow_hf_download=True` (with `token` or
    `HF_TOKEN` if needed) to fetch from Hugging Face Hub instead.
    """
    if model_key not in KNOWN_PATCHES:
        raise ValueError(f"Unknown model_key={model_key!r}; expected one of {sorted(KNOWN_PATCHES)}")

    spec = KNOWN_PATCHES[model_key]
    fname = spec["filename"]

    candidates = []
    if local_patches_dir is not None:
        candidates.append(Path(local_patches_dir) / fname)
    # 1. Bundled inside installed wheel (`circuit_grafting/_patches/`)
    candidates.append(Path(__file__).resolve().parent / "_patches" / fname)
    # 2. Local git checkout (`<repo>/patches/`)
    candidates.append(Path(__file__).resolve().parents[2] / "patches" / fname)

    for cand in candidates:
        if cand.exists():
            if verify_sha256:
                got = sha256_file(cand)
                if got != spec["sha256"]:
                    raise ValueError(f"SHA-256 mismatch for {cand}: got {got}, expected {spec['sha256']}")
            return cand

    if not allow_hf_download:
        raise FileNotFoundError(
            f"Frozen patch {fname!r} not found in {[str(c) for c in candidates]}. "
            "Install from a wheel that bundles patches, pass `local_patches_dir=...`, "
            "or set `allow_hf_download=True`."
        )

    hf_token = token or os.environ.get("HF_TOKEN")
    downloaded = Path(
        hf_hub_download(
            repo_id=hf_repo_id,
            filename=fname,
            repo_type="model",
            token=hf_token,
        )
    )
    if verify_sha256:
        got = sha256_file(downloaded)
        if got != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for Hub file {downloaded}: got {got}, expected {spec['sha256']}")
    return downloaded
