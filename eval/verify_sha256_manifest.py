#!/usr/bin/env python3
"""Verify SHA-256 digests of all frozen primitives and sparse patches published in arXiv:2611.26450 (Table 17)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_DIGESTS = {
    "src/primitives/mellin_primitives.py": "142215579efda6af106b0dd22f66422a4d2cde8b97c35893896b8a44ed4b547d",
    "src/primitives/qwen35_deltanet_shift.py": "185c5bea5ab0e48b35e40810f6bee418a2b8508d509f6a200a07e3be1fc7883d",
    "patches/granite_4_2_3b_v2_patch.safetensors": "21482b08bf0cc0a41fc1822b88c09f3b581b013294b51d31e6bf4c0821b83c20",
    "patches/qwen_3_5_4b_v2_patch.safetensors": "5dc4f8bc51d7b742ba833693b440cca9d92f4eb9c4484e9c2dd7f96a21de89df",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all() -> bool:
    manifest_path = REPO_ROOT / "patches" / "patch_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["granite_4_2_3b_v2"]["sha256"] == EXPECTED_DIGESTS["patches/granite_4_2_3b_v2_patch.safetensors"]
    assert manifest["qwen_3_5_4b_v2"]["sha256"] == EXPECTED_DIGESTS["patches/qwen_3_5_4b_v2_patch.safetensors"]

    ok = True
    for rel, expected in EXPECTED_DIGESTS.items():
        fpath = REPO_ROOT / rel
        if not fpath.exists():
            print(f"[MISSING] {rel}")
            ok = False
            continue
        actual = sha256_file(fpath)
        match = actual == expected
        status = "OK" if match else "MISMATCH"
        print(f"[{status}] {rel}\n         {actual}")
        if not match:
            print(f"   exp:  {expected}")
            ok = False
    return ok


def main() -> int:
    print("Verifying frozen arXiv:2611.26450 SHA-256 manifest...")
    if verify_all():
        print("\nAll 4 frozen primitive and sparse-patch digests match Table 17 exactly.")
        return 0
    print("\nSHA-256 verification FAILED.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
