"""Clean wheel packaging & submodule import tests for `circuit-grafting`."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

WHEEL_SUBMODULES = [
    "circuit_grafting",
    "circuit_grafting.primitives",
    "circuit_grafting.primitives.mellin_primitives",
    "circuit_grafting.primitives.qwen35_deltanet_shift",
    "circuit_grafting.sidecar",
    "circuit_grafting.sidecar.sparse_sidecar_runtime",
    "circuit_grafting.circuits",
    "circuit_grafting.circuits.arithmetic_auto",
    "circuit_grafting.circuits.arithmetic_auto.compiler_ir",
    "circuit_grafting.circuits.arithmetic_auto.declarative_arithmetic_compiler",
    "circuit_grafting.circuits.boolean",
    "circuit_grafting.circuits.boolean.declarative_boolean_compiler",
    "circuit_grafting.circuits.granite",
    "circuit_grafting.circuits.granite.granite_token_map",
    "circuit_grafting.circuits.granite.circuit_wires",
    "circuit_grafting.circuits.granite.circuit_alu",
    "circuit_grafting.circuits.granite.circuit_parser_out",
    "circuit_grafting.circuits.granite.compile_granite_alu",
    "circuit_grafting.circuits.granite.granite_v2_compiler",
    "circuit_grafting.circuits.qwen35",
    "circuit_grafting.circuits.qwen35.qwen35_wires",
    "circuit_grafting.circuits.qwen35.qwen35_parser",
    "circuit_grafting.circuits.qwen35.qwen35_alu_19l",
    "circuit_grafting.circuits.qwen35.qwen35_emitter",
    "circuit_grafting.circuits.qwen35.compile_qwen35_alu",
    "circuit_grafting.circuits.qwen35.qwen35_v2_compiler",
    "circuit_grafting.hub",
    "circuit_grafting.visualizer",
    "circuit_grafting.cli_inspector",
]


def _snapshot_build_artifacts() -> set[Path]:
    found: set[Path] = set()
    build_dir = REPO_ROOT / "build"
    if build_dir.exists():
        found.add(build_dir)
    for pattern in ("*.egg-info", "src/*.egg-info"):
        found.update(REPO_ROOT.glob(pattern))
    return found


def test_clean_wheel_layout_and_all_submodule_imports(tmp_path: Path):
    """Build a non-editable wheel, verify layout, unpack, and import every submodule from `/`."""
    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    unpack_dir = tmp_path / "site_packages"
    unpack_dir.mkdir()

    pre_existing = _snapshot_build_artifacts()
    try:
        build_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "--no-cache-dir",
                "--wheel-dir",
                str(wheel_dir),
                str(REPO_ROOT),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert build_proc.returncode == 0, (
            f"pip wheel failed (rc={build_proc.returncode}):\n"
            f"STDOUT:\n{build_proc.stdout}\nSTDERR:\n{build_proc.stderr}"
        )

        wheels = list(wheel_dir.glob("circuit_grafting-*.whl"))
        assert len(wheels) == 1, f"Expected exactly 1 wheel, found: {wheels}"
        whl_path = wheels[0]

        with zipfile.ZipFile(whl_path, "r") as zf:
            names = zf.namelist()
            top_levels = {n.split("/", 1)[0] for n in names}
            dist_infos = {t for t in top_levels if t.endswith(".dist-info")}
            assert len(dist_infos) == 1, f"Expected 1 .dist-info entry, got: {dist_infos}"
            assert top_levels == {"circuit_grafting"} | dist_infos, (
                f"Unexpected top-level wheel entries (leaked packages?): {sorted(top_levels)}"
            )
            for forbidden in ("primitives", "circuits", "sidecar", "patches", "_patches"):
                assert forbidden not in top_levels

            assert "circuit_grafting/_patches/granite_4_2_3b_v2_patch.safetensors" in names
            assert "circuit_grafting/_patches/qwen_3_5_4b_v2_patch.safetensors" in names
            zf.extractall(unpack_dir)
    finally:
        for artifact in _snapshot_build_artifacts() - pre_existing:
            if artifact.is_dir():
                shutil.rmtree(artifact, ignore_errors=True)
            elif artifact.exists():
                artifact.unlink(missing_ok=True)

    probe_code = """
import importlib
import json
import sys
from pathlib import Path

unpack_dir = Path(sys.argv[1]).resolve()
modules = json.loads(sys.argv[2])

for name in modules:
    mod = importlib.import_module(name)
    mod_file = getattr(mod, "__file__", None)
    assert mod_file is not None, f"{name} has no __file__"
    resolved = Path(mod_file).resolve()
    assert resolved.is_relative_to(unpack_dir), (
        f"{name} resolved outside unpacked wheel: {resolved} (expected under {unpack_dir})"
    )

# Verify no top-level namespace leakage into sys.modules
for leaked in (
    "mellin_primitives",
    "qwen35_deltanet_shift",
    "granite_token_map",
    "circuit_wires",
    "qwen35_wires",
    "primitives",
    "circuits",
    "sidecar",
):
    assert leaked not in sys.modules, f"Unexpected top-level module leaked into sys.modules: {leaked}"

# Verify wheel-bundled patch resolution & boolean spec smoke check
import circuit_grafting as cg
from circuit_grafting.circuits.boolean.declarative_boolean_compiler import eval_boolean_spec

for key in ("granite", "qwen"):
    p = cg.resolve_patch_path(key, verify_sha256=True)
    assert p.resolve().is_relative_to(unpack_dir), f"Patch {key} did not resolve inside wheel: {p}"

assert eval_boolean_spec(0, True, "OR", 0, False, "AND", 0, False) is True
assert eval_boolean_spec(0, False, "OR", 0, True, "AND", 0, True) is True
print("WHEEL_IMPORT_OK")
"""

    env = os.environ.copy()
    env["PYTHONPATH"] = str(unpack_dir)
    env["HF_HUB_OFFLINE"] = "1"
    env.pop("PYTHONSTARTUP", None)

    proc = subprocess.run(
        [sys.executable, "-c", probe_code, str(unpack_dir), json.dumps(WHEEL_SUBMODULES)],
        cwd="/",
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Clean wheel import subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "WHEEL_IMPORT_OK" in proc.stdout


def test_repo_checkout_direct_imports_preserved():
    """Verify repo-checkout fallback imports remain intact under PYTHONPATH=src."""
    probe_code = """
import importlib

for name in (
    "circuits.boolean.declarative_boolean_compiler",
    "circuits.granite.granite_token_map",
    "circuits.granite.circuit_wires",
    "circuits.granite.circuit_alu",
    "circuits.granite.circuit_parser_out",
    "circuits.granite.compile_granite_alu",
    "circuits.granite.granite_v2_compiler",
    "circuits.qwen35.qwen35_wires",
    "circuits.qwen35.qwen35_parser",
    "circuits.qwen35.qwen35_alu_19l",
    "circuits.qwen35.qwen35_emitter",
    "circuits.qwen35.compile_qwen35_alu",
    "circuits.qwen35.qwen35_v2_compiler",
):
    importlib.import_module(name)
print("CHECKOUT_IMPORT_OK")
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["HF_HUB_OFFLINE"] = "1"

    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Repo checkout import subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "CHECKOUT_IMPORT_OK" in proc.stdout
