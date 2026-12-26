#!/usr/bin/env python3
"""One-command human verification harness for QuickMAFFS v1.1.0 (18/18 checks, strict zero-SciPy).

Executes:
  1. Native C99/C++20 OpenMP build & symbol-load check (`make -C native all`, or
     wheel-bundled `_native` verification under `--skip-build`, verifying all 16
     shared libraries and required C-ABI symbols).
  2. All 16 standalone Method Receipt parity verifiers (`verify_receipt_01..16_*.py`)
     in strict `scipy`-blocked subprocesses (`sys.modules["scipy"] = None`,
     `-W error::RuntimeWarning`, `PYTHONPATH` unset, executed outside the repo root).
  3. Core 21-gate mathematical suite (`python -m quickmaffs verify`) under strict
     `sys.modules["scipy"] = None` with dual content+run SHA-256 seal validation.

Pass ``--require-r`` or set ``QUICKMAFFS_REQUIRE_R=1`` to fail closed unless live
Base-R replay verification succeeds (``r_verified=True``). Zero SciPy required in
this harness, in any Method Receipt verifier, or in ``quickmaffs verify``.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

sys.modules["scipy"] = None  # Strict zero-SciPy enforcement in harness itself

REPO_ROOT = Path(__file__).resolve().parents[1]


_NATIVE_EXT = ".dylib" if sys.platform == "darwin" else (".dll" if sys.platform == "win32" else ".so")


def _has_intree_native_libs() -> bool:
    return (REPO_ROOT / "native" / f"libquickmaffs_core{_NATIVE_EXT}").is_file()


def _ensure_import_path() -> None:
    """Prefer installed wheel when native/ is clean; prefer in-tree when native/ is built."""
    if _has_intree_native_libs() or importlib.util.find_spec("quickmaffs") is None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))


_ensure_import_path()

from quickmaffs._native_loader import (
    NATIVE_LIBRARY_ENV_VARS,
    NATIVE_LIBRARY_SPECS,
)

NATIVE_LIBS: tuple[str, ...] = tuple(f"{name}{_NATIVE_EXT}" for name, _, _ in NATIVE_LIBRARY_SPECS)

RECEIPT_SCRIPTS: tuple[tuple[str, str], ...] = (
    ("receipt_01_exact", "audits/verify_receipt_01_exact.py"),
    ("receipt_02_proteomics", "audits/verify_receipt_02_proteomics.py"),
    ("receipt_03_splicing", "audits/verify_receipt_03_splicing.py"),
    ("receipt_04_survival", "audits/verify_receipt_04_survival.py"),
    ("receipt_05_spatial", "audits/verify_receipt_05_spatial.py"),
    ("receipt_06_crossmodal", "audits/verify_receipt_06_crossmodal.py"),
    ("receipt_07_spatial_lr", "audits/verify_receipt_07_spatial_lr.py"),
    ("receipt_08_perturb_causal", "audits/verify_receipt_08_perturb_causal.py"),
    ("receipt_09_spatial_v5", "audits/verify_receipt_09_spatial_v5.py"),
    ("receipt_10_multiome_v5", "audits/verify_receipt_10_multiome_v5.py"),
    ("receipt_11_finegray_v5", "audits/verify_receipt_11_finegray_v5.py"),
    ("receipt_12_streaming_v5", "audits/verify_receipt_12_streaming_v5.py"),
    ("receipt_13_manifold_v11", "audits/verify_receipt_13_manifold_v11.py"),
    ("receipt_14_orthomulti_v11", "audits/verify_receipt_14_orthomulti_v11.py"),
    ("receipt_15_confounding_v11", "audits/verify_receipt_15_confounding_v11.py"),
    ("receipt_16_overlap_v11", "audits/verify_receipt_16_overlap_v11.py"),
)

_R_REQUIRED_RECEIPT_MARKERS: dict[str, str] = {
    "receipt_10_multiome_v5": "ALL_RECEIPT_10_MULTIOME_V5_VERIFIED (r_verified=True)",
    "receipt_13_manifold_v11": "ALL_RECEIPT_13_MANIFOLD_V11_VERIFIED (r_verified=True)",
    "receipt_14_orthomulti_v11": "ALL_RECEIPT_14_ORTHOMULTI_V11_VERIFIED (r_verified=True)",
    "receipt_15_confounding_v11": "ALL_RECEIPT_15_CONFOUNDING_V11_VERIFIED (r_verified=True)",
    "receipt_16_overlap_v11": "ALL_RECEIPT_16_OVERLAP_V11_VERIFIED (r_verified=True)",
}

_STRIP_ENV_KEYS: tuple[str, ...] = (
    "PYTHONOPTIMIZE",
    "QUICKMAFFS_NATIVE_DIR",
    *NATIVE_LIBRARY_ENV_VARS.values(),
)


def _clean_child_env(*, pythonpath: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for k in _STRIP_ENV_KEYS:
        env.pop(k, None)
    if pythonpath is None:
        env.pop("PYTHONPATH", None)
    else:
        env["PYTHONPATH"] = pythonpath
    return env


def _sha256_prefix(path: Path, n_chars: int = 12) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:n_chars]


def _is_require_r_env() -> bool:
    return os.environ.get("QUICKMAFFS_REQUIRE_R", "").strip().lower() in ("1", "true", "yes")


def check_native_build(*, rebuild: bool = False, skip_build: bool = False) -> dict[str, Any]:
    """Check `make -C native all` (or bundled wheel libs under `--skip-build`) for all 16 native libraries."""
    t0 = time.perf_counter()
    native_dir = REPO_ROOT / "native"
    cmd_results: list[dict[str, Any]] = []
    build_ok = True
    error_detail = ""

    if not skip_build:
        targets = ["clean", "all"] if rebuild else ["all"]
        for tgt in targets:
            try:
                proc = subprocess.run(
                    ["make", "--no-print-directory", "-C", str(native_dir), tgt],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=300,
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                cmd_results.append(
                    {
                        "target": tgt,
                        "returncode": -1,
                        "stdout_tail": [],
                        "stderr_tail": [str(exc)],
                    }
                )
                build_ok = False
                error_detail = f"make -C native {tgt} failed: {exc}"
                break
            cmd_results.append(
                {
                    "target": tgt,
                    "returncode": int(proc.returncode),
                    "stdout_tail": proc.stdout.strip().splitlines()[-3:] if proc.stdout.strip() else [],
                    "stderr_tail": proc.stderr.strip().splitlines()[-5:] if proc.stderr.strip() else [],
                }
            )
            if proc.returncode != 0:
                build_ok = False
                error_detail = f"make -C native {tgt} exited with code {proc.returncode}"
                break

    import ctypes
    from quickmaffs._native_loader import find_native_library

    libs_info: dict[str, dict[str, Any]] = {}
    missing_libs: list[str] = []
    broken_libs: list[str] = []
    for base_name, _, req_symbols in NATIVE_LIBRARY_SPECS:
        lib_name = f"{base_name}{_NATIVE_EXT}"
        lib_path: Path | None = native_dir / lib_name
        if not (lib_path.is_file() and lib_path.stat().st_size > 0):
            if skip_build:
                found = find_native_library(lib_name, verify_load=False)
                lib_path = found if (found is not None and found.is_file() and found.stat().st_size > 0) else None
            else:
                lib_path = None
        if lib_path is not None:
            loaded = False
            missing_syms: list[str] = []
            load_err: str | None = None
            try:
                cdll = ctypes.CDLL(str(lib_path))
                loaded = True
                missing_syms = [s for s in req_symbols if not hasattr(cdll, s)]
                if missing_syms:
                    load_err = f"missing symbols: {', '.join(missing_syms)}"
                    broken_libs.append(f"{lib_name} ({load_err})")
            except OSError as exc:
                load_err = str(exc)
                broken_libs.append(f"{lib_name} ({load_err})")
            libs_info[lib_name] = {
                "present": True,
                "loaded": loaded,
                "symbols_ok": loaded and not missing_syms,
                "error": load_err,
                "path": str(lib_path),
                "size_bytes": int(lib_path.stat().st_size),
                "sha256_12": _sha256_prefix(lib_path),
            }
        else:
            libs_info[lib_name] = {
                "present": False,
                "loaded": False,
                "symbols_ok": False,
                "error": "binary file not found",
                "path": None,
                "size_bytes": 0,
                "sha256_12": None,
            }
            missing_libs.append(lib_name)

    if missing_libs:
        build_ok = False
        error_detail = (error_detail + "; " if error_detail else "") + f"missing libs: {', '.join(missing_libs)}"
    if broken_libs:
        build_ok = False
        error_detail = (error_detail + "; " if error_detail else "") + f"unloadable/symbol errors: {', '.join(broken_libs)}"

    n_ok = sum(1 for info in libs_info.values() if info["present"] and info["loaded"] and info["symbols_ok"])
    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "name": f"native_build_{len(NATIVE_LIBS)}_libs",
        "passed": build_ok,
        "elapsed_sec": elapsed,
        "skipped_build": bool(skip_build),
        "rebuilt": bool(rebuild),
        "libs_present": n_ok,
        "libs_total": len(NATIVE_LIBS),
        "libraries": libs_info,
        "commands": cmd_results,
        "detail": (
            f"{n_ok}/{len(NATIVE_LIBS)} native libs loaded & symbols verified"
            if build_ok
            else error_detail
        ),
    }


def run_receipt_script_v5(name: str, rel_path: str, *, require_r: bool = False) -> dict[str, Any]:
    """Run one Method Receipt script in a strict scipy-blocked, PYTHONPATH-free subprocess."""
    script_path = REPO_ROOT / rel_path
    t0 = time.perf_counter()
    if not script_path.is_file():
        return {
            "name": name,
            "script": rel_path,
            "passed": False,
            "returncode": -1,
            "elapsed_sec": 0.0,
            "scipy_blocked": True,
            "detail": f"missing script: {rel_path}",
            "stdout_tail": [],
            "stderr_tail": [],
        }

    env = _clean_child_env(pythonpath=None)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    if require_r:
        env["QUICKMAFFS_REQUIRE_R"] = "1"
    launcher = (
        "import runpy, sys; "
        "sys.modules['scipy'] = None; "
        "runpy.run_path(sys.argv[1], run_name='__main__')"
    )
    try:
        with tempfile.TemporaryDirectory(prefix="quickmaffs_receipt_run_") as tmpdir:
            proc = subprocess.run(
                [sys.executable, "-W", "error::RuntimeWarning", "-c", launcher, str(script_path)],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=480,
            )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {
            "name": name,
            "script": rel_path,
            "passed": False,
            "returncode": -1,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "scipy_blocked": True,
            "detail": f"subprocess error: {exc}"[:120],
            "stdout_tail": [],
            "stderr_tail": [str(exc)],
        }

    elapsed = round(time.perf_counter() - t0, 3)
    out_lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    err_lines = [ln for ln in proc.stderr.strip().splitlines() if ln.strip()]
    passed = proc.returncode == 0
    r_verified: bool | None = None
    expected_marker = _R_REQUIRED_RECEIPT_MARKERS.get(name)
    if expected_marker is not None:
        r_verified = proc.returncode == 0 and expected_marker in proc.stdout
        if require_r and not r_verified:
            passed = False

    if passed:
        detail = out_lines[-1][:96] if out_lines else "PASS"
    elif expected_marker is not None and require_r and proc.returncode == 0 and not r_verified:
        detail = f"QUICKMAFFS_REQUIRE_R=1 failed: {name} did not report r_verified=True"
    else:
        detail = (err_lines[-1] if err_lines else (out_lines[-1] if out_lines else f"exit {proc.returncode}"))[:120]

    rec: dict[str, Any] = {
        "name": name,
        "script": rel_path,
        "passed": passed,
        "returncode": int(proc.returncode),
        "elapsed_sec": elapsed,
        "scipy_blocked": True,
        "detail": detail,
        "stdout_tail": out_lines[-5:],
        "stderr_tail": err_lines[-5:],
    }
    if r_verified is not None:
        rec["r_verified"] = r_verified
    return rec


run_receipt_script = run_receipt_script_v5


def run_quickmaffs_verify_zero_scipy(*, expected_version: str) -> dict[str, Any]:
    """Run 21-gate `quickmaffs verify` under strict `sys.modules['scipy'] = None` and check dual seals."""
    t0 = time.perf_counter()
    use_intree = _has_intree_native_libs() or importlib.util.find_spec("quickmaffs") is None
    env = _clean_child_env(pythonpath=str(REPO_ROOT) if use_intree else None)
    launcher = (
        "import sys; "
        "sys.modules['scipy'] = None; "
        "from quickmaffs.cli import run_verify; "
        "_, rc = run_verify(out_path=sys.argv[1], quiet=True); "
        "assert sys.modules.get('scipy') is None; "
        "raise SystemExit(rc)"
    )

    try:
        with tempfile.TemporaryDirectory(prefix="quickmaffs_verify_") as tmpdir:
            out_json = Path(tmpdir) / "verify.json"
            proc = subprocess.run(
                [sys.executable, "-c", launcher, str(out_json)],
                cwd=str(REPO_ROOT) if use_intree else tmpdir,
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=480,
            )
            payload: dict[str, Any] = {}
            if out_json.is_file():
                try:
                    payload = json.loads(out_json.read_text(encoding="utf-8"))
                except Exception:
                    payload = {}
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {
            "name": "quickmaffs_verify_21gates",
            "passed": False,
            "returncode": -1,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "scipy_blocked": True,
            "quickmaffs_version": "",
            "gates_passed": 0,
            "gates_total": 0,
            "seal_sha256": "",
            "detail": f"subprocess error: {exc}"[:120],
        }

    elapsed = round(time.perf_counter() - t0, 3)
    gates_passed = int(payload.get("gates_passed", 0))
    gates_total = int(payload.get("gates_total", 0))
    ver = str(payload.get("quickmaffs_version", ""))
    seal = str(payload.get("seal_sha256", ""))
    content_seal = str(payload.get("content_seal_sha256", ""))
    run_seal = str(payload.get("run_seal_sha256", ""))
    from quickmaffs.cli import compute_content_seal, compute_run_seal

    is_hex64 = lambda s: len(s) == 64 and all(ch in "0123456789abcdef" for ch in s.lower())
    seal_valid = (
        bool(payload)
        and is_hex64(seal)
        and is_hex64(content_seal)
        and is_hex64(run_seal)
        and seal == content_seal
        and compute_content_seal(payload) == content_seal
        and compute_run_seal(payload) == run_seal
    )
    passed = (
        proc.returncode == 0
        and payload.get("status") == "PASS"
        and gates_total >= 21
        and gates_passed == gates_total
        and ver == expected_version
        and seal_valid
    )
    if passed:
        detail = f"{gates_passed}/{gates_total} gates PASS (v{ver}, zero-SciPy, seal={seal[:12]})"
    else:
        err_tail = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"exit {proc.returncode}"
        detail = f"FAIL ({gates_passed}/{gates_total} gates, v{ver}): {err_tail}"[:120]

    return {
        "name": "quickmaffs_verify_21gates",
        "passed": passed,
        "returncode": int(proc.returncode),
        "elapsed_sec": elapsed,
        "scipy_blocked": True,
        "quickmaffs_version": ver,
        "gates_passed": gates_passed,
        "gates_total": gates_total,
        "seal_sha256": seal,
        "content_seal_sha256": content_seal,
        "run_seal_sha256": run_seal,
        "detail": detail,
    }


def run_all(
    *,
    rebuild: bool = False,
    skip_build: bool = False,
    require_r: bool | None = None,
) -> dict[str, Any]:
    """Run all 18 QuickMAFFS verification checks (1 build + 16 receipts + 1 zero-SciPy verify)."""
    import quickmaffs

    req_r = _is_require_r_env() if require_r is None else bool(require_r)
    t0 = time.perf_counter()
    native_res = check_native_build(rebuild=rebuild, skip_build=skip_build)
    from concurrent.futures import ThreadPoolExecutor

    max_workers = min(2, max(1, (os.cpu_count() or 2) // 2))
    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(run_receipt_script_v5, name, rel, require_r=req_r)
                for name, rel in RECEIPT_SCRIPTS
            ]
            receipt_results = [f.result() for f in futs]
    else:
        receipt_results = [
            run_receipt_script_v5(name, rel, require_r=req_r) for name, rel in RECEIPT_SCRIPTS
        ]
    verify_res = run_quickmaffs_verify_zero_scipy(expected_version=str(quickmaffs.__version__))

    receipts_passed = sum(1 for r in receipt_results if r["passed"])
    all_checks = [native_res, *receipt_results, verify_res]
    checks_passed = sum(1 for c in all_checks if c["passed"])
    all_passed = all(c["passed"] for c in all_checks)

    return {
        "schema_version": "quickmaffs.receipts_audit.v1",
        "quickmaffs_version": str(quickmaffs.__version__),
        "require_r": req_r,
        "status": "PASS" if all_passed else "FAIL",
        "all_passed": all_passed,
        "checks_passed": checks_passed,
        "checks_total": len(all_checks),
        "receipts_passed": receipts_passed,
        "receipts_total": len(receipt_results),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "native_build": native_res,
        "receipts": receipt_results,
        "quickmaffs_verify": verify_res,
    }


def format_table(summary: dict[str, Any]) -> str:
    """Format an ASCII PASS/FAIL summary table."""
    rows = [summary["native_build"], *summary["receipts"], summary["quickmaffs_verify"]]
    bar = "=" * 96
    sep = "-" * 96
    lines = [
        bar,
        f"QuickMAFFS v{summary['quickmaffs_version']} Unified Human Verification Suite "
        f"({summary['checks_passed']}/{summary['checks_total']} checks)",
        bar,
        f"{'Check':<28} {'Status':<8} {'Time':>8}  {'Summary'}",
        sep,
    ]
    for r in rows:
        tag = "PASS" if r["passed"] else "FAIL"
        lines.append(f"{r['name']:<28} [{tag:<4}]   {r['elapsed_sec']:>6.2f}s  {r['detail']}")
    lines.extend(
        [
            sep,
            f"OVERALL: {summary['status']} | "
            f"Receipts: {summary['receipts_passed']}/{summary['receipts_total']} (scipy blocked) | "
            f"quickmaffs verify: {summary['quickmaffs_verify']['gates_passed']}/{summary['quickmaffs_verify']['gates_total']} | "
            f"Total time: {summary['elapsed_sec']:.2f}s",
            bar,
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run all QuickMAFFS native checks (16 libs), zero-SciPy Method Receipts (01-16), and 21-gate verify."
    )
    parser.add_argument("--rebuild", action="store_true", help="Run `make -C native clean && make -C native all` first.")
    parser.add_argument("--skip-build", action="store_true", help="Skip `make -C native all` (still verifies .so files).")
    parser.add_argument(
        "--require-r",
        action="store_true",
        help="Fail closed unless live Base-R replay verification succeeds (equivalent to QUICKMAFFS_REQUIRE_R=1).",
    )
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON verification summary.")
    parser.add_argument("--json-only", action="store_true", help="Print only the JSON summary (suppress table).")
    args = parser.parse_args(argv)

    req_r = True if args.require_r else _is_require_r_env()
    summary = run_all(rebuild=args.rebuild, skip_build=args.skip_build, require_r=req_r)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if args.json_only:
        print(json.dumps(summary, indent=2))
    else:
        print(format_table(summary))
        print("\nJSON_SUMMARY:")
        print(json.dumps(summary, indent=2))

    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
