"""Comprehensive verification tests for the 18-gate ``quickmaffs verify`` suite and ``quickmaffs doctor``."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np
import pytest

import quickmaffs.cli as cli_mod
from quickmaffs.cli import (
    VERIFY_SCHEMA_VERSION,
    _BINARY_SPECS,
    _VERIFY_GATES,
    _check,
    _check_seal,
    _find_rscript,
    collect_doctor_report,
    compute_verify_seal,
    run_verify,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_LEGACY_GATE_IDS = [
    "nb_huber_moments",
    "matrix_cr2_1v1_plus_z",
    "matrix_cr2_2v2_plus_z",
    "matrix_cr2_5plex_tmt",
    "smyth_eb_exact",
    "gamma_star_and_scale_monotonicity",
    "hypergeom_loader_large_L",
    "meta_dl_pm_precision",
    "huber_nnls_scale_invariance",
    "bb_splicing_n61_minority",
    "csr_vs_dense_parity",
    "zero_scipy_run_de",
]

EXPECTED_NEW_GATE_IDS = [
    "ihw_zero_leakage_and_budget",
    "pathway_vif_and_shift_invariance",
    "dispersion_mean_invariance_and_native",
    "multicontrast_htz_glq_invariance",
    "latent_cluster_and_tost_equivalence",
    "multiomic_wild_boot_and_subtypes",
    "orthomulti_and_np_lfdr",
    "confounding_v2_and_dispersion_receipt",
    "bridge_tmt_and_glmm_overlap",
]


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    pkg_root = Path(cli_mod.__file__).resolve().parents[1]
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else str(pkg_root)
    return env


def test_verify_gate_registry_and_exact_18_ids() -> None:
    """All 12 legacy gates are preserved intact in order, followed by the Wave 1-3 and v1.1.0 gates."""
    assert len(_VERIFY_GATES) == 21
    gate_ids = [gid for gid, _, _ in _VERIFY_GATES]
    assert gate_ids[:12] == EXPECTED_LEGACY_GATE_IDS
    assert gate_ids[12:] == EXPECTED_NEW_GATE_IDS
    assert len(set(gate_ids)) == 21

    _check(True, "should not raise")
    with pytest.raises(AssertionError, match="custom failure"):
        _check(False, "custom failure")


def test_check_helper_enforced_under_python_O() -> None:
    """``_check()`` remains enforced even when Python strips ``assert`` statements under ``-O``."""
    code = (
        "from quickmaffs.cli import _check\n"
        "assert False, 'stripped under -O'\n"
        "try:\n"
        "    _check(False, 'enforced_under_O')\n"
        "except AssertionError as exc:\n"
        "    if 'enforced_under_O' in str(exc):\n"
        "        print('CHECK_ENFORCED_OK')\n"
        "    else:\n"
        "        raise\n"
        "else:\n"
        "    raise RuntimeError('_check did not raise under -O')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", code],
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr} stdout={proc.stdout}"
    assert "CHECK_ENFORCED_OK" in proc.stdout


def test_run_verify_18_gates_seal_and_tamper_detection(tmp_path: Path) -> None:
    """End-to-end 18-gate run_verify produces valid SHA-256 seal, enforces exit contract, and detects tampering."""
    out_json = tmp_path / "verify_18.json"
    payload, rc = run_verify(out_path=str(out_json), quiet=True)

    assert payload["schema_version"] == VERIFY_SCHEMA_VERSION
    assert payload["gates_total"] == 21
    assert payload["gates_passed"] == 21
    assert len(payload["gates"]) == 21
    assert [g["id"] for g in payload["gates"]] == EXPECTED_LEGACY_GATE_IDS + EXPECTED_NEW_GATE_IDS

    for g in payload["gates"]:
        assert g["status"] == "PASS", f"Gate {g['id']} failed: {g.get('error')}"
        assert isinstance(g["metrics"], dict) and len(g["metrics"]) >= 1
        assert math.isfinite(float(g["elapsed_ms"])) and float(g["elapsed_ms"]) >= 0.0
        json.dumps(g["metrics"], allow_nan=False)
    assert math.isfinite(float(payload["elapsed_sec"])) and float(payload["elapsed_sec"]) > 0.0

    # All 7 required native C++20 libraries must load and pass symbol checks
    bin_by_name = {b["name"]: b for b in payload["binaries"]}
    for cname in (
        "libquickmaffs_core",
        "libquickmaffs_splicing",
        "libquickmaffs_sparse",
        "libquickmaffs_linalg",
        "libquickmaffs_exact",
        "libquickmaffs_survival",
        "libquickmaffs_manifold",
    ):
        assert bin_by_name[cname]["loaded"] is True, f"{cname} not loaded"
        assert bin_by_name[cname]["symbols_ok"] is True, f"{cname} symbols missing"

    assert payload["status"] == "PASS"
    assert rc == 0

    # Canonical seal verification + tamper detection
    assert out_json.is_file()
    assert compute_verify_seal(payload) == payload["seal_sha256"]
    assert _check_seal(str(out_json)) == 0

    tampered = json.loads(out_json.read_text(encoding="utf-8"))
    tampered["gates"][12]["metrics"]["max_fold_budget_err"] = 0.5
    tampered_path = tmp_path / "verify_tampered.json"
    tampered_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
    assert _check_seal(str(tampered_path)) == 1


def test_rscript_env_override_and_unavailable_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``QUICKMAFFS_RSCRIPT`` overrides PATH lookup and returns None when unavailable."""
    fake_r = tmp_path / "fake_Rscript"
    fake_r.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    monkeypatch.setenv("QUICKMAFFS_RSCRIPT", str(fake_r))
    assert _find_rscript() == str(fake_r)

    # Empty QUICKMAFFS_RSCRIPT + missing PATH Rscript -> _find_rscript returns None
    monkeypatch.setenv("QUICKMAFFS_RSCRIPT", "")
    monkeypatch.setattr(cli_mod.shutil, "which", lambda _cmd: None)
    assert _find_rscript() is None


def test_cli_verify_and_doctor_under_python_O(tmp_path: Path) -> None:
    """CLI ``python -O -m quickmaffs verify`` and ``doctor --json`` execute cleanly with 18-gate header."""
    out_json = tmp_path / "cli_verify.json"
    proc_ver = subprocess.run(
        [sys.executable, "-O", "-m", "quickmaffs", "verify", "--out", str(out_json)],
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert "21 mathematical gates" in proc_ver.stdout
    assert "21/21 gates PASSED" in proc_ver.stdout
    assert out_json.is_file()

    proc_seal = subprocess.run(
        [sys.executable, "-O", "-m", "quickmaffs", "verify", "--check-seal", str(out_json)],
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc_seal.returncode == 0
    assert "VALID" in proc_seal.stdout

    proc_doc = subprocess.run(
        [sys.executable, "-O", "-m", "quickmaffs", "doctor", "--json"],
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    rep = json.loads(proc_doc.stdout)
    bin_by_name = {b["name"]: b for b in rep["binaries"]}
    assert bin_by_name["libquickmaffs_core"]["loaded"] is True
    assert bin_by_name["libquickmaffs_core"]["symbols_ok"] is True
    assert bin_by_name["libquickmaffs_core"]["missing_symbols"] == []
    assert proc_doc.returncode == 0
    assert rep["all_binaries_ok"] is True
    assert proc_ver.returncode == 0
    assert "status=PASS" in proc_ver.stdout


def test_gates_12_through_18_active_zero_scipy_isolation() -> None:
    """All 6 new gates (13-18) plus zero-SciPy legacy gates pass under active BlockSciPy meta_path + ``-O``."""
    pkg_root = Path(cli_mod.__file__).resolve().parents[1]
    code = f"""
import json, sys
sys.path.insert(0, {str(pkg_root)!r})

class BlockSciPy:
    def find_spec(self, fullname, path, target=None):
        if fullname == 'scipy' or fullname.startswith('scipy.'):
            raise ImportError(f'Blocked scipy import: {{fullname}}')
        return None

sys.meta_path.insert(0, BlockSciPy())

from quickmaffs.cli import _VERIFY_GATES

# Verify zero-SciPy legacy gates (4, 7, 8, 12) + ALL 6 new gates (13-18)
target_ids = {{
    "matrix_cr2_5plex_tmt",
    "hypergeom_loader_large_L",
    "meta_dl_pm_precision",
    "zero_scipy_run_de",
    "ihw_zero_leakage_and_budget",
    "pathway_vif_and_shift_invariance",
    "dispersion_mean_invariance_and_native",
    "multicontrast_htz_glq_invariance",
    "latent_cluster_and_tost_equivalence",
    "multiomic_wild_boot_and_subtypes",
}}

ran = []
for gid, _desc, fn in _VERIFY_GATES:
    if gid in target_ids:
        metrics = fn()
        json.dumps(metrics, allow_nan=False)
        if 'scipy' in sys.modules:
            raise AssertionError(f'scipy leaked into sys.modules during {{gid}}')
        ran.append(gid)

if set(ran) != target_ids:
    raise AssertionError(f'Missing gates: {{target_ids - set(ran)}}')
print(f'ZERO_SCIPY_ISOLATION_OK count={{len(ran)}}')
"""
    proc = subprocess.run(
        [sys.executable, "-O", "-c", code],
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"Zero-SciPy isolation failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "ZERO_SCIPY_ISOLATION_OK count=10" in proc.stdout


def test_each_new_gate_metrics_and_bounds() -> None:
    """Verify exact numerical tolerances returned by each of Gates 13-18."""
    gates_by_id = {gid: fn for gid, _, fn in _VERIFY_GATES}

    m13 = gates_by_id["ihw_zero_leakage_and_budget"]()
    assert m13["max_fold_budget_err"] < 1e-12
    assert m13["zero_leakage_exact"] is True
    assert m13["zero_weight_p0_weighted"] == 1.0
    assert m13["grenander_boundary_err"] < 1e-12
    assert m13["high_vs_low_weight_ratio"] > 1.5

    m14 = gates_by_id["pathway_vif_and_shift_invariance"]()
    assert m14["sym_t_abs_err"] < 1e-12
    assert m14["shift_10_p_max_err"] < 1e-12
    assert 5.0 < m14["correlated_vif"] <= 20.0
    assert m14["se_inflation_ratio"] > 2.0

    m15 = gates_by_id["dispersion_mean_invariance_and_native"]()
    assert m15["poisson_boundary_phi"] == 0.0
    assert m15["native_vs_py_kernel_err"] < 1e-12
    assert m15["native_vs_py_solver_err"] < 1e-12
    assert m15["native_vs_py_e2e_err"] < 1e-12
    assert m15["shift_8x_fdr_fp"] == 0
    assert m15["shift_8x_type1"] <= 0.08

    m16 = gates_by_id["multicontrast_htz_glq_invariance"]()
    assert m16["f_sf_half_abs_err"] < 1e-13
    assert m16["q1_f_vs_t2_max_err"] < 1e-10
    assert m16["q1_p_max_err"] < 1e-10
    assert m16["gl2_f_max_err"] < 1e-11
    assert m16["gl2_p_max_err"] < 1e-11

    m17 = gates_by_id["latent_cluster_and_tost_equivalence"]()
    assert m17["het_null_warning"] is False
    assert m17["blocks_recovered"] == 3
    assert 0.35 < m17["block_max_excess_corr"] <= 1.0
    assert m17["tost_monotone_ok"] is True
    assert m17["tost_native_py_err"] < 1e-10
    assert m17["tost_inf_equivalent_any"] is False

    m18 = gates_by_id["multiomic_wild_boot_and_subtypes"]()
    assert m18["r_scale_attenuation_err"] < 1e-10
    assert m18["cauchy_order_err"] < 1e-12
    assert m18["wild_boot_cpp_py_p_err"] <= 1e-15
    assert m18["mash_em_min_step"] >= -1e-9
    assert m18["location_scale_partition_total"] == 100


def test_fault_injection_gates_and_seal_catch_corrupted_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative fault-injection tests confirm gates reject NaNs, untestable collapse, and non-finite metrics."""
    import quickmaffs.native_backend as nb_mod
    import quickmaffs.scale as scale_mod

    gates_by_id = {gid: fn for gid, _, fn in _VERIFY_GATES}

    # 1. All-NaN native r2m in Gate 15 must raise AssertionError (not be masked by max(finite, nan))
    orig_disp = nb_mod.disp_q2_r2m_native

    def _nan_r2m(*args, **kwargs):
        q2, r2m = orig_disp(*args, **kwargs)
        return q2, np.full_like(r2m, np.nan)

    with monkeypatch.context() as mp:
        mp.setattr(nb_mod, "disp_q2_r2m_native", _nan_r2m)
        with pytest.raises(AssertionError, match="non-finite"):
            gates_by_id["dispersion_mean_invariance_and_native"]()

    # 2. Forcing TOST equivalent=False everywhere must fail Gate 17
    orig_equiv = scale_mod.test_equivalence

    def _never_equiv(*args, **kwargs):
        res = orig_equiv(*args, **kwargs)
        res["equivalent"] = np.zeros_like(res["equivalent"], dtype=bool)
        return res

    with monkeypatch.context() as mp:
        mp.setattr(scale_mod, "test_equivalence", _never_equiv)
        with pytest.raises(AssertionError, match="TOST"):
            gates_by_id["latent_cluster_and_tost_equivalence"]()

    # 3. Non-finite metric returned by a gate must yield a sealed FAIL certificate (never crash compute_verify_seal)
    def _bad_inf_gate() -> dict[str, float]:
        return {"bad_metric": float("inf")}

    with monkeypatch.context() as mp:
        mp.setattr(cli_mod, "_VERIFY_GATES", [("synthetic_inf_gate", "synthetic inf metric", _bad_inf_gate)])
        payload, rc = run_verify(quiet=True)
        assert rc == 1
        assert payload["status"] == "FAIL"
        assert payload["gates_passed"] == 0
        assert payload["gates"][0]["id"] == "synthetic_inf_gate"
        assert payload["gates"][0]["status"] == "FAIL"
        assert compute_verify_seal(payload) == payload["seal_sha256"]


def test_doctor_enforces_wave2_native_symbols(monkeypatch: pytest.MonkeyPatch) -> None:
    """``collect_doctor_report`` explicitly requires Wave 2A symbols and fails if a required symbol is missing."""
    core_spec = next(spec for spec in _BINARY_SPECS if spec[0] == "libquickmaffs_core")
    for sym in ("quickmaffs_diff_disp_solve_f64", "quickmaffs_disp_q2_r2m_f64", "quickmaffs_wild_cluster_boot_f64"):
        assert sym in core_spec[2], f"Missing required Wave 2A symbol {sym} in _BINARY_SPECS"

    rep = collect_doctor_report()
    core = next(b for b in rep["binaries"] if b["name"] == "libquickmaffs_core")
    assert core["loaded"] is True
    assert core["symbols_ok"] is True
    assert core["missing_symbols"] == []

    # Negative check: injecting a non-existent symbol must mark symbols_ok=False & all_binaries_ok=False
    bad_specs = [
        (core_spec[0], core_spec[1], core_spec[2] + ("quickmaffs_nonexistent_sentinel_f64",)),
        *_BINARY_SPECS[1:],
    ]
    monkeypatch.setattr(cli_mod, "_BINARY_SPECS", bad_specs)
    bad_rep = collect_doctor_report()
    bad_core = next(b for b in bad_rep["binaries"] if b["name"] == "libquickmaffs_core")
    assert bad_core["symbols_ok"] is False
    assert "quickmaffs_nonexistent_sentinel_f64" in bad_core["missing_symbols"]
    assert bad_rep["all_binaries_ok"] is False


def test_portable_no_avx512_compile_zero_warnings(tmp_path: Path) -> None:
    """Portable strict ``-Wall -Wextra -Werror`` compile (with ``-mno-avx512f`` on x86) passes with zero warnings."""
    cxx = shutil.which("clang++") if sys.platform == "darwin" else shutil.which("g++")
    if cxx is None:
        pytest.skip("C++ compiler not available for portable compile test")

    arch_flags = ["-mno-avx512f"] if platform.machine().lower() in ("x86_64", "amd64", "i386", "i686") else []
    if sys.platform == "darwin":
        shared_flags = ["-dynamiclib"]
        ext = ".dylib"
        omp_flags: list[str] = []
        if os.environ.get("QUICKMAFFS_NO_OPENMP", "").strip().lower() not in ("1", "true", "yes"):
            env_prefix = os.environ.get("QUICKMAFFS_LIBOMP_PREFIX", "").strip()
            candidates: list[Path] = [Path(env_prefix)] if env_prefix else []
            candidates.extend([Path("/opt/homebrew/opt/libomp"), Path("/usr/local/opt/libomp"), Path("/opt/local")])
            for cand in candidates:
                if (cand / "include" / "omp.h").is_file() and (
                    (cand / "lib" / "libomp.dylib").is_file() or (cand / "lib" / "libomp.a").is_file()
                ):
                    omp_flags = [
                        "-Xpreprocessor",
                        "-fopenmp",
                        f"-I{cand / 'include'}",
                        f"-L{cand / 'lib'}",
                        "-lomp",
                    ]
                    break
    else:
        shared_flags = ["-shared"]
        ext = ".so"
        omp_flags = ["-fopenmp"]

    for stem in ("quickmaffs_core", "quickmaffs_sparse", "quickmaffs_manifold"):
        src = REPO_ROOT / "native" / f"{stem}.cpp"
        out_so = tmp_path / f"lib{stem}_portable{ext}"
        proc = subprocess.run(
            [
                cxx,
                "-O3",
                *arch_flags,
                "-Wall",
                "-Wextra",
                "-Werror",
                "-std=c++20",
                "-fPIC",
                *shared_flags,
                *omp_flags,
                str(src),
                "-o",
                str(out_so),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        assert proc.returncode == 0, f"{stem}.cpp portable build failed:\n{proc.stderr}"
        assert proc.stderr.strip() == "", f"{stem}.cpp emitted compiler output:\n{proc.stderr}"
        assert out_so.is_file() and out_so.stat().st_size > 0
