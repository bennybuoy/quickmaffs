"""Command-line interface for ``quickmaffs`` (``quickmaffs doctor`` and ``quickmaffs verify``).

Provides:
  - ``python3 -m quickmaffs doctor [--json]``:
      Probes CPU model, physical/logical core counts, SIMD ISA flags (from ``/proc/cpuinfo``),
      Python / NumPy / SciPy / R versions, loads all 16 native C99/C++20 OpenMP libraries
      via ``quickmaffs._native_loader.find_native_library`` (supporting both wheel-bundled
      ``quickmaffs/_native/`` and in-tree ``native/`` builds), verifies required exported
      C-ABI symbols, and reports SHA-256 digests of every compiled binary.
  - ``python3 -m quickmaffs verify [--out verify.json] [--check-seal verify.json]``:
      Executes a fast, self-contained 21-gate mathematical verification suite covering
      NB moments, Matrix CR2 (``1v1+z -> p=1.0``, ``2v2+z -> df=2.0``, 5-plex
      ``H_p=diag(0.2,0.8)`` SE ``1.11898104``), exact Smyth EB, root-solved ``gamma_star``,
      Loader ``L=1e12`` hypergeometric ``0.5``, DL/PM ``1.2613e-16``, Huber-NNLS ``1e-8``
      rescaling invariance, BB ``n=61, p=0.001``, CSR-vs-dense parity, zero-``scipy``
      ``run_de``, IHW zero-leakage & Grenander budget, CAMERA-VIF pathway symmetry &
      shift invariance, differential dispersion Poisson boundary & native parity,
      multi-contrast HTZ ``GL(2)`` invariance, latent-cluster & TOST equivalence,
      multi-omic / wild-bootstrap / mash / location-scale invariants, and v1.1 manifold,
      orthogonal multi-group, and confounding guards, emitting a canonical
      SHA-256-sealed JSON certificate.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np

from ._native_loader import (
    NATIVE_LIBRARY_ENV_VARS,
    NATIVE_LIBRARY_SPECS,
    find_native_library,
)

VERIFY_SCHEMA_VERSION = "quickmaffs.verify.v1"

_OPTIONAL_BINARIES: frozenset[str] = frozenset()

_BINARY_ENV_VARS: dict[str, str] = dict(NATIVE_LIBRARY_ENV_VARS)

_BINARY_SPECS: list[tuple[str, str, tuple[str, ...]]] = [
    (name, f"native/{name}.so", symbols)
    for name, _, symbols in NATIVE_LIBRARY_SPECS
]

_SIMD_INTEREST = (
    "sse4_1",
    "sse4_2",
    "avx",
    "avx2",
    "fma",
    "avx512f",
    "avx512dq",
    "avx512cd",
    "avx512bw",
    "avx512vl",
    "asimd",
    "neon",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _package_version() -> str:
    try:
        from . import __version__
        if __version__:
            return str(__version__)
    except Exception:
        pass
    try:
        return importlib.metadata.version("quickmaffs")
    except importlib.metadata.PackageNotFoundError:
        return "1.1.0"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _probe_cpu() -> dict[str, Any]:
    model = platform.processor() or "unknown"
    logical_cores = os.cpu_count() or 1
    physical_cores: int | None = None
    simd_flags: list[str] = []

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        text = cpuinfo.read_text(encoding="utf-8", errors="replace")
        phys_pairs: set[tuple[str, str]] = set()
        cur_phys: str | None = None
        cur_core: str | None = None
        flags_set: set[str] = set()
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                if cur_phys is not None and cur_core is not None:
                    phys_pairs.add((cur_phys, cur_core))
                cur_phys = None
                cur_core = None
                continue
            if ":" not in line:
                continue
            key, val = [p.strip() for p in line.split(":", 1)]
            if key == "model name" and (model == "unknown" or not model):
                model = val
            elif key == "model name":
                model = val
            elif key == "physical id":
                cur_phys = val
            elif key == "core id":
                cur_core = val
            elif key in ("flags", "Features") and not flags_set:
                flags_set.update(val.split())
        if cur_phys is not None and cur_core is not None:
            phys_pairs.add((cur_phys, cur_core))
        if phys_pairs:
            physical_cores = len(phys_pairs)
        simd_flags = [f for f in _SIMD_INTEREST if f in flags_set]

    return {
        "model": model,
        "architecture": platform.machine(),
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
        "simd_flags": simd_flags,
    }


def _find_rscript() -> str | None:
    env_r = os.environ.get("QUICKMAFFS_RSCRIPT", "").strip()
    if env_r and Path(env_r).is_file():
        return env_r
    return shutil.which("Rscript")


def _probe_r() -> dict[str, Any]:
    rscript = _find_rscript()
    if rscript is None:
        return {"available": False, "path": None, "version": None}
    try:
        proc = subprocess.run([rscript, "--version"], capture_output=True, text=True, check=False, timeout=10)
        ver_str = (proc.stdout + " " + proc.stderr).strip().splitlines()[0].strip()
        return {"available": proc.returncode == 0, "path": rscript, "version": ver_str}
    except Exception as exc:
        return {"available": False, "path": rscript, "version": None, "error": str(exc)}


def _probe_optional_pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _probe_binaries(root: Path, r_info: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    root_resolved = root.resolve()
    for name, rel_path, symbols in _BINARY_SPECS:
        is_optional = name in _OPTIONAL_BINARIES
        if not is_optional:
            found = find_native_library(
                name,
                env_var=_BINARY_ENV_VARS.get(name),
                verify_load=False,
            )
            path = found if found is not None else (root / rel_path)
        else:
            path = root / rel_path
        if path.exists():
            try:
                display_rel = str(path.resolve().relative_to(root_resolved))
            except ValueError:
                display_rel = str(path)
        else:
            display_rel = rel_path
        rec: dict[str, Any] = {
            "name": name,
            "rel_path": display_rel,
            "path": str(path),
            "optional": is_optional,
            "exists": path.exists(),
            "size_bytes": path.stat().st_size if path.exists() else 0,
            "sha256": _sha256_file(path) if path.exists() else None,
            "loaded": False,
            "symbols_ok": False,
            "missing_symbols": [],
            "error": None,
        }
        if not path.exists():
            rec["error"] = None if is_optional else "binary file not found"
            results.append(rec)
            continue

        try:
            lib = ctypes.CDLL(str(path))
            missing = [sym for sym in symbols if not hasattr(lib, sym)]
            rec["loaded"] = True
            rec["missing_symbols"] = missing
            rec["symbols_ok"] = len(missing) == 0
            if missing:
                rec["error"] = f"missing symbols: {', '.join(missing)}"
        except OSError as exc:
            rec["error"] = str(exc)

        results.append(rec)
    return results


def collect_doctor_report() -> dict[str, Any]:
    root = _repo_root()
    pkg_dir = Path(__file__).resolve().parent
    cpu = _probe_cpu()
    r_info = _probe_r()
    binaries = _probe_binaries(root, r_info)
    required_bins = [b for b in binaries if not b.get("optional", False)]
    all_loaded = all(b["loaded"] and b["symbols_ok"] for b in required_bins)
    return {
        "quickmaffs_version": _package_version(),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_root": str(root),
        "package_dir": str(pkg_dir),
        "platform": platform.platform(),
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
        },
        "packages": {
            "numpy": np.__version__,
            "scipy": _probe_optional_pkg_version("scipy"),
            "h5py": _probe_optional_pkg_version("h5py"),
            "pandas": _probe_optional_pkg_version("pandas"),
            "pyarrow": _probe_optional_pkg_version("pyarrow"),
            "anndata": _probe_optional_pkg_version("anndata"),
        },
        "r": r_info,
        "cpu": cpu,
        "binaries": binaries,
        "required_binaries_total": len(required_bins),
        "required_binaries_ok": sum(1 for b in required_bins if b["loaded"] and b["symbols_ok"]),
        "all_binaries_ok": all_loaded,
    }


def _print_doctor_report(rep: dict[str, Any]) -> None:
    cpu = rep["cpu"]
    pkgs = rep["packages"]
    r_info = rep["r"]
    cores_str = (
        f"{cpu['physical_cores']} physical / {cpu['logical_cores']} logical"
        if cpu["physical_cores"] is not None
        else f"{cpu['logical_cores']} logical"
    )
    simd_str = ", ".join(cpu["simd_flags"]) if cpu["simd_flags"] else "(none detected)"

    print("=" * 84)
    print(f"quickmaffs doctor  (v{rep['quickmaffs_version']})")
    print("=" * 84)
    print(f"Platform    : {rep['platform']}")
    print(f"Package     : {rep.get('package_dir', rep['repo_root'])}")
    print(f"CPU         : {cpu['model']} ({cpu['architecture']})")
    print(f"Cores       : {cores_str}")
    print(f"SIMD flags  : {simd_str}")
    print(f"Python      : {rep['python']['version']} ({rep['python']['executable']})")
    print(
        f"Packages    : numpy={pkgs['numpy']}  scipy={pkgs['scipy'] or 'not installed'}  "
        f"h5py={pkgs.get('h5py') or 'not installed'}  pandas={pkgs.get('pandas') or 'not installed'}"
    )
    print(f"Rscript     : {r_info['version'] if r_info['available'] else 'not found'}")
    if r_info["available"]:
        print(f"R path      : {r_info['path']}")
    print("-" * 84)
    print("Native C99/C++20 Libraries:")
    for b in rep["binaries"]:
        is_opt = bool(b.get("optional", False))
        if b["loaded"] and b["symbols_ok"]:
            status = "OK"
        elif is_opt and not b["exists"]:
            status = "OPT"
        else:
            status = "FAIL"
        size_kb = b["size_bytes"] / 1024.0
        digest = b["sha256"] or "-"
        suffix = " (optional, not installed)" if (is_opt and not b["exists"]) else ""
        print(f"  [{status:4s}] {b['rel_path']:42s} ({size_kb:7.1f} KB){suffix}")
        print(f"         path  : {b['path']}")
        print(f"         sha256: {digest}")
        if b["error"]:
            print(f"         error : {b['error']}")
    print("-" * 84)
    n_req_ok = rep.get("required_binaries_ok", sum(1 for b in rep["binaries"] if not b.get("optional") and b["loaded"] and b["symbols_ok"]))
    n_req_tot = rep.get("required_binaries_total", sum(1 for b in rep["binaries"] if not b.get("optional")))
    overall = (
        f"HEALTHY (all {n_req_ok}/{n_req_tot} required native C99/C++20 libraries loaded and verified)"
        if rep["all_binaries_ok"]
        else f"DEGRADED ({n_req_ok}/{n_req_tot} required native C99/C++20 libraries loaded)"
    )
    print(f"Status      : {overall}")
    print("=" * 84)


# =============================================================================
# Self-Contained 21-Gate Verification Suite (``quickmaffs verify``)
# =============================================================================


def _check(cond: bool, msg: str = "verification check failed") -> None:
    """Enforce a verification gate even under Python -O / -OO optimization."""
    if not cond:
        raise AssertionError(msg)


def _exact_bb_pmf(n: int, psi: float, rho: float) -> np.ndarray:
    flip = psi > 0.5
    p = (1.0 - psi) if flip else psi
    omr = 1.0 - rho
    j = np.arange(n, dtype=np.float64)
    log_p0 = float(np.sum(np.log1p(-(p * omr) / (omr + j * rho)))) if rho > 0.0 else float(n * np.log1p(-p))
    pk = np.empty(n + 1, dtype=np.float64)
    pk[0] = math.exp(log_p0)
    for k in range(1, n + 1):
        kf = float(k)
        pk[k] = pk[k - 1] * (((n - kf + 1.0) * (p * omr + (kf - 1.0) * rho)) / (kf * ((1.0 - p) * omr + (n - kf) * rho)))
    pk /= float(np.sum(pk))
    return pk[::-1].copy() if flip else pk


class _PureVerifyCSR:
    """Minimal self-contained pure-NumPy CSR container for zero-SciPy verification gates."""

    __slots__ = ("data", "indices", "indptr", "shape", "dtype")
    format = "csr"

    def __init__(self, mat: np.ndarray) -> None:
        arr = np.asarray(mat, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D matrix, got shape {arr.shape}.")
        n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
        rows, cols = np.nonzero(arr)
        counts = np.bincount(rows, minlength=n_rows)
        indptr = np.empty(n_rows + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(counts, out=indptr[1:])
        self.data = np.ascontiguousarray(arr[rows, cols], dtype=np.float64)
        self.indices = np.ascontiguousarray(cols, dtype=np.int32)
        self.indptr = indptr
        self.shape = (n_rows, n_cols)
        self.dtype = self.data.dtype

    def tocsr(self) -> "_PureVerifyCSR":
        return self


def _gate_01_nb_moments() -> dict[str, Any]:
    from .huber_nb import nb_huber_moments_vec
    from .native_backend import nb_huber_moments_native, native_available

    _check(native_available(), "libquickmaffs_core.so not loaded")

    # 1. Unfloored low-mu (mu=1e-8, phi=0.1, c=1.8 -> q2 ~= 4.24e-8)
    c = 1.8
    v = 1e-8 + 0.1 * 1e-16
    lp0 = -math.log1p(0.1 * 1e-8) / 0.1
    p0 = math.exp(lp0)
    pu = -math.expm1(lp0)
    q2_ex = p0 * (1e-16 / v) + (c * c) * pu
    a_ex = -p0 * (1e-8 / math.sqrt(v)) + c * pu
    m_ex = p0 * (1e-16 / v + c * 1e-8 / math.sqrt(v))
    an, mn, qn = nb_huber_moments_native(np.array([1e-8]), np.array([0.1]), c=c)
    ap, mp, qp = nb_huber_moments_vec(np.array([1e-8]), np.array([0.1]), c=c)
    low_mu_err = max(
        abs(float(qn[0]) - q2_ex),
        abs(float(qp[0]) - q2_ex),
        abs(float(an[0]) - a_ex),
        abs(float(mn[0]) - m_ex),
    )
    _check(low_mu_err < 1e-12, f"low-mu error {low_mu_err}")

    # 2. Large finite c=1e19 & extreme continuum mu=1e16, phi=1, c=0.2 -> q2 == 0.0360602339982695 <= 0.04
    a_b, m_b, q_b = nb_huber_moments_native(np.array([10.0]), np.array([0.15]), c=1e19)
    _check(abs(float(a_b[0])) < 1e-12 and abs(float(m_b[0]) - 1.0) < 1e-12 and abs(float(q_b[0]) - 1.0) < 1e-12, "large-c NB moments mismatch")
    _, _, q_ext = nb_huber_moments_native(np.array([1e16]), np.array([1.0]), c=0.2)
    q_ext_ref = 0.0360602339982695
    _check(float(q_ext[0]) <= 0.04 + 1e-15 and abs(float(q_ext[0]) - q_ext_ref) < 1e-10, "extreme continuum q2 mismatch")

    # 3. Pure Poisson phi=0 exactness (closed-form PMF via math.lgamma, zero SciPy)
    ks = np.arange(80, dtype=np.float64)
    lam0 = 2.0
    log_lam0 = math.log(lam0)
    pmf = np.array(
        [math.exp(-lam0 + float(k) * log_lam0 - math.lgamma(float(k) + 1.0)) for k in range(80)],
        dtype=np.float64,
    )
    r = (ks - 2.0) / math.sqrt(2.0)
    psi = np.clip(r, -1.8, 1.8)
    a_bf, m_bf, q2_bf = float(np.sum(pmf * psi)), float(np.sum(pmf * psi * r)), float(np.sum(pmf * psi * psi))
    a_p0, m_p0, q_p0 = nb_huber_moments_native(np.array([2.0]), np.array([0.0]), c=1.8)
    pois_err = max(abs(float(a_p0[0]) - a_bf), abs(float(m_p0[0]) - m_bf), abs(float(q_p0[0]) - q2_bf))
    _check(pois_err < 1e-11, f"poisson phi=0 error {pois_err}")

    # 4. Genomic sweep Py/C++ parity & 0 <= q2 <= m <= 1
    rng = np.random.default_rng(11)
    mu_g = np.exp(rng.uniform(math.log(1e-4), math.log(5e4), size=200))
    phi_g = np.exp(rng.uniform(math.log(1e-4), math.log(10.0), size=200))
    ag_p, mg_p, qg_p = nb_huber_moments_vec(mu_g, phi_g, c=1.8)
    ag_n, mg_n, qg_n = nb_huber_moments_native(mu_g, phi_g, c=1.8)
    _check(bool(np.all((qg_n >= 0.0) & (qg_n <= 1.0) & (mg_n >= qg_n - 1e-10) & (mg_n <= 1.0))), "NB moments out of bounds")
    sweep_err = max(
        float(np.max(np.abs(ag_p - ag_n))),
        float(np.max(np.abs(mg_p - mg_n))),
        float(np.max(np.abs(qg_p - qg_n))),
    )
    _check(sweep_err < 1e-9, f"Py/C++ sweep max abs error {sweep_err:.3e} >= 1e-9")
    return {
        "low_mu_q2": float(qn[0]),
        "low_mu_abs_err": float(low_mu_err),
        "mu1e16_c02_q2": float(q_ext[0]),
        "poisson_abs_err": float(pois_err),
        "py_cpp_max_abs_err": float(sweep_err),
    }


def _gate_02_matrix_cr2_1v1_plus_z() -> dict[str, Any]:
    from .huber_nb import fit_huber_nb_glm
    from .plugins.singlecell import fit_huber_nb_csr_native
    from .plugins.splicing import fit_huber_bb_glm
    from .native_backend import fit_tmt_cr2_native

    d_arm = np.repeat([0.0, 1.0], 10)
    z_cov = np.tile(np.linspace(-1.0, 1.0, 10), 2) + d_arm
    X = np.column_stack([np.ones(20), d_arm, z_cov])
    c = np.array([0.0, 1.0, 0.0])
    cl = np.repeat(np.array([0, 1], dtype=np.int32), 10)
    c0 = np.tile([8.0, 9.0, 10.0, 11.0, 12.0], 2)
    Y = np.concatenate([c0, c0 + 10.0])[None, :]
    Y_csr = _PureVerifyCSR(Y)
    n_tot = np.full_like(Y, 40.0)

    checked: dict[str, float] = {}
    for ch in (np.inf, 1.8):
        lbl = "inf" if not math.isfinite(ch) else f"{ch}"
        r_nb = fit_huber_nb_glm(Y, X, np.zeros(20), c, clusters=cl, c_huber=ch, use_sample_weights=False, eb_small_n_threshold=0.0, backend="native")
        r_csr = fit_huber_nb_csr_native(Y_csr, X, np.zeros(20), c, clusters=cl, c_huber=ch, use_sample_weights=False, eb_small_n_threshold=0.0)
        r_bb = fit_huber_bb_glm(Y, n_tot, X, c, clusters=cl, c_huber=ch, use_sample_weights=False, eb_small_n_threshold=0.0, backend="native")
        r_tmt = fit_tmt_cr2_native(Y, X, c, plex_ids=cl, c_huber=ch, eb_small_n_threshold=0.0)
        for tag, res in (("nb", r_nb), ("csr", r_csr), ("bb", r_bb), ("tmt", r_tmt)):
            p_val = float(res["p_raw"][0])
            se_key = "se_logit" if tag == "bb" else "se_log2"
            _check(
                p_val == 1.0 and float(res[se_key][0]) == 1e6 and float(res["t_stat"][0]) == 0.0,
                f"1v1+z {tag} c={lbl} leaked: p={p_val}",
            )
            checked[f"{tag}_c{lbl}_p"] = p_val
    return checked


def _gate_03_matrix_cr2_2v2_plus_z() -> dict[str, Any]:
    from .huber_nb import fit_huber_nb_glm
    from .plugins.singlecell import fit_huber_nb_csr_native
    from .plugins.splicing import fit_huber_bb_glm
    from .native_backend import fit_tmt_cr2_native

    d_arm = np.repeat([0.0, 1.0], 10)
    z_cov = np.tile(np.linspace(-1.0, 1.0, 5), 4)
    X = np.column_stack([np.ones(20), d_arm, z_cov])
    c = np.array([0.0, 1.0, 0.0])
    cl = np.repeat(np.arange(4, dtype=np.int32), 5)
    Y = np.tile([9.0, 11.0, 10.0, 11.0, 9.0, 11.0, 9.0, 10.0, 9.0, 11.0], 2)[None, :]
    Y_csr = _PureVerifyCSR(Y)
    n_tot = np.full_like(Y, 40.0)

    r_nb = fit_huber_nb_glm(Y, X, np.zeros(20), c, clusters=cl, c_huber=np.inf, use_sample_weights=False, eb_small_n_threshold=0.0, backend="native")
    r_csr = fit_huber_nb_csr_native(Y_csr, X, np.zeros(20), c, clusters=cl, c_huber=np.inf, use_sample_weights=False, eb_small_n_threshold=0.0)
    r_bb = fit_huber_bb_glm(Y, n_tot, X, c, clusters=cl, c_huber=np.inf, use_sample_weights=False, eb_small_n_threshold=0.0, backend="native")
    r_tmt = fit_tmt_cr2_native(Y, X, c, plex_ids=cl, c_huber=np.inf, eb_small_n_threshold=0.0)

    out: dict[str, float] = {}
    for tag, res in (("nb", r_nb), ("csr", r_csr), ("bb", r_bb), ("tmt", r_tmt)):
        df_v = float(res["df_eff"][0])
        _check(abs(df_v - 2.0) < 1e-6, f"2v2+z {tag} df={df_v} != 2.0")
        out[f"{tag}_df_eff"] = df_v
    return out


def _gate_04_matrix_cr2_5plex_tmt() -> dict[str, Any]:
    from .plugins.cross_cohort import run_tmt_plex_proteomics
    from .native_backend import fit_tmt_cr2_native

    h5 = np.array([0.2, 0.8])
    X5 = np.vstack([np.diag(np.sqrt(h5))] + [np.diag(np.sqrt((1.0 - h5) / 4.0))] * 4)
    e5 = np.array([1.0, -1.0])
    y5 = np.r_[e5, np.tile(-e5 * np.sqrt(h5 / (1.0 - h5)) / 2.0, 4)]
    c5 = 1.0 / np.sqrt(h5)
    d5 = np.repeat(np.arange(5, dtype=np.int32), 2)

    se_ref = 1.1189810365061792
    df_ref = 3.774305446578713

    r_na = fit_tmt_cr2_native(y5[None, :], X5, c5, plex_ids=d5, c_huber=np.inf, eb_small_n_threshold=0.0, n_threads=1)
    r_py = run_tmt_plex_proteomics(y5[None, :], X5, c5, plex_ids=d5, c_huber=np.inf, eb_small_n_threshold=0.0, use_native=False)

    for tag, res in (("native", r_na), ("python", r_py)):
        _check(abs(float(res["se_log2"][0]) - se_ref) < 1e-11, f"{tag} 5-plex SE mismatch: {res['se_log2'][0]}")
        _check(abs(float(res["df_eff"][0]) - df_ref) < 1e-11, f"{tag} 5-plex df mismatch: {res['df_eff'][0]}")
    return {
        "native_se_log2": float(r_na["se_log2"][0]),
        "python_se_log2": float(r_py["se_log2"][0]),
        "native_df_eff": float(r_na["df_eff"][0]),
        "se_abs_err": abs(float(r_na["se_log2"][0]) - se_ref),
    }


def _gate_05_smyth_eb() -> dict[str, Any]:
    from .huber_nb import smyth_eb_parameters

    rng = np.random.default_rng(130)
    G = 12000
    d_g = rng.choice([2.0, 3.0, 5.0, 10.0], size=G)
    tau_g = 2.0 / rng.chisquare(2.0, size=G)
    r_g = tau_g * (rng.chisquare(d_g) / d_g)
    d0_hat, s0_hat, d0_inf = smyth_eb_parameters(r_g, d_g)
    _check(not d0_inf and abs(s0_hat - 1.0) < 0.05 and abs(d0_hat - 2.0) / 2.0 < 0.15, "Smyth EB d0=2 mismatch")

    d_inf = rng.choice([3.0, 5.0, 8.0], size=12000)
    r_inf = 1.25 * (rng.chisquare(d_inf) / d_inf)
    d0_hat_inf, s0_hat_inf, is_inf = smyth_eb_parameters(r_inf, d_inf)
    _check((is_inf or d0_hat_inf > 100.0) and abs(s0_hat_inf - 1.25) < 0.05, "Smyth EB d0->inf mismatch")
    return {
        "d0_true_2_hat": float(d0_hat),
        "s0_true_1_hat": float(s0_hat),
        "d0_inf_flag": bool(is_inf),
        "s0_inf_true_1p25_hat": float(s0_hat_inf),
    }


def _gate_06_gamma_star() -> dict[str, Any]:
    from .scale import scale_propagated_pvalues, scale_robustness_breakpoint

    gs_na = float(scale_robustness_breakpoint(np.array([5.0]), np.array([1.0]), alpha=0.05, df=np.array([3.0]), use_native=True)[0])
    gs_py = float(scale_robustness_breakpoint(np.array([5.0]), np.array([1.0]), alpha=0.05, df=np.array([3.0]), use_native=False)[0])
    ps_na = float(scale_propagated_pvalues(np.array([5.0]), np.array([1.0]), np.array([3.0]), gamma_scale=gs_na, use_native=True)["p_scale"][0])
    _check(abs(gs_na - 1.990668) < 1e-4 and abs(gs_na - gs_py) < 1e-8 and abs(ps_na - 0.05) < 1e-8, "gamma_star df=3 mismatch")

    gs_bonf = float(scale_robustness_breakpoint(np.array([3.0]), np.array([0.05]), alpha=0.05, n_tests=20000, df=np.array([4.0]), use_native=True)[0])
    ps_bonf = float(scale_propagated_pvalues(np.array([3.0]), np.array([0.05]), np.array([4.0]), gamma_scale=gs_bonf, use_native=True)["p_scale"][0])
    _check(0.61 < gs_bonf < 0.63 and abs(ps_bonf - 2.5e-6) < 1e-10, "gamma_star Bonferroni mismatch")

    p0 = float(scale_propagated_pvalues(np.array([1001.0]), np.array([1.0]), np.array([1.0]), gamma_scale=0.0, lfc_threshold=1.0, use_native=True)["p_scale"][0])
    pg = float(scale_propagated_pvalues(np.array([1001.0]), np.array([1.0]), np.array([1.0]), gamma_scale=0.01, lfc_threshold=1.0, use_native=True)["p_scale"][0])
    _check(pg >= p0 - 1e-15, "scale p-value monotonicity violated")
    return {
        "gamma_star_df3": gs_na,
        "p_scale_at_gamma_star": ps_na,
        "gamma_star_df4_bonf": gs_bonf,
        "tau1_monotone_ok": bool(pg >= p0 - 1e-15),
    }


def _gate_07_hypergeom_large_L() -> dict[str, Any]:
    from .native_backend import hypergeom_sf_native

    vals: dict[str, float] = {}
    for label, L in (("L_1e12", 10**12), ("L_2p55", 2**55)):
        p = float(
            hypergeom_sf_native(
                np.array([1], dtype=np.int64),
                np.array([L - 1], dtype=np.int64),
                np.array([0], dtype=np.int64),
                np.array([L], dtype=np.int64),
            )[0]
        )
        _check(abs(p - 0.5) < 1e-12, f"hypergeom_sf failed at {label}: {p}")
        vals[label] = p
    p_ov = float(
        hypergeom_sf_native(
            np.array([2**62], dtype=np.int64),
            np.array([2**62], dtype=np.int64),
            np.array([1], dtype=np.int64),
            np.array([1], dtype=np.int64),
        )[0]
    )
    _check(math.isnan(p_ov), "hypergeom overflow guard failed")
    return {**vals, "overflow_guard_nan": True}


def _gate_08_dl_pm_meta() -> dict[str, Any]:
    from .plugins.cross_cohort import meta_analyze_cohorts

    def _pack(y_mat: np.ndarray, s_mat: np.ndarray) -> dict[str, dict[str, Any]]:
        genes = [f"G{i}" for i in range(y_mat.shape[0])]
        return {
            f"cohort_{c}": {"genes": genes, "lfc_log2": y_mat[:, c], "se_log2": s_mat[:, c]}
            for c in range(y_mat.shape[1])
        }

    y2 = np.array([[0.0, 2.0]])
    s2 = np.array([[1e-9, 1.0]])
    tau2_dl = float(meta_analyze_cohorts(_pack(y2, s2), method="dl")["tau2"][0])
    tau2_pm = float(meta_analyze_cohorts(_pack(y2, s2), method="pm")["tau2"][0])
    _check(abs(tau2_dl - 1.5) < 1e-8 and abs(tau2_pm - 1.5) < 1e-8, "DL/PM 2-cohort tau2 mismatch")

    y3 = np.array([[0.0, 3e-8, 1e4]])
    s3 = np.array([[1e-8, 1e-8, 1e5]])
    t2_3c = float(meta_analyze_cohorts(_pack(y3, s3), method="pm")["tau2"][0])
    ref_3c = 1.2613065326632798e-16
    w3 = 1.0 / (s3[0] ** 2 + t2_3c)
    mu3 = float(np.sum(w3 * y3[0]) / np.sum(w3))
    q_res3 = abs(float(np.sum(w3 * (y3[0] - mu3) ** 2)) - 2.0)
    _check(abs(t2_3c - ref_3c) / ref_3c < 1e-9 and q_res3 < 1e-10, "PM 3-cohort tau2 mismatch")
    return {
        "dl_2cohort_tau2": tau2_dl,
        "pm_2cohort_tau2": tau2_pm,
        "pm_3cohort_tau2": t2_3c,
        "pm_3cohort_q_residual": q_res3,
    }


def _gate_09_huber_nnls_invariance() -> dict[str, Any]:
    from .plugins.composition import huber_nnls_batch

    rng = np.random.default_rng(3232)
    A_sign = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    B_sign = np.array([[2.0], [1.0], [-4.0]])
    w_sign, _, backend = huber_nnls_batch(A_sign, B_sign, c_huber=1.8, use_native=True)
    _check(backend == "native" and np.allclose(w_sign[0, :], [2.0, 1.0], atol=1e-10), "Huber-NNLS signed target mismatch")

    A_m = rng.uniform(0.1, 2.0, size=(40, 4))
    w_true = np.array([[0.4, 0.1], [0.3, 0.5], [0.2, 0.0], [0.1, 0.4]])
    B_m = A_m @ w_true + rng.normal(0.0, 0.05, size=(40, 2))
    B_m[0, 0] += 5.0
    w_ref, _, _ = huber_nnls_batch(A_m, B_m, c_huber=1.8, use_native=True)
    w_sc_both, _, _ = huber_nnls_batch(1e-8 * A_m, 1e-8 * B_m, c_huber=1.8, use_native=True)
    w_sc_b, _, _ = huber_nnls_batch(A_m, 1e-8 * B_m, c_huber=1.8, use_native=True)
    err_both = float(np.max(np.abs(w_ref - w_sc_both)))
    err_b = float(np.max(np.abs(w_sc_b / 1e-8 - w_ref)))
    _check(err_both < 1e-10 and err_b < 1e-10, "Huber-NNLS scale invariance failed")

    w_clean = np.array([[0.5], [0.25], [0.15], [0.10]])
    B_spike = A_m @ w_clean
    B_spike[-1, 0] += 1e9
    w_sp, _, _ = huber_nnls_batch(A_m, B_spike, c_huber=1.8, use_native=True)
    spike_err = float(np.max(np.abs(w_sp[0, :] - w_clean[:, 0])))
    _check(spike_err < 1e-4, f"Huber-NNLS spike error {spike_err}")
    return {
        "backend": backend,
        "rescale_1e8_both_err": err_both,
        "rescale_1e8_b_err": err_b,
        "spike_1e9_err": spike_err,
    }


def _gate_10_bb_splicing_n61() -> dict[str, Any]:
    from .plugins.splicing import bb_huber_moments_vec
    from .splicing_backend import bb_huber_moments_native, splicing_native_available

    _check(splicing_native_available(), "libquickmaffs_splicing.so not loaded")
    n0, psi0, rho0, c0 = 61, 0.001, 0.0001, 1.8
    pk = _exact_bb_pmf(n0, psi0, rho0)
    k = np.arange(n0 + 1, dtype=np.float64)
    v0 = n0 * psi0 * (1.0 - psi0) * (1.0 + (n0 - 1.0) * rho0)
    r0 = (k - n0 * psi0) / math.sqrt(v0)
    pr0 = np.clip(r0, -c0, c0)
    ex_a, ex_m, ex_q2 = float(np.sum(pk * pr0)), float(np.sum(pk * pr0 * r0)), float(np.sum(pk * pr0 * pr0))

    py_a, py_m, py_q2 = bb_huber_moments_vec(np.array([61.0]), np.array([0.001]), np.array([0.0001]), c=c0)
    na_a, na_m, na_q2 = bb_huber_moments_native(np.array([61.0]), np.array([0.001]), np.array([0.0001]), c=c0)
    na_ar, na_mr, na_qr = bb_huber_moments_native(np.array([61.0]), np.array([0.999]), np.array([0.0001]), c=c0)

    max_err = max(
        abs(float(na_a[0]) - ex_a),
        abs(float(na_m[0]) - ex_m),
        abs(float(na_q2[0]) - ex_q2),
        abs(float(py_a[0]) - ex_a),
        abs(float(py_m[0]) - ex_m),
        abs(float(py_q2[0]) - ex_q2),
        abs(float(na_ar[0]) + ex_a),
        abs(float(na_mr[0]) - ex_m),
        abs(float(na_qr[0]) - ex_q2),
    )
    _check(max_err < 1e-12, f"BB splicing n=61 max_err {max_err}")
    return {
        "a": float(na_a[0]),
        "m": float(na_m[0]),
        "q2": float(na_q2[0]),
        "max_abs_err": float(max_err),
    }


def _gate_11_csr_vs_dense_parity() -> dict[str, Any]:
    from .plugins.singlecell import fit_huber_nb_csr_native, sparse_native_available
    from .native_backend import fit_huber_nb_glm_native

    _check(sparse_native_available(), "libquickmaffs_sparse.so not loaded")
    rng = np.random.default_rng(4242)
    G, N = 60, 120
    X = np.column_stack([np.ones(N), np.repeat([0.0, 1.0], N // 2), rng.normal(0.0, 1.0, N)])
    contrast = np.array([0.0, 1.0, 0.0])
    groups = np.repeat([0, 1], N // 2).astype(np.int32)
    clusters = np.repeat(np.arange(12, dtype=np.int32), 10)
    log_off = rng.normal(0.0, 0.25, N)
    mu = np.exp(rng.uniform(-3.0, -0.2, (G, 1)) + log_off[None, :])
    Y = rng.negative_binomial(0.5, 0.5 / (0.5 + mu)).astype(np.float64)
    Y_csr = _PureVerifyCSR(Y)

    d_fit = fit_huber_nb_glm_native(Y, X, log_off, contrast, groups=groups, clusters=clusters, c_huber=1.8, fast_moments=False)
    s_fit = fit_huber_nb_csr_native(
        Y_csr, X, log_off, contrast, groups=groups, clusters=clusters, c_huber=1.8, use_sample_weights=True, fast_moments=False
    )
    diffs = {
        k: float(np.max(np.abs(d_fit[k] - s_fit[k])))
        for k in ("beta", "lfc_log2", "se_log2", "se_model_log2", "df_eff", "p_raw", "phi_group")
    }
    for k, val in diffs.items():
        _check(val < 5e-12, f"CSR vs dense {k} mismatch: {val}")

    # Also check fast_moments=True ultra-low-mu j2==0 closed form & no Poisson runaway
    N_p = 600
    X_p = np.column_stack([np.ones(N_p), np.repeat([0.0, 1.0], N_p // 2)])
    c_p = np.array([0.0, 1.0])
    Y_p = rng.poisson(0.05, size=(12, N_p)).astype(np.float64)
    Y_p[0] = 0.0
    Y_p[0, [5, 42, 310, 480]] = 1.0
    Y_p[1] = 0.0
    Y_p[1, :28] = 1.0
    Y_p[1, 28] = 2.0
    Y_p_csr = _PureVerifyCSR(Y_p)
    sp_fast = fit_huber_nb_csr_native(Y_p_csr, X_p, np.zeros(N_p), c_p, c_huber=1.8, fast_moments=True)
    sp_ex = fit_huber_nb_csr_native(Y_p_csr, X_p, np.zeros(N_p), c_p, c_huber=1.8, fast_moments=False)
    j2_diff = abs(float(sp_fast["lfc_log2"][0] - sp_ex["lfc_log2"][0]))
    _check(j2_diff < 1e-10 and float(sp_fast["phi_group"][1, 0]) < 1e-3, "sparse low-mu guard mismatch")
    return {
        "max_abs_diff_lfc": diffs["lfc_log2"],
        "max_abs_diff_se": diffs["se_log2"],
        "max_abs_diff_p": diffs["p_raw"],
        "j2_zero_lfc_diff": j2_diff,
        "low_mu_pois_phi": float(sp_fast["phi_group"][1, 0]),
    }


def _gate_12_zero_scipy_run_de() -> dict[str, Any]:
    root = _repo_root()
    code = f"""
import sys
sys.path.insert(0, {str(root)!r})

class BlockSciPy:
    def find_spec(self, fullname, path, target=None):
        if fullname == 'scipy' or fullname.startswith('scipy.'):
            raise ImportError(f'Blocked scipy import: {{fullname}}')
        return None

sys.meta_path.insert(0, BlockSciPy())
import numpy as np
from quickmaffs import run_de

rng = np.random.default_rng(77)
G, N = 120, 40
grp = np.array([0]*20 + [1]*20)
X = np.column_stack([np.ones(N), grp.astype(float)])
c = np.array([0.0, 1.0])
mu = np.full((G, N), 50.0)
mu[:15, grp == 1] *= 3.0
Y = rng.poisson(rng.gamma(5.0, mu / 5.0)).astype(float)
res = run_de(Y, X, c, groups=grp, add_pca_be=True, n_perm_cert=2, case_mask=(grp==1), ctrl_mask=(grp==0))
if 'scipy' in sys.modules:
    raise AssertionError('scipy imported in zero-scipy run_de')
if not (np.all(np.isfinite(res['p_scale'])) and np.all(np.isfinite(res['gamma_star']))):
    raise AssertionError('non-finite p_scale/gamma_star in zero-scipy run_de')
tp = int(np.sum(res['q_scale'][:15] <= 0.05))
if tp < 12:
    raise AssertionError(f'zero-scipy run_de low recall tp={{tp}}/15')
print(f'ZERO_SCIPY_OK tp={{tp}}/15')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=30)
    _check(
        proc.returncode == 0 and "ZERO_SCIPY_OK" in proc.stdout,
        f"zero-scipy run_de failed: {proc.stderr or proc.stdout}",
    )
    return {"subprocess_stdout": proc.stdout.strip(), "scipy_imported": False}


def _gate_13_ihw_zero_leakage_and_budget() -> dict[str, Any]:
    from .ihw import (
        _assign_covariate_bins,
        _stratified_fold_partition,
        _waterfill_grenander_weights,
        ihw_adjust,
    )

    # 1. Fast synthetic informative-covariate panel: fold mean-1 budget & zero out-of-fold leakage
    rng = np.random.default_rng(1313)
    m, n_folds, seed = 1000, 5, 11
    cov = np.linspace(0.0, 10.0, m)
    p = rng.uniform(0.0, 1.0, size=m)
    high = cov >= 8.0
    p[high] = rng.beta(0.15, 25.0, size=int(np.sum(high)))

    res = ihw_adjust(p, cov, alpha=0.05, n_folds=n_folds, seed=seed)
    _check(
        (not res["used_fallback"])
        and res["n_bins"] >= 2
        and bool(np.all(np.isfinite(res["weights"])))
        and bool(np.all(res["weights"] >= 0.0)),
        "IHW unexpectedly fell back or produced invalid weights on informative panel",
    )

    bins, n_bins = _assign_covariate_bins(cov, n_bins=None, min_bin_size=150, n_folds=n_folds)
    folds = _stratified_fold_partition(bins, n_bins, n_folds, np.random.default_rng(seed))
    max_fold_err = max(abs(float(np.mean(res["weights"][folds == k])) - 1.0) for k in range(n_folds))
    _check(max_fold_err < 1e-12, f"IHW fold mean-1 budget error {max_fold_err:.3e} >= 1e-12")

    p_pert = p.copy()
    f0 = folds == 0
    p_pert[f0] = 1e-12
    res_pert = ihw_adjust(p_pert, cov, alpha=0.05, n_folds=n_folds, seed=seed)
    _check(bool(np.array_equal(res["weights"][f0], res_pert["weights"][f0])), "IHW out-of-fold leakage detected")

    w_high = float(np.mean(res["weights"][high]))
    w_low = float(np.mean(res["weights"][~high]))
    _check(w_high > w_low * 1.5, f"IHW failed to prioritize informative covariate ({w_high:.3f} vs {w_low:.3f})")

    # 2. Zero-weight p == 0 safety (zero-weight hypotheses MUST map to p_weighted == 1.0 and never reject)
    rng_z = np.random.default_rng(909)
    n0, n1 = 1500, 500
    cov_z = np.concatenate([np.zeros(n0), np.ones(n1)])
    p_bin0 = rng_z.uniform(0.5, 1.0, size=n0)
    p_bin1 = np.concatenate([
        rng_z.uniform(0.0108, 0.0118, size=120),
        rng_z.uniform(0.05, 0.40, size=n1 - 120),
    ])
    rng_z.shuffle(p_bin1)
    p_z = np.concatenate([p_bin0, p_bin1])
    p_z[0] = 0.0
    p_z[n0] = 0.0
    res_z = ihw_adjust(p_z, cov_z, alpha=0.05, seed=0)
    zero_w = res_z["weights"] == 0.0
    _check(
        bool(np.any(zero_w))
        and float(res_z["weights"][0]) == 0.0
        and float(res_z["p_weighted"][0]) == 1.0
        and (not bool(res_z["rejected"][0]))
        and bool(np.all(res_z["p_weighted"][zero_w] == 1.0))
        and bool(np.all(~res_z["rejected"][zero_w])),
        "IHW zero-weight p==0 safety violated",
    )

    # 3. Grenander water-filling exact feasibility-boundary optimality
    w_bnd1 = _waterfill_grenander_weights(
        np.array([0.013, float(np.nextafter(0.013, 1.0))]),
        np.array([0, 1]),
        n_bins=2,
        alpha=0.013,
    )
    w_bnd2 = _waterfill_grenander_weights(
        np.array([0.05, 1.0, 1.0, 1.0, 1.0]),
        np.array([0, 1, 1, 1, 1]),
        n_bins=2,
        alpha=0.05,
    )
    _check(
        bool(np.all(np.isfinite(w_bnd1))) and bool(np.all(np.isfinite(w_bnd2))),
        "Grenander boundary weights contain non-finite values",
    )
    bnd_err1 = float(np.max(np.abs(w_bnd1 - np.array([2.0, 0.0]))))
    bnd_err2 = float(np.max(np.abs(w_bnd2 - np.array([5.0, 0.0]))))
    bnd_err = max(bnd_err1, bnd_err2)
    _check(bnd_err1 < 1e-12 and bnd_err2 < 1e-12, f"Grenander boundary optimality error {bnd_err:.3e}")

    return {
        "max_fold_budget_err": float(max_fold_err),
        "zero_leakage_exact": True,
        "zero_weight_p0_weighted": float(res_z["p_weighted"][0]),
        "grenander_boundary_err": float(bnd_err),
        "high_vs_low_weight_ratio": float(w_high / max(w_low, 1e-12)),
    }


def _gate_14_pathway_vif_and_shift_invariance() -> dict[str, Any]:
    from .plugins.pathway import run_pathway_enrichment

    rng = np.random.default_rng(1414)
    G, N = 80, 24
    grp = np.r_[np.zeros(N // 2), np.ones(N // 2)]
    X = np.column_stack([np.ones(N), grp])
    c = np.array([0.0, 1.0])

    R = rng.standard_normal((G, N))
    shared = rng.standard_normal(N)
    R[:20] = 0.8 * shared[None, :] + 0.6 * R[:20]

    genes = [f"G{i}" for i in range(G)]
    lfc = rng.normal(0.0, 0.4, size=G)
    lfc[:20] += 1.2
    se = rng.uniform(0.08, 0.35, size=G)
    df = np.full(G, float(N - 2))
    gsets = {"S": genes[:20], "Sc": genes[20:]}

    res_base = run_pathway_enrichment(
        genes,
        gsets,
        lfc_log2=lfc,
        se_comp_log2=se,
        df_eff=df,
        residuals=R,
        design_X=X,
        contrast=c,
        mode=("self_contained", "competitive"),
    )
    res_shift = run_pathway_enrichment(
        genes,
        gsets,
        lfc_log2=lfc + 10.0,
        se_comp_log2=se,
        df_eff=df,
        residuals=R,
        design_X=X,
        contrast=c,
        mode="competitive",
    )

    # 1. Exact S <-> S^c competitive CAMERA-VIF symmetry (anchored to nonzero signal)
    t_s = float(res_base["competitive"]["t_stat"][0])
    t_sc = float(res_base["competitive"]["t_stat"][1])
    p_base_c = np.asarray(res_base["competitive"]["p_value"], dtype=np.float64)
    p_shift_c = np.asarray(res_shift["competitive"]["p_value"], dtype=np.float64)
    t_base_c = np.asarray(res_base["competitive"]["t_stat"], dtype=np.float64)
    t_shift_c = np.asarray(res_shift["competitive"]["t_stat"], dtype=np.float64)
    _check(
        math.isfinite(t_s)
        and math.isfinite(t_sc)
        and abs(t_s) > 1.5
        and bool(np.all(np.isfinite(p_base_c)))
        and bool(np.all(np.isfinite(p_shift_c)))
        and bool(np.all(np.isfinite(t_shift_c)))
        and float(p_base_c[0]) < 0.25,
        f"Pathway competitive statistic degenerate/non-finite: t_s={t_s}, p={p_base_c[0]}",
    )
    sym_t_err = abs(t_s + t_sc)
    sym_p_err = abs(float(p_base_c[0]) - float(p_base_c[1]))
    _check(sym_t_err < 1e-12 and sym_p_err < 1e-12, f"S<->Sc symmetry error t={sym_t_err:.3e}, p={sym_p_err:.3e}")

    # 2. Exact +10.0 log2 global-shift invariance of competitive p-values
    shift_p_err = float(np.max(np.abs(p_base_c - p_shift_c)))
    shift_t_err = float(np.max(np.abs(t_base_c - t_shift_c)))
    _check(shift_p_err < 1e-12 and shift_t_err < 1e-12, f"+10.0 shift invariance error p={shift_p_err:.3e}")

    # 3. VIF > 1 variance inflation on correlated genes
    vif_s = float(res_base["vif"][0])
    se_corr = float(res_base["self_contained"]["se_comp_log2"][0])
    se_indep = float(res_base["self_contained"]["se_indep_log2"][0])
    _check(
        math.isfinite(vif_s)
        and math.isfinite(se_corr)
        and math.isfinite(se_indep)
        and 5.0 < vif_s <= 20.0
        and se_corr > se_indep * 2.0,
        f"Expected finite correlated VIF in (5, 20] & SE inflation, got VIF={vif_s:.3f}",
    )

    return {
        "sym_t_abs_err": float(sym_t_err),
        "shift_10_p_max_err": float(shift_p_err),
        "correlated_vif": float(vif_s),
        "se_inflation_ratio": float(se_corr / se_indep),
    }


def _gate_15_dispersion_mean_invariance_and_native() -> dict[str, Any]:
    from .dispersion_test import (
        _eval_disp_q2_and_r2m,
        _solve_raw_dispersions,
        test_differential_dispersion,
    )
    from .huber_nb import fit_huber_nb_glm
    from .native_backend import diff_disp_solve_native, disp_q2_r2m_native, has_core_symbol

    _check(
        has_core_symbol("quickmaffs_diff_disp_solve_f64") and has_core_symbol("quickmaffs_disp_q2_r2m_f64"),
        "Native differential dispersion symbols missing from libquickmaffs_core.so",
    )

    # 1. True 0.0 Poisson boundary (exact zero-score solver guard & Poisson panel)
    y_19 = np.full((1, 19), 3.0, dtype=np.float64)
    mu_19 = np.full((1, 19), 3.5, dtype=np.float64)
    h_19 = np.zeros((1, 19), dtype=np.float64)
    elig_19 = np.array([True], dtype=bool)
    phi_bd_nat = float(diff_disp_solve_native(y_19, mu_19, h_19, elig_19, c_disp=0.01)[0])
    phi_bd_py = float(_solve_raw_dispersions(y_19, mu_19, h_19, elig_19, c_disp=0.01, use_native=False)[0])
    _check(phi_bd_nat == 0.0 and phi_bd_py == 0.0, f"Poisson 0.0 boundary failed: nat={phi_bd_nat}, py={phi_bd_py}")

    rng = np.random.default_rng(1515)
    # 2. Exact native vs pure-NumPy < 1e-12 parity
    G_p, n_arm = 8, 8
    N_p = 2 * n_arm
    grp_p = np.array([0] * n_arm + [1] * n_arm, dtype=np.int64)
    X_p = np.column_stack([np.ones(N_p), grp_p.astype(np.float64)])
    log_off_p = rng.normal(0.0, 0.2, size=N_p)
    log_off_p -= float(np.mean(log_off_p))
    mu0 = np.concatenate([rng.uniform(0.5, 4.0, 3), rng.uniform(10.0, 120.0, G_p - 3)])
    phi_r = np.exp(rng.uniform(math.log(1e-3), math.log(0.8), G_p))
    phi_a = np.where(np.arange(G_p) % 3 == 0, phi_r * 2.5, phi_r)
    Y_p = np.empty((G_p, N_p), dtype=np.float64)
    for j in range(N_p):
        ph = phi_r if j < n_arm else phi_a
        mj = mu0 * math.exp(float(log_off_p[j]))
        Y_p[:, j] = rng.poisson(rng.gamma(1.0 / ph, ph * mj))

    mu_grid = np.maximum(mu0[:, None] * np.exp(log_off_p[None, :]), 1e-6)
    phi_grid = np.concatenate([[0.0, 1e-4], phi_r[2:]])
    q2_nat, r2m_nat = disp_q2_r2m_native(mu_grid, phi_grid, c_disp=2.5, return_r2m=True, n_threads=2)
    q2_py, r2m_py = _eval_disp_q2_and_r2m(mu_grid, phi_grid[:, None], c_disp=2.5, use_native=False)
    _check(
        bool(np.all(np.isfinite(q2_nat)))
        and bool(np.all(np.isfinite(q2_py)))
        and bool(np.all(np.isfinite(r2m_nat)))
        and bool(np.all(np.isfinite(r2m_py))),
        "disp q2/r2m produced non-finite values",
    )
    q2_err = float(np.max(np.abs(q2_nat - q2_py)))
    r2m_err = float(np.max(np.abs(r2m_nat - r2m_py)))
    kern_err = max(q2_err, r2m_err)
    _check(q2_err < 1e-12 and r2m_err < 1e-12, f"disp q2/r2m native vs Python error q2={q2_err:.3e}, r2m={r2m_err:.3e}")

    hat_h = np.full((G_p, N_p), 1.0 / n_arm, dtype=np.float64)
    elig_p = np.ones(G_p, dtype=bool)
    sol_nat = diff_disp_solve_native(Y_p, mu_grid, hat_h, elig_p, c_disp=2.5, n_threads=1)
    sol_py = _solve_raw_dispersions(Y_p, mu_grid, hat_h, elig_p, c_disp=2.5, use_native=False)
    _check(bool(np.all(np.isfinite(sol_nat))) and bool(np.all(np.isfinite(sol_py))), "diff_disp_solve produced non-finite values")
    sol_err = float(np.max(np.abs(sol_nat - sol_py) / np.maximum(np.maximum(np.abs(sol_nat), np.abs(sol_py)), 1.0)))
    _check(sol_err < 1e-12, f"diff_disp_solve native vs Python error {sol_err:.3e}")

    # Genuine OpenMP thread determinism: tile to 128 genes (>= 4 static chunks of 32)
    Y_mt = np.tile(Y_p, (16, 1))
    mu_mt = np.tile(mu_grid, (16, 1))
    h_mt = np.tile(hat_h, (16, 1))
    elig_mt = np.ones(Y_mt.shape[0], dtype=bool)
    sol_mt1 = diff_disp_solve_native(Y_mt, mu_mt, h_mt, elig_mt, c_disp=2.5, n_threads=1)
    sol_mt4 = diff_disp_solve_native(Y_mt, mu_mt, h_mt, elig_mt, c_disp=2.5, n_threads=4)
    _check(bool(np.all(np.isfinite(sol_mt1))) and bool(np.array_equal(sol_mt1, sol_mt4)), "diff_disp_solve_native OpenMP thread non-determinism")

    fit_p = fit_huber_nb_glm(
        Y_p, X_p, log_off_p, np.array([0.0, 1.0]), groups=grp_p, fast_moments=False, backend="native", return_fitted=True
    )
    res_nat = test_differential_dispersion(
        Y_p, X_p, grp_p, (0, 1), log_offset=log_off_p, fit=fit_p, backend="native", n_threads=2
    )
    res_py = test_differential_dispersion(
        Y_p, X_p, grp_p, (0, 1), log_offset=log_off_p, fit=fit_p, backend="python"
    )
    _check(
        bool(np.array_equal(res_nat["testable"], res_py["testable"])) and bool(np.all(res_nat["testable"])),
        "test_differential_dispersion testable mask mismatch",
    )
    e2e_err = 0.0
    for k in ("phi_ref", "phi_alt", "phi_pooled", "z_diff", "df_eff"):
        a, b = res_nat[k], res_py[k]
        _check(bool(np.all(np.isfinite(a))) and bool(np.all(np.isfinite(b))), f"Non-finite values in dispersion {k}")
        sc = np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.0)
        key_err = float(np.max(np.abs(a - b) / sc))
        _check(key_err < 1e-12, f"test_differential_dispersion native vs Python error in {k}: {key_err:.3e}")
        e2e_err = max(e2e_err, key_err)
    _check(
        bool(np.all(np.isfinite(res_nat["p_disp"]))) and bool(np.all(np.isfinite(res_py["p_disp"]))),
        "Non-finite p_disp in native/Python parity",
    )
    p_disp_err = float(np.max(np.abs(res_nat["p_disp"] - res_py["p_disp"])))
    _check(p_disp_err < 1e-9, f"test_differential_dispersion p_disp parity error {p_disp_err:.3e}")

    # 3. Mean-shift invariance: 8x mean shift (10 -> 80) at constant phi=0.2 stays null (plus phi=0 Poisson check)
    G_8x, n_8x = 160, 12
    N_8x = 2 * n_8x
    grp_8x = np.array([0] * n_8x + [1] * n_8x, dtype=np.int64)
    X_8x = np.column_stack([np.ones(N_8x), grp_8x.astype(np.float64)])
    off_8x = np.zeros(N_8x, dtype=np.float64)

    Y_8x = np.empty((G_8x, N_8x), dtype=np.float64)
    for j in range(N_8x):
        mj = 10.0 if j < n_8x else 80.0
        Y_8x[:, j] = rng.poisson(rng.gamma(5.0, 0.2 * mj, size=G_8x))
    res_8x = test_differential_dispersion(Y_8x, X_8x, grp_8x, (0, 1), log_offset=off_8x, backend="native")
    tm_8x = res_8x["testable"]
    p_8x = res_8x["p_disp"][tm_8x]
    q_8x = res_8x["q_disp"][tm_8x]
    _check(
        float(np.mean(tm_8x)) > 0.95
        and bool(np.all(np.isfinite(p_8x)))
        and bool(np.all((p_8x >= 0.0) & (p_8x <= 1.0)))
        and bool(np.all(np.isfinite(q_8x)))
        and bool(np.all((q_8x >= 0.0) & (q_8x <= 1.0))),
        "8x mean-shift null produced invalid p/q values",
    )
    type1_8x = float(np.mean(p_8x <= 0.05))
    fp_8x = int(np.sum(q_8x < 0.05))
    _check(
        type1_8x <= 0.08 and fp_8x == 0,
        f"8x mean-shift invariance violated: type1={type1_8x:.4f}, fp={fp_8x}",
    )

    Y_pois = np.empty((60, N_8x), dtype=np.float64)
    Y_pois[:, :n_8x] = rng.poisson(10.0, size=(60, n_8x))
    Y_pois[:, n_8x:] = rng.poisson(80.0, size=(60, n_8x))
    res_pois = test_differential_dispersion(Y_pois, X_8x, grp_8x, (0, 1), log_offset=off_8x, backend="native")
    tm_p = res_pois["testable"]
    p_pois = res_pois["p_disp"][tm_p]
    q_pois = res_pois["q_disp"][tm_p]
    _check(
        float(np.mean(tm_p)) > 0.95
        and bool(np.all(np.isfinite(p_pois)))
        and bool(np.all((p_pois >= 0.0) & (p_pois <= 1.0)))
        and bool(np.all(np.isfinite(q_pois)))
        and bool(np.all((q_pois >= 0.0) & (q_pois <= 1.0))),
        "Poisson 8x null produced invalid p/q values",
    )
    pois_zero_hits = int(np.sum(res_pois["phi_pooled"][tm_p] == 0.0))
    pois_fp = int(np.sum(q_pois < 0.05))
    _check(pois_zero_hits > 0 and pois_fp == 0, f"Poisson 8x null failed: zero_hits={pois_zero_hits}, fp={pois_fp}")

    return {
        "poisson_boundary_phi": float(phi_bd_nat),
        "native_vs_py_kernel_err": float(kern_err),
        "native_vs_py_solver_err": float(sol_err),
        "native_vs_py_e2e_err": float(e2e_err),
        "shift_8x_type1": float(type1_8x),
        "shift_8x_fdr_fp": int(fp_8x),
    }


def _gate_16_multicontrast_htz_glq_invariance() -> dict[str, Any]:
    from .huber_nb import fit_huber_nb_glm
    from .multicontrast import f_sf, run_multicontrast_cr2

    # 1. Pure-NumPy f_sf(1, 1e10, 1e10) == 0.5 and boundary checks
    f_half = float(f_sf(1.0, 1e10, 1e10))
    f_half_err = abs(f_half - 0.5)
    _check(
        f_half_err < 1e-13 and float(f_sf(0.0, 3.0, 10.0)) == 1.0 and float(f_sf(np.inf, 3.0, 10.0)) == 0.0,
        f"f_sf(1, 1e10, 1e10) error {f_half_err:.3e}",
    )

    rng = np.random.default_rng(1616)
    # 2. Exact q = 1 identity (F == t^2, p_omnibus == p_raw) on clustered CR2
    G, N1 = 24, 16
    arm1 = np.array([0] * 8 + [1] * 8, dtype=np.int64)
    X1 = np.column_stack([np.ones(N1), arm1.astype(np.float64)])
    cl1 = np.repeat(np.arange(8, dtype=np.int32), 2)
    off1 = np.zeros(N1, dtype=np.float64)
    c1 = np.array([0.0, 1.0], dtype=np.float64)
    base1 = rng.lognormal(3.5, 0.5, size=(G, 1))
    mu1 = np.repeat(base1, N1, axis=1)
    mu1[:6, 8:] *= 2.5
    Y1 = rng.poisson(rng.gamma(1.0 / 0.15, 0.15 * mu1)).astype(np.float64)

    ref1 = fit_huber_nb_glm(
        Y1, X1, off1, c1, groups=arm1, clusters=cl1, c_huber=np.inf, eb_small_n_threshold=0.0, backend="native", return_fitted=True
    )
    mc1 = run_multicontrast_cr2(
        Y1, X1, c1, log_offset=off1, groups=arm1, clusters=cl1, c_huber=np.inf, eb_small_n_threshold=0.0, fit=ref1
    )
    tm1 = ref1["testable"] & mc1["testable"]
    _check(
        bool(np.all(tm1))
        and bool(np.all(np.isfinite(mc1["F_stat"])))
        and bool(np.all(np.isfinite(ref1["t_stat"])))
        and bool(np.all(np.isfinite(mc1["contrast_t_stat"][:, 0])))
        and bool(np.all(np.isfinite(mc1["p_omnibus"])))
        and bool(np.all(np.isfinite(ref1["p_raw"])))
        and bool(np.all(np.isfinite(mc1["contrast_p_raw"][:, 0]))),
        "Expected all q=1 genes testable and finite",
    )
    q1_f_ext = float(np.max(np.abs(mc1["F_stat"][tm1] - ref1["t_stat"][tm1] ** 2)))
    q1_f_int = float(np.max(np.abs(mc1["F_stat"][tm1] - mc1["contrast_t_stat"][tm1, 0] ** 2)))
    q1_p_ext = float(np.max(np.abs(mc1["p_omnibus"][tm1] - ref1["p_raw"][tm1])))
    q1_p_int = float(np.max(np.abs(mc1["p_omnibus"][tm1] - mc1["contrast_p_raw"][tm1, 0])))
    q1_f_err = max(q1_f_ext, q1_f_int)
    q1_p_err = max(q1_p_ext, q1_p_int)
    _check(
        q1_f_ext < 1e-10 and q1_f_int < 1e-12 and q1_p_ext < 1e-10 and q1_p_int < 1e-12,
        f"q=1 identity mismatch: F_ext={q1_f_ext:.3e}, F_int={q1_f_int:.3e}, p_ext={q1_p_ext:.3e}, p_int={q1_p_int:.3e}",
    )

    # 3. Exact GL(2) row-space invariance (max |F diff| < 1e-11) on 3-arm clustered CR2
    N2 = 18
    arm2 = np.repeat(np.arange(3, dtype=np.int64), 6)
    X2 = np.column_stack([np.ones(N2), (arm2 == 1).astype(np.float64), (arm2 == 2).astype(np.float64)])
    cl2 = np.tile(np.arange(6, dtype=np.int32), 3)
    off2 = np.zeros(N2, dtype=np.float64)
    mu2 = np.repeat(rng.lognormal(3.6, 0.4, size=(G, 1)), N2, axis=1)
    mu2[:6, arm2 == 2] *= 2.2
    Y2 = rng.poisson(rng.gamma(1.0 / 0.15, 0.15 * mu2)).astype(np.float64)

    C2 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    M = np.array([[2.3, -1.4], [0.7, 1.9]], dtype=np.float64)
    r_base = run_multicontrast_cr2(Y2, X2, C2, log_offset=off2, clusters=cl2)
    r_gl2 = run_multicontrast_cr2(Y2, X2, M @ C2, log_offset=off2, clusters=cl2, fit=r_base["fit"])
    _check(
        r_base["q_eff"] == 2
        and r_gl2["q_eff"] == 2
        and bool(np.array_equal(r_base["testable"], r_gl2["testable"]))
        and bool(np.all(r_base["testable"]))
        and bool(np.all(np.isfinite(r_base["F_stat"])))
        and bool(np.all(np.isfinite(r_gl2["F_stat"])))
        and bool(np.all(np.isfinite(r_base["p_omnibus"])))
        and bool(np.all(np.isfinite(r_gl2["p_omnibus"])))
        and bool(np.all(np.isfinite(r_base["df2"])))
        and bool(np.all(np.isfinite(r_gl2["df2"])))
        and float(np.max(r_base["F_stat"])) > 5.0
        and float(np.min(r_base["p_omnibus"])) < 0.05,
        "GL(2) testability, finiteness, or nonzero signal anchor failed",
    )
    gl2_f_err = float(np.max(np.abs(r_base["F_stat"] - r_gl2["F_stat"])))
    gl2_p_err = float(np.max(np.abs(r_base["p_omnibus"] - r_gl2["p_omnibus"])))
    gl2_df2_err = float(np.max(np.abs(r_base["df2"] - r_gl2["df2"])))
    _check(
        gl2_f_err < 1e-11 and gl2_p_err < 1e-11 and gl2_df2_err < 1e-11,
        f"GL(2) row-space invariance failed: F={gl2_f_err:.3e}, p={gl2_p_err:.3e}, df2={gl2_df2_err:.3e}",
    )

    return {
        "f_sf_half_abs_err": float(f_half_err),
        "q1_f_vs_t2_max_err": float(q1_f_err),
        "q1_p_max_err": float(q1_p_err),
        "gl2_f_max_err": float(gl2_f_err),
        "gl2_p_max_err": float(gl2_p_err),
    }


def _gate_17_latent_cluster_and_tost_equivalence() -> dict[str, Any]:
    from .multicontrast import detect_latent_clusters
    from .native_backend import has_core_symbol
    from .scale import test_equivalence

    rng = np.random.default_rng(1717)

    # 1. detect_latent_clusters heteroskedastic independent null silence (warning == False)
    X12 = np.column_stack([np.ones(12), np.array([0] * 6 + [1] * 6, dtype=np.float64)])
    Z_het = rng.standard_normal((600, 12))
    Z_het[:, 0] *= 8.0
    diag_het = detect_latent_clusters(Z_het, X12)
    _check(diag_het["warning"] is False, f"Heteroskedastic null triggered warning: {diag_het['message']}")

    # 2. detect_latent_clusters 3-block latent structure recovery (warning == True)
    X18 = np.column_stack([np.ones(18), np.array([0] * 9 + [1] * 9, dtype=np.float64)])
    block_ids = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    base = rng.lognormal(3.6, 0.5, size=(600, 1))
    b_eff = rng.normal(0.0, 0.8, size=(600, 3))
    mu_blk = base * np.exp(b_eff[:, block_ids])
    Y_blk = rng.poisson(rng.gamma(1.0 / 0.12, 0.12 * mu_blk)).astype(np.float64)
    diag_blk = detect_latent_clusters(Y_blk, X18)
    expected_blocks = {(0, 1, 2, 9, 10, 11), (3, 4, 5, 12, 13, 14), (6, 7, 8, 15, 16, 17)}
    found_blocks = {tuple(cl) for cl in diag_blk["suspected_clusters"]}
    max_exc_corr = float(diag_blk["max_excess_corr"])
    _check(
        diag_blk["warning"] is True
        and diag_blk["n_suspected_blocks"] == 3
        and math.isfinite(max_exc_corr)
        and 0.35 < max_exc_corr <= 1.0
        and found_blocks == expected_blocks,
        f"Latent block recovery failed: warn={diag_blk['warning']}, corr={max_exc_corr}, blocks={found_blocks}",
    )

    # 3. test_equivalence (TOST) exact gamma_scale monotonicity, positive decision & gamma_scale=inf -> equivalent=False
    _check(has_core_symbol("quickmaffs_scale_propagated_pvalues_f64"), "Native scale-pvalues symbol missing for TOST parity")
    gammas = (0.0, 0.05, 0.15, 0.30, 0.60, 1.50)
    tost_runs = [
        test_equivalence(np.array([0.05]), np.array([0.06]), np.array([25.0]), 0.5, gamma_scale=g)
        for g in gammas
    ]
    ps = [float(r["p_equiv"][0]) for r in tost_runs]
    _check(
        all(math.isfinite(pv) for pv in ps)
        and all(ps[i] < ps[i + 1] for i in range(len(ps) - 1))
        and ps[0] < 1e-6
        and bool(tost_runs[0]["equivalent"][0]) is True
        and ps[-1] < 0.5,
        f"TOST gamma_scale strict monotonicity or positive decision violated: {ps}",
    )
    p_nat = float(
        test_equivalence(np.array([0.05]), np.array([0.06]), np.array([25.0]), 0.5, gamma_scale=0.25, use_native=True)["p_equiv"][0]
    )
    p_py = float(
        test_equivalence(np.array([0.05]), np.array([0.06]), np.array([25.0]), 0.5, gamma_scale=0.25, use_native=False)["p_equiv"][0]
    )
    tost_parity_err = abs(p_nat - p_py)
    _check(math.isfinite(p_nat) and math.isfinite(p_py) and tost_parity_err < 1e-10, f"TOST native vs Python mismatch {tost_parity_err:.3e}")

    r_inf = test_equivalence(
        np.array([0.0, 2.0]), np.array([0.05, 0.05]), np.array([20.0, 20.0]), 0.5, gamma_scale=np.inf
    )
    _check(
        bool(np.array_equal(r_inf["p_equiv"], np.array([0.5, 0.5])))
        and bool(np.all(~r_inf["equivalent"]))
        and bool(np.all(np.isposinf(r_inf["se_total_log2"]))),
        "TOST gamma_scale=inf guard failed",
    )

    return {
        "het_null_warning": bool(diag_het["warning"]),
        "blocks_recovered": int(diag_blk["n_suspected_blocks"]),
        "block_max_excess_corr": float(max_exc_corr),
        "tost_monotone_ok": True,
        "tost_native_py_err": float(tost_parity_err),
        "tost_inf_equivalent_any": bool(np.any(r_inf["equivalent"])),
    }


def _gate_18_multiomic_wild_boot_and_subtypes() -> dict[str, Any]:
    from .mash import mash_cr2
    from .native_backend import wild_cluster_pvalues
    from .plugins.multiomic import combine_modalities
    from .subtypes import test_location_scale

    # 1. combine_modalities analytical R_scale attenuation & 3-assay Cauchy order invariance
    g1 = {"lfc_log2": [2.0], "se_log2": [1.0]}
    g2 = {"lfc_log2": [2.0], "se_log2": [1.0]}
    c_att = combine_modalities({"a": g1, "b": g2}, paired_corr=-0.9, gamma_scales={"a": 1.0, "b": 1.0})
    p_exact_att = math.erfc((4.0 / math.sqrt(2.2)) / math.sqrt(2.0))
    att_err = abs(float(c_att["p_concordant_scale"][0]) - p_exact_att)
    _check(att_err < 1e-10, f"combine_modalities R_scale attenuation error {att_err:.3e}")

    a = 2.0 ** -52
    r_ord1 = combine_modalities([
        {"lfc_log2": [1.0], "p_values": [a]},
        {"lfc_log2": [1.0], "p_values": [0.25]},
        {"lfc_log2": [1.0], "p_values": [1.0 - a]},
    ])
    r_ord2 = combine_modalities([
        {"lfc_log2": [1.0], "p_values": [a]},
        {"lfc_log2": [1.0], "p_values": [1.0 - a]},
        {"lfc_log2": [1.0], "p_values": [0.25]},
    ])
    p_cct_exact = 0.5 - math.atan(1.0 / 3.0) / math.pi
    p_ord1 = float(r_ord1["p_omnibus"][0])
    p_ord2 = float(r_ord2["p_omnibus"][0])
    cct_ord_err = abs(p_ord1 - p_ord2)
    _check(
        math.isfinite(p_ord1)
        and math.isfinite(p_ord2)
        and abs(p_ord1 - p_cct_exact) < 1e-12
        and abs(p_ord2 - p_cct_exact) < 1e-12
        and cct_ord_err < 1e-12,
        f"Cauchy order invariance or analytic oracle error: p1={p_ord1}, p2={p_ord2}, ref={p_cct_exact}",
    )

    # 2. wild_cluster_pvalues C++/Python exact parity & thread determinism (n_threads=1 vs 4)
    rng = np.random.default_rng(1818)
    Z = rng.normal(0.0, 1.0, size=(120, 8))
    Z[0, :] = 0.0
    Z[1, :] = 5.0
    Z[2, :] = np.arange(8, dtype=np.float64) - 3.5
    p_n1, t_n1 = wild_cluster_pvalues(Z, n_boot=503, weight_type="webb6", seed=12345, n_threads=1, backend="native", return_t_obs=True)
    p_n4, t_n4 = wild_cluster_pvalues(Z, n_boot=503, weight_type="webb6", seed=12345, n_threads=4, backend="native", return_t_obs=True)
    p_py, t_py = wild_cluster_pvalues(Z, n_boot=503, weight_type="webb6", seed=12345, backend="python", return_t_obs=True)
    _check(
        bool(np.all(np.isfinite(p_n1)))
        and bool(np.all(np.isfinite(p_py)))
        and bool(np.all(np.isfinite(t_n1[3:])))
        and bool(np.all(np.isfinite(t_py[3:])))
        and bool(np.array_equal(p_n1, p_n4))
        and bool(np.array_equal(t_n1, t_n4)),
        "wild_cluster_pvalues thread non-determinism or non-finite output",
    )
    wb_p_err = float(np.max(np.abs(p_n1 - p_py)))
    wb_t_err = float(np.max(np.abs(t_n1[3:] - t_py[3:])))
    _check(
        wb_p_err <= 1e-15
        and wb_t_err < 1e-14
        and float(p_n1[0]) == 1.0
        and float(t_n1[0]) == 0.0
        and bool(np.isposinf(t_n1[1]))
        and float(p_n1[1]) >= 1.0 / 504.0
        and float(p_n1[2]) == 1.0
        and float(t_n1[2]) == 0.0,
        f"wild_cluster_pvalues C++/Py mismatch or edge guard failed: p={wb_p_err:.3e}, t={wb_t_err:.3e}",
    )

    # 3. mash_cr2 monotone EM log-likelihood & simplex/lfsr invariants
    G_m, R_m = 250, 4
    true_B = np.zeros((G_m, R_m), dtype=np.float64)
    true_B[:50] = (rng.choice([-1.0, 1.0], size=50) * 1.6)[:, None]
    S_m = rng.uniform(0.20, 0.40, size=(G_m, R_m))
    B_m = true_B + rng.normal(0.0, S_m)
    m_res = mash_cr2(B_m, S_m)
    trace = np.asarray(m_res["loglik_trace"], dtype=np.float64)
    pi_hat = np.asarray(m_res["pi"], dtype=np.float64)
    lfdr_hat = np.asarray(m_res["lfdr"], dtype=np.float64)
    lfsr_hat = np.asarray(m_res["lfsr"], dtype=np.float64)
    _check(
        trace.size >= 2
        and bool(np.all(np.isfinite(trace)))
        and bool(np.all(np.isfinite(pi_hat)))
        and bool(np.all(pi_hat >= 0.0))
        and bool(np.all(np.isfinite(lfdr_hat)))
        and bool(np.all(np.isfinite(lfsr_hat)))
        and bool(np.all((lfdr_hat >= 0.0) & (lfdr_hat <= 1.0)))
        and bool(np.all((lfsr_hat >= 0.0) & (lfsr_hat <= 1.0))),
        "mash_cr2 returned non-finite or out-of-range parameters",
    )
    min_em_step = float(np.min(np.diff(trace)))
    total_em_gain = float(trace[-1] - trace[0])
    _check(
        min_em_step >= -1e-9
        and total_em_gain > 1e-6
        and abs(float(np.sum(pi_hat)) - 1.0) < 1e-10
        and bool(np.all(lfsr_hat >= lfdr_hat - 1e-12)),
        f"mash_cr2 EM/posterior invariant violated: min_step={min_em_step:.3e}, gain={total_em_gain:.3e}",
    )

    # 4. test_location_scale 6-category mutual exclusivity & exact partition
    G_ls = 100
    pm = np.full(G_ls, 0.50, dtype=np.float64)
    pd = np.full(G_ls, 0.50, dtype=np.float64)
    pm[0], pd[0] = 1e-6, 0.80       # pure_mean
    pm[1], pd[1] = 0.70, 1e-6       # pure_variance
    pm[2], pd[2] = 1e-6, 1e-6       # joint_location_scale
    pm[3], pd[3] = 0.0028, 0.0028   # joint_only
    pm[4], pd[4] = np.nan, np.nan   # untestable
    pm[5], pd[5] = 1e-30, 1.0       # pure_mean (extreme tail)
    pm[6], pd[6] = 0.0, 0.5         # pure_mean (exact zero)
    ls = test_location_scale({"p_comp": pm}, {"p_disp": pd}, alpha=0.05)
    cat = ls["category"]
    expected_cats = ("pure_mean", "pure_variance", "joint_location_scale", "joint_only", "unchanged", "untestable")
    counts = ls["counts"]
    _check(
        cat[0] == "pure_mean"
        and cat[1] == "pure_variance"
        and cat[2] == "joint_location_scale"
        and cat[3] == "joint_only"
        and cat[4] == "untestable"
        and cat[5] == "pure_mean"
        and abs(float(ls["p_joint"][5]) - 2e-30) / 2e-30 < 1e-6
        and cat[6] == "pure_mean"
        and float(ls["p_joint"][6]) == 0.0
        and cat[10] == "unchanged"
        and set(counts.keys()) == set(expected_cats)
        and sum(counts.values()) == G_ls
        and all(counts[k] == int(np.sum(cat == k)) and counts[k] >= 1 for k in expected_cats),
        f"test_location_scale mutual exclusivity failed: counts={counts}",
    )

    return {
        "r_scale_attenuation_err": float(att_err),
        "cauchy_order_err": float(cct_ord_err),
        "wild_boot_cpp_py_p_err": float(wb_p_err),
        "mash_em_min_step": float(min_em_step),
        "location_scale_partition_total": int(sum(counts.values())),
    }


def _gate_19_orthomulti_and_np_lfdr() -> dict[str, Any]:
    """Gate 19: OrthoMulti v2.1 2-group exact 0-ULP no-op, 3-group GL(P)/S_N invariance & NP-lfdr."""
    from .pipeline import run_de

    rng = np.random.default_rng(1901)
    # 1. Exact 0.0-ULP 2-group no-op
    N2, G2 = 12, 48
    X2 = np.column_stack([np.ones(N2), np.array([0.0] * 6 + [1.0] * 6)])
    c2 = np.array([0.0, 1.0])
    mu2 = np.full((G2, N2), 40.0)
    mu2[:8, 6:] *= 2.4
    Y2 = rng.negative_binomial(10.0, 10.0 / (10.0 + mu2)).astype(np.float64)
    r2_off = run_de(Y2, X2, c2, ortho_multi="off", fdr_method="bh")
    r2_on = run_de(Y2, X2, c2, ortho_multi="on", fdr_method="bh")
    noop_err = float(np.max(np.abs(r2_off["q_comp"] - r2_on["q_comp"])))
    _check(noop_err == 0.0, f"2-group ortho_multi must be exact 0.0-ULP no-op, got {noop_err:.3e}")

    # 2. 3-group GL(P) + S_N equivariance under OrthoMulti + NP-lfdr
    N3, G3 = 18, 60
    grp = np.repeat([0, 1, 2], 6)
    X3 = np.column_stack([np.ones(N3), (grp == 1).astype(float), (grp == 2).astype(float)])
    c3 = np.array([0.0, 1.0, 0.0])
    mu3 = np.full((G3, N3), 45.0)
    mu3[:12, grp == 1] *= 2.2
    mu3[:12, grp == 2] *= 2.6
    Y3 = rng.negative_binomial(10.0, 10.0 / (10.0 + mu3)).astype(np.float64)
    r3 = run_de(Y3, X3, c3, ortho_multi="on", fdr_method="np_lfdr")
    A = np.array([[1.0, 0.3, -0.2], [0.0, 1.4, 0.5], [0.0, -0.4, 0.9]])
    perm = rng.permutation(N3)
    r3_t = run_de(Y3[:, perm], (X3 @ A)[perm], A.T @ c3, ortho_multi="on", fdr_method="np_lfdr")
    glp_err = float(np.max(np.abs(r3["q_comp"] - r3_t["q_comp"])))
    _check(math.isfinite(glp_err) and glp_err < 1e-10, f"OrthoMulti GL(P)/S_N drift={glp_err:.3e}")
    return {
        "two_group_noop_err": float(noop_err),
        "orthomulti_glp_sn_err": float(glp_err),
    }


def _gate_20_confounding_v2_and_dispersion_receipt() -> dict[str, Any]:
    """Gate 20: Confounding v2 min_df_perp=20 guard, Lanczos PCA-BE, fail-closed RUV & dispersion receipt."""
    from .confounding import pca_buja_eyuboglu, run_de_cross_fitted_pcabe, ruv_iii_prps_factors
    from .dispersion_test import generate_dispersion_feature_receipt, test_differential_dispersion
    from .pipeline import run_de

    rng = np.random.default_rng(2001)
    # 1. Small-cohort min_df_perp=20 exact 0.0-ULP guard (4v4)
    X_sm = np.column_stack([np.ones(8), np.array([0.0] * 4 + [1.0] * 4)])
    c_sm = np.array([0.0, 1.0])
    mu_sm = np.full((40, 8), 45.0)
    mu_sm[:6, 4:] *= 2.5
    Y_sm = rng.negative_binomial(12.0, 12.0 / (12.0 + mu_sm)).astype(np.float64)
    base_sm = run_de(Y_sm, X_sm, c_sm)
    adj_sm = run_de_cross_fitted_pcabe(Y_sm, X_sm, c_sm)
    guard_err = float(np.max(np.abs(base_sm["p_comp"] - adj_sm["p_comp"])))
    _check(int(adj_sm["pca_be"]["k_selected"]) == 0 and guard_err == 0.0, f"min_df_perp guard failed: {guard_err:.3e}")

    # 2. Lanczos PCA-BE rank-1 recovery & fail-closed RUV
    N_p, G_p = 28, 80
    trt_p = np.array([0.0] * 14 + [1.0] * 14)
    X_p = np.column_stack([np.ones(N_p), trt_p])
    u = rng.normal(0.0, 1.0, size=N_p)
    u -= X_p @ np.linalg.lstsq(X_p, u, rcond=None)[0]
    u /= np.linalg.norm(u)
    Z_p = rng.normal(0.0, 4.0, size=(G_p, 1)) @ u[None, :] + rng.normal(0.0, 0.35, size=(G_p, N_p))
    pc = pca_buja_eyuboglu(Z_p, max_k=4, n_perm=20, seed=2001, design_X=X_p)
    _check(int(pc["k_selected"]) == 1, f"Expected 1 Lanczos factor, got {pc['k_selected']}")
    ruv_failed_closed = False
    try:
        ruv_iii_prps_factors(Z_p, trt_p.astype(int), np.tile([0, 1], N_p // 2), np.zeros(G_p, dtype=bool), k=1, design_X=X_p)
    except ValueError:
        ruv_failed_closed = True
    _check(ruv_failed_closed, "ruv_iii_prps_factors failed to reject empty control panel")

    # 3. Dispersion return_evidence + Layer-2 receipt generation & isolated Python replay verification
    from .receipts import verify_receipt_replay

    grp_d = np.array([0] * 6 + [1] * 6)
    X_d = np.column_stack([np.ones(12), grp_d.astype(float)])
    mu_d = np.full((16, 12), 20.0)
    Y_d = rng.negative_binomial(8.0, 8.0 / (8.0 + mu_d)).astype(np.float64)
    rd = test_differential_dispersion(Y_d, X_d, grp_d, return_evidence=True)
    rec = generate_dispersion_feature_receipt(rd, feature=0)
    rep_d = verify_receipt_replay(rec, verify_r=False)
    _check(rep_d["verified"] is True, f"Dispersion receipt isolated replay failed: {rep_d.get('failures')}")
    return {
        "min_df_perp_guard_err": float(guard_err),
        "lanczos_factors": int(pc["k_selected"]),
        "ruv_fail_closed": bool(ruv_failed_closed),
    }


def _gate_21_bridge_tmt_and_glmm_overlap() -> dict[str, Any]:
    """Gate 21: Bridge-TMT dropped-pool & confounded-plex guard + crossed/nested GLMM + Base-R receipts."""
    from .glmm_bridge import (
        generate_bridge_tmt_receipt,
        generate_glmm_receipt,
        run_bridge_tmt_proteomics,
        run_glmm_dataframe,
    )

    rng = np.random.default_rng(2101)
    G, B, C = 10, 4, 6
    Y_bt = rng.normal(20.0, 0.35, size=(G, B * C))
    plex = np.repeat(np.arange(B), C)
    is_br = np.tile(np.array([1, 0, 0, 0, 0, 0]), B)
    arm = np.tile(np.array([0, 0, 0, 1, 1, 1]), B)
    X_bt = np.column_stack([np.ones(B * C), arm.astype(float)])
    Y_bt[:3, (arm == 1) & (is_br == 0)] += 1.6
    Y_bt[:, 6] = np.nan  # dropped bridge pool
    res_bt = run_bridge_tmt_proteomics(Y_bt, X_bt, np.array([0.0, 1.0]), plex, is_br)
    rc_bt = generate_bridge_tmt_receipt(res_bt, feature=0, verify_r=False)
    _check(
        int(res_bt["status"][0]) == 0
        and float(res_bt["delta"][0]) > 1.0
        and rc_bt["verifies_raw_estimator"] is True
        and abs(float(rc_bt["delta"]) - float(res_bt["delta"][0])) == 0.0
        and abs(float(rc_bt["p_bh"]) - float(res_bt["p_bh"][0])) == 0.0
        and abs(float(rc_bt["p_fwer"]) - float(res_bt["p_fwer"][0])) == 0.0,
        "Bridge-TMT dropped-pool fit or Base-R receipt failed",
    )

    # Confounded single-arm-per-plex fail-closed guard
    conf_blocked = False
    Y_cf = rng.normal(20.0, 0.3, size=(4, 12))
    br_cf = np.array([1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    Y_cf[:, br_cf == 1] = np.nan
    try:
        run_bridge_tmt_proteomics(
            Y_cf,
            np.column_stack([np.ones(12), np.array([0]*6 + [1]*6, dtype=float)]),
            np.array([0.0, 1.0]),
            np.array([0]*6 + [1]*6),
            br_cf,
        )
    except ValueError:
        conf_blocked = True
    _check(conf_blocked, "Bridge-TMT confounded-plex guard did not fail closed")

    # Crossed GLMM + Base-R receipt
    N = 32
    cl = np.repeat(np.arange(8), 4)
    bt = np.tile(np.arange(4), 8)
    trt = np.tile(np.array([0.0, 0.0, 1.0, 1.0]), 8)
    X_g = np.column_stack([np.ones(N), trt])
    Y_g = 18.0 + rng.normal(0.0, 0.35, size=(10, N)) + rng.normal(0.0, 0.4, size=(10, 8))[:, cl]
    Y_g[:3, trt == 1.0] += 1.3
    res_gl = run_glmm_dataframe(Y_g, X_g, np.array([0.0, 1.0]), cl, batch_id=bt, topology="crossed")
    rc_gl = generate_glmm_receipt(res_gl, feature=0, verify_r=False)
    _check(
        int(res_gl["status"][0]) == 0
        and float(res_gl["delta"][0]) > 0.8
        and rc_gl["verifies_raw_estimator"] is True
        and abs(float(rc_gl["delta"]) - float(res_gl["delta"][0])) == 0.0
        and abs(float(rc_gl["p_bh"]) - float(res_gl["p_bh"][0])) == 0.0
        and abs(float(rc_gl["p_fwer"]) - float(res_gl["p_fwer"][0])) == 0.0,
        "Crossed GLMM fit or Base-R receipt failed",
    )
    return {
        "bridge_tmt_delta0": round(float(res_bt["delta"][0]), 6),
        "bridge_confounded_blocked": bool(conf_blocked),
        "glmm_crossed_delta0": round(float(res_gl["delta"][0]), 6),
    }


_VERIFY_GATES: list[tuple[str, str, Callable[[], dict[str, Any]]]] = [
    ("nb_huber_moments", "NB Huber moments (unfloored low-mu, c=1e19, mu=1e16, Poisson, Py/C++ parity)", _gate_01_nb_moments),
    ("matrix_cr2_1v1_plus_z", "Matrix CR2 1v1+z -> p=1.0 across NB, CSR, BB, TMT", _gate_02_matrix_cr2_1v1_plus_z),
    ("matrix_cr2_2v2_plus_z", "Matrix CR2 2v2+z -> df=2.0 across NB, CSR, BB, TMT", _gate_03_matrix_cr2_2v2_plus_z),
    ("matrix_cr2_5plex_tmt", "Matrix CR2 5-plex H_p=diag(0.2,0.8) SE=1.11898104", _gate_04_matrix_cr2_5plex_tmt),
    ("smyth_eb_exact", "Exact Smyth (2004) digamma/trigamma EB (d0=2 & d0->inf)", _gate_05_smyth_eb),
    ("gamma_star_and_scale_monotonicity", "Root-solved gamma_star & universal tau>=0 monotonicity", _gate_06_gamma_star),
    ("hypergeom_loader_large_L", "Loader hypergeom_sf == 0.5 at L=1e12 & L=2^55 + overflow guard", _gate_07_hypergeom_large_L),
    ("meta_dl_pm_precision", "DL/PM meta-analysis tau2=1.5 & 3-cohort PM tau2=1.2613e-16", _gate_08_dl_pm_meta),
    ("huber_nnls_scale_invariance", "Huber-NNLS 1e-8 rescaling invariance & 1e9 spike breakdown guard", _gate_09_huber_nnls_invariance),
    ("bb_splicing_n61_minority", "Beta-Binomial splicing moments n=61, psi=0.001 & reflection symmetry", _gate_10_bb_splicing_n61),
    ("csr_vs_dense_parity", "Sparse CSR vs dense core parity (<5e-12) & low-mu j2==0 guard", _gate_11_csr_vs_dense_parity),
    ("zero_scipy_run_de", "Zero-scipy end-to-end run_de with PCA-BE & permutation certificate", _gate_12_zero_scipy_run_de),
    ("ihw_zero_leakage_and_budget", "IHW fold mean-1 budget, zero-weight p==0 safety & Grenander boundary", _gate_13_ihw_zero_leakage_and_budget),
    ("pathway_vif_and_shift_invariance", "Pathway S<->Sc CAMERA-VIF symmetry, +10.0 shift invariance & VIF>1", _gate_14_pathway_vif_and_shift_invariance),
    ("dispersion_mean_invariance_and_native", "Dispersion 0.0 Poisson boundary, native parity (<1e-12) & 8x mean-shift null", _gate_15_dispersion_mean_invariance_and_native),
    ("multicontrast_htz_glq_invariance", "Multicontrast q=1 identity, GL(2) invariance (<1e-11) & f_sf(1,1e10,1e10)=0.5", _gate_16_multicontrast_htz_glq_invariance),
    ("latent_cluster_and_tost_equivalence", "Latent-cluster het-null silence/block recovery & TOST gamma monotonicity", _gate_17_latent_cluster_and_tost_equivalence),
    ("multiomic_wild_boot_and_subtypes", "Multi-omic R_scale/CCT, wild-boot C++/Py parity, mash EM & location-scale", _gate_18_multiomic_wild_boot_and_subtypes),
    ("orthomulti_and_np_lfdr", "OrthoMulti v2.1 2-group 0-ULP no-op & 3-group GL(P)/S_N invariance", _gate_19_orthomulti_and_np_lfdr),
    ("confounding_v2_and_dispersion_receipt", "Confounding v2 min_df_perp guard, Lanczos PCA-BE, fail-closed RUV & dispersion receipt", _gate_20_confounding_v2_and_dispersion_receipt),
    ("bridge_tmt_and_glmm_overlap", "Bridge-TMT dropped-pool & confounded-plex guard, crossed GLMM & Base-R receipts", _gate_21_bridge_tmt_and_glmm_overlap),
]


_SEAL_KEYS = frozenset({"seal_sha256", "content_seal_sha256", "run_seal_sha256"})


def compute_content_seal(payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 content digest over version, gate outcomes, and numerical metrics.

    Strictly excludes wall-clock timestamps, ``elapsed_sec`` / ``elapsed_ms`` timings,
    and host environment paths so repeated runs producing identical mathematical
    verification outcomes emit the exact same digest.
    """
    det_gates: list[dict[str, Any]] = []
    for g in payload.get("gates", []):
        dg: dict[str, Any] = {
            "id": g.get("id"),
            "status": g.get("status"),
        }
        if "metrics" in g:
            dg["metrics"] = g["metrics"]
        if "error" in g and isinstance(g["error"], str):
            # Hash only the deterministic exception class (excludes host paths / PIDs in error details)
            dg["error_type"] = g["error"].split(":", 1)[0].strip()
        det_gates.append(dg)
    content = {
        "schema_version": payload.get("schema_version"),
        "quickmaffs_version": payload.get("quickmaffs_version"),
        "status": payload.get("status"),
        "gates_passed": payload.get("gates_passed"),
        "gates_total": payload.get("gates_total"),
        "gates": det_gates,
    }
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def compute_run_seal(payload: dict[str, Any]) -> str:
    """Per-run SHA-256 envelope digest including timestamp, timings, environment, and binaries."""
    unsigned = {k: v for k, v in payload.items() if k not in _SEAL_KEYS}
    canonical = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def compute_verify_seal(payload: dict[str, Any]) -> str:
    """Backwards-compatible alias returning the deterministic ``content_seal_sha256``."""
    return compute_content_seal(payload)


def run_verify(out_path: str | None = None, quiet: bool = False) -> tuple[dict[str, Any], int]:
    t_total = time.perf_counter()
    doctor = collect_doctor_report()
    gate_results: list[dict[str, Any]] = []
    n_pass = 0

    if not quiet:
        print("=" * 84)
        print(f"quickmaffs verify  (v{doctor['quickmaffs_version']}, {len(_VERIFY_GATES)} mathematical gates)")
        print("=" * 84)

    for gate_id, desc, fn in _VERIFY_GATES:
        t0 = time.perf_counter()
        try:
            metrics = fn()
            # Ensure gate metrics are strictly JSON-serializable (no NaN/Inf) before recording PASS
            json.dumps(metrics, allow_nan=False)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            gate_results.append(
                {
                    "id": gate_id,
                    "description": desc,
                    "status": "PASS",
                    "elapsed_ms": round(elapsed_ms, 2),
                    "metrics": metrics,
                }
            )
            n_pass += 1
            if not quiet:
                print(f"  [PASS] {gate_id:38s} ({elapsed_ms:7.1f} ms)  {desc}")
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            gate_results.append(
                {
                    "id": gate_id,
                    "description": desc,
                    "status": "FAIL",
                    "elapsed_ms": round(elapsed_ms, 2),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            if not quiet:
                print(f"  [FAIL] {gate_id:38s} ({elapsed_ms:7.1f} ms)  {type(exc).__name__}: {exc}")

    total_sec = time.perf_counter() - t_total
    all_ok = (n_pass == len(_VERIFY_GATES)) and bool(doctor["all_binaries_ok"])

    payload: dict[str, Any] = {
        "schema_version": VERIFY_SCHEMA_VERSION,
        "quickmaffs_version": doctor["quickmaffs_version"],
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "PASS" if all_ok else "FAIL",
        "gates_passed": n_pass,
        "gates_total": len(_VERIFY_GATES),
        "elapsed_sec": round(total_sec, 4),
        "environment": {
            "platform": doctor["platform"],
            "python": doctor["python"],
            "packages": doctor["packages"],
            "r": doctor["r"],
            "cpu": doctor["cpu"],
        },
        "binaries": [
            {
                "name": b["name"],
                "rel_path": b["rel_path"],
                "size_bytes": b["size_bytes"],
                "sha256": b["sha256"],
                "loaded": b["loaded"],
                "symbols_ok": b["symbols_ok"],
            }
            for b in doctor["binaries"]
        ],
        "gates": gate_results,
    }
    content_seal = compute_content_seal(payload)
    run_seal = compute_run_seal(payload)
    sealed = {
        **payload,
        "content_seal_sha256": content_seal,
        "run_seal_sha256": run_seal,
        "seal_sha256": content_seal,
    }

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_text(json.dumps(sealed, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        tmp.replace(dest)

    if not quiet:
        print("-" * 84)
        print(f"Summary     : {n_pass}/{len(_VERIFY_GATES)} gates PASSED in {total_sec:.2f} s  |  status={sealed['status']}")
        print(f"Seal SHA256 : {content_seal}")
        print(f"Run SHA256  : {run_seal}")
        if out_path is not None:
            print(f"Written to  : {out_path}")
        print("=" * 84)

    return sealed, (0 if all_ok else 1)


def _check_seal(path_str: str) -> int:
    path = Path(path_str)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        print(f"File       : {path}")
        print("Seal check : MISMATCH")
        return 1
    recorded = data.get("seal_sha256")
    computed_content = compute_content_seal(data)
    computed_run = compute_run_seal(data)
    sfv = data.get("seal_format_version")
    sfv_invalid = sfv is not None and (
        isinstance(sfv, bool) or not isinstance(sfv, int) or sfv < 1
    )
    is_modern = (
        ("content_seal_sha256" in data)
        or ("run_seal_sha256" in data)
        or (not sfv_invalid and isinstance(sfv, int) and sfv >= 2)
    )
    if sfv_invalid:
        ok = False
    elif is_modern:
        # Dual-seal format: BOTH content_seal_sha256 and run_seal_sha256 are mandatory
        # (prevents stripping either seal to bypass envelope verification).
        ok = (
            isinstance(recorded, str)
            and isinstance(data.get("content_seal_sha256"), str)
            and isinstance(data.get("run_seal_sha256"), str)
            and recorded == computed_content
            and data["content_seal_sha256"] == computed_content
            and data["run_seal_sha256"] == computed_run
        )
    else:
        # True legacy v1 single-seal verify.json: require historical full-envelope fields
        # (prevents stripping a modern envelope down to its 6-field content projection)
        # and verify strictly against the full-envelope digest over all fields except seal_sha256.
        has_legacy_envelope = all(
            k in data for k in ("timestamp_utc", "elapsed_sec", "environment", "binaries")
        )
        ok = (
            has_legacy_envelope
            and computed_run != computed_content
            and isinstance(recorded, str)
            and recorded == computed_run
        )
    print(f"File       : {path}")
    print(f"Recorded   : {recorded}")
    print(f"Computed   : {computed_content if is_modern else computed_run}")
    if "run_seal_sha256" in data:
        print(f"Run seal   : {data['run_seal_sha256']}")
    print(f"Seal check : {'VALID' if ok else 'MISMATCH'}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quickmaffs",
        description="quickmaffs diagnostics and mathematical verification CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser(
        "doctor",
        help="Probe CPU/SIMD/Python/NumPy/R environment and verify all compiled binaries + SHA-256 checksums",
    )
    p_doc.add_argument("--json", action="store_true", help="Emit machine-readable JSON instead of text report")

    p_ver = sub.add_parser(
        "verify",
        help="Run self-contained 21-gate mathematical verification suite and emit SHA-256-sealed verify.json",
    )
    p_ver.add_argument("--out", default=None, help="Path to write SHA-256-sealed verification JSON (e.g. verify.json)")
    p_ver.add_argument("--check-seal", default=None, help="Verify the canonical seal_sha256 of an existing verify.json")
    p_ver.add_argument("--quiet", action="store_true", help="Suppress human-readable stdout report")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "doctor":
        rep = collect_doctor_report()
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            _print_doctor_report(rep)
        return 0 if rep["all_binaries_ok"] else 1

    if args.command == "verify":
        if args.check_seal is not None:
            return _check_seal(args.check_seal)
        _, rc = run_verify(out_path=args.out, quiet=args.quiet)
        return rc

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
