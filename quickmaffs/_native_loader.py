"""Unified native shared-library discovery and loading for QuickMAFFS.

Search order for ``find_native_library(lib_name)``:
1. Optional explicit per-library environment variable (e.g. ``QUICKMAFFS_CORE_SO``).
2. ``QUICKMAFFS_NATIVE_DIR`` environment variable (directory containing compiled libs).
3. ``quickmaffs/_native/`` (wheel-bundled prebuilt shared libraries).
4. ``<repo>/native/`` (in-tree development checkout).

Zero SciPy dependency; pure Python standard library.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys
import warnings

__all__ = [
    "NATIVE_LIBRARY_ENV_VARS",
    "NATIVE_LIBRARY_SPECS",
    "REQUIRED_NATIVE_LIBRARIES",
    "find_native_library",
    "list_available_native_libraries",
    "load_native_library",
    "native_search_dirs",
]

# Single source of truth for all 16 required QuickMAFFS C99/C++20 shared libraries:
# (lib_name, env_var, required_exported_c_abi_symbols)
NATIVE_LIBRARY_SPECS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "libquickmaffs_core",
        "QUICKMAFFS_CORE_SO",
        (
            "quickmaffs_fit_huber_nb_f64",
            "quickmaffs_nb_huber_moments_f64",
            "quickmaffs_hypergeom_sf_f64",
            "quickmaffs_scale_propagated_pvalues_f64",
            "quickmaffs_gamma_star_f64",
            "quickmaffs_fit_tmt_cr2_f64",
            "quickmaffs_diff_disp_solve_f64",
            "quickmaffs_disp_q2_r2m_f64",
            "quickmaffs_wild_cluster_boot_f64",
        ),
    ),
    (
        "libquickmaffs_splicing",
        "QUICKMAFFS_SPLICING_SO",
        (
            "quickmaffs_fit_huber_bb_f64",
            "quickmaffs_bb_huber_moments_f64",
            "quickmaffs_bb_huber_moments_ext_f64",
        ),
    ),
    (
        "libquickmaffs_sparse",
        "QUICKMAFFS_SPARSE_SO",
        (
            "quickmaffs_fit_huber_nb_csr_f64",
            "quickmaffs_pseudobulk_csr_f64",
            "quickmaffs_csr_irls_chunk_accum_f64",
            "quickmaffs_csr_disp_chunk_accum_f64",
            "quickmaffs_csr_cr2_chunk_accum_f64",
        ),
    ),
    (
        "libquickmaffs_linalg",
        "QUICKMAFFS_LINALG_SO",
        ("quickmaffs_huber_nnls_batch_f64",),
    ),
    (
        "libquickmaffs_exact",
        "QUICKMAFFS_EXACT_SO",
        (
            "quickmaffs_exact_isa_level",
            "quickmaffs_exact_signflip_f64",
            "quickmaffs_exact_perm_2arm_f64",
            "quickmaffs_spa_signflip_f64",
            "quickmaffs_gh16_mnar_eval_f64",
        ),
    ),
    (
        "libquickmaffs_survival",
        "QUICKMAFFS_SURVIVAL_SO",
        (
            "quickmaffs_survival_isa_level",
            "quickmaffs_el_spa_cr2_f64",
            "quickmaffs_finegray_eval_single_f64",
            "quickmaffs_finegray_frailty_batch_f64",
            "quickmaffs_survival_stage_b_polish_f64",
        ),
    ),
    (
        "libquickmaffs_manifold",
        "QUICKMAFFS_MANIFOLD_SO",
        (
            "quickmaffs_manifold_isa_level",
            "quickmaffs_pairwise_hodge_shifts_f64",
            "quickmaffs_accumulate_csr_strata_f64",
            "quickmaffs_paired_schur_cr2_f64",
            "quickmaffs_asymmetric_ash_em_f64",
        ),
    ),
    (
        "libquickmaffs_overlap",
        "QUICKMAFFS_OVERLAP_SO",
        (
            "ice_glmm_c",
            "ice_bridge_tmt_c",
        ),
    ),
    (
        "libquickmaffs_robust_eb",
        "QUICKMAFFS_ROBUST_EB_SO",
        (
            "qm_fit_f_dist_robustly_c",
            "qm_mccarthy_smyth_treat_p_batch_c",
            "qm_contrast_arm_leverage_c",
        ),
    ),
    (
        "libquickmaffs_continuous",
        "QUICKMAFFS_CONTINUOUS_SO",
        (
            "qm_tmm_norm_factors_c",
            "qm_voom_weights_c",
            "qm_continuous_wls_huber_batch_c",
            "qm_continuous_cr2_huber_batch_c",
        ),
    ),
    (
        "libquickmaffs_glmm_eb",
        "QUICKMAFFS_GLMM_EB_SO",
        (
            "qm_glmm_eb_reml_batch_c",
            "qm_glmm_eb_fit_batch_c",
            "qm_glmm_pair_eb_batch_c",
        ),
    ),
    (
        "libquickmaffs_thinning",
        "QUICKMAFFS_THINNING_SO",
        (
            "qm_thinning_abi",
            "qm_thin_csr_u64_v1",
            "qm_thinned_bimodality_bc_v1",
        ),
    ),
    (
        "libquickmaffs_spatial",
        "QUICKMAFFS_SPATIAL_SO",
        (
            "qm_spatial_plan_create_ex",
            "qm_spatial_fit_ex",
            "qm_spatial_donor_el_v1",
        ),
    ),
    (
        "libquickmaffs_joint_multiomic",
        "QUICKMAFFS_JOINT_MULTIOMIC_SO",
        (
            "qm_glmm_crossed_eb_c",
            "qm_joint_rna_prot_c",
            "qm_composition_decompose_c",
        ),
    ),
    (
        "libquickmaffs_causal_sens",
        "QUICKMAFFS_CAUSAL_SENS_SO",
        (
            "qm_sensitivity_bounds_c",
            "qm_sensitivity_ex_c",
            "qm_causal_sens_coupled_c",
        ),
    ),
    (
        "libquickmaffs_proof_carrier",
        "QUICKMAFFS_PROOF_CARRIER_SO",
        (
            "qm_regime_fingerprint_c",
            "qm_fit_certified_c",
            "qm_verify_proof_c",
        ),
    ),
)

NATIVE_LIBRARY_ENV_VARS: dict[str, str] = {
    name: env_var for name, env_var, _ in NATIVE_LIBRARY_SPECS
}

REQUIRED_NATIVE_LIBRARIES: tuple[str, ...] = tuple(
    name[3:] if name.startswith("lib") else name for name, _, _ in NATIVE_LIBRARY_SPECS
)

_KNOWN_EXTENSIONS: tuple[str, ...] = (".so", ".dylib", ".dll")


def _platform_extensions() -> tuple[str, ...]:
    """Return shared-library extensions prioritized for the current platform."""
    if sys.platform == "darwin":
        return (".dylib", ".so", ".dll")
    if sys.platform == "win32":
        return (".dll", ".so", ".dylib")
    return (".so", ".dylib", ".dll")


def _candidate_filenames(lib_name: str) -> tuple[str, ...]:
    """Expand a logical library name or filename into ordered platform candidates."""
    raw = str(lib_name).strip()
    if not raw:
        raise ValueError("lib_name must be a non-empty string.")
    if any(sep in raw for sep in ("/", "\\")):
        raise ValueError(f"lib_name must be a library name, not a path: {lib_name!r}.")

    candidates: list[str] = []
    lower = raw.lower()
    stem = raw
    for ext in _KNOWN_EXTENSIONS:
        if lower.endswith(ext):
            candidates.append(raw)
            stem = raw[: -len(ext)]
            break

    base = stem[3:] if stem.startswith("lib") and len(stem) > 3 else stem
    for ext in _platform_extensions():
        if ext == ".dll":
            names = (f"{base}.dll", f"lib{base}.dll")
        else:
            names = (f"lib{base}{ext}", f"{base}{ext}")
        for name in names:
            if name not in candidates:
                candidates.append(name)
    return tuple(candidates)


def native_search_dirs() -> list[Path]:
    """Return ordered native shared-library search directories.

    Order:
      1. ``QUICKMAFFS_NATIVE_DIR`` (if set and non-empty; supports ``os.pathsep``-separated entries)
      2. ``quickmaffs/_native`` (wheel-bundled binaries)
      3. ``<repo>/native`` (development checkout)
    """
    dirs: list[Path] = []
    env_dir = os.environ.get("QUICKMAFFS_NATIVE_DIR", "").strip()
    if env_dir:
        for part in env_dir.split(os.pathsep):
            part_s = part.strip()
            if part_s:
                p = Path(part_s).expanduser()
                if p not in dirs:
                    dirs.append(p)

    pkg_dir = Path(__file__).resolve().parent
    bundled = pkg_dir / "_native"
    if bundled not in dirs:
        dirs.append(bundled)

    dev_native = pkg_dir.parent / "native"
    if dev_native not in dirs:
        dirs.append(dev_native)

    return dirs


_WARNED_LOAD_FAILURES: set[tuple[str, str, str]] = set()
_WIN_DLL_DIR_HANDLES: dict[Path, object] = {}


def _register_windows_dll_dir(directory: Path) -> None:
    """Register a directory with Windows DLL search order so bundled runtime DLLs resolve."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    try:
        if not directory.is_dir():
            return
        resolved = directory.resolve()
        if resolved not in _WIN_DLL_DIR_HANDLES:
            _WIN_DLL_DIR_HANDLES[resolved] = os.add_dll_directory(str(resolved))
    except OSError:
        pass


def _try_load_library_detail(
    path: Path, required_symbol: str | None = None
) -> tuple[ctypes.CDLL | None, str | None]:
    _register_windows_dll_dir(path.parent)
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        return None, str(exc)
    if required_symbol is not None and not hasattr(lib, required_symbol):
        return None, f"missing required symbol {required_symbol!r}"
    return lib, None


def _try_load_library(path: Path, required_symbol: str | None = None) -> ctypes.CDLL | None:
    lib, _ = _try_load_library_detail(path, required_symbol=required_symbol)
    return lib


def _warn_load_failures(lib_name: str, failures: list[tuple[Path, str]]) -> None:
    if not failures:
        return
    path, err = failures[0]
    key = (str(lib_name), str(path), err)
    if key in _WARNED_LOAD_FAILURES:
        return
    _WARNED_LOAD_FAILURES.add(key)
    extra = f" (and {len(failures) - 1} other candidate(s))" if len(failures) > 1 else ""
    warnings.warn(
        f"QuickMAFFS failed to load native library {lib_name!r} from {path}{extra}: {err}. "
        "Falling back to slower pure-Python execution where available; "
        "run 'quickmaffs doctor' or check LD_LIBRARY_PATH / libstdc++.",
        RuntimeWarning,
        stacklevel=3,
    )


def _iter_candidate_paths(lib_name: str, *, env_var: str | None = None) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    if env_var:
        override = os.environ.get(env_var, "").strip()
        if override:
            cand = Path(override).expanduser()
            if cand.is_file():
                resolved = cand.resolve()
                seen.add(resolved)
                out.append(resolved)

    filenames = _candidate_filenames(lib_name)
    for directory in native_search_dirs():
        if not directory.is_dir():
            continue
        for fname in filenames:
            cand = directory / fname
            if cand.is_file():
                resolved = cand.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    out.append(resolved)
    return out


def find_native_library(
    lib_name: str,
    *,
    env_var: str | None = None,
    required_symbol: str | None = None,
    verify_load: bool = False,
) -> Path | None:
    """Locate a compiled QuickMAFFS native shared library.

    Parameters
    ----------
    lib_name:
        Library stem or filename, e.g. ``"quickmaffs_core"``, ``"libquickmaffs_core"``,
        or ``"libquickmaffs_core.so"``.
    env_var:
        Optional environment variable holding a direct path override (e.g.
        ``"QUICKMAFFS_CORE_SO"``). Checked before ``QUICKMAFFS_NATIVE_DIR``.
    required_symbol:
        Optional C-ABI symbol name that must exist in the loaded shared library.
    verify_load:
        When ``True`` (or when ``required_symbol`` is set), verify each candidate
        can be loaded via ``ctypes.CDLL`` and skip unloadable files.

    Returns
    -------
    Path | None
        Resolved path to the first matching shared library, or ``None`` if not found.
    """
    must_load = bool(verify_load) or required_symbol is not None
    failures: list[tuple[Path, str]] = []
    for resolved in _iter_candidate_paths(lib_name, env_var=env_var):
        _register_windows_dll_dir(resolved.parent)
        if not must_load:
            return resolved
        lib, err = _try_load_library_detail(resolved, required_symbol=required_symbol)
        if lib is not None:
            return resolved
        if err is not None:
            failures.append((resolved, err))
    _warn_load_failures(lib_name, failures)
    return None


def load_native_library(
    lib_name: str,
    *,
    env_var: str | None = None,
    required_symbol: str | None = None,
) -> ctypes.CDLL | None:
    """Find and load the first working QuickMAFFS shared library via ``ctypes.CDLL``.

    Unloadable overrides (e.g. wrong architecture or corrupt stub) are skipped
    so later search directories remain reachable. Emits a one-time
    ``RuntimeWarning`` if candidate binary files were found on disk yet every
    candidate failed to load.
    """
    failures: list[tuple[Path, str]] = []
    for resolved in _iter_candidate_paths(lib_name, env_var=env_var):
        lib, err = _try_load_library_detail(resolved, required_symbol=required_symbol)
        if lib is not None:
            return lib
        if err is not None:
            failures.append((resolved, err))
    _warn_load_failures(lib_name, failures)
    return None


def list_available_native_libraries() -> dict[str, Path]:
    """Discover all compiled ``libquickmaffs_*`` libraries visible across search dirs."""
    found: dict[str, Path] = {}
    exts = set(_platform_extensions())
    for directory in native_search_dirs():
        if not directory.is_dir():
            continue
        for entry in sorted(directory.iterdir()):
            if not entry.is_file() or entry.suffix.lower() not in exts:
                continue
            stem = entry.stem
            logical = stem[3:] if stem.startswith("lib") else stem
            if logical.startswith("quickmaffs_") and logical not in found:
                found[logical] = entry.resolve()
    return found


if sys.platform == "win32":
    for _d in native_search_dirs():
        _register_windows_dll_dir(_d)
