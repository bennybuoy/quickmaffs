"""Thin ctypes loader & array marshaler for libquickmaffs_robust_eb.so.

Exposes the pure-C99 + OpenMP native port of the QuickMAFFS v1.2 robust-EB /
TREAT / contrast-leverage mathematics (native/quickmaffs_robust_eb.c,
header native/qm_robust_eb.h).  Every public helper returns None when the
shared library is absent, unloadable, or a call fails, so callers can fall
back to the pure-NumPy reference implementations seamlessly.

Zero SciPy imports anywhere in this module.
"""
from __future__ import annotations

import ctypes

import numpy as np

from ._native_loader import load_native_library

_lib: ctypes.CDLL | None = None
_load_error: str | None = None


def _load() -> ctypes.CDLL | None:
    global _lib, _load_error
    if _lib is not None or _load_error is not None:
        return _lib
    try:
        lib = load_native_library("quickmaffs_robust_eb", env_var="QUICKMAFFS_ROBUST_EB_SO")
        if lib is None:
            raise OSError("quickmaffs_robust_eb library unavailable")
        dbl_p = ctypes.POINTER(ctypes.c_double)
        int_p = ctypes.POINTER(ctypes.c_int)

        lib.qm_fit_f_dist_robustly_c.restype = ctypes.c_int
        lib.qm_fit_f_dist_robustly_c.argtypes = [
            dbl_p, dbl_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            dbl_p, dbl_p, dbl_p, dbl_p,
        ]
        lib.qm_mccarthy_smyth_treat_p_c.restype = ctypes.c_double
        lib.qm_mccarthy_smyth_treat_p_c.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
        ]
        lib.qm_mccarthy_smyth_treat_p_batch_c.restype = ctypes.c_int
        lib.qm_mccarthy_smyth_treat_p_batch_c.argtypes = [
            dbl_p, dbl_p, dbl_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            dbl_p, ctypes.c_int,
        ]
        lib.qm_max_design_leverage_c.restype = ctypes.c_double
        lib.qm_max_design_leverage_c.argtypes = [dbl_p, ctypes.c_int, ctypes.c_int]
        lib.qm_contrast_arm_leverage_c.restype = ctypes.c_double
        lib.qm_contrast_arm_leverage_c.argtypes = [
            dbl_p, ctypes.c_int, ctypes.c_int, dbl_p, ctypes.c_int,
        ]
        _lib = lib
    except (OSError, AttributeError) as exc:  # pragma: no cover - env dependent
        _load_error = str(exc)
        _lib = None
    return _lib


def available() -> bool:
    """True when libquickmaffs_robust_eb.so loaded with all expected symbols."""
    return _load() is not None


def _as_carray(arr: np.ndarray) -> tuple[ctypes.Array, np.ndarray]:
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), a


def fit_f_dist_robustly_native(
    x: np.ndarray,
    df: np.ndarray,
    winsor_tail_p: tuple[float, float] = (0.05, 0.10),
    prior_lo: float = 0.01,
    prior_hi: float = 100.0,
) -> tuple[float, float, np.ndarray, np.ndarray] | None:
    """Call qm_fit_f_dist_robustly_c; None when the native library is unavailable.

    Returns ``(d0, s02, d0_eff, prob_out)`` with the exact scatter-back
    semantics of ``huber_nb.phipson_smyth_eb_parameters``.
    """
    lib = _load()
    if lib is None:
        return None
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    df_arr = np.asarray(df, dtype=np.float64).ravel()
    if x_arr.size != df_arr.size:
        raise ValueError("x and df must have equal length.")
    n = int(x_arr.size)
    d0_eff = np.empty(n, dtype=np.float64)
    prob_out = np.empty(n, dtype=np.float64)
    d0 = ctypes.c_double(0.0)
    s02 = ctypes.c_double(0.0)
    x_ptr, x_c = _as_carray(x_arr)
    df_ptr, df_c = _as_carray(df_arr)
    rc = lib.qm_fit_f_dist_robustly_c(
        x_ptr, df_ptr, n,
        float(winsor_tail_p[0]), float(winsor_tail_p[1]),
        float(prior_lo), float(prior_hi),
        ctypes.byref(d0), ctypes.byref(s02),
        d0_eff.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        prob_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    # keep the marshaled copies alive until the call has completed
    del x_c, df_c
    if rc != 0:
        return None
    return float(d0.value), float(s02.value), d0_eff, prob_out


def mccarthy_smyth_treat_p_native(
    lfc_log2: np.ndarray,
    se_log2: np.ndarray,
    df: np.ndarray,
    lfc_threshold: float,
    mu_scale_shift: float = 0.0,
    n_threads: int = 0,
) -> np.ndarray | None:
    """Call qm_mccarthy_smyth_treat_p_batch_c on flat broadcast arrays.

    Implements the exact gamma_scale == 0 Student-t TREAT path; None when the
    native library is unavailable.  Input arrays must already be broadcast to
    a common shape by the caller.
    """
    lib = _load()
    if lib is None:
        return None
    lfc_arr = np.ascontiguousarray(lfc_log2, dtype=np.float64).ravel()
    se_arr = np.ascontiguousarray(se_log2, dtype=np.float64).ravel()
    df_arr = np.ascontiguousarray(df, dtype=np.float64).ravel()
    n = int(lfc_arr.size)
    if se_arr.size != n or df_arr.size != n:
        raise ValueError("lfc_log2, se_log2 and df must have equal length.")
    out = np.empty(n, dtype=np.float64)
    rc = lib.qm_mccarthy_smyth_treat_p_batch_c(
        lfc_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        se_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        df_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n,
        float(lfc_threshold), float(mu_scale_shift),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(n_threads),
    )
    if rc != 0:
        return None
    return out


def mccarthy_smyth_treat_p_scalar_native(
    lfc_log2: float,
    se_log2: float,
    df: float,
    lfc_threshold: float,
    mu_scale_shift: float = 0.0,
) -> float | None:
    """Call qm_mccarthy_smyth_treat_p_c; None when the library is unavailable."""
    lib = _load()
    if lib is None:
        return None
    return float(
        lib.qm_mccarthy_smyth_treat_p_c(
            float(lfc_log2), float(se_log2), float(df),
            float(lfc_threshold), float(mu_scale_shift),
        )
    )


def max_design_leverage_native(X: np.ndarray) -> float | None:
    """Call qm_max_design_leverage_c on a 2-D design; None when unavailable."""
    lib = _load()
    if lib is None:
        return None
    X_arr = np.ascontiguousarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        return None
    m, n = X_arr.shape
    val = lib.qm_max_design_leverage_c(
        X_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), m, n
    )
    val = float(val)
    if val != val:  # NaN signals an internal allocation failure
        return None
    return val


def contrast_arm_leverage_native(X: np.ndarray, C: np.ndarray) -> float | None:
    """Call qm_contrast_arm_leverage_c on 2-D design/contrast; None if unavailable.

    ``C`` must be 2-D with ``C.shape[1] == X.shape[1]`` and at least one row;
    the caller replicates the Python reference's pre-checks before dispatch.
    """
    lib = _load()
    if lib is None:
        return None
    X_arr = np.ascontiguousarray(X, dtype=np.float64)
    C_arr = np.ascontiguousarray(C, dtype=np.float64)
    if X_arr.ndim != 2 or C_arr.ndim != 2:
        return None
    m, n = X_arr.shape
    nc, ncols = C_arr.shape
    if ncols != n or nc < 1 or m < 1 or n < 1:
        return None
    val = lib.qm_contrast_arm_leverage_c(
        X_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), m, n,
        C_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), nc,
    )
    val = float(val)
    if val != val:  # NaN signals an internal allocation failure
        return None
    return val
