"""ctypes loader and array marshaler for the Lane-3 native GLMM-EB engine.

Thin wrapper around ``native/libquickmaffs_glmm_eb.so`` (pure ISO C99 +
OpenMP port of ``quickmaffs/glmm_eb.py``).  All numerical math lives in C;
this module only validates buffer layouts, marshals NumPy arrays, and maps
C return codes onto the exact ``ValueError`` messages of the Python
reference implementation.

Set ``QUICKMAFFS_GLMM_EB_NATIVE=0`` to force the pure-Python fallback, or
``QUICKMAFFS_GLMM_EB_SO=/path/to/libquickmaffs_glmm_eb.so`` to override the
library search path.
"""
from __future__ import annotations

import ctypes
import os
from functools import lru_cache

import numpy as np

from ._native_loader import find_native_library

__all__ = [
    "native_enabled",
    "reml_batch",
    "fit_batch",
    "pair_batch",
    "RESIDUAL_FLOOR",
    "NativeGlmmEbError",
]

_D = ctypes.POINTER(ctypes.c_double)
_I = ctypes.POINTER(ctypes.c_int)

RESIDUAL_FLOOR = 1

# C return codes (see native/qm_glmm_eb.h)
_RC_MESSAGES = {
    -1: "Design matrix and contrast must be finite",
    -2: "Design matrix contains an all-zero column (rank deficient)",
    -3: "Design matrix is rank deficient",
    -4: "Contrast vector must be nonzero",
    -5: "Too many covariates relative to unit count U",
    -6: "Requires at least 2 clusters with >= 2 units each",
    -7: "Invalid cl_inv indices or empty pair cluster",
}


class NativeGlmmEbError(RuntimeError):
    """Internal failure of the native GLMM-EB engine (allocation etc.)."""


def _env_disabled() -> bool:
    v = os.environ.get("QUICKMAFFS_GLMM_EB_NATIVE", "").strip().lower()
    return v in ("0", "false", "no", "off")


@lru_cache(maxsize=1)
def _load() -> ctypes.CDLL | None:
    path = find_native_library(
        "quickmaffs_glmm_eb",
        env_var="QUICKMAFFS_GLMM_EB_SO",
        required_symbol="qm_glmm_eb_reml_batch_c",
        verify_load=True,
    )
    if path is None:
        return None
    lib = ctypes.CDLL(str(path))
    lib.qm_glmm_eb_reml_batch_c.restype = ctypes.c_int
    lib.qm_glmm_eb_reml_batch_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _D, _D, _D, _I, _D, _D, _D, _D, _D, _D, _D, _I,
        _D, _D, _D, _D, _D, _D, _D, _I,
    ]
    lib.qm_glmm_eb_fit_batch_c.restype = ctypes.c_int
    lib.qm_glmm_eb_fit_batch_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _D, _D, _D, _D, _D, _I, _D, _D, _D, _D, _D, _D, _D, _I, _D, _D,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double,
        _D, _D, _D, _D, _D, _D, _I, _D, _D, _D, _D, _D, _D, _D, _D,
    ]
    lib.qm_glmm_pair_eb_batch_c.restype = ctypes.c_int
    lib.qm_glmm_pair_eb_batch_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _D, _D, _D, _I,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double,
        _D, _D, _D, _D, _D, _D, _I, _D, _D, _D, _D, _D, _D,
    ]
    return lib


def native_enabled() -> bool:
    """True when the native engine is available and not disabled by env."""
    if _env_disabled():
        return False
    return _load() is not None


def _ptr(arr: np.ndarray) -> ctypes.POINTER:
    return arr.ctypes.data_as(_D)


def _iptr(arr: np.ndarray) -> ctypes.POINTER:
    return arr.ctypes.data_as(_I)


def _as_f64(arr) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _clusters(cl_inv, n, G):
    # Check before narrowing to C int, so large IDs cannot wrap into range.
    cl = np.asarray(cl_inv)
    if (not isinstance(G, (int, np.integer)) or not 0 < G <= n or
            cl.shape != (n,) or cl.dtype.kind not in "iuf" or
            not np.all((cl >= 0) & (cl < G)) or
            (cl.dtype.kind == "f" and np.any(cl != np.floor(cl)))):
        raise ValueError("cl_inv must contain one integer in [0, G) per observation")
    return np.ascontiguousarray(cl, dtype=np.int32)


def _check_rc(rc: int) -> None:
    if rc == 0 or rc == RESIDUAL_FLOOR:
        return
    if rc in _RC_MESSAGES:
        raise ValueError(_RC_MESSAGES[rc])
    raise NativeGlmmEbError(f"native GLMM-EB engine failed (rc={rc})")


def reml_batch(Y: np.ndarray, X: np.ndarray, contrast: np.ndarray,
               cl_inv: np.ndarray, G: int) -> dict:
    """Stage A: per-gene FWL-REML / Henderson-III sufficient statistics.

    Raises ValueError with the reference messages on design errors.
    """
    lib = _load()
    if lib is None:
        raise NativeGlmmEbError("libquickmaffs_glmm_eb not available")
    Y, X, c = (np.asarray(a, dtype=np.float64) for a in (Y, X, contrast))
    if Y.ndim != 2 or not Y.size or np.isinf(Y).any():
        raise ValueError("Y must be a nonempty (F, N) matrix with finite values or NaN")
    F, N = Y.shape
    if X.ndim != 2 or X.shape[0] != N or not 1 <= X.shape[1] <= 64:
        raise ValueError("X must have shape (N, P) with 1 <= P <= 64")
    P = X.shape[1]
    if c.shape != (P,):
        raise ValueError("contrast must have shape (P,)")
    cl = _clusters(cl_inv, N, G)
    Y, X, c = map(_as_f64, (Y, X, c))
    c_q = np.empty(P, dtype=np.float64)
    scale = np.empty(1, dtype=np.float64)
    Q_bar = np.empty((F, G, P), dtype=np.float64)
    W_tot = np.empty((F, P, P), dtype=np.float64)
    YtQt = np.empty((F, P), dtype=np.float64)
    Y_bar = np.empty((F, G), dtype=np.float64)
    m_fc = np.empty((F, G), dtype=np.float64)
    has_cl = np.empty((F, G), dtype=np.int32)
    N_obs = np.empty(F, dtype=np.float64)
    G_obs = np.empty(F, dtype=np.float64)
    nu_w = np.empty(F, dtype=np.float64)
    nu_b = np.empty(F, dtype=np.float64)
    m_B = np.empty(F, dtype=np.float64)
    msw = np.empty(F, dtype=np.float64)
    msb = np.empty(F, dtype=np.float64)
    full_rank = np.empty(F, dtype=np.int32)
    rc = lib.qm_glmm_eb_reml_batch_c(
        F, N, P, G, _ptr(Y), _ptr(X), _ptr(c), _iptr(cl),
        _ptr(c_q), _ptr(scale), _ptr(Q_bar), _ptr(W_tot), _ptr(YtQt),
        _ptr(Y_bar), _ptr(m_fc), _iptr(has_cl), _ptr(N_obs), _ptr(G_obs),
        _ptr(nu_w), _ptr(nu_b), _ptr(m_B), _ptr(msw), _ptr(msb),
        _iptr(full_rank),
    )
    _check_rc(rc)
    return {
        "c_q": c_q,
        "scale": float(scale[0]),
        "Q_bar": Q_bar,
        "W_tot": W_tot,
        "YtQt": YtQt,
        "Y_bar": Y_bar,
        "m_fc": m_fc,
        "has_cl": has_cl,
        "N_obs": N_obs,
        "G_obs": G_obs,
        "nu_w": nu_w,
        "nu_b": nu_b,
        "m_B": m_B,
        "msw": msw,
        "msb": msb,
        "full_rank": full_rank,
    }


def fit_batch(stage: dict, F: int, P: int, G: int, scale: np.ndarray, *,
              eb_moderate: bool, eb_trend: bool, eb_robust: bool,
              d0_cap: float, d0_min: float = 0.1,
              win_lo: float = 0.05, win_hi: float = 0.10,
              outlier_fdr: float = 0.5) -> dict:
    """Stage B+C+D: robust EB + Kenward-Roger SE/df + full-family BH."""
    lib = _load()
    if lib is None:
        raise NativeGlmmEbError("libquickmaffs_glmm_eb not available")
    if (not all(isinstance(v, (int, np.integer)) and 0 < v <= 2**31 - 1
                for v in (F, P, G)) or P > 64 or np.shape(scale) != (F,)):
        raise ValueError("Invalid fit dimensions or scale shape, expected (F,)")
    scale = _as_f64(scale)
    if not np.isfinite(scale).all():
        raise ValueError("scale must be finite")
    # The fit ABI consumes only stage A buffers, including its cluster mask.
    shapes = dict(Q_bar=(F, G, P), W_tot=(F, P, P), YtQt=(F, P), Y_bar=(F, G),
                  m_fc=(F, G), has_cl=(F, G), c_q=(P,))
    shapes.update(dict.fromkeys(("N_obs", "G_obs", "nu_w", "nu_b", "m_B",
                                 "msw", "msb", "full_rank"), (F,)))
    stage = stage.copy()
    for name, shape in shapes.items():
        if np.shape(stage.get(name)) != shape:
            raise ValueError(f"{name} must have shape {shape}")
        flag = name in ("has_cl", "full_rank")
        if flag and not np.isin(stage[name], [0, 1]).all():
            raise ValueError(f"{name} must be a binary mask")
        stage[name] = np.ascontiguousarray(stage[name], dtype=np.int32 if flag else np.float64)
    delta = np.empty(F, dtype=np.float64)
    se = np.empty(F, dtype=np.float64)
    df_out = np.empty(F, dtype=np.float64)
    t_stat = np.empty(F, dtype=np.float64)
    p_bh = np.empty(F, dtype=np.float64)
    q_bh = np.empty(F, dtype=np.float64)
    status = np.empty(F, dtype=np.int32)
    var_residual = np.empty(F, dtype=np.float64)
    var_cluster_1 = np.empty(F, dtype=np.float64)
    d0_w_vec = np.empty(F, dtype=np.float64)
    d0_b_vec = np.empty(F, dtype=np.float64)
    s0_w = np.empty(F, dtype=np.float64)
    s0_b = np.empty(F, dtype=np.float64)
    d0_w = np.empty(1, dtype=np.float64)
    d0_b = np.empty(1, dtype=np.float64)
    rc = lib.qm_glmm_eb_fit_batch_c(
        F, P, G,
        _ptr(stage["Q_bar"]), _ptr(stage["W_tot"]), _ptr(stage["YtQt"]),
        _ptr(stage["Y_bar"]), _ptr(stage["m_fc"]), _iptr(stage["has_cl"]),
        _ptr(stage["N_obs"]), _ptr(stage["G_obs"]), _ptr(stage["nu_w"]),
        _ptr(stage["nu_b"]), _ptr(stage["m_B"]), _ptr(stage["msw"]),
        _ptr(stage["msb"]), _iptr(stage["full_rank"]), _ptr(stage["c_q"]),
        _ptr(scale),
        int(eb_moderate), int(eb_trend), int(eb_robust),
        ctypes.c_double(d0_cap), ctypes.c_double(d0_min),
        ctypes.c_double(win_lo), ctypes.c_double(win_hi),
        ctypes.c_double(outlier_fdr),
        _ptr(delta), _ptr(se), _ptr(df_out), _ptr(t_stat), _ptr(p_bh),
        _ptr(q_bh), _iptr(status), _ptr(var_residual), _ptr(var_cluster_1),
        _ptr(d0_w_vec), _ptr(d0_b_vec), _ptr(s0_w), _ptr(s0_b),
        _ptr(d0_w), _ptr(d0_b),
    )
    _check_rc(rc)
    return {
        "delta": delta,
        "se": se,
        "df": df_out,
        "t_stat": t_stat,
        "p_bh": p_bh,
        "q_bh": q_bh,
        "status": status,
        "var_residual": var_residual,
        "var_cluster_1": var_cluster_1,
        "d0_w_vec": d0_w_vec,
        "d0_b_vec": d0_b_vec,
        "s0_w": s0_w,
        "s0_b": s0_b,
        "d0_within": float(d0_w[0]),
        "d0_between": float(d0_b[0]),
    }


def pair_batch(Y: np.ndarray, Xp: np.ndarray, W_cov, cl_inv: np.ndarray,
               G: int, *, eb_moderate: bool, eb_trend: bool, eb_robust: bool,
               d0_cap: float, d0_min: float = 0.1, win_lo: float = 0.05,
               win_hi: float = 0.10, outlier_fdr: float = 0.5):
    """Pair-wise Multiome E2G full pipeline.

    Returns ``(rc, out)``; ``rc == RESIDUAL_FLOOR`` (1) signals the
    ``U < P + 4`` early return, other non-zero codes map to ValueError via
    :func:`_check_rc`.  ``out`` is None unless ``rc == 0``.
    """
    lib = _load()
    if lib is None:
        raise NativeGlmmEbError("libquickmaffs_glmm_eb not available")
    Y = _as_f64(Y)
    Xp = _as_f64(Xp)
    if (Y.ndim != 2 or Xp.shape != Y.shape or
            not np.isfinite(Y).all() or not np.isfinite(Xp).all()):
        raise ValueError("Y and Xp must be finite matrices with the same shape (K, U)")
    K, U = Y.shape
    cl = _clusters(cl_inv, U, G)
    if W_cov is None:
        W = None
        C_cov = 0
    else:
        W = _as_f64(W_cov)
        if W.ndim != 2 or W.shape[0] != U or not np.isfinite(W).all():
            raise ValueError("W_cov must be a finite matrix with U rows")
        C_cov = W.shape[1]
    beta = np.empty(K, dtype=np.float64)
    se = np.empty(K, dtype=np.float64)
    df_out = np.empty(K, dtype=np.float64)
    t_stat = np.empty(K, dtype=np.float64)
    p_bh = np.empty(K, dtype=np.float64)
    q_bh = np.empty(K, dtype=np.float64)
    status = np.empty(K, dtype=np.int32)
    var_residual = np.empty(K, dtype=np.float64)
    var_cluster = np.empty(K, dtype=np.float64)
    d0_w = np.empty(1, dtype=np.float64)
    d0_b = np.empty(1, dtype=np.float64)
    s0_w = np.empty(K, dtype=np.float64)
    s0_b = np.empty(K, dtype=np.float64)
    rc = lib.qm_glmm_pair_eb_batch_c(
        K, U, G, C_cov,
        _ptr(Y), _ptr(Xp), None if W is None else _ptr(W), _iptr(cl),
        int(eb_moderate), int(eb_trend), int(eb_robust),
        ctypes.c_double(d0_cap), ctypes.c_double(d0_min),
        ctypes.c_double(win_lo), ctypes.c_double(win_hi),
        ctypes.c_double(outlier_fdr),
        _ptr(beta), _ptr(se), _ptr(df_out), _ptr(t_stat), _ptr(p_bh),
        _ptr(q_bh), _iptr(status), _ptr(var_residual), _ptr(var_cluster),
        _ptr(d0_w), _ptr(d0_b), _ptr(s0_w), _ptr(s0_b),
    )
    if rc != 0:
        _check_rc(rc)
        return rc, None
    out = {
        "beta": beta,
        "se": se,
        "df": df_out,
        "t_stat": t_stat,
        "p_bh": p_bh,
        "q_bh": q_bh,
        "status": status,
        "var_residual": var_residual,
        "var_cluster": var_cluster,
        "d0_within": float(d0_w[0]),
        "d0_between": float(d0_b[0]),
        "s0_w": s0_w,
        "s0_b": s0_b,
    }
    return 0, out
