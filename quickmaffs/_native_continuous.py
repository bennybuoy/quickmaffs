"""Thin ctypes loader & array marshaler for ``libquickmaffs_continuous.so``.

Pure-C99 + OpenMP native port of the QuickMAFFS v1.2 continuous engine hot
paths (Lane 2): TMM normalization, Half-Sample Mode centering, voom LOWESS
precision weights, unclustered WLS + adaptive Huber Proposal 2 IRLS + exact
``(X^T W_g X)^{-1}`` + omnibus F, and the clustered weighted Huber IRLS /
shift-invariant centering (Carbon Bug #1) feeding Bell-McCaffrey CR2.

Every wrapper returns ``None`` when the shared library is unavailable, when
``QUICKMAFFS_CONTINUOUS_NATIVE=0`` is set, or when the native call fails for
any reason, so callers can fall back to the exact Python reference
implementation. Zero SciPy; stdlib + NumPy only.
"""
from __future__ import annotations

import ctypes
import os

import numpy as np

from ._native_loader import load_native_library

_LIB: ctypes.CDLL | None = None
_LOAD_ATTEMPTED = False

_DP = ctypes.POINTER(ctypes.c_double)
_I64P = ctypes.POINTER(ctypes.c_int64)
_I8P = ctypes.POINTER(ctypes.c_int8)


def _env_enabled() -> bool:
    raw = os.environ.get("QUICKMAFFS_CONTINUOUS_NATIVE", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _load() -> ctypes.CDLL | None:
    global _LIB, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _LIB
    _LOAD_ATTEMPTED = True
    if not _env_enabled():
        return None
    lib = load_native_library(
        "quickmaffs_continuous",
        env_var="QUICKMAFFS_CONTINUOUS_SO",
        required_symbol="qm_tmm_norm_factors_c",
    )
    if lib is None:
        return None
    try:
        lib.qm_continuous_set_threads.restype = ctypes.c_int
        lib.qm_continuous_set_threads.argtypes = [ctypes.c_int]

        lib.qm_tmm_norm_factors_c.restype = ctypes.c_int
        lib.qm_tmm_norm_factors_c.argtypes = [
            _DP, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, _DP,
        ]

        lib.qm_mode_center_log2_c.restype = ctypes.c_int
        lib.qm_mode_center_log2_c.argtypes = [
            _DP, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, _DP, _DP,
        ]

        lib.qm_voom_weights_c.restype = ctypes.c_int
        lib.qm_voom_weights_c.argtypes = [
            _DP, _I8P, ctypes.c_int64, ctypes.c_int64,
            _DP, ctypes.c_int64, ctypes.c_double, _DP, _DP, _DP,
        ]

        lib.qm_continuous_wls_huber_batch_c.restype = ctypes.c_int
        lib.qm_continuous_wls_huber_batch_c.argtypes = [
            _DP, _DP, _DP, _DP, _DP, _DP, _I8P, _DP, _DP, _DP,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_double, ctypes.c_int, ctypes.c_double,
            _I64P, ctypes.c_int64, _I64P, ctypes.c_int64, ctypes.c_int64,
            _DP, _DP, _DP, _DP, _DP, _I8P, _DP,
            _DP, _I8P, _DP, _DP, _I64P, _I8P,
        ]

        lib.qm_continuous_omnibus_f_c.restype = ctypes.c_int
        lib.qm_continuous_omnibus_f_c.argtypes = [
            _DP, _DP, _I64P, ctypes.c_int64, _DP, ctypes.c_int64, ctypes.c_int64,
            _DP, _DP, _DP,
        ]

        lib.qm_continuous_cr2_huber_batch_c.restype = ctypes.c_int
        lib.qm_continuous_cr2_huber_batch_c.argtypes = [
            _DP, _DP, _DP, _DP,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double,
            _DP, _DP, _DP,
        ]
    except AttributeError:
        return None
    _LIB = lib
    return lib


def available() -> bool:
    """True when the native continuous library is loaded and enabled."""
    return _load() is not None


def set_threads(n_threads: int) -> None:
    """Forward ``n_threads > 0`` to OpenMP (no-op when native is unavailable)."""
    lib = _load()
    if lib is not None and n_threads > 0:
        try:
            lib.qm_continuous_set_threads(int(n_threads))
        except Exception:
            pass


def _f64(arr) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i64(arr) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int64)


def _i8(arr) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int8)


def _p(arr: np.ndarray):
    return arr.ctypes.data_as(_DP)


def _p_i64(arr: np.ndarray):
    return arr.ctypes.data_as(_I64P)


def _p_i8(arr: np.ndarray):
    return arr.ctypes.data_as(_I8P)


def tmm_norm_factors(
    counts: np.ndarray,
    logratio_trim: float = 0.30,
    sum_trim: float = 0.05,
    a_cutoff: float = -1e10,
) -> np.ndarray | None:
    """Native Robinson-Oshlack TMM factors, or None to use the Python path."""
    lib = _load()
    if lib is None:
        return None
    try:
        Y = _f64(counts)
        if Y.ndim != 2:
            return None
        G, N = Y.shape
        out = np.empty(N, dtype=np.float64)
        rc = lib.qm_tmm_norm_factors_c(
            _p(Y), G, N, float(logratio_trim), float(sum_trim), float(a_cutoff), _p(out)
        )
        if rc != 0:
            return None
        return out
    except Exception:
        return None


def mode_center_log2(
    M: np.ndarray, min_obs_frac: float = 0.5
) -> tuple[np.ndarray, np.ndarray] | None:
    """Native Half-Sample Mode centering -> (M_norm, shifts), or None."""
    lib = _load()
    if lib is None:
        return None
    try:
        A = _f64(M)
        if A.ndim != 2:
            return None
        G, N = A.shape
        out_norm = np.empty((G, N), dtype=np.float64)
        out_shifts = np.empty(N, dtype=np.float64)
        rc = lib.qm_mode_center_log2_c(
            _p(A), G, N, float(min_obs_frac), _p(out_norm), _p(out_shifts)
        )
        if rc != 0:
            return None
        return out_norm, out_shifts
    except Exception:
        return None


def voom_weights(
    E: np.ndarray,
    valid_e: np.ndarray,
    Q_des: np.ndarray,
    df_v: float,
    L_eff_1d: np.ndarray | None,
    L_eff_2d: np.ndarray | None,
) -> np.ndarray | None:
    """Native voom LOWESS precision weights (G, N), or None."""
    lib = _load()
    if lib is None:
        return None
    try:
        E_c = _f64(E)
        if E_c.ndim != 2:
            return None
        G, N = E_c.shape
        ve = _i8(np.asarray(valid_e, dtype=bool))
        if ve.shape != (G,):
            return None
        Qd = _f64(Q_des)
        if Qd.ndim != 2 or Qd.shape[0] != N:
            return None
        r = Qd.shape[1]
        out = np.empty((G, N), dtype=np.float64)
        l1 = _f64(L_eff_1d) if L_eff_1d is not None else None
        l2 = _f64(L_eff_2d) if L_eff_2d is not None else None
        if l1 is not None and l1.shape != (N,):
            return None
        if l2 is not None and l2.shape != (G, N):
            return None
        if l1 is not None and l2 is not None:
            return None
        rc = lib.qm_voom_weights_c(
            _p(E_c), _p_i8(ve), G, N, _p(Qd), r, float(df_v),
            _p(l1) if l1 is not None else None,
            _p(l2) if l2 is not None else None,
            _p(out),
        )
        if rc != 0:
            return None
        return out
    except Exception:
        return None


def wls_huber_batch(
    Y: np.ndarray,
    W: np.ndarray | None,
    X_in: np.ndarray,
    C_use: np.ndarray,
    Q_des: np.ndarray | None,
    C_q: np.ndarray | None,
    est_mask: np.ndarray,
    back_proj: np.ndarray | None,
    H_ols: np.ndarray | None,
    v_c_ols: np.ndarray | None,
    df_full: float,
    huber_adaptive: bool,
    ch_explicit: float,
    comp_idx: np.ndarray,
    part_idx: np.ndarray,
) -> dict | None:
    """Native unclustered WLS + Huber batch.

    Returns a dict with beta_out, beta_q_out, s2_raw, df_res_g, v_c_mat,
    testable_g, G_inv_out and part_fits (dict mirroring the Python
    ``part_fits`` structure), or None to use the Python path.
    """
    lib = _load()
    if lib is None:
        return None
    try:
        Yc = _f64(Y)
        if Yc.ndim != 2:
            return None
        G, N = Yc.shape
        Xc = _f64(X_in)
        if Xc.ndim != 2 or Xc.shape[0] != N:
            return None
        P = Xc.shape[1]
        Cu = _f64(C_use)
        if Cu.ndim != 2 or Cu.shape[1] != P:
            return None
        Q_c = Cu.shape[0]
        r = 0 if Q_des is None else int(Q_des.shape[1])
        Wc = _f64(W) if W is not None else None
        if Wc is not None:
            if Wc.ndim == 1 and Wc.shape == (N,):
                Wc = np.broadcast_to(Wc[None, :], (G, N)).copy()
            if Wc.shape != (G, N):
                return None
        ci = _i64(comp_idx)
        pi = _i64(part_idx)
        n_comp = ci.shape[0]
        n_part = pi.shape[0]
        r_max = min(N, P)
        if r_max < 1:
            r_max = 1

        beta_out = np.full((G, P), np.nan, dtype=np.float64)
        beta_q_out = np.full((G, r), np.nan, dtype=np.float64)
        s2_raw = np.full(G, np.nan, dtype=np.float64)
        df_res_g = np.zeros(G, dtype=np.float64)
        v_c_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
        testable_g = np.zeros((G, Q_c), dtype=np.int8)
        G_inv_out = np.full((G, r, r), np.nan, dtype=np.float64)

        if n_part > 0:
            part_Cqo = np.zeros((n_part, Q_c, r_max), dtype=np.float64)
            part_est = np.zeros((n_part, Q_c), dtype=np.int8)
            part_bq = np.zeros((n_part, r_max), dtype=np.float64)
            part_Ginv = np.zeros((n_part, r_max, r_max), dtype=np.float64)
            part_r = np.zeros(n_part, dtype=np.int64)
            part_ok = np.zeros(n_part, dtype=np.int8)
        else:
            part_Cqo = part_est = part_bq = part_Ginv = part_r = part_ok = None

        Qd = _f64(Q_des) if Q_des is not None else None
        if Qd is not None and (Qd.ndim != 2 or Qd.shape != (N, r)):
            return None
        Cq = _f64(C_q) if C_q is not None else None
        if Cq is not None and (Cq.ndim != 2 or Cq.shape != (Q_c, r)):
            return None
        em = _i8(np.asarray(est_mask, dtype=bool))
        if em.shape != (Q_c,):
            return None
        bp = _f64(back_proj) if back_proj is not None else None
        if bp is not None and bp.shape != (r, P):
            return None
        Ho = _f64(H_ols) if H_ols is not None else None
        if Ho is not None and Ho.shape != (N,):
            return None
        vo = _f64(v_c_ols) if v_c_ols is not None else None
        if vo is not None and vo.shape != (Q_c,):
            return None
        if n_comp > 0 and (int(ci.min()) < 0 or int(ci.max()) >= G):
            return None
        if n_part > 0 and (int(pi.min()) < 0 or int(pi.max()) >= G):
            return None

        rc = lib.qm_continuous_wls_huber_batch_c(
            _p(Yc),
            _p(Wc) if Wc is not None else None,
            _p(Xc), _p(Cu),
            _p(Qd) if Qd is not None else None,
            _p(Cq) if Cq is not None else None,
            _p_i8(em),
            _p(bp) if bp is not None else None,
            _p(Ho) if Ho is not None else None,
            _p(vo) if vo is not None else None,
            G, N, P, r, Q_c, float(df_full),
            1 if huber_adaptive else 0, float(ch_explicit),
            _p_i64(ci), n_comp, _p_i64(pi), n_part, r_max,
            _p(beta_out), _p(beta_q_out), _p(s2_raw), _p(df_res_g),
            _p(v_c_mat), _p_i8(testable_g), _p(G_inv_out),
            _p(part_Cqo) if part_Cqo is not None else None,
            _p_i8(part_est) if part_est is not None else None,
            _p(part_bq) if part_bq is not None else None,
            _p(part_Ginv) if part_Ginv is not None else None,
            _p_i64(part_r) if part_r is not None else None,
            _p_i8(part_ok) if part_ok is not None else None,
        )
        if rc != 0:
            return None

        part_fits: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        if n_part > 0:
            for slot in range(n_part):
                if not part_ok[slot]:
                    continue
                g = int(pi[slot])
                r_o = int(part_r[slot])
                part_fits[g] = (
                    part_Cqo[slot, :, :r_o].copy(),
                    part_est[slot].astype(bool).copy(),
                    part_bq[slot, :r_o].copy(),
                    part_Ginv[slot, :r_o, :r_o].copy(),
                )
        return {
            "beta_out": beta_out,
            "beta_q_out": beta_q_out,
            "s2_raw": s2_raw,
            "df_res_g": df_res_g,
            "v_c_mat": v_c_mat,
            "testable_g": testable_g.astype(bool),
            "G_inv_out": G_inv_out,
            "part_fits": part_fits,
        }
    except Exception:
        return None


def omnibus_f(
    beta_q: np.ndarray,
    G_inv: np.ndarray,
    comp_idx: np.ndarray,
    U_C: np.ndarray,
    s2_post: np.ndarray,
    df_post: np.ndarray,
) -> tuple[np.ndarray, int] | None:
    """Native exact omnibus F on complete rows -> (f_stat[n_comp], q_eff)."""
    lib = _load()
    if lib is None:
        return None
    try:
        bq = _f64(beta_q)
        Gi = _f64(G_inv)
        ci = _i64(comp_idx)
        Uc = _f64(U_C)
        s2 = _f64(s2_post)
        df = _f64(df_post)
        if bq.ndim != 2 or Uc.ndim != 2:
            return None
        G, r = bq.shape
        q_eff = Uc.shape[0]
        n_comp = ci.shape[0]
        if q_eff <= 0 or n_comp == 0:
            return None
        if Gi.shape != (G, r, r) or Uc.shape[1] != r:
            return None
        if s2.shape != (G,) or df.shape != (G,):
            return None
        if int(ci.min()) < 0 or int(ci.max()) >= G:
            return None
        out = np.full(n_comp, np.nan, dtype=np.float64)
        rc = lib.qm_continuous_omnibus_f_c(
            _p(bq), _p(Gi), _p_i64(ci), n_comp, _p(Uc), q_eff, r,
            _p(s2), _p(df), _p(out),
        )
        if rc != 0:
            return None
        return out, q_eff
    except Exception:
        return None


def cr2_huber_batch(
    Y_cr2: np.ndarray,
    weights: np.ndarray,
    X_in: np.ndarray,
    beta_intercept_vec: np.ndarray | None,
    ch_w: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Native clustered weighted Huber IRLS + shift-invariant centering.

    Returns ``(Y_w_centered, W_tot_eff, y_shift_w)`` or None.
    """
    lib = _load()
    if lib is None:
        return None
    try:
        Yc = _f64(Y_cr2)
        if Yc.ndim != 2:
            return None
        G, N = Yc.shape
        Wc = _f64(weights)
        if Wc.ndim == 1 and Wc.shape == (N,):
            Wc = np.broadcast_to(Wc[None, :], (G, N)).copy()
        if Wc.shape != (G, N):
            return None
        Xc = _f64(X_in)
        if Xc.ndim != 2 or Xc.shape[0] != N:
            return None
        P = Xc.shape[1]
        bv = _f64(beta_intercept_vec) if beta_intercept_vec is not None else None
        if bv is not None and bv.shape != (P,):
            return None
        Y_out = np.empty((G, N), dtype=np.float64)
        W_out = np.empty((G, N), dtype=np.float64)
        sh_out = np.empty(G, dtype=np.float64)
        rc = lib.qm_continuous_cr2_huber_batch_c(
            _p(Yc), _p(Wc), _p(Xc),
            _p(bv) if bv is not None else None,
            G, N, P, float(ch_w),
            _p(Y_out), _p(W_out), _p(sh_out),
        )
        if rc != 0:
            return None
        return Y_out, W_out, sh_out
    except Exception:
        return None
