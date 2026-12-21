"""Native C++17 OpenMP + FMV Survival Backend & Spec 07.4 EL-SPA-CR2 Engine.

Zero-SciPy ctypes wrapper around ``libquickmaffs_survival.so`` discovered via
``quickmaffs._native_loader.find_native_library("libquickmaffs_survival.so")`` plus
an exact pure-NumPy reference implementation of Spec 07.4 ``el_spa_cr2``.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import numpy as np

from ._native_loader import find_native_library
from ._special import t_sf_two_sided
from .exact_inference import DonorEvidence
from .multicontrast import matrix_eb_cr2

__all__ = [
    "active_survival_backend_path",
    "el_spa_cr2",
    "finegray_eval_single_native",
    "finegray_frailty_batch_native",
    "fubini_batch_native",
    "has_finegray_native",
    "has_survival_native",
    "mundlak_winsorize_native",
    "stage_a_polish_native",
    "stage_b_polish_native",
    "survival_native_isa",
]


@lru_cache(maxsize=1)
def _find_survival_library_path() -> Path | None:
    return find_native_library(
        "libquickmaffs_survival.so",
        env_var="QUICKMAFFS_SURVIVAL_SO",
        required_symbol="quickmaffs_survival_stage_b_polish_f64",
        verify_load=True,
    )


@lru_cache(maxsize=None)
def _bind_survival_library(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_sz = ctypes.c_size_t

    lib.quickmaffs_survival_isa_level.argtypes = []
    lib.quickmaffs_survival_isa_level.restype = ctypes.c_int

    lib.quickmaffs_survival_mundlak_winsorize_f64.argtypes = [
        c_f64_p,  # E_b
        c_i64_p,  # h_s
        c_f64_p,  # n_h
        c_sz,     # B
        c_sz,     # N
        c_sz,     # H
        ctypes.c_double,  # c_huber
        c_sz,     # n_threads
        c_f64_p,  # out_X_w
        c_f64_p,  # out_M_B_std
        c_f64_p,  # out_feat_scale
        c_i64_p,  # out_n_nonmed
    ]
    lib.quickmaffs_survival_mundlak_winsorize_f64.restype = ctypes.c_int

    lib.quickmaffs_survival_fubini_batch_f64.argtypes = [
        c_f64_p,  # X_w
        c_f64_p,  # M_B
        c_u8_p,   # has_var_b
        c_i64_p,  # h_s
        c_f64_p,  # d_s
        c_f64_p,  # d_g_i
        c_i64_p,  # first_ev_idx
        c_i64_p,  # m_of_i
        c_f64_p,  # w
        c_f64_p,  # S0
        c_f64_p,  # d_m
        c_f64_p,  # dH0
        c_f64_p,  # dH0_g1
        c_f64_p,  # dH0_g2
        c_f64_p,  # dm_g1
        c_f64_p,  # dm_g2
        c_f64_p,  # Lam0
        c_f64_p,  # Lam1
        c_f64_p,  # Lam2
        c_f64_p,  # M0_i
        c_f64_p,  # M1_i
        c_f64_p,  # D_z0
        c_f64_p,  # D_z1
        c_f64_p,  # I_uu
        c_f64_p,  # M_hosp0
        c_f64_p,  # K_base_pinv
        c_f64_p,  # C_base_from_m
        c_f64_p,  # Kinv_C
        c_f64_p,  # U_hosp_base
        c_f64_p,  # Ubase_Kinv
        c_f64_p,  # U_hosp_u_cox
        c_sz,     # B
        c_sz,     # N
        c_sz,     # M
        c_sz,     # H
        c_sz,     # r_cov
        c_sz,     # dim0
        ctypes.c_int,  # q
        ctypes.c_int,  # use_u
        c_sz,     # n_threads
        c_u8_p,   # out_ok
        c_f64_p,  # out_U_prof
        c_f64_p,  # out_I_prof
        c_f64_p,  # out_beta_w
        c_f64_p,  # out_V_cr2
        c_f64_p,  # out_V_model
        c_f64_p,  # out_eta_raw
        c_f64_p,  # out_df_marg
        c_f64_p,  # out_e_h
        c_f64_p,  # out_orth_h
        c_f64_p,  # out_prec_h
        c_f64_p,  # out_U_b0
        c_f64_p,  # out_I_bb
        c_f64_p,  # out_inv_s_b
        c_u8_p,   # out_has_b
        c_f64_p,  # out_q_b
    ]
    lib.quickmaffs_survival_fubini_batch_f64.restype = ctypes.c_int

    lib.quickmaffs_survival_stage_a_polish_f64.argtypes = [
        c_f64_p,  # X_w_pol
        c_f64_p,  # M_B_pol
        c_f64_p,  # beta_b_init
        c_f64_p,  # gamma_init
        c_f64_p,  # u_init
        c_f64_p,  # Q_z
        c_i64_p,  # h_s
        c_f64_p,  # d_s
        c_f64_p,  # d_m
        c_f64_p,  # g_m
        c_i64_p,  # first_ev_idx
        c_i64_p,  # m_of_i
        c_sz,     # n_pol
        c_sz,     # N
        c_sz,     # M
        c_sz,     # H
        c_sz,     # r
        ctypes.c_int,     # q
        ctypes.c_double,  # tau2_hat
        ctypes.c_int,     # max_iter
        c_sz,     # n_threads
        c_u8_p,   # out_ok
        c_f64_p,  # out_U_prof
        c_f64_p,  # out_I_prof
        c_f64_p,  # out_beta_w
        c_f64_p,  # out_beta_b
        c_f64_p,  # out_gamma
        c_f64_p,  # out_u
        c_f64_p,  # out_V_cr2
        c_f64_p,  # out_V_model
        c_f64_p,  # out_eta_raw
        c_f64_p,  # out_df_marg
        c_f64_p,  # out_e_h
        c_f64_p,  # out_orth_h
        c_f64_p,  # out_prec_h
    ]
    lib.quickmaffs_survival_stage_a_polish_f64.restype = ctypes.c_int

    lib.quickmaffs_survival_stage_b_polish_f64.argtypes = [
        c_f64_p,  # X_w_pol
        c_f64_p,  # M_B_pol
        c_u8_p,   # has_b_pol
        c_f64_p,  # beta_w_init
        c_f64_p,  # beta_b_init
        c_f64_p,  # gamma_init
        c_f64_p,  # u_init
        c_f64_p,  # Q_z
        c_i64_p,  # h_s
        c_f64_p,  # d_s
        c_f64_p,  # d_m
        c_f64_p,  # g_m
        c_i64_p,  # first_ev_idx
        c_i64_p,  # m_of_i
        c_sz,     # n_pol
        c_sz,     # N
        c_sz,     # M
        c_sz,     # H
        c_sz,     # r
        ctypes.c_int,     # q
        ctypes.c_double,  # tau2_hat
        ctypes.c_int,     # max_iter
        c_sz,     # n_threads
        c_u8_p,   # out_ok
        c_f64_p,  # out_U_prof
        c_f64_p,  # out_I_prof
        c_f64_p,  # out_beta_w
        c_f64_p,  # out_V_cr2
        c_f64_p,  # out_V_model
        c_f64_p,  # out_eta_raw
        c_f64_p,  # out_df_marg
        c_f64_p,  # out_e_h
        c_f64_p,  # out_orth_h
        c_f64_p,  # out_prec_h
    ]
    lib.quickmaffs_survival_stage_b_polish_f64.restype = ctypes.c_int

    lib.quickmaffs_el_spa_cr2_f64.argtypes = [
        c_f64_p,  # scores_soa
        c_f64_p,  # precision_soa
        c_f64_p,  # e_cr2_soa
        c_f64_p,  # v_ref_in
        c_f64_p,  # nu_ref_in
        c_sz,     # H
        c_sz,     # G
        ctypes.c_double,  # c_u
        ctypes.c_int,     # use_subgaussian_cap
        c_sz,     # n_threads
        c_f64_p,  # out_p_el_spa
        c_f64_p,  # out_tau
        c_f64_p,  # out_nu_bm
        c_f64_p,  # out_nu_ref
        c_f64_p,  # out_v_cr2
        c_f64_p,  # out_lambda_emp
        c_f64_p,  # out_w_adj
    ]
    lib.quickmaffs_el_spa_cr2_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_finegray_eval_single_f64"):
        lib.quickmaffs_finegray_eval_single_f64.argtypes = [
            c_f64_p,          # X
            c_f64_p,          # offset
            c_f64_p,          # beta_in
            c_i64_p,          # st_s
            c_i64_p,          # cs_of_i
            c_i64_p,          # first_ev_idx
            c_i64_p,          # m_of_i
            c_f64_p,          # d_m
            c_f64_p,          # G_ev
            c_f64_p,          # invG_i
            c_i64_p,          # c_stratum_off
            c_f64_p,          # c_cnt
            c_f64_p,          # n_c_risk
            c_i64_p,          # comp_end_idx
            c_i64_p,          # m_after_u
            c_i64_p,          # r_risk_i
            c_i64_p,          # r_cens_i
            c_sz,             # N
            c_sz,             # p
            c_sz,             # M
            c_sz,             # S_G
            c_sz,             # K_tot
            ctypes.c_int,     # fit_mle
            ctypes.c_int,     # max_iter
            ctypes.c_double,  # tol
            c_f64_p,          # out_beta
            c_f64_p,          # out_loglik
            c_f64_p,          # out_score
            c_f64_p,          # out_hessian
            c_f64_p,          # out_u_naive
            c_f64_p,          # out_psi_ipcw
            c_u8_p,           # out_converged
        ]
        lib.quickmaffs_finegray_eval_single_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_finegray_frailty_batch_f64"):
        lib.quickmaffs_finegray_frailty_batch_f64.argtypes = [
            c_f64_p,          # X_w
            c_f64_p,          # M_B
            c_u8_p,           # has_var_b
            c_i64_p,          # h_s
            c_i64_p,          # st_s
            c_i64_p,          # cs_of_i
            c_f64_p,          # Q_z
            c_i64_p,          # first_ev_idx
            c_i64_p,          # m_of_i
            c_f64_p,          # d_m
            c_f64_p,          # G_ev
            c_f64_p,          # invG_i
            c_i64_p,          # c_stratum_off
            c_f64_p,          # c_cnt
            c_f64_p,          # n_c_risk
            c_i64_p,          # comp_end_idx
            c_i64_p,          # m_after_u
            c_i64_p,          # r_risk_i
            c_i64_p,          # r_cens_i
            c_f64_p,          # gamma_null
            c_f64_p,          # u_null
            ctypes.c_double,  # tau2_hat
            ctypes.c_double,  # ll_fg_null
            c_f64_p,          # w_null
            c_f64_p,          # S0_null
            c_f64_p,          # dH0_null
            c_f64_p,          # H_G_null
            c_f64_p,          # Lam0_null
            c_f64_p,          # M0_null
            c_f64_p,          # D_z0_null
            c_f64_p,          # I_uu_null
            c_f64_p,          # M_hosp0
            c_f64_p,          # K_base_pinv
            c_f64_p,          # C_base_from_m
            c_f64_p,          # Kinv_C
            c_f64_p,          # U_hosp_base_naive
            c_f64_p,          # Psi_hosp_base
            c_f64_p,          # Ubase_Kinv_naive
            c_f64_p,          # Psibase_Kinv
            c_f64_p,          # U_hosp_u_naive
            c_f64_p,          # Psi_hosp_u
            c_f64_p,          # C0_le_u_null
            c_sz,             # B
            c_sz,             # N
            c_sz,             # M
            c_sz,             # H
            c_sz,             # S_G
            c_sz,             # K_tot
            c_sz,             # r_cov
            c_sz,             # dim0
            ctypes.c_int,     # use_u
            ctypes.c_int,     # polish_mode
            ctypes.c_int,     # max_iter_a
            ctypes.c_int,     # max_iter_b
            c_sz,             # n_threads
            c_u8_p,           # out_ok
            c_f64_p,          # out_U_prof
            c_f64_p,          # out_I_prof
            c_f64_p,          # out_beta_w
            c_f64_p,          # out_V_cr2
            c_f64_p,          # out_V_model
            c_f64_p,          # out_df_marg
            c_f64_p,          # out_loglik
            c_f64_p,          # out_e_h
            c_f64_p,          # out_orth_h
            c_f64_p,          # out_prec_h
            c_f64_p,          # out_u_hosp_naive
            c_f64_p,          # out_psi_hosp_ipcw
            c_u8_p,           # out_polished_null
            c_u8_p,           # out_polished_full
        ]
        lib.quickmaffs_finegray_frailty_batch_f64.restype = ctypes.c_int

    return lib


def _load_lib() -> ctypes.CDLL | None:
    p = _find_survival_library_path()
    return _bind_survival_library(p) if p is not None else None


def has_survival_native() -> bool:
    return _load_lib() is not None


def has_finegray_native() -> bool:
    lib = _load_lib()
    return (
        lib is not None
        and hasattr(lib, "quickmaffs_finegray_frailty_batch_f64")
        and hasattr(lib, "quickmaffs_finegray_eval_single_f64")
    )


def active_survival_backend_path() -> str | None:
    p = _find_survival_library_path()
    return str(p) if p is not None else None


def survival_native_isa() -> int:
    lib = _load_lib()
    return int(lib.quickmaffs_survival_isa_level()) if lib is not None else -1


def _ptr_f64(arr: np.ndarray | None) -> Any:
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_double)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i64(arr: np.ndarray | None) -> Any:
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_int64)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def _ptr_u8(arr: np.ndarray | None) -> Any:
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_uint8)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _validate_indices(
    h_s: np.ndarray,
    H: int,
    N: int,
    first_ev_idx: np.ndarray | None = None,
    m_of_i: np.ndarray | None = None,
    M: int | None = None,
) -> None:
    if h_s.shape != (N,):
        raise ValueError(f"h_s must have shape ({N},), got {h_s.shape}.")
    if N > 0 and (int(np.min(h_s)) < 0 or int(np.max(h_s)) >= H):
        raise ValueError(f"h_s values must lie in [0, {H}).")
    if first_ev_idx is not None and M is not None:
        if first_ev_idx.shape != (M,):
            raise ValueError(f"first_ev_idx must have shape ({M},), got {first_ev_idx.shape}.")
        if M > 0 and (int(np.min(first_ev_idx)) < 0 or int(np.max(first_ev_idx)) >= N):
            raise ValueError(f"first_ev_idx values must lie in [0, {N}).")
    if m_of_i is not None and M is not None:
        if m_of_i.shape != (N,):
            raise ValueError(f"m_of_i must have shape ({N},), got {m_of_i.shape}.")
        if N > 0 and (int(np.min(m_of_i)) < 0 or int(np.max(m_of_i)) > M):
            raise ValueError(f"m_of_i values must lie in [0, {M}].")


def mundlak_winsorize_native(
    E_b: np.ndarray,
    h_s: np.ndarray,
    n_h: np.ndarray,
    c_huber: float,
    *,
    n_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("libquickmaffs_survival.so is not available.")
    E_c = np.ascontiguousarray(E_b, dtype=np.float64)
    if E_c.ndim != 2:
        raise ValueError(f"E_b must be 2-D, got shape {E_c.shape}.")
    h_c = np.ascontiguousarray(h_s, dtype=np.int64).reshape(-1)
    nh_c = np.ascontiguousarray(n_h, dtype=np.float64).reshape(-1)
    B, N = E_c.shape
    H = nh_c.size
    _validate_indices(h_c, H, N)
    X_w = np.empty((B, N), dtype=np.float64)
    M_B = np.empty((B, H), dtype=np.float64)
    fscale = np.empty(B, dtype=np.float64)
    n_nonmed = np.empty(B, dtype=np.int64)
    rc = lib.quickmaffs_survival_mundlak_winsorize_f64(
        _ptr_f64(E_c), _ptr_i64(h_c), _ptr_f64(nh_c),
        B, N, H, float(c_huber), int(n_threads),
        _ptr_f64(X_w), _ptr_f64(M_B), _ptr_f64(fscale), _ptr_i64(n_nonmed),
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_survival_mundlak_winsorize_f64 failed with rc={rc}.")
    return X_w, M_B, fscale, n_nonmed


def fubini_batch_native(
    X_w: np.ndarray,
    M_B: np.ndarray,
    has_var_b: np.ndarray,
    h_s: np.ndarray,
    d_s: np.ndarray,
    d_g_i: np.ndarray,
    first_ev_idx: np.ndarray,
    m_of_i: np.ndarray,
    w: np.ndarray,
    S0: np.ndarray,
    d_m: np.ndarray,
    dH0: np.ndarray,
    dH0_g1: np.ndarray,
    dH0_g2: np.ndarray,
    dm_g1: np.ndarray,
    dm_g2: np.ndarray,
    Lam0: np.ndarray,
    Lam1: np.ndarray,
    Lam2: np.ndarray,
    M0_i: np.ndarray,
    M1_i: np.ndarray,
    D_z0: np.ndarray,
    D_z1: np.ndarray,
    I_uu: np.ndarray,
    M_hosp0: np.ndarray,
    K_base_pinv: np.ndarray,
    C_base_from_m: np.ndarray,
    Kinv_C: np.ndarray,
    U_hosp_base: np.ndarray,
    Ubase_Kinv: np.ndarray,
    U_hosp_u_cox: np.ndarray,
    q: int,
    use_u: bool,
    *,
    n_threads: int = 0,
) -> dict[str, np.ndarray]:
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("libquickmaffs_survival.so is not available.")
    Xw_c = np.ascontiguousarray(X_w, dtype=np.float64)
    MB_c = np.ascontiguousarray(M_B, dtype=np.float64)
    hv_c = np.ascontiguousarray(has_var_b, dtype=np.uint8)
    h_c = np.ascontiguousarray(h_s, dtype=np.int64)
    ds_c = np.ascontiguousarray(d_s, dtype=np.float64)
    dgi_c = np.ascontiguousarray(d_g_i, dtype=np.float64)
    fev_c = np.ascontiguousarray(first_ev_idx, dtype=np.int64)
    moi_c = np.ascontiguousarray(m_of_i, dtype=np.int64)
    w_c = np.ascontiguousarray(w, dtype=np.float64)
    S0_c = np.ascontiguousarray(S0, dtype=np.float64)
    dm_c = np.ascontiguousarray(d_m, dtype=np.float64)
    dH0_c = np.ascontiguousarray(dH0, dtype=np.float64)
    dH0_g1_c = np.ascontiguousarray(dH0_g1, dtype=np.float64)
    dH0_g2_c = np.ascontiguousarray(dH0_g2, dtype=np.float64)
    dm_g1_c = np.ascontiguousarray(dm_g1, dtype=np.float64)
    dm_g2_c = np.ascontiguousarray(dm_g2, dtype=np.float64)
    Lam0_c = np.ascontiguousarray(Lam0, dtype=np.float64)
    Lam1_c = np.ascontiguousarray(Lam1, dtype=np.float64)
    Lam2_c = np.ascontiguousarray(Lam2, dtype=np.float64)
    M0_c = np.ascontiguousarray(M0_i, dtype=np.float64)
    M1_c = np.ascontiguousarray(M1_i, dtype=np.float64)
    Dz0_c = np.ascontiguousarray(D_z0, dtype=np.float64)
    Dz1_c = np.ascontiguousarray(D_z1, dtype=np.float64)
    Iuu_c = np.ascontiguousarray(I_uu, dtype=np.float64)
    Mh0_c = np.ascontiguousarray(M_hosp0, dtype=np.float64)
    Kbp_c = np.ascontiguousarray(K_base_pinv, dtype=np.float64)
    Cbm_c = np.ascontiguousarray(C_base_from_m, dtype=np.float64)
    KC_c = np.ascontiguousarray(Kinv_C, dtype=np.float64)
    Uhb_c = np.ascontiguousarray(U_hosp_base, dtype=np.float64)
    UbK_c = np.ascontiguousarray(Ubase_Kinv, dtype=np.float64)
    Uhc_c = np.ascontiguousarray(U_hosp_u_cox, dtype=np.float64)

    B, N = Xw_c.shape
    M = S0_c.size
    H = MB_c.shape[1]
    r_cov = Dz0_c.shape[1]
    dim0 = Kbp_c.shape[0]
    if q not in (1, 2):
        raise ValueError(f"q must be 1 or 2, got {q}.")
    if MB_c.shape != (B, H) or hv_c.shape != (B,):
        raise ValueError("M_B or has_var_b shape mismatch.")
    if ds_c.shape != (N,) or w_c.shape != (N,) or Lam0_c.shape != (N,) or M0_c.shape != (N,):
        raise ValueError("Patient-length array shape mismatch.")
    if dm_c.shape != (M,) or dH0_c.shape != (M,):
        raise ValueError("Event-length array shape mismatch.")
    if q == 2 and (dgi_c.shape != (N,) or dH0_g1_c.shape != (M,) or dH0_g2_c.shape != (M,) or dm_g1_c.shape != (M,) or dm_g2_c.shape != (M,) or Lam1_c.shape != (N,) or Lam2_c.shape != (N,) or M1_c.shape != (N,)):
        raise ValueError("q=2 crossing array shape mismatch.")
    if Dz0_c.shape != (N, r_cov) or (q == 2 and Dz1_c.shape != (N, r_cov)):
        raise ValueError("D_z shape mismatch.")
    if Iuu_c.shape != (H, H) or Mh0_c.shape != (H,) or Uhc_c.shape != (H, H):
        raise ValueError("Hospital matrix shape mismatch.")
    if Kbp_c.shape != (dim0, dim0) or Cbm_c.shape != (dim0, H) or KC_c.shape != (dim0, H) or Uhb_c.shape != (H, dim0) or UbK_c.shape != (H, dim0):
        raise ValueError("Base nuisance matrix shape mismatch.")
    _validate_indices(h_c, H, N, fev_c, moi_c, M)

    out_ok = np.empty(B, dtype=np.uint8)
    out_U_prof = np.empty((B, q), dtype=np.float64)
    out_I_prof = np.empty((B, q, q), dtype=np.float64)
    out_beta_w = np.empty((B, q), dtype=np.float64)
    out_V_cr2 = np.empty((B, q, q), dtype=np.float64)
    out_V_model = np.empty((B, q, q), dtype=np.float64)
    out_eta_raw = np.empty(B, dtype=np.float64)
    out_df_marg = np.empty((B, q), dtype=np.float64)
    out_e_h = np.empty((B, H, q), dtype=np.float64)
    out_orth_h = np.empty((B, H, q), dtype=np.float64)
    out_prec_h = np.empty((B, H, q), dtype=np.float64)
    out_U_b0 = np.empty(B, dtype=np.float64)
    out_I_bb = np.empty(B, dtype=np.float64)
    out_inv_s_b = np.empty(B, dtype=np.float64)
    out_has_b = np.empty(B, dtype=np.uint8)
    out_q_b = np.empty((B, dim0), dtype=np.float64) if dim0 > 0 else np.empty((B, 0), dtype=np.float64)

    rc = lib.quickmaffs_survival_fubini_batch_f64(
        _ptr_f64(Xw_c), _ptr_f64(MB_c), _ptr_u8(hv_c),
        _ptr_i64(h_c), _ptr_f64(ds_c), _ptr_f64(dgi_c),
        _ptr_i64(fev_c), _ptr_i64(moi_c),
        _ptr_f64(w_c), _ptr_f64(S0_c), _ptr_f64(dm_c),
        _ptr_f64(dH0_c), _ptr_f64(dH0_g1_c), _ptr_f64(dH0_g2_c),
        _ptr_f64(dm_g1_c), _ptr_f64(dm_g2_c),
        _ptr_f64(Lam0_c), _ptr_f64(Lam1_c), _ptr_f64(Lam2_c),
        _ptr_f64(M0_c), _ptr_f64(M1_c),
        _ptr_f64(Dz0_c), _ptr_f64(Dz1_c),
        _ptr_f64(Iuu_c), _ptr_f64(Mh0_c),
        _ptr_f64(Kbp_c), _ptr_f64(Cbm_c), _ptr_f64(KC_c),
        _ptr_f64(Uhb_c), _ptr_f64(UbK_c), _ptr_f64(Uhc_c),
        B, N, M, H, r_cov, dim0, int(q), 1 if use_u else 0, int(n_threads),
        _ptr_u8(out_ok), _ptr_f64(out_U_prof), _ptr_f64(out_I_prof), _ptr_f64(out_beta_w),
        _ptr_f64(out_V_cr2), _ptr_f64(out_V_model), _ptr_f64(out_eta_raw), _ptr_f64(out_df_marg),
        _ptr_f64(out_e_h), _ptr_f64(out_orth_h), _ptr_f64(out_prec_h),
        _ptr_f64(out_U_b0), _ptr_f64(out_I_bb), _ptr_f64(out_inv_s_b),
        _ptr_u8(out_has_b), _ptr_f64(out_q_b),
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_survival_fubini_batch_f64 failed with rc={rc}.")
    return {
        "ok": out_ok.astype(bool),
        "U_prof": out_U_prof,
        "I_prof": out_I_prof,
        "beta_w": out_beta_w,
        "V_cr2": out_V_cr2,
        "V_model": out_V_model,
        "eta_raw": out_eta_raw,
        "df_marg": out_df_marg,
        "e_h": out_e_h,
        "orth_h": out_orth_h,
        "prec_h": out_prec_h,
        "U_b0": out_U_b0,
        "I_bb": out_I_bb,
        "inv_s_b": out_inv_s_b,
        "has_b": out_has_b.astype(bool),
        "q_b": out_q_b,
    }


def stage_a_polish_native(
    X_w_pol: np.ndarray,
    M_B_pol: np.ndarray,
    beta_b_init: np.ndarray,
    gamma_init: np.ndarray,
    u_init: np.ndarray,
    Q_z: np.ndarray,
    h_s: np.ndarray,
    d_s: np.ndarray,
    d_m: np.ndarray,
    g_m: np.ndarray,
    first_ev_idx: np.ndarray,
    m_of_i: np.ndarray,
    tau2_hat: float,
    q: int,
    *,
    max_iter: int = 12,
    n_threads: int = 0,
) -> dict[str, np.ndarray]:
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("libquickmaffs_survival.so is not available.")
    Xw_c = np.ascontiguousarray(X_w_pol, dtype=np.float64)
    MB_c = np.ascontiguousarray(M_B_pol, dtype=np.float64)
    bb_c = np.ascontiguousarray(beta_b_init, dtype=np.float64)
    gm_c = np.ascontiguousarray(gamma_init, dtype=np.float64)
    u_c = np.ascontiguousarray(u_init, dtype=np.float64)
    Qz_c = np.ascontiguousarray(Q_z, dtype=np.float64)
    h_c = np.ascontiguousarray(h_s, dtype=np.int64)
    ds_c = np.ascontiguousarray(d_s, dtype=np.float64)
    dm_c = np.ascontiguousarray(d_m, dtype=np.float64)
    gm_b = np.ascontiguousarray(g_m, dtype=np.float64)
    fev_c = np.ascontiguousarray(first_ev_idx, dtype=np.int64)
    moi_c = np.ascontiguousarray(m_of_i, dtype=np.int64)

    n_pol, N = Xw_c.shape
    M = dm_c.size
    H = MB_c.shape[1]
    r = Qz_c.shape[1]
    if q not in (1, 2):
        raise ValueError(f"q must be 1 or 2, got {q}.")
    if MB_c.shape != (n_pol, H) or bb_c.shape != (n_pol,) or gm_c.shape != (n_pol, r) or u_c.shape != (n_pol, H):
        raise ValueError("Stage A per-gene input shape mismatch.")
    if Qz_c.shape != (N, r) or ds_c.shape != (N,) or gm_b.shape != (M,):
        raise ValueError("Stage A cohort array shape mismatch.")
    _validate_indices(h_c, H, N, fev_c, moi_c, M)

    out_ok = np.empty(n_pol, dtype=np.uint8)
    out_U_prof = np.empty((n_pol, q), dtype=np.float64)
    out_I_prof = np.empty((n_pol, q, q), dtype=np.float64)
    out_beta_w = np.empty((n_pol, q), dtype=np.float64)
    out_beta_b = np.empty(n_pol, dtype=np.float64)
    out_gamma = np.empty((n_pol, r), dtype=np.float64)
    out_u = np.empty((n_pol, H), dtype=np.float64)
    out_V_cr2 = np.empty((n_pol, q, q), dtype=np.float64)
    out_V_model = np.empty((n_pol, q, q), dtype=np.float64)
    out_eta_raw = np.empty(n_pol, dtype=np.float64)
    out_df_marg = np.empty((n_pol, q), dtype=np.float64)
    out_e_h = np.empty((n_pol, H, q), dtype=np.float64)
    out_orth_h = np.empty((n_pol, H, q), dtype=np.float64)
    out_prec_h = np.empty((n_pol, H, q), dtype=np.float64)

    rc = lib.quickmaffs_survival_stage_a_polish_f64(
        _ptr_f64(Xw_c), _ptr_f64(MB_c), _ptr_f64(bb_c), _ptr_f64(gm_c), _ptr_f64(u_c),
        _ptr_f64(Qz_c), _ptr_i64(h_c), _ptr_f64(ds_c), _ptr_f64(dm_c), _ptr_f64(gm_b),
        _ptr_i64(fev_c), _ptr_i64(moi_c),
        n_pol, N, M, H, r, int(q), float(tau2_hat), int(max_iter), int(n_threads),
        _ptr_u8(out_ok), _ptr_f64(out_U_prof), _ptr_f64(out_I_prof), _ptr_f64(out_beta_w),
        _ptr_f64(out_beta_b), _ptr_f64(out_gamma), _ptr_f64(out_u),
        _ptr_f64(out_V_cr2), _ptr_f64(out_V_model), _ptr_f64(out_eta_raw), _ptr_f64(out_df_marg),
        _ptr_f64(out_e_h), _ptr_f64(out_orth_h), _ptr_f64(out_prec_h),
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_survival_stage_a_polish_f64 failed with rc={rc}.")
    return {
        "ok": out_ok.astype(bool),
        "U_prof": out_U_prof,
        "I_prof": out_I_prof,
        "beta_w": out_beta_w,
        "beta_b": out_beta_b,
        "gamma": out_gamma,
        "u": out_u,
        "V_cr2": out_V_cr2,
        "V_model": out_V_model,
        "eta_raw": out_eta_raw,
        "df_marg": out_df_marg,
        "e_h": out_e_h,
        "orth_h": out_orth_h,
        "prec_h": out_prec_h,
    }


def stage_b_polish_native(
    X_w_pol: np.ndarray,
    M_B_pol: np.ndarray,
    has_b_pol: np.ndarray,
    beta_w_init: np.ndarray,
    beta_b_init: np.ndarray,
    gamma_init: np.ndarray,
    u_init: np.ndarray,
    Q_z: np.ndarray,
    h_s: np.ndarray,
    d_s: np.ndarray,
    d_m: np.ndarray,
    g_m: np.ndarray,
    first_ev_idx: np.ndarray,
    m_of_i: np.ndarray,
    tau2_hat: float,
    q: int,
    *,
    max_iter: int = 10,
    n_threads: int = 0,
) -> dict[str, np.ndarray]:
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("libquickmaffs_survival.so is not available.")
    Xw_c = np.ascontiguousarray(X_w_pol, dtype=np.float64)
    MB_c = np.ascontiguousarray(M_B_pol, dtype=np.float64)
    hb_c = np.ascontiguousarray(has_b_pol, dtype=np.uint8)
    bw_c = np.ascontiguousarray(beta_w_init, dtype=np.float64)
    bb_c = np.ascontiguousarray(beta_b_init, dtype=np.float64)
    gm_c = np.ascontiguousarray(gamma_init, dtype=np.float64)
    u_c = np.ascontiguousarray(u_init, dtype=np.float64)
    Qz_c = np.ascontiguousarray(Q_z, dtype=np.float64)
    h_c = np.ascontiguousarray(h_s, dtype=np.int64)
    ds_c = np.ascontiguousarray(d_s, dtype=np.float64)
    dm_c = np.ascontiguousarray(d_m, dtype=np.float64)
    gm_b = np.ascontiguousarray(g_m, dtype=np.float64)
    fev_c = np.ascontiguousarray(first_ev_idx, dtype=np.int64)
    moi_c = np.ascontiguousarray(m_of_i, dtype=np.int64)

    n_pol, N = Xw_c.shape
    M = dm_c.size
    H = MB_c.shape[1]
    r = Qz_c.shape[1]
    if q not in (1, 2):
        raise ValueError(f"q must be 1 or 2, got {q}.")
    if MB_c.shape != (n_pol, H) or hb_c.shape != (n_pol,) or bw_c.shape != (n_pol, q) or bb_c.shape != (n_pol,) or gm_c.shape != (n_pol, r) or u_c.shape != (n_pol, H):
        raise ValueError("Stage B per-gene input shape mismatch.")
    if Qz_c.shape != (N, r) or ds_c.shape != (N,) or gm_b.shape != (M,):
        raise ValueError("Stage B cohort array shape mismatch.")
    _validate_indices(h_c, H, N, fev_c, moi_c, M)

    out_ok = np.empty(n_pol, dtype=np.uint8)
    out_U_prof = np.empty((n_pol, q), dtype=np.float64)
    out_I_prof = np.empty((n_pol, q, q), dtype=np.float64)
    out_beta_w = np.empty((n_pol, q), dtype=np.float64)
    out_V_cr2 = np.empty((n_pol, q, q), dtype=np.float64)
    out_V_model = np.empty((n_pol, q, q), dtype=np.float64)
    out_eta_raw = np.empty(n_pol, dtype=np.float64)
    out_df_marg = np.empty((n_pol, q), dtype=np.float64)
    out_e_h = np.empty((n_pol, H, q), dtype=np.float64)
    out_orth_h = np.empty((n_pol, H, q), dtype=np.float64)
    out_prec_h = np.empty((n_pol, H, q), dtype=np.float64)

    rc = lib.quickmaffs_survival_stage_b_polish_f64(
        _ptr_f64(Xw_c), _ptr_f64(MB_c), _ptr_u8(hb_c),
        _ptr_f64(bw_c), _ptr_f64(bb_c), _ptr_f64(gm_c), _ptr_f64(u_c),
        _ptr_f64(Qz_c), _ptr_i64(h_c), _ptr_f64(ds_c), _ptr_f64(dm_c), _ptr_f64(gm_b),
        _ptr_i64(fev_c), _ptr_i64(moi_c),
        n_pol, N, M, H, r, int(q), float(tau2_hat), int(max_iter), int(n_threads),
        _ptr_u8(out_ok), _ptr_f64(out_U_prof), _ptr_f64(out_I_prof), _ptr_f64(out_beta_w),
        _ptr_f64(out_V_cr2), _ptr_f64(out_V_model), _ptr_f64(out_eta_raw), _ptr_f64(out_df_marg),
        _ptr_f64(out_e_h), _ptr_f64(out_orth_h), _ptr_f64(out_prec_h),
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_survival_stage_b_polish_f64 failed with rc={rc}.")
    return {
        "ok": out_ok.astype(bool),
        "U_prof": out_U_prof,
        "I_prof": out_I_prof,
        "beta_w": out_beta_w,
        "V_cr2": out_V_cr2,
        "V_model": out_V_model,
        "eta_raw": out_eta_raw,
        "df_marg": out_df_marg,
        "e_h": out_e_h,
        "orth_h": out_orth_h,
        "prec_h": out_prec_h,
    }


def finegray_eval_single_native(
    X: np.ndarray,
    beta_in: np.ndarray,
    st_s: np.ndarray,
    cs_of_i: np.ndarray,
    first_ev_idx: np.ndarray,
    m_of_i: np.ndarray,
    d_m: np.ndarray,
    G_ev: np.ndarray,
    invG_i: np.ndarray,
    c_stratum_off: np.ndarray,
    c_cnt: np.ndarray,
    n_c_risk: np.ndarray,
    comp_end_idx: np.ndarray,
    m_after_u: np.ndarray,
    r_risk_i: np.ndarray,
    r_cens_i: np.ndarray,
    *,
    offset: np.ndarray | None = None,
    fit_mle: bool = False,
    max_iter: int = 40,
    tol: float = 1e-11,
    return_residuals: bool = True,
) -> dict[str, Any]:
    """Call bare-metal C++17 ``quickmaffs_finegray_eval_single_f64``."""
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_finegray_eval_single_f64"):
        raise RuntimeError("quickmaffs_finegray_eval_single_f64 is not available in libquickmaffs_survival.so.")
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    if X_c.ndim == 1:
        X_c = np.ascontiguousarray(X_c[:, None], dtype=np.float64)
    elif X_c.ndim != 2:
        raise ValueError(f"X must be 1-D or 2-D, got shape {X_c.shape}.")
    N, p = X_c.shape
    off_c = np.ascontiguousarray(offset, dtype=np.float64).reshape(-1) if offset is not None else None
    b_c = np.ascontiguousarray(beta_in, dtype=np.float64).reshape(-1)
    st_c = np.ascontiguousarray(st_s, dtype=np.int64).reshape(-1)
    cs_c = np.ascontiguousarray(cs_of_i, dtype=np.int64).reshape(-1)
    fev_c = np.ascontiguousarray(first_ev_idx, dtype=np.int64).reshape(-1)
    moi_c = np.ascontiguousarray(m_of_i, dtype=np.int64).reshape(-1)
    dm_c = np.ascontiguousarray(d_m, dtype=np.float64).reshape(-1)
    Gev_c = np.ascontiguousarray(G_ev, dtype=np.float64)
    invG_c = np.ascontiguousarray(invG_i, dtype=np.float64).reshape(-1)
    csoff_c = np.ascontiguousarray(c_stratum_off, dtype=np.int64).reshape(-1)
    ccnt_c = np.ascontiguousarray(c_cnt, dtype=np.float64).reshape(-1)
    ncr_c = np.ascontiguousarray(n_c_risk, dtype=np.float64).reshape(-1)
    cend_c = np.ascontiguousarray(comp_end_idx, dtype=np.int64).reshape(-1)
    mau_c = np.ascontiguousarray(m_after_u, dtype=np.int64).reshape(-1)
    rr_c = np.ascontiguousarray(r_risk_i, dtype=np.int64).reshape(-1)
    rc_c = np.ascontiguousarray(r_cens_i, dtype=np.int64).reshape(-1)

    M = dm_c.size
    if Gev_c.ndim != 2:
        raise ValueError(f"G_ev must be 2-D, got shape {Gev_c.shape}.")
    S_G = Gev_c.shape[0]
    K_tot = ccnt_c.size
    if (
        b_c.shape != (p,)
        or st_c.shape != (N,)
        or cs_c.shape != (N,)
        or moi_c.shape != (N,)
        or invG_c.shape != (N,)
        or rr_c.shape != (N,)
        or rc_c.shape != (N,)
        or fev_c.shape != (M,)
    ):
        raise ValueError("finegray_eval_single_native patient/event/parameter shape mismatch.")
    if off_c is not None and off_c.shape != (N,):
        raise ValueError("offset length mismatch.")
    if (
        Gev_c.shape != (S_G, M)
        or csoff_c.shape != (S_G + 1,)
        or ncr_c.shape != (K_tot,)
        or cend_c.shape != (K_tot,)
        or mau_c.shape != (K_tot,)
    ):
        raise ValueError("Fine-Gray censoring stratum/table shape mismatch.")

    out_beta = np.empty(p, dtype=np.float64)
    out_ll = np.empty(1, dtype=np.float64)
    out_score = np.empty(p, dtype=np.float64)
    out_hess = np.empty((p, p), dtype=np.float64)
    out_u = np.empty((N, p), dtype=np.float64) if return_residuals else None
    out_psi = np.empty((N, p), dtype=np.float64) if return_residuals else None
    out_conv = np.empty(1, dtype=np.uint8)

    rc = lib.quickmaffs_finegray_eval_single_f64(
        _ptr_f64(X_c), _ptr_f64(off_c), _ptr_f64(b_c),
        _ptr_i64(st_c), _ptr_i64(cs_c), _ptr_i64(fev_c), _ptr_i64(moi_c),
        _ptr_f64(dm_c), _ptr_f64(Gev_c), _ptr_f64(invG_c),
        _ptr_i64(csoff_c), _ptr_f64(ccnt_c), _ptr_f64(ncr_c),
        _ptr_i64(cend_c), _ptr_i64(mau_c), _ptr_i64(rr_c), _ptr_i64(rc_c),
        N, p, M, S_G, K_tot,
        1 if fit_mle else 0, int(max_iter), float(tol),
        _ptr_f64(out_beta), _ptr_f64(out_ll), _ptr_f64(out_score), _ptr_f64(out_hess),
        _ptr_f64(out_u), _ptr_f64(out_psi), _ptr_u8(out_conv),
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_finegray_eval_single_f64 failed with rc={rc}.")
    res: dict[str, Any] = {
        "beta": out_beta,
        "loglik": float(out_ll[0]),
        "score": out_score,
        "hessian": out_hess,
        "converged": bool(out_conv[0] != 0),
    }
    if return_residuals and out_u is not None and out_psi is not None:
        res["u_naive"] = out_u
        res["psi_ipcw"] = out_psi
        res["u_fg"] = out_u + out_psi
    return res


def finegray_frailty_batch_native(
    X_w: np.ndarray,
    M_B: np.ndarray,
    has_var_b: np.ndarray,
    h_s: np.ndarray,
    st_s: np.ndarray,
    cs_of_i: np.ndarray,
    Q_z: np.ndarray,
    first_ev_idx: np.ndarray,
    m_of_i: np.ndarray,
    d_m: np.ndarray,
    G_ev: np.ndarray,
    invG_i: np.ndarray,
    c_stratum_off: np.ndarray,
    c_cnt: np.ndarray,
    n_c_risk: np.ndarray,
    comp_end_idx: np.ndarray,
    m_after_u: np.ndarray,
    r_risk_i: np.ndarray,
    r_cens_i: np.ndarray,
    gamma_null: np.ndarray,
    u_null: np.ndarray,
    tau2_hat: float,
    ll_fg_null: float,
    w_null: np.ndarray,
    S0_null: np.ndarray,
    dH0_null: np.ndarray,
    H_G_null: np.ndarray,
    Lam0_null: np.ndarray,
    M0_null: np.ndarray,
    D_z0_null: np.ndarray,
    I_uu_null: np.ndarray,
    M_hosp0: np.ndarray,
    K_base_pinv: np.ndarray,
    C_base_from_m: np.ndarray,
    Kinv_C: np.ndarray,
    U_hosp_base_naive: np.ndarray,
    Psi_hosp_base: np.ndarray,
    Ubase_Kinv_naive: np.ndarray,
    Psibase_Kinv: np.ndarray,
    U_hosp_u_naive: np.ndarray,
    Psi_hosp_u: np.ndarray,
    C0_le_u_null: np.ndarray,
    use_u: bool,
    *,
    polish_mode: int = 1,
    max_iter_a: int = 12,
    max_iter_b: int = 12,
    return_ipcw_decomp: bool = False,
    n_threads: int = 0,
) -> dict[str, np.ndarray]:
    """Call bare-metal C++17 OpenMP ``quickmaffs_finegray_frailty_batch_f64``."""
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_finegray_frailty_batch_f64"):
        raise RuntimeError("quickmaffs_finegray_frailty_batch_f64 is not available in libquickmaffs_survival.so.")

    Xw_c = np.ascontiguousarray(X_w, dtype=np.float64)
    MB_c = np.ascontiguousarray(M_B, dtype=np.float64)
    hv_c = np.ascontiguousarray(has_var_b, dtype=np.uint8)
    h_c = np.ascontiguousarray(h_s, dtype=np.int64)
    st_c = np.ascontiguousarray(st_s, dtype=np.int64)
    cs_c = np.ascontiguousarray(cs_of_i, dtype=np.int64)
    Qz_c = np.ascontiguousarray(Q_z, dtype=np.float64)
    fev_c = np.ascontiguousarray(first_ev_idx, dtype=np.int64)
    moi_c = np.ascontiguousarray(m_of_i, dtype=np.int64)
    dm_c = np.ascontiguousarray(d_m, dtype=np.float64)
    Gev_c = np.ascontiguousarray(G_ev, dtype=np.float64)
    invG_c = np.ascontiguousarray(invG_i, dtype=np.float64)
    csoff_c = np.ascontiguousarray(c_stratum_off, dtype=np.int64)
    ccnt_c = np.ascontiguousarray(c_cnt, dtype=np.float64)
    ncr_c = np.ascontiguousarray(n_c_risk, dtype=np.float64)
    cend_c = np.ascontiguousarray(comp_end_idx, dtype=np.int64)
    mau_c = np.ascontiguousarray(m_after_u, dtype=np.int64)
    rr_c = np.ascontiguousarray(r_risk_i, dtype=np.int64)
    rc_c = np.ascontiguousarray(r_cens_i, dtype=np.int64)
    gn_c = np.ascontiguousarray(gamma_null, dtype=np.float64)
    un_c = np.ascontiguousarray(u_null, dtype=np.float64)
    wn_c = np.ascontiguousarray(w_null, dtype=np.float64)
    S0_c = np.ascontiguousarray(S0_null, dtype=np.float64)
    dH0_c = np.ascontiguousarray(dH0_null, dtype=np.float64)
    HG_c = np.ascontiguousarray(H_G_null, dtype=np.float64)
    Lam0_c = np.ascontiguousarray(Lam0_null, dtype=np.float64)
    M0_c = np.ascontiguousarray(M0_null, dtype=np.float64)
    Dz0_c = np.ascontiguousarray(D_z0_null, dtype=np.float64)
    Iuu_c = np.ascontiguousarray(I_uu_null, dtype=np.float64)
    Mh0_c = np.ascontiguousarray(M_hosp0, dtype=np.float64)
    Kbp_c = np.ascontiguousarray(K_base_pinv, dtype=np.float64)
    Cbm_c = np.ascontiguousarray(C_base_from_m, dtype=np.float64)
    KC_c = np.ascontiguousarray(Kinv_C, dtype=np.float64)
    Uhbn_c = np.ascontiguousarray(U_hosp_base_naive, dtype=np.float64)
    Phb_c = np.ascontiguousarray(Psi_hosp_base, dtype=np.float64)
    UbKn_c = np.ascontiguousarray(Ubase_Kinv_naive, dtype=np.float64)
    PbK_c = np.ascontiguousarray(Psibase_Kinv, dtype=np.float64)
    Uhun_c = np.ascontiguousarray(U_hosp_u_naive, dtype=np.float64)
    Phu_c = np.ascontiguousarray(Psi_hosp_u, dtype=np.float64)
    C0u_c = np.ascontiguousarray(C0_le_u_null, dtype=np.float64)

    if Xw_c.ndim != 2 or MB_c.ndim != 2 or Qz_c.ndim != 2 or Gev_c.ndim != 2 or Kbp_c.ndim != 2:
        raise ValueError("finegray_frailty_batch_native requires 2-D matrix inputs for X_w, M_B, Q_z, G_ev, K_base_pinv.")
    B, N = Xw_c.shape
    M = S0_c.size
    H = MB_c.shape[1]
    S_G = Gev_c.shape[0]
    K_tot = ccnt_c.size
    r_cov = Qz_c.shape[1]
    dim0 = Kbp_c.shape[0]
    expected_dim0 = r_cov + (H if use_u else 0)
    if dim0 != expected_dim0:
        raise ValueError(
            f"K_base_pinv dim0 ({dim0}) must equal r_cov + (H if use_u else 0) ({expected_dim0})."
        )
    if (
        MB_c.shape != (B, H)
        or hv_c.shape != (B,)
        or h_c.shape != (N,)
        or st_c.shape != (N,)
        or cs_c.shape != (N,)
        or Qz_c.shape != (N, r_cov)
        or fev_c.shape != (M,)
        or moi_c.shape != (N,)
        or dm_c.shape != (M,)
        or Gev_c.shape != (S_G, M)
        or invG_c.shape != (N,)
        or csoff_c.shape != (S_G + 1,)
        or ncr_c.shape != (K_tot,)
        or cend_c.shape != (K_tot,)
        or mau_c.shape != (K_tot,)
        or rr_c.shape != (N,)
        or rc_c.shape != (N,)
        or gn_c.shape != (r_cov,)
        or un_c.shape != (H,)
        or wn_c.shape != (N,)
        or S0_c.shape != (M,)
        or dH0_c.shape != (M,)
        or HG_c.shape != (S_G, M + 1)
        or Lam0_c.shape != (N,)
        or M0_c.shape != (N,)
        or Dz0_c.shape != (N, r_cov)
        or Iuu_c.shape != (H, H)
        or Mh0_c.shape != (H,)
        or Kbp_c.shape != (dim0, dim0)
        or Cbm_c.shape != (dim0, H)
        or KC_c.shape != (dim0, H)
        or Uhbn_c.shape != (H, dim0)
        or Phb_c.shape != (H, dim0)
        or UbKn_c.shape != (H, dim0)
        or PbK_c.shape != (H, dim0)
        or Uhun_c.shape != (H, H)
        or Phu_c.shape != (H, H)
        or C0u_c.shape != (K_tot,)
    ):
        raise ValueError("finegray_frailty_batch_native input array shape mismatch.")
    _validate_indices(h_c, H, N, fev_c, moi_c, M)

    out_ok = np.empty(B, dtype=np.uint8)
    out_U_prof = np.empty(B, dtype=np.float64)
    out_I_prof = np.empty(B, dtype=np.float64)
    out_beta_w = np.empty(B, dtype=np.float64)
    out_V_cr2 = np.empty(B, dtype=np.float64)
    out_V_model = np.empty(B, dtype=np.float64)
    out_df_marg = np.empty(B, dtype=np.float64)
    out_loglik = np.empty(B, dtype=np.float64)
    out_e_h = np.empty((B, H), dtype=np.float64)
    out_orth_h = np.empty((B, H), dtype=np.float64)
    out_prec_h = np.empty((B, H), dtype=np.float64)
    out_un = np.empty((B, H), dtype=np.float64) if return_ipcw_decomp else None
    out_ps = np.empty((B, H), dtype=np.float64) if return_ipcw_decomp else None
    out_pol_null = np.empty(B, dtype=np.uint8)
    out_pol_full = np.empty(B, dtype=np.uint8)

    rc = lib.quickmaffs_finegray_frailty_batch_f64(
        _ptr_f64(Xw_c), _ptr_f64(MB_c), _ptr_u8(hv_c),
        _ptr_i64(h_c), _ptr_i64(st_c), _ptr_i64(cs_c), _ptr_f64(Qz_c),
        _ptr_i64(fev_c), _ptr_i64(moi_c), _ptr_f64(dm_c), _ptr_f64(Gev_c), _ptr_f64(invG_c),
        _ptr_i64(csoff_c), _ptr_f64(ccnt_c), _ptr_f64(ncr_c), _ptr_i64(cend_c), _ptr_i64(mau_c),
        _ptr_i64(rr_c), _ptr_i64(rc_c),
        _ptr_f64(gn_c), _ptr_f64(un_c), float(tau2_hat), float(ll_fg_null),
        _ptr_f64(wn_c), _ptr_f64(S0_c), _ptr_f64(dH0_c), _ptr_f64(HG_c),
        _ptr_f64(Lam0_c), _ptr_f64(M0_c), _ptr_f64(Dz0_c), _ptr_f64(Iuu_c), _ptr_f64(Mh0_c),
        _ptr_f64(Kbp_c), _ptr_f64(Cbm_c), _ptr_f64(KC_c),
        _ptr_f64(Uhbn_c), _ptr_f64(Phb_c), _ptr_f64(UbKn_c), _ptr_f64(PbK_c),
        _ptr_f64(Uhun_c), _ptr_f64(Phu_c), _ptr_f64(C0u_c),
        B, N, M, H, S_G, K_tot, r_cov, dim0,
        1 if use_u else 0, int(polish_mode), int(max_iter_a), int(max_iter_b), int(n_threads),
        _ptr_u8(out_ok), _ptr_f64(out_U_prof), _ptr_f64(out_I_prof), _ptr_f64(out_beta_w),
        _ptr_f64(out_V_cr2), _ptr_f64(out_V_model), _ptr_f64(out_df_marg), _ptr_f64(out_loglik),
        _ptr_f64(out_e_h), _ptr_f64(out_orth_h), _ptr_f64(out_prec_h),
        _ptr_f64(out_un), _ptr_f64(out_ps), _ptr_u8(out_pol_null), _ptr_u8(out_pol_full),
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_finegray_frailty_batch_f64 failed with rc={rc}.")
    res: dict[str, np.ndarray] = {
        "ok": out_ok.astype(bool),
        "U_prof": out_U_prof,
        "I_prof": out_I_prof,
        "beta_w": out_beta_w,
        "V_cr2": out_V_cr2,
        "V_model": out_V_model,
        "df_marg": out_df_marg,
        "loglik": out_loglik,
        "e_h": out_e_h,
        "orth_h": out_orth_h,
        "prec_h": out_prec_h,
        "polished_null": out_pol_null.astype(bool),
        "polished_full": out_pol_full.astype(bool),
    }
    if return_ipcw_decomp and out_un is not None and out_ps is not None:
        res["u_hosp_naive"] = out_un
        res["psi_hosp_ipcw"] = out_ps
    return res


# ---------------------------------------------------------------------------
# Spec 07.4: Studentized Double-Saddlepoint EL-SPA-CR2 (Pure-NumPy + Native)
# ---------------------------------------------------------------------------


_HAS_MATH_FMA: bool = hasattr(math, "fma")


def _two_prod(a: float, b: float) -> tuple[float, float]:
    """Exact IEEE-754 TwoProd: returns (p_hi, p_lo) with p_hi + p_lo == a * b in exact real arithmetic."""
    p = a * b
    if not math.isfinite(p):
        return p, 0.0
    if _HAS_MATH_FMA:
        return p, math.fma(a, b, -p)
    # Overflow-safe Dekker-Veltkamp fallback for Python < 3.13
    am, ea = math.frexp(a)
    bm, eb = math.frexp(b)
    pm = am * bm
    ca = 134217729.0 * am
    a_hi = ca - (ca - am)
    a_lo = am - a_hi
    cb = 134217729.0 * bm
    b_hi = cb - (cb - bm)
    b_lo = bm - b_hi
    em = ((a_hi * b_hi - pm) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, math.ldexp(em, ea + eb)


def _eval_el_spa_cgf_py(
    zeta: float,
    lambda_emp: float,
    sq_lam: float,
    u_max: float,
    d_act: np.ndarray,
    sq_d_act: np.ndarray,
    u_act: np.ndarray,
) -> tuple[float, float, float]:
    """Exact overflow-safe evaluation of Gaussian-Rademacher convolution CGF (K0, K1, K2)."""
    one_m_lam = 1.0 - lambda_emp
    K0 = 0.5 * one_m_lam * zeta * zeta
    K1 = one_m_lam * zeta
    K2 = one_m_lam
    alpha = zeta * sq_lam * sq_d_act  # (H_act,)
    m_h = alpha * u_max  # (H_act,)
    a_hj = alpha[:, None] * u_act[None, :]  # (H_act, H_act)
    small_m = m_h < 0.5
    if np.any(small_m):
        a_sm = a_hj[small_m]
        sh_half = np.sinh(0.5 * a_sm)
        ch_m1 = 2.0 * sh_half * sh_half
        c_sm = 1.0 + ch_m1
        s_sm = np.sinh(a_sm)
        Z_sm = np.maximum(c_sm @ d_act, 1e-300)
        z_m1_sm = np.maximum(ch_m1 @ d_act, 0.0)
        mu_sm = (s_sm @ (d_act * u_act)) / Z_sm
        m2_sm = (c_sm @ (d_act * u_act * u_act)) / Z_sm
        v_sm = np.maximum(0.0, m2_sm - mu_sm * mu_sm)
        K0 += float(np.sum(np.log1p(z_m1_sm)))
        K1 += float(np.dot(sq_lam * sq_d_act[small_m], mu_sm))
        K2 += float(np.dot(lambda_emp * d_act[small_m], v_sm))
    big_m = ~small_m
    if np.any(big_m):
        a_bg = a_hj[big_m]
        m_bg = m_h[big_m][:, None]
        ep = np.exp(a_bg - m_bg)
        em = np.exp(-a_bg - m_bg)
        c_bg = 0.5 * (ep + em)
        a_small_safe = np.where(a_bg < 0.5, a_bg, 0.0)
        s_bg = np.where(a_bg < 0.5, np.exp(-m_bg) * np.sinh(a_small_safe), 0.5 * (ep - em))
        Z_bg = np.maximum(c_bg @ d_act, 1e-300)
        mu_bg = (s_bg @ (d_act * u_act)) / Z_bg
        m2_bg = (c_bg @ (d_act * u_act * u_act)) / Z_bg
        v_bg = np.maximum(0.0, m2_bg - mu_bg * mu_bg)
        K0 += float(np.sum(m_h[big_m] + np.log(Z_bg)))
        K1 += float(np.dot(sq_lam * sq_d_act[big_m], mu_bg))
        K2 += float(np.dot(lambda_emp * d_act[big_m], v_bg))
    return K0, K1, K2


def _el_spa_cr2_python_core(
    scores_soa: np.ndarray,
    precision_soa: np.ndarray | None,
    e_cr2_soa: np.ndarray | None,
    v_ref_in: np.ndarray | None,
    nu_ref_in: np.ndarray | None,
    c_u: float,
    use_subgaussian_cap: bool,
) -> dict[str, np.ndarray]:
    """Exact pure-NumPy reference implementation of Spec 07.4 EL-SPA-CR2."""
    H, G = scores_soa.shape
    out_p = np.ones(G, dtype=np.float64)
    out_tau = np.zeros(G, dtype=np.float64)
    out_nu_bm = np.ones(G, dtype=np.float64)
    out_nu_ref = np.ones(G, dtype=np.float64)
    out_v_cr2 = np.zeros(G, dtype=np.float64)
    out_lam = np.zeros(G, dtype=np.float64)
    out_w_adj = np.zeros(G, dtype=np.float64)

    if H < 2 or G == 0:
        return {
            "p_el_spa": out_p,
            "tau": out_tau,
            "nu_bm": out_nu_bm,
            "nu_ref": out_nu_ref,
            "v_cr2": out_v_cr2,
            "lambda_emp": out_lam,
            "w_adj": out_w_adj,
        }

    for g in range(G):
        s_col = scores_soa[:, g]
        w_col = precision_soa[:, g] if precision_soa is not None else np.ones(H, dtype=np.float64)
        e_col_in = e_cr2_soa[:, g] if e_cr2_soa is not None else None

        if (not np.all(np.isfinite(s_col))) or (not np.all(np.isfinite(w_col))) or (
            e_col_in is not None and not np.all(np.isfinite(e_col_in))
        ):
            out_p[g] = math.nan
            out_tau[g] = math.nan
            out_nu_bm[g] = math.nan
            out_nu_ref[g] = math.nan
            out_v_cr2[g] = math.nan
            out_lam[g] = math.nan
            out_w_adj[g] = math.nan
            continue

        w_pos = np.maximum(w_col, 0.0)
        w_max = float(np.max(w_pos))
        if not (w_max > 0.0):
            continue
        # Exact power-of-2 scaling via frexp/ldexp: max(w_p2) in [1.0, 2.0), zero mantissa rounding
        _, exp_w = math.frexp(w_max)
        shift_w = -(exp_w - 1)
        w_p2 = np.ldexp(w_pos, shift_w)
        w_sum_p2 = float(np.sum(w_p2))
        d_raw = w_p2 / w_sum_p2
        act = d_raw > 1e-8
        H_act = int(np.sum(act))
        if H_act < 2:
            continue
        w_act_p2 = w_p2[act]
        w_sum_act_p2 = float(np.sum(w_act_p2))
        V_model = math.ldexp(1.0 / (w_sum_act_p2 if w_sum_act_p2 > 0.0 else w_sum_p2), shift_w)
        d_act = d_raw[act]
        d_act = d_act / float(np.sum(d_act))
        if float(np.max(d_act)) >= 0.995:
            continue

        s_act = s_col[act]
        theta_hat = float(np.sum(s_act))
        omd = np.maximum(1.0 - d_act, 1e-6)
        inv_sq_omd = 1.0 / np.sqrt(omd)
        if e_col_in is not None:
            e_act = e_col_in[act]
            V_cr2 = float(np.dot(e_act, e_act))
        else:
            a_ref = int(np.argmax(d_act))
            w_ref_p2 = float(w_act_p2[a_ref])
            s_ref = float(s_act[a_ref])
            if bool(np.all(w_act_p2 == w_ref_p2)):
                ds_act = s_act - s_ref
            else:
                b_ref = s_ref / w_ref_p2
                ds_act = np.empty(H_act, dtype=np.float64)
                for a_i in range(H_act):
                    p_hi, p_lo = _two_prod(b_ref, float(w_act_p2[a_i]))
                    ds_act[a_i] = (float(s_act[a_i]) - p_hi) - p_lo
            ds_sum = float(np.sum(ds_act))
            e_act = (ds_act - d_act * ds_sum) * inv_sq_omd
            V_cr2 = float(np.dot(e_act, e_act))
            ds_max = float(np.max(np.abs(ds_act)))
            if ds_max == 0.0:
                V_cr2 = 0.0
            else:
                inv_ds_max = 1.0 / ds_max
                en = e_act * inv_ds_max
                dn = ds_act * inv_ds_max
                if float(np.dot(en, en)) <= 1e-28 * float(np.dot(dn, dn)):
                    V_cr2 = 0.0

        m_act = d_act * inv_sq_omd
        m2 = m_act * m_act
        sum_m2 = float(np.sum(m2))
        denom_bm = max(float(np.dot(d_act, d_act)) + sum_m2 * sum_m2 - float(np.dot(m2, m2)), 1e-30)
        nu_bm = max(1.0, 1.0 / denom_bm)
        out_nu_bm[g] = nu_bm
        out_v_cr2[g] = V_cr2

        V_ref = float(v_ref_in[g]) if v_ref_in is not None else V_cr2
        nu_ref_raw = float(nu_ref_in[g]) if nu_ref_in is not None else nu_bm
        if (
            not math.isfinite(V_ref)
            or not math.isfinite(nu_ref_raw)
            or nu_ref_raw <= 0.0
            or V_ref <= 1e-24 * V_model
            or theta_hat == 0.0
        ):
            out_nu_ref[g] = max(nu_ref_raw, 1.0) if math.isfinite(nu_ref_raw) else 1.0
            continue

        nu_g = max(nu_ref_raw, 1.0)
        tau_g = abs(theta_hat) / math.sqrt(V_ref)
        lambda_emp = min(max((nu_bm - 2.0) / (nu_bm + 4.0), 0.0), 1.0)
        out_tau[g] = tau_g
        out_nu_ref[g] = nu_g
        out_lam[g] = lambda_emp

        r_tn = tau_g / math.sqrt(nu_g)
        if r_tn > 1e100:
            w_gauss = math.sqrt(nu_g * (2.0 * math.log(r_tn)))
        else:
            w_gauss = math.sqrt(nu_g * math.log1p(r_tn * r_tn))

        if lambda_emp <= 1e-12 or tau_g < 1e-7:
            out_w_adj[g] = w_gauss
            out_p[g] = float(t_sf_two_sided(tau_g, nu_g))
            continue

        if V_cr2 > 1e-24 * V_model:
            u_raw = e_act / np.sqrt(d_act * V_cr2)
            u_win = np.clip(u_raw, -c_u, c_u)
            ss_u = float(np.sum(d_act * u_win * u_win))
            if ss_u > 1e-12:
                u_act = np.abs(u_win) / math.sqrt(ss_u)
            else:
                u_act = np.ones(H_act, dtype=np.float64)
        else:
            u_act = np.ones(H_act, dtype=np.float64)

        u_max = float(np.max(u_act))
        sq_d_act = np.sqrt(d_act)
        sq_lam = math.sqrt(lambda_emp)
        s_gauss = 1.0 / math.hypot(1.0, r_tn)
        zeta0 = tau_g * s_gauss

        zeta = zeta0
        lo = 0.0
        hi = math.inf
        for _ in range(50):
            K0, K1, K2 = _eval_el_spa_cgf_py(zeta, lambda_emp, sq_lam, u_max, d_act, sq_d_act, u_act)
            tz = tau_g * zeta
            disc = math.hypot(tz, 2.0 * nu_g)
            s_hat = (2.0 * nu_g) / (tz + disc)
            s_prime = -(tau_g * s_hat) / disc
            ts = tau_g * s_hat
            g_val = K1 - ts
            g_der = K2 - tau_g * s_prime
            if g_val < 0.0:
                lo = zeta
            else:
                hi = zeta
            if abs(g_val) <= 1e-12 * max(1.0, ts):
                break
            if math.isfinite(hi) and (hi - lo) <= 1e-13 * max(1.0, zeta):
                break
            z_new = (zeta - g_val / g_der) if g_der > 1e-30 else (0.5 * (lo + hi))
            if math.isfinite(hi):
                if not (lo < z_new < hi):
                    z_new = 0.5 * (lo + hi)
            else:
                if not (z_new > lo):
                    z_new = max(2.0 * zeta, lo + 1.0)
            zeta = z_new

        K0, K1, K2 = _eval_el_spa_cgf_py(zeta, lambda_emp, sq_lam, u_max, d_act, sq_d_act, u_act)
        tz_f = tau_g * zeta
        disc_f = math.hypot(tz_f, 2.0 * nu_g)
        s_hat = (2.0 * nu_g) / (tz_f + disc_f)
        ts_f = tau_g * s_hat

        D_emp = K2 * nu_g * (1.0 + s_hat * s_hat) + ts_f * ts_f
        D_gauss = 2.0 * nu_g
        R_star = max(0.0, zeta * ts_f - K0 + 0.5 * nu_g * (s_hat * s_hat - 1.0 - 2.0 * math.log(s_hat)))
        w_star = math.sqrt(2.0 * R_star)
        u_rel = (zeta / max(zeta0, 1e-300)) * math.sqrt(max(D_emp / D_gauss, 1e-300))

        if w_star <= 0.10:
            w_raw = w_star
        else:
            ratio_u = max((u_rel * w_gauss) / w_star, 1e-6)
            denom = max(w_star, 1.0)
            d2 = denom * denom
            log_r = math.log(ratio_u)
            z_r = log_r / d2
            if z_r > 0.25:
                log_r = d2 * (0.25 + 0.25 * math.tanh(4.0 * (z_r - 0.25)))
            if w_star < 0.30:
                t_bl = (w_star - 0.10) / 0.20
                phi = t_bl * t_bl * t_bl * (10.0 + t_bl * (-15.0 + 6.0 * t_bl))
            else:
                phi = 1.0
            w_raw = max(0.0, w_star + phi * log_r / denom)

        capped = use_subgaussian_cap and (w_raw >= w_gauss)
        w_adj = w_gauss if capped else w_raw
        out_w_adj[g] = w_adj

        if capped or (w_adj == w_gauss):
            out_p[g] = float(t_sf_two_sided(tau_g, nu_g))
        else:
            eta_g = (w_adj * w_adj) / nu_g
            tau_eq = math.sqrt(nu_g * math.expm1(eta_g)) if eta_g <= 700.0 else (math.sqrt(nu_g) * math.exp(0.5 * min(eta_g, 1400.0)))
            out_p[g] = float(t_sf_two_sided(tau_eq, nu_g))

    return {
        "p_el_spa": out_p,
        "tau": out_tau,
        "nu_bm": out_nu_bm,
        "nu_ref": out_nu_ref,
        "v_cr2": out_v_cr2,
        "lambda_emp": out_lam,
        "w_adj": out_w_adj,
    }


def _prepare_standalone_eb_for_el_spa(
    scores_soa: np.ndarray,
    precision_soa: np.ndarray | None,
    e_cr2_soa: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Compute standalone upward-safe Matrix-EB (V_ref, nu_ref) per Spec 07.4 Section 1."""
    H, G = scores_soa.shape
    w_arr = np.maximum(precision_soa, 0.0) if precision_soa is not None else np.ones((H, G), dtype=np.float64)
    fin_col = np.all(np.isfinite(scores_soa), axis=0) & np.all(np.isfinite(w_arr), axis=0)
    if e_cr2_soa is not None:
        fin_col &= np.all(np.isfinite(e_cr2_soa), axis=0)

    w_max = np.max(w_arr, axis=0)
    ok = fin_col & (w_max > 0.0)
    _, exp_w = np.frexp(np.where(ok, w_max, 1.0))
    shift_w = np.where(ok, -(exp_w - 1), 0)
    w_p2 = np.where(ok[None, :], np.ldexp(w_arr, shift_w[None, :]), 0.0)
    w_sum_p2 = np.sum(w_p2, axis=0)
    d_raw = np.where(ok[None, :], w_p2 / np.where(ok & (w_sum_p2 > 0.0), w_sum_p2, 1.0)[None, :], 0.0)
    act = d_raw > 1e-8
    H_act = np.sum(act, axis=0)
    w_sum_act_p2 = np.sum(np.where(act, w_p2, 0.0), axis=0)
    V_model = np.where(
        ok & (w_sum_act_p2 > 0.0),
        np.ldexp(1.0 / np.where(w_sum_act_p2 > 0.0, w_sum_act_p2, 1.0), shift_w),
        1.0,
    )
    d_sum_act = np.sum(np.where(act, d_raw, 0.0), axis=0)
    d_act = np.where(act & (d_sum_act[None, :] > 0.0), d_raw / np.where(d_sum_act > 0.0, d_sum_act, 1.0)[None, :], 0.0)
    d_max = np.max(d_act, axis=0)
    ok &= (H_act >= 2) & (d_max < 0.995)

    inv_sq_omd = 1.0 / np.sqrt(np.maximum(1.0 - d_act, 1e-6))
    act_ok = act & ok[None, :]
    if e_cr2_soa is not None:
        e_act = np.where(act_ok, e_cr2_soa, 0.0)
        V_cr2 = np.sum(e_act * e_act, axis=0)
    else:
        a_ref = np.argmax(d_act, axis=0)
        cols = np.arange(G)
        w_ref_p2 = np.where(ok, w_p2[a_ref, cols], 1.0)
        s_ref = np.where(ok, scores_soa[a_ref, cols], 0.0)
        all_eq_w = np.all((~act_ok) | (w_p2 == w_ref_p2[None, :]), axis=0)
        b_ref = np.where(ok & (~all_eq_w), s_ref / np.where(w_ref_p2 > 0.0, w_ref_p2, 1.0), 0.0)
        bm, eb = np.frexp(b_ref)
        wm = np.where(act_ok, w_p2, 0.0)
        pm = bm[None, :] * wm
        ca = 134217729.0 * bm
        a_hi = ca - (ca - bm)
        a_lo = bm - a_hi
        cb = 134217729.0 * wm
        b_hi = cb - (cb - wm)
        b_lo = wm - b_hi
        em = ((a_hi[None, :] * b_hi - pm) + a_hi[None, :] * b_lo + a_lo[None, :] * b_hi) + a_lo[None, :] * b_lo
        p_hi = b_ref[None, :] * wm
        p_lo = np.ldexp(em, eb[None, :])
        s_safe = np.where(act_ok, scores_soa, 0.0)
        ds_act = np.where(act_ok, np.where(all_eq_w[None, :], s_safe - s_ref[None, :], (s_safe - p_hi) - p_lo), 0.0)
        ds_sum = np.sum(ds_act, axis=0)
        e_act = np.where(act_ok, (ds_act - d_act * ds_sum[None, :]) * inv_sq_omd, 0.0)
        V_cr2 = np.sum(e_act * e_act, axis=0)
        ds_max = np.max(np.abs(ds_act), axis=0)
        ds_max_safe = np.where(ds_max > 0.0, ds_max, 1.0)
        en = e_act / ds_max_safe[None, :]
        dn = ds_act / ds_max_safe[None, :]
        v_norm = np.sum(en * en, axis=0)
        ss_norm = np.sum(dn * dn, axis=0)
        V_cr2 = np.where((ds_max == 0.0) | (v_norm <= 1e-28 * ss_norm), 0.0, V_cr2)

    m_act = np.where(act, d_act * inv_sq_omd, 0.0)
    m2 = m_act * m_act
    sum_m2 = np.sum(m2, axis=0)
    denom_bm = np.maximum(np.sum(d_act * d_act, axis=0) + sum_m2 * sum_m2 - np.sum(m2 * m2, axis=0), 1e-30)
    nu_bm = np.where(ok, np.maximum(1.0, 1.0 / denom_bm), 1.0)
    ok &= (V_cr2 > 1e-24 * V_model)

    n_valid = int(np.sum(ok))
    if n_valid >= 20 and float(np.median(nu_bm[ok])) < 30.0:
        glob_act = np.any(act[:, ok], axis=1)
        H_eff = int(np.sum(glob_act))
        if H_eff >= 3:
            meb = matrix_eb_cr2(
                V_cr2[:, None, None],
                V_model[:, None, None],
                nu_bm,
                cluster_scores=e_act[glob_act].T[:, :, None],
                eb_mask=ok,
                n_clusters=H_eff,
                nu_cap=20.0,
                allow_downward=False,
            )
            v_ref = np.where(ok, np.asarray(meb["V_post"], dtype=np.float64)[:, 0, 0], V_cr2)
            nu_ref = np.where(ok, np.maximum(np.asarray(meb["eta_post"], dtype=np.float64), 1.0), nu_bm)
            return v_ref, nu_ref, True
    return V_cr2, nu_bm, False


def _el_spa_skewness_and_calibration(
    scores_soa: np.ndarray,
    prec_soa: np.ndarray | None,
    e_soa: np.ndarray | None,
    core: dict[str, np.ndarray],
    *,
    apply_calibration: bool,
    auto_max_h: int | None,
    max_h_warn: int = 12,
    skew_threshold: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute shift- & scale-invariant CR2 residual skewness and optional upward-safe Hall (1992) calibration.

    Computes precision-weighted moment skewness of deleveraged CR2 cluster innovations
    (which reduces identically to raw sample skewness for uniform weights while remaining
    invariant under unit rescaling ``(s, w) -> (alpha*s, w/alpha^2)`` and H1 additive
    shifts ``s -> s + d*Delta``). When ``apply_calibration`` is enabled for small
    unmoderated clusters, applies an upward-safe monotone Hall (1992) skewness-adjusted
    Student-t safeguard ``p = max(p_el_spa, p_hall)`` that strictly preserves sub-Gaussian
    conservatism and native-vs-Python parity.
    """
    H, G = scores_soa.shape
    skew = np.full(G, np.nan, dtype=np.float64)
    skew_warn = np.zeros(G, dtype=np.bool_)
    skew_cal = np.zeros(G, dtype=np.bool_)
    if H < 2 or G == 0:
        return skew, skew_warn, skew_cal

    p_el = core["p_el_spa"]
    tau_arr = core["tau"]
    nu_arr = core["nu_ref"]

    w_arr = np.maximum(prec_soa, 0.0) if prec_soa is not None else np.ones((H, G), dtype=np.float64)
    fin_col = np.all(np.isfinite(scores_soa), axis=0) & np.all(np.isfinite(w_arr), axis=0)
    if e_soa is not None:
        fin_col &= np.all(np.isfinite(e_soa), axis=0)
    if not np.any(fin_col):
        return skew, skew_warn, skew_cal

    w_max = np.max(w_arr, axis=0)
    ok = fin_col & (w_max > 0.0)
    if not np.any(ok):
        return skew, skew_warn, skew_cal

    _, exp_w = np.frexp(np.where(ok, w_max, 1.0))
    shift_w = np.where(ok, -(exp_w - 1), 0)
    w_p2 = np.where(ok[None, :], np.ldexp(w_arr, shift_w[None, :]), 0.0)
    w_sum_p2 = np.sum(w_p2, axis=0)
    d_raw = np.where(ok[None, :], w_p2 / np.where(ok & (w_sum_p2 > 0.0), w_sum_p2, 1.0)[None, :], 0.0)
    act = (d_raw > 1e-8) & ok[None, :]
    H_act = np.sum(act, axis=0)
    d_sum_act = np.sum(np.where(act, d_raw, 0.0), axis=0)
    d_act = np.where(act & (d_sum_act[None, :] > 0.0), d_raw / np.where(d_sum_act > 0.0, d_sum_act, 1.0)[None, :], 0.0)
    ok &= (H_act >= 2) & (np.max(d_act, axis=0) < 0.995)

    act_ok = act & ok[None, :]
    inv_sq_omd = 1.0 / np.sqrt(np.maximum(1.0 - d_act, 1e-6))
    if e_soa is not None:
        e_act = np.where(act_ok, e_soa, 0.0)
    else:
        a_ref = np.argmax(d_act, axis=0)
        cols = np.arange(G)
        s_safe = np.where(act_ok, scores_soa, 0.0)
        s_max_abs = np.max(np.abs(s_safe), axis=0)
        _, s_exp = np.frexp(np.where(s_max_abs > 0.0, s_max_abs, 1.0))
        # Exact power-of-two scaling prevents +-1e308 subtraction overflow under errstate(over="raise")
        s_sc = np.where(act_ok, np.ldexp(s_safe, -s_exp[None, :]), 0.0)
        w_ref_p2 = np.where(ok, w_p2[a_ref, cols], 1.0)
        s_ref = np.where(ok, s_sc[a_ref, cols], 0.0)
        all_eq_w = np.all((~act_ok) | (w_p2 == w_ref_p2[None, :]), axis=0)
        b_ref = np.where(ok & (~all_eq_w), s_ref / np.where(w_ref_p2 > 0.0, w_ref_p2, 1.0), 0.0)
        bm, eb = np.frexp(b_ref)
        wm = np.where(act_ok, w_p2, 0.0)
        pm = bm[None, :] * wm
        ca = 134217729.0 * bm
        a_hi = ca - (ca - bm)
        a_lo = bm - a_hi
        cb = 134217729.0 * wm
        b_hi = cb - (cb - wm)
        b_lo = wm - b_hi
        em = ((a_hi[None, :] * b_hi - pm) + a_hi[None, :] * b_lo + a_lo[None, :] * b_hi) + a_lo[None, :] * b_lo
        p_hi = b_ref[None, :] * wm
        p_lo = np.ldexp(em, eb[None, :])
        ds_act = np.where(act_ok, np.where(all_eq_w[None, :], s_sc - s_ref[None, :], (s_sc - p_hi) - p_lo), 0.0)
        ds_sum = np.sum(ds_act, axis=0)
        e_act = np.where(act_ok, (ds_act - d_act * ds_sum[None, :]) * inv_sq_omd, 0.0)

    # Scale-normalized innovations z = e_act / sqrt(d_act)
    sq_d = np.sqrt(np.where(act_ok, d_act, 1.0))
    z_act = np.where(act_ok, e_act / sq_d, 0.0)
    z_max = np.max(np.abs(z_act), axis=0)
    nz_z = ok & (z_max > 0.0)
    skew[ok] = 0.0
    if np.any(nz_z):
        nz_i = np.flatnonzero(nz_z)
        _, exp_z = np.frexp(z_max[nz_i])
        zn = np.where(act_ok[:, nz_i], np.ldexp(z_act[:, nz_i], -exp_z[None, :]), 0.0)
        a_ref_nz = np.argmax(act_ok[:, nz_i], axis=0)
        z_ref_nz = zn[a_ref_nz, np.arange(nz_i.size)]
        z_rel = np.where(act_ok[:, nz_i], zn - z_ref_nz[None, :], 0.0)
        z_rmx = np.max(np.abs(z_rel), axis=0)
        zrnz = z_rmx > 0.0
        if np.any(zrnz):
            zr_i = np.flatnonzero(zrnz)
            _, exp_zr = np.frexp(z_rmx[zr_i])
            zr = np.where(act_ok[:, nz_i[zr_i]], np.ldexp(z_rel[:, zr_i], -exp_zr[None, :]), 0.0)
            dn = d_act[:, nz_i[zr_i]]
            z_bar = np.sum(dn * zr, axis=0)
            zc = np.where(act_ok[:, nz_i[zr_i]], zr - z_bar[None, :], 0.0)
            m2 = np.sum(dn * zc * zc, axis=0)
            m3 = np.sum(dn * zc * zc * zc, axis=0)
            pos_m2 = m2 > 0.0
            g1 = np.zeros(zr_i.size, dtype=np.float64)
            g1[pos_m2] = m3[pos_m2] / (m2[pos_m2] * np.sqrt(m2[pos_m2]))
            skew[nz_i[zr_i]] = g1

    skew_warn = ok & (H_act <= max_h_warn) & np.isfinite(skew) & (np.abs(skew) > float(skew_threshold))

    if apply_calibration:
        # Overflow-proof upward-safe Hall (1992) skewness-adjusted Student-t safeguard
        s_safe_cal = np.where(act_ok, scores_soa, 0.0)
        s_max_cal = np.max(np.abs(s_safe_cal), axis=0)
        _, s_exp_cal = np.frexp(np.where(s_max_cal > 0.0, s_max_cal, 1.0))
        theta_hat = np.sum(np.where(act_ok, np.ldexp(s_safe_cal, -s_exp_cal[None, :]), 0.0), axis=0)
        for g in np.flatnonzero(ok):
            ha = int(H_act[g])
            if ha < 3:
                continue
            if auto_max_h is not None and ha > auto_max_h:
                continue
            p_cur = float(p_el[g])
            tau_g = float(tau_arr[g])
            nu_g = float(nu_arr[g])
            g1_g = float(skew[g])
            if not (math.isfinite(p_cur) and math.isfinite(tau_g) and math.isfinite(nu_g) and math.isfinite(g1_g)):
                continue
            if tau_g <= 0.0 or nu_g <= 0.0:
                continue
            # Unbiased Fisher-Pearson G1 = sqrt(H*(H-1))/(H-2) * g1, capped at +-3.0
            g1_unb = (math.sqrt(float(ha * (ha - 1))) / float(ha - 2)) * g1_g
            g1_cap = max(-3.0, min(3.0, g1_unb))
            a_h = g1_cap / (3.0 * math.sqrt(float(ha)))
            abs_a = abs(a_h)
            if abs_a <= 1e-12:
                continue
            # For |t_s| > 4 / |a|, Q(x) = 1 + x + x^2/3 > 1 strictly => |t_hall| > |t_s| => p_hall <= p_cur
            if tau_g > 4.0 / abs_a:
                continue
            th_g = float(theta_hat[g])
            if th_g == 0.0:
                continue
            t_s = tau_g if th_g > 0.0 else -tau_g
            x_h = a_h * t_s
            # Hall (1992) / Zhou & Dinh (2005) Eq. 2.1-2.2: t + a*t^2 + (1/3)*a^2*t^3 + (1/2)*a
            t_hall = t_s * (1.0 + x_h + (1.0 / 3.0) * x_h * x_h) + 0.5 * a_h
            p_hall = float(t_sf_two_sided(abs(t_hall), nu_g))
            if p_hall > p_cur:
                p_el[g] = min(1.0, p_hall)
                skew_cal[g] = True

    return skew, skew_warn, skew_cal


def el_spa_cr2(
    evidence: DonorEvidence | np.ndarray,
    *,
    precision_d: np.ndarray | None = None,
    e_cr2: np.ndarray | None = None,
    v_post: np.ndarray | None = None,
    df_post: np.ndarray | None = None,
    eb_mode: str = "auto",
    c_u: float = 4.0,
    use_subgaussian_cap: bool = True,
    skew_calibration: bool | str = "auto",
    backend: str = "native",
    n_threads: int = 0,
) -> dict[str, Any]:
    """Spec 07.4 CR2-Studentized Double-Saddlepoint Empirical-Likelihood SPA (EL-SPA-CR2).

    Parameters
    ----------
    evidence:
        Either a ``DonorEvidence`` instance or a 2-D ``(H, G)`` (or 1-D ``(H,)``)
        array of additive orthogonalized cluster scores ``s_{h,g}`` summing to
        ``theta_hat_g = sum_h s_{h,g}``.
    precision_d:
        Optional ``(H, G)`` non-negative cluster precisions ``w_{h,g}``. When
        omitted, extracted from ``evidence.precision_d`` if available, else uniform.
    e_cr2:
        Optional ``(H, G)`` caller-supplied deleveraged CR2 residual coordinates
        (e.g. from a 2-df crossing-hazard survival model).
    v_post, df_post:
        Optional caller-supplied length-``G`` moderated reference variance and
        degrees of freedom ``(V_ref, nu_ref)``.
    eb_mode:
        ``"auto"`` or ``"upward_safe"`` applies standalone upward-safe
        ``matrix_eb_cr2(..., allow_downward=False, nu_cap=20.0)`` when ``v_post``
        is not supplied, ``G_valid >= 20``, and ``median(nu_BM) < 30``; ``"none"``
        uses unmoderated ``(V_CR2, nu_BM)``.
    c_u:
        Innovation Winsorization cap (default ``4.0``).
    use_subgaussian_cap:
        Enforces sub-Gaussian finite-support protection ``w_adj = min(w_raw, w_Gauss)``
        (default ``True`` per Spec 07.4).
    skew_calibration:
        ``"auto"`` (default) applies an upward-safe monotone Hall (1992) small-sample
        skewness safeguard when ``eb_mode="none"``, ``v_post is None``, and ``3 <= H_act <= 12``;
        ``True`` enables it for any ``H_act >= 3``; ``False`` disables it.
    backend:
        ``"native"`` (C++17 OpenMP ``quickmaffs_el_spa_cr2_f64`` with Python fallback)
        or ``"python"`` (pure-NumPy reference).
    n_threads:
        OpenMP thread count (``0`` = default runtime thread pool).
    """
    if eb_mode not in ("auto", "upward_safe", "none"):
        raise ValueError(f"eb_mode must be 'auto', 'upward_safe', or 'none', got {eb_mode!r}.")
    if backend not in ("native", "python"):
        raise ValueError(f"backend must be 'native' or 'python', got {backend!r}.")
    if isinstance(c_u, (bool, np.bool_)) or not math.isfinite(float(c_u)) or float(c_u) <= 0.0:
        raise ValueError(f"c_u must be a finite positive float, got {c_u!r}.")
    if isinstance(skew_calibration, (bool, np.bool_)):
        skew_cal_mode: bool | str = bool(skew_calibration)
    elif skew_calibration == "auto":
        skew_cal_mode = "auto"
    else:
        raise ValueError(f"skew_calibration must be True, False, or 'auto', got {skew_calibration!r}.")
    c_u_f = float(c_u)

    if isinstance(evidence, DonorEvidence):
        scores_arr = np.asarray(evidence.orth_scores, dtype=np.float64)
        prec_in = evidence.precision_d if precision_d is None else precision_d
    else:
        scores_arr = np.asarray(evidence, dtype=np.float64)
        prec_in = precision_d

    squeeze_1d = scores_arr.ndim == 1
    if scores_arr.ndim == 1:
        scores_soa = np.ascontiguousarray(scores_arr[:, None], dtype=np.float64)
    elif scores_arr.ndim == 2:
        scores_soa = np.ascontiguousarray(scores_arr, dtype=np.float64)
    else:
        raise ValueError(f"evidence scores must be 1-D or 2-D, got shape {scores_arr.shape}.")
    H, G = scores_soa.shape

    prec_soa: np.ndarray | None = None
    if prec_in is not None:
        pa = np.asarray(prec_in, dtype=np.float64)
        if pa.ndim == 1 and squeeze_1d:
            pa = pa[:, None]
        if pa.shape != (H, G):
            raise ValueError(f"precision_d shape {pa.shape} must match scores shape {(H, G)}.")
        prec_soa = np.ascontiguousarray(pa, dtype=np.float64)

    e_soa: np.ndarray | None = None
    if e_cr2 is not None:
        ea = np.asarray(e_cr2, dtype=np.float64)
        if ea.ndim == 1 and squeeze_1d:
            ea = ea[:, None]
        if ea.shape != (H, G):
            raise ValueError(f"e_cr2 shape {ea.shape} must match scores shape {(H, G)}.")
        e_soa = np.ascontiguousarray(ea, dtype=np.float64)

    v_ref_in: np.ndarray | None = None
    nu_ref_in: np.ndarray | None = None
    eb_ran = False
    if (v_post is not None) != (df_post is not None):
        raise ValueError("v_post and df_post must be provided together or both omitted.")
    if v_post is not None and df_post is not None:
        v_ref_in = np.ascontiguousarray(np.asarray(v_post, dtype=np.float64).reshape(-1), dtype=np.float64)
        nu_ref_in = np.ascontiguousarray(np.asarray(df_post, dtype=np.float64).reshape(-1), dtype=np.float64)
        if v_ref_in.shape != (G,) or nu_ref_in.shape != (G,):
            raise ValueError(f"v_post and df_post must have length G={G}.")
    elif eb_mode in ("auto", "upward_safe") and G >= 20 and H >= 3:
        v_ref_in, nu_ref_in, eb_ran = _prepare_standalone_eb_for_el_spa(scores_soa, prec_soa, e_soa)

    lib = _load_lib() if backend == "native" else None
    used_backend = "native" if lib is not None else "python"
    if lib is not None:
        out_p = np.empty(G, dtype=np.float64)
        out_tau = np.empty(G, dtype=np.float64)
        out_nu_bm = np.empty(G, dtype=np.float64)
        out_nu_ref = np.empty(G, dtype=np.float64)
        out_v_cr2 = np.empty(G, dtype=np.float64)
        out_lam = np.empty(G, dtype=np.float64)
        out_w_adj = np.empty(G, dtype=np.float64)
        rc = lib.quickmaffs_el_spa_cr2_f64(
            _ptr_f64(scores_soa),
            _ptr_f64(prec_soa),
            _ptr_f64(e_soa),
            _ptr_f64(v_ref_in),
            _ptr_f64(nu_ref_in),
            H, G, c_u_f, 1 if use_subgaussian_cap else 0, int(n_threads),
            _ptr_f64(out_p), _ptr_f64(out_tau), _ptr_f64(out_nu_bm),
            _ptr_f64(out_nu_ref), _ptr_f64(out_v_cr2), _ptr_f64(out_lam), _ptr_f64(out_w_adj),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_el_spa_cr2_f64 failed with rc={rc}.")
        core = {
            "p_el_spa": out_p,
            "tau": out_tau,
            "nu_bm": out_nu_bm,
            "nu_ref": out_nu_ref,
            "v_cr2": out_v_cr2,
            "lambda_emp": out_lam,
            "w_adj": out_w_adj,
        }
    else:
        core = _el_spa_cr2_python_core(
            scores_soa, prec_soa, e_soa, v_ref_in, nu_ref_in, c_u_f, bool(use_subgaussian_cap)
        )

    apply_skew_cal = (skew_cal_mode is True) or (
        skew_cal_mode == "auto" and eb_mode == "none" and v_post is None
    )
    auto_max_h = 12 if skew_cal_mode == "auto" else None
    score_skew, skew_warn, skew_cal_applied = _el_spa_skewness_and_calibration(
        scores_soa,
        prec_soa,
        e_soa,
        core,
        apply_calibration=apply_skew_cal,
        auto_max_h=auto_max_h,
    )

    v_ref_out = v_ref_in.copy() if v_ref_in is not None else core["v_cr2"].copy()
    core["v_ref"] = v_ref_out
    core["eb_ran"] = bool(eb_ran)
    core["backend"] = used_backend
    core["score_skewness"] = score_skew
    core["skew_warning"] = skew_warn
    core["skew_calibrated"] = skew_cal_applied
    return core
