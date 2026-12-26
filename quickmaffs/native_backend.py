"""Zero-copy ctypes wrapper around the compiled C++17 (OpenMP + SIMD) `libquickmaffs_core` shared library."""
from __future__ import annotations

import ctypes
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._identifiers import _validate_fit_params, _validate_unit_ids, factor_ids
from ._native_loader import find_native_library


def _resolve_library(backend: str, native_path: Path | None) -> Path | None:
    if backend not in ("auto", "native", "cpp"):
        raise ValueError(f"Unknown native backend {backend!r}; expected 'auto', 'native', or 'cpp'.")
    return native_path


@lru_cache(maxsize=1)
def _find_library_path() -> Path | None:
    return find_native_library(
        "libquickmaffs_core.so",
        env_var="QUICKMAFFS_CORE_SO",
        required_symbol="quickmaffs_fit_huber_nb_f64",
        verify_load=True,
    )


def active_backend_path(backend: str = "native") -> str | None:
    lib = _load_lib(backend)
    return lib._name if lib is not None else None


def _load_lib(backend: str = "native") -> ctypes.CDLL | None:
    path = _resolve_library(backend, _find_library_path())
    return _bind_library(path) if path is not None else None


@lru_cache(maxsize=None)
def _bind_library(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.quickmaffs_nb_huber_moments_f64.argtypes = [
        c_f64_p,
        c_f64_p,
        ctypes.c_size_t,
        ctypes.c_double,
        c_f64_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.quickmaffs_nb_huber_moments_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_nb_huber_moments_ext_vec_c_f64"):
        lib.quickmaffs_nb_huber_moments_ext_vec_c_f64.argtypes = [
            c_f64_p,
            c_f64_p,
            c_f64_p,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_int,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
        ]
        lib.quickmaffs_nb_huber_moments_ext_vec_c_f64.restype = ctypes.c_int

    lib.quickmaffs_fit_huber_nb_f64.argtypes = [
        c_f64_p,  # counts
        c_f64_p,  # X
        c_f64_p,  # log_offset
        ctypes.c_int,  # offset_is_2d
        c_f64_p,  # contrast
        c_i32_p,  # groups (nullable)
        c_i32_p,  # clusters (nullable)
        ctypes.c_size_t,  # G
        ctypes.c_size_t,  # N
        ctypes.c_size_t,  # F
        ctypes.c_double,  # c_huber
        ctypes.c_int,  # use_sample_weights
        ctypes.c_size_t,  # max_iter
        ctypes.c_double,  # tol
        ctypes.c_double,  # eb_small_n_threshold
        ctypes.c_size_t,  # n_threads
        ctypes.c_int,     # fast_moments
        c_f64_p,  # out_beta
        c_f64_p,  # out_lfc_log2
        c_f64_p,  # out_se_log2
        c_f64_p,  # out_se_model_log2
        c_f64_p,  # out_t_stat
        c_f64_p,  # out_df_eff
        c_f64_p,  # out_p_raw
        c_f64_p,  # out_phi_group
        ctypes.c_size_t,  # out_phi_group_cols
        c_f64_p,  # out_sample_weights
        c_u8_p,  # out_converged
        c_i32_p,  # out_n_iter
    ]
    lib.quickmaffs_fit_huber_nb_f64.restype = ctypes.c_int
    lib.quickmaffs_fit_huber_nb_f64_v2.argtypes = lib.quickmaffs_fit_huber_nb_f64.argtypes + [c_u8_p]
    lib.quickmaffs_fit_huber_nb_f64_v2.restype = ctypes.c_int
    if hasattr(lib, "quickmaffs_fit_huber_nb_f64_v3"):
        lib.quickmaffs_fit_huber_nb_f64_v3.argtypes = lib.quickmaffs_fit_huber_nb_f64_v2.argtypes + [ctypes.c_int]
        lib.quickmaffs_fit_huber_nb_f64_v3.restype = ctypes.c_int
    if hasattr(lib, "quickmaffs_fit_huber_nb_f64_v4"):
        lib.quickmaffs_fit_huber_nb_f64_v4.argtypes = lib.quickmaffs_fit_huber_nb_f64_v3.argtypes + [ctypes.c_int]
        lib.quickmaffs_fit_huber_nb_f64_v4.restype = ctypes.c_int
    if hasattr(lib, "quickmaffs_fit_huber_nb_f64_v5"):
        lib.quickmaffs_fit_huber_nb_f64_v5.argtypes = lib.quickmaffs_fit_huber_nb_f64_v4.argtypes + [c_f64_p]
        lib.quickmaffs_fit_huber_nb_f64_v5.restype = ctypes.c_int
    if hasattr(lib, "quickmaffs_fit_huber_nb_f64_v6"):
        lib.quickmaffs_fit_huber_nb_f64_v6.argtypes = lib.quickmaffs_fit_huber_nb_f64_v5.argtypes + [
            c_f64_p,  # out_mean_mu (nullable)
            c_f64_p,  # out_max_cl_lev (nullable)
            c_i32_p,  # out_is_separated (nullable)
            c_f64_p,  # out_z_scores (nullable)
            c_f64_p,  # out_var_sand (nullable)
            c_f64_p,  # out_model_var (nullable)
            c_f64_p,  # out_poisson_var (nullable)
            c_f64_p,  # out_contrast_scale (nullable)
        ]
        lib.quickmaffs_fit_huber_nb_f64_v6.restype = ctypes.c_int
        if hasattr(lib, "quickmaffs_fit_huber_nb_f64_v7"):
            lib.quickmaffs_fit_huber_nb_f64_v7.argtypes = lib.quickmaffs_fit_huber_nb_f64_v6.argtypes + [
                c_u8_p,  # out_firth_converged (nullable)
            ]
            lib.quickmaffs_fit_huber_nb_f64_v7.restype = ctypes.c_int
            if hasattr(lib, "quickmaffs_fit_huber_nb_f64_v8"):
                lib.quickmaffs_fit_huber_nb_f64_v8.argtypes = lib.quickmaffs_fit_huber_nb_f64_v7.argtypes + [
                    c_f64_p,  # out_phi_raw_group (nullable)
                ]
                lib.quickmaffs_fit_huber_nb_f64_v8.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_eval_multicontrast_1d_f64"):
        lib.quickmaffs_eval_multicontrast_1d_f64.argtypes = [
            c_f64_p,  # counts (G, N)
            c_f64_p,  # x_work (N, F)
            c_f64_p,  # log_offset (N,) or (G, N)
            ctypes.c_int,  # offset_is_2d
            c_f64_p,  # beta_work (G, F)
            c_f64_p,  # phi_group (G, K)
            c_f64_p,  # phi_raw_group (G, K) nullable
            c_f64_p,  # sw_hw (N,)
            c_f64_p,  # obs_weights (N,) nullable
            c_i32_p,  # groups_inv (N,) nullable
            c_i32_p,  # clusters_inv (N,) nullable
            c_f64_p,  # contrasts_work (Q, F)
            c_u8_p,   # gene_mask (G,) nullable
            c_f64_p,  # x_raw (N, F) nullable (for Schur FE)
            c_f64_p,  # contrasts_raw (Q, F) nullable (for Schur FE)
            ctypes.c_size_t,  # G
            ctypes.c_size_t,  # N
            ctypes.c_size_t,  # F
            ctypes.c_size_t,  # K
            ctypes.c_size_t,  # Q
            ctypes.c_size_t,  # rank_x
            ctypes.c_double,  # c_huber
            ctypes.c_int,     # fast_moments
            ctypes.c_size_t,  # n_threads
            c_f64_p,  # out_var_sand (G, Q)
            c_f64_p,  # out_model_var (G, Q)
            c_f64_p,  # out_df_eff (G, Q)
            c_f64_p,  # out_poisson_var (G, Q)
            c_f64_p,  # out_max_cl_lev (G, Q)
            c_u8_p,   # out_cluster_replicated (G, Q)
            c_f64_p,  # out_mean_mu (G,) nullable
            c_u8_p,   # out_within_range (G,) nullable
        ]
        lib.quickmaffs_eval_multicontrast_1d_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_eval_v_prior_1d_f64"):
        lib.quickmaffs_eval_v_prior_1d_f64.argtypes = [
            c_f64_p,  # x_work (N, F)
            c_f64_p,  # mu (G, N)
            c_f64_p,  # sw_hw (N,)
            c_f64_p,  # trend (N,) or (G, N)
            ctypes.c_int,  # trend_is_2d
            c_f64_p,  # c_work (F,)
            c_f64_p,  # x_raw (N, F) nullable
            c_f64_p,  # c_raw (F,) nullable
            ctypes.c_size_t,  # G
            ctypes.c_size_t,  # N
            ctypes.c_size_t,  # F
            ctypes.c_size_t,  # n_threads
            c_f64_p,  # out_v_prior (G,)
        ]
        lib.quickmaffs_eval_v_prior_1d_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_eval_sep_fisher_h_f64"):
        lib.quickmaffs_eval_sep_fisher_h_f64.argtypes = [
            c_f64_p,  # x_work (N, F)
            c_f64_p,  # w_fish (G, N) nullable if out_h_f is null
            c_f64_p,  # x_raw (N, F) nullable
            c_f64_p,  # bw (G, N) nullable
            c_f64_p,  # mw (G, N) nullable
            c_f64_p,  # contrasts_work (Q, F) nullable
            c_f64_p,  # contrasts_raw (Q, F) nullable
            ctypes.c_size_t,  # G
            ctypes.c_size_t,  # N
            ctypes.c_size_t,  # F
            ctypes.c_size_t,  # Q
            ctypes.c_size_t,  # n_threads
            c_f64_p,  # out_h_f (G, N) nullable
            c_f64_p,  # out_mvar (G, Q) nullable
        ]
        lib.quickmaffs_eval_sep_fisher_h_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_eval_sep_null_1d_f64"):
        lib.quickmaffs_eval_sep_null_1d_f64.argtypes = [
            c_f64_p,  # x_work (N, F)
            c_f64_p,  # c_work (F,)
            c_f64_p,  # y_sep (n_sep, N)
            c_f64_p,  # o_sep (N,) or (n_sep, N)
            ctypes.c_int,  # offset_is_2d
            c_f64_p,  # phi_sep (n_sep, N)
            c_f64_p,  # beta_sep (n_sep, F)
            c_f64_p,  # rw_sep (n_sep, N)
            c_f64_p,  # x_raw (N, F) nullable
            c_f64_p,  # c_raw (F,) nullable
            ctypes.c_size_t,  # n_sep
            ctypes.c_size_t,  # N
            ctypes.c_size_t,  # F
            ctypes.c_size_t,  # n_threads
            c_f64_p,  # out_mu0 (n_sep, N)
            c_u8_p,   # out_null_conv (n_sep,)
        ]
        lib.quickmaffs_eval_sep_null_1d_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_hypergeom_sf_f64"):
        lib.quickmaffs_hypergeom_sf_f64.argtypes = [
            c_i64_p,
            c_i64_p,
            c_i64_p,
            c_i64_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            c_f64_p,
        ]
        lib.quickmaffs_hypergeom_sf_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_norm_sf_f64"):
        lib.quickmaffs_norm_sf_f64.argtypes = [c_f64_p, ctypes.c_size_t, ctypes.c_size_t, c_f64_p]
        lib.quickmaffs_norm_sf_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_norm_isf_f64"):
        lib.quickmaffs_norm_isf_f64.argtypes = [c_f64_p, ctypes.c_size_t, ctypes.c_size_t, c_f64_p]
        lib.quickmaffs_norm_isf_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_scale_propagated_pvalues_f64"):
        lib.quickmaffs_scale_propagated_pvalues_f64.argtypes = [
            c_f64_p,  # lfc_log2
            c_f64_p,  # se_log2
            c_f64_p,  # df
            ctypes.c_size_t,  # len
            ctypes.c_double,  # gamma_scale
            ctypes.c_double,  # mu_scale_shift
            ctypes.c_double,  # lfc_threshold
            ctypes.c_size_t,  # n_threads
            c_f64_p,  # out_lfc_adj
            c_f64_p,  # out_se_total
            c_f64_p,  # out_p_scale
        ]
        lib.quickmaffs_scale_propagated_pvalues_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_gamma_star_f64"):
        lib.quickmaffs_gamma_star_f64.argtypes = [
            c_f64_p,  # lfc_log2
            c_f64_p,  # se_log2
            c_f64_p,  # df (nullable)
            ctypes.c_size_t,  # len
            ctypes.c_double,  # mu_scale_shift
            ctypes.c_double,  # alpha
            ctypes.c_int64,   # n_tests (<= 0 means None)
            ctypes.c_double,  # lfc_threshold
            ctypes.c_size_t,  # n_threads
            c_f64_p,  # out_gamma_star
        ]
        lib.quickmaffs_gamma_star_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_fit_tmt_cr2_f64"):
        lib.quickmaffs_fit_tmt_cr2_f64.argtypes = [
            c_f64_p,  # log2_abundance
            c_f64_p,  # X
            c_f64_p,  # contrast
            c_i32_p,  # plex_ids (nullable)
            ctypes.c_size_t,  # G
            ctypes.c_size_t,  # N
            ctypes.c_size_t,  # F
            ctypes.c_double,  # c_huber
            ctypes.c_size_t,  # max_iter
            ctypes.c_double,  # tol
            ctypes.c_double,  # eb_small_n_threshold
            ctypes.c_size_t,  # n_threads
            c_f64_p,  # out_beta
            c_f64_p,  # out_lfc
            c_f64_p,  # out_se
            c_f64_p,  # out_se_model
            c_f64_p,  # out_t_stat
            c_f64_p,  # out_df_eff
            c_f64_p,  # out_p_raw
            c_f64_p,  # out_sigma_robust
            c_i64_p,  # out_n_obs
            c_i64_p,  # out_n_plex_obs
            c_u8_p,   # out_valid_protein
            c_u8_p,   # out_converged
            c_i32_p,  # out_n_iter
        ]
        lib.quickmaffs_fit_tmt_cr2_f64.restype = ctypes.c_int
        if hasattr(lib, "quickmaffs_fit_tmt_cr2_f64_v2"):
            lib.quickmaffs_fit_tmt_cr2_f64_v2.argtypes = lib.quickmaffs_fit_tmt_cr2_f64.argtypes + [ctypes.c_int]
            lib.quickmaffs_fit_tmt_cr2_f64_v2.restype = ctypes.c_int
            if hasattr(lib, "quickmaffs_fit_tmt_cr2_f64_v3"):
                lib.quickmaffs_fit_tmt_cr2_f64_v3.argtypes = lib.quickmaffs_fit_tmt_cr2_f64_v2.argtypes + [
                    ctypes.c_int,  # use_hc2
                    ctypes.c_int,  # adaptive_huber
                    c_f64_p,       # out_log_s2 (nullable)
                ]
                lib.quickmaffs_fit_tmt_cr2_f64_v3.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_disp_q2_r2m_f64"):
        lib.quickmaffs_disp_q2_r2m_f64.argtypes = [
            c_f64_p,         # mu_ptr (G, N)
            c_f64_p,         # phi_ptr (G,)
            ctypes.c_size_t, # g_count
            ctypes.c_size_t, # n
            ctypes.c_double, # c_disp
            ctypes.c_size_t, # n_threads
            c_f64_p,         # out_q2 (G, N)
            c_f64_p,         # out_r2m (G, N) or NULL
        ]
        lib.quickmaffs_disp_q2_r2m_f64.restype = ctypes.c_int

    for _sym in ("quickmaffs_diff_disp_solve_f64", "quickmaffs_diff_disp_pool_solve_f64"):
        if hasattr(lib, _sym):
            _fn = getattr(lib, _sym)
            _fn.argtypes = [
                c_f64_p,         # y_ptr (G, N)
                c_f64_p,         # mu_ptr (G, N)
                c_f64_p,         # hat_h_ptr (G, N)
                c_u8_p,          # eligible_ptr (G,)
                ctypes.c_size_t, # g_count
                ctypes.c_size_t, # n
                ctypes.c_double, # c_disp
                ctypes.c_size_t, # n_threads
                c_f64_p,         # out_phi (G,)
            ]
            _fn.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_wild_cluster_boot_f64"):
        lib.quickmaffs_wild_cluster_boot_f64.argtypes = [
            c_f64_p,          # cluster_scores (G, P)
            ctypes.c_size_t,  # g_count
            ctypes.c_size_t,  # p_clusters
            ctypes.c_size_t,  # n_boot
            ctypes.c_int,     # weight_type (0=webb6, 1=rademacher)
            ctypes.c_uint64,  # seed
            ctypes.c_size_t,  # n_threads
            c_f64_p,          # out_p_val (G,)
            c_f64_p,          # out_t_obs (G,) or NULL
        ]
        lib.quickmaffs_wild_cluster_boot_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_ql_profile_f64"):
        lib.quickmaffs_ql_profile_f64.argtypes = [
            c_f64_p,          # y_ptr (G, N)
            c_f64_p,          # q_full_ptr (N, F)
            c_f64_p,          # q_null_ptr (N, F-1) or NULL when F == 1
            c_f64_p,          # off_ptr (N,) or (G, N)
            c_f64_p,          # phi_ptr (G,) or (G, N)
            c_u8_p,           # bmask_ptr (G, N)
            c_u8_p,           # csep_ptr (G,)
            c_f64_p,          # df_resid_ptr (G,)
            ctypes.c_size_t,  # g_count
            ctypes.c_size_t,  # n
            ctypes.c_size_t,  # f
            ctypes.c_int,     # off_2d
            ctypes.c_int,     # phi_2d
            ctypes.c_int,     # max_iter
            ctypes.c_double,  # tol
            ctypes.c_int,     # n_threads
            c_f64_p,          # out_delta_dev (G,)
            c_f64_p,          # out_dev_full (G,)
            c_f64_p,          # out_s2_pearson (G,)
            c_f64_p,          # out_mean_mu (G,)
            c_f64_p,          # out_lfc_mle (G,)
            c_f64_p,          # out_r_hc2_prof (G,)
            c_f64_p,          # out_v_model_prof (G,)
            c_f64_p,          # out_df_hc2_prof (G,)
            c_u8_p,           # out_converged (G,)
        ]
        lib.quickmaffs_ql_profile_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_ql_profile_v2_f64"):
        lib.quickmaffs_ql_profile_v2_f64.argtypes = [
            c_f64_p,          # y_ptr (G, N)
            c_f64_p,          # q_full_ptr (N, F)
            c_f64_p,          # q_null_ptr (N, F-1) or NULL when F == 1
            c_f64_p,          # off_ptr (N,) or (G, N)
            c_f64_p,          # phi_ptr (G,) or (G, N)
            c_u8_p,           # bmask_ptr (G, N)
            c_u8_p,           # csep_ptr (G,)
            c_f64_p,          # df_resid_ptr (G,)
            ctypes.c_size_t,  # g_count
            ctypes.c_size_t,  # n
            ctypes.c_size_t,  # f
            ctypes.c_int,     # off_2d
            ctypes.c_int,     # phi_2d
            ctypes.c_int,     # max_iter
            ctypes.c_double,  # tol
            ctypes.c_int,     # n_threads
            c_f64_p,          # out_delta_dev (G,)
            c_f64_p,          # out_dev_full (G,)
            c_f64_p,          # out_s2_pearson (G,)
            c_f64_p,          # out_mean_mu (G,)
            c_f64_p,          # out_lfc_mle (G,)
            c_f64_p,          # out_r_hc2_prof (G,)
            c_f64_p,          # out_v_model_prof (G,)
            c_f64_p,          # out_df_hc2_prof (G,)
            c_f64_p,          # out_df_hc2_null (G,)
            c_f64_p,          # out_sum_mu_info (G,)
            c_u8_p,           # out_converged (G,)
        ]
        lib.quickmaffs_ql_profile_v2_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_f_sf_f64"):
        lib.quickmaffs_f_sf_f64.argtypes = [
            ctypes.c_int64,   # n
            c_f64_p,          # f_stat
            c_f64_p,          # df1
            c_f64_p,          # df2
            c_f64_p,          # out_p
            ctypes.c_int,     # n_threads
        ]
        lib.quickmaffs_f_sf_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_precursor_huber_f64"):
        lib.quickmaffs_precursor_huber_f64.argtypes = [
            c_f64_p,          # y_ptr (P, N)
            c_i64_p,          # prot_offsets_ptr (G + 1,)
            c_i64_p,          # row_order_ptr (P,)
            ctypes.c_size_t,  # p_rows
            ctypes.c_size_t,  # g_count
            ctypes.c_size_t,  # n_runs
            ctypes.c_double,  # c_huber
            ctypes.c_int,     # max_iter
            ctypes.c_double,  # tol
            ctypes.c_int,     # cov_mode (0=none, 1=full GxNxN, 2=diag GxN)
            ctypes.c_int,     # n_threads
            c_f64_p,          # out_mu (G, N)
            c_f64_p,          # out_tau2 (G,)
            c_f64_p,          # out_df_pep (G,)
            c_f64_p,          # out_cov_meas (nullable)
            c_i64_p,          # out_n_pep_used (G,)
            c_i64_p,          # out_n_disconn (G,)
        ]
        lib.quickmaffs_precursor_huber_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_precursor_lmm_tobit_f64"):
        lib.quickmaffs_precursor_lmm_tobit_f64.argtypes = [
            c_f64_p,          # y_ptr (P, N)
            c_i64_p,          # prot_offsets_ptr (G + 1,)
            c_i64_p,          # row_order_ptr (P,)
            c_f64_p,          # x_ptr (N, F)
            c_f64_p,          # contrast_ptr (F,)
            ctypes.c_size_t,  # p_rows
            ctypes.c_size_t,  # g_count
            ctypes.c_size_t,  # n_runs
            ctypes.c_size_t,  # f_cols
            ctypes.c_double,  # c_huber
            ctypes.c_int,     # max_iter
            ctypes.c_double,  # tol
            ctypes.c_int,     # cov_mode (0=none, 1=full GxNxN, 2=diag GxN)
            ctypes.c_int,     # n_threads
            c_f64_p,          # out_mu (G, N)
            c_f64_p,          # out_mu_blup (G, N)
            c_f64_p,          # out_lfc_lmm (G,)
            c_f64_p,          # out_se_lmm_model (G,)
            c_f64_p,          # out_run_resid (G, N)
            c_f64_p,          # out_sigma2_run (G,)
            c_f64_p,          # out_sigma2_pep (G,)
            c_f64_p,          # out_df_pep (G,)
            c_f64_p,          # out_df_run (G,)
            c_f64_p,          # out_k_eff (G,)
            c_f64_p,          # out_cov_meas (nullable)
            c_i64_p,          # out_n_pep_used (G,)
            c_i64_p,          # out_n_disconn (G,)
        ]
        lib.quickmaffs_precursor_lmm_tobit_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_tobit_em_1d_batch_f64"):
        lib.quickmaffs_tobit_em_1d_batch_f64.argtypes = [
            c_f64_p,          # y_obs_all
            c_i64_p,          # y_offsets
            c_f64_p,          # lod_miss_all
            c_i64_p,          # lod_offsets
            c_f64_p,          # sigmas
            c_f64_p,          # extra_starts_all (nullable)
            c_i64_p,          # extra_offsets (nullable)
            ctypes.c_size_t,  # n_tasks
            ctypes.c_double,  # log_p_mcar
            ctypes.c_double,  # log_1m_p_mcar
            ctypes.c_int,     # max_iter
            ctypes.c_double,  # tol
            ctypes.c_int,     # n_threads
            c_f64_p,          # out_mu
            c_f64_p,          # out_ll
        ]
        lib.quickmaffs_tobit_em_1d_batch_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_unbiased_sf_f64"):
        lib.quickmaffs_unbiased_sf_f64.argtypes = [
            c_f64_p,          # counts_ptr (G, N)
            ctypes.c_size_t,  # g_count
            ctypes.c_size_t,  # n
            ctypes.c_size_t,  # n_threads
            c_f64_p,          # out_sf (N,)
        ]
        lib.quickmaffs_unbiased_sf_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_molania_audit_f64"):
        lib.quickmaffs_molania_audit_f64.argtypes = [
            c_f64_p,          # counts_ptr (G, N)
            c_f64_p,          # log_sf_ptr (N,)
            ctypes.c_size_t,  # g_count
            ctypes.c_size_t,  # n
            ctypes.c_size_t,  # n_threads
            c_i64_p,          # out_n_expressed
            c_f64_p,          # out_median_slope
            c_f64_p,          # out_iqr_slope
            c_f64_p,          # out_frac_nonprop
            c_f64_p,          # out_rle_medians (N,)
            c_f64_p,          # out_rle_lib_corr
            c_i32_p,          # out_warning
        ]
        lib.quickmaffs_molania_audit_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_cauchy_shrink_f64"):
        lib.quickmaffs_cauchy_shrink_f64.argtypes = [
            c_f64_p,          # beta_ptr
            c_f64_p,          # se_ptr
            c_u8_p,           # testable_ptr (nullable)
            ctypes.c_size_t,  # len
            ctypes.c_double,  # lfc_threshold
            ctypes.c_size_t,  # n_threads
            c_f64_p,          # out_lfc_shrunk
            c_f64_p,          # out_post_sd
            c_f64_p,          # out_prior_scale (1,)
            c_f64_p,          # out_lfsr
            c_f64_p,          # out_lfsosr
            c_f64_p,          # out_s_value
        ]
        lib.quickmaffs_cauchy_shrink_f64.restype = ctypes.c_int

    return lib


def native_available() -> bool:
    return _load_lib() is not None


def has_core_symbol(symbol: str) -> bool:
    lib = _load_lib()
    return lib is not None and hasattr(lib, symbol)


def nb_huber_moments_native(
    mu: np.ndarray, phi: np.ndarray, c: float = 1.8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact NB Huber moments (a, m, q2) via compiled C++17 native backend."""
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("libquickmaffs_core shared library not found; build native/ with 'make -C native' first.")
    mu_arr = np.asarray(mu, dtype=np.float64)
    phi_arr = np.asarray(phi, dtype=np.float64)
    orig_shape = np.broadcast_shapes(mu_arr.shape, phi_arr.shape)
    mu_c = np.ascontiguousarray(np.broadcast_to(mu_arr, orig_shape).ravel(), dtype=np.float64)
    phi_c = np.ascontiguousarray(np.broadcast_to(phi_arr, orig_shape).ravel(), dtype=np.float64)
    n = mu_c.size

    out_a = np.empty(n, dtype=np.float64)
    out_m = np.empty(n, dtype=np.float64)
    out_q2 = np.empty(n, dtype=np.float64)
    rc = lib.quickmaffs_nb_huber_moments_f64(
        mu_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n,
        float(c),
        out_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_q2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_nb_huber_moments_f64 failed with status {rc}")
    return out_a.reshape(orig_shape), out_m.reshape(orig_shape), out_q2.reshape(orig_shape)


def nb_huber_moments_ext_native(
    mu: np.ndarray,
    phi: np.ndarray,
    c: float | np.ndarray = 1.8,
    *,
    need_r12: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact Stein-identity NB Huber moments (a, m, q2, r1m, r2m) for scalar or array c via C++17 OpenMP."""
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_nb_huber_moments_ext_vec_c_f64"):
        raise RuntimeError(
            "quickmaffs_nb_huber_moments_ext_vec_c_f64 not found in libquickmaffs_core; build native/ with 'make -C native' first."
        )
    mu_arr = np.asarray(mu, dtype=np.float64)
    phi_arr = np.asarray(phi, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)
    orig_shape = np.broadcast_shapes(mu_arr.shape, phi_arr.shape, c_arr.shape)
    n = int(math.prod(orig_shape))
    if n == 0:
        z = np.empty(orig_shape, dtype=np.float64)
        return z, z.copy(), z.copy(), z.copy(), z.copy()

    c_is_scalar = c_arr.ndim == 0 or c_arr.size == 1
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    null_p = ctypes.cast(0, c_f64_p)
    mu_b = np.broadcast_to(mu_arr, orig_shape)
    phi_b = np.broadcast_to(phi_arr, orig_shape)
    c_b = np.broadcast_to(c_arr, orig_shape) if not c_is_scalar else None
    c_scalar_buf = np.array([float(c_arr.ravel()[0])], dtype=np.float64) if c_is_scalar else None

    out_a = np.empty(n, dtype=np.float64)
    out_m = np.empty(n, dtype=np.float64)
    out_q2 = np.empty(n, dtype=np.float64)
    out_r1m = np.empty(n, dtype=np.float64) if need_r12 else None
    out_r2m = np.empty(n, dtype=np.float64) if need_r12 else None

    # Process in bounded-RAM aligned contiguous slabs (<= 2M elements ~ 16-32 MB temporary buffers)
    slab_max = 2_097_152

    def _call_slab(mu_view: np.ndarray, phi_view: np.ndarray, c_view: np.ndarray | None, p0: int, p1: int) -> None:
        mu_c = np.require(mu_view.ravel(), dtype=np.float64, requirements=("C", "A"))
        phi_c = np.require(phi_view.ravel(), dtype=np.float64, requirements=("C", "A"))
        c_c = (
            c_scalar_buf
            if c_is_scalar
            else np.require(c_view.ravel(), dtype=np.float64, requirements=("C", "A"))
        )
        rc = lib.quickmaffs_nb_huber_moments_ext_vec_c_f64(
            mu_c.ctypes.data_as(c_f64_p),
            phi_c.ctypes.data_as(c_f64_p),
            c_c.ctypes.data_as(c_f64_p),
            1 if c_is_scalar else 0,
            p1 - p0,
            1 if need_r12 else 0,
            out_a[p0:p1].ctypes.data_as(c_f64_p),
            out_m[p0:p1].ctypes.data_as(c_f64_p),
            out_q2[p0:p1].ctypes.data_as(c_f64_p),
            out_r1m[p0:p1].ctypes.data_as(c_f64_p) if need_r12 else null_p,
            out_r2m[p0:p1].ctypes.data_as(c_f64_p) if need_r12 else null_p,
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_nb_huber_moments_ext_vec_c_f64 failed with status {rc}")

    if n <= slab_max or len(orig_shape) == 0:
        _call_slab(mu_b, phi_b, c_b, 0, n)
    else:
        n_rows = int(orig_shape[0])
        row_stride = max(n // max(n_rows, 1), 1)
        if row_stride <= slab_max:
            rows_per_slab = max(1, slab_max // row_stride)
            for r0 in range(0, n_rows, rows_per_slab):
                r1 = min(r0 + rows_per_slab, n_rows)
                _call_slab(
                    mu_b[r0:r1],
                    phi_b[r0:r1],
                    None if c_is_scalar else c_b[r0:r1],
                    r0 * row_stride,
                    r1 * row_stride,
                )
        elif len(orig_shape) == 2 and n_rows == 1:
            for c0 in range(0, int(orig_shape[1]), slab_max):
                c1 = min(c0 + slab_max, int(orig_shape[1]))
                _call_slab(
                    mu_b[0, c0:c1],
                    phi_b[0, c0:c1],
                    None if c_is_scalar else c_b[0, c0:c1],
                    c0,
                    c1,
                )
        else:
            # General high-rank wide-slice fallback: iterate row-major chunks via flat indexing
            mu_f = mu_b.reshape(-1)
            phi_f = phi_b.reshape(-1)
            c_f = None if c_is_scalar else c_b.reshape(-1)
            for p0 in range(0, n, slab_max):
                p1 = min(p0 + slab_max, n)
                _call_slab(
                    mu_f[p0:p1],
                    phi_f[p0:p1],
                    None if c_is_scalar else c_f[p0:p1],
                    p0,
                    p1,
                )

    if need_r12:
        return (
            out_a.reshape(orig_shape),
            out_m.reshape(orig_shape),
            out_q2.reshape(orig_shape),
            out_r1m.reshape(orig_shape),
            out_r2m.reshape(orig_shape),
        )
    z_out = np.zeros(orig_shape, dtype=np.float64)
    return (
        out_a.reshape(orig_shape),
        out_m.reshape(orig_shape),
        out_q2.reshape(orig_shape),
        z_out,
        z_out,
    )


def native_obs_weights_available(backend: str = "native") -> bool:
    """Return True if the compiled core library exposes quickmaffs_fit_huber_nb_f64_v5 (nullable obs_weights)."""
    lib = _load_lib(backend)
    return lib is not None and hasattr(lib, "quickmaffs_fit_huber_nb_f64_v5")


def native_meb_stats_available(backend: str = "native") -> bool:
    """Return True if the compiled core library exposes quickmaffs_fit_huber_nb_f64_v6 (Matrix-EB outputs)."""
    lib = _load_lib(backend)
    return lib is not None and hasattr(lib, "quickmaffs_fit_huber_nb_f64_v6")


def fit_huber_nb_glm_native(
    counts: np.ndarray,
    X: np.ndarray,
    log_offset: np.ndarray,
    contrast: np.ndarray,
    groups: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    c_huber: float = 1.8,
    use_sample_weights: bool = True,
    max_iter: int = 50,
    tol: float = 1e-6,
    eb_small_n_threshold: float = 30.0,
    n_threads: int = 0,
    fast_moments: bool = True,
    backend: str = "native",
    eb_mode: str = "upward_safe",
    allow_underdispersion: bool = False,
    obs_weights: np.ndarray | None = None,
    return_meb_stats: bool = False,
) -> dict[str, np.ndarray]:
    """Zero-copy call into C++17 OpenMP multithreaded Huberized Heteroskedastic NB-GLM engine."""
    if eb_mode not in ("upward_safe", "two_sided"):
        raise ValueError(f"eb_mode must be 'upward_safe' or 'two_sided', got {eb_mode!r}.")
    if not isinstance(allow_underdispersion, (bool, np.bool_)):
        raise TypeError(f"allow_underdispersion must be a bool, got {type(allow_underdispersion).__name__}.")
    _validate_fit_params(c_huber=c_huber, max_iter=max_iter, n_threads=n_threads)
    eb_two_sided = 1 if eb_mode == "two_sided" else 0
    allow_ud = 1 if allow_underdispersion else 0
    lib = _load_lib(backend)
    if lib is None:
        raise RuntimeError("libquickmaffs_core shared library not found; build native/ with 'make -C native' first.")

    Y = np.ascontiguousarray(counts, dtype=np.float64)
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    c_c = np.ascontiguousarray(np.asarray(contrast, dtype=np.float64).reshape(-1))
    if not np.all(np.isfinite(X_c)):
        raise ValueError("Design matrix X must contain only finite values (no NaN or Inf).")
    if not np.all(np.isfinite(c_c)):
        raise ValueError("contrast must contain only finite values (no NaN or Inf).")
    G, N = Y.shape
    if X_c.ndim != 2 or N == 0 or X_c.shape[1] == 0:
        raise ValueError("The design requires at least one sample and one coefficient.")
    F = X_c.shape[1]
    if X_c.shape != (N, F) or c_c.shape != (F,):
        raise ValueError("The design and contrast must match the counts.")
    for name, labels in (("groups", groups), ("clusters", clusters)):
        if labels is not None and np.shape(labels) != (N,):
            raise ValueError(f"{name} must have shape ({N},).")

    off_arr = np.asarray(log_offset, dtype=np.float64)
    if off_arr.ndim == 2:
        if off_arr.shape != (G, N):
            raise ValueError("Gene-specific offsets must match counts.")
        off_c = np.ascontiguousarray(off_arr)
        off_2d = 1
    else:
        if off_arr.shape != (N,):
            raise ValueError("Expected one offset per sample.")
        off_c = np.ascontiguousarray(off_arr)
        off_2d = 0

    if groups is not None:
        g_inv = _validate_unit_ids(groups, "groups")
        grp_c = np.ascontiguousarray(g_inv, dtype=np.int32)
        k_groups = int(np.max(grp_c)) + 1 if N > 0 else 1
        grp_ptr = grp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    else:
        grp_c = None
        k_groups = 1
        grp_ptr = ctypes.POINTER(ctypes.c_int32)()

    if clusters is not None:
        cl_inv = _validate_unit_ids(clusters, "clusters")
        cl_c = np.ascontiguousarray(cl_inv, dtype=np.int32)
        n_clusters = int(np.max(cl_c)) + 1 if N > 0 else 0
        if n_clusters < 2:
            raise ValueError("clusters must contain at least 2 unique clusters (got P < 2).")
        cl_ptr = cl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    else:
        cl_c = None
        n_clusters = N
        cl_ptr = ctypes.POINTER(ctypes.c_int32)()

    if obs_weights is not None:
        obs_w_c = np.ascontiguousarray(np.asarray(obs_weights, dtype=np.float64).reshape(-1))
        if obs_w_c.shape != (N,):
            raise ValueError(f"obs_weights must have shape ({N},), got {obs_w_c.shape}.")
        if not np.all(np.isfinite(obs_w_c)) or np.any(obs_w_c < 0.0):
            raise ValueError("obs_weights must contain only finite non-negative values.")
        obs_w_ptr = obs_w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    else:
        obs_w_c = None
        obs_w_ptr = ctypes.POINTER(ctypes.c_double)()

    out_beta = np.empty((G, F), dtype=np.float64)
    out_lfc = np.empty(G, dtype=np.float64)
    out_se = np.empty(G, dtype=np.float64)
    out_se_model = np.empty(G, dtype=np.float64)
    out_t = np.empty(G, dtype=np.float64)
    out_df = np.empty(G, dtype=np.float64)
    out_p = np.empty(G, dtype=np.float64)
    out_phi_group = np.empty((G, k_groups), dtype=np.float64)
    out_sw = np.empty(N, dtype=np.float64)
    out_conv = np.empty(G, dtype=np.uint8)
    out_niter = np.empty(G, dtype=np.int32)

    out_testable = np.empty(G, dtype=np.uint8)
    meb_stats_out: dict[str, np.ndarray] | None = None
    firth_conv_out: np.ndarray | None = None
    is_sep_out: np.ndarray | None = None
    phi_raw_out: np.ndarray | None = None
    has_v8 = hasattr(lib, "quickmaffs_fit_huber_nb_f64_v8")
    has_v7 = hasattr(lib, "quickmaffs_fit_huber_nb_f64_v7")
    has_v6 = hasattr(lib, "quickmaffs_fit_huber_nb_f64_v6")
    if has_v8 or has_v7 or has_v6:
        null_f64_p = ctypes.POINTER(ctypes.c_double)()
        out_is_sep = np.zeros(G, dtype=np.int32)
        is_sep_ptr = out_is_sep.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        if return_meb_stats:
            z_cols = n_clusters if (clusters is not None and n_clusters < N) else N
            out_mean_mu = np.empty(G, dtype=np.float64)
            out_max_cl_lev = np.empty(G, dtype=np.float64)
            out_z_scores = np.empty((G, z_cols), dtype=np.float64)
            out_var_sand = np.empty(G, dtype=np.float64)
            out_model_var = np.empty(G, dtype=np.float64)
            out_poisson_var = np.empty(G, dtype=np.float64)
            out_c_scale = np.ones(1, dtype=np.float64)
            meb_ptrs = (
                out_mean_mu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_max_cl_lev.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                is_sep_ptr,
                out_z_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_var_sand.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_model_var.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_poisson_var.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_c_scale.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        else:
            meb_ptrs = (
                null_f64_p,
                null_f64_p,
                is_sep_ptr,
                null_f64_p,
                null_f64_p,
                null_f64_p,
                null_f64_p,
                null_f64_p,
            )
        common_args = (
            Y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            off_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(off_2d),
            c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            grp_ptr,
            cl_ptr,
            int(G),
            int(N),
            int(F),
            float(c_huber),
            1 if use_sample_weights else 0,
            int(max_iter),
            float(tol),
            float(eb_small_n_threshold),
            int(n_threads),
            1 if fast_moments else 0,
            out_beta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_lfc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se_model.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_df.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_phi_group.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(k_groups),
            out_sw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_niter.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_testable.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(eb_two_sided),
            int(allow_ud),
            obs_w_ptr,
            *meb_ptrs,
        )
        if has_v8:
            out_firth_conv = np.ones(G, dtype=np.uint8)
            out_phi_raw = np.empty((G, k_groups), dtype=np.float64)
            rc = lib.quickmaffs_fit_huber_nb_f64_v8(
                *common_args,
                out_firth_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_phi_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            firth_conv_out = out_firth_conv.astype(bool)
            phi_raw_out = out_phi_raw
        elif has_v7:
            out_firth_conv = np.ones(G, dtype=np.uint8)
            rc = lib.quickmaffs_fit_huber_nb_f64_v7(
                *common_args,
                out_firth_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            firth_conv_out = out_firth_conv.astype(bool)
        else:
            rc = lib.quickmaffs_fit_huber_nb_f64_v6(*common_args)
            firth_conv_out = None
        is_sep_out = out_is_sep.astype(bool)
        if return_meb_stats:
            meb_stats_out = {
                "mean_mu": out_mean_mu,
                "max_cl_lev": out_max_cl_lev,
                "is_separated": is_sep_out,
                "z_scores": out_z_scores,
                "var_sand": out_var_sand,
                "model_var": out_model_var,
                "poisson_var": out_poisson_var,
                "contrast_scale": float(out_c_scale[0]),
            }
    elif return_meb_stats:
        raise RuntimeError(
            "Native library lacks quickmaffs_fit_huber_nb_f64_v6 required for return_meb_stats; rebuild native/."
        )
    elif obs_w_c is not None:
        if not hasattr(lib, "quickmaffs_fit_huber_nb_f64_v5"):
            raise RuntimeError(
                "Native library lacks quickmaffs_fit_huber_nb_f64_v5 required for obs_weights; rebuild native/."
            )
        rc = lib.quickmaffs_fit_huber_nb_f64_v5(
            Y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            off_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(off_2d),
            c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            grp_ptr,
            cl_ptr,
            int(G),
            int(N),
            int(F),
            float(c_huber),
            1 if use_sample_weights else 0,
            int(max_iter),
            float(tol),
            float(eb_small_n_threshold),
            int(n_threads),
            1 if fast_moments else 0,
            out_beta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_lfc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se_model.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_df.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_phi_group.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(k_groups),
            out_sw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_niter.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_testable.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(eb_two_sided),
            int(allow_ud),
            obs_w_ptr,
        )
    elif hasattr(lib, "quickmaffs_fit_huber_nb_f64_v4"):
        rc = lib.quickmaffs_fit_huber_nb_f64_v4(
            Y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            off_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(off_2d),
            c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            grp_ptr,
            cl_ptr,
            int(G),
            int(N),
            int(F),
            float(c_huber),
            1 if use_sample_weights else 0,
            int(max_iter),
            float(tol),
            float(eb_small_n_threshold),
            int(n_threads),
            1 if fast_moments else 0,
            out_beta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_lfc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se_model.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_df.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_phi_group.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(k_groups),
            out_sw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_niter.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_testable.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(eb_two_sided),
            int(allow_ud),
        )
    elif hasattr(lib, "quickmaffs_fit_huber_nb_f64_v3"):
        if allow_ud:
            raise RuntimeError("Native library lacks quickmaffs_fit_huber_nb_f64_v4 required for allow_underdispersion=True; rebuild native/.")
        rc = lib.quickmaffs_fit_huber_nb_f64_v3(
            Y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            off_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(off_2d),
            c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            grp_ptr,
            cl_ptr,
            int(G),
            int(N),
            int(F),
            float(c_huber),
            1 if use_sample_weights else 0,
            int(max_iter),
            float(tol),
            float(eb_small_n_threshold),
            int(n_threads),
            1 if fast_moments else 0,
            out_beta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_lfc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se_model.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_df.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_phi_group.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(k_groups),
            out_sw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_niter.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_testable.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(eb_two_sided),
        )
    else:
        if allow_ud:
            raise RuntimeError("Native library lacks quickmaffs_fit_huber_nb_f64_v4 required for allow_underdispersion=True; rebuild native/.")
        if eb_two_sided and eb_small_n_threshold > 0.0:
            raise RuntimeError("Native library lacks quickmaffs_fit_huber_nb_f64_v3 required for eb_mode='two_sided'; rebuild native/.")
        rc = lib.quickmaffs_fit_huber_nb_f64_v2(
            Y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            off_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(off_2d),
            c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            grp_ptr,
            cl_ptr,
            int(G),
            int(N),
            int(F),
            float(c_huber),
            1 if use_sample_weights else 0,
            int(max_iter),
            float(tol),
            float(eb_small_n_threshold),
            int(n_threads),
            1 if fast_moments else 0,
            out_beta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_lfc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se_model.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_df.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_phi_group.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(k_groups),
            out_sw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_niter.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_testable.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_fit_huber_nb_f64 failed with status {rc}")

    out_dict: dict[str, Any] = {
        "beta": out_beta,
        "lfc_log2": out_lfc,
        "se_log2": out_se,
        "se_model_log2": out_se_model,
        "t_stat": out_t,
        "df_eff": out_df,
        "p_raw": out_p,
        "phi_group": out_phi_group,
        "sample_weights": out_sw,
        "testable": out_testable.astype(bool),
        "converged": out_conv.astype(bool),
        "firth_converged": firth_conv_out,
        "is_separated": is_sep_out,
        "n_iter": out_niter.astype(np.int64),
        "n_clusters": np.array([n_clusters], dtype=np.int64),
    }
    if phi_raw_out is not None:
        out_dict["phi_raw_group"] = phi_raw_out
    if meb_stats_out is not None:
        out_dict["_meb_stats"] = meb_stats_out
    return out_dict


def native_multicontrast_1d_available(backend: str = "auto") -> bool:
    """Return True iff the native library exposes `quickmaffs_eval_multicontrast_1d_f64`."""
    lib = _load_lib(backend)
    return lib is not None and hasattr(lib, "quickmaffs_eval_multicontrast_1d_f64")


def eval_multicontrast_1d_native(
    counts: np.ndarray,
    X_work: np.ndarray,
    log_offset: np.ndarray,
    beta_work: np.ndarray,
    phi_group: np.ndarray,
    sw_hw: np.ndarray,
    contrasts_work: np.ndarray,
    *,
    phi_raw_group: np.ndarray | None = None,
    obs_weights: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    gene_mask: np.ndarray | None = None,
    X_raw: np.ndarray | None = None,
    contrasts_raw: np.ndarray | None = None,
    rank_x: int | None = None,
    c_huber: float = 1.8,
    fast_moments: bool = False,
    n_threads: int = 0,
    backend: str = "native",
) -> dict[str, np.ndarray]:
    """OpenMP C++20 multi-contrast 1-D evaluator (`quickmaffs_eval_multicontrast_1d_f64`).

    Shares gene-level Bread / Schur FE / Stefanski-Boos / Woodbury CR2 caches across all Q
    1-D contrasts with < 512 KB/thread scratch. Returns compact `(G, Q)` arrays:
    `var_sand`, `model_var`, `df_eff`, `poisson_var` (NaN where extreme dynamic range needs
    exact SVD fallback), `max_cl_lev`, `cluster_replicated`, plus `(G,)` `mean_mu` and
    `within_range`.
    """
    _validate_fit_params(c_huber=c_huber, n_threads=n_threads)
    lib = _load_lib(backend)
    if lib is None or not hasattr(lib, "quickmaffs_eval_multicontrast_1d_f64"):
        raise RuntimeError(
            "quickmaffs_eval_multicontrast_1d_f64 not available in libquickmaffs_core; rebuild native/."
        )
    Y = np.ascontiguousarray(counts, dtype=np.float64)
    Xw = np.ascontiguousarray(X_work, dtype=np.float64)
    Bw = np.ascontiguousarray(beta_work, dtype=np.float64)
    Pg = np.ascontiguousarray(phi_group, dtype=np.float64)
    Swh = np.ascontiguousarray(sw_hw, dtype=np.float64).reshape(-1)
    Cw = np.ascontiguousarray(contrasts_work, dtype=np.float64)
    if Cw.ndim == 1:
        Cw = Cw.reshape(1, -1)
    if Y.ndim != 2 or Xw.ndim != 2 or Bw.ndim != 2 or Pg.ndim != 2:
        raise ValueError("counts, X_work, beta_work, and phi_group must be 2-D.")
    G, N = Y.shape
    F = Xw.shape[1]
    K = Pg.shape[1]
    Q = Cw.shape[0]
    if Xw.shape != (N, F) or Bw.shape != (G, F) or Pg.shape != (G, K) or Swh.shape != (N,) or Cw.shape != (Q, F):
        raise ValueError("Incompatible shapes passed to eval_multicontrast_1d_native.")

    off_arr = np.asarray(log_offset, dtype=np.float64)
    if off_arr.ndim == 2:
        if off_arr.shape != (G, N):
            raise ValueError("Gene-specific offsets must match counts.")
        off_c = np.ascontiguousarray(off_arr)
        off_2d = 1
    else:
        if off_arr.shape != (N,):
            raise ValueError("Expected one offset per sample.")
        off_c = np.ascontiguousarray(off_arr)
        off_2d = 0

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    if phi_raw_group is not None:
        Pr = np.ascontiguousarray(phi_raw_group, dtype=np.float64)
        if Pr.shape != (G, K):
            raise ValueError(f"phi_raw_group must have shape ({G}, {K}), got {Pr.shape}.")
        pr_ptr = Pr.ctypes.data_as(c_f64_p)
    else:
        Pr = None
        pr_ptr = c_f64_p()

    if obs_weights is not None:
        ow_c = np.ascontiguousarray(obs_weights, dtype=np.float64).reshape(-1)
        if ow_c.shape != (N,):
            raise ValueError(f"obs_weights must have shape ({N},), got {ow_c.shape}.")
        ow_ptr = ow_c.ctypes.data_as(c_f64_p)
    else:
        ow_c = None
        ow_ptr = c_f64_p()

    if groups is not None:
        grp_c = np.ascontiguousarray(_validate_unit_ids(groups, "groups"), dtype=np.int32)
        if grp_c.shape != (N,):
            raise ValueError(f"groups must have shape ({N},), got {grp_c.shape}.")
        grp_ptr = grp_c.ctypes.data_as(c_i32_p)
    else:
        grp_c = None
        grp_ptr = c_i32_p()

    if clusters is not None:
        cl_c = np.ascontiguousarray(_validate_unit_ids(clusters, "clusters"), dtype=np.int32)
        if cl_c.shape != (N,):
            raise ValueError(f"clusters must have shape ({N},), got {cl_c.shape}.")
        cl_ptr = cl_c.ctypes.data_as(c_i32_p)
    else:
        cl_c = None
        cl_ptr = c_i32_p()

    if gene_mask is not None:
        gm_c = np.ascontiguousarray(np.asarray(gene_mask, dtype=bool), dtype=np.uint8).reshape(-1)
        if gm_c.shape != (G,):
            raise ValueError(f"gene_mask must have shape ({G},), got {gm_c.shape}.")
        gm_ptr = gm_c.ctypes.data_as(c_u8_p)
    else:
        gm_c = None
        gm_ptr = c_u8_p()

    if X_raw is not None and contrasts_raw is not None:
        Xr = np.ascontiguousarray(X_raw, dtype=np.float64)
        Cr = np.ascontiguousarray(contrasts_raw, dtype=np.float64)
        if Cr.ndim == 1:
            Cr = Cr.reshape(1, -1)
        if Xr.shape != (N, F) or Cr.shape != (Q, F):
            raise ValueError("X_raw and contrasts_raw shapes must match X_work and contrasts_work.")
        xr_ptr = Xr.ctypes.data_as(c_f64_p)
        cr_ptr = Cr.ctypes.data_as(c_f64_p)
    else:
        Xr = None
        Cr = None
        xr_ptr = c_f64_p()
        cr_ptr = c_f64_p()

    rx = int(F if rank_x is None else rank_x)
    out_vs = np.empty((G, Q), dtype=np.float64)
    out_mv = np.empty((G, Q), dtype=np.float64)
    out_df = np.empty((G, Q), dtype=np.float64)
    out_pv = np.empty((G, Q), dtype=np.float64)
    out_ml = np.empty((G, Q), dtype=np.float64)
    out_rep = np.empty((G, Q), dtype=np.uint8)
    out_mm = np.empty(G, dtype=np.float64)
    out_wr = np.empty(G, dtype=np.uint8)

    if G > 0 and Q > 0:
        rc = lib.quickmaffs_eval_multicontrast_1d_f64(
            Y.ctypes.data_as(c_f64_p),
            Xw.ctypes.data_as(c_f64_p),
            off_c.ctypes.data_as(c_f64_p),
            int(off_2d),
            Bw.ctypes.data_as(c_f64_p),
            Pg.ctypes.data_as(c_f64_p),
            pr_ptr,
            Swh.ctypes.data_as(c_f64_p),
            ow_ptr,
            grp_ptr,
            cl_ptr,
            Cw.ctypes.data_as(c_f64_p),
            gm_ptr,
            xr_ptr,
            cr_ptr,
            int(G),
            int(N),
            int(F),
            int(K),
            int(Q),
            int(rx),
            float(c_huber),
            1 if fast_moments else 0,
            int(n_threads),
            out_vs.ctypes.data_as(c_f64_p),
            out_mv.ctypes.data_as(c_f64_p),
            out_df.ctypes.data_as(c_f64_p),
            out_pv.ctypes.data_as(c_f64_p),
            out_ml.ctypes.data_as(c_f64_p),
            out_rep.ctypes.data_as(c_u8_p),
            out_mm.ctypes.data_as(c_f64_p),
            out_wr.ctypes.data_as(c_u8_p),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_eval_multicontrast_1d_f64 failed with status {rc}")

    return {
        "var_sand": out_vs,
        "model_var": out_mv,
        "df_eff": out_df,
        "poisson_var": out_pv,
        "max_cl_lev": out_ml,
        "cluster_replicated": out_rep.astype(bool),
        "mean_mu": out_mm,
        "within_range": out_wr.astype(bool),
    }


def native_v_prior_1d_available(backend: str = "auto") -> bool:
    """Return True if the compiled C++20 OpenMP 1-D V_prior evaluator is loaded."""
    if backend not in ("auto", "native"):
        return False
    lib = _load_lib(backend)
    return lib is not None and hasattr(lib, "quickmaffs_eval_v_prior_1d_f64")


def native_sep_helpers_available(backend: str = "auto") -> bool:
    """Return True if the compiled C++20 OpenMP separated-gene Fisher-h and constrained-null solvers are loaded."""
    if backend not in ("auto", "native"):
        return False
    lib = _load_lib(backend)
    return (
        lib is not None
        and hasattr(lib, "quickmaffs_eval_sep_fisher_h_f64")
        and hasattr(lib, "quickmaffs_eval_sep_null_1d_f64")
    )


def eval_v_prior_1d_native(
    X_work: np.ndarray,
    mu_sub: np.ndarray,
    sw_hw: np.ndarray,
    trend_by_sample: np.ndarray,
    c_work: np.ndarray,
    *,
    X_raw: np.ndarray | None = None,
    c_raw: np.ndarray | None = None,
    n_threads: int = 0,
    backend: str = "native",
) -> np.ndarray:
    """OpenMP C++20 1-D small-N trended model prior V_prior[g] = max(c^T (X^T W_tr X + 1e-8 I)^{-1} c, 1e-18).

    Pass `X_raw` (N, F) and `c_raw` (F,) (same scale as `c_work`: `c_raw @ beta_orig == c_work @ beta_work`)
    to trigger exact $O(N r_1^2 + r_1^3)$ Schur FE evaluation when `F > 16`.
    `trend_by_sample` may be 1-D `(N,)` or 2-D `(G_sub, N)`.
    """
    lib = _load_lib(backend)
    if lib is None or not hasattr(lib, "quickmaffs_eval_v_prior_1d_f64"):
        raise RuntimeError("quickmaffs_eval_v_prior_1d_f64 unavailable; rebuild native/.")

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    Xw = np.ascontiguousarray(X_work, dtype=np.float64)
    Mu = np.ascontiguousarray(mu_sub, dtype=np.float64)
    Swh = np.ascontiguousarray(sw_hw, dtype=np.float64).reshape(-1)
    cw = np.ascontiguousarray(c_work, dtype=np.float64).reshape(-1)
    if Xw.ndim != 2 or Mu.ndim != 2:
        raise ValueError("X_work and mu_sub must be 2-D.")
    N, F = Xw.shape
    G_sub, N_m = Mu.shape
    if N_m != N or Swh.shape != (N,) or cw.shape != (F,):
        raise ValueError("Incompatible shapes in eval_v_prior_1d_native.")

    tr_arr = np.asarray(trend_by_sample, dtype=np.float64)
    if tr_arr.ndim == 2 and tr_arr.shape[0] == 1:
        tr_arr = tr_arr.reshape(-1)
    if tr_arr.ndim == 1:
        if tr_arr.shape != (N,):
            raise ValueError(f"trend_by_sample must have shape ({N},), got {tr_arr.shape}.")
        tr_c = np.ascontiguousarray(tr_arr, dtype=np.float64)
        tr_2d = 0
    elif tr_arr.ndim == 2 and tr_arr.shape == (G_sub, N):
        tr_c = np.ascontiguousarray(tr_arr, dtype=np.float64)
        tr_2d = 1
    else:
        raise ValueError(f"trend_by_sample must have shape ({N},) or ({G_sub}, {N}), got {tr_arr.shape}.")

    if X_raw is not None and c_raw is not None:
        Xr = np.ascontiguousarray(X_raw, dtype=np.float64)
        cr = np.ascontiguousarray(c_raw, dtype=np.float64).reshape(-1)
        if Xr.shape != (N, F) or cr.shape != (F,):
            raise ValueError("X_raw and c_raw shapes must match X_work and c_work.")
        xr_ptr = Xr.ctypes.data_as(c_f64_p)
        cr_ptr = cr.ctypes.data_as(c_f64_p)
    else:
        Xr = None
        cr = None
        xr_ptr = c_f64_p()
        cr_ptr = c_f64_p()

    out_vp = np.empty(G_sub, dtype=np.float64)
    if G_sub > 0:
        rc = lib.quickmaffs_eval_v_prior_1d_f64(
            Xw.ctypes.data_as(c_f64_p),
            Mu.ctypes.data_as(c_f64_p),
            Swh.ctypes.data_as(c_f64_p),
            tr_c.ctypes.data_as(c_f64_p),
            int(tr_2d),
            cw.ctypes.data_as(c_f64_p),
            xr_ptr,
            cr_ptr,
            int(G_sub),
            int(N),
            int(F),
            int(n_threads),
            out_vp.ctypes.data_as(c_f64_p),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_eval_v_prior_1d_f64 failed with status {rc}")
    return out_vp


def eval_sep_fisher_h_native(
    X_work: np.ndarray,
    w_fish: np.ndarray | None,
    *,
    X_raw: np.ndarray | None = None,
    bw: np.ndarray | None = None,
    mw: np.ndarray | None = None,
    contrasts_work: np.ndarray | None = None,
    contrasts_raw: np.ndarray | None = None,
    need_h: bool = True,
    n_threads: int = 0,
    backend: str = "native",
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """OpenMP C++20 separated-gene Fisher pseudoinverse leverages `h_f` and optional unclustered `mvar`.

    - Computes `h_f[g, i] = clip(w_fish[g, i] * X_i (X^T diag(w_fish[g]) X)^+ X_i^T, 0, 1)` when `need_h=True`.
    - Optionally computes `mvar[g, r] = max(sum_i mw[g, i] * (X v_r)^2, 1e-18)` where
      `(X^T diag(bw[g]) X + 1e-8 I) v_r = c_r` when `bw`, `mw`, `contrasts_work` are provided
      (1-D `(F,)` returns `(G_sep,)`; 2-D `(Q, F)` returns `(G_sep, Q)`).
    - Pass `X_raw` (and `contrasts_raw` scaled identically to `contrasts_work`, i.e. `C_orig / c_vec_norm`)
      to trigger exact $O(N r_1^2 + r_1^3)$ Schur FE evaluation when `F > 16`.
    """
    lib = _load_lib(backend)
    if lib is None or not hasattr(lib, "quickmaffs_eval_sep_fisher_h_f64"):
        raise RuntimeError("quickmaffs_eval_sep_fisher_h_f64 unavailable; rebuild native/.")

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    Xw = np.ascontiguousarray(X_work, dtype=np.float64)
    if Xw.ndim != 2:
        raise ValueError("X_work must be 2-D.")
    N, F = Xw.shape

    want_mvar = (bw is not None and mw is not None and contrasts_work is not None)
    if not need_h and not want_mvar:
        return None, None

    if need_h:
        if w_fish is None:
            raise ValueError("w_fish is required when need_h=True.")
        Wf = np.ascontiguousarray(w_fish, dtype=np.float64)
        if Wf.ndim != 2 or Wf.shape[1] != N:
            raise ValueError(f"w_fish must have shape (G_sep, {N}), got {Wf.shape}.")
        G_sep = Wf.shape[0]
        wf_ptr = Wf.ctypes.data_as(c_f64_p)
        out_h: np.ndarray | None = np.empty((G_sep, N), dtype=np.float64)
        out_h_ptr = out_h.ctypes.data_as(c_f64_p)
    else:
        Wf = None
        wf_ptr = c_f64_p()
        out_h = None
        out_h_ptr = c_f64_p()
        assert bw is not None
        G_sep = np.asarray(bw).shape[0]

    squeeze_q = False
    if want_mvar:
        assert bw is not None and mw is not None and contrasts_work is not None
        Bw = np.ascontiguousarray(bw, dtype=np.float64)
        Mw = np.ascontiguousarray(mw, dtype=np.float64)
        Cw = np.ascontiguousarray(contrasts_work, dtype=np.float64)
        if Cw.ndim == 1:
            squeeze_q = True
            Cw = Cw.reshape(1, -1)
        Q = Cw.shape[0]
        if Bw.shape != (G_sep, N) or Mw.shape != (G_sep, N) or Cw.shape != (Q, F):
            raise ValueError("Incompatible bw/mw/contrasts_work shapes in eval_sep_fisher_h_native.")
        bw_ptr = Bw.ctypes.data_as(c_f64_p)
        mw_ptr = Mw.ctypes.data_as(c_f64_p)
        cw_ptr = Cw.ctypes.data_as(c_f64_p)
        out_mvar_2d: np.ndarray | None = np.empty((G_sep, Q), dtype=np.float64)
        out_mvar_ptr = out_mvar_2d.ctypes.data_as(c_f64_p)
    else:
        Bw = Mw = Cw = None
        Q = 0
        bw_ptr = mw_ptr = cw_ptr = out_mvar_ptr = c_f64_p()
        out_mvar_2d = None

    if X_raw is not None:
        Xr = np.ascontiguousarray(X_raw, dtype=np.float64)
        if Xr.shape != (N, F):
            raise ValueError(f"X_raw must have shape ({N}, {F}), got {Xr.shape}.")
        xr_ptr = Xr.ctypes.data_as(c_f64_p)
    else:
        Xr = None
        xr_ptr = c_f64_p()

    if want_mvar and contrasts_raw is not None:
        Cr = np.ascontiguousarray(contrasts_raw, dtype=np.float64)
        if Cr.ndim == 1:
            Cr = Cr.reshape(1, -1)
        if Cr.shape != (Q, F):
            raise ValueError(f"contrasts_raw must have shape ({Q}, {F}), got {Cr.shape}.")
        cr_ptr = Cr.ctypes.data_as(c_f64_p)
    else:
        Cr = None
        cr_ptr = c_f64_p()

    if G_sep > 0:
        rc = lib.quickmaffs_eval_sep_fisher_h_f64(
            Xw.ctypes.data_as(c_f64_p),
            wf_ptr,
            xr_ptr,
            bw_ptr,
            mw_ptr,
            cw_ptr,
            cr_ptr,
            int(G_sep),
            int(N),
            int(F),
            int(Q),
            int(n_threads),
            out_h_ptr,
            out_mvar_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_eval_sep_fisher_h_f64 failed with status {rc}")

    out_mvar = out_mvar_2d[:, 0] if (out_mvar_2d is not None and squeeze_q) else out_mvar_2d
    return out_h, out_mvar


def eval_sep_null_1d_native(
    X_work: np.ndarray,
    c_work: np.ndarray,
    Y_sep: np.ndarray,
    O_sep: np.ndarray,
    phi_sep: np.ndarray,
    beta_sep: np.ndarray,
    rw_sep: np.ndarray,
    *,
    X_raw: np.ndarray | None = None,
    c_raw: np.ndarray | None = None,
    n_threads: int = 0,
    backend: str = "native",
) -> tuple[np.ndarray, np.ndarray]:
    """OpenMP C++20 80-step constrained-null Firth solver matching `_separation_null` identically.

    Projects `beta_sep` (in `X_work` coordinates) orthogonally onto Schur `Q = [Q_1, Q_2]` via
    `(1/N) Q^T (X_work @ beta_sep)` when `X_raw`, `c_raw` trigger Schur FE (`F > 16`), otherwise
    uses AVX-512 dense `dsyrk` + QL `symmetric_eigh`.
    `O_sep` may be 1-D `(N,)` or 2-D `(n_sep, N)`.
    Returns `(mu0_all [n_sep, N], null_conv_all [n_sep] bool)`.
    """
    lib = _load_lib(backend)
    if lib is None or not hasattr(lib, "quickmaffs_eval_sep_null_1d_f64"):
        raise RuntimeError("quickmaffs_eval_sep_null_1d_f64 unavailable; rebuild native/.")

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    Xw = np.ascontiguousarray(X_work, dtype=np.float64)
    cw = np.ascontiguousarray(c_work, dtype=np.float64).reshape(-1)
    Ys = np.ascontiguousarray(Y_sep, dtype=np.float64)
    Ps = np.ascontiguousarray(phi_sep, dtype=np.float64)
    Bs = np.ascontiguousarray(beta_sep, dtype=np.float64)
    Rs = np.ascontiguousarray(rw_sep, dtype=np.float64)
    if Xw.ndim != 2 or Ys.ndim != 2:
        raise ValueError("X_work and Y_sep must be 2-D.")
    N, F = Xw.shape
    n_sep, N_y = Ys.shape
    if N_y != N or cw.shape != (F,) or Ps.shape != (n_sep, N) or Bs.shape != (n_sep, F) or Rs.shape != (n_sep, N):
        raise ValueError("Incompatible shapes in eval_sep_null_1d_native.")

    O_arr = np.asarray(O_sep, dtype=np.float64)
    if O_arr.ndim == 1:
        if O_arr.shape != (N,):
            raise ValueError(f"1-D O_sep must have shape ({N},), got {O_arr.shape}.")
        Os = np.ascontiguousarray(O_arr, dtype=np.float64)
        off_2d = 0
    elif O_arr.ndim == 2 and O_arr.shape == (n_sep, N):
        Os = np.ascontiguousarray(O_arr, dtype=np.float64)
        off_2d = 1
    else:
        raise ValueError(f"O_sep must have shape ({N},) or ({n_sep}, {N}), got {O_arr.shape}.")

    if X_raw is not None and c_raw is not None:
        Xr = np.ascontiguousarray(X_raw, dtype=np.float64)
        cr = np.ascontiguousarray(c_raw, dtype=np.float64).reshape(-1)
        if Xr.shape != (N, F) or cr.shape != (F,):
            raise ValueError("X_raw and c_raw shapes must match X_work and c_work.")
        xr_ptr = Xr.ctypes.data_as(c_f64_p)
        cr_ptr = cr.ctypes.data_as(c_f64_p)
    else:
        Xr = None
        cr = None
        xr_ptr = c_f64_p()
        cr_ptr = c_f64_p()

    out_mu0 = np.empty((n_sep, N), dtype=np.float64)
    out_nc = np.empty(n_sep, dtype=np.uint8)
    if n_sep > 0:
        rc = lib.quickmaffs_eval_sep_null_1d_f64(
            Xw.ctypes.data_as(c_f64_p),
            cw.ctypes.data_as(c_f64_p),
            Ys.ctypes.data_as(c_f64_p),
            Os.ctypes.data_as(c_f64_p),
            int(off_2d),
            Ps.ctypes.data_as(c_f64_p),
            Bs.ctypes.data_as(c_f64_p),
            Rs.ctypes.data_as(c_f64_p),
            xr_ptr,
            cr_ptr,
            int(n_sep),
            int(N),
            int(F),
            int(n_threads),
            out_mu0.ctypes.data_as(c_f64_p),
            out_nc.ctypes.data_as(c_u8_p),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_eval_sep_null_1d_f64 failed with status {rc}")
    return out_mu0, out_nc.astype(bool)


def hypergeom_sf_native(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    n_threads: int = 0,
) -> np.ndarray:
    """Exact 1-sided Fisher exact / hypergeometric upper-tail P(X >= a) via OpenMP C-ABI."""
    _validate_fit_params(n_threads=n_threads)
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_hypergeom_sf_f64"):
        raise RuntimeError("quickmaffs_hypergeom_sf_f64 not available in libquickmaffs_core.")
    a_arr = np.asarray(a, dtype=np.int64)
    b_arr = np.asarray(b, dtype=np.int64)
    c_arr = np.asarray(c, dtype=np.int64)
    d_arr = np.asarray(d, dtype=np.int64)
    orig_shape = np.broadcast_shapes(a_arr.shape, b_arr.shape, c_arr.shape, d_arr.shape)
    a_c = np.ascontiguousarray(np.broadcast_to(a_arr, orig_shape).ravel(), dtype=np.int64)
    b_c = np.ascontiguousarray(np.broadcast_to(b_arr, orig_shape).ravel(), dtype=np.int64)
    c_c = np.ascontiguousarray(np.broadcast_to(c_arr, orig_shape).ravel(), dtype=np.int64)
    d_c = np.ascontiguousarray(np.broadcast_to(d_arr, orig_shape).ravel(), dtype=np.int64)
    n = a_c.size
    out_p = np.empty(n, dtype=np.float64)
    if n > 0:
        rc = lib.quickmaffs_hypergeom_sf_f64(
            a_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            d_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            int(n),
            int(n_threads),
            out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_hypergeom_sf_f64 failed with status {rc}")
    return out_p.reshape(orig_shape)


def norm_sf_native(z: np.ndarray, n_threads: int = 0) -> np.ndarray:
    """Standard normal survival function 1 - Phi(z) via OpenMP C-ABI."""
    _validate_fit_params(n_threads=n_threads)
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_norm_sf_f64"):
        raise RuntimeError("quickmaffs_norm_sf_f64 not available in libquickmaffs_core.")
    z_arr = np.asarray(z, dtype=np.float64)
    z_c = np.ascontiguousarray(z_arr.ravel(), dtype=np.float64)
    out = np.empty(z_c.size, dtype=np.float64)
    if z_c.size > 0:
        rc = lib.quickmaffs_norm_sf_f64(
            z_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(z_c.size),
            int(n_threads),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_norm_sf_f64 failed with status {rc}")
    return out.reshape(z_arr.shape)


def norm_isf_native(p: np.ndarray, n_threads: int = 0) -> np.ndarray:
    """Standard normal inverse survival function Phi^{-1}(1 - p) via OpenMP C-ABI."""
    _validate_fit_params(n_threads=n_threads)
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_norm_isf_f64"):
        raise RuntimeError("quickmaffs_norm_isf_f64 not available in libquickmaffs_core.")
    p_arr = np.asarray(p, dtype=np.float64)
    p_c = np.ascontiguousarray(p_arr.ravel(), dtype=np.float64)
    out = np.empty(p_c.size, dtype=np.float64)
    if p_c.size > 0:
        rc = lib.quickmaffs_norm_isf_f64(
            p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(p_c.size),
            int(n_threads),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_norm_isf_f64 failed with status {rc}")
    return out.reshape(p_arr.shape)


def scale_propagated_pvalues_native(
    lfc_log2: np.ndarray,
    se_log2: np.ndarray,
    df: np.ndarray,
    gamma_scale: float = 0.25,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
    n_threads: int = 0,
) -> dict[str, np.ndarray]:
    """Exact 31-pt Gauss-Hermite C2 normal-scale-mixture p-values via OpenMP C-ABI."""
    _validate_fit_params(n_threads=n_threads)
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_scale_propagated_pvalues_f64"):
        raise RuntimeError("quickmaffs_scale_propagated_pvalues_f64 not available in libquickmaffs_core.")
    lfc_arr = np.asarray(lfc_log2, dtype=np.float64)
    se_arr = np.asarray(se_log2, dtype=np.float64)
    df_arr = np.asarray(df, dtype=np.float64)
    orig_shape = np.broadcast_shapes(lfc_arr.shape, se_arr.shape, df_arr.shape)
    lfc_c = np.ascontiguousarray(np.broadcast_to(lfc_arr, orig_shape).ravel(), dtype=np.float64)
    se_c = np.ascontiguousarray(np.broadcast_to(se_arr, orig_shape).ravel(), dtype=np.float64)
    df_c = np.ascontiguousarray(np.broadcast_to(df_arr, orig_shape).ravel(), dtype=np.float64)
    n = lfc_c.size

    out_lfc = np.empty(n, dtype=np.float64)
    out_se = np.empty(n, dtype=np.float64)
    out_p = np.empty(n, dtype=np.float64)
    if n > 0:
        rc = lib.quickmaffs_scale_propagated_pvalues_f64(
            lfc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            se_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            df_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(n),
            float(gamma_scale),
            float(mu_scale_shift),
            float(lfc_threshold),
            int(n_threads),
            out_lfc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_scale_propagated_pvalues_f64 failed with status {rc}")
    return {
        "lfc_adjusted_log2": out_lfc.reshape(orig_shape),
        "se_total_log2": out_se.reshape(orig_shape),
        "p_scale": out_p.reshape(orig_shape),
    }


def gamma_star_native(
    lfc_log2: np.ndarray,
    se_log2: np.ndarray,
    mu_scale_shift: float = 0.0,
    alpha: float = 0.05,
    n_tests: int | None = None,
    df: np.ndarray | None = None,
    lfc_threshold: float = 0.0,
    n_threads: int = 0,
) -> np.ndarray:
    """Exact closed-form Scale-Robustness Break-Point gamma_g^* via OpenMP C-ABI."""
    _validate_fit_params(n_threads=n_threads)
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_gamma_star_f64"):
        raise RuntimeError("quickmaffs_gamma_star_f64 not available in libquickmaffs_core.")
    lfc_arr = np.asarray(lfc_log2, dtype=np.float64)
    se_arr = np.asarray(se_log2, dtype=np.float64)
    if df is not None:
        df_arr = np.asarray(df, dtype=np.float64)
        orig_shape = np.broadcast_shapes(lfc_arr.shape, se_arr.shape, df_arr.shape)
        df_c = np.ascontiguousarray(np.broadcast_to(df_arr, orig_shape).ravel(), dtype=np.float64)
        df_ptr = df_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    else:
        orig_shape = np.broadcast_shapes(lfc_arr.shape, se_arr.shape)
        df_c = None
        df_ptr = ctypes.POINTER(ctypes.c_double)()
    lfc_c = np.ascontiguousarray(np.broadcast_to(lfc_arr, orig_shape).ravel(), dtype=np.float64)
    se_c = np.ascontiguousarray(np.broadcast_to(se_arr, orig_shape).ravel(), dtype=np.float64)
    n = lfc_c.size

    out_g = np.empty(n, dtype=np.float64)
    if n > 0:
        rc = lib.quickmaffs_gamma_star_f64(
            lfc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            se_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            df_ptr,
            int(n),
            float(mu_scale_shift),
            float(alpha),
            int(n_tests) if n_tests is not None else -1,
            float(lfc_threshold),
            int(n_threads),
            out_g.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_gamma_star_f64 failed with status {rc}")
    return out_g.reshape(orig_shape)


def fit_tmt_cr2_native(
    log2_abundance: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    plex_ids: np.ndarray | None = None,
    c_huber: float | str = 1.8,
    max_iter: int = 25,
    tol: float = 1e-6,
    eb_small_n_threshold: float = 0.0,
    n_threads: int = 0,
    eb_mode: str = "upward_safe",
    variance_estimator: str = "hc3",
    return_log_s2: bool = False,
) -> dict[str, np.ndarray]:
    """Zero-copy OpenMP C-ABI Huberized linear M-estimator with exact CR2 TMT-plex sandwich."""
    if eb_mode not in ("upward_safe", "two_sided"):
        raise ValueError(f"eb_mode must be 'upward_safe' or 'two_sided', got {eb_mode!r}.")
    if variance_estimator not in ("hc3", "hc2"):
        raise ValueError(
            f"variance_estimator must be 'hc3' or 'hc2', got {variance_estimator!r}."
        )
    if isinstance(c_huber, str):
        if c_huber != "adaptive":
            raise ValueError(
                f"c_huber must be a positive number, inf, or 'adaptive', got {c_huber!r}."
            )
        c_huber_num = 1.8
        adaptive_huber = 1
        _validate_fit_params(max_iter=max_iter, n_threads=n_threads)
    else:
        _validate_fit_params(c_huber=c_huber, max_iter=max_iter, n_threads=n_threads)
        c_huber_num = float(c_huber)
        adaptive_huber = 0
    eb_two_sided = 1 if eb_mode == "two_sided" else 0
    if not np.isfinite(eb_small_n_threshold) and not np.isposinf(eb_small_n_threshold):
        raise ValueError(f"eb_small_n_threshold must be >= 0 (and not NaN), got {eb_small_n_threshold!r}.")
    if float(eb_small_n_threshold) < 0.0:
        raise ValueError(f"eb_small_n_threshold must be >= 0, got {eb_small_n_threshold!r}.")
    if np.isnan(tol) or float(tol) < 0.0:
        raise ValueError(f"tol must be >= 0 (and not NaN), got {tol!r}.")
    use_hc2 = 1 if (variance_estimator == "hc2" and plex_ids is None) else 0
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_fit_tmt_cr2_f64"):
        raise RuntimeError("quickmaffs_fit_tmt_cr2_f64 not available in libquickmaffs_core.")

    Y = np.ascontiguousarray(log2_abundance, dtype=np.float64)
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    c_c = np.ascontiguousarray(np.asarray(contrast, dtype=np.float64).reshape(-1))
    if Y.ndim != 2:
        raise ValueError("log2_abundance must be a 2D array of shape (G, N).")
    G, N = Y.shape
    if X_c.ndim != 2 or N == 0 or X_c.shape[1] == 0:
        raise ValueError("The design requires at least one sample and one coefficient.")
    F = X_c.shape[1]
    if X_c.shape != (N, F) or c_c.shape != (F,):
        raise ValueError(f"Shape mismatch: Y={Y.shape}, X={X_c.shape}, contrast={c_c.shape}.")
    if not np.all(np.isfinite(X_c)):
        raise ValueError("X must contain only finite values.")
    if not np.all(np.isfinite(c_c)):
        raise ValueError("contrast must contain only finite values.")

    if plex_ids is not None:
        if np.shape(plex_ids) != (N,):
            raise ValueError(f"plex_ids must have shape ({N},).")
        cl_uniq, cl_inv = factor_ids(plex_ids, "plex_ids")
        P = len(cl_uniq)
        if P < 2:
            raise ValueError("plex_ids must contain at least 2 unique TMT plexes.")
        px_c = np.ascontiguousarray(cl_inv, dtype=np.int32)
        px_ptr = px_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    else:
        P = N
        px_c = None
        px_ptr = ctypes.POINTER(ctypes.c_int32)()

    out_beta = np.empty((G, F), dtype=np.float64)
    out_lfc = np.empty(G, dtype=np.float64)
    out_se = np.empty(G, dtype=np.float64)
    out_se_model = np.empty(G, dtype=np.float64)
    out_t = np.empty(G, dtype=np.float64)
    out_df = np.empty(G, dtype=np.float64)
    out_p = np.empty(G, dtype=np.float64)
    out_sig = np.empty(G, dtype=np.float64)
    out_n_obs = np.empty(G, dtype=np.int64)
    out_n_plex = np.empty(G, dtype=np.int64)
    out_valid = np.empty(G, dtype=np.uint8)
    out_conv = np.empty(G, dtype=np.uint8)
    out_niter = np.empty(G, dtype=np.int32)

    out_log_s2 = np.empty(G, dtype=np.float64) if return_log_s2 else None
    log_s2_ptr = (
        out_log_s2.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if out_log_s2 is not None
        else ctypes.POINTER(ctypes.c_double)()
    )

    if hasattr(lib, "quickmaffs_fit_tmt_cr2_f64_v3"):
        rc = lib.quickmaffs_fit_tmt_cr2_f64_v3(
            Y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            px_ptr,
            int(G),
            int(N),
            int(F),
            float(c_huber_num),
            int(max_iter),
            float(tol),
            float(eb_small_n_threshold),
            int(n_threads),
            out_beta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_lfc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se_model.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_df.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_sig.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_n_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_n_plex.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_niter.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(eb_two_sided),
            int(use_hc2),
            int(adaptive_huber),
            log_s2_ptr,
        )
    elif hasattr(lib, "quickmaffs_fit_tmt_cr2_f64_v2"):
        if use_hc2 or adaptive_huber or return_log_s2:
            raise RuntimeError(
                "Native library lacks quickmaffs_fit_tmt_cr2_f64_v3 required for HC2 / adaptive Huber / trended-robust EB; rebuild native/."
            )
        rc = lib.quickmaffs_fit_tmt_cr2_f64_v2(
            Y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            px_ptr,
            int(G),
            int(N),
            int(F),
            float(c_huber_num),
            int(max_iter),
            float(tol),
            float(eb_small_n_threshold),
            int(n_threads),
            out_beta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_lfc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se_model.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_df.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_sig.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_n_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_n_plex.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_niter.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(eb_two_sided),
        )
    else:
        if use_hc2 or adaptive_huber or return_log_s2:
            raise RuntimeError(
                "Native library lacks quickmaffs_fit_tmt_cr2_f64_v3 required for HC2 / adaptive Huber / trended-robust EB; rebuild native/."
            )
        if eb_two_sided and eb_small_n_threshold > 0.0:
            raise RuntimeError("Native library lacks quickmaffs_fit_tmt_cr2_f64_v2 required for eb_mode='two_sided'; rebuild native/.")
        rc = lib.quickmaffs_fit_tmt_cr2_f64(
            Y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            px_ptr,
            int(G),
            int(N),
            int(F),
            float(c_huber_num),
            int(max_iter),
            float(tol),
            float(eb_small_n_threshold),
            int(n_threads),
            out_beta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_lfc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_se_model.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_df.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_sig.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_n_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_n_plex.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_niter.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_fit_tmt_cr2_f64 failed with status {rc}")

    out: dict[str, np.ndarray] = {
        "beta": out_beta,
        "lfc_log2": out_lfc,
        "se_log2": out_se,
        "se_model_log2": out_se_model,
        "t_stat": out_t,
        "df_eff": out_df,
        "p_raw": out_p,
        "sigma_robust": out_sig,
        "n_obs": out_n_obs,
        "n_plex_obs": out_n_plex,
        "valid_protein": out_valid.astype(bool),
        "converged": out_conv.astype(bool),
        "n_iter": out_niter.astype(np.int64),
        "n_plexes": np.array([P], dtype=np.int64),
    }
    if out_log_s2 is not None:
        out["log_s2"] = out_log_s2
    return out


def disp_q2_r2m_native(
    mu: np.ndarray,
    phi: np.ndarray,
    c_disp: float = 2.5,
    *,
    return_r2m: bool = True,
    n_threads: int = 0,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate exact adaptive-cutoff dispersion (q2[, r2m]) via OpenMP C++17 native kernel."""
    _validate_fit_params(n_threads=n_threads)
    if not np.isfinite(c_disp) or float(c_disp) <= 0.0:
        raise ValueError(f"c_disp must be finite and > 0, got {c_disp!r}.")
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_disp_q2_r2m_f64"):
        raise RuntimeError("quickmaffs_disp_q2_r2m_f64 not available in libquickmaffs_core.")
    mu_c = np.ascontiguousarray(mu, dtype=np.float64)
    if mu_c.ndim != 2:
        raise ValueError(f"mu must be 2D (G, N), got shape {mu_c.shape}.")
    G, N = mu_c.shape
    phi_arr = np.asarray(phi, dtype=np.float64)
    if phi_arr.ndim == 0:
        phi_c = np.full(G, float(phi_arr), dtype=np.float64)
    elif phi_arr.ndim == 1 and phi_arr.shape in ((G,), (1,)):
        phi_c = np.ascontiguousarray(np.broadcast_to(phi_arr, (G,)), dtype=np.float64)
    elif phi_arr.ndim == 2 and phi_arr.shape in ((G, 1), (1, 1)):
        phi_c = np.ascontiguousarray(np.broadcast_to(phi_arr.reshape(-1), (G,)), dtype=np.float64)
    else:
        raise ValueError(f"phi must have shape (), (1,), ({G},), (1, 1), or ({G}, 1); got {phi_arr.shape}.")

    out_q2 = np.empty((G, N), dtype=np.float64)
    if return_r2m:
        out_r2m = np.empty((G, N), dtype=np.float64)
        r2m_ptr = out_r2m.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    else:
        out_r2m = None
        r2m_ptr = ctypes.POINTER(ctypes.c_double)()

    if G > 0 and N > 0:
        rc = lib.quickmaffs_disp_q2_r2m_f64(
            mu_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(G),
            int(N),
            float(c_disp),
            int(n_threads),
            out_q2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            r2m_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_disp_q2_r2m_f64 failed with status {rc}")

    if return_r2m:
        return out_q2, out_r2m
    return out_q2


def diff_disp_solve_native(
    y: np.ndarray,
    mu: np.ndarray,
    hat_h: np.ndarray,
    eligible: np.ndarray,
    c_disp: float = 2.5,
    *,
    n_threads: int = 0,
) -> np.ndarray:
    """Solve exact per-gene Fisher-consistent studentized dispersion via OpenMP C++17 kernel."""
    _validate_fit_params(n_threads=n_threads)
    if not np.isfinite(c_disp) or float(c_disp) <= 0.0:
        raise ValueError(f"c_disp must be finite and > 0, got {c_disp!r}.")
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_diff_disp_solve_f64"):
        raise RuntimeError("quickmaffs_diff_disp_solve_f64 not available in libquickmaffs_core.")
    y_c = np.ascontiguousarray(y, dtype=np.float64)
    mu_c = np.ascontiguousarray(mu, dtype=np.float64)
    h_c = np.ascontiguousarray(hat_h, dtype=np.float64)
    elig_c = np.ascontiguousarray(np.asarray(eligible, dtype=bool).view(np.uint8).reshape(-1))
    if y_c.ndim != 2 or mu_c.shape != y_c.shape or h_c.shape != y_c.shape:
        raise ValueError("y, mu, and hat_h must be 2D arrays with identical shape (G, N).")
    G, N = y_c.shape
    if elig_c.shape != (G,):
        raise ValueError(f"eligible must have shape ({G},), got {elig_c.shape}.")

    out_phi = np.empty(G, dtype=np.float64)
    if G > 0:
        rc = lib.quickmaffs_diff_disp_solve_f64(
            y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            mu_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            h_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            elig_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(G),
            int(N),
            float(c_disp),
            int(n_threads),
            out_phi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_diff_disp_solve_f64 failed with status {rc}")
    return out_phi


def _splitmix64_np(keys: np.ndarray) -> np.ndarray:
    """Deterministic uint64 SplitMix64 hash matching C++ splitmix64_hash bit-for-bit."""
    with np.errstate(over="ignore"):
        x = np.asarray(keys, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def _wild_cluster_pvalues_python(
    z_2d: np.ndarray,
    *,
    n_boot: int,
    weight_type: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy null-imposed studentized score-space wild cluster bootstrap matching C++."""
    G, P = z_2d.shape
    p_out = np.empty(G, dtype=np.float64)
    t_out = np.empty(G, dtype=np.float64)
    if G == 0:
        return p_out, t_out

    is_rademacher = weight_type == "rademacher"
    inv_p = 1.0 / float(P)
    inv_bp1 = 1.0 / float(n_boot + 1)

    finite_row = np.all(np.isfinite(z_2d), axis=1)
    safe_z = np.where(np.isfinite(z_2d), z_2d, 0.0)
    max_abs = np.where(finite_row, np.max(np.abs(safe_z), axis=1), 0.0)
    all_equal = finite_row & np.all(safe_z == safe_z[:, :1], axis=1)
    safe_scale = np.where(max_abs > 0.0, max_abs, 1.0)
    z_s = np.where(finite_row[:, None], safe_z / safe_scale[:, None], 0.0)
    sum_z = np.sum(z_s, axis=1)
    sum_abs = np.sum(np.abs(z_s), axis=1)
    # Use exact math.fsum on near-cancelling rows so genuine tiny sums (e.g. 2^-49) are never discarded
    import math
    near_zero_sum = np.flatnonzero(finite_row & (max_abs > 0.0) & (np.abs(sum_z) <= 1e-12 * sum_abs))
    for r in near_zero_sum:
        sum_z[r] = math.fsum(z_s[r].tolist())
    sum_z2 = np.sum(z_s * z_s, axis=1)
    v_obs = np.where(all_equal, 0.0, np.sum((z_s - (sum_z * inv_p)[:, None]) ** 2, axis=1))

    is_nan = ~finite_row
    is_zero = finite_row & ((max_abs == 0.0) | (sum_z == 0.0))
    active_mask = finite_row & (~is_zero)

    p_out[is_nan] = np.nan
    t_out[is_nan] = np.nan
    p_out[is_zero] = 1.0
    t_out[is_zero] = 0.0

    active_idx = np.flatnonzero(active_mask)
    if active_idx.size == 0:
        return p_out, t_out

    z_a = z_s[active_idx]
    z2_a = None if is_rademacher else (z_a * z_a)
    q_a = sum_z2[active_idx][:, None]
    s2_a = (sum_z[active_idx] ** 2)[:, None]
    v_act = v_obs[active_idx]
    v_a = v_act[:, None]
    t_out[active_idx] = np.where(
        v_act == 0.0,
        np.copysign(np.inf, sum_z[active_idx]),
        sum_z[active_idx] / np.sqrt(np.where(v_act > 0.0, v_act, 1.0)),
    )

    webb_w = np.array(
        [-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)],
        dtype=np.float64,
    )
    webb_w2 = np.array([1.5, 1.0, 0.5, 0.5, 1.0, 1.5], dtype=np.float64)

    exceed = np.zeros(active_idx.size, dtype=np.int64)
    tile_b = max(64, min(n_boot, 2048))
    p_offs = np.arange(P, dtype=np.uint64)[None, :]
    seed_u64 = np.uint64(seed)
    p_u64 = np.uint64(P)

    for b0 in range(0, n_boot, tile_b):
        b_len = min(tile_b, n_boot - b0)
        b_ids = np.arange(b0, b0 + b_len, dtype=np.uint64)[:, None]
        with np.errstate(over="ignore"):
            keys = seed_u64 + b_ids * p_u64 + p_offs
        h = _splitmix64_np(keys)
        if is_rademacher:
            w = np.where((h & np.uint64(1)) != np.uint64(0), 1.0, -1.0)
            sb = z_a @ w.T
            qb = q_a
            sb2 = sb * sb
            vb = qb - sb2 * inv_p
            vb = np.where(vb <= 1e-30 * qb, 0.0, vb)
        else:
            idx = ((h >> np.uint64(32)) * np.uint64(6)) >> np.uint64(32)
            w = webb_w[idx]
            w2 = webb_w2[idx]
            sb = z_a @ w.T
            qb = z2_a @ w2.T
            sb2 = sb * sb
            vb = qb - sb2 * inv_p
            vb = np.where(vb <= 1e-30 * qb, 0.0, vb)
        lhs = sb2 * v_a
        rhs = vb * s2_a
        sc = np.maximum(np.maximum(lhs, rhs), qb * s2_a)
        near_tie = np.abs(lhs - rhs) <= 1e-10 * sc
        hit = (~near_tie) & (sb != 0.0) & (lhs >= rhs)
        if np.any(near_tie):
            from decimal import Decimal, localcontext
            from fractions import Fraction

            r_i, c_i = np.nonzero(near_tie)
            w_sel = w[c_i]
            all_w_eq = np.all(w_sel == w_sel[:, :1], axis=1) & (w_sel[:, 0] != 0.0)
            exact_hit = all_w_eq.copy()
            rem = np.flatnonzero(~all_w_eq)
            if rem.size > 0:
                if is_rademacher:
                    # Exact rational arithmetic for Rademacher near-ties (zero rounding error)
                    row_cache: dict[int, tuple[list[Fraction], Fraction, Fraction]] = {}
                    for k_idx in rem:
                        rk = int(r_i[k_idx])
                        ck = int(c_i[k_idx])
                        entry = row_cache.get(rk)
                        if entry is None:
                            zf = [Fraction.from_float(float(v)) for v in z_a[rk]]
                            s_o = sum(zf, Fraction(0))
                            s2_o = s_o * s_o
                            pv_o = Fraction(0)
                            if v_act[rk] != 0.0:
                                for p_idx in range(P):
                                    for q_idx in range(p_idx + 1, P):
                                        d = zf[p_idx] - zf[q_idx]
                                        pv_o += d * d
                            entry = (zf, s2_o, pv_o)
                            row_cache[rk] = entry
                        zf, s2_o, pv_o = entry
                        wk = w[ck]
                        u = [zf[p_idx] if wk[p_idx] > 0.0 else -zf[p_idx] for p_idx in range(P)]
                        sb_f = sum(u, Fraction(0))
                        if sb_f == 0:
                            exact_hit[k_idx] = False
                        elif pv_o == 0:
                            exact_hit[k_idx] = all(x == u[0] for x in u)
                        else:
                            pv_b = Fraction(0)
                            for p_idx in range(P):
                                for q_idx in range(p_idx + 1, P):
                                    d = u[p_idx] - u[q_idx]
                                    pv_b += d * d
                            exact_hit[k_idx] = (sb_f * sb_f) * pv_o >= pv_b * s2_o
                else:
                    # 34-digit Decimal arithmetic for Webb-6 near-ties (exceeds 80-bit long double)
                    with localcontext() as ctx:
                        ctx.prec = 34
                        tol_d = Decimal("1") - Decimal("1e-16")
                        row_cache_d: dict[int, tuple[list[Decimal], Decimal, Decimal]] = {}
                        for k_idx in rem:
                            rk = int(r_i[k_idx])
                            ck = int(c_i[k_idx])
                            entry_d = row_cache_d.get(rk)
                            if entry_d is None:
                                zd = [Decimal(float(v)) for v in z_a[rk]]
                                s_o = sum(zd, Decimal(0))
                                s2_o = s_o * s_o
                                pv_o = Decimal(0)
                                if v_act[rk] != 0.0:
                                    for p_idx in range(P):
                                        for q_idx in range(p_idx + 1, P):
                                            d = zd[p_idx] - zd[q_idx]
                                            pv_o += d * d
                                entry_d = (zd, s2_o, pv_o)
                                row_cache_d[rk] = entry_d
                            zd, s2_o, pv_o = entry_d
                            wk = w[ck]
                            u_d = [zd[p_idx] * Decimal(float(wk[p_idx])) for p_idx in range(P)]
                            sb_d = sum(u_d, Decimal(0))
                            if sb_d == 0:
                                exact_hit[k_idx] = False
                            elif pv_o == 0:
                                exact_hit[k_idx] = all(x == u_d[0] for x in u_d)
                            else:
                                pv_b = Decimal(0)
                                for p_idx in range(P):
                                    for q_idx in range(p_idx + 1, P):
                                        d = u_d[p_idx] - u_d[q_idx]
                                        pv_b += d * d
                                exact_hit[k_idx] = (sb_d * sb_d) * pv_o >= pv_b * s2_o * tol_d
            hit[r_i, c_i] = exact_hit
        exceed += np.sum(hit, axis=1, dtype=np.int64)

    p_out[active_idx] = (1.0 + exceed.astype(np.float64)) * inv_bp1
    return p_out, t_out


def wild_cluster_pvalues(
    cluster_scores: np.ndarray,
    *,
    n_boot: int = 2000,
    weight_type: str = "webb6",
    seed: int = 0,
    n_threads: int = 0,
    backend: str = "auto",
    return_t_obs: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Fast null-imposed score-space studentized wild cluster bootstrap (Webb-6 / Rademacher).

    Parameters
    ----------
    cluster_scores : ndarray of shape (G, P) or (P,)
        Per-gene CR2-adjusted cluster score vectors across ``P >= 2`` clusters.
    n_boot : int, default 2000
        Number of bootstrap replications ``B``.
    weight_type : {"webb6", "rademacher"}, default "webb6"
        Wild bootstrap weight distribution (Webb 2023 6-point recommended for small ``P``).
    seed : int, default 0
        Deterministic unsigned 64-bit seed (thread-count-invariant and reproducible).
    n_threads : int, default 0
        OpenMP thread count (0 uses default max threads).
    backend : {"auto", "native", "python"}, default "auto"
        Execution backend.
    return_t_obs : bool, default False
        If True, return ``(p_values, t_obs)``; otherwise return ``p_values``.
    """
    _validate_fit_params(n_threads=n_threads)
    if (
        isinstance(n_boot, (bool, np.bool_))
        or not isinstance(n_boot, (int, np.integer))
        or int(n_boot) < 1
        or int(n_boot) >= (1 << 63)
    ):
        raise ValueError(f"n_boot must be an integer in [1, 2^63 - 1], got {n_boot!r}.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or int(seed) < 0 or int(seed) >= (1 << 64):
        raise ValueError(f"seed must be an integer in [0, 2^64 - 1], got {seed!r}.")
    if weight_type not in ("webb6", "rademacher"):
        raise ValueError(f"weight_type must be 'webb6' or 'rademacher', got {weight_type!r}.")
    if backend not in ("auto", "native", "python"):
        raise ValueError(f"backend must be 'auto', 'native', or 'python', got {backend!r}.")

    z_arr = np.asarray(cluster_scores, dtype=np.float64)
    if z_arr.ndim not in (1, 2):
        raise ValueError(f"cluster_scores must be 1D (P,) or 2D (G, P), got shape {z_arr.shape}.")
    orig_shape = z_arr.shape
    z_2d = np.ascontiguousarray(z_arr.reshape(1, -1) if z_arr.ndim == 1 else z_arr, dtype=np.float64)
    G, P = z_2d.shape
    if P < 2:
        raise ValueError(f"cluster_scores must have at least P >= 2 clusters, got P={P}.")

    use_native = backend == "native" or (backend == "auto" and has_core_symbol("quickmaffs_wild_cluster_boot_f64"))
    if use_native:
        lib = _load_lib()
        if lib is None or not hasattr(lib, "quickmaffs_wild_cluster_boot_f64"):
            raise RuntimeError("quickmaffs_wild_cluster_boot_f64 not available in libquickmaffs_core.")
        p_out = np.empty(G, dtype=np.float64)
        t_out = np.empty(G, dtype=np.float64) if return_t_obs else None
        t_ptr = t_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if t_out is not None else ctypes.POINTER(ctypes.c_double)()
        if G > 0:
            rc = lib.quickmaffs_wild_cluster_boot_f64(
                z_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                int(G),
                int(P),
                int(n_boot),
                0 if weight_type == "webb6" else 1,
                int(seed),
                int(n_threads),
                p_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                t_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"quickmaffs_wild_cluster_boot_f64 failed with status {rc}")
    else:
        p_out, t_out = _wild_cluster_pvalues_python(
            z_2d, n_boot=int(n_boot), weight_type=weight_type, seed=int(seed)
        )

    out_shape = orig_shape[:-1]
    p_res = p_out.reshape(out_shape)
    if return_t_obs:
        return p_res, t_out.reshape(out_shape)
    return p_res


def _as_aligned_f64(arr: object) -> np.ndarray:
    """Return a C-contiguous, 8-byte-aligned float64 array safe for direct C++ double* dereference."""
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not out.flags.aligned:
        out = out.copy()
    return out


def ql_profile_native(
    y: np.ndarray,
    q_full: np.ndarray,
    q_null: np.ndarray | None,
    log_offset: np.ndarray,
    phi: np.ndarray,
    boundary_mask: np.ndarray,
    is_contrast_sep: np.ndarray,
    df_resid: np.ndarray,
    *,
    max_iter: int = 80,
    tol: float = 1e-8,
    n_threads: int = 0,
) -> dict[str, np.ndarray]:
    """Run OpenMP C++17 nested NB profile deviance & profile-HC2 kernel (`quickmaffs_ql_profile_f64`)."""
    _validate_fit_params(max_iter=max_iter, n_threads=n_threads)
    if int(max_iter) < 1 or int(max_iter) > 2147483647:
        raise ValueError(f"max_iter must be in [1, 2147483647], got {max_iter!r}.")
    if int(n_threads) > 2147483647:
        raise ValueError(f"n_threads must be <= 2147483647, got {n_threads!r}.")
    if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, (int, float, np.integer, np.floating)):
        raise ValueError(f"tol must be a positive finite float, got {tol!r}.")
    tol_f = float(tol)
    if not np.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tol must be a positive finite float, got {tol!r}.")

    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_ql_profile_f64"):
        raise RuntimeError("quickmaffs_ql_profile_f64 not available in libquickmaffs_core.")

    y_c = _as_aligned_f64(y)
    if y_c.ndim != 2:
        raise ValueError(f"y must be 2D (G, N), got shape {y_c.shape}.")
    G, N = y_c.shape
    if N == 0:
        raise ValueError("y must have at least one sample (N > 0).")
    if not np.all(np.isfinite(y_c)) or np.any(y_c < 0.0):
        raise ValueError("y must contain finite, nonnegative counts.")

    qf_c = _as_aligned_f64(q_full)
    if qf_c.ndim != 2 or qf_c.shape[0] != N or qf_c.shape[1] == 0 or qf_c.shape[1] > N:
        raise ValueError(f"q_full must have shape ({N}, F) with 1 <= F <= {N}, got {qf_c.shape}.")
    if not np.all(np.isfinite(qf_c)):
        raise ValueError("q_full must contain only finite values.")
    F = qf_c.shape[1]

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    if F > 1:
        if q_null is None:
            raise ValueError(f"q_null is required when F={F} > 1.")
        qn_c = _as_aligned_f64(q_null)
        if qn_c.shape != (N, F - 1):
            raise ValueError(f"q_null must have shape ({N}, {F - 1}), got {qn_c.shape}.")
        if not np.all(np.isfinite(qn_c)):
            raise ValueError("q_null must contain only finite values.")
        if float(np.max(np.abs(qn_c - qf_c[:, :-1]))) > 1e-10:
            raise ValueError("q_null must match the leading F - 1 columns of q_full.")
        qn_ptr = qn_c.ctypes.data_as(c_f64_p)
    else:
        if q_null is not None:
            qn_arr = np.asarray(q_null)
            if qn_arr.shape != (N, 0):
                raise ValueError(f"q_null must have shape ({N}, 0) or be None when F=1, got {qn_arr.shape}.")
        qn_c = None
        qn_ptr = c_f64_p()

    off_arr = _as_aligned_f64(log_offset)
    if off_arr.ndim == 1:
        if off_arr.shape != (N,):
            raise ValueError(f"1D log_offset must have shape ({N},), got {off_arr.shape}.")
        off_c = off_arr
        off_2d = 0
    elif off_arr.ndim == 2:
        if off_arr.shape != (G, N):
            raise ValueError(f"2D log_offset must have shape ({G}, {N}), got {off_arr.shape}.")
        off_c = off_arr
        off_2d = 1
    else:
        raise ValueError(f"log_offset must be 1D or 2D, got ndim={off_arr.ndim}.")
    if not np.all(np.isfinite(off_c)):
        raise ValueError("log_offset must contain only finite values.")

    phi_arr = _as_aligned_f64(phi)
    if phi_arr.ndim == 1:
        if phi_arr.shape != (G,):
            raise ValueError(f"1D phi must have shape ({G},), got {phi_arr.shape}.")
        phi_c = phi_arr
        phi_2d = 0
    elif phi_arr.ndim == 2 and phi_arr.shape == (G, 1):
        phi_c = _as_aligned_f64(phi_arr[:, 0])
        phi_2d = 0
    elif phi_arr.ndim == 2 and phi_arr.shape == (G, N):
        phi_c = phi_arr
        phi_2d = 1
    else:
        raise ValueError(
            f"phi must have shape ({G},), ({G}, 1), or ({G}, {N}), got {phi_arr.shape}."
        )
    if not np.all(np.isfinite(phi_c)) or np.any(phi_c < 0.0):
        raise ValueError("phi must contain finite, nonnegative dispersion values.")

    bmask_c = np.ascontiguousarray(np.asarray(boundary_mask, dtype=bool).view(np.uint8))
    if bmask_c.shape != (G, N):
        raise ValueError(f"boundary_mask must have shape ({G}, {N}), got {bmask_c.shape}.")
    csep_c = np.ascontiguousarray(np.asarray(is_contrast_sep, dtype=bool).view(np.uint8))
    if csep_c.shape != (G,):
        raise ValueError(f"is_contrast_sep must have shape ({G},), got {csep_c.shape}.")
    df_c = _as_aligned_f64(df_resid)
    if df_c.shape != (G,):
        raise ValueError(f"df_resid must have shape ({G},), got {df_c.shape}.")
    if not np.all(np.isfinite(df_c)) or np.any(df_c < 0.0):
        raise ValueError("df_resid must contain finite, nonnegative degrees of freedom.")

    out_delta_dev = np.empty(G, dtype=np.float64)
    out_dev_full = np.empty(G, dtype=np.float64)
    out_s2_pearson = np.empty(G, dtype=np.float64)
    out_mean_mu = np.empty(G, dtype=np.float64)
    out_lfc_mle = np.empty(G, dtype=np.float64)
    out_r_hc2 = np.empty(G, dtype=np.float64)
    out_v_model = np.empty(G, dtype=np.float64)
    out_df_hc2 = np.empty(G, dtype=np.float64)
    out_conv = np.empty(G, dtype=np.uint8)

    if G > 0:
        rc = lib.quickmaffs_ql_profile_f64(
            y_c.ctypes.data_as(c_f64_p),
            qf_c.ctypes.data_as(c_f64_p),
            qn_ptr,
            off_c.ctypes.data_as(c_f64_p),
            phi_c.ctypes.data_as(c_f64_p),
            bmask_c.ctypes.data_as(c_u8_p),
            csep_c.ctypes.data_as(c_u8_p),
            df_c.ctypes.data_as(c_f64_p),
            int(G),
            int(N),
            int(F),
            int(off_2d),
            int(phi_2d),
            int(max_iter),
            tol_f,
            int(n_threads),
            out_delta_dev.ctypes.data_as(c_f64_p),
            out_dev_full.ctypes.data_as(c_f64_p),
            out_s2_pearson.ctypes.data_as(c_f64_p),
            out_mean_mu.ctypes.data_as(c_f64_p),
            out_lfc_mle.ctypes.data_as(c_f64_p),
            out_r_hc2.ctypes.data_as(c_f64_p),
            out_v_model.ctypes.data_as(c_f64_p),
            out_df_hc2.ctypes.data_as(c_f64_p),
            out_conv.ctypes.data_as(c_u8_p),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_ql_profile_f64 failed with status {rc}")

    return {
        "delta_dev": out_delta_dev,
        "dev_full": out_dev_full,
        "s2_pearson": out_s2_pearson,
        "mean_mu": out_mean_mu,
        "lfc_mle": out_lfc_mle,
        "r_hc2_prof": out_r_hc2,
        "v_model_prof": out_v_model,
        "df_hc2_prof": out_df_hc2,
        "converged": out_conv.astype(bool),
    }


def ql_profile_v2_native(
    y: np.ndarray,
    q_full: np.ndarray,
    q_null: np.ndarray | None,
    log_offset: np.ndarray,
    phi: np.ndarray,
    boundary_mask: np.ndarray,
    is_contrast_sep: np.ndarray,
    df_resid: np.ndarray,
    *,
    max_iter: int = 80,
    tol: float = 1e-8,
    n_threads: int = 0,
) -> dict[str, np.ndarray]:
    """Run OpenMP C++17 QL-HC2 v2 profile deviance, null-weighted df_quasi, and active expected count kernel."""
    _validate_fit_params(max_iter=max_iter, n_threads=n_threads)
    if int(max_iter) < 1 or int(max_iter) > 2147483647:
        raise ValueError(f"max_iter must be in [1, 2147483647], got {max_iter!r}.")
    if int(n_threads) > 2147483647:
        raise ValueError(f"n_threads must be <= 2147483647, got {n_threads!r}.")
    if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, (int, float, np.integer, np.floating)):
        raise ValueError(f"tol must be a positive finite float, got {tol!r}.")
    tol_f = float(tol)
    if not np.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tol must be a positive finite float, got {tol!r}.")

    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_ql_profile_v2_f64"):
        raise RuntimeError("quickmaffs_ql_profile_v2_f64 not available in libquickmaffs_core.")

    y_c = _as_aligned_f64(y)
    if y_c.ndim != 2:
        raise ValueError(f"y must be 2D (G, N), got shape {y_c.shape}.")
    G, N = y_c.shape
    if N == 0:
        raise ValueError("y must have at least one sample (N > 0).")
    if not np.all(np.isfinite(y_c)) or np.any(y_c < 0.0):
        raise ValueError("y must contain finite, nonnegative counts.")

    qf_c = _as_aligned_f64(q_full)
    if qf_c.ndim != 2 or qf_c.shape[0] != N or qf_c.shape[1] == 0 or qf_c.shape[1] > N:
        raise ValueError(f"q_full must have shape ({N}, F) with 1 <= F <= {N}, got {qf_c.shape}.")
    if not np.all(np.isfinite(qf_c)):
        raise ValueError("q_full must contain only finite values.")
    F = qf_c.shape[1]

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    if F > 1:
        if q_null is None:
            raise ValueError(f"q_null is required when F={F} > 1.")
        qn_c = _as_aligned_f64(q_null)
        if qn_c.shape != (N, F - 1):
            raise ValueError(f"q_null must have shape ({N}, {F - 1}), got {qn_c.shape}.")
        if not np.all(np.isfinite(qn_c)):
            raise ValueError("q_null must contain only finite values.")
        if float(np.max(np.abs(qn_c - qf_c[:, :-1]))) > 1e-10:
            raise ValueError("q_null must match the leading F - 1 columns of q_full.")
        qn_ptr = qn_c.ctypes.data_as(c_f64_p)
    else:
        if q_null is not None:
            qn_arr = np.asarray(q_null)
            if qn_arr.shape != (N, 0):
                raise ValueError(f"q_null must have shape ({N}, 0) or be None when F=1, got {qn_arr.shape}.")
        qn_c = None
        qn_ptr = c_f64_p()

    off_arr = _as_aligned_f64(log_offset)
    if off_arr.ndim == 1:
        if off_arr.shape != (N,):
            raise ValueError(f"1D log_offset must have shape ({N},), got {off_arr.shape}.")
        off_c = off_arr
        off_2d = 0
    elif off_arr.ndim == 2:
        if off_arr.shape != (G, N):
            raise ValueError(f"2D log_offset must have shape ({G}, {N}), got {off_arr.shape}.")
        off_c = off_arr
        off_2d = 1
    else:
        raise ValueError(f"log_offset must be 1D or 2D, got ndim={off_arr.ndim}.")
    if not np.all(np.isfinite(off_c)):
        raise ValueError("log_offset must contain only finite values.")

    phi_arr = _as_aligned_f64(phi)
    if phi_arr.ndim == 1:
        if phi_arr.shape != (G,):
            raise ValueError(f"1D phi must have shape ({G},), got {phi_arr.shape}.")
        phi_c = phi_arr
        phi_2d = 0
    elif phi_arr.ndim == 2 and phi_arr.shape == (G, 1):
        phi_c = _as_aligned_f64(phi_arr[:, 0])
        phi_2d = 0
    elif phi_arr.ndim == 2 and phi_arr.shape == (G, N):
        phi_c = phi_arr
        phi_2d = 1
    else:
        raise ValueError(
            f"phi must have shape ({G},), ({G}, 1), or ({G}, {N}), got {phi_arr.shape}."
        )
    if not np.all(np.isfinite(phi_c)) or np.any(phi_c < 0.0):
        raise ValueError("phi must contain finite, nonnegative dispersion values.")

    bmask_c = np.ascontiguousarray(np.asarray(boundary_mask, dtype=bool).view(np.uint8))
    if bmask_c.shape != (G, N):
        raise ValueError(f"boundary_mask must have shape ({G}, {N}), got {bmask_c.shape}.")
    csep_c = np.ascontiguousarray(np.asarray(is_contrast_sep, dtype=bool).view(np.uint8))
    if csep_c.shape != (G,):
        raise ValueError(f"is_contrast_sep must have shape ({G},), got {csep_c.shape}.")
    df_c = _as_aligned_f64(df_resid)
    if df_c.shape != (G,):
        raise ValueError(f"df_resid must have shape ({G},), got {df_c.shape}.")
    if not np.all(np.isfinite(df_c)) or np.any(df_c < 0.0):
        raise ValueError("df_resid must contain finite, nonnegative degrees of freedom.")

    out_delta_dev = np.empty(G, dtype=np.float64)
    out_dev_full = np.empty(G, dtype=np.float64)
    out_s2_pearson = np.empty(G, dtype=np.float64)
    out_mean_mu = np.empty(G, dtype=np.float64)
    out_lfc_mle = np.empty(G, dtype=np.float64)
    out_r_hc2 = np.empty(G, dtype=np.float64)
    out_v_model = np.empty(G, dtype=np.float64)
    out_df_hc2 = np.empty(G, dtype=np.float64)
    out_df_hc2_null = np.empty(G, dtype=np.float64)
    out_sum_mu_info = np.empty(G, dtype=np.float64)
    out_conv = np.empty(G, dtype=np.uint8)

    if G > 0:
        rc = lib.quickmaffs_ql_profile_v2_f64(
            y_c.ctypes.data_as(c_f64_p),
            qf_c.ctypes.data_as(c_f64_p),
            qn_ptr,
            off_c.ctypes.data_as(c_f64_p),
            phi_c.ctypes.data_as(c_f64_p),
            bmask_c.ctypes.data_as(c_u8_p),
            csep_c.ctypes.data_as(c_u8_p),
            df_c.ctypes.data_as(c_f64_p),
            int(G),
            int(N),
            int(F),
            int(off_2d),
            int(phi_2d),
            int(max_iter),
            tol_f,
            int(n_threads),
            out_delta_dev.ctypes.data_as(c_f64_p),
            out_dev_full.ctypes.data_as(c_f64_p),
            out_s2_pearson.ctypes.data_as(c_f64_p),
            out_mean_mu.ctypes.data_as(c_f64_p),
            out_lfc_mle.ctypes.data_as(c_f64_p),
            out_r_hc2.ctypes.data_as(c_f64_p),
            out_v_model.ctypes.data_as(c_f64_p),
            out_df_hc2.ctypes.data_as(c_f64_p),
            out_df_hc2_null.ctypes.data_as(c_f64_p),
            out_sum_mu_info.ctypes.data_as(c_f64_p),
            out_conv.ctypes.data_as(c_u8_p),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_ql_profile_v2_f64 failed with status {rc}")

    return {
        "delta_dev": out_delta_dev,
        "dev_full": out_dev_full,
        "s2_pearson": out_s2_pearson,
        "mean_mu": out_mean_mu,
        "lfc_mle": out_lfc_mle,
        "r_hc2_prof": out_r_hc2,
        "v_model_prof": out_v_model,
        "df_hc2_prof": out_df_hc2,
        "df_hc2_null": out_df_hc2_null,
        "sum_mu_info": out_sum_mu_info,
        "converged": out_conv.astype(bool),
    }


def f_sf_native(
    f_stat: np.ndarray | float,
    df1: np.ndarray | float,
    df2: np.ndarray | float,
    n_threads: int = 0,
) -> np.ndarray:
    """Exact F-distribution survival function P(F_{df1, df2} >= f_stat) via OpenMP C-ABI."""
    _validate_fit_params(n_threads=n_threads)
    if int(n_threads) > 2147483647:
        raise ValueError(f"n_threads must be <= 2147483647, got {n_threads!r}.")
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_f_sf_f64"):
        raise RuntimeError("quickmaffs_f_sf_f64 not available in libquickmaffs_core.")

    f_arr = np.asarray(f_stat, dtype=np.float64)
    d1_arr = np.asarray(df1, dtype=np.float64)
    d2_arr = np.asarray(df2, dtype=np.float64)
    orig_shape = np.broadcast_shapes(f_arr.shape, d1_arr.shape, d2_arr.shape)
    f_c = _as_aligned_f64(np.broadcast_to(f_arr, orig_shape).ravel())
    d1_c = _as_aligned_f64(np.broadcast_to(d1_arr, orig_shape).ravel())
    d2_c = _as_aligned_f64(np.broadcast_to(d2_arr, orig_shape).ravel())
    n = f_c.size

    out_p = np.empty(n, dtype=np.float64)
    if n > 0:
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        rc = lib.quickmaffs_f_sf_f64(
            int(n),
            f_c.ctypes.data_as(c_f64_p),
            d1_c.ctypes.data_as(c_f64_p),
            d2_c.ctypes.data_as(c_f64_p),
            out_p.ctypes.data_as(c_f64_p),
            int(n_threads),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_f_sf_f64 failed with status {rc}")
    return out_p.reshape(orig_shape)


def _as_aligned_i64(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.int64)
    if not a.flags.aligned:
        a = a.copy(order="C")
    return a


def precursor_huber_native(
    y: np.ndarray,
    prot_offsets: np.ndarray,
    row_order: np.ndarray,
    *,
    c_huber: float = 1.345,
    max_iter: int = 20,
    tol: float = 1e-6,
    compute_cov_meas: bool = False,
    n_threads: int = 0,
) -> dict[str, np.ndarray | bool]:
    """Run OpenMP C++17 precursor Huber additive summarizer & measurement covariance kernel."""
    _validate_fit_params(max_iter=max_iter, n_threads=n_threads)
    if int(max_iter) < 1 or int(max_iter) > 2147483647:
        raise ValueError(f"max_iter must be in [1, 2147483647], got {max_iter!r}.")
    if int(n_threads) > 2147483647:
        raise ValueError(f"n_threads must be <= 2147483647, got {n_threads!r}.")
    c_val = float(c_huber)
    if np.isnan(c_val) or c_val <= 0.0:
        raise ValueError(f"c_huber must be > 0 or inf, got {c_huber!r}.")
    tol_f = float(tol)
    if not np.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}.")

    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_precursor_huber_f64"):
        raise RuntimeError("quickmaffs_precursor_huber_f64 not available in libquickmaffs_core.")

    y_c = _as_aligned_f64(y)
    if y_c.ndim != 2:
        raise ValueError(f"y must be 2D (P, N), got shape {y_c.shape}.")
    P, N = y_c.shape

    off_c = _as_aligned_i64(prot_offsets)
    if off_c.ndim != 1 or off_c.size < 1:
        raise ValueError(f"prot_offsets must be 1D with length >= 1, got shape {off_c.shape}.")
    G = int(off_c.size - 1)

    ord_c = _as_aligned_i64(row_order)
    if ord_c.ndim != 1 or ord_c.size < int(off_c[-1]):
        raise ValueError(f"row_order length ({ord_c.size}) too small for prot_offsets[-1]={int(off_c[-1])}.")

    out_mu = np.full((G, N), np.nan, dtype=np.float64)
    out_tau2 = np.full(G, np.nan, dtype=np.float64)
    out_df_pep = np.zeros(G, dtype=np.float64)
    out_n_pep_used = np.zeros(G, dtype=np.int64)
    out_n_disconn = np.zeros(G, dtype=np.int64)

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)

    cov_is_full = False
    if compute_cov_meas:
        if N <= 256:
            cov_mode = 1
            cov_is_full = True
            out_cov = np.zeros((G, N, N), dtype=np.float64)
        else:
            cov_mode = 2
            cov_is_full = False
            out_cov = np.zeros((G, N), dtype=np.float64)
        cov_ptr = out_cov.ctypes.data_as(c_f64_p) if (G > 0 and N > 0) else c_f64_p()
    else:
        cov_mode = 0
        out_cov = None
        cov_ptr = c_f64_p()

    if G > 0:
        y_ptr = y_c.ctypes.data_as(c_f64_p) if (P > 0 and N > 0) else c_f64_p()
        ord_ptr = ord_c.ctypes.data_as(c_i64_p) if ord_c.size > 0 else c_i64_p()
        mu_ptr = out_mu.ctypes.data_as(c_f64_p) if N > 0 else c_f64_p()
        rc = lib.quickmaffs_precursor_huber_f64(
            y_ptr,
            off_c.ctypes.data_as(c_i64_p),
            ord_ptr,
            int(P),
            int(G),
            int(N),
            c_val,
            int(max_iter),
            tol_f,
            int(cov_mode),
            int(n_threads),
            mu_ptr,
            out_tau2.ctypes.data_as(c_f64_p),
            out_df_pep.ctypes.data_as(c_f64_p),
            cov_ptr,
            out_n_pep_used.ctypes.data_as(c_i64_p),
            out_n_disconn.ctypes.data_as(c_i64_p),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_precursor_huber_f64 failed with status {rc}")

    res: dict[str, np.ndarray | bool] = {
        "log2_abundance": out_mu,
        "tau2": out_tau2,
        "df_pep": out_df_pep,
        "n_peptides_used": out_n_pep_used,
        "n_disconnected_runs_masked": out_n_disconn,
    }
    if compute_cov_meas and out_cov is not None:
        res["cov_meas"] = out_cov
        res["cov_meas_is_full"] = cov_is_full
    return res


def precursor_lmm_tobit_native(
    y: np.ndarray,
    prot_offsets: np.ndarray,
    row_order: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    c_huber: float = 1.345,
    max_iter: int = 25,
    tol: float = 1e-6,
    compute_cov_meas: bool = True,
    n_threads: int = 0,
) -> dict[str, np.ndarray | bool]:
    """Run OpenMP C++17 1-stage precursor Huber-Tobit LMM kernel (`quickmaffs_precursor_lmm_tobit_f64`)."""
    _validate_fit_params(max_iter=max_iter, n_threads=n_threads)
    if int(max_iter) < 1 or int(max_iter) > 2147483647:
        raise ValueError(f"max_iter must be in [1, 2147483647], got {max_iter!r}.")
    if int(n_threads) > 2147483647:
        raise ValueError(f"n_threads must be <= 2147483647, got {n_threads!r}.")
    c_val = float(c_huber)
    if np.isnan(c_val) or c_val <= 0.0:
        raise ValueError(f"c_huber must be > 0 or inf, got {c_huber!r}.")
    tol_f = float(tol)
    if not np.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}.")

    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_precursor_lmm_tobit_f64"):
        raise RuntimeError("quickmaffs_precursor_lmm_tobit_f64 not available in libquickmaffs_core.")

    y_c = _as_aligned_f64(y)
    if y_c.ndim != 2:
        raise ValueError(f"y must be 2D (P, N), got shape {y_c.shape}.")
    P, N = y_c.shape

    x_c = _as_aligned_f64(X)
    if x_c.ndim != 2 or x_c.shape[0] != N:
        raise ValueError(f"X must be 2D ({N}, F), got shape {x_c.shape}.")
    F = int(x_c.shape[1])

    con_c = _as_aligned_f64(np.asarray(contrast, dtype=np.float64).reshape(-1))
    if con_c.shape != (F,):
        raise ValueError(f"contrast must have shape ({F},), got {con_c.shape}.")

    off_c = _as_aligned_i64(prot_offsets)
    if off_c.ndim != 1 or off_c.size < 1:
        raise ValueError(f"prot_offsets must be 1D with length >= 1, got shape {off_c.shape}.")
    G = int(off_c.size - 1)

    ord_c = _as_aligned_i64(row_order)
    if ord_c.ndim != 1 or ord_c.size < int(off_c[-1]):
        raise ValueError(f"row_order length ({ord_c.size}) too small for prot_offsets[-1]={int(off_c[-1])}.")

    out_mu = np.full((G, N), np.nan, dtype=np.float64)
    out_mu_blup = np.full((G, N), np.nan, dtype=np.float64)
    out_lfc_lmm = np.full(G, np.nan, dtype=np.float64)
    out_se_lmm_model = np.full(G, np.nan, dtype=np.float64)
    out_run_resid = np.full((G, N), np.nan, dtype=np.float64)
    out_sigma2_run = np.full(G, np.nan, dtype=np.float64)
    out_sigma2_pep = np.full(G, np.nan, dtype=np.float64)
    out_df_pep = np.zeros(G, dtype=np.float64)
    out_df_run = np.zeros(G, dtype=np.float64)
    out_k_eff = np.full(G, np.nan, dtype=np.float64)
    out_n_pep_used = np.zeros(G, dtype=np.int64)
    out_n_disconn = np.zeros(G, dtype=np.int64)

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)

    cov_is_full = False
    if compute_cov_meas:
        if N <= 256:
            cov_mode = 1
            cov_is_full = True
            out_cov = np.zeros((G, N, N), dtype=np.float64)
        else:
            cov_mode = 2
            cov_is_full = False
            out_cov = np.zeros((G, N), dtype=np.float64)
        cov_ptr = out_cov.ctypes.data_as(c_f64_p) if (G > 0 and N > 0) else c_f64_p()
    else:
        cov_mode = 0
        out_cov = None
        cov_ptr = c_f64_p()

    if G > 0:
        y_ptr = y_c.ctypes.data_as(c_f64_p) if (P > 0 and N > 0) else c_f64_p()
        ord_ptr = ord_c.ctypes.data_as(c_i64_p) if ord_c.size > 0 else c_i64_p()
        x_ptr = x_c.ctypes.data_as(c_f64_p) if (N > 0 and F > 0) else c_f64_p()
        con_ptr = con_c.ctypes.data_as(c_f64_p) if F > 0 else c_f64_p()
        mu_ptr = out_mu.ctypes.data_as(c_f64_p) if N > 0 else c_f64_p()
        blup_ptr = out_mu_blup.ctypes.data_as(c_f64_p) if N > 0 else c_f64_p()
        rres_ptr = out_run_resid.ctypes.data_as(c_f64_p) if N > 0 else c_f64_p()
        rc = lib.quickmaffs_precursor_lmm_tobit_f64(
            y_ptr,
            off_c.ctypes.data_as(c_i64_p),
            ord_ptr,
            x_ptr,
            con_ptr,
            int(P),
            int(G),
            int(N),
            int(F),
            c_val,
            int(max_iter),
            tol_f,
            int(cov_mode),
            int(n_threads),
            mu_ptr,
            blup_ptr,
            out_lfc_lmm.ctypes.data_as(c_f64_p),
            out_se_lmm_model.ctypes.data_as(c_f64_p),
            rres_ptr,
            out_sigma2_run.ctypes.data_as(c_f64_p),
            out_sigma2_pep.ctypes.data_as(c_f64_p),
            out_df_pep.ctypes.data_as(c_f64_p),
            out_df_run.ctypes.data_as(c_f64_p),
            out_k_eff.ctypes.data_as(c_f64_p),
            cov_ptr,
            out_n_pep_used.ctypes.data_as(c_i64_p),
            out_n_disconn.ctypes.data_as(c_i64_p),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_precursor_lmm_tobit_f64 failed with status {rc}")

    res: dict[str, np.ndarray | bool] = {
        "log2_abundance": out_mu,
        "log2_abundance_blup": out_mu_blup,
        "lfc_lmm": out_lfc_lmm,
        "se_lmm_model": out_se_lmm_model,
        "run_resid": out_run_resid,
        "sigma2_run": out_sigma2_run,
        "sigma2_pep": out_sigma2_pep,
        "df_pep": out_df_pep,
        "df_run": out_df_run,
        "k_eff": out_k_eff,
        "n_peptides_used": out_n_pep_used,
        "n_disconnected_runs_masked": out_n_disconn,
    }
    if compute_cov_meas and out_cov is not None:
        res["cov_meas"] = out_cov
        res["cov_meas_is_full"] = cov_is_full
    return res


def tobit_em_1d_batch_native(
    y_obs_list: list[np.ndarray],
    lod_miss_list: list[np.ndarray],
    sigmas: np.ndarray,
    log_p_mcar: float,
    log_1m_p_mcar: float,
    *,
    extra_starts_list: list[np.ndarray] | None = None,
    max_iter: int = 40,
    tol: float = 1e-6,
    n_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run OpenMP C++17 batch 1D Mixture MNAR+MCAR Tobit EM (`quickmaffs_tobit_em_1d_batch_f64`)."""
    n_tasks = len(y_obs_list)
    if len(lod_miss_list) != n_tasks:
        raise ValueError(f"lod_miss_list length ({len(lod_miss_list)}) != len(y_obs_list) ({n_tasks}).")
    sig_c = _as_aligned_f64(sigmas)
    if sig_c.ndim != 1 or sig_c.size != n_tasks:
        raise ValueError(f"sigmas must be 1D of length {n_tasks}, got shape {sig_c.shape}.")
    if extra_starts_list is not None and len(extra_starts_list) != n_tasks:
        raise ValueError(f"extra_starts_list length ({len(extra_starts_list)}) != len(y_obs_list) ({n_tasks}).")
    if n_tasks == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(sig_c) & (sig_c > 0.0)):
        raise ValueError("All sigmas must be finite and strictly positive.")
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_tobit_em_1d_batch_f64"):
        raise RuntimeError("quickmaffs_tobit_em_1d_batch_f64 not available in libquickmaffs_core.")

    y_arrs = [np.asarray(a, dtype=np.float64).ravel() for a in y_obs_list]
    y_lens = np.array([a.size for a in y_arrs], dtype=np.int64)
    y_offs = np.empty(n_tasks + 1, dtype=np.int64)
    y_offs[0] = 0
    np.cumsum(y_lens, out=y_offs[1:])
    y_all = _as_aligned_f64(np.concatenate(y_arrs)) if int(y_offs[-1]) > 0 else np.empty(0, dtype=np.float64)

    l_arrs = [np.asarray(a, dtype=np.float64).ravel() for a in lod_miss_list]
    l_lens = np.array([a.size for a in l_arrs], dtype=np.int64)
    l_offs = np.empty(n_tasks + 1, dtype=np.int64)
    l_offs[0] = 0
    np.cumsum(l_lens, out=l_offs[1:])
    l_all = _as_aligned_f64(np.concatenate(l_arrs)) if int(l_offs[-1]) > 0 else np.empty(0, dtype=np.float64)

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)

    if extra_starts_list is not None:
        e_arrs = [np.asarray(a, dtype=np.float64).ravel() for a in extra_starts_list]
        e_lens = np.array([a.size for a in e_arrs], dtype=np.int64)
        e_offs = np.empty(n_tasks + 1, dtype=np.int64)
        e_offs[0] = 0
        np.cumsum(e_lens, out=e_offs[1:])
        if int(e_offs[-1]) > 0:
            e_all = _as_aligned_f64(np.concatenate([a for a in e_arrs if a.size > 0]))
            e_ptr = e_all.ctypes.data_as(c_f64_p)
        else:
            e_all = None
            e_ptr = c_f64_p()
        e_off_ptr = e_offs.ctypes.data_as(c_i64_p)
    else:
        e_all = None
        e_offs = None
        e_ptr = c_f64_p()
        e_off_ptr = c_i64_p()

    out_mu = np.empty(n_tasks, dtype=np.float64)
    out_ll = np.empty(n_tasks, dtype=np.float64)
    rc = lib.quickmaffs_tobit_em_1d_batch_f64(
        y_all.ctypes.data_as(c_f64_p) if y_all.size > 0 else c_f64_p(),
        y_offs.ctypes.data_as(c_i64_p),
        l_all.ctypes.data_as(c_f64_p) if l_all.size > 0 else c_f64_p(),
        l_offs.ctypes.data_as(c_i64_p),
        sig_c.ctypes.data_as(c_f64_p),
        e_ptr,
        e_off_ptr,
        int(n_tasks),
        float(log_p_mcar),
        float(log_1m_p_mcar),
        int(max_iter),
        float(tol),
        int(n_threads),
        out_mu.ctypes.data_as(c_f64_p),
        out_ll.ctypes.data_as(c_f64_p),
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_tobit_em_1d_batch_f64 failed with status {rc}")
    return out_mu, out_ll


def unbiased_sf_native(counts: np.ndarray, n_threads: int = 0) -> np.ndarray:
    """Fast C++17 OpenMP dispersion-unbiased size factors (`quickmaffs_unbiased_sf_f64`)."""
    _validate_fit_params(n_threads=n_threads)
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_unbiased_sf_f64"):
        raise RuntimeError("quickmaffs_unbiased_sf_f64 not available in libquickmaffs_core.")
    Y = np.require(counts, dtype=np.float64, requirements=("C", "A"))
    if Y.ndim != 2:
        raise ValueError(f"counts must be 2D (G, N), got shape {Y.shape}.")
    G, N = Y.shape
    out_sf = np.empty(N, dtype=np.float64)
    if N == 0:
        return out_sf
    if G == 0:
        out_sf.fill(1.0)
        return out_sf
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    rc = lib.quickmaffs_unbiased_sf_f64(
        Y.ctypes.data_as(c_f64_p),
        int(G),
        int(N),
        int(n_threads),
        out_sf.ctypes.data_as(c_f64_p),
    )
    if rc == -3:
        raise MemoryError("quickmaffs_unbiased_sf_f64 failed to allocate scratch memory.")
    if rc != 0:
        raise RuntimeError(f"quickmaffs_unbiased_sf_f64 failed with status {rc}")
    return out_sf


def molania_audit_native(
    counts: np.ndarray,
    log_sf: np.ndarray,
    n_threads: int = 0,
) -> dict[str, object]:
    """Fast C++17 OpenMP Molania library-size non-proportionality audit (`quickmaffs_molania_audit_f64`)."""
    _validate_fit_params(n_threads=n_threads)
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_molania_audit_f64"):
        raise RuntimeError("quickmaffs_molania_audit_f64 not available in libquickmaffs_core.")
    Y = np.require(counts, dtype=np.float64, requirements=("C", "A"))
    if Y.ndim != 2:
        raise ValueError(f"counts must be 2D (G, N), got shape {Y.shape}.")
    G, N = Y.shape
    lsf = np.require(log_sf, dtype=np.float64, requirements=("C", "A"))
    if lsf.ndim != 1 or lsf.shape != (N,):
        raise ValueError(f"log_sf must be 1D of length N={N}, got shape {lsf.shape}.")
    if N > 0 and not np.all(np.isfinite(lsf)):
        raise ValueError("log_sf must contain only finite values.")
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    out_n_expr = ctypes.c_int64(0)
    out_med_sl = ctypes.c_double(1.0)
    out_iqr_sl = ctypes.c_double(0.0)
    out_frac_np = ctypes.c_double(0.0)
    out_rle_med = np.empty(N, dtype=np.float64)
    out_rle_corr = ctypes.c_double(0.0)
    out_warn = ctypes.c_int32(0)
    rc = lib.quickmaffs_molania_audit_f64(
        Y.ctypes.data_as(c_f64_p) if G > 0 and N > 0 else c_f64_p(),
        lsf.ctypes.data_as(c_f64_p) if N > 0 else c_f64_p(),
        int(G),
        int(N),
        int(n_threads),
        ctypes.byref(out_n_expr),
        ctypes.byref(out_med_sl),
        ctypes.byref(out_iqr_sl),
        ctypes.byref(out_frac_np),
        out_rle_med.ctypes.data_as(c_f64_p) if N > 0 else c_f64_p(),
        ctypes.byref(out_rle_corr),
        ctypes.byref(out_warn),
    )
    if rc == -2:
        raise ValueError("log_sf must contain only finite values.")
    if rc == -3:
        raise MemoryError("quickmaffs_molania_audit_f64 failed to allocate scratch memory.")
    if rc != 0:
        raise RuntimeError(f"quickmaffs_molania_audit_f64 failed with status {rc}")
    return {
        "n_expressed": int(out_n_expr.value),
        "median_slope": float(out_med_sl.value),
        "iqr_slope": float(out_iqr_sl.value),
        "frac_nonproportional": float(out_frac_np.value),
        "rle_medians": out_rle_med,
        "rle_lib_corr": float(out_rle_corr.value),
        "warning": bool(out_warn.value != 0),
    }


def cauchy_shrink_native(
    beta_hat: np.ndarray,
    se_hat: np.ndarray,
    lfc_threshold: float = 0.0,
    testable: np.ndarray | None = None,
    n_threads: int = 0,
) -> dict[str, np.ndarray] | None:
    """Fast C++17 OpenMP adaptive Cauchy shrinkage (`quickmaffs_cauchy_shrink_f64`).

    Returns None when extreme exponent ranges require the Python np.longdouble fallback.
    """
    _validate_fit_params(n_threads=n_threads)
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_cauchy_shrink_f64"):
        raise RuntimeError("quickmaffs_cauchy_shrink_f64 not available in libquickmaffs_core.")
    b_arr = np.asarray(beta_hat, dtype=np.float64)
    se_arr = np.asarray(se_hat, dtype=np.float64)
    b_bc, se_bc = np.broadcast_arrays(b_arr, se_arr)
    shape = b_bc.shape
    b_c = np.require(b_bc.ravel(), dtype=np.float64, requirements=("C", "A"))
    se_c = np.require(se_bc.ravel(), dtype=np.float64, requirements=("C", "A"))
    n = b_c.size
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    if testable is not None:
        t_c = np.require(
            np.broadcast_to(np.asarray(testable, dtype=bool), shape).ravel(),
            dtype=np.uint8,
            requirements=("C", "A"),
        )
        t_ptr = t_c.ctypes.data_as(c_u8_p) if n > 0 else c_u8_p()
    else:
        t_c = None
        t_ptr = c_u8_p()

    out_lfc = np.empty(n, dtype=np.float64)
    out_psd = np.empty(n, dtype=np.float64)
    out_ps = np.empty(1, dtype=np.float64)
    out_lfsr = np.empty(n, dtype=np.float64)
    out_lfsosr = np.empty(n, dtype=np.float64)
    out_sv = np.empty(n, dtype=np.float64)

    rc = lib.quickmaffs_cauchy_shrink_f64(
        b_c.ctypes.data_as(c_f64_p) if n > 0 else c_f64_p(),
        se_c.ctypes.data_as(c_f64_p) if n > 0 else c_f64_p(),
        t_ptr,
        int(n),
        float(lfc_threshold),
        int(n_threads),
        out_lfc.ctypes.data_as(c_f64_p) if n > 0 else c_f64_p(),
        out_psd.ctypes.data_as(c_f64_p) if n > 0 else c_f64_p(),
        out_ps.ctypes.data_as(c_f64_p),
        out_lfsr.ctypes.data_as(c_f64_p) if n > 0 else c_f64_p(),
        out_lfsosr.ctypes.data_as(c_f64_p) if n > 0 else c_f64_p(),
        out_sv.ctypes.data_as(c_f64_p) if n > 0 else c_f64_p(),
    )
    if rc == 1:
        return None
    if rc == -3:
        raise MemoryError("quickmaffs_cauchy_shrink_f64 failed to allocate scratch memory.")
    if rc != 0:
        raise RuntimeError(f"quickmaffs_cauchy_shrink_f64 failed with status {rc}")
    return {
        "lfc_shrunk_log2": out_lfc.reshape(shape),
        "post_sd_log2": out_psd.reshape(shape),
        "prior_scale": out_ps,
        "lfsr": out_lfsr.reshape(shape),
        "lfsosr": out_lfsosr.reshape(shape),
        "s_value": out_sv.reshape(shape),
    }


class _ManifoldAtom(ctypes.Structure):
    _fields_ = [(k, ctypes.c_size_t) for k in ("g", "n", "p", "arms")] + [
        (k, ctypes.c_void_p) for k in ("counts", "design", "offset", "contrast", "groups",
                                       "beta", "stats", "phi", "testable")]


def _manifold_nb_batch(jobs):
    """Fit independent active-donor panels, with the same arm inference as the scalar GLM."""
    from .huber_nb import _resolve_groups_arg, _detach_large_origin, fit_huber_nb_glm

    first = jobs[0]
    if (len(jobs) == 1 or first["backend"] == "python"
            or not has_core_symbol("quickmaffs_manifold_nb_batch")
            or any(_detach_large_origin(j["X"]) is not None for j in jobs)):
        return [fit_huber_nb_glm(**j) for j in jobs]
    buffers = []
    atoms = (_ManifoldAtom * len(jobs))()
    for i, job in enumerate(jobs):
        y, x, off, c = (_as_aligned_f64(job[k])
                        for k in ("counts", "X", "log_offset", "contrast"))
        g, n = y.shape
        p = x.shape[1]
        if x.shape != (n, p) or c.shape != (p,) or off.shape != (n,):
            raise ValueError("Mismatched donor panel")
        labels, _, _ = _resolve_groups_arg(None, x, c[None], job["c_huber"])
        groups = np.zeros(n, np.int32) if labels is None else np.unique(labels, return_inverse=True)[1].astype(np.int32)
        arms = int(groups.max()) + 1
        arrays = (y, x, off, c, groups, np.empty((g, p)), np.empty((6, g)),
                  np.empty((g, arms)), np.empty(g, np.uint8))
        buffers.append(arrays)
        pointers = [a.ctypes.data for a in arrays]
        if labels is None:
            pointers[4] = None  # preserve the pooled small-arm prior
        atoms[i] = _ManifoldAtom(g, n, p, arms, *pointers)
    fn = _load_lib().quickmaffs_manifold_nb_batch
    fn.argtypes = [ctypes.POINTER(_ManifoldAtom), ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int]
    if fn(atoms, len(jobs), first["c_huber"], int(first["use_sample_weights"]), first["n_threads"]):
        raise RuntimeError("Batched manifold NB fit failed")
    results = []
    for _, x, off, _, groups, beta, stats, phi, test in buffers:
        results.append(dict(lfc_log2=stats[0], se_log2=stats[1], t_stat=stats[3],
                            df_eff=stats[4], p_raw=stats[5], testable=test.astype(bool),
                            mu=np.exp(np.clip(off + beta @ x.T, -20., 40.)), phi_mat=phi[:, groups]))
    return results


def betainc_native(a, b, x, n_threads):
    _validate_fit_params(n_threads=n_threads)
    args = [_as_aligned_f64(v.ravel()) for v in np.broadcast_arrays(a, b, x)]
    out = np.empty_like(args[0])
    fn = _load_lib().quickmaffs_betainc_f64
    fn.argtypes = [ctypes.c_int64, *([ctypes.c_void_p] * 4), ctypes.c_int]
    if out.size and fn(out.size, *(v.ctypes.data for v in args), out.ctypes.data, n_threads):
        raise RuntimeError("Incomplete beta kernel failed")
    return out.reshape(np.broadcast_shapes(a.shape, b.shape, x.shape))
