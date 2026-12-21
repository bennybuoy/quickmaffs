"""Zero-copy ctypes wrapper around the compiled C++17 (AVX-512 + OpenMP)
`libquickmaffs_splicing` Huberized Quasi-Beta-Binomial GLM engine."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._identifiers import _validate_fit_params
from ._native_loader import find_native_library
from .native_backend import _resolve_library, _validate_unit_ids


@lru_cache(maxsize=1)
def _find_library_path() -> Path | None:
    return find_native_library(
        "libquickmaffs_splicing.so",
        env_var="QUICKMAFFS_SPLICING_SO",
        required_symbol="quickmaffs_fit_huber_bb_f64",
    )


def active_splicing_backend_path(backend="native") -> str | None:
    lib = _load_lib(backend)
    return lib._name if lib is not None else None


def _load_lib(backend="native") -> ctypes.CDLL | None:
    path = _resolve_library(backend, _find_library_path())
    return _bind_library(path) if path is not None else None


@lru_cache(maxsize=None)
def _bind_library(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    if hasattr(lib, "quickmaffs_bb_huber_moments_f64"):
        lib.quickmaffs_bb_huber_moments_f64.argtypes = [
            c_f64_p,
            c_f64_p,
            c_f64_p,
            ctypes.c_size_t,
            ctypes.c_double,
            c_f64_p,
            c_f64_p,
            c_f64_p,
        ]
        lib.quickmaffs_bb_huber_moments_f64.restype = ctypes.c_int

    lib.quickmaffs_fit_huber_bb_f64.argtypes = [
        c_f64_p,  # k_inc (E * N)
        c_f64_p,  # n_tot (E * N)
        c_f64_p,  # x (N * F)
        c_f64_p,  # contrast (F)
        c_i32_p,  # groups (nullable N)
        c_i32_p,  # clusters (nullable N)
        ctypes.c_size_t,  # e_count
        ctypes.c_size_t,  # n
        ctypes.c_size_t,  # f
        ctypes.c_double,  # c_huber
        ctypes.c_int,     # use_sample_weights
        ctypes.c_size_t,  # max_iter
        ctypes.c_double,  # tol
        ctypes.c_double,  # eb_small_n_threshold
        ctypes.c_size_t,  # n_threads
        c_f64_p,  # out_beta (E * F)
        c_f64_p,  # out_delta_logit (E)
        c_f64_p,  # out_se_logit (E)
        c_f64_p,  # out_se_model_logit (E)
        c_f64_p,  # out_t_stat (E)
        c_f64_p,  # out_df_eff (E)
        c_f64_p,  # out_p_raw (E)
        c_f64_p,  # out_rho_group (E * K)
        c_f64_p,  # out_sample_weights (N)
        c_u8_p,   # out_converged (E)
        c_i32_p,  # out_n_iter (E)
    ]
    lib.quickmaffs_fit_huber_bb_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_splicing_ql_cm_f64"):
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        lib.quickmaffs_splicing_ql_cm_f64.argtypes = [
            c_f64_p,  # y_ptr
            c_f64_p,  # n_cl_ptr
            c_i64_p,  # cl_offsets_ptr
            c_f64_p,  # q_full_ptr
            c_f64_p,  # q_null_ptr
            c_f64_p,  # phi_ptr
            c_i32_p,  # sample_cl_ptr
            ctypes.c_size_t,  # n_cl
            ctypes.c_size_t,  # e_rows
            ctypes.c_size_t,  # m
            ctypes.c_size_t,  # f
            ctypes.c_size_t,  # p_sample_cl
            ctypes.c_int,     # phi_2d
            ctypes.c_int,     # max_iter
            ctypes.c_double,  # tol
            ctypes.c_int,     # compute_hc2
            ctypes.c_size_t,  # n_threads
            c_f64_p,  # out_cl_dev_null
            c_f64_p,  # out_cl_dev_full
            c_f64_p,  # out_cl_df_resid
            c_f64_p,  # out_cl_v0_mean
            c_f64_p,  # out_cl_phi_num
            c_f64_p,  # out_cl_phi_den
            c_u8_p,   # out_cl_has_bd
            c_u8_p,   # out_cl_conv
            c_f64_p,  # out_j_dd_add
            c_f64_p,  # out_j_delta_canon
            c_f64_p,  # out_j_w_null
            c_f64_p,  # out_j_bin_floor
            c_f64_p,  # out_j_r_hc2
            c_f64_p,  # out_j_df_hc2
            c_f64_p,  # out_j_v_model
            c_f64_p,  # out_j_cl_scores
            c_u8_p,   # out_j_cl_rep
            c_f64_p,  # out_j_csep_s2_cl
            c_f64_p,  # out_j_csep_df_cl
            c_u8_p,   # out_j_is_csep
            c_u8_p,   # out_j_has_bd
            c_f64_p,  # out_j_pi_full
            c_f64_p,  # out_j_gamma_full
        ]
        lib.quickmaffs_splicing_ql_cm_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_splicing_ql_cm_v3_f64"):
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        lib.quickmaffs_splicing_ql_cm_v3_f64.argtypes = [
            c_f64_p,  # y_ptr
            c_f64_p,  # n_cl_ptr
            c_i64_p,  # cl_offsets_ptr
            c_f64_p,  # q_full_ptr
            c_f64_p,  # q_null_ptr
            c_f64_p,  # phi_ptr
            c_i32_p,  # sample_cl_ptr
            c_i8_p,   # arm_flag_ptr
            c_f64_p,  # sample_var_scale_ptr
            ctypes.c_size_t,  # n_cl
            ctypes.c_size_t,  # e_rows
            ctypes.c_size_t,  # m
            ctypes.c_size_t,  # f
            ctypes.c_size_t,  # p_sample_cl
            ctypes.c_int,     # phi_2d
            ctypes.c_int,     # max_iter
            ctypes.c_double,  # tol
            ctypes.c_int,     # compute_hc2
            ctypes.c_int,     # use_cluster_pooled_hc2
            ctypes.c_size_t,  # n_threads
            c_f64_p,  # out_cl_dev_null
            c_f64_p,  # out_cl_dev_full
            c_f64_p,  # out_cl_df_resid
            c_f64_p,  # out_cl_v0_mean
            c_f64_p,  # out_cl_phi_num
            c_f64_p,  # out_cl_phi_den
            c_u8_p,   # out_cl_has_bd
            c_u8_p,   # out_cl_conv
            c_f64_p,  # out_j_dd_add
            c_f64_p,  # out_j_delta_canon
            c_f64_p,  # out_j_w_null
            c_f64_p,  # out_j_bin_floor
            c_f64_p,  # out_j_r_hc2
            c_f64_p,  # out_j_df_hc2
            c_f64_p,  # out_j_v_model
            c_f64_p,  # out_j_cl_scores
            c_u8_p,   # out_j_cl_rep
            c_f64_p,  # out_j_csep_s2_cl
            c_f64_p,  # out_j_csep_df_cl
            c_u8_p,   # out_j_is_csep
            c_u8_p,   # out_j_has_bd
            c_f64_p,  # out_j_pi_full
            c_f64_p,  # out_j_gamma_full
            c_f64_p,  # out_j_s2_act
            c_f64_p,  # out_j_df_act
            c_f64_p,  # out_j_e0_null
            c_f64_p,  # out_j_e1_null
            c_f64_p,  # out_j_e_eff_bart
            c_f64_p,  # out_j_sample_scores
        ]
        lib.quickmaffs_splicing_ql_cm_v3_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_bb_cond_tail_f64"):
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        lib.quickmaffs_bb_cond_tail_f64.argtypes = [
            c_i64_p,  # s1_ptr
            c_i64_p,  # s_tot_ptr
            c_f64_p,  # q0_ptr
            c_f64_p,  # tau_ptr
            ctypes.c_size_t,  # n_events
            ctypes.c_size_t,  # n_threads
            c_f64_p,  # out_p_bb_cond
        ]
        lib.quickmaffs_bb_cond_tail_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_bb_profile_lrt_f64"):
        lib.quickmaffs_bb_profile_lrt_f64.argtypes = [
            c_f64_p,  # k_ptr
            c_f64_p,  # n_ptr
            c_f64_p,  # q_full_ptr
            c_f64_p,  # q_null_ptr
            c_f64_p,  # rho_ptr
            c_u8_p,   # bmask_null_ptr
            c_u8_p,   # bmask_full_ptr
            ctypes.c_size_t,  # e_count
            ctypes.c_size_t,  # m
            ctypes.c_size_t,  # f
            ctypes.c_int,     # rho_2d
            ctypes.c_int,     # max_iter
            ctypes.c_double,  # tol
            ctypes.c_size_t,  # n_threads
            c_f64_p,  # out_ll_null
            c_f64_p,  # out_ll_full
            c_f64_p,  # out_lrt
            c_f64_p,  # out_pi_null
            c_f64_p,  # out_pi_full
            c_u8_p,   # out_conv
        ]
        lib.quickmaffs_bb_profile_lrt_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_splicing_isa_level"):
        lib.quickmaffs_splicing_isa_level.argtypes = []
        lib.quickmaffs_splicing_isa_level.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_grenander_lcm_f64"):
        c_sz_p = ctypes.POINTER(ctypes.c_size_t)
        lib.quickmaffs_grenander_lcm_f64.argtypes = [
            c_f64_p,  # p_bin
            ctypes.c_size_t,  # n
            c_f64_p,  # out_y0
            c_sz_p,   # out_n_seg
            c_f64_p,  # out_dx
            c_f64_p,  # out_dy
            c_f64_p,  # out_slopes
        ]
        lib.quickmaffs_grenander_lcm_f64.restype = ctypes.c_int

    return lib


def splicing_native_available() -> bool:
    return _load_lib() is not None


def splicing_native_isa() -> str:
    """Return active runtime SIMD ISA level of libquickmaffs_splicing."""
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_splicing_isa_level"):
        return "scalar"
    lvl = int(lib.quickmaffs_splicing_isa_level())
    return {2: "avx512", 1: "avx2", 0: "scalar"}.get(lvl, "scalar")


def grenander_lcm_native(p_bin: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray] | None:
    """Native O(n) Grenander least concave majorant matching quickmaffs.ihw._grenander_lcm_segments."""
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_grenander_lcm_f64"):
        return None
    p_c = np.ascontiguousarray(p_bin, dtype=np.float64).ravel()
    n = int(p_c.size)
    if n == 0:
        return (
            0.0,
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    if not np.all(np.isfinite(p_c)):
        raise ValueError("p_bin must contain only finite values.")
    out_y0 = ctypes.c_double(0.0)
    out_n_seg = ctypes.c_size_t(0)
    cap = n + 2
    out_dx = np.empty(cap, dtype=np.float64)
    out_dy = np.empty(cap, dtype=np.float64)
    out_slopes = np.empty(cap, dtype=np.float64)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    rc = lib.quickmaffs_grenander_lcm_f64(
        p_c.ctypes.data_as(c_f64_p),
        n,
        ctypes.byref(out_y0),
        ctypes.byref(out_n_seg),
        out_dx.ctypes.data_as(c_f64_p),
        out_dy.ctypes.data_as(c_f64_p),
        out_slopes.ctypes.data_as(c_f64_p),
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_grenander_lcm_f64 failed with status {rc}")
    k = int(out_n_seg.value)
    return (
        float(out_y0.value),
        out_dx[:k].copy(),
        out_dy[:k].copy(),
        out_slopes[:k].copy(),
    )


def bb_huber_moments_native(
    n_tot: np.ndarray,
    psi: np.ndarray,
    rho: np.ndarray,
    c: float = 1.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact/blended Beta-Binomial Huber moments (a, m, q2) via native kernel."""
    lib = _load_lib()
    if lib is None or not hasattr(lib, "quickmaffs_bb_huber_moments_f64"):
        raise RuntimeError("libquickmaffs_splicing shared library not found; compile native/quickmaffs_splicing.cpp first.")
    n_arr = np.asarray(n_tot, dtype=np.float64)
    psi_arr = np.asarray(psi, dtype=np.float64)
    rho_arr = np.asarray(rho, dtype=np.float64)
    orig_shape = np.broadcast_shapes(n_arr.shape, psi_arr.shape, rho_arr.shape)
    n_c = np.ascontiguousarray(np.broadcast_to(n_arr, orig_shape).ravel(), dtype=np.float64)
    psi_c = np.ascontiguousarray(np.broadcast_to(psi_arr, orig_shape).ravel(), dtype=np.float64)
    rho_c = np.ascontiguousarray(np.broadcast_to(rho_arr, orig_shape).ravel(), dtype=np.float64)
    length = n_c.size

    out_a = np.empty(length, dtype=np.float64)
    out_m = np.empty(length, dtype=np.float64)
    out_q2 = np.empty(length, dtype=np.float64)
    rc = lib.quickmaffs_bb_huber_moments_f64(
        n_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        psi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        rho_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(length),
        float(c),
        out_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_q2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_bb_huber_moments_f64 failed with status {rc}")
    return out_a.reshape(orig_shape), out_m.reshape(orig_shape), out_q2.reshape(orig_shape)


def fit_huber_bb_glm_native(
    k_inc: np.ndarray,
    n_tot: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    groups: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    c_huber: float = 1.8,
    use_sample_weights: bool = True,
    max_iter: int = 25,
    tol: float = 1e-6,
    eb_small_n_threshold: float = 30.0,
    n_threads: int = 0,
    backend: str = "native",
) -> dict[str, np.ndarray]:
    """Zero-copy call into the native multithreaded Huberized Quasi-Beta-Binomial GLM engine."""
    _validate_fit_params(c_huber=c_huber, max_iter=max_iter, n_threads=n_threads)
    lib = _load_lib(backend)
    if lib is None:
        raise RuntimeError("libquickmaffs_splicing shared library not found; compile native/quickmaffs_splicing.cpp first.")

    K = np.ascontiguousarray(k_inc, dtype=np.float64)
    N_mat = np.ascontiguousarray(n_tot, dtype=np.float64)
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    c_c = np.ascontiguousarray(np.asarray(contrast, dtype=np.float64).reshape(-1))
    if K.ndim != 2 or N_mat.ndim != 2 or K.shape != N_mat.shape:
        raise ValueError(f"k_inc {K.shape} and n_tot {N_mat.shape} must be matching 2D (E, N) arrays.")
    if X_c.ndim != 2:
        raise ValueError(f"Design matrix X must be 2D, got shape {X_c.shape}.")
    E, N = K.shape
    F = X_c.shape[1]
    if N < 1 or F < 1:
        raise ValueError(f"fit_huber_bb_glm_native requires N >= 1 and F >= 1, got N={N}, F={F}.")
    if X_c.shape != (N, F) or c_c.shape != (F,):
        raise ValueError(f"Design matrix X {X_c.shape} or contrast {c_c.shape} incompatible with N={N}, F={F}.")

    if groups is not None:
        grp_raw = _validate_unit_ids(groups, "groups")
        if grp_raw.ndim != 1 or grp_raw.shape[0] != N:
            raise ValueError(f"groups must be a 1D array of length N={N}, got shape {grp_raw.shape}.")
        grp_c = np.ascontiguousarray(grp_raw, dtype=np.int32)
        k_groups = int(np.max(grp_c)) + 1 if N > 0 else 1
        grp_ptr = grp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    else:
        grp_c = None
        k_groups = 1
        grp_ptr = ctypes.POINTER(ctypes.c_int32)()

    if clusters is not None:
        cl_raw = _validate_unit_ids(clusters, "clusters")
        if cl_raw.ndim != 1 or cl_raw.shape[0] != N:
            raise ValueError(f"clusters must be a 1D array of length N={N}, got shape {cl_raw.shape}.")
        cl_c = np.ascontiguousarray(cl_raw, dtype=np.int32)
        n_clusters = int(np.max(cl_c)) + 1 if N > 0 else 0
        if n_clusters < 2:
            raise ValueError("clusters must contain at least 2 unique clusters (got P < 2).")
        cl_ptr = cl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    else:
        cl_c = None
        n_clusters = N
        cl_ptr = ctypes.POINTER(ctypes.c_int32)()

    out_beta = np.zeros((E, F), dtype=np.float64)
    out_dlogit = np.zeros(E, dtype=np.float64)
    out_se = np.full(E, 1e6, dtype=np.float64)
    out_se_model = np.full(E, 1e6, dtype=np.float64)
    out_t = np.zeros(E, dtype=np.float64)
    out_df = np.ones(E, dtype=np.float64)
    out_p = np.ones(E, dtype=np.float64)
    out_rho_group = np.full((E, k_groups), 0.02, dtype=np.float64)
    out_sw = np.ones(N, dtype=np.float64)
    out_conv = np.ones(E, dtype=np.uint8)
    out_niter = np.zeros(E, dtype=np.int32)

    rc = lib.quickmaffs_fit_huber_bb_f64(
        K.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        N_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        grp_ptr,
        cl_ptr,
        int(E),
        int(N),
        int(F),
        float(c_huber),
        1 if use_sample_weights else 0,
        int(max_iter),
        float(tol),
        float(eb_small_n_threshold),
        int(n_threads),
        out_beta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_dlogit.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_se.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_se_model.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_df.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_rho_group.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_sw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_niter.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_fit_huber_bb_f64 failed with status {rc}")

    testable_out = np.isfinite(out_p) & (
        ~((out_se == 1e6) & (out_t == 0.0) & (out_df == 1.0) & (out_p == 1.0))
    )
    return {
        "beta": out_beta,
        "delta_logit": out_dlogit,
        "se_logit": out_se,
        "se_model_logit": out_se_model,
        "t_stat": out_t,
        "df_eff": out_df,
        "p_raw": out_p,
        "rho_group": out_rho_group,
        "sample_weights": out_sw,
        "testable": testable_out,
        "valid_event": testable_out | (np.isfinite(out_se_model) & (out_se_model != 1e6)),
        "converged": out_conv.astype(bool),
        "n_iter": out_niter.astype(np.int64),
        "n_clusters": np.array([n_clusters], dtype=np.int64),
    }


def splicing_ql_cm_native(
    y_mat: np.ndarray,
    n_cl_mat: np.ndarray,
    cl_offsets: np.ndarray,
    q_full: np.ndarray,
    q_null: np.ndarray,
    phi_arr: np.ndarray,
    sample_clusters: np.ndarray | None = None,
    p_sample_clusters: int = 0,
    max_iter: int = 50,
    tol: float = 1e-11,
    compute_hc2: bool = True,
    want_phi_moments: bool = False,
    want_pi_full: bool = False,
    want_gamma_full: bool = False,
    n_threads: int = 0,
    backend: str = "native",
) -> dict[str, np.ndarray | None]:
    """Zero-copy ctypes call into native OpenMP `quickmaffs_splicing_ql_cm_f64`."""
    lib = _load_lib("native" if backend == "auto" else backend)
    if lib is None or not hasattr(lib, "quickmaffs_splicing_ql_cm_f64"):
        raise RuntimeError(
            "libquickmaffs_splicing shared library does not export quickmaffs_splicing_ql_cm_f64; "
            "compile native/quickmaffs_splicing.cpp first."
        )

    y_c = np.ascontiguousarray(y_mat, dtype=np.float64)
    n_c = np.ascontiguousarray(n_cl_mat, dtype=np.float64)
    off_c = np.ascontiguousarray(cl_offsets, dtype=np.int64).reshape(-1)
    qf_c = np.ascontiguousarray(q_full, dtype=np.float64)
    qn_arr = np.asarray(q_null, dtype=np.float64)
    phi_c = np.ascontiguousarray(phi_arr, dtype=np.float64)

    if y_c.ndim != 2 or n_c.ndim != 2:
        raise ValueError(f"y_mat {y_c.shape} and n_cl_mat {n_c.shape} must be 2D arrays.")
    e_rows, m = y_c.shape
    n_cl = n_c.shape[0]
    if n_c.shape[1] != m or off_c.shape != (n_cl + 1,):
        raise ValueError(
            f"Incompatible cluster block shapes: y={y_c.shape}, n_cl={n_c.shape}, offsets={off_c.shape}."
        )
    if off_c[0] != 0 or off_c[-1] != e_rows or (n_cl > 0 and np.any(np.diff(off_c) < 2)):
        raise ValueError(
            f"cl_offsets must start at 0, end at e_rows={e_rows}, and have cluster size >= 2."
        )
    if qf_c.ndim != 2 or qf_c.shape[0] != m or qf_c.shape[1] < 1:
        raise ValueError(f"q_full must have shape ({m}, f >= 1), got {qf_c.shape}.")
    f = qf_c.shape[1]
    if qn_arr.shape != (m, f - 1):
        raise ValueError(f"q_null must have shape ({m}, {f - 1}), got {qn_arr.shape}.")
    if phi_c.ndim == 1:
        if phi_c.shape != (n_cl,):
            raise ValueError(f"1D phi_arr must have shape ({n_cl},), got {phi_c.shape}.")
        phi_2d = 0
    elif phi_c.ndim == 2:
        if phi_c.shape != (n_cl, m):
            raise ValueError(f"2D phi_arr must have shape ({n_cl}, {m}), got {phi_c.shape}.")
        phi_2d = 1
    else:
        raise ValueError(f"phi_arr must be 1D or 2D, got ndim={phi_c.ndim}.")

    qn_c = np.ascontiguousarray(qn_arr, dtype=np.float64) if f > 1 else None
    cl_c = np.ascontiguousarray(sample_clusters, dtype=np.int32) if sample_clusters is not None else None
    has_cl = cl_c is not None
    if has_cl and cl_c.shape != (m,):
        raise ValueError(f"sample_clusters must have shape ({m},), got {cl_c.shape}.")

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    null_f64 = c_f64_p()
    null_i32 = c_i32_p()
    null_u8 = c_u8_p()

    out_cl_dev_null = np.empty(n_cl, dtype=np.float64)
    out_cl_dev_full = np.empty(n_cl, dtype=np.float64)
    out_cl_df_resid = np.empty(n_cl, dtype=np.float64)
    out_cl_v0_mean = np.empty(n_cl, dtype=np.float64)
    out_cl_phi_num = np.empty((n_cl, m), dtype=np.float64) if want_phi_moments else None
    out_cl_phi_den = np.empty((n_cl, m), dtype=np.float64) if want_phi_moments else None
    out_cl_has_bd = np.empty(n_cl, dtype=np.uint8)
    out_cl_conv = np.empty(n_cl, dtype=np.uint8)

    out_j_dd_add = np.empty(e_rows, dtype=np.float64)
    out_j_delta_canon = np.empty(e_rows, dtype=np.float64)
    out_j_w_null = np.empty(e_rows, dtype=np.float64)
    out_j_bin_floor = np.empty(e_rows, dtype=np.float64)
    out_j_r_hc2 = np.empty(e_rows, dtype=np.float64) if compute_hc2 else None
    out_j_df_hc2 = np.empty(e_rows, dtype=np.float64) if compute_hc2 else None
    out_j_v_model = np.empty(e_rows, dtype=np.float64) if compute_hc2 else None
    out_j_cl_scores = (
        np.empty((e_rows, p_sample_clusters), dtype=np.float64) if (compute_hc2 and has_cl) else None
    )
    out_j_cl_rep = np.empty(e_rows, dtype=np.uint8) if (compute_hc2 and has_cl) else None
    out_j_csep_s2 = np.empty(e_rows, dtype=np.float64) if (compute_hc2 and has_cl) else None
    out_j_csep_df = np.empty(e_rows, dtype=np.float64) if (compute_hc2 and has_cl) else None
    out_j_is_csep = np.empty(e_rows, dtype=np.uint8)
    out_j_has_bd = np.empty(e_rows, dtype=np.uint8)
    out_j_pi_full = np.empty((e_rows, m), dtype=np.float64) if want_pi_full else None
    out_j_gamma_full = np.empty((e_rows, f), dtype=np.float64) if want_gamma_full else None

    rc = lib.quickmaffs_splicing_ql_cm_f64(
        y_c.ctypes.data_as(c_f64_p),
        n_c.ctypes.data_as(c_f64_p),
        off_c.ctypes.data_as(c_i64_p),
        qf_c.ctypes.data_as(c_f64_p),
        qn_c.ctypes.data_as(c_f64_p) if qn_c is not None else null_f64,
        phi_c.ctypes.data_as(c_f64_p),
        cl_c.ctypes.data_as(c_i32_p) if cl_c is not None else null_i32,
        int(n_cl),
        int(e_rows),
        int(m),
        int(f),
        int(p_sample_clusters) if has_cl else 0,
        int(phi_2d),
        int(max_iter),
        float(tol),
        1 if compute_hc2 else 0,
        int(n_threads),
        out_cl_dev_null.ctypes.data_as(c_f64_p),
        out_cl_dev_full.ctypes.data_as(c_f64_p),
        out_cl_df_resid.ctypes.data_as(c_f64_p),
        out_cl_v0_mean.ctypes.data_as(c_f64_p),
        out_cl_phi_num.ctypes.data_as(c_f64_p) if out_cl_phi_num is not None else null_f64,
        out_cl_phi_den.ctypes.data_as(c_f64_p) if out_cl_phi_den is not None else null_f64,
        out_cl_has_bd.ctypes.data_as(c_u8_p),
        out_cl_conv.ctypes.data_as(c_u8_p),
        out_j_dd_add.ctypes.data_as(c_f64_p),
        out_j_delta_canon.ctypes.data_as(c_f64_p),
        out_j_w_null.ctypes.data_as(c_f64_p),
        out_j_bin_floor.ctypes.data_as(c_f64_p),
        out_j_r_hc2.ctypes.data_as(c_f64_p) if out_j_r_hc2 is not None else null_f64,
        out_j_df_hc2.ctypes.data_as(c_f64_p) if out_j_df_hc2 is not None else null_f64,
        out_j_v_model.ctypes.data_as(c_f64_p) if out_j_v_model is not None else null_f64,
        out_j_cl_scores.ctypes.data_as(c_f64_p) if out_j_cl_scores is not None else null_f64,
        out_j_cl_rep.ctypes.data_as(c_u8_p) if out_j_cl_rep is not None else null_u8,
        out_j_csep_s2.ctypes.data_as(c_f64_p) if out_j_csep_s2 is not None else null_f64,
        out_j_csep_df.ctypes.data_as(c_f64_p) if out_j_csep_df is not None else null_f64,
        out_j_is_csep.ctypes.data_as(c_u8_p),
        out_j_has_bd.ctypes.data_as(c_u8_p),
        out_j_pi_full.ctypes.data_as(c_f64_p) if out_j_pi_full is not None else null_f64,
        out_j_gamma_full.ctypes.data_as(c_f64_p) if out_j_gamma_full is not None else null_f64,
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_splicing_ql_cm_f64 failed with status {rc}")

    return {
        "cl_dev_null": out_cl_dev_null,
        "cl_dev_full": out_cl_dev_full,
        "cl_df_resid": out_cl_df_resid,
        "cl_v0_mean": out_cl_v0_mean,
        "cl_phi_num": out_cl_phi_num,
        "cl_phi_den": out_cl_phi_den,
        "cl_has_bd": out_cl_has_bd.astype(bool),
        "cl_conv": out_cl_conv.astype(bool),
        "j_dd_add": out_j_dd_add,
        "j_delta_canon": out_j_delta_canon,
        "j_w_null": out_j_w_null,
        "j_bin_floor": out_j_bin_floor,
        "j_r_hc2": out_j_r_hc2 if out_j_r_hc2 is not None else np.full(e_rows, np.nan, dtype=np.float64),
        "j_df_hc2": out_j_df_hc2 if out_j_df_hc2 is not None else np.full(e_rows, np.nan, dtype=np.float64),
        "j_v_model": out_j_v_model if out_j_v_model is not None else np.full(e_rows, np.nan, dtype=np.float64),
        "j_cl_scores": out_j_cl_scores,
        "j_cl_rep": out_j_cl_rep.astype(bool) if out_j_cl_rep is not None else np.zeros(e_rows, dtype=bool),
        "j_csep_s2_cl": out_j_csep_s2 if out_j_csep_s2 is not None else np.full(e_rows, np.nan, dtype=np.float64),
        "j_csep_df_cl": out_j_csep_df if out_j_csep_df is not None else np.zeros(e_rows, dtype=np.float64),
        "j_is_csep": out_j_is_csep.astype(bool),
        "j_has_bd": out_j_has_bd.astype(bool),
        "j_pi_full": out_j_pi_full,
        "j_gamma_full": out_j_gamma_full,
    }


def splicing_ql_cm_v3_native(
    y_mat: np.ndarray,
    n_cl_mat: np.ndarray,
    cl_offsets: np.ndarray,
    q_full: np.ndarray,
    q_null: np.ndarray,
    phi_arr: np.ndarray,
    sample_clusters: np.ndarray | None = None,
    p_sample_clusters: int = 0,
    arm_flag: np.ndarray | None = None,
    sample_var_scale: np.ndarray | None = None,
    max_iter: int = 50,
    tol: float = 1e-11,
    compute_hc2: bool = True,
    use_cluster_pooled_hc2: bool = True,
    want_phi_moments: bool = False,
    want_pi_full: bool = False,
    want_gamma_full: bool = False,
    want_s2_act: bool = True,
    want_bartlett: bool = True,
    want_sample_scores: bool = False,
    n_threads: int = 0,
    backend: str = "native",
) -> dict[str, np.ndarray | None]:
    """Zero-copy ctypes call into native OpenMP `quickmaffs_splicing_ql_cm_v3_f64`."""
    lib = _load_lib("native" if backend == "auto" else backend)
    if lib is None or not hasattr(lib, "quickmaffs_splicing_ql_cm_v3_f64"):
        raise RuntimeError(
            "libquickmaffs_splicing shared library does not export quickmaffs_splicing_ql_cm_v3_f64; "
            "compile native/quickmaffs_splicing.cpp first."
        )

    y_c = np.ascontiguousarray(y_mat, dtype=np.float64)
    n_c = np.ascontiguousarray(n_cl_mat, dtype=np.float64)
    off_c = np.ascontiguousarray(cl_offsets, dtype=np.int64).reshape(-1)
    qf_c = np.ascontiguousarray(q_full, dtype=np.float64)
    qn_arr = np.asarray(q_null, dtype=np.float64)
    phi_c = np.ascontiguousarray(phi_arr, dtype=np.float64)

    if y_c.ndim != 2 or n_c.ndim != 2:
        raise ValueError(f"y_mat {y_c.shape} and n_cl_mat {n_c.shape} must be 2D arrays.")
    e_rows, m = y_c.shape
    n_cl = n_c.shape[0]
    if n_c.shape[1] != m or off_c.shape != (n_cl + 1,):
        raise ValueError(
            f"Incompatible cluster block shapes: y={y_c.shape}, n_cl={n_c.shape}, offsets={off_c.shape}."
        )
    if off_c[0] != 0 or off_c[-1] != e_rows or (n_cl > 0 and np.any(np.diff(off_c) < 2)):
        raise ValueError(
            f"cl_offsets must start at 0, end at e_rows={e_rows}, and have cluster size >= 2."
        )
    if qf_c.ndim != 2 or qf_c.shape[0] != m or qf_c.shape[1] < 1:
        raise ValueError(f"q_full must have shape ({m}, f >= 1), got {qf_c.shape}.")
    f = qf_c.shape[1]
    if qn_arr.shape != (m, f - 1):
        raise ValueError(f"q_null must have shape ({m}, {f - 1}), got {qn_arr.shape}.")
    if phi_c.ndim == 1:
        if phi_c.shape != (n_cl,):
            raise ValueError(f"1D phi_arr must have shape ({n_cl},), got {phi_c.shape}.")
        phi_2d = 0
    elif phi_c.ndim == 2:
        if phi_c.shape != (n_cl, m):
            raise ValueError(f"2D phi_arr must have shape ({n_cl}, {m}), got {phi_c.shape}.")
        phi_2d = 1
    else:
        raise ValueError(f"phi_arr must be 1D or 2D, got ndim={phi_c.ndim}.")

    qn_c = np.ascontiguousarray(qn_arr, dtype=np.float64) if f > 1 else None
    cl_c = np.ascontiguousarray(sample_clusters, dtype=np.int32) if sample_clusters is not None else None
    has_cl = cl_c is not None
    if has_cl and cl_c.shape != (m,):
        raise ValueError(f"sample_clusters must have shape ({m},), got {cl_c.shape}.")
    arm_c = np.ascontiguousarray(arm_flag, dtype=np.int8) if arm_flag is not None else None
    if arm_c is not None and arm_c.shape != (m,):
        raise ValueError(f"arm_flag must have shape ({m},), got {arm_c.shape}.")
    vscale_c = np.ascontiguousarray(sample_var_scale, dtype=np.float64) if sample_var_scale is not None else None
    if vscale_c is not None and vscale_c.shape != (m,):
        raise ValueError(f"sample_var_scale must have shape ({m},), got {vscale_c.shape}.")

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    null_f64 = c_f64_p()
    null_i32 = c_i32_p()
    null_i8 = c_i8_p()
    null_u8 = c_u8_p()

    out_cl_dev_null = np.empty(n_cl, dtype=np.float64)
    out_cl_dev_full = np.empty(n_cl, dtype=np.float64)
    out_cl_df_resid = np.empty(n_cl, dtype=np.float64)
    out_cl_v0_mean = np.empty(n_cl, dtype=np.float64)
    out_cl_phi_num = np.empty((n_cl, m), dtype=np.float64) if want_phi_moments else None
    out_cl_phi_den = np.empty((n_cl, m), dtype=np.float64) if want_phi_moments else None
    out_cl_has_bd = np.empty(n_cl, dtype=np.uint8)
    out_cl_conv = np.empty(n_cl, dtype=np.uint8)

    out_j_dd_add = np.empty(e_rows, dtype=np.float64)
    out_j_delta_canon = np.empty(e_rows, dtype=np.float64)
    out_j_w_null = np.empty(e_rows, dtype=np.float64)
    out_j_bin_floor = np.empty(e_rows, dtype=np.float64)
    out_j_r_hc2 = np.empty(e_rows, dtype=np.float64) if compute_hc2 else None
    out_j_df_hc2 = np.empty(e_rows, dtype=np.float64) if compute_hc2 else None
    out_j_v_model = np.empty(e_rows, dtype=np.float64) if compute_hc2 else None
    out_j_cl_scores = (
        np.empty((e_rows, p_sample_clusters), dtype=np.float64) if (compute_hc2 and has_cl) else None
    )
    out_j_cl_rep = np.empty(e_rows, dtype=np.uint8) if (compute_hc2 and has_cl) else None
    out_j_csep_s2 = np.empty(e_rows, dtype=np.float64) if (compute_hc2 and has_cl) else None
    out_j_csep_df = np.empty(e_rows, dtype=np.float64) if (compute_hc2 and has_cl) else None
    out_j_is_csep = np.empty(e_rows, dtype=np.uint8)
    out_j_has_bd = np.empty(e_rows, dtype=np.uint8)
    out_j_pi_full = np.empty((e_rows, m), dtype=np.float64) if want_pi_full else None
    out_j_gamma_full = np.empty((e_rows, f), dtype=np.float64) if want_gamma_full else None
    out_j_s2_act = np.empty(e_rows, dtype=np.float64) if want_s2_act else None
    out_j_df_act = np.empty(e_rows, dtype=np.float64) if want_s2_act else None
    out_j_e0_null = np.empty(e_rows, dtype=np.float64) if arm_c is not None else None
    out_j_e1_null = np.empty(e_rows, dtype=np.float64) if arm_c is not None else None
    out_j_e_eff_bart = np.empty(e_rows, dtype=np.float64) if want_bartlett else None
    out_j_sample_scores = np.empty((e_rows, m), dtype=np.float64) if want_sample_scores else None

    rc = lib.quickmaffs_splicing_ql_cm_v3_f64(
        y_c.ctypes.data_as(c_f64_p),
        n_c.ctypes.data_as(c_f64_p),
        off_c.ctypes.data_as(c_i64_p),
        qf_c.ctypes.data_as(c_f64_p),
        qn_c.ctypes.data_as(c_f64_p) if qn_c is not None else null_f64,
        phi_c.ctypes.data_as(c_f64_p),
        cl_c.ctypes.data_as(c_i32_p) if cl_c is not None else null_i32,
        arm_c.ctypes.data_as(c_i8_p) if arm_c is not None else null_i8,
        vscale_c.ctypes.data_as(c_f64_p) if vscale_c is not None else null_f64,
        int(n_cl),
        int(e_rows),
        int(m),
        int(f),
        int(p_sample_clusters) if has_cl else 0,
        int(phi_2d),
        int(max_iter),
        float(tol),
        1 if compute_hc2 else 0,
        1 if use_cluster_pooled_hc2 else 0,
        int(n_threads),
        out_cl_dev_null.ctypes.data_as(c_f64_p),
        out_cl_dev_full.ctypes.data_as(c_f64_p),
        out_cl_df_resid.ctypes.data_as(c_f64_p),
        out_cl_v0_mean.ctypes.data_as(c_f64_p),
        out_cl_phi_num.ctypes.data_as(c_f64_p) if out_cl_phi_num is not None else null_f64,
        out_cl_phi_den.ctypes.data_as(c_f64_p) if out_cl_phi_den is not None else null_f64,
        out_cl_has_bd.ctypes.data_as(c_u8_p),
        out_cl_conv.ctypes.data_as(c_u8_p),
        out_j_dd_add.ctypes.data_as(c_f64_p),
        out_j_delta_canon.ctypes.data_as(c_f64_p),
        out_j_w_null.ctypes.data_as(c_f64_p),
        out_j_bin_floor.ctypes.data_as(c_f64_p),
        out_j_r_hc2.ctypes.data_as(c_f64_p) if out_j_r_hc2 is not None else null_f64,
        out_j_df_hc2.ctypes.data_as(c_f64_p) if out_j_df_hc2 is not None else null_f64,
        out_j_v_model.ctypes.data_as(c_f64_p) if out_j_v_model is not None else null_f64,
        out_j_cl_scores.ctypes.data_as(c_f64_p) if out_j_cl_scores is not None else null_f64,
        out_j_cl_rep.ctypes.data_as(c_u8_p) if out_j_cl_rep is not None else null_u8,
        out_j_csep_s2.ctypes.data_as(c_f64_p) if out_j_csep_s2 is not None else null_f64,
        out_j_csep_df.ctypes.data_as(c_f64_p) if out_j_csep_df is not None else null_f64,
        out_j_is_csep.ctypes.data_as(c_u8_p),
        out_j_has_bd.ctypes.data_as(c_u8_p),
        out_j_pi_full.ctypes.data_as(c_f64_p) if out_j_pi_full is not None else null_f64,
        out_j_gamma_full.ctypes.data_as(c_f64_p) if out_j_gamma_full is not None else null_f64,
        out_j_s2_act.ctypes.data_as(c_f64_p) if out_j_s2_act is not None else null_f64,
        out_j_df_act.ctypes.data_as(c_f64_p) if out_j_df_act is not None else null_f64,
        out_j_e0_null.ctypes.data_as(c_f64_p) if out_j_e0_null is not None else null_f64,
        out_j_e1_null.ctypes.data_as(c_f64_p) if out_j_e1_null is not None else null_f64,
        out_j_e_eff_bart.ctypes.data_as(c_f64_p) if out_j_e_eff_bart is not None else null_f64,
        out_j_sample_scores.ctypes.data_as(c_f64_p) if out_j_sample_scores is not None else null_f64,
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_splicing_ql_cm_v3_f64 failed with status {rc}")

    return {
        "cl_dev_null": out_cl_dev_null,
        "cl_dev_full": out_cl_dev_full,
        "cl_df_resid": out_cl_df_resid,
        "cl_v0_mean": out_cl_v0_mean,
        "cl_phi_num": out_cl_phi_num,
        "cl_phi_den": out_cl_phi_den,
        "cl_has_bd": out_cl_has_bd.astype(bool),
        "cl_conv": out_cl_conv.astype(bool),
        "j_dd_add": out_j_dd_add,
        "j_delta_canon": out_j_delta_canon,
        "j_w_null": out_j_w_null,
        "j_bin_floor": out_j_bin_floor,
        "j_r_hc2": out_j_r_hc2 if out_j_r_hc2 is not None else np.full(e_rows, np.nan, dtype=np.float64),
        "j_df_hc2": out_j_df_hc2 if out_j_df_hc2 is not None else np.full(e_rows, np.nan, dtype=np.float64),
        "j_v_model": out_j_v_model if out_j_v_model is not None else np.full(e_rows, np.nan, dtype=np.float64),
        "j_cl_scores": out_j_cl_scores,
        "j_cl_rep": out_j_cl_rep.astype(bool) if out_j_cl_rep is not None else np.zeros(e_rows, dtype=bool),
        "j_csep_s2_cl": out_j_csep_s2 if out_j_csep_s2 is not None else np.full(e_rows, np.nan, dtype=np.float64),
        "j_csep_df_cl": out_j_csep_df if out_j_csep_df is not None else np.zeros(e_rows, dtype=np.float64),
        "j_is_csep": out_j_is_csep.astype(bool),
        "j_has_bd": out_j_has_bd.astype(bool),
        "j_pi_full": out_j_pi_full,
        "j_gamma_full": out_j_gamma_full,
        "j_s2_act": out_j_s2_act if out_j_s2_act is not None else np.full(e_rows, np.nan, dtype=np.float64),
        "j_df_act": out_j_df_act if out_j_df_act is not None else np.zeros(e_rows, dtype=np.float64),
        "j_e0_null": out_j_e0_null,
        "j_e1_null": out_j_e1_null,
        "j_e_eff_bart": out_j_e_eff_bart if out_j_e_eff_bart is not None else np.full(e_rows, np.nan, dtype=np.float64),
        "j_sample_scores": out_j_sample_scores,
    }


def bb_cond_tail_native(
    s1: np.ndarray,
    s_tot: np.ndarray,
    q0: np.ndarray,
    tau_cond: np.ndarray,
    n_threads: int = 0,
    backend: str = "native",
) -> np.ndarray:
    """Zero-copy ctypes call into native OpenMP `quickmaffs_bb_cond_tail_f64`."""
    lib = _load_lib("native" if backend == "auto" else backend)
    if lib is None or not hasattr(lib, "quickmaffs_bb_cond_tail_f64"):
        raise RuntimeError(
            "libquickmaffs_splicing shared library does not export quickmaffs_bb_cond_tail_f64; "
            "compile native/quickmaffs_splicing.cpp first."
        )
    s1_c = np.ascontiguousarray(s1, dtype=np.int64).reshape(-1)
    st_c = np.ascontiguousarray(s_tot, dtype=np.int64).reshape(-1)
    q0_c = np.ascontiguousarray(q0, dtype=np.float64).reshape(-1)
    tau_c = np.ascontiguousarray(tau_cond, dtype=np.float64).reshape(-1)
    n_ev = s1_c.size
    if st_c.size != n_ev or q0_c.size != n_ev or tau_c.size != n_ev:
        raise ValueError("s1, s_tot, q0, and tau_cond must have identical length.")
    out_p = np.empty(n_ev, dtype=np.float64)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    rc = lib.quickmaffs_bb_cond_tail_f64(
        s1_c.ctypes.data_as(c_i64_p),
        st_c.ctypes.data_as(c_i64_p),
        q0_c.ctypes.data_as(c_f64_p),
        tau_c.ctypes.data_as(c_f64_p),
        int(n_ev),
        int(n_threads),
        out_p.ctypes.data_as(c_f64_p),
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_bb_cond_tail_f64 failed with status {rc}")
    return out_p


def bb_profile_lrt_native(
    k_inc: np.ndarray,
    n_tot: np.ndarray,
    q_full: np.ndarray,
    q_null: np.ndarray,
    rho: np.ndarray,
    bmask_null: np.ndarray | None = None,
    bmask_full: np.ndarray | None = None,
    max_iter: int = 50,
    tol: float = 1e-11,
    n_threads: int = 0,
    backend: str = "native",
) -> dict[str, np.ndarray]:
    """Zero-copy ctypes call into native OpenMP `quickmaffs_bb_profile_lrt_f64`."""
    lib = _load_lib("native" if backend == "auto" else backend)
    if lib is None or not hasattr(lib, "quickmaffs_bb_profile_lrt_f64"):
        raise RuntimeError(
            "libquickmaffs_splicing shared library does not export quickmaffs_bb_profile_lrt_f64; "
            "compile native/quickmaffs_splicing.cpp first."
        )
    k_c = np.ascontiguousarray(k_inc, dtype=np.float64)
    n_c = np.ascontiguousarray(n_tot, dtype=np.float64)
    qf_c = np.ascontiguousarray(q_full, dtype=np.float64)
    qn_arr = np.asarray(q_null, dtype=np.float64)
    rho_c = np.ascontiguousarray(rho, dtype=np.float64)
    if k_c.ndim != 2 or n_c.ndim != 2 or k_c.shape != n_c.shape:
        raise ValueError(f"k_inc {k_c.shape} and n_tot {n_c.shape} must be matching 2D arrays.")
    e_count, m = k_c.shape
    f = qf_c.shape[1]
    if qf_c.shape != (m, f) or qn_arr.shape != (m, f - 1):
        raise ValueError(f"Incompatible q_full {qf_c.shape} or q_null {qn_arr.shape} for m={m}.")
    if rho_c.ndim == 1:
        if rho_c.shape != (e_count,):
            raise ValueError(f"1D rho must have shape ({e_count},), got {rho_c.shape}.")
        rho_2d = 0
    elif rho_c.ndim == 2:
        if rho_c.shape != (e_count, m):
            raise ValueError(f"2D rho must have shape ({e_count}, {m}), got {rho_c.shape}.")
        rho_2d = 1
    else:
        raise ValueError(f"rho must be 1D or 2D, got ndim={rho_c.ndim}.")

    qn_c = np.ascontiguousarray(qn_arr, dtype=np.float64) if f > 1 else None
    bn_c = np.ascontiguousarray(bmask_null, dtype=np.uint8) if bmask_null is not None else None
    bf_c = np.ascontiguousarray(bmask_full, dtype=np.uint8) if bmask_full is not None else None
    if bn_c is not None and bn_c.shape != (e_count, m):
        raise ValueError(f"bmask_null shape {bn_c.shape} != ({e_count}, {m}).")
    if bf_c is not None and bf_c.shape != (e_count, m):
        raise ValueError(f"bmask_full shape {bf_c.shape} != ({e_count}, {m}).")

    out_ll_null = np.empty(e_count, dtype=np.float64)
    out_ll_full = np.empty(e_count, dtype=np.float64)
    out_lrt = np.empty(e_count, dtype=np.float64)
    out_pi_null = np.empty((e_count, m), dtype=np.float64)
    out_pi_full = np.empty((e_count, m), dtype=np.float64)
    out_conv = np.empty(e_count, dtype=np.uint8)

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    rc = lib.quickmaffs_bb_profile_lrt_f64(
        k_c.ctypes.data_as(c_f64_p),
        n_c.ctypes.data_as(c_f64_p),
        qf_c.ctypes.data_as(c_f64_p),
        qn_c.ctypes.data_as(c_f64_p) if qn_c is not None else c_f64_p(),
        rho_c.ctypes.data_as(c_f64_p),
        bn_c.ctypes.data_as(c_u8_p) if bn_c is not None else c_u8_p(),
        bf_c.ctypes.data_as(c_u8_p) if bf_c is not None else c_u8_p(),
        int(e_count),
        int(m),
        int(f),
        int(rho_2d),
        int(max_iter),
        float(tol),
        int(n_threads),
        out_ll_null.ctypes.data_as(c_f64_p),
        out_ll_full.ctypes.data_as(c_f64_p),
        out_lrt.ctypes.data_as(c_f64_p),
        out_pi_null.ctypes.data_as(c_f64_p),
        out_pi_full.ctypes.data_as(c_f64_p),
        out_conv.ctypes.data_as(c_u8_p),
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_bb_profile_lrt_f64 failed with status {rc}")

    return {
        "ll_null": out_ll_null,
        "ll_full": out_ll_full,
        "lrt": out_lrt,
        "pi_null": out_pi_null,
        "pi_full": out_pi_full,
        "converged": out_conv.astype(bool),
    }
