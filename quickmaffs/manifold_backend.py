"""Zero-SciPy Native C++20 Manifold, Pairwise-Hodge & Asymmetric ASH Backend.

Provides ctypes bindings to ``libquickmaffs_manifold`` (``libquickmaffs_manifold.so`` /
``.dylib`` / ``.dll``) discovered via ``quickmaffs._native_loader``, together with
exact pure-NumPy reference fallbacks matching the C++20 kernels to `< 1e-9` (and
`< 1e-8` on full Block-Schur paired CR2 fits).

Zero SciPy imports anywhere in this module.

Attribution
-----------
The Pairwise-Hodge signed-NB-deviance spike-and-slab shift estimator, single-pass
64-bit CSR micro-stratum accumulator, Block-Schur paired 2-pole elimination, and
asymmetric unimodal scale-mixture NPMLE shrinkage (Gaussian likelihoods with
half-normal slabs, using Student-t-equivalent effective SEs from Python) are inspired
by Alexander Tarashansky / OpenEvidence ``isocline`` (MIT License,
https://github.com/openevidence/isocline). QuickMAFFS extends these algorithms with
exact ``O(D p^2 + p^3)`` donor-level Bell-McCaffrey CR2 sandwich variance and
Satterthwaite ``df_bm``, strict donor identifiability / separation / leverage-one
gating (``testable``), exact log-space ASH tail likelihoods with 24-term Laplace
continued-fraction truncated-normal moments and centred Law-of-Total-Variance SDs,
canonical antisymmetric Pairwise-Hodge evaluation, incremental chunk-streaming CSR
accumulation (``reset_outputs=False``) with bounds validation, column-equilibrated QR
affine/unit-scale invariance, and a zero-SciPy implementation.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from ._native_loader import find_native_library

__all__ = [
    "accumulate_csr_strata",
    "active_manifold_backend_path",
    "asymmetric_ash_em",
    "has_manifold_native",
    "manifold_native_isa",
    "paired_schur_cr2",
    "pairwise_hodge_shifts",
]

_INV_SQRT_2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_LOG_2PI: float = math.log(2.0 * math.pi)
_LOG_2: float = math.log(2.0)
_SLAB_VARS_PAIR: np.ndarray = np.array(
    [1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0],
    dtype=np.float64,
)
_I32_MAX: int = (1 << 31) - 1
_I64_MAX: int = (1 << 63) - 1


# ---------------------------------------------------------------------------
# Native Library Discovery & C-ABI Binding
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _find_manifold_library_path(env_override: str, native_dir: str) -> Path | None:
    _ = (env_override, native_dir)
    return find_native_library(
        "libquickmaffs_manifold.so",
        env_var="QUICKMAFFS_MANIFOLD_SO",
        required_symbol="quickmaffs_pairwise_hodge_shifts_f64",
        verify_load=True,
    )


def _current_library_path() -> Path | None:
    return _find_manifold_library_path(
        os.environ.get("QUICKMAFFS_MANIFOLD_SO", "").strip(),
        os.environ.get("QUICKMAFFS_NATIVE_DIR", "").strip(),
    )


@lru_cache(maxsize=None)
def _bind_manifold_library(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i64 = ctypes.c_int64
    c_int = ctypes.c_int
    c_f64 = ctypes.c_double

    lib.quickmaffs_manifold_isa_level.argtypes = []
    lib.quickmaffs_manifold_isa_level.restype = c_int

    lib.quickmaffs_pairwise_hodge_shifts_f64.argtypes = [
        c_i64,    # D
        c_i64,    # G
        c_i64,    # n_pairs
        c_f64_p,  # C (D, G)
        c_f64_p,  # L (D,)
        c_f64_p,  # k (D,)
        c_f64_p,  # phi (D, G)
        c_i32_p,  # pairs (n_pairs, 2)
        c_int,    # max_iter
        c_int,    # n_threads
        c_f64_p,  # deltas_out
        c_f64_p,  # curvs_out
        c_f64_p,  # pi0_out
        c_f64_p,  # asym_out
    ]
    lib.quickmaffs_pairwise_hodge_shifts_f64.restype = c_int

    lib.quickmaffs_accumulate_csr_strata_f64.argtypes = [
        c_i64,    # N
        c_int,    # K
        c_int,    # D
        c_i64,    # G
        c_i64,    # nnz
        c_f64_p,  # data
        c_i32_p,  # indices
        c_i64_p,  # indptr
        c_i32_p,  # donor
        c_i32_p,  # stratum
        c_f64_p,  # ell
        c_int,    # reset_outputs
        c_int,    # n_threads
        c_f64_p,  # C_out (K, D, G)
        c_f64_p,  # Q_out (K, D, G)
        c_f64_p,  # CYe_out (K, D, G)
        c_f64_p,  # L_out (K, D)
        c_f64_p,  # S2_out (K, D)
        c_f64_p,  # T3_out (K, D)
        c_i64_p,  # cnt_out (K, D)
    ]
    lib.quickmaffs_accumulate_csr_strata_f64.restype = c_int

    lib.quickmaffs_paired_schur_cr2_f64.argtypes = [
        c_i64,    # D
        c_i64,    # G
        c_int,    # p
        c_f64_p,  # Cn (D, G)
        c_f64_p,  # Cp (D, G)
        c_f64_p,  # Ln (D,)
        c_f64_p,  # Lp (D,)
        c_f64_p,  # kn (D,)
        c_f64_p,  # kp (D,)
        c_f64_p,  # phin (D, G)
        c_f64_p,  # phip (D, G)
        c_f64_p,  # X (D, p)
        c_f64_p,  # c_vec (p,)
        c_f64,    # c_huber (must be 0.0)
        c_int,    # max_iter
        c_int,    # n_threads
        c_f64_p,  # beta_out (p, G)
        c_f64_p,  # est_out (G,)
        c_f64_p,  # v_model_out (G,)
        c_f64_p,  # v_cr2_out (G,)
        c_f64_p,  # df_bm_out (G,)
        c_i8_p,   # testable_out (G,)
        c_f64_p,  # wpair_out (D, G)
        c_f64_p,  # sinv_out (G, p, p)
        c_f64_p,  # res_pair_out (D, G)
    ]
    lib.quickmaffs_paired_schur_cr2_f64.restype = c_int

    lib.quickmaffs_asymmetric_ash_em_f64.argtypes = [
        c_i64,    # n_valid
        c_int,    # K
        c_f64_p,  # bv (n_valid,)
        c_f64_p,  # se_eff (n_valid,)
        c_f64_p,  # w_grid (K,)
        c_int,    # max_iter
        c_f64,    # tol
        c_int,    # n_threads
        c_f64_p,  # post_mean_out
        c_f64_p,  # post_sd_out
        c_f64_p,  # lfsr_out
    ]
    lib.quickmaffs_asymmetric_ash_em_f64.restype = c_int

    return lib


def _load_lib() -> ctypes.CDLL | None:
    p = _current_library_path()
    return _bind_manifold_library(p) if p is not None else None


def has_manifold_native() -> bool:
    """Return ``True`` if ``libquickmaffs_manifold`` is loadable."""
    return _load_lib() is not None


def manifold_native_isa() -> int:
    """Return compiled ISA level (`-1` if missing; `0`=scalar, `1`=AVX2, `2`=AVX-512, `3`=NEON)."""
    lib = _load_lib()
    return int(lib.quickmaffs_manifold_isa_level()) if lib is not None else -1


def active_manifold_backend_path() -> str | None:
    """Return the resolved path of the active ``libquickmaffs_manifold`` shared library."""
    p = _current_library_path()
    return str(p) if p is not None else None


def _ptr_f64(arr: np.ndarray | None) -> Any:
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_double)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i8(arr: np.ndarray | None) -> Any:
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_int8)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))


def _ptr_i32(arr: np.ndarray | None) -> Any:
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_int32)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _ptr_i64(arr: np.ndarray | None) -> Any:
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_int64)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Special Helpers Matching C++20 Kernels (Zero SciPy)
# ---------------------------------------------------------------------------


def _mills_tail_cf_vec(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """24-term Laplace continued fraction for Mills ratio at ``t >= 5`` matching C++20."""
    r2 = np.zeros_like(t, dtype=np.float64)
    for j in range(24, 1, -1):
        r2 = float(j) / (t + r2)
    r1 = 1.0 / (t + r2)
    return r1, r2


def _log_norm_cdf_vec(x: np.ndarray) -> np.ndarray:
    """Exact ``log Phi(x)`` matching C++20 `log_norm_cdf` (zero SciPy)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float64)
    flat = arr.ravel()
    out = np.empty(flat.size, dtype=np.float64)

    pos = flat >= 0.0
    if np.any(pos):
        erfc_p = np.fromiter(
            map(math.erfc, (flat[pos] * _INV_SQRT_2).tolist()),
            dtype=np.float64,
            count=int(np.count_nonzero(pos)),
        )
        out[pos] = np.log1p(-0.5 * erfc_p)

    mid = (~pos) & (flat > -5.0)
    if np.any(mid):
        erfc_m = np.fromiter(
            map(math.erfc, (-flat[mid] * _INV_SQRT_2).tolist()),
            dtype=np.float64,
            count=int(np.count_nonzero(mid)),
        )
        out[mid] = np.log(0.5 * erfc_m)

    tail = flat <= -5.0
    if np.any(tail):
        t = -flat[tail]
        inf_m = np.isinf(t)
        nan_m = np.isnan(t)
        fin = ~(inf_m | nan_m)
        res = np.empty(t.size, dtype=np.float64)
        if np.any(fin):
            tf = t[fin]
            r1, _ = _mills_tail_cf_vec(tf)
            res[fin] = -0.5 * _LOG_2PI - 0.5 * tf * tf - np.log(tf + r1)
        if np.any(inf_m):
            res[inf_m] = -np.inf
        if np.any(nan_m):
            res[nan_m] = np.nan
        out[tail] = res

    return out.reshape(arr.shape)


def _trunc_norm_pos_moments_vec(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standardized moments ``(E[Z|Z>0], Var[Z|Z>0])`` for ``Z ~ N(a, 1)`` matching C++20."""
    arr = np.asarray(a, dtype=np.float64)
    flat = arr.ravel()
    mean_std = np.empty(flat.size, dtype=np.float64)
    var_std = np.empty(flat.size, dtype=np.float64)

    hi = flat > -5.0
    if np.any(hi):
        ah = flat[hi]
        cdf = np.empty(ah.size, dtype=np.float64)
        p_m = ah >= 0.0
        if np.any(p_m):
            erfc_p = np.fromiter(
                map(math.erfc, (ah[p_m] * _INV_SQRT_2).tolist()),
                dtype=np.float64,
                count=int(np.count_nonzero(p_m)),
            )
            cdf[p_m] = 1.0 - 0.5 * erfc_p
        n_m = ~p_m
        if np.any(n_m):
            erfc_n = np.fromiter(
                map(math.erfc, (-ah[n_m] * _INV_SQRT_2).tolist()),
                dtype=np.float64,
                count=int(np.count_nonzero(n_m)),
            )
            cdf[n_m] = 0.5 * erfc_n
        pdf = _INV_SQRT_2PI * np.exp(-0.5 * ah * ah)
        lam = np.where(cdf > 0.0, pdf / np.where(cdf > 0.0, cdf, 1.0), 0.0)
        mean_std[hi] = np.maximum(ah + lam, 0.0)
        var_std[hi] = np.clip(1.0 - lam * (lam + ah), 0.0, 1.0)

    lo = ~hi
    if np.any(lo):
        t = -flat[lo]
        r1, r2 = _mills_tail_cf_vec(t)
        mean_std[lo] = r1
        var_std[lo] = np.clip(r1 * (r2 - r1), 0.0, 1.0)

    return mean_std.reshape(arr.shape), var_std.reshape(arr.shape)


def _half_sample_mode_1d(x: np.ndarray) -> float:
    """Robertson-Cryer 1-D half-sample mode matching C++20 `half_sample_mode_inplace`."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n <= 0:
        return 0.0
    xs = np.sort(arr)
    lo = 0
    while n > 3:
        h = (n + 1) // 2
        widths = xs[lo + h - 1 : lo + n] - xs[lo : lo + n - h + 1]
        best_j = int(np.argmin(widths))
        lo += best_j
        n = h
    if n == 1:
        return float(xs[lo])
    if n == 2:
        return float(0.5 * (xs[lo] + xs[lo + 1]))
    d_lo = float(xs[lo + 1] - xs[lo])
    d_hi = float(xs[lo + 2] - xs[lo + 1])
    if d_lo < d_hi:
        return float(0.5 * (xs[lo] + xs[lo + 1]))
    if d_hi < d_lo:
        return float(0.5 * (xs[lo + 1] + xs[lo + 2]))
    return float(xs[lo + 1])


def _nb_unit_dev_vec(c: np.ndarray, mu: np.ndarray, k: float, phi: np.ndarray) -> np.ndarray:
    """Scaled NB / Poisson unit deviance matching C++20 `nb_unit_dev`."""
    mu_s = np.maximum(mu, 1e-300)
    k_s = max(float(k), 1e-300)
    p_s = np.maximum(phi, 0.0)
    c_s = np.where(c > 0.0, c, 0.0)
    out = np.zeros_like(c_s)

    pois = (p_s == 0.0) | (p_s * np.maximum(c_s, mu_s) < 1e-12 * k_s)
    if np.any(pois):
        cp = c_s[pois]
        mp = mu_s[pois]
        res_p = np.empty_like(cp)
        z_m = cp <= 0.0
        res_p[z_m] = (2.0 * mp[z_m]) / k_s
        nz = ~z_m
        if np.any(nz):
            cn, mn = cp[nz], mp[nz]
            diff = cn - mn
            u = diff / mn
            au = np.abs(u)
            tiny = au < 1e-4
            res_nz = np.empty_like(cn)
            if np.any(tiny):
                ut = u[tiny]
                u2 = ut * ut
                poly = 1.0 - ut / 3.0 + u2 / 6.0 - (u2 * ut) / 10.0
                res_nz[tiny] = np.maximum((diff[tiny] ** 2) / (k_s * mn[tiny]) * poly, 0.0)
            reg = ~tiny
            if np.any(reg):
                cr, mr, dr, ur, aur = cn[reg], mn[reg], diff[reg], u[reg], au[reg]
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_r = np.where(aur < 0.5, np.log1p(np.where(aur < 0.5, ur, 0.0)), np.log(cr) - np.log(mr))
                res_nz[reg] = np.maximum(2.0 * (cr * log_r - dr) / k_s, 0.0)
            res_p[nz] = res_nz
        out[pois] = res_p

    nb = ~pois
    if np.any(nb):
        cn = c_s[nb]
        mn = mu_s[nb]
        pn = p_s[nb]
        res_nb = np.empty_like(cn)
        z_m = cn <= 0.0
        if np.any(z_m):
            res_nb[z_m] = np.maximum((2.0 / pn[z_m]) * np.log1p((pn[z_m] * mn[z_m]) / k_s), 0.0)
        nz = ~z_m
        if np.any(nz):
            c1, m1, p1 = cn[nz], mn[nz], pn[nz]
            r = k_s / p1
            diff = c1 - m1
            u = diff / m1
            v_rel = diff / (m1 + r)
            au = np.abs(u)
            av = np.abs(v_rel)
            tiny = au < 1e-4
            res_nz = np.empty_like(c1)
            if np.any(tiny):
                ut, vt = u[tiny], v_rel[tiny]
                uv = ut + vt
                u2, v2 = ut * ut, vt * vt
                poly = 1.0 - uv / 3.0 + (u2 + ut * vt + v2) / 6.0 - uv * (u2 + v2) / 10.0
                denom = m1[tiny] * (k_s + p1[tiny] * m1[tiny])
                res_nz[tiny] = np.maximum((diff[tiny] ** 2 / denom) * poly, 0.0)
            reg = ~tiny
            if np.any(reg):
                cr, mr, rr = c1[reg], m1[reg], r[reg]
                ur, vr, aur, avr = u[reg], v_rel[reg], au[reg], av[reg]
                with np.errstate(divide="ignore", invalid="ignore"):
                    lc = np.where(aur < 0.5, np.log1p(np.where(aur < 0.5, ur, 0.0)), np.log(cr) - np.log(mr))
                    lcr = np.where(
                        avr < 0.5,
                        np.log1p(np.where(avr < 0.5, vr, 0.0)),
                        np.log(cr + rr) - np.log(mr + rr),
                    )
                res_nz[reg] = np.maximum(2.0 * (cr * lc - (cr + rr) * lcr) / k_s, 0.0)
            res_nb[nz] = res_nz
        out[nb] = res_nb

    return out


def _invert_sym_pd_strict_numpy(A_in: np.ndarray) -> tuple[np.ndarray | None, bool]:
    """Strict Cholesky inversion with zero ridge fallback matching C++20 `invert_sym_pd`."""
    p = A_in.shape[0]
    if p <= 0:
        return None, False
    diag = np.diag(A_in)
    if not np.all(np.isfinite(A_in)) or not np.all(diag > 0.0):
        return None, False
    max_diag = float(np.max(diag))
    if not (max_diag > 0.0) or not math.isfinite(max_diag):
        return None, False

    piv_tol = 1e-12 * max_diag
    L = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        for j in range(i + 1):
            s = float(A_in[i, j]) - float(np.dot(L[i, :j], L[j, :j]))
            if i == j:
                if not (s > piv_tol) or not math.isfinite(s):
                    return None, False
                L[i, j] = math.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    Linv = np.linalg.solve(L, np.eye(p, dtype=np.float64))
    inv = Linv.T @ Linv
    if not np.all(np.isfinite(inv)):
        return None, False
    return 0.5 * (inv + inv.T), True


# ---------------------------------------------------------------------------
# 1. Pairwise-Hodge Signed NB Deviance Spike-and-Slab Shift Quasi-Scoring
# ---------------------------------------------------------------------------


def _pairwise_hodge_shifts_numpy(
    C: np.ndarray,
    L: np.ndarray,
    k: np.ndarray,
    phi: np.ndarray,
    pairs: np.ndarray,
    *,
    max_iter: int = 40,
) -> dict[str, np.ndarray]:
    D, G = C.shape
    n_pairs = pairs.shape[0]
    deltas_out = np.zeros(n_pairs, dtype=np.float64)
    curvs_out = np.zeros(n_pairs, dtype=np.float64)
    pi0_out = np.ones(n_pairs, dtype=np.float64)
    asym_out = np.zeros(n_pairs, dtype=np.float64)

    vt = 1.0 + _SLAB_VARS_PAIR
    log_vt = np.log(vt)
    sphi = np.sqrt(_SLAB_VARS_PAIR / vt)

    # Precompute canonical donor signatures (L, sum C^2, max C, idx) matching C++20
    pos_c = np.where(np.isfinite(C) & (C > 0.0), C, 0.0)
    sum_c2 = np.sum(pos_c * pos_c, axis=1)
    max_c = np.max(pos_c, axis=1) if G > 0 else np.zeros(D, dtype=np.float64)
    sigs = [(float(L[d]), float(sum_c2[d]), float(max_c[d]), d) for d in range(D)]

    for pi_idx in range(n_pairs):
        d1 = int(pairs[pi_idx, 0])
        d2 = int(pairs[pi_idx, 1])
        if (
            d1 < 0
            or d1 >= D
            or d2 < 0
            or d2 >= D
            or d1 == d2
            or not (math.isfinite(float(L[d1])) and float(L[d1]) > 0.0)
            or not (math.isfinite(float(L[d2])) and float(L[d2]) > 0.0)
            or not (math.isfinite(float(k[d1])) and float(k[d1]) > 0.0)
            or not (math.isfinite(float(k[d2])) and float(k[d2]) > 0.0)
        ):
            continue

        swapped = False
        if sigs[d2] < sigs[d1]:
            d1, d2 = d2, d1
            swapped = True

        L1 = float(L[d1])
        L2 = float(L[d2])
        k1 = float(k[d1])
        k2 = float(k[d2])
        log_L1 = math.log(L1)
        log_L2 = math.log(L2)
        log_L_ratio = log_L1 - log_L2

        c1_all = C[d1]
        c2_all = C[d2]
        ok_g = np.isfinite(c1_all) & np.isfinite(c2_all) & (c1_all >= 0.0) & (c2_all >= 0.0)
        act = ok_g & ((c1_all + c2_all) > 0.0)
        Ga = int(np.count_nonzero(act))
        if Ga < 5:
            pi0_out[pi_idx] = 1.0
            continue

        y1 = c1_all[act]
        y2 = c2_all[act]
        p1_raw = phi[d1, act]
        p2_raw = phi[d2, act]
        p1 = np.where(np.isfinite(p1_raw) & (p1_raw > 0.0), p1_raw, 0.0)
        p2 = np.where(np.isfinite(p2_raw) & (p2_raw > 0.0), p2_raw, 0.0)
        S = y1 + y2

        both_pos = (y1 > 0.0) & (y2 > 0.0)
        n_both = int(np.count_nonzero(both_pos))
        if n_both == 0:
            pi0_out[pi_idx] = 0.0
            continue

        if n_both >= 10:
            lr = (np.log(y1[both_pos]) - log_L1) - (np.log(y2[both_pos]) - log_L2)
            delta = _half_sample_mode_1d(lr)
        else:
            delta = 0.0
        delta = max(-20.0 - log_L_ratio, min(20.0 - log_L_ratio, delta))

        pi0 = 0.65
        pi_pos = np.full(8, 0.35 / 16.0, dtype=np.float64)
        pi_neg = np.full(8, 0.35 / 16.0, dtype=np.float64)
        inv_Ga = 1.0 / float(Ga)

        def _eval_e_step(cur_delta: float, cur_pi0: float, cur_pos: np.ndarray, cur_neg: np.ndarray):
            eta = max(-20.0, min(20.0, log_L_ratio + cur_delta))
            p = 1.0 / (1.0 + math.exp(-eta))
            q = 1.0 - p

            mu1 = np.maximum(p * S, 1e-300)
            mu2 = np.maximum(q * S, 1e-300)
            dev_pair = _nb_unit_dev_vec(y1, mu1, k1, p1) + _nb_unit_dev_vec(y2, mu2, k2, p2)
            resid = q * y1 - p * y2
            z = np.where(resid >= 0.0, 1.0, -1.0) * np.sqrt(np.maximum(dev_pair, 0.0))
            z2 = z * z

            l0 = math.log(cur_pi0) - 0.5 * _LOG_2PI - 0.5 * z2
            log_base = _LOG_2 - 0.5 * _LOG_2PI - 0.5 * log_vt[None, :] - 0.5 * (z2[:, None] / vt[None, :])
            arg = z[:, None] * sphi[None, :]
            lp = np.log(cur_pos)[None, :] + log_base + _log_norm_cdf_vec(arg)
            ln = np.log(cur_neg)[None, :] + log_base + _log_norm_cdf_vec(-arg)

            all_l = np.concatenate([l0[:, None], lp, ln], axis=1)
            max_lv = np.max(all_l, axis=1, keepdims=True)
            e_all = np.exp(all_l - max_lv)
            inv_sum = 1.0 / np.sum(e_all, axis=1)
            r0 = e_all[:, 0] * inv_sum
            r_pos = e_all[:, 1:9] * inv_sum[:, None]
            r_neg = e_all[:, 9:] * inv_sum[:, None]

            w1 = mu1 / (k1 + p1 * mu1)
            w2 = mu2 / (k2 + p2 * mu2)
            w_sum = w1 + w2
            w_pair = np.where(w_sum > 0.0, (w1 * w2) / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)
            sc_delta = w_pair * (y1 / mu1 - y2 / mu2)
            out_curv = float(np.sum(r0 * w_pair))
            out_grad = float(np.sum(r0 * sc_delta))
            return float(np.sum(r0)), np.sum(r_pos, axis=0), np.sum(r_neg, axis=0), out_grad, out_curv

        def _update_weights(sum_r0: float, sum_pos: np.ndarray, sum_neg: np.ndarray) -> tuple[float, float]:
            nonlocal pi0, pi_pos, pi_neg
            new_pi0 = float(np.clip(sum_r0 * inv_Ga, 0.05, 0.999))
            new_pos = np.maximum(sum_pos * inv_Ga, 1e-6)
            new_neg = np.maximum(sum_neg * inv_Ga, 1e-6)
            slab_sum = float(np.sum(new_pos) + np.sum(new_neg))
            slab_scale = (1.0 - new_pi0) / slab_sum
            new_pos *= slab_scale
            new_neg *= slab_scale
            d_pi0 = abs(new_pi0 - pi0)
            max_dpi = max(
                d_pi0,
                float(np.max(np.abs(new_pos - pi_pos))),
                float(np.max(np.abs(new_neg - pi_neg))),
            )
            pi0 = new_pi0
            pi_pos = new_pos
            pi_neg = new_neg
            return max_dpi, d_pi0

        curv = 0.0
        hit_boundary = False
        for it in range(max_iter):
            sum_r0, sum_pos, sum_neg, grad, curv = _eval_e_step(delta, pi0, pi_pos, pi_neg)
            max_dpi, d_pi0 = _update_weights(sum_r0, sum_pos, sum_neg)
            if not (curv > 0.0) or not math.isfinite(curv) or not math.isfinite(grad):
                curv = 0.0
                break
            raw_step = max(-1.0, min(1.0, grad / curv))
            eta_cur = log_L_ratio + delta
            eta_next = max(-20.0, min(20.0, eta_cur + raw_step))
            actual_step = eta_next - eta_cur
            delta += actual_step
            if (eta_next >= 20.0 - 1e-12 and grad > 0.0) or (eta_next <= -20.0 + 1e-12 and grad < 0.0):
                hit_boundary = True
                break
            if it >= 2 and abs(actual_step) < 1e-6 and d_pi0 < 1e-3 and max_dpi < 1e-2:
                break

        if hit_boundary:
            curv = 0.0
        else:
            sum_r0, sum_pos, sum_neg, _, curv = _eval_e_step(delta, pi0, pi_pos, pi_neg)
            _update_weights(sum_r0, sum_pos, sum_neg)
            if not math.isfinite(curv) or curv < 0.0:
                curv = 0.0

        asym = float(np.sum(pi_pos) - np.sum(pi_neg))
        if swapped:
            delta = -delta
            asym = -asym

        deltas_out[pi_idx] = delta
        curvs_out[pi_idx] = curv
        pi0_out[pi_idx] = pi0
        asym_out[pi_idx] = asym

    return {
        "deltas": deltas_out,
        "curvs": curvs_out,
        "pi0": pi0_out,
        "asym": asym_out,
    }


def pairwise_hodge_shifts(
    C: np.ndarray,
    L: np.ndarray,
    k: np.ndarray,
    phi: np.ndarray,
    pairs: np.ndarray,
    *,
    max_iter: int = 40,
    n_threads: int = 0,
    use_native: bool = True,
) -> dict[str, np.ndarray]:
    """Compute canonical antisymmetric Pairwise-Hodge shift estimates.

    Parameters
    ----------
    C : ndarray of shape (D, G)
        Donor-by-gene count matrix.
    L : ndarray of shape (D,)
        Donor library sizes / exposures.
    k : ndarray of shape (D,)
        Donor NB quasi-scale factor (typically ones for bulk/pseudobulk).
    phi : ndarray of shape (D, G) or (G,)
        Negative binomial overdispersion matrix (broadcast if 1-D or scalar).
    pairs : ndarray of shape (n_pairs, 2)
        Integer donor index pairs ``(d1, d2)``.
    max_iter : int, default=40
        Maximum quasi-scoring iterations per donor pair.
    n_threads : int, default=0
        OpenMP thread count (`0` uses runtime default).
    use_native : bool, default=True
        Use compiled C++20 ``libquickmaffs_manifold`` when available.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with keys ``"deltas"``, ``"curvs"``, ``"pi0"``, ``"asym"``.
    """
    C_c = np.ascontiguousarray(C, dtype=np.float64)
    if C_c.ndim != 2:
        raise ValueError(f"C must be 2-D (D, G), got shape {C_c.shape}.")
    D, G = C_c.shape
    L_c = np.ascontiguousarray(L, dtype=np.float64).reshape(-1)
    k_c = np.ascontiguousarray(k, dtype=np.float64).reshape(-1)
    if L_c.shape != (D,) or k_c.shape != (D,):
        raise ValueError(f"L and k must have length D={D}, got {L_c.shape} and {k_c.shape}.")
    phi_arr = np.asarray(phi, dtype=np.float64)
    if phi_arr.ndim == 1 and phi_arr.shape == (G,):
        phi_c = np.ascontiguousarray(np.broadcast_to(phi_arr[None, :], (D, G)), dtype=np.float64)
    elif phi_arr.ndim == 0:
        phi_c = np.full((D, G), float(phi_arr), dtype=np.float64)
    elif phi_arr.shape == (D, G):
        phi_c = np.ascontiguousarray(phi_arr, dtype=np.float64)
    else:
        raise ValueError(f"phi must have shape ({D}, {G}) or ({G},), got {phi_arr.shape}.")

    pairs_c = np.ascontiguousarray(pairs, dtype=np.int32)
    if pairs_c.size == 0:
        pairs_c = pairs_c.reshape(0, 2)
    if pairs_c.ndim != 2 or pairs_c.shape[1] != 2:
        raise ValueError(f"pairs must have shape (n_pairs, 2), got {pairs_c.shape}.")
    n_pairs = pairs_c.shape[0]
    max_iter_i = int(max_iter) if int(max_iter) > 0 else 40

    if n_pairs == 0:
        return {
            "deltas": np.empty(0, dtype=np.float64),
            "curvs": np.empty(0, dtype=np.float64),
            "pi0": np.empty(0, dtype=np.float64),
            "asym": np.empty(0, dtype=np.float64),
        }
    if D == 0 or G == 0:
        return {
            "deltas": np.zeros(n_pairs, dtype=np.float64),
            "curvs": np.zeros(n_pairs, dtype=np.float64),
            "pi0": np.ones(n_pairs, dtype=np.float64),
            "asym": np.zeros(n_pairs, dtype=np.float64),
        }

    lib = _load_lib() if use_native else None
    if lib is not None:
        deltas_out = np.empty(n_pairs, dtype=np.float64)
        curvs_out = np.empty(n_pairs, dtype=np.float64)
        pi0_out = np.empty(n_pairs, dtype=np.float64)
        asym_out = np.empty(n_pairs, dtype=np.float64)
        rc = lib.quickmaffs_pairwise_hodge_shifts_f64(
            D,
            G,
            n_pairs,
            _ptr_f64(C_c),
            _ptr_f64(L_c),
            _ptr_f64(k_c),
            _ptr_f64(phi_c),
            _ptr_i32(pairs_c),
            max_iter_i,
            int(n_threads),
            _ptr_f64(deltas_out),
            _ptr_f64(curvs_out),
            _ptr_f64(pi0_out),
            _ptr_f64(asym_out),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_pairwise_hodge_shifts_f64 failed with rc={rc}.")
        return {
            "deltas": deltas_out,
            "curvs": curvs_out,
            "pi0": pi0_out,
            "asym": asym_out,
        }

    return _pairwise_hodge_shifts_numpy(C_c, L_c, k_c, phi_c, pairs_c, max_iter=max_iter_i)


# ---------------------------------------------------------------------------
# 2. Single-Pass / Incremental Chunk-Streaming 64-Bit CSR Strata Accumulator
# ---------------------------------------------------------------------------


def _validate_csr_inputs(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    K: int,
    D: int,
    G: int,
) -> int:
    if K <= 0 or D <= 0 or G <= 0 or G > _I32_MAX:
        raise ValueError(f"Invalid dimensions K={K}, D={D}, G={G}.")
    if K * D * G > _I64_MAX // 8:
        raise ValueError(f"Buffer dimensions K*D*G={K * D * G} overflow 64-bit byte bounds.")
    nnz = int(min(data.size, indices.size))
    if data.size != indices.size:
        raise ValueError(f"data ({data.size}) and indices ({indices.size}) must have equal length.")
    if indptr.size < 1:
        raise ValueError("indptr must have length N + 1 >= 1.")
    if int(indptr[0]) < 0 or int(indptr[0]) > nnz:
        raise ValueError(f"indptr[0]={int(indptr[0])} out of bounds [0, {nnz}].")
    if indptr.size > 1:
        diffs = np.diff(indptr)
        if np.any(diffs < 0) or int(indptr[-1]) > nnz:
            raise ValueError("CSR indptr must be non-decreasing and bounded by nnz.")
    return nnz


def _prepare_strata_state(
    K: int,
    D: int,
    G: int,
    *,
    out_state: dict[str, np.ndarray] | None,
) -> dict[str, np.ndarray]:
    if out_state is None:
        return {
            "C": np.zeros((K, D, G), dtype=np.float64),
            "Q": np.zeros((K, D, G), dtype=np.float64),
            "CYe": np.zeros((K, D, G), dtype=np.float64),
            "L": np.zeros((K, D), dtype=np.float64),
            "S2": np.zeros((K, D), dtype=np.float64),
            "T3": np.zeros((K, D), dtype=np.float64),
            "count": np.zeros((K, D), dtype=np.int64),
        }

    expected = {
        "C": ((K, D, G), np.float64),
        "Q": ((K, D, G), np.float64),
        "CYe": ((K, D, G), np.float64),
        "L": ((K, D), np.float64),
        "S2": ((K, D), np.float64),
        "T3": ((K, D), np.float64),
        "count": ((K, D), np.int64),
    }
    for key, (shape, dtype) in expected.items():
        if key not in out_state:
            raise ValueError(f"out_state is missing required key {key!r}.")
        arr = out_state[key]
        if not isinstance(arr, np.ndarray) or arr.shape != shape or arr.dtype != dtype:
            raise ValueError(
                f"out_state[{key!r}] must be an ndarray of shape {shape} and dtype {dtype}, "
                f"got {type(arr).__name__} shape={getattr(arr, 'shape', None)} dtype={getattr(arr, 'dtype', None)}."
            )
        if not arr.flags.c_contiguous:
            raise ValueError(f"out_state[{key!r}] must be C-contiguous for in-place accumulation.")
        if not arr.flags.writeable:
            raise ValueError(f"out_state[{key!r}] must be writable for in-place accumulation.")
    return out_state


def _validate_and_narrow_i32(
    arr: Any,
    name: str,
    upper_bound: int,
) -> np.ndarray:
    """Validate raw integer bounds BEFORE narrowing to ``int32`` (prevents ``2**32 -> 0`` wrap)."""
    raw = np.asarray(arr).reshape(-1)
    if raw.dtype.kind not in ("i", "u"):
        raise ValueError(f"{name} must have an integer dtype, got {raw.dtype}.")
    if raw.size > 0:
        min_v = int(np.min(raw))
        max_v = int(np.max(raw))
        if min_v < 0 or max_v >= upper_bound or max_v > _I32_MAX:
            raise ValueError(
                f"{name} values must lie in [0, {min(upper_bound, _I32_MAX + 1)}), "
                f"got range [{min_v}, {max_v}]."
            )
    return np.ascontiguousarray(raw, dtype=np.int32)


def _preflight_count_overflow(
    donor_c: np.ndarray,
    stratum_c: np.ndarray,
    K: int,
    D: int,
    state: dict[str, np.ndarray],
) -> None:
    """Preflight int64 count overflow BEFORE mutating any output buffer."""
    N = int(donor_c.size)
    if N == 0:
        return
    cur_cnt = state["count"].ravel()
    if int(np.max(cur_cnt)) <= _I64_MAX - N:
        return
    valid_cell = (stratum_c >= 0) & (stratum_c < K) & (donor_c >= 0) & (donor_c < D)
    if not np.any(valid_cell):
        return
    bv = stratum_c[valid_cell].astype(np.int64) * D + donor_c[valid_cell].astype(np.int64)
    add_cnt = np.bincount(bv, minlength=K * D).astype(np.int64)
    if np.any(cur_cnt > _I64_MAX - add_cnt):
        raise OverflowError("accumulate_csr_strata count accumulator would overflow int64.")


def _accumulate_csr_strata_numpy(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    donor_idx: np.ndarray,
    stratum_idx: np.ndarray,
    ell: np.ndarray,
    K: int,
    D: int,
    G: int,
    *,
    reset_outputs: bool,
    state: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    if reset_outputs:
        for key in ("C", "Q", "CYe", "L", "S2", "T3", "count"):
            state[key].fill(0)

    N = donor_idx.size
    if N == 0:
        return state

    KD = K * D
    valid_cell = (
        (stratum_idx >= 0) & (stratum_idx < K) & (donor_idx >= 0) & (donor_idx < D)
    )
    if not np.any(valid_cell):
        return state

    b_cell = stratum_idx.astype(np.int64) * D + donor_idx.astype(np.int64)
    bv = b_cell[valid_cell]
    ev = ell[valid_cell]

    state["L"].ravel()[:] += np.bincount(bv, weights=ev, minlength=KD)
    state["S2"].ravel()[:] += np.bincount(bv, weights=ev * ev, minlength=KD)
    state["T3"].ravel()[:] += np.bincount(bv, weights=ev * ev * ev, minlength=KD)
    state["count"].ravel()[:] += np.bincount(bv, minlength=KD).astype(np.int64)

    C_flat = state["C"].reshape(KD, G)
    Q_flat = state["Q"].reshape(KD, G)
    CYe_flat = state["CYe"].reshape(KD, G)

    lengths = np.diff(indptr)
    total_nz = int(np.sum(lengths))
    if total_nz == 0:
        return state

    start0 = int(indptr[0])
    endN = int(indptr[N])
    d_slice = data[start0:endN]
    g_slice = indices[start0:endN]
    cell_of_nz = np.repeat(np.arange(N, dtype=np.int64), lengths)

    ok_nz = valid_cell[cell_of_nz] & (g_slice >= 0) & (g_slice < G)
    if np.any(ok_nz):
        c_ok = cell_of_nz[ok_nz]
        b_ok = b_cell[c_ok]
        g_ok = g_slice[ok_nz].astype(np.int64)
        v_ok = d_slice[ok_nz]
        e_ok = ell[c_ok]
        np.add.at(C_flat, (b_ok, g_ok), v_ok)
        np.add.at(Q_flat, (b_ok, g_ok), v_ok * v_ok)
        np.add.at(CYe_flat, (b_ok, g_ok), v_ok * e_ok)
    return state


def accumulate_csr_strata(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    donor_idx: np.ndarray,
    stratum_idx: np.ndarray,
    ell: np.ndarray,
    K: int,
    D: int,
    G: int,
    *,
    reset_outputs: bool = True,
    out_state: dict[str, np.ndarray] | None = None,
    n_threads: int = 0,
    use_native: bool = True,
) -> dict[str, np.ndarray]:
    """Single-pass or incremental chunk-streaming 64-bit CSR micro-stratum accumulator.

    Validates all CSR offset bounds and dimensions before touching output buffers.
    When ``reset_outputs=False`` and an existing ``out_state`` dictionary is supplied,
    accumulates directly into ``out_state`` in-place across arbitrary cell chunks.
    """
    K_i, D_i, G_i = int(K), int(D), int(G)
    if K_i <= 0 or D_i <= 0 or G_i <= 0 or K_i > _I32_MAX or D_i > _I32_MAX or G_i > _I32_MAX:
        raise ValueError(f"Invalid dimensions K={K_i}, D={D_i}, G={G_i}.")

    indptr_raw = np.asarray(indptr).reshape(-1)
    if indptr_raw.dtype.kind not in ("i", "u"):
        raise ValueError(f"indptr must have an integer dtype, got {indptr_raw.dtype}.")
    if indptr_raw.size > 0 and (int(np.min(indptr_raw)) < 0 or int(np.max(indptr_raw)) > _I64_MAX):
        raise ValueError("CSR indptr contains out-of-range int64 offsets.")
    indptr_c = np.ascontiguousarray(indptr_raw, dtype=np.int64)
    data_c = np.ascontiguousarray(data, dtype=np.float64).reshape(-1)
    indices_c = _validate_and_narrow_i32(indices, "indices", G_i)
    nnz = _validate_csr_inputs(data_c, indices_c, indptr_c, K_i, D_i, G_i)

    N = int(indptr_c.size - 1)
    donor_c = _validate_and_narrow_i32(donor_idx, "donor_idx", D_i)
    stratum_c = _validate_and_narrow_i32(stratum_idx, "stratum_idx", K_i)
    ell_c = np.ascontiguousarray(ell, dtype=np.float64).reshape(-1)
    if donor_c.size != N or stratum_c.size != N or ell_c.size != N:
        raise ValueError(
            f"donor_idx ({donor_c.size}), stratum_idx ({stratum_c.size}), and ell ({ell_c.size}) "
            f"must all match N={N} from indptr."
        )

    fresh_alloc = out_state is None
    state = _prepare_strata_state(K_i, D_i, G_i, out_state=out_state)
    need_reset = bool(reset_outputs) and (not fresh_alloc)
    if not need_reset and not fresh_alloc:
        _preflight_count_overflow(donor_c, stratum_c, K_i, D_i, state)

    lib = _load_lib() if use_native else None
    if lib is not None:
        rc = lib.quickmaffs_accumulate_csr_strata_f64(
            N,
            K_i,
            D_i,
            G_i,
            nnz,
            _ptr_f64(data_c),
            _ptr_i32(indices_c),
            _ptr_i64(indptr_c),
            _ptr_i32(donor_c),
            _ptr_i32(stratum_c),
            _ptr_f64(ell_c),
            1 if need_reset else 0,
            int(n_threads),
            _ptr_f64(state["C"]),
            _ptr_f64(state["Q"]),
            _ptr_f64(state["CYe"]),
            _ptr_f64(state["L"]),
            _ptr_f64(state["S2"]),
            _ptr_f64(state["T3"]),
            _ptr_i64(state["count"]),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_accumulate_csr_strata_f64 failed with rc={rc}.")
        return state

    return _accumulate_csr_strata_numpy(
        data_c,
        indices_c,
        indptr_c,
        donor_c,
        stratum_c,
        ell_c,
        K_i,
        D_i,
        G_i,
        reset_outputs=need_reset,
        state=state,
    )


# ---------------------------------------------------------------------------
# 3. Exact O(G * D * p^2) Block-Schur Paired 2-Pole Firth NB + Donor-CR2
# ---------------------------------------------------------------------------


def _resolve_paired_contrast(X: np.ndarray, X0_or_contrast: np.ndarray) -> np.ndarray:
    """Resolve either a 1-D contrast vector ``(p,)`` or a 2-D null design ``X0`` ``(D, p-1)``."""
    D, p = X.shape
    arr = np.asarray(X0_or_contrast, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (p,):
            raise ValueError(f"contrast must have shape ({p},), got {arr.shape}.")
        return arr.copy()
    if arr.ndim == 2 and arr.shape in ((p, 1), (1, p)):
        return arr.reshape(p).copy()
    if arr.ndim == 2 and arr.shape == (D, p - 1):
        if p == 1:
            return np.ones(1, dtype=np.float64)
        if np.allclose(X[:, : p - 1], arr, rtol=1e-10, atol=1e-12):
            c = np.zeros(p, dtype=np.float64)
            c[p - 1] = 1.0
            return c
        Q_full, _ = np.linalg.qr(X, mode="reduced")
        Q_null, _ = np.linalg.qr(arr, mode="reduced")
        P_perp_0 = np.eye(D, dtype=np.float64) - Q_null @ Q_null.T
        proj = P_perp_0 @ Q_full
        u, s, _ = np.linalg.svd(proj, full_matrices=False)
        if s.size == 0 or s[0] <= 1e-12:
            raise ValueError("X0 spans the entire column space of X; contrast is not identifiable.")
        v = u[:, 0]
        c = X.T @ v
        cn = float(np.linalg.norm(c))
        return c / cn if cn > 0.0 else c
    raise ValueError(
        f"X0_or_contrast must have shape ({p},) or ({D}, {p - 1}), got {arr.shape}."
    )


def _equilibrated_qr(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Column-equilibrated QR decomposition ``X = Q @ R`` with ``Q^T Q = D * I_p``."""
    D, p = X.shape
    if D <= p:
        raise ValueError(f"Need D > p active donors, got D={D}, p={p}.")
    if not np.all(np.isfinite(X)):
        raise ValueError("Design matrix X must contain only finite values.")

    col_scale = np.linalg.norm(X, axis=0)
    if np.any(col_scale <= 0.0):
        raise ValueError("Design matrix X contains an all-zero column.")
    X_sc = X / col_scale[None, :]
    Q_0, R_0 = np.linalg.qr(X_sc, mode="reduced")
    diag_abs = np.abs(np.diag(R_0))
    if diag_abs.size < p or float(np.min(diag_abs)) <= 1e-12 * max(float(np.max(diag_abs)), 1.0):
        raise ValueError("Design matrix X is rank-deficient.")

    sgn = np.where(np.diag(R_0) >= 0.0, 1.0, -1.0)
    Q_0 = Q_0 * sgn[None, :]
    R_0 = R_0 * sgn[:, None]

    sqrt_D = math.sqrt(float(D))
    Q = np.ascontiguousarray(Q_0 * sqrt_D, dtype=np.float64)
    R0_inv = np.linalg.solve(R_0, np.eye(p, dtype=np.float64))
    R_inv = (sqrt_D / col_scale)[:, None] * R0_inv
    return Q, R_0, col_scale, R_inv


def _nnls_min_residual_numpy(B_rows: np.ndarray, y: np.ndarray) -> float:
    """Lawson-Hanson active-set NNLS residual min_{w >= 0} ||B^T w - y||_2 (zero SciPy)."""
    m, r = B_rows.shape
    w = np.zeros(m, dtype=np.float64)
    in_P = np.zeros(m, dtype=bool)
    P_idx: list[int] = []

    def _solve_qr(cols: list[int]) -> np.ndarray | None:
        k = len(cols)
        if k == 0 or k > r:
            return None
        A_p = B_rows[cols].T  # (r, k)
        Q_m, R_m = np.linalg.qr(A_p, mode="reduced")
        if R_m.shape[0] < k or float(np.min(np.abs(np.diag(R_m)))) <= 1e-11:
            return None
        qty = Q_m.T @ y
        try:
            s_sol = np.linalg.solve(R_m, qty)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(s_sol)):
            return None
        return s_sol

    max_outer = 5 * m + 60
    for _ in range(max_outer):
        res = y.copy()
        if P_idx:
            res = res - B_rows[P_idx].T @ w[P_idx]
        res_nrm = float(np.linalg.norm(res))
        if res_nrm <= 1e-10:
            return res_nrm
        grad = B_rows @ res
        blocked = np.zeros(m, dtype=bool)
        s_P = None
        while True:
            cand = (~in_P) & (~blocked)
            if not np.any(cand):
                break
            g_masked = np.where(cand, grad, -np.inf)
            best_j = int(np.argmax(g_masked))
            if float(g_masked[best_j]) <= 1e-11:
                break
            P_idx.append(best_j)
            in_P[best_j] = True
            s_try = _solve_qr(P_idx)
            if s_try is None:
                P_idx.pop()
                in_P[best_j] = False
                blocked[best_j] = True
                continue
            s_P = s_try
            break
        if s_P is None:
            return res_nrm

        for _ in range(5 * r + 40):
            if float(np.min(s_P)) > 0.0:
                w[P_idx] = s_P
                break
            neg_mask = s_P <= 0.0
            w_P = w[P_idx]
            denom = w_P - s_P
            ratios = np.where(neg_mask & (denom > 0.0), w_P / np.where(denom > 0.0, denom, 1.0), 1.0)
            alpha = float(np.clip(np.min(ratios), 0.0, 1.0))
            w_new = w_P + alpha * (s_P - w_P)
            next_P: list[int] = []
            for idx_j, wn_val in zip(P_idx, w_new):
                if float(wn_val) <= 1e-14:
                    w[idx_j] = 0.0
                    in_P[idx_j] = False
                else:
                    w[idx_j] = float(wn_val)
                    next_P.append(idx_j)
            P_idx = next_P
            if not P_idx:
                break
            s_P = _solve_qr(P_idx)
            if s_P is None:
                break

    final_res = y - (B_rows[P_idx].T @ w[P_idx] if P_idx else 0.0)
    return float(np.linalg.norm(final_res))


def _is_paired_contrast_separated_numpy(
    Q: np.ndarray,
    cn_g: np.ndarray,
    cp_g: np.ndarray,
    active_w: np.ndarray,
    c_unit: np.ndarray,
) -> bool:
    """Exact Albert-Anderson / Farkas separation check along c_unit (matches C++20)."""
    if not np.any(active_w):
        return True
    int_m = active_w & (cn_g > 0.0) & (cp_g > 0.0)
    n0_m = active_w & (cn_g > 0.0) & (cp_g <= 0.0)
    p0_m = active_w & (cp_g > 0.0) & (cn_g <= 0.0)
    if (not np.any(n0_m)) and (not np.any(p0_m)):
        return False

    X_act = Q[active_w]
    col_s = np.linalg.norm(X_act, axis=0)
    if np.any(~np.isfinite(col_s)) or np.any(col_s <= 1e-15):
        return True
    c_t = c_unit / col_s
    c_nrm = float(np.linalg.norm(c_t))
    if not (c_nrm > 1e-15) or not math.isfinite(c_nrm):
        return True
    c_t = c_t / c_nrm

    p = Q.shape[1]
    if np.any(int_m):
        X_I = Q[int_m] / col_s[None, :]
        M_I = X_I.T @ X_I
        M_I = 0.5 * (M_I + M_I.T)
    else:
        M_I = np.zeros((p, p), dtype=np.float64)

    evals, evecs = np.linalg.eigh(M_I)
    eig_max = max(1.0, float(np.max(evals)))
    null_mask = evals <= 1e-10 * eig_max
    r = int(np.count_nonzero(null_mask))
    if r == 0:
        return False

    U_null = evecs[:, null_mask]
    c_perp = U_null.T @ c_t
    cp_nrm = float(np.linalg.norm(c_perp))
    if cp_nrm <= 1e-7:
        return False
    c_perp = c_perp / cp_nrm

    bnd_rows = []
    bnd_x_nrm = []
    if np.any(p0_m):
        Xp = Q[p0_m] / col_s[None, :]
        bnd_rows.append(Xp @ U_null)
        bnd_x_nrm.append(np.linalg.norm(Xp, axis=1))
    if np.any(n0_m):
        Xn = Q[n0_m] / col_s[None, :]
        bnd_rows.append(-(Xn @ U_null))
        bnd_x_nrm.append(np.linalg.norm(Xn, axis=1))
    if not bnd_rows:
        return True
    B_all = np.vstack(bnd_rows)
    xt_nrm = np.concatenate(bnd_x_nrm)
    bn = np.linalg.norm(B_all, axis=1)
    keep_b = bn > 1e-7 * np.maximum(xt_nrm, 1e-12)
    if not np.any(keep_b):
        return True
    B_rows = B_all[keep_b] / bn[keep_b, None]

    if r == 1:
        v1 = B_rows[:, 0]
        return not (bool(np.any(v1 > 1e-9)) and bool(np.any(v1 < -1e-9)))

    if r == 2:
        q_perp = np.array([-c_perp[1], c_perp[0]], dtype=np.float64)
        proj_c = B_rows @ c_perp
        a1 = B_rows @ q_perp
        for sgn in (1.0, -1.0):
            d0 = sgn * proj_c
            z_lo = -math.inf
            z_hi = math.inf
            ok = True
            for d0_k, a1_k in zip(d0, a1):
                if a1_k > 1e-12:
                    z_lo = max(z_lo, -float(d0_k) / float(a1_k))
                elif a1_k < -1e-12:
                    z_hi = min(z_hi, -float(d0_k) / float(a1_k))
                elif d0_k < -1e-10:
                    ok = False
                    break
            if ok and z_lo <= z_hi + 1e-9:
                return True
        return False

    if _nnls_min_residual_numpy(B_rows, c_perp) > 1e-7:
        return True
    if _nnls_min_residual_numpy(B_rows, -c_perp) > 1e-7:
        return True
    return False


def _paired_schur_cr2_numpy(
    Cn: np.ndarray,
    Cp: np.ndarray,
    Ln: np.ndarray,
    Lp: np.ndarray,
    kn: np.ndarray,
    kp: np.ndarray,
    phin: np.ndarray,
    phip: np.ndarray,
    Q: np.ndarray,
    c_unit: np.ndarray,
    *,
    max_iter: int = 25,
) -> dict[str, np.ndarray]:
    D, G = Cn.shape
    p = Q.shape[1]

    obs_donor = (
        np.isfinite(Ln)
        & (Ln > 0.0)
        & np.isfinite(Lp)
        & (Lp > 0.0)
        & np.isfinite(kn)
        & (kn > 0.0)
        & np.isfinite(kp)
        & (kp > 0.0)
    )
    n_obs_donors = int(np.count_nonzero(obs_donor))
    logLn = np.where(obs_donor, np.log(np.where(obs_donor, Ln, 1.0)), 0.0)
    logLp = np.where(obs_donor, np.log(np.where(obs_donor, Lp, 1.0)), 0.0)

    Q_obs = Q[obs_donor]
    XtX = Q_obs.T @ Q_obs if n_obs_donors > 0 else np.zeros((p, p), dtype=np.float64)
    XtX_inv, inv_ok = _invert_sym_pd_strict_numpy(XtX) if n_obs_donors > p else (None, False)

    beta_out = np.zeros((p, G), dtype=np.float64)
    est_out = np.zeros(G, dtype=np.float64)
    v_model_out = np.full(G, np.nan, dtype=np.float64)
    v_cr2_out = np.full(G, np.nan, dtype=np.float64)
    df_bm_out = np.full(G, np.nan, dtype=np.float64)
    testable_out = np.zeros(G, dtype=bool)
    wpair_out = np.zeros((D, G), dtype=np.float64)
    sinv_out = np.full((G, p, p), np.nan, dtype=np.float64)
    res_pair_out = np.zeros((D, G), dtype=np.float64)

    if not inv_ok or XtX_inv is None:
        return {
            "beta": beta_out,
            "est": est_out,
            "v_model": v_model_out,
            "v_cr2": v_cr2_out,
            "df_bm": df_bm_out,
            "testable": testable_out,
            "w_pair": wpair_out,
            "Sinv": sinv_out,
            "res_pair": res_pair_out,
        }

    obs_f = obs_donor.astype(np.float64)

    for g in range(G):
        cn_g = Cn[:, g]
        cp_g = Cp[:, g]
        if (
            not np.all(np.isfinite(cn_g[obs_donor]))
            or not np.all(np.isfinite(cp_g[obs_donor]))
            or np.any(cn_g[obs_donor] < 0.0)
            or np.any(cp_g[obs_donor] < 0.0)
        ):
            continue

        # P0 #3a: Exclude empty (0, 0) donor pairs throughout IRLS, leverages, and df_bm
        obs_g = obs_donor & ((cn_g + cp_g) > 0.0)
        n_obs_g = int(np.count_nonzero(obs_g))
        tot_n = float(np.sum(cn_g[obs_g]))
        tot_p = float(np.sum(cp_g[obs_g]))
        if tot_n <= 0.0 or tot_p <= 0.0 or n_obs_g < p + 1:
            continue
        Q_nz = Q[obs_g]
        S_nz = Q_nz.T @ Q_nz
        S_nz_inv, nz_ok = _invert_sym_pd_strict_numpy(S_nz)
        if not nz_ok or S_nz_inv is None:
            continue

        pn_raw = phin[:, g]
        pp_raw = phip[:, g]
        pn_g = np.where(np.isfinite(pn_raw) & (pn_raw > 0.0), pn_raw, 0.0)
        pp_g = np.where(np.isfinite(pp_raw) & (pp_raw > 0.0), pp_raw, 0.0)

        yn = np.where(obs_g, np.log(np.where(obs_g, cn_g + 0.5 * kn, 1.0)) - logLn, 0.0)
        yp = np.where(obs_g, np.log(np.where(obs_g, cp_g + 0.5 * kp, 1.0)) - logLp, 0.0)
        alpha = yn.copy()
        ydiff = yp - yn
        obs_gf = obs_g.astype(np.float64)
        beta = S_nz_inv @ (Q.T @ (ydiff * obs_gf))

        fit_ok = True
        converged = False
        last_d_beta = math.inf
        last_d_alpha = math.inf

        for _ in range(max_iter):
            xb = Q @ beta
            eta_n = np.clip(logLn + alpha, -25.0, 25.0)
            eta_p = np.clip(logLp + alpha + xb, -25.0, 25.0)
            mn = np.where(obs_g, np.exp(eta_n), 0.0)
            mp = np.where(obs_g, np.exp(eta_p), 0.0)
            dn = kn + pn_g * mn
            dp = kp + pp_g * mp
            wn = np.where(obs_g, mn / np.where(obs_g, dn, 1.0), 0.0)
            wp = np.where(obs_g, mp / np.where(obs_g, dp, 1.0), 0.0)
            A_dd = wn + wp
            pos_a = obs_g & (A_dd > 0.0)
            wpair = np.where(pos_a, (wn * wp) / np.where(pos_a, A_dd, 1.0), 0.0)

            S_mat = Q.T @ (wpair[:, None] * Q)
            S_mat = 0.5 * (S_mat + S_mat.T)
            S_inv, ok_s = _invert_sym_pd_strict_numpy(S_mat)
            if not ok_s or S_inv is None:
                fit_ok = False
                break

            QS = Q @ S_inv
            qf = np.sum(QS * Q, axis=1)
            rn = np.where(pos_a, wn / np.where(pos_a, A_dd, 1.0), 0.0)
            rp = np.where(pos_a, wp / np.where(pos_a, A_dd, 1.0), 0.0)
            h_n = np.clip(rn + wpair * rp * qf, 0.0, 1.0)
            h_p = np.clip(rp + wpair * rn * qf, 0.0, 1.0)

            sc_n = np.where(pos_a, (cn_g - mn) / np.where(pos_a, dn, 1.0) + 0.5 * h_n * (kn / np.where(pos_a, dn, 1.0)), 0.0)
            sc_p = np.where(pos_a, (cp_g - mp) / np.where(pos_a, dp, 1.0) + 0.5 * h_p * (kp / np.where(pos_a, dp, 1.0)), 0.0)
            grad_a = np.where(pos_a, sc_n + sc_p, 0.0)
            eff_sc = np.where(pos_a, rn * sc_p - rp * sc_n, 0.0)
            grad_b = Q.T @ eff_sc

            step_b = S_inv @ grad_b
            step_a = np.where(pos_a, (grad_a - wp * (Q @ step_b)) / np.where(pos_a, A_dd, 1.0), 0.0)
            max_s = float(np.max(np.abs(step_b)))
            max_a_st = float(np.max(np.abs(step_a)))
            m_tot = max(max_s, max_a_st)
            if not math.isfinite(m_tot):
                fit_ok = False
                break
            damp = (2.0 / m_tot) if m_tot > 2.0 else 1.0
            last_d_beta = max_s * damp
            last_d_alpha = max_a_st * damp
            beta += step_b * damp
            alpha = np.where(obs_g, alpha + step_a * damp, 0.0)
            if last_d_beta < 1e-8 and last_d_alpha < 1e-8:
                converged = True
                break

        if not fit_ok:
            continue
        # P0 #3c: Check BOTH d_beta and d_alpha on convergence fallback
        if not converged:
            if (
                not math.isfinite(last_d_beta)
                or not math.isfinite(last_d_alpha)
                or last_d_beta > 1e-6
                or last_d_alpha > 1e-6
            ):
                continue

        # Final pass with strict clamp, conditional separation, leverage-one, meat, and df_bm >= 1 gates
        xb = Q @ beta
        raw_eta_n = logLn + alpha
        raw_eta_p = logLp + alpha + xb
        if (
            not np.all(np.isfinite(raw_eta_n[obs_g]))
            or not np.all(np.isfinite(raw_eta_p[obs_g]))
            or np.any(np.abs(raw_eta_n[obs_g]) >= 24.99)
            or np.any(np.abs(raw_eta_p[obs_g]) >= 24.99)
        ):
            continue

        mn = np.where(obs_g, np.exp(np.where(obs_g, raw_eta_n, 0.0)), 0.0)
        mp = np.where(obs_g, np.exp(np.where(obs_g, raw_eta_p, 0.0)), 0.0)
        dn = kn + pn_g * mn
        dp = kp + pp_g * mp
        wn = np.where(obs_g, mn / np.where(obs_g, dn, 1.0), 0.0)
        wp = np.where(obs_g, mp / np.where(obs_g, dp, 1.0), 0.0)
        A_dd = wn + wp
        pos_a = obs_g & (A_dd > 0.0)
        wpair = np.where(pos_a, (wn * wp) / np.where(pos_a, A_dd, 1.0), 0.0)

        S_mat = Q.T @ (wpair[:, None] * Q)
        S_mat = 0.5 * (S_mat + S_mat.T)
        S_inv, ok_s = _invert_sym_pd_strict_numpy(S_mat)
        if not ok_s or S_inv is None:
            continue

        Sinv_c = S_inv @ c_unit
        v_model_unit = float(np.dot(c_unit, Sinv_c))
        if not (v_model_unit > 0.0) or not math.isfinite(v_model_unit):
            continue

        active_w = obs_g & (wpair > 0.0)
        QS = Q @ S_inv
        qf = np.sum(QS * Q, axis=1)
        h_vec = np.where(active_w, wpair * qf, 0.0)
        a_vec = np.where(active_w, Q @ Sinv_c, 0.0)
        max_a = float(np.max(np.abs(a_vec)))
        if not (max_a > 0.0) or not math.isfinite(max_a):
            continue

        supp = active_w & (np.abs(a_vec) > 1e-12 * max_a)
        if np.any(supp):
            h_supp = h_vec[supp]
            if not np.all(np.isfinite(h_supp)) or np.any(h_supp >= 1.0 - 1e-6) or np.any(h_supp < -1e-6):
                continue

        # Exact covariate-invariant Albert-Anderson / Farkas separation guard
        if (not np.any(supp)) or _is_paired_contrast_separated_numpy(Q, cn_g, cp_g, active_w, c_unit):
            continue

        hd_clip0 = np.maximum(h_vec, 0.0)
        one_m_h = np.where(supp, 1.0 - hd_clip0, 1.0)
        rn = np.where(pos_a, wn / np.where(pos_a, A_dd, 1.0), 0.0)
        rp = np.where(pos_a, wp / np.where(pos_a, A_dd, 1.0), 0.0)
        h_n = np.clip(rn + rp * hd_clip0, 0.0, 1.0)
        h_p = np.clip(rp + rn * hd_clip0, 0.0, 1.0)
        sc_n = np.where(supp, (cn_g - mn) / np.where(supp, dn, 1.0) + 0.5 * h_n * (kn / np.where(supp, dn, 1.0)), 0.0)
        sc_p = np.where(supp, (cp_g - mp) / np.where(supp, dp, 1.0) + 0.5 * h_p * (kp / np.where(supp, dp, 1.0)), 0.0)
        u_donor = np.where(supp, rn * sc_p - rp * sc_n, 0.0)

        v_cr2_unit = float(np.sum(np.where(supp, (a_vec * a_vec * u_donor * u_donor) / one_m_h, 0.0)))
        q2_vec = np.where(supp, (a_vec * a_vec * wpair) / one_m_h, 0.0)
        trG = float(np.sum(q2_vec * one_m_h))
        if (
            not (trG > 0.0)
            or not math.isfinite(trG)
            or not math.isfinite(v_cr2_unit)
            or v_cr2_unit <= 1e-10 * v_model_unit
        ):
            continue

        qt2 = q2_vec / trG
        pos_q = qt2 > 0.0
        qt4 = qt2 * qt2
        sum_qt4 = float(np.sum(qt4[pos_q]))
        sum_h_qt4 = float(np.sum(hd_clip0[pos_q] * qt4[pos_q]))

        K_mat = Q.T @ ((wpair * qt2)[:, None] * Q)
        K_mat = 0.5 * (K_mat + K_mat.T)
        SK = S_inv @ K_mat
        tr_SK2 = float(np.sum(SK * SK.T))
        trGt2 = sum_qt4 - 2.0 * sum_h_qt4 + tr_SK2
        if not (trGt2 > 0.0) or not math.isfinite(trGt2):
            continue
        df_bm_raw = 1.0 / trGt2
        if not math.isfinite(df_bm_raw) or df_bm_raw < 1.0 - 1e-9:
            continue
        df_bm = float(np.clip(df_bm_raw, 1.0, float(n_obs_g - p)))

        beta_out[:, g] = beta
        est_out[g] = float(np.dot(c_unit, beta))
        v_model_out[g] = v_model_unit
        v_cr2_out[g] = max(v_cr2_unit, 0.0)
        df_bm_out[g] = df_bm
        testable_out[g] = True
        wpair_out[:, g] = wpair
        sinv_out[g] = S_inv
        ok_m = obs_g & (mn > 0.0) & (mp > 0.0)
        res_pair_out[:, g] = np.where(
            ok_m,
            (cp_g - mp) / np.where(ok_m, mp, 1.0) - (cn_g - mn) / np.where(ok_m, mn, 1.0),
            0.0,
        )

    return {
        "beta": beta_out,
        "est": est_out,
        "v_model": v_model_out,
        "v_cr2": v_cr2_out,
        "df_bm": df_bm_out,
        "testable": testable_out,
        "w_pair": wpair_out,
        "Sinv": sinv_out,
        "res_pair": res_pair_out,
    }


def paired_schur_cr2(
    Cn: np.ndarray,
    Cp: np.ndarray,
    Ln: np.ndarray,
    Lp: np.ndarray,
    kn: np.ndarray,
    kp: np.ndarray,
    phin: np.ndarray,
    phip: np.ndarray,
    X: np.ndarray,
    X0_or_contrast: np.ndarray,
    *,
    c_huber: float = 0.0,
    max_iter: int = 25,
    n_threads: int = 0,
    use_native: bool = True,
) -> dict[str, np.ndarray]:
    """Block-Schur paired 2-pole Firth NB + exact donor Bell-McCaffrey CR2.

    Internally performs column-equilibrated QR orthonormalization ``X = Q @ R``
    (``Q^T Q = D * I_p``) and unit-normalizes ``c_orth = R^{-T} c`` before calling
    the C++20 kernel, guaranteeing exact affine-shift and unit-scaling invariance,
    then transforms ``beta`` and ``Sinv`` back into original ``X`` coordinates via
    ``R^{-1}``.

    Notes
    -----
    ``c_huber`` defaults to ``0.0`` (unclipped Firth-regularized paired NB). Non-zero
    ``c_huber`` is rejected explicitly (``ValueError``) because uncentred score
    clipping is not Fisher-consistent on asymmetric small counts.
    """
    c_huber_f = float(c_huber)
    if c_huber_f != 0.0:
        raise ValueError(
            "Non-zero c_huber in paired_schur_cr2 is unsupported (uncentred score clipping is "
            "not Fisher-consistent on asymmetric small counts); pass c_huber=0.0."
        )

    Cn_c = np.ascontiguousarray(Cn, dtype=np.float64)
    Cp_c = np.ascontiguousarray(Cp, dtype=np.float64)
    if Cn_c.ndim != 2 or Cp_c.shape != Cn_c.shape:
        raise ValueError(f"Cn and Cp must be 2-D of identical shape, got {Cn_c.shape} and {Cp_c.shape}.")
    D, G = Cn_c.shape

    Ln_c = np.ascontiguousarray(Ln, dtype=np.float64).reshape(-1)
    Lp_c = np.ascontiguousarray(Lp, dtype=np.float64).reshape(-1)
    kn_c = np.ascontiguousarray(kn, dtype=np.float64).reshape(-1)
    kp_c = np.ascontiguousarray(kp, dtype=np.float64).reshape(-1)
    if Ln_c.shape != (D,) or Lp_c.shape != (D,) or kn_c.shape != (D,) or kp_c.shape != (D,):
        raise ValueError(f"Ln, Lp, kn, kp must all have shape ({D},).")

    phin_arr = np.asarray(phin, dtype=np.float64)
    phip_arr = np.asarray(phip, dtype=np.float64)
    if phin_arr.ndim == 1 and phin_arr.shape == (G,):
        phin_c = np.ascontiguousarray(np.broadcast_to(phin_arr[None, :], (D, G)), dtype=np.float64)
    elif phin_arr.shape == (D, G):
        phin_c = np.ascontiguousarray(phin_arr, dtype=np.float64)
    else:
        raise ValueError(f"phin must have shape ({D}, {G}) or ({G},), got {phin_arr.shape}.")
    if phip_arr.ndim == 1 and phip_arr.shape == (G,):
        phip_c = np.ascontiguousarray(np.broadcast_to(phip_arr[None, :], (D, G)), dtype=np.float64)
    elif phip_arr.shape == (D, G):
        phip_c = np.ascontiguousarray(phip_arr, dtype=np.float64)
    else:
        raise ValueError(f"phip must have shape ({D}, {G}) or ({G},), got {phip_arr.shape}.")

    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if X_arr.ndim != 2 or X_arr.shape[0] != D:
        raise ValueError(f"X must have shape ({D}, p), got {X_arr.shape}.")
    p = X_arr.shape[1]

    c_vec = _resolve_paired_contrast(X_arr, X0_or_contrast)
    if not np.all(np.isfinite(c_vec)):
        raise ValueError("Contrast vector must contain only finite values.")
    Q, R_0, col_scale, R_inv = _equilibrated_qr(X_arr)

    if G == 0:
        return {
            "beta": np.empty((p, 0), dtype=np.float64),
            "est": np.empty(0, dtype=np.float64),
            "v_model": np.empty(0, dtype=np.float64),
            "v_cr2": np.empty(0, dtype=np.float64),
            "df_bm": np.empty(0, dtype=np.float64),
            "testable": np.empty(0, dtype=bool),
            "w_pair": np.empty((D, 0), dtype=np.float64),
            "Sinv": np.empty((0, p, p), dtype=np.float64),
            "res_pair": np.empty((D, 0), dtype=np.float64),
        }

    sqrt_D = math.sqrt(float(D))
    c_orth = sqrt_D * np.linalg.solve(R_0.T, c_vec / col_scale)
    c_norm = float(np.linalg.norm(c_orth))
    if not (c_norm > 0.0) or not math.isfinite(c_norm):
        raise ValueError("Contrast vector must be nonzero and finite.")
    c_unit = np.ascontiguousarray(c_orth / c_norm, dtype=np.float64)
    max_iter_i = int(max_iter) if int(max_iter) > 0 else 25

    lib = _load_lib() if use_native else None
    if lib is not None:
        theta_out = np.empty((p, G), dtype=np.float64)
        est_out = np.empty(G, dtype=np.float64)
        v_model_out = np.empty(G, dtype=np.float64)
        v_cr2_out = np.empty(G, dtype=np.float64)
        df_bm_out = np.empty(G, dtype=np.float64)
        testable_i8 = np.empty(G, dtype=np.int8)
        wpair_out = np.empty((D, G), dtype=np.float64)
        sinv_q_out = np.empty((G, p, p), dtype=np.float64)
        res_pair_out = np.empty((D, G), dtype=np.float64)

        rc = lib.quickmaffs_paired_schur_cr2_f64(
            D,
            G,
            p,
            _ptr_f64(Cn_c),
            _ptr_f64(Cp_c),
            _ptr_f64(Ln_c),
            _ptr_f64(Lp_c),
            _ptr_f64(kn_c),
            _ptr_f64(kp_c),
            _ptr_f64(phin_c),
            _ptr_f64(phip_c),
            _ptr_f64(Q),
            _ptr_f64(c_unit),
            0.0,
            max_iter_i,
            int(n_threads),
            _ptr_f64(theta_out),
            _ptr_f64(est_out),
            _ptr_f64(v_model_out),
            _ptr_f64(v_cr2_out),
            _ptr_f64(df_bm_out),
            _ptr_i8(testable_i8),
            _ptr_f64(wpair_out),
            _ptr_f64(sinv_q_out),
            _ptr_f64(res_pair_out),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_paired_schur_cr2_f64 failed with rc={rc}.")
        testable_bool = testable_i8 != 0
    else:
        raw = _paired_schur_cr2_numpy(
            Cn_c,
            Cp_c,
            Ln_c,
            Lp_c,
            kn_c,
            kp_c,
            phin_c,
            phip_c,
            Q,
            c_unit,
            max_iter=max_iter_i,
        )
        theta_out = raw["beta"]
        est_out = raw["est"]
        v_model_out = raw["v_model"]
        v_cr2_out = raw["v_cr2"]
        df_bm_out = raw["df_bm"]
        testable_bool = raw["testable"]
        wpair_out = raw["w_pair"]
        sinv_q_out = raw["Sinv"]
        res_pair_out = raw["res_pair"]

    # Transform back to original X coordinates cleanly (preserving NaN on untestable genes)
    beta_orig = np.zeros((p, G), dtype=np.float64)
    Sinv_orig = np.full((G, p, p), np.nan, dtype=np.float64)
    if np.any(testable_bool):
        beta_orig[:, testable_bool] = R_inv @ theta_out[:, testable_bool]
        Sinv_t = np.einsum("ij,gjk,lk->gil", R_inv, sinv_q_out[testable_bool], R_inv)
        Sinv_orig[testable_bool] = 0.5 * (Sinv_t + np.swapaxes(Sinv_t, 1, 2))

    est_out = np.where(testable_bool, est_out * c_norm, 0.0)
    c_norm2 = c_norm * c_norm
    v_model_out = np.where(testable_bool, v_model_out * c_norm2, np.nan)
    v_cr2_out = np.where(testable_bool, v_cr2_out * c_norm2, np.nan)

    return {
        "beta": beta_orig,
        "est": est_out,
        "v_model": v_model_out,
        "v_cr2": v_cr2_out,
        "df_bm": df_bm_out,
        "testable": testable_bool,
        "w_pair": wpair_out,
        "Sinv": Sinv_orig,
        "res_pair": res_pair_out,
    }


# ---------------------------------------------------------------------------
# 4. Asymmetric Unimodal Scale-Mixture NPMLE EM Shrinkage
# ---------------------------------------------------------------------------


def _asymmetric_ash_em_numpy(
    bv: np.ndarray,
    se_eff: np.ndarray,
    w_grid: np.ndarray,
    *,
    max_iter: int = 400,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_valid = bv.size
    K = w_grid.size

    # Overflow-safe scale-normalized arithmetic via hypot (finite even at b=s=w=1e160!)
    z0 = bv / se_eff
    logL0 = -0.5 * _LOG_2PI - np.log(se_eff) - 0.5 * (z0 * z0)
    sd_tot = np.hypot(se_eff[:, None], w_grid[None, :])
    r_w = w_grid[None, :] / sd_tot
    z_tot = bv[:, None] / sd_tot
    log_base = _LOG_2 - 0.5 * _LOG_2PI - np.log(sd_tot) - 0.5 * (z_tot * z_tot)
    arg = z0[:, None] * r_w
    logL_pos = log_base + _log_norm_cdf_vec(arg)
    logL_neg = log_base + _log_norm_cdf_vec(-arg)
    logL_mat = np.concatenate([logL0[:, None], logL_pos, logL_neg], axis=1)

    M = 1 + 2 * K
    pi = np.full(M, 0.5 / float(2 * K), dtype=np.float64)
    pi[0] = 0.5
    denom_n = float(n_valid) + 1.0
    pseudo = np.zeros(M, dtype=np.float64)
    pseudo[0] = 1.0

    for _ in range(max_iter):
        with np.errstate(divide="ignore"):
            log_pi = np.where(pi > 0.0, np.log(np.where(pi > 0.0, pi, 1.0)), -np.inf)
        lw = logL_mat + log_pi[None, :]
        max_lv = np.max(lw, axis=1, keepdims=True)
        e = np.where(np.isfinite(lw), np.exp(lw - max_lv), 0.0)
        W = e / np.sum(e, axis=1, keepdims=True)
        pi_new = (np.sum(W, axis=0) + pseudo) / denom_n
        if float(np.max(np.abs(pi_new - pi))) < tol:
            pi = pi_new
            break
        pi = pi_new

    with np.errstate(divide="ignore"):
        log_pi = np.where(pi > 0.0, np.log(np.where(pi > 0.0, pi, 1.0)), -np.inf)
    lw = logL_mat + log_pi[None, :]
    max_lv = np.max(lw, axis=1, keepdims=True)
    e = np.where(np.isfinite(lw), np.exp(lw - max_lv), 0.0)
    W = e / np.sum(e, axis=1, keepdims=True)

    W0 = W[:, 0]
    W_pos = W[:, 1 : 1 + K]
    W_neg = W[:, 1 + K :]

    tau_k = se_eff[:, None] * r_w
    alpha_p = arg

    mp_std, vp_std = _trunc_norm_pos_moments_vec(alpha_p)
    mn_std, vn_std = _trunc_norm_pos_moments_vec(-alpha_p)
    mp = tau_k * mp_std
    mn = -tau_k * mn_std

    post_mean = np.sum(W_pos * mp, axis=1) + np.sum(W_neg * mn, axis=1)
    # Overflow-safe centred Law of Total Variance: scale-normalize per observation
    scale_i = np.maximum(
        np.maximum(np.abs(post_mean), np.max(tau_k, axis=1)),
        np.maximum(np.max(np.abs(mp), axis=1), np.max(np.abs(mn), axis=1)),
    )
    safe_sc = np.where(scale_i > 0.0, scale_i, 1.0)
    pm_s = post_mean / safe_sc
    tau_s = tau_k / safe_sc[:, None]
    dp_s = (mp - post_mean[:, None]) / safe_sc[:, None]
    dn_s = (mn - post_mean[:, None]) / safe_sc[:, None]
    pvar_s = (
        W0 * (pm_s * pm_s)
        + np.sum(W_pos * (tau_s * tau_s * vp_std + dp_s * dp_s), axis=1)
        + np.sum(W_neg * (tau_s * tau_s * vn_std + dn_s * dn_s), axis=1)
    )
    post_sd = np.where(scale_i > 0.0, scale_i * np.sqrt(np.maximum(pvar_s, 0.0)), 0.0)
    lfsr = np.clip(
        W0 + np.minimum(np.sum(W_neg, axis=1), np.sum(W_pos, axis=1)),
        0.0,
        1.0,
    )
    return post_mean, post_sd, lfsr


def asymmetric_ash_em(
    bv: np.ndarray,
    se_eff: np.ndarray,
    w_grid: np.ndarray,
    *,
    max_iter: int = 400,
    tol: float = 1e-7,
    n_threads: int = 0,
    use_native: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit asymmetric unimodal half-normal scale-mixture NPMLE via log-space EM.

    Parameters
    ----------
    bv : ndarray of shape (n_valid,)
        Observed finite effect sizes.
    se_eff : ndarray of shape (n_valid,)
        Finite strictly positive effective normal-equivalent standard errors.
    w_grid : ndarray of shape (K,)
        Finite strictly positive geometric grid of half-normal prior SDs.
    max_iter : int, default=400
        Maximum EM iterations.
    tol : float, default=1e-7
        L-infinity convergence tolerance on mixture weights.
    n_threads : int, default=0
        OpenMP thread count (`0` uses runtime default).
    use_native : bool, default=True
        Use compiled C++20 ``libquickmaffs_manifold`` when available.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(post_mean, post_sd, lfsr)``, each of shape ``(n_valid,)``.
    """
    bv_c = np.ascontiguousarray(bv, dtype=np.float64).reshape(-1)
    se_c = np.ascontiguousarray(se_eff, dtype=np.float64).reshape(-1)
    wg_c = np.ascontiguousarray(w_grid, dtype=np.float64).reshape(-1)
    n_valid = int(bv_c.size)
    K = int(wg_c.size)
    if se_c.size != n_valid:
        raise ValueError(f"bv ({n_valid}) and se_eff ({se_c.size}) must have equal length.")
    if K <= 0:
        raise ValueError("w_grid must be non-empty.")
    if not np.all(np.isfinite(wg_c)) or np.any(wg_c <= 0.0):
        raise ValueError("w_grid must contain only finite strictly positive values.")
    if n_valid == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()
    if not np.all(np.isfinite(bv_c)) or not np.all(np.isfinite(se_c)) or np.any(se_c <= 0.0):
        raise ValueError("bv must be finite and se_eff must be finite and strictly positive.")

    max_iter_i = int(max_iter) if int(max_iter) > 0 else 400
    tol_f = float(tol) if float(tol) > 0.0 else 1e-7

    lib = _load_lib() if use_native else None
    if lib is not None:
        post_mean = np.empty(n_valid, dtype=np.float64)
        post_sd = np.empty(n_valid, dtype=np.float64)
        lfsr = np.empty(n_valid, dtype=np.float64)
        rc = lib.quickmaffs_asymmetric_ash_em_f64(
            n_valid,
            K,
            _ptr_f64(bv_c),
            _ptr_f64(se_c),
            _ptr_f64(wg_c),
            max_iter_i,
            tol_f,
            int(n_threads),
            _ptr_f64(post_mean),
            _ptr_f64(post_sd),
            _ptr_f64(lfsr),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_asymmetric_ash_em_f64 failed with rc={rc}.")
        return post_mean, post_sd, lfsr

    return _asymmetric_ash_em_numpy(bv_c, se_c, wg_c, max_iter=max_iter_i, tol=tol_f)


def _stage_b_native(b, se, precision, slabs, iterations, delta, pi0, pos, neg):
    """Return updated EM state, or the likelihood and responsibilities for zero iterations."""
    lib = _load_lib()
    if not hasattr(lib, "quickmaffs_stage_b"):
        return None
    inputs = [np.require(a, dtype=np.float64, requirements=["C", "A"]) for a in (b, se, precision, slabs)]
    n = inputs[0].size
    if (not n or any(a.shape != (n,) for a in inputs[:3]) or inputs[3].size != 7
            or np.shape(pos) != (7,) or np.shape(neg) != (7,)):
        return None
    state = np.array([delta, pi0, *pos, *neg, 0.], dtype=np.float64)
    resp = None if iterations else np.empty((n, 15))
    fn = lib.quickmaffs_stage_b
    ptr = ctypes.c_void_p
    fn.argtypes = [ctypes.c_int64, ptr, ptr, ptr, ptr, ctypes.c_int, ptr, ptr]
    if fn(n, *(a.ctypes.data for a in inputs), iterations, state.ctypes.data,
          None if iterations else resp.ctypes.data):
        raise RuntimeError("Stage B kernel failed")
    if iterations:
        return float(state[0]), float(state[1]), state[2:9], state[9:16]
    return float(state[-1]), resp[:, 0], resp[:, 1:8], resp[:, 8:]
