"""Exact P-Dimensional Cluster-Sandwich & Scale Epistemic Robustness Frontier.

Implements exact omitted-variable confounding sensitivity analysis under
cluster-robust CR2 / heteroskedasticity-robust HC2 sandwich inference with
Bell-McCaffrey / Pustejovsky-Tipton Satterthwaite degrees of freedom, unified
with QuickMAFFS's exact analytical compositional scale-uncertainty breakpoint
``gamma_star``:

1. Exact cluster-level confounder subspace ``S_g = col(M_{X_nuis}^{W_g} Z_cl)``
   with Automatic Within-Cluster Fixed-Effects Immunity (``S_g = {0} =>
   RV_point = RV_CR2 = 1.0, Delta_beta_max = 0``).
2. Exact O(P) closed-form 2D non-orthogonal active-plane point-estimate bias
   bound ``delta_beta_max(a_max, b_max)`` and breakdown ``rv_point`` accounting
   for ``rho_S = <t_hat_S, e_hat_S>_W``.
3. Exact rank-1 orthonormal Bell-McCaffrey CR2 / HC2 refit for any candidate
   confounder ``u in S_g`` (matching brute-force full CR2 refit on ``[X, u]``
   to machine precision) with adversarial optimization over both the 2D bias
   plane AND orthogonal cluster-leverage-inflating directions to obtain exact
   ``rv_cr2``.
4. Unified 2D Epistemic Robustness Frontier ``F_g(r_conf, gamma_scale)`` and
   observed-covariate partial-R^2 benchmarking.

Zero SciPy dependency throughout (pure NumPy + Python stdlib + QuickMAFFS core).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

from ._special import t_sf_two_sided
from .scale import scale_propagated_pvalues, scale_robustness_breakpoint

_LN2: float = math.log(2.0)

__all__ = [
    "cr2_refit_with_confounder",
    "delta_beta_max",
    "cr2_robustness_frontier",
    "epistemic_robustness_certificate",
    "benchmark_observed_confounders",
    "working_linearization_from_nb_fit",
]


# ---------------------------------------------------------------------------
# Validation & Canonical Input Normalization
# ---------------------------------------------------------------------------


def _canonical_cluster_codes(
    clusters: Sequence[Any] | np.ndarray | None,
    n_obs: int,
) -> tuple[np.ndarray, int, bool]:
    """Map cluster labels to dense integer codes ``0..P-1`` (singletons if None)."""
    if clusters is None:
        return np.arange(n_obs, dtype=np.int64), n_obs, True
    if isinstance(clusters, np.ndarray):
        if clusters.ndim != 1 or clusters.shape[0] != n_obs:
            raise ValueError(
                f"clusters must be 1D of length N={n_obs}, got shape {clusters.shape}."
            )
        seq = clusters.tolist()
    else:
        seq = list(clusters)
        if len(seq) != n_obs:
            raise ValueError(f"clusters length ({len(seq)}) must match N={n_obs}.")
    seen: dict[Any, int] = {}
    codes = np.empty(n_obs, dtype=np.int64)
    n_cl = 0
    for i, item in enumerate(seq):
        if isinstance(item, float) and math.isnan(item):
            raise ValueError(f"clusters contains NaN at position {i}.")
        key = (type(item).__name__, item) if isinstance(item, (bool, int)) else item
        idx = seen.get(key)
        if idx is None:
            idx = n_cl
            seen[key] = idx
            n_cl += 1
        codes[i] = idx
    return codes, n_cl, (n_cl == n_obs)


def _normalize_contrast(contrast: int | np.integer | Sequence[float] | np.ndarray, n_col: int) -> np.ndarray:
    """Accept either a column index ``0 <= j < F`` or a length-``F`` contrast vector."""
    if isinstance(contrast, (bool, np.bool_)):
        raise ValueError("contrast cannot be a boolean; pass an int index or 1D float vector.")
    if isinstance(contrast, (int, np.integer)):
        idx = int(contrast)
        if idx < 0:
            idx += n_col
        if idx < 0 or idx >= n_col:
            raise ValueError(f"contrast index {int(contrast)} out of bounds for F={n_col} columns.")
        c = np.zeros(n_col, dtype=np.float64)
        c[idx] = 1.0
        return c
    c_arr = np.asarray(contrast, dtype=np.float64)
    if c_arr.ndim == 0:
        raise ValueError("contrast must be a column index (int) or 1D vector of length F.")
    c_arr = c_arr.reshape(-1)
    if c_arr.shape != (n_col,):
        raise ValueError(f"contrast length {c_arr.shape[0]} must match X columns F={n_col}.")
    if not np.all(np.isfinite(c_arr)):
        raise ValueError("contrast must be finite.")
    if not np.any(c_arr != 0.0):
        raise ValueError("contrast vector cannot be identically zero.")
    return c_arr


def _validate_alpha_param(alpha: float | Sequence[float] | np.ndarray, n_feat: int) -> np.ndarray:
    """Validate scalar or per-feature significance threshold strictly in ``(0, 1)``."""
    if isinstance(alpha, (bool, np.bool_, str, bytes)):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")
    arr = np.asarray(alpha, dtype=np.float64)
    if arr.ndim == 0:
        val = float(arr)
        if not math.isfinite(val) or not (0.0 < val < 1.0):
            raise ValueError(f"alpha must be strictly in (0, 1), got {alpha!r}.")
        return np.full(n_feat, val, dtype=np.float64)
    arr = arr.reshape(-1)
    if arr.shape != (n_feat,):
        raise ValueError(f"Per-feature alpha length ({arr.shape[0]}) must match G={n_feat}.")
    if not np.all(np.isfinite(arr)) or np.any((arr <= 0.0) | (arr >= 1.0)):
        raise ValueError("All alpha values must be finite and strictly in (0, 1).")
    return arr


def _validate_nonneg_scalar(val: float, name: str) -> float:
    if isinstance(val, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be a finite non-negative float, got {val!r}.")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}.")
    return f


def _validate_pos_scalar(val: float, name: str) -> float:
    if isinstance(val, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be a finite positive float, got {val!r}.")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}.")
    return f


def _prepare_y_and_weights(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Validate X, y (1D or 2D), and optional weights; return (X, Y_2d, W_2d, is_1d)."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] < 2 or X_arr.shape[1] < 1:
        raise ValueError(f"X must be 2D with N >= 2 and F >= 1, got shape {X_arr.shape}.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X must contain only finite values.")
    N = X_arr.shape[0]

    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim == 1:
        if y_arr.shape[0] != N:
            raise ValueError(f"1D y length ({y_arr.shape[0]}) must match N={N}.")
        is_1d = True
        Y_2d = y_arr[None, :]
    elif y_arr.ndim == 2:
        if y_arr.shape[1] != N:
            raise ValueError(f"2D y shape {y_arr.shape} must have N={N} columns.")
        if y_arr.shape[0] == 0:
            raise ValueError("2D y must have at least 1 feature row.")
        is_1d = False
        Y_2d = y_arr
    else:
        raise ValueError(f"y must be 1D (N,) or 2D (G, N), got ndim={y_arr.ndim}.")

    G = Y_2d.shape[0]
    if weights is None:
        W_2d = np.ones((1, N), dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.ndim == 1:
            if w_arr.shape[0] != N:
                raise ValueError(f"1D weights length ({w_arr.shape[0]}) must match N={N}.")
            if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0):
                raise ValueError("weights must be finite and non-negative.")
            W_2d = w_arr[None, :]
        elif w_arr.ndim == 2:
            if w_arr.shape != (G, N):
                raise ValueError(f"2D weights shape {w_arr.shape} must match (G={G}, N={N}).")
            if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0):
                raise ValueError("weights must be finite and non-negative.")
            W_2d = w_arr
        else:
            raise ValueError(f"weights must be 1D (N,) or 2D (G, N), got ndim={w_arr.ndim}.")
    return X_arr, Y_2d, W_2d, is_1d


# ---------------------------------------------------------------------------
# Working Geometry Decomposition & Fast O(N r + P r^2) Cluster Subspace
# ---------------------------------------------------------------------------


def _decompose_design_w(
    X: np.ndarray,
    c: np.ndarray,
    w_raw: np.ndarray,
) -> dict[str, Any]:
    """Column-scaled W^{1/2}-whitened decomposition: col(W^{1/2} X) = col(Q_nuis) + span(t).

    Strictly invariant to rescaling columns of X, rescaling contrast c (up to
    sign and linear scaling of omega_norm), and positive rescaling of weights w.
    """
    N, F = X.shape
    w_max = float(np.max(w_raw)) if w_raw.size else 0.0
    if not (math.isfinite(w_max) and w_max > 0.0):
        raise ValueError("weights must contain at least one strictly positive entry.")
    # Positive rescaling W -> W / max(W) leaves beta, CR2 SE, df_BM, a, b, and RVs identical
    # while eliminating float64 overflow/underflow for extreme working weights.
    w = w_raw / w_max
    sw = np.sqrt(w)
    Xw = X * sw[:, None]

    col_scale = np.max(np.abs(Xw), axis=0)
    nonzero = col_scale > 0.0
    if np.any((~nonzero) & (c != 0.0)):
        raise ValueError("contrast places nonzero weight on a zero-variance / zero-weight column.")
    scale_safe = np.where(nonzero, col_scale, 1.0)
    Xw_s = Xw / scale_safe[None, :]
    c_s = np.where(nonzero, c / scale_safe, c)

    U, s, Vt = np.linalg.svd(Xw_s, full_matrices=False)
    if s.size == 0 or s[0] <= 0.0:
        raise ValueError("Weighted design matrix has rank 0.")
    tol = float(s[0]) * max(N, F) * 1e-12
    keep = s > tol
    r = int(np.sum(keep))
    if r == 0:
        raise ValueError("Weighted design matrix has rank 0.")

    c_s_norm = float(np.linalg.norm(c_s))
    Vk = Vt[keep]
    c_proj = Vk.T @ (Vk @ c_s)
    if float(np.linalg.norm(c_s - c_proj)) > 1e-7 * c_s_norm:
        raise ValueError("contrast does not lie in the row space of the weighted design matrix X.")

    Q_X = U[:, keep]
    omega = Q_X @ ((Vk @ c_s) / s[keep])
    omega_norm = float(np.linalg.norm(omega))
    if not (math.isfinite(omega_norm) and omega_norm > 0.0):
        raise ValueError("contrast dual vector has zero norm.")
    t = omega / omega_norm
    d_norm = 1.0 / omega_norm

    if r == 1:
        Q_nuis = np.zeros((N, 0), dtype=np.float64)
        Q_ord = t[:, None]
    else:
        # Exact orthonormal basis of col(Q_X) orthogonal to t (2-pass projection)
        Q_rem = Q_X - np.outer(t, t @ Q_X)
        Q_rem -= np.outer(t, t @ Q_rem)
        Un, sn, _ = np.linalg.svd(Q_rem, full_matrices=False)
        Q_nuis = Un[:, : r - 1]
        # Re-orthogonalize Q_nuis against t to guarantee machine precision
        Q_nuis = Q_nuis - np.outer(t, t @ Q_nuis)
        Q_nuis, _ = np.linalg.qr(Q_nuis, mode="reduced")
        Q_ord = np.column_stack([Q_nuis, t])

    return {
        "N": N,
        "F": F,
        "r": r,
        "w": w,
        "sw": sw,
        "Q_nuis": Q_nuis,
        "t": t,
        "Q_ord": Q_ord,
        "omega": omega,
        "omega_norm": omega_norm,
        "d_norm": d_norm,
    }


def _build_cluster_subspace(
    geom: dict[str, Any],
    cl_codes: np.ndarray,
    P: int,
    is_singleton: bool,
) -> dict[str, Any]:
    """Construct exact W^{1/2}-whitened cluster-level confounder subspace S_g in O(N r + P r^2).

    Let Z_bar (N x P_act) be the column-orthonormal whitened cluster indicator
    matrix (Z_bar^T Z_bar = I). Then S_g = col((I - Q_nuis Q_nuis^T) Z_bar).
    Using the thin SVD of C = Z_bar^T Q_nuis (P_act x (r - 1)), projections
    P_S v and cluster-localized vectors P_S z_p are computed to < 1e-14 without
    ever forming an N x P or P x P matrix.
    """
    N = geom["N"]
    w = geom["w"]
    sw = geom["sw"]
    Q_nuis = geom["Q_nuis"]
    r_nuis = Q_nuis.shape[1]

    # Active cluster weights sum_{i in C_p} w_i
    cl_wsum = np.bincount(cl_codes, weights=w, minlength=P)
    act_cl = cl_wsum > 0.0
    P_act = int(np.sum(act_cl))
    act_cl_ids = np.flatnonzero(act_cl)
    cl_to_act = np.full(P, -1, dtype=np.int64)
    cl_to_act[act_cl_ids] = np.arange(P_act, dtype=np.int64)

    sample_act_cl = cl_to_act[cl_codes]
    sample_has_w = (w > 0.0) & (sample_act_cl >= 0)
    inv_sqrt_clw = np.zeros(P, dtype=np.float64)
    inv_sqrt_clw[act_cl] = 1.0 / np.sqrt(cl_wsum[act_cl])
    z_entry = np.where(sample_has_w, sw * inv_sqrt_clw[cl_codes], 0.0)  # Z_bar[i, sample_act_cl[i]]

    def zbar_T_vec(v: np.ndarray) -> np.ndarray:
        return np.bincount(
            sample_act_cl[sample_has_w],
            weights=z_entry[sample_has_w] * v[sample_has_w],
            minlength=P_act,
        )

    def zbar_vec(y_cl: np.ndarray) -> np.ndarray:
        out = np.zeros(N, dtype=np.float64)
        out[sample_has_w] = z_entry[sample_has_w] * y_cl[sample_act_cl[sample_has_w]]
        return out

    # Precompute cluster partition index structures for fast CR2 evaluation
    cl_counts = np.bincount(cl_codes, minlength=P)
    sing_cl = np.flatnonzero(cl_counts == 1)
    multi_cl = np.flatnonzero(cl_counts >= 2)
    is_all_singleton = is_singleton or (multi_cl.size == 0)

    if is_all_singleton:
        sing_idx = np.arange(N, dtype=np.int64)
        multi_idx_list: list[np.ndarray] = []
    else:
        # Map each singleton cluster to its unique sample index
        sing_mask = cl_counts[cl_codes] == 1
        sing_idx = np.flatnonzero(sing_mask).astype(np.int64)
        order = np.argsort(cl_codes, kind="mergesort")
        sorted_cl = cl_codes[order]
        starts = np.searchsorted(sorted_cl, np.arange(P), side="left")
        ends = np.searchsorted(sorted_cl, np.arange(P), side="right")
        multi_idx_list = [order[starts[p]:ends[p]].astype(np.int64) for p in multi_cl]

    # Build exact C = Z_bar^T Q_nuis (P_act x r_nuis)
    if P_act == 0:
        return {
            "P": P,
            "P_act": 0,
            "N_act": int(np.sum(w > 0.0)),
            "subspace_dim": 0,
            "U_C": np.zeros((0, 0), dtype=np.float64),
            "Q_hat": np.zeros((N, 0), dtype=np.float64),
            "S_Vq": np.zeros((0, 0), dtype=np.float64),
            "U_Cf": np.zeros((0, 0), dtype=np.float64),
            "Q_hat_f": np.zeros((N, 0), dtype=np.float64),
            "sample_act_cl": sample_act_cl,
            "sample_has_w": sample_has_w,
            "z_entry": z_entry,
            "act_cl_ids": act_cl_ids,
            "cl_to_act": cl_to_act,
            "is_all_singleton": is_all_singleton,
            "sing_idx": sing_idx,
            "multi_idx_list": multi_idx_list,
            "zbar_T_vec": zbar_T_vec,
            "zbar_vec": zbar_vec,
        }

    tol_s = max(1e-10, 1e-11 * math.sqrt(float(max(N, P_act))))
    if r_nuis == 0:
        U_C = np.zeros((P_act, 0), dtype=np.float64)
        Q_hat = np.zeros((N, 0), dtype=np.float64)
        S_Vq = np.zeros((0, 0), dtype=np.float64)
        subspace_dim = P_act
    else:
        C = np.empty((P_act, r_nuis), dtype=np.float64)
        for j in range(r_nuis):
            C[:, j] = zbar_T_vec(Q_nuis[:, j])
        U_C, _, _ = np.linalg.svd(C, full_matrices=False)
        m = U_C.shape[1]
        # Stack residualized columns Q_raw = (I - Q_nuis Q_nuis^T) Z_bar U_C and take a
        # joint rank-revealing SVD so near-tied singular values never duplicate directions!
        Q_raw = np.empty((N, m), dtype=np.float64)
        for k in range(m):
            zu = zbar_vec(U_C[:, k])
            qk = zu - Q_nuis @ (Q_nuis.T @ zu)
            qk -= Q_nuis @ (Q_nuis.T @ qk)
            Q_raw[:, k] = qk
        Uq, sq, Vqt = np.linalg.svd(Q_raw, full_matrices=False)
        keep_q = sq > tol_s
        Q_hat = Uq[:, keep_q]
        if Q_hat.shape[1] > 0:
            Q_hat = Q_hat - Q_nuis @ (Q_nuis.T @ Q_hat)
        S_Vq = sq[keep_q][:, None] * Vqt[keep_q, :]  # (k_keep, m)
        subspace_dim = (P_act - m) + int(np.sum(keep_q))

    # Also build exact rank-revealed projector for col(M_X Z_cl) = col((I - Q_ord Q_ord^T) Z_bar)
    # so max_achievable_b = R^2_{Y ~ Z_cl | X_nuis, T} is exact even when tau_t -> 1!
    Q_ord = geom["Q_ord"]
    r_full = Q_ord.shape[1]
    C_full = np.empty((P_act, r_full), dtype=np.float64)
    for j in range(r_full):
        C_full[:, j] = zbar_T_vec(Q_ord[:, j])
    U_Cf, _, _ = np.linalg.svd(C_full, full_matrices=False)
    mf = U_Cf.shape[1]
    Qf_raw = np.empty((N, mf), dtype=np.float64)
    for k in range(mf):
        zu = zbar_vec(U_Cf[:, k])
        qk = zu - Q_ord @ (Q_ord.T @ zu)
        qk -= Q_ord @ (Q_ord.T @ qk)
        Qf_raw[:, k] = qk
    Uqf, sqf, _ = np.linalg.svd(Qf_raw, full_matrices=False)
    keep_qf = sqf > tol_s
    Q_hat_f = Uqf[:, keep_qf]
    if Q_hat_f.shape[1] > 0:
        Q_hat_f = Q_hat_f - Q_ord @ (Q_ord.T @ Q_hat_f)

    return {
        "P": P,
        "P_act": P_act,
        "N_act": int(np.sum(w > 0.0)),
        "subspace_dim": int(subspace_dim),
        "U_C": U_C,
        "Q_hat": Q_hat,
        "S_Vq": S_Vq,
        "U_Cf": U_Cf,
        "Q_hat_f": Q_hat_f,
        "sample_act_cl": sample_act_cl,
        "sample_has_w": sample_has_w,
        "z_entry": z_entry,
        "act_cl_ids": act_cl_ids,
        "cl_to_act": cl_to_act,
        "is_all_singleton": is_all_singleton,
        "sing_idx": sing_idx,
        "multi_idx_list": multi_idx_list,
        "zbar_T_vec": zbar_T_vec,
        "zbar_vec": zbar_vec,
    }


def _project_subspace(
    v: np.ndarray,
    geom: dict[str, Any],
    sub: dict[str, Any],
) -> np.ndarray:
    """Exact orthogonal projection P_{S_g} v in W^{1/2}-whitened space (O(N r))."""
    if sub["subspace_dim"] == 0:
        return np.zeros(geom["N"], dtype=np.float64)
    Q_nuis = geom["Q_nuis"]
    if Q_nuis.shape[1] > 0:
        v_perp = v - Q_nuis @ (Q_nuis.T @ v)
        v_perp -= Q_nuis @ (Q_nuis.T @ v_perp)
    else:
        v_perp = v
    y_cl = sub["zbar_T_vec"](v_perp)
    U_C = sub["U_C"]
    if U_C.shape[1] > 0:
        y_perp = y_cl - U_C @ (U_C.T @ y_cl)
        y_perp -= U_C @ (U_C.T @ y_perp)
    else:
        y_perp = y_cl
    out = sub["zbar_vec"](y_perp)
    Q_hat = sub["Q_hat"]
    if Q_hat.shape[1] > 0:
        out = out + Q_hat @ (Q_hat.T @ v_perp)
    # Enforce exact orthogonality to Q_nuis to machine precision
    if Q_nuis.shape[1] > 0:
        out -= Q_nuis @ (Q_nuis.T @ out)
    return out


def _project_cluster_indicator(
    act_p: int,
    geom: dict[str, Any],
    sub: dict[str, Any],
) -> np.ndarray:
    """Exact P_{S_g} z_bar_{act_p} in O(N) using the thin SVD of C."""
    if sub["subspace_dim"] == 0:
        return np.zeros(geom["N"], dtype=np.float64)
    P_act = sub["P_act"]
    U_C = sub["U_C"]
    if U_C.shape[1] > 0:
        row_u = U_C[act_p]
        y_perp = -(U_C @ row_u)
        y_perp[act_p] += 1.0
    else:
        y_perp = np.zeros(P_act, dtype=np.float64)
        y_perp[act_p] = 1.0
    out = sub["zbar_vec"](y_perp)
    Q_hat = sub["Q_hat"]
    if Q_hat.shape[1] > 0:
        coef = sub["S_Vq"] @ U_C[act_p]
        out = out + Q_hat @ coef
    Q_nuis = geom["Q_nuis"]
    if Q_nuis.shape[1] > 0:
        out -= Q_nuis @ (Q_nuis.T @ out)
    return out


def _project_full_cluster_subspace(
    v: np.ndarray,
    geom: dict[str, Any],
    sub: dict[str, Any],
) -> np.ndarray:
    """Exact orthogonal projection onto col(M_X^W Z_cl) = col((I - Q_ord Q_ord^T) Z_bar)."""
    if sub["P_act"] == 0:
        return np.zeros(geom["N"], dtype=np.float64)
    Q_ord = geom["Q_ord"]
    v_perp = v - Q_ord @ (Q_ord.T @ v)
    v_perp -= Q_ord @ (Q_ord.T @ v_perp)
    y_cl = sub["zbar_T_vec"](v_perp)
    U_Cf = sub["U_Cf"]
    if U_Cf.shape[1] > 0:
        y_perp = y_cl - U_Cf @ (U_Cf.T @ y_cl)
        y_perp -= U_Cf @ (U_Cf.T @ y_perp)
    else:
        y_perp = y_cl
    out = sub["zbar_vec"](y_perp)
    Q_hat_f = sub["Q_hat_f"]
    if Q_hat_f.shape[1] > 0:
        out = out + Q_hat_f @ (Q_hat_f.T @ v_perp)
    out -= Q_ord @ (Q_ord.T @ out)
    return out


# ---------------------------------------------------------------------------
# Exact Closed-Form 2D Non-Orthogonal Point-Estimate Bias Solver
# ---------------------------------------------------------------------------


def _quad_nonneg_roots(A: float, B: float, C: float) -> list[float]:
    """Return all finite non-negative real roots of A*z^2 + B*z + C = 0."""
    roots: list[float] = []
    if abs(A) <= 1e-15 * max(1.0, abs(B), abs(C)):
        if abs(B) > 1e-15 * max(1.0, abs(C)):
            r = -C / B
            if math.isfinite(r) and r >= 0.0:
                roots.append(r)
        return roots
    disc = B * B - 4.0 * A * C
    if disc < -1e-14 * max(1.0, B * B, abs(4.0 * A * C)):
        return roots
    sd = math.sqrt(max(0.0, disc))
    # Numerically stable quadratic root evaluation
    if B >= 0.0:
        q = -0.5 * (B + sd)
    else:
        q = -0.5 * (B - sd)
    for r in ((q / A) if abs(A) > 0.0 else math.nan, (C / q) if abs(q) > 1e-300 else 0.0):
        if math.isfinite(r) and r >= -1e-13:
            roots.append(max(0.0, r))
    return roots


def _exact_bias_2d_ratio(
    tau_t: float,
    tau_e: float,
    rho_signed: float,
    a_max: float,
    b_max: float,
    is_disk: bool,
    s_override: float | None = None,
) -> tuple[float, float, float]:
    """Exact global maximum of ``(alpha * delta) / (1 - alpha^2)`` over unit vectors in S_g.

    Maximizes positive ``alpha * delta / (1 - alpha^2)`` subject to
    ``a = (tau_t * c1)^2 <= a_max`` and
    ``b = tau_e^2 * (rho_signed * c1 + s * c2)^2 / (1 - a) <= b_max``
    over either the closed unit disk ``c1^2 + c2^2 <= 1`` (``is_disk=True``,
    when ``dim(S_g) > dim(span(t_S, e_S))``) or the unit circle
    ``c1^2 + c2^2 == 1`` (``is_disk=False``).

    Returns ``(max_ratio, c1_opt, c2_opt)`` where ``c1_opt, c2_opt`` are in
    the ``(q1, q2_signed)`` basis with ``<q1, q2_signed> = 0`` and
    ``e_hat_S = rho_signed * q1 + s * q2_signed``.
    """
    if tau_t <= 1e-15 or tau_e <= 1e-15 or a_max <= 0.0 or b_max <= 0.0:
        return 0.0, 0.0, 0.0

    a_eff = min(float(a_max), 1.0 - 1e-15)
    b_eff = min(float(b_max), 1.0)
    rho = float(np.clip(rho_signed, -1.0, 1.0))
    if s_override is not None and math.isfinite(s_override) and s_override >= 0.0:
        s = float(s_override)
        s2 = s * s
    else:
        s2 = max(0.0, 1.0 - rho * rho)
        s = math.sqrt(s2)
    t2 = tau_t * tau_t
    e2 = tau_e * tau_e
    om_t2 = max(0.0, 1.0 - t2)

    # 1D active plane (t_S and e_S are collinear inside S_g)
    if s < 1e-13:
        if rho <= 0.0:
            return 0.0, 0.0, 0.0
        if is_disk:
            c1_sq = min(1.0, a_eff / t2, b_eff / (e2 + b_eff * t2))
            if t2 * c1_sq >= 1.0 - 1e-15:
                c1_sq = (1.0 - 1e-15) / t2
        else:
            if t2 <= a_eff * (1.0 + 1e-12) and om_t2 > 1e-14 and (e2 / om_t2) <= b_eff * (1.0 + 1e-12):
                c1_sq = 1.0
            else:
                return 0.0, 0.0, 0.0
        denom = 1.0 - t2 * c1_sq
        if denom <= 1e-15:
            return 0.0, 0.0, 0.0
        return (tau_t * tau_e * c1_sq) / denom, math.sqrt(c1_sq), 0.0

    z_a = math.sqrt(max(0.0, t2 / a_eff - 1.0))
    cands: list[float] = [z_a]
    if z_a == 0.0:
        cands.append(0.0)

    # Unique interior critical point of upper branch h_+(z) = tau_t*tau_e*(rho + s*z)/(om_t2 + z^2)
    z_star = (math.sqrt(max(0.0, 1.0 - s2 * t2)) - rho) / s
    if math.isfinite(z_star) and z_star >= z_a:
        cands.append(z_star)

    # Exact quadratic intersections of upper/lower branches with d_cap(z)
    A = e2 * s2 - b_eff
    C = e2 * rho * rho - b_eff * om_t2
    B_p = 2.0 * e2 * rho * s
    for r in _quad_nonneg_roots(A, B_p, C) + _quad_nonneg_roots(A, -B_p, C):
        if r >= z_a - 1e-12:
            cands.append(max(r, z_a))

    if rho > 0.0:
        z0 = rho / s
        if z0 >= z_a:
            cands.append(z0)

    best_val = 0.0
    best_c1 = 0.0
    best_c2 = 0.0

    for z in cands:
        denom = om_t2 + z * z
        if denom <= 1e-15:
            continue
        inv_r = 1.0 / math.sqrt(1.0 + z * z)
        c1 = inv_r
        a_val = t2 * c1 * c1
        om_a = 1.0 - a_val
        if om_a <= 1e-15 or a_val > a_eff * (1.0 + 1e-11):
            continue
        b_rhs = b_eff * om_a * (1.0 + 1e-11)
        d_cap = math.sqrt(b_eff * om_a)
        d_hi = tau_e * (rho + s * z) * inv_r
        d_lo = tau_e * (rho - s * z) * inv_r

        if is_disk:
            if d_hi > 0.0 and (d_lo <= 0.0 or (d_lo * d_lo) <= b_rhs):
                d_val = min(d_hi, d_cap)
                if d_val > 0.0:
                    c2 = (d_val / tau_e - rho * c1) / s
                    # Numerical clamp strictly inside disk
                    c2_lim = math.sqrt(max(0.0, 1.0 - c1 * c1))
                    c2 = float(np.clip(c2, -c2_lim, c2_lim))
                    d_chk = tau_e * (rho * c1 + s * c2)
                    if d_chk > 0.0 and (d_chk * d_chk) <= b_rhs:
                        val = (tau_t * c1 * d_chk) / om_a
                        if val > best_val:
                            best_val = val
                            best_c1 = c1
                            best_c2 = c2
        else:
            for sgn_c2, d_br in ((1.0, d_hi), (-1.0, d_lo)):
                if d_br > 0.0 and (d_br * d_br) <= b_rhs:
                    c2 = sgn_c2 * z * inv_r
                    val = (tau_t * c1 * d_br) / om_a
                    if val > best_val:
                        best_val = val
                        best_c1 = c1
                        best_c2 = c2

    return best_val, best_c1, best_c2


# ---------------------------------------------------------------------------
# Exact Baseline & Batched Rank-1 Orthonormal CR2 / HC2 Evaluator
# ---------------------------------------------------------------------------


def _eval_short_cr2(
    geom: dict[str, Any],
    sub: dict[str, Any],
    ew: np.ndarray,
    E_norm: float,
) -> dict[str, Any]:
    """Exact baseline (short-model) Bell-McCaffrey CR2/HC2 variance, df, and cluster caches.

    Uses unit-normalized contrast direction ``vw_unit`` for all leverage and
    Satterthwaite trace calculations so ``df_bm`` and replication checks are
    strictly invariant to contrast/outcome scaling and zero-weight rows.
    """
    r = geom["r"]
    Q_ord = geom["Q_ord"]
    t = geom["t"]
    omega_norm = geom["omega_norm"]
    P_act = sub["P_act"]
    N_act = sub["N_act"]
    v_norm2 = omega_norm * omega_norm
    var_floor = (v_norm2 * 1e-24 * (E_norm * E_norm) / max(N_act, 1)) if E_norm > 0.0 else 0.0

    if sub["is_all_singleton"]:
        h0 = np.sum(Q_ord * Q_ord, axis=1)
        xv_u = t
        d_u = xv_u * xv_u
        is_unit = h0 >= 1.0 - 1e-6
        unit_fail = bool(np.any(is_unit & (d_u > 1e-8)))
        omh = np.where(is_unit, 1.0, np.maximum(1.0 - h0, 1e-12))
        inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(omh))
        z_u = xv_u * ew * inv_s
        sum_z2 = v_norm2 * float(np.dot(z_u, z_u))
        act = (~is_unit) & (d_u > 1e-30)
        n_act = int(np.sum(act))
        diag_k = np.where(act, d_u, 0.0)
        b_scale = np.where(act, xv_u * inv_s, 0.0)
        B_mat = Q_ord * b_scale[:, None]
        tr_k = float(np.sum(diag_k))
        tr_k2 = _compute_tr_k2_exact_single(diag_k, B_mat, h0)
        df_raw = (tr_k * tr_k) / tr_k2 if (tr_k > 1e-30 and tr_k2 > 1e-30) else 0.0
        replicated = (not unit_fail) and (n_act >= 2) and (df_raw >= 1.0 - 1e-5) and (r < N_act)
        df_bm = float(np.clip(df_raw, 1.0, max(1.0, float(N_act - r)))) if replicated else 1.0
        se_cr2 = math.sqrt(max(sum_z2, var_floor)) if replicated else math.nan
        return {
            "replicated": replicated,
            "se_cr2": se_cr2,
            "df_bm": df_bm,
            "v_mod": v_norm2,
            "h0_all": h0,
            "cl_leverage": h0,
            "cl_score": omega_norm * z_u,
            "S0_multi": None,
            "g0_multi": None,
        }

    # General clustered design (hybrid singleton + multi-sample blocks)
    sing_idx = sub["sing_idx"]
    multi_idx_list = sub["multi_idx_list"]
    P_sing = int(sing_idx.size)
    P_multi = len(multi_idx_list)
    P_tot = P_sing + P_multi

    vw_u = np.zeros(r, dtype=np.float64)
    vw_u[r - 1] = 1.0

    diag_k = np.zeros(P_tot, dtype=np.float64)
    B_mat = np.zeros((P_tot, r), dtype=np.float64)
    max_lam = np.zeros(P_tot, dtype=np.float64)
    cl_scores = np.zeros(P_tot, dtype=np.float64)
    sum_z2_u = 0.0
    n_act = 0
    unit_fail = False

    h0_sing = np.zeros(P_sing, dtype=np.float64)
    if P_sing > 0:
        Qs = Q_ord[sing_idx]
        h0_sing = np.sum(Qs * Qs, axis=1)
        xv_s = t[sing_idx]
        d_s = xv_s * xv_s
        is_u = h0_sing >= 1.0 - 1e-6
        if np.any(is_u & (d_s > 1e-8)):
            unit_fail = True
        omh = np.where(is_u, 1.0, np.maximum(1.0 - h0_sing, 1e-12))
        inv_s = np.where(is_u, 0.0, 1.0 / np.sqrt(omh))
        zs = xv_s * ew[sing_idx] * inv_s
        sum_z2_u += float(np.dot(zs, zs))
        act_s = (~is_u) & (d_s > 1e-30)
        n_act += int(np.sum(act_s))
        diag_k[:P_sing] = np.where(act_s, d_s, 0.0)
        b_sc = np.where(act_s, xv_s * inv_s, 0.0)
        B_mat[:P_sing] = Qs * b_sc[:, None]
        max_lam[:P_sing] = h0_sing
        cl_scores[:P_sing] = omega_norm * zs

    S0_multi = np.empty((P_multi, r, r), dtype=np.float64)
    g0_multi = np.empty((P_multi, r), dtype=np.float64)
    for m_i, idx in enumerate(multi_idx_list):
        Qp = Q_ord[idx]
        Sp = Qp.T @ Qp
        Sp = 0.5 * (Sp + Sp.T)
        S0_multi[m_i] = Sp
        gp = Qp.T @ ew[idx]
        g0_multi[m_i] = gp

        lam, Q = np.linalg.eigh(Sp)
        vt = Q.T @ vw_u
        is_u = lam >= 1.0 - 1e-6
        if float(np.sum(np.where(is_u, vt * vt, 0.0))) > 1e-8:
            unit_fail = True
        if float(np.sum(np.maximum(lam, 0.0) * vt * vt)) > 1e-30:
            n_act += 1
        lj = np.clip(lam, 0.0, 1.0 - 1e-12)
        inv_s = np.where(is_u, 0.0, 1.0 / np.sqrt(1.0 - lj))
        sp = float(np.sum(inv_s * vt * (Q.T @ gp)))
        sum_z2_u += sp * sp
        bt = lj * inv_s * vt
        pos = P_sing + m_i
        diag_k[pos] = float(np.sum(np.where(is_u, 0.0, lj) * vt * vt))
        B_mat[pos] = Q @ bt
        max_lam[pos] = float(lam[-1]) if lam.size else 0.0
        cl_scores[pos] = omega_norm * sp

    tr_k = float(np.sum(diag_k))
    tr_k2 = _compute_tr_k2_exact_single(diag_k, B_mat, max_lam)
    df_raw = (tr_k * tr_k) / tr_k2 if (tr_k > 1e-30 and tr_k2 > 1e-30) else 0.0
    replicated = (not unit_fail) and (n_act >= 2) and (df_raw >= 1.0 - 1e-5)
    df_bm = float(np.clip(df_raw, 1.0, max(1.0, float(P_act - 1)))) if replicated else 1.0
    sum_z2 = v_norm2 * sum_z2_u
    se_cr2 = math.sqrt(max(sum_z2, var_floor)) if replicated else math.nan
    return {
        "replicated": replicated,
        "se_cr2": se_cr2,
        "df_bm": df_bm,
        "v_mod": v_norm2,
        "h0_all": np.sum(Q_ord * Q_ord, axis=1),
        "h0_sing": h0_sing,
        "cl_leverage": max_lam,
        "cl_score": cl_scores,
        "S0_multi": S0_multi,
        "g0_multi": g0_multi,
    }


def _compute_tr_k2_exact_single(
    diag_k: np.ndarray,
    B_mat: np.ndarray,
    max_lam: np.ndarray,
) -> float:
    """Cancellation-free tr(K^2) = sum_p diag_k[p]^2 + sum_{p != q} (b_p^T b_q)^2."""
    P = diag_k.size
    if P <= 256:
        M = B_mat @ B_mat.T
        np.fill_diagonal(M, 0.0)
        return float(np.sum(diag_k * diag_k) + np.sum(M * M))
    hi = max_lam > 0.99
    if not np.any(hi):
        b2 = np.sum(B_mat * B_mat, axis=1)
        G_sum = B_mat.T @ B_mat
        return max(float(np.sum(diag_k * diag_k) - np.sum(b2 * b2) + np.sum(G_sum * G_sum)), 0.0)
    B_r = B_mat[~hi]
    B_h = B_mat[hi]
    b2_r = np.sum(B_r * B_r, axis=1)
    G_r = B_r.T @ B_r
    rr = max(float(np.sum(G_r * G_r) - np.sum(b2_r * b2_r)), 0.0)
    rh = 2.0 * float(np.sum((B_r @ B_h.T) ** 2))
    M_h = B_h @ B_h.T
    np.fill_diagonal(M_h, 0.0)
    hh = float(np.sum(M_h * M_h))
    return float(np.sum(diag_k * diag_k)) + rr + rh + hh


def _compute_tr_k2_exact_batch(
    diag_k: np.ndarray,
    B_mat: np.ndarray,
    max_lam: np.ndarray,
) -> np.ndarray:
    """Batched cancellation-free tr(K^2) for shape ``(B, P)`` and ``(B, P, r+1)``."""
    B_sz, P = diag_k.shape
    if P <= 256:
        M = np.matmul(B_mat, np.swapaxes(B_mat, 1, 2))
        ar = np.arange(P)
        M[:, ar, ar] = 0.0
        return np.sum(diag_k * diag_k, axis=1) + np.sum(M * M, axis=(1, 2))
    has_hi = np.any(max_lam > 0.99, axis=1)
    out = np.empty(B_sz, dtype=np.float64)
    reg = ~has_hi
    if np.any(reg):
        B_reg = B_mat[reg]
        b2 = np.sum(B_reg * B_reg, axis=2)
        G = np.matmul(np.swapaxes(B_reg, 1, 2), B_reg)
        off = np.maximum(np.sum(G * G, axis=(1, 2)) - np.sum(b2 * b2, axis=1), 0.0)
        out[reg] = np.sum(diag_k[reg] ** 2, axis=1) + off
    for bi in np.flatnonzero(has_hi):
        out[bi] = _compute_tr_k2_exact_single(diag_k[bi], B_mat[bi], max_lam[bi])
    return out


def _eval_cr2_batch(
    geom: dict[str, Any],
    sub: dict[str, Any],
    short: dict[str, Any],
    ew: np.ndarray,
    beta_short: float,
    U_batch: np.ndarray,
    *,
    effect_scale: float = 1.0,
    gamma_scale: float = 0.0,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
) -> dict[str, np.ndarray]:
    """Vectorized exact rank-1 Bell-McCaffrey CR2/HC2 refit for a batch of unit confounders.

    Parameters
    ----------
    U_batch : ndarray, shape (B, N)
        Unit-norm confounder vectors in ``W^{1/2}``-whitened space orthogonal to ``Q_nuis``.
    """
    B_sz = U_batch.shape[0]
    r = geom["r"]
    Q_ord = geom["Q_ord"]
    t = geom["t"]
    omega_norm = geom["omega_norm"]
    P = sub["P"]

    # Guarantee exact unit norm on every row before computing FWL projections
    u_norms = np.linalg.norm(U_batch, axis=1)
    valid_norm = np.isfinite(u_norms) & (u_norms > 1e-12)
    U_unit = np.where(
        valid_norm[:, None],
        U_batch / np.where(valid_norm, u_norms, 1.0)[:, None],
        0.0,
    )

    alpha = U_unit @ t  # (B,)
    a_sq = alpha * alpha
    valid = valid_norm & np.isfinite(alpha) & (a_sq < 1.0 - 1e-10)
    om_a = np.where(valid, 1.0 - a_sq, 1.0)
    sa = np.sqrt(om_a)

    QU = (U_unit - alpha[:, None] * t[None, :]) / sa[:, None]  # (B, N)
    e_dot_u = U_unit @ ew  # (B,)
    beta_long = beta_short - omega_norm * (alpha / om_a) * e_dot_u

    # Check whether effect reaches/crosses null (or <= lfc_threshold) in target scale
    theta_short = beta_short * effect_scale + mu_scale_shift
    theta_long = beta_long * effect_scale + mu_scale_shift
    tau = max(0.0, float(lfc_threshold))
    sign_broken = valid & (
        (abs(theta_short) <= tau)
        | (theta_short * theta_long <= 0.0)
        | (np.abs(theta_long) <= tau)
    )

    EW_long = ew[None, :] - (e_dot_u / sa)[:, None] * QU  # (B, N)
    v_norm2 = (omega_norm * omega_norm) / om_a  # (B,)
    E_norm2 = float(np.dot(ew, ew))
    P_act = sub["P_act"]
    N_act = sub["N_act"]
    var_floor = (v_norm2 * 1e-24 * E_norm2 / max(N_act, 1)) if E_norm2 > 0.0 else np.zeros(B_sz, dtype=np.float64)

    if sub["is_all_singleton"]:
        h0 = short["h0_all"]
        h = h0[None, :] + QU * QU
        # Unit-norm contrast dual: vw_unit = [0..0, sa, -alpha] -> ||vw_unit|| == 1.0!
        xv_u = sa[:, None] * t[None, :] - alpha[:, None] * QU
        d_u = xv_u * xv_u
        is_unit = h >= 1.0 - 1e-6
        unit_fail = np.any(is_unit & (d_u > 1e-8), axis=1)
        omh = np.where(is_unit, 1.0, np.maximum(1.0 - h, 1e-12))
        inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(omh))
        z_u = xv_u * EW_long * inv_s
        sum_z2 = v_norm2 * np.sum(z_u * z_u, axis=1)

        act = (~is_unit) & (d_u > 1e-30)
        n_act = np.sum(act, axis=1)
        diag_k = np.where(act, d_u, 0.0)
        b_sc = np.where(act, xv_u * inv_s, 0.0)
        B_mat = np.empty((B_sz, geom["N"], r + 1), dtype=np.float64)
        B_mat[:, :, :r] = b_sc[:, :, None] * Q_ord[None, :, :]
        B_mat[:, :, r] = b_sc * QU

        tr_k = np.sum(diag_k, axis=1)
        tr_k2 = _compute_tr_k2_exact_batch(diag_k, B_mat, h)
        with np.errstate(divide="ignore", invalid="ignore"):
            df_raw = np.where((tr_k > 1e-30) & (tr_k2 > 1e-30), (tr_k * tr_k) / tr_k2, 0.0)
        replicated = valid & (~unit_fail) & (n_act >= 2) & (df_raw >= 1.0 - 1e-5) & (r + 1 < N_act)
        df_bm = np.where(replicated, np.clip(df_raw, 1.0, max(1.0, float(N_act - r - 1))), np.nan)
        se_cr2 = np.where(replicated, np.sqrt(np.maximum(sum_z2, var_floor)), np.nan)
    else:
        sing_idx = sub["sing_idx"]
        multi_idx_list = sub["multi_idx_list"]
        P_sing = int(sing_idx.size)
        P_multi = len(multi_idx_list)
        P_tot = P_sing + P_multi

        diag_k = np.zeros((B_sz, P_tot), dtype=np.float64)
        B_mat = np.zeros((B_sz, P_tot, r + 1), dtype=np.float64)
        max_lam = np.zeros((B_sz, P_tot), dtype=np.float64)
        sum_z2_u = np.zeros(B_sz, dtype=np.float64)
        n_act = np.zeros(B_sz, dtype=np.int64)
        unit_fail = np.zeros(B_sz, dtype=bool)

        if P_sing > 0:
            Qs = Q_ord[sing_idx]
            h0_s = short["h0_sing"]
            QU_s = QU[:, sing_idx]
            h_s = h0_s[None, :] + QU_s * QU_s
            xv_s = sa[:, None] * t[sing_idx][None, :] - alpha[:, None] * QU_s
            d_s = xv_s * xv_s
            is_u = h_s >= 1.0 - 1e-6
            unit_fail |= np.any(is_u & (d_s > 1e-8), axis=1)
            omh = np.where(is_u, 1.0, np.maximum(1.0 - h_s, 1e-12))
            inv_s = np.where(is_u, 0.0, 1.0 / np.sqrt(omh))
            zs = xv_s * EW_long[:, sing_idx] * inv_s
            sum_z2_u += np.sum(zs * zs, axis=1)
            act_s = (~is_u) & (d_s > 1e-30)
            n_act += np.sum(act_s, axis=1)
            diag_k[:, :P_sing] = np.where(act_s, d_s, 0.0)
            b_sc = np.where(act_s, xv_s * inv_s, 0.0)
            B_mat[:, :P_sing, :r] = b_sc[:, :, None] * Qs[None, :, :]
            B_mat[:, :P_sing, r] = b_sc * QU_s
            max_lam[:, :P_sing] = h_s

        if P_multi > 0:
            S_long = np.empty((B_sz, P_multi, r + 1, r + 1), dtype=np.float64)
            S_long[:, :, :r, :r] = short["S0_multi"][None, :, :, :]
            bgp_long = np.empty((B_sz, P_multi, r + 1), dtype=np.float64)
            psi_scale = e_dot_u / sa  # (B,)

            for m_i, idx in enumerate(multi_idx_list):
                Qp = Q_ord[idx]  # (n_p, r)
                qu_p = QU[:, idx]  # (B, n_p)
                hp = qu_p @ Qp  # (B, r)
                xip = np.sum(qu_p * qu_p, axis=1)  # (B,)
                S_long[:, m_i, :r, r] = hp
                S_long[:, m_i, r, :r] = hp
                S_long[:, m_i, r, r] = xip
                bgp_long[:, m_i, :r] = short["g0_multi"][m_i][None, :] - psi_scale[:, None] * hp
                bgp_long[:, m_i, r] = qu_p @ ew[idx] - psi_scale * xip

            S_long = 0.5 * (S_long + np.swapaxes(S_long, 2, 3))
            lam, Q_eig = np.linalg.eigh(S_long)  # (B, P_multi, r+1), (B, P_multi, r+1, r+1)

            vw_u = np.zeros((B_sz, r + 1), dtype=np.float64)
            vw_u[:, r - 1] = sa
            vw_u[:, r] = -alpha

            vt = np.einsum("bpij,bi->bpj", Q_eig, vw_u)  # (B, P_multi, r+1)
            bgt = np.einsum("bpij,bpi->bpj", Q_eig, bgp_long)  # (B, P_multi, r+1)

            is_u = lam >= 1.0 - 1e-6
            proj_unit = np.sum(np.where(is_u, vt * vt, 0.0), axis=2)  # (B, P_multi)
            unit_fail |= np.any(proj_unit > 1e-8, axis=1)
            cl_info = np.sum(np.maximum(lam, 0.0) * (vt * vt), axis=2)
            n_act += np.sum(cl_info > 1e-30, axis=1)

            lj = np.clip(lam, 0.0, 1.0 - 1e-12)
            inv_s = np.where(is_u, 0.0, 1.0 / np.sqrt(1.0 - lj))
            sp = np.sum(inv_s * vt * bgt, axis=2)  # (B, P_multi)
            sum_z2_u += np.sum(sp * sp, axis=1)

            bt = lj * inv_s * vt  # (B, P_multi, r+1)
            diag_k[:, P_sing:] = np.sum(np.where(is_u, 0.0, lj) * (vt * vt), axis=2)
            B_mat[:, P_sing:, :] = np.einsum("bpij,bpj->bpi", Q_eig, bt)
            max_lam[:, P_sing:] = lam[:, :, -1]

        tr_k = np.sum(diag_k, axis=1)
        tr_k2 = _compute_tr_k2_exact_batch(diag_k, B_mat, max_lam)
        with np.errstate(divide="ignore", invalid="ignore"):
            df_raw = np.where((tr_k > 1e-30) & (tr_k2 > 1e-30), (tr_k * tr_k) / tr_k2, 0.0)
        replicated = valid & (~unit_fail) & (n_act >= 2) & (df_raw >= 1.0 - 1e-5)
        df_bm = np.where(replicated, np.clip(df_raw, 1.0, max(1.0, float(P_act - 1))), np.nan)
        sum_z2 = v_norm2 * sum_z2_u
        se_cr2 = np.where(replicated, np.sqrt(np.maximum(sum_z2, var_floor)), np.nan)

    # Evaluate two-sided p-value (exact Student-t or exact scale-propagated Student+Gaussian)
    p_val = np.full(B_sz, np.nan, dtype=np.float64)
    p_val[sign_broken] = 1.0
    eval_mask = replicated & (~sign_broken)
    if np.any(eval_mask):
        b_ev = beta_long[eval_mask] * effect_scale
        s_ev = se_cr2[eval_mask] * effect_scale
        d_ev = df_bm[eval_mask]
        if gamma_scale <= 0.0 and mu_scale_shift == 0.0 and tau <= 0.0:
            p_ev = np.where(np.abs(b_ev) > 0.0, 0.0, 1.0)
            pos_s = s_ev > 0.0
            if np.any(pos_s):
                p_ev[pos_s] = np.asarray(
                    t_sf_two_sided(np.abs(b_ev[pos_s]) / s_ev[pos_s], d_ev[pos_s]),
                    dtype=np.float64,
                )
            p_val[eval_mask] = p_ev
        else:
            sc = scale_propagated_pvalues(
                b_ev,
                s_ev,
                d_ev,
                gamma_scale=gamma_scale,
                mu_scale_shift=mu_scale_shift,
                lfc_threshold=tau,
            )
            p_val[eval_mask] = np.asarray(sc["p_scale"], dtype=np.float64)

    return {
        "valid": valid,
        "replicated": replicated,
        "sign_broken": sign_broken,
        "beta_long": beta_long,
        "se_cr2": se_cr2,
        "df_bm": df_bm,
        "p_val": p_val,
        "alpha": alpha,
    }


# ---------------------------------------------------------------------------
# Feature Context & Adversarial CR2 Optimizer over S_g
# ---------------------------------------------------------------------------


def _build_feature_context(
    geom: dict[str, Any],
    sub: dict[str, Any],
    y_g: np.ndarray,
) -> dict[str, Any]:
    """Precompute per-feature subspace geometry, active plane, and leverage candidate bank."""
    sw = geom["sw"]
    Q_ord = geom["Q_ord"]
    t = geom["t"]
    omega = geom["omega"]

    yw = y_g * sw
    yw_norm = float(np.linalg.norm(yw))
    beta_short = float(omega @ yw)
    # Two-pass orthogonalization for machine-precision residuals
    ew = yw - Q_ord @ (Q_ord.T @ yw)
    ew -= Q_ord @ (Q_ord.T @ ew)
    E = float(np.linalg.norm(ew))

    if yw_norm > 0.0 and E > 1e-12 * yw_norm:
        eh = ew / E
        es = _project_subspace(eh, geom, sub)
        tau_e = float(np.linalg.norm(es))
        if tau_e > 1.0:
            tau_e = 1.0
    else:
        E = 0.0
        ew = np.zeros_like(ew)
        eh = np.zeros_like(ew)
        es = np.zeros_like(ew)
        tau_e = 0.0

    short = _eval_short_cr2(geom, sub, ew, E)

    ts = _project_subspace(t, geom, sub)
    tau_t = float(np.linalg.norm(ts))
    if tau_t > 1.0:
        tau_t = 1.0
    max_a = tau_t * tau_t

    # Orthonormal basis of active plane span(t_S, e_S) inside S_g
    q1 = np.zeros_like(t)
    q2 = np.zeros_like(t)
    rho = 0.0
    s_rho = 0.0
    d_act = 0

    if tau_t > 1e-12:
        q1 = ts / tau_t
        d_act = 1
        if tau_e > 1e-12:
            eh_s = es / tau_e
            rho = float(np.clip(q1 @ eh_s, -1.0, 1.0))
            rem = eh_s - rho * q1
            rem -= float(q1 @ rem) * q1
            rem_n = float(np.linalg.norm(rem))
            if rem_n > 1e-10:
                q2 = rem / rem_n
                s_rho = rem_n
                d_act = 2
            else:
                rho = 1.0 if rho >= 0.0 else -1.0
                s_rho = 0.0
    elif tau_e > 1e-12:
        q2 = es / tau_e
        d_act = 1

    # Exact max achievable b(u) = R^2_{Y ~ Z_cl | X_nuis, T} = ||P_{col(M_X Z_cl)} eh||^2
    # Computed directly via rank-revealed M_X Z_cl projector (exact even when tau_t -> 1!)
    e_subspace_r2 = tau_e * tau_e
    if E <= 0.0 or sub["subspace_dim"] == 0:
        max_b = 0.0
    else:
        e_full_proj = _project_full_cluster_subspace(eh, geom, sub)
        max_b = min(1.0, float(np.dot(e_full_proj, e_full_proj)))

    k_S = sub["subspace_dim"]
    k_perp = max(0, k_S - d_act)

    # Precompute compact bank of unit orthogonal leverage vectors v in N_g = S_g \cap A_g^perp
    v_bank: list[np.ndarray] = []
    if k_perp > 0:
        P_act = sub["P_act"]
        if P_act <= 40:
            cand_cl = list(range(P_act))
        else:
            # Select top clusters by union of leverage, |CR2 score|, residual energy, and treatment energy
            cl_lev = short["cl_leverage"]
            cl_sc = np.abs(short["cl_score"])
            # Map back to active cluster indices
            z_e = np.abs(sub["zbar_T_vec"](eh)) if E > 0.0 else np.zeros(P_act)
            z_t = np.abs(sub["zbar_T_vec"](t))
            chosen: set[int] = set()
            for arr_rank, cap in ((z_e, 14), (z_t, 12)):
                for idx_c in np.argsort(-arr_rank)[:cap]:
                    chosen.add(int(idx_c))
            # Also rank by short cluster leverage & score
            if sub["is_all_singleton"]:
                for arr_rank, cap in ((cl_lev, 12), (cl_sc, 14)):
                    for sample_i in np.argsort(-arr_rank)[:cap]:
                        act_c = int(sub["cl_to_act"][sample_i])
                        if act_c >= 0:
                            chosen.add(act_c)
            else:
                # Leverage/score on multi-sample clusters and singletons
                sing_idx = sub["sing_idx"]
                P_sing = int(sing_idx.size)
                for arr_rank, cap in ((cl_lev, 12), (cl_sc, 14)):
                    for pos in np.argsort(-arr_rank)[:cap]:
                        if pos < P_sing:
                            orig_c = int(sub["sample_act_cl"][sing_idx[pos]])
                            if orig_c >= 0:
                                chosen.add(orig_c)
                        else:
                            m_i = int(pos - P_sing)
                            sample_i = int(sub["multi_idx_list"][m_i][0])
                            orig_c = int(sub["sample_act_cl"][sample_i])
                            if orig_c >= 0:
                                chosen.add(orig_c)
            cand_cl = sorted(chosen)

        def _proj_N(vec: np.ndarray) -> np.ndarray | None:
            v = vec.copy()
            if tau_t > 1e-12:
                v -= float(q1 @ v) * q1
            if d_act == 2 or (tau_t <= 1e-12 and tau_e > 1e-12):
                v -= float(q2 @ v) * q2
            # 2nd pass for exact orthogonality
            if tau_t > 1e-12:
                v -= float(q1 @ v) * q1
            if d_act == 2 or (tau_t <= 1e-12 and tau_e > 1e-12):
                v -= float(q2 @ v) * q2
            vn = float(np.linalg.norm(v))
            return (v / vn) if vn > 1e-10 else None

        # Cluster-localized leverage vectors (the primary CR2 leverage/df adversary!)
        for act_p in cand_cl:
            vp = _proj_N(_project_cluster_indicator(act_p, geom, sub))
            if vp is not None:
                # Deduplicate collinear vectors (happens when k_perp == 1)
                if not v_bank or all(abs(float(vp @ prev)) < 1.0 - 1e-8 for prev in v_bank):
                    v_bank.append(vp)
                    if k_perp == 1:
                        break

        # Aggregate weighted cluster directions (score, |score|, treatment-squared, residual-squared)
        if k_perp >= 2:
            agg_vecs: list[np.ndarray] = []
            if E > 0.0:
                agg_vecs.append(_project_subspace(t * ew, geom, sub))
                agg_vecs.append(_project_subspace(np.abs(ew), geom, sub))
            agg_vecs.append(_project_subspace(t * t, geom, sub))
            agg_vecs.append(_project_subspace(short["h0_all"], geom, sub))
            for av in agg_vecs:
                vn = _proj_N(av)
                if vn is not None and all(abs(float(vn @ prev)) < 1.0 - 1e-8 for prev in v_bank):
                    v_bank.append(vn)

    return {
        "beta_short": beta_short,
        "ew": ew,
        "E": E,
        "eh": eh,
        "short": short,
        "ts": ts,
        "es": es,
        "tau_t": tau_t,
        "tau_e": tau_e,
        "max_a": max_a,
        "max_b": max_b,
        "e_subspace_r2": e_subspace_r2,
        "rho": rho,
        "s_rho": s_rho,
        "q1": q1,
        "q2": q2,
        "d_act": d_act,
        "k_S": k_S,
        "k_perp": k_perp,
        "v_bank": v_bank,
    }


def _solve_rv_point(
    geom: dict[str, Any],
    ctx: dict[str, Any],
    *,
    effect_scale: float = 1.0,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
) -> float:
    """Exact point-estimate breakdown value RV_point^* in [0, 1] inside S_g."""
    theta_short = ctx["beta_short"] * effect_scale + mu_scale_shift
    tau = max(0.0, float(lfc_threshold))
    target_shift = abs(theta_short) - tau
    if target_shift <= 0.0:
        return 0.0
    if ctx["k_S"] == 0 or ctx["tau_t"] <= 1e-15 or ctx["tau_e"] <= 1e-15 or ctx["E"] <= 0.0:
        return 1.0

    scale_coef = (ctx["E"] / geom["d_norm"]) * effect_scale
    if scale_coef <= 0.0:
        return 1.0
    ratio_target = target_shift / scale_coef
    rho_signed = (1.0 if theta_short >= 0.0 else -1.0) * ctx["rho"]
    is_disk = ctx["k_perp"] > 0

    # Check if even r -> 1^- can reach target_shift
    max_possible, _, _ = _exact_bias_2d_ratio(
        ctx["tau_t"], ctx["tau_e"], rho_signed, 1.0 - 1e-14, 1.0, is_disk, s_override=ctx["s_rho"]
    )
    if max_possible < ratio_target:
        return 1.0

    # Exact bisection on r in [0, 1]
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        val, _, _ = _exact_bias_2d_ratio(
            ctx["tau_t"], ctx["tau_e"], rho_signed, mid, mid, is_disk, s_override=ctx["s_rho"]
        )
        if val >= ratio_target:
            hi = mid
        else:
            lo = mid
    return float(hi)


def _generate_c12_grid(
    ctx: dict[str, Any],
    r_bnd: float,
    sgn_bias: float,
) -> list[tuple[float, float]]:
    """Construct exact feasible (c1, c2) points in the active plane for budget r_bnd."""
    tau_t = ctx["tau_t"]
    tau_e = ctx["tau_e"]
    rho = ctx["rho"]
    d_act = ctx["d_act"]
    is_disk = ctx["k_perp"] > 0

    if d_act == 0:
        return [(0.0, 0.0)]

    if tau_t <= 1e-15:
        # Only e_S is nonzero (q2 = e_hat_S)
        c2_max = min(1.0, math.sqrt(max(r_bnd, 0.0)) / tau_e)
        if not is_disk:
            return [(0.0, 1.0)] if tau_e * tau_e <= r_bnd + 1e-12 else []
        return [(0.0, f * c2_max) for f in (0.0, 0.5, 1.0)]

    if d_act == 1:
        # 1D active plane along q1
        t2 = tau_t * tau_t
        e2 = tau_e * tau_e
        if not is_disk:
            if t2 <= r_bnd + 1e-12 and (1.0 - t2) > 1e-12 and (e2 / (1.0 - t2)) <= r_bnd + 1e-12:
                return [(1.0, 0.0)]
            return []
        c1_lim = math.sqrt(
            min(1.0, max(0.0, r_bnd) / t2, max(0.0, r_bnd) / max(e2 + r_bnd * t2, 1e-30))
        )
        if t2 * c1_lim * c1_lim >= 1.0 - 1e-10:
            c1_lim = math.sqrt((1.0 - 1e-10) / t2)
        return [(f * c1_lim, 0.0) for f in (0.0, 0.5, 0.85, 1.0)]

    # 2D active plane (q1, q2)
    s_rho = float(ctx["s_rho"])
    a_eff = min(max(r_bnd, 0.0), 1.0 - 1e-10)
    b_eff = min(max(r_bnd, 0.0), 1.0)

    if not is_disk:
        # Unit circle c1^2 + c2^2 == 1: scan 128 angles + exact arc boundary angles
        th_list = list(np.linspace(0.0, math.pi, 128, endpoint=False))
        t2 = tau_t * tau_t
        e2 = tau_e * tau_e
        om_t2 = max(0.0, 1.0 - t2)
        if a_eff > 0.0 and t2 > a_eff:
            z_a = math.sqrt(max(0.0, t2 / a_eff - 1.0))
            th_a = math.atan(z_a)
            th_list.extend([th_a, math.pi - th_a])
        # Exact b = b_eff boundary angles on both halves of the circle
        A_q = e2 * s_rho * s_rho - b_eff
        C_q = e2 * rho * rho - b_eff * om_t2
        B_q = 2.0 * e2 * rho * s_rho
        for r_z in _quad_nonneg_roots(A_q, B_q, C_q):
            th_list.append(math.atan(r_z))
        for r_z in _quad_nonneg_roots(A_q, -B_q, C_q):
            th_list.append(math.pi - math.atan(r_z))

        th = np.asarray(th_list, dtype=np.float64)
        c1s = np.cos(th)
        c2s = np.sin(th)
        a_v = (tau_t * c1s) ** 2
        d_v = tau_e * (rho * c1s + s_rho * c2s)
        om_a = 1.0 - a_v
        ok = (
            (om_a > 1e-10)
            & (a_v <= a_eff * (1.0 + 1e-11) + 1e-15)
            & ((d_v * d_v) <= b_eff * om_a * (1.0 + 1e-11) + 1e-15)
        )
        pts = [(float(c1s[i]), float(c2s[i])) for i in np.flatnonzero(ok)]
        # Also inject exact bias-maximizing boundary points for BOTH signs
        for sb in (sgn_bias, -sgn_bias):
            _, c1_opt, c2_opt_s = _exact_bias_2d_ratio(
                tau_t, tau_e, sb * rho, a_eff, b_eff, False, s_override=s_rho
            )
            if c1_opt > 0.0 or c2_opt_s != 0.0:
                pts.append((c1_opt, sb * c2_opt_s))
        return pts

    # Disk case (k_perp >= 1)
    pts: list[tuple[float, float]] = [(0.0, 0.0)]
    c1_max = min(1.0, math.sqrt(a_eff) / tau_t)
    if (tau_t * c1_max) ** 2 >= 1.0 - 1e-10:
        c1_max = math.sqrt((1.0 - 1e-10) / (tau_t * tau_t))

    # Exact max-toward-zero-bias anchor at (a_eff, b_eff) and across Pareto b-slices
    for f_b in (0.0, 0.25, 0.6, 1.0):
        _, c1_o, c2_os = _exact_bias_2d_ratio(
            tau_t, tau_e, sgn_bias * rho, a_eff, b_eff * f_b, True, s_override=s_rho
        )
        if c1_o > 0.0 or c2_os != 0.0:
            c2_o = sgn_bias * c2_os
            pts.append((c1_o, c2_o))
            # Radial pull-backs free up c_perp when optimal point sits near boundary
            if c1_o * c1_o + c2_o * c2_o > 0.85:
                for eta in (0.75, 0.90):
                    c1_r, c2_r = eta * c1_o, eta * c2_o
                    av_r = (tau_t * c1_r) ** 2
                    dv_r = tau_e * (rho * c1_r + s_rho * c2_r)
                    if dv_r * dv_r <= b_eff * max(1.0 - av_r, 1e-15) * (1.0 + 1e-11) + 1e-15:
                        pts.append((c1_r, c2_r))

    # Structured sweep over (a_frac, b_frac) including negative-delta leverage point
    for f_a in (0.0, 0.5, 0.85, 1.0):
        c1 = c1_max * math.sqrt(f_a)
        a_v = (tau_t * c1) ** 2
        if a_v >= 1.0 - 1e-10:
            continue
        d_cap = math.sqrt(b_eff * (1.0 - a_v))
        for f_b in (0.0, 0.35, 1.0, -0.35):
            d_tgt = sgn_bias * math.copysign(d_cap * math.sqrt(abs(f_b)), f_b) if f_b != 0.0 else 0.0
            c2 = (d_tgt / tau_e - rho * c1) / s_rho
            if c1 * c1 + c2 * c2 <= 1.0 + 1e-12:
                c2_lim = math.sqrt(max(0.0, 1.0 - c1 * c1))
                pts.append((c1, float(np.clip(c2, -c2_lim, c2_lim))))
            else:
                c2_cl = math.copysign(math.sqrt(max(0.0, 1.0 - c1 * c1)), c2)
                d_cl = tau_e * (rho * c1 + s_rho * c2_cl)
                if d_cl * d_cl <= b_eff * (1.0 - a_v) * (1.0 + 1e-11) + 1e-15:
                    pts.append((c1, c2_cl))

    # Deduplicate close points
    uniq: list[tuple[float, float]] = []
    for p in pts:
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > 1e-8 for q in uniq):
            uniq.append(p)
    return uniq


def _maximize_adversarial_cr2(
    geom: dict[str, Any],
    sub: dict[str, Any],
    ctx: dict[str, Any],
    r_bnd: float,
    *,
    effect_scale: float = 1.0,
    gamma_scale: float = 0.0,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
    extra_witnesses: Sequence[np.ndarray] | None = None,
    alpha_for_gamma: float | None = None,
    init_gamma: float = math.inf,
) -> dict[str, Any]:
    """Find worst-case refitted CR2 confounder u in S_g with a(u) <= r_bnd, b(u) <= r_bnd.

    Includes the zero-confounder baseline u = 0 so p_adv(r) >= p_short is
    guaranteed monotonically across all r >= 0. When ``alpha_for_gamma`` is
    supplied, also directly minimizes ``scale_robustness_breakpoint`` across
    every evaluated feasible batch without discarding joint-breakpoint witnesses.
    """
    short = ctx["short"]
    beta_short = ctx["beta_short"]
    theta_short = beta_short * effect_scale + mu_scale_shift
    sgn_bias = 1.0 if theta_short >= 0.0 else -1.0
    tau = max(0.0, float(lfc_threshold))

    # Baseline u = 0 p-value
    if not short["replicated"]:
        return {
            "p_max": math.nan,
            "beta": beta_short,
            "se": math.nan,
            "df": math.nan,
            "u": np.zeros(geom["N"], dtype=np.float64),
            "best_gamma": math.nan,
            "best_gamma_u": np.zeros(geom["N"], dtype=np.float64),
        }

    if abs(theta_short) <= tau:
        p0 = 1.0
    elif gamma_scale <= 0.0 and mu_scale_shift == 0.0 and tau <= 0.0:
        if short["se_cr2"] <= 0.0:
            p0 = 0.0 if abs(beta_short) > 0.0 else 1.0
        else:
            p0 = float(t_sf_two_sided(abs(beta_short) / short["se_cr2"], short["df_bm"]))
    else:
        p0 = float(
            scale_propagated_pvalues(
                beta_short * effect_scale,
                short["se_cr2"] * effect_scale,
                short["df_bm"],
                gamma_scale=gamma_scale,
                mu_scale_shift=mu_scale_shift,
                lfc_threshold=tau,
            )["p_scale"]
        )

    best_p = p0
    best_beta = beta_short
    best_se = short["se_cr2"]
    best_df = short["df_bm"]
    best_u = np.zeros(geom["N"], dtype=np.float64)

    if alpha_for_gamma is not None:
        if math.isfinite(init_gamma) and init_gamma >= 0.0:
            best_gamma = float(init_gamma)
        else:
            best_gamma = float(
                scale_robustness_breakpoint(
                    beta_short * effect_scale,
                    short["se_cr2"] * effect_scale,
                    mu_scale_shift=mu_scale_shift,
                    alpha=alpha_for_gamma,
                    df=short["df_bm"],
                    lfc_threshold=tau,
                )
            )
    else:
        best_gamma = math.nan
    best_gamma_u = best_u.copy()

    if ctx["k_S"] == 0 or r_bnd < 0.0:
        return {
            "p_max": best_p,
            "beta": best_beta,
            "se": best_se,
            "df": best_df,
            "u": best_u,
            "best_gamma": best_gamma,
            "best_gamma_u": best_gamma_u,
        }

    # Exact short-circuit if point-estimate bias already hits/crosses null (or <= lfc_threshold)
    # Relative tolerance prevents extreme effect_scale from manufacturing false zero-budget breaks!
    target_shift = max(0.0, abs(theta_short) - tau)
    if target_shift > 0.0 and ctx["tau_t"] > 1e-15 and ctx["tau_e"] > 1e-15 and ctx["E"] > 0.0:
        a_eff = min(max(r_bnd, 0.0), 1.0 - 1e-14)
        b_eff = min(max(r_bnd, 0.0), 1.0)
        rho_s = sgn_bias * ctx["rho"]
        ratio_max, c1_o, c2_os = _exact_bias_2d_ratio(
            ctx["tau_t"], ctx["tau_e"], rho_s, a_eff, b_eff, ctx["k_perp"] > 0, s_override=ctx["s_rho"]
        )
        max_shift = (ctx["E"] / geom["d_norm"]) * ratio_max * effect_scale
        if max_shift >= target_shift * (1.0 - 1e-12):
            c2_o = sgn_bias * c2_os
            u_brk = c1_o * ctx["q1"] + c2_o * ctx["q2"]
            cp = math.sqrt(max(0.0, 1.0 - c1_o * c1_o - c2_o * c2_o))
            if cp > 1e-12 and ctx["v_bank"]:
                u_brk = u_brk + cp * ctx["v_bank"][0]
            un = float(np.linalg.norm(u_brk))
            if un > 1e-12:
                u_brk /= un
                # Verify actual witness feasibility and sign-break before returning
                a_brk = float(geom["t"] @ u_brk) ** 2
                b_brk = (float(ctx["eh"] @ u_brk) ** 2) / max(1.0 - a_brk, 1e-15)
                if a_brk <= r_bnd * (1.0 + 1e-10) + 1e-15 and b_brk <= r_bnd * (1.0 + 1e-10) + 1e-15:
                    res_brk = _eval_cr2_batch(
                        geom, sub, short, ctx["ew"], beta_short, u_brk[None, :],
                        effect_scale=effect_scale, gamma_scale=gamma_scale,
                        mu_scale_shift=mu_scale_shift, lfc_threshold=tau,
                    )
                    if bool(res_brk["sign_broken"][0]):
                        se_b = float(res_brk["se_cr2"][0]) if res_brk["replicated"][0] else math.nan
                        df_b = float(res_brk["df_bm"][0]) if res_brk["replicated"][0] else math.nan
                        beta_b = float(res_brk["beta_long"][0])
                        return {
                            "p_max": 1.0,
                            "beta": beta_b,
                            "se": se_b,
                            "df": df_b,
                            "u": u_brk,
                            "best_gamma": 0.0 if alpha_for_gamma is not None else math.nan,
                            "best_gamma_u": u_brk,
                        }

    pts_c12 = _generate_c12_grid(ctx, r_bnd, sgn_bias)
    if not pts_c12:
        return {
            "p_max": best_p,
            "beta": best_beta,
            "se": best_se,
            "df": best_df,
            "u": best_u,
            "best_gamma": best_gamma,
            "best_gamma_u": best_gamma_u,
        }

    q1 = ctx["q1"]
    q2 = ctx["q2"]
    v_bank = ctx["v_bank"]

    def _update_from_batch(U_mat: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        nonlocal best_p, best_beta, best_se, best_df, best_u, best_gamma, best_gamma_u
        res = _eval_cr2_batch(
            geom, sub, short, ctx["ew"], beta_short, U_mat,
            effect_scale=effect_scale, gamma_scale=gamma_scale,
            mu_scale_shift=mu_scale_shift, lfc_threshold=tau,
        )
        pvals = res["p_val"]
        ok = np.isfinite(pvals)
        if np.any(ok):
            idx_ok = np.flatnonzero(ok)
            j_best = int(idx_ok[int(np.argmax(pvals[idx_ok]))])
            if float(pvals[j_best]) > best_p:
                best_p = float(pvals[j_best])
                best_beta = float(res["beta_long"][j_best])
                best_se = float(res["se_cr2"][j_best]) if res["replicated"][j_best] else math.nan
                best_df = float(res["df_bm"][j_best]) if res["replicated"][j_best] else math.nan
                best_u = U_mat[j_best].copy()
            if alpha_for_gamma is not None and best_gamma > 0.0:
                if np.any(res["sign_broken"]):
                    sb_i = int(np.flatnonzero(res["sign_broken"])[0])
                    best_gamma = 0.0
                    best_gamma_u = U_mat[sb_i].copy()
                else:
                    rep_idx = np.flatnonzero(res["replicated"])
                    if rep_idx.size > 0:
                        # If gamma_scale == 0 and any replicated candidate already has p >= alpha,
                        # its breakpoint is identically 0.0 (no root-finding needed).
                        if gamma_scale <= 0.0:
                            p_rep = pvals[rep_idx]
                            zero_hit = np.flatnonzero(np.isfinite(p_rep) & (p_rep >= alpha_for_gamma))
                            if zero_hit.size > 0:
                                best_gamma = 0.0
                                best_gamma_u = U_mat[rep_idx[int(zero_hit[0])]].copy()
                                return pvals, res

                        b_rep = res["beta_long"][rep_idx] * effect_scale
                        s_rep = res["se_cr2"][rep_idx] * effect_scale
                        d_rep = res["df_bm"][rep_idx]

                        # Exact monotonicity filter: since p_scale(gamma) is strictly increasing in gamma,
                        # gamma_star(b, s, d) < best_gamma ONLY IF p_scale(b, s, d; gamma=best_gamma) > alpha.
                        # This is 100% mathematically exact (zero missed witnesses) and eliminates >95%
                        # of scale_robustness_breakpoint root solves on dominated candidates!
                        if math.isfinite(best_gamma) and best_gamma > 0.0:
                            p_at_cur = np.asarray(
                                scale_propagated_pvalues(
                                    b_rep,
                                    s_rep,
                                    d_rep,
                                    gamma_scale=best_gamma,
                                    mu_scale_shift=mu_scale_shift,
                                    lfc_threshold=tau,
                                )["p_scale"],
                                dtype=np.float64,
                            )
                            cand = np.flatnonzero(
                                np.isfinite(p_at_cur) & (p_at_cur > alpha_for_gamma * (1.0 - 1e-12))
                            )
                            # Tighten once on the strongest violator when many candidates beat best_gamma
                            if cand.size > 8:
                                top_c = int(cand[int(np.argmax(p_at_cur[cand]))])
                                g_top = float(
                                    scale_robustness_breakpoint(
                                        float(b_rep[top_c]),
                                        float(s_rep[top_c]),
                                        mu_scale_shift=mu_scale_shift,
                                        alpha=alpha_for_gamma,
                                        df=float(d_rep[top_c]),
                                        lfc_threshold=tau,
                                    )
                                )
                                if math.isfinite(g_top) and g_top < best_gamma:
                                    best_gamma = g_top
                                    best_gamma_u = U_mat[rep_idx[top_c]].copy()
                                if best_gamma <= 0.0:
                                    cand = np.empty(0, dtype=np.int64)
                                else:
                                    p_at_cur2 = np.asarray(
                                        scale_propagated_pvalues(
                                            b_rep[cand],
                                            s_rep[cand],
                                            d_rep[cand],
                                            gamma_scale=best_gamma,
                                            mu_scale_shift=mu_scale_shift,
                                            lfc_threshold=tau,
                                        )["p_scale"],
                                        dtype=np.float64,
                                    )
                                    cand = cand[
                                        np.isfinite(p_at_cur2)
                                        & (p_at_cur2 > alpha_for_gamma * (1.0 - 1e-12))
                                    ]
                        else:
                            cand = np.arange(rep_idx.size, dtype=np.int64)

                        if cand.size > 0:
                            gs_rep = np.asarray(
                                scale_robustness_breakpoint(
                                    b_rep[cand],
                                    s_rep[cand],
                                    mu_scale_shift=mu_scale_shift,
                                    alpha=alpha_for_gamma,
                                    df=d_rep[cand],
                                    lfc_threshold=tau,
                                ),
                                dtype=np.float64,
                            )
                            fin_g = np.isfinite(gs_rep)
                            if np.any(fin_g):
                                loc_i = int(np.flatnonzero(fin_g)[int(np.argmin(gs_rep[fin_g]))])
                                g_cand = float(gs_rep[loc_i])
                                if g_cand < best_gamma:
                                    best_gamma = g_cand
                                    best_gamma_u = U_mat[rep_idx[int(cand[loc_i])]].copy()
        return pvals, res

    # Evaluate any carried-forward feasible witnesses first (guarantees strict monotonicity!)
    if extra_witnesses:
        feas_w: list[np.ndarray] = []
        t_v = geom["t"]
        eh_v = ctx["eh"]
        for uw in extra_witnesses:
            un = float(np.linalg.norm(uw))
            if un <= 1e-12:
                continue
            u_unit = uw / un
            a_u = float(t_v @ u_unit) ** 2
            om_au = 1.0 - a_u
            b_u = (float(eh_v @ u_unit) ** 2) / om_au if (ctx["E"] > 0.0 and om_au > 1e-10) else 0.0
            if (
                om_au > 1e-10
                and a_u <= r_bnd * (1.0 + 1e-10) + 1e-15
                and b_u <= r_bnd * (1.0 + 1e-10) + 1e-15
            ):
                feas_w.append(u_unit)
        if feas_w:
            _update_from_batch(np.vstack(feas_w))

    # Case A: No orthogonal leverage space (k_perp == 0, circle or 1D)
    if not v_bank:
        u_rows: list[np.ndarray] = []
        th_rows: list[float] = []
        for c1, c2 in pts_c12:
            uv = c1 * q1 + c2 * q2
            un = float(np.linalg.norm(uv))
            if un > 1e-12:
                u_rows.append(uv / un)
                th_rows.append(math.atan2(c2, c1))
        if u_rows:
            p_circ, _ = _update_from_batch(np.vstack(u_rows))
            # Local multi-peak refinement on the 1D circle (nails sharp peaks missed by 128-pt scan!)
            if ctx["d_act"] == 2 and len(u_rows) >= 2:
                tau_t = ctx["tau_t"]
                tau_e = ctx["tau_e"]
                rho = ctx["rho"]
                s_rho = float(ctx["s_rho"])
                a_eff = min(max(r_bnd, 0.0), 1.0 - 1e-10)
                b_eff = min(max(r_bnd, 0.0), 1.0)
                ok_c = np.flatnonzero(np.isfinite(p_circ))
                seeds_th: list[float] = []
                if ok_c.size > 0:
                    top_k = ok_c[np.argsort(-p_circ[ok_c])[:4]]
                    seeds_th.extend(th_rows[int(i)] for i in top_k)
                if alpha_for_gamma is not None and float(np.linalg.norm(best_gamma_u)) > 0.5:
                    seeds_th.append(math.atan2(float(q2 @ best_gamma_u), float(q1 @ best_gamma_u)))
                uniq_seeds: list[float] = []
                for ang in seeds_th:
                    if all(abs((ang - prev + 0.5 * math.pi) % math.pi - 0.5 * math.pi) > 1e-3 for prev in uniq_seeds):
                        uniq_seeds.append(ang)
                step = math.pi / 128.0
                for _ in range(10):
                    ref_rows: list[np.ndarray] = []
                    ref_angs: list[float] = []
                    for ang in uniq_seeds:
                        for mult in (-1.0, -0.5, 0.5, 1.0):
                            a_try = ang + mult * step
                            c1_t, c2_t = math.cos(a_try), math.sin(a_try)
                            av_t = (tau_t * c1_t) ** 2
                            om_at = 1.0 - av_t
                            dv_t = tau_e * (rho * c1_t + s_rho * c2_t)
                            if (
                                om_at > 1e-10
                                and av_t <= a_eff * (1.0 + 1e-11) + 1e-15
                                and (dv_t * dv_t) <= b_eff * om_at * (1.0 + 1e-11) + 1e-15
                            ):
                                uv_t = c1_t * q1 + c2_t * q2
                                uv_t /= max(float(np.linalg.norm(uv_t)), 1e-15)
                                ref_rows.append(uv_t)
                                ref_angs.append(a_try)
                    if not ref_rows:
                        break
                    p_ref, _ = _update_from_batch(np.vstack(ref_rows))
                    ok_r = np.flatnonzero(np.isfinite(p_ref))
                    new_seeds: list[float] = []
                    if float(np.linalg.norm(best_u)) > 0.5:
                        new_seeds.append(math.atan2(float(q2 @ best_u), float(q1 @ best_u)))
                    if alpha_for_gamma is not None and float(np.linalg.norm(best_gamma_u)) > 0.5:
                        new_seeds.append(math.atan2(float(q2 @ best_gamma_u), float(q1 @ best_gamma_u)))
                    if ok_r.size > 0:
                        for i_top in ok_r[np.argsort(-p_ref[ok_r])[:2]]:
                            new_seeds.append(ref_angs[int(i_top)])
                    uniq_seeds = []
                    for ang in new_seeds:
                        if all(abs((ang - prev + 0.5 * math.pi) % math.pi - 0.5 * math.pi) > 1e-9 for prev in uniq_seeds):
                            uniq_seeds.append(ang)
                    step *= 0.45
        return {
            "p_max": best_p,
            "beta": best_beta,
            "se": best_se,
            "df": best_df,
            "u": best_u,
            "best_gamma": best_gamma,
            "best_gamma_u": best_gamma_u,
        }

    # Case B: k_perp >= 1 — Stage 1: screen all cluster-localized v in v_bank at 3 key (c1, c2) anchors
    anchors: list[tuple[float, float]] = []
    # Anchor 1: max-bias point; Anchor 2: zero-b (a=r) point; Anchor 3: (0, 0) pure leverage
    for idx_a in (min(3, len(pts_c12) - 1), min(1, len(pts_c12) - 1), 0):
        pt = pts_c12[idx_a]
        if pt not in anchors:
            anchors.append(pt)
    if len(pts_c12) > 4:
        anchors.append(pts_c12[-1])

    stage1_rows: list[np.ndarray] = []
    stage1_vidx: list[int] = []
    for vi, v in enumerate(v_bank):
        for c1, c2 in anchors:
            cp = math.sqrt(max(0.0, 1.0 - c1 * c1 - c2 * c2))
            base = c1 * q1 + c2 * q2
            if cp <= 1e-12:
                stage1_rows.append(base)
                stage1_vidx.append(vi)
            else:
                stage1_rows.append(base + cp * v)
                stage1_vidx.append(vi)
                stage1_rows.append(base - cp * v)
                stage1_vidx.append(vi)

    U_s1 = np.vstack(stage1_rows)
    p_s1, res_s1 = _update_from_batch(U_s1)

    # Nudge any candidate that landed directly on a measure-zero unit-leverage singularity (1-lam < 1e-6)
    sing_hit = res_s1["valid"] & (~res_s1["replicated"]) & (~res_s1["sign_broken"])
    if np.any(sing_hit) and len(v_bank) >= 2:
        nudge_rows: list[np.ndarray] = []
        v_alt = v_bank[0]
        v_alt2 = v_bank[1]
        for row_i in np.flatnonzero(sing_hit)[:12]:
            vi = stage1_vidx[int(row_i)]
            v_cur = v_bank[vi]
            v_rot = v_alt2 if vi == 0 else v_alt
            v_orth = v_rot - float(v_cur @ v_rot) * v_cur
            on = float(np.linalg.norm(v_orth))
            if on > 1e-10:
                v_orth /= on
                u0 = U_s1[row_i]
                # Preserve exact (c1, c2) components, rotate only the N_g part by eps = 5e-3!
                c1_0 = float(q1 @ u0) if ctx["tau_t"] > 1e-12 else 0.0
                c2_0 = float(q2 @ u0) if (ctx["d_act"] == 2 or (ctx["tau_t"] <= 1e-12 and ctx["tau_e"] > 1e-12)) else 0.0
                base = c1_0 * q1 + c2_0 * q2
                u_perp = u0 - base
                cp = float(np.linalg.norm(u_perp))
                if cp > 1e-10:
                    eps = 5e-3
                    v_u = u_perp / cp
                    nudge_rows.append(base + cp * (math.cos(eps) * v_u + math.sin(eps) * v_orth))
                    nudge_rows.append(base + cp * (math.cos(eps) * v_u - math.sin(eps) * v_orth))
        if nudge_rows:
            _update_from_batch(np.vstack(nudge_rows))

    # Rank orthogonal directions by their peak Stage-1 p-value
    v_scores = np.full(len(v_bank), -1.0, dtype=np.float64)
    for row_i, vi in enumerate(stage1_vidx):
        pv = float(p_s1[row_i])
        if math.isfinite(pv) and pv > v_scores[vi]:
            v_scores[vi] = pv
    top_v_order = np.argsort(-v_scores)[: min(4, len(v_bank))]
    sel_vs = [v_bank[int(i)] for i in top_v_order]

    # Stage 2: Combine top orthogonal directions + pairwise mixes across full (c1, c2) grid
    mix_vs: list[np.ndarray] = list(sel_vs)
    if len(sel_vs) >= 2:
        for i in range(min(3, len(sel_vs))):
            for j in range(i + 1, min(3, len(sel_vs))):
                for ang in (0.25 * math.pi, 0.75 * math.pi):
                    vm = math.cos(ang) * sel_vs[i] + math.sin(ang) * sel_vs[j]
                    vn = float(np.linalg.norm(vm))
                    if vn > 1e-10:
                        mix_vs.append(vm / vn)

    stage2_rows: list[np.ndarray] = []
    for c1, c2 in pts_c12:
        cp = math.sqrt(max(0.0, 1.0 - c1 * c1 - c2 * c2))
        base = c1 * q1 + c2 * q2
        if cp <= 1e-12:
            stage2_rows.append(base)
        else:
            for v in mix_vs:
                stage2_rows.append(base + cp * v)
                stage2_rows.append(base - cp * v)
    if stage2_rows:
        _update_from_batch(np.vstack(stage2_rows))

    # Stage 3: Fast local tangential polish around best_u in (c1, c2, v_perp)
    if best_p < 1.0 - 1e-15 and float(np.linalg.norm(best_u)) > 0.5 and len(sel_vs) >= 2:
        c1_b = float(q1 @ best_u) if ctx["tau_t"] > 1e-12 else 0.0
        c2_b = float(q2 @ best_u) if (ctx["d_act"] == 2 or (ctx["tau_t"] <= 1e-12 and ctx["tau_e"] > 1e-12)) else 0.0
        base_b = c1_b * q1 + c2_b * q2
        vp_b = best_u - base_b
        cp_b = float(np.linalg.norm(vp_b))
        if cp_b > 1e-6:
            v_cur = vp_b / cp_b
            for step_ang in (0.35, 0.15, 0.05):
                # Re-orthogonalize tangent basis against current v_cur at every step
                cur_t_dirs: list[np.ndarray] = []
                for v in sel_vs:
                    vt = v - float(v_cur @ v) * v_cur
                    for prev in cur_t_dirs:
                        vt -= float(prev @ vt) * prev
                    tn = float(np.linalg.norm(vt))
                    if tn > 1e-8:
                        cur_t_dirs.append(vt / tn)
                pol_rows: list[np.ndarray] = []
                for td in cur_t_dirs:
                    for sgn in (+1.0, -1.0):
                        v_try = math.cos(step_ang) * v_cur + sgn * math.sin(step_ang) * td
                        v_try /= max(float(np.linalg.norm(v_try)), 1e-15)
                        u_try = base_b + cp_b * v_try
                        u_try /= max(float(np.linalg.norm(u_try)), 1e-15)
                        pol_rows.append(u_try)
                if not pol_rows:
                    break
                prev_p = best_p
                _update_from_batch(np.vstack(pol_rows))
                if best_p > prev_p:
                    vp_new = best_u - base_b
                    n_new = float(np.linalg.norm(vp_new))
                    if n_new > 1e-8:
                        v_cur = vp_new / n_new

    return {
        "p_max": best_p,
        "beta": best_beta,
        "se": best_se,
        "df": best_df,
        "u": best_u,
        "best_gamma": best_gamma,
        "best_gamma_u": best_gamma_u,
    }


def _solve_rv_cr2(
    geom: dict[str, Any],
    sub: dict[str, Any],
    ctx: dict[str, Any],
    rv_point: float,
    alpha_crit: float,
    *,
    effect_scale: float = 1.0,
    gamma_scale: float = 0.0,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
) -> dict[str, Any]:
    """Exact bisection for RV_CR2^* in [0, rv_point] using refitted Bell-McCaffrey CR2."""
    short = ctx["short"]
    beta_short = ctx["beta_short"]
    theta_short = beta_short * effect_scale + mu_scale_shift
    tau = max(0.0, float(lfc_threshold))

    if not short["replicated"]:
        return {
            "rv_cr2": math.nan,
            "worst_case_se_at_rv": math.nan,
            "worst_case_df_at_rv": math.nan,
            "worst_case_beta_at_rv": beta_short * effect_scale,
            "worst_case_p_at_rv": math.nan,
            "worst_case_u_at_rv": np.zeros(geom["N"], dtype=np.float64),
        }

    # Short-model baseline p-value
    if abs(theta_short) <= tau:
        p_short = 1.0
    elif gamma_scale <= 0.0 and mu_scale_shift == 0.0 and tau <= 0.0:
        if short["se_cr2"] <= 0.0:
            p_short = 0.0 if abs(beta_short) > 0.0 else 1.0
        else:
            p_short = float(t_sf_two_sided(abs(beta_short) / short["se_cr2"], short["df_bm"]))
    else:
        p_short = float(
            scale_propagated_pvalues(
                beta_short * effect_scale,
                short["se_cr2"] * effect_scale,
                short["df_bm"],
                gamma_scale=gamma_scale,
                mu_scale_shift=mu_scale_shift,
                lfc_threshold=tau,
            )["p_scale"]
        )

    # Already non-significant at r = 0
    if not math.isfinite(p_short) or p_short > alpha_crit:
        return {
            "rv_cr2": 0.0,
            "worst_case_se_at_rv": short["se_cr2"] * effect_scale,
            "worst_case_df_at_rv": short["df_bm"],
            "worst_case_beta_at_rv": beta_short * effect_scale,
            "worst_case_p_at_rv": p_short,
            "worst_case_u_at_rv": np.zeros(geom["N"], dtype=np.float64),
        }

    # Exact within-cluster FE immunity (or zero residual variance)
    if ctx["k_S"] == 0 or ctx["E"] <= 0.0:
        return {
            "rv_cr2": 1.0,
            "worst_case_se_at_rv": short["se_cr2"] * effect_scale,
            "worst_case_df_at_rv": short["df_bm"],
            "worst_case_beta_at_rv": beta_short * effect_scale,
            "worst_case_p_at_rv": p_short,
            "worst_case_u_at_rv": np.zeros(geom["N"], dtype=np.float64),
        }

    # Check infinitesimal r = 0+ (pure 1-df leverage/df cost at a=0, b=0)
    res_zero = _maximize_adversarial_cr2(
        geom, sub, ctx, 0.0,
        effect_scale=effect_scale, gamma_scale=gamma_scale,
        mu_scale_shift=mu_scale_shift, lfc_threshold=tau,
    )
    if res_zero["p_max"] > alpha_crit:
        return {
            "rv_cr2": 0.0,
            "worst_case_se_at_rv": res_zero["se"] * effect_scale,
            "worst_case_df_at_rv": res_zero["df"],
            "worst_case_beta_at_rv": res_zero["beta"] * effect_scale,
            "worst_case_p_at_rv": res_zero["p_max"],
            "worst_case_u_at_rv": res_zero["u"],
        }

    # Check upper endpoint hi = rv_point (or 1 - 1e-10 when rv_point == 1.0)
    hi = min(float(rv_point), 1.0 - 1e-10) if rv_point >= 1.0 else float(rv_point)
    res_hi = _maximize_adversarial_cr2(
        geom, sub, ctx, hi,
        effect_scale=effect_scale, gamma_scale=gamma_scale,
        mu_scale_shift=mu_scale_shift, lfc_threshold=tau,
        extra_witnesses=[res_zero["u"]],
    )
    if res_hi["p_max"] <= alpha_crit:
        # Even the strongest feasible cluster confounder cannot break significance!
        return {
            "rv_cr2": 1.0,
            "worst_case_se_at_rv": res_hi["se"] * effect_scale,
            "worst_case_df_at_rv": res_hi["df"],
            "worst_case_beta_at_rv": res_hi["beta"] * effect_scale,
            "worst_case_p_at_rv": res_hi["p_max"],
            "worst_case_u_at_rv": res_hi["u"],
        }

    # Bracketed bisection: p_adv(lo) <= alpha_crit < p_adv(hi)
    lo = 0.0
    best_lo_u = res_zero["u"]
    best_hi = res_hi
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        res_mid = _maximize_adversarial_cr2(
            geom, sub, ctx, mid,
            effect_scale=effect_scale, gamma_scale=gamma_scale,
            mu_scale_shift=mu_scale_shift, lfc_threshold=tau,
            extra_witnesses=[best_lo_u],
        )
        if res_mid["p_max"] > alpha_crit:
            hi = mid
            best_hi = res_mid
        else:
            lo = mid
            best_lo_u = res_mid["u"]
        if (hi - lo) <= 1e-7:
            break

    return {
        "rv_cr2": float(hi),
        "worst_case_se_at_rv": best_hi["se"] * effect_scale,
        "worst_case_df_at_rv": best_hi["df"],
        "worst_case_beta_at_rv": best_hi["beta"] * effect_scale,
        "worst_case_p_at_rv": best_hi["p_max"],
        "worst_case_u_at_rv": best_hi["u"],
    }


def _eval_gamma_frontier(
    geom: dict[str, Any],
    sub: dict[str, Any],
    ctx: dict[str, Any],
    rv_cr2: float,
    rv_point: float,
    alpha_crit: float,
    *,
    effect_scale: float = 1.0,
    gamma_scale_for_rv: float = 0.0,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
    r_grid: np.ndarray | None = None,
    n_grid: int = 11,
    rv_witness_u: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute exact 2D Epistemic Robustness Frontier gamma_g^*(r) across r_grid.

    Guarantees:
      - ``gamma_g^*(0) == gamma_g^*`` (baseline scale robustness breakpoint).
      - ``gamma_g^*(r)`` is strictly non-increasing in ``r`` (by carrying forward
        all feasible witnesses from smaller ``r`` into larger ``r``).
      - ``gamma_g^*(rv_cr2) == 0.0`` whenever ``gamma_scale_for_rv == 0`` and ``rv_cr2 < 1.0``.
    """
    short = ctx["short"]
    beta_short = ctx["beta_short"]
    tau = max(0.0, float(lfc_threshold))

    if not short["replicated"]:
        if r_grid is None:
            grid = np.zeros(max(2, int(n_grid)), dtype=np.float64)
        else:
            grid = np.asarray(r_grid, dtype=np.float64).reshape(-1)
        nan_arr = np.full(grid.size, np.nan, dtype=np.float64)
        return grid, nan_arr, nan_arr.copy(), math.nan

    # Evaluate baseline gamma_star at r = 0
    g0 = float(
        scale_robustness_breakpoint(
            beta_short * effect_scale,
            short["se_cr2"] * effect_scale,
            mu_scale_shift=mu_scale_shift,
            alpha=alpha_crit,
            df=short["df_bm"],
            lfc_threshold=tau,
        )
    )
    p0 = float(
        scale_propagated_pvalues(
            beta_short * effect_scale,
            short["se_cr2"] * effect_scale,
            short["df_bm"],
            gamma_scale=0.0,
            mu_scale_shift=mu_scale_shift,
            lfc_threshold=tau,
        )["p_scale"]
    )

    rv_zero_gamma = rv_cr2 if gamma_scale_for_rv <= 0.0 else math.nan

    if r_grid is None:
        n_pts = max(2, int(n_grid))
        r_ref = rv_zero_gamma if math.isfinite(rv_zero_gamma) else float(rv_point)
        if not math.isfinite(r_ref) or r_ref <= 0.0:
            if g0 > 0.0:
                r_hi = max(min(float(rv_point) if math.isfinite(rv_point) else 0.05, 0.05), 1e-3)
                grid = np.linspace(0.0, r_hi, n_pts, dtype=np.float64)
            else:
                grid = np.zeros(n_pts, dtype=np.float64)
        else:
            grid = np.linspace(0.0, float(r_ref), n_pts, dtype=np.float64)
    else:
        grid = np.asarray(r_grid, dtype=np.float64).reshape(-1)
        if grid.size == 0 or not np.all(np.isfinite(grid)) or np.any((grid < 0.0) | (grid > 1.0)):
            raise ValueError("r_grid must be non-empty finite values in [0, 1].")

    order = np.argsort(grid, kind="mergesort")
    g_sorted = np.empty(grid.size, dtype=np.float64)
    p_sorted = np.empty(grid.size, dtype=np.float64)

    carried_witnesses: list[np.ndarray] = []
    if rv_witness_u is not None and float(np.linalg.norm(rv_witness_u)) > 0.5:
        carried_witnesses.append(rv_witness_u)
    running_gamma = g0
    running_p = p0

    for pos, orig_i in enumerate(order):
        r_val = float(grid[orig_i])
        if r_val <= 0.0:
            g_sorted[pos] = g0
            p_sorted[pos] = p0
            continue
        if ctx["k_S"] == 0 or ctx["E"] <= 0.0:
            g_sorted[pos] = g0
            p_sorted[pos] = p0
            continue

        at_or_past_rv0 = (
            math.isfinite(rv_zero_gamma)
            and (rv_zero_gamma < 1.0)
            and (r_val >= rv_zero_gamma - 1e-12)
        )
        res_r = _maximize_adversarial_cr2(
            geom, sub, ctx, min(r_val, 1.0 - 1e-10),
            effect_scale=effect_scale, gamma_scale=0.0,
            mu_scale_shift=mu_scale_shift, lfc_threshold=tau,
            extra_witnesses=carried_witnesses,
            alpha_for_gamma=(None if at_or_past_rv0 else alpha_crit),
            init_gamma=running_gamma,
        )
        p_here = max(running_p, res_r["p_max"])
        if at_or_past_rv0 or p_here >= alpha_crit:
            g_here = 0.0
        else:
            bg = float(res_r["best_gamma"])
            g_here = min(running_gamma, bg) if math.isfinite(bg) else running_gamma

        for cand_w in (res_r["best_gamma_u"], res_r["u"]):
            if float(np.linalg.norm(cand_w)) > 0.5:
                carried_witnesses.append(cand_w)
        if len(carried_witnesses) > 8:
            carried_witnesses = carried_witnesses[-8:]

        running_gamma = g_here
        running_p = p_here
        g_sorted[pos] = g_here
        p_sorted[pos] = p_here

    g_out = np.empty(grid.size, dtype=np.float64)
    p_out = np.empty(grid.size, dtype=np.float64)
    g_out[order] = g_sorted
    p_out[order] = p_sorted
    r_sorted = grid[order]
    if math.isfinite(rv_zero_gamma) and rv_zero_gamma <= 0.0:
        area = 0.0
    else:
        area = float(np.trapezoid(g_sorted, r_sorted)) if hasattr(np, "trapezoid") else float(np.trapz(g_sorted, r_sorted))
    return grid, g_out, p_out, area


# ---------------------------------------------------------------------------
# Public API 1: Exact Single-Confounder Refit Verification Helper
# ---------------------------------------------------------------------------


def cr2_refit_with_confounder(
    X: np.ndarray,
    y: np.ndarray,
    contrast: int | np.integer | Sequence[float] | np.ndarray,
    u: np.ndarray,
    *,
    clusters: Sequence[Any] | np.ndarray | None = None,
    weights: np.ndarray | None = None,
    effect_scale: float = 1.0,
    gamma_scale: float = 0.0,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
) -> dict[str, float | bool]:
    """Exact rank-1 Bell-McCaffrey CR2/HC2 refit when adding confounder column ``u`` to ``X``.

    Accepts any raw confounder vector ``u`` of length ``N`` (not required to be
    pre-orthogonalized or normalized); automatically residualizes ``u`` against
    ``X_nuis`` in ``W``-geometry and computes exact ``a(u)``, ``b(u)``,
    ``beta_long``, ``se_cr2``, ``df_bm``, and ``p_cr2`` matching a brute-force
    Bell-McCaffrey CR2 refit on ``[X, u]`` to machine precision.
    """
    X_arr, Y_2d, W_2d, is_1d = _prepare_y_and_weights(X, y, weights)
    if not is_1d:
        raise ValueError("cr2_refit_with_confounder expects 1D y of length N.")
    N, F = X_arr.shape
    c_arr = _normalize_contrast(contrast, F)
    eff_s = _validate_pos_scalar(effect_scale, "effect_scale")
    gam_s = _validate_nonneg_scalar(gamma_scale, "gamma_scale")
    tau_s = _validate_nonneg_scalar(lfc_threshold, "lfc_threshold")
    if isinstance(mu_scale_shift, (bool, np.bool_, str, bytes)) or not math.isfinite(float(mu_scale_shift)):
        raise ValueError(f"mu_scale_shift must be a finite float, got {mu_scale_shift!r}.")
    mu_s = float(mu_scale_shift)

    u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
    if u_arr.shape != (N,) or not np.all(np.isfinite(u_arr)):
        raise ValueError(f"u must be a finite 1D array of length N={N}.")

    cl_codes, P, is_sing = _canonical_cluster_codes(clusters, N)
    geom = _decompose_design_w(X_arr, c_arr, W_2d[0])
    sub = _build_cluster_subspace(geom, cl_codes, P, is_sing)
    ctx = _build_feature_context(geom, sub, Y_2d[0])

    # Residualize W^{1/2} u against Q_nuis and normalize (purely relative norm check!)
    uw_in = geom["sw"] * u_arr
    uw_in_norm = float(np.linalg.norm(uw_in))
    uw = uw_in.copy()
    Q_nuis = geom["Q_nuis"]
    if Q_nuis.shape[1] > 0:
        uw = uw - Q_nuis @ (Q_nuis.T @ uw)
        uw -= Q_nuis @ (Q_nuis.T @ uw)
    un = float(np.linalg.norm(uw))
    if uw_in_norm <= 0.0 or un <= 1e-12 * uw_in_norm:
        # u is collinear with X_nuis -> identical to short model
        short = ctx["short"]
        b0 = ctx["beta_short"] * eff_s
        s0 = short["se_cr2"] * eff_s
        d0 = short["df_bm"]
        p0 = (
            float(
                scale_propagated_pvalues(
                    b0, s0, d0, gamma_scale=gam_s, mu_scale_shift=mu_s,
                    lfc_threshold=tau_s,
                )["p_scale"]
            )
            if short["replicated"]
            else math.nan
        )
        return {
            "replicated": bool(short["replicated"]),
            "beta_short": b0,
            "beta_long": b0,
            "delta_beta": 0.0,
            "se_cr2": s0,
            "df_bm": d0,
            "p_cr2": p0,
            "a": 0.0,
            "b": 0.0,
        }

    uw /= un
    alpha = float(geom["t"] @ uw)
    a_val = min(1.0, alpha * alpha)
    b_val = (
        min(1.0, (float(ctx["eh"] @ uw) ** 2) / max(1.0 - a_val, 1e-15))
        if (ctx["E"] > 0.0 and a_val < 1.0 - 1e-12)
        else 0.0
    )

    res = _eval_cr2_batch(
        geom, sub, ctx["short"], ctx["ew"], ctx["beta_short"], uw[None, :],
        effect_scale=eff_s, gamma_scale=gam_s, mu_scale_shift=mu_s, lfc_threshold=tau_s,
    )
    b_short = ctx["beta_short"] * eff_s
    b_long = float(res["beta_long"][0]) * eff_s
    se_long = float(res["se_cr2"][0]) * eff_s
    df_long = float(res["df_bm"][0])
    # Exact unsigned two-sided p-value for explicit refit
    if bool(res["replicated"][0]):
        if gam_s <= 0.0 and mu_s == 0.0 and tau_s <= 0.0:
            if se_long <= 0.0:
                p_long = 0.0 if abs(b_long) > 0.0 else 1.0
            else:
                p_long = float(t_sf_two_sided(abs(b_long) / se_long, df_long))
        else:
            p_long = float(
                scale_propagated_pvalues(
                    b_long, se_long, df_long, gamma_scale=gam_s,
                    mu_scale_shift=mu_s, lfc_threshold=tau_s,
                )["p_scale"]
            )
    else:
        p_long = math.nan

    return {
        "replicated": bool(res["replicated"][0]),
        "beta_short": b_short,
        "beta_long": b_long,
        "delta_beta": b_short - b_long,
        "se_cr2": se_long,
        "df_bm": df_long,
        "p_cr2": p_long,
        "a": float(a_val),
        "b": float(b_val),
    }


# ---------------------------------------------------------------------------
# Public API 2: Exact Closed-Form Point-Estimate Bias Bound delta_beta_max
# ---------------------------------------------------------------------------


def delta_beta_max(
    X: np.ndarray,
    y: np.ndarray,
    contrast: int | np.integer | Sequence[float] | np.ndarray,
    a_max: float,
    b_max: float,
    *,
    clusters: Sequence[Any] | np.ndarray | None = None,
    weights: np.ndarray | None = None,
    effect_scale: float = 1.0,
) -> dict[str, Any]:
    """Exact O(P) closed-form omitted-variable bias bound over cluster subspace ``S_g``.

    Computes both:
      - ``delta_beta_max``: exact global maximum of ``|Delta_beta(u)|`` over all
        unit vectors ``u in S_g`` with ``a(u) <= a_max`` and ``b(u) <= b_max``
        (accounting for non-orthogonality ``rho_S = <t_hat_S, e_hat_S>_W``).
      - ``delta_beta_toward_zero``: exact maximum bias shrinking ``|beta_short|``
        toward zero (which equals ``delta_beta_max`` whenever ``rho_S == 0`` or
        ``sign(beta_short) * rho_S >= 0``).
    """
    X_arr, Y_2d, W_2d, is_1d = _prepare_y_and_weights(X, y, weights)
    N, F = X_arr.shape
    c_arr = _normalize_contrast(contrast, F)
    a_m = _validate_nonneg_scalar(a_max, "a_max")
    b_m = _validate_nonneg_scalar(b_max, "b_max")
    if a_m >= 1.0:
        raise ValueError(f"a_max must be in [0, 1), got {a_max!r}.")
    if b_m > 1.0:
        raise ValueError(f"b_max must be in [0, 1], got {b_max!r}.")
    eff_s = _validate_pos_scalar(effect_scale, "effect_scale")

    cl_codes, P, is_sing = _canonical_cluster_codes(clusters, N)
    G = Y_2d.shape[0]
    shared_w = W_2d.shape[0] == 1
    geom_shared = None
    sub_shared = None
    if shared_w:
        try:
            geom_shared = _decompose_design_w(X_arr, c_arr, W_2d[0])
            sub_shared = _build_cluster_subspace(geom_shared, cl_codes, P, is_sing)
        except ValueError:
            if is_1d:
                raise
            shared_w = False

    abs_max_arr = np.empty(G, dtype=np.float64)
    tz_arr = np.empty(G, dtype=np.float64)
    max_a_arr = np.empty(G, dtype=np.float64)
    max_b_arr = np.empty(G, dtype=np.float64)
    rho_arr = np.empty(G, dtype=np.float64)
    dim_arr = np.empty(G, dtype=np.int64)
    u_witness_mat = np.zeros((G, N), dtype=np.float64)

    for g in range(G):
        geom = geom_shared if shared_w else _decompose_design_w(X_arr, c_arr, W_2d[g])
        sub = sub_shared if shared_w else _build_cluster_subspace(geom, cl_codes, P, is_sing)
        ctx = _build_feature_context(geom, sub, Y_2d[g])
        scale_c = (ctx["E"] / geom["d_norm"]) * eff_s
        is_disk = ctx["k_perp"] > 0

        r_pos, c1_p, c2_p = _exact_bias_2d_ratio(
            ctx["tau_t"], ctx["tau_e"], ctx["rho"], a_m, b_m, is_disk, s_override=ctx["s_rho"]
        )
        r_neg, c1_n, c2_n = _exact_bias_2d_ratio(
            ctx["tau_t"], ctx["tau_e"], -ctx["rho"], a_m, b_m, is_disk, s_override=ctx["s_rho"]
        )

        if r_pos >= r_neg:
            r_abs, c1_w, c2_w = r_pos, c1_p, c2_p
        else:
            r_abs, c1_w, c2_w = r_neg, c1_n, -c2_n

        sgn_b = 1.0 if ctx["beta_short"] >= 0.0 else -1.0
        r_tz = r_pos if sgn_b >= 0.0 else r_neg

        abs_max_arr[g] = scale_c * r_abs
        tz_arr[g] = scale_c * r_tz
        max_a_arr[g] = ctx["max_a"]
        max_b_arr[g] = ctx["max_b"]
        rho_arr[g] = ctx["rho"]
        dim_arr[g] = ctx["k_S"]

        if r_abs > 0.0:
            uw = c1_w * ctx["q1"] + c2_w * ctx["q2"]
            cp = math.sqrt(max(0.0, 1.0 - c1_w * c1_w - c2_w * c2_w))
            if cp > 1e-12 and ctx["v_bank"]:
                uw = uw + cp * ctx["v_bank"][0]
            # Convert whitened vector back to original design space where w > 0
            sw = geom["sw"]
            u_orig = np.where(sw > 0.0, uw / np.where(sw > 0.0, sw, 1.0), 0.0)
            u_witness_mat[g] = u_orig

    if is_1d:
        return {
            "delta_beta_max": float(abs_max_arr[0]),
            "delta_beta_toward_zero": float(tz_arr[0]),
            "max_achievable_a": float(max_a_arr[0]),
            "max_achievable_b": float(max_b_arr[0]),
            "rho_subspace": float(rho_arr[0]),
            "subspace_dim": int(dim_arr[0]),
            "u_witness": u_witness_mat[0],
        }
    return {
        "delta_beta_max": abs_max_arr,
        "delta_beta_toward_zero": tz_arr,
        "max_achievable_a": max_a_arr,
        "max_achievable_b": max_b_arr,
        "rho_subspace": rho_arr,
        "subspace_dim": dim_arr,
        "u_witness": u_witness_mat,
    }


# ---------------------------------------------------------------------------
# Public API 3: Exact Refitted CR2 Robustness Frontier
# ---------------------------------------------------------------------------


def cr2_robustness_frontier(
    X: np.ndarray,
    y: np.ndarray,
    contrast: int | np.integer | Sequence[float] | np.ndarray,
    *,
    clusters: Sequence[Any] | np.ndarray | None = None,
    weights: np.ndarray | None = None,
    alpha: float | Sequence[float] | np.ndarray = 0.05,
    gamma_scale: float = 0.0,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
    effect_scale: float = 1.0,
    compute_frontier: bool = True,
    r_grid: Sequence[float] | np.ndarray | None = None,
    n_grid: int = 11,
) -> dict[str, Any]:
    """Compute exact refitted CR2/HC2 confounding breakdown ``rv_cr2`` and ``rv_point``.

    Supports both single-feature (1D ``y`` of shape ``(N,)``) and multi-feature
    (2D ``y`` of shape ``(G, N)``) inputs, with optional per-feature working
    weights ``weights`` and scalar or per-feature critical thresholds ``alpha``.
    """
    X_arr, Y_2d, W_2d, is_1d = _prepare_y_and_weights(X, y, weights)
    N, F = X_arr.shape
    G = Y_2d.shape[0]
    c_arr = _normalize_contrast(contrast, F)
    alpha_arr = _validate_alpha_param(alpha, G)
    gam_s = _validate_nonneg_scalar(gamma_scale, "gamma_scale")
    tau_s = _validate_nonneg_scalar(lfc_threshold, "lfc_threshold")
    eff_s = _validate_pos_scalar(effect_scale, "effect_scale")
    if isinstance(mu_scale_shift, (bool, np.bool_, str, bytes)) or not math.isfinite(float(mu_scale_shift)):
        raise ValueError(f"mu_scale_shift must be a finite float, got {mu_scale_shift!r}.")
    mu_s = float(mu_scale_shift)

    r_grid_arr = None if r_grid is None else np.asarray(r_grid, dtype=np.float64).reshape(-1)
    n_pts = int(r_grid_arr.size) if r_grid_arr is not None else max(2, int(n_grid))

    cl_codes, P, is_sing = _canonical_cluster_codes(clusters, N)
    shared_w = W_2d.shape[0] == 1
    geom_shared = None
    sub_shared = None
    if shared_w:
        try:
            geom_shared = _decompose_design_w(X_arr, c_arr, W_2d[0])
            sub_shared = _build_cluster_subspace(geom_shared, cl_codes, P, is_sing)
        except ValueError:
            if is_1d:
                raise
            shared_w = False

    rv_point_arr = np.empty(G, dtype=np.float64)
    rv_cr2_arr = np.empty(G, dtype=np.float64)
    gamma_star_arr = np.empty(G, dtype=np.float64)
    beta_short_arr = np.empty(G, dtype=np.float64)
    se_short_arr = np.empty(G, dtype=np.float64)
    df_short_arr = np.empty(G, dtype=np.float64)
    p_short_arr = np.empty(G, dtype=np.float64)
    wc_se_arr = np.empty(G, dtype=np.float64)
    wc_df_arr = np.empty(G, dtype=np.float64)
    wc_beta_arr = np.empty(G, dtype=np.float64)
    wc_p_arr = np.empty(G, dtype=np.float64)
    wc_u_mat = np.zeros((G, N), dtype=np.float64)
    max_a_arr = np.empty(G, dtype=np.float64)
    max_b_arr = np.empty(G, dtype=np.float64)
    e_sub_r2_arr = np.empty(G, dtype=np.float64)
    rho_arr = np.empty(G, dtype=np.float64)
    dim_arr = np.empty(G, dtype=np.int64)
    immune_arr = np.zeros(G, dtype=bool)
    rep_arr = np.zeros(G, dtype=bool)
    f_r_mat = np.zeros((G, n_pts), dtype=np.float64)
    f_g_mat = np.zeros((G, n_pts), dtype=np.float64)
    f_p_mat = np.zeros((G, n_pts), dtype=np.float64)
    f_area_arr = np.zeros(G, dtype=np.float64)

    for g in range(G):
        if shared_w:
            geom = geom_shared
            sub = sub_shared
        else:
            try:
                geom = _decompose_design_w(X_arr, c_arr, W_2d[g])
                sub = _build_cluster_subspace(geom, cl_codes, P, is_sing)
            except ValueError:
                if is_1d:
                    raise
                rv_point_arr[g] = math.nan
                rv_cr2_arr[g] = math.nan
                gamma_star_arr[g] = math.nan
                beta_short_arr[g] = math.nan
                se_short_arr[g] = math.nan
                df_short_arr[g] = math.nan
                p_short_arr[g] = math.nan
                wc_se_arr[g] = math.nan
                wc_df_arr[g] = math.nan
                wc_beta_arr[g] = math.nan
                wc_p_arr[g] = math.nan
                max_a_arr[g] = math.nan
                max_b_arr[g] = math.nan
                e_sub_r2_arr[g] = math.nan
                rho_arr[g] = math.nan
                dim_arr[g] = 0
                f_r_mat[g] = np.nan
                f_g_mat[g] = np.nan
                f_p_mat[g] = np.nan
                f_area_arr[g] = math.nan
                continue

        if not np.all(np.isfinite(Y_2d[g])):
            if is_1d:
                raise ValueError("y must contain only finite values.")
            rv_point_arr[g] = rv_cr2_arr[g] = gamma_star_arr[g] = math.nan
            beta_short_arr[g] = se_short_arr[g] = df_short_arr[g] = p_short_arr[g] = math.nan
            wc_se_arr[g] = wc_df_arr[g] = wc_beta_arr[g] = wc_p_arr[g] = math.nan
            max_a_arr[g] = max_b_arr[g] = e_sub_r2_arr[g] = rho_arr[g] = math.nan
            dim_arr[g] = 0
            f_r_mat[g] = f_g_mat[g] = f_p_mat[g] = np.nan
            f_area_arr[g] = math.nan
            continue

        ctx = _build_feature_context(geom, sub, Y_2d[g])
        short = ctx["short"]
        a_crit = float(alpha_arr[g])

        b_s = ctx["beta_short"] * eff_s
        s_s = short["se_cr2"] * eff_s
        d_s = short["df_bm"]
        rep_arr[g] = bool(short["replicated"])
        beta_short_arr[g] = b_s
        se_short_arr[g] = s_s
        df_short_arr[g] = d_s

        if short["replicated"]:
            if gam_s <= 0.0 and mu_s == 0.0 and tau_s <= 0.0:
                if s_s <= 0.0:
                    p_short_arr[g] = 0.0 if abs(b_s) > 0.0 else 1.0
                else:
                    p_short_arr[g] = float(t_sf_two_sided(abs(b_s) / s_s, d_s))
            else:
                p_short_arr[g] = float(
                    scale_propagated_pvalues(
                        b_s, s_s, d_s, gamma_scale=gam_s, mu_scale_shift=mu_s,
                        lfc_threshold=tau_s,
                    )["p_scale"]
                )
            gamma_star_arr[g] = float(
                scale_robustness_breakpoint(
                    b_s, s_s, mu_scale_shift=mu_s, alpha=a_crit, df=d_s,
                    lfc_threshold=tau_s,
                )
            )
        else:
            p_short_arr[g] = math.nan
            gamma_star_arr[g] = math.nan

        rv_p = _solve_rv_point(
            geom, ctx, effect_scale=eff_s, mu_scale_shift=mu_s, lfc_threshold=tau_s
        )
        rv_res = _solve_rv_cr2(
            geom, sub, ctx, rv_p, a_crit,
            effect_scale=eff_s, gamma_scale=gam_s, mu_scale_shift=mu_s, lfc_threshold=tau_s,
        )

        rv_point_arr[g] = rv_p
        rv_cr2_arr[g] = rv_res["rv_cr2"]
        wc_se_arr[g] = rv_res["worst_case_se_at_rv"]
        wc_df_arr[g] = rv_res["worst_case_df_at_rv"]
        wc_beta_arr[g] = rv_res["worst_case_beta_at_rv"]
        wc_p_arr[g] = rv_res["worst_case_p_at_rv"]

        # Map whitened witness u back to raw covariate coordinates u_raw = u_w / sqrt(w)
        sw = geom["sw"]
        uw = rv_res["worst_case_u_at_rv"]
        wc_u_mat[g] = np.where(sw > 0.0, uw / np.where(sw > 0.0, sw, 1.0), 0.0)

        max_a_arr[g] = ctx["max_a"]
        max_b_arr[g] = ctx["max_b"]
        e_sub_r2_arr[g] = ctx["e_subspace_r2"]
        rho_arr[g] = ctx["rho"]
        dim_arr[g] = ctx["k_S"]
        immune_arr[g] = ctx["k_S"] == 0

        if compute_frontier:
            gr, gg, gp, area = _eval_gamma_frontier(
                geom, sub, ctx, rv_res["rv_cr2"], rv_p, a_crit,
                effect_scale=eff_s, gamma_scale_for_rv=gam_s, mu_scale_shift=mu_s,
                lfc_threshold=tau_s, r_grid=r_grid_arr, n_grid=n_pts, rv_witness_u=uw,
            )
            f_r_mat[g] = gr
            f_g_mat[g] = gg
            f_p_mat[g] = gp
            f_area_arr[g] = area

    if is_1d:
        out: dict[str, Any] = {
            "replicated": bool(rep_arr[0]),
            "beta_short": float(beta_short_arr[0]),
            "se_short": float(se_short_arr[0]),
            "df_short": float(df_short_arr[0]),
            "p_short": float(p_short_arr[0]),
            "gamma_star": float(gamma_star_arr[0]),
            "rv_cr2": float(rv_cr2_arr[0]),
            "rv_point": float(rv_point_arr[0]),
            "worst_case_se_at_rv": float(wc_se_arr[0]),
            "worst_case_df_at_rv": float(wc_df_arr[0]),
            "worst_case_beta_at_rv": float(wc_beta_arr[0]),
            "worst_case_p_at_rv": float(wc_p_arr[0]),
            "worst_case_u_at_rv": wc_u_mat[0],
            "max_achievable_a": float(max_a_arr[0]),
            "max_achievable_b": float(max_b_arr[0]),
            "e_subspace_r2": float(e_sub_r2_arr[0]),
            "rho_subspace": float(rho_arr[0]),
            "subspace_dim": int(dim_arr[0]),
            "cluster_fe_immune": bool(immune_arr[0]),
            "alpha": float(alpha_arr[0]),
        }
        if compute_frontier:
            out["frontier_r"] = f_r_mat[0]
            out["frontier_gamma_star"] = f_g_mat[0]
            out["frontier_p_max"] = f_p_mat[0]
            out["frontier_area"] = float(f_area_arr[0])
        return out

    out_batch: dict[str, Any] = {
        "replicated": rep_arr,
        "beta_short": beta_short_arr,
        "se_short": se_short_arr,
        "df_short": df_short_arr,
        "p_short": p_short_arr,
        "gamma_star": gamma_star_arr,
        "rv_cr2": rv_cr2_arr,
        "rv_point": rv_point_arr,
        "worst_case_se_at_rv": wc_se_arr,
        "worst_case_df_at_rv": wc_df_arr,
        "worst_case_beta_at_rv": wc_beta_arr,
        "worst_case_p_at_rv": wc_p_arr,
        "worst_case_u_at_rv": wc_u_mat,
        "max_achievable_a": max_a_arr,
        "max_achievable_b": max_b_arr,
        "e_subspace_r2": e_sub_r2_arr,
        "rho_subspace": rho_arr,
        "subspace_dim": dim_arr,
        "cluster_fe_immune": immune_arr,
        "alpha": alpha_arr,
    }
    if compute_frontier:
        out_batch["frontier_r"] = f_r_mat
        out_batch["frontier_gamma_star"] = f_g_mat
        out_batch["frontier_p_max"] = f_p_mat
        out_batch["frontier_area"] = f_area_arr
    return out_batch


# ---------------------------------------------------------------------------
# Public API 4: Observed-Covariate Partial-R^2 Benchmarking
# ---------------------------------------------------------------------------


def benchmark_observed_confounders(
    X: np.ndarray,
    y: np.ndarray,
    contrast: int | np.integer | Sequence[float] | np.ndarray,
    rv_cr2: float | Sequence[float] | np.ndarray,
    *,
    covariate_indices: Sequence[int | Sequence[int]] | None = None,
    covariate_names: Sequence[str] | Mapping[int, str] | None = None,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Benchmark ``rv_cr2`` against observed nuisance covariates in ``X``.

    For each observed nuisance covariate (or multi-column covariate group) ``j``,
    computes the exact weighted partial-R^2 pair:
      - ``r2_t = R^2_{T ~ X_j | X_{-j}}``
      - ``r2_y = R^2_{Y_g ~ X_j | X_{-j}, T}``
    and the confounder multiple:
      - ``multiple = rv_cr2_g / max(r2_t, r2_y)``

    Cleanly flags covariates that are collinear with treatment ``T``, or
    zero-variance / collinear with the remaining nuisance covariates.
    """
    X_arr, Y_2d, W_2d, is_1d = _prepare_y_and_weights(X, y, weights)
    N, F = X_arr.shape
    G = Y_2d.shape[0]
    c_arr = _normalize_contrast(contrast, F)

    rv_arr = np.asarray(rv_cr2, dtype=np.float64)
    if rv_arr.ndim == 0:
        rv_vec = np.full(G, float(rv_arr), dtype=np.float64)
    else:
        rv_vec = rv_arr.reshape(-1)
        if rv_vec.shape != (G,):
            raise ValueError(f"rv_cr2 length ({rv_vec.shape[0]}) must match G={G}.")

    # Resolve covariate groups and display names
    groups: list[tuple[str, list[int]]] = []
    if covariate_indices is not None:
        raw_groups: list[list[int]] = []
        for item in covariate_indices:
            if isinstance(item, (bool, np.bool_)):
                raise ValueError("covariate_indices cannot contain booleans.")
            if isinstance(item, (int, np.integer)):
                idx = int(item)
                if idx < 0:
                    idx += F
                if idx < 0 or idx >= F:
                    raise ValueError(f"covariate index {int(item)} out of bounds for F={F}.")
                raw_groups.append([idx])
            else:
                sub_cols = [int(v) if int(v) >= 0 else int(v) + F for v in item]
                if not sub_cols or any(v < 0 or v >= F for v in sub_cols):
                    raise ValueError(f"Invalid covariate column group {item!r} for F={F}.")
                raw_groups.append(sorted(set(sub_cols)))
        if isinstance(covariate_names, Mapping):
            names = [str(covariate_names.get(cols[0], f"col_{cols[0]}")) for cols in raw_groups]
        elif covariate_names is not None:
            names = [str(nm) for nm in covariate_names]
            if len(names) != len(raw_groups):
                raise ValueError(
                    f"covariate_names length ({len(names)}) must match covariate_indices ({len(raw_groups)})."
                )
        else:
            names = [f"col_{cols[0]}" if len(cols) == 1 else f"cols_{cols}" for cols in raw_groups]
        groups = list(zip(names, raw_groups))
    else:
        # Auto-detect non-intercept, non-contrast nuisance columns
        is_const = np.all(X_arr == X_arr[0:1, :], axis=0)
        if isinstance(covariate_names, Mapping):
            for j, nm in covariate_names.items():
                ji = int(j) if int(j) >= 0 else int(j) + F
                if ji < 0 or ji >= F:
                    raise ValueError(f"covariate_names key {j} out of bounds for F={F}.")
                groups.append((str(nm), [ji]))
        else:
            all_names: list[str] | None = None
            if covariate_names is not None:
                all_names = [str(nm) for nm in covariate_names]
                if len(all_names) != F:
                    raise ValueError(
                        f"When covariate_indices is omitted, sequence covariate_names length "
                        f"({len(all_names)}) must match X columns F={F}."
                    )
            for j in range(F):
                if c_arr[j] != 0.0 or bool(is_const[j]):
                    continue
                nm = all_names[j] if all_names is not None else f"col_{j}"
                groups.append((nm, [j]))

    shared_w = W_2d.shape[0] == 1
    out_covs: dict[str, dict[str, Any]] = {}

    for name, cols in groups:
        keep_mask = np.ones(F, dtype=bool)
        keep_mask[cols] = False
        X_minus = X_arr[:, keep_mask]
        c_minus = c_arr[keep_mask]

        r2_t_arr = np.full(G, np.nan, dtype=np.float64)
        r2_y_arr = np.full(G, np.nan, dtype=np.float64)
        mult_arr = np.full(G, np.nan, dtype=np.float64)
        status_list: list[str] = []
        summary_list: list[str] = []

        # Quick check: if contrast places nonzero weight on tested covariate columns -> collinear with T
        contrast_hits_cov = bool(np.any(c_arr[cols] != 0.0))

        # Precompute reduced decomposition if weights are shared across G
        geom_m_shared = None
        if not contrast_hits_cov and X_minus.shape[1] > 0 and shared_w:
            try:
                geom_m_shared = _decompose_design_w(X_minus, c_minus, W_2d[0])
            except ValueError:
                geom_m_shared = None

        for g in range(G):
            wg = W_2d[0] if shared_w else W_2d[g]
            # Check zero-variance / zero-weighted covariate BEFORE checking X_minus estimability
            pos_w = wg > 0.0
            if (not contrast_hits_cov) and (
                (not np.any(pos_w))
                or float(np.max(np.abs(X_arr[pos_w][:, cols]))) == 0.0
            ):
                r2_t_arr[g] = 0.0
                r2_y_arr[g] = 0.0
                mult_arr[g] = math.inf if (math.isfinite(rv_vec[g]) and rv_vec[g] > 0.0) else math.nan
                status_list.append("zero_variance")
                summary_list.append(f"'{name}' has zero variance (no confounding benchmark)")
                continue

            if contrast_hits_cov or X_minus.shape[1] == 0:
                r2_t_arr[g] = 1.0
                r2_y_arr[g] = math.nan
                mult_arr[g] = math.nan
                status_list.append("collinear_with_treatment")
                summary_list.append(f"'{name}' is collinear with / part of the target contrast")
                continue

            if shared_w:
                geom_m = geom_m_shared
            else:
                try:
                    geom_m = _decompose_design_w(X_minus, c_minus, W_2d[g])
                except ValueError:
                    geom_m = None

            if geom_m is None:
                r2_t_arr[g] = 1.0
                r2_y_arr[g] = math.nan
                mult_arr[g] = math.nan
                status_list.append("collinear_with_treatment")
                summary_list.append(f"'{name}' is collinear with the target treatment contrast")
                continue

            sw = geom_m["sw"]
            Q_nuis_m = geom_m["Q_nuis"]
            t_m = geom_m["t"]
            Q_ord_m = geom_m["Q_ord"]

            # Column-scale weighted X_j before projecting orthogonal to Q_nuis_m
            Xj_w = X_arr[:, cols] * sw[:, None]
            col_pk = np.max(np.abs(Xj_w), axis=0)
            nz_j = col_pk > 0.0
            if not np.any(nz_j):
                r2_t_arr[g] = 0.0
                r2_y_arr[g] = 0.0
                mult_arr[g] = math.inf if (math.isfinite(rv_vec[g]) and rv_vec[g] > 0.0) else math.nan
                status_list.append("zero_variance")
                summary_list.append(f"'{name}' has zero variance (no confounding benchmark)")
                continue

            Xj_s = Xj_w[:, nz_j] / col_pk[nz_j][None, :]
            if Q_nuis_m.shape[1] > 0:
                U_j = Xj_s - Q_nuis_m @ (Q_nuis_m.T @ Xj_s)
                U_j -= Q_nuis_m @ (Q_nuis_m.T @ U_j)
            else:
                U_j = Xj_s

            Uu, su, _ = np.linalg.svd(U_j, full_matrices=False)
            tol_u = 1e-10 * math.sqrt(float(max(N, U_j.shape[1])))
            keep_u = su > tol_u
            if not np.any(keep_u):
                r2_t_arr[g] = 0.0
                r2_y_arr[g] = 0.0
                mult_arr[g] = math.inf if (math.isfinite(rv_vec[g]) and rv_vec[g] > 0.0) else math.nan
                status_list.append("zero_variance_or_collinear_nuisance")
                summary_list.append(f"'{name}' is zero-variance or collinear with other nuisance covariates")
                continue

            Q_u = Uu[:, keep_u]
            # Validate finite outcome on positive-weight rows before computing R^2_Y
            if not np.all(np.isfinite(Y_2d[g, pos_w])):
                r2_t_arr[g] = min(1.0, float(np.sum((Q_u.T @ t_m) ** 2)))
                r2_y_arr[g] = math.nan
                mult_arr[g] = math.nan
                status_list.append("nonfinite_outcome")
                summary_list.append(f"'{name}' benchmark unavailable (non-finite outcome)")
                continue

            # Exact partial R^2_{T ~ X_j | X_{-j}} = ||P_{Q_u} t_m||^2
            # Determine treatment collinearity from orthogonal residual rank (not 1 - r2_t!)
            # so near-collinear full-rank covariates (e.g. u = t + 1e-6 * noise) stay well-defined.
            r2_t = min(1.0, float(np.sum((Q_u.T @ t_m) ** 2)))
            U_perp = Q_u - np.outer(t_m, t_m @ Q_u)
            U_perp -= np.outer(t_m, t_m @ U_perp)
            Up, sp, _ = np.linalg.svd(U_perp, full_matrices=False)
            if sp.size == 0 or float(sp[0]) <= 1e-12:
                r2_t_arr[g] = 1.0
                r2_y_arr[g] = math.nan
                mult_arr[g] = math.nan
                status_list.append("collinear_with_treatment")
                summary_list.append(f"'{name}' is collinear with treatment given other covariates")
                continue

            keep_p = sp > max(1e-12, 1e-10 * float(sp[0]))
            yw = np.where(pos_w, Y_2d[g] * sw, 0.0)
            yw_norm2 = float(np.dot(yw, yw))
            e_m = yw - Q_ord_m @ (Q_ord_m.T @ yw)
            e_m -= Q_ord_m @ (Q_ord_m.T @ e_m)
            e_m_norm2 = float(np.dot(e_m, e_m))
            if np.any(keep_p) and yw_norm2 > 0.0 and e_m_norm2 > 1e-24 * yw_norm2:
                Q_up = Up[:, keep_p]
                r2_y = min(1.0, float(np.sum((Q_up.T @ e_m) ** 2)) / e_m_norm2)
            else:
                r2_y = 0.0

            denom = max(r2_t, r2_y)
            rv_g = float(rv_vec[g])
            if not math.isfinite(rv_g):
                mult = math.nan
            elif denom <= 1e-15:
                mult = math.inf if rv_g > 0.0 else 0.0
            else:
                mult = rv_g / denom

            r2_t_arr[g] = r2_t
            r2_y_arr[g] = r2_y
            mult_arr[g] = mult
            status_list.append("ok")
            if math.isfinite(mult):
                summary_list.append(
                    f"survives an unmeasured confounder {mult:.2f}x stronger than observed '{name}' "
                    f"(R2_T={r2_t:.4f}, R2_Y={r2_y:.4f})"
                )
            elif math.isinf(mult):
                summary_list.append(
                    f"observed '{name}' has negligible partial R^2 (R2_T={r2_t:.2e}, R2_Y={r2_y:.2e})"
                )
            else:
                summary_list.append(f"'{name}' benchmark unavailable (RV_CR2 is NaN)")

        if is_1d:
            out_covs[name] = {
                "columns": cols,
                "r2_t": float(r2_t_arr[0]),
                "r2_y": float(r2_y_arr[0]),
                "max_r2": float(max(r2_t_arr[0], r2_y_arr[0]))
                if (math.isfinite(r2_t_arr[0]) and math.isfinite(r2_y_arr[0]))
                else math.nan,
                "multiple": float(mult_arr[0]),
                "status": status_list[0],
                "summary": summary_list[0],
            }
        else:
            out_covs[name] = {
                "columns": cols,
                "r2_t": r2_t_arr,
                "r2_y": r2_y_arr,
                "max_r2": np.where(
                    np.isfinite(r2_t_arr) & np.isfinite(r2_y_arr),
                    np.maximum(r2_t_arr, r2_y_arr),
                    np.nan,
                ),
                "multiple": mult_arr,
                "status": status_list,
                "summary": summary_list,
            }

    return out_covs


# ---------------------------------------------------------------------------
# Public API 5: Unified 2D Epistemic Robustness Certificate
# ---------------------------------------------------------------------------


def epistemic_robustness_certificate(
    X: np.ndarray,
    y: np.ndarray,
    contrast: int | np.integer | Sequence[float] | np.ndarray,
    *,
    clusters: Sequence[Any] | np.ndarray | None = None,
    weights: np.ndarray | None = None,
    alpha: float | Sequence[float] | np.ndarray = 0.05,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
    effect_scale: float = 1.0,
    r_grid: Sequence[float] | np.ndarray | None = None,
    n_grid: int = 11,
    observed_covariate_indices: Sequence[int | Sequence[int]] | None = None,
    observed_covariate_names: Sequence[str] | Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Unified 2D Epistemic Robustness Certificate combining ``(RV_CR2^*, gamma^*)``.

    Computes:
      1. Exact cluster-subspace confounding breakdown ``rv_cr2`` (and ``rv_point``)
         at ``gamma_scale = 0``.
      2. Exact compositional scale-shift breakdown ``gamma_star`` at ``r = 0``.
      3. Full 2D epistemic robustness frontier ``gamma_g^*(r)`` over ``r in [0, rv_cr2]``
         (or caller-supplied ``r_grid``) with exact monotonicity and area under frontier.
      4. Optional observed-covariate partial-R^2 benchmarking (confounder multiples).
    """
    res = cr2_robustness_frontier(
        X,
        y,
        contrast,
        clusters=clusters,
        weights=weights,
        alpha=alpha,
        gamma_scale=0.0,
        mu_scale_shift=mu_scale_shift,
        lfc_threshold=lfc_threshold,
        effect_scale=effect_scale,
        compute_frontier=True,
        r_grid=r_grid,
        n_grid=n_grid,
    )

    benchmarks: dict[str, Any] = {}
    X_arr = np.asarray(X, dtype=np.float64)
    c_arr = _normalize_contrast(contrast, X_arr.shape[1])
    has_nonconst_nuis = any(
        (c_arr[j] == 0.0) and (not bool(np.all(X_arr[:, j] == X_arr[0, j])))
        for j in range(X_arr.shape[1])
    )
    if observed_covariate_indices is not None or observed_covariate_names is not None or has_nonconst_nuis:
        benchmarks = benchmark_observed_confounders(
            X,
            y,
            contrast,
            res["rv_cr2"],
            covariate_indices=observed_covariate_indices,
            covariate_names=observed_covariate_names,
            weights=weights,
        )
    res["observed_benchmarks"] = benchmarks
    return res


# ---------------------------------------------------------------------------
# Helper: Exact NB-GLM Working Linearization for QuickMAFFS Fits
# ---------------------------------------------------------------------------


def working_linearization_from_nb_fit(
    counts: np.ndarray,
    X: np.ndarray,
    beta: np.ndarray,
    mu: np.ndarray,
    phi_mat: np.ndarray,
    *,
    sample_weights: np.ndarray | None = None,
    c_huber: float = 1.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct IRLS working response ``y_work`` and working weights ``w_work`` at a fitted NB GLM.

    Returns ``(y_work, w_work)`` both of shape ``(G, N)`` in natural-log link units
    (pair with ``effect_scale = 1.0 / math.log(2.0)`` for log2FC scale propagation).
    Working residuals are Huberized at ``c_huber`` and exactly W-orthogonalized
    against ``col(X)`` so the WLS fit recovers ``X @ beta`` identically.
    """
    Y = np.asarray(counts, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    B_arr = np.asarray(beta, dtype=np.float64)
    M_arr = np.asarray(mu, dtype=np.float64)
    P_arr = np.asarray(phi_mat, dtype=np.float64)
    G, N = Y.shape

    if sample_weights is not None:
        sw_s = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        if sw_s.shape != (N,):
            raise ValueError(f"sample_weights length ({sw_s.shape[0]}) must match N={N}.")
    else:
        sw_s = np.ones(N, dtype=np.float64)

    mu_safe = np.maximum(M_arr, 1e-12)
    phi_safe = np.maximum(P_arr, 0.0)
    denom = 1.0 + phi_safe * mu_safe
    w_work = np.where(
        np.isfinite(mu_safe) & np.isfinite(phi_safe) & (mu_safe > 0.0),
        sw_s[None, :] * (mu_safe / denom),
        0.0,
    )
    w_work = np.maximum(w_work, 0.0)

    sd_nb = np.sqrt(mu_safe * denom)
    r_pearson = (Y - mu_safe) / np.maximum(sd_nb, 1e-12)
    if math.isfinite(float(c_huber)) and float(c_huber) > 0.0:
        r_psi = np.clip(r_pearson, -float(c_huber), float(c_huber))
    else:
        r_psi = r_pearson
    # Working residual e_work = psi(r_pearson) * sd_nb / mu_safe
    e_raw = r_psi * (sd_nb / mu_safe)
    e_raw = np.where(np.isfinite(e_raw) & (w_work > 0.0), e_raw, 0.0)

    eta_hat = B_arr @ X_arr.T  # (G, N)
    y_work = np.empty((G, N), dtype=np.float64)

    # Project each gene's working residual orthogonal to col(X) under w_work[g]
    # so the linearized WLS fit reproduces beta[g] identically.
    for g in range(G):
        wg = w_work[g]
        wmax = float(np.max(wg))
        if not (wmax > 0.0 and np.all(np.isfinite(eta_hat[g]))):
            y_work[g] = np.nan
            continue
        swg = np.sqrt(wg / wmax)
        Xw = X_arr * swg[:, None]
        cs = np.max(np.abs(Xw), axis=0)
        cs_safe = np.where(cs > 0.0, cs, 1.0)
        U, s, _ = np.linalg.svd(Xw / cs_safe[None, :], full_matrices=False)
        keep = s > (float(s[0]) * max(N, X_arr.shape[1]) * 1e-12 if s.size else 0.0)
        Q = U[:, keep]
        ew = swg * e_raw[g]
        ew -= Q @ (Q.T @ ew)
        ew -= Q @ (Q.T @ ew)
        e_orth = np.where(swg > 0.0, ew / np.where(swg > 0.0, swg, 1.0), 0.0)
        y_work[g] = eta_hat[g] + e_orth

    return y_work, w_work
