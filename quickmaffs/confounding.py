"""Layer 2: Confounding & Collinearity Gate, PCA-BE (Zhou et al. 2022), and Automated RUV-III-PRPS (Molania et al. 2022)."""
from __future__ import annotations

import numpy as np

from ._design import intercept_weights


def _guard_status(df, minimum):
    if isinstance(minimum, (bool, np.bool_)) or not isinstance(minimum, (int, np.integer)) or minimum < 0:
        raise ValueError("min_df_perp must be a non-negative integer")
    return {"df_perp": df, "guard_triggered": bool(df < minimum)}


def _df_guard(X, minimum):
    scale = np.max(np.abs(X), axis=0, initial=0.)
    rank = np.linalg.matrix_rank(X / np.where(scale, scale, 1.)) if X.size else 0
    return _guard_status(int(len(X) - rank), minimum)


def _profile_order(A):
    """Order profiles independently of the opposite axis for seeded draws."""
    # Extremes distinguish most continuous profiles. Resolve ties (e.g. counts)
    # by the whole sorted profile, independent of floating point reduction order.
    lo, hi = A.min(axis=1), A.max(axis=1)
    order = np.lexsort((hi, lo))
    tied = (np.diff(lo[order]) == 0) & (np.diff(hi[order]) == 0)
    if tied.any():
        ids = np.flatnonzero(np.r_[tied, False] | np.r_[False, tied])
        rows = order[ids]
        profiles = np.sort(A[rows], axis=1)
        # Different binary profiles can have the same histogram. Refine
        # ties by the histogram of the neighbours on the opposite axis.
        idx = np.lexsort((*profiles.T[::-1], hi[rows], lo[rows]))
        ordered = profiles[idx]
        same = np.all(ordered[1:] == ordered[:-1], axis=1)
        if same.any():
            groups = np.cumsum(np.r_[True, ~same])
            other = np.sort(A, axis=0)
            cols = np.lexsort(other[::-1])
            split = np.flatnonzero(np.any(other[:, cols[1:]] != other[:, cols[:-1]], axis=0)) + 1
            refined = A[rows[idx]][:, cols]
            for group in np.split(refined, split, axis=1):
                if group.shape[1] > 1:
                    group.sort(axis=1)
            idx = idx[np.lexsort((*refined.T[::-1], groups))]
        order[ids] = rows[idx]
    return order


def randomized_svd(
    M: np.ndarray,
    k: int,
    n_oversamples: int = 12,
    n_iter: int = 2,
    rng: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fully reorthogonalised block Lanczos SVD on the implicit A A.T.

    Retain all Krylov blocks for Rayleigh-Ritz extraction. At fixed rank
    and iteration count the workspace scales linearly in both dimensions.
    Near full rank use an exact thin SVD. Singular vector signs and bases
    of tied singular spaces are arbitrary.
    """
    A = np.asarray(M, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError(f"randomized_svd expects a 2D array, got shape {A.shape}.")
    m, n = A.shape
    min_dim = min(m, n)
    k_eff = int(min(max(int(k), 0), min_dim))
    if k_eff == 0:
        return (
            np.zeros((m, 0), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros((0, n), dtype=np.float64),
        )

    p = max(int(n_oversamples), 0)
    if min_dim <= k_eff + p + 4:
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        return U[:, :k_eff], s[:k_eff], Vt[:k_eff, :]

    return _block_lanczos(A, k_eff, p, n_iter, rng)


def _block_lanczos(A, k_eff, p, n_iter, rng, values_only=False):
    m, n = A.shape
    min_dim = min(m, n)
    if rng is None:
        gen = np.random.default_rng(0)
    elif isinstance(rng, (int, np.integer)):
        gen = np.random.default_rng(int(rng))
    else:
        gen = rng

    A_w = A.T if m < n else A
    width = k_eff + p
    start = np.empty((min_dim, width))
    # The permutation screen already runs in canonical coordinates.
    if values_only:
        start[:] = gen.standard_normal(start.shape)
    else:
        start[_profile_order(A_w.T)] = gen.standard_normal(start.shape)
    block = A_w @ start
    basis, images = [], []
    for step in range(max(int(n_iter), 0) + 1):
        # Compare with the incoming block, not the tiny remainder after
        # projection. Otherwise roundoff can reintroduce a converged vector.
        block_scale = np.linalg.norm(block)
        for _ in range(2):
            for q in basis:
                block -= q @ (q.T @ block)
        q, r = np.linalg.qr(block, mode="reduced")
        u, d, _ = np.linalg.svd(r, full_matrices=False)
        keep = d > block_scale * max(A_w.shape) * np.finfo(float).eps
        if step and not keep.any():
            break
        q = q @ u[:, keep] if step or keep.sum() >= k_eff else q
        basis.append(q)
        images.append(A_w.T @ q)
        if (keep.sum() < k_eff or step >= n_iter
                or sum(b.shape[1] for b in basis) + width > min_dim):
            break
        block = A_w @ images[-1]

    if values_only:
        return np.linalg.svd(np.hstack(images).T, compute_uv=False)[:k_eff]
    left, d, vt = np.linalg.svd(np.hstack(images).T, full_matrices=False)
    U = np.hstack(basis) @ left[:, :k_eff]
    if m < n:
        return vt[:k_eff].T, d[:k_eff], U.T
    return U, d[:k_eff], vt[:k_eff]


def _standardized_columns(X):
    # Scale by an exact power of two before row-0 subtraction so extreme magnitudes
    # (e.g. 1e308) cannot overflow while Sterbenz's Lemma keeps differences at large
    # common origins (e.g. a + 1e9, b + 1e14) bit-for-bit exact (zero significand rounding).
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.shape[0] == 0:
        return np.empty_like(X_arr, dtype=np.float64)
    abs_peak = np.max(np.abs(X_arr), axis=0, initial=0.0)
    _, exp = np.frexp(np.where(abs_peak > 0.0, abs_peak, 1.0))
    X_s = np.where(abs_peak > 0.0, np.ldexp(X_arr, -exp), 0.0)
    delta = X_s - X_s[:1]
    peak = np.max(np.abs(delta), axis=0, initial=0.0)
    _, exp_d = np.frexp(np.where(peak > 0.0, peak, 1.0))
    delta = np.where(peak > 0.0, np.ldexp(delta, -exp_d), 0.0)
    centered = delta - delta.mean(axis=0)
    rms = np.sqrt(np.mean(centered**2, axis=0))
    return centered / np.where(rms > 0.0, rms, 1.0)


def confounding_preflight_gate(
    X: np.ndarray,
    col_names: list[str] | None = None,
    vif_warn: float = 5.0,
) -> dict[str, object]:
    """Compute Variance Inflation Factors (VIFs) & condition number to flag batch/purity-outcome confounding."""
    X = np.asarray(X, dtype=np.float64)
    N, F = X.shape
    if col_names is None:
        col_names = [f"x{j}" for j in range(F)]

    # Peak-scale columns upfront so neither intercept_weights nor SVD can overflow
    # on extreme finite magnitudes (e.g. 1e308).
    scale = np.max(np.abs(X), axis=0) if N > 0 else np.zeros(F, dtype=np.float64)
    Xs = X / np.where(scale > 0.0, scale, 1.0)

    # Exclude constant intercept column(s) from VIF
    non_const = np.flatnonzero(np.any(X != X[:1], axis=0)).tolist() if N > 0 else []
    if len(non_const) == F and F:
        weights_s = intercept_weights(Xs)
        if weights_s is not None:
            # Select reference column by unit-norm-scaled contribution |w_j| * ||X_j||_2
            # (strictly invariant to arbitrary nonzero column rescaling X_j -> alpha_j X_j).
            w_norm = np.abs(weights_s) * np.linalg.norm(Xs, axis=0)
            non_const.remove(int(np.argmax(w_norm)))
    vifs = {}
    if len(non_const) >= 2:
        # Pass unrounded X[:, non_const] so _standardized_columns preserves Sterbenz
        # exactness at large common origins via exact power-of-2 frexp/ldexp scaling.
        Xc = _standardized_columns(X[:, non_const])
        M = Xc.shape[1]
        col_n2 = np.maximum(np.sum(Xc * Xc, axis=0), 1e-12)
        vif_vals: np.ndarray | None = None
        # Self-certified Cholesky fast path for well-conditioned tall designs:
        # kappa_2(G) <= ||G||_1 * tr(G^{-1}) <= 1e6 guarantees kappa_2(Xc) <= 1e3
        # (10+ exact digits, zero risk of missed rank deficiency or ill-conditioning).
        if N >= M:
            G_xc = Xc.T @ Xc
            try:
                L_chol = np.linalg.cholesky(G_xc)
                L_inv = np.linalg.solve(L_chol, np.eye(M, dtype=np.float64))
                inv_diag_c = np.sum(L_inv * L_inv, axis=0)
                g_norm1 = float(np.max(np.sum(np.abs(G_xc), axis=0)))
                if np.all(np.isfinite(inv_diag_c)) and g_norm1 * float(np.sum(inv_diag_c)) <= 1e6:
                    raw_vif = col_n2 * inv_diag_c
                    vif_vals = np.where(
                        (~np.isfinite(raw_vif)) | (raw_vif <= 0.0) | (raw_vif >= 1e12),
                        np.inf,
                        raw_vif,
                    )
            except np.linalg.LinAlgError:
                pass
        if vif_vals is None:
            # Single-pass exact QR + SVD VIF computation (avoids squaring condition number):
            # For Xc = U diag(s) V^T with rank r, column j is collinear with Xc_{-j} iff
            # e_j has a nonzero projection onto ker(Xc) (V_null), otherwise the exact OLS
            # residual norm squared is 1 / sum_{k < r} (V[j, k] / s[k])^2, giving
            # VIF_j = ||Xc[:, j]||_2^2 * sum_{k < r} (V[j, k] / s[k])^2.
            R_qr = np.linalg.qr(Xc, mode="r")
            _, s_x, vt_x = np.linalg.svd(R_qr, full_matrices=(N >= M))
            s0 = float(s_x[0]) if s_x.size else 0.0
            if not (np.isfinite(s0) and s0 > 0.0):
                vif_vals = np.full(M, np.inf, dtype=np.float64)
            else:
                eps_f = float(np.finfo(np.float64).eps)
                tol_s = max(N, M) * eps_f * s0
                r_rank = int(np.count_nonzero(s_x > tol_s))
                if r_rank == 0:
                    vif_vals = np.full(M, np.inf, dtype=np.float64)
                else:
                    vt_keep = vt_x[:r_rank, :]
                    scaled_vt = vt_keep / s_x[:r_rank, None]
                    inv_diag = np.sum(scaled_vt * scaled_vt, axis=0)
                    if r_rank < M:
                        if vt_x.shape[0] == M:
                            null_norm = np.linalg.norm(vt_x[r_rank:, :], axis=0)
                        else:
                            # Exact cancellation-free identity for fat (M > N) reduced SVD:
                            # P_row = V_r V_r^T satisfies P_row^2 = P_row, so
                            # ||V_null[:, j]||_2 = sqrt(sum_{k != j} (v_k^T v_j)^2) / ||v_j||_2
                            # (zero 1 - x cancellation; at most < 2 * r_rank columns have ||v_j||^2 > 0.5).
                            v_norm2 = np.sum(vt_keep * vt_keep, axis=0)
                            null_norm = np.sqrt(np.maximum(1.0 - v_norm2, 0.0))
                            cand = np.flatnonzero(v_norm2 > 0.5)
                            if cand.size > 0:
                                dots = vt_keep.T @ vt_keep[:, cand]
                                dots[cand, np.arange(cand.size)] = 0.0
                                null_norm[cand] = np.linalg.norm(dots, axis=0) / np.sqrt(v_norm2[cand])
                        # Scale-relative LAPACK/Wedin rank threshold: detects tiny-coefficient
                        # exact collinearities (e.g. b + 2**-30 * a) while shielding
                        # ill-conditioned finite-VIF columns from Wedin roundoff.
                        null_tol = np.maximum(
                            16.0 * max(N, M) * eps_f,
                            16.0 * tol_s * np.sqrt(inv_diag),
                        )
                        in_null = null_norm > null_tol
                    else:
                        in_null = np.zeros(M, dtype=bool)
                    raw_vif = col_n2 * inv_diag
                    vif_vals = np.where(
                        in_null | (~np.isfinite(raw_vif)) | (raw_vif <= 0.0) | (raw_vif >= 1e12),
                        np.inf,
                        raw_vif,
                    )
        for idx, j in enumerate(non_const):
            vifs[col_names[j]] = float(vif_vals[idx])
    elif len(non_const) == 1:
        vifs[col_names[non_const[0]]] = 1.0

    max_vif = max(vifs.values()) if vifs else 1.0
    if F == 0:
        cond_num = 1.0
    elif F > N:
        cond_num = float("inf")
    else:
        cond_num = -1.0
        if N >= 2 * F and F >= 2:
            w_s = np.linalg.eigvalsh(Xs.T @ Xs)
            if w_s[-1] > 0.0 and w_s[0] > 1e-6 * w_s[-1]:
                cond_num = float(np.sqrt(w_s[-1] / w_s[0]))
        if cond_num < 0.0:
            svals = np.linalg.svd(Xs, compute_uv=False)
            cond_num = (
                float("inf")
                if svals[-1] <= 1e-12 * svals[0]
                else float(svals[0] / svals[-1])
            )
    return {
        "vifs": vifs,
        "max_vif": max_vif,
        "condition_number": cond_num,
        "collinearity_warning": bool(max_vif > vif_warn or cond_num > 1e4),
    }


def pca_buja_eyuboglu(
    log_expr: np.ndarray,
    max_k: int = 30,
    n_perm: int = 25,
    alpha: float = 0.05,
    seed: int = 42,
    design_X: np.ndarray | None = None,
    min_df_perp: int = 20,
) -> dict[str, object]:
    """Fast PCA + Buja-Eyuboglu permutation rank selection (Zhou et al. 2022, PMC9552461).

    Project observed and permuted expression off [1, design_X]. Use thin
    SVD on small inputs and block Lanczos for large screens. Set
    min_df_perp=0 to disable the residual degrees of freedom guard.
    """
    Y = np.asarray(log_expr, dtype=np.float64)
    if Y.ndim != 2:
        raise ValueError(f"pca_buja_eyuboglu expects a 2D (G, N) array, got shape {Y.shape}.")
    G, N = Y.shape
    if G == 0 or N == 0:
        return dict(k_selected=0, pcs=np.zeros((N, 0)), pve=np.zeros(0), p_be=np.zeros(0))

    design = np.ones((N, 1)) if design_X is None else np.asarray(design_X, float)
    if design.ndim == 1:
        design = design[:, None]
    if design.ndim != 2 or len(design) != N:
        raise ValueError("design_X must have one row per sample")
    guard = _df_guard(np.column_stack([np.ones(N), design]), min_df_perp)
    empty = dict(k_selected=0, pcs=np.zeros((N, 0)), pve=np.zeros(0), p_be=np.zeros(0), **guard)
    if guard["guard_triggered"]:
        return empty
    # Preserve common-origin precision without allocating G x N long doubles.
    rows, cols = _profile_order(Y), _profile_order(Y.T)
    centered = np.empty_like(Y, order="C")
    for i in range(0, G, 256):
        wide = Y[rows[i:i+256]].astype(np.longdouble)
        wide -= wide.mean(axis=1, keepdims=True)
        centered[i:i+256] = wide[:, cols]
    Y = centered
    peak = max(abs(Y.min()), abs(Y.max()))
    if peak:
        Y /= peak
    y_norm = float(np.linalg.norm(Y))
    row_rms = np.sqrt(np.einsum("ij,ij->i", Y, Y) / N)
    Yc = Y
    Q_x = None
    df_x = 1
    if design_X is not None:
        X_d = design[cols]
        if X_d.ndim == 1:
            X_d = X_d[:, None]
        if X_d.shape[0] != N:
            raise ValueError(f"design_X rows ({X_d.shape[0]}) must match log_expr columns ({N}).")
        X_aug = np.column_stack([np.ones(N, dtype=np.float64), _standardized_columns(X_d)])
        u_x, s_x, _ = np.linalg.svd(X_aug, full_matrices=False)
        tol_x = max(X_aug.shape) * np.finfo(np.float64).eps * (float(s_x[0]) if len(s_x) > 0 else 1.0)
        Q_x = u_x[:, s_x > tol_x]
        df_x = int(Q_x.shape[1])
        # Project observed matrix orthogonally to span([1, design_X]) (simultaneously row-centers!)
        for i in range(0, G, 512):
            part = Yc[i:i+512]
            part -= (part @ Q_x) @ Q_x.T
    else:
        Yc -= Yc.mean(axis=1, keepdims=True)
    r_norm = float(np.linalg.norm(Yc))
    if y_norm <= 0.0 or r_norm <= 1e-10 * y_norm:
        return empty

    sd = np.sqrt(np.einsum("ij,ij->i", Yc, Yc)[:, None] / N)
    keep = sd[:, 0] > np.maximum(1e-12 * sd.max(initial=0.), 1e-10 * row_rms)
    del centered, Y
    Ys = Yc if keep.all() else Yc[keep]
    del Yc
    Ys /= sd[keep]  # (Gk, N), remains strictly orthogonal to Q_x
    Gk = Ys.shape[0]
    g_sub = min(Gk, 2000)
    k_cap = min(int(max_k), g_sub - 1, N - df_x)
    if k_cap <= 0:
        return empty

    # Match gene count g_sub identically between observed and permuted spectra (exact MP aspect ratio)
    rng = np.random.default_rng(seed)
    sub_idx = rng.choice(Gk, size=g_sub, replace=False) if Gk > g_sub else np.arange(Gk)
    Y_sub = Ys[sub_idx]

    def _pve_spectrum(M: np.ndarray, svd_rng: np.random.Generator) -> np.ndarray:
        m_rows, n_cols = M.shape
        total_var = float(np.sum(M * M)) / m_rows
        if total_var <= 1e-12:
            return np.zeros(k_cap, dtype=np.float64)
        if min(m_rows, n_cols) <= 600:
            s_top = np.linalg.svd(M, compute_uv=False)[:k_cap]
        else:
            s_top = _block_lanczos(M, k_cap, 12, 2, svd_rng, values_only=True)
        return s_top**2 / (m_rows * total_var)

    pve = _pve_spectrum(Y_sub, np.random.default_rng(seed + 1))
    null_pve = np.zeros((n_perm, k_cap), dtype=np.float64)
    # Preserve sample-specific noise power under the permutation null. Work in
    # standardized units for the shuffle, then restore each destination scale.
    sample_sd = np.sqrt(np.mean(Y_sub**2, axis=0))
    standardized = Y_sub / np.where(sample_sd > 0, sample_sd, 1.0)
    for b in range(n_perm):
        Yp = rng.permuted(standardized, axis=1)
        Yp *= sample_sd
        if Q_x is not None:
            Yp = Yp - (Yp @ Q_x) @ Q_x.T
        else:
            Yp -= Yp.mean(axis=1, keepdims=True)
        null_pve[b] = _pve_spectrum(Yp, np.random.default_rng(seed + 2 + b))

    p_be = (np.sum(null_pve >= pve[None, :], axis=0) + 1.0) / (n_perm + 1.0)
    k_sel = 0
    for k in range(k_cap):
        if p_be[k] <= alpha:
            k_sel = k + 1
        else:
            break

    # Compute full-gene right singular vectors ONLY for the selected top k_sel components
    if k_sel > 0:
        _, _, vt_sel = randomized_svd(Ys, k_sel, rng=seed + 10000) if min(Gk, N) > 600 else np.linalg.svd(Ys, full_matrices=False)
        pcs_sel = vt_sel[:k_sel].T
        if Q_x is not None and pcs_sel.shape[1] > 0:
            pcs_sel = pcs_sel - Q_x @ (Q_x.T @ pcs_sel)
            pcs_sel, _ = np.linalg.qr(pcs_sel, mode="reduced")
    else:
        pcs_sel = np.zeros((N, 0), dtype=np.float64)

    return {
        "k_selected": k_sel,
        **guard,
        "pcs": pcs_sel[np.argsort(cols)],
        "pve": pve,
        "p_be": p_be,
    }


def _stratified_gene_folds(
    Y_valid: np.ndarray,
    n_gene_folds: int,
    seed: int,
    nc_mask: np.ndarray | None = None,
    stratify_by_abundance: bool = True,
) -> np.ndarray:
    """Assign valid genes to `n_gene_folds` folds deterministically (abundance-stratified or uniform random)."""
    G_valid = int(Y_valid.shape[0])
    folds = np.empty(G_valid, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    canonical = _profile_order(Y_valid)
    row_mean = np.mean(np.sort(Y_valid, axis=1), axis=1) if stratify_by_abundance else None

    def _assign_subset(indices: np.ndarray) -> None:
        if indices.size == 0:
            return
        if stratify_by_abundance and row_mean is not None:
            # Stable sort by mean abundance so consecutive blocks of size K have matched mean/variance
            order = indices[np.argsort(row_mean[indices], kind="mergesort")]
        else:
            order = indices
        n_sub = order.size
        pos = 0
        while pos < n_sub:
            end = min(pos + n_gene_folds, n_sub)
            perm = rng.permutation(n_gene_folds)
            folds[order[pos:end]] = perm[: end - pos]
            pos = end

    if nc_mask is not None:
        ctrl_idx = canonical[nc_mask[canonical]]
        non_ctrl_idx = canonical[~nc_mask[canonical]]
        _assign_subset(ctrl_idx)
        _assign_subset(non_ctrl_idx)
    else:
        _assign_subset(canonical)
    return folds


def _procrustes_align_folds(
    fold_pcs: list[np.ndarray],
    Q_all: np.ndarray,
    orthogonal_mode: bool,
) -> np.ndarray:
    """Align per-fold factor matrices via orthogonal Procrustes to form a consensus basis."""
    N = int(Q_all.shape[0])
    if not fold_pcs:
        return np.zeros((N, 0), dtype=np.float64)
    r_common = min(int(z.shape[1]) for z in fold_pcs)
    if r_common <= 0:
        return np.zeros((N, 0), dtype=np.float64)

    Z_ref = np.asarray(fold_pcs[0][:, :r_common], dtype=np.float64)
    aligned = [Z_ref]
    for z_k in fold_pcs[1:]:
        Z_k = np.asarray(z_k[:, :r_common], dtype=np.float64)
        U_p, _, Vt_p = np.linalg.svd(Z_k.T @ Z_ref, full_matrices=False)
        R_k = U_p @ Vt_p
        aligned.append(Z_k @ R_k)

    Z_avg = np.mean(np.stack(aligned, axis=0), axis=0)
    if orthogonal_mode:
        Z_avg = Z_avg - Q_all @ (Q_all.T @ Z_avg)
        u_c, s_c, _ = np.linalg.svd(Z_avg, full_matrices=False)
        if s_c.size == 0 or not (s_c[0] > 1e-12):
            return np.zeros((N, 0), dtype=np.float64)
        keep_c = s_c > (1e-10 * float(s_c[0]))
        Z_out = u_c[:, keep_c]
        if Z_out.shape[1] > 0:
            Z_out = Z_out - Q_all @ (Q_all.T @ Z_out)
            Z_out, _ = np.linalg.qr(Z_out, mode="reduced")
        return Z_out

    Z_avg = Z_avg - np.mean(Z_avg, axis=0, keepdims=True)
    norms = np.linalg.norm(Z_avg, axis=0)
    keep_cols = norms > 1e-10
    if not np.any(keep_cols):
        return np.zeros((N, 0), dtype=np.float64)
    return Z_avg[:, keep_cols] / norms[keep_cols][None, :]


def pca_be_surrogate_factors(
    log_expr: np.ndarray,
    design_X: np.ndarray,
    contrast: np.ndarray | None = None,
    max_k: int = 15,
    n_perm: int = 25,
    alpha: float = 0.05,
    vif_max: float = 5.0,
    seed: int = 42,
    log_depth: np.ndarray | None = None,
    negative_control_mask: np.ndarray | None = None,
    unorthogonalize: bool = False,
    min_var_frac: float = 0.02,
    cross_fitted: bool = False,
    n_gene_folds: int = 2,
    stratify_by_abundance: bool = True,
    min_df_perp: int = 20,
) -> dict[str, object]:
    """Estimate latent surrogate factors via Buja-Eyuboglu residual PCA with explicit identification.

    Without prespecified treatment-null negative controls or a sparse-effect assumption,
    the component of latent variation aligned with `design_X` is mathematically unidentified
    (every shift `(beta - Gamma h, a + h)` yields identical fitted means). Accordingly:
      1. Default (`negative_control_mask=None`, `unorthogonalize=False`): returns `[1, X]`-orthogonal
         residual PCs `Z_perp` (`mode="orthogonal"`, `VIF=1.0`), preserving treatment slopes and
         directional concordance even on dense-DE clinical cohorts.
      2. Negative-control mode (`negative_control_mask` supplied): aligns prespecified
         treatment-null controls through the variance filter and recovers the `X`-aligned
         projection `Delta_T` strictly from control loadings `Gamma_C` (`mode="negative_control"`),
         gating factors by `vif_max`.
      3. Explicit sparse-effect sensitivity mode (`unorthogonalize=True`, no controls): recovers
         `Delta_T` across all eligible genes via Tukey-biweight IRLS + Marchenko-Pastur EIV
         de-attenuation (`mode="cate_unorthogonalized"`), appropriate only when >50% of genes
         are treatment-null.

    Below min_df_perp residual degrees of freedom in [1, design_X], return
    no factors and guard_triggered=True. Set min_df_perp=0 to opt out.
    In sparse mode a directional residual can restrict alignment to the
    modal genes. A weak majority or a large one-sided subtraction can
    veto alignment altogether. Inspect biology_veto and veto_action
    (fold_biology_veto and fold_veto_action for cross-fitting). This
    sensitivity analysis cannot distinguish arbitrary biology from batch.

    When `cross_fitted=True`, valid genes are split into `n_gene_folds` folds (stratified by
    marginal mean abundance when `stratify_by_abundance=True`, or uniform random independent of
    expression values when `stratify_by_abundance=False`) and latent factors `fold_pcs[k]` for
    genes in fold `k` are estimated strictly from the out-of-fold genes `G_{-k}`.
    An orthogonal-Procrustes-aligned consensus factor matrix is returned in `pcs`.
    """
    if not isinstance(cross_fitted, (bool, np.bool_)):
        raise TypeError(f"cross_fitted must be a bool, got {type(cross_fitted).__name__}.")
    cross_fitted = bool(cross_fitted)
    if isinstance(min_var_frac, (bool, np.bool_)) or not np.isfinite(float(min_var_frac)) or not (0.0 <= float(min_var_frac) <= 1.0):
        raise ValueError(f"min_var_frac must be in [0, 1], got {min_var_frac!r}.")
    Y = np.asarray(log_expr, dtype=np.float64)
    X_d = np.asarray(design_X, dtype=np.float64)
    if cross_fitted:
        if X_d.ndim == 0 or X_d.ndim > 2:
            raise ValueError(f"design_X must be a 1D or 2D array, got shape {X_d.shape}.")
        if not np.all(np.isfinite(X_d)):
            raise ValueError("design_X must contain only finite values.")
    if X_d.ndim == 1:
        X_d = X_d[:, None]
    if Y.ndim != 2:
        raise ValueError(f"pca_be_surrogate_factors expects a 2D (G, N) array, got shape {Y.shape}.")
    G_orig, N = Y.shape
    G = G_orig
    if X_d.shape[0] != N:
        raise ValueError(f"design_X rows ({X_d.shape[0]}) must match log_expr columns ({N}).")
    if cross_fitted and contrast is not None:
        c_chk = np.asarray(contrast, dtype=np.float64)
        if (
            c_chk.ndim not in (1, 2)
            or (c_chk.ndim == 1 and c_chk.shape[0] != X_d.shape[1])
            or (c_chk.ndim == 2 and (c_chk.shape[0] == 0 or c_chk.shape[1] != X_d.shape[1]))
            or not np.all(np.isfinite(c_chk))
        ):
            raise ValueError(
                f"contrast must be a finite 1D (F,) or 2D (Q, F) array with F={X_d.shape[1]}, got shape {c_chk.shape}."
            )

    nc_mask: np.ndarray | None = None
    if negative_control_mask is not None:
        from ._identifiers import _validate_bool_mask
        nc_mask = _validate_bool_mask(negative_control_mask, "negative_control_mask", G)
        if not np.any(nc_mask):
            raise ValueError("negative_control_mask must select at least one control gene.")
    finite_rows = np.all(np.isfinite(Y), axis=1)
    if not np.all(finite_rows):
        Y = Y[finite_rows]
        if nc_mask is not None:
            nc_mask = nc_mask[finite_rows]
        G = Y.shape[0]
    mode_label = (
        "negative_control"
        if nc_mask is not None
        else ("cate_unorthogonalized" if unorthogonalize else "orthogonal")
    )

    guard = _df_guard(np.column_stack([np.ones(N), X_d]), min_df_perp)
    # The expected log-normalized expression of low counts still depends on depth.
    X_sel = X_d
    if log_depth is not None:
        depth = np.asarray(log_depth, dtype=float).reshape(N)
        depth = depth - depth.mean()
        X_sel = np.column_stack((X_d, depth, depth**2))
    X_aug = np.column_stack([np.ones(N, dtype=np.float64), _standardized_columns(X_sel)])
    u_all, s_all, _ = np.linalg.svd(X_aug, full_matrices=False)
    tol_all = max(X_aug.shape) * np.finfo(np.float64).eps * (float(s_all[0]) if len(s_all) > 0 else 1.0)
    Q_all = u_all[:, s_all > tol_all]
    df_x = int(Q_all.shape[1])

    k_cap = min(int(max_k), max(0, (N - df_x - 4) // 2))
    if cross_fitted:
        if not isinstance(stratify_by_abundance, (bool, np.bool_)):
            raise TypeError(
                f"stratify_by_abundance must be a bool, got {type(stratify_by_abundance).__name__}."
            )
        if (
            isinstance(n_gene_folds, (bool, np.bool_))
            or not isinstance(n_gene_folds, (int, np.integer))
            or int(n_gene_folds) < 2
        ):
            raise ValueError(f"n_gene_folds must be an integer >= 2, got {n_gene_folds!r}.")
        K_folds = int(n_gene_folds)
        gene_fold_ids = np.full(G_orig, -1, dtype=np.int64)
        valid_folds = (
            _stratified_gene_folds(
                Y, K_folds, int(seed), nc_mask=nc_mask, stratify_by_abundance=bool(stratify_by_abundance)
            )
            if G > 0
            else np.zeros(0, dtype=np.int64)
        )
        gene_fold_ids[finite_rows] = valid_folds

        if guard["guard_triggered"] or G < max(2 * K_folds, 20) or k_cap <= 0:
            empty_pcs = np.zeros((N, 0), dtype=np.float64)
            return {
                "k_selected": 0,
                **guard,
                "k_be_raw": 0,
                "mode": mode_label,
                "pcs": empty_pcs,
                "pcs_orthogonal": empty_pcs,
                "pve": np.zeros(0, dtype=np.float64),
                "p_be": np.zeros(0, dtype=np.float64),
                "cross_fitted": True,
                "n_gene_folds": K_folds,
                "gene_fold_ids": gene_fold_ids,
                "fold_pcs": [np.zeros((N, 0), dtype=np.float64) for _ in range(K_folds)],
                "fold_k_selected": [0] * K_folds,
                "fold_modes": [mode_label] * K_folds,
            }

        fold_results: list[dict[str, object]] = []
        fold_pcs: list[np.ndarray] = []
        fold_pcs_orth: list[np.ndarray] = []
        fold_k_selected: list[int] = []
        fold_k_be_raw: list[int] = []
        fold_modes: list[str] = []
        for k in range(K_folds):
            oof_mask = valid_folds != k
            nc_oof = nc_mask[oof_mask] if nc_mask is not None else None
            try:
                res_k = pca_be_surrogate_factors(
                    Y[oof_mask],
                    design_X=X_d,
                    contrast=contrast,
                    max_k=max_k,
                    n_perm=n_perm,
                    alpha=alpha,
                    vif_max=vif_max,
                    seed=int(seed) + 1009 * (k + 1),
                    log_depth=log_depth,
                    negative_control_mask=nc_oof,
                    unorthogonalize=unorthogonalize,
                    min_var_frac=min_var_frac,
                    cross_fitted=False,
                    min_df_perp=min_df_perp,
                )
            except ValueError as exc:
                if nc_oof is not None:
                    raise ValueError(
                        f"Cross-fitted fold {k}/{K_folds} (n_oof_controls={int(np.sum(nc_oof))}) failed: {exc}"
                    ) from exc
                raise
            fold_results.append(res_k)
            pcs_k = np.asarray(res_k["pcs"], dtype=np.float64)
            fold_pcs.append(pcs_k)
            fold_pcs_orth.append(np.asarray(res_k.get("pcs_orthogonal", pcs_k), dtype=np.float64))
            fold_k_selected.append(int(res_k["k_selected"]))
            fold_k_be_raw.append(int(res_k["k_be_raw"]))
            fold_modes.append(str(res_k["mode"]))

        all_orth = all(m == "orthogonal" for m in fold_modes)
        pcs_consensus = _procrustes_align_folds(fold_pcs, Q_all, orthogonal_mode=all_orth)
        pcs_orth_consensus = _procrustes_align_folds(fold_pcs_orth, Q_all, orthogonal_mode=True)

        pve_lens = [len(np.asarray(r["pve"])) for r in fold_results]
        min_pve_len = min(pve_lens) if pve_lens else 0
        if min_pve_len > 0:
            pve_avg = np.mean([np.asarray(r["pve"], dtype=np.float64)[:min_pve_len] for r in fold_results], axis=0)
            p_be_avg = np.mean([np.asarray(r["p_be"], dtype=np.float64)[:min_pve_len] for r in fold_results], axis=0)
        else:
            pve_avg = np.zeros(0, dtype=np.float64)
            p_be_avg = np.zeros(0, dtype=np.float64)

        out_cf: dict[str, object] = {
            "k_selected": int(pcs_consensus.shape[1]),
            **guard,
            "k_be_raw": int(min(fold_k_be_raw)) if fold_k_be_raw else 0,
            "mode": mode_label if not all_orth else "orthogonal",
            "pcs": pcs_consensus,
            "pcs_orthogonal": pcs_orth_consensus,
            "pve": pve_avg,
            "p_be": p_be_avg,
            "cross_fitted": True,
            "n_gene_folds": K_folds,
            "gene_fold_ids": gene_fold_ids,
            "fold_pcs": fold_pcs,
            "fold_k_selected": fold_k_selected,
            "fold_modes": fold_modes,
            "fold_V_alpha": [r.get("V_alpha") for r in fold_results],
            "fold_veto_action": [r.get("veto_action", "none") for r in fold_results],
            "fold_modal_frac": [r.get("modal_frac") for r in fold_results],
            "fold_biology_veto": [r.get("biology_veto", False) for r in fold_results],
            "biology_veto": any(r.get("biology_veto", False) for r in fold_results),
        }
        if nc_mask is not None:
            out_cf["n_negative_controls"] = int(np.sum(nc_mask))
        return out_cf

    if guard["guard_triggered"] or G == 0 or k_cap <= 0:
        return {
            "k_selected": 0,
            **guard,
            "k_be_raw": 0,
            "mode": mode_label,
            "pcs": np.zeros((N, 0), dtype=np.float64),
            "pve": np.zeros(0, dtype=np.float64),
            "p_be": np.zeros(0, dtype=np.float64),
        }

    be = pca_buja_eyuboglu(Y, max_k=k_cap, n_perm=n_perm, alpha=alpha, seed=seed, design_X=X_sel, min_df_perp=0)
    k_be_orig = int(be["k_selected"])
    k_sel = k_be_orig
    if k_sel <= 0:
        return {
            "k_selected": 0,
            **guard,
            "k_be_raw": 0,
            "mode": mode_label,
            "pcs": np.zeros((N, 0), dtype=np.float64),
            "pve": be["pve"],
            "p_be": be["p_be"],
        }

    peak = np.max(abs(Y))
    Y = Y / peak if peak else Y
    Y_res = Y - (Y @ Q_all) @ Q_all.T
    sd_res = np.std(Y_res, axis=1, keepdims=True)
    row_rms = np.sqrt(np.mean(Y * Y, axis=1, keepdims=True))
    keep_g = sd_res[:, 0] > np.maximum(1e-12 * sd_res.max(initial=0.), 1e-10 * row_rms[:, 0])
    Gk = int(np.sum(keep_g))

    # Rescue genuine latent spikes shadowed when top factors absorb >50% of total variance
    # (cf. Dobriban & Owen 2019; Ahn & Horenstein 2013): bound active rank by min(N - df_x, Gk - 1)
    pve_be = be["pve"]
    p_be_arr = be["p_be"]
    d_eff = min(N - df_x, max(Gk - 1, 1))
    while (
        0 < k_sel < min(len(pve_be), d_eff - 2)
        and float(np.sum(pve_be[:k_sel])) > 0.50
        and float(p_be_arr[k_sel]) < 0.50
    ):
        rem_mean = max(1.0 - float(np.sum(pve_be[: k_sel + 1])), 0.0) / float(d_eff - k_sel - 1)
        if float(pve_be[k_sel]) > 3.5 * max(rem_mean, 1e-12):
            k_sel += 1
        else:
            break

    # Variance-explained floor: drop statistically significant micro-PCs (e.g. <2% residual
    # variance in large cohorts) that inflate design rank without capturing major batch structure.
    if min_var_frac > 0.0 and k_sel > 0 and len(pve_be) > 0:
        n_check = min(k_sel, len(pve_be))
        k_sel = int(np.sum(pve_be[:n_check] >= float(min_var_frac) - 1e-12))
        if k_sel <= 0:
            return {
                "k_selected": 0,
                **guard,
                "k_be_raw": k_be_orig,
                "mode": mode_label,
                "pcs": np.zeros((N, 0), dtype=np.float64),
                "pve": be["pve"],
                "p_be": be["p_be"],
            }

    if Gk < max(20, 2 * k_sel):
        return {
            "k_selected": 0,
            **guard,
            "k_be_raw": k_be_orig,
            "mode": mode_label,
            "pcs": np.zeros((N, 0), dtype=np.float64),
            "pve": be["pve"],
            "p_be": be["p_be"],
        }

    Yres_s = Y_res[keep_g] / sd_res[keep_g]
    Yc_s = (Y[keep_g] - np.mean(Y[keep_g], axis=1, keepdims=True)) / sd_res[keep_g]

    if k_sel <= be["pcs"].shape[1]:
        Z_perp = be["pcs"][:, :k_sel]
    else:
        _, _, vt_z = randomized_svd(Yres_s, k_sel, rng=seed + 20000)
        Z_perp = vt_z.T
        Z_perp = Z_perp - Q_all @ (Q_all.T @ Z_perp)
        Z_perp, _ = np.linalg.qr(Z_perp, mode="reduced")

    # Default orthogonal mode: never project unidentifiable treatment-aligned shifts into W.
    # In large cohorts (N >= 80), also exclude single-sample outlier-spike PCs where one sample
    # carries >35% of the PC's squared norm (>28x uniform leverage); Huber loss & sample weights
    # handle single-sample outliers without inflating small-arm leverage.
    if nc_mask is None and not unorthogonalize:
        if N >= 80 and Z_perp.shape[1] > 0:
            non_spike = np.max(Z_perp * Z_perp, axis=0) <= 0.35
            if not np.all(non_spike):
                Z_perp = Z_perp[:, non_spike]
                k_sel = int(Z_perp.shape[1])
        return {
            "k_selected": k_sel,
            **guard,
            "k_be_raw": k_be_orig,
            "mode": "orthogonal",
            "pcs": Z_perp,
            "pcs_orthogonal": Z_perp,
            "pve": be["pve"],
            "p_be": be["p_be"],
        }

    # Orthonormal basis Q_xc of centered non-constant columns of X_d
    Xc_only = _standardized_columns(X_d)
    non_const = np.flatnonzero(np.any(Xc_only != 0, axis=0))
    if not len(non_const):
        return {
            "k_selected": k_sel,
            **guard,
            "k_be_raw": k_be_orig,
            "mode": "orthogonal",
            "pcs": Z_perp,
            "pcs_orthogonal": Z_perp,
            "pve": be["pve"],
            "p_be": be["p_be"],
        }

    # Filter explicit contrast (1-D or 2-D) upfront to nonzero, estimable rows against
    # equilibrated X_d so BOTH Q_xc (negative-control alignment) and the VIF gate column
    # union c_nz are strictly invariant to contrast row order and immune to non-estimable rows.
    c_est = np.zeros((0, X_d.shape[1]), dtype=np.float64)
    c_eq_est = np.zeros((0, X_d.shape[1]), dtype=np.float64)
    u_d: np.ndarray | None = None
    s_d: np.ndarray | None = None
    vt_d: np.ndarray | None = None
    keep_d: np.ndarray | None = None
    if contrast is not None:
        c_raw = np.asarray(contrast, dtype=np.float64)
        if c_raw.ndim == 1:
            c_mat = c_raw.reshape(1, -1)
        elif c_raw.ndim == 2:
            c_mat = c_raw
        else:
            c_mat = np.zeros((0, 0), dtype=np.float64)
        if c_mat.shape[0] > 0 and c_mat.shape[1] >= X_d.shape[1]:
            c_sub = c_mat[:, : X_d.shape[1]]
            finite_c = np.all(np.isfinite(c_sub), axis=1)
            c_sub_safe = np.where(np.isfinite(c_sub), c_sub, 0.0)
            r_max = np.max(np.abs(c_sub_safe), axis=1)
            nz_c = finite_c & (r_max > 0.0)
            c_sub = c_sub_safe[nz_c] / r_max[nz_c, None]
            if c_sub.shape[0] > 0:
                col_norm = np.linalg.norm(X_d, axis=0)
                nz_col = col_norm > 0.0
                if np.any(nz_col):
                    zero_col_ok = (
                        ~np.any(c_sub[:, ~nz_col] != 0.0, axis=1)
                        if np.any(~nz_col)
                        else np.ones(c_sub.shape[0], dtype=bool)
                    )
                    c_cand = c_sub[zero_col_ok]
                    if c_cand.shape[0] > 0:
                        col_sc = np.where(nz_col, col_norm, 1.0)
                        X_eq = X_d / col_sc[None, :]
                        c_eq = c_cand / col_sc[None, :]
                        u_d, s_d, vt_d = np.linalg.svd(X_eq, full_matrices=False)
                        s0 = float(s_d[0]) if len(s_d) > 0 else 0.0
                        if np.isfinite(s0) and s0 > 0.0:
                            tol_d = max(X_eq.shape) * np.finfo(np.float64).eps * s0
                            keep_d = s_d > tol_d
                            if np.any(keep_d):
                                vt_k = vt_d[keep_d]
                                c_eq_fin = np.all(np.isfinite(c_eq), axis=1)
                                c_eq_safe = np.where(np.isfinite(c_eq), c_eq, 0.0)
                                eq_scale = np.max(np.abs(c_eq_safe), axis=1)
                                c_eq_unit = c_eq_safe / np.where(eq_scale > 0.0, eq_scale, 1.0)[:, None]
                                c_eq_norm = np.linalg.norm(c_eq_unit, axis=1)
                                c_proj = (c_eq_unit @ vt_k.T) @ vt_k
                                resid_norm = np.linalg.norm(c_eq_unit - c_proj, axis=1)
                                est_mask = (
                                    c_eq_fin
                                    & (eq_scale > 0.0)
                                    & (c_eq_norm > 0.0)
                                    & np.isfinite(c_eq_norm)
                                    & (resid_norm <= 1e-8 * c_eq_norm)
                                )
                                c_est = c_cand[est_mask]
                                c_eq_est = c_eq_unit[est_mask]

    # With an explicit contrast (1-D or 2-D multi-contrast),
    # align strictly along the Frisch-Waugh tested contrast subspace (orthogonal to intercept & nuisance covariates)
    # so nuisance-covariate effects on controls never corrupt the contrast alignment.
    Q_xc = np.zeros((N, 0), dtype=np.float64)
    if (
        c_eq_est.shape[0] > 0
        and u_d is not None
        and s_d is not None
        and vt_d is not None
        and keep_d is not None
        and np.any(keep_d)
    ):
        q_cols = u_d[:, keep_d] @ ((vt_d[keep_d] @ c_eq_est.T) / s_d[keep_d, None])
        q_cols = q_cols - np.mean(q_cols, axis=0, keepdims=True)
        if q_cols.shape[1] == 1:
            nq = float(np.linalg.norm(q_cols[:, 0]))
            if nq > 1e-12:
                Q_xc = (q_cols[:, 0] / nq)[:, None]
        else:
            col_nrm = np.linalg.norm(q_cols, axis=0)
            keep_q = col_nrm > 1e-12
            if np.any(keep_q):
                q_eq = q_cols[:, keep_q] / col_nrm[None, keep_q]
                u_q, s_q, _ = np.linalg.svd(q_eq, full_matrices=False)
                tol_q = max(q_eq.shape) * np.finfo(np.float64).eps * float(s_q[0])
                Q_xc = u_q[:, s_q > max(tol_q, 1e-12)]
    if Q_xc.shape[1] == 0:
        u_xc, s_xc, _ = np.linalg.svd(Xc_only[:, non_const], full_matrices=False)
        tol_xc = max(Xc_only.shape) * np.finfo(np.float64).eps * (float(s_xc[0]) if len(s_xc) > 0 else 1.0)
        Q_xc = u_xc[:, s_xc > tol_xc]  # (N, F_c)
    if Q_xc.shape[1] == 0:
        return {
            "k_selected": k_sel,
            **guard,
            "k_be_raw": k_be_orig,
            "mode": "orthogonal",
            "pcs": Z_perp,
            "pcs_orthogonal": Z_perp,
            "pve": be["pve"],
            "p_be": be["p_be"],
        }

    # Exact residual eigenvalues & residual noise floor for EIV de-attenuation
    Gamma_hat = Yres_s @ Z_perp  # (Gk, k_sel)
    lam_k = np.sum(Gamma_hat * Gamma_hat, axis=0) / float(Gk)
    rem_df = max(N - df_x - k_sel, 1)

    # Project unresidualized expression onto Q_xc via prespecified negative controls or explicit sparse-effect CATE IRLS
    B_Q = Yc_s @ Q_xc  # (Gk, F_c)
    if nc_mask is not None:
        ctrl_kept = nc_mask[keep_g]
        n_ctrl = int(np.sum(ctrl_kept))
        min_ctrl = max(20, 2 * k_sel)
        if n_ctrl < min_ctrl:
            raise ValueError(
                f"negative_control_mask has only {n_ctrl} variable control genes after filtering "
                f"(need at least {min_ctrl} for k={k_sel} latent factors)."
            )
        G_fit = Gamma_hat[ctrl_kept]
        B_fit = B_Q[ctrl_kept]
        sv_c = np.linalg.svd(G_fit, compute_uv=False)
        lam_min_global = float(np.min(lam_k)) if len(lam_k) > 0 else 0.0
        if (
            len(sv_c) < k_sel
            or not (sv_c[0] > 0.0)
            or (sv_c[-1] / sv_c[0]) <= 1e-6
            or (sv_c[-1] / np.sqrt(float(n_ctrl))) <= 1e-3 * np.sqrt(max(lam_min_global, 1e-12))
        ):
            raise ValueError(
                f"negative_control_mask loadings are ill-conditioned or near-orthogonal for k={k_sel} latent factors; "
                "supply controls spanning all factors or reduce max_k."
            )
        # Control-specific EIV noise floor so noisy non-controls never inflate control de-attenuation
        lam_k_c = np.sum(G_fit * G_fit, axis=0) / float(n_ctrl)
        total_res_c = float(np.sum(Yres_s[ctrl_kept] * Yres_s[ctrl_kept])) / float(n_ctrl)
        sig2_e_c = max((total_res_c - float(np.sum(lam_k_c))) / float(rem_df), 0.0)
        deatten = lam_k_c / np.maximum(lam_k_c - sig2_e_c, 0.25 * np.maximum(lam_k_c, 1e-12))
    else:
        n_ctrl = 0
        G_fit = Gamma_hat
        B_fit = B_Q
        total_res_var = float(np.sum(Yres_s * Yres_s)) / float(Gk)
        sig2_e = max((total_res_var - float(np.sum(lam_k))) / float(rem_df), 0.0)
        deatten = lam_k / np.maximum(lam_k - sig2_e, 0.25 * np.maximum(lam_k, 1e-12))

    Delta_T = np.linalg.solve(G_fit.T @ G_fit + 1e-8 * np.eye(k_sel), G_fit.T @ B_fit)
    for _ in range(8):
        resid_q = B_fit - G_fit @ Delta_T
        med_q = np.median(resid_q, axis=0, keepdims=True)
        mad_q = np.maximum(1.4826 * np.median(np.abs(resid_q - med_q), axis=0, keepdims=True), 1e-6)
        u_max = np.max(np.abs(resid_q - med_q) / (3.5 * mad_q), axis=1)
        w_g = np.where(u_max < 1.0, (1.0 - u_max * u_max) ** 2, 0.0)
        if int(np.sum(w_g > 0.1)) < max(20, 2 * k_sel):
            w_g = 1.0 / (1.0 + u_max * u_max)
        Gw = G_fit * w_g[:, None]
        Delta_T = np.linalg.solve(Gw.T @ G_fit + 1e-8 * np.eye(k_sel), Gw.T @ B_fit)

    # Each B column is in unit-length sample coordinates and each gene
    # is in residual SD units. Allow for loading noise in the modal check.
    aligned = Delta_T * deatten[:, None]
    residual = B_Q - Gamma_hat @ aligned
    noise = np.sqrt(1 + np.sum(aligned**2, axis=0))
    z = residual / noise
    modal = np.abs(z) <= 2.5
    modal_frac = float(np.min(modal.mean(axis=0)))
    imbalance = np.abs((z > 2.5).mean(axis=0) - (z < -2.5).mean(axis=0))
    # Also check the removed component itself: an aligned one-sided
    # programme could otherwise look perfectly null after subtraction.
    removed = Gamma_hat @ aligned
    directional = np.abs((removed > 2.5).mean(axis=0) - (removed < -2.5).mean(axis=0))
    hard_veto = nc_mask is None and (modal_frac < .55 or np.any(directional > .15))
    # A strong *remaining* one-way programme is evidence against using
    # all genes for alignment, not against the existence of a batch.
    # Veto non-modal genes and refit with a free common origin. If the
    # surviving genes cannot support the fit, veto the entire subtraction.
    restrict = nc_mask is None and np.any(imbalance > .10)
    if restrict and not hard_veto:
        core = modal.all(axis=1)
        hard_veto = core.sum() < max(20, .55 * Gk) or np.linalg.matrix_rank(G_fit[core]) < k_sel
        if not hard_veto:
            G_fit, B_fit = G_fit[core], B_fit[core]
            G_fit = G_fit - G_fit.mean(axis=0)
            B_fit = B_fit - B_fit.mean(axis=0)
            Gw = G_fit
            Delta_T = np.linalg.lstsq(G_fit, B_fit, rcond=None)[0]
            aligned = Delta_T * deatten[:, None]
    if hard_veto:
        return dict(guard, k_selected=k_sel, k_be_raw=k_be_orig, mode="orthogonal",
                    pcs=Z_perp, pcs_orthogonal=Z_perp, pve=be["pve"], p_be=be["p_be"],
                    biology_veto=True, veto_action="orthogonal", modal_frac=modal_frac)

    W_full = Z_perp + Q_xc @ aligned.T
    W_full = W_full - np.mean(W_full, axis=0, keepdims=True)
    norms = np.linalg.norm(W_full, axis=0)

    # Standardize non-constant columns of X_d for unit-invariant conditioning & VIF evaluation
    X_d_gate = Xc_only.copy()
    constant = np.ptp(X_d, axis=0) == 0
    X_d_gate[:, constant] = np.sign(X_d[0, constant])
    base_gate = confounding_preflight_gate(X_d_gate, vif_warn=vif_max)
    base_clean = not bool(base_gate["collinearity_warning"])
    c_nz = (
        np.flatnonzero(np.any(c_est != 0.0, axis=0))
        if c_est.shape[0] > 0
        else np.array([], dtype=np.int64)
    )

    selected = []
    kept_cols: list[np.ndarray] = []
    kept_gate_cols: list[np.ndarray] = []
    for j in range(k_sel):
        if norms[j] <= 1e-10:
            continue
        cand = W_full[:, j] / norms[j]
        sd_c = max(float(np.std(cand)), 1e-12)
        cand_gate = (cand - float(np.mean(cand))) / sd_c
        X_try = np.column_stack([X_d_gate] + kept_gate_cols + [cand_gate])
        gate_try = confounding_preflight_gate(X_try, vif_warn=vif_max)
        if base_clean:
            if not bool(gate_try["collinearity_warning"]):
                selected.append(j)
                kept_cols.append(cand)
                kept_gate_cols.append(cand_gate)
        else:
            vifs_try = gate_try["vifs"]
            cand_vif = float(vifs_try.get(f"x{X_try.shape[1] - 1}", 1.0))
            ok_c = cand_vif <= vif_max
            for m_idx in c_nz:
                if float(vifs_try.get(f"x{int(m_idx)}", 1.0)) > max(
                    vif_max, float(base_gate["vifs"].get(f"x{int(m_idx)}", 1.0)) * 1.25
                ):
                    ok_c = False
                    break
            if ok_c:
                selected.append(j)
                kept_cols.append(cand)
                kept_gate_cols.append(cand_gate)

    W_out = np.column_stack(kept_cols) if kept_cols else np.zeros((N, 0), dtype=np.float64)
    out_dict: dict[str, object] = {
        "k_selected": int(W_out.shape[1]),
        **guard,
        "k_be_raw": k_be_orig,
        "mode": mode_label,
        "pcs": W_out,
        "pcs_orthogonal": Z_perp,
        "pve": be["pve"],
        "p_be": be["p_be"],
    }
    out_dict.update(biology_veto=bool(restrict), modal_frac=modal_frac,
                    veto_action="modal_only" if restrict else "none")
    if selected and contrast is not None and np.ndim(contrast) == 1 and c_est.size:
        # HC1 sandwich of the training-fold IRLS scores, conditional on the
        # selected subspace, final robust weights and EIV multipliers.
        dual = _contrast_dual(X_d, contrast)
        errors = (B_fit - G_fit @ Delta_T) @ (Q_xc.T @ dual)
        bread = np.linalg.inv(Gw.T @ G_fit + 1e-8 * np.eye(k_sel))
        influence = ((Gw * errors[:, None]) @ bread) * (deatten / norms)
        influence = influence[:, selected]
        m = len(influence)
        out_dict["V_alpha"] = influence.T @ influence * (m / (m - k_sel))
    if nc_mask is not None:
        out_dict["n_negative_controls"] = n_ctrl
    return out_dict


def _contrast_dual(X, contrast):
    scale = np.max(np.abs(X), axis=0)
    scale = np.where(scale, scale, 1.)
    return np.linalg.lstsq((X / scale).T, np.asarray(contrast) / scale, rcond=None)[0]


def joint_factor_variance(X, contrast, W, gamma, V_alpha, weights):
    """Variance of delta - gamma @ alpha in the units of the linear predictor.

    W = X A + Z with X.T Z = 0, alpha = contrast @ A. Supply G x k
    coefficients from a joint [X,W] fit, k x k covariance of the estimated
    alpha in those same factor coordinates and positive G x N likelihood
    information weights. Applicable to PCA and RUV factors. For example,
    Gaussian log-expression uses inverse residual variances. This is the
    independent training/test product variance conditional on Z and weights.
    It does not account for subspace selection or reuse of test genes.
    """
    X, contrast, W, gamma, V_alpha, weights = (
        np.asarray(a, float) for a in (X, contrast, W, gamma, V_alpha, weights)
    )
    n, k = W.shape
    if (X.ndim != 2 or len(X) != n or contrast.shape != (X.shape[1],)
            or gamma.shape != (len(weights), k) or weights.shape != (len(gamma), n)
            or V_alpha.shape != (k, k) or not k or not np.all(weights > 0)
            or not all(np.isfinite(a).all() for a in (X, contrast, W, gamma, V_alpha, weights))):
        raise ValueError("Incompatible or non-finite joint Fisher inputs")
    # Check PSD in correlation units so scaling cannot hide negative variance.
    diagonal = np.diag(V_alpha)
    sd = np.sqrt(np.where(diagonal > 0., diagonal, 1.))
    corr = V_alpha / np.outer(sd, sd)
    if (np.any(diagonal < 0.) or np.any(V_alpha[diagonal == 0.] != 0.)
            or not np.allclose(corr, corr.T, rtol=1e-12, atol=1e-14)
            or np.linalg.eigvalsh(corr).min() < -1e-12):
        raise ValueError("V_alpha must be a positive semidefinite covariance")
    scale = np.max(abs(X), axis=0)
    scale = np.where(scale, scale, 1.)
    Xeq = X / scale
    dual = _contrast_dual(X, contrast)
    if np.linalg.norm(Xeq.T @ dual - contrast / scale) > 1e-10 * np.linalg.norm(contrast / scale):
        raise ValueError("Non-estimable contrast")
    u, d, _ = np.linalg.svd(Xeq, full_matrices=False)
    q = u[:, d > d[0] * max(X.shape) * np.finfo(float).eps]
    w_norm = np.linalg.norm(W, axis=0)
    if (np.any(w_norm == 0)
            or np.linalg.matrix_rank(np.column_stack([q, W / w_norm])) < q.shape[1] + k):
        raise ValueError("Factors must add independent columns to the design")
    Z = W - q @ (q.T @ W)
    norms = np.linalg.norm(Z, axis=0)
    if np.any(norms <= 1e-12 * np.linalg.norm(W, axis=0)) or np.linalg.matrix_rank(Z / norms) < k:
        raise ValueError("Factors must add independent columns to the design")
    design = np.column_stack([q, Z / norms])
    alpha = (dual @ W) / norms
    va = V_alpha / np.outer(norms, norms)
    c = dual @ q
    out = np.empty(len(weights))
    for start in range(0, len(out), 256):
        sl = slice(start, start + 256)
        fisher = design.T @ (weights[sl, :, None] * design)
        cov = np.linalg.inv(fisher)
        vg = cov[:, -k:, -k:]
        cross = c @ cov[:, :-k, -k:]
        g = gamma[sl] * norms
        out[sl] = (c @ cov[:, :-k, :-k] @ c - 2 * (cross @ alpha)
                   + alpha @ vg @ alpha + np.sum((g @ va) * g, axis=1)
                   + np.einsum("ij,gji->g", va, vg))
    if not np.all(np.isfinite(out) & (out >= 0)):
        raise ValueError("Unstable joint information or invalid covariance")
    return out


def _adjust_joint_fit(fit, counts, X, contrast, W, va):
    """Preserve robust/cluster floors, including the profile-null scale."""
    from ._special import t_sf_two_sided
    mask = fit["testable"] & ~fit["is_separated"]
    if not mask.any():
        return
    mu, phi = fit["mu"][mask], fit["phi_mat"][mask]
    expected = fit["sample_weights"] * mu / (1 + phi * mu)
    # Negative Jacobian of the NB log-link score, with dispersion fixed.
    observed = expected * (1 + phi * counts[mask]) / (1 + phi * mu)
    gamma = fit["beta"][mask, X.shape[1]:]
    args = X, contrast, W, gamma
    zero = np.zeros_like(va)
    conditional = joint_factor_variance(*args, zero, expected)
    joint = joint_factor_variance(*args, va, expected)
    curvature = joint_factor_variance(*args, va, observed)
    # Existing sandwich already fits [X,W], hence already contains the
    # conditional loading and cross terms. Add only the independent part.
    extra = np.maximum(joint - conditional, 0.) / np.log(2.)**2
    floor = np.maximum(joint, curvature) / np.log(2.)**2
    for key in ("se_log2", "se_model_log2"):
        fit[key][mask] = np.sqrt(np.maximum(fit[key][mask]**2 + extra, floor))
    lfc, t = fit["lfc_log2"][mask], fit["t_stat"][mask]
    se = np.divide(lfc, t, out=np.zeros_like(t), where=t != 0)
    t_new = np.where(t == 0, 0., lfc / np.sqrt(np.maximum(se**2 + extra, floor)))
    fit["t_stat"][mask] = t_new
    fit["p_raw"][mask] = t_sf_two_sided(t_new, fit["df_eff"][mask])


def ruv_iii_prps_factors(
    log_expr: np.ndarray,
    bio_strata: np.ndarray,
    batch_strata: np.ndarray,
    neg_ctrl_mask: np.ndarray,
    k: int = 3,
    min_per_cell: int = 3,
    seed: int = 42,
    min_df_perp: int = 20,
    *,
    design_X: np.ndarray | None = None,
    contrast: np.ndarray | None = None,
) -> dict[str, object]:
    """Automated RUV-III-PRPS unwanted-variation factor estimator (Molania et al. 2022, PMC9849124).

    Builds pseudo-samples within homogeneous (bio_stratum, batch_stratum) cells,
    treats pseudo-samples of the same biological stratum across batches as pseudo-replicates,
    and estimates unwanted variation factors W (N x k) via negative control genes.
    Returns W and adjusted log expression. Supply design_X (including an
    intercept) and contrast for a Gaussian [X,W] contrast with joint SE
    for non-controls. This conditions on the PRPS loadings and estimates
    alignment uncertainty across negative controls. With no explicit design
    the guard uses biological stratum indicators. Set min_df_perp=0 to opt out.
    """
    Y = np.asarray(log_expr, dtype=np.float64).T  # (N, G) to match Molania notation
    N, G = Y.shape
    from ._identifiers import _validate_bool_mask
    neg_idx = np.flatnonzero(_validate_bool_mask(neg_ctrl_mask, "neg_ctrl_mask", G))
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or k < 0:
        raise ValueError("k must be a non-negative integer")
    if len(neg_idx) < max(k + 2, 10):
        raise ValueError("Need at least max(k+2, 10) negative control genes for RUV-III-PRPS.")

    from quickmaffs._identifiers import factor_ids

    _, bio_strata = factor_ids(bio_strata, "bio_strata")
    _, batch_strata = factor_ids(batch_strata, "batch_strata")

    if len(bio_strata) != N or len(batch_strata) != N:
        raise ValueError("Strata must have one entry per sample")
    if (design_X is None) != (contrast is None):
        raise ValueError("Supply design_X and contrast together")
    if design_X is None:
        guard = _guard_status(N - len(np.unique(bio_strata)), min_df_perp)
    else:
        design_X = np.asarray(design_X, float)
        if design_X.ndim != 2 or len(design_X) != N or np.shape(contrast) != (design_X.shape[1],):
            raise ValueError("Invalid RUV design or contrast dimensions")
        guard = _df_guard(design_X, min_df_perp)
    controls = Y[:, neg_idx]
    if not np.isfinite(controls).all():
        raise ValueError("Non-finite negative control expression")
    controls = controls - controls.min(axis=0)
    controls -= controls.mean(axis=0)
    if np.linalg.matrix_rank(controls) < min(k + 1, N - 1):
        raise ValueError("Constant or collinear negative controls cannot support RUV")
    if guard["guard_triggered"] or k == 0:
        return dict(guard, W=np.zeros((N, 0)), Y_adj=log_expr.copy(), n_pseudo=np.array([0]))

    # Construct PRPS pseudo-samples
    pseudo_rows = []
    pseudo_bio = []
    for b_val in np.unique(bio_strata):
        # Find batches containing >= min_per_cell samples of biological stratum b_val
        b_batches = []
        for t_val in np.unique(batch_strata):
            idx = np.where((bio_strata == b_val) & (batch_strata == t_val))[0]
            if len(idx) >= min_per_cell:
                b_batches.append(idx)
        if len(b_batches) >= 2:
            for idx in b_batches:
                pseudo_rows.append(np.mean(Y[idx], axis=0))
                pseudo_bio.append(b_val)

    if len(pseudo_rows) < k + 2:
        # Fallback: no valid PRPS across batches -> return empty factors
        return dict(guard, W=np.zeros((N, 0)), Y_adj=log_expr.copy(),
                    n_pseudo=np.array([len(pseudo_rows)]), rank_insufficient=True)

    Yp = np.vstack(pseudo_rows)  # (Mp, G)
    pseudo_bio = np.asarray(pseudo_bio)

    # Residualize each pseudo-sample against its biological stratum mean: R_M Y_p
    R_Yp = np.empty_like(Yp)
    for b_val in np.unique(pseudo_bio):
        m = pseudo_bio == b_val
        R_Yp[m] = Yp[m] - np.mean(Yp[m], axis=0, keepdims=True)

    # Spectral decomposition of R_M Y_p -> top k right singular vectors alpha_hat (k x G)
    unit = np.max(abs(R_Yp), initial=0.) or 1.
    _, s, vt = randomized_svd(R_Yp / unit, k=k, n_oversamples=12, n_iter=2, rng=np.random.default_rng(seed))
    k_use = int(min(k, len(s), np.sum(s > s.max(initial=0.) * np.finfo(float).eps * max(R_Yp.shape))))
    if k_use == 0:
        return dict(guard, W=np.zeros((N, 0)), Y_adj=log_expr.copy(),
                    n_pseudo=np.array([len(pseudo_rows)]), rank_insufficient=True)

    alpha_hat = (s[:k_use, None] * vt[:k_use, :])  # (k_use, G)
    alpha_c = alpha_hat[:, neg_idx]                # (k_use, nc)

    singular = np.linalg.svd(alpha_c, compute_uv=False)
    if singular[-1] <= max(singular[0] * 1e-10, s[0] * max(R_Yp.shape) * np.finfo(float).eps):
        raise ValueError("Collinear negative control loadings in pseudo-replicates")

    # Regress centered negative controls (I - P_1) Y_c on alpha_c^T -> W_hat (N x k_use)
    Yc = Y[:, neg_idx]
    Yc_cent = Yc - np.mean(Yc, axis=0, keepdims=True)
    # W_hat = Yc_cent @ alpha_c^T @ (alpha_c @ alpha_c^T)^{-1}
    W_hat = np.linalg.lstsq(alpha_c.T, (Yc_cent / unit).T, rcond=None)[0].T
    alpha_hat *= unit
    Y_adj = (Y - W_hat @ alpha_hat).T  # back to (G, N)

    if np.linalg.matrix_rank(W_hat) < k_use:
        raise ValueError("Negative controls yield rank-deficient factors")
    if design_X is not None:
        dual = _contrast_dual(design_X, contrast)
        loading = alpha_hat[:, neg_idx]
        scores = dual @ (Yc_cent - W_hat @ loading)
        influence = np.linalg.pinv(loading) * scores[:, None]
        va = influence.T @ influence * len(scores) / (len(scores) - k_use)
        D = np.column_stack([design_X, W_hat])
        scales = np.linalg.norm(D, axis=0)
        scales = np.where(scales, scales, 1.)
        coef, _, rank, _ = np.linalg.lstsq(D / scales, Y, rcond=None)
        if rank == N:
            raise ValueError("No residual degrees of freedom for RUV contrast")
        coef /= scales[:, None]
        sigma2 = np.sum((Y - D @ coef)**2, axis=0) / (N - rank)
        eligible = np.isfinite(sigma2) & (sigma2 > 0)
        eligible[neg_idx] = False
        se = np.full(G, np.nan)
        weights = np.broadcast_to(1 / sigma2[eligible, None], (eligible.sum(), N))
        se[eligible] = np.sqrt(joint_factor_variance(
            design_X, contrast, W_hat, coef[-k_use:, eligible].T, va, weights
        ))
        guard.update(V_alpha=va, contrast_estimate=contrast @ coef[:-k_use], contrast_se=se)
    return {
        **guard,
        "W": W_hat,
        "alpha": alpha_hat,
        "Y_adj": Y_adj,
        "n_pseudo": np.array([len(pseudo_rows)], dtype=np.int64),
    }


def run_de_cross_fitted_pcabe(
    counts: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    n_gene_folds: int = 2,
    seed: int = 0,
    **run_de_kwargs,
) -> dict[str, object]:
    """Run differential expression with strictly out-of-fold gene-split cross-fitted PCA-BE.

    Set joint_fisher=True with unorthogonalize=True or negative_control_mask
    for joint NB information and training-fold alignment variance. The
    orthogonal model fixes alpha at zero. No hidden batch effect aligned
    with treatment can be identified without an assumption or controls.
    min_df_perp=20 disables factors on small designs (zero disables the guard).

    Splits valid genes into `n_gene_folds` abundance-stratified folds, estimates latent
    sample factors `Z^{(-k)}` for each fold `k` strictly from the out-of-fold genes `G_{-k}`,
    fits each gene fold `G_k` using only `[X, Z^{(-k)}]`, and merges exact out-of-fold
    per-gene estimates before genome-wide FDR (BH/IHW), Cauchy shrinkage, and empirical null
    calibration. Normalisation and abundance stratification can still share
    information across folds.
    """
    from .huber_nb import fit_huber_nb_glm
    from .ihw import ihw_adjust, independent_abundance_covariate
    from .inference import (
        adaptive_cauchy_shrinkage,
        bh_adjust,
        detect_subpopulation_drivers,
        efron_empirical_null,
        permutation_calibration_certificate,
    )
    from .multicontrast import detect_latent_clusters
    from .scale import (
        dispersion_unbiased_size_factors,
        library_size_factors,
        median_of_ratios_size_factors,
        molania_library_size_audit,
        normalize_norm_method,
        scale_propagate_from_fit,
    )

    kw = dict(run_de_kwargs)
    if "add_pca_be" in kw:
        add_flag = kw.pop("add_pca_be")
        if not isinstance(add_flag, (bool, np.bool_)) or not bool(add_flag):
            raise ValueError("run_de_cross_fitted_pcabe always runs cross-fitted PCA-BE; omit add_pca_be=False.")

    groups = kw.pop("groups", None)
    clusters = kw.pop("clusters", None)
    log_offset = kw.pop("log_offset", None)
    anchor_mask = kw.pop("anchor_mask", None)
    norm_method = kw.pop("norm_method", "unbiased")
    c_huber = kw.pop("c_huber", 1.8)
    gamma_scale = kw.pop("gamma_scale", 0.25)
    mu_scale_shift = kw.pop("mu_scale_shift", 0.0)
    lfc_threshold = kw.pop("lfc_threshold", 0.0)
    use_sample_weights = kw.pop("use_sample_weights", True)
    n_perm_cert = kw.pop("n_perm_cert", 0)
    case_mask = kw.pop("case_mask", None)
    ctrl_mask = kw.pop("ctrl_mask", None)
    col_names = kw.pop("col_names", None)
    backend = kw.pop("backend", "auto")
    max_iter = kw.pop("max_iter", 25)
    tol = kw.pop("tol", 1e-6)
    eb_small_n_threshold = kw.pop("eb_small_n_threshold", 30.0)
    n_threads = kw.pop("n_threads", 0)
    fast_moments = kw.pop("fast_moments", True)
    size_factors = kw.pop("size_factors", None)
    negative_control_mask = kw.pop("negative_control_mask", None)
    unorthogonalize = kw.pop("unorthogonalize", False)
    eb_mode = kw.pop("eb_mode", "upward_safe")
    allow_underdispersion = kw.pop("allow_underdispersion", False)
    fdr_method = kw.pop("fdr_method", "bh")
    ihw_alpha = kw.pop("ihw_alpha", 0.05)
    check_latent_clusters = kw.pop("check_latent_clusters", "auto")

    # Optional PCA-BE tuning parameters
    joint_fisher = kw.pop("joint_fisher", False)
    if not isinstance(joint_fisher, (bool, np.bool_)):
        raise TypeError("joint_fisher must be a bool")
    min_df_perp = kw.pop("min_df_perp", 20)
    max_k = kw.pop("max_k", 15)
    n_perm = kw.pop("n_perm", 25)
    alpha = kw.pop("alpha", 0.05)
    vif_max = kw.pop("vif_max", 5.0)
    min_var_frac = kw.pop("min_var_frac", 0.02)
    stratify_by_abundance = kw.pop("stratify_by_abundance", True)

    if kw:
        bad_keys = ", ".join(sorted(kw))
        raise TypeError(f"run_de_cross_fitted_pcabe() got unexpected keyword argument(s): {bad_keys}")

    if (
        isinstance(n_gene_folds, (bool, np.bool_))
        or not isinstance(n_gene_folds, (int, np.integer))
        or int(n_gene_folds) < 2
    ):
        raise ValueError(f"n_gene_folds must be an integer >= 2, got {n_gene_folds!r}.")
    if not isinstance(stratify_by_abundance, (bool, np.bool_)):
        raise TypeError(
            f"stratify_by_abundance must be a bool, got {type(stratify_by_abundance).__name__}."
        )
    stratify_by_abundance = bool(stratify_by_abundance)
    K_folds = int(n_gene_folds)

    Y = np.asarray(counts, dtype=np.float64)
    X_base = np.asarray(X, dtype=np.float64)
    c_base = np.asarray(contrast, dtype=np.float64).reshape(-1)
    if Y.ndim != 2 or not Y.shape[1] or X_base.ndim != 2 or X_base.shape[0] != Y.shape[1] or not X_base.shape[1]:
        raise ValueError("Counts require at least one sample and one design row per sample.")
    if not np.all(np.isfinite(X_base)):
        raise ValueError("Design matrix X must contain only finite values.")
    G, N = Y.shape
    F_base = X_base.shape[1]
    if c_base.size != F_base or not np.all(np.isfinite(c_base)) or not np.any(c_base != 0.0):
        raise ValueError(
            f"contrast must be a finite non-zero 1D vector of length {F_base}, got shape {np.asarray(contrast).shape}."
        )

    nc_full = None
    if negative_control_mask is not None:
        from ._identifiers import _validate_bool_mask
        nc_full = _validate_bool_mask(negative_control_mask, "negative_control_mask", G)
    anchor_full = None
    if anchor_mask is not None:
        from ._identifiers import _validate_bool_mask
        anchor_full = _validate_bool_mask(anchor_mask, "anchor_mask", G)
    if eb_mode not in ("upward_safe", "two_sided"):
        raise ValueError(f"eb_mode must be 'upward_safe' or 'two_sided', got {eb_mode!r}.")
    if not isinstance(allow_underdispersion, (bool, np.bool_)):
        raise TypeError(f"allow_underdispersion must be a bool, got {type(allow_underdispersion).__name__}.")
    allow_underdispersion = bool(allow_underdispersion)
    if not isinstance(fdr_method, str) or fdr_method not in ("bh", "ihw"):
        raise ValueError(f"fdr_method must be 'bh' or 'ihw', got {fdr_method!r}.")
    if int(n_perm_cert) > 0 and fdr_method != "bh":
        raise ValueError(
            "n_perm_cert > 0 currently certifies BH FDR and is not supported with fdr_method='ihw'."
        )
    if isinstance(ihw_alpha, (bool, np.bool_, str, bytes)):
        raise ValueError(f"ihw_alpha must be a float strictly in (0, 1), got {ihw_alpha!r}.")
    try:
        ihw_alpha_f = float(ihw_alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ihw_alpha must be a float strictly in (0, 1), got {ihw_alpha!r}.") from exc
    if not np.isfinite(ihw_alpha_f) or not (0.0 < ihw_alpha_f < 1.0):
        raise ValueError(f"ihw_alpha must be strictly in (0, 1), got {ihw_alpha!r}.")
    if isinstance(check_latent_clusters, (bool, np.bool_)):
        check_lc_mode: bool | str = bool(check_latent_clusters)
    elif isinstance(check_latent_clusters, str) and check_latent_clusters == "auto":
        check_lc_mode = "auto"
    else:
        raise ValueError(
            f"check_latent_clusters must be 'auto', True, or False, got {check_latent_clusters!r}."
        )
    nm = normalize_norm_method(norm_method)

    def _compute_sf(Y_sub: np.ndarray, anc_sub: np.ndarray | None) -> np.ndarray:
        if nm == "mor":
            return median_of_ratios_size_factors(Y_sub, anchor_mask=anc_sub)
        if nm == "library_size":
            return library_size_factors(Y_sub, anchor_mask=anc_sub)
        return dispersion_unbiased_size_factors(Y_sub, anchor_mask=anc_sub)

    # Layer 1a: Shared normalization & Molania library-size audit
    if size_factors is not None:
        sf_in = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if sf_in.shape != (N,):
            raise ValueError(f"size_factors length ({sf_in.shape[0]}) must match N={N} samples.")
        if not np.all(np.isfinite(sf_in)) or np.any(sf_in <= 0.0):
            raise ValueError("size_factors must be finite and strictly positive.")
        sf = sf_in
    else:
        sf = _compute_sf(Y, anchor_full)
    log_sf = np.log(sf)
    log_sf -= log_sf.mean()
    lib_audit = molania_library_size_audit(Y, sf, log_size_factors=log_sf)
    off = log_sf
    if log_offset is not None:
        off = np.asarray(log_offset, dtype=np.float64)
        if off.ndim == 1:
            if off.shape != (N,):
                raise ValueError(f"1D log_offset length ({off.shape[0]}) must match N={N} samples.")
        elif off.ndim == 2:
            if off.shape != (G, N):
                raise ValueError(f"2D log_offset shape {off.shape} must match counts shape ({G}, {N}).")
        else:
            raise ValueError(f"log_offset must be 1D (N,) or 2D (G, N), got shape {off.shape}.")
        if not np.all(np.isfinite(off)):
            raise ValueError("log_offset must contain only finite values.")

    # Layer 2: Gene-split cross-fitted PCA-BE using exact model-aligned exposures
    finite_rows = np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
    Y_fin = Y[finite_rows]
    nc_aligned = nc_full[finite_rows] if nc_full is not None else None

    if log_offset is not None:
        if off.ndim == 2:
            off_f = off[finite_rows]
            off_c_pca = off_f - float(np.mean(off_f))
            depth_for_pca: np.ndarray | None = None
        else:
            off_c_pca = off - float(np.mean(off))
            depth_for_pca = off_c_pca
    else:
        off_c_pca = log_sf
        depth_for_pca = log_sf

    with np.errstate(divide="ignore"):
        log_norm_all = np.logaddexp(0.0, np.log(Y_fin) - off_c_pca) / np.log(2.0)

    def _fit_cross_fitted_pca_for_design(X_des: np.ndarray, c_des: np.ndarray) -> dict[str, object]:
        info = pca_be_surrogate_factors(
            log_norm_all,
            design_X=X_des,
            contrast=c_des,
            max_k=max_k,
            n_perm=n_perm,
            alpha=alpha,
            vif_max=vif_max,
            seed=int(seed),
            log_depth=depth_for_pca,
            negative_control_mask=nc_aligned,
            unorthogonalize=unorthogonalize,
            min_var_frac=min_var_frac,
            cross_fitted=True,
            min_df_perp=min_df_perp,
            n_gene_folds=K_folds,
            stratify_by_abundance=stratify_by_abundance,
        )
        full_ids = np.full(G, -1, dtype=np.int64)
        full_ids[finite_rows] = np.asarray(info["gene_fold_ids"], dtype=np.int64)
        info["gene_fold_ids"] = full_ids
        return info

    pca_info = _fit_cross_fitted_pca_for_design(X_base, c_base)
    if pca_info["guard_triggered"]:
        # Delegate the entire unadjusted fit, including its iteration budget,
        # untestable masks, EB defaults, and finalisation.
        from .pipeline import run_de
        options = dict(run_de_kwargs)
        for option in ("joint_fisher", "max_k", "n_perm", "alpha", "vif_max",
                       "min_var_frac", "stratify_by_abundance", "add_pca_be"):
            options.pop(option, None)
        result = run_de(counts, X, c_base, **options)
        result["pca_be"] = pca_info
        return result
    pca_info["joint_fisher_folds"] = [
        bool(joint_fisher and va is not None)
        for va in pca_info.get("fold_V_alpha", [None] * K_folds)
    ]
    full_fold_ids = np.asarray(pca_info["gene_fold_ids"], dtype=np.int64)

    k_cons = int(pca_info["k_selected"])
    X_cons = np.hstack([X_base, pca_info["pcs"]]) if k_cons > 0 else X_base
    col_names_cons = (
        list(col_names) + [f"PC{j + 1}" for j in range(k_cons)]
        if (col_names is not None and k_cons > 0)
        else col_names
    )
    preflight = confounding_preflight_gate(X_cons, col_names=col_names_cons)
    run_latent_check = (
        check_lc_mode is True
        or (
            check_lc_mode == "auto"
            and clusters is None
            and 12 <= N <= 400
            and G >= 50
        )
    )
    off_arr = np.asarray(off, dtype=np.float64)
    if log_offset is None:
        sf_eff = sf if size_factors is None else np.exp(log_sf)
    elif off_arr.ndim == 1 and off_arr.shape == (N,):
        off_c_lc = off_arr - float(np.mean(off_arr))
        sf_eff = np.exp(np.clip(off_c_lc, -700.0, 700.0))
    else:
        sf_eff = None

    latent_clusters = None
    if run_latent_check:
        try:
            valid_lc = finite_rows.copy()
            if off_arr.ndim == 2 and off_arr.shape == Y.shape:
                valid_lc &= np.all(np.isfinite(off_arr), axis=1)
                Y_lc = Y[valid_lc]
                if Y_lc.shape[0] > 0:
                    off_lc = off_arr[valid_lc]
                    off_lc_c = off_lc - float(np.mean(off_lc))
                    with np.errstate(divide="ignore", over="ignore"):
                        A_norm = np.where(
                            Y_lc > 0.0,
                            np.exp(np.clip(np.log(np.where(Y_lc > 0.0, Y_lc, 1.0)) - off_lc_c, -700.0, 700.0)),
                            0.0,
                        )
                    latent_clusters = detect_latent_clusters(
                        A_norm, X_cons, size_factors=np.ones(N, dtype=np.float64)
                    )
            elif sf_eff is not None:
                Y_lc = Y if bool(np.all(valid_lc)) else Y[valid_lc]
                if Y_lc.shape[0] > 0:
                    latent_clusters = detect_latent_clusters(Y_lc, X_cons, size_factors=sf_eff)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            latent_clusters = None
    preflight["latent_clusters"] = latent_clusters

    # Layer 3: Fit each gene fold k strictly using its out-of-fold sample factors Z^{(-k)}
    def _fit_merged_folds(
        X_des: np.ndarray,
        c_des: np.ndarray,
        fold_ids_cur: np.ndarray,
        info: dict[str, object],
        clusters_cur: np.ndarray | None,
    ):
        fold_pcs_cur = info["fold_pcs"]
        # When every fold selects zero PCs, all folds share identical design X_des:
        # run one pooled fit so zero-PC cross-fitted DE is exact and seed-invariant.
        if all(int(np.asarray(z).shape[1]) == 0 for z in fold_pcs_cur):
            fit_all = fit_huber_nb_glm(
                counts=Y,
                X=X_des,
                log_offset=off,
                contrast=c_des,
                groups=groups,
                clusters=clusters_cur,
                c_huber=c_huber,
                use_sample_weights=use_sample_weights,
                max_iter=max_iter,
                tol=tol,
                eb_small_n_threshold=eb_small_n_threshold,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                n_threads=n_threads,
                fast_moments=fast_moments,
                backend=backend,
            )
            sc_all, gs_all = scale_propagate_from_fit(
                fit_all, Y, X_des, c_des, gamma_scale, mu_scale_shift, lfc_threshold, n_threads
            )
            return fit_all, sc_all, gs_all

        lfc_raw_m = np.full(G, np.nan, dtype=np.float64)
        lfc_adj_m = np.full(G, np.nan, dtype=np.float64)
        se_raw_m = np.full(G, np.nan, dtype=np.float64)
        se_model_m = np.full(G, np.nan, dtype=np.float64)
        se_comp_m = np.full(G, np.nan, dtype=np.float64)
        se_total_m = np.full(G, np.nan, dtype=np.float64)
        t_stat_m = np.full(G, np.nan, dtype=np.float64)
        df_eff_m = np.full(G, np.nan, dtype=np.float64)
        p_comp_m = np.full(G, np.nan, dtype=np.float64)
        p_scale_m = np.full(G, np.nan, dtype=np.float64)
        gamma_star_m = np.full(G, np.nan, dtype=np.float64)
        testable_m = np.zeros(G, dtype=bool)
        converged_m = np.zeros(G, dtype=bool)
        n_iter_m = np.zeros(G, dtype=np.int64)
        beta_base_m = np.full((G, F_base), np.nan, dtype=np.float64)
        phi_group_m: np.ndarray | None = None
        sw_folds: list[np.ndarray] = []
        n_cl_m = np.array([N], dtype=np.int64)

        fit_slices: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = []
        for k in range(K_folds):
            idx_k = np.flatnonzero(fold_ids_cur == k)
            if idx_k.size == 0:
                continue
            Z_k = np.asarray(fold_pcs_cur[k], dtype=np.float64)
            r_k = int(Z_k.shape[1])
            X_k = np.hstack([X_des, Z_k]) if r_k > 0 else X_des
            c_k = np.concatenate([c_des, np.zeros(r_k, dtype=np.float64)]) if r_k > 0 else c_des
            fit_slices.append((idx_k, X_k, c_k, True))

        idx_inv = np.flatnonzero(fold_ids_cur < 0)
        if idx_inv.size > 0:
            fit_slices.append((idx_inv, X_des, c_des, False))

        for idx_s, X_s, c_s, is_valid_fold in fit_slices:
            va = None
            if joint_fisher and is_valid_fold:
                va = info["fold_V_alpha"][fold_ids_cur[idx_s[0]]]
            off_s = off[idx_s] if off.ndim == 2 else off
            fit_s = fit_huber_nb_glm(
                counts=Y[idx_s],
                return_fitted=va is not None,
                X=X_s,
                log_offset=off_s,
                contrast=c_s,
                groups=groups,
                clusters=clusters_cur,
                c_huber=c_huber,
                use_sample_weights=use_sample_weights,
                max_iter=max_iter,
                tol=tol,
                eb_small_n_threshold=eb_small_n_threshold,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                n_threads=n_threads,
                fast_moments=fast_moments,
                backend=backend,
            )
            if va is not None:
                _adjust_joint_fit(fit_s, Y[idx_s], X_des, c_des, X_s[:, F_base:], va)
            sc_s, gs_s = scale_propagate_from_fit(
                fit_s, Y[idx_s], X_s, c_s, gamma_scale, mu_scale_shift, lfc_threshold, n_threads
            )
            lfc_raw_m[idx_s] = fit_s["lfc_log2"]
            lfc_adj_m[idx_s] = sc_s["lfc_adjusted_log2"]
            se_raw_m[idx_s] = fit_s["se_log2"]
            se_model_m[idx_s] = fit_s["se_model_log2"]
            se_comp_m[idx_s] = sc_s["se_comp_log2"]
            se_total_m[idx_s] = sc_s["se_total_log2"]
            t_stat_m[idx_s] = fit_s["t_stat"]
            df_eff_m[idx_s] = fit_s["df_eff"]
            p_comp_m[idx_s] = fit_s["p_raw"]
            p_scale_m[idx_s] = sc_s["p_scale"]
            gamma_star_m[idx_s] = gs_s
            testable_m[idx_s] = fit_s["testable"]
            converged_m[idx_s] = fit_s["converged"]
            n_iter_m[idx_s] = fit_s["n_iter"]
            beta_base_m[idx_s] = np.asarray(fit_s["beta"], dtype=np.float64)[:, :F_base]
            n_cl_m = np.asarray(fit_s["n_clusters"], dtype=np.int64)
            pg_s = np.asarray(fit_s["phi_group"], dtype=np.float64)
            if phi_group_m is None:
                phi_group_m = np.full((G, pg_s.shape[1]), np.nan, dtype=np.float64)
            phi_group_m[idx_s] = pg_s
            if is_valid_fold:
                sw_folds.append(np.asarray(fit_s["sample_weights"], dtype=np.float64))

        if phi_group_m is None:
            phi_group_m = np.full((G, 1), np.nan, dtype=np.float64)
        sw_avg = (
            np.mean(np.stack(sw_folds, axis=0), axis=0)
            if sw_folds
            else np.ones(N, dtype=np.float64)
        )
        m_fit = {
            "beta": beta_base_m,
            "lfc_log2": lfc_raw_m,
            "se_log2": se_raw_m,
            "se_model_log2": se_model_m,
            "t_stat": t_stat_m,
            "df_eff": df_eff_m,
            "p_raw": p_comp_m,
            "phi_group": phi_group_m,
            "sample_weights": sw_avg,
            "testable": testable_m,
            "converged": converged_m,
            "n_iter": n_iter_m,
            "n_clusters": n_cl_m,
        }
        m_sc = {
            "lfc_adjusted_log2": lfc_adj_m,
            "se_comp_log2": se_comp_m,
            "se_total_log2": se_total_m,
            "p_scale": p_scale_m,
        }
        return m_fit, m_sc, gamma_star_m

    merged_fit, sc_merged, gamma_star = _fit_merged_folds(
        X_base, c_base, full_fold_ids, pca_info, clusters
    )
    lfc_raw = merged_fit["lfc_log2"]
    lfc_adj = sc_merged["lfc_adjusted_log2"]
    se_comp = sc_merged["se_comp_log2"]
    se_total = sc_merged["se_total_log2"]
    df_eff = merged_fit["df_eff"]
    p_comp = merged_fit["p_raw"]
    p_scale = sc_merged["p_scale"]
    testable = merged_fit["testable"]

    # Layer 4: Genome-wide FDR (BH/IHW), Cauchy shrinkage, empirical null
    if fdr_method == "ihw":
        if log_offset is None and size_factors is None:
            cov_ihw = independent_abundance_covariate(Y, size_factors=sf)
        elif off_arr.ndim == 2 and off_arr.shape == Y.shape:
            off_shift = off_arr - float(np.nanmean(off_arr))
            with np.errstate(divide="ignore", invalid="ignore"):
                log_y = np.where(Y > 0.0, np.log(np.where(Y > 0.0, Y, 1.0)) - off_shift, -np.inf)
            max_l = np.max(log_y, axis=1)
            has_pos = np.isfinite(max_l)
            cov_ihw = np.full(G, -np.inf, dtype=np.float64)
            if np.any(has_pos):
                cov_ihw[has_pos] = (
                    max_l[has_pos]
                    + np.log(np.mean(np.exp(log_y[has_pos] - max_l[has_pos, None]), axis=1))
                )
            bad_cov = (~np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)) | (~np.all(np.isfinite(off_arr), axis=1))
            cov_ihw[bad_cov] = np.nan
        else:
            cov_ihw = independent_abundance_covariate(Y, size_factors=sf_eff)
        ihw_comp = ihw_adjust(p_comp, cov_ihw, alpha=ihw_alpha_f, testable=testable)
        ihw_scale = ihw_adjust(p_scale, cov_ihw, alpha=ihw_alpha_f, testable=testable)
        q_comp = ihw_comp["q_ihw"]
        q_scale = ihw_scale["q_ihw"]
        ihw_info = {"comp": ihw_comp, "scale": ihw_scale}
    else:
        q_comp = bh_adjust(p_comp)
        q_scale = bh_adjust(p_scale)
        ihw_info = None

    shrink = adaptive_cauchy_shrinkage(
        lfc_adj, se_total, lfc_threshold=lfc_threshold, testable=testable
    )
    emp_null = efron_empirical_null(p_comp, lfc_raw, testable=testable)

    subpop = None
    if case_mask is not None or ctrl_mask is not None:
        subpop = detect_subpopulation_drivers(
            Y, sf, case_mask, ctrl_mask, lfc_raw, log_size_factors=off, clusters=clusters
        )

    perm_cert = None
    if n_perm_cert > 0:
        def _perm_replay_cross_fitted(yc, xc, oc, cc, clusters=None):
            pca_p = _fit_cross_fitted_pca_for_design(xc, cc)
            fit_p, _, _ = _fit_merged_folds(
                xc,
                cc,
                np.asarray(pca_p["gene_fold_ids"], dtype=np.int64),
                pca_p,
                clusters,
            )
            return fit_p

        perm_cert = permutation_calibration_certificate(
            counts=Y,
            X=X_base,
            log_offset=off,
            contrast=c_base,
            fit_fn=_perm_replay_cross_fitted,
            n_perm=n_perm_cert,
            clusters=clusters,
        )

    lfc_shrunk_out = np.where(testable | (~np.isfinite(p_comp)), shrink["lfc_shrunk_log2"], 0.0)
    return {
        "lfc_log2": lfc_adj,
        "lfc_shrunk_log2": lfc_shrunk_out,
        "se_comp_log2": se_comp,
        "se_total_log2": se_total,
        "df_eff": df_eff,
        "p_comp": p_comp,
        "q_comp": q_comp,
        "p_scale": p_scale,
        "q_scale": q_scale,
        "ihw_info": ihw_info,
        "s_value": shrink["s_value"],
        "gamma_scale": gamma_scale,
        "gamma_star": gamma_star,
        "empirical_null": emp_null,
        "size_factors": sf,
        "lib_audit": lib_audit,
        "preflight": preflight,
        "pca_be": pca_info,
        "subpopulation": subpop,
        "calibration_certificate": perm_cert,
        "fit": merged_fit,
    }
