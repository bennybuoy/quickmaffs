"""Hallucination-Proof Foundation-Model Clustered Inference (FM-CR2).

Implements dual-channel foundation-model integration with finite-sample
null calibration and self-zeroing protection against arbitrary AI hallucination:

  Channel A — Design-Centered Prognostic Control Variate (``pcv_cr2``):
    Adjusts randomized-cluster outcomes or cluster scores using pre-treatment
    foundation-model prognostic predictions ``M_pred = f(W)`` with strictly
    assignment-label-invariant slope estimation (``"symmetric_invariant"``) or
    external pre-treatment calibration (``"external"``), Bell-McCaffrey CR2
    variance, exact Satterthwaite degrees of freedom, duplication-invariant
    effective-df accounting, singleton-arm unestimable guards, full scale
    equivariance, and optional ``eb_mode="matrix_eb"`` variance moderation.
    Under complete equal-weight randomization (or fixed pre-treatment external
    slopes), finite-sample unbiasedness holds identically under ``H_0`` even
    under adversarial, random, or sign-flipped AI predictions.

  Channel B — Zero-Shot ``ai_ihw_adjust`` & Self-Zeroing ``ai_mash_cr2`` /
    ``ai_eb_shrinkage``:
    - ``ai_ihw_adjust``: Block-grouped cross-fitted 2D covariate IHW on
      ``(log_mu0, |fm_scores|)`` with conservative Storey ``pi0`` damping,
      sparse-safe homogeneity screening, hierarchical nested-CV selection over
      ``{uniform, abundance_1d, joint_2d}``, and exact mean-1 fold weight
      budgets. (Like ``quickmaffs.ihw``, uses uncensored cross-fitted pooled
      weighted BH; exact finite-sample FDR under arbitrary worst-case
      dependence requires BY or ``quickmaffs.anytime.e_bh_adjust``.)
    - ``ai_eb_shrinkage``: 1D exact Student-t_nu Empirical-Bayes shrinkage via
      exact 7-panel composite Gauss-Legendre convolution (preserving exact
      polynomial Student-t tails even at ``|b|/s = 1e6``) with sign-aware
      directional FM prior mixture and opposite-sign dominance verification.
    - ``ai_mash_cr2``: Multi-condition ``mash_cr2`` extension supporting
      condition-prior vectors ``(R,)`` (rank-1 prior covariance atom
      ``s_FM s_FM^T``), gene-level signed priors ``(G,)``, and gene-by-condition
      signed priors ``(G, R)`` with cancellation-free whitened eigendecomposition,
      exact 2x2 Schur complement variance for missing coordinates, multi-start
      joint EM with VDM KKT checks, and opposite-sign self-zeroing gate.
      (Finite-df multivariate likelihood uses the calibrated null-tail working
      Gaussian SE from ``quickmaffs.mash``, while ``R == 1`` dispatches directly
      to exact Student-t_nu ``ai_eb_shrinkage``.)

Zero SciPy dependency throughout.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._identifiers import _validate_bool_mask
from ._special import chi2_sf, t_sf_two_sided
from .ihw import (
    _ETA_GRID,
    _assign_covariate_bins,
    _count_bh_rejections,
    _normalize_fold_weights,
    _stratified_fold_partition,
    _waterfill_grenander_weights,
    _weighted_pvalues,
)
from .inference import bh_adjust
from .mash import (
    _build_prior_library,
    _build_V_for_rows,
    _calibrate_student_se,
    _compute_q_mfdr,
    _cumulative_mfdr_1d,
    _fit_mixture_em_squarem,
    _group_obs_patterns,
    _normalize_psd,
    _resolve_v_corr,
    _safe_batched_cholesky,
)
from .multicontrast import matrix_eb_cr2
from .scale import _pure_lgamma_vec, _pure_norm_sf

_LOG_2PI: float = math.log(2.0 * math.pi)
_LOG_PI: float = math.log(math.pi)
_GL12_X, _GL12_W = np.polynomial.legendre.leggauss(12)


# =============================================================================
# Shared Validation Helpers
# =============================================================================


def _validate_positive_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    ival = int(value)
    if ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ival}.")
    return ival


def _validate_alpha(alpha: object, name: str = "alpha") -> float:
    if isinstance(alpha, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be a float in (0, 1), got {alpha!r}.")
    try:
        af = float(alpha)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a float in (0, 1), got {alpha!r}.") from exc
    if not math.isfinite(af) or not (0.0 < af < 1.0):
        raise ValueError(f"{name} must be strictly in (0, 1), got {af!r}.")
    return af


def _t_abs_median(df: float) -> float:
    """Exact median of |T_df| (upper 0.75 quantile of Student-t_df) for small-df scaling."""
    table = {
        1: 1.0,
        2: 0.816496580927726,
        3: 0.764892328359175,
        4: 0.740697082971761,
        5: 0.726717843699770,
        6: 0.717558220837955,
        7: 0.711141764322706,
        8: 0.706386646818661,
        9: 0.702722146971113,
        10: 0.699812061312432,
    }
    if df <= 1.0:
        return 1.0
    di = int(round(df))
    if abs(df - di) < 1e-9 and di in table:
        return table[di]
    z = 0.6744897501960817
    inv = 1.0 / max(df, 1.0)
    return z * (1.0 + 0.3637 * inv + 0.19 * inv * inv)


# =============================================================================
# Channel A: Design-Centered Prognostic Control Variate (pcv_cr2)
# =============================================================================


def _encode_groups(arr: np.ndarray | None, n: int, name: str) -> tuple[np.ndarray, int]:
    """Encode arbitrary 1D cluster/stratum identifiers into contiguous 0..(K-1) indices."""
    if arr is None:
        return np.zeros(n, dtype=np.int64), 1
    raw = np.asarray(arr)
    if raw.ndim != 1 or raw.shape[0] != n:
        raise ValueError(f"{name} must be a 1D array of length {n}, got shape {raw.shape}.")
    _, inv = np.unique(raw, return_inverse=True)
    return inv.astype(np.int64, copy=False), int(np.max(inv)) + 1 if n > 0 else 0


def _stratum_center(
    mat: np.ndarray,
    stratum_ids: np.ndarray,
    n_strata: int,
    weights: np.ndarray,
) -> np.ndarray:
    """Subtract weighted stratum means from each row of a (G, N) matrix."""
    out = np.empty_like(mat, dtype=np.float64)
    for s in range(n_strata):
        mask = stratum_ids == s
        ws = weights[mask]
        w_sum = float(np.sum(ws))
        if w_sum <= 0.0:
            out[:, mask] = 0.0
        else:
            mean_s = (mat[:, mask] @ ws) / w_sum
            out[:, mask] = mat[:, mask] - mean_s[:, None]
    return out


def _fit_t_invariant_lambda(
    Y_c: np.ndarray,
    M_c: np.ndarray,
    weights: np.ndarray,
    df_lam: int,
    *,
    ridge_eps: float,
    lambda_bounds: tuple[float, float],
    eb_shrink: bool = True,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Estimate strictly T-invariant prognostic slopes lambda_g with scale-equivariant EB pooling.

    Depends ONLY on stratum-centered ``(Y_c, M_c, weights)`` and pre-randomization
    ``df_lam`` — zero dependence on treatment ``T``.

    Computes the strictly K-fold gene-duplication-invariant self-leverage
    ``rho_dup_g = |a_g^T (sum_h c_h a_h b_h^T) b_g| in [0, 1]`` of the pooled slope
    on gene ``g`` (where ``a_g, b_g`` are unit-normalized weighted ``Y_c, M_c`` rows),
    so total effective df spent per gene is ``w_df_g = min(1, w_shrink_g + (1 - w_shrink_g) * rho_dup_g)``.
    If all genes are identical duplicates or driven by a single shared factor aligned
    with ``M``, ``rho_dup_g == 1.0`` automatically charges the full 1 df and CR2
    variance inflation!
    """
    G, _ = Y_c.shape
    lam_min, lam_max = float(lambda_bounds[0]), float(lambda_bounds[1])
    w = np.asarray(weights, dtype=np.float64)
    w_norm = w / max(float(np.mean(w)), 1e-300)
    sqrt_w = np.sqrt(w_norm)

    # Scale-equivariant normalization so tiny/huge units never trip absolute floors
    Yw = Y_c * sqrt_w[None, :]
    Mw = M_c * sqrt_w[None, :]
    s_mm_raw = np.sum(Mw * Mw, axis=1)
    s_yy_raw = np.sum(Yw * Yw, axis=1)
    pos_mm = s_mm_raw[np.isfinite(s_mm_raw) & (s_mm_raw > 0.0)]
    pos_yy = s_yy_raw[np.isfinite(s_yy_raw) & (s_yy_raw > 0.0)]
    if pos_mm.size == 0:
        return np.zeros(G, dtype=np.float64), 0.0, np.zeros(G, dtype=np.float64)

    m_unit = math.sqrt(float(np.median(pos_mm)))
    y_unit = math.sqrt(float(np.median(pos_yy))) if pos_yy.size > 0 else m_unit
    if not (math.isfinite(m_unit) and m_unit > 0.0):
        m_unit = 1.0
    if not (math.isfinite(y_unit) and y_unit > 0.0):
        y_unit = 1.0
    slope_unit = y_unit / m_unit

    Yu = Yw / y_unit
    Mu = Mw / m_unit
    s_mm = np.sum(Mu * Mu, axis=1)
    s_ym = np.sum(Yu * Mu, axis=1)
    s_yy = np.sum(Yu * Yu, axis=1)

    max_mm = float(np.max(s_mm[np.isfinite(s_mm)])) if np.any(np.isfinite(s_mm)) else 0.0
    mm_tol = max(1e-24 * max_mm, 1e-300)
    ok_m = np.isfinite(s_mm) & np.isfinite(s_ym) & np.isfinite(s_yy) & (s_mm > mm_tol)

    # Dimensionless ridge relative to median unit-scaled s_mm (1.0)
    ridge_u = float(ridge_eps)
    lam_ols_u = np.zeros(G, dtype=np.float64)
    if np.any(ok_m):
        lam_ols_u[ok_m] = s_ym[ok_m] / (s_mm[ok_m] + ridge_u)

    if not eb_shrink:
        lam_out = np.clip(lam_ols_u * slope_unit, lam_min, lam_max)
        lam_out = np.where(ok_m, lam_out, 0.0)
        w_df = np.where(ok_m, s_mm / (s_mm + ridge_u), 0.0)
        med_lam = float(np.median(lam_out[ok_m])) if np.any(ok_m) else 0.0
        return lam_out, med_lam, w_df

    df_eff = max(int(df_lam), 1)
    rss = np.maximum(s_yy - np.where(ok_m, (s_ym * s_ym) / np.maximum(s_mm, 1e-300), 0.0), 0.0)
    v_lam = np.full(G, np.inf, dtype=np.float64)
    if np.any(ok_m):
        v_lam[ok_m] = (rss[ok_m] / float(df_eff)) / np.maximum(s_mm[ok_m], 1e-300)

    n_ok = int(np.sum(ok_m))
    if G >= 5 and n_ok >= 5:
        cap_mm = float(np.quantile(s_mm[ok_m], 0.95))
        wt = np.where(ok_m, np.minimum(s_mm, max(cap_mm, mm_tol)), 0.0)
        wt_sum = float(np.sum(wt))
        c_wt = wt / wt_sum if wt_sum > 0.0 else np.zeros(G, dtype=np.float64)
        lam_pool_u = float(np.sum(c_wt * lam_ols_u)) if wt_sum > 0.0 else 0.0
        lam_pool_phys = float(np.clip(lam_pool_u * slope_unit, lam_min, lam_max))
        lam_pool_u = lam_pool_phys / slope_unit

        # Duplication-invariant effective self-leverage of lam_pool on each gene g:
        # C_ym = sum_h c_h (a_h b_h^T) where a_h = Yu_h / ||Yu_h||, b_h = Mu_h / ||Mu_h||
        ok_ym = ok_m & (s_yy > 1e-300)
        rho_dup = np.zeros(G, dtype=np.float64)
        if np.any(ok_ym):
            a_mat = np.zeros_like(Yu)
            b_mat = np.zeros_like(Mu)
            a_mat[ok_ym] = Yu[ok_ym] / np.sqrt(s_yy[ok_ym])[:, None]
            b_mat[ok_ym] = Mu[ok_ym] / np.sqrt(s_mm[ok_ym])[:, None]
            # Weighted sum of outer products (N x N)
            C_ym = (a_mat[ok_ym] * c_wt[ok_ym, None]).T @ b_mat[ok_ym]
            proj = a_mat[ok_ym] @ C_ym
            rho_dup[ok_ym] = np.clip(np.abs(np.sum(proj * b_mat[ok_ym], axis=1)), 0.0, 1.0)

        fin = ok_m & np.isfinite(v_lam) & (v_lam > 0.0)
        tau2 = 0.0
        if int(np.sum(fin)) >= 5:
            diff = lam_ols_u[fin] - lam_pool_u
            z_rat = np.abs(diff) / np.sqrt(np.maximum(v_lam[fin], 1e-300))
            scale_z = float(np.median(z_rat)) / _t_abs_median(float(df_eff))
            if scale_z > 1.05:
                tau2 = float((scale_z * scale_z - 1.0) * float(np.median(v_lam[fin])))

        w_shrink = np.where(ok_m & (tau2 > 0.0), tau2 / (tau2 + np.maximum(v_lam, 1e-300)), 0.0)
        if df_eff <= 2:
            w_shrink = np.minimum(w_shrink, 0.35)
        lam_use_u = np.where(ok_m, lam_pool_u + w_shrink * (lam_ols_u - lam_pool_u), 0.0)
        lam_use = np.clip(lam_use_u * slope_unit, lam_min, lam_max)

        # Effective df penalty accounts for BOTH gene-specific shrinkage AND pool self-leverage
        w_df = np.where(ok_m, np.clip(w_shrink + (1.0 - w_shrink) * rho_dup, 0.0, 1.0), 0.0)
        return lam_use, lam_pool_phys, w_df

    # Small-G fallback (G < 5): conservative ridge-stabilized gene-specific slope
    if df_eff < 2:
        return np.zeros(G, dtype=np.float64), 0.0, np.zeros(G, dtype=np.float64)
    eff_ridge = max(ridge_u, 0.25)
    lam_small_u = np.where(ok_m, s_ym / (s_mm + eff_ridge), 0.0)
    lam_small = np.clip(lam_small_u * slope_unit, lam_min, lam_max)
    w_small = np.where(ok_m, s_mm / (s_mm + eff_ridge), 0.0)
    lam_pool_small = float(np.mean(lam_small[ok_m])) if n_ok > 0 else 0.0
    return lam_small, lam_pool_small, w_small


def _bell_mccaffrey_cr2_linear(
    X: np.ndarray,
    weights: np.ndarray,
    cluster_ids: np.ndarray,
    n_clusters: int,
    contrast_idx: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray]], float, float, bool]:
    """Precompute scale-equivariant Bell-McCaffrey CR2 operators, Satterthwaite df, and replication check.

    Detects singleton/unreplicated clusters where a non-zero contrast weight ``a_p`` has
    projection onto the null space of ``M_pp = I_{m_p} - H_pp`` (e.g. a 1-treated vs 3-control
    cluster design where the treated cluster has leverage 1 and zero residual), returning
    ``unreplicated=True`` so callers neutralize inference instead of dropping variance.
    """
    N, K = X.shape
    sqrt_w = np.sqrt(weights)
    Xw = X * sqrt_w[:, None]

    # Column-equilibrated SVD for exact scale invariance across arbitrary T / covariate units
    col_norms = np.linalg.norm(Xw, axis=0)
    if float(col_norms[contrast_idx]) <= 0.0:
        raise ValueError("Treatment contrast column has zero norm.")
    safe_norms = np.where(col_norms > 0.0, col_norms, 1.0)
    Xw_eq = Xw / safe_norms[None, :]

    U, s, Vt = np.linalg.svd(Xw_eq, full_matrices=False)
    tol = max(N, K) * np.finfo(np.float64).eps * (float(s[0]) if s.size > 0 else 1.0)
    keep = s > max(tol, 1e-12)
    if not np.any(keep):
        raise ValueError("Design matrix has zero numerical rank.")
    Ur = U[:, keep]
    sr = s[keep]
    Vr = Vt[keep].T

    c_eq = np.zeros(K, dtype=np.float64)
    c_eq[contrast_idx] = 1.0 / safe_norms[contrast_idx]
    c_norm = float(np.linalg.norm(c_eq))
    c_proj = Vr @ (Vr.T @ c_eq)
    if float(np.linalg.norm(c_eq - c_proj)) > 1e-7 * c_norm:
        raise ValueError("Treatment contrast T is collinear with strata/intercepts (not estimable).")

    vc_eq = Vr @ ((Vr.T @ c_eq) / (sr * sr))
    v_model_factor = float(np.dot(c_eq, vc_eq))
    a_vec = Xw_eq @ vc_eq  # (N,) so beta_hat = a_vec^T (W^{1/2} Z)
    beta_op = a_vec * sqrt_w
    a_global_norm = float(np.linalg.norm(a_vec))

    cluster_ops: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    r_rank = int(Ur.shape[1])
    u_norm2 = np.zeros(n_clusters, dtype=np.float64)
    W_bm = np.zeros((n_clusters, r_rank), dtype=np.float64)
    unreplicated = False
    n_active_clusters = 0

    for p in range(n_clusters):
        idx_p = np.flatnonzero(cluster_ids == p)
        a_p = a_vec[idx_p]
        a_p_norm = float(np.linalg.norm(a_p))
        has_contrast = a_p_norm > 1e-8 * max(a_global_norm, 1e-300)
        if has_contrast:
            n_active_clusters += 1

        Ur_p = Ur[idx_p]
        M_pp = np.eye(idx_p.size, dtype=np.float64) - (Ur_p @ Ur_p.T)
        M_pp = 0.5 * (M_pp + M_pp.T)
        if idx_p.size == 1:
            lam_0 = float(M_pp[0, 0])
            if has_contrast and lam_0 <= 1e-6:
                unreplicated = True
            inv_sqrt = (1.0 / math.sqrt(lam_0)) if lam_0 > 1e-10 else 0.0
            A_p = np.array([[inv_sqrt]], dtype=np.float64)
            u_p = a_p * inv_sqrt
        else:
            ev, evec = np.linalg.eigh(M_pp)
            keep_e = ev > 1e-6
            if has_contrast:
                # Check if any component of a_p lies in the null space of M_pp
                if not np.any(keep_e):
                    unreplicated = True
                else:
                    V_r = evec[:, keep_e]
                    a_in_range = V_r @ (V_r.T @ a_p)
                    if float(np.linalg.norm(a_p - a_in_range)) > 1e-5 * a_p_norm:
                        unreplicated = True
            inv_s = np.where(ev > 1e-10, 1.0 / np.sqrt(np.maximum(ev, 1e-10)), 0.0)
            A_p = (evec * inv_s[None, :]) @ evec.T
            A_p = 0.5 * (A_p + A_p.T)
            u_p = A_p @ a_p
        cluster_ops.append((idx_p, a_p, A_p))
        u_norm2[p] = float(np.dot(u_p, u_p))
        W_bm[p] = Ur_p.T @ u_p

    if n_active_clusters < 2:
        unreplicated = True

    # Exact O(P * r^2) Bell-McCaffrey Satterthwaite df = (tr Q)^2 / tr(Q^2)
    # where Q = G_bm^T G_bm = diag(u_norm2) - W_bm @ W_bm.T (zero N x N or N x P allocation!).
    w_norm2 = np.sum(W_bm * W_bm, axis=1)
    q_diag = np.maximum(u_norm2 - w_norm2, 0.0)
    tr_q_raw = float(np.sum(q_diag))
    if not unreplicated and tr_q_raw > 0.0 and math.isfinite(tr_q_raw):
        inv_sc = 1.0 / tr_q_raw
        qd_s = q_diag * inv_sc
        W_s = W_bm * math.sqrt(inv_sc)
        WtW = W_s.T @ W_s  # (r, r)
        off_sq = max(float(np.sum(WtW * WtW)) - float(np.sum((w_norm2 * inv_sc) ** 2)), 0.0)
        tr_q = float(np.sum(qd_s))
        tr_q2 = float(np.sum(qd_s * qd_s)) + off_sq
        df_bm = max((tr_q * tr_q) / tr_q2, 1.0) if (tr_q > 0.0 and tr_q2 > 0.0) else 1.0
    else:
        df_bm = 1.0

    return beta_op, Ur, cluster_ops, df_bm, v_model_factor, unreplicated


def pcv_cr2(
    T: np.ndarray,
    M_pred: np.ndarray,
    *,
    Y: np.ndarray | None = None,
    U_raw: np.ndarray | None = None,
    W_cl: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    strata: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    T_mean: float | np.ndarray | None = None,
    Y_pre: np.ndarray | None = None,
    M_pre: np.ndarray | None = None,
    lambda_values: float | np.ndarray | None = None,
    lambda_mode: str | None = None,
    lambda_bounds: tuple[float, float] = (-5.0, 5.0),
    ridge_eps: float = 1e-8,
    n_nuisance_params: int = 0,
    eb_mode: str = "none",
    working_var: np.ndarray | None = None,
    mean_abundance: np.ndarray | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Channel A: Design-Centered Prognostic Control Variate Clustered Inference (PCV-CR2).

    In outcome mode, estimates the weighted least-squares treatment slope on
    ``Z_adj = Y - lambda_g * M_c`` across design ``[strata_indicators, T]`` with
    Bell-McCaffrey CR2 variance and exact Satterthwaite df. Under complete equal-weight
    randomization within strata (or external pre-treatment ``lambda_g``), ``beta`` is
    exactly unbiased under ``H_0`` for arbitrary (even adversarial or sign-flipped)
    ``M_pred``.

    In score mode (``U_raw``, ``W_cl``), solves the independent scalar cluster score
    equation ``sum_p (U_{g, p}^{PCV} - beta_g W_{g, p}) = 0`` (with optional
    ``n_nuisance_params >= 0`` when scores were pre-centered by nuisance parameters).
    """
    alpha_f = _validate_alpha(alpha)
    if eb_mode not in ("none", "matrix_eb"):
        raise ValueError(f"eb_mode must be 'none' or 'matrix_eb', got {eb_mode!r}.")
    if len(lambda_bounds) != 2 or not (
        math.isfinite(float(lambda_bounds[0]))
        and math.isfinite(float(lambda_bounds[1]))
        and float(lambda_bounds[0]) <= float(lambda_bounds[1])
    ):
        raise ValueError(f"lambda_bounds must be finite (min, max) with min <= max, got {lambda_bounds!r}.")
    if not math.isfinite(float(ridge_eps)) or float(ridge_eps) < 0.0:
        raise ValueError(f"ridge_eps must be finite and >= 0, got {ridge_eps!r}.")
    n_nuis_i = _validate_positive_int(n_nuisance_params, "n_nuisance_params", minimum=0)

    has_y = Y is not None
    has_u = U_raw is not None or W_cl is not None
    if has_y == has_u:
        raise ValueError("Provide either outcome matrix Y OR pre-computed (U_raw, W_cl), not both/neither.")
    if has_u and (U_raw is None or W_cl is None):
        raise ValueError("Score mode requires both U_raw and W_cl.")

    if lambda_mode is None:
        mode_use = "external" if (Y_pre is not None or lambda_values is not None) else "symmetric_invariant"
    else:
        if lambda_mode not in ("symmetric_invariant", "external"):
            raise ValueError(
                f"lambda_mode must be 'symmetric_invariant' or 'external', got {lambda_mode!r}."
            )
        mode_use = lambda_mode

    T_arr = np.asarray(T, dtype=np.float64).reshape(-1)
    if T_arr.ndim != 1 or T_arr.size < 3 or not np.all(np.isfinite(T_arr)):
        raise ValueError(f"T must be a finite 1D array with at least 3 units/clusters, got shape {T_arr.shape}.")
    N_in = T_arr.size

    def _resolve_external_lambda(G: int, M_cur: np.ndarray) -> np.ndarray:
        lam_min, lam_max = float(lambda_bounds[0]), float(lambda_bounds[1])
        if lambda_values is not None:
            lv = np.asarray(lambda_values, dtype=np.float64)
            if lv.ndim == 0:
                out = np.full(G, float(lv), dtype=np.float64)
            elif lv.shape == (G,):
                out = lv.copy()
            else:
                raise ValueError(f"lambda_values must be scalar or shape ({G},), got {lv.shape}.")
            if not np.all(np.isfinite(out)):
                raise ValueError("lambda_values must be finite.")
            return np.clip(out, lam_min, lam_max)

        if Y_pre is None:
            raise ValueError("lambda_mode='external' requires Y_pre or lambda_values.")
        Yp = np.asarray(Y_pre, dtype=np.float64)
        if Yp.ndim == 1:
            Yp = Yp[None, :]
        if Yp.ndim != 2 or Yp.shape[0] != G or Yp.shape[1] < 2:
            raise ValueError(f"Y_pre must have shape ({G}, N_pre>=2), got {Yp.shape}.")
        if M_pre is None:
            if Yp.shape[1] != M_cur.shape[1]:
                raise ValueError("M_pre must be provided when Y_pre.shape[1] != M_pred.shape[1].")
            Mp = M_cur
        else:
            Mp = np.asarray(M_pre, dtype=np.float64)
            if Mp.ndim == 1:
                Mp = np.broadcast_to(Mp[None, :], Yp.shape).copy()
            if Mp.shape != Yp.shape:
                raise ValueError(f"M_pre shape {Mp.shape} must match Y_pre shape {Yp.shape}.")
        if not np.all(np.isfinite(Yp)) or not np.all(np.isfinite(Mp)):
            raise ValueError("Y_pre and M_pre must contain only finite entries.")
        Yp_c = Yp - np.mean(Yp, axis=1, keepdims=True)
        Mp_c = Mp - np.mean(Mp, axis=1, keepdims=True)
        w_pre = np.ones(Yp.shape[1], dtype=np.float64)
        lam_ext, _, _ = _fit_t_invariant_lambda(
            Yp_c,
            Mp_c,
            w_pre,
            df_lam=max(Yp.shape[1] - 2, 1),
            ridge_eps=float(ridge_eps),
            lambda_bounds=lambda_bounds,
            eb_shrink=(Yp.shape[1] < 10 and G >= 5),
        )
        return lam_ext

    # -------------------------------------------------------------------------
    # Branch 1: Pre-computed Cluster Score Mode (U_raw, W_cl)
    # -------------------------------------------------------------------------
    if has_u:
        U_arr = np.asarray(U_raw, dtype=np.float64)
        W_arr = np.asarray(W_cl, dtype=np.float64)
        if U_arr.ndim == 1:
            U_arr = U_arr[None, :]
            W_arr = W_arr[None, :]
        if U_arr.ndim != 2 or W_arr.shape != U_arr.shape:
            raise ValueError(
                f"U_raw and W_cl must be 2D arrays of matching shape (G, P), got {U_arr.shape}, {W_arr.shape}."
            )
        G, P = U_arr.shape
        if P != N_in:
            raise ValueError(f"T length {N_in} must match cluster count P={P}.")
        if not np.all(np.isfinite(U_arr)) or not np.all(np.isfinite(W_arr)) or np.any(W_arr <= 0.0):
            raise ValueError("U_raw must be finite and W_cl must be finite and strictly positive.")

        M_arr = np.asarray(M_pred, dtype=np.float64)
        if M_arr.ndim == 1:
            if M_arr.shape[0] != P:
                raise ValueError(f"1D M_pred length {M_arr.shape[0]} must match P={P}.")
            M_arr = np.broadcast_to(M_arr[None, :], (G, P)).copy()
        elif M_arr.shape != (G, P):
            raise ValueError(f"M_pred shape {M_arr.shape} must match (G, P)=({G}, {P}).")
        if not np.all(np.isfinite(M_arr)):
            raise ValueError("M_pred must contain only finite entries.")

        strata_ids, n_strata = _encode_groups(strata, P, "strata")
        w_unit = np.ones(P, dtype=np.float64)

        if T_mean is None:
            T_tilde = _stratum_center(T_arr[None, :], strata_ids, n_strata, w_unit)[0]
        else:
            tm = np.asarray(T_mean, dtype=np.float64)
            if tm.ndim == 0:
                T_tilde = T_arr - float(tm)
            elif tm.shape == (P,):
                T_tilde = T_arr - tm
            else:
                raise ValueError(f"T_mean must be scalar or shape ({P},), got {tm.shape}.")
            if not np.all(np.isfinite(T_tilde)):
                raise ValueError("T_mean must be finite.")

        M_c = _stratum_center(M_arr, strata_ids, n_strata, w_unit)
        U_prog = M_c * T_tilde[None, :]

        if mode_use == "external":
            lam_hat = _resolve_external_lambda(G, M_arr)
            lam_pool = float(np.median(lam_hat)) if G > 0 else 0.0
            w_df_pen = np.zeros(G, dtype=np.float64)
        else:
            # Strict T-invariance guard: dropping zero-T_tilde columns would make training
            # subset depend on T! Require strictly non-zero T_tilde on all P clusters.
            t_scale = max(float(np.max(np.abs(T_tilde))), 1e-300)
            if np.any(np.abs(T_tilde) <= 1e-12 * t_scale):
                raise ValueError(
                    "Score-mode lambda_mode='symmetric_invariant' requires all clusters to have "
                    "non-zero centered treatment T_tilde (otherwise excluding zero-T clusters "
                    "breaks T-invariance). Use lambda_mode='external' or outcome mode Y instead."
                )
            eta_raw = U_arr / T_tilde[None, :]
            eta_c = _stratum_center(eta_raw, strata_ids, n_strata, w_unit)
            df_lam = max(P - n_strata - 1, 1)
            lam_hat, lam_pool, w_df_pen = _fit_t_invariant_lambda(
                eta_c,
                M_c,
                w_unit,
                df_lam=df_lam,
                ridge_eps=float(ridge_eps),
                lambda_bounds=lambda_bounds,
                eb_shrink=True,
            )

        U_pcv = U_arr - lam_hat[:, None] * U_prog
        I_tot = np.sum(W_arr, axis=1)
        beta_raw = np.sum(U_arr, axis=1) / I_tot
        beta = np.sum(U_pcv, axis=1) / I_tot

        R_score = U_pcv - beta[:, None] * W_arr
        h_mat = W_arr / I_tot[:, None]

        # Cancellation-free leave-one-out leverage complement: 1 - h_p = (sum_{q != p} W_q) / I_tot
        W_other = np.empty_like(W_arr)
        for p in range(P):
            W_other[:, p] = np.sum(W_arr[:, np.arange(P) != p], axis=1)
        one_minus_h = W_other / I_tot[:, None]
        # Flag any gene where a single cluster carries essentially 100% of information (unreplicated)
        unrep_g = np.any(one_minus_h <= 1e-10, axis=1)
        safe_omh = np.where(one_minus_h > 1e-10, one_minus_h, 1.0)

        cr2_scores = (R_score / np.sqrt(safe_omh)) / I_tot[:, None]
        v_cr2_raw = np.sum(cr2_scores * cr2_scores, axis=1)

        # Exact cancellation-free Satterthwaite trace tr(Q^2) via prefix sum of positive terms!
        # Q_{pp} = h_p, Q_{pq} = -r_p * r_q for p != q where r_p = h_p / sqrt(1 - h_p).
        # tr(Q^2) = sum_p h_p^2 + 2 * sum_{p < q} (r_p^2 * r_q^2). ZERO subtraction!
        r2 = (h_mat * h_mat) / safe_omh
        off_diag_sum = np.zeros(G, dtype=np.float64)
        pref = np.zeros(G, dtype=np.float64)
        for p in range(P):
            off_diag_sum += r2[:, p] * pref
            pref += r2[:, p]
        tr_q2 = np.sum(h_mat * h_mat, axis=1) + 2.0 * off_diag_sum
        df_score = 1.0 / np.maximum(tr_q2, 1e-300)

        # Optional nuisance-parameter df & variance adjustment (e.g. n_nuisance_params=1 when pre-centered)
        if n_nuis_i > 0:
            df_bm_g = np.maximum(df_score - float(n_nuis_i), 1.0)
            nuis_inflate = df_score / df_bm_g
        else:
            df_bm_g = np.maximum(df_score, 1.0)
            nuis_inflate = np.ones(G, dtype=np.float64)

        df_base = np.maximum(df_bm_g - w_df_pen, 1.0)
        df_inflate = nuis_inflate * (df_bm_g / df_base)
        v_cr2 = v_cr2_raw * df_inflate
        v_model = 1.0 / I_tot
        testable_g = ~unrep_g

        eb_info = None
        if eb_mode == "matrix_eb" and int(np.sum(testable_g)) >= 10:
            eb_info = matrix_eb_cr2(
                v_cr2,
                v_model,
                df_base,
                mean_abundance=mean_abundance,
                cluster_scores=cr2_scores,
                eb_mask=testable_g,
                n_clusters=P,
            )
            v_use = np.asarray(eb_info["V_post"], dtype=np.float64)
            df_use = np.asarray(eb_info["df2_post"], dtype=np.float64)
        else:
            v_use = v_cr2
            df_use = df_base

        se_cr2 = np.where(testable_g, np.sqrt(np.maximum(v_use, 0.0)), np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_stat = np.where(testable_g & (se_cr2 > 0.0), beta / se_cr2, 0.0)
        p_vals = np.where(testable_g, np.asarray(t_sf_two_sided(t_stat, df_use), dtype=np.float64), 1.0)
        q_vals = np.where(testable_g, bh_adjust(np.where(testable_g, p_vals, np.nan)), 1.0)
        return {
            "beta": beta,
            "beta_raw": beta_raw,
            "se_cr2": se_cr2,
            "t_stat": t_stat,
            "df_eff": np.where(testable_g, df_use, 1.0),
            "p_values": p_vals,
            "q_values": q_vals,
            "rejected": testable_g & np.isfinite(q_vals) & (q_vals <= alpha_f),
            "testable": testable_g,
            "unreplicated": bool(np.any(unrep_g)),
            "lambda_hat": lam_hat,
            "lambda_pool": float(lam_pool),
            "lambda_mode": mode_use,
            "U_pcv": U_pcv,
            "U_prog": U_prog,
            "n_clusters": int(P),
            "eb_info": eb_info,
        }

    # -------------------------------------------------------------------------
    # Branch 2: Outcome Matrix Mode (Y, T, M_pred)
    # -------------------------------------------------------------------------
    Y_arr = np.asarray(Y, dtype=np.float64)
    if Y_arr.ndim == 1:
        Y_arr = Y_arr[None, :]
    if Y_arr.ndim != 2 or Y_arr.shape[1] != N_in:
        raise ValueError(f"Y must have shape (G, N={N_in}), got {Y_arr.shape}.")
    G, N = Y_arr.shape
    if not np.all(np.isfinite(Y_arr)):
        raise ValueError("Y must contain only finite entries.")

    M_arr = np.asarray(M_pred, dtype=np.float64)
    if M_arr.ndim == 1:
        if M_arr.shape[0] != N:
            raise ValueError(f"1D M_pred length {M_arr.shape[0]} must match N={N}.")
        M_arr = np.broadcast_to(M_arr[None, :], (G, N)).copy()
    elif M_arr.shape != (G, N):
        raise ValueError(f"M_pred shape {M_arr.shape} must match Y shape ({G}, {N}).")
    if not np.all(np.isfinite(M_arr)):
        raise ValueError("M_pred must contain only finite entries.")

    if weights is None:
        w_in = np.ones(N, dtype=np.float64)
    else:
        w_in = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w_in.shape != (N,) or not np.all(np.isfinite(w_in)) or np.any(w_in <= 0.0):
            raise ValueError(f"weights must be finite strictly positive length {N}.")

    if clusters is None:
        cl_ids = np.arange(N, dtype=np.int64)
        P = N
    else:
        cl_ids, P = _encode_groups(clusters, N, "clusters")
        if P < 3:
            raise ValueError(f"pcv_cr2 requires at least 3 unique clusters, got P={P}.")

    strata_ids, n_strata = _encode_groups(strata, N, "strata")

    between_cluster = (P == N)
    if P < N:
        between_cluster = True
        for p in range(P):
            idx_p = np.flatnonzero(cl_ids == p)
            tp = T_arr[idx_p]
            sp = strata_ids[idx_p]
            if float(np.max(tp) - np.min(tp)) > 1e-10 or int(np.max(sp) - np.min(sp)) > 0:
                between_cluster = False
                break

    if between_cluster and P < N:
        Y_work = np.empty((G, P), dtype=np.float64)
        M_work = np.empty((G, P), dtype=np.float64)
        T_work = np.empty(P, dtype=np.float64)
        w_work = np.empty(P, dtype=np.float64)
        s_work = np.empty(P, dtype=np.int64)
        tm_work: np.ndarray | None = None
        if T_mean is not None:
            tm_arr = np.broadcast_to(np.asarray(T_mean, dtype=np.float64), (N,))
            tm_work = np.empty(P, dtype=np.float64)
        for p in range(P):
            idx_p = np.flatnonzero(cl_ids == p)
            wp = w_in[idx_p]
            ws = float(np.sum(wp))
            w_work[p] = ws
            Y_work[:, p] = (Y_arr[:, idx_p] @ wp) / ws
            M_work[:, p] = (M_arr[:, idx_p] @ wp) / ws
            T_work[p] = float(T_arr[idx_p[0]])
            s_work[p] = int(strata_ids[idx_p[0]])
            if tm_work is not None:
                tm_work[p] = float(np.dot(tm_arr[idx_p], wp) / ws)
        cl_work = np.arange(P, dtype=np.int64)
        N_work = P
    else:
        Y_work = Y_arr
        M_work = M_arr
        T_work = T_arr
        w_work = w_in
        s_work = strata_ids
        cl_work = cl_ids
        N_work = N
        if T_mean is None:
            tm_work = None
        else:
            tm_arr = np.asarray(T_mean, dtype=np.float64)
            if tm_arr.ndim == 0:
                tm_work = np.full(N_work, float(tm_arr), dtype=np.float64)
            elif tm_arr.shape == (N_work,):
                tm_work = tm_arr.copy()
            else:
                raise ValueError(f"T_mean must be scalar or shape ({N_work},), got {tm_arr.shape}.")

    # Keep T_work (stratum-centered only by stratum intercepts) as the exact WLS treatment column
    # so beta_raw always estimates the true treatment slope on T (never distorted by varying T_mean!).
    T_c = _stratum_center(T_work[None, :], s_work, n_strata, w_work)[0]
    if float(np.sum(w_work * T_c * T_c)) <= 0.0:
        raise ValueError("Treatment T has zero within-stratum variance.")
    if tm_work is not None and not np.all(np.isfinite(tm_work)):
        raise ValueError("T_mean must be finite.")

    X_des = np.zeros((N_work, n_strata + 1), dtype=np.float64)
    for s in range(n_strata):
        X_des[s_work == s, s] = 1.0
    X_des[:, n_strata] = T_c

    beta_op, Ur_proj, cluster_ops, df_bm, v_model_factor, unreplicated = _bell_mccaffrey_cr2_linear(
        X_des, w_work, cl_work, P, contrast_idx=n_strata
    )

    # Stratum-centered Y and M (strictly T-invariant!)
    Y_c = _stratum_center(Y_work, s_work, n_strata, w_work)
    M_c = _stratum_center(M_work, s_work, n_strata, w_work)

    if mode_use == "external":
        lam_hat = _resolve_external_lambda(G, M_arr)
        lam_pool = float(np.median(lam_hat)) if G > 0 else 0.0
        w_df_pen = np.zeros(G, dtype=np.float64)
    else:
        # Pre-randomization cluster df (depends ONLY on P and n_strata — ZERO dependence on T!)
        df_lam = max(P - n_strata - 1, 1)
        lam_hat, lam_pool, w_df_pen = _fit_t_invariant_lambda(
            Y_c,
            M_c,
            w_work,
            df_lam=df_lam,
            ridge_eps=float(ridge_eps),
            lambda_bounds=lambda_bounds,
            eb_shrink=True,
        )

    Z_adj = Y_work - lam_hat[:, None] * M_c
    beta_raw = Y_work @ beta_op
    beta = Z_adj @ beta_op

    # Weighted residuals e_g = (I - U_r U_r^T) (W^{1/2} Z_adj_g) in O(G * N * r) without N x N matrix
    sqrt_w = np.sqrt(w_work)
    Zw = Z_adj * sqrt_w[None, :]
    E_res = Zw - (Zw @ Ur_proj) @ Ur_proj.T

    U_cr2 = np.empty((G, P), dtype=np.float64)
    U_pcv_out = np.empty((G, P), dtype=np.float64)
    U_prog_out = np.empty((G, P), dtype=np.float64)
    for p, (idx_p, a_p, A_p) in enumerate(cluster_ops):
        w_p_op = A_p @ a_p
        U_cr2[:, p] = E_res[:, idx_p] @ w_p_op
        b_op_p = beta_op[idx_p]
        U_pcv_out[:, p] = Z_adj[:, idx_p] @ b_op_p
        U_prog_out[:, p] = M_c[:, idx_p] @ b_op_p

    if unreplicated:
        return {
            "beta": beta,
            "beta_raw": beta_raw,
            "se_cr2": np.full(G, np.inf, dtype=np.float64),
            "t_stat": np.zeros(G, dtype=np.float64),
            "df_eff": np.ones(G, dtype=np.float64),
            "p_values": np.ones(G, dtype=np.float64),
            "q_values": np.ones(G, dtype=np.float64),
            "rejected": np.zeros(G, dtype=bool),
            "testable": np.zeros(G, dtype=bool),
            "unreplicated": True,
            "lambda_hat": lam_hat,
            "lambda_pool": float(lam_pool),
            "lambda_mode": mode_use,
            "U_pcv": U_pcv_out,
            "U_prog": U_prog_out,
            "n_clusters": int(P),
            "eb_info": None,
        }

    df_base = np.maximum(df_bm - w_df_pen, 1.0)
    df_inflate = df_bm / df_base
    v_cr2 = np.sum(U_cr2 * U_cr2, axis=1) * df_inflate

    eb_info = None
    if eb_mode == "matrix_eb" and G >= 10:
        if working_var is not None:
            wv = np.asarray(working_var, dtype=np.float64).reshape(-1)
            if wv.shape != (G,) or not np.all(np.isfinite(wv)) or np.any(wv <= 0.0):
                raise ValueError(f"working_var must be finite strictly positive of shape ({G},).")
            v_model = wv * v_model_factor
        else:
            # Scale-equivariant constant working variance in outcome-squared units
            pos_v = v_cr2[np.isfinite(v_cr2) & (v_cr2 > 0.0)]
            v_scale = float(np.median(pos_v)) if pos_v.size > 0 else max(v_model_factor, 1e-300)
            v_model = np.full(G, v_scale, dtype=np.float64)
        eb_info = matrix_eb_cr2(
            v_cr2,
            v_model,
            df_base,
            mean_abundance=mean_abundance,
            cluster_scores=U_cr2,
            n_clusters=P,
        )
        v_use = np.asarray(eb_info["V_post"], dtype=np.float64)
        df_use = np.asarray(eb_info["df2_post"], dtype=np.float64)
    else:
        v_use = v_cr2
        df_use = df_base

    se_cr2 = np.sqrt(np.maximum(v_use, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = np.where(se_cr2 > 0.0, beta / se_cr2, 0.0)
    p_vals = np.asarray(t_sf_two_sided(t_stat, df_use), dtype=np.float64)
    q_vals = bh_adjust(p_vals)

    return {
        "beta": beta,
        "beta_raw": beta_raw,
        "se_cr2": se_cr2,
        "t_stat": t_stat,
        "df_eff": df_use,
        "p_values": p_vals,
        "q_values": q_vals,
        "rejected": np.isfinite(q_vals) & (q_vals <= alpha_f),
        "testable": np.ones(G, dtype=bool),
        "unreplicated": False,
        "lambda_hat": lam_hat,
        "lambda_pool": float(lam_pool),
        "lambda_mode": mode_use,
        "U_pcv": U_pcv_out,
        "U_prog": U_prog_out,
        "n_clusters": int(P),
        "eb_info": eb_info,
    }


# =============================================================================
# Channel B1: Block-Grouped Cross-Fitted 2D Covariate AI-IHW (ai_ihw_adjust)
# =============================================================================


def _storey_pi0_conservative(p_vals: np.ndarray, lam: float = 0.5) -> float:
    """Conservative finite-sample Storey pi0 estimator with +1 numerator safeguard."""
    n = p_vals.size
    if n == 0:
        return 1.0
    n_hi = int(np.sum(p_vals > lam))
    return float(min(1.0, (1.0 + float(n_hi)) / ((1.0 - lam) * float(n + 1))))


def _bin_homogeneity_pvalue(
    p_train: np.ndarray,
    bin_train: np.ndarray,
    n_bins: int,
    screen_alpha: float = 0.05,
) -> float:
    """Training-fold-only sparse-safe Pearson chi^2 homogeneity p-value across covariate bins.

    Tests H_0: P(p <= screen_alpha | bin = b) is identical across bins strictly inside I_{-k}.
    Requires >= 5 total hits and merges bins with expected hits < 1.0 before computing the
    asymptotic chi^2 statistic so single-hit sparse tables cannot falsely trigger the screen.
    """
    if n_bins < 2 or p_train.size < 2 * n_bins:
        return 1.0
    hits = (p_train <= screen_alpha).astype(np.float64)
    n_b = np.bincount(bin_train, minlength=n_bins).astype(np.float64)
    o_b = np.bincount(bin_train, weights=hits, minlength=n_bins).astype(np.float64)
    valid = n_b > 0.0
    n_v = n_b[valid]
    o_v = o_b[valid]
    if n_v.size < 2:
        return 1.0
    n_tot = float(np.sum(n_v))
    o_tot = float(np.sum(o_v))
    if o_tot < 5.0 or o_tot >= n_tot:
        return 1.0
    p_bar = o_tot / n_tot

    # Merge bins with expected hits < 1.0 into their nearest neighbor to prevent sparse chi^2 blow-up
    n_list = n_v.tolist()
    o_list = o_v.tolist()
    while len(n_list) >= 2:
        exp_list = [nv * p_bar for nv in n_list]
        smallest = int(np.argmin(exp_list))
        if exp_list[smallest] >= 1.0:
            break
        if smallest == 0:
            tgt = 1
        elif smallest == len(n_list) - 1:
            tgt = smallest - 1
        else:
            tgt = smallest - 1 if n_list[smallest - 1] <= n_list[smallest + 1] else smallest + 1
        n_list[tgt] += n_list[smallest]
        o_list[tgt] += o_list[smallest]
        n_list.pop(smallest)
        o_list.pop(smallest)

    if len(n_list) < 2:
        return 1.0
    n_arr = np.asarray(n_list, dtype=np.float64)
    o_arr = np.asarray(o_list, dtype=np.float64)
    exp_arr = n_arr * p_bar
    denom = exp_arr * (1.0 - p_bar)
    chi2_stat = float(np.sum(((o_arr - exp_arr) ** 2) / np.maximum(denom, 1e-12)))
    return float(chi2_sf(chi2_stat, float(n_arr.size - 1)))


def _block_fold_partition(
    block_ids: np.ndarray,
    n_folds: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Deterministically partition hypotheses into balanced block-grouped folds."""
    uniq_blocks, inv_blk, counts_blk = np.unique(block_ids, return_inverse=True, return_counts=True)
    n_blocks = uniq_blocks.size
    eff_folds = min(n_folds, n_blocks)
    if eff_folds < 2:
        return np.zeros(block_ids.size, dtype=np.int64), 1

    jitter = rng.random(n_blocks)
    order = np.lexsort((jitter, -counts_blk))
    fold_sizes = np.zeros(eff_folds, dtype=np.int64)
    block_fold = np.empty(n_blocks, dtype=np.int64)
    for b_idx in order:
        target = int(np.argmin(fold_sizes))
        block_fold[b_idx] = target
        fold_sizes[target] += int(counts_blk[b_idx])
    return block_fold[inv_blk], eff_folds


def _assign_2d_ai_bins(
    log_mu0: np.ndarray,
    abs_fm: np.ndarray,
    *,
    n_bins_mu: int | None,
    n_bins_fm: int | None,
    min_bin_size: int,
    min_fm_bin_size: int,
    n_folds: int,
) -> tuple[np.ndarray, int, np.ndarray, int]:
    """Stratify testable hypotheses into 1D abundance bins and 2D (log_mu0, |fm|) bins."""
    n = log_mu0.size
    mu_bins, n_mu_1d = _assign_covariate_bins(
        log_mu0,
        n_bins=n_bins_mu if n_bins_mu is not None else min(6, max(2, n // max(min_bin_size, 20))),
        min_bin_size=min_bin_size,
        n_folds=n_folds,
    )

    zero_mask = abs_fm <= 1e-12
    pos_mask = ~zero_mask
    n_pos = int(np.sum(pos_mask))
    n_zero = int(np.sum(zero_mask))
    min_pos_req = max(min_fm_bin_size, 2 * n_folds)

    if n_pos < min_pos_req or int(np.unique(abs_fm).size) < 2:
        return mu_bins, n_mu_1d, mu_bins, n_mu_1d

    if n_zero >= int(0.30 * n) and n_zero >= max(min_bin_size, 2 * n_folds):
        mu_zero, n_mu_z = _assign_covariate_bins(
            log_mu0[zero_mask],
            n_bins=n_bins_mu if n_bins_mu is not None else min(4, max(2, n_zero // max(min_bin_size, 20))),
            min_bin_size=min_bin_size,
            n_folds=n_folds,
        )
        max_fm_b = n_bins_fm if n_bins_fm is not None else min(3, max(1, n_pos // min_pos_req))
        if max_fm_b >= 2 and int(np.unique(abs_fm[pos_mask]).size) >= 2:
            fm_pos, n_fm_p = _assign_covariate_bins(
                abs_fm[pos_mask],
                n_bins=max_fm_b,
                min_bin_size=min_pos_req,
                n_folds=n_folds,
            )
        else:
            fm_pos = np.zeros(n_pos, dtype=np.int64)
            n_fm_p = 1

        bins_2d = np.empty(n, dtype=np.int64)
        bins_2d[zero_mask] = mu_zero
        bins_2d[pos_mask] = n_mu_z + fm_pos
        return bins_2d, n_mu_z + n_fm_p, mu_bins, n_mu_1d

    target_fm = n_bins_fm if n_bins_fm is not None else min(4, max(2, n // max(min_bin_size * 2, 40)))
    fm_bins, n_fm_act = _assign_covariate_bins(
        abs_fm,
        n_bins=target_fm,
        min_bin_size=max(min_fm_bin_size, 2 * n_folds),
        n_folds=n_folds,
    )
    if n_fm_act < 2:
        return mu_bins, n_mu_1d, mu_bins, n_mu_1d

    bins_2d = np.empty(n, dtype=np.int64)
    cur_id = 0
    for fb in range(n_fm_act):
        mask_f = fm_bins == fb
        cnt_f = int(np.sum(mask_f))
        sub_target = (
            min(n_bins_mu, max(1, cnt_f // max(min_bin_size, 2 * n_folds)))
            if n_bins_mu is not None
            else min(3, max(1, cnt_f // max(min_bin_size, 2 * n_folds)))
        )
        if sub_target >= 2:
            sub_b, n_sub = _assign_covariate_bins(
                log_mu0[mask_f],
                n_bins=sub_target,
                min_bin_size=max(min_bin_size // 2, 2 * n_folds),
                n_folds=n_folds,
            )
            bins_2d[mask_f] = cur_id + sub_b
            cur_id += n_sub
        else:
            bins_2d[mask_f] = cur_id
            cur_id += 1
    return bins_2d, cur_id, mu_bins, n_mu_1d


def _eval_candidate_nested_cv(
    p_train: np.ndarray,
    bin_train: np.ndarray,
    inner_folds: np.ndarray,
    n_inner: int,
    n_bins: int,
    alpha: float,
) -> tuple[float, int]:
    """Select best shrinkage eta in _ETA_GRID via inner CV, returning (best_eta, best_rej)."""
    if n_bins < 2 or n_inner < 2:
        return 1.0, _count_bh_rejections(p_train, alpha)

    n_train = p_train.size
    n_eta = len(_ETA_GRID)
    w_oof = np.ones((n_eta, n_train), dtype=np.float64)

    for j in range(n_inner):
        val_m = inner_folds == j
        tr_m = ~val_m
        if not np.any(val_m) or not np.any(tr_m):
            continue
        w_raw_j = _waterfill_grenander_weights(p_train[tr_m], bin_train[tr_m], n_bins, alpha)
        bin_val = bin_train[val_m]
        for e_idx, eta in enumerate(_ETA_GRID):
            if eta == 1.0:
                w_oof[e_idx, val_m] = 1.0
            else:
                w_reg = (1.0 - eta) * w_raw_j + eta
                w_oof[e_idx, val_m] = _normalize_fold_weights(w_reg[bin_val])

    best_eta = 1.0
    best_rej = -1
    for e_idx in range(n_eta - 1, -1, -1):
        eta = _ETA_GRID[e_idx]
        p_w = _weighted_pvalues(p_train, w_oof[e_idx])
        rej = _count_bh_rejections(p_w, alpha)
        if rej > best_rej:
            best_rej = rej
            best_eta = eta
    return best_eta, best_rej


def ai_ihw_adjust(
    p_values: np.ndarray,
    log_mu0: np.ndarray,
    fm_scores: np.ndarray,
    block_ids: np.ndarray | None = None,
    alpha: float = 0.05,
    *,
    n_folds: int = 5,
    n_bins_mu: int | None = None,
    n_bins_fm: int | None = None,
    min_bin_size: int = 100,
    min_fm_bin_size: int = 25,
    testable: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Channel B1: Block-Grouped Cross-Fitted 2D Covariate AI-IHW.

    Performs cross-fitted Grenander water-filling IHW over the 2D null-ancillary
    covariate ``Z_g = (log_mu0_g, |fm_scores_g|)`` with:
      1. Block-grouped folds when ``block_ids`` (e.g. chromosomes, pathways, gene
         modules) are supplied, preventing cross-gene block leakage across folds.
      2. Training-fold-only sparse-safe homogeneity screening, conservative Storey
         ``pi0`` upper-null damping, and hierarchical nested-CV selection
         (``uniform`` > ``abundance_1d`` > ``joint_2d``).
      3. Exact held-out fold mean-1 weight normalization without inspecting held-out
         p-values.

    Notes
    -----
    Like ``quickmaffs.ihw.ihw_adjust``, this procedure uses uncensored cross-fitted
    pooled weighted Benjamini-Hochberg; exact finite-sample FDR control under
    arbitrary worst-case dependence requires Benjamini-Yekutieli or e-BH
    (``quickmaffs.anytime.e_bh_adjust``).
    """
    for nm, val in (
        ("p_values", p_values),
        ("log_mu0", log_mu0),
        ("fm_scores", fm_scores),
        ("block_ids", block_ids),
        ("testable", testable),
    ):
        if val is not None and np.ma.is_masked(val):
            raise ValueError(f"{nm} contains masked entries.")

    p = np.asarray(p_values, dtype=np.float64)
    if np.any(np.isinf(p)) or np.any(np.isfinite(p) & ((p < 0.0) | (p > 1.0))):
        raise ValueError("p_values must be in [0, 1] or NaN.")

    mu0 = np.asarray(log_mu0, dtype=np.float64)
    fm = np.asarray(fm_scores, dtype=np.float64)
    if mu0.shape != p.shape:
        raise ValueError(f"log_mu0 shape {mu0.shape} must match p_values shape {p.shape}.")
    if fm.shape != p.shape:
        raise ValueError(f"fm_scores shape {fm.shape} must match p_values shape {p.shape}.")

    alpha_f = _validate_alpha(alpha)
    n_folds_i = _validate_positive_int(n_folds, "n_folds", minimum=2)
    min_bin_i = _validate_positive_int(min_bin_size, "min_bin_size", minimum=5)
    min_fm_i = _validate_positive_int(min_fm_bin_size, "min_fm_bin_size", minimum=5)
    n_b_mu = None if n_bins_mu is None else _validate_positive_int(n_bins_mu, "n_bins_mu", minimum=1)
    n_b_fm = None if n_bins_fm is None else _validate_positive_int(n_bins_fm, "n_bins_fm", minimum=1)
    seed_i = _validate_positive_int(seed, "seed", minimum=0)

    shape = p.shape
    p_flat = p.ravel()
    mu_flat = mu0.ravel()
    fm_flat = fm.ravel()
    active = np.isfinite(p_flat)

    if testable is not None:
        raw_t = np.asarray(testable)
        if raw_t.shape != shape:
            raise ValueError(f"testable shape {raw_t.shape} must match p_values shape {shape}.")
        active = active & _validate_bool_mask(raw_t, "testable", p_flat.size)

    blk_flat: np.ndarray | None = None
    if block_ids is not None:
        b_arr = np.asarray(block_ids)
        if b_arr.shape != shape and b_arr.ravel().size != p_flat.size:
            raise ValueError(f"block_ids size {b_arr.size} must match p_values size {p_flat.size}.")
        blk_flat = b_arr.ravel()

    n_test = int(np.sum(active))
    q_out = np.full(p_flat.size, np.nan, dtype=np.float64)
    w_out = np.full(p_flat.size, np.nan, dtype=np.float64)
    pw_out = np.full(p_flat.size, np.nan, dtype=np.float64)
    bin_out = np.full(p_flat.size, -1, dtype=np.int64)
    fold_out = np.full(p_flat.size, -1, dtype=np.int64)

    def _fallback(pi0_est: float = 1.0) -> dict[str, Any]:
        if n_test > 0:
            p_act = p_flat[active]
            w_out[active] = 1.0
            pw_out[active] = p_act
            q_out[active] = bh_adjust(p_act)
            bin_out[active] = 0
            fold_out[active] = 0
        q_sh = q_out.reshape(shape)
        return {
            "q_ihw": q_sh,
            "weights": w_out.reshape(shape),
            "rejected": np.isfinite(q_sh) & (q_sh <= alpha_f),
            "p_weighted": pw_out.reshape(shape),
            "bin_ids": bin_out.reshape(shape),
            "fold_ids": fold_out.reshape(shape),
            "n_bins": 1 if n_test > 0 else 0,
            "alpha": alpha_f,
            "used_fallback": True,
            "mode_selected": "uniform",
            "pi0_hat": float(pi0_est),
            "weight_variance": 0.0,
        }

    if n_test == 0:
        return _fallback(1.0)

    p_act = p_flat[active]
    pi0_global = _storey_pi0_conservative(p_act)
    mu_act = mu_flat[active].copy()
    fm_act = fm_flat[active].copy()

    fin_mu = np.isfinite(mu_act)
    if np.any(fin_mu):
        mu_act[~fin_mu] = float(np.median(mu_act[fin_mu]))
    else:
        mu_act[:] = 0.0
    fm_act = np.where(np.isfinite(fm_act), np.abs(fm_act), 0.0)

    bins_2d, n_2d, bins_1d, n_1d = _assign_2d_ai_bins(
        mu_act,
        fm_act,
        n_bins_mu=n_b_mu,
        n_bins_fm=n_b_fm,
        min_bin_size=min_bin_i,
        min_fm_bin_size=min_fm_i,
        n_folds=n_folds_i,
    )
    if n_2d < 2 and n_1d < 2:
        return _fallback(pi0_global)

    rng = np.random.default_rng(seed_i)
    if blk_flat is not None:
        fold_ids, eff_folds = _block_fold_partition(blk_flat[active], n_folds_i, rng)
        if eff_folds < 2:
            return _fallback(pi0_global)
    else:
        eff_folds = n_folds_i
        fold_ids = _stratified_fold_partition(bins_2d if n_2d >= 2 else bins_1d, max(n_2d, n_1d), eff_folds, rng)

    w_act = np.ones(n_test, dtype=np.float64)
    fold_modes: list[str] = []

    for k in range(eff_folds):
        hold_m = fold_ids == k
        train_m = ~hold_m
        p_tr = p_act[train_m]
        b2_tr = bins_2d[train_m]
        b1_tr = bins_1d[train_m]

        pi0_tr = _storey_pi0_conservative(p_tr)
        rej_unif_tr = _count_bh_rejections(p_tr, alpha_f)

        screen_a = min(0.10, max(alpha_f, 0.05))
        p_hom_1d = _bin_homogeneity_pvalue(p_tr, b1_tr, n_1d, screen_alpha=screen_a) if n_1d >= 2 else 1.0
        p_hom_2d = (
            _bin_homogeneity_pvalue(p_tr, b2_tr, n_2d, screen_alpha=screen_a)
            if (n_2d >= 2 and (n_2d != n_1d or not np.array_equal(bins_2d, bins_1d)))
            else 1.0
        )

        # Conservative Storey pi0 gain gate: require >= 3 rejections when overwhelmingly null (>= 99%)
        if pi0_tr >= 0.99 and rej_unif_tr == 0:
            min_gain_req = 3
        else:
            min_gain_req = max(2, int(math.ceil(0.02 * float(rej_unif_tr))))

        if eff_folds >= 3:
            f_tr_orig = fold_ids[train_m]
            inner_f = np.where(f_tr_orig < k, f_tr_orig, f_tr_orig - 1)
            n_in = eff_folds - 1
        else:
            if blk_flat is not None:
                inner_f, n_in = _block_fold_partition(blk_flat[active][train_m], 2, rng)
            else:
                inner_f = _stratified_fold_partition(b2_tr if n_2d >= 2 else b1_tr, max(n_2d, n_1d), 2, rng)
                n_in = 2

        eta_1d, rej_1d = (
            _eval_candidate_nested_cv(p_tr, b1_tr, inner_f, n_in, n_1d, alpha_f)
            if (n_1d >= 2 and p_hom_1d <= 0.01)
            else (1.0, rej_unif_tr)
        )
        eta_2d, rej_2d = (
            _eval_candidate_nested_cv(p_tr, b2_tr, inner_f, n_in, n_2d, alpha_f)
            if (n_2d >= 2 and p_hom_2d <= 0.01 and (n_2d != n_1d or not np.array_equal(bins_2d, bins_1d)))
            else (1.0, rej_unif_tr)
        )

        best_mode = "uniform"
        best_rej = rej_unif_tr
        chosen_eta = 1.0
        chosen_bins_tr = b1_tr
        chosen_bins_hold = bins_1d[hold_m]
        chosen_n_bins = n_1d

        if eta_1d < 1.0 and rej_1d >= best_rej + min_gain_req:
            best_mode = "abundance_1d"
            best_rej = rej_1d
            chosen_eta = eta_1d
            chosen_bins_tr = b1_tr
            chosen_bins_hold = bins_1d[hold_m]
            chosen_n_bins = n_1d

        step_2d = max(2, int(math.ceil(0.02 * float(best_rej)))) if best_mode != "uniform" else min_gain_req
        if eta_2d < 1.0 and rej_2d >= best_rej + step_2d:
            best_mode = "joint_2d"
            best_rej = rej_2d
            chosen_eta = eta_2d
            chosen_bins_tr = b2_tr
            chosen_bins_hold = bins_2d[hold_m]
            chosen_n_bins = n_2d

        fold_modes.append(best_mode)
        if best_mode == "uniform" or chosen_eta >= 1.0:
            w_act[hold_m] = 1.0
        else:
            w_raw_k = _waterfill_grenander_weights(p_tr, chosen_bins_tr, chosen_n_bins, alpha_f)
            # Conservative Storey pi0 upper-null damping when training fold is >= 98% null
            storey_floor = 0.5 * max(0.0, (pi0_tr - 0.98) / 0.02) if pi0_tr > 0.98 else 0.0
            eta_eff = float(min(1.0, max(chosen_eta, storey_floor)))
            w_reg_k = (1.0 - eta_eff) * w_raw_k + eta_eff
            w_act[hold_m] = _normalize_fold_weights(w_reg_k[chosen_bins_hold])

    p_w_act = _weighted_pvalues(p_act, w_act)
    q_act = bh_adjust(p_w_act)

    w_out[active] = w_act
    pw_out[active] = p_w_act
    q_out[active] = q_act
    bin_out[active] = bins_2d
    fold_out[active] = fold_ids

    if all(m == "uniform" for m in fold_modes):
        summary_mode = "uniform"
    elif any(m == "joint_2d" for m in fold_modes):
        summary_mode = "joint_2d"
    else:
        summary_mode = "abundance_1d"

    q_sh = q_out.reshape(shape)
    return {
        "q_ihw": q_sh,
        "weights": w_out.reshape(shape),
        "rejected": np.isfinite(q_sh) & (q_sh <= alpha_f),
        "p_weighted": pw_out.reshape(shape),
        "bin_ids": bin_out.reshape(shape),
        "fold_ids": fold_out.reshape(shape),
        "n_bins": int(n_2d),
        "alpha": alpha_f,
        "used_fallback": False,
        "mode_selected": summary_mode,
        "pi0_hat": float(pi0_global),
        "weight_variance": float(np.var(w_act)),
    }


# =============================================================================
# Channel B2: Exact Student-t_nu Sign-Aware ai_eb_shrinkage & ai_mash_cr2
# =============================================================================


def _student_t_logpdf(x: np.ndarray, scale: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Exact log-density of scaled Student-t_df(0, scale^2) (handles df == inf)."""
    x_a = np.asarray(x, dtype=np.float64)
    s_a = np.asarray(scale, dtype=np.float64)
    nu_a = np.asarray(df, dtype=np.float64)
    out = np.empty_like(x_a, dtype=np.float64)
    gauss = np.isposinf(nu_a)
    if np.any(gauss):
        zg = x_a[gauss] / s_a[gauss]
        out[gauss] = -0.5 * (_LOG_2PI + 2.0 * np.log(s_a[gauss]) + zg * zg)
    fin = ~gauss
    if np.any(fin):
        nf = nu_a[fin]
        sf = s_a[fin]
        az = np.abs(x_a[fin]) / sf
        log_c = (
            _pure_lgamma_vec(0.5 * (nf + 1.0))
            - _pure_lgamma_vec(0.5 * nf)
            - 0.5 * (np.log(nf) + _LOG_PI)
            - np.log(sf)
        )
        # Overflow-safe log1p(z^2 / nu) even when |z| > 1e150
        huge = az > 1e140
        l1p = np.empty_like(az)
        if np.any(~huge):
            l1p[~huge] = np.log1p((az[~huge] * az[~huge]) / nf[~huge])
        if np.any(huge):
            l1p[huge] = 2.0 * np.log(az[huge]) - np.log(nf[huge])
        out[fin] = log_c - 0.5 * (nf + 1.0) * l1p
    return out


def _student_t_normal_conv_vec(
    b: np.ndarray,
    s: np.ndarray,
    nu: np.ndarray,
    m: np.ndarray,
    sig: np.ndarray,
    *,
    need_posterior: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized 1D Student-t_nu * N(m, sig^2) convolution and posterior moments.

    Integrates directly over ``beta in [m - 10*sig, m + 10*sig]`` using a 7-panel
    composite 12-point Gauss-Legendre rule with sorted breakpoints at
    ``{m - 10*sig, 0, b - 8*s, b - 2*s, b, b + 2*s, b + 8*s, m + 10*sig}`` clipped to
    the prior support.

    Properties:
      - Preserves exact polynomial Student-t_nu tails even at ``|b|/s = 1e6, df = 1``.
      - Resolves sharp Student-t peaks even when ``sig >> s``.
      - Splitting cleanly at ``beta == 0`` gives discontinuity-free ``P(beta > 0)``
        and ``P(beta < 0)``.
      - Uses exact closed-form Gaussian convolution whenever ``nu == inf``.
    """
    b_a = np.asarray(b, dtype=np.float64)
    s_a = np.asarray(s, dtype=np.float64)
    nu_a = np.asarray(nu, dtype=np.float64)
    m_a = np.broadcast_to(np.asarray(m, dtype=np.float64), b_a.shape)
    sig_a = np.broadcast_to(np.asarray(sig, dtype=np.float64), b_a.shape)
    n = b_a.size

    loglik = np.empty(n, dtype=np.float64)
    pm = np.zeros(n, dtype=np.float64)
    e_b2 = np.zeros(n, dtype=np.float64)
    p_pos = np.zeros(n, dtype=np.float64)
    p_neg = np.zeros(n, dtype=np.float64)

    gauss = np.isposinf(nu_a)
    if np.any(gauss):
        bg = b_a[gauss]
        sg2 = s_a[gauss] ** 2
        mg = m_a[gauss]
        vg = sig_a[gauss] ** 2
        tot_v = sg2 + vg
        diff = bg - mg
        loglik[gauss] = -0.5 * (_LOG_2PI + np.log(tot_v) + (diff * diff) / tot_v)
        if need_posterior:
            r = vg / tot_v
            mu_p = mg + r * diff
            var_p = r * sg2
            pm[gauss] = mu_p
            e_b2[gauss] = var_p + mu_p * mu_p
            sd_p = np.sqrt(np.maximum(var_p, 1e-300))
            zp = mu_p / sd_p
            p_pos[gauss] = _pure_norm_sf(-zp)
            p_neg[gauss] = _pure_norm_sf(zp)

    fin = ~gauss
    if np.any(fin):
        bf = b_a[fin]
        sf = s_a[fin]
        nf = nu_a[fin]
        mf = m_a[fin]
        sgf = sig_a[fin]
        n_f = bf.size

        lo = mf - 10.0 * sgf
        hi = mf + 10.0 * sgf
        # 8 sorted breakpoints -> 7 panels (includes 0 and likelihood peak brackets around b)
        bp = np.stack(
            [
                lo,
                np.clip(0.0, lo, hi),
                np.clip(bf - 8.0 * sf, lo, hi),
                np.clip(bf - 2.0 * sf, lo, hi),
                np.clip(bf, lo, hi),
                np.clip(bf + 2.0 * sf, lo, hi),
                np.clip(bf + 8.0 * sf, lo, hi),
                hi,
            ],
            axis=1,
        )  # (n_f, 8)
        bp.sort(axis=1)

        left = bp[:, :-1]  # (n_f, 7)
        right = bp[:, 1:]  # (n_f, 7)
        half = 0.5 * (right - left)  # (n_f, 7)
        mid = 0.5 * (right + left)  # (n_f, 7)

        # Nodes shape (n_f, 7, 12) -> flatten last two dims to (n_f, 84)
        beta_nodes = (mid[:, :, None] + half[:, :, None] * _GL12_X[None, None, :]).reshape(n_f, -1)
        jac_w = (half[:, :, None] * _GL12_W[None, None, :]).reshape(n_f, -1)
        pos_w = jac_w > 0.0

        log_c_t = (
            _pure_lgamma_vec(0.5 * (nf + 1.0))
            - _pure_lgamma_vec(0.5 * nf)
            - 0.5 * (np.log(nf) + _LOG_PI)
            - np.log(sf)
        )
        log_c_n = -0.5 * _LOG_2PI - np.log(sgf)

        az_t = np.abs(bf[:, None] - beta_nodes) / sf[:, None]
        z_n = (beta_nodes - mf[:, None]) / sgf[:, None]

        # Overflow-safe Student-t log kernel
        huge_t = az_t > 1e140
        l1p_t = np.empty_like(az_t)
        if np.any(~huge_t):
            l1p_t[~huge_t] = np.log1p((az_t[~huge_t] ** 2) / np.broadcast_to(nf[:, None], az_t.shape)[~huge_t])
        if np.any(huge_t):
            l1p_t[huge_t] = 2.0 * np.log(az_t[huge_t]) - np.log(np.broadcast_to(nf[:, None], az_t.shape)[huge_t])

        log_int = (
            log_c_t[:, None]
            - 0.5 * (nf[:, None] + 1.0) * l1p_t
            + log_c_n[:, None]
            - 0.5 * (z_n * z_n)
        )
        with np.errstate(divide="ignore"):
            log_terms = np.where(pos_w, log_int + np.log(np.where(pos_w, jac_w, 1.0)), -np.inf)

        lmax = np.max(log_terms, axis=1, keepdims=True)
        w_unnorm = np.where(pos_w, np.exp(log_terms - lmax), 0.0)
        sum_w = np.sum(w_unnorm, axis=1)
        loglik[fin] = lmax[:, 0] + np.log(np.maximum(sum_w, 1e-300))

        if need_posterior:
            w_post = w_unnorm / np.maximum(sum_w[:, None], 1e-300)
            pm[fin] = np.sum(w_post * beta_nodes, axis=1)
            e_b2[fin] = np.sum(w_post * (beta_nodes * beta_nodes), axis=1)
            p_pos[fin] = np.sum(w_post * (beta_nodes > 0.0), axis=1)
            p_neg[fin] = np.sum(w_post * (beta_nodes < 0.0), axis=1)

    return loglik, pm, e_b2, p_pos, p_neg


def _optimize_alpha_fm_1d(
    r_fm: np.ndarray,
    r_base: np.ndarray,
    a_act: np.ndarray,
    alpha_max: float = 0.95,
) -> float:
    """Exact concave 1D M-step for alpha_fm in [0, alpha_max]."""
    if a_act.size == 0 or alpha_max <= 0.0:
        return 0.0
    sum_fm = float(np.sum(r_fm))
    if sum_fm <= 1e-15:
        return 0.0
    a_min = float(np.min(a_act))
    a_max = float(np.max(a_act))
    if a_max - a_min <= 1e-12:
        a0 = a_max
        if a0 <= 0.0:
            return 0.0
        tot = float(np.sum(r_fm + r_base))
        return float(np.clip(sum_fm / max(tot * a0, 1e-30), 0.0, alpha_max))

    def _deriv(alpha: float) -> float:
        denom = np.maximum(1.0 - alpha * a_act, 1e-15)
        return sum_fm / max(alpha, 1e-15) - float(np.sum((r_base * a_act) / denom))

    hi_lim = min(float(alpha_max), 1.0 - 1e-12)
    if _deriv(hi_lim) >= 0.0:
        return float(hi_lim)

    lo, hi = 1e-12, hi_lim
    if _deriv(lo) <= 0.0:
        return 0.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _deriv(mid) > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-10:
            break
    return float(np.clip(0.5 * (lo + hi), 0.0, alpha_max))


def _fit_joint_base_and_fm_em(
    loglik_base: np.ndarray,
    loglik_fm: np.ndarray,
    a_vec: np.ndarray,
    *,
    loglik_fm_opp: np.ndarray | None = None,
    max_iter: int = 100,
    tol: float = 1e-6,
    bic_gate: bool = True,
) -> tuple[np.ndarray, float, np.ndarray, float, float, int, bool]:
    """Multi-start joint monotone EM for baseline pi_base + self-zeroing FM alpha_fm.

    Improvements over naive single-start EM:
      - No premature non-concave KKT shortcut at fixed ``pi_only``.
      - Initializes ``w_fm`` strictly positive across all M components (so multiplicative
        EM can never permanently exclude a component), with VDM KKT check on inactive
        ``w_fm`` entries.
      - Evaluates two complementary initializations (global ``pi_only`` + ``alpha=0.25``
        AND non-FM-rows ``pi_non_fm`` + ``alpha=0.75``) and picks the strictly higher
        log-likelihood optimum.
      - Enforces opposite-sign dominance when ``loglik_fm_opp`` is supplied: accepts
        ``alpha_fm > 0`` only if the signed prior ``+f`` achieves strictly higher
        marginal log-likelihood than the negated prior ``-f`` AND clears the BIC gate.
      - Preserves ``conv_0`` accurately when falling back to pure baseline.
    """
    G_obs, L = loglik_base.shape
    M = loglik_fm.shape[1]

    pi_only, ll_only, _, n_it_0, conv_0 = _fit_mixture_em_squarem(
        loglik_base, max_iter=max_iter, tol=tol
    )

    fm_idx = np.flatnonzero(a_vec > 1e-12)
    n_fm = int(fm_idx.size)
    if n_fm == 0 or M == 0:
        return pi_only, 0.0, np.zeros(M, dtype=np.float64), ll_only, ll_only, n_it_0, conv_0

    a_act = a_vec[fm_idx]
    ll_b_fm = loglik_base[fm_idx]
    rmax_b = np.max(loglik_base, axis=1)
    A_base = np.exp(loglik_base - rmax_b[:, None])

    non_fm_mask = np.ones(G_obs, dtype=bool)
    non_fm_mask[fm_idx] = False
    A_b_non = A_base[non_fm_mask]
    const_non = float(np.sum(rmax_b[non_fm_mask]))

    alpha_max = min(0.95, float(n_fm) / float(n_fm + 2))

    # Optional non-FM-row baseline initialization (prevents non-concave local traps)
    pi_non_init: np.ndarray | None = None
    if int(np.sum(non_fm_mask)) >= max(2, L):
        pi_non_init, _, _, _, _ = _fit_mixture_em_squarem(
            loglik_base[non_fm_mask], max_iter=min(max_iter, 40), tol=max(tol, 1e-5)
        )

    def _run_em_for_fm(ll_f_mat: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, float, int, bool]:
        ll_f_fm = ll_f_mat[fm_idx]
        rmax_fm = np.maximum(np.max(ll_b_fm, axis=1), np.max(ll_f_fm, axis=1))
        A_b_fm = np.exp(ll_b_fm - rmax_fm[:, None])
        A_f_fm = np.exp(ll_f_fm - rmax_fm[:, None])
        const_fm = float(np.sum(rmax_fm))

        def _eval_ll(pb: np.ndarray, af: float, wf: np.ndarray) -> float:
            ll = (
                const_non + float(np.sum(np.log(np.maximum(A_b_non @ pb, 1e-300))))
                if A_b_non.shape[0] > 0
                else 0.0
            )
            mix_fm = (1.0 - af * a_act) * (A_b_fm @ pb) + (af * a_act) * (A_f_fm @ wf)
            return ll + const_fm + float(np.sum(np.log(np.maximum(mix_fm, 1e-300))))

        starts: list[tuple[np.ndarray, float]] = [(pi_only.copy(), min(0.25, alpha_max))]
        if pi_non_init is not None:
            starts.append((pi_non_init.copy(), min(0.75, alpha_max)))

        best_res: tuple[np.ndarray, float, np.ndarray, float, int, bool] | None = None
        total_its = 0

        for pb_init, a_init in starts:
            pi_b = pb_init
            alpha_fm = a_init
            # Strictly positive uniform initialization across all M components (never zero-locked!)
            w_fm = np.full(M, 1.0 / float(M), dtype=np.float64)
            cur_ll = _eval_ll(pi_b, alpha_fm, w_fm)
            converged = False
            n_it = 0

            for it in range(1, max_iter + 1):
                n_it = it
                if A_b_non.shape[0] > 0:
                    den_non = np.maximum(A_b_non @ pi_b, 1e-300)
                    sum_base_non = ((1.0 / den_non) @ A_b_non) * pi_b
                else:
                    sum_base_non = np.zeros(L, dtype=np.float64)

                b_val = A_b_fm @ pi_b
                f_val = A_f_fm @ w_fm
                w_b_row = 1.0 - alpha_fm * a_act
                w_f_row = alpha_fm * a_act
                den_fm = np.maximum(w_b_row * b_val + w_f_row * f_val, 1e-300)

                r_base_tot = (w_b_row * b_val) / den_fm
                r_fm_tot = (w_f_row * f_val) / den_fm

                sum_base_fm = ((w_b_row / den_fm) @ A_b_fm) * pi_b
                sum_fm_comp = ((w_f_row / den_fm) @ A_f_fm) * w_fm

                pi_new = np.maximum(sum_base_non + sum_base_fm, 0.0)
                s_pi = float(np.sum(pi_new))
                pi_new = (pi_new / s_pi) if s_pi > 0.0 else pi_only.copy()

                s_wf = float(np.sum(sum_fm_comp))
                w_new = (np.maximum(sum_fm_comp, 0.0) / s_wf) if s_wf > 1e-15 else w_fm.copy()
                alpha_new = _optimize_alpha_fm_1d(r_fm_tot, r_base_tot, a_act, alpha_max=alpha_max)

                # VDM KKT safeguard: check if any suppressed w_fm component has positive directional derivative
                if alpha_new > 1e-9 and M > 1:
                    den_chk = np.maximum(
                        (1.0 - alpha_new * a_act) * (A_b_fm @ pi_new) + (alpha_new * a_act) * (A_f_fm @ w_new),
                        1e-300,
                    )
                    grad_w = ((alpha_new * a_act) / den_chk) @ A_f_fm
                    cur_g = float(np.dot(w_new, grad_w))
                    idx_s = int(np.argmax(grad_w))
                    if w_new[idx_s] < 1e-4 and float(grad_w[idx_s]) > cur_g + 1e-4:
                        w_cand = 0.9 * w_new
                        w_cand[idx_s] += 0.1
                        if _eval_ll(pi_new, alpha_new, w_cand) > _eval_ll(pi_new, alpha_new, w_new):
                            w_new = w_cand

                ll_new = _eval_ll(pi_new, alpha_new, w_new)
                diff_ll = ll_new - cur_ll
                diff_p = max(
                    float(np.max(np.abs(pi_new - pi_b))),
                    abs(alpha_new - alpha_fm),
                    float(np.max(np.abs(w_new - w_fm))),
                )
                pi_b, alpha_fm, w_fm, cur_ll = pi_new, alpha_new, w_new, ll_new

                if alpha_fm <= 1e-9:
                    alpha_fm = 0.0
                    pi_b = pi_only.copy()
                    cur_ll = ll_only
                    converged = bool(conv_0)
                    break
                if abs(diff_ll) <= tol * (1.0 + abs(cur_ll)) and diff_p <= tol:
                    converged = True
                    break

            total_its += n_it
            if best_res is None or cur_ll > best_res[3]:
                best_res = (pi_b, alpha_fm, w_fm, cur_ll, total_its, converged)

        assert best_res is not None
        return best_res

    pi_b, alpha_fm, w_fm, cur_ll, n_it_j, conv_j = _run_em_for_fm(loglik_fm)

    # Gate 1: BIC / LRT threshold against pure baseline
    bic_thresh = 0.5 * math.log(max(float(n_fm), 2.0)) if bic_gate else 0.0
    if cur_ll <= ll_only + bic_thresh or alpha_fm <= 1e-6:
        return pi_only, 0.0, np.zeros(M, dtype=np.float64), ll_only, ll_only, n_it_0 + n_it_j, bool(conv_0)

    # Gate 2: Opposite-sign dominance check (strictly prevents reversed priors from piggybacking on sparsity!)
    if loglik_fm_opp is not None:
        _, _, _, opp_ll, n_it_opp, _ = _run_em_for_fm(loglik_fm_opp)
        n_it_j += n_it_opp
        if cur_ll <= opp_ll:
            return pi_only, 0.0, np.zeros(M, dtype=np.float64), ll_only, ll_only, n_it_0 + n_it_j, bool(conv_0)

    return pi_b, float(alpha_fm), w_fm, float(cur_ll), float(ll_only), n_it_0 + n_it_j, bool(conv_j)


def ai_eb_shrinkage(
    beta_hat: np.ndarray,
    se_hat: np.ndarray,
    fm_scores: np.ndarray,
    *,
    df: float | np.ndarray | None = None,
    max_iter: int = 100,
    tol: float = 1e-6,
    testable: np.ndarray | None = None,
    bic_gate: bool = True,
) -> dict[str, Any]:
    """Channel B2 (1D): Exact Student-t_nu Sign-Aware Empirical Bayes Shrinkage.

    Fits a gene-indexed Empirical Bayes prior mixture over the exact Student-t_nu
    likelihood (using exact 7-panel composite Gauss-Legendre convolution preserving
    polynomial Student-t tails even at ``|b|/s = 1e6``, collapsing to closed-form
    Gaussian when ``df is None`` or ``inf``):

        p(beta_g | s_g) = (1 - alpha_FM |s_g|) * [pi_0 delta_0 + sum_k pi_k N(0, tau_k^2)]
                          + alpha_FM |s_g| * sum_m w_m N(mu_m s_g, (0.5 mu_m |s_g|)^2),   mu_m > 0.

    Self-zeroing selection (BIC gate + opposite-sign dominance check) drives
    ``pi_fm_weight -> 0`` when the data do not favor the signed prior over both the
    baseline mixture and the negated prior ``-s_g``.
    """
    b_in = np.asarray(beta_hat, dtype=np.float64).reshape(-1)
    s_in = np.asarray(se_hat, dtype=np.float64).reshape(-1)
    f_in = np.asarray(fm_scores, dtype=np.float64).reshape(-1)
    G = b_in.size
    if s_in.shape != (G,) or f_in.shape != (G,):
        raise ValueError(
            f"beta_hat, se_hat, and fm_scores must have matching length G={G}, "
            f"got {b_in.shape}, {s_in.shape}, {f_in.shape}."
        )
    max_it = _validate_positive_int(max_iter, "max_iter", minimum=1)
    if not math.isfinite(float(tol)) or float(tol) <= 0.0:
        raise ValueError(f"tol must be positive finite, got {tol!r}.")

    obs_mask = np.isfinite(b_in) & np.isfinite(s_in) & (s_in > 0.0)
    if testable is not None:
        obs_mask &= _validate_bool_mask(testable, "testable", G)

    if df is None:
        df_arr = np.full(G, np.inf, dtype=np.float64)
    else:
        df_raw = np.asarray(df, dtype=np.float64)
        if df_raw.ndim == 0:
            df_arr = np.full(G, float(df_raw), dtype=np.float64)
        elif df_raw.reshape(-1).shape == (G,):
            df_arr = df_raw.reshape(-1).copy()
        else:
            raise ValueError(f"df must be scalar or length {G}, got {df_raw.shape}.")
        obs_mask &= (~np.isnan(df_arr)) & (df_arr > 0.0)

    nan_g = np.full(G, np.nan, dtype=np.float64)
    obs_idx = np.flatnonzero(obs_mask)
    G_obs = int(obs_idx.size)
    if G_obs == 0:
        return {
            "pm": nan_g.copy(),
            "psd": nan_g.copy(),
            "lfsr": nan_g.copy(),
            "lfdr": nan_g.copy(),
            "q_mfdr": nan_g.copy(),
            "q_mfdr_global": nan_g.copy(),
            "p_any_nonnull": nan_g.copy(),
            "pi_base": np.array([1.0], dtype=np.float64),
            "pi_fm_weight": 0.0,
            "pi_fm_global": 0.0,
            "mu_fm_grid": np.zeros(0, dtype=np.float64),
            "w_fm": np.zeros(0, dtype=np.float64),
            "loglik": 0.0,
            "loglik_base": 0.0,
            "n_iter": 0,
            "converged": True,
        }

    f_clean = np.where(np.isfinite(f_in), np.clip(f_in, -1.0, 1.0), 0.0)

    unit_scale = float(np.median(s_in[obs_idx]))
    if not math.isfinite(unit_scale) or unit_scale <= 0.0:
        unit_scale = 1.0
    b_w = b_in[obs_idx] / unit_scale
    s_w = s_in[obs_idx] / unit_scale
    nu_w = df_arr[obs_idx]
    f_w = f_clean[obs_idx]
    a_w = np.abs(f_w)

    tau_list = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    fin_b = np.abs(b_w) < 1e100
    if np.any(fin_b):
        with np.errstate(over="ignore"):
            excess = np.maximum(b_w[fin_b] * b_w[fin_b] - s_w[fin_b] * s_w[fin_b], 0.0)
        max_sig = float(np.sqrt(np.max(excess))) if excess.size > 0 else 0.0
    else:
        max_sig = 0.0
    target_max = min(max(max_sig, float(np.max(s_w))), 1e6)
    while target_max > tau_list[-1] and len(tau_list) < 20:
        tau_list.append(tau_list[-1] * 2.0)
    tau_grid = np.asarray(tau_list, dtype=np.float64)
    K_sym = tau_grid.size
    L_base = 1 + K_sym

    mu_fm_list = [0.5, 1.0, 2.0, 4.0, 8.0]
    while target_max > mu_fm_list[-1] and len(mu_fm_list) < 12:
        mu_fm_list.append(mu_fm_list[-1] * 2.0)
    mu_fm_grid = np.asarray(mu_fm_list, dtype=np.float64)
    M_fm = mu_fm_grid.size
    rho_fm = 0.5

    # Exact marginal log-likelihood matrix for baseline components (G_obs, L_base)
    loglik_base = np.empty((G_obs, L_base), dtype=np.float64)
    loglik_base[:, 0] = _student_t_logpdf(b_w, s_w, nu_w)
    zeros_g = np.zeros(G_obs, dtype=np.float64)
    for k in range(K_sym):
        ll_k, _, _, _, _ = _student_t_normal_conv_vec(
            b_w, s_w, nu_w, zeros_g, np.full(G_obs, float(tau_grid[k])), need_posterior=False
        )
        loglik_base[:, 1 + k] = ll_k

    # Exact marginal log-likelihood matrices for +f (signed prior) and -f (opposite-sign check)
    loglik_fm = np.full((G_obs, M_fm), -np.inf, dtype=np.float64)
    loglik_fm_opp = np.full((G_obs, M_fm), -np.inf, dtype=np.float64)
    fm_rows = np.flatnonzero(a_w > 1e-12)
    if fm_rows.size > 0:
        b_f = b_w[fm_rows]
        s_f = s_w[fm_rows]
        nu_f = nu_w[fm_rows]
        f_f = f_w[fm_rows]
        af_f = a_w[fm_rows]
        for m in range(M_fm):
            mu_m = float(mu_fm_grid[m])
            sd_g = rho_fm * mu_m * af_f
            ll_pos, _, _, _, _ = _student_t_normal_conv_vec(b_f, s_f, nu_f, mu_m * f_f, sd_g, need_posterior=False)
            ll_opp, _, _, _, _ = _student_t_normal_conv_vec(b_f, s_f, nu_f, -mu_m * f_f, sd_g, need_posterior=False)
            loglik_fm[fm_rows, m] = ll_pos
            loglik_fm_opp[fm_rows, m] = ll_opp

    pi_b, alpha_fm, w_fm, ll_joint_w, ll_base_w, n_iter, converged = _fit_joint_base_and_fm_em(
        loglik_base,
        loglik_fm,
        a_w,
        loglik_fm_opp=loglik_fm_opp,
        max_iter=max_it,
        tol=float(tol),
        bic_gate=bic_gate,
    )

    jac_shift = float(G_obs) * math.log(unit_scale)
    ll_joint = ll_joint_w - jac_shift
    ll_base = ll_base_w - jac_shift

    L_tot = L_base + M_fm
    log_prior_mat = np.full((G_obs, L_tot), -np.inf, dtype=np.float64)
    log_pi_b = np.where(pi_b > 0.0, np.log(np.maximum(pi_b, 1e-300)), -np.inf)
    base_scale = np.maximum(1.0 - alpha_fm * a_w, 0.0)
    log_base_scale = np.where(base_scale > 0.0, np.log(np.maximum(base_scale, 1e-300)), -np.inf)
    log_prior_mat[:, :L_base] = log_base_scale[:, None] + log_pi_b[None, :]

    if alpha_fm > 0.0 and fm_rows.size > 0:
        log_w_fm = np.where(w_fm > 0.0, np.log(np.maximum(w_fm, 1e-300)), -np.inf)
        log_fm_scale = np.log(np.maximum(alpha_fm * a_w[fm_rows], 1e-300))
        log_prior_mat[fm_rows, L_base:] = log_fm_scale[:, None] + log_w_fm[None, :]

    ll_all = np.concatenate([loglik_base, loglik_fm], axis=1)
    lw = ll_all + log_prior_mat
    lmax = np.max(lw, axis=1, keepdims=True)
    W_post = np.exp(lw - lmax)
    W_post /= np.sum(W_post, axis=1, keepdims=True)

    pm_sub = np.zeros(G_obs, dtype=np.float64)
    e_b2_sub = np.zeros(G_obs, dtype=np.float64)
    p_zero_sub = W_post[:, 0].copy()
    p_pos_sub = np.zeros(G_obs, dtype=np.float64)
    p_neg_sub = np.zeros(G_obs, dtype=np.float64)

    for k in range(K_sym):
        wk = W_post[:, 1 + k]
        if not np.any(wk > 1e-15):
            continue
        _, mu_k, e2_k, pp_k, pn_k = _student_t_normal_conv_vec(
            b_w, s_w, nu_w, zeros_g, np.full(G_obs, float(tau_grid[k])), need_posterior=True
        )
        pm_sub += wk * mu_k
        e_b2_sub += wk * e2_k
        p_pos_sub += wk * pp_k
        p_neg_sub += wk * pn_k

    if alpha_fm > 0.0 and fm_rows.size > 0:
        b_f = b_w[fm_rows]
        s_f = s_w[fm_rows]
        nu_f = nu_w[fm_rows]
        f_f = f_w[fm_rows]
        af_f = a_w[fm_rows]
        for m in range(M_fm):
            wm = W_post[fm_rows, L_base + m]
            if not np.any(wm > 1e-15):
                continue
            mu_m = float(mu_fm_grid[m])
            sd_g = rho_fm * mu_m * af_f
            _, mu_c, e2_c, pp_c, pn_c = _student_t_normal_conv_vec(
                b_f, s_f, nu_f, mu_m * f_f, sd_g, need_posterior=True
            )
            pm_sub[fm_rows] += wm * mu_c
            e_b2_sub[fm_rows] += wm * e2_c
            p_pos_sub[fm_rows] += wm * pp_c
            p_neg_sub[fm_rows] += wm * pn_c

    post_var_sub = np.maximum(e_b2_sub - pm_sub * pm_sub, 0.0)
    lfdr_sub = np.clip(p_zero_sub, 0.0, 1.0)
    lfsr_sub = np.clip(p_zero_sub + np.minimum(p_pos_sub, p_neg_sub), 0.0, 1.0)
    p_any_sub = np.clip(1.0 - W_post[:, 0], 0.0, 1.0)

    pm_out = nan_g.copy()
    psd_out = nan_g.copy()
    lfdr_out = nan_g.copy()
    lfsr_out = nan_g.copy()
    p_any_out = nan_g.copy()
    pm_out[obs_idx] = pm_sub * unit_scale
    psd_out[obs_idx] = np.sqrt(post_var_sub) * unit_scale
    lfdr_out[obs_idx] = lfdr_sub
    lfsr_out[obs_idx] = lfsr_sub
    p_any_out[obs_idx] = p_any_sub
    q_mfdr_out = _cumulative_mfdr_1d(lfsr_out)

    return {
        "pm": pm_out,
        "psd": psd_out,
        "lfsr": lfsr_out,
        "lfdr": lfdr_out,
        "q_mfdr": q_mfdr_out,
        "q_mfdr_global": q_mfdr_out.copy(),
        "p_any_nonnull": p_any_out,
        "pi_base": pi_b,
        "pi_fm_weight": float(alpha_fm),
        "pi_fm_global": float(alpha_fm * float(np.mean(a_w))),
        "mu_fm_grid": mu_fm_grid * unit_scale,
        "w_fm": w_fm,
        "loglik": float(ll_joint),
        "loglik_base": float(ll_base),
        "n_iter": int(n_iter),
        "converged": bool(converged),
    }


def _mvn_loglik_whitened_safe(
    diff_o: np.ndarray,
    V_c: np.ndarray,
    Sig_oo: np.ndarray,
) -> np.ndarray:
    """Cancellation-free batched MVN log-likelihood for diff_o ~ N(0, V_c + Sig_oo).

    Accepts ``Sig_oo`` of shape ``(r_p, r_p)`` OR batched ``(B, r_p, r_p)``.
    Switches automatically to whitened eigendecomposition
    ``V_c + Sig_oo = L_v Q (I + Lambda) Q^T L_v^T`` whenever ``max_diag(Sig_oo) > 1e6 * min_diag(V_c)``,
    avoiding catastrophic Cholesky cancellation when prior variance >> noise variance.
    """
    B, r_p = diff_o.shape
    batched_sig = Sig_oo.ndim == 3
    if r_p == 1:
        v0 = V_c[:, 0, 0]
        s0 = Sig_oo[:, 0, 0] if batched_sig else Sig_oo[0, 0]
        m0 = np.maximum(v0 + s0, 1e-300)
        with np.errstate(over="ignore", invalid="ignore"):
            quad = (diff_o[:, 0] ** 2) / m0
        return -0.5 * (_LOG_2PI + np.log(m0) + quad)

    v_min = float(np.min(np.diagonal(V_c, axis1=-2, axis2=-1)))
    sig_max = (
        float(np.max(np.diagonal(Sig_oo, axis1=-2, axis2=-1)))
        if batched_sig
        else float(np.max(np.diag(Sig_oo)))
    )
    if sig_max > 1e6 * max(v_min, 1e-300):
        L_v = _safe_batched_cholesky(V_c)
        logdet_v = 2.0 * np.sum(
            np.log(np.maximum(np.diagonal(L_v, axis1=-2, axis2=-1), 1e-300)),
            axis=-1,
        )
        rhs_sig = Sig_oo if batched_sig else np.broadcast_to(Sig_oo[None, :, :], (B, r_p, r_p))
        T_w = np.linalg.solve(L_v, rhs_sig)
        S_w = np.linalg.solve(L_v, np.swapaxes(T_w, -1, -2))
        S_w = 0.5 * (S_w + np.swapaxes(S_w, -1, -2))
        lam, Q = np.linalg.eigh(S_w)
        lam = np.maximum(lam, 0.0)
        logdet = logdet_v + np.sum(np.log1p(lam), axis=-1)
        b_w = np.linalg.solve(L_v, diff_o[:, :, None])[:, :, 0]
        u_w = np.einsum("gji,gj->gi", Q, b_w)
        with np.errstate(over="ignore", invalid="ignore"):
            quad = np.sum((u_w * u_w) / (1.0 + lam), axis=-1)
        return -0.5 * (float(r_p) * _LOG_2PI + logdet + quad)

    M_c = (V_c + Sig_oo) if batched_sig else (V_c + Sig_oo[None, :, :])
    L_c = _safe_batched_cholesky(M_c)
    logdet = 2.0 * np.sum(
        np.log(np.maximum(np.diagonal(L_c, axis1=-2, axis2=-1), 1e-300)),
        axis=-1,
    )
    z = np.linalg.solve(L_c, diff_o[:, :, None])[:, :, 0]
    with np.errstate(over="ignore", invalid="ignore"):
        quad = np.sum(z * z, axis=-1)
    return -0.5 * (float(r_p) * _LOG_2PI + logdet + quad)


def _mvn_posterior_whitened_safe(
    diff_o: np.ndarray,
    m0_full: np.ndarray | None,
    V_c: np.ndarray,
    Sig_full: np.ndarray,
    obs_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Cancellation-free batched Gaussian posterior (mu, diag_var) for observed subset obs_idx.

    Accepts ``Sig_full`` of shape ``(R, R)`` OR batched ``(B, R, R)``.
    Uses:
      - Exact zero-subtraction 2x2 Schur complement for ``r_p == 1`` (preserving exact
        missing-coordinate variance even at ``Sigma = 1e18 * 1 1^T``!).
      - Exact whitened eigendecomposition for ``r_p > 1`` when ``max_diag(Sig_oo) > 1e6 * min_diag(V_c)``,
        using the Schur identity in whitened space for missing coordinates too.
    """
    B, r_p = diff_o.shape
    batched_sig = Sig_full.ndim == 3
    R = Sig_full.shape[-1]

    if batched_sig:
        sig_diag = np.diagonal(Sig_full, axis1=-2, axis2=-1)  # (B, R)
        Sig_o_all = Sig_full[:, obs_idx, :]  # (B, r_p, R)
        Sig_oo = Sig_o_all[:, :, obs_idx]  # (B, r_p, r_p)
    else:
        sig_diag = np.broadcast_to(np.diag(Sig_full)[None, :], (B, R))
        Sig_o_all = Sig_full[obs_idx, :]  # (r_p, R)
        Sig_oo = Sig_full[np.ix_(obs_idx, obs_idx)]  # (r_p, r_p)

    if r_p == 1:
        o0 = obs_idx[0]
        v0 = V_c[:, 0, 0]
        s00 = Sig_oo[:, 0, 0] if batched_sig else np.full(B, float(Sig_oo[0, 0]), dtype=np.float64)
        u_row = Sig_o_all[:, 0, :] if batched_sig else np.broadcast_to(Sig_o_all[0:1, :], (B, R))
        inv_m = 1.0 / np.maximum(v0 + s00, 1e-300)
        mu = (diff_o[:, 0] * inv_m)[:, None] * u_row
        if m0_full is not None:
            mu = m0_full + mu
        # Exact zero-subtraction 2x2 Schur complement for every coordinate j:
        # Sigma_jj - Sigma_{o0,j}^2 / (v0 + s00) = (v0 * Sigma_jj + (s00 * Sigma_jj - Sigma_{o0,j}^2)) / (v0 + s00)
        det_2x2 = np.maximum(s00[:, None] * sig_diag - u_row * u_row, 0.0)
        var = np.maximum((v0[:, None] * sig_diag + det_2x2) * inv_m[:, None], 0.0)
        var[:, o0] = np.maximum((v0 * s00) * inv_m, 0.0)
        return mu, var

    v_diag_o = np.diagonal(V_c, axis1=-2, axis2=-1)
    sig_diag_o = sig_diag[:, obs_idx]
    if float(np.max(sig_diag_o)) > 1e6 * max(float(np.min(v_diag_o)), 1e-300):
        L_v = _safe_batched_cholesky(V_c)
        rhs_sig = Sig_oo if batched_sig else np.broadcast_to(Sig_oo[None, :, :], (B, r_p, r_p))
        T_w = np.linalg.solve(L_v, rhs_sig)
        S_w = np.linalg.solve(L_v, np.swapaxes(T_w, -1, -2))
        S_w = 0.5 * (S_w + np.swapaxes(S_w, -1, -2))
        lam, Q = np.linalg.eigh(S_w)
        lam = np.maximum(lam, 0.0)
        shrink_f = lam / (1.0 + lam)
        b_w = np.linalg.solve(L_v, diff_o[:, :, None])[:, :, 0]
        u_w = np.einsum("gji,gj->gi", Q, b_w)
        LQ = np.matmul(L_v, Q)
        mu_o = np.einsum("gij,gj->gi", LQ, shrink_f * u_w)
        var_o = np.sum((LQ * LQ) * shrink_f[:, None, :], axis=-1)
        mu = np.zeros((B, R), dtype=np.float64)
        var = np.zeros((B, R), dtype=np.float64)
        mu[:, obs_idx] = mu_o
        var[:, obs_idx] = np.maximum(var_o, 0.0)
        if r_p < R:
            miss_idx = np.setdiff1d(np.arange(R, dtype=np.int64), obs_idx, assume_unique=True)
            Sig_om = (
                Sig_full[:, obs_idx, :][:, :, miss_idx]
                if batched_sig
                else np.broadcast_to(Sig_full[np.ix_(obs_idx, miss_idx)][None, :, :], (B, r_p, miss_idx.size))
            )
            C_m = np.einsum("gji,gjk->gik", Q, np.linalg.solve(L_v, Sig_om))
            mu[:, miss_idx] = np.einsum("gik,gi->gk", C_m, u_w / (1.0 + lam))
            # Exact cancellation-free decomposition for missing coords:
            # Sigma_mm - C_m^T (I + Lambda)^{-1} C_m
            # = [Sigma_mm - C_m^T Lambda^{+} C_m] + C_m^T (Lambda^{+} - (I + Lambda)^{-1}) C_m
            # where bracket >= 0 (Schur complement of Sigma >= 0) and second term = sum (C_m^2 / (lam*(1+lam))) >= 0!
            pos_l = lam > 1e-12 * np.maximum(np.max(lam, axis=1, keepdims=True), 1.0)
            inv_lam = np.where(pos_l, 1.0 / np.where(pos_l, lam, 1.0), 0.0)
            schur_prior = np.maximum(
                sig_diag[:, miss_idx] - np.sum((C_m * C_m) * inv_lam[:, :, None], axis=1), 0.0
            )
            noise_lift = np.sum(
                (C_m * C_m) * np.where(pos_l, inv_lam / (1.0 + lam), 0.0)[:, :, None], axis=1
            )
            var[:, miss_idx] = np.maximum(schur_prior + noise_lift, 0.0)
        if m0_full is not None:
            mu = m0_full + mu
        return mu, var

    M_c = (V_c + Sig_oo) if batched_sig else (V_c + Sig_oo[None, :, :])
    L_c = _safe_batched_cholesky(M_c)
    rhs_s = Sig_o_all if batched_sig else np.broadcast_to(Sig_o_all[None, :, :], (B, r_p, R))
    Y = np.linalg.solve(L_c, rhs_s)
    z = np.linalg.solve(L_c, diff_o[:, :, None])[:, :, 0]
    mu = np.einsum("gir,gi->gr", Y, z)
    if m0_full is not None:
        mu = m0_full + mu
    var = np.maximum(sig_diag - np.sum(Y * Y, axis=1), 0.0)
    if np.any(sig_diag_o > v_diag_o):
        W_v = np.linalg.solve(L_c, V_c)
        var_v = np.maximum(v_diag_o - np.sum(W_v * W_v, axis=1), 0.0)
        var[:, obs_idx] = np.where(sig_diag_o > v_diag_o, var_v, var[:, obs_idx])
    return mu, var


def ai_mash_cr2(
    beta_hat: np.ndarray,
    se_hat: np.ndarray,
    fm_scores: np.ndarray,
    *,
    df: float | np.ndarray | None = None,
    V_corr: np.ndarray | str | None = None,
    gamma_scale: float | np.ndarray = 0.0,
    n_data_cov: int = 3,
    max_iter: int = 100,
    tol: float = 1e-6,
    testable: np.ndarray | None = None,
    bic_gate: bool = True,
) -> dict[str, Any]:
    """Channel B2: Self-Zeroing Foundation-Model Multivariate Adaptive Shrinkage (AI-mash_cr2).

    Supports three foundation-model prior geometries:
      1. **Single-contrast (``R == 1``, shapes ``(G,)`` or ``(G, 1)``):**
         Dispatches directly to exact Student-t_nu sign-aware ``ai_eb_shrinkage``
         (validating original ``se_hat > 0`` before adding ``gamma_scale``).
      2. **Multi-condition with condition-prior vector ``fm_scores`` of shape ``(R,)`` or ``(1, R)``:**
         Augments ``mash_cr2``'s canonical + Extreme-Deconvolution covariance library with
         the rank-1 foundation-model covariance atom ``Sigma_FM = s_FM s_FM^T``.
      3. **Multi-condition ``(G, R)`` with gene-indexed signed prior ``fm_scores`` of shape
         ``(G,)`` or ``(G, R)``:**
         Augments ``mash_cr2`` with per-gene sign-aware directional + rank-1 covariance
         components ``N(mu_m f_g, (0.45 mu_m)^2 f_g f_g^T + (0.25 mu_m)^2 diag(f_g^2))``
         constrained to ``mu_m > 0``, using exact whitened eigendecomposition and Schur
         complement variance formulas plus multi-start joint EM with BIC + opposite-sign
         self-zeroing gates. (Multi-condition finite-df inputs use ``mash_cr2``'s
         null-tail calibrated Gaussian working likelihood.)
    """
    for nm, val in (
        ("beta_hat", beta_hat),
        ("se_hat", se_hat),
        ("fm_scores", fm_scores),
        ("df", df),
        ("gamma_scale", gamma_scale),
        ("testable", testable),
    ):
        if val is not None and np.ma.is_masked(val):
            raise ValueError(f"{nm} contains masked entries.")

    B_raw = np.asarray(beta_hat, dtype=np.float64)
    S_raw = np.asarray(se_hat, dtype=np.float64)
    F_raw = np.asarray(fm_scores, dtype=np.float64)

    # Geometry 1: Single-contrast R == 1 -> exact Student-t_nu ai_eb_shrinkage
    if B_raw.ndim == 1 or (B_raw.ndim == 2 and B_raw.shape[1] == 1):
        was_2d = B_raw.ndim == 2
        if S_raw.shape != B_raw.shape:
            raise ValueError(f"se_hat shape {S_raw.shape} must match beta_hat shape {B_raw.shape}.")
        if F_raw.ravel().size != B_raw.ravel().size:
            raise ValueError(f"fm_scores size {F_raw.size} must match G={B_raw.size} for R=1.")
        g_arr = np.asarray(gamma_scale, dtype=np.float64)
        if np.any(g_arr < 0.0) or not np.all(np.isfinite(g_arr)):
            raise ValueError("gamma_scale must be finite and >= 0.")
        b_1d = B_raw.ravel()
        s_1d = S_raw.ravel()
        # Validate original SEs strictly BEFORE propagating gamma_scale (Finding #25)
        valid_1d = np.isfinite(b_1d) & np.isfinite(s_1d) & (s_1d > 0.0)
        if testable is not None:
            valid_1d &= _validate_bool_mask(np.asarray(testable).ravel(), "testable", b_1d.size)
        s_eff_1d = (
            np.where(valid_1d, np.hypot(s_1d, np.broadcast_to(g_arr, (b_1d.size,)).ravel()), np.nan)
            if np.any(g_arr > 0.0)
            else s_1d
        )
        res1 = ai_eb_shrinkage(
            b_1d,
            s_eff_1d,
            F_raw.ravel(),
            df=None if df is None else (np.asarray(df, dtype=np.float64).ravel() if np.ndim(df) > 0 else float(df)),
            max_iter=max_iter,
            tol=tol,
            testable=valid_1d,
            bic_gate=bic_gate,
        )
        if was_2d:
            G1 = B_raw.shape[0]
            for k in ("pm", "psd", "lfsr", "lfdr", "q_mfdr", "q_mfdr_global"):
                res1[k] = np.asarray(res1[k], dtype=np.float64).reshape(G1, 1)
        return res1

    if B_raw.ndim != 2 or S_raw.shape != B_raw.shape:
        raise ValueError(
            f"beta_hat and se_hat must be 1D (G,) or matching 2D (G, R), got {B_raw.shape} and {S_raw.shape}."
        )
    G, R = B_raw.shape
    if G == 0 or R < 2:
        raise ValueError(f"Multi-condition ai_mash_cr2 requires G >= 1 and R >= 2, got ({G}, {R}).")

    n_dc = _validate_positive_int(n_data_cov, "n_data_cov", minimum=0)
    max_it = _validate_positive_int(max_iter, "max_iter", minimum=1)
    if isinstance(tol, (bool, np.bool_)) or not math.isfinite(float(tol)) or float(tol) <= 0.0:
        raise ValueError(f"tol must be positive finite, got {tol!r}.")

    fm_mode: str
    if F_raw.ndim == 1 and F_raw.shape[0] == R and G != R:
        fm_mode = "condition_rank1"
    elif F_raw.ndim == 1 and F_raw.shape[0] == G:
        fm_mode = "gene_signed"
    elif F_raw.ndim == 2 and F_raw.shape == (G, R):
        fm_mode = "gene_matrix"
    elif F_raw.ndim == 2 and F_raw.shape == (1, R):
        fm_mode = "condition_rank1"
        F_raw = F_raw[0]
    else:
        raise ValueError(
            f"fm_scores must have shape ({R},), (1, {R}), ({G},), or ({G}, {R}), got {F_raw.shape}."
        )

    if isinstance(gamma_scale, (bool, np.bool_, str, bytes)):
        raise ValueError(f"gamma_scale must be non-negative float or array, got {gamma_scale!r}.")
    g_arr = np.asarray(gamma_scale, dtype=np.float64)
    if g_arr.ndim == 0:
        gamma_mat = np.full((G, R), float(g_arr), dtype=np.float64)
    elif g_arr.shape == (R,):
        gamma_mat = np.broadcast_to(g_arr[None, :], (G, R)).copy()
    elif g_arr.shape == (G, R):
        gamma_mat = g_arr.copy()
    else:
        raise ValueError(f"gamma_scale must be scalar, ({R},), or ({G}, {R}), got {g_arr.shape}.")
    if not np.all(np.isfinite(gamma_mat)) or np.any(gamma_mat < 0.0):
        raise ValueError("gamma_scale entries must be finite and >= 0.")

    obs_mask = np.isfinite(B_raw) & np.isfinite(S_raw) & (S_raw > 0.0)
    if testable is not None:
        raw_t = np.asarray(testable)
        if raw_t.shape != (G, R):
            raise ValueError(f"testable shape {raw_t.shape} must match ({G}, {R}).")
        obs_mask &= _validate_bool_mask(raw_t, "testable", G * R).reshape(G, R)

    df_mat: np.ndarray | None = None
    if df is not None:
        df_arr = np.asarray(df, dtype=np.float64)
        if df_arr.ndim == 0:
            df_mat = np.full((G, R), float(df_arr), dtype=np.float64)
        elif df_arr.shape == (R,):
            df_mat = np.broadcast_to(df_arr[None, :], (G, R)).copy()
        elif df_arr.shape == (G, R):
            df_mat = df_arr.copy()
        else:
            raise ValueError(f"df must be scalar, ({R},), or ({G}, {R}), got {df_arr.shape}.")
        obs_mask &= (~np.isnan(df_mat)) & (df_mat > 0.0)

    S_comp_eff = np.full((G, R), np.nan, dtype=np.float64)
    if np.any(obs_mask):
        if df_mat is not None:
            S_comp_eff[obs_mask] = _calibrate_student_se(
                B_raw[obs_mask], S_raw[obs_mask], df_mat[obs_mask]
            )
        else:
            S_comp_eff[obs_mask] = S_raw[obs_mask]

    S_eff = np.full((G, R), np.nan, dtype=np.float64)
    if np.any(obs_mask):
        with np.errstate(over="ignore"):
            S_eff[obs_mask] = np.hypot(S_comp_eff[obs_mask], gamma_mat[obs_mask])
        obs_mask &= np.isfinite(S_eff) & (S_eff > 0.0)

    V_corr_mat, v_pair_counts = _resolve_v_corr(V_corr, B_raw, S_comp_eff, obs_mask)

    obs_rows = np.flatnonzero(np.any(obs_mask, axis=1))
    G_obs = int(obs_rows.size)
    nan_gr = np.full((G, R), np.nan, dtype=np.float64)
    nan_g = np.full(G, np.nan, dtype=np.float64)
    if G_obs == 0:
        return {
            "pm": nan_gr.copy(),
            "psd": nan_gr.copy(),
            "lfsr": nan_gr.copy(),
            "lfdr": nan_gr.copy(),
            "q_mfdr": nan_gr.copy(),
            "q_mfdr_global": nan_gr.copy(),
            "p_any_nonnull": nan_g.copy(),
            "pi": np.array([1.0], dtype=np.float64),
            "pi_fm_weight": 0.0,
            "pi_fm_global": 0.0,
            "fm_mode": fm_mode,
            "loglik": 0.0,
            "loglik_base": 0.0,
            "V_corr": V_corr_mat,
            "V_corr_pair_counts": v_pair_counts,
            "S_eff": S_eff,
            "n_iter": 0,
            "converged": True,
        }

    unit_scale = float(np.median(S_eff[obs_mask]))
    if not math.isfinite(unit_scale) or unit_scale <= 0.0:
        unit_scale = 1.0
    B_work = B_raw / unit_scale
    S_comp_work = S_comp_eff / unit_scale
    gamma_work = gamma_mat / unit_scale
    S_work = S_eff / unit_scale

    U_list, u_names = _build_prior_library(
        B_work, S_comp_work, S_work, gamma_work, obs_mask, V_corr_mat, n_dc
    )

    omega_list = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    b_obs_w = B_work[obs_mask]
    s_obs_w = S_work[obs_mask]
    fin_b = np.abs(b_obs_w) < 1e100
    if np.any(fin_b):
        with np.errstate(over="ignore"):
            excess_var = np.maximum(b_obs_w[fin_b] ** 2 - s_obs_w[fin_b] ** 2, 0.0)
        max_sig = float(np.sqrt(np.max(excess_var))) if excess_var.size > 0 else 0.0
    else:
        max_sig = 0.0
    target_max = min(max(max_sig, float(np.max(s_obs_w))), 1e12)
    extra = 0
    while target_max > omega_list[-1] and extra < 30:
        omega_list.append(omega_list[-1] * 2.0)
        extra += 1
    grid_work = np.asarray(omega_list, dtype=np.float64)
    grid_out = grid_work * unit_scale

    fm_comp_indices: list[int] = []
    if fm_mode == "condition_rank1":
        s_vec = np.where(np.isfinite(F_raw), F_raw, 0.0)
        U_fm = _normalize_psd(np.outer(s_vec, s_vec))
        if U_fm is not None:
            U_list = list(U_list) + [U_fm]
            u_names = list(u_names) + ["fm_rank1"]

    Sigma_list: list[np.ndarray] = [np.zeros((R, R), dtype=np.float64)]
    comp_names: list[str] = ["null"]
    for U_k, u_name in zip(U_list, u_names):
        for w_sd_w, w_sd_out in zip(grid_work, grid_out):
            if u_name == "fm_rank1":
                fm_comp_indices.append(len(Sigma_list))
            Sigma_list.append((w_sd_w * w_sd_w) * U_k)
            comp_names.append(f"{u_name}@{w_sd_out:.4g}")
    L = len(Sigma_list)

    B_sub = B_work[obs_rows]
    S_comp_sub = S_comp_work[obs_rows]
    gamma_sub = gamma_work[obs_rows]
    obs_sub = obs_mask[obs_rows]
    patterns = _group_obs_patterns(obs_sub)

    # Cancellation-free MVN log-likelihood matrix for baseline library
    loglik_base = np.empty((G_obs, L), dtype=np.float64)
    chunk_size = 2048
    for rows, obs_idx in patterns:
        for start in range(0, rows.size, chunk_size):
            end = min(start + chunk_size, rows.size)
            c_rows = rows[start:end]
            b_c = B_sub[c_rows][:, obs_idx]
            V_c = _build_V_for_rows(c_rows, obs_idx, S_comp_sub, gamma_sub, V_corr_mat)
            for l in range(L):
                Sig_oo = Sigma_list[l][np.ix_(obs_idx, obs_idx)]
                loglik_base[c_rows, l] = _mvn_loglik_whitened_safe(b_c, V_c, Sig_oo)

    # -------------------------------------------------------------------------
    # Branch A: Condition-prior rank-1 covariance atom (fm_scores shape (R,))
    # -------------------------------------------------------------------------
    if fm_mode == "condition_rank1":
        pi_all, final_ll_w, _, n_iter, converged = _fit_mixture_em_squarem(
            loglik_base, max_iter=max_it, tol=float(tol)
        )
        if fm_comp_indices:
            non_fm_cols = [l for l in range(L) if l not in fm_comp_indices]
            pi_no_fm, ll_no_fm_w, _, _, conv_no_fm = _fit_mixture_em_squarem(
                loglik_base[:, non_fm_cols], max_iter=max_it, tol=float(tol)
            )
            bic_pen = 0.5 * math.log(max(float(G_obs), 2.0)) if bic_gate else 0.0
            if final_ll_w <= ll_no_fm_w + bic_pen:
                pi_all = np.zeros(L, dtype=np.float64)
                pi_all[non_fm_cols] = pi_no_fm
                final_ll_w = ll_no_fm_w
                converged = bool(conv_no_fm)
            ll_base_w = ll_no_fm_w
        else:
            ll_base_w = final_ll_w

        pi_fm_wt = float(np.sum(pi_all[fm_comp_indices])) if fm_comp_indices else 0.0
        n_obs_e = float(np.sum(obs_sub))
        jac_shift = n_obs_e * math.log(unit_scale)

        log_pi = np.where(pi_all > 0.0, np.log(np.maximum(pi_all, 1e-300)), -np.inf)
        lw = loglik_base + log_pi[None, :]
        lmax = np.max(lw, axis=1, keepdims=True)
        W_post = np.exp(lw - lmax)
        W_post /= np.sum(W_post, axis=1, keepdims=True)

        pm_sub, psd_sub, lfdr_sub, lfsr_sub = _multivariate_mash_posterior(
            B_sub, S_comp_sub, gamma_sub, V_corr_mat, patterns, Sigma_list, W_post, pi_all, unit_scale
        )
        pm_out = nan_gr.copy()
        psd_out = nan_gr.copy()
        lfdr_out = nan_gr.copy()
        lfsr_out = nan_gr.copy()
        p_any_out = nan_g.copy()
        pm_out[obs_rows] = pm_sub
        psd_out[obs_rows] = psd_sub
        lfdr_out[obs_rows] = lfdr_sub
        lfsr_out[obs_rows] = lfsr_sub
        p_any_out[obs_rows] = np.clip(1.0 - W_post[:, 0], 0.0, 1.0)
        q_mfdr, q_mfdr_glob = _compute_q_mfdr(lfsr_out)
        return {
            "pm": pm_out,
            "psd": psd_out,
            "lfsr": lfsr_out,
            "lfdr": lfdr_out,
            "q_mfdr": q_mfdr,
            "q_mfdr_global": q_mfdr_glob,
            "p_any_nonnull": p_any_out,
            "pi": pi_all,
            "pi_fm_weight": pi_fm_wt,
            "pi_fm_global": pi_fm_wt,
            "fm_mode": fm_mode,
            "loglik": float(final_ll_w - jac_shift),
            "loglik_base": float(ll_base_w - jac_shift),
            "V_corr": V_corr_mat,
            "V_corr_pair_counts": v_pair_counts,
            "S_eff": S_eff,
            "U_list": U_list,
            "cov_names": comp_names,
            "grid": grid_out,
            "n_iter": int(n_iter),
            "converged": bool(converged),
        }

    # -------------------------------------------------------------------------
    # Branch B: Per-gene signed prior (G,) or (G, R) -> directional + rank-1 FM mixture
    # -------------------------------------------------------------------------
    if fm_mode == "gene_signed":
        f_g = np.where(np.isfinite(F_raw), np.clip(F_raw, -1.0, 1.0), 0.0)
        F_mat = np.broadcast_to(f_g[:, None], (G, R)).copy()
    else:
        F_mat = np.where(np.isfinite(F_raw), np.clip(F_raw, -1.0, 1.0), 0.0)

    F_sub = F_mat[obs_rows]
    a_sub = np.max(np.abs(F_sub), axis=1)

    mu_fm_list = [0.5, 1.0, 2.0, 4.0, 8.0]
    while target_max > mu_fm_list[-1] and len(mu_fm_list) < 10:
        mu_fm_list.append(mu_fm_list[-1] * 2.0)
    mu_fm_grid = np.asarray(mu_fm_list, dtype=np.float64)
    M_fm = mu_fm_grid.size
    rho_par = 0.45
    rho_perp = 0.25

    loglik_fm = np.full((G_obs, M_fm), -np.inf, dtype=np.float64)
    loglik_fm_opp = np.full((G_obs, M_fm), -np.inf, dtype=np.float64)
    fm_active = a_sub > 1e-12
    for rows, obs_idx in patterns:
        rows_fm = rows[fm_active[rows]]
        if rows_fm.size == 0:
            continue
        r_p = obs_idx.size
        b_c = B_sub[rows_fm][:, obs_idx]
        f_c = F_sub[rows_fm][:, obs_idx]
        V_c = _build_V_for_rows(rows_fm, obs_idx, S_comp_sub, gamma_sub, V_corr_mat)
        ff_t = f_c[:, :, None] * f_c[:, None, :]
        diag_idx = np.arange(r_p)
        f_sq = f_c * f_c
        for m in range(M_fm):
            mu_m = float(mu_fm_grid[m])
            Sig_oo = ((rho_par * mu_m) ** 2) * ff_t
            Sig_oo[:, diag_idx, diag_idx] += ((rho_perp * mu_m) ** 2) * f_sq
            loglik_fm[rows_fm, m] = _mvn_loglik_whitened_safe(b_c - mu_m * f_c, V_c, Sig_oo)
            loglik_fm_opp[rows_fm, m] = _mvn_loglik_whitened_safe(b_c + mu_m * f_c, V_c, Sig_oo)

    pi_b, alpha_fm, w_fm, ll_joint_w, ll_base_w, n_iter, converged = _fit_joint_base_and_fm_em(
        loglik_base,
        loglik_fm,
        a_sub,
        loglik_fm_opp=loglik_fm_opp,
        max_iter=max_it,
        tol=float(tol),
        bic_gate=bic_gate,
    )
    n_obs_e = float(np.sum(obs_sub))
    jac_shift = n_obs_e * math.log(unit_scale)

    L_tot = L + M_fm
    log_prior = np.full((G_obs, L_tot), -np.inf, dtype=np.float64)
    log_pi_b = np.where(pi_b > 0.0, np.log(np.maximum(pi_b, 1e-300)), -np.inf)
    base_scale = np.maximum(1.0 - alpha_fm * a_sub, 0.0)
    log_base_s = np.where(base_scale > 0.0, np.log(np.maximum(base_scale, 1e-300)), -np.inf)
    log_prior[:, :L] = log_base_s[:, None] + log_pi_b[None, :]

    fm_rows_all = np.flatnonzero(fm_active)
    if alpha_fm > 0.0 and fm_rows_all.size > 0:
        log_w_fm = np.where(w_fm > 0.0, np.log(np.maximum(w_fm, 1e-300)), -np.inf)
        log_fm_s = np.log(np.maximum(alpha_fm * a_sub[fm_rows_all], 1e-300))
        log_prior[fm_rows_all, L:] = log_fm_s[:, None] + log_w_fm[None, :]

    ll_all = np.concatenate([loglik_base, loglik_fm], axis=1)
    lw = ll_all + log_prior
    lmax = np.max(lw, axis=1, keepdims=True)
    W_all = np.exp(lw - lmax)
    W_all /= np.sum(W_all, axis=1, keepdims=True)

    pm_sub, psd_sub, lfdr_sub, lfsr_sub = _multivariate_mash_plus_fm_posterior(
        B_sub,
        S_comp_sub,
        gamma_sub,
        V_corr_mat,
        patterns,
        Sigma_list,
        W_all[:, :L],
        pi_b,
        F_sub,
        a_sub,
        mu_fm_grid,
        W_all[:, L:],
        alpha_fm,
        rho_par,
        rho_perp,
        unit_scale,
    )

    pm_out = nan_gr.copy()
    psd_out = nan_gr.copy()
    lfdr_out = nan_gr.copy()
    lfsr_out = nan_gr.copy()
    p_any_out = nan_g.copy()
    pm_out[obs_rows] = pm_sub
    psd_out[obs_rows] = psd_sub
    lfdr_out[obs_rows] = lfdr_sub
    lfsr_out[obs_rows] = lfsr_sub
    p_any_out[obs_rows] = np.clip(1.0 - W_all[:, 0], 0.0, 1.0)
    q_mfdr, q_mfdr_glob = _compute_q_mfdr(lfsr_out)

    return {
        "pm": pm_out,
        "psd": psd_out,
        "lfsr": lfsr_out,
        "lfdr": lfdr_out,
        "q_mfdr": q_mfdr,
        "q_mfdr_global": q_mfdr_glob,
        "p_any_nonnull": p_any_out,
        "pi": pi_b,
        "pi_fm_weight": float(alpha_fm),
        "pi_fm_global": float(alpha_fm * float(np.mean(a_sub))),
        "mu_fm_grid": mu_fm_grid * unit_scale,
        "w_fm": w_fm,
        "fm_mode": fm_mode,
        "loglik": float(ll_joint_w - jac_shift),
        "loglik_base": float(ll_base_w - jac_shift),
        "V_corr": V_corr_mat,
        "V_corr_pair_counts": v_pair_counts,
        "S_eff": S_eff,
        "U_list": U_list,
        "cov_names": comp_names,
        "grid": grid_out,
        "n_iter": int(n_iter),
        "converged": bool(converged),
    }


def _multivariate_mash_posterior(
    B_sub: np.ndarray,
    S_comp_sub: np.ndarray,
    gamma_sub: np.ndarray,
    V_corr_mat: np.ndarray,
    patterns: list[tuple[np.ndarray, np.ndarray]],
    Sigma_list: list[np.ndarray],
    W_base: np.ndarray,
    pi_base: np.ndarray,
    unit_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact multivariate Gaussian mixture posterior for zero-mean covariance components."""
    G_obs, R = B_sub.shape
    return _multivariate_mash_plus_fm_posterior(
        B_sub,
        S_comp_sub,
        gamma_sub,
        V_corr_mat,
        patterns,
        Sigma_list,
        W_base,
        pi_base,
        np.zeros((G_obs, R), dtype=np.float64),
        np.zeros(G_obs, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        np.zeros((G_obs, 0), dtype=np.float64),
        0.0,
        0.45,
        0.25,
        unit_scale,
    )


def _multivariate_mash_plus_fm_posterior(
    B_sub: np.ndarray,
    S_comp_sub: np.ndarray,
    gamma_sub: np.ndarray,
    V_corr_mat: np.ndarray,
    patterns: list[tuple[np.ndarray, np.ndarray]],
    Sigma_list: list[np.ndarray],
    W_base: np.ndarray,
    pi_base: np.ndarray,
    F_sub: np.ndarray,
    a_sub: np.ndarray,
    mu_fm_grid: np.ndarray,
    W_fm: np.ndarray,
    alpha_fm: float,
    rho_par: float,
    rho_perp: float,
    unit_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact cancellation-free multivariate mixture posterior for baseline + directional FM priors."""
    G_obs, R = B_sub.shape
    L = len(Sigma_list)
    M_fm = mu_fm_grid.size
    active_base = [l for l in range(1, L) if pi_base[l] > 0.0]

    pm_sub = np.zeros((G_obs, R), dtype=np.float64)
    psd_sub = np.zeros((G_obs, R), dtype=np.float64)
    lfdr_sub = np.zeros((G_obs, R), dtype=np.float64)
    lfsr_sub = np.zeros((G_obs, R), dtype=np.float64)

    diag_R = np.arange(R)
    chunk_size = 2048

    for rows, obs_idx in patterns:
        for start in range(0, rows.size, chunk_size):
            end = min(start + chunk_size, rows.size)
            c_rows = rows[start:end]
            B_c = c_rows.size
            b_c = B_sub[c_rows][:, obs_idx]
            V_c = _build_V_for_rows(c_rows, obs_idx, S_comp_sub, gamma_sub, V_corr_mat)

            w0_c = W_base[c_rows, 0:1]
            pm_c = np.zeros((B_c, R), dtype=np.float64)
            p_zero_c = w0_c.repeat(R, axis=1)
            p_pos_c = np.zeros((B_c, R), dtype=np.float64)
            p_neg_c = np.zeros((B_c, R), dtype=np.float64)
            comp_moments: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

            for l in active_base:
                w_l = W_base[c_rows, l]
                if not np.any(w_l > 1e-15):
                    continue
                Sig_l = Sigma_list[l]
                sig_diag = np.diag(Sig_l)
                mu, var = _mvn_posterior_whitened_safe(b_c, None, V_c, Sig_l, obs_idx)

                w_col = w_l[:, None]
                pm_c += w_col * mu
                comp_moments.append((w_col, mu, var))

                zero_p = sig_diag <= 0.0
                z_cols = np.flatnonzero(zero_p)
                if z_cols.size > 0:
                    p_zero_c[:, z_cols] += w_col
                nz_cols = np.flatnonzero(~zero_p)
                if nz_cols.size > 0:
                    mu_nz = mu[:, nz_cols]
                    var_nz = var[:, nz_cols]
                    var_floor = 1e-30 * np.maximum(sig_diag[nz_cols][None, :], 1e-30)
                    pos_v = var_nz > var_floor
                    if np.all(pos_v):
                        zp = mu_nz / np.sqrt(var_nz)
                        p_pos_c[:, nz_cols] += w_col * _pure_norm_sf(-zp)
                        p_neg_c[:, nz_cols] += w_col * _pure_norm_sf(zp)
                    else:
                        pp = np.zeros_like(mu_nz)
                        pn = np.zeros_like(mu_nz)
                        pz = np.zeros_like(mu_nz)
                        if np.any(pos_v):
                            zp = mu_nz[pos_v] / np.sqrt(var_nz[pos_v])
                            pp[pos_v] = _pure_norm_sf(-zp)
                            pn[pos_v] = _pure_norm_sf(zp)
                        det = ~pos_v
                        if np.any(det):
                            pp[det] = np.where(mu_nz[det] > 0.0, 1.0, 0.0)
                            pn[det] = np.where(mu_nz[det] < 0.0, 1.0, 0.0)
                            pz[det] = np.where(mu_nz[det] == 0.0, 1.0, 0.0)
                        p_pos_c[:, nz_cols] += w_col * pp
                        p_neg_c[:, nz_cols] += w_col * pn
                        p_zero_c[:, nz_cols] += w_col * pz

            if alpha_fm > 0.0 and M_fm > 0:
                f_full_c = F_sub[c_rows]
                a_c = a_sub[c_rows]
                fm_local = np.flatnonzero(a_c > 1e-12)
                if fm_local.size > 0:
                    f_loc = f_full_c[fm_local]
                    f_o = f_loc[:, obs_idx]
                    b_loc = b_c[fm_local]
                    V_loc = V_c[fm_local]
                    ff_full = f_loc[:, :, None] * f_loc[:, None, :]
                    f_loc_sq = f_loc * f_loc
                    for m in range(M_fm):
                        w_m_loc = W_fm[c_rows[fm_local], m]
                        if not np.any(w_m_loc > 1e-15):
                            continue
                        mu_m = float(mu_fm_grid[m])
                        m0_full = mu_m * f_loc
                        diff_o = b_loc - mu_m * f_o
                        Sig_full = ((rho_par * mu_m) ** 2) * ff_full
                        Sig_full[:, diag_R, diag_R] += ((rho_perp * mu_m) ** 2) * f_loc_sq
                        sig_diag_g = np.diagonal(Sig_full, axis1=-2, axis2=-1)

                        mu_loc, var_loc = _mvn_posterior_whitened_safe(diff_o, m0_full, V_loc, Sig_full, obs_idx)

                        w_full_col = np.zeros((B_c, 1), dtype=np.float64)
                        mu_full_c = np.zeros((B_c, R), dtype=np.float64)
                        var_full_c = np.zeros((B_c, R), dtype=np.float64)
                        w_full_col[fm_local, 0] = w_m_loc
                        mu_full_c[fm_local] = mu_loc
                        var_full_c[fm_local] = var_loc
                        pm_c += w_full_col * mu_full_c
                        comp_moments.append((w_full_col, mu_full_c, var_full_c))

                        zero_f = sig_diag_g <= 0.0
                        pos_v = (~zero_f) & (var_loc > 1e-30 * np.maximum(sig_diag_g, 1e-30))
                        pp_loc = np.zeros_like(mu_loc)
                        pn_loc = np.zeros_like(mu_loc)
                        pz_loc = np.where(zero_f, 1.0, 0.0)
                        if np.any(pos_v):
                            zp = mu_loc[pos_v] / np.sqrt(var_loc[pos_v])
                            pp_loc[pos_v] = _pure_norm_sf(-zp)
                            pn_loc[pos_v] = _pure_norm_sf(zp)
                        det_v = (~zero_f) & (~pos_v)
                        if np.any(det_v):
                            pp_loc[det_v] = np.where(mu_loc[det_v] > 0.0, 1.0, 0.0)
                            pn_loc[det_v] = np.where(mu_loc[det_v] < 0.0, 1.0, 0.0)
                            pz_loc[det_v] = np.where(mu_loc[det_v] == 0.0, 1.0, 0.0)
                        p_pos_c[fm_local] += w_m_loc[:, None] * pp_loc
                        p_neg_c[fm_local] += w_m_loc[:, None] * pn_loc
                        p_zero_c[fm_local] += w_m_loc[:, None] * pz_loc

            post_var_c = w0_c * (pm_c * pm_c)
            for w_col, mu_l, var_l in comp_moments:
                diff_l = mu_l - pm_c
                post_var_c += w_col * (var_l + diff_l * diff_l)

            pm_sub[c_rows] = pm_c * unit_scale
            psd_sub[c_rows] = np.sqrt(np.maximum(post_var_c, 0.0)) * unit_scale
            lfdr_sub[c_rows] = np.clip(p_zero_c, 0.0, 1.0)
            lfsr_sub[c_rows] = np.clip(p_zero_c + np.minimum(p_pos_c, p_neg_c), 0.0, 1.0)

    return pm_sub, psd_sub, lfdr_sub, lfsr_sub
