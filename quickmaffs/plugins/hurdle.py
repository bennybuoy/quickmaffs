"""Two-Part CR2 Hurdle Model for Rare-Cell scRNA-seq & MNAR Proteomics.

Pure NumPy + stdlib ``math`` + existing ``quickmaffs`` helpers (ZERO SciPy dependency).

Implements ``run_hurdle_cr2`` combining:
1. **Part 1 (Detection / Presence-Absence CR2):**
   - Exact Firth-penalized logistic regression (Jeffreys invariant prior; Firth 1993)
     with backtracking line search, handling complete/quasi-complete separation
     (both discrete empty arms such as ``4v0``/``8v0`` and continuous linear separation)
     with finite log-odds.
   - Stabilized working-Fisher HC2 / donor-plex-clustered Bell-McCaffrey CR2 variance
     and Pustejovsky-Tipton Satterthwaite degrees of freedom (with cancellation-free
     orthogonal-complement trace evaluation at high leverage, unit-contrast scale
     invariance, and exact contrast-specific cluster replication guard so unreplicated
     single clusters are marked untestable rather than collapsing to fake ``p = 0``).
   - On separated features, applies the exact Heinze-Schemper (2002) Firth penalized
     profile likelihood ratio test (PPLRT) with worst-case cluster design-effect scaling
     (valid for both unpaired and paired donor clusters) against ``F(1, df_BM)``.
   - On 100%-detected features (``D_{gi} == 1`` for all samples), Part 1 is cleanly
     skipped (``p_detect = NaN``, ``log_odds_detect = NaN``, ``part1_testable = False``)
     so omnibus combination passes through 100% to Part 2 without power dilution.
   - Note on count exposure: Part 1 tests observed binary detection probability
     ``P(Y_{gi} > 0 | X_i)`` directly (the standard hurdle occurrence estimand); for
     depth-adjusted count rates across unequal library sizes, interpret Part 1 alongside
     sample sequencing depth.
2. **Part 2 (Positive-Part Conditional Intensity/Abundance CR2):**
   - Delegates strictly positive/detected observations (with native ``NaN`` masking for
     undetected entries) to ``run_tmt_plex_proteomics`` (Huber-CR2 + Smyth EB),
     respecting convergence and replication flags.
   - Supports both ``modality="intensity"`` (log2 LFQ/DIA/AUC intensities where ``NaN``
     or ``<= 0`` marks undetected) and ``modality="counts"`` (non-negative counts where
     ``0`` marks undetected and positive entries use ``log2(Y / exp(log_offset))``).
   - Optional ``use_lod_mnar=True`` conservative empirical-LOD bound test strictly gated
     to verified binary two-arm contrasts with complete detection in one arm
     (``n_arm_obs == n_arm_total >= 3``) and complete absence in the other arm
     (``n_unobs_det == 0``, ``n_unobs_total >= 3``; ``>= 3`` clusters per arm when
     clustered), guaranteeing worst-case null trigger rate ``<= 2^(1 - 2*3) = 0.03125 < 0.05``
     even under arbitrary bimodal censored mixtures.
3. **Omnibus Combination:**
   - Combines Part 1 (``p_detect``) and Part 2 (``p_pos``, or conservative LOD bound)
     via the continuous, monotone Liu-Xie (2020) Cauchy Combination Test (tail-asymptotically
     valid under arbitrary unknown cross-part dependence; Theorem 1 of Liu & Xie 2020),
     with exact 1-part passthrough whenever only one part is testable.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .._design import binary_contrast_arm, empty_arm_direction
from .._identifiers import _validate_fit_params, factor_ids
from ..inference import bh_adjust
from ..multicontrast import f_sf
from ..scale import dispersion_unbiased_size_factors, library_size_factors
from .cross_cohort import _lowess_1d_trend, _smyth_eb_robust, run_tmt_plex_proteomics

_INV_LN2: float = 1.0 / math.log(2.0)


# ---------------------------------------------------------------------------
# Internal Input Validation & Statistical Primitives (Zero SciPy)
# ---------------------------------------------------------------------------


def _is_sparse_matrix(obj: Any) -> bool:
    return hasattr(obj, "tocsr") and hasattr(obj, "toarray") and getattr(obj, "ndim", None) == 2


def _as_real_2d_float(raw: Any, name: str) -> np.ndarray:
    if np.ma.is_masked(raw):
        raise ValueError(f"{name} must not be a masked array.")
    if _is_sparse_matrix(raw):
        arr = np.asarray(raw.toarray())
    else:
        arr = np.asarray(raw)
    if arr.dtype == bool or np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(f"{name} must be real numeric, not boolean.")
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(f"{name} must be real numeric, not complex.")
    if not (np.issubdtype(arr.dtype, np.number) or arr.size == 0):
        raise ValueError(f"{name} must be real numeric, got dtype {arr.dtype}.")
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {out.shape}.")
    return out


def _as_real_1d_float(raw: Any, name: str) -> np.ndarray:
    if np.ma.is_masked(raw):
        raise ValueError(f"{name} must not be a masked array.")
    arr = np.asarray(raw)
    if arr.dtype == bool or np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(f"{name} must be real numeric, not boolean.")
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(f"{name} must be real numeric, not complex.")
    if not (np.issubdtype(arr.dtype, np.number) or arr.size == 0):
        raise ValueError(f"{name} must be real numeric, got dtype {arr.dtype}.")
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {out.shape}.")
    return out


def _sigmoid(eta: np.ndarray) -> np.ndarray:
    """Overflow-safe logistic sigmoid 1 / (1 + exp(-eta)), safe under np.seterr(over='raise')."""
    z = np.asarray(eta, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0.0
    if np.any(pos):
        zp = np.minimum(z[pos], 500.0)
        out[pos] = 1.0 / (1.0 + np.exp(-zp))
    neg = ~pos
    if np.any(neg):
        zn = np.maximum(z[neg], -500.0)
        ez = np.exp(zn)
        out[neg] = ez / (1.0 + ez)
    return out


def _log1pexp(eta: np.ndarray) -> np.ndarray:
    """Overflow-safe log(1 + exp(eta)) via np.logaddexp, safe under np.seterr(over='raise')."""
    return np.logaddexp(0.0, np.asarray(eta, dtype=np.float64))


def _cauchy_combine_pair(p1: float, p2: float) -> float:
    """Continuous, monotone equal-weight Liu-Xie (2020) Cauchy Combination Test for two p-values.

    Continuous at ``p -> 1^-`` (mapping ``(1, p>0) -> 1``) and ``p -> 0^+`` (mapping
    ``(0, p<1) -> 0``), with symmetric neutral value ``0.5`` on the conflicting ``(0, 1)``
    boundary and subnormal-safe lower-tail arithmetic.
    """
    if not (math.isfinite(p1) and math.isfinite(p2)):
        return math.nan
    p1c = min(1.0, max(0.0, float(p1)))
    p2c = min(1.0, max(0.0, float(p2)))

    # Exact monotone boundary handling
    if (p1c == 0.0 and p2c >= 1.0) or (p2c == 0.0 and p1c >= 1.0):
        return 0.5
    if p1c == 0.0 or p2c == 0.0:
        return 0.0
    if p1c >= 1.0 or p2c >= 1.0:
        return 1.0

    # Subnormal-safe reciprocal guard: avoid 1 / (pi * pf) overflow when pf < 1e-300
    if p1c < 1e-300 or p2c < 1e-300:
        if (1.0 - p1c) < 1e-300 or (1.0 - p2c) < 1e-300:
            return 0.5
        # Scale by p_min to stay strictly finite
        p_min = min(p1c, p2c)
        s1 = (p_min / (math.pi * p1c)) if p1c < 1e-15 else p_min * math.tan((0.5 - p1c) * math.pi)
        s2 = (p_min / (math.pi * p2c)) if p2c < 1e-15 else p_min * math.tan((0.5 - p2c) * math.pi)
        t_scaled = 0.5 * (s1 + s2)
        if t_scaled <= 0.0:
            return 1.0
        # For tiny p_min and t_val = t_scaled / p_min >> 1: atan(1 / t_val) / pi ~ p_min / (pi * t_scaled)
        return min(1.0, max(0.0, p_min / (math.pi * t_scaled)))

    terms = []
    for pf in (p1c, p2c):
        if pf < 1e-15:
            term = 1.0 / (math.pi * pf)
        elif (1.0 - pf) < 1e-15:
            term = -1.0 / (math.pi * (1.0 - pf))
        else:
            term = math.tan((0.5 - pf) * math.pi)
        terms.append(0.5 * term)

    t_val = math.fsum(terms)
    if not math.isfinite(t_val):
        return 0.0 if t_val > 0.0 else (1.0 if t_val < 0.0 else math.nan)
    if t_val > 0.0:
        p_cct = math.atan(1.0 / t_val) / math.pi
    else:
        p_cct = 0.5 - math.atan(t_val) / math.pi
    return min(1.0, max(0.0, p_cct)) if math.isfinite(p_cct) else math.nan


def _reduce_design_and_contrast(
    X: np.ndarray,
    contrast: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Center, equilibrate, and SVD-reduce X and contrast to full-rank well-conditioned form.

    Preserves exact rank and estimability under large predictor translations (e.g. ``x + 1e8``)
    and arbitrary column/contrast rescalings.
    """
    N, F = X.shape
    if N < 2 or F < 1:
        raise ValueError(f"X must have shape (N >= 2, F >= 1), got {X.shape}.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values.")
    if contrast.shape != (F,):
        raise ValueError(f"contrast length ({contrast.shape[0]}) must match X columns ({F}).")
    if not np.all(np.isfinite(contrast)):
        raise ValueError("contrast must contain only finite values.")
    c_norm = float(np.linalg.norm(contrast))
    if c_norm == 0.0:
        raise ValueError("contrast must be a non-zero vector.")

    # Step 1: Explicit invertible centering around any constant column (prevents rank collapse on x + 1e8)
    X_c = X.astype(np.float64, copy=True)
    c_c = contrast.astype(np.float64, copy=True)
    col_ptp = np.ptp(X_c, axis=0)
    const_cols = np.flatnonzero((col_ptp == 0.0) & (np.abs(X_c[0]) > 0.0))
    if const_cols.size > 0:
        j0 = int(const_cols[0])
        val0 = float(X_c[0, j0])
        for j in range(F):
            if j == j0 or col_ptp[j] == 0.0:
                continue
            mu_j = float(np.mean(X_c[:, j]))
            if mu_j != 0.0:
                ratio = mu_j / val0
                # X_c[:, j] <- X_c[:, j] - ratio * X_c[:, j0]  (invertible column op T)
                # Corresponding dual transform: c_c[j] <- c_c[j] - ratio * c_c[j0]
                X_c[:, j] -= ratio * X_c[:, j0]
                c_c[j] -= ratio * c_c[j0]

    # Step 2: Column RMS equilibration (X_eq = X_c @ diag(1/scale), c_eq = c_c / scale)
    col_rms = np.sqrt(np.mean(X_c * X_c, axis=0))
    scale = np.where(col_rms > 0.0, col_rms, 1.0)
    X_eq = X_c / scale[None, :]
    c_eq = c_c / scale

    # Reject if contrast puts non-zero weight on an identically zero column
    zero_cols = col_rms == 0.0
    if np.any(zero_cols) and np.any(np.abs(c_c[zero_cols]) > 1e-12 * max(float(np.linalg.norm(c_c)), 1e-30)):
        raise ValueError("contrast is not estimable in the row space of X.")

    c_eq_norm = float(np.linalg.norm(c_eq))
    if not (math.isfinite(c_eq_norm) and c_eq_norm > 0.0):
        raise ValueError("contrast is not estimable in the row space of X.")

    u, s, vt = np.linalg.svd(X_eq, full_matrices=False)
    s_max = float(s.max(initial=0.0))
    if s_max <= 0.0:
        raise ValueError("X has numerical rank 0.")
    tol = s_max * max(N, F) * np.finfo(np.float64).eps
    keep = s > tol
    r = int(np.sum(keep))
    if r == 0:
        raise ValueError("X has numerical rank 0.")

    u_k = u[:, keep]
    s_k = s[keep]
    v_k = vt[keep]  # (r, F)
    vc = v_k @ c_eq
    proj_c = v_k.T @ vc
    if float(np.linalg.norm(proj_c - c_eq)) > 1e-6 * c_eq_norm:
        raise ValueError("contrast is not estimable in the row space of X.")

    sqrt_n = math.sqrt(float(N))
    X_work = u_k * sqrt_n
    c_work = (vc / s_k) * sqrt_n
    w_dual = u_k @ (vc / s_k)

    # Orthonormal basis for ker(c_work^T) in R^r for exact constrained Firth PPLRT
    if r > 1:
        c_dir = c_work / max(float(np.linalg.norm(c_work)), 1e-300)
        _, _, vt_c = np.linalg.svd(c_dir[None, :], full_matrices=True)
        Q_null = vt_c[1:, :].T.copy()  # (r, r - 1)
    else:
        Q_null = np.zeros((r, 0), dtype=np.float64)

    return X_work, c_work, u_k, Q_null, w_dual


# ---------------------------------------------------------------------------
# Part 1 Engine: Firth-Penalized Logistic Regression + HC2 / Bell-McCaffrey CR2
# ---------------------------------------------------------------------------


def _firth_eval(
    y: np.ndarray,
    X_w: np.ndarray,
    beta: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Firth penalized log-likelihood, modified score, Fisher info, and hat diag."""
    eta = X_w @ beta
    pi = _sigmoid(eta)
    w = np.maximum(pi * (1.0 - pi), 1e-12)
    xw = X_w * w[:, None]
    info = X_w.T @ xw
    info = 0.5 * (info + info.T)

    sign, logdet = np.linalg.slogdet(info)
    if sign <= 0.0 or not math.isfinite(logdet):
        r = info.shape[0]
        reg = max(1e-12 * float(np.trace(info)) / max(r, 1), 1e-12)
        info_r = info + reg * np.eye(r, dtype=np.float64)
        sign, logdet = np.linalg.slogdet(info_r)
        if sign <= 0.0 or not math.isfinite(logdet):
            return -math.inf, np.zeros_like(beta), info_r, np.eye(r), pi, np.zeros_like(y)
        info = info_r

    try:
        inv_info = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        inv_info = np.linalg.pinv(info)

    hat = np.clip(w * np.sum((X_w @ inv_info) * X_w, axis=1), 0.0, 1.0)
    ll = float(np.sum(y * eta - _log1pexp(eta)))
    ll_star = ll + 0.5 * float(logdet)
    u_star = (y - pi) + hat * (0.5 - pi)
    score_star = X_w.T @ u_star
    return ll_star, score_star, info, inv_info, pi, hat


def _fit_firth_logistic(
    y: np.ndarray,
    X_w: np.ndarray,
    *,
    Q_sub: np.ndarray | None = None,
    max_iter: int = 60,
    tol: float = 1e-8,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Fit unconstrained or subspace-constrained (beta = Q_sub @ gamma) Firth logistic model.

    Always penalizes using the FULL ``r x r`` Fisher information ``X_w^T W X_w`` so that
    constrained fits match Heinze & Schemper (2002) exact penalized profile likelihood ratio.
    Convergence requires small scaled projected score residual, never trusting stalled steps.
    """
    N, r = X_w.shape
    grad_tol = max(1e-5 * math.sqrt(float(N)), 1e-5)

    if Q_sub is not None and Q_sub.shape[1] == 0:
        beta0 = np.zeros(r, dtype=np.float64)
        ll_s, _, info, inv_info, pi, hat = _firth_eval(y, X_w, beta0)
        return beta0, ll_s, info, inv_info, pi, hat, math.isfinite(ll_s)

    if Q_sub is None:
        beta = np.zeros(r, dtype=np.float64)
    else:
        gamma = np.zeros(Q_sub.shape[1], dtype=np.float64)
        beta = Q_sub @ gamma

    ll_s, score_s, info, inv_info, pi, hat = _firth_eval(y, X_w, beta)
    converged = False

    for _ in range(max_iter):
        if Q_sub is None:
            grad = score_s
            hess = info
        else:
            grad = Q_sub.T @ score_s
            hess = Q_sub.T @ info @ Q_sub
            hess = 0.5 * (hess + hess.T)

        g_inf = float(np.max(np.abs(grad))) if grad.size else 0.0
        if g_inf < tol:
            converged = True
            break

        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]

        if not np.all(np.isfinite(step)):
            break

        max_step = float(np.max(np.abs(step)))
        if max_step > 5.0:
            step = step * (5.0 / max_step)

        alpha = 1.0
        accepted = False
        for _ls in range(25):
            if Q_sub is None:
                beta_try = beta + alpha * step
            else:
                gamma_try = gamma + alpha * step
                beta_try = Q_sub @ gamma_try

            ll_try, score_try, info_try, inv_try, pi_try, hat_try = _firth_eval(y, X_w, beta_try)
            if math.isfinite(ll_try) and ll_try >= ll_s - 1e-12:
                beta = beta_try
                if Q_sub is not None:
                    gamma = gamma_try
                ll_s, score_s, info, inv_info, pi, hat = (
                    ll_try,
                    score_try,
                    info_try,
                    inv_try,
                    pi_try,
                    hat_try,
                )
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            break

        grad_now = score_s if Q_sub is None else (Q_sub.T @ score_s)
        g_now = float(np.max(np.abs(grad_now))) if grad_now.size else 0.0
        if g_now < tol or (float(np.max(np.abs(alpha * step))) < tol and g_now <= grad_tol):
            converged = True
            break

    if not converged:
        grad_fin = score_s if Q_sub is None else (Q_sub.T @ score_s)
        g_fin = float(np.max(np.abs(grad_fin))) if grad_fin.size else 0.0
        converged = math.isfinite(ll_s) and np.all(np.isfinite(beta)) and (g_fin <= grad_tol)

    return beta, ll_s, info, inv_info, pi, hat, converged


def _detect_logistic_separation(
    y: np.ndarray,
    X_w: np.ndarray,
    Q_svd: np.ndarray,
    beta_firth: np.ndarray,
) -> bool:
    """Detect complete or quasi-complete logistic separation (discrete or continuous predictors)."""
    pos_y = y > 0.5
    if (empty_arm_direction(Q_svd, pos_y) is not None) or (
        empty_arm_direction(Q_svd, ~pos_y) is not None
    ):
        return True

    # Signed-design linear separation certificate: s_i * (X_w @ v)_i >= 0 with non-zero max
    s_sign = np.where(pos_y, 1.0, -1.0)
    eta_f = X_w @ beta_firth
    margin_f = s_sign * eta_f
    scale_f = float(np.max(np.abs(eta_f)))
    if scale_f > 1e-8 and float(np.min(margin_f)) >= -1e-7 * scale_f:
        return True

    # Check if unpenalized logistic Newton steps find a separating direction
    # (catches quasi-complete separation tilted away from the Firth direction)
    if float(np.min(margin_f)) > -1.0:
        b = beta_firth.copy()
        r = X_w.shape[1]
        eye_r = np.eye(r, dtype=np.float64)
        for _ in range(15):
            eta = X_w @ b
            m_now = s_sign * eta
            sc = float(np.max(np.abs(eta)))
            if sc > 1e-8 and float(np.min(m_now)) >= -1e-7 * sc:
                return True
            if sc > 18.0:
                return True
            p = _sigmoid(eta)
            w = np.maximum(p * (1.0 - p), 1e-12)
            H = (X_w * w[:, None]).T @ X_w + 1e-10 * eye_r
            g = X_w.T @ (y - p)
            if float(np.max(np.abs(g))) < 1e-6:
                return False
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                return True
            if not np.all(np.isfinite(step)):
                return True
            ms = float(np.max(np.abs(step)))
            if ms > 5.0:
                step = step * (5.0 / ms)
            b = b + step

    return False


def _hc2_bm_df_stable(Q_w: np.ndarray, a_vec: np.ndarray, hat: np.ndarray) -> float:
    """Exact Bell-McCaffrey HC2 Satterthwaite df, cancellation-free even at extreme leverage.

    Uses exact orthogonal-complement QR factorization ``B = U_perp^T diag(a) U_perp``
    (zero subtractive cancellation) whenever ``N <= 256`` or ``min(1 - hat) < 0.01``.
    """
    N, r = Q_w.shape
    min_omh = float(np.min(1.0 - hat)) if hat.size else 1.0
    if N <= 256 or (min_omh < 0.01 and N <= 1024):
        q_full, _ = np.linalg.qr(Q_w, mode="complete")
        U_perp = q_full[:, r:]  # (N, N - r), exact U_perp @ U_perp.T == I - Q_w @ Q_w.T
        if U_perp.shape[1] == 0:
            return 1.0
        K = np.sqrt(np.maximum(a_vec, 0.0))[:, None] * U_perp
        tr_k = float(np.sum(K * K))
        if tr_k <= 0.0:
            return 1.0
        # Non-zero eigenvalues of K K^T equal eigenvalues of K^T K (shape (N-r, N-r))
        B = K.T @ K
        tr_k2 = float(np.sum(B * B))
        return (tr_k * tr_k) / tr_k2 if tr_k2 > 1e-30 * tr_k * tr_k else 1.0

    # Fast O(N r^2) path when N > 256 and leverage is moderate (1 - h >= 0.01)
    tr_k = float(np.sum(a_vec * (1.0 - hat)))
    if tr_k <= 0.0:
        return 1.0
    qaq = Q_w.T @ (a_vec[:, None] * Q_w)
    tr_k2 = float(np.sum(a_vec * a_vec * (1.0 - 2.0 * hat)) + np.sum(qaq * qaq))
    return (tr_k * tr_k) / tr_k2 if tr_k2 > 1e-30 * tr_k * tr_k else 1.0


def _part1_single_pattern(
    y: np.ndarray,
    X_w: np.ndarray,
    c_w: np.ndarray,
    Q_svd: np.ndarray,
    Q_null: np.ndarray,
    cluster_masks: list[np.ndarray] | None,
) -> tuple[float, float, float, float, bool]:
    """Fit Firth logistic + stabilized working-Fisher HC2/CR2 + separation PPLRT guard.

    All internal inference runs on unit-normalized contrast ``c_unit = c_w / ||c_w||_2``
    so ``df_detect`` and ``p_detect`` are strictly invariant to contrast rescaling.
    Returns ``(log_odds, se_detect, df_detect, p_detect, testable)``.
    """
    N, r = X_w.shape
    c_scale = float(np.linalg.norm(c_w))
    if not (math.isfinite(c_scale) and c_scale > 0.0):
        return math.nan, math.nan, math.nan, math.nan, False
    c_u = c_w / c_scale

    beta, ll_full, info, inv_info, pi, hat, conv_full = _fit_firth_logistic(y, X_w, Q_sub=None)
    if (not conv_full) or (not math.isfinite(ll_full)) or (not np.all(np.isfinite(beta))):
        return math.nan, math.nan, math.nan, math.nan, False

    theta_u = float(c_u @ beta)
    w_base = np.maximum(pi * (1.0 - pi), 1e-12)
    # Consistent Firth working-Fisher bread: -d/d(eta) [y - pi + h*(0.5 - pi)] = (1 + h) * pi * (1 - pi)
    w_firth = (1.0 + hat) * w_base
    u_star = (y - pi) + hat * (0.5 - pi)

    H_firth = (X_w * w_firth[:, None]).T @ X_w
    H_sym = 0.5 * (H_firth + H_firth.T)
    eig_h, U_h = np.linalg.eigh(H_sym)
    d_max = float(np.max(eig_h)) if eig_h.size else 0.0
    if not (math.isfinite(d_max) and d_max > 1e-30):
        return math.nan, math.nan, math.nan, math.nan, False

    tol_rank = 1e-12 * d_max
    pos_h = eig_h > tol_rank
    c_proj = U_h.T @ c_u
    c_null2 = float(np.sum(c_proj[~pos_h] ** 2))
    if c_null2 > 1e-8:
        return math.nan, math.nan, math.nan, math.nan, False

    inv_sq = np.where(pos_h, 1.0 / np.sqrt(np.maximum(eig_h, 1e-300)), 0.0)
    inv_eig = np.where(pos_h, 1.0 / np.maximum(eig_h, 1e-300), 0.0)
    B_half = (U_h * inv_sq[None, :]) @ U_h.T
    B_full = (U_h * inv_eig[None, :]) @ U_h.T
    v_w = B_half @ c_u
    v_norm2 = float(np.dot(v_w, v_w))
    if not (math.isfinite(v_norm2) and v_norm2 > 1e-30):
        return math.nan, math.nan, math.nan, math.nan, False

    # Model-based variance under independent Bernoulli observations: c_u^T (X^T W X)^{-1} c_u
    V_model_u = max(float(c_u @ (inv_info @ c_u)), v_norm2)

    if cluster_masks is None:
        if N <= r:
            return math.nan, math.nan, math.nan, math.nan, False
        v_g = B_full @ c_u
        xv = X_w @ v_g
        hat_f = np.clip(w_firth * np.sum((X_w @ B_full) * X_w, axis=1), 0.0, 1.0)
        contrast_norm = max(v_norm2, 1e-30)
        if np.any((hat_f >= 1.0 - 1e-10) & (w_firth * xv * xv > 1e-8 * hat_f * contrast_norm)):
            return math.nan, math.nan, math.nan, math.nan, False

        denom = np.maximum(1.0 - hat_f, 1e-12)
        z_hc2 = (xv * u_star) / np.sqrt(denom)
        V_sand_u = float(np.sum(z_hc2 * z_hc2))

        a_vec = (w_firth * xv * xv) / denom
        Q_w = (X_w * np.sqrt(w_firth)[:, None]) @ B_half
        df_raw = _hc2_bm_df_stable(Q_w, a_vec, hat_f)
        df_bm = float(np.clip(df_raw, 1.0, max(float(N - r), 1.0)))
        V_final_u = max(V_sand_u, V_model_u)
        deff_emp = max(1.0, V_sand_u / max(V_model_u, 1e-30))
    else:
        sum_z2 = 0.0
        tr_k = 0.0
        sum_ab2 = 0.0
        sum_ab_b2 = 0.0
        n_active_cl = 0
        g_sum = np.zeros((r, r), dtype=np.float64)
        replicated = True

        for c_mask in cluster_masks:
            w_p = w_firth[c_mask]
            X_p = X_w[c_mask]
            has_w = bool(np.any(w_p > 0.0))
            M_p = (X_p * w_p[:, None]).T @ X_p
            g_p = X_p.T @ u_star[c_mask]
            bg_p = B_half @ g_p

            S_p = B_half @ M_p @ B_half
            S_p = 0.5 * (S_p + S_p.T)
            lam_p, Q_p = np.linalg.eigh(S_p)

            vt = Q_p.T @ v_w
            bg_t = Q_p.T @ bg_p

            is_unit = lam_p >= 1.0 - 1e-6
            proj_unit_sq = float(np.sum(vt[is_unit] ** 2))
            if has_w and proj_unit_sq > 1e-8 * v_norm2:
                replicated = False

            cl_info = float(np.sum(np.maximum(lam_p, 0.0) * (vt * vt)))
            if has_w and cl_info > 1e-30 * v_norm2:
                n_active_cl += 1

            lj = np.clip(lam_p, 0.0, 1.0 - 1e-12)
            inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))
            a_t = (inv_s * vt) if has_w else np.zeros_like(vt)
            b_t = lj * a_t
            s_p = float(np.dot(a_t, bg_t)) if has_w else float(np.dot(v_w, bg_p))
            sum_z2 += s_p * s_p

            ab = float(np.dot(a_t, b_t))
            b2 = float(np.dot(b_t, b_t))
            tr_k += ab - b2
            sum_ab2 += ab * ab
            sum_ab_b2 += ab * b2
            b_p = Q_p @ b_t
            g_sum += np.outer(b_p, b_p)

        g_frob2 = float(np.sum(g_sum * g_sum))
        tr_k2 = max(sum_ab2 - 2.0 * sum_ab_b2 + g_frob2, 0.0)
        df_raw = (tr_k * tr_k) / tr_k2 if (tr_k > 0.0 and tr_k2 > 1e-30 * tr_k * tr_k) else 0.0

        if (not replicated) or (n_active_cl < 2) or (df_raw < 1.0 - 1e-5):
            return math.nan, math.nan, math.nan, math.nan, False

        df_bm = float(np.clip(df_raw, 1.0, max(float(n_active_cl - 1), 1.0)))
        V_sand_u = sum_z2
        V_final_u = max(V_sand_u, V_model_u)
        deff_emp = max(1.0, V_sand_u / max(V_model_u, 1e-30))

    se_u = math.sqrt(max(V_final_u, 1e-30))
    is_sep = _detect_logistic_separation(y, X_w, Q_svd, beta)

    if is_sep:
        _, ll_null, _, inv_info0, pi0, _, conv_null = _fit_firth_logistic(y, X_w, Q_sub=Q_null)
        if (not conv_null) or (not math.isfinite(ll_null)):
            return math.nan, math.nan, math.nan, math.nan, False

        g2_firth = max(0.0, 2.0 * (ll_full - ll_null))
        deff_sep = 1.0
        if cluster_masks is not None:
            # Exact Cauchy-Schwarz worst-case intra-cluster variance inflation bound over ALL
            # correlation structures in [-1, 1] inside each cluster (including negative cross-arm
            # correlation in paired donor designs!):
            #   Var(sum_{i in C_p} sqrt(w_0i) a_i Z_i) <= (sum_{i in C_p} sqrt(w_0i) |a_i|)^2
            w0 = np.maximum(pi0 * (1.0 - pi0), 1e-12)
            a0 = X_w @ (inv_info0 @ c_u)
            denom_a = float(np.sum(w0 * a0 * a0))
            if denom_a > 1e-30:
                abs_sw0_a = np.sqrt(w0) * np.abs(a0)
                num_cl = 0.0
                for c_mask in cluster_masks:
                    tot_s = float(np.sum(abs_sw0_a[c_mask]))
                    num_cl += tot_s * tot_s
                deff_sep = max(1.0, num_cl / denom_a)

        f_stat = g2_firth / max(1.0, deff_emp, deff_sep)
        p_val = float(f_sf(f_stat, 1.0, df_bm))
    else:
        t_sq = (theta_u * theta_u) / max(V_final_u, 1e-30)
        p_val = float(f_sf(t_sq, 1.0, df_bm))

    p_val = min(1.0, max(0.0, p_val)) if math.isfinite(p_val) else math.nan
    return theta_u * c_scale, se_u * c_scale, df_bm, p_val, math.isfinite(p_val)


# ---------------------------------------------------------------------------
# Public API: run_hurdle_cr2
# ---------------------------------------------------------------------------


def run_hurdle_cr2(
    data: Any,
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    modality: str = "intensity",
    clusters: np.ndarray | None = None,
    log_offset: np.ndarray | None = None,
    c_huber: float | str = 1.8,
    eb_mode: str = "upward_safe",
    eb_trend: bool = False,
    eb_robust: bool = False,
    variance_estimator: str = "hc3",
    lod_quantile: float = 0.10,
    use_lod_mnar: bool = False,
    min_detect_total: int = 2,
) -> dict[str, np.ndarray]:
    """Two-Part CR2 Hurdle Model for Rare-Cell scRNA-seq and MNAR Proteomics.

    Parameters
    ----------
    data : array-like of shape (G, N)
        Feature-by-sample expression matrix (dense array or sparse CSR/CSC matrix).
        - ``modality="intensity"``: log2-scale LFQ/DIA/AUC intensities where ``NaN`` or
          ``<= 0`` denotes undetected entries and finite positive values denote detected
          log2 intensities (infinities are rejected).
        - ``modality="counts"``: non-negative count matrix (scRNA-seq / spectral counts)
          where ``0`` denotes undetected entries and positive values are transformed on
          detected observations via ``log2(Y / exp(log_offset))`` (non-finite or negative
          values are rejected).
    X : ndarray of shape (N, F)
        Sample design matrix.
    contrast : ndarray of shape (F,)
        Estimable 1D linear contrast vector.
    modality : {"intensity", "counts"}, default "intensity"
        Data modality governing detection masking and positive-part log2 abundance.
    clusters : ndarray of shape (N,), optional
        Donor / subject / TMT-plex cluster IDs for exact Bell-McCaffrey CR2 variance.
    log_offset : ndarray of shape (N,) or (G, N), optional
        Natural-log size-factor offset for Part 2 abundance normalization. When
        ``modality="counts"`` and omitted, automatically computed via
        ``dispersion_unbiased_size_factors`` (with library-size fallback).
    c_huber : float or "adaptive", default 1.8
        Huber clipping threshold for Part 2 positive-part CR2 regression (``np.inf`` for OLS,
        ``"adaptive"`` for OLS when ``df_resid <= 6`` else ``1.8``).
    eb_mode : {"upward_safe", "two_sided"}, default "upward_safe"
        Smyth empirical Bayes variance moderation mode for Part 2.
    eb_trend : bool, default False
        Fit a LOWESS intensity-variance trend in Part 2 Smyth EB moderation.
    eb_robust : bool, default False
        Use Winsorized Smyth EB prior with upper-tail hyper-variable outlier protection in Part 2.
    variance_estimator : {"hc3", "hc2"}, default "hc3"
        Unclustered Part 2 sandwich variance estimator (used when ``clusters is None``;
        clustered designs always use exact CR2).
    lod_quantile : float, default 0.10
        Lower per-sample empirical quantile of detected log2 intensities used as the conservative
        empirical limit of detection (LOD) when ``use_lod_mnar=True``.
    use_lod_mnar : bool, default False
        Opt-in left-censored MNAR mode (supported only when ``modality="intensity"``).
        Assumes missingness in the unobserved arm represents left-censoring below the empirical
        limit of detection (LOD); under arbitrary non-monotone / bimodal MCAR nulls, keep the
        default ``use_lod_mnar=False`` (exact Firth PPLRT). When ``True`` on verified pure
        unstratified or block-stratified two-arm contrasts where Part 2 is untestable, one arm
        has complete absence (``>= 3`` samples/clusters in active strata) and the opposite arm
        has complete within-stratum detection (``>= 3`` disjoint, non-duplicated clusters when
        clustered), augments Part 1 with a continuous conservative empirical-LOD moderated F-test.
    min_detect_total : int, default 2
        Minimum total detected observations across all samples for a feature to be tested.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with keys:
        ``lfc_pos_log2``, ``se_pos_log2``, ``p_pos``, ``q_pos``, ``df_pos``,
        ``log_odds_detect``, ``se_detect``, ``p_detect``, ``q_detect``, ``df_detect``,
        ``detect_rate_diff``, ``p_hurdle``, ``q_hurdle``,
        ``testable``, ``part1_testable``, ``part2_testable``, ``lod_used``.
    """
    if modality not in ("intensity", "counts"):
        raise ValueError(f"modality must be 'intensity' or 'counts', got {modality!r}.")
    if eb_mode not in ("upward_safe", "two_sided"):
        raise ValueError(f"eb_mode must be 'upward_safe' or 'two_sided', got {eb_mode!r}.")
    if variance_estimator not in ("hc3", "hc2"):
        raise ValueError(
            f"variance_estimator must be 'hc3' or 'hc2', got {variance_estimator!r}."
        )
    if not isinstance(eb_trend, (bool, np.bool_)):
        raise TypeError(f"eb_trend must be a bool, got {type(eb_trend).__name__}.")
    if not isinstance(eb_robust, (bool, np.bool_)):
        raise TypeError(f"eb_robust must be a bool, got {type(eb_robust).__name__}.")
    if isinstance(c_huber, str):
        if c_huber != "adaptive":
            raise ValueError(
                f"c_huber must be a positive number, inf, or 'adaptive', got {c_huber!r}."
            )
    else:
        _validate_fit_params(c_huber=c_huber)
    if isinstance(min_detect_total, (bool, np.bool_)) or not isinstance(
        min_detect_total, (int, np.integer)
    ):
        raise ValueError(f"min_detect_total must be an integer >= 1, got {min_detect_total!r}.")
    min_det = int(min_detect_total)
    if min_det < 1:
        raise ValueError(f"min_detect_total must be an integer >= 1, got {min_detect_total!r}.")
    if isinstance(lod_quantile, (bool, np.bool_)):
        raise ValueError("lod_quantile must be a finite float in (0, 0.5).")
    lod_q = float(lod_quantile)
    if not math.isfinite(lod_q) or lod_q <= 0.0 or lod_q >= 0.5:
        raise ValueError(f"lod_quantile must be finite in (0, 0.5), got {lod_quantile!r}.")
    if not isinstance(use_lod_mnar, (bool, np.bool_)):
        raise ValueError(f"use_lod_mnar must be a bool, got {type(use_lod_mnar).__name__}.")
    if bool(use_lod_mnar) and modality != "intensity":
        raise ValueError("use_lod_mnar=True is only supported for modality='intensity'.")

    Y = _as_real_2d_float(data, "data")
    G, N = Y.shape
    X_arr = _as_real_2d_float(X, "X")
    if X_arr.shape[0] != N:
        raise ValueError(f"X rows ({X_arr.shape[0]}) must match data columns (N={N}).")
    c_arr = _as_real_1d_float(contrast, "contrast")

    X_work, c_work, Q_svd, Q_null, w_dual = _reduce_design_and_contrast(X_arr, c_arr)

    # Validate clusters if provided
    cluster_masks: list[np.ndarray] | None = None
    cl_inv: np.ndarray | None = None
    if clusters is not None:
        cl_uniq, cl_inv = factor_ids(clusters, "clusters")
        if len(cl_inv) != N:
            raise ValueError(f"clusters length ({len(cl_inv)}) must match N={N}.")
        P_cl = len(cl_uniq)
        if P_cl < 2:
            raise ValueError("clusters must contain at least 2 distinct clusters.")
        cluster_masks = [np.where(cl_inv == p)[0] for p in range(P_cl)]

    # Reject infinities in all modalities; reject NaN/negative in counts
    if np.any(np.isinf(Y)):
        raise ValueError("data must not contain infinite values (+inf or -inf).")

    off_log2_int: np.ndarray | None = None
    if modality == "counts":
        if np.any(np.isnan(Y)):
            raise ValueError("data must not contain NaN values when modality='counts'.")
        if np.any(Y < 0.0):
            raise ValueError("data must contain non-negative counts when modality='counts'.")
        detected = Y > 0.0
        if log_offset is None:
            if G > 0 and np.any(detected):
                sf = dispersion_unbiased_size_factors(Y)
                if (not np.all(np.isfinite(sf))) or np.any(sf <= 0.0):
                    sf = library_size_factors(Y)
            else:
                sf = np.ones(N, dtype=np.float64)
            off_log2 = np.log(np.maximum(sf, 1e-12))[None, :] * _INV_LN2
        else:
            off_arr = np.asarray(log_offset, dtype=np.float64)
            if off_arr.ndim == 1:
                if off_arr.shape != (N,) or not np.all(np.isfinite(off_arr)):
                    raise ValueError(f"1D log_offset must be finite of shape ({N},).")
                off_log2 = (off_arr * _INV_LN2)[None, :]
            elif off_arr.ndim == 2:
                if off_arr.shape != (G, N) or not np.all(np.isfinite(off_arr)):
                    raise ValueError(f"2D log_offset must be finite of shape ({G}, {N}).")
                off_log2 = off_arr * _INV_LN2
            else:
                raise ValueError(f"log_offset must be 1D (N,) or 2D (G, N), got ndim={off_arr.ndim}.")

        Y_pos_log2 = np.full((G, N), np.nan, dtype=np.float64)
        if np.any(detected):
            safe_pos = np.where(detected, Y, 1.0)
            log2_y = np.log2(safe_pos) - off_log2
            Y_pos_log2 = np.where(detected, log2_y, np.nan)
    else:
        # modality == "intensity": NaN or <= 0 marks undetected; finite > 0 is detected log2 abundance
        detected = np.isfinite(Y) & (Y > 0.0)
        Y_pos_log2 = np.where(detected, Y, np.nan)
        if log_offset is not None:
            off_arr = np.asarray(log_offset, dtype=np.float64)
            if off_arr.ndim == 1:
                if off_arr.shape != (N,) or not np.all(np.isfinite(off_arr)):
                    raise ValueError(f"1D log_offset must be finite of shape ({N},).")
                off_log2_int = (off_arr * _INV_LN2)[None, :]
                Y_pos_log2 = Y_pos_log2 - off_log2_int
            elif off_arr.ndim == 2:
                if off_arr.shape != (G, N) or not np.all(np.isfinite(off_arr)):
                    raise ValueError(f"2D log_offset must be finite of shape ({G}, {N}).")
                off_log2_int = off_arr * _INV_LN2
                Y_pos_log2 = Y_pos_log2 - off_log2_int
            else:
                raise ValueError(f"log_offset must be 1D (N,) or 2D (G, N), got ndim={off_arr.ndim}.")

    n_det = np.sum(detected, axis=1).astype(np.int64)
    eligible = n_det >= min_det

    log_odds_detect = np.full(G, np.nan, dtype=np.float64)
    se_detect = np.full(G, np.nan, dtype=np.float64)
    df_detect = np.full(G, np.nan, dtype=np.float64)
    p_detect = np.full(G, np.nan, dtype=np.float64)
    detect_rate_diff = np.full(G, np.nan, dtype=np.float64)
    part1_testable = np.zeros(G, dtype=bool)

    lfc_pos_log2 = np.full(G, np.nan, dtype=np.float64)
    se_pos_log2 = np.full(G, np.nan, dtype=np.float64)
    df_pos = np.full(G, np.nan, dtype=np.float64)
    p_pos = np.full(G, np.nan, dtype=np.float64)
    part2_testable = np.zeros(G, dtype=bool)
    lod_used = np.zeros(G, dtype=bool)

    if G == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.empty(0, dtype=bool)
        return {
            "lfc_pos_log2": empty_f.copy(),
            "se_pos_log2": empty_f.copy(),
            "p_pos": empty_f.copy(),
            "q_pos": empty_f.copy(),
            "df_pos": empty_f.copy(),
            "log_odds_detect": empty_f.copy(),
            "se_detect": empty_f.copy(),
            "p_detect": empty_f.copy(),
            "q_detect": empty_f.copy(),
            "df_detect": empty_f.copy(),
            "detect_rate_diff": empty_f.copy(),
            "p_hurdle": empty_f.copy(),
            "q_hurdle": empty_f.copy(),
            "testable": empty_b.copy(),
            "part1_testable": empty_b.copy(),
            "part2_testable": empty_b.copy(),
            "lod_used": empty_b.copy(),
        }

    # Exact dual-weighted detection rate difference (equals mean(D_case) - mean(D_ctrl) on 2-arm designs)
    D_float = detected.astype(np.float64)
    detect_rate_diff[eligible] = D_float[eligible] @ w_dual

    # -----------------------------------------------------------------------
    # Part 1: Firth Logistic Regression + Stabilized HC2 / CR2 + Separation Guard
    # -----------------------------------------------------------------------
    # Features with 100% detection (n_det == N) skip Part 1 cleanly (log_odds_detect & p_detect = NaN)
    part1_candidates = np.flatnonzero(eligible & (n_det < N))
    pattern_cache: dict[bytes, tuple[float, float, float, float, bool]] = {}
    max_cache_entries = 16384
    for g in part1_candidates:
        key = np.packbits(detected[g]).tobytes()
        cached = pattern_cache.get(key)
        if cached is None:
            cached = _part1_single_pattern(
                D_float[g],
                X_work,
                c_work,
                Q_svd,
                Q_null,
                cluster_masks,
            )
            if len(pattern_cache) < max_cache_entries:
                pattern_cache[key] = cached
        theta_g, se_g, df_g, p_g, ok_g = cached
        if ok_g:
            log_odds_detect[g] = theta_g
            se_detect[g] = se_g
            df_detect[g] = df_g
            p_detect[g] = p_g
            part1_testable[g] = True

    # -----------------------------------------------------------------------
    # Part 2: Positive-Part Conditional Intensity/Abundance CR2 + Smyth EB
    # -----------------------------------------------------------------------
    pos_res: dict[str, np.ndarray] | None = None
    if np.any(eligible):
        Y_p2 = Y_pos_log2.copy()
        Y_p2[~eligible, :] = np.nan
        pos_res = run_tmt_plex_proteomics(
            Y_p2,
            X_arr,
            c_arr,
            plex_ids=clusters,
            c_huber=c_huber,
            eb_mode=eb_mode,
            variance_estimator=variance_estimator,
            eb_trend=bool(eb_trend),
            eb_robust=bool(eb_robust),
            mode_shift_warn_threshold=None,
        )
        p2_valid = np.asarray(pos_res["valid_protein"], dtype=bool) & eligible
        p2_conv = np.asarray(pos_res["converged"], dtype=bool)
        p2_se = np.asarray(pos_res["se_log2"], dtype=np.float64)
        p2_t = np.asarray(pos_res["t_stat"], dtype=np.float64)
        p2_p = np.asarray(pos_res["p_raw"], dtype=np.float64)
        p2_lfc = np.asarray(pos_res["lfc_log2"], dtype=np.float64)
        p2_df = np.asarray(pos_res["df_eff"], dtype=np.float64)

        unrep = (p2_se == 1e6) & (p2_t == 0.0) & (p2_p == 1.0)
        p2_ok = (
            p2_valid
            & p2_conv
            & (~unrep)
            & np.isfinite(p2_p)
            & np.isfinite(p2_lfc)
            & np.isfinite(p2_se)
        )

        lfc_pos_log2[p2_ok] = p2_lfc[p2_ok]
        se_pos_log2[p2_ok] = p2_se[p2_ok]
        df_pos[p2_ok] = p2_df[p2_ok]
        p_pos[p2_ok] = np.clip(p2_p[p2_ok], 0.0, 1.0)
        part2_testable[p2_ok] = True

    # -----------------------------------------------------------------------
    # Optional Conservative Empirical-LOD Bound for Left-Censored One-Arm MNAR
    # -----------------------------------------------------------------------
    # Opt-in left-censored MNAR mode (modality="intensity"). Strictly gated to verified
    # pure unstratified or block-stratified two-arm contrasts (exact Mantel-Haenszel sample
    # weight vector collinear with requested contrast, contrast-scale invariant), with strata
    # derived invariantly from X_work @ Q_null, raw-scale sample LOD adjusted by each target
    # feature's own log_offset, disjoint non-duplicated active-stratum clusters (>= 3 per arm),
    # and continuous zero-excess transition into Part 1.
    p_lod = np.full(G, np.nan, dtype=np.float64)
    if use_lod_mnar and modality == "intensity" and np.any(detected):
        # Scale-invariant binary arm recovery: rescale contrast by sum of positive dual weights
        pos_w_sum = float(np.sum(w_dual[w_dual > 0.0]))
        neg_w_sum = float(-np.sum(w_dual[w_dual < 0.0]))
        bin_arm = None
        if pos_w_sum > 0.0 and math.isfinite(pos_w_sum):
            bin_arm = binary_contrast_arm(X_arr, c_arr / pos_w_sum)
        if bin_arm is None and neg_w_sum > 0.0 and math.isfinite(neg_w_sum):
            bin_arm = binary_contrast_arm(X_arr, -c_arr / neg_w_sum)
        if bin_arm is None:
            bin_arm = binary_contrast_arm(X_arr, c_arr)

        if bin_arm is not None:
            # Derive strata invariantly from the equilibrated null-contrast subspace X_work @ Q_null
            if Q_null.shape[1] == 0:
                strata = np.zeros(N, dtype=np.int64)
                n_strata = 1
            else:
                u_null = X_work @ Q_null
                u_null = u_null - np.mean(u_null, axis=0, keepdims=True)
                u_ptp = np.ptp(u_null, axis=0)
                xw_ref = max(float(np.max(np.abs(X_work))), 1.0)
                vary_cols = u_ptp > 1e-10 * xw_ref
                if np.any(vary_cols):
                    u_norm = u_null[:, vary_cols] / u_ptp[vary_cols][None, :]
                    u_key = np.round(u_norm, 6)
                    u_key[u_key == 0.0] = 0.0
                    _, strata = np.unique(u_key, axis=0, return_inverse=True)
                    n_strata = int(np.max(strata)) + 1
                else:
                    strata = np.zeros(N, dtype=np.int64)
                    n_strata = 1

            # Verify requested contrast is strictly proportional to the stratified two-arm
            # Mantel-Haenszel comparison (rejects mixed treatment+lab or intercept contrasts!)
            w_strat = np.zeros(N, dtype=np.float64)
            for s in range(n_strata):
                sm1 = (strata == s) & (bin_arm > 0.5)
                sm0 = (strata == s) & (bin_arm <= 0.5)
                n1_s = int(np.sum(sm1))
                n0_s = int(np.sum(sm0))
                if n1_s > 0 and n0_s > 0:
                    h_s = (float(n1_s) * float(n0_s)) / float(n1_s + n0_s)
                    w_strat[sm1] = h_s / float(n1_s)
                    w_strat[sm0] = -h_s / float(n0_s)

            c_strat_w = X_work.T @ w_strat
            c_strat_norm = float(np.linalg.norm(c_strat_w))
            c_work_norm = float(np.linalg.norm(c_work))
            contrast_matches_arm = False
            if c_strat_norm > 1e-12 and c_work_norm > 1e-12:
                c_strat_u = c_strat_w / c_strat_norm
                c_work_u = c_work / c_work_norm
                sgn_align = 1.0 if float(np.dot(c_strat_u, c_work_u)) >= 0.0 else -1.0
                contrast_matches_arm = float(np.linalg.norm(c_strat_u - sgn_align * c_work_u)) <= 1e-7

            case_mask = w_strat > 0.0
            ctrl_mask = w_strat < 0.0
            n_case_tot = int(np.sum(case_mask))
            n_ctrl_tot = int(np.sum(ctrl_mask))

            if contrast_matches_arm and n_case_tot >= 3 and n_ctrl_tot >= 3:
                # Sample-specific conservative empirical LOD on RAW (un-offset) detected scale;
                # each target feature's own log_offset is subtracted on the censored side below!
                all_raw_vals = Y[detected]
                global_raw_lod = float(np.quantile(all_raw_vals, lod_q))
                lod_raw_sample = np.full(N, global_raw_lod, dtype=np.float64)
                for j in range(N):
                    col_vals = Y[detected[:, j], j]
                    if col_vals.size >= 5:
                        lod_raw_sample[j] = float(np.quantile(col_vals, lod_q))

                # Proteome low-abundance prior variance s2_prior & prior df from Part 2
                s2_prior = 0.25
                df_prior = 3.0
                if pos_res is not None and int(np.sum(part2_testable)) >= 10:
                    sig_p2 = np.asarray(pos_res["sigma_robust"], dtype=np.float64)[part2_testable]
                    fin_sig = np.isfinite(sig_p2) & (sig_p2 > 0.0)
                    if int(np.sum(fin_sig)) >= 10:
                        idx_p2 = np.flatnonzero(part2_testable)[fin_sig]
                        s2_p2 = np.maximum(sig_p2[fin_sig] ** 2, 1e-6)
                        med_s2_p2 = float(np.median(s2_p2))
                        if s2_p2.size >= 20:
                            det_p2 = detected[idx_p2]
                            n_p2 = np.maximum(np.sum(det_p2, axis=1), 1)
                            abund_p2 = np.sum(np.where(det_p2, Y_pos_log2[idx_p2], 0.0), axis=1) / n_p2
                            trend_ls2 = _lowess_1d_trend(abund_p2, np.log(s2_p2), frac=0.35)
                            q10_abund = float(np.quantile(abund_p2, 0.10))
                            q10_idx = int(np.argmin(np.abs(abund_p2 - q10_abund)))
                            s2_low = float(math.exp(trend_ls2[q10_idx]))
                            s2_prior = max(s2_low, med_s2_p2)
                        else:
                            s2_prior = med_s2_p2
                        if cl_inv is not None:
                            df_p2_eb = np.maximum(
                                np.minimum(
                                    np.asarray(pos_res["df_eff"], dtype=np.float64)[idx_p2],
                                    np.asarray(pos_res["n_plex_obs"], dtype=np.float64)[idx_p2] - 1.0,
                                ),
                                1.0,
                            )
                        else:
                            df_p2_eb = np.maximum(
                                np.asarray(pos_res["n_obs"], dtype=np.float64)[idx_p2] - float(X_work.shape[1]),
                                1.0,
                            )
                        d0_lod, _, _ = _smyth_eb_robust(
                            s2_p2 / max(s2_prior, 1e-12), df_p2_eb, robust=True, d0_cap=50.0
                        )
                        df_prior = float(np.clip(d0_lod, 3.0, 50.0))
                else:
                    row_vars = []
                    for g_bg in np.flatnonzero(n_det >= 4):
                        for arm_m in (case_mask, ctrl_mask):
                            m_a = detected[g_bg] & arm_m
                            if int(np.sum(m_a)) >= 3:
                                vals = Y_pos_log2[g_bg, m_a]
                                row_vars.append(float(np.var(vals, ddof=1)))
                    if row_vars:
                        s2_prior = float(np.median(row_vars))
                if (not math.isfinite(s2_prior)) or s2_prior < 1e-4:
                    s2_prior = 0.25

                cand_mnar = np.flatnonzero(part1_testable & (~part2_testable))
                for g in cand_mnar:
                    det_case = detected[g] & case_mask
                    det_ctrl = detected[g] & ctrl_mask
                    nc = int(np.sum(det_case))
                    nt = int(np.sum(det_ctrl))

                    if nt == 0 and nc >= 3:
                        obs_arm = case_mask
                        miss_arm = ctrl_mask
                        n_obs_arm_tot = n_case_tot
                        k_obs_tot = nc
                    elif nc == 0 and nt >= 3:
                        obs_arm = ctrl_mask
                        miss_arm = case_mask
                        n_obs_arm_tot = n_ctrl_tot
                        k_obs_tot = nt
                    else:
                        continue

                    if n_strata == 1 and k_obs_tot != n_obs_arm_tot:
                        continue

                    # Target feature's offset-adjusted per-sample LOD
                    if off_log2_int is None:
                        lod_g = lod_raw_sample
                    elif off_log2_int.shape[0] == 1:
                        lod_g = lod_raw_sample - off_log2_int[0]
                    else:
                        lod_g = lod_raw_sample - off_log2_int[g]

                    # Step 1: Identify active strata first and verify complete within-stratum detection
                    active_strata: list[int] = []
                    max_stratum_obs = 0
                    valid_strata_ok = True
                    for s in range(n_strata):
                        sm_obs_all = (strata == s) & obs_arm
                        sm_miss = (strata == s) & miss_arm
                        sm_obs_det = sm_obs_all & detected[g]
                        k_s = int(np.sum(sm_obs_det))
                        n_s_obs = int(np.sum(sm_obs_all))
                        n_s_miss = int(np.sum(sm_miss))
                        if k_s == 0:
                            continue
                        if k_s != n_s_obs or n_s_miss == 0:
                            valid_strata_ok = False
                            break
                        max_stratum_obs = max(max_stratum_obs, n_s_obs)
                        active_strata.append(s)

                    if (not valid_strata_ok) or (not active_strata):
                        continue
                    if n_strata >= 2:
                        min_req = (
                            n_obs_arm_tot
                            if max_stratum_obs < 2
                            else max(3, int(math.ceil((2.0 / 3.0) * n_obs_arm_tot)))
                        )
                        if k_obs_tot < min_req:
                            continue

                    # Step 2: Strict active-strata cluster checks (disjoint arms, >= 3 distinct
                    # contributing clusters per arm, no cluster duplicated across strata!)
                    if cl_inv is not None:
                        seen_obs_cls: set[int] = set()
                        seen_miss_cls: set[int] = set()
                        cl_valid = True
                        for s in active_strata:
                            sm_obs_det = (strata == s) & obs_arm & detected[g]
                            sm_miss = (strata == s) & miss_arm
                            obs_cls_s = [int(v) for v in np.unique(cl_inv[sm_obs_det])]
                            miss_cls_s = [int(v) for v in np.unique(cl_inv[sm_miss])]
                            if any(cl in seen_obs_cls for cl in obs_cls_s) or any(
                                cl in seen_miss_cls for cl in miss_cls_s
                            ):
                                # Same donor/cluster spans multiple active strata -> skip independent-stratum LOD
                                cl_valid = False
                                break
                            seen_obs_cls.update(obs_cls_s)
                            seen_miss_cls.update(miss_cls_s)
                        if (
                            (not cl_valid)
                            or len(seen_obs_cls) < 3
                            or len(seen_miss_cls) < 3
                            or (not seen_obs_cls.isdisjoint(seen_miss_cls))
                        ):
                            continue

                    # Step 3: Within-stratum exceedance & pooled variance (cluster-averaged on BOTH sides)
                    diffs: list[float] = []
                    weights: list[float] = []
                    rss = 0.0
                    df_obs = 0
                    miss_units_seen = 0
                    for s in active_strata:
                        sm_obs_det = (strata == s) & obs_arm & detected[g]
                        sm_miss = (strata == s) & miss_arm
                        if cl_inv is not None:
                            obs_cls_s = np.unique(cl_inv[sm_obs_det])
                            y_o = np.array(
                                [float(np.mean(Y_pos_log2[g, sm_obs_det & (cl_inv == cl)])) for cl in obs_cls_s],
                                dtype=np.float64,
                            )
                            miss_cls_s = np.unique(cl_inv[sm_miss])
                            lod_miss_cls = np.array(
                                [float(np.mean(lod_g[sm_miss & (cl_inv == cl)])) for cl in miss_cls_s],
                                dtype=np.float64,
                            )
                            lod_s = float(np.mean(lod_miss_cls))
                            n_miss_s = int(miss_cls_s.size)
                        else:
                            y_o = Y_pos_log2[g, sm_obs_det]
                            lod_s = float(np.mean(lod_g[sm_miss]))
                            n_miss_s = int(np.sum(sm_miss))
                        mu_o = float(np.mean(y_o))
                        diffs.append(mu_o - lod_s)
                        weights.append(float(y_o.size))
                        miss_units_seen += n_miss_s
                        if y_o.size >= 2:
                            rss += float(np.sum((y_o - mu_o) ** 2))
                            df_obs += int(y_o.size) - 1

                    w_arr = np.asarray(weights, dtype=np.float64)
                    d_arr = np.asarray(diffs, dtype=np.float64)
                    n_eff_obs = float(np.sum(w_arr))
                    if n_eff_obs < 3.0 or miss_units_seen < 3:
                        continue
                    delta = float(np.sum(w_arr * d_arr) / n_eff_obs)
                    if df_obs == 0 and d_arr.size >= 2:
                        rss = float(np.sum((d_arr - delta) ** 2))
                        df_obs = int(d_arr.size) - 1

                    lod_used[g] = True
                    p_det_g = float(p_detect[g])
                    if delta <= 0.0:
                        p_lod[g] = p_det_g
                        continue

                    s2_post = (rss + df_prior * s2_prior) / (float(df_obs) + df_prior)
                    n_eff_miss = float(max(miss_units_seen, 1))
                    var_delta = 1.5 * s2_post * (1.0 / n_eff_obs + 1.0 / n_eff_miss)
                    t_lod = delta / math.sqrt(max(var_delta, 1e-18))
                    p_raw_lod = float(f_sf(t_lod * t_lod, 1.0, float(df_obs) + df_prior))
                    # Continuous monotone transition across delta = 0: never degrades Part 1 near LOD
                    p_lod[g] = min(p_raw_lod, p_det_g) if math.isfinite(p_raw_lod) else p_det_g

    # -----------------------------------------------------------------------
    # Omnibus Combination (Continuous Cauchy Combination + 1-Part Passthrough)
    # -----------------------------------------------------------------------
    p_hurdle = np.full(G, np.nan, dtype=np.float64)
    for g in range(G):
        ok1 = bool(part1_testable[g])
        ok2 = bool(part2_testable[g])
        if ok1 and ok2:
            p_hurdle[g] = _cauchy_combine_pair(float(p_detect[g]), float(p_pos[g]))
        elif ok1:
            if use_lod_mnar and lod_used[g] and math.isfinite(float(p_lod[g])):
                p_hurdle[g] = _cauchy_combine_pair(float(p_detect[g]), float(p_lod[g]))
            else:
                p_hurdle[g] = float(p_detect[g])
        elif ok2:
            p_hurdle[g] = float(p_pos[g])

    testable = (part1_testable | part2_testable) & np.isfinite(p_hurdle)

    return {
        "lfc_pos_log2": lfc_pos_log2,
        "se_pos_log2": se_pos_log2,
        "p_pos": p_pos,
        "q_pos": bh_adjust(p_pos),
        "df_pos": df_pos,
        "log_odds_detect": log_odds_detect,
        "se_detect": se_detect,
        "p_detect": p_detect,
        "q_detect": bh_adjust(p_detect),
        "df_detect": df_detect,
        "detect_rate_diff": detect_rate_diff,
        "p_hurdle": p_hurdle,
        "q_hurdle": bh_adjust(p_hurdle),
        "testable": testable,
        "part1_testable": part1_testable,
        "part2_testable": part2_testable,
        "lod_used": lod_used,
    }


__all__ = [
    "run_hurdle_cr2",
]
