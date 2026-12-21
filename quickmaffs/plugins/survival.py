"""Censored Clinical Survival Cox-Score Huber-CR2 Plugin (`run_survival_cr2`) for quickmaffs.

Pure NumPy + stdlib math + existing `quickmaffs` helpers (ZERO SciPy dependency).

Links raw counts, splice junction ratios, or log2 proteomics directly to right-censored
clinical time-to-event outcomes `(time, event)` via a vectorized O(G N) exact Cox-score
Lin-Wei (1989) + joint Bell-McCaffrey CR2 + Smyth EB engine:

  1. Fits the exact null Cox Proportional Hazards model on scale-standardized clinical
     `covariates` via damped Newton-Raphson on the Breslow partial likelihood (exact handling
     of tied event times; verifies convergence before testing).
  2. Applies outlier-resistant per-feature Huber Winsorization (`c_huber`, with nonzero-median
     fallback for zero-MAD/zero-IQR sparse features) and dimensionless standardization so all
     inference is strictly invariant to arbitrary feature and covariate unit rescaling.
  3. Projects every feature orthogonal to the risk-set-weighted covariate space `Z`, computes
     exact profile Fisher information `I_g`, exact Lin-Wei (1989) per-patient score residuals
     via O(G N) prefix/suffix cumulative sums (with exact joint Cox MLE Newton polish for
     large-effect features), and exact joint `(1 + r_cov) x (1 + r_cov)` hospital/site-clustered
     Bell-McCaffrey CR2 variance with closed-form O(P F^2) Satterthwaite degrees of freedom.
  4. Applies Smyth (2004) empirical Bayes variance moderation, optional `gamma_scale`
     confounding propagation, and BH FDR control.
"""
from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
import math
import warnings
from typing import Any

import numpy as np

from .._identifiers import factor_ids
from .._special import t_sf_two_sided
from ..exact_inference import DonorEvidence, spa_signflip_cr2
from ..inference import bh_adjust
from ..multicontrast import _smyth_eb_parameters_pure, _spd_inv_sqrt, f_sf, matrix_eb_cr2
from ..receipts import FeatureMathReceipt, generate_feature_receipt
from ..scale import (
    _pure_student_sf_ratio,
    dispersion_unbiased_size_factors,
    library_size_factors,
    median_of_ratios_size_factors,
    normalize_norm_method,
    scale_propagated_pvalues,
    scale_robustness_breakpoint,
)
from ..survival_backend import (
    el_spa_cr2,
    finegray_eval_single_native,
    finegray_frailty_batch_native,
    fubini_batch_native,
    has_finegray_native,
    has_survival_native,
    mundlak_winsorize_native,
    stage_a_polish_native,
    stage_b_polish_native,
)

# Maximum G * H tensor elements for materializing full (H, G) DonorEvidence arrays in memory.
# When exceeded, SPA-CR2 and EL-SPA-CR2 run in bounded-memory feature batches rather than skipping.
_SURVIVAL_EVIDENCE_MAX_ELEMENTS: int = 32_000_000
# Maximum G * H * q tensor elements for materializing full (G, H, q) cluster_scores for Matrix-EB.
# When exceeded (for H <= 4096), Matrix-EB streams the exact O(H^2) score_gram in bounded batches.
_SURVIVAL_MEB_MAX_ELEMENTS: int = 48_000_000


def _orthonormalize_covariates(
    Z_raw: np.ndarray,
    strata_codes: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Scale-invariantly center (within strata if provided) and SVD-orthonormalize clinical covariates."""
    N = Z_raw.shape[0]
    if Z_raw.size == 0 or Z_raw.shape[1] == 0:
        return np.zeros((N, 0), dtype=np.float64), 0
    if strata_codes is not None:
        st_c = np.asarray(strata_codes, dtype=np.int64).reshape(-1)
        S_st = int(np.max(st_c)) + 1 if st_c.size > 0 else 0
        cnt_st = np.bincount(st_c, minlength=S_st).astype(np.float64)
        Z_c = Z_raw.astype(np.float64, copy=True)
        for j in range(Z_c.shape[1]):
            sum_st = np.bincount(st_c, weights=Z_c[:, j], minlength=S_st)
            mean_st = sum_st / np.maximum(cnt_st, 1.0)
            Z_c[:, j] -= mean_st[st_c]
    else:
        Z_c = Z_raw - np.mean(Z_raw, axis=0, keepdims=True)

    Z_ref = Z_c[active_mask] if active_mask is not None else Z_c
    if Z_ref.shape[0] < 2:
        return np.zeros((N, 0), dtype=np.float64), 0
    Z_raw_ref = Z_raw[active_mask] if active_mask is not None else Z_raw
    raw_scales = np.max(np.abs(Z_raw_ref), axis=0)
    col_scales = np.max(np.abs(Z_ref), axis=0)
    nz = col_scales > 1e-12 * np.maximum(raw_scales, 1e-300)
    if not np.any(nz):
        return np.zeros((N, 0), dtype=np.float64), 0
    Z_s_ref = Z_ref[:, nz] / col_scales[nz]
    U, s, Vt = np.linalg.svd(Z_s_ref, full_matrices=False)
    tol = max(Z_s_ref.shape) * np.finfo(np.float64).eps * float(s[0])
    keep = s > max(tol, 1e-12 * float(s[0]))
    r = int(np.sum(keep))
    if r == 0:
        return np.zeros((N, 0), dtype=np.float64), 0
    if active_mask is None:
        Q_z = U[:, keep] * math.sqrt(float(N))
    else:
        Z_s_all = Z_c[:, nz] / col_scales[nz]
        Q_z = (Z_s_all @ (Vt[keep].T / s[keep][None, :])) * math.sqrt(float(Z_ref.shape[0]))
        Q_z = np.where(active_mask[:, None], Q_z, 0.0)
    return np.ascontiguousarray(Q_z, dtype=np.float64), r


def _fit_null_cox_breslow(
    t_s: np.ndarray,
    d_s: np.ndarray,
    Q_z: np.ndarray,
    max_iter: int = 40,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Fit exact null Breslow Cox PH model on time-sorted `(t_s, d_s, Q_z)`."""
    N = t_s.size
    r = Q_z.shape[1]

    is_new = np.concatenate(([True], t_s[1:] != t_s[:-1]))
    first_idx = np.flatnonzero(is_new)
    M = first_idx.size
    t_group = np.cumsum(is_new) - 1
    d_m = np.bincount(t_group, weights=d_s, minlength=M).astype(np.float64)
    ev_m = np.flatnonzero(d_m > 0.0)

    gamma = np.zeros(r, dtype=np.float64)
    converged = True

    def _eval_obj(gam: np.ndarray):
        eta = np.clip(Q_z @ gam, -30.0, 30.0) if r > 0 else np.zeros(N, dtype=np.float64)
        w = np.exp(eta)
        S0 = np.cumsum(w[::-1])[::-1][first_idx]
        S0_safe = np.maximum(S0, 1e-300)
        ll = float(np.dot(d_s, eta) - np.dot(d_m[ev_m], np.log(S0_safe[ev_m])))
        if r == 0:
            return ll, w, S0_safe, np.zeros((M, 0), dtype=np.float64), np.zeros(0), np.zeros((0, 0)), False
        clipped = bool(np.any(np.abs(Q_z @ gam) >= 29.5))
        S1 = np.cumsum((Q_z * w[:, None])[::-1], axis=0)[::-1][first_idx]
        Zbar = S1 / S0_safe[:, None]
        grad = (d_s @ Q_z) - (d_m[ev_m] @ Zbar[ev_m])
        QZ2 = (Q_z[:, :, None] * Q_z[:, None, :]) * w[:, None, None]
        S2_ev = np.cumsum(QZ2[::-1], axis=0)[::-1][first_idx[ev_m]]
        cov_ev = (S2_ev / S0_safe[ev_m, None, None]) - (
            Zbar[ev_m, :, None] * Zbar[ev_m, None, :]
        )
        I_zz = np.einsum("m,mij->ij", d_m[ev_m], cov_ev)
        I_zz = 0.5 * (I_zz + I_zz.T)
        return ll, w, S0_safe, Zbar, grad, I_zz, clipped

    if r > 0:
        converged = False
        ll, w, S0, Zbar, grad, I_zz, clipped = _eval_obj(gamma)
        for _ in range(max_iter):
            if float(np.max(np.abs(grad))) < tol and not clipped:
                converged = True
                break
            eigs_z = np.linalg.eigvalsh(I_zz)
            eig_max = float(np.max(eigs_z)) if eigs_z.size else 1.0
            ridge = max(1e-10 * max(eig_max, 1.0), 1e-12)
            try:
                step = np.linalg.solve(I_zz + ridge * np.eye(r, dtype=np.float64), grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(I_zz + ridge * np.eye(r, dtype=np.float64), grad, rcond=None)[0]
            max_lp_step = float(np.max(np.abs(Q_z @ step)))
            if max_lp_step > 2.5:
                step *= 2.5 / max_lp_step

            alpha_ls = 1.0
            accepted = False
            for _ls in range(25):
                cand = gamma + alpha_ls * step
                ll_c, w_c, S0_c, Zbar_c, grad_c, I_zz_c, clip_c = _eval_obj(cand)
                if np.isfinite(ll_c) and ll_c >= ll - 1e-12:
                    gamma, ll, w, S0, Zbar, grad, I_zz, clipped = (
                        cand, ll_c, w_c, S0_c, Zbar_c, grad_c, I_zz_c, clip_c
                    )
                    accepted = True
                    break
                alpha_ls *= 0.5
            if not accepted:
                break
            if float(np.max(np.abs(alpha_ls * step))) < tol and float(np.max(np.abs(grad))) < 1e-5 and not clipped:
                converged = True
                break

        # Final identifiability / monotone-likelihood separation check on eta, I_zz, and gradient
        eigs_final = np.linalg.eigvalsh(I_zz)
        min_eig = float(np.min(eigs_final)) if eigs_final.size else 0.0
        max_eig = float(np.max(eigs_final)) if eigs_final.size else 0.0
        n_ev_tot = float(np.sum(d_s > 0.5))
        max_eta_abs = float(np.max(np.abs(Q_z @ gamma))) if r > 0 else 0.0
        if (
            clipped
            or max_eta_abs >= 18.0
            or float(np.max(np.abs(grad))) > 1e-4
            or max_eig <= 1e-6 * max(n_ev_tot, 1.0)
            or min_eig <= 1e-8 * max_eig
        ):
            converged = False
    else:
        ll, w, S0, Zbar, grad, I_zz, _ = _eval_obj(gamma)

    dH0 = d_m / S0
    H0_m = np.cumsum(dH0)
    H0_i = H0_m[t_group]
    M_i = d_s - w * H0_i

    if r > 0:
        A_z_m = np.cumsum(dH0[:, None] * Zbar, axis=0)
        D_z = w[:, None] * (H0_i[:, None] * Q_z - A_z_m[t_group])
        I_zz_inv = np.linalg.pinv(I_zz, rcond=1e-12, hermitian=True)
        u_Z = Q_z * M_i[:, None] - Zbar[t_group] * d_s[:, None] + w[:, None] * A_z_m[t_group]
        B_zz_m = np.cumsum((Zbar[:, :, None] * Zbar[:, None, :]) * dH0[:, None, None], axis=0)
        A_z_i = A_z_m[t_group]
        h_ZZ = w[:, None, None] * (
            H0_i[:, None, None] * (Q_z[:, :, None] * Q_z[:, None, :])
            - Q_z[:, :, None] * A_z_i[:, None, :]
            - A_z_i[:, :, None] * Q_z[:, None, :]
            + B_zz_m[t_group]
        )
    else:
        A_z_m = np.zeros((M, 0), dtype=np.float64)
        D_z = np.zeros((N, 0), dtype=np.float64)
        I_zz_inv = np.zeros((0, 0), dtype=np.float64)
        u_Z = np.zeros((N, 0), dtype=np.float64)
        h_ZZ = np.zeros((N, 0, 0), dtype=np.float64)

    return {
        "gamma": gamma,
        "converged": bool(converged),
        "loglik": float(ll),
        "w": w,
        "S0": S0,
        "Zbar": Zbar,
        "first_idx": first_idx,
        "t_group": t_group,
        "d_m": d_m,
        "dH0": dH0,
        "H0_i": H0_i,
        "M_i": M_i,
        "D_z": D_z,
        "I_zz": I_zz,
        "I_zz_inv": I_zz_inv,
        "u_Z": u_Z,
        "h_ZZ": h_ZZ,
    }


def _build_active_strata_specs(
    t_s: np.ndarray,
    d_s: np.ndarray,
    st_starts: np.ndarray,
    st_ends: np.ndarray,
) -> tuple[list[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], np.ndarray, int]:
    """Precompute active stratum index specs on `(stratum, time)`-sorted data.

    Skips degenerate strata with `n_s < 2`, zero events, or only single-patient risk sets.
    Returns `(active_specs, active_row_mask, n_informative_events)`.
    """
    N = t_s.size
    active_specs: list[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    active_row_mask = np.zeros(N, dtype=bool)
    n_inf_events = 0
    for s_idx in range(st_starts.size):
        a = int(st_starts[s_idx])
        b = int(st_ends[s_idx])
        n_s = b - a
        if n_s < 2:
            continue
        d_sub = d_s[a:b]
        if float(np.sum(d_sub)) <= 0.0:
            continue
        t_sub = t_s[a:b]
        is_new = np.concatenate(([True], t_sub[1:] != t_sub[:-1]))
        first_idx = np.flatnonzero(is_new)
        M = first_idx.size
        t_group = np.cumsum(is_new) - 1
        d_m = np.bincount(t_group, weights=d_sub, minlength=M).astype(np.float64)
        ev_m = np.flatnonzero(d_m > 0.0)
        rs_size = (n_s - first_idx)[ev_m]
        non_triv = rs_size >= 2
        if not np.any(non_triv):
            continue
        n_inf_events += int(np.sum(d_m[ev_m][non_triv]))
        active_row_mask[a:b] = True
        active_specs.append((s_idx, a, b, first_idx, t_group, d_m, ev_m))
    return active_specs, active_row_mask, n_inf_events


def _fit_null_cox_breslow_stratified(
    t_s: np.ndarray,
    d_s: np.ndarray,
    Q_z: np.ndarray,
    st_starts: np.ndarray,
    st_ends: np.ndarray,
    *,
    active_specs: list[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
    max_iter: int = 40,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Fit exact stratified null Breslow Cox PH model on `(stratum, time)`-sorted data.

    Each stratum has its own baseline hazard `h_{0,s}(t)` while clinical covariate
    coefficients `gamma` are pooled across strata (`grad = sum_s grad_s`, `I_zz = sum_s I_zz_s`).
    Degenerate strata (`n_s < 2` or 0 informative events) contribute identically zero.
    """
    N = t_s.size
    r = Q_z.shape[1]
    if active_specs is None:
        active_specs, active_row_mask, n_inf_events = _build_active_strata_specs(
            t_s, d_s, st_starts, st_ends
        )
    else:
        active_row_mask = np.zeros(N, dtype=bool)
        n_inf_events = 0
        for _s_idx, a, b, first_idx, _t_group, d_m, ev_m in active_specs:
            active_row_mask[a:b] = True
            rs_size = ((b - a) - first_idx)[ev_m]
            n_inf_events += int(np.sum(d_m[ev_m][rs_size >= 2]))

    gamma = np.zeros(r, dtype=np.float64)

    def _eval_obj(gam: np.ndarray):
        w = np.ones(N, dtype=np.float64)
        ll = 0.0
        grad = np.zeros(r, dtype=np.float64)
        I_zz = np.zeros((r, r), dtype=np.float64)
        clipped = False
        per_stratum: list[tuple[np.ndarray, np.ndarray]] = []
        for _s_idx, a, b, first_idx, _t_group, d_m, ev_m in active_specs:
            Qz_s = Q_z[a:b]
            d_sub = d_s[a:b]
            if r > 0:
                lp = Qz_s @ gam
                if bool(np.any(np.abs(lp) >= 29.5)):
                    clipped = True
                eta_s = np.clip(lp, -30.0, 30.0)
            else:
                eta_s = np.zeros(b - a, dtype=np.float64)
            w_s = np.exp(eta_s)
            w[a:b] = w_s
            S0 = np.cumsum(w_s[::-1])[::-1][first_idx]
            S0_safe = np.maximum(S0, 1e-300)
            ll += float(np.dot(d_sub, eta_s) - np.dot(d_m[ev_m], np.log(S0_safe[ev_m])))
            if r > 0:
                S1 = np.cumsum((Qz_s * w_s[:, None])[::-1], axis=0)[::-1][first_idx]
                Zbar = S1 / S0_safe[:, None]
                grad += (d_sub @ Qz_s) - (d_m[ev_m] @ Zbar[ev_m])
                QZ2 = (Qz_s[:, :, None] * Qz_s[:, None, :]) * w_s[:, None, None]
                S2_ev = np.cumsum(QZ2[::-1], axis=0)[::-1][first_idx[ev_m]]
                cov_ev = (S2_ev / S0_safe[ev_m, None, None]) - (
                    Zbar[ev_m, :, None] * Zbar[ev_m, None, :]
                )
                I_zz += np.einsum("m,mij->ij", d_m[ev_m], cov_ev)
            else:
                Zbar = np.zeros((first_idx.size, 0), dtype=np.float64)
            per_stratum.append((S0_safe, Zbar))
        if r > 0:
            I_zz = 0.5 * (I_zz + I_zz.T)
        return ll, w, per_stratum, grad, I_zz, clipped

    converged = True
    if r > 0:
        if len(active_specs) == 0 or n_inf_events == 0:
            converged = False
            ll, w, per_stratum, grad, I_zz, clipped = _eval_obj(gamma)
        else:
            converged = False
            ll, w, per_stratum, grad, I_zz, clipped = _eval_obj(gamma)
            for _ in range(max_iter):
                if float(np.max(np.abs(grad))) < tol and not clipped:
                    converged = True
                    break
                eigs_z = np.linalg.eigvalsh(I_zz)
                eig_max = float(np.max(eigs_z)) if eigs_z.size else 1.0
                ridge = max(1e-10 * max(eig_max, 1.0), 1e-12)
                try:
                    step = np.linalg.solve(I_zz + ridge * np.eye(r, dtype=np.float64), grad)
                except np.linalg.LinAlgError:
                    step = np.linalg.lstsq(I_zz + ridge * np.eye(r, dtype=np.float64), grad, rcond=None)[0]
                max_lp_step = float(np.max(np.abs(Q_z[active_row_mask] @ step)))
                if max_lp_step > 2.5:
                    step *= 2.5 / max_lp_step

                alpha_ls = 1.0
                accepted = False
                for _ls in range(25):
                    cand = gamma + alpha_ls * step
                    ll_c, w_c, ps_c, grad_c, I_zz_c, clip_c = _eval_obj(cand)
                    if np.isfinite(ll_c) and ll_c >= ll - 1e-12:
                        gamma, ll, w, per_stratum, grad, I_zz, clipped = (
                            cand, ll_c, w_c, ps_c, grad_c, I_zz_c, clip_c
                        )
                        accepted = True
                        break
                    alpha_ls *= 0.5
                if not accepted:
                    break
                if float(np.max(np.abs(alpha_ls * step))) < tol and float(np.max(np.abs(grad))) < 1e-5 and not clipped:
                    converged = True
                    break

            eigs_final = np.linalg.eigvalsh(I_zz)
            min_eig = float(np.min(eigs_final)) if eigs_final.size else 0.0
            max_eig = float(np.max(eigs_final)) if eigs_final.size else 0.0
            max_eta_abs = float(np.max(np.abs(Q_z[active_row_mask] @ gamma))) if np.any(active_row_mask) else 0.0
            if (
                clipped
                or max_eta_abs >= 18.0
                or float(np.max(np.abs(grad))) > 1e-4
                or max_eig <= 1e-6 * max(float(n_inf_events), 1.0)
                or min_eig <= 1e-8 * max_eig
            ):
                converged = False
    else:
        ll, w, per_stratum, grad, I_zz, _ = _eval_obj(gamma)

    H0_i = np.zeros(N, dtype=np.float64)
    M_i = np.zeros(N, dtype=np.float64)
    D_z = np.zeros((N, r), dtype=np.float64)
    u_Z = np.zeros((N, r), dtype=np.float64)
    h_ZZ = np.zeros((N, r, r), dtype=np.float64)
    I_zz_inv = np.linalg.pinv(I_zz, rcond=1e-12, hermitian=True) if r > 0 else np.zeros((0, 0), dtype=np.float64)

    strata_info: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for (_s_idx, a, b, first_idx, t_group, d_m, ev_m), (S0_s, Zbar_s) in zip(active_specs, per_stratum):
        dH0_s = d_m / S0_s
        H0_m_s = np.cumsum(dH0_s)
        H0_sub = H0_m_s[t_group]
        w_s = w[a:b]
        d_sub = d_s[a:b]
        M_sub = d_sub - w_s * H0_sub
        H0_i[a:b] = H0_sub
        M_i[a:b] = M_sub
        if r > 0:
            Qz_s = Q_z[a:b]
            A_z_m = np.cumsum(dH0_s[:, None] * Zbar_s, axis=0)
            A_z_i = A_z_m[t_group]
            D_z[a:b] = w_s[:, None] * (H0_sub[:, None] * Qz_s - A_z_i)
            u_Z[a:b] = Qz_s * M_sub[:, None] - Zbar_s[t_group] * d_sub[:, None] + w_s[:, None] * A_z_i
            B_zz_m = np.cumsum((Zbar_s[:, :, None] * Zbar_s[:, None, :]) * dH0_s[:, None, None], axis=0)
            h_ZZ[a:b] = w_s[:, None, None] * (
                H0_sub[:, None, None] * (Qz_s[:, :, None] * Qz_s[:, None, :])
                - Qz_s[:, :, None] * A_z_i[:, None, :]
                - A_z_i[:, :, None] * Qz_s[:, None, :]
                + B_zz_m[t_group]
            )
        strata_info.append((a, b, first_idx, t_group, d_m, ev_m, S0_s, dH0_s, Zbar_s))

    return {
        "gamma": gamma,
        "converged": bool(converged),
        "loglik": float(ll),
        "w": w,
        "H0_i": H0_i,
        "M_i": M_i,
        "D_z": D_z,
        "I_zz": I_zz,
        "I_zz_inv": I_zz_inv,
        "u_Z": u_Z,
        "h_ZZ": h_ZZ,
        "strata_info": strata_info,
        "n_informative_events": int(n_inf_events),
    }


def _huber_winsorize_and_standardize(
    E: np.ndarray, c_huber: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale-invariant outlier-resistant Huber Winsorization + internal standardization.

    Returns `(X_std, feat_scale, n_nonmedian)` where `X_std` has unit sample SD on every
    non-constant row (zero on constant rows) and `feat_scale` maps back to input units.
    For zero-MAD, zero-IQR sparse features, uses the median of nonzero deviations so a single
    extreme spike cannot inflate its own clipping bound.
    """
    G, N = E.shape
    med = np.median(E, axis=1, keepdims=True)
    dev = E - med
    abs_dev = np.abs(dev)
    row_ptp = np.ptp(E, axis=1)
    rel_eps = 1e-12 * np.maximum(row_ptp, 1e-300)
    n_nonmedian = np.sum(abs_dev > rel_eps[:, None], axis=1)

    if not math.isfinite(c_huber):
        X_clip = E.copy()
    else:
        mad_s = 1.482602218505602 * np.median(abs_dev, axis=1)
        need_fb = (row_ptp > 0.0) & (mad_s <= rel_eps)
        scale = mad_s.copy()
        if np.any(need_fb):
            fb_idx = np.flatnonzero(need_fb)
            E_fb = E[fb_idx]
            q25, q75 = np.percentile(E_fb, [25.0, 75.0], axis=1)
            iqr_s = (q75 - q25) / 1.3489795001190734
            still_zero = iqr_s <= rel_eps[fb_idx]
            sc_fb = iqr_s.copy()
            if np.any(still_zero):
                for loc_i in np.flatnonzero(still_zero):
                    g_i = int(fb_idx[loc_i])
                    nz_vals = abs_dev[g_i, abs_dev[g_i] > rel_eps[g_i]]
                    if nz_vals.size > 0:
                        # Median of nonzero deviations is strictly immune to a single huge spike!
                        sc_fb[loc_i] = 1.482602218505602 * float(np.median(nz_vals))
                    else:
                        sc_fb[loc_i] = 0.0
            scale[fb_idx] = sc_fb

        cap = c_huber * scale[:, None]
        X_clip = np.where(scale[:, None] > 0.0, med + np.clip(dev, -cap, cap), E)

    X_c = X_clip - np.mean(X_clip, axis=1, keepdims=True)
    feat_scale = np.std(X_c, axis=1, ddof=1) if N > 1 else np.zeros(G, dtype=np.float64)
    has_var = feat_scale > 0.0
    X_std = np.zeros_like(X_c)
    if np.any(has_var):
        X_std[has_var] = X_c[has_var] / feat_scale[has_var, None]
    return X_std, feat_scale, n_nonmedian


def _polish_joint_cox_mle_single(
    x_std: np.ndarray,
    Q_z: np.ndarray,
    t_group: np.ndarray,
    first_idx: np.ndarray,
    d_s: np.ndarray,
    d_m: np.ndarray,
    ev_m: np.ndarray,
    beta_init: float,
    gamma_init: np.ndarray,
    max_iter: int = 8,
) -> tuple[bool, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact joint Breslow Cox MLE Newton polish for a single large-effect feature.

    Returns `(ok, beta_mle, I_prof_mle, u_joint_mle, h_joint_mle, H_total_mle)` where
    `u_joint_mle` has exact zero sum (`sum_i u_joint_mle == 0`) at the converged MLE.
    """
    N = x_std.size
    r = Q_z.shape[1]
    F = 1 + r
    Z_all = np.column_stack([x_std, Q_z]) if r > 0 else x_std.reshape(-1, 1)
    theta = np.concatenate([[beta_init], gamma_init]) if r > 0 else np.array([beta_init], dtype=np.float64)

    def _eval(th: np.ndarray):
        eta = np.clip(Z_all @ th, -30.0, 30.0)
        w = np.exp(eta)
        S0 = np.maximum(np.cumsum(w[::-1])[::-1][first_idx], 1e-300)
        ll = float(np.dot(d_s, eta) - np.dot(d_m[ev_m], np.log(S0[ev_m])))
        S1 = np.cumsum((Z_all * w[:, None])[::-1], axis=0)[::-1][first_idx]
        Zbar = S1 / S0[:, None]
        grad = (d_s @ Z_all) - (d_m[ev_m] @ Zbar[ev_m])
        Z2 = (Z_all[:, :, None] * Z_all[:, None, :]) * w[:, None, None]
        S2_ev = np.cumsum(Z2[::-1], axis=0)[::-1][first_idx[ev_m]]
        cov_ev = (S2_ev / S0[ev_m, None, None]) - (Zbar[ev_m, :, None] * Zbar[ev_m, None, :])
        H = np.einsum("m,mij->ij", d_m[ev_m], cov_ev)
        H = 0.5 * (H + H.T)
        clipped = bool(np.any(np.abs(Z_all @ th) >= 29.5))
        return ll, w, S0, Zbar, grad, H, clipped

    ll, w, S0, Zbar, grad, H, clipped = _eval(theta)
    for _ in range(max_iter):
        if float(np.max(np.abs(grad))) < 1e-8:
            break
        eig_max = float(np.max(np.linalg.eigvalsh(H)))
        ridge = max(1e-10 * max(eig_max, 1.0), 1e-12)
        try:
            step = np.linalg.solve(H + ridge * np.eye(F, dtype=np.float64), grad)
        except np.linalg.LinAlgError:
            return False, beta_init, 0.0, np.zeros((N, F)), np.zeros((N, F, F)), H
        max_lp = float(np.max(np.abs(Z_all @ step)))
        if max_lp > 2.5:
            step *= 2.5 / max_lp
        alpha_ls = 1.0
        accepted = False
        for _ls in range(15):
            cand = theta + alpha_ls * step
            ll_c, w_c, S0_c, Zbar_c, grad_c, H_c, clip_c = _eval(cand)
            if np.isfinite(ll_c) and ll_c >= ll - 1e-12:
                theta, ll, w, S0, Zbar, grad, H, clipped = cand, ll_c, w_c, S0_c, Zbar_c, grad_c, H_c, clip_c
                accepted = True
                break
            alpha_ls *= 0.5
        if not accepted:
            break
        if float(np.max(np.abs(alpha_ls * step))) < 1e-8:
            break

    eigs = np.linalg.eigvalsh(H)
    max_eta_abs = float(np.max(np.abs(Z_all @ theta)))
    if (
        clipped
        or max_eta_abs >= 18.0
        or float(np.max(np.abs(grad))) > 1e-4
        or float(np.min(eigs)) <= 1e-10 * max(float(np.max(eigs)), 1e-30)
    ):
        return False, beta_init, 0.0, np.zeros((N, F)), np.zeros((N, F, F)), H

    dH0 = d_m / S0
    H0_i = np.cumsum(dH0)[t_group]
    M_i = d_s - w * H0_i
    A_m = np.cumsum(dH0[:, None] * Zbar, axis=0)
    B_m = np.cumsum((Zbar[:, :, None] * Zbar[:, None, :]) * dH0[:, None, None], axis=0)
    A_i = A_m[t_group]
    u_joint = Z_all * M_i[:, None] - Zbar[t_group] * d_s[:, None] + w[:, None] * A_i
    h_joint = w[:, None, None] * (
        H0_i[:, None, None] * (Z_all[:, :, None] * Z_all[:, None, :])
        - Z_all[:, :, None] * A_i[:, None, :]
        - A_i[:, :, None] * Z_all[:, None, :]
        + B_m[t_group]
    )
    H_inv = np.linalg.pinv(H, rcond=1e-12, hermitian=True)
    I_prof_mle = 1.0 / max(float(H_inv[0, 0]), 1e-300)
    return True, float(theta[0]), I_prof_mle, u_joint, h_joint, H


def _polish_joint_cox_mle_single_stratified(
    x_std: np.ndarray,
    Q_z: np.ndarray,
    d_s: np.ndarray,
    strata_info: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    beta_init: float,
    gamma_init: np.ndarray,
    max_iter: int = 8,
) -> tuple[bool, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact stratified joint Breslow Cox MLE Newton polish for a single large-effect feature."""
    N = x_std.size
    r = Q_z.shape[1]
    F = 1 + r
    # Within-stratum center x_std (and Q_z) per active stratum so arbitrary stratum-specific
    # expression offsets cannot trigger linear-predictor clipping or floating-point cancellation
    # (exact mathematical invariance of stratified Cox partial likelihood, score, Hessian, and Lin-Wei residuals).
    Z_all = np.zeros((N, F), dtype=np.float64)
    for a, b, *_ in strata_info:
        xs = x_std[a:b]
        Z_all[a:b, 0] = xs - float(np.mean(xs))
        if r > 0:
            qz_s = Q_z[a:b]
            Z_all[a:b, 1:] = qz_s - np.mean(qz_s, axis=0, keepdims=True)
    theta = np.concatenate([[beta_init], gamma_init]) if r > 0 else np.array([beta_init], dtype=np.float64)

    def _eval(th: np.ndarray):
        ll = 0.0
        grad = np.zeros(F, dtype=np.float64)
        H = np.zeros((F, F), dtype=np.float64)
        clipped = False
        per_s: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for a, b, first_idx, _t_group, d_m, ev_m, _S0_0, _dH0_0, _Zb_0 in strata_info:
            Zs = Z_all[a:b]
            d_sub = d_s[a:b]
            lp = Zs @ th
            if bool(np.any(np.abs(lp) >= 29.5)):
                clipped = True
            eta = np.clip(lp, -30.0, 30.0)
            w = np.exp(eta)
            S0 = np.maximum(np.cumsum(w[::-1])[::-1][first_idx], 1e-300)
            ll += float(np.dot(d_sub, eta) - np.dot(d_m[ev_m], np.log(S0[ev_m])))
            S1 = np.cumsum((Zs * w[:, None])[::-1], axis=0)[::-1][first_idx]
            Zbar = S1 / S0[:, None]
            grad += (d_sub @ Zs) - (d_m[ev_m] @ Zbar[ev_m])
            Z2 = (Zs[:, :, None] * Zs[:, None, :]) * w[:, None, None]
            S2_ev = np.cumsum(Z2[::-1], axis=0)[::-1][first_idx[ev_m]]
            cov_ev = (S2_ev / S0[ev_m, None, None]) - (Zbar[ev_m, :, None] * Zbar[ev_m, None, :])
            H += np.einsum("m,mij->ij", d_m[ev_m], cov_ev)
            per_s.append((w, S0, Zbar))
        H = 0.5 * (H + H.T)
        return ll, per_s, grad, H, clipped

    ll, per_s, grad, H, clipped = _eval(theta)
    active_mask = np.zeros(N, dtype=bool)
    for a, b, *_ in strata_info:
        active_mask[a:b] = True

    for _ in range(max_iter):
        if float(np.max(np.abs(grad))) < 1e-8:
            break
        eig_max = float(np.max(np.linalg.eigvalsh(H)))
        ridge = max(1e-10 * max(eig_max, 1.0), 1e-12)
        try:
            step = np.linalg.solve(H + ridge * np.eye(F, dtype=np.float64), grad)
        except np.linalg.LinAlgError:
            return False, beta_init, 0.0, np.zeros((N, F)), np.zeros((N, F, F)), H
        max_lp = float(np.max(np.abs(Z_all[active_mask] @ step))) if np.any(active_mask) else 0.0
        if max_lp > 2.5:
            step *= 2.5 / max_lp
        alpha_ls = 1.0
        accepted = False
        for _ls in range(15):
            cand = theta + alpha_ls * step
            ll_c, per_c, grad_c, H_c, clip_c = _eval(cand)
            if np.isfinite(ll_c) and ll_c >= ll - 1e-12:
                theta, ll, per_s, grad, H, clipped = cand, ll_c, per_c, grad_c, H_c, clip_c
                accepted = True
                break
            alpha_ls *= 0.5
        if not accepted:
            break
        if float(np.max(np.abs(alpha_ls * step))) < 1e-8:
            break

    eigs = np.linalg.eigvalsh(H)
    max_eta_abs = float(np.max(np.abs(Z_all[active_mask] @ theta))) if np.any(active_mask) else 0.0
    if (
        clipped
        or max_eta_abs >= 18.0
        or float(np.max(np.abs(grad))) > 1e-4
        or float(np.min(eigs)) <= 1e-10 * max(float(np.max(eigs)), 1e-30)
    ):
        return False, beta_init, 0.0, np.zeros((N, F)), np.zeros((N, F, F)), H

    u_joint = np.zeros((N, F), dtype=np.float64)
    h_joint = np.zeros((N, F, F), dtype=np.float64)
    for (a, b, _first_idx, t_group, d_m, _ev_m, _S0_0, _dH0_0, _Zb_0), (w, S0, Zbar) in zip(strata_info, per_s):
        Zs = Z_all[a:b]
        d_sub = d_s[a:b]
        dH0 = d_m / S0
        H0_i = np.cumsum(dH0)[t_group]
        M_i = d_sub - w * H0_i
        A_m = np.cumsum(dH0[:, None] * Zbar, axis=0)
        B_m = np.cumsum((Zbar[:, :, None] * Zbar[:, None, :]) * dH0[:, None, None], axis=0)
        A_i = A_m[t_group]
        u_joint[a:b] = Zs * M_i[:, None] - Zbar[t_group] * d_sub[:, None] + w[:, None] * A_i
        h_joint[a:b] = w[:, None, None] * (
            H0_i[:, None, None] * (Zs[:, :, None] * Zs[:, None, :])
            - Zs[:, :, None] * A_i[:, None, :]
            - A_i[:, :, None] * Zs[:, None, :]
            + B_m[t_group]
        )
    H_inv = np.linalg.pinv(H, rcond=1e-12, hermitian=True)
    I_prof_mle = 1.0 / max(float(H_inv[0, 0]), 1e-300)
    return True, float(theta[0]), I_prof_mle, u_joint, h_joint, H


def _solve_frailty_tau0_sq_batch(
    W_bar: np.ndarray,
    eff_floor: float = 0.85,
) -> np.ndarray:
    """Solve per-gene frailty variance `tau_0^2` purely from `W_bar`.

    Maximizes effective cluster count `P_eff(tau^2) = (sum_p w_p W_bar_p)^2 / sum_p (w_p W_bar_p)^2`
    subject to H0 asymptotic efficiency `Eff(tau^2) >= eff_floor` and bounded `tau^2 <= 4 / mean_pos(W_bar)`.
    Because `W_bar` depends only on within-stratum sample variances, stratum cluster shares, and
    `sum_{i in s} (M_i - M_bar_s)^2`, `tau_0^2` and `omega_{g,p} = (1 + tau_0^2 W_bar_{g,p})^{-1}` are
    strictly invariant under all within-stratum outcome permutations when no covariates are present
    (preserving exact finite-sample unbiasedness `E_pi[omega_{g,p} U_{g,p}] == 0`) and smoothly bounded
    when covariates are included.
    """
    B, _P = W_bar.shape
    pos_m = W_bar > 1e-12
    n_pos = np.sum(pos_m, axis=1)
    w_pos = np.where(pos_m, W_bar, 0.0)
    w_sum = np.sum(w_pos, axis=1)
    w_max = np.max(w_pos, axis=1)
    w_min = np.min(np.where(pos_m, W_bar, np.inf), axis=1)
    w_min = np.where(np.isfinite(w_min), w_min, 0.0)

    need = (n_pos >= 2) & (w_sum > 1e-12) & ((w_max - w_min) > 1e-12 * np.maximum(w_max, 1.0))
    tau2 = np.zeros(B, dtype=np.float64)
    if not np.any(need):
        return tau2

    idx = np.flatnonzero(need)
    W_s = w_pos[idx]
    ws = w_sum[idx]
    w_mean = ws / np.maximum(n_pos[idx].astype(np.float64), 1.0)
    lo = np.zeros(idx.size, dtype=np.float64)
    hi = 4.0 / np.maximum(w_mean, 1e-12)

    for _ in range(40):
        mid = 0.5 * (lo + hi)
        om = 1.0 / (1.0 + mid[:, None] * W_s)
        om_w = om * W_s
        num = np.sum(om_w, axis=1)
        den = ws * np.sum(om * om_w, axis=1)
        eff_m = (num * num) / np.maximum(den, 1e-30)
        go_up = eff_m >= eff_floor
        lo = np.where(go_up, mid, lo)
        hi = np.where(go_up, hi, mid)

    tau2[idx] = 0.5 * (lo + hi)
    return tau2


def _tempered_cr2_from_scores(
    U_cl_null: np.ndarray,
    W_bar_cl: np.ndarray,
    has_var_b: np.ndarray,
    tau0_sq_vec: np.ndarray,
    *,
    nuisance_corr: np.ndarray | None = None,
    collect_scores: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute exact permutation-expected frailty-tempered CR2 variance and O(P) Bell-McCaffrey df.

    Forms:
      - `omega_{g,p} = 1 / (1 + tau_0^2 W_bar_{g,p})`
      - `s_{g,p} = omega_{g,p} U_{g,p}`
      - `I_{g,temp} = sum_p omega_{g,p} W_bar_{g,p}`
      - `beta_tilde_g = (sum_p s_{g,p}) / I_{g,temp}`
      - `h_{g,p} = omega_{g,p} W_bar_{g,p} / I_{g,temp}`
      - `Phi_{g,p} = omega_{g,p}^2 W_bar_{g,p}`
      - Fitted residual `e_{g,p} = s_{g,p} - h_{g,p} sum_q s_{g,q} (- nuisance_corr_{g,p})`
      - `a_{g,p} = 1 / sqrt(max(1 - h_{g,p}, 1e-6))`
      - `V_CR2_g = I_{g,temp}^{-2} sum_p a_{g,p}^2 e_{g,p}^2`
      - `V_model_g = (sum_p Phi_{g,p}) / I_{g,temp}^2`
      - Exact O(P) cancellation-free Bell-McCaffrey `df_BM = tr(A C A)^2 / tr((A C A)^2)`
        where `C_g = (I - h_g 1^T) diag(Phi_g) (I - 1 h_g^T)`.
    """
    B, P = U_cl_null.shape
    omega = 1.0 / (1.0 + tau0_sq_vec[:, None] * W_bar_cl)
    om_w = omega * W_bar_cl
    I_temp = np.sum(om_w, axis=1)
    ok_base = has_var_b & (I_temp > 1e-8)
    I_safe = np.where(ok_base, I_temp, 1.0)

    s_null = omega * U_cl_null
    U_temp = np.sum(s_null, axis=1)
    b_b = np.where(ok_base, U_temp / I_safe, 0.0)

    h = om_w / I_safe[:, None]
    Phi = omega * om_w
    Phi_tot = np.sum(Phi, axis=1)

    max_h = np.max(h, axis=1)
    n_active_cl = np.sum(h > 1e-6, axis=1)
    ok_b = ok_base & (max_h < 0.995) & (n_active_cl >= 2) & (Phi_tot > 1e-12) & np.isfinite(b_b)

    e_cl = s_null - h * U_temp[:, None]
    if nuisance_corr is not None:
        e_cl = e_cl - nuisance_corr

    omh = np.where(ok_b[:, None], np.maximum(1.0 - h, 1e-6), 1.0)
    a = 1.0 / np.sqrt(omh)
    v_cr2_b = np.where(ok_b, np.sum((a * a) * (e_cl * e_cl), axis=1) / (I_safe * I_safe), 1e12)
    v_mod_b = np.where(ok_b, Phi_tot / (I_safe * I_safe), 1e12)
    cl_scores_b = (
        np.where(ok_b[:, None], (a * e_cl) / I_safe[:, None], 0.0) if collect_scores else None
    )

    # Exact cancellation-free O(P) Satterthwaite df for M = A C A
    Phi_safe = np.where(ok_b[:, None], Phi, 0.0)
    h_safe = np.where(ok_b[:, None], h, 0.0)
    a_safe = np.where(ok_b[:, None], a, 0.0)
    Phi_tot_s = np.sum(Phi_safe, axis=1)

    rows = np.arange(B)
    cols = np.arange(P)[None, :]
    idx_phi = np.argmax(Phi_safe, axis=1)
    not_max_phi = cols != idx_phi[:, None]
    phi_max_rest = np.sum(np.where(not_max_phi, Phi_safe, 0.0), axis=1)
    phi_rest = np.where(not_max_phi, Phi_tot_s[:, None] - Phi_safe, phi_max_rest[:, None])
    M_pp = (a_safe * a_safe) * ((1.0 - h_safe) ** 2 * Phi_safe + (h_safe * h_safe) * phi_rest)
    tr_M = np.sum(M_pp, axis=1)

    u = a_safe * Phi_safe
    v = a_safe * h_safe
    z = 0.5 * Phi_tot_s[:, None] * v - u
    k_dom = np.argmax(v * v + z * z, axis=1)
    not_k = cols != k_dom[:, None]
    vk = v[rows, k_dom][:, None]
    zk = z[rows, k_dom][:, None]
    vr = np.where(not_k, v, 0.0)
    zr = np.where(not_k, z, 0.0)
    term_k = 2.0 * np.sum(np.where(not_k, (vk * zr + zk * vr) ** 2, 0.0), axis=1)
    svv_r = np.sum(vr * vr, axis=1)
    szz_r = np.sum(zr * zr, axis=1)
    svz_r = np.sum(vr * zr, axis=1)
    sum_v2z2_r = np.sum((vr * vr) * (zr * zr), axis=1)
    term_rr = np.maximum(2.0 * (svv_r * szz_r + svz_r * svz_r - 2.0 * sum_v2z2_r), 0.0)
    tr_M2 = np.maximum(np.sum(M_pp * M_pp, axis=1) + term_k + term_rr, 1e-30)
    df_bm = np.where(ok_b & (tr_M > 1e-12), (tr_M * tr_M) / tr_M2, 1.0)

    return U_temp, I_temp, b_b, v_cr2_b, v_mod_b, df_bm, ok_b, cl_scores_b


def _joint_cr2_from_blocks(
    M_tilde: np.ndarray,
    g_w: np.ndarray,
    e_vec: np.ndarray,
    *,
    return_z: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact joint Bell-McCaffrey CR2 scalar quadratic form and exact O(P F^2) df_eff.

    Inputs:
      - `M_tilde`: `(B, P, F, F)` symmetric whitened cluster information blocks (`sum_p M_tilde = I_F`).
      - `g_w`: `(B, P, F)` whitened cluster score vectors (`H^{-1/2} U_p`).
      - `e_vec`: `(B, F)` unit direction vector `H^{-1/2} c / ||H^{-1/2} c||`.

    Returns `(q_cr2, tr_K, df_bm)` (or `(q_cr2, tr_K, df_bm, z_p)` when `return_z=True`)
    where under the working model `E[q_cr2] = tr_K = 1` and `Var(q_cr2) = 2 / df_bm` identically!
    """
    M_sym = 0.5 * (M_tilde + np.swapaxes(M_tilde, -1, -2))
    eig_m, Q_m = np.linalg.eigh(M_sym)
    # Invert (I - M_p)^{1/2} on identifiable subspace (eig < 1 - 1e-8)
    ok_eig = eig_m < (1.0 - 1e-8)
    om_e = np.where(ok_eig, np.maximum(1.0 - eig_m, 1e-8), 1.0)
    inv_sq = np.where(ok_eig, 1.0 / np.sqrt(om_e), 0.0)

    # L_p = (I - M_p)^{-1/2} e_vec  (shape B, P, F)
    Qt_e = np.einsum("bpij,bi->bpj", Q_m, e_vec)
    L_p = np.einsum("bpij,bpj->bpi", Q_m, inv_sq * Qt_e)

    z_p = np.sum(L_p * g_w, axis=2)
    q_cr2 = np.sum(z_p * z_p, axis=1)

    # Exact O(P F^2) trace moments of K_{p,p'} = delta_{pp'} (L_p^T M_p L_p) - (M_p L_p)^T (M_{p'} L_{p'})
    w_vec = np.einsum("bpij,bpj->bpi", M_sym, L_p)
    d_p = np.sum(L_p * w_vec, axis=2)
    w_n2 = np.sum(w_vec * w_vec, axis=2)
    tr_K = np.sum(d_p - w_n2, axis=1)

    WtW = np.einsum("bpi,bpj->bij", w_vec, w_vec)
    tr_WtW2 = np.sum(WtW * WtW, axis=(1, 2))
    diag_part = np.sum(d_p * (d_p - 2.0 * w_n2), axis=1)
    tr_K2 = np.maximum(diag_part + tr_WtW2, 1e-12)
    df_bm = np.where(tr_K > 1e-6, (tr_K * tr_K) / tr_K2, 1.0)
    if return_z:
        return q_cr2, tr_K, df_bm, z_p
    return q_cr2, tr_K, df_bm


def _neutralized_survival_dict(
    G: int,
    N: int,
    n_events: int,
    n_clusters: int,
    valid_row: np.ndarray,
    gamma_scale_f: float,
    sf_out: np.ndarray | None,
    *,
    insufficient_events: bool,
    null_cox_gamma: np.ndarray,
    null_cox_converged: bool,
    include_matrix_eb_info: bool = False,
    n_strata: int = 1,
    n_active_clusters: int | None = None,
    frailty_tempered: bool = False,
) -> dict[str, object]:
    log_hr = np.where(valid_row, 0.0, np.nan)
    se = np.where(valid_row, 1e6, np.nan)
    df_out = np.where(valid_row, 1.0, np.nan)
    p_out = np.where(valid_row, 1.0, np.nan)
    gs_out = np.where(valid_row, 0.0, np.nan)
    out: dict[str, object] = {
        "log_hr": log_hr,
        "hazard_ratio": np.where(valid_row, 1.0, np.nan),
        "log_hr_sd": log_hr.copy(),
        "hazard_ratio_sd": np.where(valid_row, 1.0, np.nan),
        "se_comp": se.copy(),
        "se_total": se.copy(),
        "se_model": se.copy(),
        "t_stat": np.where(valid_row, 0.0, np.nan),
        "df_eff": df_out,
        "p_comp": p_out.copy(),
        "q_comp": p_out.copy(),
        "p_scale": p_out.copy(),
        "q_scale": p_out.copy(),
        "gamma_scale": gamma_scale_f,
        "gamma_star": gs_out,
        "testable": np.zeros(G, dtype=bool),
        "score_u": np.where(valid_row, 0.0, np.nan),
        "info_prof": np.where(valid_row, 0.0, np.nan),
        "n_samples": int(N),
        "n_events": int(n_events),
        "n_clusters": int(n_clusters),
        "n_strata": int(n_strata),
        "n_active_clusters": int(n_clusters if n_active_clusters is None else n_active_clusters),
        "frailty_tempered": bool(frailty_tempered),
        "insufficient_events": bool(insufficient_events),
        "null_cox_gamma": null_cox_gamma,
        "null_cox_converged": bool(null_cox_converged),
        "eb_ran": False,
        "eb_d0": float("inf"),
        "eb_prior_ratio": 1.0,
        "size_factors": sf_out,
    }
    if include_matrix_eb_info:
        out["matrix_eb_info"] = None
    return out


def run_survival_cr2(
    expression_or_counts: Any,
    time: Any,
    event: Any,
    *,
    covariates: np.ndarray | None = None,
    clusters: Any | None = None,
    strata: Any | None = None,
    stratify_by_cluster: bool = False,
    frailty_tempering: bool | str = False,
    frailty_tau0_sq: float | None = None,
    is_counts: bool = True,
    size_factors: np.ndarray | None = None,
    norm_method: str = "unbiased",
    c_huber: float = 1.8,
    gamma_scale: float = 0.0,
    eb_small_n_threshold: float = 30.0,
    eb_mode: str = "upward_safe",
    min_events: int = 10,
    mode: str = "v2",
    crossing_hazards: bool | None = None,
    feature_ids: Any | None = None,
    return_donor_evidence: bool | None = None,
) -> dict[str, object]:
    """Run vectorized right-censored clinical survival Cox-Score Huber-CR2 inference.

    Modes (`mode`):
      - `"v2"` (default): 100% backwards-compatible QuickMAFFS v2.0 Cox-Score Huber-CR2
        (stratified or shared baseline, optional frailty tempering, Smyth or Matrix-EB).
      - `"mundlak_frailty"`: opt-in QuickMAFFS v3.0 Mundlak within-between penalized Laplace
        hospital-frailty Cox model with 2-df KM crossing-hazard HTZ CR2 test and
        `DonorEvidence` emission (delegates to `run_survival_mundlak_frailty_cr2`).
      - `"mundlak_frailty_ph"`: opt-in QuickMAFFS v3.0 1-df proportional-hazards Mundlak
        penalized Laplace hospital-frailty Cox model (`crossing_hazards=False`).

    Stratification & Permutation-Expected Frailty Tempering (v2 mode):
      - `strata`: optional stratification variable for stratum-specific Cox baseline
        hazards `h_{0,s}(t)` (e.g., hospital TSS or `TSS x PAM50`), eliminating
        between-stratum baseline-hazard confounding (`sum_{i in s} M_{s,i} == 0`).
      - `stratify_by_cluster`: convenience flag; when `True`, `clusters is not None`,
        and `strata is None`, sets `strata = clusters`.
      - `frailty_tempering`: `False` (default), `True`, or `"auto"` (activates when
        clustered and stratified or unbalanced). Applies permutation-expected stratum
        information frailty tempering `omega_{g,p} = (1 + tau_0^2 W_bar_{g,p})^{-1}`
        with exact Bell-McCaffrey CR2 variance and Satterthwaite `df_BM`, preserving
        exact finite-sample unbiasedness under within-stratum outcome permutations.
      - `frailty_tau0_sq`: optional user-specified frailty variance `tau_0^2 >= 0`
        (when `None` and tempering is active, solved purely from permutation-invariant
        `{W_bar_{g,p}}` to maximize cluster balance subject to >= 0.85 H0 efficiency).

    Empirical Bayes moderation (`eb_mode`):
      - `"upward_safe"` (default): upward-safe Smyth (2004) variance stabilization
        preserving exact unmoderated Bell-McCaffrey `df_eff`.
      - `"none"`: unmoderated Cox-Score Huber-CR2 (skips EB entirely).
      - `"two_sided"`: opt-in two-sided Smyth (2004) EB moderation.
      - `"matrix_eb"`: opt-in Inverse-Wishart `matrix_eb_cr2` moderation with
        duplication-invariant cluster-score effective-rank cap `nu_max(P, g_eff_star)`,
        strict upward-safe Loewner variance floor, and smooth upper-F outlier attenuation.
    """
    if mode not in ("v2", "mundlak_frailty", "mundlak_frailty_ph"):
        raise ValueError(
            f"mode must be 'v2', 'mundlak_frailty', or 'mundlak_frailty_ph', got {mode!r}."
        )
    if mode in ("mundlak_frailty", "mundlak_frailty_ph"):
        if clusters is None:
            raise ValueError(f"mode={mode!r} requires clusters (hospital/site IDs) to be provided.")
        use_cross = (
            (mode == "mundlak_frailty")
            if crossing_hazards is None
            else bool(crossing_hazards)
        )
        return run_survival_mundlak_frailty_cr2(
            expression_or_counts,
            time,
            event,
            clusters=clusters,
            covariates=covariates,
            feature_ids=feature_ids,
            is_counts=is_counts,
            size_factors=size_factors,
            norm_method=norm_method,
            c_huber=c_huber,
            gamma_scale=gamma_scale,
            eb_small_n_threshold=eb_small_n_threshold,
            eb_mode=eb_mode,
            crossing_hazards=use_cross,
            min_events=min_events,
            return_donor_evidence=True if return_donor_evidence is None else bool(return_donor_evidence),
        )
    if not isinstance(is_counts, (bool, np.bool_)):
        raise TypeError(f"is_counts must be a bool, got {type(is_counts).__name__}.")
    is_counts = bool(is_counts)
    if not isinstance(stratify_by_cluster, (bool, np.bool_)):
        raise TypeError(f"stratify_by_cluster must be a bool, got {type(stratify_by_cluster).__name__}.")
    stratify_by_cluster_b = bool(stratify_by_cluster)
    if isinstance(frailty_tempering, (bool, np.bool_)):
        frailty_mode: bool | str = bool(frailty_tempering)
    elif isinstance(frailty_tempering, str) and frailty_tempering == "auto":
        frailty_mode = "auto"
    else:
        raise ValueError(
            f"frailty_tempering must be False, True, or 'auto', got {frailty_tempering!r}."
        )
    tau0_sq_fixed: float | None = None
    if frailty_tau0_sq is not None:
        if frailty_mode is False:
            raise ValueError("frailty_tau0_sq cannot be set when frailty_tempering is False.")
        if (
            isinstance(frailty_tau0_sq, (bool, np.bool_))
            or not math.isfinite(float(frailty_tau0_sq))
            or float(frailty_tau0_sq) < 0.0
        ):
            raise ValueError(f"frailty_tau0_sq must be a finite float >= 0, got {frailty_tau0_sq!r}.")
        tau0_sq_fixed = float(frailty_tau0_sq)
    if eb_mode not in ("upward_safe", "two_sided", "matrix_eb", "none"):
        raise ValueError(
            f"eb_mode must be 'upward_safe', 'two_sided', 'matrix_eb', or 'none', got {eb_mode!r}."
        )
    if isinstance(c_huber, (bool, np.bool_)) or np.isnan(float(c_huber)) or float(c_huber) <= 0.0:
        raise ValueError(f"c_huber must be > 0 (or +inf), got {c_huber!r}.")
    c_huber_f = float(c_huber)
    if isinstance(gamma_scale, (bool, np.bool_)) or np.isnan(float(gamma_scale)) or float(gamma_scale) < 0.0:
        raise ValueError(f"gamma_scale must be >= 0, got {gamma_scale!r}.")
    gamma_scale_f = float(gamma_scale)
    if isinstance(eb_small_n_threshold, (bool, np.bool_)) or np.isnan(float(eb_small_n_threshold)):
        raise ValueError(f"eb_small_n_threshold must be a finite float, got {eb_small_n_threshold!r}.")
    eb_thresh_f = float(eb_small_n_threshold)
    if isinstance(min_events, (bool, np.bool_)) or not isinstance(min_events, (int, np.integer)) or int(min_events) < 1:
        raise ValueError(f"min_events must be an integer >= 1, got {min_events!r}.")
    min_events_i = int(min_events)

    Y = np.asarray(expression_or_counts, dtype=np.float64)
    if Y.ndim != 2 or Y.shape[1] < 2:
        raise ValueError(f"expression_or_counts must be a 2-D (G, N) array with N >= 2, got shape {Y.shape}.")
    G, N = Y.shape

    t_in = np.asarray(time, dtype=np.float64).reshape(-1)
    if t_in.shape != (N,) or not np.all(np.isfinite(t_in)) or np.any(t_in < 0.0):
        raise ValueError(f"time must be finite, non-negative, and length N={N}.")

    ev_raw = np.asarray(event).reshape(-1)
    if ev_raw.shape != (N,):
        raise ValueError(f"event length ({ev_raw.shape[0]}) must match N={N}.")
    if ev_raw.dtype == np.bool_:
        d_in = ev_raw.astype(np.float64)
    else:
        d_in = np.asarray(ev_raw, dtype=np.float64)
        if not np.all(np.isfinite(d_in)) or not np.all((d_in == 0.0) | (d_in == 1.0)):
            raise ValueError("event must be binary {0, 1} or boolean with no missing values.")

    if covariates is not None:
        Z_in = np.asarray(covariates, dtype=np.float64)
        if Z_in.ndim == 1:
            Z_in = Z_in.reshape(-1, 1)
        elif Z_in.ndim != 2:
            raise ValueError(f"covariates must be 1-D or 2-D, got shape {Z_in.shape}.")
        if Z_in.shape[0] != N or not np.all(np.isfinite(Z_in)):
            raise ValueError(f"covariates must be finite with N={N} rows.")
    else:
        Z_in = None

    cl_codes_in: np.ndarray | None = None
    n_clusters = N
    if clusters is not None:
        cl_levels, cl_codes_in = factor_ids(clusters, "clusters")
        if len(cl_codes_in) != N:
            raise ValueError(f"clusters length ({len(cl_codes_in)}) must match N={N}.")
        n_clusters = len(cl_levels)
        if n_clusters < 2:
            raise ValueError("clusters must contain at least 2 unique clusters (got P < 2).")
        if n_clusters == N:
            cl_codes_in = None

    if stratify_by_cluster_b and strata is None:
        if clusters is None:
            raise ValueError("stratify_by_cluster=True requires clusters to be provided.")
        strata = clusters

    st_codes_in: np.ndarray | None = None
    n_strata = 1
    if strata is not None:
        st_levels, st_codes_in = factor_ids(strata, "strata")
        if len(st_codes_in) != N:
            raise ValueError(f"strata length ({len(st_codes_in)}) must match N={N}.")
        n_strata = len(st_levels)

    if frailty_mode is True and cl_codes_in is None:
        raise ValueError("frailty_tempering=True requires clusters with 2 <= P < N.")

    sf_out: np.ndarray | None = None
    if is_counts:
        nm = normalize_norm_method(norm_method)
        invalid_row = ~np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
        valid_row = ~invalid_row
        if size_factors is not None:
            sf = np.asarray(size_factors, dtype=np.float64).reshape(-1)
            if sf.shape != (N,) or not np.all(np.isfinite(sf)) or np.any(sf <= 0.0):
                raise ValueError(f"size_factors must be finite, strictly positive, and length N={N}.")
        elif np.any(valid_row):
            Yv = Y[valid_row]
            if nm == "mor":
                sf = median_of_ratios_size_factors(Yv)
            elif nm == "library_size":
                sf = library_size_factors(Yv)
            else:
                sf = dispersion_unbiased_size_factors(Yv)
        else:
            sf = np.ones(N, dtype=np.float64)
        log_sf = np.log(sf)
        sf_c = np.exp(log_sf - float(np.mean(log_sf)))
        sf_out = sf_c
        E_all = np.zeros((G, N), dtype=np.float64)
        if np.any(valid_row):
            E_all[valid_row] = np.log2(np.maximum(Y[valid_row], 0.0) / sf_c[None, :] + 1.0)
    else:
        invalid_row = ~np.all(np.isfinite(Y), axis=1)
        valid_row = ~invalid_row
        E_all = np.where(valid_row[:, None], Y, 0.0)

    n_events = int(np.sum(d_in > 0.5))
    if n_events < min_events_i or G == 0:
        return _neutralized_survival_dict(
            G, N, n_events, n_clusters, valid_row, gamma_scale_f, sf_out,
            insufficient_events=(n_events < min_events_i),
            null_cox_gamma=np.zeros(0, dtype=np.float64),
            null_cox_converged=True,
            include_matrix_eb_info=(eb_mode == "matrix_eb"),
            n_strata=n_strata,
            frailty_tempered=(frailty_mode is True),
        )

    is_stratified = st_codes_in is not None
    if is_stratified and st_codes_in is not None:
        ord_t = np.lexsort((t_in, st_codes_in))
        t_s = t_in[ord_t]
        d_s = d_in[ord_t]
        st_s = st_codes_in[ord_t]
        st_starts = np.r_[0, np.flatnonzero(np.diff(st_s)) + 1]
        st_ends = np.r_[st_starts[1:], N]
        active_specs, active_row_mask, n_inf_events = _build_active_strata_specs(
            t_s, d_s, st_starts, st_ends
        )
        if n_inf_events < min_events_i:
            return _neutralized_survival_dict(
                G, N, n_events, n_clusters, valid_row, gamma_scale_f, sf_out,
                insufficient_events=True,
                null_cox_gamma=np.zeros(0, dtype=np.float64),
                null_cox_converged=True,
                include_matrix_eb_info=(eb_mode == "matrix_eb"),
                n_strata=n_strata,
                n_active_clusters=0,
                frailty_tempered=(frailty_mode is True),
            )
        if Z_in is not None:
            Q_z, r_cov = _orthonormalize_covariates(
                Z_in[ord_t], strata_codes=st_s, active_mask=active_row_mask
            )
        else:
            Q_z = np.zeros((N, 0), dtype=np.float64)
            r_cov = 0
        null_fit = _fit_null_cox_breslow_stratified(
            t_s, d_s, Q_z, st_starts, st_ends, active_specs=active_specs
        )
        strata_info = null_fit["strata_info"]
    else:
        ord_t = np.argsort(t_in, kind="mergesort")
        t_s = t_in[ord_t]
        d_s = d_in[ord_t]
        st_s = None
        if Z_in is not None:
            Q_z, r_cov = _orthonormalize_covariates(Z_in[ord_t])
        else:
            Q_z = np.zeros((N, 0), dtype=np.float64)
            r_cov = 0
        null_fit = _fit_null_cox_breslow(t_s, d_s, Q_z)
        strata_info = None

    cl_s: np.ndarray | None = cl_codes_in[ord_t] if cl_codes_in is not None else None
    P_eff = n_clusters if cl_s is not None else N

    if not null_fit["converged"]:
        warnings.warn(
            "Null Cox PH model on covariates failed to converge (possible covariate separation). "
            "Neutralizing survival inference (p=1.0, testable=False).",
            UserWarning,
            stacklevel=2,
        )
        return _neutralized_survival_dict(
            G, N, n_events, n_clusters, valid_row, gamma_scale_f, sf_out,
            insufficient_events=False,
            null_cox_gamma=null_fit["gamma"],
            null_cox_converged=False,
            include_matrix_eb_info=(eb_mode == "matrix_eb"),
            n_strata=n_strata,
            frailty_tempered=(frailty_mode is True),
        )

    w = null_fit["w"]
    H0_i = null_fit["H0_i"]
    M_i = null_fit["M_i"]
    D_z = null_fit["D_z"]
    I_zz = null_fit["I_zz"]
    I_zz_inv = null_fit["I_zz_inv"]
    u_Z = null_fit["u_Z"]
    h_ZZ = null_fit["h_ZZ"]
    if not is_stratified:
        S0 = null_fit["S0"]
        Zbar = null_fit["Zbar"]
        first_idx = null_fit["first_idx"]
        t_group = null_fit["t_group"]
        d_m = null_fit["d_m"]
        ev_m = np.flatnonzero(d_m > 0.0)
        dH0 = null_fit["dH0"]
    else:
        S0 = Zbar = first_idx = t_group = d_m = ev_m = dH0 = None

    # Exact O(N) grouped cluster reduction indices (zero N x P allocation for any P!)
    if cl_s is not None:
        cl_order = np.argsort(cl_s, kind="mergesort")
        cl_starts = np.r_[0, np.flatnonzero(np.diff(cl_s[cl_order])) + 1]
        cl_ends = np.r_[cl_starts[1:], N]
        if is_stratified:
            act_cnt_by_cl = np.add.reduceat(active_row_mask.astype(np.int64)[cl_order], cl_starts)
            active_cl_mask: np.ndarray | None = act_cnt_by_cl > 0
        else:
            active_cl_mask = np.ones(P_eff, dtype=bool)
        P_active = int(np.sum(active_cl_mask))
        active_row_eb: np.ndarray | None = None
    else:
        cl_order = None
        cl_starts = None
        cl_ends = None
        active_cl_mask = None
        if is_stratified:
            active_row_eb = active_row_mask
            P_active = int(np.sum(active_row_eb))
        else:
            active_row_eb = None
            P_active = N

    # Resolve frailty tempering mode (strictly invariant under within-stratum permutations!)
    if frailty_mode is True:
        use_frailty = True
    elif frailty_mode == "auto":
        use_frailty = False
        if cl_s is not None and cl_order is not None and cl_starts is not None and cl_ends is not None and active_cl_mask is not None and P_active >= 3:
            if is_stratified:
                use_frailty = True
            else:
                n_p_act = (cl_ends - cl_starts)[active_cl_mask].astype(np.float64)
                ev_p_all = np.add.reduceat(d_s[cl_order], cl_starts)
                ev_p_pos = ev_p_all[ev_p_all > 0.0]
                size_imb = float(np.max(n_p_act)) > 1.5 * max(float(np.median(n_p_act)), 1.0)
                ev_imb = ev_p_pos.size >= 2 and float(np.max(ev_p_pos)) > 1.5 * max(float(np.median(ev_p_pos)), 1.0)
                use_frailty = size_imb or ev_imb
    else:
        use_frailty = False

    # Check if every active stratum is nested inside a single cluster (includes strata == clusters)
    strata_nested_in_clusters = False
    active_strata_cl_meta: list[tuple[int, int, int, float]] = []
    if is_stratified and strata_info is not None and cl_s is not None:
        all_nested = True
        for a, b, *_ in strata_info:
            cl_sub = cl_s[a:b]
            p0 = int(cl_sub[0])
            if not bool(np.all(cl_sub == p0)):
                all_nested = False
                break
            m_sub = M_i[a:b]
            m2_s = float(np.sum((m_sub - float(np.mean(m_sub))) ** 2))
            active_strata_cl_meta.append((a, b, p0, m2_s))
        strata_nested_in_clusters = all_nested
        if not all_nested:
            active_strata_cl_meta = []

    # Unified strictly permutation-invariant stratum-share weights for crossed strata / unstratified frailty
    stratum_share_meta: list[tuple[int, int, float, np.ndarray]] = []
    if use_frailty and not strata_nested_in_clusters and cl_s is not None:
        if is_stratified and strata_info is not None:
            for a, b, *_ in strata_info:
                m_sub = M_i[a:b]
                m2_s = float(np.sum((m_sub - float(np.mean(m_sub))) ** 2))
                if m2_s > 1e-24:
                    frac_s = np.bincount(cl_s[a:b], minlength=P_eff).astype(np.float64) / float(b - a)
                    stratum_share_meta.append((a, b, m2_s, frac_s))
        else:
            m2_all = float(np.sum((M_i - float(np.mean(M_i))) ** 2))
            if m2_all > 1e-24:
                frac_all = np.bincount(cl_s, minlength=P_eff).astype(np.float64) / float(N)
                stratum_share_meta.append((0, N, m2_all, frac_all))

    U_cl_Z_all: np.ndarray | None = None
    if cl_s is not None and cl_order is not None and cl_starts is not None and r_cov > 0:
        U_cl_Z_all = np.add.reduceat(u_Z[cl_order], cl_starts, axis=0)  # (P, r)

    # Precompute cluster-level covariate CR2 blocks once when r_cov > 0 and clustered (non-tempered path)
    use_joint_cl = (not use_frailty) and (cl_s is not None) and (r_cov > 0) and (P_eff <= 256) and (r_cov <= 20)
    if use_joint_cl and cl_order is not None and cl_starts is not None and U_cl_Z_all is not None:
        ez, Uz = np.linalg.eigh(I_zz)
        ez_safe = np.maximum(ez, 1e-12 * max(float(np.max(ez)), 1e-30))
        I_zz_ih = (Uz * (1.0 / np.sqrt(ez_safe))[None, :]) @ Uz.T
        I_cl_ZZ = np.add.reduceat(h_ZZ[cl_order], cl_starts, axis=0)  # (P, r, r)
        M_cl_ZZ = np.einsum("ij,pjk,kl->pil", I_zz_ih, I_cl_ZZ, I_zz_ih)
        u_cl_Z_w = U_cl_Z_all @ I_zz_ih  # (P, r)
    else:
        I_zz_ih = None
        M_cl_ZZ = None
        u_cl_Z_w = None

    beta_std_all = np.zeros(G, dtype=np.float64)
    feat_scale_all = np.zeros(G, dtype=np.float64)
    score_u_std = np.zeros(G, dtype=np.float64)
    info_prof_std = np.zeros(G, dtype=np.float64)
    var_cr2_std = np.full(G, 1e12, dtype=np.float64)
    var_model_std = np.full(G, 1e12, dtype=np.float64)
    df_eff = np.ones(G, dtype=np.float64)
    testable = np.zeros(G, dtype=bool)
    tau0_sq_out: np.ndarray | None = np.zeros(G, dtype=np.float64) if use_frailty else None
    collect_scores = (
        (eb_mode == "matrix_eb")
        and (eb_thresh_f > 0.0)
        and (P_active >= 3)
        and (G * P_active <= 32_000_000)
    )
    cluster_scores: np.ndarray | None = (
        np.zeros((G, P_active, 1), dtype=np.float64) if collect_scores else None
    )

    min_nonmed = max(3, min(10, int(0.02 * N)))
    batch_size = 512 if use_joint_cl else 2048
    F_joint = 1 + r_cov

    for start in range(0, G, batch_size):
        end = min(start + batch_size, G)
        B = end - start
        v_b = valid_row[start:end]
        if not np.any(v_b):
            continue

        E_b = E_all[start:end][:, ord_t]
        X_std, fscale_b, n_nonmed_b = _huber_winsorize_and_standardize(E_b, c_huber_f)
        feat_scale_all[start:end] = fscale_b
        has_var_b = v_b & (fscale_b > 0.0) & (n_nonmed_b >= min_nonmed)
        if not np.any(has_var_b):
            continue

        if r_cov > 0:
            I_xz = X_std @ D_z
            alpha = I_xz @ I_zz_inv
            Xt = X_std - alpha @ Q_z.T
        else:
            Xt = X_std

        if use_frailty and cl_s is not None and cl_order is not None and cl_starts is not None:
            W_bar_cl = np.zeros((B, P_eff), dtype=np.float64)
            if strata_nested_in_clusters:
                U_cl_null = np.zeros((B, P_eff), dtype=np.float64)
                I_xtz_cl = np.zeros((B, P_eff, r_cov), dtype=np.float64) if r_cov > 0 else None
                for a, b, p0, m2_s in active_strata_cl_meta:
                    Xt_raw_s = Xt[:, a:b]
                    Xt_s = Xt_raw_s - np.mean(Xt_raw_s, axis=1, keepdims=True)
                    raw_sc_s = np.max(np.abs(Xt_raw_s), axis=1)
                    is_nz_s = np.max(np.abs(Xt_s), axis=1) > 1e-12 * np.maximum(raw_sc_s, 1.0)
                    var_s = np.where(is_nz_s, np.sum(Xt_s * Xt_s, axis=1) / float(b - a - 1), 0.0)
                    U_cl_null[:, p0] += Xt_s @ M_i[a:b]
                    W_bar_cl[:, p0] += var_s * m2_s
                    if I_xtz_cl is not None:
                        I_xtz_cl[:, p0, :] += Xt_s @ D_z[a:b]
            else:
                if is_stratified and strata_info is not None:
                    u_null = np.zeros((B, N), dtype=np.float64)
                    h_xz_full = np.zeros((B, N, r_cov), dtype=np.float64) if r_cov > 0 else None
                    for a, b, fi_s, tg_s, _dm_s, _em_s, S0_s, dH0_s, Zb_s in strata_info:
                        Xt_raw_s = Xt[:, a:b]
                        Xt_s = Xt_raw_s - np.mean(Xt_raw_s, axis=1, keepdims=True)
                        w_s = w[a:b]
                        Xw_s = Xt_s * w_s[None, :]
                        S1_xs = np.cumsum(Xw_s[:, ::-1], axis=1)[:, ::-1][:, fi_s]
                        xbar_ms = S1_xs / S0_s[None, :]
                        A_ms = np.cumsum(xbar_ms * dH0_s[None, :], axis=1)
                        A_is = A_ms[:, tg_s]
                        u_null[:, a:b] = (
                            Xt_s * M_i[a:b][None, :]
                            - xbar_ms[:, tg_s] * d_s[a:b][None, :]
                            + w_s[None, :] * A_is
                        )
                        if h_xz_full is not None:
                            for k in range(r_cov):
                                B_gz_ks = np.cumsum((xbar_ms * Zb_s[:, k][None, :]) * dH0_s[None, :], axis=1)
                                h_xz_full[:, a:b, k] = (
                                    Xt_s * D_z[a:b, k][None, :]
                                    - A_is * (w_s * Q_z[a:b, k])[None, :]
                                    + B_gz_ks[:, tg_s] * w_s[None, :]
                                )
                    I_xtz_cl = (
                        np.add.reduceat(h_xz_full[:, cl_order, :], cl_starts, axis=1)
                        if h_xz_full is not None
                        else None
                    )
                else:
                    Xw = Xt * w[None, :]
                    S1_x = np.cumsum(Xw[:, ::-1], axis=1)[:, ::-1][:, first_idx]
                    xbar_m = S1_x / S0[None, :]
                    A_m = np.cumsum(xbar_m * dH0[None, :], axis=1)
                    A_i = A_m[:, t_group]
                    xbar_i = xbar_m[:, t_group]
                    u_null = Xt * M_i[None, :] - xbar_i * d_s[None, :] + w[None, :] * A_i
                    if r_cov > 0:
                        I_xtz_cl = np.empty((B, P_eff, r_cov), dtype=np.float64)
                        for k in range(r_cov):
                            B_gz_k = np.cumsum((xbar_m * Zbar[:, k][None, :]) * dH0[None, :], axis=1)
                            h_xz_k = (
                                Xt * D_z[:, k][None, :]
                                - A_i * (w * Q_z[:, k])[None, :]
                                + B_gz_k[:, t_group] * w[None, :]
                            )
                            I_xtz_cl[:, :, k] = np.add.reduceat(h_xz_k[:, cl_order], cl_starts, axis=1)
                    else:
                        I_xtz_cl = None
                U_cl_null = np.add.reduceat(u_null[:, cl_order], cl_starts, axis=1)
                for a, b, m2_s, frac_s in stratum_share_meta:
                    Xt_raw_s = Xt[:, a:b]
                    Xt_s = Xt_raw_s - np.mean(Xt_raw_s, axis=1, keepdims=True)
                    raw_sc_s = np.max(np.abs(Xt_raw_s), axis=1)
                    is_nz_s = np.max(np.abs(Xt_s), axis=1) > 1e-12 * np.maximum(raw_sc_s, 1.0)
                    var_s = np.where(is_nz_s, np.sum(Xt_s * Xt_s, axis=1) / float(b - a - 1), 0.0)
                    W_bar_cl += (var_s * m2_s)[:, None] * frac_s[None, :]

            if tau0_sq_fixed is not None:
                tau2_b = np.full(B, tau0_sq_fixed, dtype=np.float64)
            else:
                tau2_b = _solve_frailty_tau0_sq_batch(W_bar_cl, eff_floor=0.85)
            if tau0_sq_out is not None:
                tau0_sq_out[start:end] = tau2_b

            nuis_corr: np.ndarray | None = None
            if r_cov > 0 and I_xtz_cl is not None and U_cl_Z_all is not None:
                omega_tmp = 1.0 / (1.0 + tau2_b[:, None] * W_bar_cl)
                C_omega = np.einsum("bp,bpr->br", omega_tmp, I_xtz_cl)
                nuis_corr = (C_omega @ I_zz_inv) @ U_cl_Z_all.T  # (B, P)

            U_b, I_b, b_b, v_cr2_b, v_mod_b, df_bm, ok_b, cl_scores_b = _tempered_cr2_from_scores(
                U_cl_null,
                W_bar_cl,
                has_var_b,
                tau2_b,
                nuisance_corr=nuis_corr,
                collect_scores=collect_scores,
            )
            max_df_cap = max(float(N - r_cov - 1), 1.0)
            df_bm = np.clip(df_bm, 1.0, max_df_cap)
        else:
            if is_stratified and strata_info is not None:
                U_b = np.zeros(B, dtype=np.float64)
                h_info = np.zeros((B, N), dtype=np.float64)
                u_null = np.zeros((B, N), dtype=np.float64)
                C_cl = (
                    np.zeros((B, P_eff, r_cov), dtype=np.float64)
                    if (use_joint_cl and cl_order is not None and cl_starts is not None)
                    else None
                )
                h_xz_full_j = np.zeros((B, N, r_cov), dtype=np.float64) if C_cl is not None else None
                for a, b, fi_s, tg_s, _dm_s, _em_s, S0_s, dH0_s, Zb_s in strata_info:
                    Xt_raw_s = Xt[:, a:b]
                    Xt_s = Xt_raw_s - np.mean(Xt_raw_s, axis=1, keepdims=True)
                    w_s = w[a:b]
                    U_b += Xt_s @ M_i[a:b]
                    Xw_s = Xt_s * w_s[None, :]
                    S1_xs = np.cumsum(Xw_s[:, ::-1], axis=1)[:, ::-1][:, fi_s]
                    xbar_ms = S1_xs / S0_s[None, :]
                    A_ms = np.cumsum(xbar_ms * dH0_s[None, :], axis=1)
                    B_ms = np.cumsum((xbar_ms * xbar_ms) * dH0_s[None, :], axis=1)
                    A_is = A_ms[:, tg_s]
                    B_is = B_ms[:, tg_s]
                    xbar_is = xbar_ms[:, tg_s]
                    h_s = w_s[None, :] * (H0_i[a:b][None, :] * (Xt_s * Xt_s) - 2.0 * Xt_s * A_is + B_is)
                    h_info[:, a:b] = np.maximum(h_s, 0.0)
                    u_null[:, a:b] = Xt_s * M_i[a:b][None, :] - xbar_is * d_s[a:b][None, :] + w_s[None, :] * A_is
                    if h_xz_full_j is not None:
                        for k in range(r_cov):
                            B_gz_ks = np.cumsum((xbar_ms * Zb_s[:, k][None, :]) * dH0_s[None, :], axis=1)
                            h_xz_full_j[:, a:b, k] = (
                                Xt_s * D_z[a:b, k][None, :]
                                - A_is * (w_s * Q_z[a:b, k])[None, :]
                                + B_gz_ks[:, tg_s] * w_s[None, :]
                            )
                if C_cl is not None and h_xz_full_j is not None and cl_order is not None and cl_starts is not None:
                    C_cl = np.add.reduceat(h_xz_full_j[:, cl_order, :], cl_starts, axis=1)
            else:
                U_b = Xt @ M_i
                Xw = Xt * w[None, :]
                S1_x = np.cumsum(Xw[:, ::-1], axis=1)[:, ::-1][:, first_idx]
                xbar_m = S1_x / S0[None, :]

                A_m = np.cumsum(xbar_m * dH0[None, :], axis=1)
                B_m = np.cumsum((xbar_m * xbar_m) * dH0[None, :], axis=1)
                A_i = A_m[:, t_group]
                B_i = B_m[:, t_group]
                xbar_i = xbar_m[:, t_group]

                h_info = w[None, :] * (H0_i[None, :] * (Xt * Xt) - 2.0 * Xt * A_i + B_i)
                h_info = np.maximum(h_info, 0.0)
                u_null = Xt * M_i[None, :] - xbar_i * d_s[None, :] + w[None, :] * A_i
                C_cl = None

            I_b = np.sum(h_info, axis=1)
            ok_base = has_var_b & (I_b > 1e-8)
            I_safe = np.where(ok_base, I_b, 1.0)
            b_b = np.where(ok_base, U_b / I_safe, 0.0)
            u_fit = u_null - b_b[:, None] * h_info

            if cl_s is not None and cl_order is not None and cl_starts is not None:
                U_cl = np.add.reduceat(u_fit[:, cl_order], cl_starts, axis=1)
                W_cl = np.add.reduceat(h_info[:, cl_order], cl_starts, axis=1)
            else:
                U_cl = u_fit
                W_cl = h_info

            v = W_cl / I_safe[:, None]
            max_v = np.max(v, axis=1)
            n_active_cl = np.sum(v > 1e-6, axis=1)
            ok_b = ok_base & (max_v < 0.995) & (n_active_cl >= 2) & np.isfinite(b_b)

            if use_joint_cl and I_zz_ih is not None and M_cl_ZZ is not None and u_cl_Z_w is not None and cl_order is not None and cl_starts is not None:
                # Exact joint (1 + r_cov) x (1 + r_cov) Bell-McCaffrey CR2 + O(P F^2) Satterthwaite df!
                if C_cl is None:
                    C_cl = np.empty((B, P_eff, r_cov), dtype=np.float64)
                    for k in range(r_cov):
                        B_gz_k = np.cumsum((xbar_m * Zbar[:, k][None, :]) * dH0[None, :], axis=1)
                        h_xz_k = (
                            Xt * D_z[:, k][None, :]
                            - A_i * (w * Q_z[:, k])[None, :]
                            + B_gz_k[:, t_group] * w[None, :]
                        )
                        C_cl[:, :, k] = np.add.reduceat(h_xz_k[:, cl_order], cl_starts, axis=1)

                inv_sqrt_I = 1.0 / np.sqrt(I_safe)
                C_w = np.einsum("bpr,rk->bpk", C_cl * inv_sqrt_I[:, None, None], I_zz_ih)
                M_tilde = np.empty((B, P_eff, F_joint, F_joint), dtype=np.float64)
                M_tilde[:, :, 0, 0] = v
                M_tilde[:, :, 0, 1:] = C_w
                M_tilde[:, :, 1:, 0] = C_w
                M_tilde[:, :, 1:, 1:] = M_cl_ZZ[None, :, :, :]

                g_w = np.empty((B, P_eff, F_joint), dtype=np.float64)
                g_w[:, :, 0] = U_cl * inv_sqrt_I[:, None]
                g_w[:, :, 1:] = u_cl_Z_w[None, :, :] - C_w * (b_b * np.sqrt(I_safe))[:, None, None]

                e1 = np.zeros((B, F_joint), dtype=np.float64)
                e1[:, 0] = 1.0
                if collect_scores:
                    q_cr2, tr_K, df_bm, z_p_b = _joint_cr2_from_blocks(M_tilde, g_w, e1, return_z=True)
                else:
                    q_cr2, tr_K, df_bm = _joint_cr2_from_blocks(M_tilde, g_w, e1)
                    z_p_b = None
                ok_b = ok_b & (tr_K > 0.5) & np.isfinite(q_cr2) & np.isfinite(df_bm)
                v_cr2_b = np.where(ok_b, q_cr2 / I_safe, 1e12)
                v_mod_b = np.where(ok_b, 1.0 / I_safe, 1e12)
                cl_scores_b = (
                    np.where(ok_b[:, None], z_p_b * inv_sqrt_I[:, None], 0.0)
                    if z_p_b is not None
                    else None
                )
            else:
                omv = np.where(ok_b[:, None], np.maximum(1.0 - v, 1e-6), 1.0)
                v_cr2_b = np.where(ok_b, np.sum((U_cl * U_cl) / omv, axis=1) / (I_safe * I_safe), 1e12)
                v_mod_b = np.where(ok_b, 1.0 / I_safe, 1e12)
                cl_scores_b = (
                    np.where(ok_b[:, None], (U_cl / np.sqrt(omv)) / I_safe[:, None], 0.0)
                    if collect_scores
                    else None
                )

                # Cancellation-free O(P) exact Bell-McCaffrey Satterthwaite df_eff
                s_term = np.where(ok_b[:, None], (v * v) / omv, 0.0)
                s_max = np.max(s_term, axis=1)
                s_rest = np.sum(s_term, axis=1) - s_max
                s2_rest = np.sum(s_term * s_term, axis=1) - s_max * s_max
                off_diag = np.maximum(2.0 * s_max * s_rest + s_rest * s_rest - s2_rest, 0.0)
                tr_c2 = np.sum(v * v, axis=1) + off_diag
                df_bm = np.where(ok_b, 1.0 / np.maximum(tr_c2, 1e-12), 1.0)
                if cl_s is None and r_cov > 0:
                    df_bm = df_bm - float(r_cov)

            max_df_cap = max(float(N - r_cov - 1), 1.0)
            df_bm = np.clip(df_bm, 1.0, max_df_cap)

            # Exact joint Cox MLE Newton polish for large-effect features (|beta_std| > 0.35)
            # so strong survival signals have exact MLEs and exact zero-sum Breslow Lin-Wei residuals!
            large_idx = np.flatnonzero(ok_b & (np.abs(b_b) > 0.35))
            for loc_g in large_idx:
                if is_stratified and strata_info is not None:
                    pol_ok, b_mle, I_mle, u_jm, h_jm, H_m = _polish_joint_cox_mle_single_stratified(
                        X_std[loc_g], Q_z, d_s, strata_info, float(b_b[loc_g]), null_fit["gamma"]
                    )
                else:
                    pol_ok, b_mle, I_mle, u_jm, h_jm, H_m = _polish_joint_cox_mle_single(
                        X_std[loc_g], Q_z, t_group, first_idx, d_s, d_m, ev_m, float(b_b[loc_g]), null_fit["gamma"]
                    )
                if not pol_ok or I_mle <= 1e-8:
                    continue
                eh, Uh = np.linalg.eigh(H_m)
                H_ih = (Uh * (1.0 / np.sqrt(np.maximum(eh, 1e-12 * float(np.max(eh)))))[None, :]) @ Uh.T
                if cl_s is not None and cl_order is not None and cl_starts is not None:
                    U_cm = np.add.reduceat(u_jm[cl_order], cl_starts, axis=0)
                    I_cm = np.add.reduceat(h_jm[cl_order], cl_starts, axis=0)
                else:
                    U_cm = u_jm
                    I_cm = h_jm
                M_tm = np.einsum("ij,pjk,kl->pil", H_ih, I_cm, H_ih)
                g_wm = U_cm @ H_ih
                c_w = H_ih[:, 0]
                c_norm = float(np.linalg.norm(c_w))
                if c_norm <= 1e-12:
                    continue
                e_dir = (c_w / c_norm)[None, :]
                if cl_scores_b is not None:
                    qm, trm, dfm, z_pm = _joint_cr2_from_blocks(
                        M_tm[None, :, :, :], g_wm[None, :, :], e_dir, return_z=True
                    )
                else:
                    qm, trm, dfm = _joint_cr2_from_blocks(M_tm[None, :, :, :], g_wm[None, :, :], e_dir)
                    z_pm = None
                if float(trm[0]) > 0.5 and np.isfinite(qm[0]) and np.isfinite(dfm[0]):
                    b_b[loc_g] = b_mle
                    I_b[loc_g] = I_mle
                    v_mod_b[loc_g] = c_norm * c_norm
                    v_cr2_b[loc_g] = float(qm[0]) * (c_norm * c_norm)
                    df_bm[loc_g] = float(np.clip(dfm[0], 1.0, max_df_cap))
                    if cl_scores_b is not None and z_pm is not None:
                        cl_scores_b[loc_g] = z_pm[0] * c_norm

        score_u_std[start:end] = np.where(ok_b, U_b, 0.0)
        info_prof_std[start:end] = np.where(ok_b, I_b, 0.0)
        beta_std_all[start:end] = np.where(ok_b, b_b, 0.0)
        var_cr2_std[start:end] = np.where(ok_b, v_cr2_b, 1e12)
        var_model_std[start:end] = np.where(ok_b, v_mod_b, 1e12)
        df_eff[start:end] = np.where(ok_b, df_bm, 1.0)
        testable[start:end] = ok_b
        if cluster_scores is not None and cl_scores_b is not None:
            if active_cl_mask is not None:
                cluster_scores[start:end, :, 0] = cl_scores_b[:, active_cl_mask]
            elif active_row_eb is not None:
                cluster_scores[start:end, :, 0] = cl_scores_b[:, active_row_eb]
            else:
                cluster_scores[start:end, :, 0] = cl_scores_b

    # Global EB variance moderation in dimensionless standardized space
    var_final_std = var_cr2_std.copy()
    df_post = df_eff.copy()
    eb_ran = False
    eb_d0 = float("inf")
    eb_prior_ratio = 1.0
    matrix_eb_info: dict[str, object] | None = None

    n_test = int(np.sum(testable))
    if eb_mode != "none" and n_test > 1 and eb_thresh_f > 0.0:
        med_df = float(np.median(df_eff[testable]))
        if med_df < eb_thresh_f:
            if eb_mode == "matrix_eb":
                mean_ab_for_eb: np.ndarray | None = None
                if is_counts and sf_out is not None:
                    mean_ab_for_eb = np.zeros(G, dtype=np.float64)
                    if np.any(valid_row):
                        mean_ab_for_eb[valid_row] = np.mean(
                            np.maximum(Y[valid_row], 0.0) / sf_out[None, :], axis=1
                        )
                # Require >= 3 active independent units AND collected cluster_scores to permit df lift:
                # with P_active < 3 (1 cluster df), cross-gene duplication is unidentifiable;
                # if score collection was skipped due to memory budget, fail safe with nu_cap=0.0.
                nu_cap_meb = 20.0 if (P_active >= 3 and cluster_scores is not None) else 0.0
                meb = matrix_eb_cr2(
                    var_cr2_std[:, None, None],
                    var_model_std[:, None, None],
                    df_eff,
                    mean_abundance=mean_ab_for_eb,
                    cluster_scores=cluster_scores,
                    eb_mask=testable,
                    n_clusters=P_active,
                    nu_cap=nu_cap_meb,
                    allow_downward=False,
                )
                v_post_1d = np.asarray(meb["V_post"], dtype=np.float64)[:, 0, 0]
                eta_post_1d = np.asarray(meb["eta_post"], dtype=np.float64)
                var_final_std = np.where(testable, v_post_1d, 1e12)
                df_post = np.where(testable, np.maximum(eta_post_1d, 1.0), 1.0)
                eb_ran = True
                eb_d0 = float(meb["nu0_eff"])
                om0 = np.asarray(meb["omega0"], dtype=np.float64)
                eb_prior_ratio = float(np.median(om0[testable])) if np.any(testable) else 1.0
                matrix_eb_info = {
                    "nu0_raw": float(meb["nu0_raw"]),
                    "nu_max": float(meb["nu_max"]),
                    "nu0_eff": float(meb["nu0_eff"]),
                    "g_eff": float(meb["g_eff"]),
                    "g_eff_star": float(meb["g_eff_star"]),
                    "pr_ratio": float(meb["pr_ratio"]),
                    "nu0_gene": meb["nu0_gene"],
                    "omega0": meb["omega0"],
                }
            else:
                ratio_sm = np.ones(G, dtype=np.float64)
                ratio_sm[testable] = np.clip(
                    var_cr2_std[testable] / np.maximum(var_model_std[testable], 1e-18), 1e-4, 1e4
                )
                eb_fit = testable.copy()
                if n_test > 20:
                    clean = testable & (ratio_sm > 1e-3) & (ratio_sm < 1e3)
                    if int(np.sum(clean)) >= 2:
                        eb_fit = clean
                eb_d0, eb_prior_ratio, _ = _smyth_eb_parameters_pure(ratio_sm[eb_fit], df_eff[eb_fit])
                eb_ran = True
                prior_df = min(eb_d0, 50.0)
                if eb_mode == "two_sided":
                    var_post = (df_eff * var_cr2_std + prior_df * eb_prior_ratio * var_model_std) / (df_eff + prior_df)
                    var_final_std = np.where(testable, var_post, 1e12)
                    df_post = np.where(testable, df_eff + prior_df, 1.0)
                else:
                    w_eb = np.minimum(df_eff, prior_df)
                    var_post = (df_eff * var_cr2_std + w_eb * eb_prior_ratio * var_model_std) / (df_eff + w_eb)
                    var_final_std = np.where(testable, np.maximum(var_cr2_std, var_post), 1e12)
                    df_post = df_eff.copy()

    floor_mult = 0.5 if eb_mode == "two_sided" else 0.75
    var_final_std = np.where(testable, np.maximum(var_final_std, floor_mult * var_model_std), 1e12)

    se_comp_std = np.where(testable, np.sqrt(np.maximum(var_final_std, 1e-18)), 1e6)
    se_model_std = np.where(testable, np.sqrt(np.maximum(var_model_std, 1e-18)), 1e6)
    t_stat = np.where(testable, beta_std_all / np.maximum(se_comp_std, 1e-12), 0.0)

    # Back-transform to exact input-expression units (scale-equivariant!)
    fs_safe = np.where(testable & (feat_scale_all > 0.0), feat_scale_all, 1.0)
    beta_hat = np.where(testable, beta_std_all / fs_safe, 0.0)
    se_comp = np.where(testable, se_comp_std / fs_safe, 1e6)
    se_model = np.where(testable, se_model_std / fs_safe, 1e6)
    score_u = np.where(testable, score_u_std * fs_safe, 0.0)
    info_prof = np.where(testable, info_prof_std * (fs_safe * fs_safe), 0.0)

    p_comp = np.ones(G, dtype=np.float64)
    t_idx = np.flatnonzero(testable)
    if t_idx.size > 0:
        p_comp[t_idx] = np.clip(
            2.0
            * _pure_student_sf_ratio(
                np.abs(t_stat[t_idx]), np.ones(t_idx.size, dtype=np.float64), df_post[t_idx]
            ),
            0.0,
            1.0,
        )

    if gamma_scale_f > 0.0:
        sc = scale_propagated_pvalues(beta_hat, se_comp, df_post, gamma_scale=gamma_scale_f)
        se_total = np.where(testable, sc["se_total_log2"], 1e6)
        p_scale = np.where(testable, sc["p_scale"], 1.0)
    else:
        se_total = se_comp.copy()
        p_scale = p_comp.copy()

    gamma_star = np.zeros(G, dtype=np.float64)
    sig_idx = np.flatnonzero(testable & (p_comp < 0.05))
    if sig_idx.size > 0:
        gamma_star[sig_idx] = scale_robustness_breakpoint(
            beta_hat[sig_idx], se_comp[sig_idx], df=df_post[sig_idx]
        )

    log_hr_sd = np.where(testable, beta_std_all, 0.0)
    hr = np.where(testable, np.exp(np.clip(beta_hat, -50.0, 50.0)), 1.0)
    hr_sd = np.where(testable, np.exp(np.clip(log_hr_sd, -50.0, 50.0)), 1.0)

    if np.any(invalid_row):
        for arr in (
            beta_hat,
            hr,
            log_hr_sd,
            hr_sd,
            se_comp,
            se_total,
            se_model,
            t_stat,
            df_post,
            p_comp,
            p_scale,
            gamma_star,
            score_u,
            info_prof,
        ):
            arr[invalid_row] = np.nan

    q_comp = bh_adjust(p_comp)
    q_scale = bh_adjust(p_scale)

    out: dict[str, object] = {
        "log_hr": beta_hat,
        "hazard_ratio": hr,
        "log_hr_sd": log_hr_sd,
        "hazard_ratio_sd": hr_sd,
        "se_comp": se_comp,
        "se_total": se_total,
        "se_model": se_model,
        "t_stat": t_stat,
        "df_eff": df_post,
        "p_comp": p_comp,
        "q_comp": q_comp,
        "p_scale": p_scale,
        "q_scale": q_scale,
        "gamma_scale": gamma_scale_f,
        "gamma_star": gamma_star,
        "testable": testable,
        "score_u": score_u,
        "info_prof": info_prof,
        "n_samples": int(N),
        "n_events": int(n_events),
        "n_clusters": int(n_clusters),
        "n_strata": int(n_strata),
        "n_active_clusters": int(P_active),
        "frailty_tempered": bool(use_frailty),
        "insufficient_events": False,
        "null_cox_gamma": null_fit["gamma"],
        "null_cox_converged": True,
        "eb_ran": bool(eb_ran),
        "eb_d0": float(eb_d0),
        "eb_prior_ratio": float(eb_prior_ratio),
        "size_factors": sf_out,
    }
    if use_frailty and tau0_sq_out is not None:
        if np.any(invalid_row):
            tau0_sq_out[invalid_row] = np.nan
        out["frailty_tau0_sq"] = tau0_sq_out
    if eb_mode == "matrix_eb":
        out["matrix_eb_info"] = matrix_eb_info
    return out


# ---------------------------------------------------------------------------
# QuickMAFFS v3.0: Mundlak Within-Between Penalized Laplace Hospital-Frailty Cox
#               + 2-df KM Crossing-Hazard HTZ Cluster-CR2 Engine
# ---------------------------------------------------------------------------


def _sym2_eigh(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized eigendecomposition of symmetric 2x2 matrices of shape `(..., 2, 2)`.

    Returns `(evals, evecs)` with `evals[..., 0] >= evals[..., 1]` and columns of
    `evecs` orthonormal so `M = evecs @ diag(evals) @ evecs.T` to machine precision.
    """
    a = M[..., 0, 0]
    b = 0.5 * (M[..., 0, 1] + M[..., 1, 0])
    d = M[..., 1, 1]
    tr = 0.5 * (a + d)
    diff = 0.5 * (a - d)
    rad = np.hypot(diff, b)
    lam1 = tr + rad
    lam2 = tr - rad

    pos_diff = diff >= 0.0
    vx = np.where(pos_diff, diff + rad, b)
    vy = np.where(pos_diff, b, rad - diff)
    nrm = np.hypot(vx, vy)
    is_deg = nrm <= 0.0
    c = np.where(is_deg, 1.0, vx / np.where(is_deg, 1.0, nrm))
    s = np.where(is_deg, 0.0, vy / np.where(is_deg, 1.0, nrm))

    evals = np.stack([lam1, lam2], axis=-1)
    evecs = np.empty(M.shape, dtype=np.float64)
    evecs[..., 0, 0] = c
    evecs[..., 1, 0] = s
    evecs[..., 0, 1] = -s
    evecs[..., 1, 1] = c
    return evals, evecs


def _spd_powers_q(M: np.ndarray, floor_rel: float = 1e-12) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(M_sqrt, M_inv_sqrt, M_inv, evals)` for batched symmetric `(..., q, q)` (`q in {1, 2}`)."""
    q = M.shape[-1]
    if q == 1:
        a = M[..., 0, 0]
        a_safe = np.maximum(a, 1e-300)
        sq = np.sqrt(a_safe)[..., None, None]
        ih = (1.0 / np.sqrt(a_safe))[..., None, None]
        inv = (1.0 / a_safe)[..., None, None]
        return sq, ih, inv, a[..., None]
    if q == 2:
        evals, U = _sym2_eigh(M)
    else:
        Msym = 0.5 * (M + np.swapaxes(M, -1, -2))
        evals, U = np.linalg.eigh(Msym)
    emax = np.maximum(np.max(evals, axis=-1, keepdims=True), 1e-100)
    esafe = np.maximum(evals, floor_rel * emax)
    sq_e = np.sqrt(esafe)
    ih_e = 1.0 / sq_e
    inv_e = 1.0 / esafe
    M_sq = (U * sq_e[..., None, :]) @ np.swapaxes(U, -1, -2)
    M_ih = (U * ih_e[..., None, :]) @ np.swapaxes(U, -1, -2)
    M_inv = (U * inv_e[..., None, :]) @ np.swapaxes(U, -1, -2)
    return M_sq, M_ih, M_inv, evals


def _compute_km_crossing_basis(
    t_s: np.ndarray,
    d_s: np.ndarray,
) -> dict[str, Any]:
    """Compute unique event times, risk-set indices, left-continuous KM survival, and d_m-orthogonal g_m."""
    N = t_s.size
    ev_mask = d_s > 0.5
    if not np.any(ev_mask):
        return {
            "ev_times": np.zeros(0, dtype=np.float64),
            "M": 0,
            "d_m": np.zeros(0, dtype=np.float64),
            "D": 0.0,
            "first_ev_idx": np.zeros(0, dtype=np.int64),
            "m_of_i": np.zeros(N, dtype=np.int64),
            "s_km_left": np.zeros(0, dtype=np.float64),
            "g_m": np.zeros(0, dtype=np.float64),
            "g_pad": np.zeros(1, dtype=np.float64),
            "sigma_km": 0.0,
            "crossing_ok": False,
        }

    ev_times, ev_inv = np.unique(t_s[ev_mask], return_inverse=True)
    M = int(ev_times.size)
    d_m = np.bincount(ev_inv, minlength=M).astype(np.float64)
    D = float(np.sum(d_m))
    first_ev_idx = np.searchsorted(t_s, ev_times, side="left").astype(np.int64)
    m_of_i = np.searchsorted(ev_times, t_s, side="right").astype(np.int64)

    n_at_risk = (N - first_ev_idx).astype(np.float64)
    haz_km = np.clip(d_m / np.maximum(n_at_risk, 1.0), 0.0, 1.0)
    s_after = np.cumprod(1.0 - haz_km)
    s_km_left = np.concatenate(([1.0], s_after[:-1]))

    s_bar = float(np.dot(d_m, s_km_left)) / max(D, 1.0)
    s_diff = s_km_left - s_bar
    s_var = float(np.dot(d_m, s_diff * s_diff)) / max(D, 1.0)
    sigma_km = math.sqrt(max(s_var, 0.0))
    crossing_ok = (M >= 2) and (sigma_km > 1e-12)
    g_m = (s_diff / sigma_km) if crossing_ok else np.zeros(M, dtype=np.float64)
    g_pad = np.concatenate(([0.0], g_m))
    return {
        "ev_times": ev_times,
        "M": M,
        "d_m": d_m,
        "D": D,
        "first_ev_idx": first_ev_idx,
        "m_of_i": m_of_i,
        "s_km_left": s_km_left,
        "g_m": g_m,
        "g_pad": g_pad,
        "sigma_km": sigma_km,
        "crossing_ok": crossing_ok,
    }


def _orthonormalize_mundlak_covariates(
    Z_raw: np.ndarray | None,
    h_codes: np.ndarray,
    H: int,
    *,
    decompose: bool = True,
) -> tuple[np.ndarray, int]:
    """Decompose site-varying clinical covariates into within/between hospital columns and orthonormalize."""
    N = h_codes.size
    if Z_raw is None or Z_raw.size == 0 or Z_raw.shape[1] == 0:
        return np.zeros((N, 0), dtype=np.float64), 0
    if not decompose or H < 4 or Z_raw.shape[1] > max(0, H - 3):
        return _orthonormalize_covariates(Z_raw)

    n_h = np.bincount(h_codes, minlength=H).astype(np.float64)
    n_h_safe = np.maximum(n_h, 1.0)
    cols: list[np.ndarray] = []
    for j in range(Z_raw.shape[1]):
        zj = np.asarray(Z_raw[:, j], dtype=np.float64)
        raw_ptp = float(np.ptp(zj))
        if raw_ptp <= 0.0:
            continue
        mean_h = np.bincount(h_codes, weights=zj, minlength=H) / n_h_safe
        z_b = mean_h[h_codes]
        z_w = zj - z_b
        if float(np.ptp(z_w)) > 1e-12 * raw_ptp:
            cols.append(z_w)
        if float(np.ptp(z_b)) > 1e-12 * raw_ptp:
            cols.append(z_b)
    if not cols:
        return np.zeros((N, 0), dtype=np.float64), 0
    Z_aug = np.column_stack(cols)
    return _orthonormalize_covariates(Z_aug)


def _brent_maximize_1d(
    fn: Any,
    a: float,
    b: float,
    *,
    tol: float = 1e-6,
    max_iter: int = 40,
) -> tuple[float, float]:
    """Pure-Python Brent (1973) bounded 1D maximizer on `[a, b]` (zero SciPy)."""
    cg = 0.3819660112501051  # (3 - sqrt(5)) / 2
    x = w = v = a + cg * (b - a)
    fx = fw = fv = float(fn(x))
    d = 0.0
    e = 0.0
    for _ in range(max_iter):
        xm = 0.5 * (a + b)
        tol1 = tol * abs(x) + 1e-10
        tol2 = 2.0 * tol1
        if abs(x - xm) <= (tol2 - 0.5 * (b - a)):
            break
        use_golden = True
        if abs(e) > tol1:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            q = abs(q)
            etemp = e
            e = d
            if abs(p) < abs(0.5 * q * etemp) and p > q * (a - x) and p < q * (b - x):
                d = p / q
                u = x + d
                if (u - a) < tol2 or (b - u) < tol2:
                    d = tol1 if xm >= x else -tol1
                use_golden = False
        if use_golden:
            e = (a - x) if x >= xm else (b - x)
            d = cg * e
        u = (x + d) if abs(d) >= tol1 else (x + (tol1 if d > 0.0 else -tol1))
        fu = float(fn(u))
        if fu >= fx:
            if u >= x:
                a = x
            else:
                b = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu >= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu >= fv or v == x or v == w:
                v, fv = u, fu
    return x, fx


def _fit_null_cox_laplace_frailty(
    t_s: np.ndarray,
    d_s: np.ndarray,
    Q_z: np.ndarray,
    h_s: np.ndarray,
    H: int,
    km_info: dict[str, Any],
    *,
    tau2_fixed: float | None = None,
    tau2_max: float = 4.0,
    max_iter: int = 40,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Fit shared-baseline penalized Laplace hospital-frailty Cox null model (Spec 04.2.1).

    Maximizes the exact constant-matched Laplace marginal profile log-likelihood:
        ell_Lap(tau^2) = ell_pen(gamma_hat, u_hat; tau^2)
                         - 0.5 * logdet^+(I_zz)
                         - 0.5 * logdet(I_H + tau^2 * I_uu_tilde)
    which is strictly continuous at tau^2 = 0.
    """
    N = t_s.size
    r = Q_z.shape[1]
    M = int(km_info["M"])
    d_m = km_info["d_m"]
    first_ev_idx = km_info["first_ev_idx"]
    m_of_i = km_info["m_of_i"]
    g_m = km_info["g_m"]
    g_pad = km_info["g_pad"]
    D_tot = float(km_info["D"])

    valid_m = m_of_i >= 1
    b_m_valid = m_of_i[valid_m] - 1
    h_valid = h_s[valid_m]
    mh_idx = b_m_valid * H + h_valid

    def _eval_pen(gam: np.ndarray, u_vec: np.ndarray, tau2: float):
        lp = (Q_z @ gam) if r > 0 else np.zeros(N, dtype=np.float64)
        if tau2 > 0.0:
            lp = lp + u_vec[h_s]
        clipped = bool(np.any(np.abs(lp) >= 29.5))
        eta = np.clip(lp, -30.0, 30.0)
        w = np.exp(eta)

        W_mh = np.bincount(mh_idx, weights=w[valid_m], minlength=M * H).reshape(M, H)
        S0_mh = np.cumsum(W_mh[::-1], axis=0)[::-1]
        S0 = np.maximum(np.sum(S0_mh, axis=1), 1e-300)
        Pi = S0_mh / S0[:, None]

        ll_cox = float(np.dot(d_s, eta) - np.dot(d_m, np.log(S0)))
        u_norm2 = float(np.dot(u_vec, u_vec))
        pen = (0.5 * u_norm2 / tau2) if (tau2 > 1e-14 and u_norm2 > 0.0) else 0.0
        ll_pen = ll_cox - pen

        dH0 = d_m / S0
        H0_m = np.cumsum(dH0)
        H0_pad = np.concatenate(([0.0], H0_m))
        H0_i = H0_pad[m_of_i]
        Lam_i = w * H0_i
        M_i = d_s - Lam_i

        M_hosp = np.bincount(h_s, weights=M_i, minlength=H).astype(np.float64)
        Lam_hosp = np.bincount(h_s, weights=Lam_i, minlength=H).astype(np.float64)
        I_uu = np.diag(Lam_hosp) - (Pi.T * d_m[None, :]) @ Pi
        I_uu = 0.5 * (I_uu + I_uu.T)

        if r > 0:
            S1_z = np.cumsum((Q_z * w[:, None])[::-1], axis=0)[::-1][first_ev_idx]
            Zbar = S1_z / S0[:, None]
            grad_z = M_i @ Q_z
            I_zz = (Q_z.T * Lam_i[None, :]) @ Q_z - (Zbar.T * d_m[None, :]) @ Zbar
            I_zz = 0.5 * (I_zz + I_zz.T)
            A_z_m = np.cumsum(dH0[:, None] * Zbar, axis=0)
            A_z_pad = np.vstack([np.zeros((1, r), dtype=np.float64), A_z_m])
            D_z0 = Lam_i[:, None] * Q_z - w[:, None] * A_z_pad[m_of_i]
            I_uz = np.empty((H, r), dtype=np.float64)
            for k in range(r):
                I_uz[:, k] = np.bincount(h_s, weights=D_z0[:, k], minlength=H)
        else:
            Zbar = np.zeros((M, 0), dtype=np.float64)
            grad_z = np.zeros(0, dtype=np.float64)
            I_zz = np.zeros((0, 0), dtype=np.float64)
            A_z_pad = np.zeros((M + 1, 0), dtype=np.float64)
            D_z0 = np.zeros((N, 0), dtype=np.float64)
            I_uz = np.zeros((H, 0), dtype=np.float64)

        grad_u = (M_hosp - u_vec / tau2) if tau2 > 0.0 else np.zeros(H, dtype=np.float64)
        return (
            ll_pen, ll_cox, w, S0, Pi, dH0, H0_i, Lam_i, M_i, M_hosp,
            Zbar, A_z_pad, D_z0, grad_z, grad_u, I_zz, I_uu, I_uz, clipped,
        )

    def _solve_at_tau2(
        tau2: float,
        gam_init: np.ndarray | None = None,
        u_init: np.ndarray | None = None,
    ) -> dict[str, Any]:
        gam = np.zeros(r, dtype=np.float64) if gam_init is None else gam_init.copy()
        u_vec = np.zeros(H, dtype=np.float64) if (u_init is None or tau2 <= 0.0) else u_init.copy()
        res = _eval_pen(gam, u_vec, tau2)
        ll_pen = res[0]
        converged = True

        if tau2 <= 0.0:
            if r > 0:
                converged = False
                for _ in range(max_iter):
                    grad_z, I_zz, clipped = res[13], res[15], res[18]
                    if float(np.max(np.abs(grad_z))) < tol and not clipped:
                        converged = True
                        break
                    ez = np.linalg.eigvalsh(I_zz)
                    ridge = max(1e-10 * max(float(np.max(ez)), 1.0), 1e-12)
                    try:
                        step_z = np.linalg.solve(I_zz + ridge * np.eye(r, dtype=np.float64), grad_z)
                    except np.linalg.LinAlgError:
                        step_z = np.linalg.lstsq(I_zz + ridge * np.eye(r, dtype=np.float64), grad_z, rcond=None)[0]
                    max_lp = float(np.max(np.abs(Q_z @ step_z)))
                    if max_lp > 2.5:
                        step_z *= 2.5 / max_lp
                    alpha_ls = 1.0
                    accepted = False
                    for _ls in range(25):
                        cand_g = gam + alpha_ls * step_z
                        cand = _eval_pen(cand_g, u_vec, 0.0)
                        if np.isfinite(cand[0]) and cand[0] >= ll_pen - 1e-12:
                            gam, res, ll_pen = cand_g, cand, cand[0]
                            accepted = True
                            break
                        alpha_ls *= 0.5
                    if not accepted:
                        break
                    if float(np.max(np.abs(alpha_ls * step_z))) < tol and float(np.max(np.abs(res[13]))) < 1e-5 and not res[18]:
                        converged = True
                        break
                ez_f = np.linalg.eigvalsh(res[15])
                min_ez = float(np.min(ez_f)) if ez_f.size else 0.0
                max_ez = float(np.max(ez_f)) if ez_f.size else 0.0
                max_eta = float(np.max(np.abs(Q_z @ gam)))
                if (
                    res[18]
                    or max_eta >= 18.0
                    or float(np.max(np.abs(res[13]))) > 1e-4
                    or max_ez <= 1e-6 * max(D_tot, 1.0)
                    or min_ez <= 1e-8 * max_ez
                ):
                    converged = False
        else:
            tau = math.sqrt(tau2)
            converged = False
            dim = r + H
            for _ in range(max_iter):
                grad_z, grad_u, I_zz, I_uu, I_uz, clipped = res[13], res[14], res[15], res[16], res[17], res[18]
                g_sc = np.concatenate([grad_z, tau * grad_u]) if r > 0 else (tau * grad_u)
                g_raw_max = max(
                    float(np.max(np.abs(grad_z))) if r > 0 else 0.0,
                    float(np.max(np.abs(grad_u))),
                )
                if g_raw_max < tol and not clipped:
                    converged = True
                    break
                K_sc = np.empty((dim, dim), dtype=np.float64)
                if r > 0:
                    K_sc[:r, :r] = I_zz
                    K_sc[:r, r:] = tau * I_uz.T
                    K_sc[r:, :r] = tau * I_uz
                K_sc[r:, r:] = tau2 * I_uu
                K_sc[r:, r:] += np.eye(H, dtype=np.float64)
                K_sc = 0.5 * (K_sc + K_sc.T)
                ek = np.linalg.eigvalsh(K_sc)
                ridge = max(1e-11 * max(float(np.max(ek)), 1.0), 1e-12)
                K_reg = K_sc + ridge * np.eye(dim, dtype=np.float64)
                try:
                    step_sc = np.linalg.solve(K_reg, g_sc)
                except np.linalg.LinAlgError:
                    step_sc = np.linalg.lstsq(K_reg, g_sc, rcond=None)[0]
                step_z = step_sc[:r] if r > 0 else np.zeros(0, dtype=np.float64)
                step_u = tau * step_sc[r:]
                dlp = (Q_z @ step_z) + step_u[h_s] if r > 0 else step_u[h_s]
                max_lp = float(np.max(np.abs(dlp)))
                if max_lp > 2.5:
                    scale_s = 2.5 / max_lp
                    step_z = step_z * scale_s
                    step_u = step_u * scale_s

                alpha_ls = 1.0
                accepted = False
                for _ls in range(25):
                    cand_g = gam + alpha_ls * step_z
                    cand_u = u_vec + alpha_ls * step_u
                    cand = _eval_pen(cand_g, cand_u, tau2)
                    if np.isfinite(cand[0]) and cand[0] >= ll_pen - 1e-12:
                        gam, u_vec, res, ll_pen = cand_g, cand_u, cand, cand[0]
                        accepted = True
                        break
                    alpha_ls *= 0.5
                if not accepted:
                    break
                step_max = max(
                    float(np.max(np.abs(alpha_ls * step_z))) if r > 0 else 0.0,
                    float(np.max(np.abs(alpha_ls * step_u))),
                )
                g_after = max(
                    float(np.max(np.abs(res[13]))) if r > 0 else 0.0,
                    float(np.max(np.abs(res[14]))),
                )
                if step_max < tol and g_after < 1e-5 and not res[18]:
                    converged = True
                    break

            max_eta = float(np.max(np.abs((Q_z @ gam) + u_vec[h_s]))) if r > 0 else float(np.max(np.abs(u_vec)))
            g_fin = max(
                float(np.max(np.abs(res[13]))) if r > 0 else 0.0,
                float(np.max(np.abs(res[14]))),
            )
            if res[18] or max_eta >= 18.0 or g_fin > 1e-4:
                converged = False
            if r > 0:
                ez_f = np.linalg.eigvalsh(res[15])
                if float(np.max(ez_f)) <= 1e-6 * max(D_tot, 1.0) or float(np.min(ez_f)) <= 1e-8 * float(np.max(ez_f)):
                    converged = False

        # Exact constant-matched Laplace marginal profile log-likelihood (Spec 04.2.1)
        I_zz_f, I_uu_f, I_uz_f = res[15], res[16], res[17]
        if r > 0:
            ez_l = np.linalg.eigvalsh(I_zz_f)
            ez_max = max(float(np.max(ez_l)), 1e-300)
            pos_z = ez_l > 1e-12 * ez_max
            logdet_zz = float(np.sum(np.log(ez_l[pos_z]))) if np.any(pos_z) else 0.0
            I_zz_pinv = np.linalg.pinv(I_zz_f, rcond=1e-12, hermitian=True)
            I_uu_tilde = I_uu_f - I_uz_f @ I_zz_pinv @ I_uz_f.T
        else:
            logdet_zz = 0.0
            I_zz_pinv = np.zeros((0, 0), dtype=np.float64)
            I_uu_tilde = I_uu_f
        I_uu_tilde = 0.5 * (I_uu_tilde + I_uu_tilde.T)
        if tau2 > 0.0:
            eigs_u = np.maximum(np.linalg.eigvalsh(I_uu_tilde), 0.0)
            logdet_u = float(np.sum(np.log1p(tau2 * eigs_u)))
        else:
            logdet_u = 0.0
        ll_lap = float(res[0] - 0.5 * logdet_zz - 0.5 * logdet_u)

        return {
            "tau2": float(tau2),
            "gamma": gam,
            "u": u_vec,
            "converged": bool(converged),
            "ll_pen": float(res[0]),
            "ll_cox": float(res[1]),
            "ll_lap": ll_lap,
            "w": res[2],
            "S0": res[3],
            "Pi": res[4],
            "dH0": res[5],
            "H0_i": res[6],
            "Lam_i": res[7],
            "M_i": res[8],
            "M_hosp": res[9],
            "Zbar": res[10],
            "A_z_pad": res[11],
            "D_z0": res[12],
            "I_zz": I_zz_f,
            "I_zz_inv": I_zz_pinv,
            "I_uu": I_uu_f,
            "I_uz": I_uz_f,
            "I_uu_tilde": I_uu_tilde,
        }

    fit0 = _solve_at_tau2(0.0)
    ll_lap0 = fit0["ll_lap"]

    if tau2_fixed is not None:
        t2_val = float(tau2_fixed)
        best_fit = fit0 if t2_val <= 1e-14 else _solve_at_tau2(t2_val, fit0["gamma"], None)
    else:
        grid = [0.0, 1e-4, 5e-4, 2e-3, 1e-2, 3e-2, 0.08, 0.2, 0.5, 1.0, 2.0, 4.0]
        grid = [v for v in grid if v <= tau2_max + 1e-12]
        if not grid or grid[-1] < tau2_max - 1e-12:
            grid.append(float(tau2_max))
        grid_fits: list[dict[str, Any]] = [fit0]
        prev_g, prev_u = fit0["gamma"], np.zeros(H, dtype=np.float64)
        for t2 in grid[1:]:
            ft = _solve_at_tau2(t2, prev_g, prev_u)
            grid_fits.append(ft)
            if ft["converged"]:
                prev_g, prev_u = ft["gamma"], ft["u"]

        valid_fits = [(idx, ft) for idx, ft in enumerate(grid_fits) if ft["converged"] and math.isfinite(ft["ll_lap"])]
        if not valid_fits:
            best_fit = fit0
        else:
            best_idx, best_fit = max(valid_fits, key=lambda it: it[1]["ll_lap"])
            if tau2_max > 0.0:
                lo_b = grid[max(0, best_idx - 1)]
                hi_b = grid[min(len(grid) - 1, best_idx + 1)]
                if hi_b > lo_b + 1e-8:
                    cache_last = [best_fit["gamma"], best_fit["u"]]
                    best_holder = [best_fit]

                    def _obj(t2_cand: float) -> float:
                        if t2_cand <= 1e-12:
                            return ll_lap0
                        fc = _solve_at_tau2(t2_cand, cache_last[0], cache_last[1])
                        if not fc["converged"] or not math.isfinite(fc["ll_lap"]):
                            return -1e300
                        cache_last[0], cache_last[1] = fc["gamma"], fc["u"]
                        if fc["ll_lap"] > best_holder[0]["ll_lap"]:
                            best_holder[0] = fc
                        return fc["ll_lap"]

                    _brent_maximize_1d(_obj, lo_b, hi_b, tol=1e-6, max_iter=30)
                    best_fit = best_holder[0]
            # Snap to exact boundary tau^2 = 0 if numerically indistinguishable
            if best_fit["tau2"] < 1e-7 or best_fit["ll_lap"] <= ll_lap0 + 1e-10:
                best_fit = fit0

    # Precompute cached clinical null quantities for O(N + H^2) per-gene engine (Spec 04.2.3)
    tau2_hat = best_fit["tau2"]
    w = best_fit["w"]
    dH0 = best_fit["dH0"]
    Zbar = best_fit["Zbar"]
    Pi = best_fit["Pi"]
    I_zz = best_fit["I_zz"]
    I_zz_inv = best_fit["I_zz_inv"]
    I_uu = best_fit["I_uu"]
    I_uz = best_fit["I_uz"]

    # Moment cumulative hazards H0^{(k)}(m) and patient exposures Lambda_i^{(k)} for k = 0, 1, 2
    g2_m = g_m * g_m
    H0_0_pad = np.concatenate(([0.0], np.cumsum(dH0)))
    H0_1_pad = np.concatenate(([0.0], np.cumsum(g_m * dH0)))
    H0_2_pad = np.concatenate(([0.0], np.cumsum(g2_m * dH0)))

    Lam0 = w * H0_0_pad[m_of_i]
    Lam1 = w * H0_1_pad[m_of_i]
    Lam2 = w * H0_2_pad[m_of_i]

    M0_i = d_s - Lam0
    M1_i = d_s * g_pad[m_of_i] - Lam1

    # Covariate risk-set projection operators D_z^{(0)}, D_z^{(1)} and hospital gamma Lin-Wei scores
    if r > 0:
        D_z0 = best_fit["D_z0"]
        A_z1_m = np.cumsum((g_m * dH0)[:, None] * Zbar, axis=0)
        A_z1_pad = np.vstack([np.zeros((1, r), dtype=np.float64), A_z1_m])
        D_z1 = Lam1[:, None] * Q_z - w[:, None] * A_z1_pad[m_of_i]

        Zbar_pad = np.vstack([np.zeros((1, r), dtype=np.float64), Zbar])
        u_gamma_i = Q_z * M0_i[:, None] - Zbar_pad[m_of_i] * d_s[:, None] + w[:, None] * best_fit["A_z_pad"][m_of_i]
        U_hosp_gamma = np.empty((H, r), dtype=np.float64)
        for k in range(r):
            U_hosp_gamma[:, k] = np.bincount(h_s, weights=u_gamma_i[:, k], minlength=H)
    else:
        D_z0 = np.zeros((N, 0), dtype=np.float64)
        D_z1 = np.zeros((N, 0), dtype=np.float64)
        U_hosp_gamma = np.zeros((H, 0), dtype=np.float64)

    # Hospital Cox Lin-Wei score matrix U_hosp_u_cox[h, h'] (gene-independent, O(N + M*H) once!)
    # u_{u_{h'}, i}^{Cox} = I(h_i == h') M0_i - d_i Pi_{m(i), h'} + w_i A_pi_{m(i), h'}
    Pi_pad = np.vstack([np.zeros((1, H), dtype=np.float64), Pi])
    A_pi_pad = np.vstack([np.zeros((1, H), dtype=np.float64), np.cumsum(dH0[:, None] * Pi, axis=0)])
    # Accumulate by hospital h using (H, M+1) weight aggregation in O(N + M*H)!
    ev_hm = np.bincount(h_s * (M + 1) + m_of_i, weights=d_s, minlength=H * (M + 1)).reshape(H, M + 1)
    w_hm = np.bincount(h_s * (M + 1) + m_of_i, weights=w, minlength=H * (M + 1)).reshape(H, M + 1)
    U_hosp_u_cox = np.diag(best_fit["M_hosp"]) - (ev_hm @ Pi_pad) + (w_hm @ A_pi_pad)
    if tau2_hat > 0.0:
        U_hosp_u_pen = U_hosp_u_cox - np.diag(best_fit["u"] / tau2_hat)
    else:
        U_hosp_u_pen = np.zeros((H, 0), dtype=np.float64)

    # Exact pseudoinverse of gene-free base nuisance Hessian K_{base,0}^+
    # Using tau-scaled inversion so K_{base,0}^+ is perfectly conditioned even for tiny tau^2 > 0!
    if tau2_hat > 0.0:
        tau = math.sqrt(tau2_hat)
        dim0 = r + H
        K_sc = np.empty((dim0, dim0), dtype=np.float64)
        if r > 0:
            K_sc[:r, :r] = I_zz
            K_sc[:r, r:] = tau * I_uz.T
            K_sc[r:, :r] = tau * I_uz
        K_sc[r:, r:] = tau2_hat * I_uu + np.eye(H, dtype=np.float64)
        K_sc = 0.5 * (K_sc + K_sc.T)
        K_sc_e, K_sc_U = np.linalg.eigh(K_sc)
        k_tol = 1e-12 * max(float(K_sc_e[-1]), 1e-300)
        k_inv_e = np.where(K_sc_e > k_tol, 1.0 / np.where(K_sc_e > k_tol, K_sc_e, 1.0), 0.0)
        K_sc_pinv = (K_sc_U * k_inv_e[None, :]) @ K_sc_U.T
        d_scale = np.concatenate([np.ones(r, dtype=np.float64), np.full(H, tau, dtype=np.float64)]) if r > 0 else np.full(H, tau, dtype=np.float64)
        K_base_pinv = (d_scale[:, None] * K_sc_pinv) * d_scale[None, :]
        K_base_pinv = 0.5 * (K_base_pinv + K_base_pinv.T)
        C_base_from_m = np.vstack([I_uz.T, I_uu]) if r > 0 else I_uu  # (dim0, H)
        U_hosp_base = np.hstack([U_hosp_gamma, U_hosp_u_pen]) if r > 0 else U_hosp_u_pen  # (H, dim0)
    else:
        K_base_pinv = I_zz_inv
        C_base_from_m = I_uz.T  # (r, H)
        U_hosp_base = U_hosp_gamma  # (H, r)

    best_fit.update(
        {
            "ll_lap0": float(ll_lap0),
            "H0_0_pad": H0_0_pad,
            "H0_1_pad": H0_1_pad,
            "H0_2_pad": H0_2_pad,
            "Lam0": Lam0,
            "Lam1": Lam1,
            "Lam2": Lam2,
            "M0_i": M0_i,
            "M1_i": M1_i,
            "D_z0": D_z0,
            "D_z1": D_z1,
            "U_hosp_gamma": U_hosp_gamma,
            "U_hosp_u_cox": U_hosp_u_cox,
            "U_hosp_u_pen": U_hosp_u_pen,
            "U_hosp_base": U_hosp_base,
            "K_base_pinv": K_base_pinv,
            "C_base_from_m": C_base_from_m,
            "Pi_pad": Pi_pad,
            "A_pi_pad": A_pi_pad,
            "W_mh": w_hm[:, 1:].T.copy(),
            "D_mh": ev_hm[:, 1:].T.copy(),
        }
    )
    return best_fit


def _mundlak_center_winsorize_batch(
    E_b: np.ndarray,
    h_s: np.ndarray,
    n_h: np.ndarray,
    c_huber: float,
    *,
    H_ind: np.ndarray | None = None,
    h_order: np.ndarray | None = None,
    h_starts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mundlak (1978) pre-Winsorization within-hospital centering + between-hospital means.

    Guarantees exact algebraic invariance of `X_w` under arbitrary additive hospital shifts
    `y_{ih,g} -> y_{ih,g} + Delta_{h,g}`, exact zero sum `sum_{i in I_h} X_w[g, i] == 0`
    inside every hospital `h`, and unit sample SD on every non-constant feature.
    """
    B, N = E_b.shape
    n_h_safe = np.maximum(n_h, 1.0)
    if H_ind is not None:
        M_B_raw = (E_b @ H_ind) / n_h_safe[None, :]
    else:
        assert h_order is not None and h_starts is not None
        M_B_raw = np.add.reduceat(E_b[:, h_order], h_starts, axis=1) / n_h_safe[None, :]

    # Pre-Winsorization within-hospital centering (strictly invariant to Delta_{h,g}!)
    E_w = E_b - M_B_raw[:, h_s]
    multi_mask = n_h[h_s] >= 2
    n_multi = int(np.sum(multi_mask))

    if n_multi < 2:
        return (
            np.zeros((B, N), dtype=np.float64),
            np.zeros_like(M_B_raw),
            np.zeros(B, dtype=np.float64),
            np.zeros(B, dtype=np.int64),
        )

    E_wm = E_w[:, multi_mask]
    raw_ptp_all = np.ptp(E_b, axis=1)
    raw_max_abs = np.max(np.abs(E_b), axis=1)
    within_floor = 1e-10 * np.maximum(np.maximum(raw_ptp_all, raw_max_abs), 1.0)
    med = np.median(E_wm, axis=1, keepdims=True)
    dev_m = E_wm - med
    abs_dev_m = np.abs(dev_m)
    row_ptp = np.ptp(E_wm, axis=1)
    has_within_var = row_ptp > within_floor
    rel_eps = 1e-12 * np.maximum(row_ptp, 1e-300)
    n_nonmed = np.where(has_within_var, np.sum(abs_dev_m > rel_eps[:, None], axis=1), 0)

    if not math.isfinite(c_huber):
        X_clip = E_w.copy()
    else:
        mad_s = 1.482602218505602 * np.median(abs_dev_m, axis=1)
        need_fb = (row_ptp > 0.0) & (mad_s <= rel_eps)
        scale = mad_s.copy()
        if np.any(need_fb):
            fb_idx = np.flatnonzero(need_fb)
            E_fb = E_wm[fb_idx]
            q25, q75 = np.percentile(E_fb, [25.0, 75.0], axis=1)
            iqr_s = (q75 - q25) / 1.3489795001190734
            still_zero = iqr_s <= rel_eps[fb_idx]
            sc_fb = iqr_s.copy()
            if np.any(still_zero):
                for loc_i in np.flatnonzero(still_zero):
                    g_i = int(fb_idx[loc_i])
                    nz_vals = abs_dev_m[g_i, abs_dev_m[g_i] > rel_eps[g_i]]
                    if nz_vals.size > 0:
                        sc_fb[loc_i] = 1.482602218505602 * float(np.median(nz_vals))
                    else:
                        sc_fb[loc_i] = 0.0
            scale[fb_idx] = sc_fb

        cap = c_huber * scale[:, None]
        if n_multi == N:
            X_clip = np.clip(dev_m, -cap, cap)
            X_clip += med
            zero_sc = scale <= 0.0
            if np.any(zero_sc):
                X_clip[zero_sc] = E_wm[zero_sc]
        else:
            X_clip = np.zeros((B, N), dtype=np.float64)
            clipped_m = np.clip(dev_m, -cap, cap)
            clipped_m += med
            zero_sc = scale <= 0.0
            if np.any(zero_sc):
                clipped_m[zero_sc] = E_wm[zero_sc]
            X_clip[:, multi_mask] = clipped_m

    # Re-center within every hospital so sum_{i in I_h} X_w == 0 identically (singletons stay 0)
    if H_ind is not None:
        clip_h_mean = (X_clip @ H_ind) / n_h_safe[None, :]
    else:
        assert h_order is not None and h_starts is not None
        clip_h_mean = np.add.reduceat(X_clip[:, h_order], h_starts, axis=1) / n_h_safe[None, :]
    X_rec = X_clip - clip_h_mean[:, h_s]
    if n_multi < N:
        X_rec[:, ~multi_mask] = 0.0

    feat_scale = np.std(X_rec, axis=1, ddof=1) if N > 1 else np.zeros(B, dtype=np.float64)
    has_var = has_within_var & (feat_scale > within_floor)
    feat_scale = np.where(has_var, feat_scale, 0.0)
    X_w = np.zeros_like(X_rec)
    if np.any(has_var):
        X_w[has_var] = X_rec[has_var] / feat_scale[has_var, None]

    # Center and unit-scale between-hospital means M_B across hospitals (profiled test is affine-invariant!)
    w_bar = (M_B_raw @ n_h) / float(N)
    M_Bc = M_B_raw - w_bar[:, None]
    mb_scale = np.max(np.abs(M_Bc), axis=1)
    mb_raw_scale = np.max(np.abs(M_B_raw), axis=1)
    mb_ok = mb_scale > 1e-12 * np.maximum(mb_raw_scale, 1e-300)
    M_B_std = np.where(mb_ok[:, None], M_Bc / np.where(mb_ok, mb_scale, 1.0)[:, None], 0.0)
    return X_w, M_B_std, feat_scale, n_nonmed


def _cr2_q_and_marginal_from_blocks(
    U_h_prof: np.ndarray,
    H_h_ww: np.ndarray,
    I_ww: np.ndarray,
    I_prof: np.ndarray,
    beta_w: np.ndarray,
    ok_base: np.ndarray,
    *,
    is_already_fit: bool = False,
) -> dict[str, np.ndarray]:
    """Exact vectorized q-df (q in {1, 2}) CR2 covariance, cancellation-free O(H) HTZ eta, and 1-df df_BM."""
    B, H, q = U_h_prof.shape
    _, I_ww_ih, _, _ = _spd_powers_q(I_ww, floor_rel=1e-12)
    I_prof_sq, I_prof_ih, V_model, eig_prof = _spd_powers_q(I_prof, floor_rel=1e-12)

    if q == 2:
        tr_prof = I_prof[:, 0, 0] + I_prof[:, 1, 1]
        full_rank = (tr_prof > 1e-8) & (np.min(eig_prof, axis=1) > 1e-10 * tr_prof)
    else:
        full_rank = I_prof[:, 0, 0] > 1e-8

    # S_h = I_ww^{-1/2} H_{h,ww} I_ww^{-1/2}, sum_h S_h == I_q
    S_h = (I_ww_ih[:, None, :, :] @ H_h_ww) @ I_ww_ih[:, None, :, :]
    S_h = 0.5 * (S_h + np.swapaxes(S_h, -1, -2))

    if q == 1:
        lam_S = S_h[..., 0, 0][..., None]  # (B, H, 1)
        Q_S = np.ones((B, H, 1, 1), dtype=np.float64)
    else:
        lam_S, Q_S = _sym2_eigh(S_h)

    lam_S_pos = np.maximum(lam_S, 0.0)
    max_lam_S = np.max(lam_S, axis=(1, 2))
    n_act_h = np.sum(np.sum(lam_S_pos, axis=2) > 1e-6, axis=1)
    ok_b = (
        ok_base
        & full_rank
        & (max_lam_S < 0.995)
        & (n_act_h >= 2)
        & np.all(np.isfinite(beta_w), axis=1)
    )

    ok_e = lam_S < (1.0 - 1e-8)
    inv_sq_om = np.where(ok_e, 1.0 / np.sqrt(np.maximum(1.0 - lam_S, 1e-8)), 0.0)
    # A_h = (I - S_h)^{+1/2}, S_act = A_h (S_h - S_h^2) A_h, M_h = A_h S_h
    Q_St = np.swapaxes(Q_S, -1, -2)
    A_h = (Q_S * inv_sq_om[:, :, None, :]) @ Q_St
    S_act_e = np.where(ok_e, lam_S_pos, 0.0)
    M_h_e = np.where(ok_e, lam_S_pos * inv_sq_om, 0.0)
    S_act = (Q_S * S_act_e[:, :, None, :]) @ Q_St
    M_h = (Q_S * M_h_e[:, :, None, :]) @ Q_St

    b_whit = (I_prof_sq @ beta_w[:, :, None])[..., 0]
    S_h_bw = (S_h @ b_whit[:, None, :, None])[..., 0]
    if is_already_fit:
        g_fit = U_h_prof @ I_prof_ih
        g_null = g_fit + S_h_bw
    else:
        g_null = U_h_prof @ I_prof_ih
        g_fit = g_null - S_h_bw

    z_h = (A_h @ g_fit[:, :, :, None])[..., 0]
    e_h = z_h @ I_prof_ih
    V_cr2 = np.swapaxes(e_h, 1, 2) @ e_h
    V_cr2 = 0.5 * (V_cr2 + np.swapaxes(V_cr2, -1, -2))

    # Orthogonalized per-hospital scores summing exactly to beta_w: sum_h orth_h == beta_w
    orth_h = g_null @ I_prof_ih

    # Exact cancellation-free O(H) Pustejovsky-Tipton HTZ eta using Cayley-Hamilton for q=2:
    # sum_{h != h'} [ tr(C_{hh'})^2 + tr(C_{hh'}^2) ] = 2 sum_{h != h'} tr(M_h M_{h'})^2 - 2 sum_{h != h'} det(M_h) det(M_{h'})
    T_mat = np.sum(S_act, axis=1)  # (B, q, q)
    tr_T = T_mat[:, 0, 0] if q == 1 else (T_mat[:, 0, 0] + T_mat[:, 1, 1])
    tr_T2 = np.sum(T_mat * T_mat, axis=(1, 2))
    num_eta = tr_T * tr_T + tr_T2

    tr_C = S_act[:, :, 0, 0] if q == 1 else (S_act[:, :, 0, 0] + S_act[:, :, 1, 1])
    tr_C2 = np.sum(S_act * S_act, axis=(2, 3))
    diag_eta = np.sum(tr_C * tr_C + tr_C2, axis=1)

    rows = np.arange(B)
    cols = np.arange(H)[None, :]
    if q == 1:
        v_M = M_h[..., 0, 0][..., None]
    else:
        rt2 = math.sqrt(2.0)
        v_M = np.stack([M_h[..., 0, 0], rt2 * M_h[..., 0, 1], M_h[..., 1, 1]], axis=-1)

    h_dom = np.argmax(np.sum(v_M * v_M, axis=2), axis=1)
    not_dom = cols != h_dom[:, None]

    # sum_{h != h'} (v_h^T v_{h'})^2, cancellation-free
    v_dom = v_M[rows, h_dom]
    v_rest = np.where(not_dom[:, :, None], v_M, 0.0)
    dot_dom = (v_rest @ v_dom[:, :, None])[..., 0]
    t1_dom = 2.0 * np.sum(dot_dom * dot_dom, axis=1)
    G_vr = np.swapaxes(v_rest, 1, 2) @ v_rest
    nrm_vr2 = np.sum(v_rest * v_rest, axis=2)
    t1_rest = np.maximum(np.sum(G_vr * G_vr, axis=(1, 2)) - np.sum(nrm_vr2 * nrm_vr2, axis=1), 0.0)
    off_tr_sq = t1_dom + t1_rest

    if q == 1:
        off_eta = 2.0 * off_tr_sq
    else:
        det_M = np.maximum(M_h[..., 0, 0] * M_h[..., 1, 1] - M_h[..., 0, 1] * M_h[..., 0, 1], 0.0)
        det_dom = det_M[rows, h_dom]
        det_rest = np.where(not_dom, det_M, 0.0)
        sum_dr = np.sum(det_rest, axis=1)
        off_det = 2.0 * det_dom * sum_dr + np.maximum(sum_dr * sum_dr - np.sum(det_rest * det_rest, axis=1), 0.0)
        off_eta = np.maximum(2.0 * off_tr_sq - 2.0 * off_det, 0.0)

    den_eta = np.maximum(diag_eta + off_eta, 1e-30)
    eta_raw = np.where(ok_b & (num_eta > 1e-12), num_eta / den_eta, 1.0)

    # Exact marginal 1-df Bell-McCaffrey df_BM and per-hospital precision share for each coordinate k
    df_marg = np.ones((B, q), dtype=np.float64)
    prec_h = np.zeros((B, H, q), dtype=np.float64)
    for k in range(q):
        c_w = I_prof_ih[:, :, k]  # (B, q)
        c_nrm = np.sqrt(np.maximum(np.sum(c_w * c_w, axis=1), 1e-300))
        u_k = c_w / c_nrm[:, None]
        S_uk = (S_act @ u_k[:, None, :, None])[..., 0]
        d_hk = np.sum(u_k[:, None, :] * S_uk, axis=2)
        d_tot = np.sum(d_hk, axis=1)
        w_hk = (M_h @ u_k[:, None, :, None])[..., 0]
        wn2 = np.sum(w_hk * w_hk, axis=2)
        h_dk = np.argmax(wn2, axis=1)
        not_dk = cols != h_dk[:, None]
        w_dom = w_hk[rows, h_dk]
        w_rest = np.where(not_dk[:, :, None], w_hk, 0.0)
        dk_dot = (w_rest @ w_dom[:, :, None])[..., 0]
        off_dom = 2.0 * np.sum(dk_dot * dk_dot, axis=1)
        G_wk = np.swapaxes(w_rest, 1, 2) @ w_rest
        wn2_r = np.sum(w_rest * w_rest, axis=2)
        off_rest = np.maximum(np.sum(G_wk * G_wk, axis=(1, 2)) - np.sum(wn2_r * wn2_r, axis=1), 0.0)
        den_k = np.maximum(np.sum(d_hk * d_hk, axis=1) + off_dom + off_rest, 1e-30)
        df_marg[:, k] = np.where(ok_b & (d_tot > 1e-12), (d_tot * d_tot) / den_k, 1.0)
        vm_kk = np.maximum(V_model[:, k, k], 1e-300)
        prec_h[:, :, k] = np.where(
            ok_b[:, None],
            (d_hk / np.maximum(d_tot, 1e-300)[:, None]) / vm_kk[:, None],
            0.0,
        )

    if q == 2:
        ok_b = ok_b & (eta_raw > 1.0)
    else:
        ok_b = ok_b & (df_marg[:, 0] > 0.5)

    return {
        "ok": ok_b,
        "V_cr2": V_cr2,
        "V_model": V_model,
        "eta_raw": eta_raw,
        "df_marg": df_marg,
        "e_h": e_h,
        "orth_h": orth_h,
        "prec_h": prec_h,
    }


def _polish_mundlak_restricted_null_single(
    x_w: np.ndarray,
    m_b_h: np.ndarray,
    Q_z: np.ndarray,
    h_s: np.ndarray,
    H: int,
    d_s: np.ndarray,
    km_info: dict[str, Any],
    tau2_hat: float,
    gamma_init: np.ndarray,
    u_init: np.ndarray,
    q: int,
    *,
    beta_b_init: float = 0.0,
    max_iter: int = 12,
) -> dict[str, Any] | None:
    """Exact time-invariant restricted-null penalized Breslow Newton refit of (beta_B, gamma, u)."""
    N = x_w.size
    r = Q_z.shape[1]
    M = int(km_info["M"])
    d_m = km_info["d_m"]
    first_ev_idx = km_info["first_ev_idx"]
    m_of_i = km_info["m_of_i"]
    g_m = km_info["g_m"]
    g_pad = km_info["g_pad"]

    x_b_i = m_b_h[h_s]
    valid_m = m_of_i >= 1
    b_m_valid = m_of_i[valid_m] - 1
    h_valid = h_s[valid_m]
    mh_idx = b_m_valid * H + h_valid

    use_u = tau2_hat > 0.0
    tau = math.sqrt(tau2_hat) if use_u else 0.0
    dim = 1 + r + (H if use_u else 0)

    beta_b = float(beta_b_init)
    gam = gamma_init.copy()
    u_vec = u_init.copy() if use_u else np.zeros(H, dtype=np.float64)

    def _eval(bb: float, gm: np.ndarray, uv: np.ndarray):
        lp = bb * x_b_i
        if r > 0:
            lp = lp + Q_z @ gm
        if use_u:
            lp = lp + uv[h_s]
        clipped = bool(np.any(np.abs(lp) >= 29.5))
        eta = np.clip(lp, -30.0, 30.0)
        w = np.exp(eta)

        W_mh = np.bincount(mh_idx, weights=w[valid_m], minlength=M * H).reshape(M, H)
        S0_mh = np.cumsum(W_mh[::-1], axis=0)[::-1]
        S0 = np.maximum(np.sum(S0_mh, axis=1), 1e-300)
        Pi = S0_mh / S0[:, None]
        ll = float(np.dot(d_s, eta) - np.dot(d_m, np.log(S0)))
        if use_u:
            ll -= (0.5 / tau2_hat) * float(np.dot(uv, uv))

        dH0 = d_m / S0
        H0_0_pad = np.concatenate(([0.0], np.cumsum(dH0)))
        Lam0 = w * H0_0_pad[m_of_i]
        M0_i = d_s - Lam0
        M_hosp = np.bincount(h_s, weights=M0_i, minlength=H).astype(np.float64)
        Lam_hosp = np.bincount(h_s, weights=Lam0, minlength=H).astype(np.float64)
        I_uu = np.diag(Lam_hosp) - (Pi.T * d_m[None, :]) @ Pi
        I_uu = 0.5 * (I_uu + I_uu.T)

        g_b = float(np.dot(m_b_h, M_hosp))
        I_bu = I_uu @ m_b_h
        I_bb = float(np.dot(m_b_h, I_bu))

        if r > 0:
            S1_z = np.cumsum((Q_z * w[:, None])[::-1], axis=0)[::-1][first_ev_idx]
            Zbar = S1_z / S0[:, None]
            g_z = M0_i @ Q_z
            I_zz = (Q_z.T * Lam0[None, :]) @ Q_z - (Zbar.T * d_m[None, :]) @ Zbar
            I_zz = 0.5 * (I_zz + I_zz.T)
            A_z0_pad = np.vstack([np.zeros((1, r)), np.cumsum(dH0[:, None] * Zbar, axis=0)])
            D_z0 = Lam0[:, None] * Q_z - w[:, None] * A_z0_pad[m_of_i]
            I_uz = np.empty((H, r), dtype=np.float64)
            for k in range(r):
                I_uz[:, k] = np.bincount(h_s, weights=D_z0[:, k], minlength=H)
            I_bz = I_uz.T @ m_b_h
        else:
            Zbar = np.zeros((M, 0), dtype=np.float64)
            g_z = np.zeros(0, dtype=np.float64)
            I_zz = np.zeros((0, 0), dtype=np.float64)
            A_z0_pad = np.zeros((M + 1, 0), dtype=np.float64)
            D_z0 = np.zeros((N, 0), dtype=np.float64)
            I_uz = np.zeros((H, 0), dtype=np.float64)
            I_bz = np.zeros(0, dtype=np.float64)

        g_u = (M_hosp - uv / tau2_hat) if use_u else np.zeros(0, dtype=np.float64)

        K_sc = np.zeros((dim, dim), dtype=np.float64)
        K_sc[0, 0] = I_bb
        if r > 0:
            K_sc[0, 1 : 1 + r] = I_bz
            K_sc[1 : 1 + r, 0] = I_bz
            K_sc[1 : 1 + r, 1 : 1 + r] = I_zz
        if use_u:
            K_sc[0, 1 + r :] = tau * I_bu
            K_sc[1 + r :, 0] = tau * I_bu
            if r > 0:
                K_sc[1 : 1 + r, 1 + r :] = tau * I_uz.T
                K_sc[1 + r :, 1 : 1 + r] = tau * I_uz
            K_sc[1 + r :, 1 + r :] = tau2_hat * I_uu + np.eye(H, dtype=np.float64)
        K_sc = 0.5 * (K_sc + K_sc.T)
        g_sc = np.concatenate([[g_b], g_z, tau * g_u]) if use_u else np.concatenate([[g_b], g_z])
        return (
            ll, w, S0, Pi, dH0, H0_0_pad, Lam0, M0_i, M_hosp,
            Zbar, A_z0_pad, D_z0, g_b, g_z, g_u, K_sc, g_sc, clipped,
        )

    st = _eval(beta_b, gam, u_vec)
    ll = st[0]
    eye_dim = np.eye(dim, dtype=np.float64)
    for _ in range(max_iter):
        g_raw = max(
            abs(st[12]),
            float(np.max(np.abs(st[13]))) if r > 0 else 0.0,
            float(np.max(np.abs(st[14]))) if use_u else 0.0,
        )
        if g_raw < 1e-9 and not st[17]:
            break
        K_sc, g_sc = st[15], st[16]
        k_diag_max = max(float(np.max(np.diag(K_sc))), 1.0)
        ridge = max(1e-10 * k_diag_max, 1e-12)
        try:
            step = np.linalg.solve(K_sc + ridge * eye_dim, g_sc)
        except np.linalg.LinAlgError:
            return None
        db = float(step[0])
        dg = step[1 : 1 + r] if r > 0 else np.zeros(0, dtype=np.float64)
        du = (tau * step[1 + r :]) if use_u else np.zeros(H, dtype=np.float64)
        dlp = db * x_b_i + (Q_z @ dg if r > 0 else 0.0) + (du[h_s] if use_u else 0.0)
        ml = float(np.max(np.abs(dlp)))
        if ml > 2.5:
            sc = 2.5 / ml
            db *= sc
            dg = dg * sc
            du = du * sc
        alpha_ls = 1.0
        accepted = False
        for _ls in range(15):
            cb, cg, cu = beta_b + alpha_ls * db, gam + alpha_ls * dg, u_vec + alpha_ls * du
            cand = _eval(cb, cg, cu)
            if np.isfinite(cand[0]) and cand[0] >= ll - 1e-12:
                beta_b, gam, u_vec, st, ll = cb, cg, cu, cand, cand[0]
                accepted = True
                break
            alpha_ls *= 0.5
        if not accepted:
            break
        if max(abs(alpha_ls * db), float(np.max(np.abs(alpha_ls * dg))) if r > 0 else 0.0, float(np.max(np.abs(alpha_ls * du))) if use_u else 0.0) < 1e-8:
            break

    g_raw = max(
        abs(st[12]),
        float(np.max(np.abs(st[13]))) if r > 0 else 0.0,
        float(np.max(np.abs(st[14]))) if use_u else 0.0,
    )
    lp_fin = beta_b * x_b_i + (Q_z @ gam if r > 0 else 0.0) + (u_vec[h_s] if use_u else 0.0)
    if st[17] or float(np.max(np.abs(lp_fin))) >= 18.0 or g_raw > 1e-4:
        return None

    # Exact score, profiled info, and hospital CR2 blocks at converged restricted null (U_nuis == 0!)
    w, S0, Pi, dH0, H0_0_pad, Lam0, M0_i, M_hosp, Zbar, A_z0_pad, D_z0, K_sc = (
        st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8], st[9], st[10], st[11], st[15]
    )
    K_sc_e, K_sc_U = np.linalg.eigh(K_sc)
    k_tol = 1e-12 * max(float(K_sc_e[-1]), 1e-300)
    k_inv_e = np.where(K_sc_e > k_tol, 1.0 / np.where(K_sc_e > k_tol, K_sc_e, 1.0), 0.0)
    K_sc_pinv = (K_sc_U * k_inv_e[None, :]) @ K_sc_U.T
    d_sc = np.concatenate([[1.0], np.ones(r, dtype=np.float64), np.full(H, tau, dtype=np.float64)]) if use_u else np.ones(1 + r, dtype=np.float64)
    K_nuis_pinv = (d_sc[:, None] * K_sc_pinv) * d_sc[None, :]

    xw_w = x_w * w
    S1_x = np.cumsum(xw_w[::-1])[::-1][first_ev_idx]
    xbar_m = S1_x / S0
    xbar_pad = np.concatenate(([0.0], xbar_m))
    xbar_i = xbar_pad[m_of_i]

    A0_pad = np.concatenate(([0.0], np.cumsum(xbar_m * dH0)))
    B0_pad = np.concatenate(([0.0], np.cumsum((xbar_m * xbar_m) * dH0)))
    A0_i, B0_i = A0_pad[m_of_i], B0_pad[m_of_i]

    U_w = np.zeros(q, dtype=np.float64)
    U_w[0] = float(np.dot(x_w, M0_i))
    I_ww = np.zeros((q, q), dtype=np.float64)
    I_ww[0, 0] = float(np.dot(Lam0, x_w * x_w) - np.dot(d_m, xbar_m * xbar_m))

    I_wu0 = np.bincount(h_s, weights=(Lam0 * x_w - w * A0_i), minlength=H).astype(np.float64)
    I_wb0 = float(np.dot(m_b_h, I_wu0))
    I_wz0 = x_w @ D_z0 if r > 0 else np.zeros(0, dtype=np.float64)

    u0_i = x_w * M0_i - d_s * xbar_i + w * A0_i
    h00_i = w * (H0_0_pad[m_of_i] * (x_w * x_w) - 2.0 * x_w * A0_i + B0_i)

    I_wn = np.zeros((q, dim), dtype=np.float64)
    I_wn[0, 0] = I_wb0
    if r > 0:
        I_wn[0, 1 : 1 + r] = I_wz0
    if use_u:
        I_wn[0, 1 + r :] = I_wu0

    U_h_w = np.zeros((H, q), dtype=np.float64)
    U_h_w[:, 0] = np.bincount(h_s, weights=u0_i, minlength=H)
    H_h_ww = np.zeros((H, q, q), dtype=np.float64)
    H_h_ww[:, 0, 0] = np.bincount(h_s, weights=h00_i, minlength=H)

    if q == 2:
        g2_m = g_m * g_m
        H0_1_pad = np.concatenate(([0.0], np.cumsum(g_m * dH0)))
        H0_2_pad = np.concatenate(([0.0], np.cumsum(g2_m * dH0)))
        Lam1 = w * H0_1_pad[m_of_i]
        Lam2 = w * H0_2_pad[m_of_i]
        M1_i = d_s * g_pad[m_of_i] - Lam1

        A1_pad = np.concatenate(([0.0], np.cumsum((g_m * xbar_m) * dH0)))
        A2_pad = np.concatenate(([0.0], np.cumsum((g2_m * xbar_m) * dH0)))
        B1_pad = np.concatenate(([0.0], np.cumsum((g_m * xbar_m * xbar_m) * dH0)))
        B2_pad = np.concatenate(([0.0], np.cumsum((g2_m * xbar_m * xbar_m) * dH0)))
        A1_i, A2_i = A1_pad[m_of_i], A2_pad[m_of_i]
        B1_i, B2_i = B1_pad[m_of_i], B2_pad[m_of_i]

        U_w[1] = float(np.dot(x_w, M1_i))
        I_ww[0, 1] = I_ww[1, 0] = float(np.dot(Lam1, x_w * x_w) - np.dot(d_m * g_m, xbar_m * xbar_m))
        I_ww[1, 1] = float(np.dot(Lam2, x_w * x_w) - np.dot(d_m * g2_m, xbar_m * xbar_m))

        I_wu1 = np.bincount(h_s, weights=(Lam1 * x_w - w * A1_i), minlength=H).astype(np.float64)
        I_wn[1, 0] = float(np.dot(m_b_h, I_wu1))
        if r > 0:
            A_z1_pad = np.vstack([np.zeros((1, r)), np.cumsum((g_m * dH0)[:, None] * Zbar, axis=0)])
            D_z1 = Lam1[:, None] * Q_z - w[:, None] * A_z1_pad[m_of_i]
            I_wn[1, 1 : 1 + r] = x_w @ D_z1
        if use_u:
            I_wn[1, 1 + r :] = I_wu1

        u1_i = x_w * M1_i - (d_s * g_pad[m_of_i]) * xbar_i + w * A1_i
        h01_i = w * (H0_1_pad[m_of_i] * (x_w * x_w) - 2.0 * x_w * A1_i + B1_i)
        h11_i = w * (H0_2_pad[m_of_i] * (x_w * x_w) - 2.0 * x_w * A2_i + B2_i)
        U_h_w[:, 1] = np.bincount(h_s, weights=u1_i, minlength=H)
        H_h_ww[:, 0, 1] = H_h_ww[:, 1, 0] = np.bincount(h_s, weights=h01_i, minlength=H)
        H_h_ww[:, 1, 1] = np.bincount(h_s, weights=h11_i, minlength=H)

    I_prof = I_ww - I_wn @ K_nuis_pinv @ I_wn.T
    I_prof = 0.5 * (I_prof + I_prof.T)
    eig_p = np.linalg.eigvalsh(I_prof)
    tr_p = float(np.trace(I_prof))
    if tr_p <= 1e-8 or float(np.min(eig_p)) <= 1e-10 * tr_p:
        return None
    beta_w = np.linalg.solve(I_prof, U_w)

    # Hospital nuisance Lin-Wei scores at converged restricted null
    Pi_pad = np.vstack([np.zeros((1, H), dtype=np.float64), Pi])
    A_pi_pad = np.vstack([np.zeros((1, H), dtype=np.float64), np.cumsum(dH0[:, None] * Pi, axis=0)])
    ev_hm = np.bincount(h_s * (M + 1) + m_of_i, weights=d_s, minlength=H * (M + 1)).reshape(H, M + 1)
    w_hm = np.bincount(h_s * (M + 1) + m_of_i, weights=w, minlength=H * (M + 1)).reshape(H, M + 1)
    U_h_u_cox = np.diag(M_hosp) - (ev_hm @ Pi_pad) + (w_hm @ A_pi_pad)
    U_h_b = U_h_u_cox @ m_b_h

    U_h_nuis = np.zeros((H, dim), dtype=np.float64)
    U_h_nuis[:, 0] = U_h_b
    if r > 0:
        Zbar_pad = np.vstack([np.zeros((1, r)), Zbar])
        ug_i = Q_z * M0_i[:, None] - Zbar_pad[m_of_i] * d_s[:, None] + w[:, None] * A_z0_pad[m_of_i]
        for k in range(r):
            U_h_nuis[:, 1 + k] = np.bincount(h_s, weights=ug_i[:, k], minlength=H)
    if use_u:
        U_h_nuis[:, 1 + r :] = U_h_u_cox - np.diag(u_vec / tau2_hat)

    U_h_prof = U_h_w - U_h_nuis @ (K_nuis_pinv @ I_wn.T)
    cr2 = _cr2_q_and_marginal_from_blocks(
        U_h_prof[None, :, :],
        H_h_ww[None, :, :, :],
        I_ww[None, :, :],
        I_prof[None, :, :],
        beta_w[None, :],
        np.array([True], dtype=bool),
        is_already_fit=False,
    )
    if not bool(cr2["ok"][0]):
        return None
    return {
        "U_prof": U_w,
        "I_prof": I_prof,
        "beta_w": beta_w,
        "beta_b": beta_b,
        "gamma": gam,
        "u": u_vec,
        "cr2": cr2,
    }


def _polish_mundlak_full_single(
    x_w: np.ndarray,
    m_b_h: np.ndarray,
    has_b: bool,
    Q_z: np.ndarray,
    h_s: np.ndarray,
    H: int,
    d_s: np.ndarray,
    km_info: dict[str, Any],
    tau2_hat: float,
    beta_w_init: np.ndarray,
    beta_b_init: float,
    gamma_init: np.ndarray,
    u_init: np.ndarray,
    q: int,
    max_iter: int = 10,
) -> dict[str, Any] | None:
    """Exact full joint penalized Breslow Newton polish for (beta_W, beta_B, gamma, u) with time-varying g(t)."""
    N = x_w.size
    r = Q_z.shape[1]
    M = int(km_info["M"])
    d_m = km_info["d_m"]
    first_ev_idx = km_info["first_ev_idx"]
    m_of_i = km_info["m_of_i"]
    g_m = km_info["g_m"]
    g_pad = km_info["g_pad"]

    use_u = tau2_hat > 0.0
    tau = math.sqrt(tau2_hat) if use_u else 0.0
    n_b = 1 if has_b else 0
    x_b_i = m_b_h[h_s] if has_b else np.zeros(N, dtype=np.float64)
    n_nuis = n_b + r + (H if use_u else 0)
    dim = q + n_nuis

    # Risk-set mask R[m, i] = (m_of_i[i] >= m + 1), shape (M, N)
    m_grid = np.arange(1, M + 1, dtype=np.int64)[:, None]
    R_mask_bool = m_of_i[None, :] >= m_grid
    R_mask = R_mask_bool.astype(np.float64)
    # Indicator matrix H_ind (N, H) for fast hospital contractions
    H_ind = np.zeros((N, H), dtype=np.float64)
    H_ind[np.arange(N), h_s] = 1.0

    bw = beta_w_init.copy()
    bb = float(beta_b_init) if has_b else 0.0
    gam = gamma_init.copy()
    u_vec = u_init.copy() if use_u else np.zeros(H, dtype=np.float64)
    ev_rows = np.flatnonzero(d_s > 0.5)
    ev_m_idx = m_of_i[ev_rows] - 1  # in 0..M-1

    def _eval_full(bw_c: np.ndarray, bb_c: float, gm_c: np.ndarray, uv_c: np.ndarray):
        eta0 = bw_c[0] * x_w
        if has_b:
            eta0 = eta0 + bb_c * x_b_i
        if r > 0:
            eta0 = eta0 + Q_z @ gm_c
        if use_u:
            eta0 = eta0 + uv_c[h_s]
        if q == 2:
            eta_mi = eta0[None, :] + (bw_c[1] * g_m)[:, None] * x_w[None, :]
            eta_ev = eta0[ev_rows] + bw_c[1] * g_m[ev_m_idx] * x_w[ev_rows]
        else:
            eta_mi = np.broadcast_to(eta0[None, :], (M, N))
            eta_ev = eta0[ev_rows]
        clipped = bool(np.any(np.abs(eta_mi[R_mask_bool]) >= 29.5))
        eta_clip = np.clip(eta_mi, -30.0, 30.0)
        W_mi = np.exp(eta_clip) * R_mask  # (M, N), 0 outside risk set
        S0 = np.maximum(np.sum(W_mi, axis=1), 1e-300)  # (M,)
        ll = float(np.sum(np.clip(eta_ev, -30.0, 30.0)) - np.dot(d_m, np.log(S0)))
        if use_u:
            ll -= (0.5 / tau2_hat) * float(np.dot(uv_c, uv_c))

        dH0 = d_m / S0  # (M,)
        # Weighted probabilities P_mi = W_mi / S0[:, None] (M, N) and exposure weights E_mi = dH0[:, None] * W_mi
        P_mi = W_mi / S0[:, None]
        E_mi = dH0[:, None] * W_mi  # sum_i E_mi[m, i] == d_m[m]

        # Covariate means at each event time m
        xbar = P_mi @ x_w  # (M,)
        # Within-hospital scores & info
        Lam0_i = np.sum(E_mi, axis=0)
        M0_i = d_s - Lam0_i
        g_w = np.zeros(q, dtype=np.float64)
        g_w[0] = float(np.dot(x_w, M0_i))
        I_ww = np.zeros((q, q), dtype=np.float64)
        I_ww[0, 0] = float(np.dot(Lam0_i, x_w * x_w) - np.dot(d_m, xbar * xbar))

        if q == 2:
            E1_mi = g_m[:, None] * E_mi
            E2_mi = (g_m * g_m)[:, None] * E_mi
            Lam1_i = np.sum(E1_mi, axis=0)
            Lam2_i = np.sum(E2_mi, axis=0)
            M1_i = d_s * g_pad[m_of_i] - Lam1_i
            g_w[1] = float(np.dot(x_w, M1_i))
            I_ww[0, 1] = I_ww[1, 0] = float(np.dot(Lam1_i, x_w * x_w) - np.dot(d_m * g_m, xbar * xbar))
            I_ww[1, 1] = float(np.dot(Lam2_i, x_w * x_w) - np.dot(d_m * g_m * g_m, xbar * xbar))
        else:
            E1_mi = None
            E2_mi = None
            Lam1_i = None
            M1_i = None

        # Hospital shares Pi (M, H) and I_uu (H, H)
        Pi = P_mi @ H_ind  # (M, H)
        M_hosp = M0_i @ H_ind
        Lam_hosp = Lam0_i @ H_ind
        I_uu = np.diag(Lam_hosp) - (Pi.T * d_m[None, :]) @ Pi
        I_uu = 0.5 * (I_uu + I_uu.T)

        # Cross-info I_wu0 = sum_m d_m (sum_{i in h} P_mi x_w - Pi_{m,h} xbar_m)
        I_wu0 = (Lam0_i * x_w) @ H_ind - (d_m * xbar) @ Pi
        if q == 2:
            I_wu1 = (Lam1_i * x_w) @ H_ind - (d_m * g_m * xbar) @ Pi
        else:
            I_wu1 = None

        if r > 0:
            Zbar = P_mi @ Q_z  # (M, r)
            g_z = M0_i @ Q_z
            I_zz = (Q_z.T * Lam0_i[None, :]) @ Q_z - (Zbar.T * d_m[None, :]) @ Zbar
            I_zz = 0.5 * (I_zz + I_zz.T)
            I_uz = (H_ind.T * Lam0_i[None, :]) @ Q_z - (Pi.T * d_m[None, :]) @ Zbar
            I_wz0 = (Lam0_i * x_w) @ Q_z - (d_m * xbar) @ Zbar
            I_wz1 = ((Lam1_i * x_w) @ Q_z - (d_m * g_m * xbar) @ Zbar) if q == 2 else None
        else:
            Zbar = np.zeros((M, 0), dtype=np.float64)
            g_z = np.zeros(0, dtype=np.float64)
            I_zz = np.zeros((0, 0), dtype=np.float64)
            I_uz = np.zeros((H, 0), dtype=np.float64)
            I_wz0 = np.zeros(0, dtype=np.float64)
            I_wz1 = np.zeros(0, dtype=np.float64)

        # Assemble scaled Hessian K_sc and gradient g_sc
        K_sc = np.zeros((dim, dim), dtype=np.float64)
        g_sc = np.zeros(dim, dtype=np.float64)
        K_sc[:q, :q] = I_ww
        g_sc[:q] = g_w

        off = q
        if has_b:
            g_b = float(np.dot(m_b_h, M_hosp))
            I_bu = I_uu @ m_b_h
            I_bb = float(np.dot(m_b_h, I_bu))
            K_sc[off, off] = I_bb
            g_sc[off] = g_b
            K_sc[0, off] = K_sc[off, 0] = float(np.dot(m_b_h, I_wu0))
            if q == 2:
                K_sc[1, off] = K_sc[off, 1] = float(np.dot(m_b_h, I_wu1))
            if r > 0:
                I_bz = I_uz.T @ m_b_h
                K_sc[off, off + 1 : off + 1 + r] = I_bz
                K_sc[off + 1 : off + 1 + r, off] = I_bz
            if use_u:
                K_sc[off, off + 1 + r :] = tau * I_bu
                K_sc[off + 1 + r :, off] = tau * I_bu
            off += 1
        if r > 0:
            g_sc[off : off + r] = g_z
            K_sc[off : off + r, off : off + r] = I_zz
            K_sc[0, off : off + r] = K_sc[off : off + r, 0] = I_wz0
            if q == 2:
                K_sc[1, off : off + r] = K_sc[off : off + r, 1] = I_wz1
            if use_u:
                K_sc[off : off + r, off + r :] = tau * I_uz.T
                K_sc[off + r :, off : off + r] = tau * I_uz
            off += r
        if use_u:
            g_u = M_hosp - uv_c / tau2_hat
            g_sc[off:] = tau * g_u
            K_sc[off:, off:] = tau2_hat * I_uu + np.eye(H, dtype=np.float64)
            K_sc[0, off:] = K_sc[off:, 0] = tau * I_wu0
            if q == 2:
                K_sc[1, off:] = K_sc[off:, 1] = tau * I_wu1
        else:
            g_u = np.zeros(0, dtype=np.float64)

        K_sc = 0.5 * (K_sc + K_sc.T)
        g_raw = max(
            float(np.max(np.abs(g_w))),
            abs(float(g_sc[q])) if has_b else 0.0,
            float(np.max(np.abs(g_z))) if r > 0 else 0.0,
            float(np.max(np.abs(g_u))) if use_u else 0.0,
        )
        return (
            ll, clipped, g_raw, K_sc, g_sc, I_ww, E_mi, E1_mi, E2_mi,
            xbar, Pi, Zbar, M0_i, M1_i, M_hosp, eta_mi,
        )

    st = _eval_full(bw, bb, gam, u_vec)
    ll = st[0]
    converged_b = (st[2] < 1e-8 and not st[1])
    last_step_max = 0.0
    for _ in range(max_iter):
        if st[2] < 1e-8 and not st[1]:
            converged_b = True
            break
        K_sc, g_sc = st[3], st[4]
        ek = np.linalg.eigvalsh(K_sc)
        ridge = max(1e-10 * max(float(np.max(ek)), 1.0), 1e-12)
        try:
            step = np.linalg.solve(K_sc + ridge * np.eye(dim, dtype=np.float64), g_sc)
        except np.linalg.LinAlgError:
            return None
        dbw = step[:q]
        off = q
        dbb = float(step[off]) if has_b else 0.0
        off += n_b
        dgm = step[off : off + r] if r > 0 else np.zeros(0, dtype=np.float64)
        off += r
        duv = (tau * step[off:]) if use_u else np.zeros(H, dtype=np.float64)

        dlp0 = dbw[0] * x_w + (dbb * x_b_i if has_b else 0.0) + (Q_z @ dgm if r > 0 else 0.0) + (duv[h_s] if use_u else 0.0)
        if q == 2:
            dlp_mi = dlp0[None, :] + (dbw[1] * g_m)[:, None] * x_w[None, :]
            ml = float(np.max(np.abs(dlp_mi[R_mask_bool])))
        else:
            ml = float(np.max(np.abs(dlp0[m_of_i > 0])))
        if ml > 2.5:
            sc = 2.5 / ml
            dbw = dbw * sc
            dbb *= sc
            dgm = dgm * sc
            duv = duv * sc

        alpha_ls = 1.0
        accepted = False
        for _ls in range(15):
            cbw, cbb, cgm, cuv = bw + alpha_ls * dbw, bb + alpha_ls * dbb, gam + alpha_ls * dgm, u_vec + alpha_ls * duv
            cand = _eval_full(cbw, cbb, cgm, cuv)
            if np.isfinite(cand[0]) and cand[0] >= ll - 1e-12:
                bw, bb, gam, u_vec, st, ll = cbw, cbb, cgm, cuv, cand, cand[0]
                accepted = True
                break
            alpha_ls *= 0.5
        if not accepted:
            break
        last_step_max = max(float(np.max(np.abs(alpha_ls * dbw))), abs(alpha_ls * dbb), float(np.max(np.abs(alpha_ls * dgm))) if r > 0 else 0.0, float(np.max(np.abs(alpha_ls * duv))) if use_u else 0.0)
        if last_step_max < 1e-8:
            converged_b = True
            break

    if st[1] or float(np.max(np.abs(st[15][R_mask_bool]))) >= 18.0 or st[2] > 1e-4 or ((not converged_b) and last_step_max > 0.05):
        return None

    K_sc, I_ww, E_mi, E1_mi, E2_mi, xbar, Pi, Zbar, M0_i, M1_i, M_hosp = (
        st[3], st[5], st[6], st[7], st[8], st[9], st[10], st[11], st[12], st[13], st[14]
    )

    # Unscale K_full and compute exact profiled information I_prof
    d_sc = np.ones(dim, dtype=np.float64)
    if use_u:
        d_sc[q + n_b + r :] = tau
    if n_nuis > 0:
        K_nn_sc = K_sc[q:, q:]
        K_nn_sc_pinv = np.linalg.pinv(K_nn_sc, rcond=1e-12, hermitian=True)
        d_n = d_sc[q:]
        K_nn_pinv = (d_n[:, None] * K_nn_sc_pinv) * d_n[None, :]
        I_wn = K_sc[:q, q:] / d_n[None, :]
        I_prof = I_ww - I_wn @ K_nn_pinv @ I_wn.T
    else:
        K_nn_pinv = np.zeros((0, 0), dtype=np.float64)
        I_wn = np.zeros((q, 0), dtype=np.float64)
        I_prof = I_ww.copy()
    I_prof = 0.5 * (I_prof + I_prof.T)
    eig_p = np.linalg.eigvalsh(I_prof)
    tr_p = float(np.trace(I_prof))
    if tr_p <= 1e-8 or float(np.min(eig_p)) <= 1e-10 * tr_p:
        return None

    # Exact time-varying Lin-Wei patient residuals and hospital 2x2 info blocks at converged MLE
    dx_mi = x_w[None, :] - xbar[:, None]  # (M, N)
    xbar_pad = np.concatenate(([0.0], xbar))
    u0_i = d_s * (x_w - xbar_pad[m_of_i]) - np.sum(E_mi * dx_mi, axis=0)
    h00_i = np.sum(E_mi * (dx_mi * dx_mi), axis=0)

    U_h_w = np.zeros((H, q), dtype=np.float64)
    U_h_w[:, 0] = u0_i @ H_ind
    H_h_ww = np.zeros((H, q, q), dtype=np.float64)
    H_h_ww[:, 0, 0] = h00_i @ H_ind
    if q == 2:
        u1_i = (d_s * g_pad[m_of_i]) * (x_w - xbar_pad[m_of_i]) - np.sum(E1_mi * dx_mi, axis=0)
        h01_i = np.sum(E1_mi * (dx_mi * dx_mi), axis=0)
        h11_i = np.sum(E2_mi * (dx_mi * dx_mi), axis=0)
        U_h_w[:, 1] = u1_i @ H_ind
        H_h_ww[:, 0, 1] = H_h_ww[:, 1, 0] = h01_i @ H_ind
        H_h_ww[:, 1, 1] = h11_i @ H_ind

    if n_nuis > 0:
        # Hospital nuisance Lin-Wei scores at converged full MLE
        # For u_{h'}: sum_{i in h} [ I(h=h') M0_i - d_i Pi_{m(i), h'} + sum_m E_mi[m, i] Pi_{m, h'} ]
        Pi_pad = np.vstack([np.zeros((1, H), dtype=np.float64), Pi])
        ev_hm = np.bincount(h_s * (M + 1) + m_of_i, weights=d_s, minlength=H * (M + 1)).reshape(H, M + 1)
        E_mh_tot = E_mi @ H_ind  # (M, H)
        U_h_u_cox = np.diag(M_hosp) - (ev_hm @ Pi_pad) + (E_mh_tot.T @ Pi)

        U_h_nuis = np.zeros((H, n_nuis), dtype=np.float64)
        off = 0
        if has_b:
            U_h_nuis[:, off] = U_h_u_cox @ m_b_h
            off += 1
        if r > 0:
            Zbar_pad = np.vstack([np.zeros((1, r), dtype=np.float64), Zbar])
            u_z_i = Q_z * M0_i[:, None] - Zbar_pad[m_of_i] * d_s[:, None] + (E_mi.T @ Zbar)
            U_h_nuis[:, off : off + r] = H_ind.T @ u_z_i
            off += r
        if use_u:
            U_h_nuis[:, off:] = U_h_u_cox - np.diag(u_vec / tau2_hat)

        U_h_fit = U_h_w - U_h_nuis @ (K_nn_pinv @ I_wn.T)
    else:
        U_h_fit = U_h_w

    cr2 = _cr2_q_and_marginal_from_blocks(
        U_h_fit[None, :, :],
        H_h_ww[None, :, :, :],
        I_ww[None, :, :],
        I_prof[None, :, :],
        bw[None, :],
        np.array([True], dtype=bool),
        is_already_fit=True,
    )
    if not bool(cr2["ok"][0]):
        return None
    return {
        "U_prof": I_prof @ bw,
        "I_prof": I_prof,
        "beta_w": bw,
        "cr2": cr2,
    }


def _neutralized_mundlak_dict(
    G: int,
    N: int,
    n_events: int,
    n_clusters: int,
    n_multi_clusters: int,
    valid_row: np.ndarray,
    gamma_scale_f: float,
    sf_out: np.ndarray | None,
    *,
    q: int,
    crossing_active: bool,
    insufficient_events: bool,
    null_cox_gamma: np.ndarray,
    null_cox_converged: bool,
    frailty_tau2: float = 0.0,
    frailty_u: np.ndarray | None = None,
    frailty_laplace_ll: float = math.nan,
    frailty_laplace_ll0: float = math.nan,
    g_basis: np.ndarray | None = None,
    event_times: np.ndarray | None = None,
    include_matrix_eb_info: bool = False,
    donor_evidence: DonorEvidence | None = None,
    donor_evidence_crossing: DonorEvidence | None = None,
) -> dict[str, object]:
    z1 = np.where(valid_row, 0.0, np.nan)
    one1 = np.where(valid_row, 1.0, np.nan)
    se1 = np.full(G, np.nan, dtype=np.float64)
    v_nan = np.full((G, q, q), np.nan, dtype=np.float64)
    out: dict[str, object] = {
        "log_hr": z1.copy(),
        "hazard_ratio": one1.copy(),
        "log_hr_sd": z1.copy(),
        "hazard_ratio_sd": one1.copy(),
        "se_comp": se1.copy(),
        "se_total": se1.copy(),
        "se_model": se1.copy(),
        "t_stat": z1.copy(),
        "df_eff": one1.copy(),
        "df_ph": one1.copy(),
        "p_ph": one1.copy(),
        "q_ph": one1.copy(),
        "p_spa_ph": one1.copy(),
        "q_spa_ph": one1.copy(),
        "p_el_spa_ph": one1.copy(),
        "q_el_spa_ph": one1.copy(),
        "p_el_spa": one1.copy(),
        "q_el_spa": one1.copy(),
        "log_hr_cross": z1.copy(),
        "log_hr_cross_sd": z1.copy(),
        "se_cross": se1.copy(),
        "se_cross_model": se1.copy(),
        "t_stat_cross": z1.copy(),
        "df_cross": one1.copy(),
        "p_cross": one1.copy(),
        "q_cross": one1.copy(),
        "f_stat_2df": z1.copy(),
        "df1_2df": float(q),
        "df2_2df": one1.copy(),
        "eta_raw": one1.copy(),
        "eta_post": one1.copy(),
        "p_2df": one1.copy(),
        "q_2df": one1.copy(),
        "p_comp": one1.copy(),
        "q_comp": one1.copy(),
        "p_scale": one1.copy(),
        "q_scale": one1.copy(),
        "gamma_scale": gamma_scale_f,
        "gamma_star": z1.copy(),
        "testable": np.zeros(G, dtype=bool),
        "score_u": z1.copy(),
        "info_prof": z1.copy(),
        "beta_w_std": np.zeros((G, q), dtype=np.float64),
        "score_u_prof": np.zeros((G, q), dtype=np.float64),
        "info_prof_mat": np.zeros((G, q, q), dtype=np.float64),
        "V_cr2_std": v_nan.copy(),
        "V_model_std": v_nan.copy(),
        "V_post_std": v_nan.copy(),
        "n_samples": int(N),
        "n_events": int(n_events),
        "n_clusters": int(n_clusters),
        "n_active_clusters": int(n_clusters),
        "n_multi_patient_clusters": int(n_multi_clusters),
        "n_strata": 1,
        "crossing_active": bool(crossing_active),
        "g_basis": np.zeros(0, dtype=np.float64) if g_basis is None else g_basis,
        "event_times": np.zeros(0, dtype=np.float64) if event_times is None else event_times,
        "frailty_tau2": float(frailty_tau2),
        "frailty_u": np.zeros(n_clusters, dtype=np.float64) if frailty_u is None else frailty_u,
        "frailty_laplace_ll": float(frailty_laplace_ll),
        "frailty_laplace_ll0": float(frailty_laplace_ll0),
        "frailty_tempered": False,
        "insufficient_events": bool(insufficient_events),
        "null_cox_gamma": null_cox_gamma,
        "null_cox_converged": bool(null_cox_converged),
        "eb_ran": False,
        "eb_d0": float("inf"),
        "eb_prior_ratio": 1.0,
        "n_polished_null": 0,
        "n_polished_full": 0,
        "size_factors": sf_out,
        "donor_evidence": donor_evidence,
        "donor_evidence_crossing": donor_evidence_crossing,
    }
    if include_matrix_eb_info:
        out["matrix_eb_info"] = None
    return out


def run_survival_mundlak_frailty_cr2(
    expression_or_counts: Any,
    time: Any,
    event: Any,
    *,
    clusters: Any,
    covariates: np.ndarray | None = None,
    feature_ids: Any | None = None,
    is_counts: bool = True,
    size_factors: np.ndarray | None = None,
    norm_method: str = "unbiased",
    c_huber: float = 1.8,
    gamma_scale: float = 0.0,
    eb_small_n_threshold: float = 30.0,
    eb_mode: str = "matrix_eb",
    crossing_hazards: bool = True,
    tau2_fixed: float | None = None,
    tau2_max: float = 4.0,
    decompose_covariates: bool = True,
    polish: bool | str = True,
    min_events: int = 10,
    min_crossing_events: int = 20,
    return_donor_evidence: bool = True,
    backend: str = "native",
    n_threads: int = 0,
) -> dict[str, object]:
    """QuickMAFFS v3.0 Mundlak Within-Between Penalized Laplace Hospital-Frailty Cox + 2-df Crossing-Hazard CR2.

    Zero-SciPy pure-NumPy/BLAS implementation of Method Receipt 04:
      1. Fits the shared-baseline penalized Laplace hospital-frailty null model ONCE in
         O(N r_z + M H^2 + H^3), selecting tau^2 in [0, tau2_max] via the exact
         constant-matched Laplace marginal profile likelihood (strictly continuous at tau^2 = 0).
      2. Applies pre-Winsorization Mundlak within-hospital centering (exact algebraic
         invariance to arbitrary additive hospital offsets) alongside between-hospital
         means, plus the d_m-orthogonal left-continuous Kaplan-Meier crossing-hazard
         time basis g_m (invariant to arbitrary monotone time-scale transformations).
      3. Evaluates every feature in strict O(N + H^2) per gene via cached null clinical
         risk-set algebra, exact Fubini hospital cross-information, rank-1 bordered
         between-hospital profiling, optional restricted-null / full Breslow Newton polish,
         and Pustejovsky-Tipton 2-df HTZ cluster-CR2 + Inverse-Wishart `matrix_eb_cr2`.
      4. Emits per-hospital `DonorEvidence` (and `SPA-CR2` tail p-values) so any gene
         can generate a verified Layer 2 `FeatureMathReceipt`.

    Notes
    -----
    - `clusters` must contain at least 2 unique hospitals/sites (e.g., single-TSS cohorts such as
      TCGA-LAML with `H = 1` raise `ValueError`; use `run_survival_cr2(..., clusters=None)` for
      single-site cohorts).
    - With `crossing_hazards=True` (`q = 2`), the 2-df HTZ F-test requires `eta > 1.0` and a
      full-rank 2x2 cluster variance matrix; in very small-`H` or single-hospital-dominated cohorts
      (e.g., TCGA-ACC OS), all features may collapse to untestable, emitting a `UserWarning`
      recommending `crossing_hazards=False` for 1-df proportional-hazards CR2 inference.
    - Untestable features surface `NaN` for `se_comp`, `se_total`, `se_model`, `se_cross`,
      `se_cross_model`, `V_cr2_std`, `V_model_std`, and `V_post_std` (never finite `1e6`/`1e12`
      sentinels).
    """
    if not isinstance(is_counts, (bool, np.bool_)):
        raise TypeError(f"is_counts must be a bool, got {type(is_counts).__name__}.")
    is_counts = bool(is_counts)
    if not isinstance(crossing_hazards, (bool, np.bool_)):
        raise TypeError(f"crossing_hazards must be a bool, got {type(crossing_hazards).__name__}.")
    crossing_req = bool(crossing_hazards)
    if not isinstance(decompose_covariates, (bool, np.bool_)):
        raise TypeError(f"decompose_covariates must be a bool, got {type(decompose_covariates).__name__}.")
    decompose_cov_b = bool(decompose_covariates)
    if isinstance(polish, (bool, np.bool_)):
        polish_mode = 1 if bool(polish) else 0
    elif polish == "all":
        polish_mode = 2
    else:
        raise ValueError(f"polish must be True, False, or 'all', got {polish!r}.")
    if not isinstance(return_donor_evidence, (bool, np.bool_)):
        raise TypeError(f"return_donor_evidence must be a bool, got {type(return_donor_evidence).__name__}.")
    emit_ev = bool(return_donor_evidence)
    if eb_mode not in ("matrix_eb", "upward_safe", "two_sided", "none"):
        raise ValueError(
            f"eb_mode must be 'matrix_eb', 'upward_safe', 'two_sided', or 'none', got {eb_mode!r}."
        )
    if isinstance(c_huber, (bool, np.bool_)) or np.isnan(float(c_huber)) or float(c_huber) <= 0.0:
        raise ValueError(f"c_huber must be > 0 (or +inf), got {c_huber!r}.")
    c_huber_f = float(c_huber)
    if isinstance(gamma_scale, (bool, np.bool_)) or np.isnan(float(gamma_scale)) or float(gamma_scale) < 0.0:
        raise ValueError(f"gamma_scale must be >= 0, got {gamma_scale!r}.")
    gamma_scale_f = float(gamma_scale)
    if isinstance(eb_small_n_threshold, (bool, np.bool_)) or np.isnan(float(eb_small_n_threshold)):
        raise ValueError(f"eb_small_n_threshold must be finite or +inf, got {eb_small_n_threshold!r}.")
    eb_thresh_f = float(eb_small_n_threshold)
    if isinstance(tau2_max, (bool, np.bool_)) or not math.isfinite(float(tau2_max)) or float(tau2_max) < 0.0:
        raise ValueError(f"tau2_max must be a finite float >= 0, got {tau2_max!r}.")
    tau2_max_f = float(tau2_max)
    tau2_fix_f: float | None = None
    if tau2_fixed is not None:
        if isinstance(tau2_fixed, (bool, np.bool_)) or not math.isfinite(float(tau2_fixed)) or float(tau2_fixed) < 0.0:
            raise ValueError(f"tau2_fixed must be a finite float >= 0, got {tau2_fixed!r}.")
        tau2_fix_f = float(tau2_fixed)
    if isinstance(min_events, (bool, np.bool_)) or not isinstance(min_events, (int, np.integer)) or int(min_events) < 1:
        raise ValueError(f"min_events must be an integer >= 1, got {min_events!r}.")
    min_events_i = int(min_events)
    if isinstance(min_crossing_events, (bool, np.bool_)) or not isinstance(min_crossing_events, (int, np.integer)) or int(min_crossing_events) < 2:
        raise ValueError(f"min_crossing_events must be an integer >= 2, got {min_crossing_events!r}.")
    min_cross_i = int(min_crossing_events)
    if backend not in ("native", "python"):
        raise ValueError(f"backend must be 'native' or 'python', got {backend!r}.")
    if isinstance(n_threads, (bool, np.bool_)) or not isinstance(n_threads, (int, np.integer)) or int(n_threads) < 0:
        raise ValueError(f"n_threads must be a non-negative integer, got {n_threads!r}.")
    n_threads_i = int(n_threads)
    use_native = (backend == "native") and has_survival_native()

    Y = np.asarray(expression_or_counts, dtype=np.float64)
    if Y.ndim != 2 or Y.shape[1] < 2:
        raise ValueError(f"expression_or_counts must be a 2-D (G, N) array with N >= 2, got shape {Y.shape}.")
    G, N = Y.shape

    if feature_ids is not None:
        fids = tuple(str(x) for x in feature_ids)
        if len(fids) != G:
            raise ValueError(f"len(feature_ids) ({len(fids)}) must match G={G}.")
    else:
        fids = tuple(f"feature_{g}" for g in range(G))

    t_in = np.asarray(time, dtype=np.float64).reshape(-1)
    if t_in.shape != (N,) or not np.all(np.isfinite(t_in)) or np.any(t_in < 0.0):
        raise ValueError(f"time must be finite, non-negative, and length N={N}.")

    ev_raw = np.asarray(event).reshape(-1)
    if ev_raw.shape != (N,):
        raise ValueError(f"event length ({ev_raw.shape[0]}) must match N={N}.")
    if ev_raw.dtype == np.bool_:
        d_in = ev_raw.astype(np.float64)
    else:
        d_in = np.asarray(ev_raw, dtype=np.float64)
        if not np.all(np.isfinite(d_in)) or not np.all((d_in == 0.0) | (d_in == 1.0)):
            raise ValueError("event must be binary {0, 1} or boolean with no missing values.")

    if clusters is None:
        raise ValueError("run_survival_mundlak_frailty_cr2 requires clusters (hospital/site IDs).")
    cl_levels, cl_codes_in = factor_ids(clusters, "clusters")
    if len(cl_codes_in) != N:
        raise ValueError(f"clusters length ({len(cl_codes_in)}) must match N={N}.")
    H = len(cl_levels)
    if H < 2:
        raise ValueError("clusters must contain at least 2 unique hospitals/clusters (got H < 2).")

    if covariates is not None:
        Z_in = np.asarray(covariates, dtype=np.float64)
        if Z_in.ndim == 1:
            Z_in = Z_in.reshape(-1, 1)
        elif Z_in.ndim != 2:
            raise ValueError(f"covariates must be 1-D or 2-D, got shape {Z_in.shape}.")
        if Z_in.shape[0] != N or not np.all(np.isfinite(Z_in)):
            raise ValueError(f"covariates must be finite with N={N} rows.")
    else:
        Z_in = None

    sf_out: np.ndarray | None = None
    if is_counts:
        nm = normalize_norm_method(norm_method)
        invalid_row = ~np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
        valid_row = ~invalid_row
        if size_factors is not None:
            sf = np.asarray(size_factors, dtype=np.float64).reshape(-1)
            if sf.shape != (N,) or not np.all(np.isfinite(sf)) or np.any(sf <= 0.0):
                raise ValueError(f"size_factors must be finite, strictly positive, and length N={N}.")
        elif np.any(valid_row):
            Yv = Y[valid_row]
            if nm == "mor":
                sf = median_of_ratios_size_factors(Yv)
            elif nm == "library_size":
                sf = library_size_factors(Yv)
            else:
                sf = dispersion_unbiased_size_factors(Yv)
        else:
            sf = np.ones(N, dtype=np.float64)
        log_sf = np.log(sf)
        sf_c = np.exp(log_sf - float(np.mean(log_sf)))
        sf_out = sf_c
        E_all = np.zeros((G, N), dtype=np.float64)
        if np.any(valid_row):
            E_all[valid_row] = np.log2(np.maximum(Y[valid_row], 0.0) / sf_c[None, :] + 1.0)
    else:
        invalid_row = ~np.all(np.isfinite(Y), axis=1)
        valid_row = ~invalid_row
        E_all = np.where(valid_row[:, None], Y, 0.0)

    n_events = int(np.sum(d_in > 0.5))
    n_h = np.bincount(cl_codes_in, minlength=H).astype(np.float64)
    n_multi_h = int(np.sum(n_h >= 2.0))

    if n_events < min_events_i or n_multi_h < 2 or G == 0:
        return _neutralized_mundlak_dict(
            G, N, n_events, H, n_multi_h, valid_row, gamma_scale_f, sf_out,
            q=1,
            crossing_active=False,
            insufficient_events=(n_events < min_events_i),
            null_cox_gamma=np.zeros(0, dtype=np.float64),
            null_cox_converged=True,
            include_matrix_eb_info=(eb_mode == "matrix_eb"),
        )

    # Sort patients by ascending follow-up time (stable mergesort)
    ord_t = np.argsort(t_in, kind="mergesort")
    t_s = t_in[ord_t]
    d_s = d_in[ord_t]
    h_s = cl_codes_in[ord_t]

    km_info = _compute_km_crossing_basis(t_s, d_s)
    crossing_active = crossing_req and (n_events >= min_cross_i) and bool(km_info["crossing_ok"])
    q = 2 if crossing_active else 1

    Q_z, r_cov = _orthonormalize_mundlak_covariates(
        Z_in[ord_t] if Z_in is not None else None, h_s, H, decompose=decompose_cov_b
    )

    null_fit = _fit_null_cox_laplace_frailty(
        t_s, d_s, Q_z, h_s, H, km_info,
        tau2_fixed=tau2_fix_f,
        tau2_max=tau2_max_f,
    )
    if not null_fit["converged"]:
        warnings.warn(
            "Null Laplace frailty Cox model failed to converge (possible covariate separation). "
            "Neutralizing survival inference (p=1.0, testable=False).",
            UserWarning,
            stacklevel=2,
        )
        return _neutralized_mundlak_dict(
            G, N, n_events, H, n_multi_h, valid_row, gamma_scale_f, sf_out,
            q=q,
            crossing_active=crossing_active,
            insufficient_events=False,
            null_cox_gamma=null_fit["gamma"],
            null_cox_converged=False,
            frailty_tau2=null_fit["tau2"],
            frailty_u=null_fit["u"],
            frailty_laplace_ll=null_fit["ll_lap"],
            frailty_laplace_ll0=null_fit["ll_lap0"],
            g_basis=km_info["g_m"],
            event_times=km_info["ev_times"],
            include_matrix_eb_info=(eb_mode == "matrix_eb"),
        )

    # Precomputed null arrays for O(N + H^2) per-gene engine
    tau2_hat = float(null_fit["tau2"])
    use_u = tau2_hat > 0.0
    w = null_fit["w"]
    S0 = null_fit["S0"]
    dH0 = null_fit["dH0"]
    H0_0_pad = null_fit["H0_0_pad"]
    H0_1_pad = null_fit["H0_1_pad"]
    H0_2_pad = null_fit["H0_2_pad"]
    Lam0 = null_fit["Lam0"]
    Lam1 = null_fit["Lam1"]
    Lam2 = null_fit["Lam2"]
    M0_i = null_fit["M0_i"]
    M1_i = null_fit["M1_i"]
    D_z0 = null_fit["D_z0"]
    D_z1 = null_fit["D_z1"]
    I_uu = null_fit["I_uu"]
    M_hosp0 = null_fit["M_hosp"]
    K_base_pinv = null_fit["K_base_pinv"]
    C_base_from_m = null_fit["C_base_from_m"]  # (dim0, H)
    U_hosp_base = null_fit["U_hosp_base"]  # (H, dim0)
    U_hosp_u_cox = null_fit["U_hosp_u_cox"]  # (H, H)
    dim0 = K_base_pinv.shape[0]

    first_ev_idx = km_info["first_ev_idx"]
    m_of_i = km_info["m_of_i"]
    d_m = km_info["d_m"]
    g_m = km_info["g_m"]
    g2_m = g_m * g_m
    g_pad = km_info["g_pad"]
    d_g_i = d_s * g_pad[m_of_i]
    dH0_g1 = g_m * dH0
    dH0_g2 = g2_m * dH0
    dm_g1 = d_m * g_m
    dm_g2 = d_m * g2_m

    # Fast stacked BLAS hospital reductions when H <= 256, O(N) reduceat otherwise
    W_mh = null_fit["W_mh"]  # (M, H)
    D_mh = null_fit["D_mh"]  # (M, H)
    if H <= 256:
        H_ind: np.ndarray | None = np.zeros((N, H), dtype=np.float64)
        H_ind[np.arange(N), h_s] = 1.0
        if q == 2:
            H_lin: np.ndarray | None = np.ascontiguousarray(
                np.hstack([H_ind * M0_i[:, None], H_ind * M1_i[:, None], H_ind * Lam0[:, None], H_ind * Lam1[:, None]])
            )
            H_quad: np.ndarray | None = np.ascontiguousarray(
                np.hstack([H_ind * Lam0[:, None], H_ind * Lam1[:, None], H_ind * Lam2[:, None]])
            )
        else:
            H_lin = np.ascontiguousarray(np.hstack([H_ind * M0_i[:, None], H_ind * Lam0[:, None]]))
            H_quad = np.ascontiguousarray(H_ind * Lam0[:, None])
        h_order: np.ndarray | None = None
        h_starts: np.ndarray | None = None
    else:
        H_ind = None
        H_lin = None
        H_quad = None
        h_order = np.argsort(h_s, kind="mergesort")
        h_starts = np.r_[0, np.flatnonzero(np.diff(h_s[h_order])) + 1]

    # Pre-order E_all once when memory budget permits
    E_ord_all = np.ascontiguousarray(E_all[:, ord_t]) if (G * N <= 40_000_000) else None
    if h_order is not None:
        m_of_i_hord = m_of_i[h_order]
        M0_hord = M0_i[h_order]
        M1_hord = M1_i[h_order]
        Lam0_hord = Lam0[h_order]
        Lam1_hord = Lam1[h_order]
        Lam2_hord = Lam2[h_order]
        w_hord = w[h_order]
        d_s_hord = d_s[h_order]
        d_g_hord = d_g_i[h_order]
    else:
        m_of_i_hord = M0_hord = M1_hord = Lam0_hord = Lam1_hord = Lam2_hord = w_hord = d_s_hord = d_g_hord = None

    # Output accumulators
    feat_scale_all = np.zeros(G, dtype=np.float64)
    beta_w_std = np.zeros((G, q), dtype=np.float64)
    score_u_prof = np.zeros((G, q), dtype=np.float64)
    info_prof_mat = np.zeros((G, q, q), dtype=np.float64)
    V_cr2_std = np.broadcast_to(1e12 * np.eye(q, dtype=np.float64), (G, q, q)).copy()
    V_model_std = np.broadcast_to(1e12 * np.eye(q, dtype=np.float64), (G, q, q)).copy()
    eta_raw_all = np.ones(G, dtype=np.float64)
    df_marg_all = np.ones((G, q), dtype=np.float64)
    testable = np.zeros(G, dtype=bool)

    collect_meb = (
        (eb_mode == "matrix_eb") and (eb_thresh_f > 0.0) and (H >= 3) and (G * H * q <= _SURVIVAL_MEB_MAX_ELEMENTS)
    )
    cluster_scores_meb: np.ndarray | None = np.zeros((G, H, q), dtype=np.float64) if collect_meb else None
    store_ev = (G * H <= _SURVIVAL_EVIDENCE_MAX_ELEMENTS)
    orth_ph_soa: np.ndarray | None = np.zeros((H, G), dtype=np.float64) if store_ev else None
    prec_ph_soa: np.ndarray | None = np.zeros((H, G), dtype=np.float64) if store_ev else None
    e_h_ph_soa: np.ndarray | None = np.zeros((H, G), dtype=np.float64) if store_ev else None
    orth_cr_soa: np.ndarray | None = np.zeros((H, G), dtype=np.float64) if (emit_ev and store_ev and q == 2) else None
    prec_cr_soa: np.ndarray | None = np.zeros((H, G), dtype=np.float64) if (emit_ev and store_ev and q == 2) else None
    p_spa_ph = np.ones(G, dtype=np.float64)
    p_el_spa_ph = np.ones(G, dtype=np.float64)

    min_nonmed = max(3, min(10, int(0.02 * N)))
    batch_size = 1024 if store_ev else max(1, min(1024, 4_000_000 // max(H, 1)))
    max_df_cap = max(float(N - r_cov - 2), 2.0)
    el_spa_in_pass1 = (not store_ev) and (eb_mode == "none" or eb_thresh_f <= 0.0)
    n_pol_null = 0
    n_pol_full = 0

    # Precompute K_base_pinv @ C_base_from_m (dim0, H) and U_hosp_base @ K_base_pinv (H, dim0) ONCE!
    Kinv_C = (K_base_pinv @ C_base_from_m) if dim0 > 0 else np.zeros((0, H), dtype=np.float64)
    Ubase_Kinv = (U_hosp_base @ K_base_pinv) if dim0 > 0 else np.zeros((H, 0), dtype=np.float64)

    def _eval_mundlak_batch(E_b: np.ndarray, v_b: np.ndarray) -> dict[str, Any] | None:
        B = E_b.shape[0]
        if use_native:
            X_w, M_B, fscale_b, n_nonmed_b = mundlak_winsorize_native(
                E_b, h_s, n_h, c_huber_f, n_threads=n_threads_i
            )
        else:
            X_w, M_B, fscale_b, n_nonmed_b = _mundlak_center_winsorize_batch(
                E_b, h_s, n_h, c_huber_f, H_ind=H_ind, h_order=h_order, h_starts=h_starts
            )
        has_var_b = v_b & (fscale_b > 0.0) & (n_nonmed_b >= min_nonmed)
        if not np.any(has_var_b):
            return {"has_any": False, "fscale": fscale_b}

        if use_native:
            fb_nat = fubini_batch_native(
                X_w, M_B, has_var_b,
                h_s, d_s, d_g_i, first_ev_idx, m_of_i,
                w, S0, d_m, dH0, dH0_g1, dH0_g2, dm_g1, dm_g2,
                Lam0, Lam1, Lam2, M0_i, M1_i, D_z0, D_z1,
                I_uu, M_hosp0, K_base_pinv, C_base_from_m, Kinv_C,
                U_hosp_base, Ubase_Kinv, U_hosp_u_cox,
                q, use_u, n_threads=n_threads_i,
            )
            ok_b = fb_nat["ok"]
            U_prof = fb_nat["U_prof"]
            I_prof = fb_nat["I_prof"]
            beta_b = fb_nat["beta_w"]
            V_cr2_b = fb_nat["V_cr2"]
            V_mod_b = fb_nat["V_model"]
            eta_b = fb_nat["eta_raw"]
            df_marg_b = fb_nat["df_marg"]
            e_h_b = fb_nat["e_h"]
            orth_h_b = fb_nat["orth_h"]
            prec_h_b = fb_nat["prec_h"]
            U_b0 = fb_nat["U_b0"]
            I_bb = fb_nat["I_bb"]
            inv_s_b = fb_nat["inv_s_b"]
            has_b_vec = fb_nat["has_b"]
            q_b = fb_nat["q_b"]
        else:
            # 1. Raw score U_W^{(0)} and O(N) suffix/prefix risk-set algebra (using tiny (M, H) W_mh, D_mh!)
            Xw_w = X_w * w[None, :]
            S1_x = np.cumsum(Xw_w[:, ::-1], axis=1)[:, ::-1][:, first_ev_idx]  # (B, M)
            xbar_m = S1_x / S0[None, :]
            xbar2_m = xbar_m * xbar_m

            A0_m = np.cumsum(xbar_m * dH0[None, :], axis=1)  # (B, M)
            B0_m = np.cumsum(xbar2_m * dH0[None, :], axis=1)
            A0_pad = np.pad(A0_m, ((0, 0), (1, 0)))

            if H_ind is not None and H_lin is not None and H_quad is not None:
                A0_w_h = A0_m @ W_mh  # (B, H)
                B0_w_h = B0_m @ W_mh  # (B, H)
                xbar_d0_h = xbar_m @ D_mh  # (B, H)
                Xw2 = X_w * X_w
                lin_h = X_w @ H_lin
                quad_h = Xw2 @ H_quad
                if q == 2:
                    Xw_M0_h = lin_h[:, :H]
                    Xw_M1_h = lin_h[:, H : 2 * H]
                    Xw_Lam0_h = lin_h[:, 2 * H : 3 * H]
                    Xw_Lam1_h = lin_h[:, 3 * H :]
                    Xw2_Lam0_h = quad_h[:, :H]
                    Xw2_Lam1_h = quad_h[:, H : 2 * H]
                    Xw2_Lam2_h = quad_h[:, 2 * H :]
                else:
                    Xw_M0_h = lin_h[:, :H]
                    Xw_Lam0_h = lin_h[:, H:]
                    Xw2_Lam0_h = quad_h
                    Xw_M1_h = Xw_Lam1_h = Xw2_Lam1_h = Xw2_Lam2_h = None
                XwA0_w_h = (Xw_w * A0_pad[:, m_of_i]) @ H_ind
            else:
                # Strict O(N) path for large H > 256 (zero O(M H) dense contractions!)
                assert h_order is not None and h_starts is not None and m_of_i_hord is not None
                assert M0_hord is not None and Lam0_hord is not None and w_hord is not None and d_s_hord is not None
                B0_pad = np.pad(B0_m, ((0, 0), (1, 0)))
                xbar_pad = np.pad(xbar_m, ((0, 0), (1, 0)))
                A0_w_h = np.add.reduceat(A0_pad[:, m_of_i_hord] * w_hord[None, :], h_starts, axis=1)
                B0_w_h = np.add.reduceat(B0_pad[:, m_of_i_hord] * w_hord[None, :], h_starts, axis=1)
                xbar_d0_h = np.add.reduceat(xbar_pad[:, m_of_i_hord] * d_s_hord[None, :], h_starts, axis=1)
                Xw_ho = X_w[:, h_order]
                Xw2_ho = Xw_ho * Xw_ho
                Xw_w_ho = Xw_ho * w_hord[None, :]
                Xw_M0_h = np.add.reduceat(Xw_ho * M0_hord[None, :], h_starts, axis=1)
                Xw_Lam0_h = np.add.reduceat(Xw_ho * Lam0_hord[None, :], h_starts, axis=1)
                Xw2_Lam0_h = np.add.reduceat(Xw2_ho * Lam0_hord[None, :], h_starts, axis=1)
                XwA0_w_h = np.add.reduceat(Xw_w_ho * A0_pad[:, m_of_i_hord], h_starts, axis=1)
                if q == 2:
                    assert M1_hord is not None and Lam1_hord is not None and Lam2_hord is not None
                    Xw_M1_h = np.add.reduceat(Xw_ho * M1_hord[None, :], h_starts, axis=1)
                    Xw_Lam1_h = np.add.reduceat(Xw_ho * Lam1_hord[None, :], h_starts, axis=1)
                    Xw2_Lam1_h = np.add.reduceat(Xw2_ho * Lam1_hord[None, :], h_starts, axis=1)
                    Xw2_Lam2_h = np.add.reduceat(Xw2_ho * Lam2_hord[None, :], h_starts, axis=1)
                else:
                    Xw_M1_h = Xw_Lam1_h = Xw2_Lam1_h = Xw2_Lam2_h = None

            U_w0 = np.empty((B, q), dtype=np.float64)
            U_w0[:, 0] = np.sum(Xw_M0_h, axis=1)
            I_ww = np.empty((B, q, q), dtype=np.float64)
            I_ww[:, 0, 0] = np.sum(Xw2_Lam0_h, axis=1) - (xbar2_m @ d_m)

            # Fubini O(N) hospital cross-info I_{W_k, u_h}
            I_wu = np.empty((B, q, H), dtype=np.float64)
            I_wu[:, 0, :] = Xw_Lam0_h - A0_w_h

            # Hospital Lin-Wei scores U_{h, W}^{(0)} and 2x2 info blocks H_{h, ww}
            U_h_w = np.empty((B, H, q), dtype=np.float64)
            U_h_w[:, :, 0] = Xw_M0_h - xbar_d0_h + A0_w_h
            H_h_ww = np.empty((B, H, q, q), dtype=np.float64)
            H_h_ww[:, :, 0, 0] = Xw2_Lam0_h - 2.0 * XwA0_w_h + B0_w_h

            if q == 2:
                assert Xw_M1_h is not None and Xw_Lam1_h is not None and Xw2_Lam1_h is not None and Xw2_Lam2_h is not None
                A1_m = np.cumsum(xbar_m * dH0_g1[None, :], axis=1)
                A2_m = np.cumsum(xbar_m * dH0_g2[None, :], axis=1)
                B1_m = np.cumsum(xbar2_m * dH0_g1[None, :], axis=1)
                B2_m = np.cumsum(xbar2_m * dH0_g2[None, :], axis=1)
                A1_pad = np.pad(A1_m, ((0, 0), (1, 0)))
                A2_pad = np.pad(A2_m, ((0, 0), (1, 0)))

                if H_ind is not None:
                    A1_w_h = A1_m @ W_mh
                    B1_w_h = B1_m @ W_mh
                    B2_w_h = B2_m @ W_mh
                    xbar_d1_h = (xbar_m * g_m[None, :]) @ D_mh
                    XwA1_w_h = (Xw_w * A1_pad[:, m_of_i]) @ H_ind
                    XwA2_w_h = (Xw_w * A2_pad[:, m_of_i]) @ H_ind
                else:
                    assert h_starts is not None and m_of_i_hord is not None and w_hord is not None and d_g_hord is not None
                    B1_pad = np.pad(B1_m, ((0, 0), (1, 0)))
                    B2_pad = np.pad(B2_m, ((0, 0), (1, 0)))
                    A1_w_h = np.add.reduceat(A1_pad[:, m_of_i_hord] * w_hord[None, :], h_starts, axis=1)
                    B1_w_h = np.add.reduceat(B1_pad[:, m_of_i_hord] * w_hord[None, :], h_starts, axis=1)
                    B2_w_h = np.add.reduceat(B2_pad[:, m_of_i_hord] * w_hord[None, :], h_starts, axis=1)
                    xbar_d1_h = np.add.reduceat(xbar_pad[:, m_of_i_hord] * d_g_hord[None, :], h_starts, axis=1)
                    XwA1_w_h = np.add.reduceat(Xw_w_ho * A1_pad[:, m_of_i_hord], h_starts, axis=1)
                    XwA2_w_h = np.add.reduceat(Xw_w_ho * A2_pad[:, m_of_i_hord], h_starts, axis=1)

                U_w0[:, 1] = np.sum(Xw_M1_h, axis=1)
                i01 = np.sum(Xw2_Lam1_h, axis=1) - (xbar2_m @ dm_g1)
                I_ww[:, 0, 1] = i01
                I_ww[:, 1, 0] = i01
                I_ww[:, 1, 1] = np.sum(Xw2_Lam2_h, axis=1) - (xbar2_m @ dm_g2)

                I_wu[:, 1, :] = Xw_Lam1_h - A1_w_h

                U_h_w[:, :, 1] = Xw_M1_h - xbar_d1_h + A1_w_h
                h01_h = Xw2_Lam1_h - 2.0 * XwA1_w_h + B1_w_h
                H_h_ww[:, :, 0, 1] = h01_h
                H_h_ww[:, :, 1, 0] = h01_h
                H_h_ww[:, :, 1, 1] = Xw2_Lam2_h - 2.0 * XwA2_w_h + B2_w_h

            # 2. Rank-1 bordered O(H^2) profiling of (beta_B, gamma, u) via pure BLAS (Spec 04.2.3)
            I_wb = (I_wu @ M_B[:, :, None])[..., 0]  # (B, q)
            U_b0 = M_B @ M_hosp0  # (B,)
            I_uu_m = M_B @ I_uu  # (B, H)
            I_bb = np.sum(M_B * I_uu_m, axis=1)  # (B,)

            if dim0 > 0:
                I_w0 = np.empty((B, q, dim0), dtype=np.float64)
                if r_cov > 0:
                    I_w0[:, 0, :r_cov] = X_w @ D_z0
                    if q == 2:
                        I_w0[:, 1, :r_cov] = X_w @ D_z1
                if use_u:
                    I_w0[:, :, r_cov:] = I_wu
                c_b = M_B @ C_base_from_m.T  # (B, dim0)
                q_b = M_B @ Kinv_C.T  # (B, dim0)
                s_b = I_bb - np.sum(c_b * q_b, axis=1)
                has_b_vec = s_b > 1e-10 * np.maximum(I_bb, 1.0)
                inv_s_b = np.where(has_b_vec, 1.0 / np.where(has_b_vec, s_b, 1.0), 0.0)

                Delta_wb = I_wb - (I_w0 @ q_b[:, :, None])[..., 0]  # (B, q)
                I_w0_Kinv = I_w0 @ K_base_pinv  # (B, q, dim0)
                I_prof = (
                    I_ww
                    - (I_w0_Kinv @ np.swapaxes(I_w0, 1, 2))
                    - inv_s_b[:, None, None] * (Delta_wb[:, :, None] * Delta_wb[:, None, :])
                )
                U_prof = U_w0 - (inv_s_b * U_b0)[:, None] * Delta_wb

                # Hospital profiled score via BLAS DGEMM
                U_h_b = M_B @ U_hosp_u_cox.T  # (B, H)
                r_h_b = U_h_b - (q_b @ U_hosp_base.T)  # (B, H)
                base_sub = np.swapaxes(I_w0 @ Ubase_Kinv.T, 1, 2)  # (B, H, q)
                U_h_prof = U_h_w - base_sub - (inv_s_b[:, None] * r_h_b)[:, :, None] * Delta_wb[:, None, :]
            else:
                q_b = np.zeros((B, 0), dtype=np.float64)
                s_b = I_bb
                has_b_vec = s_b > 1e-10 * np.maximum(I_bb, 1.0)
                inv_s_b = np.where(has_b_vec, 1.0 / np.where(has_b_vec, s_b, 1.0), 0.0)
                I_prof = I_ww - inv_s_b[:, None, None] * (I_wb[:, :, None] * I_wb[:, None, :])
                U_prof = U_w0 - (inv_s_b * U_b0)[:, None] * I_wb
                U_h_b = M_B @ U_hosp_u_cox.T
                U_h_prof = U_h_w - (inv_s_b[:, None] * U_h_b)[:, :, None] * I_wb[:, None, :]

            I_prof = 0.5 * (I_prof + np.swapaxes(I_prof, -1, -2))
            _, _, V_mod_tmp, eig_p_tmp = _spd_powers_q(I_prof, floor_rel=1e-12)
            if q == 2:
                tr_p_tmp = I_prof[:, 0, 0] + I_prof[:, 1, 1]
                rank_ok_tmp = has_var_b & (tr_p_tmp > 1e-8) & (np.min(eig_p_tmp, axis=1) > 1e-10 * tr_p_tmp)
            else:
                rank_ok_tmp = has_var_b & (I_prof[:, 0, 0] > 1e-8)
            beta_b = np.where(rank_ok_tmp[:, None], (V_mod_tmp @ U_prof[:, :, None])[..., 0], 0.0)

            cr2_b = _cr2_q_and_marginal_from_blocks(
                U_h_prof, H_h_ww, I_ww, I_prof, beta_b, rank_ok_tmp, is_already_fit=False
            )
            ok_b = cr2_b["ok"].copy()
            V_cr2_b = cr2_b["V_cr2"].copy()
            V_mod_b = cr2_b["V_model"].copy()
            eta_b = cr2_b["eta_raw"].copy()
            df_marg_b = cr2_b["df_marg"].copy()
            e_h_b = cr2_b["e_h"].copy()
            orth_h_b = cr2_b["orth_h"].copy()
            prec_h_b = cr2_b["prec_h"].copy()

        # 3. Selective (polish=True) or full (polish="all") restricted-null & Breslow Newton polish (Spec 04.2.3)
        n_pol_null_b = 0
        n_pol_full_b = 0
        if polish_mode in (1, 2):
            pol_null_cache: dict[int, tuple[float, np.ndarray, np.ndarray]] = {}
            if polish_mode == 1:
                z_b_abs = np.where(has_b_vec, np.abs(U_b0) / np.sqrt(np.maximum(I_bb, 1e-12)), 0.0)
                need_null_pol = ok_b & has_b_vec & (z_b_abs > 1.5)
                idx_null = np.flatnonzero(need_null_pol)
            else:
                idx_null = np.zeros(0, dtype=np.int64)
            if idx_null.size > 0:
                if use_native:
                    bb0_arr = np.clip(inv_s_b[idx_null] * U_b0[idx_null], -2.0, 2.0)
                    gm0_arr = np.broadcast_to(null_fit["gamma"][None, :], (idx_null.size, r_cov)).copy()
                    u0_arr = np.broadcast_to(null_fit["u"][None, :], (idx_null.size, H)).copy()
                    if dim0 > 0:
                        d0_arr = -bb0_arr[:, None] * q_b[idx_null]
                        if r_cov > 0:
                            gm0_arr += d0_arr[:, :r_cov]
                        if use_u:
                            u0_arr += d0_arr[:, r_cov:]
                    pa_nat = stage_a_polish_native(
                        X_w[idx_null], M_B[idx_null], bb0_arr, gm0_arr, u0_arr,
                        Q_z, h_s, d_s, d_m, g_m, first_ev_idx, m_of_i,
                        tau2_hat, q, n_threads=n_threads_i,
                    )
                    pa_ok = pa_nat["ok"]
                    if np.any(pa_ok):
                        hit_k = np.flatnonzero(pa_ok)
                        hit_g = idx_null[hit_k]
                        n_pol_null_b += int(hit_k.size)
                        U_prof[hit_g] = pa_nat["U_prof"][hit_k]
                        I_prof[hit_g] = pa_nat["I_prof"][hit_k]
                        beta_b[hit_g] = pa_nat["beta_w"][hit_k]
                        V_cr2_b[hit_g] = pa_nat["V_cr2"][hit_k]
                        V_mod_b[hit_g] = pa_nat["V_model"][hit_k]
                        eta_b[hit_g] = pa_nat["eta_raw"][hit_k]
                        df_marg_b[hit_g] = pa_nat["df_marg"][hit_k]
                        e_h_b[hit_g] = pa_nat["e_h"][hit_k]
                        orth_h_b[hit_g] = pa_nat["orth_h"][hit_k]
                        prec_h_b[hit_g] = pa_nat["prec_h"][hit_k]
                        for k_i, g_i in zip(hit_k, hit_g):
                            pol_null_cache[int(g_i)] = (
                                float(pa_nat["beta_b"][k_i]),
                                pa_nat["gamma"][k_i],
                                pa_nat["u"][k_i],
                            )
                else:
                    for loc_g in idx_null:
                        g_loc = int(loc_g)
                        bb0_ws = float(np.clip(inv_s_b[g_loc] * U_b0[g_loc], -2.0, 2.0))
                        if dim0 > 0:
                            d0_ws = -bb0_ws * q_b[g_loc]
                            gm0_ws = null_fit["gamma"] + (d0_ws[:r_cov] if r_cov > 0 else 0.0)
                            u0_ws = null_fit["u"] + (d0_ws[r_cov:] if use_u else 0.0)
                        else:
                            gm0_ws = null_fit["gamma"]
                            u0_ws = null_fit["u"]
                        pr = _polish_mundlak_restricted_null_single(
                            X_w[g_loc], M_B[g_loc], Q_z, h_s, H, d_s, km_info,
                            tau2_hat, gm0_ws, u0_ws, q, beta_b_init=bb0_ws,
                        )
                        if pr is not None:
                            n_pol_null_b += 1
                            U_prof[g_loc] = pr["U_prof"]
                            I_prof[g_loc] = pr["I_prof"]
                            beta_b[g_loc] = pr["beta_w"]
                            c1 = pr["cr2"]
                            V_cr2_b[g_loc] = c1["V_cr2"][0]
                            V_mod_b[g_loc] = c1["V_model"][0]
                            eta_b[g_loc] = c1["eta_raw"][0]
                            df_marg_b[g_loc] = c1["df_marg"][0]
                            e_h_b[g_loc] = c1["e_h"][0]
                            orth_h_b[g_loc] = c1["orth_h"][0]
                            prec_h_b[g_loc] = c1["prec_h"][0]
                            pol_null_cache[g_loc] = (pr["beta_b"], pr["gamma"], pr["u"])

            bw_norm = np.sqrt(np.sum(beta_b * beta_b, axis=1))
            need_full_pol = ok_b if polish_mode == 2 else (ok_b & (bw_norm > 0.35))
            idx_full = np.flatnonzero(need_full_pol)
            if idx_full.size > 0:
                if use_native:
                    bb_in_arr = np.zeros(idx_full.size, dtype=np.float64)
                    gm_in_arr = np.broadcast_to(null_fit["gamma"][None, :], (idx_full.size, r_cov)).copy()
                    u_in_arr = np.broadcast_to(null_fit["u"][None, :], (idx_full.size, H)).copy()
                    for k_i, loc_g in enumerate(idx_full):
                        cached = pol_null_cache.get(int(loc_g))
                        if cached is not None:
                            bb_in_arr[k_i] = cached[0]
                            if r_cov > 0:
                                gm_in_arr[k_i] = cached[1]
                            u_in_arr[k_i] = cached[2]
                    pb_nat = stage_b_polish_native(
                        X_w[idx_full], M_B[idx_full], has_b_vec[idx_full],
                        beta_b[idx_full], bb_in_arr, gm_in_arr, u_in_arr,
                        Q_z, h_s, d_s, d_m, g_m, first_ev_idx, m_of_i,
                        tau2_hat, q, n_threads=n_threads_i,
                    )
                    pb_ok = pb_nat["ok"]
                    if np.any(pb_ok):
                        hit_k = np.flatnonzero(pb_ok)
                        hit_g = idx_full[hit_k]
                        n_pol_full_b += int(hit_k.size)
                        U_prof[hit_g] = pb_nat["U_prof"][hit_k]
                        I_prof[hit_g] = pb_nat["I_prof"][hit_k]
                        beta_b[hit_g] = pb_nat["beta_w"][hit_k]
                        V_cr2_b[hit_g] = pb_nat["V_cr2"][hit_k]
                        V_mod_b[hit_g] = pb_nat["V_model"][hit_k]
                        eta_b[hit_g] = pb_nat["eta_raw"][hit_k]
                        df_marg_b[hit_g] = pb_nat["df_marg"][hit_k]
                        e_h_b[hit_g] = pb_nat["e_h"][hit_k]
                        orth_h_b[hit_g] = pb_nat["orth_h"][hit_k]
                        prec_h_b[hit_g] = pb_nat["prec_h"][hit_k]
                else:
                    for loc_g in idx_full:
                        g_loc = int(loc_g)
                        bb_init, gm_init, u_in = pol_null_cache.get(
                            g_loc, (0.0, null_fit["gamma"], null_fit["u"])
                        )
                        pf = _polish_mundlak_full_single(
                            X_w[g_loc], M_B[g_loc], bool(has_b_vec[g_loc]), Q_z, h_s, H, d_s, km_info,
                            tau2_hat, beta_b[g_loc], bb_init, gm_init, u_in, q,
                        )
                        if pf is not None:
                            n_pol_full_b += 1
                            U_prof[g_loc] = pf["U_prof"]
                            I_prof[g_loc] = pf["I_prof"]
                            beta_b[g_loc] = pf["beta_w"]
                            c2 = pf["cr2"]
                            V_cr2_b[g_loc] = c2["V_cr2"][0]
                            V_mod_b[g_loc] = c2["V_model"][0]
                            eta_b[g_loc] = c2["eta_raw"][0]
                            df_marg_b[g_loc] = c2["df_marg"][0]
                            e_h_b[g_loc] = c2["e_h"][0]
                            orth_h_b[g_loc] = c2["orth_h"][0]
                            prec_h_b[g_loc] = c2["prec_h"][0]

        eta_b = np.clip(eta_b, 1.0, max_df_cap)
        df_marg_b = np.clip(df_marg_b, 1.0, max_df_cap)

        # Post-polish, pre-EB scale-relative raw CR2 variance degeneracy gate
        if q == 2:
            a_vc = V_cr2_b[:, 0, 0]
            b_vc = V_cr2_b[:, 0, 1]
            d_vc = V_cr2_b[:, 1, 1]
            tr_vc = 0.5 * (a_vc + d_vc)
            rad_vc = np.hypot(0.5 * (a_vc - d_vc), b_vc)
            ev_max_vc = tr_vc + rad_vc
            ev_min_vc = tr_vc - rad_vc
            vm_tr = V_mod_b[:, 0, 0] + V_mod_b[:, 1, 1]
            raw_cr2_ok = (
                np.all(np.isfinite(V_cr2_b), axis=(1, 2))
                & np.isfinite(vm_tr)
                & (ev_max_vc > 0.0)
                & (ev_min_vc > 1e-12 * np.maximum(ev_max_vc, vm_tr))
                & (eta_b > 1.0)
            )
        else:
            raw_cr2_ok = (
                np.isfinite(V_cr2_b[:, 0, 0])
                & np.isfinite(V_mod_b[:, 0, 0])
                & (V_cr2_b[:, 0, 0] > 1e-12 * np.maximum(V_mod_b[:, 0, 0], 1e-300))
            )
        ok_b = ok_b & raw_cr2_ok
        return {
            "has_any": True,
            "fscale": fscale_b,
            "ok": ok_b,
            "U_prof": U_prof,
            "I_prof": I_prof,
            "beta_w": beta_b,
            "V_cr2": V_cr2_b,
            "V_model": V_mod_b,
            "eta_raw": eta_b,
            "df_marg": df_marg_b,
            "e_h": e_h_b,
            "orth_h": orth_h_b,
            "prec_h": prec_h_b,
            "n_pol_null": n_pol_null_b,
            "n_pol_full": n_pol_full_b,
        }

    for start in range(0, G, batch_size):
        end = min(start + batch_size, G)
        v_b = valid_row[start:end]
        if not np.any(v_b):
            continue

        E_b = E_ord_all[start:end] if E_ord_all is not None else E_all[start:end][:, ord_t]
        b_res = _eval_mundlak_batch(E_b, v_b)
        assert b_res is not None
        fscale_b = b_res["fscale"]
        feat_scale_all[start:end] = fscale_b
        if not b_res["has_any"]:
            continue

        ok_b = b_res["ok"]
        U_prof = b_res["U_prof"]
        I_prof = b_res["I_prof"]
        beta_b = b_res["beta_w"]
        V_cr2_b = b_res["V_cr2"]
        V_mod_b = b_res["V_model"]
        eta_b = b_res["eta_raw"]
        df_marg_b = b_res["df_marg"]
        e_h_b = b_res["e_h"]
        orth_h_b = b_res["orth_h"]
        prec_h_b = b_res["prec_h"]
        n_pol_null += int(b_res["n_pol_null"])
        n_pol_full += int(b_res["n_pol_full"])

        ok_mask_q = ok_b[:, None]
        ok_mask_qq = ok_b[:, None, None]
        testable[start:end] = ok_b
        beta_w_std[start:end] = np.where(ok_mask_q, beta_b, 0.0)
        score_u_prof[start:end] = np.where(ok_mask_q, U_prof, 0.0)
        info_prof_mat[start:end] = np.where(ok_mask_qq, I_prof, 0.0)
        V_cr2_std[start:end] = np.where(ok_mask_qq, V_cr2_b, 1e12 * np.eye(q, dtype=np.float64)[None, :, :])
        V_model_std[start:end] = np.where(ok_mask_qq, V_mod_b, 1e12 * np.eye(q, dtype=np.float64)[None, :, :])
        eta_raw_all[start:end] = np.where(ok_b, eta_b, 1.0)
        df_marg_all[start:end] = np.where(ok_mask_q, df_marg_b, 1.0)

        if cluster_scores_meb is not None:
            cluster_scores_meb[start:end] = np.where(ok_b[:, None, None], e_h_b, 0.0)
        if orth_ph_soa is not None and prec_ph_soa is not None:
            fs_b = np.where(ok_b & (fscale_b > 0.0), fscale_b, 1.0)
            orth_ph_soa[:, start:end] = np.where(ok_b[None, :], (orth_h_b[:, :, 0] / fs_b[:, None]).T, 0.0)
            prec_ph_soa[:, start:end] = np.where(ok_b[None, :], (prec_h_b[:, :, 0] * (fs_b * fs_b)[:, None]).T, 0.0)
            if e_h_ph_soa is not None:
                e_h_ph_soa[:, start:end] = np.where(ok_b[None, :], (e_h_b[:, :, 0] / fs_b[:, None]).T, 0.0)
        elif np.any(ok_b):
            # Bounded-memory batched SPA-CR2 (and unmoderated EL-SPA-CR2 when EB is disabled)
            loc_ok = np.flatnonzero(ok_b)
            fs_ok = np.where(fscale_b[loc_ok] > 0.0, fscale_b[loc_ok], 1.0)
            orth_b_ph = np.ascontiguousarray((orth_h_b[loc_ok, :, 0] / fs_ok[:, None]).T, dtype=np.float64)
            spa_b = spa_signflip_cr2(orth_b_ph)
            p_spa_ph[start + loc_ok] = np.clip(np.asarray(spa_b["p_spa"], dtype=np.float64), 0.0, 1.0)
            if el_spa_in_pass1:
                prec_b_ph = np.ascontiguousarray(
                    (prec_h_b[loc_ok, :, 0] * (fs_ok * fs_ok)[:, None]).T, dtype=np.float64
                )
                eh_b_ph = np.ascontiguousarray((e_h_b[loc_ok, :, 0] / fs_ok[:, None]).T, dtype=np.float64)
                se_b_ok = np.sqrt(np.maximum(V_cr2_b[loc_ok, 0, 0], 1e-18)) / fs_ok
                el_b = el_spa_cr2(
                    orth_b_ph,
                    precision_d=prec_b_ph,
                    e_cr2=eh_b_ph,
                    v_post=se_b_ok * se_b_ok,
                    df_post=df_marg_b[loc_ok, 0],
                    eb_mode="none",
                    backend=backend,
                    n_threads=n_threads_i,
                )
                p_el_spa_ph[start + loc_ok] = np.clip(np.asarray(el_b["p_el_spa"], dtype=np.float64), 0.0, 1.0)
        if orth_cr_soa is not None and prec_cr_soa is not None and q == 2:
            fs_b = np.where(ok_b & (fscale_b > 0.0), fscale_b, 1.0)
            orth_cr_soa[:, start:end] = np.where(ok_b[None, :], (orth_h_b[:, :, 1] / fs_b[:, None]).T, 0.0)
            prec_cr_soa[:, start:end] = np.where(ok_b[None, :], (prec_h_b[:, :, 1] * (fs_b * fs_b)[:, None]).T, 0.0)

    # Pre-EB scale-relative raw CR2 variance degeneracy gate (guarantees EB never resurrects degenerate features)
    if np.any(testable):
        if q == 2:
            a_vc_all = V_cr2_std[:, 0, 0]
            b_vc_all = V_cr2_std[:, 0, 1]
            d_vc_all = V_cr2_std[:, 1, 1]
            tr_vc_all = 0.5 * (a_vc_all + d_vc_all)
            rad_vc_all = np.hypot(0.5 * (a_vc_all - d_vc_all), b_vc_all)
            ev_max_vc_all = tr_vc_all + rad_vc_all
            ev_min_vc_all = tr_vc_all - rad_vc_all
            vm_tr_all = V_model_std[:, 0, 0] + V_model_std[:, 1, 1]
            raw_vc_gate = (
                np.all(np.isfinite(V_cr2_std), axis=(1, 2))
                & np.isfinite(vm_tr_all)
                & (ev_max_vc_all > 0.0)
                & (ev_min_vc_all > 1e-12 * np.maximum(ev_max_vc_all, vm_tr_all))
                & (eta_raw_all > 1.0)
            )
        else:
            raw_vc_gate = (
                np.isfinite(V_cr2_std[:, 0, 0])
                & np.isfinite(V_model_std[:, 0, 0])
                & (V_cr2_std[:, 0, 0] > 1e-12 * np.maximum(V_model_std[:, 0, 0], 1e-300))
            )
        dropped_raw = testable & (~raw_vc_gate)
        if np.any(dropped_raw):
            testable[dropped_raw] = False
            beta_w_std[dropped_raw] = 0.0
            score_u_prof[dropped_raw] = 0.0
            info_prof_mat[dropped_raw] = 0.0
            V_cr2_std[dropped_raw] = 1e12 * np.eye(q, dtype=np.float64)[None, :, :]
            V_model_std[dropped_raw] = 1e12 * np.eye(q, dtype=np.float64)[None, :, :]
            eta_raw_all[dropped_raw] = 1.0
            df_marg_all[dropped_raw] = 1.0
            if cluster_scores_meb is not None:
                cluster_scores_meb[dropped_raw] = 0.0
            if orth_ph_soa is not None and prec_ph_soa is not None:
                orth_ph_soa[:, dropped_raw] = 0.0
                prec_ph_soa[:, dropped_raw] = 0.0
                if e_h_ph_soa is not None:
                    e_h_ph_soa[:, dropped_raw] = 0.0
            if orth_cr_soa is not None and prec_cr_soa is not None:
                orth_cr_soa[:, dropped_raw] = 0.0
                prec_cr_soa[:, dropped_raw] = 0.0
            p_spa_ph[dropped_raw] = 1.0
            p_el_spa_ph[dropped_raw] = 1.0

    # 4. Empirical Bayes Matrix-CR2 Moderation (q x q Inverse-Wishart or scalar Smyth)
    V_post_std = V_cr2_std.copy()
    eta_post = eta_raw_all.copy()
    df_ph_post = df_marg_all[:, 0].copy()
    df_cr_post = df_marg_all[:, 1].copy() if q == 2 else np.ones(G, dtype=np.float64)
    eb_ran = False
    eb_d0 = float("inf")
    eb_prior_ratio = 1.0
    matrix_eb_info: dict[str, object] | None = None

    n_test = int(np.sum(testable))
    if eb_mode != "none" and n_test > 1 and eb_thresh_f > 0.0:
        med_eta = float(np.median(eta_raw_all[testable]))
        if med_eta < eb_thresh_f:
            if eb_mode == "matrix_eb":
                mean_ab_for_eb: np.ndarray | None = None
                if is_counts and sf_out is not None:
                    mean_ab_for_eb = np.zeros(G, dtype=np.float64)
                    if np.any(valid_row):
                        mean_ab_for_eb[valid_row] = np.mean(
                            np.maximum(Y[valid_row], 0.0) / sf_out[None, :], axis=1
                        )
                score_gram_meb: np.ndarray | None = None
                diag_norm_meb: float | None = None
                nu_cap_meb = 20.0 if (H >= 3 and cluster_scores_meb is not None) else 0.0
                if H >= 3 and cluster_scores_meb is None and H <= 4096:
                    # Bounded-memory O(H^2) streaming score_gram matching matrix_eb_cr2 whitening
                    eb_apply_g = (
                        testable
                        & np.isfinite(eta_raw_all)
                        & (eta_raw_all >= float(q) - 1e-5)
                        & np.all(np.isfinite(V_cr2_std), axis=(1, 2))
                        & np.all(np.isfinite(V_model_std), axis=(1, 2))
                    )
                    idx_apply_g = np.flatnonzero(eb_apply_g)
                    if idx_apply_g.size >= 2:
                        Vc_g = 0.5 * (V_cr2_std + np.swapaxes(V_cr2_std, 1, 2))
                        Vm_g = 0.5 * (V_model_std + np.swapaxes(V_model_std, 1, 2))
                        diag_vm_p = np.diagonal(Vm_g[eb_apply_g], axis1=1, axis2=2)
                        pos_d_g = diag_vm_p[diag_vm_p > 0.0]
                        s_glob_g = float(np.median(pos_d_g)) if pos_d_g.size > 0 else 1.0
                        if not (math.isfinite(s_glob_g) and s_glob_g > 0.0):
                            s_glob_g = 1.0
                        Vc_sc_g = np.where(eb_apply_g[:, None, None], Vc_g / s_glob_g, np.eye(q)[None, :, :])
                        Vm_sc_g = np.where(eb_apply_g[:, None, None], Vm_g / s_glob_g, np.eye(q)[None, :, :])
                        Vm_sc_g[:, np.arange(q), np.arange(q)] = np.maximum(
                            Vm_sc_g[:, np.arange(q), np.arange(q)], 1e-18
                        )
                        V0_s_g = Vm_sc_g.copy()
                        _, _, eig_vm_g = _spd_inv_sqrt(Vm_sc_g[idx_apply_g])
                        ld_vm_g = np.sum(np.log(np.maximum(eig_vm_g, 1e-300)), axis=1)
                        lo_dg, hi_dg = np.quantile(ld_vm_g, [0.10, 0.90], method="averaged_inverted_cdf")
                        mid_mg = (ld_vm_g >= lo_dg) & (ld_vm_g <= hi_dg)
                        V_bar_g = np.mean(
                            Vm_sc_g[idx_apply_g[mid_mg]] if np.any(mid_mg) else Vm_sc_g[idx_apply_g], axis=0
                        )
                        Vb_sq_g, Vb_ih_g, _ = _spd_inv_sqrt(V_bar_g[None, :, :])
                        E_wh_g = np.einsum(
                            "ab,gbc,cd->gad", Vb_ih_g[0], Vc_sc_g[idx_apply_g] - Vm_sc_g[idx_apply_g], Vb_ih_g[0]
                        )
                        E_wh_g = 0.5 * (E_wh_g + np.swapaxes(E_wh_g, 1, 2))
                        if q == 1:
                            t0_g = np.array([[float(np.median(E_wh_g[:, 0, 0]))]], dtype=np.float64)
                        else:
                            fnorm_g = np.sqrt(np.sum(E_wh_g * E_wh_g, axis=(1, 2)))
                            in_qg = fnorm_g <= float(np.quantile(fnorm_g, 0.75, method="averaged_inverted_cdf"))
                            t0_g = np.mean(E_wh_g[in_qg] if np.any(in_qg) else E_wh_g, axis=0)
                            sc_eg = max(float(np.median(fnorm_g)), 1e-12)
                            eps_wg2 = (1e-10 * sc_eg) ** 2
                            for _ in range(60):
                                diff_g = E_wh_g - t0_g[None, :, :]
                                dist_g = np.sqrt(np.sum(diff_g * diff_g, axis=(1, 2)) + eps_wg2)
                                w_mg = 1.0 / dist_g
                                t_nx_g = np.sum(E_wh_g * w_mg[:, None, None], axis=0) / float(np.sum(w_mg))
                                step_g = float(np.linalg.norm(t_nx_g - t0_g, ord="fro"))
                                t0_g = t_nx_g
                                if step_g <= 1e-10 * max(sc_eg, float(np.linalg.norm(t0_g, ord="fro"))):
                                    break
                        e_tg, u_tg = np.linalg.eigh(0.5 * (t0_g + t0_g.T))
                        e_tg = np.maximum(e_tg, 0.0)
                        if np.any(e_tg > 0.0):
                            Sig_cl_g = Vb_sq_g[0] @ ((u_tg * e_tg[None, :]) @ u_tg.T) @ Vb_sq_g[0]
                            Sig_cl_g = 0.5 * (Sig_cl_g + Sig_cl_g.T)
                            V0_s_g[eb_apply_g] = Vm_sc_g[eb_apply_g] + Sig_cl_g[None, :, :]
                        _, V0_ih_g, _ = _spd_inv_sqrt(V0_s_g)
                        S_til_g = np.matmul(np.matmul(V0_ih_g, Vc_sc_g), V0_ih_g)
                        S_til_g = 0.5 * (S_til_g + np.swapaxes(S_til_g, 1, 2))
                        lam_sg = np.maximum(np.linalg.eigvalsh(S_til_g), 1e-18)
                        tr_rat_g = np.mean(lam_sg, axis=1)
                        eb_fit_g = eb_apply_g & (eta_raw_all >= float(q) - 1e-5)
                        clean_g = eb_fit_g & (tr_rat_g > 1e-4) & (tr_rat_g < 1e6)
                        if int(np.sum(clean_g)) >= 2 and float(np.mean(clean_g[eb_fit_g])) >= 0.5:
                            eb_fit_g = clean_g
                        fit_idx_g = np.flatnonzero(eb_fit_g)
                        if fit_idx_g.size >= 2:
                            M_sum_g = np.zeros((H, H), dtype=np.float64)
                            d2_sum_g = 0.0
                            Gk_tot = 0
                            for b0 in range(0, fit_idx_g.size, batch_size):
                                sub_f = fit_idx_g[b0 : b0 + batch_size]
                                E_sub_f = E_ord_all[sub_f] if E_ord_all is not None else E_all[sub_f][:, ord_t]
                                b_f = _eval_mundlak_batch(E_sub_f, np.ones(sub_f.size, dtype=bool))
                                if b_f is None or not b_f["has_any"]:
                                    continue
                                Z_wh_b = np.einsum("gqr,gpr->gpq", V0_ih_g[sub_f], b_f["e_h"])
                                Z_wh_b = Z_wh_b - np.mean(Z_wh_b, axis=1, keepdims=True)
                                f2_b = np.sum(Z_wh_b * Z_wh_b, axis=(1, 2))
                                ok_zb = np.isfinite(f2_b) & (f2_b > 1e-30)
                                n_ok_zb = int(np.sum(ok_zb))
                                if n_ok_zb == 0:
                                    continue
                                Zu_b = Z_wh_b[ok_zb] / np.sqrt(f2_b[ok_zb])[:, None, None]
                                Zu_mat_b = np.transpose(Zu_b, (0, 2, 1)).reshape(n_ok_zb * q, H)
                                M_sum_g += Zu_mat_b.T @ Zu_mat_b
                                if q == 1:
                                    d2_sum_g += float(n_ok_zb)
                                else:
                                    G_qq_b = np.einsum("gpq,gpr->gqr", Zu_b, Zu_b)
                                    d2_sum_g += float(np.sum(G_qq_b * G_qq_b))
                                Gk_tot += n_ok_zb
                            if Gk_tot > 0:
                                score_gram_meb = 0.5 * (M_sum_g + M_sum_g.T) / float(Gk_tot)
                                diag_norm_meb = d2_sum_g / float(Gk_tot)
                                nu_cap_meb = 20.0
                meb = matrix_eb_cr2(
                    V_cr2_std,
                    V_model_std,
                    eta_raw_all,
                    mean_abundance=mean_ab_for_eb,
                    cluster_scores=cluster_scores_meb,
                    score_gram=score_gram_meb,
                    score_gram_diag_norm=diag_norm_meb,
                    eb_mask=testable,
                    n_clusters=H,
                    nu_cap=nu_cap_meb,
                    allow_downward=False,
                )
                V_post_eb = np.asarray(meb["V_post"], dtype=np.float64)
                eta_post_eb = np.asarray(meb["eta_post"], dtype=np.float64)
                nu0_gene = np.asarray(meb["nu0_gene"], dtype=np.float64)
                V_post_std = np.where(testable[:, None, None], V_post_eb, 1e12 * np.eye(q)[None, :, :])
                eta_post = np.where(testable, np.maximum(eta_post_eb, 1.0), 1.0)
                df_ph_post = np.where(testable, np.maximum(df_marg_all[:, 0] + nu0_gene, 1.0), 1.0)
                if q == 2:
                    df_cr_post = np.where(testable, np.maximum(df_marg_all[:, 1] + nu0_gene, 1.0), 1.0)
                eb_ran = True
                eb_d0 = float(meb["nu0_eff"])
                om0 = np.asarray(meb["omega0"], dtype=np.float64)
                eb_prior_ratio = float(np.median(om0[testable])) if np.any(testable) else 1.0
                matrix_eb_info = {
                    "nu0_raw": float(meb["nu0_raw"]),
                    "nu_max": float(meb["nu_max"]),
                    "nu0_eff": float(meb["nu0_eff"]),
                    "g_eff": float(meb["g_eff"]),
                    "g_eff_star": float(meb["g_eff_star"]),
                    "pr_ratio": float(meb["pr_ratio"]),
                    "nu0_gene": nu0_gene,
                    "omega0": om0,
                }
            else:
                # Diagonal Smyth EB fallback when eb_mode in ('upward_safe', 'two_sided')
                v_c0 = V_cr2_std[:, 0, 0]
                v_m0 = V_model_std[:, 0, 0]
                ratio_sm = np.ones(G, dtype=np.float64)
                ratio_sm[testable] = np.clip(v_c0[testable] / np.maximum(v_m0[testable], 1e-18), 1e-4, 1e4)
                eb_fit = testable.copy()
                if n_test > 20:
                    clean = testable & (ratio_sm > 1e-3) & (ratio_sm < 1e3)
                    if int(np.sum(clean)) >= 2:
                        eb_fit = clean
                eb_d0, eb_prior_ratio, _ = _smyth_eb_parameters_pure(ratio_sm[eb_fit], eta_raw_all[eb_fit])
                eb_ran = True
                prior_df = min(eb_d0, 50.0)
                if eb_mode == "two_sided":
                    w1 = eta_raw_all / (eta_raw_all + prior_df)
                    w2 = prior_df / (eta_raw_all + prior_df)
                    V_post_cand = w1[:, None, None] * V_cr2_std + (w2 * eb_prior_ratio)[:, None, None] * V_model_std
                    V_post_std = np.where(testable[:, None, None], V_post_cand, 1e12 * np.eye(q)[None, :, :])
                    eta_post = np.where(testable, eta_raw_all + prior_df, 1.0)
                    df_ph_post = np.where(testable, df_marg_all[:, 0] + prior_df, 1.0)
                    if q == 2:
                        df_cr_post = np.where(testable, df_marg_all[:, 1] + prior_df, 1.0)
                else:
                    w_eb = np.minimum(eta_raw_all, prior_df)
                    V_cand = (
                        eta_raw_all[:, None, None] * V_cr2_std
                        + (w_eb * eb_prior_ratio)[:, None, None] * V_model_std
                    ) / (eta_raw_all + w_eb)[:, None, None]
                    # Upward-safe Loewner max in whitened V_model coordinates
                    Vm_sq, Vm_ih, _, _ = _spd_powers_q(V_model_std)
                    S_cr = np.einsum("gij,gjk,gkl->gil", Vm_ih, V_cr2_std, Vm_ih)
                    S_ca = np.einsum("gij,gjk,gkl->gil", Vm_ih, V_cand, Vm_ih)
                    if q == 2:
                        e_d, U_d = _sym2_eigh(S_ca - S_cr)
                        d_pos = np.einsum("gik,gk,gjk->gij", U_d, np.maximum(e_d, 0.0), U_d)
                        V_post_cand = V_cr2_std + np.einsum("gij,gjk,gkl->gil", Vm_sq, d_pos, Vm_sq)
                    else:
                        V_post_cand = np.maximum(V_cr2_std, V_cand)
                    V_post_std = np.where(testable[:, None, None], V_post_cand, 1e12 * np.eye(q)[None, :, :])

    # 5. Rank & df verification for 2-df HTZ F-test and 1-df marginal tests (Spec 04.2.3)
    if q == 2:
        _, _, V_post_inv, eig_vp = _spd_powers_q(V_post_std, floor_rel=1e-12)
        ev_min_vp = np.min(eig_vp, axis=1)
        ev_max_vp = np.max(eig_vp, axis=1)
        vm_tr = V_model_std[:, 0, 0] + V_model_std[:, 1, 1]
        rank_vp_ok = (ev_max_vp > 0.0) & (ev_min_vp > 1e-12 * np.maximum(ev_max_vp, vm_tr))
        testable = testable & rank_vp_ok & (eta_post > 1.0) & np.all(np.isfinite(V_post_std), axis=(1, 2))
        quad_2df = np.where(
            testable,
            np.einsum("gi,gij,gj->g", beta_w_std, V_post_inv, beta_w_std),
            0.0,
        )
        df2_2df = np.where(testable, np.maximum(eta_post - 1.0, 1e-6), 1.0)
        f_stat_2df = np.where(testable, ((eta_post - 1.0) / (2.0 * eta_post)) * np.maximum(quad_2df, 0.0), 0.0)
        p_2df = np.ones(G, dtype=np.float64)
        t_idx = np.flatnonzero(testable)
        if t_idx.size > 0:
            p_2df[t_idx] = np.clip(
                np.asarray(f_sf(f_stat_2df[t_idx], 2.0, df2_2df[t_idx]), dtype=np.float64),
                0.0,
                1.0,
            )
    else:
        testable = (
            testable
            & np.isfinite(V_post_std[:, 0, 0])
            & (V_post_std[:, 0, 0] > 1e-12 * np.maximum(V_model_std[:, 0, 0], 1e-300))
        )
        df2_2df = np.where(testable, df_ph_post, 1.0)
        f_stat_2df = np.where(
            testable,
            (beta_w_std[:, 0] * beta_w_std[:, 0]) / np.maximum(V_post_std[:, 0, 0], 1e-300),
            0.0,
        )
        p_2df = np.ones(G, dtype=np.float64)
        t_idx = np.flatnonzero(testable)
        if t_idx.size > 0:
            p_2df[t_idx] = np.clip(
                np.asarray(f_sf(f_stat_2df[t_idx], 1.0, df2_2df[t_idx]), dtype=np.float64),
                0.0,
                1.0,
            )

    # Marginal 1-df PH and crossing-hazard statistics in input expression units
    fs_safe = np.where(testable & (feat_scale_all > 0.0), feat_scale_all, 1.0)
    se_ph_std = np.where(testable, np.sqrt(np.maximum(V_post_std[:, 0, 0], 1e-18)), 1e6)
    se_ph_mod_std = np.where(testable, np.sqrt(np.maximum(V_model_std[:, 0, 0], 1e-18)), 1e6)
    t_ph = np.where(testable, beta_w_std[:, 0] / np.maximum(se_ph_std, 1e-12), 0.0)

    log_hr = np.where(testable, beta_w_std[:, 0] / fs_safe, 0.0)
    log_hr_sd = np.where(testable, beta_w_std[:, 0], 0.0)
    se_comp = np.where(testable, se_ph_std / fs_safe, 1e6)
    se_model = np.where(testable, se_ph_mod_std / fs_safe, 1e6)
    score_u_1d = np.where(testable, score_u_prof[:, 0] * fs_safe, 0.0)
    info_prof_1d = np.where(testable, info_prof_mat[:, 0, 0] * (fs_safe * fs_safe), 0.0)

    p_ph = np.ones(G, dtype=np.float64)
    if t_idx.size > 0:
        p_ph[t_idx] = np.clip(
            np.asarray(t_sf_two_sided(t_ph[t_idx], df_ph_post[t_idx]), dtype=np.float64),
            0.0,
            1.0,
        )

    if q == 2:
        se_cr_std = np.where(testable, np.sqrt(np.maximum(V_post_std[:, 1, 1], 1e-18)), 1e6)
        se_cr_mod_std = np.where(testable, np.sqrt(np.maximum(V_model_std[:, 1, 1], 1e-18)), 1e6)
        t_cross = np.where(testable, beta_w_std[:, 1] / np.maximum(se_cr_std, 1e-12), 0.0)
        log_hr_cross = np.where(testable, beta_w_std[:, 1] / fs_safe, 0.0)
        log_hr_cross_sd = np.where(testable, beta_w_std[:, 1], 0.0)
        se_cross = np.where(testable, se_cr_std / fs_safe, 1e6)
        se_cross_model = np.where(testable, se_cr_mod_std / fs_safe, 1e6)
        p_cross = np.ones(G, dtype=np.float64)
        if t_idx.size > 0:
            p_cross[t_idx] = np.clip(
                np.asarray(t_sf_two_sided(t_cross[t_idx], df_cr_post[t_idx]), dtype=np.float64),
                0.0,
                1.0,
            )
    else:
        log_hr_cross = np.zeros(G, dtype=np.float64)
        log_hr_cross_sd = np.zeros(G, dtype=np.float64)
        se_cross = np.full(G, 1e6, dtype=np.float64)
        se_cross_model = np.full(G, 1e6, dtype=np.float64)
        t_cross = np.zeros(G, dtype=np.float64)
        p_cross = np.ones(G, dtype=np.float64)

    # Primary omnibus p_comp: p_2df when 2-df crossing active, else p_ph
    p_comp = p_2df.copy() if q == 2 else p_ph.copy()

    # Scale uncertainty propagation (gamma_scale)
    if gamma_scale_f > 0.0:
        sc = scale_propagated_pvalues(log_hr, se_comp, df_ph_post, gamma_scale=gamma_scale_f)
        se_total = np.where(testable, sc["se_total_log2"], 1e6)
        if q == 2:
            V_post_sc = V_post_std.copy()
            V_post_sc[:, 0, 0] += (gamma_scale_f * fs_safe) ** 2
            _, _, V_sc_inv, _ = _spd_powers_q(V_post_sc, floor_rel=1e-12)
            q_sc = np.where(testable, np.einsum("gi,gij,gj->g", beta_w_std, V_sc_inv, beta_w_std), 0.0)
            f_sc = np.where(testable, ((eta_post - 1.0) / (2.0 * eta_post)) * np.maximum(q_sc, 0.0), 0.0)
            p_scale = np.ones(G, dtype=np.float64)
            if t_idx.size > 0:
                p_scale[t_idx] = np.clip(
                    np.asarray(f_sf(f_sc[t_idx], 2.0, df2_2df[t_idx]), dtype=np.float64),
                    0.0,
                    1.0,
                )
        else:
            p_scale = np.where(testable, sc["p_scale"], 1.0)
    else:
        se_total = se_comp.copy()
        p_scale = p_comp.copy()

    gamma_star = np.zeros(G, dtype=np.float64)
    sig_idx = np.flatnonzero(testable & (p_ph < 0.05))
    if sig_idx.size > 0:
        gamma_star[sig_idx] = scale_robustness_breakpoint(
            log_hr[sig_idx], se_comp[sig_idx], df=df_ph_post[sig_idx]
        )

    # Construct DonorEvidence tensors + SPA-CR2 & EL-SPA-CR2 p-values for Layer 2 FeatureMathReceipt
    donor_evidence: DonorEvidence | None = None
    donor_evidence_crossing: DonorEvidence | None = None
    if orth_ph_soa is not None and prec_ph_soa is not None:
        # Zero out untestable features so DonorEvidence is strictly clean and finite
        if np.any(~testable):
            orth_ph_soa[:, ~testable] = 0.0
            prec_ph_soa[:, ~testable] = 0.0
            if e_h_ph_soa is not None:
                e_h_ph_soa[:, ~testable] = 0.0
        if emit_ev:
            w_tot_ph = np.sum(prec_ph_soa, axis=0)
            h_share_ph = np.where(
                (w_tot_ph[None, :] > 0.0) & (prec_ph_soa > 0.0),
                prec_ph_soa / np.where(w_tot_ph[None, :] > 0.0, w_tot_ph[None, :], 1.0),
                0.0,
            )
            beta_d_ph = np.where(h_share_ph > 1e-12, orth_ph_soa / np.where(h_share_ph > 1e-12, h_share_ph, 1.0), np.nan)
            donor_evidence = DonorEvidence(
                donor_ids=tuple(str(lv) for lv in cl_levels),
                orth_scores=orth_ph_soa,
                feature_ids=fids,
                n_obs=n_h.astype(np.int64),
                beta_d=beta_d_ph,
                precision_d=prec_ph_soa,
                design_type="cr2",
                modality="survival",
                metadata={
                    "model": "mundlak_laplace_frailty_cox",
                    "component": "within_hospital_ph",
                    "frailty_tau2": tau2_hat,
                    "crossing_active": crossing_active,
                },
            )
        if t_idx.size > 0:
            spa_res = spa_signflip_cr2(orth_ph_soa[:, t_idx])
            p_spa_ph[t_idx] = np.clip(np.asarray(spa_res["p_spa"], dtype=np.float64), 0.0, 1.0)
            el_spa_res = el_spa_cr2(
                orth_ph_soa[:, t_idx],
                precision_d=prec_ph_soa[:, t_idx],
                e_cr2=e_h_ph_soa[:, t_idx] if e_h_ph_soa is not None else None,
                v_post=se_comp[t_idx] * se_comp[t_idx],
                df_post=df_ph_post[t_idx],
                eb_mode="none",
                backend=backend,
                n_threads=n_threads_i,
            )
            p_el_spa_ph[t_idx] = np.clip(np.asarray(el_spa_res["p_el_spa"], dtype=np.float64), 0.0, 1.0)
    else:
        # Bounded-memory batched SPA-CR2 (already computed in Pass 1) and batched Pass 2 EL-SPA-CR2
        if np.any(~testable):
            p_spa_ph[~testable] = 1.0
            p_el_spa_ph[~testable] = 1.0
        if (not el_spa_in_pass1) and t_idx.size > 0:
            for b0 in range(0, t_idx.size, batch_size):
                sub_idx = t_idx[b0 : b0 + batch_size]
                E_sub = E_ord_all[sub_idx] if E_ord_all is not None else E_all[sub_idx][:, ord_t]
                b_res2 = _eval_mundlak_batch(E_sub, np.ones(sub_idx.size, dtype=bool))
                if b_res2 is None or not b_res2["has_any"]:
                    continue
                fs_sub = np.where(b_res2["fscale"] > 0.0, b_res2["fscale"], 1.0)
                orth_sub = np.ascontiguousarray(
                    (b_res2["orth_h"][:, :, 0] / fs_sub[:, None]).T, dtype=np.float64
                )
                prec_sub = np.ascontiguousarray(
                    (b_res2["prec_h"][:, :, 0] * (fs_sub * fs_sub)[:, None]).T, dtype=np.float64
                )
                eh_sub = np.ascontiguousarray(
                    (b_res2["e_h"][:, :, 0] / fs_sub[:, None]).T, dtype=np.float64
                )
                el_sub = el_spa_cr2(
                    orth_sub,
                    precision_d=prec_sub,
                    e_cr2=eh_sub,
                    v_post=se_comp[sub_idx] * se_comp[sub_idx],
                    df_post=df_ph_post[sub_idx],
                    eb_mode="none",
                    backend=backend,
                    n_threads=n_threads_i,
                )
                p_el_spa_ph[sub_idx] = np.clip(np.asarray(el_sub["p_el_spa"], dtype=np.float64), 0.0, 1.0)

    if orth_cr_soa is not None and prec_cr_soa is not None and q == 2:
        if np.any(~testable):
            orth_cr_soa[:, ~testable] = 0.0
            prec_cr_soa[:, ~testable] = 0.0
        w_tot_cr = np.sum(prec_cr_soa, axis=0)
        h_share_cr = np.where(
            (w_tot_cr[None, :] > 0.0) & (prec_cr_soa > 0.0),
            prec_cr_soa / np.where(w_tot_cr[None, :] > 0.0, w_tot_cr[None, :], 1.0),
            0.0,
        )
        beta_d_cr = np.where(h_share_cr > 1e-12, orth_cr_soa / np.where(h_share_cr > 1e-12, h_share_cr, 1.0), np.nan)
        donor_evidence_crossing = DonorEvidence(
            donor_ids=tuple(str(lv) for lv in cl_levels),
            orth_scores=orth_cr_soa,
            feature_ids=fids,
            n_obs=n_h.astype(np.int64),
            beta_d=beta_d_cr,
            precision_d=prec_cr_soa,
            design_type="cr2",
            modality="survival",
            metadata={
                "model": "mundlak_laplace_frailty_cox",
                "component": "within_hospital_crossing",
                "frailty_tau2": tau2_hat,
                "crossing_active": crossing_active,
            },
        )

    hr = np.where(testable, np.exp(np.clip(log_hr, -50.0, 50.0)), 1.0)
    hr_sd = np.where(testable, np.exp(np.clip(log_hr_sd, -50.0, 50.0)), 1.0)

    # Surface untestable variances and standard errors cleanly as NaN (no finite 1e6/1e12 sentinel leaks)
    if np.any(~testable):
        se_comp[~testable] = np.nan
        se_total[~testable] = np.nan
        se_model[~testable] = np.nan
        se_cross[~testable] = np.nan
        se_cross_model[~testable] = np.nan
        V_cr2_std[~testable] = np.nan
        V_model_std[~testable] = np.nan
        V_post_std[~testable] = np.nan
    if q == 1:
        se_cross[:] = np.nan
        se_cross_model[:] = np.nan

    if crossing_active and t_idx.size == 0 and np.any(valid_row):
        warnings.warn(
            f"run_survival_mundlak_frailty_cr2(crossing_hazards=True) returned 0/{int(np.sum(valid_row))} "
            f"testable features (H={H} clusters, n_events={n_events}, frailty_tau2={tau2_hat:.4f}). "
            "The 2-df HTZ crossing-hazard CR2 test requires eta > 1.0 and full-rank 2x2 cluster variance, "
            "which can collapse in small-H or single-hospital-dominated cohorts (e.g. TCGA-ACC OS). "
            "Re-run with crossing_hazards=False for 1-df proportional-hazards CR2 inference.",
            UserWarning,
            stacklevel=2,
        )

    if np.any(invalid_row):
        for arr in (
            log_hr, hr, log_hr_sd, hr_sd, se_comp, se_total, se_model,
            t_ph, df_ph_post, p_ph, p_spa_ph, p_el_spa_ph,
            log_hr_cross, log_hr_cross_sd, se_cross, se_cross_model,
            t_cross, df_cr_post, p_cross,
            f_stat_2df, df2_2df, eta_raw_all, eta_post, p_2df,
            p_comp, p_scale, gamma_star, score_u_1d, info_prof_1d,
        ):
            arr[invalid_row] = np.nan

    q_comp = bh_adjust(p_comp)
    q_scale = bh_adjust(p_scale)
    q_2df = bh_adjust(p_2df)
    q_ph = bh_adjust(p_ph)
    q_cross = bh_adjust(p_cross)
    q_spa_ph = bh_adjust(p_spa_ph)
    q_el_spa_ph = bh_adjust(p_el_spa_ph)

    out: dict[str, object] = {
        "log_hr": log_hr,
        "hazard_ratio": hr,
        "log_hr_sd": log_hr_sd,
        "hazard_ratio_sd": hr_sd,
        "se_comp": se_comp,
        "se_total": se_total,
        "se_model": se_model,
        "t_stat": t_ph,
        "df_eff": df_ph_post,
        "df_ph": df_ph_post,
        "p_ph": p_ph,
        "q_ph": q_ph,
        "p_spa_ph": p_spa_ph,
        "q_spa_ph": q_spa_ph,
        "p_el_spa_ph": p_el_spa_ph,
        "q_el_spa_ph": q_el_spa_ph,
        "p_el_spa": p_el_spa_ph,
        "q_el_spa": q_el_spa_ph,
        "log_hr_cross": log_hr_cross,
        "log_hr_cross_sd": log_hr_cross_sd,
        "se_cross": se_cross,
        "se_cross_model": se_cross_model,
        "t_stat_cross": t_cross,
        "df_cross": df_cr_post,
        "p_cross": p_cross,
        "q_cross": q_cross,
        "f_stat_2df": f_stat_2df,
        "df1_2df": float(q),
        "df2_2df": df2_2df,
        "eta_raw": eta_raw_all,
        "eta_post": eta_post,
        "p_2df": p_2df,
        "q_2df": q_2df,
        "p_comp": p_comp,
        "q_comp": q_comp,
        "p_scale": p_scale,
        "q_scale": q_scale,
        "gamma_scale": gamma_scale_f,
        "gamma_star": gamma_star,
        "testable": testable,
        "score_u": score_u_1d,
        "info_prof": info_prof_1d,
        "beta_w_std": beta_w_std,
        "score_u_prof": score_u_prof,
        "info_prof_mat": info_prof_mat,
        "V_cr2_std": V_cr2_std,
        "V_model_std": V_model_std,
        "V_post_std": V_post_std,
        "n_samples": int(N),
        "n_events": int(n_events),
        "n_clusters": int(H),
        "n_active_clusters": int(H),
        "n_multi_patient_clusters": int(n_multi_h),
        "n_strata": 1,
        "crossing_active": bool(crossing_active),
        "g_basis": km_info["g_m"],
        "event_times": km_info["ev_times"],
        "frailty_tau2": float(tau2_hat),
        "frailty_u": null_fit["u"],
        "frailty_laplace_ll": float(null_fit["ll_lap"]),
        "frailty_laplace_ll0": float(null_fit["ll_lap0"]),
        "frailty_tempered": False,
        "insufficient_events": False,
        "null_cox_gamma": null_fit["gamma"],
        "null_cox_converged": True,
        "eb_ran": bool(eb_ran),
        "eb_d0": float(eb_d0),
        "eb_prior_ratio": float(eb_prior_ratio),
        "n_polished_null": int(n_pol_null),
        "n_polished_full": int(n_pol_full),
        "survival_backend": "native" if use_native else "python",
        "size_factors": sf_out,
        "donor_evidence": donor_evidence,
        "donor_evidence_crossing": donor_evidence_crossing,
    }
    if eb_mode == "matrix_eb":
        out["matrix_eb_info"] = matrix_eb_info
    return out


# ===========================================================================
# Spec 08.3: Exact O(N) Prefix-Sum Factorized Fine-Gray Subdistribution Hazard
#            + Mundlak Hospital Frailty & Causal Longitudinal-Survival Bridge
# ===========================================================================


def _normalize_competing_status(
    status: Any,
    N: int,
    primary_event: int = 1,
    competing_event: int = 2,
) -> np.ndarray:
    """Validate competing-risks status and map to canonical {0: censored, 1: primary, 2: competing}."""
    if isinstance(primary_event, (bool, np.bool_)) or not isinstance(primary_event, (int, np.integer)):
        raise ValueError(f"primary_event must be a nonzero integer, got {primary_event!r}.")
    if isinstance(competing_event, (bool, np.bool_)) or not isinstance(competing_event, (int, np.integer)):
        raise ValueError(f"competing_event must be a nonzero integer, got {competing_event!r}.")
    pe = int(primary_event)
    ce = int(competing_event)
    if pe == 0 or ce == 0 or pe == ce:
        raise ValueError(
            f"primary_event ({pe}) and competing_event ({ce}) must be distinct nonzero integers."
        )

    st_raw = np.asarray(status).reshape(-1)
    if st_raw.shape != (N,):
        raise ValueError(f"status length ({st_raw.shape[0]}) must match N={N}.")
    if st_raw.dtype == np.bool_:
        st_f = st_raw.astype(np.float64)
    else:
        st_f = np.asarray(st_raw, dtype=np.float64)
        if not np.all(np.isfinite(st_f)):
            raise ValueError("status must be finite with no missing values.")
    is_cens = st_f == 0.0
    is_prim = st_f == float(pe)
    is_comp = st_f == float(ce)
    if not np.all(is_cens | is_prim | is_comp):
        bad = np.unique(st_f[~(is_cens | is_prim | is_comp)])
        raise ValueError(
            f"status values must be in {{0, {pe}, {ce}}}, got unexpected values {bad.tolist()}."
        )
    st_canon = np.zeros(N, dtype=np.int64)
    st_canon[is_prim] = 1
    st_canon[is_comp] = 2
    return st_canon


def _build_finegray_km_tables(
    t_s: np.ndarray,
    st_s: np.ndarray,
    h_s: np.ndarray,
    H: int,
    *,
    ipcw_stratify: bool = False,
    g_floor: float = 1e-12,
    max_ipcw_weight: float = 50.0,
) -> dict[str, Any]:
    """Build exact left-continuous KM censoring survival G_hat(t^-) and Fine-Gray O(N) tables.

    Expects `(t_s, st_s, h_s)` already sorted by ascending `(time, status == 0)` so events
    (`status in {1, 2}`) strictly precede right-censorings (`status == 0`) at tied times,
    matching Fine & Gray (1999) and `cmprsk::crr`.

    Because `G_hat(t^-)` is a non-increasing survival function and `G_hat(T_j^-) >= 1 / n_s > 0`
    for every observed competing event `j`, the complete Fine-Gray weight ratio
    `w_{ij} = G_hat(t_i^-) / G_hat(T_j^-)` always satisfies `0 <= w_{ij} <= 1` for `T_j < t_i`.
    Never truncate the intermediate factor `1 / G_hat(T_j^-)` before multiplying by `G_hat(t_i^-)`.
    """
    N = t_s.size
    ev1_mask = st_s == 1
    ev_times = np.unique(t_s[ev1_mask])
    M = ev_times.size
    first_ev_idx = np.searchsorted(t_s, ev_times, side="left").astype(np.int64)
    m_of_i = np.searchsorted(ev_times, t_s, side="right").astype(np.int64)
    if M > 0:
        ev_m_idx = np.searchsorted(ev_times, t_s[ev1_mask], side="left")
        d_m = np.bincount(ev_m_idx, minlength=M).astype(np.float64)
    else:
        d_m = np.zeros(0, dtype=np.float64)

    S_G = int(H) if ipcw_stratify else 1
    cs_of_i = np.ascontiguousarray(h_s, dtype=np.int64) if ipcw_stratify else np.zeros(N, dtype=np.int64)

    G_ev = np.ones((S_G, M), dtype=np.float64)
    invG_i = np.zeros(N, dtype=np.float64)
    r_risk_i = np.zeros(N, dtype=np.int64)
    r_cens_i = np.full(N, -1, dtype=np.int64)

    c_stratum_off = np.zeros(S_G + 1, dtype=np.int64)
    c_cnt_list: list[np.ndarray] = []
    n_c_risk_list: list[np.ndarray] = []
    comp_end_list: list[np.ndarray] = []
    m_after_list: list[np.ndarray] = []
    u_times_list: list[np.ndarray] = []
    n_capped = 0
    g_min = 1.0
    _ = max_ipcw_weight  # Complete weight ratios w_{ij} = G(t_i^-)/G(T_j^-) <= 1.0 <= max_ipcw_weight

    for s in range(S_G):
        idx_s = np.arange(N, dtype=np.int64) if S_G == 1 else np.flatnonzero(h_s == s).astype(np.int64)
        n_s = idx_s.size
        if n_s == 0:
            if ipcw_stratify and M > 0:
                G_ev[s, :] = 0.0
                g_min = 0.0
            c_stratum_off[s + 1] = c_stratum_off[s]
            continue
        t_sub = t_s[idx_s]
        st_sub = st_s[idx_s]
        t_max_s = float(t_sub[-1])
        cens_loc = np.flatnonzero(st_sub == 0)
        if cens_loc.size == 0:
            # No censorings in stratum s: G_hat_s(t^-) == 1.0 on [0, max(t_s)].
            # When stratified, stop carrying stratum-s pseudo-observations past max(t_s)
            # (where G_s(t) is unidentified), matching R survival::finegray(... + strata(h)).
            if M > 0:
                if ipcw_stratify:
                    g_ev_s = np.where(ev_times <= t_max_s, 1.0, 0.0)
                    G_ev[s, :] = g_ev_s
                    g_min = min(g_min, float(np.min(g_ev_s)))
                else:
                    G_ev[s, :] = 1.0
            comp_sub = idx_s[st_sub == 2]
            if comp_sub.size > 0:
                invG_i[comp_sub] = 1.0
            c_stratum_off[s + 1] = c_stratum_off[s]
            continue

        t_cens = t_sub[cens_loc]
        is_new_u = np.concatenate(([True], t_cens[1:] != t_cens[:-1]))
        first_pos = np.flatnonzero(is_new_u)
        u_s = t_cens[first_pos]
        K_s = u_s.size
        u_grp = np.cumsum(is_new_u) - 1
        c_cnt_s = np.bincount(u_grp, minlength=K_s).astype(np.float64)
        first_cens_loc = cens_loc[first_pos]
        ev_end_s = np.searchsorted(t_sub, u_s, side="right")
        n_c_risk_s = ((n_s - ev_end_s) + c_cnt_s).astype(np.float64)
        comp_end_s = idx_s[first_cens_loc].astype(np.int64)
        m_after_s = np.searchsorted(ev_times, u_s, side="right").astype(np.int64)

        surv_after = np.cumprod(np.maximum(n_c_risk_s - c_cnt_s, 0.0) / np.maximum(n_c_risk_s, 1.0))
        G_pad_s = np.concatenate(([1.0], surv_after))

        if M > 0:
            k_ev = np.searchsorted(u_s, ev_times, side="left")
            g_ev_s = np.maximum(G_pad_s[k_ev], 0.0)
            if ipcw_stratify:
                g_ev_s = np.where(ev_times <= t_max_s, g_ev_s, 0.0)
            G_ev[s, :] = g_ev_s
            g_min = min(g_min, float(np.min(g_ev_s)))

        comp_loc = np.flatnonzero(st_sub == 2)
        if comp_loc.size > 0:
            comp_glob = idx_s[comp_loc]
            k_comp = np.searchsorted(u_s, t_sub[comp_loc], side="left")
            g_comp = np.maximum(G_pad_s[k_comp], g_floor)
            g_min = min(g_min, float(np.min(g_comp)))
            invG_i[comp_glob] = 1.0 / g_comp

        # Patient censoring-risk & censoring-jump indices (exact events-before-censorings convention)
        pos_lt = np.searchsorted(u_s, t_sub, side="left").astype(np.int64)
        is_c_sub = st_sub == 0
        r_risk_i[idx_s] = np.where(is_c_sub, pos_lt + 1, pos_lt)
        r_cens_i[idx_s] = np.where(is_c_sub, pos_lt, -1)

        c_stratum_off[s + 1] = c_stratum_off[s] + K_s
        c_cnt_list.append(c_cnt_s)
        n_c_risk_list.append(n_c_risk_s)
        comp_end_list.append(comp_end_s)
        m_after_list.append(m_after_s)
        u_times_list.append(u_s)

    K_tot = int(c_stratum_off[S_G])
    if K_tot > 0:
        c_cnt = np.concatenate(c_cnt_list)
        n_c_risk = np.concatenate(n_c_risk_list)
        comp_end_idx = np.concatenate(comp_end_list)
        m_after_u = np.concatenate(m_after_list)
        u_times = np.concatenate(u_times_list)
    else:
        c_cnt = np.zeros(0, dtype=np.float64)
        n_c_risk = np.zeros(0, dtype=np.float64)
        comp_end_idx = np.zeros(0, dtype=np.int64)
        m_after_u = np.zeros(0, dtype=np.int64)
        u_times = np.zeros(0, dtype=np.float64)

    # Precompute per-stratum competing-event index lists for O(N) Python IPCW sweeps
    comp_by_stratum = [
        np.flatnonzero((st_s == 2) & (cs_of_i == s)).astype(np.int64) for s in range(S_G)
    ]

    return {
        "M": int(M),
        "S_G": int(S_G),
        "K_tot": int(K_tot),
        "ev_times": ev_times,
        "first_ev_idx": first_ev_idx,
        "m_of_i": m_of_i,
        "d_m": d_m,
        "cs_of_i": cs_of_i,
        "G_ev": np.ascontiguousarray(G_ev, dtype=np.float64),
        "invG_i": np.ascontiguousarray(invG_i, dtype=np.float64),
        "c_stratum_off": c_stratum_off,
        "c_cnt": np.ascontiguousarray(c_cnt, dtype=np.float64),
        "n_c_risk": np.ascontiguousarray(n_c_risk, dtype=np.float64),
        "comp_end_idx": np.ascontiguousarray(comp_end_idx, dtype=np.int64),
        "m_after_u": np.ascontiguousarray(m_after_u, dtype=np.int64),
        "u_times": np.ascontiguousarray(u_times, dtype=np.float64),
        "r_risk_i": r_risk_i,
        "r_cens_i": r_cens_i,
        "comp_by_stratum": comp_by_stratum,
        "n_ipcw_weights_capped": int(n_capped),
        "g_km_min": float(g_min),
    }


def _fg_eval_patient_ipcw_py(
    X_mat: np.ndarray,
    w_i: np.ndarray,
    A_G: np.ndarray,
    H_G: np.ndarray,
    st_s: np.ndarray,
    fg_km: dict[str, Any],
) -> np.ndarray:
    """Exact O(N * p) Fine & Gray (1999) eqs. (9)-(10) patient-level IPCW martingale influence."""
    N, p = X_mat.shape
    psi = np.zeros((N, p), dtype=np.float64)
    K_tot = int(fg_km["K_tot"])
    if K_tot == 0 or not np.any(st_s == 2):
        return psi
    S_G = int(fg_km["S_G"])
    cs_of_i = fg_km["cs_of_i"]
    invG_i = fg_km["invG_i"]
    c_stratum_off = fg_km["c_stratum_off"]
    c_cnt = fg_km["c_cnt"]
    n_c_risk = fg_km["n_c_risk"]
    comp_end_idx = fg_km["comp_end_idx"]
    m_after_u = fg_km["m_after_u"]
    r_risk_i = fg_km["r_risk_i"]
    r_cens_i = fg_km["r_cens_i"]
    comp_by_stratum = fg_km["comp_by_stratum"]

    for s in range(S_G):
        c0 = int(c_stratum_off[s])
        c1 = int(c_stratum_off[s + 1])
        Ks = c1 - c0
        if Ks == 0:
            continue
        comp_s = comp_by_stratum[s]
        if comp_s.size == 0:
            continue
        wk_s = w_i[comp_s] * invG_i[comp_s]
        c0_cum = np.concatenate(([0.0], np.cumsum(wk_s)))
        c1_cum = np.vstack([np.zeros((1, p), dtype=np.float64), np.cumsum(wk_s[:, None] * X_mat[comp_s], axis=0)])
        pos = np.searchsorted(comp_s, comp_end_idx[c0:c1], side="left")
        c0_le = c0_cum[pos]  # (Ks,)
        c1_le = c1_cum[pos]  # (Ks, p)
        ma = m_after_u[c0:c1]
        Q_s = c1_le * H_G[s, ma][:, None] - c0_le[:, None] * A_G[s, ma, :]
        nc_s = np.maximum(n_c_risk[c0:c1], 1.0)
        dc_s = c_cnt[c0:c1]
        rem_s = nc_s - dc_s
        inv_rem = np.where(rem_s > 0.0, 1.0 / np.where(rem_s > 0.0, rem_s, 1.0), 0.0)
        V_s = Q_s * inv_rem[:, None]
        dh_c = dc_s / nc_s
        P_s = np.vstack([np.zeros((1, p), dtype=np.float64), np.cumsum(V_s * dh_c[:, None], axis=0)])

        idx_s = np.arange(N) if S_G == 1 else np.flatnonzero(cs_of_i == s)
        psi_s = -P_s[r_risk_i[idx_s]]
        is_c = (st_s[idx_s] == 0) & (r_cens_i[idx_s] >= 0)
        if np.any(is_c):
            psi_s[is_c] += V_s[r_cens_i[idx_s[is_c]]]
        psi[idx_s] = psi_s
    return psi


def _fg_eval_hosp_ipcw_py(
    X_mat: np.ndarray,
    w_i: np.ndarray,
    A_G: np.ndarray,
    H_G: np.ndarray,
    h_s: np.ndarray,
    H: int,
    st_s: np.ndarray,
    fg_km: dict[str, Any],
) -> np.ndarray:
    """Exact O(N * p) hospital-summed IPCW martingale influence."""
    p = X_mat.shape[1]
    if int(fg_km["K_tot"]) == 0 or not np.any(st_s == 2) or int(fg_km["S_G"]) == H:
        return np.zeros((H, p), dtype=np.float64)
    psi_i = _fg_eval_patient_ipcw_py(X_mat, w_i, A_G, H_G, st_s, fg_km)
    out = np.empty((H, p), dtype=np.float64)
    for k in range(p):
        out[:, k] = np.bincount(h_s, weights=psi_i[:, k], minlength=H)
    return out


def _finegray_eval_single_python(
    X: np.ndarray,
    beta_in: np.ndarray,
    st_s: np.ndarray,
    fg_km: dict[str, Any],
    *,
    offset: np.ndarray | None = None,
    fit_mle: bool = False,
    max_iter: int = 40,
    tol: float = 1e-11,
    return_residuals: bool = True,
) -> dict[str, Any]:
    """Exact pure-NumPy O(N) prefix-sum Fine-Gray evaluator / MLE fitter."""
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    if X_c.ndim == 1:
        X_c = X_c[:, None]
    N, p = X_c.shape
    M = int(fg_km["M"])
    S_G = int(fg_km["S_G"])
    first_ev_idx = fg_km["first_ev_idx"]
    m_of_i = fg_km["m_of_i"]
    d_m = fg_km["d_m"]
    cs_of_i = fg_km["cs_of_i"]
    G_ev = fg_km["G_ev"]
    invG_i = fg_km["invG_i"]
    comp_by_stratum = fg_km["comp_by_stratum"]
    first0 = int(first_ev_idx[0]) if M > 0 else N
    stratum_pos_g = np.any(G_ev > 0.0, axis=1) if M > 0 else np.zeros(S_G, dtype=bool)
    active = (np.arange(N) >= first0) | ((st_s == 2) & stratum_pos_g[cs_of_i])
    ev1_mask = st_s == 1
    d_s = ev1_mask.astype(np.float64)
    off_vec = np.zeros(N, dtype=np.float64) if offset is None else np.asarray(offset, dtype=np.float64).reshape(-1)
    beta_arr = np.asarray(beta_in, dtype=np.float64).copy().reshape(-1)

    K_tot = int(fg_km["K_tot"])
    inputs_ok = (
        bool(np.all(np.isfinite(X_c)))
        and bool(np.all(np.isfinite(beta_arr)))
        and bool(np.all(np.isfinite(off_vec)))
        and bool(np.all(np.isfinite(d_m)))
        and bool(np.all(np.isfinite(G_ev)))
        and bool(np.all(np.isfinite(invG_i)))
        and (
            K_tot == 0
            or (
                bool(np.all(np.isfinite(fg_km["c_cnt"])))
                and bool(np.all(np.isfinite(fg_km["n_c_risk"])))
            )
        )
    )
    if not inputs_ok:
        nan_res: dict[str, Any] = {
            "beta": beta_arr,
            "loglik": float("nan"),
            "score": np.full(p, np.nan, dtype=np.float64),
            "hessian": np.full((p, p), np.nan, dtype=np.float64),
            "converged": False,
        }
        if return_residuals:
            nan_mat = np.full((N, p), np.nan, dtype=np.float64)
            nan_res["u_naive"] = nan_mat.copy()
            nan_res["psi_ipcw"] = nan_mat.copy()
            nan_res["u_fg"] = nan_mat.copy()
        return nan_res

    def _eval(b_vec: np.ndarray):
        lp = off_vec + X_c @ b_vec
        if np.any(active):
            lp_act = lp[active]
            lp_mid = 0.5 * (float(np.min(lp_act)) + float(np.max(lp_act)))
            lp_c = lp - lp_mid
            max_eta = float(np.max(np.abs(lp_c[active])))
        else:
            lp_c = lp
            max_eta = 0.0
        clipped = bool(max_eta >= 29.5)
        eta = np.where(active, np.clip(lp_c, -30.0, 30.0), 0.0)
        w = np.where(active, np.exp(eta), 0.0)

        S0_at = np.cumsum(w[::-1])[::-1][first_ev_idx]
        S1_at = np.cumsum((X_c * w[:, None])[::-1], axis=0)[::-1][first_ev_idx]
        X2_w = (X_c[:, :, None] * X_c[:, None, :]) * w[:, None, None]
        S2_at = np.cumsum(X2_w[::-1], axis=0)[::-1][first_ev_idx]

        S0 = S0_at.copy()
        S1 = S1_at.copy()
        S2 = S2_at.copy()
        for s in range(S_G):
            comp_s = comp_by_stratum[s]
            if comp_s.size == 0:
                continue
            wk = w[comp_s] * invG_i[comp_s]
            Xs = X_c[comp_s]
            pos = np.searchsorted(comp_s, first_ev_idx, side="left")
            c0_cum = np.concatenate(([0.0], np.cumsum(wk)))
            c1_cum = np.vstack([np.zeros((1, p), dtype=np.float64), np.cumsum(wk[:, None] * Xs, axis=0)])
            c2_cum = np.concatenate(
                [np.zeros((1, p, p), dtype=np.float64), np.cumsum(wk[:, None, None] * (Xs[:, :, None] * Xs[:, None, :]), axis=0)],
                axis=0,
            )
            g_s = G_ev[s]
            S0 += g_s * c0_cum[pos]
            S1 += g_s[:, None] * c1_cum[pos]
            S2 += g_s[:, None, None] * c2_cum[pos]

        S0_safe = np.maximum(S0, 1e-300)
        xbar = S1 / S0_safe[:, None]
        ll = float(np.dot(d_s, eta) - np.dot(d_m, np.log(S0_safe)))
        score = (d_s @ X_c) - (d_m @ xbar)
        cov_m = (S2 / S0_safe[:, None, None]) - (xbar[:, :, None] * xbar[:, None, :])
        H_mat = np.einsum("m,mij->ij", d_m, cov_m)
        H_mat = 0.5 * (H_mat + H_mat.T)
        return ll, w, S0_safe, xbar, score, H_mat, clipped, max_eta

    def _state_finite(
        b_v: np.ndarray, ll_v: float, me_v: float, sc_v: np.ndarray, h_v: np.ndarray
    ) -> bool:
        return bool(
            np.isfinite(ll_v)
            and np.isfinite(me_v)
            and np.all(np.isfinite(b_v))
            and np.all(np.isfinite(sc_v))
            and np.all(np.isfinite(h_v))
        )

    beta = np.asarray(beta_in, dtype=np.float64).copy().reshape(-1)
    ll, w, S0, xbar, score, H_mat, clipped, max_eta = _eval(beta)
    conv = _state_finite(beta, ll, max_eta, score, H_mat)
    if fit_mle:
        conv = False
        eye_p = np.eye(p, dtype=np.float64)
        for _ in range(max_iter):
            if not _state_finite(beta, ll, max_eta, score, H_mat):
                conv = False
                break
            if float(np.max(np.abs(score))) < tol and not clipped:
                conv = True
                break
            hd_max = max(float(np.max(np.diag(H_mat))), 1.0)
            ridge = max(1e-11 * hd_max, 1e-13)
            try:
                step = np.linalg.solve(H_mat + ridge * eye_p, score)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H_mat + ridge * eye_p, score, rcond=None)[0]
            if not np.all(np.isfinite(step)):
                break
            dlp = X_c @ step
            if np.any(active) and not np.all(np.isfinite(dlp[active])):
                break
            max_lp = float(np.max(np.abs(dlp[active]))) if np.any(active) else 0.0
            if max_lp > 2.5:
                step *= 2.5 / max_lp
            alpha_ls = 1.0
            accepted = False
            for _ls in range(25):
                cand = beta + alpha_ls * step
                ll_c, w_c, S0_c, xb_c, sc_c, H_c, cl_c, me_c = _eval(cand)
                if _state_finite(cand, ll_c, me_c, sc_c, H_c) and ll_c >= ll - 1e-11 * max(1.0, abs(ll)):
                    beta, ll, w, S0, xbar, score, H_mat, clipped, max_eta = (
                        cand, ll_c, w_c, S0_c, xb_c, sc_c, H_c, cl_c, me_c
                    )
                    accepted = True
                    break
                alpha_ls *= 0.5
            if not accepted:
                break
            if (
                _state_finite(beta, ll, max_eta, score, H_mat)
                and (
                    float(np.max(np.abs(score))) < tol
                    or (float(np.max(np.abs(alpha_ls * step))) < tol and float(np.max(np.abs(score))) < 1e-5)
                )
                and not clipped
            ):
                conv = True
                break
        if (
            not _state_finite(beta, ll, max_eta, score, H_mat)
            or clipped
            or max_eta >= 18.0
            or float(np.max(np.abs(score))) > 1e-4
        ):
            conv = False

    res: dict[str, Any] = {
        "beta": beta,
        "loglik": float(ll),
        "score": score,
        "hessian": H_mat,
        "converged": bool(conv),
    }
    if return_residuals:
        dH0 = d_m / S0
        H0_pad = np.concatenate(([0.0], np.cumsum(dH0)))
        A0_pad = np.vstack([np.zeros((1, p), dtype=np.float64), np.cumsum(dH0[:, None] * xbar, axis=0)])
        H_G = np.zeros((S_G, M + 1), dtype=np.float64)
        A_G = np.zeros((S_G, M + 1, p), dtype=np.float64)
        for s in range(S_G):
            gdh = G_ev[s] * dH0
            H_G[s, :M] = np.cumsum(gdh[::-1])[::-1]
            A_G[s, :M, :] = np.cumsum((gdh[:, None] * xbar)[::-1], axis=0)[::-1]

        ig = np.where(st_s == 2, invG_i, 0.0)
        lam_i = w * (H0_pad[m_of_i] + ig * H_G[cs_of_i, m_of_i])
        m0_i = d_s - lam_i
        A_i = w[:, None] * (A0_pad[m_of_i] + ig[:, None] * A_G[cs_of_i, m_of_i, :])
        xbar_pad = np.vstack([np.zeros((1, p), dtype=np.float64), xbar])
        u_naive = X_c * m0_i[:, None] - d_s[:, None] * xbar_pad[m_of_i] + A_i
        psi_ipcw = _fg_eval_patient_ipcw_py(X_c, w, A_G, H_G, st_s, fg_km)
        res["u_naive"] = u_naive
        res["psi_ipcw"] = psi_ipcw
        res["u_fg"] = u_naive + psi_ipcw
    return res


def fit_finegray_single(
    X: Any,
    time: Any,
    status: Any,
    *,
    hospitals: Any | None = None,
    ipcw_stratify: bool = False,
    max_ipcw_weight: float = 50.0,
    primary_event: int = 1,
    competing_event: int = 2,
    offset: np.ndarray | None = None,
    beta_init: np.ndarray | None = None,
    fit_mle: bool = True,
    max_iter: int = 40,
    tol: float = 1e-11,
    backend: str = "auto",
) -> dict[str, Any]:
    """Fit or evaluate a single Fine-Gray competing-risks model in exact O(N) time.

    Returns exact partial log-likelihood, score, observed negative Hessian, parameter
    estimate `beta`, and patient-level `u_naive`, `psi_ipcw` (Fine & Gray 1999 eqs. 9-10),
    and `u_fg = u_naive + psi_ipcw` in the caller's original patient order.
    """
    if backend not in ("auto", "native", "python"):
        raise ValueError(f"backend must be 'auto', 'native', or 'python', got {backend!r}.")
    if isinstance(max_ipcw_weight, (bool, np.bool_)) or np.isnan(float(max_ipcw_weight)) or float(max_ipcw_weight) < 1.0:
        raise ValueError(f"max_ipcw_weight must be >= 1.0 (or +inf), got {max_ipcw_weight!r}.")
    X_in = np.asarray(X, dtype=np.float64)
    if X_in.ndim == 1:
        X_in = X_in[:, None]
    elif X_in.ndim != 2:
        raise ValueError(f"X must be 1-D or 2-D, got shape {X_in.shape}.")
    N, p = X_in.shape
    t_in = np.asarray(time, dtype=np.float64).reshape(-1)
    if t_in.shape != (N,) or not np.all(np.isfinite(t_in)) or np.any(t_in < 0.0):
        raise ValueError(f"time must be finite, non-negative, and length N={N}.")
    st_in = _normalize_competing_status(status, N, primary_event=primary_event, competing_event=competing_event)
    if hospitals is not None:
        h_levels, h_codes = factor_ids(hospitals, "hospitals")
        if len(h_codes) != N:
            raise ValueError(f"hospitals length ({len(h_codes)}) must match N={N}.")
        H = len(h_levels)
    else:
        if ipcw_stratify:
            raise ValueError("ipcw_stratify=True requires hospitals.")
        h_codes = np.zeros(N, dtype=np.int64)
        H = 1
    off_in = None if offset is None else np.asarray(offset, dtype=np.float64).reshape(-1)
    if off_in is not None and off_in.shape != (N,):
        raise ValueError(f"offset length ({off_in.shape[0]}) must match N={N}.")
    b0 = np.zeros(p, dtype=np.float64) if beta_init is None else np.asarray(beta_init, dtype=np.float64).reshape(-1)
    if b0.shape != (p,):
        raise ValueError(f"beta_init length ({b0.shape[0]}) must match p={p}.")

    ord_t = np.lexsort((st_in == 0, t_in))
    t_s = t_in[ord_t]
    st_s = st_in[ord_t]
    h_s = h_codes[ord_t]
    X_s = np.ascontiguousarray(X_in[ord_t], dtype=np.float64)
    off_s = None if off_in is None else np.ascontiguousarray(off_in[ord_t], dtype=np.float64)

    fg_km = _build_finegray_km_tables(
        t_s, st_s, h_s, H, ipcw_stratify=ipcw_stratify, max_ipcw_weight=max_ipcw_weight
    )
    if int(fg_km["M"]) == 0:
        raise ValueError("No primary events observed in status.")

    use_native = (backend in ("auto", "native")) and has_finegray_native()

    # Validate finite design, offset, and initial beta before native/Python dispatch (C-07)
    inputs_finite = (
        bool(np.all(np.isfinite(X_s)))
        and bool(np.all(np.isfinite(b0)))
        and (off_s is None or bool(np.all(np.isfinite(off_s))))
    )
    if not inputs_finite:
        nan_vec = np.full(p, np.nan, dtype=np.float64)
        nan_mat = np.full((p, p), np.nan, dtype=np.float64)
        nan_res = np.full((N, p), np.nan, dtype=np.float64)
        return {
            "beta": b0.copy(),
            "loglik": float("nan"),
            "score": nan_vec,
            "hessian": nan_mat,
            "converged": False,
            "u_naive": nan_res.copy(),
            "psi_ipcw": nan_res.copy(),
            "u_fg": nan_res.copy(),
            "n_ipcw_weights_capped": int(fg_km["n_ipcw_weights_capped"]),
            "g_km_min": float(fg_km["g_km_min"]),
            "backend": "native" if use_native else "python",
        }

    if use_native:
        core = finegray_eval_single_native(
            X_s, b0, st_s, fg_km["cs_of_i"], fg_km["first_ev_idx"], fg_km["m_of_i"],
            fg_km["d_m"], fg_km["G_ev"], fg_km["invG_i"], fg_km["c_stratum_off"],
            fg_km["c_cnt"], fg_km["n_c_risk"], fg_km["comp_end_idx"], fg_km["m_after_u"],
            fg_km["r_risk_i"], fg_km["r_cens_i"],
            offset=off_s, fit_mle=fit_mle, max_iter=max_iter, tol=tol, return_residuals=True,
        )
    else:
        core = _finegray_eval_single_python(
            X_s, b0, st_s, fg_km,
            offset=off_s, fit_mle=fit_mle, max_iter=max_iter, tol=tol, return_residuals=True,
        )

    # Restore original caller patient ordering for patient-level score residuals
    u_naive_orig = np.empty((N, p), dtype=np.float64)
    psi_ipcw_orig = np.empty((N, p), dtype=np.float64)
    u_naive_orig[ord_t] = core["u_naive"]
    psi_ipcw_orig[ord_t] = core["psi_ipcw"]
    return {
        "beta": core["beta"],
        "loglik": float(core["loglik"]),
        "score": core["score"],
        "hessian": core["hessian"],
        "converged": bool(core["converged"]),
        "u_naive": u_naive_orig,
        "psi_ipcw": psi_ipcw_orig,
        "u_fg": u_naive_orig + psi_ipcw_orig,
        "n_ipcw_weights_capped": int(fg_km["n_ipcw_weights_capped"]),
        "g_km_min": float(fg_km["g_km_min"]),
        "backend": "native" if use_native else "python",
    }


def _fit_null_finegray_laplace_frailty(
    t_s: np.ndarray,
    st_s: np.ndarray,
    Q_z: np.ndarray,
    h_s: np.ndarray,
    H: int,
    fg_km: dict[str, Any],
    *,
    tau2_fixed: float | None = None,
    tau2_max: float = 4.0,
    max_iter: int = 40,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Fit shared-baseline penalized Laplace hospital-frailty Fine-Gray null model (Spec 08.3).

    Reduces identically to `_fit_null_cox_laplace_frailty` when `sum(st_s == 2) == 0`.
    """
    N = t_s.size
    r = Q_z.shape[1]
    M = int(fg_km["M"])
    S_G = int(fg_km["S_G"])
    K_tot = int(fg_km["K_tot"])
    d_m = fg_km["d_m"]
    first_ev_idx = fg_km["first_ev_idx"]
    m_of_i = fg_km["m_of_i"]
    cs_of_i = fg_km["cs_of_i"]
    G_ev = fg_km["G_ev"]
    invG_i = fg_km["invG_i"]
    comp_by_stratum = fg_km["comp_by_stratum"]
    D_tot = float(np.sum(d_m))
    d_s = (st_s == 1).astype(np.float64)
    first0 = int(first_ev_idx[0]) if M > 0 else N
    stratum_pos_g = np.any(G_ev > 0.0, axis=1) if M > 0 else np.zeros(S_G, dtype=bool)
    active = (np.arange(N) >= first0) | ((st_s == 2) & stratum_pos_g[cs_of_i])
    ig_all = np.where(st_s == 2, invG_i, 0.0)

    valid_m = m_of_i >= 1
    b_m_valid = m_of_i[valid_m] - 1
    h_valid = h_s[valid_m]
    mh_idx = b_m_valid * H + h_valid

    # Per-hospital competing event index lists for O(N) prefix sums
    comp_all = np.flatnonzero(st_s == 2).astype(np.int64)
    comp_pos_ev = np.searchsorted(comp_all, first_ev_idx, side="left") if comp_all.size > 0 else np.zeros(M, dtype=np.int64)
    H_ind = np.zeros((N, H), dtype=np.float64)
    H_ind[np.arange(N), h_s] = 1.0
    s_of_h = np.arange(H, dtype=np.int64) if S_G == H else np.zeros(H, dtype=np.int64)

    def _eval_pen(gam: np.ndarray, u_vec: np.ndarray, tau2: float):
        lp = (Q_z @ gam) if r > 0 else np.zeros(N, dtype=np.float64)
        if tau2 > 0.0:
            lp = lp + u_vec[h_s]
        max_eta = float(np.max(np.abs(lp[active]))) if np.any(active) else 0.0
        clipped = bool(max_eta >= 29.5)
        eta = np.where(active, np.clip(lp, -30.0, 30.0), 0.0)
        w = np.where(active, np.exp(eta), 0.0)

        W_mh = np.bincount(mh_idx, weights=w[valid_m], minlength=M * H).reshape(M, H)
        S0_mh = np.cumsum(W_mh[::-1], axis=0)[::-1]
        if comp_all.size > 0:
            wk_all = w[comp_all] * invG_i[comp_all]
            # Prefix sum per hospital
            C0_mh_cum = np.vstack([
                np.zeros((1, H), dtype=np.float64),
                np.cumsum(wk_all[:, None] * H_ind[comp_all], axis=0),
            ])
            C0_mh = C0_mh_cum[comp_pos_ev]  # (M, H)
            S0_mh = S0_mh + G_ev[s_of_h, :].T * C0_mh
        S0 = np.maximum(np.sum(S0_mh, axis=1), 1e-300)
        Pi = S0_mh / S0[:, None]

        ll_fg = float(np.dot(d_s, eta) - np.dot(d_m, np.log(S0)))
        u_norm2 = float(np.dot(u_vec, u_vec))
        pen = (0.5 * u_norm2 / tau2) if (tau2 > 1e-14 and u_norm2 > 0.0) else 0.0
        ll_pen = ll_fg - pen

        dH0 = d_m / S0
        H0_pad = np.concatenate(([0.0], np.cumsum(dH0)))
        H_G = np.zeros((S_G, M + 1), dtype=np.float64)
        for s in range(S_G):
            gdh = G_ev[s] * dH0
            H_G[s, :M] = np.cumsum(gdh[::-1])[::-1]

        Lam_i = w * (H0_pad[m_of_i] + ig_all * H_G[cs_of_i, m_of_i])
        M_i = d_s - Lam_i

        M_hosp = np.bincount(h_s, weights=M_i, minlength=H).astype(np.float64)
        Lam_hosp = np.bincount(h_s, weights=Lam_i, minlength=H).astype(np.float64)
        I_uu = np.diag(Lam_hosp) - (Pi.T * d_m[None, :]) @ Pi
        I_uu = 0.5 * (I_uu + I_uu.T)

        if r > 0:
            S1_z = np.cumsum((Q_z * w[:, None])[::-1], axis=0)[::-1][first_ev_idx]
            for s in range(S_G):
                comp_s = comp_by_stratum[s]
                if comp_s.size == 0:
                    continue
                wk_s = w[comp_s] * invG_i[comp_s]
                pos_s = np.searchsorted(comp_s, first_ev_idx, side="left")
                c1z = np.vstack([
                    np.zeros((1, r), dtype=np.float64),
                    np.cumsum(wk_s[:, None] * Q_z[comp_s], axis=0),
                ])
                S1_z = S1_z + G_ev[s][:, None] * c1z[pos_s]
            Zbar = S1_z / S0[:, None]
            grad_z = M_i @ Q_z
            I_zz = (Q_z.T * Lam_i[None, :]) @ Q_z - (Zbar.T * d_m[None, :]) @ Zbar
            I_zz = 0.5 * (I_zz + I_zz.T)
            A_z0_pad = np.vstack([np.zeros((1, r), dtype=np.float64), np.cumsum(dH0[:, None] * Zbar, axis=0)])
            A_zG = np.zeros((S_G, M + 1, r), dtype=np.float64)
            for s in range(S_G):
                gdh = G_ev[s] * dH0
                A_zG[s, :M, :] = np.cumsum((gdh[:, None] * Zbar)[::-1], axis=0)[::-1]
            A_zi = w[:, None] * (A_z0_pad[m_of_i] + ig_all[:, None] * A_zG[cs_of_i, m_of_i, :])
            D_z0 = Lam_i[:, None] * Q_z - A_zi
            I_uz = np.empty((H, r), dtype=np.float64)
            for k in range(r):
                I_uz[:, k] = np.bincount(h_s, weights=D_z0[:, k], minlength=H)
        else:
            Zbar = np.zeros((M, 0), dtype=np.float64)
            grad_z = np.zeros(0, dtype=np.float64)
            I_zz = np.zeros((0, 0), dtype=np.float64)
            A_z0_pad = np.zeros((M + 1, 0), dtype=np.float64)
            A_zG = np.zeros((S_G, M + 1, 0), dtype=np.float64)
            A_zi = np.zeros((N, 0), dtype=np.float64)
            D_z0 = np.zeros((N, 0), dtype=np.float64)
            I_uz = np.zeros((H, 0), dtype=np.float64)

        grad_u = (M_hosp - u_vec / tau2) if tau2 > 0.0 else np.zeros(H, dtype=np.float64)
        return (
            ll_pen, ll_fg, w, S0, Pi, dH0, H0_pad, H_G, Lam_i, M_i, M_hosp, Lam_hosp,
            Zbar, A_z0_pad, A_zG, A_zi, D_z0, grad_z, grad_u, I_zz, I_uu, I_uz, clipped, max_eta,
        )

    def _solve_at_tau2(
        tau2: float,
        gam_init: np.ndarray | None = None,
        u_init: np.ndarray | None = None,
    ) -> dict[str, Any]:
        gam = np.zeros(r, dtype=np.float64) if gam_init is None else gam_init.copy()
        u_vec = np.zeros(H, dtype=np.float64) if (u_init is None or tau2 <= 0.0) else u_init.copy()
        res = _eval_pen(gam, u_vec, tau2)
        ll_pen = res[0]
        converged = True

        if tau2 <= 0.0:
            if r > 0:
                converged = False
                for _ in range(max_iter):
                    grad_z, I_zz, clipped = res[17], res[19], res[22]
                    if float(np.max(np.abs(grad_z))) < tol and not clipped:
                        converged = True
                        break
                    ez = np.linalg.eigvalsh(I_zz)
                    ridge = max(1e-10 * max(float(np.max(ez)), 1.0), 1e-12)
                    try:
                        step_z = np.linalg.solve(I_zz + ridge * np.eye(r, dtype=np.float64), grad_z)
                    except np.linalg.LinAlgError:
                        step_z = np.linalg.lstsq(I_zz + ridge * np.eye(r, dtype=np.float64), grad_z, rcond=None)[0]
                    dlp = Q_z @ step_z
                    max_lp = float(np.max(np.abs(dlp[active]))) if np.any(active) else 0.0
                    if max_lp > 2.5:
                        step_z *= 2.5 / max_lp
                    alpha_ls = 1.0
                    accepted = False
                    for _ls in range(25):
                        cand_g = gam + alpha_ls * step_z
                        cand = _eval_pen(cand_g, u_vec, 0.0)
                        if np.isfinite(cand[0]) and cand[0] >= ll_pen - 1e-12:
                            gam, res, ll_pen = cand_g, cand, cand[0]
                            accepted = True
                            break
                        alpha_ls *= 0.5
                    if not accepted:
                        break
                    if float(np.max(np.abs(alpha_ls * step_z))) < tol and float(np.max(np.abs(res[17]))) < 1e-5 and not res[22]:
                        converged = True
                        break
                ez_f = np.linalg.eigvalsh(res[19])
                min_ez = float(np.min(ez_f)) if ez_f.size else 0.0
                max_ez = float(np.max(ez_f)) if ez_f.size else 0.0
                if (
                    not np.isfinite(res[0])
                    or not np.isfinite(res[1])
                    or not np.isfinite(res[23])
                    or not np.all(np.isfinite(res[17]))
                    or not np.all(np.isfinite(res[19]))
                    or res[22]
                    or res[23] >= 18.0
                    or float(np.max(np.abs(res[17]))) > 1e-4
                    or max_ez <= 1e-6 * max(D_tot, 1.0)
                    or min_ez <= 1e-8 * max_ez
                ):
                    converged = False
        else:
            tau = math.sqrt(tau2)
            converged = False
            dim = r + H
            for _ in range(max_iter):
                grad_z, grad_u, I_zz, I_uu, I_uz, clipped = res[17], res[18], res[19], res[20], res[21], res[22]
                g_sc = np.concatenate([grad_z, tau * grad_u]) if r > 0 else (tau * grad_u)
                g_raw_max = max(
                    float(np.max(np.abs(grad_z))) if r > 0 else 0.0,
                    float(np.max(np.abs(grad_u))),
                )
                if g_raw_max < tol and not clipped:
                    converged = True
                    break
                K_sc = np.empty((dim, dim), dtype=np.float64)
                if r > 0:
                    K_sc[:r, :r] = I_zz
                    K_sc[:r, r:] = tau * I_uz.T
                    K_sc[r:, :r] = tau * I_uz
                K_sc[r:, r:] = tau2 * I_uu + np.eye(H, dtype=np.float64)
                K_sc = 0.5 * (K_sc + K_sc.T)
                ek = np.linalg.eigvalsh(K_sc)
                ridge = max(1e-11 * max(float(np.max(ek)), 1.0), 1e-12)
                K_reg = K_sc + ridge * np.eye(dim, dtype=np.float64)
                try:
                    step_sc = np.linalg.solve(K_reg, g_sc)
                except np.linalg.LinAlgError:
                    step_sc = np.linalg.lstsq(K_reg, g_sc, rcond=None)[0]
                step_z = step_sc[:r] if r > 0 else np.zeros(0, dtype=np.float64)
                step_u = tau * step_sc[r:]
                dlp = (Q_z @ step_z) + step_u[h_s] if r > 0 else step_u[h_s]
                max_lp = float(np.max(np.abs(dlp[active]))) if np.any(active) else 0.0
                if max_lp > 2.5:
                    scale_s = 2.5 / max_lp
                    step_z = step_z * scale_s
                    step_u = step_u * scale_s

                alpha_ls = 1.0
                accepted = False
                for _ls in range(25):
                    cand_g = gam + alpha_ls * step_z
                    cand_u = u_vec + alpha_ls * step_u
                    cand = _eval_pen(cand_g, cand_u, tau2)
                    if np.isfinite(cand[0]) and cand[0] >= ll_pen - 1e-12:
                        gam, u_vec, res, ll_pen = cand_g, cand_u, cand, cand[0]
                        accepted = True
                        break
                    alpha_ls *= 0.5
                if not accepted:
                    break
                step_max = max(
                    float(np.max(np.abs(alpha_ls * step_z))) if r > 0 else 0.0,
                    float(np.max(np.abs(alpha_ls * step_u))),
                )
                g_after = max(
                    float(np.max(np.abs(res[17]))) if r > 0 else 0.0,
                    float(np.max(np.abs(res[18]))),
                )
                if step_max < tol and g_after < 1e-5 and not res[22]:
                    converged = True
                    break

            g_fin = max(
                float(np.max(np.abs(res[17]))) if r > 0 else 0.0,
                float(np.max(np.abs(res[18]))),
            )
            if (
                not np.isfinite(res[0])
                or not np.isfinite(res[1])
                or not np.isfinite(res[23])
                or not np.isfinite(g_fin)
                or (r > 0 and not np.all(np.isfinite(res[19])))
                or not np.all(np.isfinite(res[20]))
                or res[22]
                or res[23] >= 18.0
                or g_fin > 1e-4
            ):
                converged = False
            if r > 0:
                ez_f = np.linalg.eigvalsh(res[19])
                if float(np.max(ez_f)) <= 1e-6 * max(D_tot, 1.0) or float(np.min(ez_f)) <= 1e-8 * float(np.max(ez_f)):
                    converged = False

        I_zz_f, I_uu_f, I_uz_f = res[19], res[20], res[21]
        if r > 0:
            ez_l = np.linalg.eigvalsh(I_zz_f)
            ez_max = max(float(np.max(ez_l)), 1e-300)
            pos_z = ez_l > 1e-12 * ez_max
            logdet_zz = float(np.sum(np.log(ez_l[pos_z]))) if np.any(pos_z) else 0.0
            I_zz_pinv = np.linalg.pinv(I_zz_f, rcond=1e-12, hermitian=True)
            I_uu_tilde = I_uu_f - I_uz_f @ I_zz_pinv @ I_uz_f.T
        else:
            logdet_zz = 0.0
            I_zz_pinv = np.zeros((0, 0), dtype=np.float64)
            I_uu_tilde = I_uu_f
        I_uu_tilde = 0.5 * (I_uu_tilde + I_uu_tilde.T)
        if tau2 > 0.0:
            eigs_u = np.maximum(np.linalg.eigvalsh(I_uu_tilde), 0.0)
            logdet_u = float(np.sum(np.log1p(tau2 * eigs_u)))
        else:
            logdet_u = 0.0
        ll_lap = float(res[0] - 0.5 * logdet_zz - 0.5 * logdet_u)

        return {
            "tau2": float(tau2),
            "gamma": gam,
            "u": u_vec,
            "converged": bool(converged),
            "ll_pen": float(res[0]),
            "ll_fg": float(res[1]),
            "ll_lap": ll_lap,
            "w": res[2],
            "S0": res[3],
            "Pi": res[4],
            "dH0": res[5],
            "H0_pad": res[6],
            "H_G": res[7],
            "Lam_i": res[8],
            "M_i": res[9],
            "M_hosp": res[10],
            "Lam_hosp": res[11],
            "Zbar": res[12],
            "A_z0_pad": res[13],
            "A_zG": res[14],
            "A_zi": res[15],
            "D_z0": res[16],
            "I_zz": I_zz_f,
            "I_zz_inv": I_zz_pinv,
            "I_uu": I_uu_f,
            "I_uz": I_uz_f,
            "I_uu_tilde": I_uu_tilde,
        }

    fit0 = _solve_at_tau2(0.0)
    ll_lap0 = fit0["ll_lap"]

    if tau2_fixed is not None:
        t2_val = float(tau2_fixed)
        best_fit = fit0 if t2_val <= 1e-14 else _solve_at_tau2(t2_val, fit0["gamma"], None)
    else:
        grid = [0.0, 1e-4, 5e-4, 2e-3, 1e-2, 3e-2, 0.08, 0.2, 0.5, 1.0, 2.0, 4.0]
        grid = [v for v in grid if v <= tau2_max + 1e-12]
        if not grid or grid[-1] < tau2_max - 1e-12:
            grid.append(float(tau2_max))
        grid_fits: list[dict[str, Any]] = [fit0]
        prev_g, prev_u = fit0["gamma"], np.zeros(H, dtype=np.float64)
        for t2 in grid[1:]:
            ft = _solve_at_tau2(t2, prev_g, prev_u)
            grid_fits.append(ft)
            if ft["converged"]:
                prev_g, prev_u = ft["gamma"], ft["u"]
        valid_fits = [(idx, ft) for idx, ft in enumerate(grid_fits) if ft["converged"] and math.isfinite(ft["ll_lap"])]
        if not valid_fits:
            best_fit = fit0
        else:
            best_idx, best_fit = max(valid_fits, key=lambda it: it[1]["ll_lap"])
            if tau2_max > 0.0:
                lo_b = grid[max(0, best_idx - 1)]
                hi_b = grid[min(len(grid) - 1, best_idx + 1)]
                if hi_b > lo_b + 1e-8:
                    cache_last = [best_fit["gamma"], best_fit["u"]]
                    best_holder = [best_fit]

                    def _obj(t2_cand: float) -> float:
                        if t2_cand <= 1e-12:
                            return ll_lap0
                        fc = _solve_at_tau2(t2_cand, cache_last[0], cache_last[1])
                        if not fc["converged"] or not math.isfinite(fc["ll_lap"]):
                            return -1e300
                        cache_last[0], cache_last[1] = fc["gamma"], fc["u"]
                        if fc["ll_lap"] > best_holder[0]["ll_lap"]:
                            best_holder[0] = fc
                        return fc["ll_lap"]

                    _brent_maximize_1d(_obj, lo_b, hi_b, tol=1e-6, max_iter=30)
                    best_fit = best_holder[0]
            if best_fit["tau2"] < 1e-7 or best_fit["ll_lap"] <= ll_lap0 + 1e-10:
                best_fit = fit0

    tau2_hat = best_fit["tau2"]
    w = best_fit["w"]
    dH0 = best_fit["dH0"]
    H_G = best_fit["H_G"]
    Pi = best_fit["Pi"]
    Zbar = best_fit["Zbar"]
    M_i = best_fit["M_i"]
    I_zz = best_fit["I_zz"]
    I_zz_inv = best_fit["I_zz_inv"]
    I_uu = best_fit["I_uu"]
    I_uz = best_fit["I_uz"]

    # Naive + IPCW hospital scores for gamma
    if r > 0:
        Zbar_pad = np.vstack([np.zeros((1, r), dtype=np.float64), Zbar])
        u_gamma_i = Q_z * M_i[:, None] - Zbar_pad[m_of_i] * d_s[:, None] + best_fit["A_zi"]
        U_hosp_gamma_naive = np.empty((H, r), dtype=np.float64)
        for k in range(r):
            U_hosp_gamma_naive[:, k] = np.bincount(h_s, weights=u_gamma_i[:, k], minlength=H)
        Psi_hosp_gamma = _fg_eval_hosp_ipcw_py(Q_z, w, best_fit["A_zG"], H_G, h_s, H, st_s, fg_km)
    else:
        U_hosp_gamma_naive = np.zeros((H, 0), dtype=np.float64)
        Psi_hosp_gamma = np.zeros((H, 0), dtype=np.float64)

    # Naive + IPCW hospital scores for frailty u_h (and between-hospital means via linearity)
    Pi_pad = np.vstack([np.zeros((1, H), dtype=np.float64), Pi])
    ev_hm = np.bincount(h_s * (M + 1) + m_of_i, weights=d_s, minlength=H * (M + 1)).reshape(H, M + 1)
    U_hosp_u_naive = np.diag(best_fit["M_hosp"] + best_fit["Lam_hosp"]) - I_uu - (ev_hm @ Pi_pad)
    if K_tot > 0 and comp_all.size > 0 and S_G != H:
        A_pi_G = np.zeros((S_G, M + 1, H), dtype=np.float64)
        for s in range(S_G):
            gdh = G_ev[s] * dH0
            A_pi_G[s, :M, :] = np.cumsum((gdh[:, None] * Pi)[::-1], axis=0)[::-1]
        Psi_hosp_u = _fg_eval_hosp_ipcw_py(H_ind, w, A_pi_G, H_G, h_s, H, st_s, fg_km)
    else:
        Psi_hosp_u = np.zeros((H, H), dtype=np.float64)

    # Precompute C0_le_u at null for O(N) Stage 0 IPCW
    C0_le_u_null = np.zeros(K_tot, dtype=np.float64)
    if K_tot > 0 and comp_all.size > 0:
        c_off = fg_km["c_stratum_off"]
        c_end = fg_km["comp_end_idx"]
        for s in range(S_G):
            c0_s, c1_s = int(c_off[s]), int(c_off[s + 1])
            comp_s = comp_by_stratum[s]
            if c1_s > c0_s and comp_s.size > 0:
                wk_s = w[comp_s] * invG_i[comp_s]
                c0_cum = np.concatenate(([0.0], np.cumsum(wk_s)))
                pos = np.searchsorted(comp_s, c_end[c0_s:c1_s], side="left")
                C0_le_u_null[c0_s:c1_s] = c0_cum[pos]

    if tau2_hat > 0.0:
        tau = math.sqrt(tau2_hat)
        dim0 = r + H
        K_sc = np.empty((dim0, dim0), dtype=np.float64)
        if r > 0:
            K_sc[:r, :r] = I_zz
            K_sc[:r, r:] = tau * I_uz.T
            K_sc[r:, :r] = tau * I_uz
        K_sc[r:, r:] = tau2_hat * I_uu + np.eye(H, dtype=np.float64)
        K_sc = 0.5 * (K_sc + K_sc.T)
        K_sc_e, K_sc_U = np.linalg.eigh(K_sc)
        k_tol = 1e-12 * max(float(K_sc_e[-1]), 1e-300)
        k_inv_e = np.where(K_sc_e > k_tol, 1.0 / np.where(K_sc_e > k_tol, K_sc_e, 1.0), 0.0)
        K_sc_pinv = (K_sc_U * k_inv_e[None, :]) @ K_sc_U.T
        d_scale = (
            np.concatenate([np.ones(r, dtype=np.float64), np.full(H, tau, dtype=np.float64)])
            if r > 0
            else np.full(H, tau, dtype=np.float64)
        )
        K_base_pinv = (d_scale[:, None] * K_sc_pinv) * d_scale[None, :]
        K_base_pinv = 0.5 * (K_base_pinv + K_base_pinv.T)
        C_base_from_m = np.vstack([I_uz.T, I_uu]) if r > 0 else I_uu
        U_hosp_u_pen_naive = U_hosp_u_naive - np.diag(best_fit["u"] / tau2_hat)
        U_hosp_base_naive = np.hstack([U_hosp_gamma_naive, U_hosp_u_pen_naive]) if r > 0 else U_hosp_u_pen_naive
        Psi_hosp_base = np.hstack([Psi_hosp_gamma, Psi_hosp_u]) if r > 0 else Psi_hosp_u
    else:
        K_base_pinv = I_zz_inv
        C_base_from_m = I_uz.T
        U_hosp_base_naive = U_hosp_gamma_naive
        Psi_hosp_base = Psi_hosp_gamma

    best_fit.update(
        {
            "ll_lap0": float(ll_lap0),
            "U_hosp_gamma_naive": U_hosp_gamma_naive,
            "Psi_hosp_gamma": Psi_hosp_gamma,
            "U_hosp_u_naive": U_hosp_u_naive,
            "Psi_hosp_u": Psi_hosp_u,
            "U_hosp_base_naive": U_hosp_base_naive,
            "Psi_hosp_base": Psi_hosp_base,
            "K_base_pinv": K_base_pinv,
            "C_base_from_m": C_base_from_m,
            "C0_le_u_null": C0_le_u_null,
        }
    )
    return best_fit


def _polish_finegray_stage_a_python(
    x_w: np.ndarray,
    m_b_h: np.ndarray,
    Q_z: np.ndarray,
    h_s: np.ndarray,
    H: int,
    st_s: np.ndarray,
    fg_km: dict[str, Any],
    tau2_hat: float,
    beta_b_init: float,
    gamma_init: np.ndarray,
    u_init: np.ndarray,
    max_iter: int = 12,
) -> dict[str, Any] | None:
    """Exact pure-NumPy O(N) Fine-Gray restricted-null Stage A Newton polish."""
    N = x_w.size
    r = Q_z.shape[1]
    M = int(fg_km["M"])
    S_G = int(fg_km["S_G"])
    K_tot = int(fg_km["K_tot"])
    d_m = fg_km["d_m"]
    first_ev_idx = fg_km["first_ev_idx"]
    m_of_i = fg_km["m_of_i"]
    cs_of_i = fg_km["cs_of_i"]
    G_ev = fg_km["G_ev"]
    invG_i = fg_km["invG_i"]
    comp_by_stratum = fg_km["comp_by_stratum"]
    d_s = (st_s == 1).astype(np.float64)
    first0 = int(first_ev_idx[0]) if M > 0 else N
    stratum_pos_g = np.any(G_ev > 0.0, axis=1) if M > 0 else np.zeros(S_G, dtype=bool)
    active = (np.arange(N) >= first0) | ((st_s == 2) & stratum_pos_g[cs_of_i])
    ig_all = np.where(st_s == 2, invG_i, 0.0)
    x_b_i = m_b_h[h_s]

    valid_m = m_of_i >= 1
    mh_idx = (m_of_i[valid_m] - 1) * H + h_s[valid_m]
    comp_all = np.flatnonzero(st_s == 2).astype(np.int64)
    comp_pos_ev = np.searchsorted(comp_all, first_ev_idx, side="left") if comp_all.size > 0 else np.zeros(M, dtype=np.int64)
    H_ind = np.zeros((N, H), dtype=np.float64)
    H_ind[np.arange(N), h_s] = 1.0
    s_of_h = np.arange(H, dtype=np.int64) if S_G == H else np.zeros(H, dtype=np.int64)

    use_u = tau2_hat > 0.0
    tau = math.sqrt(tau2_hat) if use_u else 0.0
    dim = 1 + r + (H if use_u else 0)
    beta_b = float(beta_b_init)
    gam = gamma_init.copy()
    u_vec = u_init.copy() if use_u else np.zeros(H, dtype=np.float64)

    def _eval(bb: float, gm: np.ndarray, uv: np.ndarray):
        lp = bb * x_b_i
        if r > 0:
            lp = lp + Q_z @ gm
        if use_u:
            lp = lp + uv[h_s]
        max_eta = float(np.max(np.abs(lp[active]))) if np.any(active) else 0.0
        clipped = bool(max_eta >= 29.5)
        eta = np.where(active, np.clip(lp, -30.0, 30.0), 0.0)
        w = np.where(active, np.exp(eta), 0.0)

        W_mh = np.bincount(mh_idx, weights=w[valid_m], minlength=M * H).reshape(M, H)
        S0_mh = np.cumsum(W_mh[::-1], axis=0)[::-1]
        if comp_all.size > 0:
            wk_all = w[comp_all] * invG_i[comp_all]
            C0_mh_cum = np.vstack([np.zeros((1, H)), np.cumsum(wk_all[:, None] * H_ind[comp_all], axis=0)])
            S0_mh = S0_mh + G_ev[s_of_h, :].T * C0_mh_cum[comp_pos_ev]
        S0 = np.maximum(np.sum(S0_mh, axis=1), 1e-300)
        Pi = S0_mh / S0[:, None]
        ll_fg = float(np.dot(d_s, eta) - np.dot(d_m, np.log(S0)))
        ll_pen = ll_fg - ((0.5 / tau2_hat) * float(np.dot(uv, uv)) if use_u else 0.0)

        dH0 = d_m / S0
        H0_pad = np.concatenate(([0.0], np.cumsum(dH0)))
        H_G = np.zeros((S_G, M + 1), dtype=np.float64)
        for s in range(S_G):
            H_G[s, :M] = np.cumsum((G_ev[s] * dH0)[::-1])[::-1]
        Lam0 = w * (H0_pad[m_of_i] + ig_all * H_G[cs_of_i, m_of_i])
        M0_i = d_s - Lam0
        M_hosp = np.bincount(h_s, weights=M0_i, minlength=H).astype(np.float64)
        Lam_hosp = np.bincount(h_s, weights=Lam0, minlength=H).astype(np.float64)
        I_uu = np.diag(Lam_hosp) - (Pi.T * d_m[None, :]) @ Pi
        I_uu = 0.5 * (I_uu + I_uu.T)

        g_b = float(np.dot(m_b_h, M_hosp))
        I_bu = I_uu @ m_b_h
        I_bb = float(np.dot(m_b_h, I_bu))

        if r > 0:
            S1_z = np.cumsum((Q_z * w[:, None])[::-1], axis=0)[::-1][first_ev_idx]
            for s in range(S_G):
                comp_s = comp_by_stratum[s]
                if comp_s.size == 0:
                    continue
                wk_s = w[comp_s] * invG_i[comp_s]
                pos_s = np.searchsorted(comp_s, first_ev_idx, side="left")
                c1z = np.vstack([np.zeros((1, r)), np.cumsum(wk_s[:, None] * Q_z[comp_s], axis=0)])
                S1_z = S1_z + G_ev[s][:, None] * c1z[pos_s]
            Zbar = S1_z / S0[:, None]
            g_z = M0_i @ Q_z
            I_zz = (Q_z.T * Lam0[None, :]) @ Q_z - (Zbar.T * d_m[None, :]) @ Zbar
            I_zz = 0.5 * (I_zz + I_zz.T)
            A_z0_pad = np.vstack([np.zeros((1, r)), np.cumsum(dH0[:, None] * Zbar, axis=0)])
            A_zG = np.zeros((S_G, M + 1, r), dtype=np.float64)
            for s in range(S_G):
                A_zG[s, :M, :] = np.cumsum(((G_ev[s] * dH0)[:, None] * Zbar)[::-1], axis=0)[::-1]
            A_zi = w[:, None] * (A_z0_pad[m_of_i] + ig_all[:, None] * A_zG[cs_of_i, m_of_i, :])
            D_z0 = Lam0[:, None] * Q_z - A_zi
            I_uz = np.empty((H, r), dtype=np.float64)
            for k in range(r):
                I_uz[:, k] = np.bincount(h_s, weights=D_z0[:, k], minlength=H)
            I_bz = I_uz.T @ m_b_h
        else:
            Zbar = np.zeros((M, 0), dtype=np.float64)
            g_z = np.zeros(0, dtype=np.float64)
            I_zz = np.zeros((0, 0), dtype=np.float64)
            A_z0_pad = np.zeros((M + 1, 0), dtype=np.float64)
            A_zG = np.zeros((S_G, M + 1, 0), dtype=np.float64)
            A_zi = np.zeros((N, 0), dtype=np.float64)
            D_z0 = np.zeros((N, 0), dtype=np.float64)
            I_uz = np.zeros((H, 0), dtype=np.float64)
            I_bz = np.zeros(0, dtype=np.float64)

        g_u = (M_hosp - uv / tau2_hat) if use_u else np.zeros(0, dtype=np.float64)
        K_sc = np.zeros((dim, dim), dtype=np.float64)
        K_sc[0, 0] = I_bb
        if r > 0:
            K_sc[0, 1 : 1 + r] = I_bz
            K_sc[1 : 1 + r, 0] = I_bz
            K_sc[1 : 1 + r, 1 : 1 + r] = I_zz
        if use_u:
            K_sc[0, 1 + r :] = tau * I_bu
            K_sc[1 + r :, 0] = tau * I_bu
            if r > 0:
                K_sc[1 : 1 + r, 1 + r :] = tau * I_uz.T
                K_sc[1 + r :, 1 : 1 + r] = tau * I_uz
            K_sc[1 + r :, 1 + r :] = tau2_hat * I_uu + np.eye(H, dtype=np.float64)
        K_sc = 0.5 * (K_sc + K_sc.T)
        g_sc = np.concatenate([[g_b], g_z, tau * g_u]) if use_u else np.concatenate([[g_b], g_z])
        g_raw = max(
            abs(g_b),
            float(np.max(np.abs(g_z))) if r > 0 else 0.0,
            float(np.max(np.abs(g_u))) if use_u else 0.0,
        )
        return (
            ll_pen, ll_fg, w, S0, Pi, dH0, H0_pad, H_G, Lam0, M0_i, M_hosp, Lam_hosp,
            Zbar, A_zG, A_zi, D_z0, I_uu, K_sc, g_sc, g_raw, clipped, max_eta,
        )

    st = _eval(beta_b, gam, u_vec)
    ll = st[0]
    eye_d = np.eye(dim, dtype=np.float64)
    for _ in range(max_iter):
        if st[19] < 1e-10 and not st[20]:
            break
        K_sc, g_sc = st[17], st[18]
        ridge = max(1e-10 * max(float(np.max(np.diag(K_sc))), 1.0), 1e-12)
        try:
            step = np.linalg.solve(K_sc + ridge * eye_d, g_sc)
        except np.linalg.LinAlgError:
            return None
        db = float(step[0])
        dg = step[1 : 1 + r] if r > 0 else np.zeros(0, dtype=np.float64)
        du = (tau * step[1 + r :]) if use_u else np.zeros(H, dtype=np.float64)
        dlp = db * x_b_i + (Q_z @ dg if r > 0 else 0.0) + (du[h_s] if use_u else 0.0)
        ml = float(np.max(np.abs(dlp[active]))) if np.any(active) else 0.0
        if ml > 2.5:
            sc = 2.5 / ml
            db *= sc
            dg = dg * sc
            du = du * sc
        alpha_ls = 1.0
        accepted = False
        for _ls in range(15):
            cb, cg, cu = beta_b + alpha_ls * db, gam + alpha_ls * dg, u_vec + alpha_ls * du
            cand = _eval(cb, cg, cu)
            if np.isfinite(cand[0]) and cand[0] >= ll - 1e-11 * max(1.0, abs(ll)):
                beta_b, gam, u_vec, st, ll = cb, cg, cu, cand, cand[0]
                accepted = True
                break
            alpha_ls *= 0.5
        if not accepted:
            break
        smax = max(
            abs(alpha_ls * db),
            float(np.max(np.abs(alpha_ls * dg))) if r > 0 else 0.0,
            float(np.max(np.abs(alpha_ls * du))) if use_u else 0.0,
        )
        if smax < 1e-8 and st[19] < 1e-8:
            break

    if st[20] or st[21] >= 18.0 or st[19] > 1e-4:
        return None

    ll_fg, w, S0, Pi, dH0, H0_pad, H_G, Lam0, M0_i, M_hosp, Lam_hosp, Zbar, A_zG, A_zi, D_z0, I_uu, K_sc = (
        st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8], st[9], st[10], st[11],
        st[12], st[13], st[14], st[15], st[16], st[17],
    )
    K_sc_pinv = np.linalg.pinv(K_sc, rcond=1e-12, hermitian=True)
    d_sc = np.concatenate([[1.0], np.ones(r), np.full(H, tau)]) if use_u else np.ones(1 + r, dtype=np.float64)
    K_nn_pinv = (d_sc[:, None] * K_sc_pinv) * d_sc[None, :]

    S1_x = np.cumsum((x_w * w)[::-1])[::-1][first_ev_idx]
    for s in range(S_G):
        comp_s = comp_by_stratum[s]
        if comp_s.size == 0:
            continue
        pos_s = np.searchsorted(comp_s, first_ev_idx, side="left")
        c1x = np.concatenate(([0.0], np.cumsum(x_w[comp_s] * w[comp_s] * invG_i[comp_s])))
        S1_x = S1_x + G_ev[s] * c1x[pos_s]
    xbar = S1_x / S0
    xbar_pad = np.concatenate(([0.0], xbar))
    A0_pad = np.concatenate(([0.0], np.cumsum(xbar * dH0)))
    B0_pad = np.concatenate(([0.0], np.cumsum((xbar * xbar) * dH0)))
    A_G = np.zeros((S_G, M + 1), dtype=np.float64)
    B_G = np.zeros((S_G, M + 1), dtype=np.float64)
    for s in range(S_G):
        gdh = G_ev[s] * dH0
        A_G[s, :M] = np.cumsum((gdh * xbar)[::-1])[::-1]
        B_G[s, :M] = np.cumsum((gdh * xbar * xbar)[::-1])[::-1]

    A_i = w * (A0_pad[m_of_i] + ig_all * A_G[cs_of_i, m_of_i])
    B_i = w * (B0_pad[m_of_i] + ig_all * B_G[cs_of_i, m_of_i])
    U_w0 = float(np.dot(x_w, M0_i))
    I_ww = float(np.dot(Lam0, x_w * x_w) - np.dot(d_m, xbar * xbar))
    I_wu = np.bincount(h_s, weights=(Lam0 * x_w - A_i), minlength=H).astype(np.float64)
    I_wn = np.zeros(dim, dtype=np.float64)
    I_wn[0] = float(np.dot(m_b_h, I_wu))
    if r > 0:
        I_wn[1 : 1 + r] = x_w @ D_z0
    if use_u:
        I_wn[1 + r :] = I_wu
    proj = K_nn_pinv @ I_wn
    I_prof = I_ww - float(np.dot(I_wn, proj))
    if not (I_prof > 1e-8):
        return None
    bw = U_w0 / I_prof

    u_w_i = x_w * M0_i - d_s * xbar_pad[m_of_i] + A_i
    h_ww_i = Lam0 * (x_w * x_w) - 2.0 * x_w * A_i + B_i
    U_h_w_naive = np.bincount(h_s, weights=u_w_i, minlength=H).astype(np.float64)
    H_h_ww = np.bincount(h_s, weights=h_ww_i, minlength=H).astype(np.float64)
    psi_h_w = _fg_eval_hosp_ipcw_py(x_w[:, None], w, A_G[:, :, None], H_G, h_s, H, st_s, fg_km)[:, 0]

    Pi_pad = np.vstack([np.zeros((1, H), dtype=np.float64), Pi])
    ev_hm = np.bincount(h_s * (M + 1) + m_of_i, weights=d_s, minlength=H * (M + 1)).reshape(H, M + 1)
    U_h_u_naive = np.diag(M_hosp + Lam_hosp) - I_uu - (ev_hm @ Pi_pad)
    U_h_nuis = np.zeros((H, dim), dtype=np.float64)
    Psi_h_nuis = np.zeros((H, dim), dtype=np.float64)
    U_h_nuis[:, 0] = U_h_u_naive @ m_b_h
    if r > 0:
        Zbar_pad = np.vstack([np.zeros((1, r), dtype=np.float64), Zbar])
        ug_i = Q_z * M0_i[:, None] - Zbar_pad[m_of_i] * d_s[:, None] + A_zi
        for k in range(r):
            U_h_nuis[:, 1 + k] = np.bincount(h_s, weights=ug_i[:, k], minlength=H)
    if use_u:
        U_h_nuis[:, 1 + r :] = U_h_u_naive - np.diag(u_vec / tau2_hat)

    if K_tot > 0 and comp_all.size > 0 and S_G != H:
        if use_u:
            A_pi_G = np.zeros((S_G, M + 1, H), dtype=np.float64)
            for s in range(S_G):
                A_pi_G[s, :M, :] = np.cumsum(((G_ev[s] * dH0)[:, None] * Pi)[::-1], axis=0)[::-1]
            Psi_h_u = _fg_eval_hosp_ipcw_py(H_ind, w, A_pi_G, H_G, h_s, H, st_s, fg_km)
            Psi_h_nuis[:, 0] = Psi_h_u @ m_b_h
            Psi_h_nuis[:, 1 + r :] = Psi_h_u
        else:
            xbar_b = Pi @ m_b_h
            A_bG = np.zeros((S_G, M + 1, 1), dtype=np.float64)
            for s in range(S_G):
                A_bG[s, :M, 0] = np.cumsum((G_ev[s] * dH0 * xbar_b)[::-1])[::-1]
            Psi_h_nuis[:, 0] = _fg_eval_hosp_ipcw_py(x_b_i[:, None], w, A_bG, H_G, h_s, H, st_s, fg_km)[:, 0]
        if r > 0:
            Psi_h_nuis[:, 1 : 1 + r] = _fg_eval_hosp_ipcw_py(Q_z, w, A_zG, H_G, h_s, H, st_s, fg_km)

    U_h_prof_naive = U_h_w_naive - U_h_nuis @ proj
    Psi_h_prof = psi_h_w - Psi_h_nuis @ proj
    U_h_prof = U_h_prof_naive + Psi_h_prof

    cr2 = _cr2_q_and_marginal_from_blocks(
        U_h_prof[None, :, None],
        H_h_ww[None, :, None, None],
        np.array([[[I_ww]]], dtype=np.float64),
        np.array([[[I_prof]]], dtype=np.float64),
        np.array([[bw]], dtype=np.float64),
        np.array([True], dtype=bool),
        is_already_fit=False,
    )
    if not bool(cr2["ok"][0]):
        return None
    return {
        "U_prof": U_w0,
        "I_prof": I_prof,
        "beta_w": bw,
        "beta_b": beta_b,
        "gamma": gam,
        "u": u_vec,
        "loglik": float(ll_fg),
        "cr2": cr2,
        "u_hosp_naive": U_h_prof_naive,
        "psi_hosp_ipcw": Psi_h_prof,
    }


def _polish_finegray_stage_b_python(
    x_w: np.ndarray,
    m_b_h: np.ndarray,
    has_b: bool,
    Q_z: np.ndarray,
    h_s: np.ndarray,
    H: int,
    st_s: np.ndarray,
    fg_km: dict[str, Any],
    tau2_hat: float,
    beta_w_init: float,
    beta_b_init: float,
    gamma_init: np.ndarray,
    u_init: np.ndarray,
    max_iter: int = 12,
    tol_b: float = 1e-8,
) -> dict[str, Any] | None:
    """Exact pure-NumPy O(N) Fine-Gray full joint Stage B Newton MLE polish."""
    N = x_w.size
    r = Q_z.shape[1]
    M = int(fg_km["M"])
    S_G = int(fg_km["S_G"])
    K_tot = int(fg_km["K_tot"])
    d_m = fg_km["d_m"]
    first_ev_idx = fg_km["first_ev_idx"]
    m_of_i = fg_km["m_of_i"]
    cs_of_i = fg_km["cs_of_i"]
    G_ev = fg_km["G_ev"]
    invG_i = fg_km["invG_i"]
    comp_by_stratum = fg_km["comp_by_stratum"]
    d_s = (st_s == 1).astype(np.float64)
    first0 = int(first_ev_idx[0]) if M > 0 else N
    stratum_pos_g = np.any(G_ev > 0.0, axis=1) if M > 0 else np.zeros(S_G, dtype=bool)
    active = (np.arange(N) >= first0) | ((st_s == 2) & stratum_pos_g[cs_of_i])
    ig_all = np.where(st_s == 2, invG_i, 0.0)

    use_u = tau2_hat > 0.0
    tau = math.sqrt(tau2_hat) if use_u else 0.0
    n_b = 1 if has_b else 0
    n_nuis = n_b + r + (H if use_u else 0)
    dim = 1 + n_nuis
    x_b_i = m_b_h[h_s] if has_b else np.zeros(N, dtype=np.float64)

    valid_m = m_of_i >= 1
    mh_idx = (m_of_i[valid_m] - 1) * H + h_s[valid_m]
    comp_all = np.flatnonzero(st_s == 2).astype(np.int64)
    comp_pos_ev = np.searchsorted(comp_all, first_ev_idx, side="left") if comp_all.size > 0 else np.zeros(M, dtype=np.int64)
    H_ind = np.zeros((N, H), dtype=np.float64)
    H_ind[np.arange(N), h_s] = 1.0
    s_of_h = np.arange(H, dtype=np.int64) if S_G == H else np.zeros(H, dtype=np.int64)

    bw = float(beta_w_init)
    bb = float(beta_b_init) if has_b else 0.0
    gam = gamma_init.copy()
    u_vec = u_init.copy() if use_u else np.zeros(H, dtype=np.float64)

    def _eval(bw_c: float, bb_c: float, gm_c: np.ndarray, uv_c: np.ndarray):
        lp = bw_c * x_w
        if has_b:
            lp = lp + bb_c * x_b_i
        if r > 0:
            lp = lp + Q_z @ gm_c
        if use_u:
            lp = lp + uv_c[h_s]
        max_eta = float(np.max(np.abs(lp[active]))) if np.any(active) else 0.0
        clipped = bool(max_eta >= 29.5)
        eta = np.where(active, np.clip(lp, -30.0, 30.0), 0.0)
        w = np.where(active, np.exp(eta), 0.0)

        W_mh = np.bincount(mh_idx, weights=w[valid_m], minlength=M * H).reshape(M, H)
        S0_mh = np.cumsum(W_mh[::-1], axis=0)[::-1]
        if comp_all.size > 0:
            wk_all = w[comp_all] * invG_i[comp_all]
            C0_mh_cum = np.vstack([np.zeros((1, H)), np.cumsum(wk_all[:, None] * H_ind[comp_all], axis=0)])
            S0_mh = S0_mh + G_ev[s_of_h, :].T * C0_mh_cum[comp_pos_ev]
        S0 = np.maximum(np.sum(S0_mh, axis=1), 1e-300)
        Pi = S0_mh / S0[:, None]
        ll_fg = float(np.dot(d_s, eta) - np.dot(d_m, np.log(S0)))
        ll_pen = ll_fg - ((0.5 / tau2_hat) * float(np.dot(uv_c, uv_c)) if use_u else 0.0)

        S1_x = np.cumsum((x_w * w)[::-1])[::-1][first_ev_idx]
        for s in range(S_G):
            comp_s = comp_by_stratum[s]
            if comp_s.size == 0:
                continue
            pos_s = np.searchsorted(comp_s, first_ev_idx, side="left")
            c1x = np.concatenate(([0.0], np.cumsum(x_w[comp_s] * w[comp_s] * invG_i[comp_s])))
            S1_x = S1_x + G_ev[s] * c1x[pos_s]
        xbar = S1_x / S0

        dH0 = d_m / S0
        H0_pad = np.concatenate(([0.0], np.cumsum(dH0)))
        H_G = np.zeros((S_G, M + 1), dtype=np.float64)
        for s in range(S_G):
            H_G[s, :M] = np.cumsum((G_ev[s] * dH0)[::-1])[::-1]
        Lam0 = w * (H0_pad[m_of_i] + ig_all * H_G[cs_of_i, m_of_i])
        M0_i = d_s - Lam0

        g_w = float(np.dot(x_w, M0_i))
        I_ww = float(np.dot(Lam0, x_w * x_w) - np.dot(d_m, xbar * xbar))
        M_hosp = np.bincount(h_s, weights=M0_i, minlength=H).astype(np.float64)
        Lam_hosp = np.bincount(h_s, weights=Lam0, minlength=H).astype(np.float64)
        I_uu = np.diag(Lam_hosp) - (Pi.T * d_m[None, :]) @ Pi
        I_uu = 0.5 * (I_uu + I_uu.T)
        I_wu = np.bincount(h_s, weights=(Lam0 * x_w), minlength=H).astype(np.float64) - (d_m * xbar) @ Pi

        if r > 0:
            S1_z = np.cumsum((Q_z * w[:, None])[::-1], axis=0)[::-1][first_ev_idx]
            for s in range(S_G):
                comp_s = comp_by_stratum[s]
                if comp_s.size == 0:
                    continue
                wk_s = w[comp_s] * invG_i[comp_s]
                pos_s = np.searchsorted(comp_s, first_ev_idx, side="left")
                c1z = np.vstack([np.zeros((1, r)), np.cumsum(wk_s[:, None] * Q_z[comp_s], axis=0)])
                S1_z = S1_z + G_ev[s][:, None] * c1z[pos_s]
            Zbar = S1_z / S0[:, None]
            g_z = M0_i @ Q_z
            I_zz = (Q_z.T * Lam0[None, :]) @ Q_z - (Zbar.T * d_m[None, :]) @ Zbar
            I_zz = 0.5 * (I_zz + I_zz.T)
            I_uz = (H_ind.T * Lam0[None, :]) @ Q_z - (Pi.T * d_m[None, :]) @ Zbar
            I_wz = (Lam0 * x_w) @ Q_z - (d_m * xbar) @ Zbar
        else:
            Zbar = np.zeros((M, 0), dtype=np.float64)
            g_z = np.zeros(0, dtype=np.float64)
            I_zz = np.zeros((0, 0), dtype=np.float64)
            I_uz = np.zeros((H, 0), dtype=np.float64)
            I_wz = np.zeros(0, dtype=np.float64)

        K_sc = np.zeros((dim, dim), dtype=np.float64)
        g_sc = np.zeros(dim, dtype=np.float64)
        K_sc[0, 0] = I_ww
        g_sc[0] = g_w
        off = 1
        g_b = 0.0
        if has_b:
            g_b = float(np.dot(m_b_h, M_hosp))
            I_bu = I_uu @ m_b_h
            I_bb = float(np.dot(m_b_h, I_bu))
            K_sc[off, off] = I_bb
            g_sc[off] = g_b
            K_sc[0, off] = K_sc[off, 0] = float(np.dot(m_b_h, I_wu))
            if r > 0:
                I_bz = I_uz.T @ m_b_h
                K_sc[off, off + 1 : off + 1 + r] = I_bz
                K_sc[off + 1 : off + 1 + r, off] = I_bz
            if use_u:
                K_sc[off, off + 1 + r :] = tau * I_bu
                K_sc[off + 1 + r :, off] = tau * I_bu
            off += 1
        if r > 0:
            g_sc[off : off + r] = g_z
            K_sc[off : off + r, off : off + r] = I_zz
            K_sc[0, off : off + r] = K_sc[off : off + r, 0] = I_wz
            if use_u:
                K_sc[off : off + r, off + r :] = tau * I_uz.T
                K_sc[off + r :, off : off + r] = tau * I_uz
            off += r
        if use_u:
            g_u = M_hosp - uv_c / tau2_hat
            g_sc[off:] = tau * g_u
            K_sc[off:, off:] = tau2_hat * I_uu + np.eye(H, dtype=np.float64)
            K_sc[0, off:] = K_sc[off:, 0] = tau * I_wu
        else:
            g_u = np.zeros(0, dtype=np.float64)
        K_sc = 0.5 * (K_sc + K_sc.T)
        g_raw = max(
            abs(g_w),
            abs(g_b) if has_b else 0.0,
            float(np.max(np.abs(g_z))) if r > 0 else 0.0,
            float(np.max(np.abs(g_u))) if use_u else 0.0,
        )
        return (
            ll_pen, ll_fg, w, S0, Pi, xbar, Zbar, dH0, H0_pad, H_G, Lam0, M0_i,
            M_hosp, Lam_hosp, I_uu, I_ww, K_sc, g_sc, g_raw, clipped, max_eta,
        )

    st = _eval(bw, bb, gam, u_vec)
    ll = st[0]
    eye_d = np.eye(dim, dtype=np.float64)
    conv_b = (st[18] < tol_b) and (not st[19])
    last_step_max = 0.0
    for _ in range(max_iter):
        if st[18] < tol_b and not st[19]:
            conv_b = True
            break
        K_sc, g_sc = st[16], st[17]
        ridge = max(1e-10 * max(float(np.max(np.diag(K_sc))), 1.0), 1e-12)
        try:
            step = np.linalg.solve(K_sc + ridge * eye_d, g_sc)
        except np.linalg.LinAlgError:
            return None
        dbw = float(step[0])
        off = 1
        dbb = float(step[off]) if has_b else 0.0
        off += n_b
        dgm = step[off : off + r] if r > 0 else np.zeros(0, dtype=np.float64)
        off += r
        duv = (tau * step[off:]) if use_u else np.zeros(H, dtype=np.float64)

        dlp = dbw * x_w + (dbb * x_b_i if has_b else 0.0) + (Q_z @ dgm if r > 0 else 0.0) + (duv[h_s] if use_u else 0.0)
        ml = float(np.max(np.abs(dlp[active]))) if np.any(active) else 0.0
        if ml > 2.5:
            sc = 2.5 / ml
            dbw *= sc
            dbb *= sc
            dgm = dgm * sc
            duv = duv * sc
        alpha_ls = 1.0
        accepted = False
        for _ls in range(15):
            cbw, cbb, cgm, cuv = bw + alpha_ls * dbw, bb + alpha_ls * dbb, gam + alpha_ls * dgm, u_vec + alpha_ls * duv
            cand = _eval(cbw, cbb, cgm, cuv)
            if np.isfinite(cand[0]) and cand[0] >= ll - 1e-11 * max(1.0, abs(ll)):
                bw, bb, gam, u_vec, st, ll = cbw, cbb, cgm, cuv, cand, cand[0]
                accepted = True
                break
            alpha_ls *= 0.5
        if not accepted:
            break
        last_step_max = max(
            abs(alpha_ls * dbw),
            abs(alpha_ls * dbb),
            float(np.max(np.abs(alpha_ls * dgm))) if r > 0 else 0.0,
            float(np.max(np.abs(alpha_ls * duv))) if use_u else 0.0,
        )
        if last_step_max < tol_b and st[18] < 1e-6:
            conv_b = True
            break

    if st[19] or st[20] >= 18.0 or st[18] > 1e-4 or ((not conv_b) and last_step_max > 0.05):
        return None

    ll_fg, w, S0, Pi, xbar, Zbar, dH0, H0_pad, H_G, Lam0, M0_i, M_hosp, Lam_hosp, I_uu, I_ww, K_sc = (
        st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8], st[9], st[10], st[11],
        st[12], st[13], st[14], st[15], st[16],
    )

    if n_nuis > 0:
        d_n = np.ones(n_nuis, dtype=np.float64)
        if use_u:
            d_n[n_b + r :] = tau
        K_nn_sc_pinv = np.linalg.pinv(K_sc[1:, 1:], rcond=1e-12, hermitian=True)
        K_nn_pinv = (d_n[:, None] * K_nn_sc_pinv) * d_n[None, :]
        I_wn = K_sc[0, 1:] / d_n
        proj = K_nn_pinv @ I_wn
        I_prof = I_ww - float(np.dot(I_wn, proj))
    else:
        proj = np.zeros(0, dtype=np.float64)
        I_prof = I_ww
    if not (I_prof > 1e-8):
        return None

    xbar_pad = np.concatenate(([0.0], xbar))
    A0_pad = np.concatenate(([0.0], np.cumsum(xbar * dH0)))
    B0_pad = np.concatenate(([0.0], np.cumsum((xbar * xbar) * dH0)))
    A_G = np.zeros((S_G, M + 1), dtype=np.float64)
    B_G = np.zeros((S_G, M + 1), dtype=np.float64)
    for s in range(S_G):
        gdh = G_ev[s] * dH0
        A_G[s, :M] = np.cumsum((gdh * xbar)[::-1])[::-1]
        B_G[s, :M] = np.cumsum((gdh * xbar * xbar)[::-1])[::-1]

    A_i = w * (A0_pad[m_of_i] + ig_all * A_G[cs_of_i, m_of_i])
    B_i = w * (B0_pad[m_of_i] + ig_all * B_G[cs_of_i, m_of_i])
    u_w_i = x_w * M0_i - d_s * xbar_pad[m_of_i] + A_i
    h_ww_i = Lam0 * (x_w * x_w) - 2.0 * x_w * A_i + B_i
    U_h_w_naive = np.bincount(h_s, weights=u_w_i, minlength=H).astype(np.float64)
    H_h_ww = np.bincount(h_s, weights=h_ww_i, minlength=H).astype(np.float64)
    psi_h_w = _fg_eval_hosp_ipcw_py(x_w[:, None], w, A_G[:, :, None], H_G, h_s, H, st_s, fg_km)[:, 0]

    if n_nuis > 0:
        Pi_pad = np.vstack([np.zeros((1, H), dtype=np.float64), Pi])
        ev_hm = np.bincount(h_s * (M + 1) + m_of_i, weights=d_s, minlength=H * (M + 1)).reshape(H, M + 1)
        U_h_u_naive = np.diag(M_hosp + Lam_hosp) - I_uu - (ev_hm @ Pi_pad)
        U_h_nuis = np.zeros((H, n_nuis), dtype=np.float64)
        Psi_h_nuis = np.zeros((H, n_nuis), dtype=np.float64)
        off = 0
        if has_b:
            U_h_nuis[:, off] = U_h_u_naive @ m_b_h
            off += 1
        if r > 0:
            A_z0_pad = np.vstack([np.zeros((1, r)), np.cumsum(dH0[:, None] * Zbar, axis=0)])
            A_zG = np.zeros((S_G, M + 1, r), dtype=np.float64)
            for s in range(S_G):
                A_zG[s, :M, :] = np.cumsum(((G_ev[s] * dH0)[:, None] * Zbar)[::-1], axis=0)[::-1]
            A_zi = w[:, None] * (A_z0_pad[m_of_i] + ig_all[:, None] * A_zG[cs_of_i, m_of_i, :])
            Zbar_pad = np.vstack([np.zeros((1, r)), Zbar])
            ug_i = Q_z * M0_i[:, None] - Zbar_pad[m_of_i] * d_s[:, None] + A_zi
            for k in range(r):
                U_h_nuis[:, off + k] = np.bincount(h_s, weights=ug_i[:, k], minlength=H)
            off += r
        if use_u:
            U_h_nuis[:, off:] = U_h_u_naive - np.diag(u_vec / tau2_hat)

        if K_tot > 0 and comp_all.size > 0 and S_G != H:
            if use_u:
                A_pi_G = np.zeros((S_G, M + 1, H), dtype=np.float64)
                for s in range(S_G):
                    A_pi_G[s, :M, :] = np.cumsum(((G_ev[s] * dH0)[:, None] * Pi)[::-1], axis=0)[::-1]
                Psi_h_u = _fg_eval_hosp_ipcw_py(H_ind, w, A_pi_G, H_G, h_s, H, st_s, fg_km)
                if has_b:
                    Psi_h_nuis[:, 0] = Psi_h_u @ m_b_h
                Psi_h_nuis[:, n_b + r :] = Psi_h_u
            elif has_b:
                xbar_b = Pi @ m_b_h
                A_bG = np.zeros((S_G, M + 1, 1), dtype=np.float64)
                for s in range(S_G):
                    A_bG[s, :M, 0] = np.cumsum((G_ev[s] * dH0 * xbar_b)[::-1])[::-1]
                Psi_h_nuis[:, 0] = _fg_eval_hosp_ipcw_py(x_b_i[:, None], w, A_bG, H_G, h_s, H, st_s, fg_km)[:, 0]
            if r > 0:
                Psi_h_nuis[:, n_b : n_b + r] = _fg_eval_hosp_ipcw_py(Q_z, w, A_zG, H_G, h_s, H, st_s, fg_km)

        U_h_prof_naive = U_h_w_naive - U_h_nuis @ proj
        Psi_h_prof = psi_h_w - Psi_h_nuis @ proj
        U_h_prof = U_h_prof_naive + Psi_h_prof
    else:
        U_h_prof_naive = U_h_w_naive
        Psi_h_prof = psi_h_w
        U_h_prof = U_h_w_naive + psi_h_w

    cr2 = _cr2_q_and_marginal_from_blocks(
        U_h_prof[None, :, None],
        H_h_ww[None, :, None, None],
        np.array([[[I_ww]]], dtype=np.float64),
        np.array([[[I_prof]]], dtype=np.float64),
        np.array([[bw]], dtype=np.float64),
        np.array([True], dtype=bool),
        is_already_fit=True,
    )
    if not bool(cr2["ok"][0]):
        return None
    return {
        "U_prof": I_prof * bw,
        "I_prof": I_prof,
        "beta_w": bw,
        "loglik": float(ll_fg),
        "cr2": cr2,
        "u_hosp_naive": U_h_prof_naive,
        "psi_hosp_ipcw": Psi_h_prof,
    }


def _finegray_frailty_batch_python(
    X_w: np.ndarray,
    M_B: np.ndarray,
    has_var_b: np.ndarray,
    h_s: np.ndarray,
    H: int,
    st_s: np.ndarray,
    Q_z: np.ndarray,
    fg_km: dict[str, Any],
    null_fit: dict[str, Any],
    Kinv_C: np.ndarray,
    Ubase_Kinv_naive: np.ndarray,
    Psibase_Kinv: np.ndarray,
    *,
    polish_mode: int = 1,
    max_iter_a: int = 12,
    max_iter_b: int = 12,
) -> dict[str, np.ndarray]:
    """Exact pure-NumPy O(N) mirror of `quickmaffs_finegray_frailty_batch_f64`."""
    B, N = X_w.shape
    M = int(fg_km["M"])
    S_G = int(fg_km["S_G"])
    K_tot = int(fg_km["K_tot"])
    first_ev_idx = fg_km["first_ev_idx"]
    m_of_i = fg_km["m_of_i"]
    d_m = fg_km["d_m"]
    cs_of_i = fg_km["cs_of_i"]
    G_ev = fg_km["G_ev"]
    invG_i = fg_km["invG_i"]
    comp_by_stratum = fg_km["comp_by_stratum"]

    tau2_hat = float(null_fit["tau2"])
    use_u = tau2_hat > 0.0
    w_null = null_fit["w"]
    S0_null = null_fit["S0"]
    dH0_null = null_fit["dH0"]
    H_G_null = null_fit["H_G"]
    Lam0_null = null_fit["Lam_i"]
    M0_null = null_fit["M_i"]
    D_z0_null = null_fit["D_z0"]
    I_uu_null = null_fit["I_uu"]
    M_hosp0 = null_fit["M_hosp"]
    K_base_pinv = null_fit["K_base_pinv"]
    C_base_from_m = null_fit["C_base_from_m"]
    U_hosp_base_naive = null_fit["U_hosp_base_naive"]
    Psi_hosp_base = null_fit["Psi_hosp_base"]
    U_hosp_u_naive = null_fit["U_hosp_u_naive"]
    Psi_hosp_u = null_fit["Psi_hosp_u"]
    ll_fg_null = float(null_fit["ll_fg"])

    r_cov = Q_z.shape[1]
    dim0 = K_base_pinv.shape[0]
    d_s = (st_s == 1).astype(np.float64)
    ig_all = np.where(st_s == 2, invG_i, 0.0)
    tol_b = 1e-11 if polish_mode == 2 else 1e-8

    out_ok = np.zeros(B, dtype=bool)
    out_U_prof = np.zeros(B, dtype=np.float64)
    out_I_prof = np.zeros(B, dtype=np.float64)
    out_beta_w = np.zeros(B, dtype=np.float64)
    out_V_cr2 = np.full(B, 1e12, dtype=np.float64)
    out_V_model = np.full(B, 1e12, dtype=np.float64)
    out_df_marg = np.ones(B, dtype=np.float64)
    out_loglik = np.full(B, ll_fg_null, dtype=np.float64)
    out_e_h = np.zeros((B, H), dtype=np.float64)
    out_orth_h = np.zeros((B, H), dtype=np.float64)
    out_prec_h = np.zeros((B, H), dtype=np.float64)
    out_pol_null = np.zeros(B, dtype=bool)
    out_pol_full = np.zeros(B, dtype=bool)

    idx_v = np.flatnonzero(has_var_b)
    if idx_v.size == 0:
        return {
            "ok": out_ok,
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
            "polished_null": out_pol_null,
            "polished_full": out_pol_full,
        }

    # Vectorized Stage 0 across valid genes in the batch
    Xw_v = X_w[idx_v]
    MB_v = M_B[idx_v]
    Bv = idx_v.size

    Xw_w = Xw_v * w_null[None, :]
    S1_x = np.cumsum(Xw_w[:, ::-1], axis=1)[:, ::-1][:, first_ev_idx]
    for s in range(S_G):
        comp_s = comp_by_stratum[s]
        if comp_s.size == 0:
            continue
        pos_s = np.searchsorted(comp_s, first_ev_idx, side="left")
        c1x = np.pad(np.cumsum(Xw_w[:, comp_s] * invG_i[comp_s][None, :], axis=1), ((0, 0), (1, 0)))
        S1_x = S1_x + G_ev[s][None, :] * c1x[:, pos_s]
    xbar_m = S1_x / S0_null[None, :]
    xbar2_m = xbar_m * xbar_m
    xbar_pad = np.pad(xbar_m, ((0, 0), (1, 0)))

    A0_pad = np.pad(np.cumsum(xbar_m * dH0_null[None, :], axis=1), ((0, 0), (1, 0)))
    B0_pad = np.pad(np.cumsum(xbar2_m * dH0_null[None, :], axis=1), ((0, 0), (1, 0)))
    A_G_all = np.zeros((Bv, S_G, M + 1), dtype=np.float64)
    B_G_all = np.zeros((Bv, S_G, M + 1), dtype=np.float64)
    for s in range(S_G):
        gdh = G_ev[s] * dH0_null
        A_G_all[:, s, :M] = np.cumsum((xbar_m * gdh[None, :])[:, ::-1], axis=1)[:, ::-1]
        B_G_all[:, s, :M] = np.cumsum((xbar2_m * gdh[None, :])[:, ::-1], axis=1)[:, ::-1]

    A_i = w_null[None, :] * (A0_pad[:, m_of_i] + ig_all[None, :] * A_G_all[:, cs_of_i, m_of_i])
    B_i = w_null[None, :] * (B0_pad[:, m_of_i] + ig_all[None, :] * B_G_all[:, cs_of_i, m_of_i])
    Xw2 = Xw_v * Xw_v

    U_w0 = Xw_v @ M0_null
    I_ww = (Xw2 @ Lam0_null) - (xbar2_m @ d_m)

    if H <= 256:
        H_ind = np.zeros((N, H), dtype=np.float64)
        H_ind[np.arange(N), h_s] = 1.0
        I_wu = (Xw_v * Lam0_null[None, :] - A_i) @ H_ind
        U_h_w_naive = (Xw_v * M0_null[None, :] - xbar_pad[:, m_of_i] * d_s[None, :] + A_i) @ H_ind
        H_h_ww = (Xw2 * Lam0_null[None, :] - 2.0 * Xw_v * A_i + B_i) @ H_ind
    else:
        h_ord = np.argsort(h_s, kind="mergesort")
        h_st = np.r_[0, np.flatnonzero(np.diff(h_s[h_ord])) + 1]
        I_wu = np.add.reduceat((Xw_v * Lam0_null[None, :] - A_i)[:, h_ord], h_st, axis=1)
        U_h_w_naive = np.add.reduceat(
            (Xw_v * M0_null[None, :] - xbar_pad[:, m_of_i] * d_s[None, :] + A_i)[:, h_ord], h_st, axis=1
        )
        H_h_ww = np.add.reduceat(
            (Xw2 * Lam0_null[None, :] - 2.0 * Xw_v * A_i + B_i)[:, h_ord], h_st, axis=1
        )

    # Exact O(N) IPCW hospital influence for each valid gene in batch
    psi_h_w = np.zeros((Bv, H), dtype=np.float64)
    if K_tot > 0 and np.any(st_s == 2) and S_G != H:
        C0_le_u = null_fit["C0_le_u_null"]
        c_off = fg_km["c_stratum_off"]
        c_cnt = fg_km["c_cnt"]
        n_c_risk = fg_km["n_c_risk"]
        comp_end_idx = fg_km["comp_end_idx"]
        m_after_u = fg_km["m_after_u"]
        r_risk_i = fg_km["r_risk_i"]
        r_cens_i = fg_km["r_cens_i"]
        # S_G == 1 when S_G != H
        c0_s, c1_s = int(c_off[0]), int(c_off[1])
        comp_s = comp_by_stratum[0]
        if c1_s > c0_s and comp_s.size > 0:
            c1_cum = np.pad(np.cumsum(Xw_w[:, comp_s] * invG_i[comp_s][None, :], axis=1), ((0, 0), (1, 0)))
            pos = np.searchsorted(comp_s, comp_end_idx[c0_s:c1_s], side="left")
            c1_le = c1_cum[:, pos]  # (Bv, K)
            ma = m_after_u[c0_s:c1_s]
            Q_b = c1_le * H_G_null[0, ma][None, :] - C0_le_u[c0_s:c1_s][None, :] * A_G_all[:, 0, ma]
            nc_s = np.maximum(n_c_risk[c0_s:c1_s], 1.0)
            dc_s = c_cnt[c0_s:c1_s]
            rem_s = nc_s - dc_s
            inv_rem = np.where(rem_s > 0.0, 1.0 / np.where(rem_s > 0.0, rem_s, 1.0), 0.0)
            V_b = Q_b * inv_rem[None, :]
            dh_c = dc_s / nc_s
            P_b = np.pad(np.cumsum(V_b * dh_c[None, :], axis=1), ((0, 0), (1, 0)))
            # Accumulate per hospital using (H, K+1) counts
            K_s = c1_s - c0_s
            cnt_risk_hk = np.bincount(h_s * (K_s + 1) + r_risk_i, minlength=H * (K_s + 1)).reshape(H, K_s + 1).astype(np.float64)
            is_c = (st_s == 0) & (r_cens_i >= 0)
            cnt_cens_hk = np.bincount(
                h_s[is_c] * K_s + r_cens_i[is_c], minlength=H * K_s
            ).reshape(H, K_s).astype(np.float64)
            psi_h_w = (V_b @ cnt_cens_hk.T) - (P_b @ cnt_risk_hk.T)

    # Bordered rank-1 Schur profiling of (beta_B, gamma, u)
    I_wb = np.sum(I_wu * MB_v, axis=1)
    U_b0 = MB_v @ M_hosp0
    I_bb = np.sum(MB_v * (MB_v @ I_uu_null), axis=1)

    if dim0 > 0:
        I_w0 = np.empty((Bv, dim0), dtype=np.float64)
        if r_cov > 0:
            I_w0[:, :r_cov] = Xw_v @ D_z0_null
        if use_u:
            I_w0[:, r_cov:] = I_wu
        c_b = MB_v @ C_base_from_m.T
        q_b = MB_v @ Kinv_C.T
        s_b = I_bb - np.sum(c_b * q_b, axis=1)
        has_b_v = s_b > 1e-10 * np.maximum(I_bb, 1.0)
        inv_s_b = np.where(has_b_v, 1.0 / np.where(has_b_v, s_b, 1.0), 0.0)
        Delta_wb = I_wb - np.sum(I_w0 * q_b, axis=1)
        I_w0_Kinv = I_w0 @ K_base_pinv
        I_prof = I_ww - np.sum(I_w0_Kinv * I_w0, axis=1) - inv_s_b * (Delta_wb * Delta_wb)
        U_prof = U_w0 - (inv_s_b * U_b0) * Delta_wb

        U_h_b_n = MB_v @ U_hosp_u_naive.T
        Psi_h_b = MB_v @ Psi_hosp_u.T
        r_h_b_n = U_h_b_n - (q_b @ U_hosp_base_naive.T)
        r_h_b_p = Psi_h_b - (q_b @ Psi_hosp_base.T)
        U_h_prof_n = U_h_w_naive - (I_w0 @ Ubase_Kinv_naive.T) - (inv_s_b * Delta_wb)[:, None] * r_h_b_n
        Psi_h_prof = psi_h_w - (I_w0 @ Psibase_Kinv.T) - (inv_s_b * Delta_wb)[:, None] * r_h_b_p
        U_h_prof = U_h_prof_n + Psi_h_prof
    else:
        q_b = np.zeros((Bv, 0), dtype=np.float64)
        s_b = I_bb
        has_b_v = s_b > 1e-10 * np.maximum(I_bb, 1.0)
        inv_s_b = np.where(has_b_v, 1.0 / np.where(has_b_v, s_b, 1.0), 0.0)
        I_prof = I_ww - inv_s_b * (I_wb * I_wb)
        U_prof = U_w0 - (inv_s_b * U_b0) * I_wb
        U_h_b_n = MB_v @ U_hosp_u_naive.T
        Psi_h_b = MB_v @ Psi_hosp_u.T
        U_h_prof_n = U_h_w_naive - (inv_s_b * I_wb)[:, None] * U_h_b_n
        Psi_h_prof = psi_h_w - (inv_s_b * I_wb)[:, None] * Psi_h_b
        U_h_prof = U_h_prof_n + Psi_h_prof

    rank_ok = I_prof > 1e-8
    beta_v = np.where(rank_ok, U_prof / np.where(rank_ok, I_prof, 1.0), 0.0)

    cr2_v = _cr2_q_and_marginal_from_blocks(
        U_h_prof[:, :, None],
        H_h_ww[:, :, None, None],
        I_ww[:, None, None],
        I_prof[:, None, None],
        beta_v[:, None],
        rank_ok,
        is_already_fit=False,
    )

    ok_v = cr2_v["ok"].copy()
    V_cr2_v = cr2_v["V_cr2"][:, 0, 0].copy()
    V_mod_v = cr2_v["V_model"][:, 0, 0].copy()
    df_v = cr2_v["df_marg"][:, 0].copy()
    e_h_v = cr2_v["e_h"][:, :, 0].copy()
    orth_h_v = cr2_v["orth_h"][:, :, 0].copy()
    prec_h_v = cr2_v["prec_h"][:, :, 0].copy()
    ll_v = np.full(Bv, ll_fg_null, dtype=np.float64)
    pol_n_v = np.zeros(Bv, dtype=bool)
    pol_f_v = np.zeros(Bv, dtype=bool)

    pol_cache: dict[int, tuple[float, np.ndarray, np.ndarray]] = {}
    if polish_mode == 1:
        z_b_abs = np.where(has_b_v, np.abs(U_b0) / np.sqrt(np.maximum(I_bb, 1e-12)), 0.0)
        for loc in np.flatnonzero(ok_v & has_b_v & (z_b_abs > 1.5)):
            li = int(loc)
            bb0 = float(np.clip(inv_s_b[li] * U_b0[li], -2.0, 2.0))
            if dim0 > 0:
                d0_ws = -bb0 * q_b[li]
                gm0 = null_fit["gamma"] + (d0_ws[:r_cov] if r_cov > 0 else 0.0)
                u0 = null_fit["u"] + (d0_ws[r_cov:] if use_u else 0.0)
            else:
                gm0 = null_fit["gamma"]
                u0 = null_fit["u"]
            pa = _polish_finegray_stage_a_python(
                Xw_v[li], MB_v[li], Q_z, h_s, H, st_s, fg_km, tau2_hat, bb0, gm0, u0, max_iter=max_iter_a
            )
            if pa is not None:
                pol_n_v[li] = True
                U_prof[li] = pa["U_prof"]
                I_prof[li] = pa["I_prof"]
                beta_v[li] = pa["beta_w"]
                ll_v[li] = pa["loglik"]
                c1 = pa["cr2"]
                V_cr2_v[li] = c1["V_cr2"][0, 0, 0]
                V_mod_v[li] = c1["V_model"][0, 0, 0]
                df_v[li] = c1["df_marg"][0, 0]
                e_h_v[li] = c1["e_h"][0, :, 0]
                orth_h_v[li] = c1["orth_h"][0, :, 0]
                prec_h_v[li] = c1["prec_h"][0, :, 0]
                pol_cache[li] = (pa["beta_b"], pa["gamma"], pa["u"])

    if polish_mode in (1, 2):
        need_b = ok_v if polish_mode == 2 else (ok_v & (np.abs(beta_v) > 0.35))
        for loc in np.flatnonzero(need_b):
            li = int(loc)
            bb_i, gm_i, u_i = pol_cache.get(li, (0.0, null_fit["gamma"], null_fit["u"]))
            pb = _polish_finegray_stage_b_python(
                Xw_v[li], MB_v[li], bool(has_b_v[li]), Q_z, h_s, H, st_s, fg_km, tau2_hat,
                float(beta_v[li]), bb_i, gm_i, u_i, max_iter=max_iter_b, tol_b=tol_b,
            )
            if pb is not None:
                pol_f_v[li] = True
                U_prof[li] = pb["U_prof"]
                I_prof[li] = pb["I_prof"]
                beta_v[li] = pb["beta_w"]
                ll_v[li] = pb["loglik"]
                c2 = pb["cr2"]
                V_cr2_v[li] = c2["V_cr2"][0, 0, 0]
                V_mod_v[li] = c2["V_model"][0, 0, 0]
                df_v[li] = c2["df_marg"][0, 0]
                e_h_v[li] = c2["e_h"][0, :, 0]
                orth_h_v[li] = c2["orth_h"][0, :, 0]
                prec_h_v[li] = c2["prec_h"][0, :, 0]

    out_ok[idx_v] = ok_v
    out_U_prof[idx_v] = U_prof
    out_I_prof[idx_v] = I_prof
    out_beta_w[idx_v] = beta_v
    out_V_cr2[idx_v] = V_cr2_v
    out_V_model[idx_v] = V_mod_v
    out_df_marg[idx_v] = df_v
    out_loglik[idx_v] = ll_v
    out_e_h[idx_v] = e_h_v
    out_orth_h[idx_v] = orth_h_v
    out_prec_h[idx_v] = prec_h_v
    out_pol_null[idx_v] = pol_n_v
    out_pol_full[idx_v] = pol_f_v
    return {
        "ok": out_ok,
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
        "polished_null": out_pol_null,
        "polished_full": out_pol_full,
    }


def _neutralized_finegray_dict(
    G: int,
    N: int,
    n_primary: int,
    n_competing: int,
    n_censored: int,
    n_clusters: int,
    n_multi_clusters: int,
    valid_row: np.ndarray,
    fids: tuple[str, ...],
    gamma_scale_f: float,
    sf_out: np.ndarray | None,
    *,
    primary_event: int,
    competing_event: int,
    ipcw_stratify: bool,
    max_ipcw_weight: float,
    insufficient_events: bool,
    null_fg_gamma: np.ndarray,
    null_fg_converged: bool,
    null_fg_loglik: float = math.nan,
    frailty_tau2: float = 0.0,
    frailty_u: np.ndarray | None = None,
    frailty_laplace_ll: float = math.nan,
    frailty_laplace_ll0: float = math.nan,
    n_ipcw_weights_capped: int = 0,
    g_km_min: float = 1.0,
    survival_backend: str = "python",
    include_matrix_eb_info: bool = False,
) -> dict[str, object]:
    z1 = np.where(valid_row, 0.0, np.nan)
    one1 = np.where(valid_row, 1.0, np.nan)
    se1 = np.where(valid_row, 1e6, np.nan)
    out: dict[str, object] = {
        "log_shr": z1.copy(),
        "subdist_hr": one1.copy(),
        "log_shr_sd": z1.copy(),
        "subdist_hr_sd": one1.copy(),
        "log_hr": z1.copy(),
        "hazard_ratio": one1.copy(),
        "log_hr_sd": z1.copy(),
        "hazard_ratio_sd": one1.copy(),
        "se_comp": se1.copy(),
        "se_total": se1.copy(),
        "se_model": se1.copy(),
        "t_stat": z1.copy(),
        "df_eff": one1.copy(),
        "df_raw": one1.copy(),
        "p_comp": one1.copy(),
        "q_comp": one1.copy(),
        "p_ph": one1.copy(),
        "q_ph": one1.copy(),
        "p_scale": one1.copy(),
        "q_scale": one1.copy(),
        "p_spa": one1.copy(),
        "q_spa": one1.copy(),
        "p_spa_ph": one1.copy(),
        "q_spa_ph": one1.copy(),
        "p_el_spa": one1.copy(),
        "q_el_spa": one1.copy(),
        "p_el_spa_ph": one1.copy(),
        "q_el_spa_ph": one1.copy(),
        "gamma_scale": gamma_scale_f,
        "gamma_star": z1.copy(),
        "testable": np.zeros(G, dtype=bool),
        "loglik": np.full(G, null_fg_loglik, dtype=np.float64),
        "score_u": z1.copy(),
        "info_prof": z1.copy(),
        "beta_w_std": np.zeros(G, dtype=np.float64),
        "score_u_prof": np.zeros(G, dtype=np.float64),
        "info_prof_std": np.zeros(G, dtype=np.float64),
        "V_cr2_std": np.full(G, 1e12, dtype=np.float64),
        "V_model_std": np.full(G, 1e12, dtype=np.float64),
        "V_post_std": np.full(G, 1e12, dtype=np.float64),
        "n_samples": int(N),
        "n_events": int(n_primary),
        "n_primary_events": int(n_primary),
        "n_competing_events": int(n_competing),
        "n_censored": int(n_censored),
        "n_clusters": int(n_clusters),
        "n_active_clusters": int(n_clusters),
        "n_multi_patient_clusters": int(n_multi_clusters),
        "primary_event": int(primary_event),
        "competing_event": int(competing_event),
        "ipcw_stratify": bool(ipcw_stratify),
        "max_ipcw_weight": float(max_ipcw_weight),
        "n_ipcw_weights_capped": int(n_ipcw_weights_capped),
        "g_km_min": float(g_km_min),
        "frailty_tau2": float(frailty_tau2),
        "frailty_u": np.zeros(n_clusters, dtype=np.float64) if frailty_u is None else frailty_u,
        "frailty_laplace_ll": float(frailty_laplace_ll),
        "frailty_laplace_ll0": float(frailty_laplace_ll0),
        "insufficient_events": bool(insufficient_events),
        "null_fg_gamma": null_fg_gamma,
        "null_fg_converged": bool(null_fg_converged),
        "null_fg_loglik": float(null_fg_loglik),
        "eb_ran": False,
        "eb_d0": float("inf"),
        "eb_prior_ratio": 1.0,
        "n_polished_null": 0,
        "n_polished_full": 0,
        "survival_backend": survival_backend,
        "size_factors": sf_out,
        "feature_ids": fids,
        "donor_evidence": None,
    }
    if include_matrix_eb_info:
        out["matrix_eb_info"] = None
    return out


def run_survival_finegray_cr2(
    Y: Any,
    time: Any,
    status: Any,
    hospitals: Any | None = None,
    covariates: np.ndarray | None = None,
    *,
    clusters: Any | None = None,
    feature_ids: Any | None = None,
    is_counts: bool = False,
    size_factors: np.ndarray | None = None,
    norm_method: str = "unbiased",
    primary_event: int = 1,
    competing_event: int = 2,
    ipcw_stratify: bool = False,
    max_ipcw_weight: float = 50.0,
    c_huber: float = 1.8,
    gamma_scale: float = 0.0,
    eb_small_n_threshold: float = 30.0,
    eb_mode: str = "matrix_eb",
    tau2_fixed: float | None = None,
    tau2_max: float = 4.0,
    decompose_covariates: bool = True,
    polish: bool | str = "all",
    min_events: int = 10,
    return_donor_evidence: bool = True,
    backend: str = "auto",
    n_threads: int = 0,
) -> dict[str, object]:
    """QuickMAFFS v5.0 Exact O(N) Prefix-Sum Fine-Gray Competing-Risks Subdistribution Hazard + Hospital Frailty CR2.

    Zero-SciPy bare-metal C++17 OpenMP + pure-NumPy implementation of Spec 08.3:
      1. Exact left-continuous Kaplan-Meier censoring survival `G_hat(t^-)` breaking ties
         with events (`status in {primary, competing}`) before censorings (`status == 0`),
         supporting global (`ipcw_stratify=False`) or hospital-stratified (`ipcw_stratify=True`)
         KM with exact complete weight ratios `w_{ij} = G_hat(t_i^-) / G_hat(T_j^-) in [0, 1]`
         (denominator guarded at `1e-12`; `max_ipcw_weight >= 1.0` bounds the complete ratio).
      2. Exact O(N) prefix-sum factorization `S_k^{FG}(t_i) = S_k^{at}(t_i) + G_hat(t_i^-) * C_k(t_i)`
         matching textbook O(N^2) Fine-Gray log-likelihood, score, Hessian, and `log_shr` to `< 1e-12`,
         and reducing identically (`< 1e-12`) to `run_survival_mundlak_frailty_cr2` when competing
         events are absent (`sum(status == competing_event) == 0`).
      3. Mundlak within-between hospital decomposition + constant-matched Laplace hospital frailty
         (`tau^2 >= 0`) + exact O(N) Fine & Gray (1999) eqs. (9)-(10) IPCW censoring-martingale
         influence correction `psi_j^{IPCW}` summed within hospitals into Bell-McCaffrey CR2,
         pre-EB raw variance degeneracy gate, Matrix-EB, `SPA-CR2`, `EL-SPA-CR2`, and `DonorEvidence`.
    """
    if hospitals is None and clusters is None:
        raise ValueError("run_survival_finegray_cr2 requires hospitals (or clusters) IDs.")
    if hospitals is not None and clusters is not None:
        raise ValueError("Pass either hospitals or clusters, not both.")
    hosp_arg = hospitals if hospitals is not None else clusters

    if not isinstance(is_counts, (bool, np.bool_)):
        raise TypeError(f"is_counts must be a bool, got {type(is_counts).__name__}.")
    is_counts = bool(is_counts)
    if not isinstance(ipcw_stratify, (bool, np.bool_)):
        raise TypeError(f"ipcw_stratify must be a bool, got {type(ipcw_stratify).__name__}.")
    ipcw_strat_b = bool(ipcw_stratify)
    if not isinstance(decompose_covariates, (bool, np.bool_)):
        raise TypeError(f"decompose_covariates must be a bool, got {type(decompose_covariates).__name__}.")
    decompose_cov_b = bool(decompose_covariates)
    if not isinstance(return_donor_evidence, (bool, np.bool_)):
        raise TypeError(f"return_donor_evidence must be a bool, got {type(return_donor_evidence).__name__}.")
    emit_ev = bool(return_donor_evidence)
    if isinstance(polish, (bool, np.bool_)):
        polish_mode = 1 if bool(polish) else 0
    elif polish == "all":
        polish_mode = 2
    else:
        raise ValueError(f"polish must be True, False, or 'all', got {polish!r}.")
    if eb_mode not in ("matrix_eb", "upward_safe", "two_sided", "none"):
        raise ValueError(f"eb_mode must be 'matrix_eb', 'upward_safe', 'two_sided', or 'none', got {eb_mode!r}.")
    if isinstance(max_ipcw_weight, (bool, np.bool_)) or np.isnan(float(max_ipcw_weight)) or float(max_ipcw_weight) < 1.0:
        raise ValueError(f"max_ipcw_weight must be >= 1.0 (or +inf), got {max_ipcw_weight!r}.")
    max_ipcw_f = float(max_ipcw_weight)
    if isinstance(c_huber, (bool, np.bool_)) or np.isnan(float(c_huber)) or float(c_huber) <= 0.0:
        raise ValueError(f"c_huber must be > 0 (or +inf), got {c_huber!r}.")
    c_huber_f = float(c_huber)
    if isinstance(gamma_scale, (bool, np.bool_)) or np.isnan(float(gamma_scale)) or float(gamma_scale) < 0.0:
        raise ValueError(f"gamma_scale must be >= 0, got {gamma_scale!r}.")
    gamma_scale_f = float(gamma_scale)
    if isinstance(eb_small_n_threshold, (bool, np.bool_)) or np.isnan(float(eb_small_n_threshold)):
        raise ValueError(f"eb_small_n_threshold must be finite or +inf, got {eb_small_n_threshold!r}.")
    eb_thresh_f = float(eb_small_n_threshold)
    if isinstance(tau2_max, (bool, np.bool_)) or not math.isfinite(float(tau2_max)) or float(tau2_max) < 0.0:
        raise ValueError(f"tau2_max must be a finite float >= 0, got {tau2_max!r}.")
    tau2_max_f = float(tau2_max)
    tau2_fix_f: float | None = None
    if tau2_fixed is not None:
        if isinstance(tau2_fixed, (bool, np.bool_)) or not math.isfinite(float(tau2_fixed)) or float(tau2_fixed) < 0.0:
            raise ValueError(f"tau2_fixed must be a finite float >= 0, got {tau2_fixed!r}.")
        tau2_fix_f = float(tau2_fixed)
    if isinstance(min_events, (bool, np.bool_)) or not isinstance(min_events, (int, np.integer)) or int(min_events) < 1:
        raise ValueError(f"min_events must be an integer >= 1, got {min_events!r}.")
    min_events_i = int(min_events)
    if backend not in ("auto", "native", "python"):
        raise ValueError(f"backend must be 'auto', 'native', or 'python', got {backend!r}.")
    if isinstance(n_threads, (bool, np.bool_)) or not isinstance(n_threads, (int, np.integer)) or int(n_threads) < 0:
        raise ValueError(f"n_threads must be a non-negative integer, got {n_threads!r}.")
    n_threads_i = int(n_threads)
    use_native = (backend in ("auto", "native")) and has_finegray_native()
    el_spa_backend = "native" if use_native else "python"

    Y_arr = np.asarray(Y, dtype=np.float64)
    if Y_arr.ndim == 1:
        Y_arr = Y_arr[None, :]
    if Y_arr.ndim != 2 or Y_arr.shape[1] < 2:
        raise ValueError(f"Y must be a 2-D (G, N) (or 1-D (N,)) array with N >= 2, got shape {Y_arr.shape}.")
    G, N = Y_arr.shape

    if feature_ids is not None:
        fids = tuple(str(x) for x in feature_ids)
        if len(fids) != G:
            raise ValueError(f"len(feature_ids) ({len(fids)}) must match G={G}.")
    else:
        fids = tuple(f"feature_{g}" for g in range(G))

    t_in = np.asarray(time, dtype=np.float64).reshape(-1)
    if t_in.shape != (N,) or not np.all(np.isfinite(t_in)) or np.any(t_in < 0.0):
        raise ValueError(f"time must be finite, non-negative, and length N={N}.")
    st_in = _normalize_competing_status(status, N, primary_event=primary_event, competing_event=competing_event)

    cl_levels, cl_codes_in = factor_ids(hosp_arg, "hospitals")
    if len(cl_codes_in) != N:
        raise ValueError(f"hospitals length ({len(cl_codes_in)}) must match N={N}.")
    H = len(cl_levels)
    if H < 2:
        raise ValueError("hospitals must contain at least 2 unique hospitals/clusters (got H < 2).")

    if covariates is not None:
        Z_in = np.asarray(covariates, dtype=np.float64)
        if Z_in.ndim == 1:
            Z_in = Z_in.reshape(-1, 1)
        elif Z_in.ndim != 2:
            raise ValueError(f"covariates must be 1-D or 2-D, got shape {Z_in.shape}.")
        if Z_in.shape[0] != N or not np.all(np.isfinite(Z_in)):
            raise ValueError(f"covariates must be finite with N={N} rows.")
    else:
        Z_in = None

    sf_out: np.ndarray | None = None
    if is_counts:
        nm = normalize_norm_method(norm_method)
        invalid_row = ~np.all(np.isfinite(Y_arr) & (Y_arr >= 0.0), axis=1)
        valid_row = ~invalid_row
        if size_factors is not None:
            sf = np.asarray(size_factors, dtype=np.float64).reshape(-1)
            if sf.shape != (N,) or not np.all(np.isfinite(sf)) or np.any(sf <= 0.0):
                raise ValueError(f"size_factors must be finite, strictly positive, and length N={N}.")
        elif np.any(valid_row):
            Yv = Y_arr[valid_row]
            if nm == "mor":
                sf = median_of_ratios_size_factors(Yv)
            elif nm == "library_size":
                sf = library_size_factors(Yv)
            else:
                sf = dispersion_unbiased_size_factors(Yv)
        else:
            sf = np.ones(N, dtype=np.float64)
        log_sf = np.log(sf)
        sf_c = np.exp(log_sf - float(np.mean(log_sf)))
        sf_out = sf_c
        E_all = np.zeros((G, N), dtype=np.float64)
        if np.any(valid_row):
            E_all[valid_row] = np.log2(np.maximum(Y_arr[valid_row], 0.0) / sf_c[None, :] + 1.0)
    else:
        invalid_row = ~np.all(np.isfinite(Y_arr), axis=1)
        valid_row = ~invalid_row
        E_all = np.where(valid_row[:, None], Y_arr, 0.0)

    n_primary = int(np.sum(st_in == 1))
    n_competing = int(np.sum(st_in == 2))
    n_censored = int(np.sum(st_in == 0))
    n_h = np.bincount(cl_codes_in, minlength=H).astype(np.float64)
    n_multi_h = int(np.sum(n_h >= 2.0))

    if n_primary < min_events_i or n_multi_h < 2 or G == 0:
        return _neutralized_finegray_dict(
            G, N, n_primary, n_competing, n_censored, H, n_multi_h, valid_row, fids,
            gamma_scale_f, sf_out,
            primary_event=int(primary_event), competing_event=int(competing_event),
            ipcw_stratify=ipcw_strat_b, max_ipcw_weight=max_ipcw_f,
            insufficient_events=(n_primary < min_events_i),
            null_fg_gamma=np.zeros(0, dtype=np.float64),
            null_fg_converged=True,
            survival_backend="native" if use_native else "python",
            include_matrix_eb_info=(eb_mode == "matrix_eb"),
        )

    # Sort patients by ascending (time, status == 0) so events strictly precede censorings at tied times;
    # when n_competing == 0, preserve mergesort tie order to match standard Cox PH bit-for-bit.
    ord_t = np.argsort(t_in, kind="mergesort") if n_competing == 0 else np.lexsort((st_in == 0, t_in))
    t_s = t_in[ord_t]
    st_s = st_in[ord_t]
    h_s = cl_codes_in[ord_t]

    fg_km = _build_finegray_km_tables(
        t_s, st_s, h_s, H, ipcw_stratify=ipcw_strat_b, max_ipcw_weight=max_ipcw_f
    )
    Q_z, r_cov = _orthonormalize_mundlak_covariates(
        Z_in[ord_t] if Z_in is not None else None, h_s, H, decompose=decompose_cov_b
    )

    if tau2_fix_f is None and H > 100 and int(fg_km["M"]) * H * H > 20_000_000:
        warnings.warn(
            f"run_survival_finegray_cr2 with H={H} clusters and M={int(fg_km['M'])} distinct event times "
            f"builds dense (M, H)/(H, H) Laplace frailty REML matrices (~{int(fg_km['M']) * H * H:.1e} ops per step) "
            f"and may be slow. Pass tau2_fixed=0.0 to bypass dense frailty REML while retaining CR2 cluster "
            f"variance, or use cluster_col=None for unclustered patient-level sandwich SEs.",
            UserWarning,
            stacklevel=2,
        )

    null_fit = _fit_null_finegray_laplace_frailty(
        t_s, st_s, Q_z, h_s, H, fg_km, tau2_fixed=tau2_fix_f, tau2_max=tau2_max_f
    )
    if not null_fit["converged"]:
        warnings.warn(
            "Null Laplace frailty Fine-Gray model failed to converge (possible covariate separation). "
            "Neutralizing competing-risks survival inference (p=1.0, testable=False).",
            UserWarning,
            stacklevel=2,
        )
        return _neutralized_finegray_dict(
            G, N, n_primary, n_competing, n_censored, H, n_multi_h, valid_row, fids,
            gamma_scale_f, sf_out,
            primary_event=int(primary_event), competing_event=int(competing_event),
            ipcw_stratify=ipcw_strat_b, max_ipcw_weight=max_ipcw_f,
            insufficient_events=False,
            null_fg_gamma=null_fit["gamma"],
            null_fg_converged=False,
            null_fg_loglik=float(null_fit["ll_fg"]),
            frailty_tau2=float(null_fit["tau2"]),
            frailty_u=null_fit["u"],
            frailty_laplace_ll=float(null_fit["ll_lap"]),
            frailty_laplace_ll0=float(null_fit["ll_lap0"]),
            n_ipcw_weights_capped=int(fg_km["n_ipcw_weights_capped"]),
            g_km_min=float(fg_km["g_km_min"]),
            survival_backend="native" if use_native else "python",
            include_matrix_eb_info=(eb_mode == "matrix_eb"),
        )

    tau2_hat = float(null_fit["tau2"])
    use_u = tau2_hat > 0.0
    K_base_pinv = null_fit["K_base_pinv"]
    C_base_from_m = null_fit["C_base_from_m"]
    U_hosp_base_naive = null_fit["U_hosp_base_naive"]
    Psi_hosp_base = null_fit["Psi_hosp_base"]
    dim0 = K_base_pinv.shape[0]
    Kinv_C = (K_base_pinv @ C_base_from_m) if dim0 > 0 else np.zeros((0, H), dtype=np.float64)
    Ubase_Kinv_naive = (U_hosp_base_naive @ K_base_pinv) if dim0 > 0 else np.zeros((H, 0), dtype=np.float64)
    Psibase_Kinv = (Psi_hosp_base @ K_base_pinv) if dim0 > 0 else np.zeros((H, 0), dtype=np.float64)

    if H <= 256:
        H_ind_w: np.ndarray | None = np.zeros((N, H), dtype=np.float64)
        H_ind_w[np.arange(N), h_s] = 1.0
        h_order: np.ndarray | None = None
        h_starts: np.ndarray | None = None
    else:
        H_ind_w = None
        h_order = np.argsort(h_s, kind="mergesort")
        h_starts = np.r_[0, np.flatnonzero(np.diff(h_s[h_order])) + 1]

    E_ord_all = np.ascontiguousarray(E_all[:, ord_t]) if (G * N <= 40_000_000) else None

    feat_scale_all = np.zeros(G, dtype=np.float64)
    beta_w_std = np.zeros(G, dtype=np.float64)
    score_u_prof = np.zeros(G, dtype=np.float64)
    info_prof_std = np.zeros(G, dtype=np.float64)
    V_cr2_std = np.full(G, 1e12, dtype=np.float64)
    V_model_std = np.full(G, 1e12, dtype=np.float64)
    df_raw_all = np.ones(G, dtype=np.float64)
    loglik_all = np.full(G, float(null_fit["ll_fg"]), dtype=np.float64)
    testable = np.zeros(G, dtype=bool)

    collect_meb = (
        (eb_mode == "matrix_eb") and (eb_thresh_f > 0.0) and (H >= 3) and (G * H <= _SURVIVAL_MEB_MAX_ELEMENTS)
    )
    cluster_scores_meb: np.ndarray | None = np.zeros((G, H, 1), dtype=np.float64) if collect_meb else None
    store_ev = (G * H <= _SURVIVAL_EVIDENCE_MAX_ELEMENTS)
    orth_soa: np.ndarray | None = np.zeros((H, G), dtype=np.float64) if store_ev else None
    prec_soa: np.ndarray | None = np.zeros((H, G), dtype=np.float64) if store_ev else None
    e_h_soa: np.ndarray | None = np.zeros((H, G), dtype=np.float64) if store_ev else None
    p_spa = np.ones(G, dtype=np.float64)
    p_el_spa = np.ones(G, dtype=np.float64)

    min_nonmed = max(3, min(10, int(0.02 * N)))
    batch_size = 1024 if store_ev else max(1, min(1024, 4_000_000 // max(H, 1)))
    max_df_cap = max(float(N - r_cov - 2), 2.0)
    el_spa_in_pass1 = (not store_ev) and (eb_mode == "none" or eb_thresh_f <= 0.0)
    max_iter_b = 25 if polish_mode == 2 else 10
    n_pol_null = 0
    n_pol_full = 0

    def _eval_fg_batch(E_b: np.ndarray, v_b: np.ndarray) -> dict[str, Any]:
        if use_native:
            X_w, M_B, fscale_b, n_nonmed_b = mundlak_winsorize_native(
                E_b, h_s, n_h, c_huber_f, n_threads=n_threads_i
            )
        else:
            X_w, M_B, fscale_b, n_nonmed_b = _mundlak_center_winsorize_batch(
                E_b, h_s, n_h, c_huber_f, H_ind=H_ind_w, h_order=h_order, h_starts=h_starts
            )
        has_var_b = v_b & (fscale_b > 0.0) & (n_nonmed_b >= min_nonmed)
        if not np.any(has_var_b):
            return {"has_any": False, "fscale": fscale_b}

        if use_native:
            fg_b = finegray_frailty_batch_native(
                X_w, M_B, has_var_b,
                h_s, st_s, fg_km["cs_of_i"], Q_z,
                fg_km["first_ev_idx"], fg_km["m_of_i"], fg_km["d_m"],
                fg_km["G_ev"], fg_km["invG_i"],
                fg_km["c_stratum_off"], fg_km["c_cnt"], fg_km["n_c_risk"],
                fg_km["comp_end_idx"], fg_km["m_after_u"],
                fg_km["r_risk_i"], fg_km["r_cens_i"],
                null_fit["gamma"], null_fit["u"], tau2_hat, float(null_fit["ll_fg"]),
                null_fit["w"], null_fit["S0"], null_fit["dH0"], null_fit["H_G"],
                null_fit["Lam_i"], null_fit["M_i"], null_fit["D_z0"],
                null_fit["I_uu"], null_fit["M_hosp"],
                K_base_pinv, C_base_from_m, Kinv_C,
                U_hosp_base_naive, Psi_hosp_base, Ubase_Kinv_naive, Psibase_Kinv,
                null_fit["U_hosp_u_naive"], null_fit["Psi_hosp_u"], null_fit["C0_le_u_null"],
                use_u,
                polish_mode=polish_mode, max_iter_a=12, max_iter_b=max_iter_b,
                n_threads=n_threads_i,
            )
        else:
            fg_b = _finegray_frailty_batch_python(
                X_w, M_B, has_var_b, h_s, H, st_s, Q_z, fg_km, null_fit,
                Kinv_C, Ubase_Kinv_naive, Psibase_Kinv,
                polish_mode=polish_mode, max_iter_a=12, max_iter_b=max_iter_b,
            )

        df_b = np.clip(fg_b["df_marg"], 1.0, max_df_cap)
        V_cr2_b = fg_b["V_cr2"]
        V_mod_b = fg_b["V_model"]
        # Wave 0C V1 post-polish, pre-EB scale-relative raw CR2 variance degeneracy gate
        raw_cr2_ok = (
            np.isfinite(V_cr2_b)
            & np.isfinite(V_mod_b)
            & (V_cr2_b > 1e-12 * np.maximum(V_mod_b, 1e-300))
        )
        ok_b = fg_b["ok"] & raw_cr2_ok
        return {
            "has_any": True,
            "fscale": fscale_b,
            "ok": ok_b,
            "U_prof": fg_b["U_prof"],
            "I_prof": fg_b["I_prof"],
            "beta_w": fg_b["beta_w"],
            "V_cr2": V_cr2_b,
            "V_model": V_mod_b,
            "df_raw": df_b,
            "loglik": fg_b["loglik"],
            "e_h": fg_b["e_h"],
            "orth_h": fg_b["orth_h"],
            "prec_h": fg_b["prec_h"],
            "n_pol_null": int(np.sum(fg_b["polished_null"])),
            "n_pol_full": int(np.sum(fg_b["polished_full"])),
        }

    for start in range(0, G, batch_size):
        end = min(start + batch_size, G)
        v_b = valid_row[start:end]
        if not np.any(v_b):
            continue
        E_b = E_ord_all[start:end] if E_ord_all is not None else E_all[start:end][:, ord_t]
        b_res = _eval_fg_batch(E_b, v_b)
        fscale_b = b_res["fscale"]
        feat_scale_all[start:end] = fscale_b
        if not b_res["has_any"]:
            continue

        ok_b = b_res["ok"]
        n_pol_null += int(b_res["n_pol_null"])
        n_pol_full += int(b_res["n_pol_full"])

        testable[start:end] = ok_b
        beta_w_std[start:end] = np.where(ok_b, b_res["beta_w"], 0.0)
        score_u_prof[start:end] = np.where(ok_b, b_res["U_prof"], 0.0)
        info_prof_std[start:end] = np.where(ok_b, b_res["I_prof"], 0.0)
        V_cr2_std[start:end] = np.where(ok_b, b_res["V_cr2"], 1e12)
        V_model_std[start:end] = np.where(ok_b, b_res["V_model"], 1e12)
        df_raw_all[start:end] = np.where(ok_b, b_res["df_raw"], 1.0)
        loglik_all[start:end] = np.where(ok_b, b_res["loglik"], float(null_fit["ll_fg"]))

        if cluster_scores_meb is not None:
            cluster_scores_meb[start:end, :, 0] = np.where(ok_b[:, None], b_res["e_h"], 0.0)
        if orth_soa is not None and prec_soa is not None:
            fs_b = np.where(ok_b & (fscale_b > 0.0), fscale_b, 1.0)
            orth_soa[:, start:end] = np.where(ok_b[None, :], (b_res["orth_h"] / fs_b[:, None]).T, 0.0)
            prec_soa[:, start:end] = np.where(ok_b[None, :], (b_res["prec_h"] * (fs_b * fs_b)[:, None]).T, 0.0)
            if e_h_soa is not None:
                e_h_soa[:, start:end] = np.where(ok_b[None, :], (b_res["e_h"] / fs_b[:, None]).T, 0.0)
        elif np.any(ok_b):
            loc_ok = np.flatnonzero(ok_b)
            fs_ok = np.where(fscale_b[loc_ok] > 0.0, fscale_b[loc_ok], 1.0)
            orth_b_ph = np.ascontiguousarray((b_res["orth_h"][loc_ok] / fs_ok[:, None]).T, dtype=np.float64)
            spa_b = spa_signflip_cr2(orth_b_ph)
            p_spa[start + loc_ok] = np.clip(np.asarray(spa_b["p_spa"], dtype=np.float64), 0.0, 1.0)
            if el_spa_in_pass1:
                prec_b_ph = np.ascontiguousarray((b_res["prec_h"][loc_ok] * (fs_ok * fs_ok)[:, None]).T, dtype=np.float64)
                eh_b_ph = np.ascontiguousarray((b_res["e_h"][loc_ok] / fs_ok[:, None]).T, dtype=np.float64)
                se_b_ok = np.sqrt(np.maximum(b_res["V_cr2"][loc_ok], 1e-18)) / fs_ok
                el_b = el_spa_cr2(
                    orth_b_ph, precision_d=prec_b_ph, e_cr2=eh_b_ph,
                    v_post=se_b_ok * se_b_ok, df_post=b_res["df_raw"][loc_ok],
                    eb_mode="none", backend=el_spa_backend, n_threads=n_threads_i,
                )
                p_el_spa[start + loc_ok] = np.clip(np.asarray(el_b["p_el_spa"], dtype=np.float64), 0.0, 1.0)

    # Pre-EB scale-relative raw CR2 variance degeneracy gate (V1)
    if np.any(testable):
        raw_vc_gate = (
            np.isfinite(V_cr2_std)
            & np.isfinite(V_model_std)
            & (V_cr2_std > 1e-12 * np.maximum(V_model_std, 1e-300))
        )
        dropped_raw = testable & (~raw_vc_gate)
        if np.any(dropped_raw):
            testable[dropped_raw] = False
            beta_w_std[dropped_raw] = 0.0
            score_u_prof[dropped_raw] = 0.0
            info_prof_std[dropped_raw] = 0.0
            V_cr2_std[dropped_raw] = 1e12
            V_model_std[dropped_raw] = 1e12
            df_raw_all[dropped_raw] = 1.0
            if cluster_scores_meb is not None:
                cluster_scores_meb[dropped_raw] = 0.0
            if orth_soa is not None and prec_soa is not None:
                orth_soa[:, dropped_raw] = 0.0
                prec_soa[:, dropped_raw] = 0.0
                if e_h_soa is not None:
                    e_h_soa[:, dropped_raw] = 0.0
            p_spa[dropped_raw] = 1.0
            p_el_spa[dropped_raw] = 1.0

    # Empirical Bayes variance moderation (Matrix-EB / upward-safe / two-sided / none)
    V_post_std = V_cr2_std.copy()
    df_post = df_raw_all.copy()
    eb_ran = False
    eb_d0 = float("inf")
    eb_prior_ratio = 1.0
    matrix_eb_info: dict[str, object] | None = None

    n_test = int(np.sum(testable))
    if eb_mode != "none" and n_test > 1 and eb_thresh_f > 0.0:
        med_df = float(np.median(df_raw_all[testable]))
        if med_df < eb_thresh_f:
            if eb_mode == "matrix_eb":
                mean_ab_for_eb: np.ndarray | None = None
                if is_counts and sf_out is not None:
                    mean_ab_for_eb = np.zeros(G, dtype=np.float64)
                    if np.any(valid_row):
                        mean_ab_for_eb[valid_row] = np.mean(
                            np.maximum(Y_arr[valid_row], 0.0) / sf_out[None, :], axis=1
                        )
                score_gram_meb: np.ndarray | None = None
                diag_norm_meb: float | None = None
                nu_cap_meb = 20.0 if (H >= 3 and cluster_scores_meb is not None) else 0.0
                if H >= 3 and cluster_scores_meb is None and H <= 4096:
                    eb_apply_g = (
                        testable
                        & np.isfinite(df_raw_all)
                        & (df_raw_all >= 1.0 - 1e-5)
                        & np.isfinite(V_cr2_std)
                        & np.isfinite(V_model_std)
                    )
                    idx_apply_g = np.flatnonzero(eb_apply_g)
                    if idx_apply_g.size >= 2:
                        vm_pos = V_model_std[idx_apply_g]
                        pos_d = vm_pos[vm_pos > 0.0]
                        s_glob = float(np.median(pos_d)) if pos_d.size > 0 else 1.0
                        if not (math.isfinite(s_glob) and s_glob > 0.0):
                            s_glob = 1.0
                        vc_sc = np.where(eb_apply_g, V_cr2_std / s_glob, 1.0)
                        vm_sc = np.where(eb_apply_g, np.maximum(V_model_std / s_glob, 1e-18), 1.0)
                        sig_cl = max(float(np.median(vc_sc[idx_apply_g] - vm_sc[idx_apply_g])), 0.0)
                        v0_sc = vm_sc + sig_cl
                        tr_rat_g = np.maximum(vc_sc / np.maximum(v0_sc, 1e-18), 1e-18)
                        eb_fit_g = eb_apply_g.copy()
                        clean_g = eb_fit_g & (tr_rat_g > 1e-4) & (tr_rat_g < 1e6)
                        if int(np.sum(clean_g)) >= 2 and float(np.mean(clean_g[eb_fit_g])) >= 0.5:
                            eb_fit_g = clean_g
                        fit_idx_g = np.flatnonzero(eb_fit_g)
                    else:
                        fit_idx_g = np.zeros(0, dtype=np.int64)
                    if fit_idx_g.size >= 2:
                        M_sum_g = np.zeros((H, H), dtype=np.float64)
                        Gk_tot = 0
                        for b0 in range(0, fit_idx_g.size, batch_size):
                            sub_f = fit_idx_g[b0 : b0 + batch_size]
                            E_sub_f = E_ord_all[sub_f] if E_ord_all is not None else E_all[sub_f][:, ord_t]
                            b_f = _eval_fg_batch(E_sub_f, np.ones(sub_f.size, dtype=bool))
                            if not b_f["has_any"]:
                                continue
                            Z_wh_b = b_f["e_h"] - np.mean(b_f["e_h"], axis=1, keepdims=True)
                            f2_b = np.sum(Z_wh_b * Z_wh_b, axis=1)
                            ok_zb = np.isfinite(f2_b) & (f2_b > 1e-30)
                            n_ok_zb = int(np.sum(ok_zb))
                            if n_ok_zb == 0:
                                continue
                            Zu_b = Z_wh_b[ok_zb] / np.sqrt(f2_b[ok_zb])[:, None]
                            M_sum_g += Zu_b.T @ Zu_b
                            Gk_tot += n_ok_zb
                        if Gk_tot > 0:
                            score_gram_meb = 0.5 * (M_sum_g + M_sum_g.T) / float(Gk_tot)
                            diag_norm_meb = 1.0
                            nu_cap_meb = 20.0
                meb = matrix_eb_cr2(
                    V_cr2_std[:, None, None],
                    V_model_std[:, None, None],
                    df_raw_all,
                    mean_abundance=mean_ab_for_eb,
                    cluster_scores=cluster_scores_meb,
                    score_gram=score_gram_meb,
                    score_gram_diag_norm=diag_norm_meb,
                    eb_mask=testable,
                    n_clusters=H,
                    nu_cap=nu_cap_meb,
                    allow_downward=False,
                )
                V_post_eb = np.asarray(meb["V_post"], dtype=np.float64)[:, 0, 0]
                nu0_gene = np.asarray(meb["nu0_gene"], dtype=np.float64)
                V_post_std = np.where(testable, V_post_eb, 1e12)
                df_post = np.where(testable, np.maximum(df_raw_all + nu0_gene, 1.0), 1.0)
                eb_ran = True
                eb_d0 = float(meb["nu0_eff"])
                om0 = np.asarray(meb["omega0"], dtype=np.float64)
                eb_prior_ratio = float(np.median(om0[testable])) if np.any(testable) else 1.0
                matrix_eb_info = {
                    "nu0_raw": float(meb["nu0_raw"]),
                    "nu_max": float(meb["nu_max"]),
                    "nu0_eff": float(meb["nu0_eff"]),
                    "g_eff": float(meb["g_eff"]),
                    "g_eff_star": float(meb["g_eff_star"]),
                    "pr_ratio": float(meb["pr_ratio"]),
                    "nu0_gene": nu0_gene,
                    "omega0": om0,
                }
            else:
                ratio_sm = np.ones(G, dtype=np.float64)
                ratio_sm[testable] = np.clip(V_cr2_std[testable] / np.maximum(V_model_std[testable], 1e-18), 1e-4, 1e4)
                eb_fit = testable.copy()
                if n_test > 20:
                    clean = testable & (ratio_sm > 1e-3) & (ratio_sm < 1e3)
                    if int(np.sum(clean)) >= 2:
                        eb_fit = clean
                eb_d0, eb_prior_ratio, _ = _smyth_eb_parameters_pure(ratio_sm[eb_fit], df_raw_all[eb_fit])
                eb_ran = True
                prior_df = min(eb_d0, 50.0)
                if eb_mode == "two_sided":
                    w1 = df_raw_all / (df_raw_all + prior_df)
                    w2 = prior_df / (df_raw_all + prior_df)
                    V_post_std = np.where(testable, w1 * V_cr2_std + (w2 * eb_prior_ratio) * V_model_std, 1e12)
                    df_post = np.where(testable, df_raw_all + prior_df, 1.0)
                else:
                    w_eb = np.minimum(df_raw_all, prior_df)
                    V_cand = (df_raw_all * V_cr2_std + (w_eb * eb_prior_ratio) * V_model_std) / (df_raw_all + w_eb)
                    V_post_std = np.where(testable, np.maximum(V_cr2_std, V_cand), 1e12)

    testable = (
        testable
        & np.isfinite(V_post_std)
        & (V_post_std > 1e-12 * np.maximum(V_model_std, 1e-300))
    )
    t_idx = np.flatnonzero(testable)

    fs_safe = np.where(testable & (feat_scale_all > 0.0), feat_scale_all, 1.0)
    se_std = np.where(testable, np.sqrt(np.maximum(V_post_std, 1e-18)), 1e6)
    se_mod_std = np.where(testable, np.sqrt(np.maximum(V_model_std, 1e-18)), 1e6)
    t_stat = np.where(testable, beta_w_std / np.maximum(se_std, 1e-12), 0.0)

    log_shr = np.where(testable, beta_w_std / fs_safe, 0.0)
    log_shr_sd = np.where(testable, beta_w_std, 0.0)
    se_comp = np.where(testable, se_std / fs_safe, 1e6)
    se_model = np.where(testable, se_mod_std / fs_safe, 1e6)
    score_u_1d = np.where(testable, score_u_prof * fs_safe, 0.0)
    info_prof_1d = np.where(testable, info_prof_std * (fs_safe * fs_safe), 0.0)

    p_comp = np.ones(G, dtype=np.float64)
    if t_idx.size > 0:
        p_comp[t_idx] = np.clip(
            np.asarray(t_sf_two_sided(t_stat[t_idx], df_post[t_idx]), dtype=np.float64),
            0.0,
            1.0,
        )

    if gamma_scale_f > 0.0:
        sc = scale_propagated_pvalues(log_shr, se_comp, df_post, gamma_scale=gamma_scale_f)
        se_total = np.where(testable, sc["se_total_log2"], 1e6)
        p_scale = np.where(testable, sc["p_scale"], 1.0)
    else:
        se_total = se_comp.copy()
        p_scale = p_comp.copy()

    gamma_star = np.zeros(G, dtype=np.float64)
    sig_idx = np.flatnonzero(testable & (p_comp < 0.05))
    if sig_idx.size > 0:
        gamma_star[sig_idx] = scale_robustness_breakpoint(
            log_shr[sig_idx], se_comp[sig_idx], df=df_post[sig_idx]
        )

    donor_evidence: DonorEvidence | None = None
    if orth_soa is not None and prec_soa is not None:
        if np.any(~testable):
            orth_soa[:, ~testable] = 0.0
            prec_soa[:, ~testable] = 0.0
            if e_h_soa is not None:
                e_h_soa[:, ~testable] = 0.0
        if emit_ev:
            w_tot = np.sum(prec_soa, axis=0)
            h_share = np.where(
                (w_tot[None, :] > 0.0) & (prec_soa > 0.0),
                prec_soa / np.where(w_tot[None, :] > 0.0, w_tot[None, :], 1.0),
                0.0,
            )
            beta_d = np.where(h_share > 1e-12, orth_soa / np.where(h_share > 1e-12, h_share, 1.0), np.nan)
            donor_evidence = DonorEvidence(
                donor_ids=tuple(str(lv) for lv in cl_levels),
                orth_scores=orth_soa,
                feature_ids=fids,
                n_obs=n_h.astype(np.int64),
                beta_d=beta_d,
                precision_d=prec_soa,
                design_type="cr2",
                modality="survival_finegray",
                metadata={
                    "model": "mundlak_laplace_frailty_finegray",
                    "primary_event": int(primary_event),
                    "competing_event": int(competing_event),
                    "ipcw_stratify": ipcw_strat_b,
                    "max_ipcw_weight": max_ipcw_f,
                    "n_ipcw_weights_capped": int(fg_km["n_ipcw_weights_capped"]),
                    "frailty_tau2": tau2_hat,
                },
            )
        if t_idx.size > 0:
            spa_res = spa_signflip_cr2(orth_soa[:, t_idx])
            p_spa[t_idx] = np.clip(np.asarray(spa_res["p_spa"], dtype=np.float64), 0.0, 1.0)
            el_res = el_spa_cr2(
                orth_soa[:, t_idx],
                precision_d=prec_soa[:, t_idx],
                e_cr2=e_h_soa[:, t_idx] if e_h_soa is not None else None,
                v_post=se_comp[t_idx] * se_comp[t_idx],
                df_post=df_post[t_idx],
                eb_mode="none",
                backend=el_spa_backend,
                n_threads=n_threads_i,
            )
            p_el_spa[t_idx] = np.clip(np.asarray(el_res["p_el_spa"], dtype=np.float64), 0.0, 1.0)
    else:
        if np.any(~testable):
            p_spa[~testable] = 1.0
            p_el_spa[~testable] = 1.0
        if (not el_spa_in_pass1) and t_idx.size > 0:
            for b0 in range(0, t_idx.size, batch_size):
                sub_idx = t_idx[b0 : b0 + batch_size]
                E_sub = E_ord_all[sub_idx] if E_ord_all is not None else E_all[sub_idx][:, ord_t]
                b_res2 = _eval_fg_batch(E_sub, np.ones(sub_idx.size, dtype=bool))
                if not b_res2["has_any"]:
                    continue
                fs_sub = np.where(b_res2["fscale"] > 0.0, b_res2["fscale"], 1.0)
                orth_sub = np.ascontiguousarray((b_res2["orth_h"] / fs_sub[:, None]).T, dtype=np.float64)
                prec_sub = np.ascontiguousarray((b_res2["prec_h"] * (fs_sub * fs_sub)[:, None]).T, dtype=np.float64)
                eh_sub = np.ascontiguousarray((b_res2["e_h"] / fs_sub[:, None]).T, dtype=np.float64)
                el_sub = el_spa_cr2(
                    orth_sub, precision_d=prec_sub, e_cr2=eh_sub,
                    v_post=se_comp[sub_idx] * se_comp[sub_idx], df_post=df_post[sub_idx],
                    eb_mode="none", backend=el_spa_backend, n_threads=n_threads_i,
                )
                p_el_spa[sub_idx] = np.clip(np.asarray(el_sub["p_el_spa"], dtype=np.float64), 0.0, 1.0)

    shr = np.where(testable, np.exp(np.clip(log_shr, -50.0, 50.0)), 1.0)
    shr_sd = np.where(testable, np.exp(np.clip(log_shr_sd, -50.0, 50.0)), 1.0)

    if np.any(invalid_row):
        for arr in (
            log_shr, shr, log_shr_sd, shr_sd, se_comp, se_total, se_model,
            t_stat, df_post, df_raw_all, p_comp, p_scale, p_spa, p_el_spa,
            gamma_star, score_u_1d, info_prof_1d, loglik_all,
        ):
            arr[invalid_row] = np.nan

    q_comp = bh_adjust(p_comp)
    q_scale = bh_adjust(p_scale)
    q_spa = bh_adjust(p_spa)
    q_el_spa = bh_adjust(p_el_spa)

    out: dict[str, object] = {
        "log_shr": log_shr,
        "subdist_hr": shr,
        "log_shr_sd": log_shr_sd,
        "subdist_hr_sd": shr_sd,
        "log_hr": log_shr,
        "hazard_ratio": shr,
        "log_hr_sd": log_shr_sd,
        "hazard_ratio_sd": shr_sd,
        "se_comp": se_comp,
        "se_total": se_total,
        "se_model": se_model,
        "t_stat": t_stat,
        "df_eff": df_post,
        "df_raw": df_raw_all,
        "p_comp": p_comp,
        "q_comp": q_comp,
        "p_ph": p_comp,
        "q_ph": q_comp,
        "p_scale": p_scale,
        "q_scale": q_scale,
        "p_spa": p_spa,
        "q_spa": q_spa,
        "p_spa_ph": p_spa,
        "q_spa_ph": q_spa,
        "p_el_spa": p_el_spa,
        "q_el_spa": q_el_spa,
        "p_el_spa_ph": p_el_spa,
        "q_el_spa_ph": q_el_spa,
        "gamma_scale": gamma_scale_f,
        "gamma_star": gamma_star,
        "testable": testable,
        "loglik": loglik_all,
        "score_u": score_u_1d,
        "info_prof": info_prof_1d,
        "beta_w_std": beta_w_std,
        "score_u_prof": score_u_prof,
        "info_prof_std": info_prof_std,
        "V_cr2_std": V_cr2_std,
        "V_model_std": V_model_std,
        "V_post_std": V_post_std,
        "n_samples": int(N),
        "n_events": int(n_primary),
        "n_primary_events": int(n_primary),
        "n_competing_events": int(n_competing),
        "n_censored": int(n_censored),
        "n_clusters": int(H),
        "n_active_clusters": int(H),
        "n_multi_patient_clusters": int(n_multi_h),
        "primary_event": int(primary_event),
        "competing_event": int(competing_event),
        "ipcw_stratify": ipcw_strat_b,
        "max_ipcw_weight": max_ipcw_f,
        "n_ipcw_weights_capped": int(fg_km["n_ipcw_weights_capped"]),
        "g_km_min": float(fg_km["g_km_min"]),
        "frailty_tau2": float(tau2_hat),
        "frailty_u": null_fit["u"],
        "frailty_laplace_ll": float(null_fit["ll_lap"]),
        "frailty_laplace_ll0": float(null_fit["ll_lap0"]),
        "insufficient_events": False,
        "null_fg_gamma": null_fit["gamma"],
        "null_fg_converged": True,
        "null_fg_loglik": float(null_fit["ll_fg"]),
        "eb_ran": bool(eb_ran),
        "eb_d0": float(eb_d0),
        "eb_prior_ratio": float(eb_prior_ratio),
        "n_polished_null": int(n_pol_null),
        "n_polished_full": int(n_pol_full),
        "survival_backend": "native" if use_native else "python",
        "size_factors": sf_out,
        "feature_ids": fids,
        "donor_evidence": donor_evidence,
    }
    if eb_mode == "matrix_eb":
        out["matrix_eb_info"] = matrix_eb_info
    return out


def generate_finegray_feature_receipt(
    res: Mapping[str, Any],
    feature: int | str = 0,
    *,
    component: str = "auto",
    use_scale: bool = False,
    max_flips: int = 131072,
    seed: int = 0,
    alpha: float = 0.05,
    backend: str = "auto",
) -> FeatureMathReceipt:
    """Emit a Layer 2 ``FeatureMathReceipt`` for one feature from Fine-Gray or longitudinal survival results."""
    if component not in ("auto", "level", "slope", "slope_given_level", "level_given_slope"):
        raise ValueError(
            f"component must be 'auto', 'level', 'slope', 'slope_given_level', or 'level_given_slope', "
            f"got {component!r}."
        )

    # Resolve longitudinal vs Fine-Gray / Cox result dictionaries cleanly
    is_long = "level_result" in res and "slope_result" in res
    if is_long:
        comp_use = "level" if component == "auto" else component
        if comp_use == "level":
            sub_res = res["level_result"]
            ev = res.get("donor_evidence_level")
            if ev is None and isinstance(sub_res, Mapping):
                ev = sub_res.get("donor_evidence")
            src = sub_res if isinstance(sub_res, Mapping) else res
        elif comp_use == "slope":
            sub_res = res["slope_result"]
            ev = res.get("donor_evidence_slope")
            if ev is None and isinstance(sub_res, Mapping):
                ev = sub_res.get("donor_evidence")
            src = sub_res if isinstance(sub_res, Mapping) else res
        elif comp_use == "slope_given_level":
            ev = res.get("donor_evidence_slope_given_level")
            src = {
                "log_hr": res.get("beta_slope_given_level"),
                "se_comp": res.get("se_slope_given_level"),
                "df_eff": res.get("df_slope_given_level"),
                "p_comp": res.get("p_slope_given_level"),
                "q_comp": res.get("q_slope_given_level"),
                "testable": res.get("testable_slope_given_level"),
            }
        else:
            ev = res.get("donor_evidence_level_given_slope")
            src = {
                "log_hr": res.get("beta_level_given_slope"),
                "se_comp": res.get("se_level_given_slope"),
                "df_eff": res.get("df_level_given_slope"),
                "p_comp": res.get("p_level_given_slope"),
                "q_comp": res.get("q_level_given_slope"),
                "testable": res.get("testable_level_given_slope"),
            }
    else:
        ev = res.get("donor_evidence")
        src = res

    if not isinstance(ev, DonorEvidence):
        raise ValueError(
            "res does not contain a valid DonorEvidence tensor (pass return_donor_evidence=True)."
        )
    fids = tuple(ev.feature_ids) if ev.feature_ids is not None else tuple(res.get("feature_ids", ()))
    G = ev.n_features
    if isinstance(feature, (int, np.integer)) and not isinstance(feature, (bool, np.bool_)):
        g_idx = int(feature)
        if g_idx < 0:
            g_idx += G
        if g_idx < 0 or g_idx >= G:
            raise IndexError(f"Feature index {int(feature)} out of bounds for G={G}.")
    elif isinstance(feature, str):
        try:
            g_idx = list(fids).index(feature)
        except ValueError as exc:
            raise KeyError(f"Feature {feature!r} not found in DonorEvidence feature_ids.") from exc
    else:
        raise TypeError(f"feature must be int or str, got {type(feature).__name__}.")

    eff_arr = src.get("log_shr", src.get("log_hr"))
    se_arr = src.get("se_total" if use_scale else "se_comp")
    df_arr = src.get("df_eff", src.get("df_ph"))
    p_arr = src.get("p_scale" if use_scale else "p_comp", src.get("p_ph"))
    q_arr = src.get("q_scale" if use_scale else "q_comp", src.get("q_ph"))
    testable_arr = src.get("testable")

    eff = float(eff_arr[g_idx]) if eff_arr is not None else None
    se = float(se_arr[g_idx]) if se_arr is not None else None
    df = float(df_arr[g_idx]) if df_arr is not None else None
    p_param = float(p_arr[g_idx]) if p_arr is not None else None
    q_val = float(q_arr[g_idx]) if q_arr is not None else None
    stat = (eff / se) if (eff is not None and se is not None and math.isfinite(eff) and math.isfinite(se) and se > 0.0) else None
    n_tests = int(np.sum(np.asarray(testable_arr, dtype=bool))) if testable_arr is not None else G

    return generate_feature_receipt(
        ev,
        feature=g_idx,
        effect=eff,
        se=se,
        stat=stat,
        df=df,
        p_param=p_param,
        q_val=q_val,
        max_flips=max_flips,
        seed=seed,
        alpha=float(alpha),
        n_tests=max(n_tests, 1),
        backend=backend,
    )


# ---------------------------------------------------------------------------
# Spec 08.3 Part 2: Causal Two-Stage Longitudinal-Survival Landmark Bridge
# ---------------------------------------------------------------------------


def _normalize_lme_robust(lme_robust: str | bool) -> str:
    """Validate and normalize `lme_robust` to `'gaussian'` or `'student_t'`."""
    if isinstance(lme_robust, (bool, np.bool_)):
        return "student_t" if bool(lme_robust) else "gaussian"
    if isinstance(lme_robust, str):
        key = lme_robust.strip().lower().replace("-", "_")
        if key == "gaussian":
            return "gaussian"
        if key in ("student_t", "t"):
            return "student_t"
    raise ValueError(
        f"lme_robust must be False/'gaussian' or True/'student_t', got {lme_robust!r}."
    )


def _validate_lme_df(lme_df: float) -> float:
    """Validate positive finite Student-t degrees of freedom `lme_df`."""
    if isinstance(lme_df, (bool, np.bool_)):
        raise ValueError(f"lme_df must be a positive finite float, got {lme_df!r}.")
    nu = float(lme_df)
    if not (math.isfinite(nu) and nu > 0.0):
        raise ValueError(f"lme_df must be a positive finite float, got {lme_df!r}.")
    return nu


def _eval_blup_posterior_step(
    p_g: np.ndarray,
    u_t: np.ndarray,
    y_t: np.ndarray,
    w_obs: np.ndarray,
    N_pat: int,
    mu_c: np.ndarray,
    Sig_c: np.ndarray,
    s2_c: float,
    allow_slope: bool,
    fixed_slope: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact cancellation-free weighted 2x2 Cauchy-Binet BLUP E-step in standardized (y_t, u_t) coordinates.

    Handles arbitrary per-observation weights `w_obs >= 0` (unit weights for Gaussian LME-EM,
    Gamma scale-mixture posterior means for Student-t VB-EM), 0-visit patients (exact prior
    mean & covariance), 1-visit patients (exact covariance-coupled shrinkage), random-intercept
    with shared fixed population slope (`allow_slope=False, fixed_slope=True`), and pure
    random-intercept-only (`allow_slope=False, fixed_slope=False`) models without ever inverting `Sig_c`.
    """
    inv_s2 = 1.0 / max(s2_c, 1e-30)
    s00, s01, s11 = float(Sig_c[0, 0]), float(Sig_c[0, 1]), float(Sig_c[1, 1])
    if not allow_slope:
        s01 = 0.0
        s11 = 0.0
    gm_S = math.sqrt(max(s00 * s11, 0.0))
    det_S = max((gm_S - abs(s01)) * (gm_S + abs(s01)), 0.0)

    if y_t.size > 0:
        sw_i = np.bincount(p_g, weights=w_obs, minlength=N_pat).astype(np.float64)
        su_w = np.bincount(p_g, weights=w_obs * u_t, minlength=N_pat).astype(np.float64)
        suu_w = np.bincount(p_g, weights=w_obs * (u_t * u_t), minlength=N_pat).astype(np.float64)
        sy_w = np.bincount(p_g, weights=w_obs * y_t, minlength=N_pat).astype(np.float64)
        suy_w = np.bincount(p_g, weights=w_obs * (u_t * y_t), minlength=N_pat).astype(np.float64)
        u_bar_w = np.where(sw_i > 0.0, su_w / np.maximum(sw_i, 1e-300), 0.0)
        du_w = u_t - u_bar_w[p_g]
        ss_u_w = np.bincount(p_g, weights=w_obs * (du_w * du_w), minlength=N_pat).astype(np.float64)
        det_A_w = sw_i * ss_u_w
    else:
        sw_i = np.zeros(N_pat, dtype=np.float64)
        su_w = np.zeros(N_pat, dtype=np.float64)
        suu_w = np.zeros(N_pat, dtype=np.float64)
        sy_w = np.zeros(N_pat, dtype=np.float64)
        suy_w = np.zeros(N_pat, dtype=np.float64)
        det_A_w = np.zeros(N_pat, dtype=np.float64)

    tr_AS = np.maximum(sw_i * s00 + 2.0 * su_w * s01 + suu_w * s11, 0.0)
    det_m = 1.0 + inv_s2 * tr_AS + (inv_s2 * inv_s2) * (det_A_w * det_S)
    inv_det = 1.0 / det_m
    ds_inv_s2 = det_S * inv_s2
    V00_c = np.maximum((s00 + ds_inv_s2 * suu_w) * inv_det, 0.0)
    V01_c = (s01 - ds_inv_s2 * su_w) * inv_det if allow_slope else np.zeros(N_pat, dtype=np.float64)
    V11_c = (
        np.maximum((s11 + ds_inv_s2 * sw_i) * inv_det, 0.0)
        if allow_slope
        else np.zeros(N_pat, dtype=np.float64)
    )

    mu0 = float(mu_c[0])
    mu1 = float(mu_c[1]) if (allow_slope or fixed_slope) else 0.0
    r0 = sy_w - (sw_i * mu0 + su_w * mu1)
    r1 = suy_w - (su_w * mu0 + suu_w * mu1)
    b0 = mu0 + inv_s2 * (V00_c * r0 + V01_c * r1)
    if allow_slope:
        b1 = mu1 + inv_s2 * (V01_c * r0 + V11_c * r1)
    elif fixed_slope:
        b1 = np.full(N_pat, mu1, dtype=np.float64)
    else:
        b1 = np.zeros(N_pat, dtype=np.float64)
    return b0, b1, V00_c, V01_c, V11_c, det_m


def _fit_longitudinal_blup_trajectories(
    p_idx_obs: np.ndarray,
    dt_obs: np.ndarray,
    Y_obs: np.ndarray,
    N_L: int,
    *,
    max_em_iter: int | None = None,
    tol: float = 1e-8,
    lme_robust: str | bool = False,
    lme_df: float = 4.0,
    return_frozen_params: bool = False,
    return_elbo_trace: bool = False,
) -> dict[str, Any]:
    """Fit per-biomarker empirical-Bayes BLUP linear trajectory models y_{ik} = alpha_i + gamma_i * dt_{ik} + eps_{ik}.

    Vectorized closed-form 2x2 LME-EM in centered, dimensionless standardized (y, u) coordinates
    across N_L landmark patients (strictly zero SciPy, strictly label-blind to post-landmark
    survival outcomes, strictly equivariant to positive biomarker/time rescaling and time shifts).

    Supports:
      - `lme_robust=False` / `'gaussian'` (default): exact Gaussian LME-EM (100% bit-exact parity
        on non-degenerate longitudinal biomarkers; default `max_em_iter=300`).
      - `lme_robust=True` / `'student_t'`: exact observation-level Student-t scale-mixture VB-EM
        (`eps_{ik} | w_{ik} ~ N(0, sigma^2 / w_{ik})`, `w_{ik} ~ Gamma(nu/2, nu/2)` with `nu=lme_df`)
        using weighted cancellation-free Cauchy-Binet E-steps, monotone ELBO-safeguarded Cholesky
        Anderson(4) / SQUAREM acceleration (default `max_em_iter=500`), and an automatic discrete
        zero-atom singularity guard (`gaussian_zero_atom_fallback` when >= 50% of multi-visit
        patients have exact zero within-patient variance on a non-constant ordinal scale).
      - Exact time-invariant (`within_var_t <= 1e-10`) and floor-collapsed slope variance guards
        emitting `slope_identifiable` and preserving shared population slopes via exact 2x2 GLS/ECME.
    """
    lme_mode = _normalize_lme_robust(lme_robust)
    nu_df = _validate_lme_df(lme_df)
    is_student_t = lme_mode == "student_t"

    G, M_used = Y_obs.shape
    alpha_blup = np.zeros((G, N_L), dtype=np.float64)
    gamma_blup = np.zeros((G, N_L), dtype=np.float64)
    post_var = np.zeros((G, N_L, 2, 2), dtype=np.float64)
    prior_mean = np.zeros((G, 2), dtype=np.float64)
    prior_cov = np.zeros((G, 2, 2), dtype=np.float64)
    resid_var = np.zeros(G, dtype=np.float64)
    attenuation_level = np.zeros(G, dtype=np.float64)
    attenuation_slope = np.zeros(G, dtype=np.float64)
    reliability_identifiable = np.ones(G, dtype=bool)
    level_identifiable = np.ones(G, dtype=bool)
    slope_identifiable = np.zeros(G, dtype=bool)
    valid_gene = np.ones(G, dtype=bool)
    n_patients_observed = np.zeros(G, dtype=np.int64)
    lme_mode_per_gene: list[str] = [lme_mode for _ in range(G)]
    lme_converged = np.zeros(G, dtype=bool)
    lme_n_iter = np.zeros(G, dtype=np.int64)
    lme_final_diff = np.full(G, np.nan, dtype=np.float64)
    lme_final_elbo = np.full(G, np.nan, dtype=np.float64)
    frozen_params: list[dict[str, Any]] | None = [] if return_frozen_params else None
    elbo_traces: list[list[float]] | None = [] if return_elbo_trace else None

    dt2_obs = dt_obs * dt_obs
    all_finite_obs = np.all(np.isfinite(Y_obs))
    if all_finite_obs:
        n_i_shared = np.bincount(p_idx_obs, minlength=N_L).astype(np.float64)
        st_shared = np.bincount(p_idx_obs, weights=dt_obs, minlength=N_L).astype(np.float64)
        stt_shared = np.bincount(p_idx_obs, weights=dt2_obs, minlength=N_L).astype(np.float64)
    else:
        n_i_shared = st_shared = stt_shared = None

    def _proj_psd_2x2(S: np.ndarray, fl0: float, fl1: float) -> np.ndarray:
        a = float(S[0, 0])
        b = 0.5 * float(S[0, 1] + S[1, 0])
        d = float(S[1, 1])
        tr = 0.5 * (a + d)
        diff = 0.5 * (a - d)
        rad = math.hypot(diff, b)
        l1 = max(tr + rad, 0.0)
        l2 = max(tr - rad, 0.0)
        vx = (diff + rad) if diff >= 0.0 else b
        vy = b if diff >= 0.0 else (rad - diff)
        nrm = math.hypot(vx, vy)
        c, s = (vx / nrm, vy / nrm) if nrm > 0.0 else (1.0, 0.0)
        out = np.array(
            [
                [l1 * c * c + l2 * s * s, (l1 - l2) * c * s],
                [(l1 - l2) * c * s, l1 * s * s + l2 * c * c],
            ],
            dtype=np.float64,
        )
        out[0, 0] = max(out[0, 0], fl0)
        out[1, 1] = max(out[1, 1], fl1)
        max_b = math.sqrt(max(out[0, 0] * out[1, 1], 0.0)) * (1.0 - 1e-10)
        out[0, 1] = out[1, 0] = float(np.clip(out[0, 1], -max_b, max_b))
        return out

    a_gamma_t = 0.5 * (nu_df + 1.0) if is_student_t else 0.0
    if is_student_t:
        a0_t = 0.5 * nu_df
        if a0_t > 1e6:
            # Exact Stirling series for lgamma(a0 + 0.5) - lgamma(a0) - 0.5 * log(a0) (no overflow up to 1e308)
            inv_a0 = 1.0 / a0_t
            t_elbo_base = -0.125 * inv_a0 + (1.0 / 192.0) * (inv_a0 * inv_a0 * inv_a0)
        else:
            t_elbo_base = math.lgamma(a0_t + 0.5) - math.lgamma(a0_t) - 0.5 * math.log(a0_t)
    else:
        t_elbo_base = 0.0
    log_2pi = math.log(2.0 * math.pi)

    for g in range(G):
        y_g = Y_obs[g]
        if all_finite_obs:
            p_g = p_idx_obs
            dt_g = dt_obs
            y_fin = y_g
            n_i = n_i_shared
            st_i = st_shared
            stt_i = stt_shared
        else:
            fin = np.isfinite(y_g)
            if not np.any(fin):
                valid_gene[g] = False
                reliability_identifiable[g] = False
                level_identifiable[g] = False
                slope_identifiable[g] = False
                if frozen_params is not None:
                    frozen_params.append({"valid": False})
                if elbo_traces is not None:
                    elbo_traces.append([])
                continue
            p_g = p_idx_obs[fin]
            dt_g = dt_obs[fin]
            y_fin = y_g[fin]
            n_i = np.bincount(p_g, minlength=N_L).astype(np.float64)
            st_i = np.bincount(p_g, weights=dt_g, minlength=N_L).astype(np.float64)
            stt_i = np.bincount(p_g, weights=dt_g * dt_g, minlength=N_L).astype(np.float64)

        assert n_i is not None and st_i is not None and stt_i is not None
        obs_pat = n_i > 0.0
        n_patients_observed[g] = int(np.sum(obs_pat))
        # Unconditionally require >= 2 observed patients (fixes N_L=0 and N_L=1 bypass)
        if y_fin.size == 0 or int(n_patients_observed[g]) < 2:
            valid_gene[g] = False
            reliability_identifiable[g] = False
            level_identifiable[g] = False
            slope_identifiable[g] = False
            if frozen_params is not None:
                frozen_params.append({"valid": False})
            if elbo_traces is not None:
                elbo_traces.append([])
            continue

        y_mean = float(np.mean(y_fin))
        y_fin_c = y_fin - y_mean
        sy_i = np.bincount(p_g, weights=y_fin_c, minlength=N_L).astype(np.float64)

        var_y = float(np.var(y_fin_c, ddof=1)) if y_fin_c.size > 1 else 0.0
        if not (math.isfinite(var_y) and var_y > 0.0):
            alpha_blup[g, :] = y_mean
            prior_mean[g, 0] = y_mean
            reliability_identifiable[g] = False
            level_identifiable[g] = False
            slope_identifiable[g] = False
            if frozen_params is not None:
                frozen_params.append(
                    {
                        "valid": True,
                        "reliability_identifiable": False,
                        "constant_feature": True,
                        "slope_identifiable": False,
                        "allow_slope": False,
                        "y_loc": y_mean,
                        "s_y": 0.0,
                        "prior_mean_orig": prior_mean[g].copy(),
                        "prior_cov_orig": prior_cov[g].copy(),
                    }
                )
            if elbo_traces is not None:
                elbo_traces.append([])
            continue

        if not np.any(n_i >= 2.0):
            # Single-observation-per-patient regime: Sigma_00 and sigma^2 are not separately
            # identifiable from y_i = alpha_i + eps_i; preserve raw levels without arbitrary shrinkage.
            reliability_identifiable[g] = False
            slope_identifiable[g] = False
            alpha_blup[g, :] = y_mean
            alpha_blup[g, obs_pat] = y_mean + sy_i[obs_pat] / n_i[obs_pat]
            gamma_blup[g, :] = 0.0
            prior_mean[g, 0] = y_mean
            prior_mean[g, 1] = 0.0
            prior_cov[g, 0, 0] = var_y
            post_var[g, ~obs_pat, 0, 0] = var_y
            resid_var[g] = np.nan
            attenuation_level[g] = np.nan
            attenuation_slope[g] = 0.0
            if frozen_params is not None:
                frozen_params.append(
                    {
                        "valid": True,
                        "reliability_identifiable": False,
                        "constant_feature": False,
                        "slope_identifiable": False,
                        "allow_slope": False,
                        "y_loc": y_mean,
                        "s_y": math.sqrt(var_y),
                        "prior_mean_orig": prior_mean[g].copy(),
                        "prior_cov_orig": prior_cov[g].copy(),
                    }
                )
            if elbo_traces is not None:
                elbo_traces.append([])
            continue

        # Two-pass cancellation-free within-patient time sum-of-squares (100% shift & scale equivariant)
        t_mean = float(np.mean(dt_g))
        dt_c = dt_g - t_mean
        t_span = float(np.ptp(dt_c)) if dt_c.size > 0 else 0.0
        st_c_raw = np.bincount(p_g, weights=dt_c, minlength=N_L).astype(np.float64)
        mean_t_pat = np.where(obs_pat, st_c_raw / np.maximum(n_i, 1.0), 0.0)
        dt_dev = dt_c - mean_t_pat[p_g]
        ss_t_pat = np.bincount(p_g, weights=dt_dev * dt_dev, minlength=N_L).astype(np.float64)
        # Exact per-patient distinct-timestamp range + global span floor eliminates 1-ULP replicate ghosts
        t_min_pat = np.full(N_L, np.inf, dtype=np.float64)
        t_max_pat = np.full(N_L, -np.inf, dtype=np.float64)
        np.minimum.at(t_min_pat, p_g, dt_c)
        np.maximum.at(t_max_pat, p_g, dt_c)
        distinct_t_pat = obs_pat & (t_max_pat > t_min_pat)
        ss_t_pat = np.where(distinct_t_pat, ss_t_pat, 0.0)
        max_ss_t = float(np.max(ss_t_pat)) if ss_t_pat.size > 0 else 0.0
        span_floor = 1e-22 * n_i * (t_span * t_span)
        has_slope = (
            (n_i >= 2.0)
            & distinct_t_pat
            & (t_span > 0.0)
            & (max_ss_t > 0.0)
            & (ss_t_pat > np.maximum(1e-12 * max(max_ss_t, 1e-300), span_floor))
        )
        n_has_slope = int(np.sum(has_slope))
        has_df_err = has_slope & (n_i >= 3.0)
        df_err = float(np.sum(n_i[has_df_err] - 2.0)) if np.any(has_df_err) else 0.0

        # Scale- & shift-invariant standardization: y_t = (y - y_loc) / s_y, u_t = (dt - t_mean) / s_t
        s_y_std = math.sqrt(var_y)
        multi_pat = n_i >= 2.0
        multi_mask = multi_pat[p_g]
        df_within = float(np.sum(n_i[multi_pat] - 1.0))

        # Discrete zero-atom singularity guard (Item 2, Catch #1): on ordinal scales (e.g. 0..4) where
        # >= 50% of multi-visit patients have exact zero within-patient variance (0->0->0) yet the feature
        # is not wholly time-invariant, Student-t VB-EM collapses sigma^2 -> floor and downweights genuine
        # clinical changes as outliers. Automatically fall back to Gaussian LME-EM per feature.
        use_student_t_g = is_student_t
        lme_mode_g = lme_mode
        if is_student_t:
            # Binary/2-level biomarkers (e.g. {0, 1} smoking recorded only on status changes)
            # break Student-t scale-mixture variance estimation even when frac_zero_within_pat == 0.
            if int(np.unique(y_fin).size) <= 2:
                use_student_t_g = False
                lme_mode_g = "gaussian_zero_atom_fallback"
            elif df_within > 0.0:
                inv_sy_std = 1.0 / s_y_std
                y_std_chk = y_fin_c * inv_sy_std
                sy_std_chk = sy_i * inv_sy_std
                ym_std_pat = np.where(obs_pat, sy_std_chk / np.maximum(n_i, 1.0), 0.0)
                ydev_std = y_std_chk - ym_std_pat[p_g]
                within_var_std = float(np.dot(ydev_std[multi_mask], ydev_std[multi_mask])) / max(df_within, 1.0)
                ss_y_std_pat = np.bincount(p_g, weights=ydev_std * ydev_std, minlength=N_L).astype(np.float64)
                frac_zero_within_pat = float(np.mean(ss_y_std_pat[multi_pat] <= 1e-12))
                if within_var_std > 1e-10 and frac_zero_within_pat >= 0.50:
                    use_student_t_g = False
                    lme_mode_g = "gaussian_zero_atom_fallback"
        lme_mode_per_gene[g] = lme_mode_g
        max_iter_g = (500 if use_student_t_g else 300) if max_em_iter is None else int(max_em_iter)

        if use_student_t_g:
            # LOD-safe, outlier-immune, strictly affine-equivariant robust scale ladder
            y_med = float(np.median(y_fin))
            abs_dev = np.abs(y_fin - y_med)
            mad = float(np.median(abs_dev)) * 1.482602218505602
            q05, q25, q75, q95 = np.percentile(y_fin, [5.0, 25.0, 75.0, 95.0])
            iqr_s = float(q75 - q25) / 1.3489795003921634
            q90_s = float(q95 - q05) / 3.289707253902945
            ref_spread = max(iqr_s, q90_s, 0.0)
            if math.isfinite(mad) and mad > 0.0 and mad >= 0.05 * ref_spread:
                y_loc = y_med
                s_y = mad
            elif math.isfinite(iqr_s) and iqr_s > 0.0 and iqr_s >= 0.05 * max(q90_s, 0.0):
                y_loc = y_med
                s_y = iqr_s
            elif math.isfinite(q90_s) and q90_s > 0.0:
                y_loc = y_med
                s_y = q90_s
            else:
                y_ptp = float(np.ptp(y_fin))
                nz_dev = abs_dev[abs_dev > 1e-6 * y_ptp] if y_ptp > 0.0 else np.zeros(0, dtype=np.float64)
                if nz_dev.size > 0:
                    y_loc = y_med
                    s_y = float(np.median(nz_dev)) * 1.482602218505602
                else:
                    y_loc = y_mean
                    s_y = s_y_std
            y_fin_loc = y_fin - y_loc
            inv_sy = 1.0 / s_y
            y_t = y_fin_loc * inv_sy
            sy_t = np.bincount(p_g, weights=y_t, minlength=N_L).astype(np.float64)
        else:
            y_loc = y_mean
            s_y = s_y_std
            inv_sy = 1.0 / s_y
            y_t = y_fin_c * inv_sy
            sy_t = sy_i * inv_sy

        # Exact time-invariant biomarker guard (Item 1): check standardized within-patient y variance
        y_mean_pat = np.where(obs_pat, sy_t / np.maximum(n_i, 1.0), 0.0)
        y_dev_pat = y_t - y_mean_pat[p_g]
        within_var_t = float(np.dot(y_dev_pat[multi_mask], y_dev_pat[multi_mask])) / max(df_within, 1.0)
        allow_slope_g = bool((n_has_slope >= 2) and (within_var_t > 1e-10))

        if allow_slope_g:
            dt_var_s = ss_t_pat[has_slope] / n_i[has_slope]
            dt_scale2 = max(float(np.percentile(dt_var_s, 75)), 0.25 * float(np.mean(dt_var_s)))
            if not (math.isfinite(dt_scale2) and dt_scale2 > 0.0):
                dt_scale2 = max(float(np.mean(dt_var_s)), 1e-300)
            s_t = math.sqrt(dt_scale2)
        else:
            s_t = 1.0
        inv_st = 1.0 / s_t
        delta_t = t_mean * inv_st  # shear shift from centered u_t=0 back to landmark dt=0

        u_t = dt_c * inv_st
        su_t = st_c_raw * inv_st
        suu_t = np.bincount(p_g, weights=u_t * u_t, minlength=N_L).astype(np.float64)
        det_A_t = n_i * (ss_t_pat * (inv_st * inv_st))  # exact n_i * sum_k (u_{ik} - mean_i(u))^2 >= 0
        suy_t = np.bincount(p_g, weights=u_t * y_t, minlength=N_L).astype(np.float64)

        # Zero empirical slope-variation guard (e.g., exact common deterministic slope y = alpha_i + c * t
        # across unequal 2-visit schedules where sig2_floor_t = 1e-4 would otherwise fabricate tiny schedule-driven slopes).
        # Keep `fixed_slope_g = True` so the shared population time trend mu_1 is preserved when estimating
        # landmark levels alpha_i (preventing schedule confounding) while disabling random-slope inference.
        fixed_slope_g = False
        if allow_slope_g:
            g_ols_chk = (
                -su_t[has_slope] * sy_t[has_slope] + n_i[has_slope] * suy_t[has_slope]
            ) / det_A_t[has_slope]
            if not (np.all(np.isfinite(g_ols_chk)) and float(np.std(g_ols_chk)) > 1e-6):
                allow_slope_g = False
                fixed_slope_g = True

        sig_fl0_t = 1e-8
        sig_fl1_t = 1e-8 if allow_slope_g else 1e-14
        sig2_floor_t = 1e-8 if (df_err >= 1.0 or not allow_slope_g) else 1e-4
        n_tot_g = float(np.sum(n_i))
        n_obs_pat = max(int(np.sum(obs_pat)), 1)

        def _solve_fixed_slope_gls(w_vec: np.ndarray, s00_v: float, s2_v: float) -> tuple[float, float]:
            """Exact cancellation-free 2x2 GLS / ECME fixed-effects update for (mu_0, mu_1)."""
            sw_i = np.bincount(p_g, weights=w_vec, minlength=N_L).astype(np.float64)
            su_w = np.bincount(p_g, weights=w_vec * u_t, minlength=N_L).astype(np.float64)
            sy_w = np.bincount(p_g, weights=w_vec * y_t, minlength=N_L).astype(np.float64)
            pos = sw_i > 0.0
            u_bar = np.where(pos, su_w / np.maximum(sw_i, 1e-300), 0.0)
            y_bar = np.where(pos, sy_w / np.maximum(sw_i, 1e-300), 0.0)
            du = u_t - u_bar[p_g]
            dy = y_t - y_bar[p_g]
            inv_s2_v = 1.0 / max(s2_v, 1e-30)
            lam_i = np.where(pos, sw_i / np.maximum(s2_v + s00_v * sw_i, 1e-300), 0.0)
            lam_sum = float(np.sum(lam_i))
            if lam_sum <= 1e-300:
                return 0.0, 0.0
            u_grand = float(np.dot(lam_i, u_bar)) / lam_sum
            y_grand = float(np.dot(lam_i, y_bar)) / lam_sum
            du_b = u_bar - u_grand
            dy_b = y_bar - y_grand
            h11 = inv_s2_v * float(np.dot(w_vec, du * du)) + float(np.dot(lam_i, du_b * du_b))
            g1 = inv_s2_v * float(np.dot(w_vec, du * dy)) + float(np.dot(lam_i, du_b * dy_b))
            mu1_gls = (g1 / h11) if (h11 > 1e-30 and math.isfinite(g1)) else 0.0
            mu0_gls = y_grand - mu1_gls * u_grand
            return mu0_gls, mu1_gls

        def _run_em_candidate_gaussian(
            mu_0: np.ndarray,
            Sigma_0: np.ndarray,
            sigma2_0: float,
            allow_slope: bool,
            fixed_slope: bool = False,
            sig_fl0_override: float | None = None,
            sig2_floor_override: float | None = None,
        ) -> tuple[float, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float], bool, int, float]:
            mu_c = mu_0.copy()
            Sig_c = Sigma_0.copy()
            s2_c = float(sigma2_0)
            s0_fl = sig_fl0_t if sig_fl0_override is None else float(sig_fl0_override)
            s2_fl = sig2_floor_t if sig2_floor_override is None else float(sig2_floor_override)
            trace: list[float] = []
            w_ones = np.ones(y_t.size, dtype=np.float64) if (fixed_slope and not allow_slope) else None
            converged_c = False
            n_iter_c = 0
            final_diff_c = float("inf")

            for _em in range(max_iter_g):
                n_iter_c = _em + 1
                inv_s2 = 1.0 / max(s2_c, 1e-30)
                s00, s01, s11 = float(Sig_c[0, 0]), float(Sig_c[0, 1]), float(Sig_c[1, 1])
                if not allow_slope:
                    s01 = 0.0
                    s11 = 0.0
                det_S = max(s00 * s11 - s01 * s01, 0.0)

                # Exact cancellation-free Cauchy-Binet det(M_i) and V_i = Sigma @ M_i^{-1}
                tr_AS = np.maximum(n_i * s00 + 2.0 * su_t * s01 + suu_t * s11, 0.0)
                det_m = 1.0 + inv_s2 * tr_AS + (inv_s2 * inv_s2) * (det_A_t * det_S)
                inv_det = 1.0 / det_m
                ds_inv_s2 = det_S * inv_s2
                V00_c = np.maximum((s00 + ds_inv_s2 * suu_t) * inv_det, 0.0)
                V01_c = (s01 - ds_inv_s2 * su_t) * inv_det if allow_slope else np.zeros(N_L, dtype=np.float64)
                V11_c = np.maximum((s11 + ds_inv_s2 * n_i) * inv_det, 0.0) if allow_slope else np.zeros(N_L, dtype=np.float64)

                r0 = sy_t - (n_i * mu_c[0] + su_t * mu_c[1])
                r1 = suy_t - (su_t * mu_c[0] + suu_t * mu_c[1])
                b0 = mu_c[0] + inv_s2 * (V00_c * r0 + V01_c * r1)
                if allow_slope:
                    b1 = mu_c[1] + inv_s2 * (V01_c * r0 + V11_c * r1)
                elif fixed_slope:
                    b1 = np.full(N_L, float(mu_c[1]), dtype=np.float64)
                else:
                    b1 = np.zeros(N_L, dtype=np.float64)

                if return_elbo_trace:
                    res_tr = y_t - (b0[p_g] + b1[p_g] * u_t)
                    rss_tr = float(np.dot(res_tr, res_tr))
                    if not allow_slope:
                        d0_tr = b0[obs_pat] - float(mu_c[0])
                        quad_tr = rss_tr * inv_s2 + float(np.dot(d0_tr, d0_tr)) / max(s00, 1e-300)
                    else:
                        q0_tr = np.bincount(p_g, weights=res_tr, minlength=N_L).astype(np.float64)
                        q1_tr = np.bincount(p_g, weights=u_t * res_tr, minlength=N_L).astype(np.float64)
                        qp_tr = float(np.sum((s00 * q0_tr * q0_tr + 2.0 * s01 * q0_tr * q1_tr + s11 * q1_tr * q1_tr)[obs_pat]))
                        quad_tr = rss_tr * inv_s2 + max(qp_tr, 0.0) * (inv_s2 * inv_s2)
                    ld_tr = n_tot_g * math.log(max(s2_c, 1e-300)) + float(np.sum(np.log(det_m[obs_pat])))
                    trace.append(-0.5 * (n_tot_g * log_2pi + ld_tr + quad_tr))

                if fixed_slope and not allow_slope and w_ones is not None:
                    # Exact ECME: profile-maximize (mu_0, mu_1) via 2x2 GLS, then refresh E-step b0
                    mu0_new, mu1_new = _solve_fixed_slope_gls(w_ones, s00, s2_c)
                    mu_new = np.array([mu0_new, mu1_new], dtype=np.float64)
                    r0_new = sy_t - (n_i * mu0_new + su_t * mu1_new)
                    b0 = mu0_new + inv_s2 * (V00_c * r0_new)
                    b1 = np.full(N_L, mu1_new, dtype=np.float64)
                else:
                    mu_new = np.array(
                        [float(np.mean(b0[obs_pat])), float(np.mean(b1[obs_pat])) if allow_slope else 0.0],
                        dtype=np.float64,
                    )
                d0 = b0[obs_pat] - mu_new[0]
                d1 = b1[obs_pat] - mu_new[1]
                S_new = np.array(
                    [
                        [float(np.mean(d0 * d0 + V00_c[obs_pat])), float(np.mean(d0 * d1 + V01_c[obs_pat]))],
                        [float(np.mean(d0 * d1 + V01_c[obs_pat])), float(np.mean(d1 * d1 + V11_c[obs_pat]))],
                    ],
                    dtype=np.float64,
                )
                if not allow_slope:
                    S_new[0, 1] = S_new[1, 0] = S_new[1, 1] = 0.0
                    S_new[0, 0] = max(S_new[0, 0], s0_fl)
                else:
                    S_new = _proj_psd_2x2(S_new, sig_fl0_t, sig_fl1_t)

                res_em = y_t - (b0[p_g] + b1[p_g] * u_t)
                rss_tot = float(np.dot(res_em, res_em))
                tr_av = n_i * V00_c + 2.0 * su_t * V01_c + suu_t * V11_c
                s2_new = max((rss_tot + float(np.sum(tr_av[obs_pat]))) / max(n_tot_g, 1.0), s2_fl)

                rel_mu = float(np.max(np.abs(mu_new - mu_c))) / max(float(np.max(np.abs(mu_c))), 1.0)
                rel_S = float(np.max(np.abs(S_new - Sig_c))) / max(float(np.max(np.abs(Sig_c))), 1.0)
                rel_s2 = abs(s2_new - s2_c) / max(s2_c, 1.0)
                final_diff_c = max(rel_mu, rel_S, rel_s2)
                mu_c, Sig_c, s2_c = mu_new, S_new, s2_new
                if final_diff_c < tol:
                    converged_c = True
                    break

            # Final E-step + exact cancellation-free marginal Gaussian log-likelihood:
            # q_i = M_i^{-1} r_i == Z_i^T (y_i - Z_i b_hat_i) (zero O(sigma^{-2}) cancellation)
            inv_s2 = 1.0 / max(s2_c, 1e-30)
            s00, s01, s11 = float(Sig_c[0, 0]), float(Sig_c[0, 1]), float(Sig_c[1, 1])
            if not allow_slope:
                s01 = 0.0
                s11 = 0.0
            det_S = max(s00 * s11 - s01 * s01, 0.0)
            tr_AS = np.maximum(n_i * s00 + 2.0 * su_t * s01 + suu_t * s11, 0.0)
            det_m = 1.0 + inv_s2 * tr_AS + (inv_s2 * inv_s2) * (det_A_t * det_S)
            inv_det = 1.0 / det_m
            ds_inv_s2 = det_S * inv_s2
            V00_c = np.maximum((s00 + ds_inv_s2 * suu_t) * inv_det, 0.0)
            V01_c = (s01 - ds_inv_s2 * su_t) * inv_det if allow_slope else np.zeros(N_L, dtype=np.float64)
            V11_c = np.maximum((s11 + ds_inv_s2 * n_i) * inv_det, 0.0) if allow_slope else np.zeros(N_L, dtype=np.float64)
            r0 = sy_t - (n_i * mu_c[0] + su_t * mu_c[1])
            r1 = suy_t - (su_t * mu_c[0] + suu_t * mu_c[1])
            b0 = mu_c[0] + inv_s2 * (V00_c * r0 + V01_c * r1)
            if allow_slope:
                b1 = mu_c[1] + inv_s2 * (V01_c * r0 + V11_c * r1)
            elif fixed_slope:
                b1 = np.full(N_L, float(mu_c[1]), dtype=np.float64)
            else:
                b1 = np.zeros(N_L, dtype=np.float64)

            res_f = y_t - (b0[p_g] + b1[p_g] * u_t)
            rss_f = float(np.dot(res_f, res_f))
            if not allow_slope:
                d0_f = b0[obs_pat] - float(mu_c[0])
                quad_ll = rss_f * inv_s2 + float(np.dot(d0_f, d0_f)) / max(s00, 1e-300)
            else:
                q0 = np.bincount(p_g, weights=res_f, minlength=N_L).astype(np.float64)
                q1 = np.bincount(p_g, weights=u_t * res_f, minlength=N_L).astype(np.float64)
                q_prior = float(np.sum((s00 * q0 * q0 + 2.0 * s01 * q0 * q1 + s11 * q1 * q1)[obs_pat]))
                quad_ll = rss_f * inv_s2 + max(q_prior, 0.0) * (inv_s2 * inv_s2)
            logdet_ll = n_tot_g * math.log(max(s2_c, 1e-300)) + float(np.sum(np.log(det_m[obs_pat])))
            ll_val = -0.5 * (n_tot_g * log_2pi + logdet_ll + quad_ll)
            if return_elbo_trace:
                trace.append(ll_val)
            return ll_val, mu_c, Sig_c, s2_c, b0, b1, V00_c, V01_c, V11_c, trace, converged_c, n_iter_c, final_diff_c

        def _eval_student_t_elbo(
            mu_c: np.ndarray,
            Sig_c: np.ndarray,
            s2_c: float,
            b0: np.ndarray,
            b1: np.ndarray,
            det_m: np.ndarray,
            w_obs: np.ndarray,
            delta_obs: np.ndarray,
            allow_slope: bool,
        ) -> float:
            """Exact cancellation-free mean-field variational ELBO L(q*(b), q(w), theta) <= log p(y | theta).

            Evaluates the prior quadratic directly as `(b_hat - mu)^T Sigma^{-1} (b_hat - mu)`
            (eliminating O(sigma^{-4}) rounding amplification when sigma^2 hits sig2_floor_t)
            and uses analytic small-(delta/nu) expansion in `w_kl` (stable up to nu=1e308).
            """
            inv_s2 = 1.0 / max(s2_c, 1e-30)
            s00 = float(Sig_c[0, 0])
            res_f = y_t - (b0[p_g] + b1[p_g] * u_t)
            wrss_f = float(np.dot(w_obs, res_f * res_f))
            d0_p = b0[obs_pat] - float(mu_c[0])
            if allow_slope:
                s01 = float(Sig_c[0, 1])
                s11 = float(Sig_c[1, 1])
                gm_S = math.sqrt(max(s00 * s11, 0.0))
                det_S = max((gm_S - abs(s01)) * (gm_S + abs(s01)), 1e-300)
                d1_p = b1[obs_pat] - float(mu_c[1])
                # Cancellation-free completed-square Mahalanobis quadratic (sum of two non-negative squares;
                # avoids catastrophic cancellation on near-rank-1 priors where s01^2 ~ s00 * s11)
                if s00 >= s11:
                    s00_s = max(s00, 1e-300)
                    r_perp = s00_s * d1_p - s01 * d0_p
                    quad_prior = float(np.sum((d0_p * d0_p) / s00_s + (r_perp * r_perp) / (s00_s * det_S)))
                else:
                    s11_s = max(s11, 1e-300)
                    r_perp = s11_s * d0_p - s01 * d1_p
                    quad_prior = float(np.sum((d1_p * d1_p) / s11_s + (r_perp * r_perp) / (s11_s * det_S)))
            else:
                quad_prior = float(np.sum(d0_p * d0_p)) / max(s00, 1e-300)
            quad_ll = wrss_f * inv_s2 + max(quad_prior, 0.0)
            logdet_ll = n_tot_g * math.log(max(s2_c, 1e-300)) + float(np.sum(np.log(det_m[obs_pat])))

            # Exact cancellation-free w_kl = sum [t_elbo_base + a * (x/(1+x) - log1p(x))] where x = delta / nu
            x_t = np.maximum(delta_obs, 0.0) / nu_df
            small_x = x_t < 1e-4
            # For small x: a * (x/(1+x) - log1p(x)) = 0.5*(1 + 1/nu)*delta * (-0.5*x + (2/3)*x^2 - 0.75*x^3 + 0.8*x^4)
            inv_nu_p1 = 0.5 * (1.0 + 1.0 / nu_df)
            series_term = (
                inv_nu_p1
                * np.maximum(delta_obs, 0.0)
                * x_t
                * (-0.5 + x_t * ((2.0 / 3.0) + x_t * (-0.75 + 0.8 * x_t)))
            )
            exact_term = a_gamma_t * (x_t / (1.0 + x_t) - np.log1p(x_t))
            w_kl = n_tot_g * t_elbo_base + float(np.sum(np.where(small_x, series_term, exact_term)))
            return -0.5 * (n_tot_g * log_2pi + logdet_ll + quad_ll) + w_kl

        def _run_em_candidate_student_t(
            mu_0: np.ndarray,
            Sigma_0: np.ndarray,
            sigma2_0: float,
            allow_slope: bool,
            fixed_slope: bool = False,
            sig_fl0_override: float | None = None,
            sig2_floor_override: float | None = None,
        ) -> tuple[float, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float], bool, int, float]:
            """Exact observation-level Student-t scale-mixture VB-EM with monotone ELBO-safeguarded SQUAREM."""
            mu_c = mu_0.copy()
            Sig_c = Sigma_0.copy()
            s2_c = float(sigma2_0)
            s0_fl = sig_fl0_t if sig_fl0_override is None else float(sig_fl0_override)
            s2_fl = sig2_floor_t if sig2_floor_override is None else float(sig2_floor_override)
            w_upper = 1.0 + 1.0 / nu_df
            delta_obs = y_t * y_t
            w_obs = w_upper / (1.0 + delta_obs / nu_df)
            trace: list[float] = []

            def _vb_step(
                mu_in: np.ndarray,
                Sig_in: np.ndarray,
                s2_in: float,
                b0_in: np.ndarray,
                b1_in: np.ndarray,
                V00_in: np.ndarray,
                V01_in: np.ndarray,
                V11_in: np.ndarray,
            ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
                """One exact coordinate-ascent VB-EM step + post-step q*(b) & exact ELBO."""
                inv_s2 = 1.0 / max(s2_in, 1e-30)
                res_em = y_t - (b0_in[p_g] + b1_in[p_g] * u_t)
                pred_v = np.maximum(
                    V00_in[p_g] + 2.0 * u_t * V01_in[p_g] + (u_t * u_t) * V11_in[p_g],
                    0.0,
                )
                exp_r2 = res_em * res_em + pred_v
                delta_new = exp_r2 * inv_s2
                w_new = w_upper / (1.0 + delta_new / nu_df)

                if fixed_slope and not allow_slope:
                    # Exact ECME: profile-maximize (mu_0, mu_1) via weighted 2x2 GLS given (w_new, s00, s2_in),
                    # then refresh q*(b) at (w_new, mu_new) before updating (s00, s2) -> guaranteed ELBO ascent
                    mu0_new, mu1_new = _solve_fixed_slope_gls(w_new, float(Sig_in[0, 0]), s2_in)
                    mu_new = np.array([mu0_new, mu1_new], dtype=np.float64)
                    b0_m, b1_m, V00_m, V01_m, V11_m, _ = _eval_blup_posterior_step(
                        p_g, u_t, y_t, w_new, N_L, mu_new, Sig_in, s2_in, False, fixed_slope=True
                    )
                else:
                    mu_new = np.array(
                        [float(np.mean(b0_in[obs_pat])), float(np.mean(b1_in[obs_pat])) if allow_slope else 0.0],
                        dtype=np.float64,
                    )
                    b0_m, b1_m, V00_m, V01_m, V11_m = b0_in, b1_in, V00_in, V01_in, V11_in

                d0 = b0_m[obs_pat] - mu_new[0]
                d1 = b1_m[obs_pat] - mu_new[1]
                S_new = np.array(
                    [
                        [float(np.mean(d0 * d0 + V00_m[obs_pat])), float(np.mean(d0 * d1 + V01_m[obs_pat]))],
                        [float(np.mean(d0 * d1 + V01_m[obs_pat])), float(np.mean(d1 * d1 + V11_m[obs_pat]))],
                    ],
                    dtype=np.float64,
                )
                if not allow_slope:
                    S_new[0, 1] = S_new[1, 0] = S_new[1, 1] = 0.0
                    S_new[0, 0] = max(S_new[0, 0], s0_fl)
                else:
                    S_new = _proj_psd_2x2(S_new, s0_fl, sig_fl1_t)

                # Exact M-step denominator is n_tot_g (NOT sum(w_new)) for strict ELBO monotonicity
                if fixed_slope and not allow_slope:
                    res_m = y_t - (b0_m[p_g] + mu_new[1] * u_t)
                    exp_r2_m = res_m * res_m + np.maximum(V00_m[p_g], 0.0)
                else:
                    exp_r2_m = exp_r2
                s2_new = max(float(np.dot(w_new, exp_r2_m)) / max(n_tot_g, 1.0), s2_fl)

                b0_n, b1_n, V00_n, V01_n, V11_n, det_m_n = _eval_blup_posterior_step(
                    p_g, u_t, y_t, w_new, N_L, mu_new, S_new, s2_new, allow_slope, fixed_slope=fixed_slope
                )
                elbo_n = _eval_student_t_elbo(
                    mu_new, S_new, s2_new, b0_n, b1_n, det_m_n, w_new, delta_new, allow_slope
                )
                return mu_new, S_new, s2_new, w_new, delta_new, b0_n, b1_n, V00_n, V01_n, V11_n, det_m_n, elbo_n

            def _step_diff(
                mu_a: np.ndarray, S_a: np.ndarray, s2_a: float, w_a: np.ndarray, elbo_a: float,
                mu_b: np.ndarray, S_b: np.ndarray, s2_b: float, w_b: np.ndarray, elbo_b: float,
            ) -> float:
                d_mu = float(np.max(np.abs(mu_a - mu_b))) / max(float(np.max(np.abs(mu_b))), 1.0)
                d_s00 = abs(float(S_a[0, 0]) - float(S_b[0, 0])) / max(float(S_b[0, 0]), 1e-12)
                if allow_slope:
                    d_s11 = abs(float(S_a[1, 1]) - float(S_b[1, 1])) / max(float(S_b[1, 1]), 1e-12)
                    gm_b = math.sqrt(max(float(S_b[0, 0]) * float(S_b[1, 1]), 0.0))
                    d_s01 = abs(float(S_a[0, 1]) - float(S_b[0, 1])) / max(gm_b, 1e-12)
                else:
                    d_s11 = 0.0
                    d_s01 = 0.0
                d_s2 = abs(s2_a - s2_b) / max(s2_b, 1e-12)
                d_w = (float(np.max(np.abs(w_a - w_b))) / w_upper) if w_a.size > 0 else 0.0
                d_elbo = abs(elbo_a - elbo_b) / max(abs(elbo_b), 1.0)
                return max(d_mu, d_s00, d_s11, d_s01, d_s2, d_w, d_elbo)

            def _pack_chol(m_v: np.ndarray, S_v: np.ndarray, s_v: float) -> np.ndarray:
                s00 = max(float(S_v[0, 0]), s0_fl)
                l00 = math.sqrt(s00)
                log_s2 = math.log(max(float(s_v), s2_fl))
                if allow_slope:
                    s01 = float(S_v[0, 1])
                    s11 = max(float(S_v[1, 1]), sig_fl1_t)
                    l10 = s01 / l00
                    gm_v = math.sqrt(max(s00 * s11, 0.0))
                    det_v = max((gm_v - abs(s01)) * (gm_v + abs(s01)), 0.0)
                    l11 = math.sqrt(det_v / s00)
                    return np.array([float(m_v[0]), float(m_v[1]), l00, l10, l11, log_s2], dtype=np.float64)
                if fixed_slope:
                    return np.array([float(m_v[0]), float(m_v[1]), l00, log_s2], dtype=np.float64)
                return np.array([float(m_v[0]), l00, log_s2], dtype=np.float64)

            def _unpack_chol(th: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
                if allow_slope:
                    m_v = np.array([float(th[0]), float(th[1])], dtype=np.float64)
                    l00, l10, l11 = float(th[2]), float(th[3]), float(th[4])
                    S_v = _proj_psd_2x2(
                        np.array([[l00 * l00, l00 * l10], [l00 * l10, l10 * l10 + l11 * l11]], dtype=np.float64),
                        s0_fl,
                        sig_fl1_t,
                    )
                    s_v = max(math.exp(float(np.clip(th[5], -40.0, 20.0))), s2_fl)
                elif fixed_slope:
                    m_v = np.array([float(th[0]), float(th[1])], dtype=np.float64)
                    l00 = float(th[2])
                    S_v = np.array([[max(l00 * l00, s0_fl), 0.0], [0.0, 0.0]], dtype=np.float64)
                    s_v = max(math.exp(float(np.clip(th[3], -40.0, 20.0))), s2_fl)
                else:
                    m_v = np.array([float(th[0]), 0.0], dtype=np.float64)
                    l00 = float(th[1])
                    S_v = np.array([[max(l00 * l00, s0_fl), 0.0], [0.0, 0.0]], dtype=np.float64)
                    s_v = max(math.exp(float(np.clip(th[2], -40.0, 20.0))), s2_fl)
                return m_v, S_v, s_v

            b0, b1, V00_c, V01_c, V11_c, det_m = _eval_blup_posterior_step(
                p_g, u_t, y_t, w_obs, N_L, mu_c, Sig_c, s2_c, allow_slope, fixed_slope=fixed_slope
            )
            elbo_val = _eval_student_t_elbo(mu_c, Sig_c, s2_c, b0, b1, det_m, w_obs, delta_obs, allow_slope)
            if return_elbo_trace:
                trace.append(elbo_val)

            converged_c = False
            n_iter_c = 0
            final_diff_c = float("inf")
            q_hist = 4
            X_th: list[np.ndarray] = []
            G_th: list[np.ndarray] = []
            X_w: list[np.ndarray] = []
            G_w: list[np.ndarray] = []
            inv_n_tot = 1.0 / max(n_tot_g, 1.0)
            # Tighter internal fixed-point target when tol is moderate so accelerated trajectories
            # converge tightly to the unique fixed point (preserving <1e-11 affine equivariance).
            tol_int = min(tol * 1e-4, 1e-12) if tol >= 1e-10 else tol
            eps64 = 2.220446049250313e-16

            for _em in range(1, max_iter_g + 1):
                n_iter_c = _em
                ph0 = _pack_chol(mu_c, Sig_c, s2_c)
                st1 = _vb_step(mu_c, Sig_c, s2_c, b0, b1, V00_c, V01_c, V11_c)
                d1 = _step_diff(st1[0], st1[1], st1[2], st1[3], st1[11], mu_c, Sig_c, s2_c, w_obs, elbo_val)
                final_diff_c = d1
                ulp_tol = 16.0 * eps64 * max(abs(elbo_val), 1.0)

                if st1[11] < elbo_val - ulp_tol:
                    # True constrained boundary drop (exceeding float64 ULP jitter): retain strictly higher-ELBO state
                    converged_c = bool(d1 < tol)
                    break
                if d1 < tol_int:
                    if st1[11] >= elbo_val:
                        mu_c, Sig_c, s2_c, w_obs, delta_obs, b0, b1, V00_c, V01_c, V11_c, det_m, elbo_val = st1
                        if return_elbo_trace:
                            trace.append(elbo_val)
                    converged_c = True
                    break

                ph1 = _pack_chol(st1[0], st1[1], st1[2])
                g0_th = ph1 - ph0
                g0_w = st1[3] - w_obs
                X_th.append(ph0)
                G_th.append(g0_th)
                X_w.append(w_obs)
                G_w.append(g0_w)
                if len(X_th) > q_hist + 1:
                    X_th.pop(0)
                    G_th.pop(0)
                    X_w.pop(0)
                    G_w.pop(0)

                accepted = False
                m_aa = len(X_th) - 1
                if m_aa >= 1:
                    dF_th = np.column_stack([G_th[j + 1] - G_th[j] for j in range(m_aa)])
                    dX_th = np.column_stack([X_th[j + 1] - X_th[j] for j in range(m_aa)])
                    dF_w = np.column_stack([G_w[j + 1] - G_w[j] for j in range(m_aa)])
                    dX_w = np.column_stack([X_w[j + 1] - X_w[j] for j in range(m_aa)])
                    M_mat = dF_th.T @ dF_th
                    rhs_aa = dF_th.T @ g0_th
                    tr_m = float(np.trace(M_mat))
                    if tr_m > 1e-34:
                        try:
                            gam_aa = np.linalg.solve(M_mat + (1e-13 * tr_m / m_aa) * np.eye(m_aa), rhs_aa)
                            ph_aa = ph1 - (dX_th + dF_th) @ gam_aa
                            w_aa = st1[3] - (dX_w + dF_w) @ gam_aa
                            if np.all(np.isfinite(ph_aa)) and np.all(np.isfinite(w_aa)):
                                for damp in (1.0, 0.5):
                                    ph_p = ph1 + damp * (ph_aa - ph1)
                                    # Guard against premature single-jump collapse onto absorbing rank-1 EM boundary
                                    if allow_slope and abs(ph_p[4]) < 0.25 * max(abs(ph1[4]), 1e-6) and abs(ph1[4]) > 1e-3:
                                        continue
                                    w_p = np.clip(st1[3] + damp * (w_aa - st1[3]), 1e-6, w_upper)
                                    mu_p, Sig_p, s2_p = _unpack_chol(ph_p)
                                    b0_p, b1_p, V00_p, V01_p, V11_p, _ = _eval_blup_posterior_step(
                                        p_g, u_t, y_t, w_p, N_L, mu_p, Sig_p, s2_p, allow_slope, fixed_slope=fixed_slope
                                    )
                                    st_c = _vb_step(mu_p, Sig_p, s2_p, b0_p, b1_p, V00_p, V01_p, V11_p)
                                    if math.isfinite(st_c[11]) and st_c[11] >= max(st1[11], elbo_val):
                                        mu_c, Sig_c, s2_c, w_obs, delta_obs, b0, b1, V00_c, V01_c, V11_c, det_m, elbo_val = st_c
                                        accepted = True
                                        break
                        except np.linalg.LinAlgError:
                            pass

                if not accepted:
                    # Fallback to monotone ELBO-safeguarded SQUAREM step when AA does not improve ELBO
                    st2 = _vb_step(st1[0], st1[1], st1[2], st1[5], st1[6], st1[7], st1[8], st1[9])
                    d2 = _step_diff(st2[0], st2[1], st2[2], st2[3], st2[11], st1[0], st1[1], st1[2], st1[3], st1[11])
                    final_diff_c = d2
                    ulp_tol2 = 16.0 * eps64 * max(abs(st1[11]), 1.0)
                    if st2[11] < st1[11] - ulp_tol2:
                        mu_c, Sig_c, s2_c, w_obs, delta_obs, b0, b1, V00_c, V01_c, V11_c, det_m, elbo_val = st1
                        if return_elbo_trace:
                            trace.append(elbo_val)
                        converged_c = bool(d1 < tol)
                        break
                    if d2 < tol_int:
                        if st2[11] >= max(st1[11], elbo_val):
                            mu_c, Sig_c, s2_c, w_obs, delta_obs, b0, b1, V00_c, V01_c, V11_c, det_m, elbo_val = st2
                        elif st1[11] >= elbo_val:
                            mu_c, Sig_c, s2_c, w_obs, delta_obs, b0, b1, V00_c, V01_c, V11_c, det_m, elbo_val = st1
                        if return_elbo_trace:
                            trace.append(elbo_val)
                        converged_c = True
                        break
                    ph2 = _pack_chol(st2[0], st2[1], st2[2])
                    r_th = ph1 - ph0
                    v_th = (ph2 - ph1) - r_th
                    r_w = st1[3] - w_obs
                    v_w = (st2[3] - st1[3]) - r_w
                    rn2 = float(np.dot(r_th, r_th)) + float(np.dot(r_w, r_w)) * inv_n_tot
                    vn2 = float(np.dot(v_th, v_th)) + float(np.dot(v_w, v_w)) * inv_n_tot
                    if vn2 > 1e-30 and rn2 > 1e-30:
                        alpha = -min(max(math.sqrt(rn2 / vn2), 1.0), 50.0)
                        for _bt in range(3):
                            ph_p = ph0 - 2.0 * alpha * r_th + (alpha * alpha) * v_th
                            if np.all(np.isfinite(ph_p)):
                                if allow_slope and abs(ph_p[4]) < 0.25 * max(abs(ph2[4]), 1e-6) and abs(ph2[4]) > 1e-3:
                                    alpha = 0.5 * (alpha - 1.0)
                                    continue
                                mu_p, Sig_p, s2_p = _unpack_chol(ph_p)
                                w_p = np.clip(w_obs - 2.0 * alpha * r_w + (alpha * alpha) * v_w, 1e-6, w_upper)
                                b0_p, b1_p, V00_p, V01_p, V11_p, _ = _eval_blup_posterior_step(
                                    p_g, u_t, y_t, w_p, N_L, mu_p, Sig_p, s2_p, allow_slope, fixed_slope=fixed_slope
                                )
                                st_c = _vb_step(mu_p, Sig_p, s2_p, b0_p, b1_p, V00_p, V01_p, V11_p)
                                if math.isfinite(st_c[11]) and st_c[11] >= max(st2[11], st1[11], elbo_val):
                                    mu_c, Sig_c, s2_c, w_obs, delta_obs, b0, b1, V00_c, V01_c, V11_c, det_m, elbo_val = st_c
                                    accepted = True
                                    break
                            alpha = 0.5 * (alpha - 1.0)
                    if not accepted:
                        if st2[11] >= st1[11]:
                            mu_c, Sig_c, s2_c, w_obs, delta_obs, b0, b1, V00_c, V01_c, V11_c, det_m, elbo_val = st2
                        else:
                            mu_c, Sig_c, s2_c, w_obs, delta_obs, b0, b1, V00_c, V01_c, V11_c, det_m, elbo_val = st1
                        if m_aa >= q_hist:
                            X_th.clear()
                            G_th.clear()
                            X_w.clear()
                            G_w.clear()

                if return_elbo_trace:
                    trace.append(elbo_val)

            if not converged_c:
                # Report exact next-step VB residual of the returned state (zero cost on converged runs)
                st_chk = _vb_step(mu_c, Sig_c, s2_c, b0, b1, V00_c, V01_c, V11_c)
                final_diff_c = _step_diff(
                    st_chk[0], st_chk[1], st_chk[2], st_chk[3], st_chk[11],
                    mu_c, Sig_c, s2_c, w_obs, elbo_val,
                )
                if final_diff_c < tol:
                    converged_c = True

            return elbo_val, mu_c, Sig_c, s2_c, b0, b1, V00_c, V01_c, V11_c, trace, converged_c, n_iter_c, final_diff_c

        def _fit_intercept_only(use_fixed_slope: bool = False):
            if use_fixed_slope:
                g_init = float(
                    np.median(
                        (-su_t[has_slope] * sy_t[has_slope] + n_i[has_slope] * suy_t[has_slope])
                        / det_A_t[has_slope]
                    )
                ) if n_has_slope >= 2 else 0.0
                g_init = g_init if math.isfinite(g_init) else 0.0
                y_detr = y_t - g_init * u_t
                rep_pat = n_i >= 2.0
                df_rep = float(np.sum(n_i[rep_pat] - 1.0))
                m_pat = np.where(obs_pat, np.bincount(p_g, weights=y_detr, minlength=N_L) / np.maximum(n_i, 1.0), 0.0)
                mu0_init = float(np.mean(m_pat[obs_pat])) if int(np.sum(obs_pat)) > 0 else 0.0
                mu_0 = np.array([mu0_init, g_init], dtype=np.float64)
                res_rep = y_detr - m_pat[p_g]
                rss_rep = float(np.sum(res_rep[rep_pat[p_g]] ** 2))
                s2_raw = rss_rep / max(df_rep, 1.0)
                v_pat = float(np.var(m_pat[obs_pat])) if int(np.sum(obs_pat)) > 1 else 0.5
                # Scale variance floors relative to detrended signal variance so strong shared
                # deterministic trends over wide time spans do not over-floor sigma^2 in GLS
                v_detr = max(v_pat + s2_raw, 1e-12)
                s0_fl_f = max(min(sig_fl0_t, 1e-8 * v_detr), 1e-14)
                s2_fl_f = max(min(sig2_floor_t, 1e-10 * v_detr), 1e-15)
                s2_0 = max(min(s2_raw, 0.5 * v_detr), s2_fl_f)
                Sig_0 = np.array([[max(v_pat, s0_fl_f), 0.0], [0.0, 0.0]], dtype=np.float64)
                if use_student_t_g:
                    return _run_em_candidate_student_t(
                        mu_0, Sig_0, s2_0, allow_slope=False, fixed_slope=True,
                        sig_fl0_override=s0_fl_f, sig2_floor_override=s2_fl_f,
                    )
                return _run_em_candidate_gaussian(
                    mu_0, Sig_0, s2_0, allow_slope=False, fixed_slope=True,
                    sig_fl0_override=s0_fl_f, sig2_floor_override=s2_fl_f,
                )
            mu_0 = np.array([0.0, 0.0], dtype=np.float64)
            if use_student_t_g:
                s2_0 = max(min(within_var_t, 0.5), sig2_floor_t)
                Sig_0 = np.array([[max(1.0 - s2_0, sig_fl0_t), 0.0], [0.0, 0.0]], dtype=np.float64)
                return _run_em_candidate_student_t(mu_0, Sig_0, s2_0, allow_slope=False, fixed_slope=False)
            rep_pat = n_i >= 2.0
            df_rep = float(np.sum(n_i[rep_pat] - 1.0))
            m_pat = np.where(obs_pat, sy_t / np.maximum(n_i, 1.0), 0.0)
            res_rep = y_t - m_pat[p_g]
            rss_rep = float(np.sum(res_rep[rep_pat[p_g]] ** 2))
            s2_0 = max(rss_rep / max(df_rep, 1.0), sig2_floor_t)
            Sig_0 = np.array([[max(1.0 - s2_0, sig_fl0_t), 0.0], [0.0, 0.0]], dtype=np.float64)
            return _run_em_candidate_gaussian(mu_0, Sig_0, s2_0, allow_slope=False, fixed_slope=False)

        if use_student_t_g:
            w_init = (1.0 + 1.0 / nu_df) / (1.0 + (y_t * y_t) / nu_df)
            if allow_slope_g:
                S_uu_w = float(np.dot(w_init, u_t * u_t))
                S_uy_w = float(np.dot(w_init, u_t * y_t))
                mu_diag = np.array(
                    [0.0, (S_uy_w / S_uu_w) if S_uu_w > 1e-12 else 0.0],
                    dtype=np.float64,
                )
                Sigma_diag1 = np.array([[max(0.5, sig_fl0_t), 0.0], [0.0, max(0.5, sig_fl1_t)]], dtype=np.float64)
                best = _run_em_candidate_student_t(mu_diag, Sigma_diag1, max(0.25, sig2_floor_t), allow_slope=True)
                Sigma_diag2 = np.array([[max(0.9, sig_fl0_t), 0.0], [0.0, max(0.25, sig_fl1_t)]], dtype=np.float64)
                cand2 = _run_em_candidate_student_t(mu_diag, Sigma_diag2, max(0.05, sig2_floor_t), allow_slope=True)
                if math.isfinite(cand2[0]) and (not math.isfinite(best[0]) or cand2[0] > best[0]):
                    best = cand2
            else:
                best = _fit_intercept_only(use_fixed_slope=fixed_slope_g)
        else:
            if allow_slope_g:
                det_st = det_A_t[has_slope]
                a_ols = (suu_t[has_slope] * sy_t[has_slope] - su_t[has_slope] * suy_t[has_slope]) / det_st
                g_ols = (-su_t[has_slope] * sy_t[has_slope] + n_i[has_slope] * suy_t[has_slope]) / det_st
                a_full = np.zeros(N_L, dtype=np.float64)
                g_full = np.zeros(N_L, dtype=np.float64)
                a_full[has_slope] = a_ols
                g_full[has_slope] = g_ols
                res_ols = y_t - (a_full[p_g] + g_full[p_g] * u_t)
                rss_all = np.bincount(p_g, weights=res_ols * res_ols, minlength=N_L).astype(np.float64)
                if df_err >= 1.0:
                    sigma2_ols_t = max(float(np.sum(rss_all[has_df_err])) / df_err, sig2_floor_t)
                else:
                    sigma2_ols_t = max(0.25, sig2_floor_t)

                # Candidate 1 (always): strictly SPD interior diagonal start (zero rank-1 EM trap)
                S_uu_tot = float(np.sum(suu_t))
                S_uy_tot = float(np.sum(suy_t))
                # Note: sum(u_t) == 0 and sum(y_t) == 0 identically after global centering
                mu_diag = np.array(
                    [0.0, (S_uy_tot / S_uu_tot) if S_uu_tot > 1e-12 else 0.0],
                    dtype=np.float64,
                )
                Sigma_diag = np.array([[max(0.5, sig_fl0_t), 0.0], [0.0, max(0.5, sig_fl1_t)]], dtype=np.float64)
                s2_diag = max(min(sigma2_ols_t, 0.5), sig2_floor_t)
                best = _run_em_candidate_gaussian(mu_diag, Sigma_diag, s2_diag, allow_slope=True)

                # Candidate 2 (optional): OLS-MoM warm start ONLY when strictly well-conditioned SPD
                B_ols = np.column_stack([a_ols, g_ols])
                cov_ols = np.cov(B_ols, rowvar=False, ddof=1)
                inv_xtx_00 = float(np.mean(suu_t[has_slope] / det_st))
                inv_xtx_01 = float(np.mean(-su_t[has_slope] / det_st))
                inv_xtx_11 = float(np.mean(n_i[has_slope] / det_st))
                mean_inv_xtx = np.array([[inv_xtx_00, inv_xtx_01], [inv_xtx_01, inv_xtx_11]], dtype=np.float64)
                S_mom_raw = cov_ols - sigma2_ols_t * mean_inv_xtx
                if np.all(np.isfinite(S_mom_raw)) and S_mom_raw[0, 0] > 0.0 and S_mom_raw[1, 1] > 0.0:
                    tr_m = 0.5 * float(S_mom_raw[0, 0] + S_mom_raw[1, 1])
                    rad_m = math.hypot(
                        0.5 * float(S_mom_raw[0, 0] - S_mom_raw[1, 1]),
                        0.5 * float(S_mom_raw[0, 1] + S_mom_raw[1, 0]),
                    )
                    l1_m, l2_m = tr_m + rad_m, tr_m - rad_m
                    if l1_m > 0.0 and l2_m > 1e-2 * l1_m and S_mom_raw[0, 0] <= 25.0 and S_mom_raw[1, 1] <= 25.0:
                        mu_mom = np.mean(B_ols, axis=0)
                        Sigma_mom = _proj_psd_2x2(S_mom_raw, sig_fl0_t, sig_fl1_t)
                        cand2 = _run_em_candidate_gaussian(mu_mom, Sigma_mom, sigma2_ols_t, allow_slope=True)
                        if math.isfinite(cand2[0]) and (not math.isfinite(best[0]) or cand2[0] > best[0]):
                            best = cand2
            else:
                best = _fit_intercept_only(use_fixed_slope=fixed_slope_g)

        best_elbo, mu_u, Sigma_u, sigma2_t, b0_u, b1_u, V00_u, V01_u, V11_u, best_trace, best_conv, best_nit, best_diff = best
        su11_cand = float(Sigma_u[1, 1]) if allow_slope_g else 0.0

        # Post-EM floor-collapsed slope-variance guard (scale- & shift-invariant)
        slope_id_g = bool(
            allow_slope_g
            and n_has_slope >= 2
            and su11_cand > 10.0 * sig_fl1_t
            and float(np.std(b1_u[obs_pat])) > 1e-6
        )
        # If 2x2 EM random-slope variance collapsed to the floor, cleanly refit
        # the random-intercept model WITH shared fixed population slope.
        if allow_slope_g and not slope_id_g:
            allow_slope_g = False
            fixed_slope_g = True
            sig2_floor_t = 1e-8
            best = _fit_intercept_only(use_fixed_slope=True)
            best_elbo, mu_u, Sigma_u, sigma2_t, b0_u, b1_u, V00_u, V01_u, V11_u, best_trace, best_conv, best_nit, best_diff = best

        # Variance-floor collapse guard under Student-t VB-EM (prevents std(alpha_blup) -> 1e-6
        # exploding Stage 2 log-HR to 1e5-1e7 on sparse/skewed biomarkers).
        su00_chk = float(Sigma_u[0, 0])
        su01_chk = float(Sigma_u[0, 1]) if allow_slope_g else 0.0
        su11_chk = float(Sigma_u[1, 1]) if allow_slope_g else 0.0
        s00_lm_chk = (
            max(su00_chk - 2.0 * delta_t * su01_chk + (delta_t * delta_t) * su11_chk, 0.0)
            if allow_slope_g
            else su00_chk
        )
        v00_lm_chk = (
            np.maximum(V00_u - 2.0 * delta_t * V01_u + (delta_t * delta_t) * V11_u, 0.0)
            if allow_slope_g
            else V00_u
        )
        atten_chk = (
            float(np.clip(1.0 - (float(np.sum(v00_lm_chk[obs_pat])) / float(n_obs_pat)) / max(s00_lm_chk, 1e-30), 0.0, 1.0))
            if s00_lm_chk > 1e-18
            else 0.0
        )
        if use_student_t_g and (s00_lm_chk <= 1e-4 or atten_chk < 1e-3):
            # Re-run Gaussian LME-EM cleanly in standardized units
            use_student_t_g = False
            lme_mode_g = "gaussian_variance_collapse_fallback"
            lme_mode_per_gene[g] = lme_mode_g
            y_loc = y_mean
            s_y = s_y_std
            inv_sy = 1.0 / s_y
            y_t = y_fin_c * inv_sy
            sy_t = sy_i * inv_sy
            suy_t = np.bincount(p_g, weights=u_t * y_t, minlength=N_L).astype(np.float64)
            max_iter_g = 300 if max_em_iter is None else int(max_em_iter)
            if allow_slope_g:
                S_uu_tot_fb = float(np.sum(suu_t))
                S_uy_tot_fb = float(np.sum(suy_t))
                mu_fb = np.array([0.0, (S_uy_tot_fb / S_uu_tot_fb) if S_uu_tot_fb > 1e-12 else 0.0], dtype=np.float64)
                Sig_fb = np.array([[max(0.5, sig_fl0_t), 0.0], [0.0, max(0.5, sig_fl1_t)]], dtype=np.float64)
                best = _run_em_candidate_gaussian(mu_fb, Sig_fb, max(0.25, sig2_floor_t), allow_slope=True)
                best_elbo, mu_u, Sigma_u, sigma2_t, b0_u, b1_u, V00_u, V01_u, V11_u, best_trace, best_conv, best_nit, best_diff = best
                slope_id_g = bool(
                    n_has_slope >= 2
                    and float(Sigma_u[1, 1]) > 10.0 * sig_fl1_t
                    and float(np.std(b1_u[obs_pat])) > 1e-6
                )
                if not slope_id_g:
                    allow_slope_g = False
                    fixed_slope_g = True
                    sig2_floor_t = 1e-8
                    best = _fit_intercept_only(use_fixed_slope=True)
                    best_elbo, mu_u, Sigma_u, sigma2_t, b0_u, b1_u, V00_u, V01_u, V11_u, best_trace, best_conv, best_nit, best_diff = best
            else:
                best = _fit_intercept_only(use_fixed_slope=fixed_slope_g)
                best_elbo, mu_u, Sigma_u, sigma2_t, b0_u, b1_u, V00_u, V01_u, V11_u, best_trace, best_conv, best_nit, best_diff = best

        lme_converged[g] = bool(best_conv)
        lme_n_iter[g] = int(best_nit)
        lme_final_diff[g] = float(best_diff)
        lme_final_elbo[g] = float(best_elbo)
        if elbo_traces is not None:
            elbo_traces.append(best_trace)
        su00, su01, su11 = float(Sigma_u[0, 0]), float(Sigma_u[0, 1]), float(Sigma_u[1, 1])

        # Exact shear from centered u_t=(dt-t_mean)/s_t back to landmark dt=0:
        # b0_lm = b0_u - delta_t * b1_u,  b1_lm = b1_u  (with J = [[1, -delta_t], [0, 1]])
        if allow_slope_g:
            b0_lm = b0_u - delta_t * b1_u
            b1_lm = b1_u
            V00_lm = np.maximum(V00_u - 2.0 * delta_t * V01_u + (delta_t * delta_t) * V11_u, 0.0)
            V01_lm = V01_u - delta_t * V11_u
            V11_lm = V11_u
            mu0_lm = float(mu_u[0]) - delta_t * float(mu_u[1])
            mu1_lm = float(mu_u[1])
            s00_lm = max(su00 - 2.0 * delta_t * su01 + (delta_t * delta_t) * su11, 0.0)
            s01_lm = su01 - delta_t * su11
            s11_lm = su11
        elif fixed_slope_g:
            mu1_lm = float(mu_u[1])
            b0_lm = b0_u - delta_t * mu1_lm
            b1_lm = np.full(N_L, mu1_lm, dtype=np.float64)
            V00_lm, V01_lm, V11_lm = V00_u, np.zeros(N_L, dtype=np.float64), np.zeros(N_L, dtype=np.float64)
            mu0_lm = float(mu_u[0]) - delta_t * mu1_lm
            s00_lm, s01_lm, s11_lm = su00, 0.0, 0.0
        else:
            b0_lm, b1_lm = b0_u, np.zeros(N_L, dtype=np.float64)
            V00_lm, V01_lm, V11_lm = V00_u, np.zeros(N_L, dtype=np.float64), np.zeros(N_L, dtype=np.float64)
            mu0_lm, mu1_lm = float(mu_u[0]), 0.0
            s00_lm, s01_lm, s11_lm = su00, 0.0, 0.0

        # Guard landmark-level collapse independently from slope (e.g. trajectories y_i(t) = b_i * t
        # crossing at dt = 0 have genuine slope variation while landmark level collapses to ~1e-16 dust).
        b0_o = b0_lm[obs_pat]
        sd0_o = float(np.std(b0_o)) if b0_o.size >= 2 else 0.0
        level_id_g = bool(s00_lm > 1e-8 and sd0_o > 1e-6)
        if not level_id_g:
            b0_lm = np.full(N_L, mu0_lm, dtype=np.float64)
            s00_lm = 0.0
            V00_lm = np.zeros(N_L, dtype=np.float64)
            V01_lm = np.zeros(N_L, dtype=np.float64)
            s01_lm = 0.0

        # Post-BLUP rank-1 collinearity guard: only compare level vs slope when BOTH have
        # non-degenerate variation; preserves genuine slope-only trajectories when level collapses.
        if level_id_g and slope_id_g:
            corr_S_final = (
                abs(s01_lm) / math.sqrt(max(s00_lm * s11_lm, 1e-300))
                if (s00_lm > 0.0 and s11_lm > 0.0)
                else 1.0
            )
            b1_o = b1_lm[obs_pat]
            sd1_o = float(np.std(b1_o)) if b1_o.size >= 2 else 0.0
            corr_blup_final = (
                abs(float(np.corrcoef(b0_o, b1_o)[0, 1]))
                if (sd1_o > 1e-12 and b0_o.size >= 3)
                else 1.0
            )
            if corr_S_final >= 0.9995 or corr_blup_final >= 0.9995:
                slope_id_g = False

        # Transform from dimensionless standardized scale to original (y, t) units
        sy2 = s_y * s_y
        alpha_blup[g] = y_loc + s_y * b0_lm
        post_var[g, :, 0, 0] = sy2 * V00_lm
        prior_mean[g, 0] = y_loc + s_y * mu0_lm
        prior_cov[g, 0, 0] = sy2 * s00_lm
        resid_var[g] = sy2 * sigma2_t

        if allow_slope_g:
            gamma_blup[g] = (s_y * inv_st) * b1_lm
            post_var[g, :, 0, 1] = (sy2 * inv_st) * V01_lm
            post_var[g, :, 1, 0] = (sy2 * inv_st) * V01_lm
            post_var[g, :, 1, 1] = (sy2 * inv_st * inv_st) * V11_lm
            prior_mean[g, 1] = (s_y * inv_st) * mu1_lm
            prior_cov[g, 0, 1] = (sy2 * inv_st) * s01_lm
            prior_cov[g, 1, 0] = (sy2 * inv_st) * s01_lm
            prior_cov[g, 1, 1] = (sy2 * inv_st * inv_st) * s11_lm
        elif fixed_slope_g:
            # Shared fixed population slope (constant across all patients -> exact shift equivariance,
            # zero random-slope variance, slope_identifiable=False)
            mu1_orig = (s_y * inv_st) * mu1_lm
            gamma_blup[g, :] = mu1_orig
            prior_mean[g, 1] = mu1_orig
            post_var[g, :, :, 1] = 0.0
            post_var[g, :, 1, :] = 0.0
            prior_cov[g, :, 1] = 0.0
            prior_cov[g, 1, :] = 0.0
        else:
            gamma_blup[g, :] = 0.0
            post_var[g, :, :, 1] = 0.0
            post_var[g, :, 1, :] = 0.0
            prior_mean[g, 1] = 0.0
            prior_cov[g, :, 1] = 0.0
            prior_cov[g, 1, :] = 0.0

        mean_v00 = float(np.sum(V00_lm[obs_pat])) / float(n_obs_pat)
        mean_v11 = float(np.sum(V11_lm[obs_pat])) / float(n_obs_pat)
        attenuation_level[g] = (
            float(np.clip(1.0 - mean_v00 / max(s00_lm, 1e-30), 0.0, 1.0)) if (level_id_g and s00_lm > 1e-18) else 0.0
        )
        attenuation_slope[g] = (
            float(np.clip(1.0 - mean_v11 / max(s11_lm, 1e-30), 0.0, 1.0))
            if (slope_id_g and s11_lm > 1e-18)
            else 0.0
        )
        if attenuation_level[g] < 1e-3:
            level_id_g = False
        if slope_id_g and attenuation_slope[g] < 1e-3:
            slope_id_g = False
        level_identifiable[g] = level_id_g
        slope_identifiable[g] = slope_id_g
        if not level_id_g and not slope_id_g:
            valid_gene[g] = False

        if frozen_params is not None:
            frozen_params.append(
                {
                    "valid": bool(valid_gene[g]),
                    "reliability_identifiable": True,
                    "constant_feature": False,
                    "level_identifiable": bool(level_identifiable[g]),
                    "slope_identifiable": bool(slope_identifiable[g]),
                    "allow_slope": allow_slope_g,
                    "fixed_slope": fixed_slope_g,
                    "use_student_t": use_student_t_g,
                    "lme_mode": lme_mode_g,
                    "y_loc": float(y_loc),
                    "s_y": float(s_y),
                    "t_mean": float(t_mean),
                    "s_t": float(s_t),
                    "delta_t": float(delta_t),
                    "mu_u": mu_u.copy(),
                    "Sigma_u": Sigma_u.copy(),
                    "sigma2_t": float(sigma2_t),
                    "prior_mean_orig": prior_mean[g].copy(),
                    "prior_cov_orig": prior_cov[g].copy(),
                }
            )

    out_blup: dict[str, Any] = {
        "alpha_blup": alpha_blup,
        "gamma_blup": gamma_blup,
        "posterior_var": post_var,
        "prior_mean": prior_mean,
        "prior_cov": prior_cov,
        "resid_var": resid_var,
        "attenuation_level": attenuation_level,
        "attenuation_slope": attenuation_slope,
        "reliability_identifiable": reliability_identifiable,
        "level_identifiable": level_identifiable,
        "slope_identifiable": slope_identifiable,
        "valid_gene": valid_gene,
        "n_patients_observed": n_patients_observed,
        "lme_mode": tuple(lme_mode_per_gene),
        "lme_converged": lme_converged,
        "lme_n_iter": lme_n_iter,
        "lme_final_diff": lme_final_diff,
        "lme_final_elbo": lme_final_elbo,
    }
    if frozen_params is not None:
        out_blup["frozen_params"] = frozen_params
    if elbo_traces is not None:
        out_blup["elbo_traces"] = elbo_traces
    return out_blup


class LongitudinalTrajectoryEncoder:
    """Leak-free out-of-sample 2x2 Empirical-Bayes LME-EM longitudinal trajectory encoder.

    Fits frozen population trajectory priors `(mu, Sigma, sigma^2)` on training patients using
    strictly pre-landmark observations (`obs_times <= landmark_time`), then transforms unseen
    target patients independently (zero test-to-test leakage, graceful 0-visit and 1-visit
    shrinkage, exact time-invariant slope guard, negative pre-baseline timestamp support, and
    strict zero-SciPy execution).
    """

    def __init__(
        self,
        landmark_time: float = 0.0,
        *,
        lme_robust: str | bool = "student_t",
        lme_df: float = 4.0,
        max_em_iter: int | None = None,
        tol: float = 1e-8,
        transform_irls_iter: int = 8,
    ) -> None:
        if isinstance(landmark_time, (bool, np.bool_)) or not math.isfinite(float(landmark_time)):
            raise ValueError(f"landmark_time must be a finite float, got {landmark_time!r}.")
        self.landmark_time = float(landmark_time)
        self._lme_mode = _normalize_lme_robust(lme_robust)
        self.lme_robust: str = self._lme_mode
        self.lme_df = _validate_lme_df(lme_df)
        if max_em_iter is None:
            self._max_em_iter_override: int | None = None
            self.max_em_iter: int = 500 if self._lme_mode == "student_t" else 300
        else:
            if (
                isinstance(max_em_iter, (bool, np.bool_))
                or not isinstance(max_em_iter, (int, np.integer))
                or int(max_em_iter) < 1
            ):
                raise ValueError(f"max_em_iter must be an integer >= 1, got {max_em_iter!r}.")
            self._max_em_iter_override = int(max_em_iter)
            self.max_em_iter = int(max_em_iter)
        if isinstance(tol, (bool, np.bool_)) or not (math.isfinite(float(tol)) and float(tol) > 0.0):
            raise ValueError(f"tol must be a positive finite float, got {tol!r}.")
        self.tol = float(tol)
        if (
            isinstance(transform_irls_iter, (bool, np.bool_))
            or not isinstance(transform_irls_iter, (int, np.integer))
            or int(transform_irls_iter) < 1
        ):
            raise ValueError(
                f"transform_irls_iter must be an integer >= 1, got {transform_irls_iter!r}."
            )
        self.transform_irls_iter = int(transform_irls_iter)
        self.is_fitted_: bool = False

    def fit(
        self,
        patient_ids: Any,
        obs_times: Any,
        obs_values: Any,
        *,
        train_patient_ids: Any | None = None,
        feature_ids: Any | None = None,
    ) -> "LongitudinalTrajectoryEncoder":
        p_obs_raw = np.asarray(patient_ids, dtype=object).reshape(-1)
        t_obs_in = np.asarray(obs_times, dtype=np.float64).reshape(-1)
        M_obs = t_obs_in.size
        if p_obs_raw.shape != (M_obs,):
            raise ValueError(
                f"patient_ids length ({p_obs_raw.shape[0]}) must match obs_times length ({M_obs})."
            )
        if M_obs > 0 and not np.all(np.isfinite(t_obs_in)):
            raise ValueError("obs_times must contain only finite values.")

        Y_obs_in = np.asarray(obs_values, dtype=np.float64)
        if Y_obs_in.ndim == 1:
            if Y_obs_in.shape[0] != M_obs:
                raise ValueError(
                    f"1-D obs_values length ({Y_obs_in.shape[0]}) must match obs_times length ({M_obs})."
                )
            Y_obs_2d = Y_obs_in[None, :]
        elif Y_obs_in.ndim == 2:
            if Y_obs_in.shape[1] != M_obs:
                raise ValueError(
                    f"2-D obs_values must have shape (G, M_obs) with M_obs={M_obs}, got {Y_obs_in.shape}."
                )
            Y_obs_2d = Y_obs_in
        else:
            raise ValueError(f"obs_values must be 1-D or 2-D, got shape {Y_obs_in.shape}.")
        G = int(Y_obs_2d.shape[0])

        if feature_ids is not None:
            fids = tuple(str(x) for x in feature_ids)
            if len(fids) != G:
                raise ValueError(f"len(feature_ids) ({len(fids)}) must match G={G}.")
        else:
            fids = tuple(f"biomarker_{g}" for g in range(G))

        t_L = self.landmark_time
        n_obs_excluded_post = int(np.sum(t_obs_in > t_L))
        pre_mask = t_obs_in <= t_L
        obs_keys = [_canonicalize_patient_id(x, "patient_ids") for x in p_obs_raw.tolist()]

        if train_patient_ids is not None:
            tr_raw = np.asarray(train_patient_ids, dtype=object).reshape(-1)
            tr_keys = [_canonicalize_patient_id(x, "train_patient_ids") for x in tr_raw.tolist()]
            if len(set(tr_keys)) != len(tr_keys):
                raise ValueError("train_patient_ids must contain unique patient identifiers.")
            if len(tr_keys) == 0:
                raise ValueError("train_patient_ids must contain at least one patient.")
        else:
            seen: dict[str, None] = {}
            for k in np.flatnonzero(pre_mask):
                seen.setdefault(obs_keys[int(k)], None)
            tr_keys = list(seen.keys())

        N_train = len(tr_keys)
        if N_train == 0:
            raise ValueError(
                f"Zero pre-landmark training patients matched at landmark_time={t_L} "
                f"(n_obs_total={M_obs}, n_obs_excluded_post_landmark={n_obs_excluded_post})."
            )
        tr_key_to_loc = {k: i for i, k in enumerate(tr_keys)}
        obs_loc = np.full(M_obs, -1, dtype=np.int64)
        for k in np.flatnonzero(pre_mask):
            loc = tr_key_to_loc.get(obs_keys[int(k)], -1)
            if loc >= 0:
                obs_loc[int(k)] = loc
        used_mask = obs_loc >= 0
        p_idx_used = obs_loc[used_mask]
        t_obs_used = t_obs_in[used_mask]
        Y_obs_used = Y_obs_2d[:, used_mask]

        if t_obs_used.size > 0 and float(np.max(t_obs_used)) > t_L:
            raise RuntimeError("Internal invariant violation: post-landmark observation leaked in fit().")
        dt_used = t_obs_used - t_L

        blup = _fit_longitudinal_blup_trajectories(
            p_idx_used,
            dt_used,
            Y_obs_used,
            N_train,
            max_em_iter=self._max_em_iter_override,
            tol=self.tol,
            lme_robust=self._lme_mode,
            lme_df=self.lme_df,
            return_frozen_params=True,
        )
        self._frozen_params_: list[dict[str, Any]] = blup["frozen_params"]
        self.feature_ids_: tuple[str, ...] = fids
        self.slope_identifiable_: np.ndarray = blup["slope_identifiable"].copy()
        self.reliability_identifiable_: np.ndarray = blup["reliability_identifiable"].copy()
        self.valid_feature_: np.ndarray = blup["valid_gene"].copy()
        self.prior_mean_: np.ndarray = blup["prior_mean"].copy()
        self.prior_cov_: np.ndarray = blup["prior_cov"].copy()
        self.resid_var_: np.ndarray = blup["resid_var"].copy()
        self.attenuation_level_: np.ndarray = blup["attenuation_level"].copy()
        self.attenuation_slope_: np.ndarray = blup["attenuation_slope"].copy()
        self.lme_mode_: tuple[str, ...] = blup["lme_mode"]
        self.lme_converged_: np.ndarray = blup["lme_converged"].copy()
        self.lme_n_iter_: np.ndarray = blup["lme_n_iter"].copy()
        self.lme_final_diff_: np.ndarray = blup["lme_final_diff"].copy()
        self.lme_final_elbo_: np.ndarray = blup["lme_final_elbo"].copy()
        self.n_patients_train_: int = N_train
        self.n_obs_used_fit_: int = int(t_obs_used.size)
        self.n_obs_excluded_post_landmark_fit_: int = n_obs_excluded_post
        self.immortal_time_obs_leaked_: int = 0
        self.is_fitted_ = True
        return self

    def transform(
        self,
        patient_ids: Any,
        obs_times: Any,
        obs_values: Any,
        *,
        target_patient_ids: Any,
    ) -> dict[str, Any]:
        """Compute leak-free out-of-sample BLUP trajectories for `target_patient_ids` using frozen training priors."""
        if not self.is_fitted_:
            raise RuntimeError("LongitudinalTrajectoryEncoder must be fitted before calling transform().")

        tgt_raw = np.asarray(target_patient_ids, dtype=object).reshape(-1)
        tgt_keys = [_canonicalize_patient_id(x, "target_patient_ids") for x in tgt_raw.tolist()]
        if len(set(tgt_keys)) != len(tgt_keys):
            raise ValueError("target_patient_ids must contain unique patient identifiers.")
        N_target = len(tgt_keys)
        G = len(self.feature_ids_)

        p_obs_raw = np.asarray(patient_ids, dtype=object).reshape(-1)
        t_obs_in = np.asarray(obs_times, dtype=np.float64).reshape(-1)
        M_obs = t_obs_in.size
        if p_obs_raw.shape != (M_obs,):
            raise ValueError(
                f"patient_ids length ({p_obs_raw.shape[0]}) must match obs_times length ({M_obs})."
            )
        if M_obs > 0 and not np.all(np.isfinite(t_obs_in)):
            raise ValueError("obs_times must contain only finite values.")

        Y_obs_in = np.asarray(obs_values, dtype=np.float64)
        if Y_obs_in.ndim == 1:
            if Y_obs_in.shape[0] != M_obs:
                raise ValueError(
                    f"1-D obs_values length ({Y_obs_in.shape[0]}) must match obs_times length ({M_obs})."
                )
            Y_obs_2d = Y_obs_in[None, :]
        elif Y_obs_in.ndim == 2:
            if Y_obs_in.shape[1] != M_obs:
                raise ValueError(
                    f"2-D obs_values must have shape (G, M_obs) with M_obs={M_obs}, got {Y_obs_in.shape}."
                )
            Y_obs_2d = Y_obs_in
        else:
            raise ValueError(f"obs_values must be 1-D or 2-D, got shape {Y_obs_in.shape}.")
        if Y_obs_2d.shape[0] != G:
            raise ValueError(
                f"obs_values has G={Y_obs_2d.shape[0]} features, expected G={G} matching fit()."
            )

        t_L = self.landmark_time
        n_obs_excluded_post = int(np.sum(t_obs_in > t_L))
        pre_mask = t_obs_in <= t_L
        obs_keys = [_canonicalize_patient_id(x, "patient_ids") for x in p_obs_raw.tolist()]

        tgt_key_to_loc = {k: i for i, k in enumerate(tgt_keys)}
        obs_loc = np.full(M_obs, -1, dtype=np.int64)
        for k in np.flatnonzero(pre_mask):
            loc = tgt_key_to_loc.get(obs_keys[int(k)], -1)
            if loc >= 0:
                obs_loc[int(k)] = loc
        used_mask = obs_loc >= 0
        p_idx_used = obs_loc[used_mask]
        t_obs_used = t_obs_in[used_mask]
        Y_obs_used = Y_obs_2d[:, used_mask]

        if t_obs_used.size > 0 and float(np.max(t_obs_used)) > t_L:
            raise RuntimeError("Internal invariant violation: post-landmark observation leaked in transform().")
        dt_used = t_obs_used - t_L

        alpha_out = np.zeros((G, N_target), dtype=np.float64)
        gamma_out = np.zeros((G, N_target), dtype=np.float64)
        se_alpha_out = np.zeros((G, N_target), dtype=np.float64)
        se_gamma_out = np.zeros((G, N_target), dtype=np.float64)
        n_obs_out = np.zeros((G, N_target), dtype=np.int64)

        is_student_t = self._lme_mode == "student_t"
        nu_df = self.lme_df

        if N_target > 0:
            for g in range(G):
                fp = self._frozen_params_[g]
                y_g = Y_obs_used[g]
                fin = np.isfinite(y_g)
                p_g = p_idx_used[fin]
                dt_g = dt_used[fin]
                y_fin = y_g[fin]
                n_g = np.bincount(p_g, minlength=N_target).astype(np.int64) if p_g.size > 0 else np.zeros(N_target, dtype=np.int64)
                n_obs_out[g] = n_g

                if not fp.get("valid", False):
                    alpha_out[g, :] = np.nan
                    gamma_out[g, :] = 0.0
                    se_alpha_out[g, :] = np.nan
                    se_gamma_out[g, :] = 0.0
                    continue

                if not fp.get("reliability_identifiable", False):
                    pm0 = float(fp["prior_mean_orig"][0])
                    pc00 = max(float(fp["prior_cov_orig"][0, 0]), 0.0)
                    if fp.get("constant_feature", False):
                        alpha_out[g, :] = pm0
                        se_alpha_out[g, :] = 0.0
                    else:
                        obs_m = n_g > 0
                        alpha_out[g, :] = pm0
                        se_alpha_out[g, :] = math.sqrt(pc00)
                        if np.any(obs_m):
                            sy_g = np.bincount(p_g, weights=y_fin, minlength=N_target).astype(np.float64)
                            alpha_out[g, obs_m] = sy_g[obs_m] / n_g[obs_m].astype(np.float64)
                            se_alpha_out[g, obs_m] = 0.0
                    gamma_out[g, :] = 0.0
                    se_gamma_out[g, :] = 0.0
                    continue

                y_loc = float(fp["y_loc"])
                s_y = float(fp["s_y"])
                t_mean = float(fp["t_mean"])
                s_t = float(fp["s_t"])
                delta_t = float(fp["delta_t"])
                mu_u = fp["mu_u"]
                Sigma_u = fp["Sigma_u"]
                sigma2_t = float(fp["sigma2_t"])
                allow_slope = bool(fp["allow_slope"])
                fixed_slope = bool(fp.get("fixed_slope", False))
                use_t_g = bool(fp.get("use_student_t", is_student_t))
                slope_id = bool(fp["slope_identifiable"])

                inv_sy = 1.0 / s_y
                inv_st = 1.0 / s_t
                y_t = (y_fin - y_loc) * inv_sy
                u_t = (dt_g - t_mean) * inv_st

                if use_t_g and y_t.size > 0:
                    # Strictly fixed iteration count guarantees 0.00e+00 bit-exact batch independence
                    w_obs = (1.0 + 1.0 / nu_df) / (1.0 + (y_t * y_t) / nu_df)
                    inv_s2 = 1.0 / max(sigma2_t, 1e-30)
                    for _ in range(self.transform_irls_iter):
                        b0, b1, V00, V01, V11, _ = _eval_blup_posterior_step(
                            p_g, u_t, y_t, w_obs, N_target, mu_u, Sigma_u, sigma2_t,
                            allow_slope, fixed_slope=fixed_slope,
                        )
                        res_k = y_t - (b0[p_g] + b1[p_g] * u_t)
                        pred_v_k = np.maximum(
                            V00[p_g] + 2.0 * u_t * V01[p_g] + (u_t * u_t) * V11[p_g],
                            0.0,
                        )
                        w_obs = (1.0 + 1.0 / nu_df) / (1.0 + ((res_k * res_k + pred_v_k) * inv_s2) / nu_df)
                    b0, b1, V00, V01, V11, _ = _eval_blup_posterior_step(
                        p_g, u_t, y_t, w_obs, N_target, mu_u, Sigma_u, sigma2_t,
                        allow_slope, fixed_slope=fixed_slope,
                    )
                else:
                    w_obs = np.ones(y_t.size, dtype=np.float64)
                    b0, b1, V00, V01, V11, _ = _eval_blup_posterior_step(
                        p_g, u_t, y_t, w_obs, N_target, mu_u, Sigma_u, sigma2_t,
                        allow_slope, fixed_slope=fixed_slope,
                    )

                if allow_slope:
                    b0_lm = b0 - delta_t * b1
                    V00_lm = np.maximum(V00 - 2.0 * delta_t * V01 + (delta_t * delta_t) * V11, 0.0)
                    V11_lm = np.maximum(V11, 0.0)
                elif fixed_slope:
                    b0_lm = b0 - delta_t * float(mu_u[1])
                    V00_lm = np.maximum(V00, 0.0)
                    V11_lm = np.zeros(N_target, dtype=np.float64)
                else:
                    b0_lm = b0
                    V00_lm = np.maximum(V00, 0.0)
                    V11_lm = np.zeros(N_target, dtype=np.float64)

                alpha_out[g] = y_loc + s_y * b0_lm
                se_alpha_out[g] = s_y * np.sqrt(V00_lm)
                if allow_slope:
                    gamma_out[g] = (s_y * inv_st) * b1
                    se_gamma_out[g] = (s_y * inv_st) * np.sqrt(V11_lm)
                elif fixed_slope:
                    gamma_out[g, :] = (s_y * inv_st) * float(mu_u[1])
                    se_gamma_out[g, :] = 0.0
                else:
                    gamma_out[g, :] = 0.0
                    se_gamma_out[g, :] = 0.0

        return {
            "alpha_blup": alpha_out,
            "gamma_blup": gamma_out,
            "se_alpha": se_alpha_out,
            "se_gamma": se_gamma_out,
            "n_obs": n_obs_out,
            "slope_identifiable": self.slope_identifiable_.copy(),
            "valid_feature": self.valid_feature_.copy(),
            "lme_mode": self.lme_mode_,
            "lme_converged": self.lme_converged_.copy(),
            "lme_n_iter": self.lme_n_iter_.copy(),
            "lme_final_diff": self.lme_final_diff_.copy(),
            "lme_final_elbo": self.lme_final_elbo_.copy(),
            "feature_ids": self.feature_ids_,
            "target_patient_ids": tuple(tgt_keys),
            "n_obs_excluded_post_landmark": n_obs_excluded_post,
            "immortal_time_obs_leaked": 0,
        }


def _eval_longitudinal_joint_2df_cr2(
    A_blup: np.ndarray,
    G_blup: np.ndarray,
    valid_gene: np.ndarray,
    t_s: np.ndarray,
    st_s: np.ndarray,
    h_s: np.ndarray,
    H: int,
    Q_z: np.ndarray,
    fg_km: dict[str, Any],
    null_fit: dict[str, Any],
    *,
    c_huber: float,
    eb_mode: str,
    eb_thresh: float,
) -> dict[str, Any]:
    """Exact 2-df hospital-clustered HTZ CR2 + Matrix-EB joint omnibus test of (landmark level, velocity).

    Works identically for Cox PH (when `sum(st_s == 2) == 0`) and Fine-Gray competing risks
    (including exact O(N) IPCW censoring-martingale influences for both level and slope).
    """
    G, N = A_blup.shape
    M = int(fg_km["M"])
    S_G = int(fg_km["S_G"])
    K_tot = int(fg_km["K_tot"])
    first_ev_idx = fg_km["first_ev_idx"]
    m_of_i = fg_km["m_of_i"]
    d_m = fg_km["d_m"]
    cs_of_i = fg_km["cs_of_i"]
    G_ev = fg_km["G_ev"]
    invG_i = fg_km["invG_i"]
    comp_by_stratum = fg_km["comp_by_stratum"]

    tau2_hat = float(null_fit["tau2"])
    use_u = tau2_hat > 0.0
    w_null = null_fit["w"]
    S0_null = null_fit["S0"]
    dH0_null = null_fit["dH0"]
    H_G_null = null_fit["H_G"]
    Lam0_null = null_fit["Lam_i"]
    M0_null = null_fit["M_i"]
    D_z0_null = null_fit["D_z0"]
    I_uu_null = null_fit["I_uu"]
    M_hosp0 = null_fit["M_hosp"]
    K_base_pinv = null_fit["K_base_pinv"]
    C_base_from_m = null_fit["C_base_from_m"]
    U_hosp_base = null_fit["U_hosp_base_naive"] + null_fit["Psi_hosp_base"]
    U_hosp_u = null_fit["U_hosp_u_naive"] + null_fit["Psi_hosp_u"]
    r_cov = Q_z.shape[1]
    dim0 = K_base_pinv.shape[0]
    d_s = (st_s == 1).astype(np.float64)
    ig_all = np.where(st_s == 2, invG_i, 0.0)
    n_h = np.bincount(h_s, minlength=H).astype(np.float64)

    H_ind = np.zeros((N, H), dtype=np.float64)
    H_ind[np.arange(N), h_s] = 1.0
    X_a, MB_a, fs_a, nn_a = _mundlak_center_winsorize_batch(A_blup, h_s, n_h, c_huber, H_ind=H_ind)
    X_g, MB_g, fs_g, nn_g = _mundlak_center_winsorize_batch(G_blup, h_s, n_h, c_huber, H_ind=H_ind)

    min_nonmed = max(3, min(10, int(0.02 * N)))
    cand_2df = valid_gene & (fs_a > 0.0) & (fs_g > 0.0) & (nn_a >= min_nonmed) & (nn_g >= min_nonmed)

    beta_2df = np.zeros((G, 2), dtype=np.float64)
    V_cr2_2df = np.broadcast_to(1e12 * np.eye(2, dtype=np.float64), (G, 2, 2)).copy()
    V_mod_2df = np.broadcast_to(1e12 * np.eye(2, dtype=np.float64), (G, 2, 2)).copy()
    eta_raw = np.ones(G, dtype=np.float64)
    ok_2df = np.zeros(G, dtype=bool)
    e_h_2df = np.zeros((G, H, 2), dtype=np.float64)

    max_df_cap = max(float(N - r_cov - 3), 2.0)

    def _risk_stats(X_in: np.ndarray):
        Xw = X_in * w_null[None, :]
        S1 = np.cumsum(Xw[:, ::-1], axis=1)[:, ::-1][:, first_ev_idx]
        for s in range(S_G):
            comp_s = comp_by_stratum[s]
            if comp_s.size == 0:
                continue
            pos_s = np.searchsorted(comp_s, first_ev_idx, side="left")
            c1 = np.pad(np.cumsum(Xw[:, comp_s] * invG_i[comp_s][None, :], axis=1), ((0, 0), (1, 0)))
            S1 = S1 + G_ev[s][None, :] * c1[:, pos_s]
        xb = S1 / S0_null[None, :]
        xb_pad = np.pad(xb, ((0, 0), (1, 0)))
        A0_p = np.pad(np.cumsum(xb * dH0_null[None, :], axis=1), ((0, 0), (1, 0)))
        A_G = np.zeros((X_in.shape[0], S_G, M + 1), dtype=np.float64)
        for s in range(S_G):
            gdh = G_ev[s] * dH0_null
            A_G[:, s, :M] = np.cumsum((xb * gdh[None, :])[:, ::-1], axis=1)[:, ::-1]
        A_i = w_null[None, :] * (A0_p[:, m_of_i] + ig_all[None, :] * A_G[:, cs_of_i, m_of_i])
        return xb, xb_pad, A_G, A_i

    idx_c = np.flatnonzero(cand_2df)
    if idx_c.size > 0:
        Xa_c, Xg_c = X_a[idx_c], X_g[idx_c]
        MBa_c, MBg_c = MB_a[idx_c], MB_g[idx_c]
        Bc = idx_c.size

        xba, xba_pad, Aa_G, Aa_i = _risk_stats(Xa_c)
        xbg, xbg_pad, Ag_G, Ag_i = _risk_stats(Xg_c)

        # Cross B_{ab} prefix/suffix integrals for exact 2x2 per-hospital leverage blocks H_{h, ww}
        Baa0 = np.pad(np.cumsum((xba * xba) * dH0_null[None, :], axis=1), ((0, 0), (1, 0)))
        Bab0 = np.pad(np.cumsum((xba * xbg) * dH0_null[None, :], axis=1), ((0, 0), (1, 0)))
        Bbb0 = np.pad(np.cumsum((xbg * xbg) * dH0_null[None, :], axis=1), ((0, 0), (1, 0)))
        Baa_G = np.zeros((Bc, S_G, M + 1), dtype=np.float64)
        Bab_G = np.zeros((Bc, S_G, M + 1), dtype=np.float64)
        Bbb_G = np.zeros((Bc, S_G, M + 1), dtype=np.float64)
        for s in range(S_G):
            gdh = G_ev[s] * dH0_null
            Baa_G[:, s, :M] = np.cumsum(((xba * xba) * gdh[None, :])[:, ::-1], axis=1)[:, ::-1]
            Bab_G[:, s, :M] = np.cumsum(((xba * xbg) * gdh[None, :])[:, ::-1], axis=1)[:, ::-1]
            Bbb_G[:, s, :M] = np.cumsum(((xbg * xbg) * gdh[None, :])[:, ::-1], axis=1)[:, ::-1]

        Baa_i = w_null[None, :] * (Baa0[:, m_of_i] + ig_all[None, :] * Baa_G[:, cs_of_i, m_of_i])
        Bab_i = w_null[None, :] * (Bab0[:, m_of_i] + ig_all[None, :] * Bab_G[:, cs_of_i, m_of_i])
        Bbb_i = w_null[None, :] * (Bbb0[:, m_of_i] + ig_all[None, :] * Bbb_G[:, cs_of_i, m_of_i])

        U_w0 = np.column_stack([Xa_c @ M0_null, Xg_c @ M0_null])
        I_ww = np.empty((Bc, 2, 2), dtype=np.float64)
        I_ww[:, 0, 0] = ((Xa_c * Xa_c) @ Lam0_null) - ((xba * xba) @ d_m)
        I_ww[:, 0, 1] = I_ww[:, 1, 0] = ((Xa_c * Xg_c) @ Lam0_null) - ((xba * xbg) @ d_m)
        I_ww[:, 1, 1] = ((Xg_c * Xg_c) @ Lam0_null) - ((xbg * xbg) @ d_m)

        I_wu = np.empty((Bc, 2, H), dtype=np.float64)
        I_wu[:, 0, :] = (Xa_c * Lam0_null[None, :] - Aa_i) @ H_ind
        I_wu[:, 1, :] = (Xg_c * Lam0_null[None, :] - Ag_i) @ H_ind

        U_h_w = np.empty((Bc, H, 2), dtype=np.float64)
        U_h_w[:, :, 0] = (Xa_c * M0_null[None, :] - xba_pad[:, m_of_i] * d_s[None, :] + Aa_i) @ H_ind
        U_h_w[:, :, 1] = (Xg_c * M0_null[None, :] - xbg_pad[:, m_of_i] * d_s[None, :] + Ag_i) @ H_ind

        if K_tot > 0 and np.any(st_s == 2) and S_G != H:
            for loc in range(Bc):
                X2_g = np.column_stack([Xa_c[loc], Xg_c[loc]])
                A2_G = np.stack([Aa_G[loc], Ag_G[loc]], axis=-1)
                U_h_w[loc] += _fg_eval_hosp_ipcw_py(X2_g, w_null, A2_G, H_G_null, h_s, H, st_s, fg_km)

        H_h_ww = np.empty((Bc, H, 2, 2), dtype=np.float64)
        H_h_ww[:, :, 0, 0] = (Xa_c * Xa_c * Lam0_null[None, :] - 2.0 * Xa_c * Aa_i + Baa_i) @ H_ind
        h01 = (Xa_c * Xg_c * Lam0_null[None, :] - Xa_c * Ag_i - Xg_c * Aa_i + Bab_i) @ H_ind
        H_h_ww[:, :, 0, 1] = H_h_ww[:, :, 1, 0] = h01
        H_h_ww[:, :, 1, 1] = (Xg_c * Xg_c * Lam0_null[None, :] - 2.0 * Xg_c * Ag_i + Bbb_i) @ H_ind

        # Profile out nuisance (MB_a, MB_g, Q_z, u) per gene using exact symmetric pseudoinverse
        I_prof_c = np.zeros((Bc, 2, 2), dtype=np.float64)
        U_prof_c = np.zeros((Bc, 2), dtype=np.float64)
        U_h_prof_c = np.zeros((Bc, H, 2), dtype=np.float64)
        rank_ok_c = np.zeros(Bc, dtype=bool)
        beta_c = np.zeros((Bc, 2), dtype=np.float64)

        K_base_full = np.zeros((dim0, dim0), dtype=np.float64)
        if dim0 > 0:
            if r_cov > 0:
                K_base_full[:r_cov, :r_cov] = null_fit["I_zz"]
            if use_u:
                if r_cov > 0:
                    K_base_full[:r_cov, r_cov:] = null_fit["I_uz"].T
                    K_base_full[r_cov:, :r_cov] = null_fit["I_uz"]
                K_base_full[r_cov:, r_cov:] = I_uu_null + (1.0 / tau2_hat) * np.eye(H, dtype=np.float64)

        for loc in range(Bc):
            M2 = np.column_stack([MBa_c[loc], MBg_c[loc]])  # (H, 2)
            # Keep linearly independent between-hospital columns via QR/SVD
            I_bb2 = M2.T @ I_uu_null @ M2
            I_bb2 = 0.5 * (I_bb2 + I_bb2.T)
            n_nuis = 2 + dim0
            K_nn = np.zeros((n_nuis, n_nuis), dtype=np.float64)
            K_nn[:2, :2] = I_bb2
            if dim0 > 0:
                C_2 = C_base_from_m @ M2  # (dim0, 2)
                K_nn[:2, 2:] = C_2.T
                K_nn[2:, :2] = C_2
                K_nn[2:, 2:] = K_base_full
            K_nn = 0.5 * (K_nn + K_nn.T)
            # Tau-scaled pinv for numerical conditioning when tau^2 is tiny
            if use_u:
                d_sc = np.concatenate([np.ones(2 + r_cov), np.full(H, math.sqrt(tau2_hat))])
                K_sc = (d_sc[:, None] * K_nn) * d_sc[None, :]
                K_sc = 0.5 * (K_sc + K_sc.T)
                K_pinv = (d_sc[:, None] * np.linalg.pinv(K_sc, rcond=1e-12, hermitian=True)) * d_sc[None, :]
            else:
                K_pinv = np.linalg.pinv(K_nn, rcond=1e-12, hermitian=True)

            I_wn = np.zeros((2, n_nuis), dtype=np.float64)
            I_wn[:, :2] = I_wu[loc] @ M2
            if r_cov > 0:
                I_wn[0, 2 : 2 + r_cov] = Xa_c[loc] @ D_z0_null
                I_wn[1, 2 : 2 + r_cov] = Xg_c[loc] @ D_z0_null
            if use_u:
                I_wn[:, 2 + r_cov :] = I_wu[loc]

            U_nuis = np.zeros(n_nuis, dtype=np.float64)
            U_nuis[:2] = M2.T @ M_hosp0
            # Note: at converged clinical null, U_gamma == 0 and U_u_pen == 0
            proj = K_pinv @ I_wn.T  # (n_nuis, 2)
            Ip = I_ww[loc] - I_wn @ proj
            Ip = 0.5 * (Ip + Ip.T)
            Up = U_w0[loc] - proj.T @ U_nuis
            I_prof_c[loc] = Ip
            U_prof_c[loc] = Up

            U_h_n = np.zeros((H, n_nuis), dtype=np.float64)
            U_h_n[:, :2] = U_hosp_u @ M2
            if dim0 > 0:
                U_h_n[:, 2:] = U_hosp_base
            U_h_prof_c[loc] = U_h_w[loc] - U_h_n @ proj

            ev_p = np.linalg.eigvalsh(Ip)
            tr_p = float(Ip[0, 0] + Ip[1, 1])
            det_p = float(Ip[0, 0] * Ip[1, 1] - Ip[0, 1] * Ip[0, 1])
            # Guard against near-collinear (rank-1) BLUPs (|corr_Ip| >= sqrt(0.999) => VIF >= 1000)
            if (
                tr_p > 1e-8
                and float(Ip[0, 0]) > 0.0
                and float(Ip[1, 1]) > 0.0
                and float(ev_p[0]) > 1e-10 * tr_p
                and det_p > 1e-3 * float(Ip[0, 0] * Ip[1, 1])
            ):
                rank_ok_c[loc] = True
                beta_c[loc] = np.linalg.solve(Ip, Up)

        cr2_2 = _cr2_q_and_marginal_from_blocks(
            U_h_prof_c, H_h_ww, I_ww, I_prof_c, beta_c, rank_ok_c, is_already_fit=False
        )
        eta_c = np.clip(cr2_2["eta_raw"], 1.0, max_df_cap)
        Vc_c = cr2_2["V_cr2"]
        Vm_c = cr2_2["V_model"]
        # Pre-EB V1 scale-relative raw CR2 gate for 2x2
        tr_vc = 0.5 * (Vc_c[:, 0, 0] + Vc_c[:, 1, 1])
        rad_vc = np.hypot(0.5 * (Vc_c[:, 0, 0] - Vc_c[:, 1, 1]), Vc_c[:, 0, 1])
        ev_max_vc = tr_vc + rad_vc
        ev_min_vc = tr_vc - rad_vc
        vm_tr = Vm_c[:, 0, 0] + Vm_c[:, 1, 1]
        raw_ok = (
            cr2_2["ok"]
            & np.all(np.isfinite(Vc_c), axis=(1, 2))
            & np.isfinite(vm_tr)
            & (ev_max_vc > 0.0)
            & (ev_min_vc > 1e-12 * np.maximum(ev_max_vc, vm_tr))
            & (eta_c > 1.0)
        )
        ok_2df[idx_c] = raw_ok
        beta_2df[idx_c] = np.where(raw_ok[:, None], beta_c, 0.0)
        V_cr2_2df[idx_c] = np.where(raw_ok[:, None, None], Vc_c, 1e12 * np.eye(2)[None, :, :])
        V_mod_2df[idx_c] = np.where(raw_ok[:, None, None], Vm_c, 1e12 * np.eye(2)[None, :, :])
        eta_raw[idx_c] = np.where(raw_ok, eta_c, 1.0)
        e_h_2df[idx_c] = np.where(raw_ok[:, None, None], cr2_2["e_h"], 0.0)

    V_post_2df = V_cr2_2df.copy()
    eta_post = eta_raw.copy()
    n_ok2 = int(np.sum(ok_2df))
    if eb_mode == "matrix_eb" and n_ok2 > 1 and eb_thresh > 0.0 and float(np.median(eta_raw[ok_2df])) < eb_thresh:
        nu_cap_meb = 20.0 if H >= 3 else 0.0
        meb2 = matrix_eb_cr2(
            V_cr2_2df, V_mod_2df, eta_raw,
            cluster_scores=e_h_2df if H >= 3 else None,
            eb_mask=ok_2df, n_clusters=H, nu_cap=nu_cap_meb, allow_downward=False,
        )
        V_post_2df = np.where(ok_2df[:, None, None], np.asarray(meb2["V_post"], dtype=np.float64), 1e12 * np.eye(2)[None, :, :])
        eta_post = np.where(ok_2df, np.maximum(np.asarray(meb2["eta_post"], dtype=np.float64), 1.0), 1.0)

    _, _, V_post_inv, eig_vp = _spd_powers_q(V_post_2df, floor_rel=1e-12)
    vm_tr_all = V_mod_2df[:, 0, 0] + V_mod_2df[:, 1, 1]
    ok_2df = (
        ok_2df
        & (np.max(eig_vp, axis=1) > 0.0)
        & (np.min(eig_vp, axis=1) > 1e-12 * np.maximum(np.max(eig_vp, axis=1), vm_tr_all))
        & (eta_post > 1.0)
        & np.all(np.isfinite(V_post_2df), axis=(1, 2))
    )
    quad_2 = np.where(ok_2df, np.einsum("gi,gij,gj->g", beta_2df, V_post_inv, beta_2df), 0.0)
    df2_2 = np.where(ok_2df, np.maximum(eta_post - 1.0, 1e-6), 1.0)
    f_stat_2 = np.where(ok_2df, ((eta_post - 1.0) / (2.0 * eta_post)) * np.maximum(quad_2, 0.0), 0.0)
    p_2 = np.ones(G, dtype=np.float64)
    idx_ok = np.flatnonzero(ok_2df)
    if idx_ok.size > 0:
        p_2[idx_ok] = np.clip(np.asarray(f_sf(f_stat_2[idx_ok], 2.0, df2_2[idx_ok]), dtype=np.float64), 0.0, 1.0)

    V_cr2_out = np.where(ok_2df[:, None, None], V_cr2_2df, np.nan)
    V_post_out = np.where(ok_2df[:, None, None], V_post_2df, np.nan)
    return {
        "ok_2df": ok_2df,
        "beta_2df_std": beta_2df,
        "V_cr2_2df_std": V_cr2_out,
        "V_post_2df_std": V_post_out,
        "eta_raw": eta_raw,
        "eta_post": eta_post,
        "f_stat_2df": f_stat_2,
        "df2_2df": df2_2,
        "p_2df": p_2,
    }


def _canonicalize_patient_id(val: Any, arg_name: str) -> str:
    """Canonicalize patient identifiers so integral floats (`1.0`), ints (`1`), and strings (`'1'`) match.

    Preserves non-integral floats (`1.5` -> `'1.5'`), high-precision `np.longdouble`/`Decimal`
    values, and arbitrary strings (`'P001'`), while rejecting `None`, `NaN`, and `Inf` loudly
    so missing IDs never collide silently.
    """
    if val is None:
        raise ValueError(f"{arg_name} must not contain None/missing patient identifiers.")
    if isinstance(val, (bool, np.bool_)):
        return str(bool(val))
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise ValueError(f"{arg_name} must not contain NaN or Inf patient identifiers.")
        if val == val.to_integral_value():
            return str(int(val))
        return str(val.normalize())
    if isinstance(val, (float, np.floating)):
        if not bool(np.isfinite(val)):
            raise ValueError(f"{arg_name} must not contain NaN or Inf patient identifiers.")
        if isinstance(val, np.longdouble):
            if val == np.trunc(val):
                return str(int(val))
            return str(val)
        xf = float(val)
        if xf.is_integer():
            return str(int(xf))
        return str(xf)
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8")
    return str(val)


def _fit_longitudinal_conditional_cr2(
    target_mat: np.ndarray,
    cond_mat: np.ndarray,
    valid_gene: np.ndarray,
    time_post: np.ndarray,
    st_post: np.ndarray,
    hosp_post: np.ndarray,
    Z_post: np.ndarray | None,
    *,
    endpoint: str,
    fids: tuple[str, ...],
    ipcw_stratify: bool,
    max_ipcw_weight: float,
    c_huber: float,
    gamma_scale: float,
    eb_small_n_threshold: float,
    eb_mode: str,
    tau2_fixed: float | None,
    tau2_max: float,
    decompose_covariates: bool,
    polish: bool | str,
    min_events: int,
    return_donor_evidence: bool,
    cox_backend: str,
    fg_backend: str,
    n_threads: int,
    can_fit_any: bool,
    cond_label: str,
) -> dict[str, Any]:
    """Fit genuine per-biomarker conditional survival models `time_post ~ target + cond + covariates`.

    Guards collinear / rank-1 `(alpha_blup, gamma_blup)` pairs (`1 - R^2 <= 1e-3`, VIF >= 1000)
    cleanly (`testable=False`, `p=1.0`, `beta=0.0`, zero `NaN` crash) and applies cross-biomarker
    EB moderation (`eb_mode`) + `el_spa_cr2` + testable-masked `bh_adjust` when `G > 1`.
    """
    G, N_L = target_mat.shape
    cl_levels, cl_codes = factor_ids(hosp_post, "hospitals")
    H = len(cl_levels)
    n_h = np.bincount(cl_codes, minlength=H).astype(np.float64)

    beta_out = np.zeros(G, dtype=np.float64)
    se_out = np.full(G, np.nan, dtype=np.float64)
    t_stat_out = np.zeros(G, dtype=np.float64)
    df_out = np.ones(G, dtype=np.float64)
    p_out = np.ones(G, dtype=np.float64)
    p_spa_out = np.ones(G, dtype=np.float64)
    p_el_spa_out = np.ones(G, dtype=np.float64)
    testable_out = np.zeros(G, dtype=bool)

    beta_w_std = np.zeros(G, dtype=np.float64)
    V_cr2_std = np.full(G, 1e12, dtype=np.float64)
    V_model_std = np.full(G, 1e12, dtype=np.float64)
    df_raw_arr = np.ones(G, dtype=np.float64)
    feat_scale = np.ones(G, dtype=np.float64)

    store_ev = (G * H <= _SURVIVAL_EVIDENCE_MAX_ELEMENTS)
    orth_soa: np.ndarray | None = np.zeros((H, G), dtype=np.float64) if store_ev else None
    prec_soa: np.ndarray | None = np.zeros((H, G), dtype=np.float64) if store_ev else None
    e_h_std_meb: np.ndarray | None = (
        np.zeros((G, H, 1), dtype=np.float64)
        if (store_ev and eb_mode == "matrix_eb" and H >= 3 and G * H <= _SURVIVAL_MEB_MAX_ELEMENTS)
        else None
    )

    if can_fit_any and G > 0:
        # Precompute within-hospital orthonormal basis of baseline covariates Z_post
        if Z_post is not None and Z_post.shape[1] > 0:
            Z_w = np.empty_like(Z_post, dtype=np.float64)
            for j in range(Z_post.shape[1]):
                zm = np.bincount(cl_codes, weights=Z_post[:, j], minlength=H) / np.maximum(n_h, 1.0)
                Z_w[:, j] = Z_post[:, j] - zm[cl_codes]
            u_z, s_z, _ = np.linalg.svd(Z_w, full_matrices=False)
            keep_z = s_z > 1e-10 * max(float(s_z[0]), 1.0) if s_z.size > 0 else np.zeros(0, dtype=bool)
            Q_zw = u_z[:, keep_z]
        else:
            Q_zw = np.zeros((N_L, 0), dtype=np.float64)

        for g in range(G):
            if not bool(valid_gene[g]):
                continue
            x = target_mat[g]
            c = cond_mat[g]
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(c))):
                continue
            x_mh = np.bincount(cl_codes, weights=x, minlength=H) / np.maximum(n_h, 1.0)
            c_mh = np.bincount(cl_codes, weights=c, minlength=H) / np.maximum(n_h, 1.0)
            x_w = x - x_mh[cl_codes]
            c_w = c - c_mh[cl_codes]
            sx = float(np.max(np.abs(x_w))) if x_w.size > 0 else 0.0
            sc = float(np.max(np.abs(c_w))) if c_w.size > 0 else 0.0
            if not (math.isfinite(sx) and sx > 0.0):
                continue
            x_u = x_w / sx
            vx_u = float(np.dot(x_u, x_u))
            if not (math.isfinite(vx_u) and vx_u > 0.0):
                continue

            # Scale-invariant pairwise & covariate-adjusted collinearity guard (VIF >= 1000 => 1 - R^2 <= 1e-3)
            if math.isfinite(sc) and sc > 0.0:
                c_u = c_w / sc
                vc_u = float(np.dot(c_u, c_u))
                cov_xc = float(np.dot(x_u, c_u))
                if (cov_xc * cov_xc) >= 0.999 * (vx_u * vc_u):
                    continue
                x_perp = x_u - Q_zw @ (Q_zw.T @ x_u) if Q_zw.shape[1] > 0 else x_u.copy()
                c_perp = c_u - Q_zw @ (Q_zw.T @ c_u) if Q_zw.shape[1] > 0 else c_u.copy()
                vcp = float(np.dot(c_perp, c_perp))
                if vcp > 1e-18 * vc_u:
                    x_perp = x_perp - (float(np.dot(x_perp, c_perp)) / vcp) * c_perp
                if float(np.dot(x_perp, x_perp)) <= 1e-3 * vx_u:
                    continue
                c_centered = c - float(np.mean(c))
                c_sd = float(np.std(c_centered))
                if math.isfinite(c_sd) and c_sd > 0.0:
                    c_std = c_centered / c_sd
                    Z_g = np.column_stack([Z_post, c_std]) if Z_post is not None else c_std[:, None]
                else:
                    Z_g = Z_post
            else:
                if Q_zw.shape[1] > 0:
                    x_perp = x_u - Q_zw @ (Q_zw.T @ x_u)
                    if float(np.dot(x_perp, x_perp)) <= 1e-3 * vx_u:
                        continue
                c_centered = c - float(np.mean(c))
                c_sd = float(np.std(c_centered))
                if math.isfinite(c_sd) and c_sd > 0.0:
                    c_std = c_centered / c_sd
                    Z_g = np.column_stack([Z_post, c_std]) if Z_post is not None else c_std[:, None]
                else:
                    Z_g = Z_post

            if endpoint == "cox":
                rg = run_survival_mundlak_frailty_cr2(
                    x[None, :], time_post, st_post,
                    clusters=hosp_post, covariates=Z_g, feature_ids=(fids[g],),
                    is_counts=False, c_huber=c_huber, gamma_scale=gamma_scale,
                    eb_small_n_threshold=0.0, eb_mode="none",
                    crossing_hazards=False, tau2_fixed=tau2_fixed, tau2_max=tau2_max,
                    decompose_covariates=decompose_covariates, polish=polish,
                    min_events=min_events, return_donor_evidence=(store_ev or return_donor_evidence),
                    backend=cox_backend, n_threads=n_threads,
                )
            else:
                rg = run_survival_finegray_cr2(
                    x[None, :], time_post, st_post, hosp_post, covariates=Z_g,
                    feature_ids=(fids[g],), is_counts=False, primary_event=1, competing_event=2,
                    ipcw_stratify=ipcw_stratify, max_ipcw_weight=max_ipcw_weight,
                    c_huber=c_huber, gamma_scale=gamma_scale,
                    eb_small_n_threshold=0.0, eb_mode="none",
                    tau2_fixed=tau2_fixed, tau2_max=tau2_max,
                    decompose_covariates=decompose_covariates, polish=polish,
                    min_events=min_events, return_donor_evidence=(store_ev or return_donor_evidence),
                    backend=fg_backend, n_threads=n_threads,
                )

            if not bool(np.asarray(rg["testable"], dtype=bool)[0]):
                continue
            b_g = float(np.asarray(rg["log_hr"], dtype=np.float64)[0])
            se_g = float(np.asarray(rg["se_comp"], dtype=np.float64)[0])
            t_g = float(np.asarray(rg["t_stat"], dtype=np.float64)[0])
            df_g = float(np.asarray(rg["df_eff"], dtype=np.float64)[0])
            p_g = float(np.asarray(rg["p_ph" if endpoint == "cox" else "p_comp"], dtype=np.float64)[0])
            ps_g = float(np.asarray(rg["p_spa_ph"], dtype=np.float64)[0])
            pe_g = float(np.asarray(rg["p_el_spa"], dtype=np.float64)[0])
            bw_g = float(np.asarray(rg["beta_w_std"], dtype=np.float64).reshape(-1)[0])
            vc_g = float(np.asarray(rg["V_cr2_std"], dtype=np.float64).reshape(-1)[0])
            vm_g = float(np.asarray(rg["V_model_std"], dtype=np.float64).reshape(-1)[0])
            if not (
                math.isfinite(b_g)
                and math.isfinite(se_g)
                and se_g > 0.0
                and math.isfinite(df_g)
                and math.isfinite(p_g)
                and math.isfinite(vc_g)
                and math.isfinite(vm_g)
            ):
                continue

            testable_out[g] = True
            beta_out[g] = b_g
            se_out[g] = se_g
            t_stat_out[g] = t_g
            df_out[g] = df_g
            p_out[g] = p_g
            p_spa_out[g] = ps_g if math.isfinite(ps_g) else 1.0
            p_el_spa_out[g] = pe_g if math.isfinite(pe_g) else 1.0
            beta_w_std[g] = bw_g
            V_cr2_std[g] = vc_g
            V_model_std[g] = vm_g
            df_raw_arr[g] = df_g
            fs_g = math.sqrt(max(vc_g, 1e-18)) / max(se_g, 1e-30)
            feat_scale[g] = fs_g if (math.isfinite(fs_g) and fs_g > 0.0) else 1.0

            ev_g = rg.get("donor_evidence")
            if isinstance(ev_g, DonorEvidence) and orth_soa is not None and prec_soa is not None:
                o_col = np.asarray(ev_g.orth_scores, dtype=np.float64)[:, 0]
                p_col = np.asarray(ev_g.precision_d, dtype=np.float64)[:, 0]
                orth_soa[:, g] = o_col
                prec_soa[:, g] = p_col
                if e_h_std_meb is not None:
                    p_pos = np.maximum(p_col, 0.0)
                    p_sum = float(np.sum(p_pos))
                    if p_sum > 0.0:
                        d_h = p_pos / p_sum
                        e_orig = (o_col - d_h * float(np.sum(o_col))) / np.sqrt(np.maximum(1.0 - d_h, 1e-6))
                        e_h_std_meb[g, :, 0] = e_orig * feat_scale[g]

        # Apply cross-biomarker EB moderation when G > 1 & multiple testable biomarkers exist
        n_test = int(np.sum(testable_out))
        if eb_mode != "none" and n_test > 1 and eb_small_n_threshold > 0.0:
            med_df = float(np.median(df_raw_arr[testable_out]))
            if med_df < eb_small_n_threshold:
                V_post_std = V_cr2_std.copy()
                df_post = df_raw_arr.copy()
                if eb_mode == "matrix_eb":
                    nu_cap_meb = 20.0 if (H >= 3 and e_h_std_meb is not None) else 0.0
                    meb = matrix_eb_cr2(
                        V_cr2_std[:, None, None],
                        V_model_std[:, None, None],
                        df_raw_arr,
                        cluster_scores=e_h_std_meb,
                        eb_mask=testable_out,
                        n_clusters=H,
                        nu_cap=nu_cap_meb,
                        allow_downward=False,
                    )
                    V_post_std = np.where(
                        testable_out, np.asarray(meb["V_post"], dtype=np.float64)[:, 0, 0], 1e12
                    )
                    nu0_gene = np.asarray(meb["nu0_gene"], dtype=np.float64)
                    df_post = np.where(testable_out, np.maximum(df_raw_arr + nu0_gene, 1.0), 1.0)
                else:
                    ratio_sm = np.ones(G, dtype=np.float64)
                    ratio_sm[testable_out] = np.clip(
                        V_cr2_std[testable_out] / np.maximum(V_model_std[testable_out], 1e-18), 1e-4, 1e4
                    )
                    eb_fit = testable_out.copy()
                    if n_test > 20:
                        clean = testable_out & (ratio_sm > 1e-3) & (ratio_sm < 1e3)
                        if int(np.sum(clean)) >= 2:
                            eb_fit = clean
                    eb_d0, eb_prior_ratio, _ = _smyth_eb_parameters_pure(ratio_sm[eb_fit], df_raw_arr[eb_fit])
                    prior_df = min(eb_d0, 50.0)
                    if eb_mode == "two_sided":
                        w1 = df_raw_arr / (df_raw_arr + prior_df)
                        w2 = prior_df / (df_raw_arr + prior_df)
                        V_post_std = np.where(
                            testable_out, w1 * V_cr2_std + (w2 * eb_prior_ratio) * V_model_std, 1e12
                        )
                        df_post = np.where(testable_out, df_raw_arr + prior_df, 1.0)
                    else:
                        w_eb = np.minimum(df_raw_arr, prior_df)
                        V_cand = (
                            df_raw_arr * V_cr2_std + (w_eb * eb_prior_ratio) * V_model_std
                        ) / (df_raw_arr + w_eb)
                        V_post_std = np.where(testable_out, np.maximum(V_cr2_std, V_cand), 1e12)

                testable_out = (
                    testable_out
                    & np.isfinite(V_post_std)
                    & (V_post_std > 1e-12 * np.maximum(V_model_std, 1e-300))
                )
                t_idx = np.flatnonzero(testable_out)
                se_std = np.where(testable_out, np.sqrt(np.maximum(V_post_std, 1e-18)), np.nan)
                se_out = np.where(testable_out, se_std / feat_scale, np.nan)
                t_stat_out = np.where(testable_out, beta_w_std / np.maximum(se_std, 1e-12), 0.0)
                df_out = np.where(testable_out, df_post, 1.0)
                p_out = np.ones(G, dtype=np.float64)
                if t_idx.size > 0:
                    p_out[t_idx] = np.clip(
                        np.asarray(t_sf_two_sided(t_stat_out[t_idx], df_out[t_idx]), dtype=np.float64),
                        0.0,
                        1.0,
                    )
                    if orth_soa is not None and prec_soa is not None:
                        el_bk = "native" if ((cox_backend if endpoint == "cox" else fg_backend) != "python" and has_survival_native()) else "python"
                        el_res = el_spa_cr2(
                            orth_soa[:, t_idx],
                            precision_d=prec_soa[:, t_idx],
                            v_post=se_out[t_idx] * se_out[t_idx],
                            df_post=df_out[t_idx],
                            eb_mode="none",
                            backend=el_bk,
                            n_threads=n_threads,
                        )
                        p_el_spa_out[t_idx] = np.clip(
                            np.asarray(el_res["p_el_spa"], dtype=np.float64), 0.0, 1.0
                        )
                    else:
                        # Above evidence-storage cap, fall back consistently to moderated Student-t
                        p_el_spa_out[t_idx] = p_out[t_idx]
                if np.any(~testable_out):
                    beta_out[~testable_out] = 0.0
                    p_spa_out[~testable_out] = 1.0
                    p_el_spa_out[~testable_out] = 1.0

    # Mask ~testable biomarkers out of BH multiplicity m, keeping clean 1.0 for valid untestable rows
    p_bh_in = np.where(testable_out, p_out, np.nan)
    q_raw = bh_adjust(p_bh_in)
    q_out = np.where(testable_out, q_raw, np.where(valid_gene, 1.0, np.nan))

    p_el_bh_in = np.where(testable_out, p_el_spa_out, np.nan)
    q_el_raw = bh_adjust(p_el_bh_in)
    q_el_spa_out = np.where(testable_out, q_el_raw, np.where(valid_gene, 1.0, np.nan))

    if np.any(~valid_gene):
        for arr in (beta_out, se_out, t_stat_out, df_out, p_out, p_spa_out, p_el_spa_out):
            arr[~valid_gene] = np.nan

    donor_ev: DonorEvidence | None = None
    if return_donor_evidence and orth_soa is not None and prec_soa is not None:
        if np.any(~testable_out):
            orth_soa[:, ~testable_out] = 0.0
            prec_soa[:, ~testable_out] = 0.0
        w_tot = np.sum(prec_soa, axis=0)
        h_share = np.where(
            (w_tot[None, :] > 0.0) & (prec_soa > 0.0),
            prec_soa / np.where(w_tot[None, :] > 0.0, w_tot[None, :], 1.0),
            0.0,
        )
        beta_d = np.where(h_share > 1e-12, orth_soa / np.where(h_share > 1e-12, h_share, 1.0), np.nan)
        donor_ev = DonorEvidence(
            donor_ids=tuple(str(lv) for lv in cl_levels),
            orth_scores=orth_soa,
            feature_ids=fids,
            n_obs=n_h.astype(np.int64),
            beta_d=beta_d,
            precision_d=prec_soa,
            design_type="cr2",
            modality=f"survival_{endpoint}",
            metadata={"model": f"longitudinal_conditional_{cond_label}", "endpoint": endpoint},
        )

    return {
        "beta": beta_out,
        "se": se_out,
        "t_stat": t_stat_out,
        "df": df_out,
        "p": p_out,
        "q": q_out,
        "p_spa": p_spa_out,
        "p_el_spa": p_el_spa_out,
        "q_el_spa": q_el_spa_out,
        "testable": testable_out,
        "donor_evidence": donor_ev,
    }


def _compute_finegray_hc3_cov(
    X_s: np.ndarray,
    beta: np.ndarray,
    st_s: np.ndarray,
    fg_km: dict[str, Any],
    H_mat: np.ndarray,
    U_s: np.ndarray,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """Compute exact patient-level MacKinnon-White HC3 covariance for unclustered Cox / Fine-Gray.

    Uses the exact per-patient observed Fisher information blocks
        H_i = Lam_i * x_i x_i^T - x_i A_i^T - A_i x_i^T + B_i >= 0  (sum_i H_i == H_mat)
    and exact patient leverage matrices M_i = H^{-1/2} H_i H^{-1/2} (sum_i M_i == I_p),
    applying `(I_p - M_i)^{-1}` (eigenvalue-floored at 0.05) to whitened patient scores `H^{-1/2} u_i`.
    """
    N, p = X_s.shape
    M = int(fg_km["M"])
    if int(fg_km["S_G"]) != 1:
        raise ValueError(
            f"_compute_finegray_hc3_cov requires unstratified (S_G == 1) IPCW tables, got S_G={int(fg_km['S_G'])}."
        )
    if M == 0 or N <= p:
        nan_m = np.full((p, p), np.nan, dtype=np.float64)
        return False, nan_m, nan_m

    first_ev_idx = fg_km["first_ev_idx"]
    m_of_i = fg_km["m_of_i"]
    d_m = fg_km["d_m"]
    G_ev = fg_km["G_ev"]
    invG_i = fg_km["invG_i"]
    comp_s = fg_km["comp_by_stratum"][0]
    first0 = int(first_ev_idx[0])
    pos_g = bool(np.any(G_ev[0] > 0.0))
    active = (np.arange(N) >= first0) | ((st_s == 2) & pos_g)

    lp = X_s @ beta
    if np.any(active):
        lp_act = lp[active]
        lp_mid = 0.5 * (float(np.min(lp_act)) + float(np.max(lp_act)))
        lp_c = lp - lp_mid
    else:
        lp_c = lp
    eta = np.where(active, np.clip(lp_c, -30.0, 30.0), 0.0)
    w = np.where(active, np.exp(eta), 0.0)

    S0 = np.cumsum(w[::-1])[::-1][first_ev_idx]
    S1 = np.cumsum((X_s * w[:, None])[::-1], axis=0)[::-1][first_ev_idx]
    if comp_s.size > 0:
        wk = w[comp_s] * invG_i[comp_s]
        pos = np.searchsorted(comp_s, first_ev_idx, side="left")
        c0_cum = np.concatenate(([0.0], np.cumsum(wk)))
        c1_cum = np.vstack([np.zeros((1, p), dtype=np.float64), np.cumsum(wk[:, None] * X_s[comp_s], axis=0)])
        g0 = G_ev[0]
        S0 = S0 + g0 * c0_cum[pos]
        S1 = S1 + g0[:, None] * c1_cum[pos]

    S0_safe = np.maximum(S0, 1e-300)
    xbar = S1 / S0_safe[:, None]
    dH0 = d_m / S0_safe

    H0_pad = np.concatenate(([0.0], np.cumsum(dH0)))
    A0_pad = np.vstack([np.zeros((1, p), dtype=np.float64), np.cumsum(dH0[:, None] * xbar, axis=0)])
    xbar2 = xbar[:, :, None] * xbar[:, None, :]
    B0_pad = np.concatenate(
        [np.zeros((1, p, p), dtype=np.float64), np.cumsum(dH0[:, None, None] * xbar2, axis=0)],
        axis=0,
    )

    if comp_s.size > 0:
        gdh = G_ev[0] * dH0
        H_G = np.zeros(M + 1, dtype=np.float64)
        H_G[:M] = np.cumsum(gdh[::-1])[::-1]
        A_G = np.zeros((M + 1, p), dtype=np.float64)
        A_G[:M] = np.cumsum((xbar * gdh[:, None])[::-1], axis=0)[::-1]
        B_G = np.zeros((M + 1, p, p), dtype=np.float64)
        B_G[:M] = np.cumsum((xbar2 * gdh[:, None, None])[::-1], axis=0)[::-1]
        ig_all = np.where(st_s == 2, invG_i, 0.0)
        Lam_i = w * (H0_pad[m_of_i] + ig_all * H_G[m_of_i])
        A_i = w[:, None] * (A0_pad[m_of_i] + ig_all[:, None] * A_G[m_of_i])
        B_i = w[:, None, None] * (B0_pad[m_of_i] + ig_all[:, None, None] * B_G[m_of_i])
    else:
        Lam_i = w * H0_pad[m_of_i]
        A_i = w[:, None] * A0_pad[m_of_i]
        B_i = w[:, None, None] * B0_pad[m_of_i]

    H_sym = 0.5 * (H_mat + H_mat.T)
    if not np.all(np.isfinite(H_sym)):
        nan_m = np.full((p, p), np.nan, dtype=np.float64)
        return False, nan_m, nan_m
    eh, Uh = np.linalg.eigh(H_sym)
    if not (np.all(np.isfinite(eh)) and float(eh[-1]) > 1e-10 and float(eh[0]) > 1e-12 * float(eh[-1])):
        nan_m = np.full((p, p), np.nan, dtype=np.float64)
        return False, nan_m, nan_m
    H_ih = (Uh * (1.0 / np.sqrt(eh))[None, :]) @ Uh.T
    V_mod = (Uh * (1.0 / eh)[None, :]) @ Uh.T

    H_i = (
        Lam_i[:, None, None] * (X_s[:, :, None] * X_s[:, None, :])
        - X_s[:, :, None] * A_i[:, None, :]
        - A_i[:, :, None] * X_s[:, None, :]
        + B_i
    )
    M_i = np.einsum("ij,njk,kl->nil", H_ih, H_i, H_ih)
    M_i = 0.5 * (M_i + np.swapaxes(M_i, 1, 2))
    I_minus_M = np.eye(p, dtype=np.float64)[None, :, :] - M_i
    ev_im, U_im = np.linalg.eigh(I_minus_M)
    inv_ev = 1.0 / np.maximum(ev_im, 0.05)

    g_i = U_s @ H_ih
    g_hc3 = np.einsum("nij,nj,nkj,nk->ni", U_im, inv_ev, U_im, g_i)
    V_hc3 = H_ih @ (g_hc3.T @ g_hc3) @ H_ih
    V_hc3 = 0.5 * (V_hc3 + V_hc3.T)
    if not np.all(np.isfinite(V_hc3)):
        nan_m = np.full((p, p), np.nan, dtype=np.float64)
        return False, nan_m, nan_m
    return True, V_hc3, V_mod


def _fit_unclustered_fg_single_sorted(
    X_s: np.ndarray,
    st_s: np.ndarray,
    fg_km: dict[str, Any],
    *,
    use_native: bool,
) -> dict[str, Any]:
    """Run exact O(N) unclustered Cox / Fine-Gray Newton MLE on pre-sorted `(X_s, st_s, fg_km)`."""
    p = X_s.shape[1]
    b0 = np.zeros(p, dtype=np.float64)
    X_c = np.ascontiguousarray(X_s, dtype=np.float64)
    if use_native:
        return finegray_eval_single_native(
            X_c, b0, st_s, fg_km["cs_of_i"], fg_km["first_ev_idx"], fg_km["m_of_i"],
            fg_km["d_m"], fg_km["G_ev"], fg_km["invG_i"], fg_km["c_stratum_off"],
            fg_km["c_cnt"], fg_km["n_c_risk"], fg_km["comp_end_idx"], fg_km["m_after_u"],
            fg_km["r_risk_i"], fg_km["r_cens_i"],
            offset=None, fit_mle=True, max_iter=40, tol=1e-11, return_residuals=True,
        )
    return _finegray_eval_single_python(
        X_c, b0, st_s, fg_km,
        offset=None, fit_mle=True, max_iter=40, tol=1e-11, return_residuals=True,
    )


def _huber_winsorize_and_standardize_lod_safe(
    E: np.ndarray,
    c_huber: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """LOD-safe Huber Winsorization and standardization for unclustered longitudinal Stage 2.

    Matches `_huber_winsorize_and_standardize` on continuous biomarkers while preventing tiny
    assay-LOD-floor MAD collapse (`mad < 0.05 * max(iqr_s, q90_s)`) from clipping away the
    elevated subpopulation on semi-continuous clinical biomarkers.
    """
    G, N = E.shape
    med = np.median(E, axis=1, keepdims=True)
    dev = E - med
    abs_dev = np.abs(dev)
    row_ptp = np.ptp(E, axis=1)
    rel_eps = 1e-12 * np.maximum(row_ptp, 1e-300)
    n_nonmedian = np.sum(abs_dev > rel_eps[:, None], axis=1)

    if not math.isfinite(c_huber):
        X_clip = E.copy()
    else:
        mad_s = 1.482602218505602 * np.median(abs_dev, axis=1)
        q05, q25, q75, q95 = np.percentile(E, [5.0, 25.0, 75.0, 95.0], axis=1)
        iqr_s = (q75 - q25) / 1.3489795003921634
        q90_s = (q95 - q05) / 3.289707253902945
        ref_spread = np.maximum(np.maximum(iqr_s, q90_s), 0.0)
        scale = np.zeros(G, dtype=np.float64)
        for g in range(G):
            if row_ptp[g] <= 0.0:
                continue
            if mad_s[g] > rel_eps[g] and mad_s[g] >= 0.05 * ref_spread[g]:
                scale[g] = mad_s[g]
            elif iqr_s[g] > rel_eps[g] and iqr_s[g] >= 0.05 * max(q90_s[g], 0.0):
                scale[g] = iqr_s[g]
            elif q90_s[g] > rel_eps[g]:
                scale[g] = q90_s[g]
            else:
                nz_vals = abs_dev[g, abs_dev[g] > 1e-6 * row_ptp[g]]
                if nz_vals.size == 0:
                    nz_vals = abs_dev[g, abs_dev[g] > rel_eps[g]]
                scale[g] = 1.482602218505602 * float(np.median(nz_vals)) if nz_vals.size > 0 else 0.0
        cap = c_huber * scale[:, None]
        X_clip = np.where(scale[:, None] > 0.0, med + np.clip(dev, -cap, cap), E)

    X_c = X_clip - np.mean(X_clip, axis=1, keepdims=True)
    feat_scale = np.std(X_c, axis=1, ddof=1) if N > 1 else np.zeros(G, dtype=np.float64)
    has_var = feat_scale > 0.0
    X_std = np.zeros_like(X_c)
    if np.any(has_var):
        X_std[has_var] = X_c[has_var] / feat_scale[has_var, None]
    return X_std, feat_scale, n_nonmedian


def _fit_unclustered_finegray_hc3_batch(
    Y_s: np.ndarray,
    valid_mask: np.ndarray,
    st_s: np.ndarray,
    Q_z: np.ndarray,
    fg_km: dict[str, Any],
    *,
    fids: tuple[str, ...],
    c_huber: float,
    min_events: int,
    use_native: bool,
) -> dict[str, Any]:
    """Unclustered patient-level Huber-winsorized Fine-Gray (or Cox) HC3 batch inference."""
    G, N = Y_s.shape
    r_cov = Q_z.shape[1]
    n_prim = int(np.sum(st_s == 1))
    min_nonmed = max(3, min(10, int(0.02 * N)))

    log_hr = np.zeros(G, dtype=np.float64)
    se_comp = np.full(G, np.nan, dtype=np.float64)
    t_stat = np.zeros(G, dtype=np.float64)
    df_eff = np.ones(G, dtype=np.float64)
    p_comp = np.ones(G, dtype=np.float64)
    testable = np.zeros(G, dtype=bool)
    insuff = bool(n_prim < min_events or int(fg_km["M"]) == 0)

    if not insuff and G > 0:
        E_clean = np.where(valid_mask[:, None] & np.isfinite(Y_s), Y_s, 0.0)
        X_std, fscale, n_nonmed = _huber_winsorize_and_standardize_lod_safe(E_clean, c_huber)
        for g in range(G):
            if not bool(valid_mask[g]) or not np.all(np.isfinite(Y_s[g])):
                continue
            fs = float(fscale[g])
            if not (math.isfinite(fs) and fs > 0.0 and int(n_nonmed[g]) >= min_nonmed):
                continue
            xg = X_std[g]
            if r_cov > 0:
                # Check exact collinearity on BOTH raw Y_s[g] (catches biomarker duplicated in covariates
                # before Huber tail clipping) and winsorized xg
                y_raw_c = Y_s[g] - float(np.mean(Y_s[g]))
                sy_raw = float(np.max(np.abs(y_raw_c))) if y_raw_c.size > 0 else 0.0
                if not (math.isfinite(sy_raw) and sy_raw > 0.0):
                    continue
                y_raw_u = y_raw_c / sy_raw
                vy_raw = float(np.dot(y_raw_u, y_raw_u))
                y_raw_perp = y_raw_u - Q_z @ (Q_z.T @ y_raw_u)
                if float(np.dot(y_raw_perp, y_raw_perp)) <= 1e-3 * vy_raw:
                    continue
                x_c = xg - float(np.mean(xg))
                vx = float(np.dot(x_c, x_c))
                if not (math.isfinite(vx) and vx > 0.0):
                    continue
                x_perp = x_c - Q_z @ (Q_z.T @ x_c)
                if float(np.dot(x_perp, x_perp)) <= 1e-3 * vx:
                    continue
                X_g = np.column_stack([xg, Q_z])
            else:
                X_g = xg[:, None]
            p_dim = X_g.shape[1]
            if n_prim <= p_dim:
                continue
            core = _fit_unclustered_fg_single_sorted(X_g, st_s, fg_km, use_native=use_native)
            if not bool(core.get("converged", False)):
                continue
            beta_g = np.asarray(core["beta"], dtype=np.float64)
            H_g = np.asarray(core["hessian"], dtype=np.float64)
            U_g = np.asarray(core["u_naive"], dtype=np.float64) + np.asarray(core["psi_ipcw"], dtype=np.float64)
            if not (np.all(np.isfinite(beta_g)) and np.all(np.isfinite(H_g)) and np.all(np.isfinite(U_g))):
                continue
            ok_v, V_hc3, V_mod = _compute_finegray_hc3_cov(X_g, beta_g, st_s, fg_km, H_g, U_g)
            if not ok_v:
                continue
            v0 = float(V_hc3[0, 0])
            vm0 = float(V_mod[0, 0])
            if not (math.isfinite(v0) and v0 > 1e-12 * max(vm0, 1e-300)):
                continue
            se_std = math.sqrt(v0)
            b_std = float(beta_g[0])
            df_g = float(max(n_prim - p_dim, 1))
            t_g = b_std / se_std
            p_g = float(t_sf_two_sided(abs(t_g), df_g))
            if not (math.isfinite(t_g) and math.isfinite(p_g)):
                continue
            log_hr[g] = b_std / fs
            se_comp[g] = se_std / fs
            t_stat[g] = t_g
            df_eff[g] = df_g
            p_comp[g] = float(np.clip(p_g, 0.0, 1.0))
            testable[g] = True

    p_bh_in = np.where(testable, p_comp, np.nan)
    q_raw = bh_adjust(p_bh_in)
    q_comp = np.where(testable, q_raw, np.where(valid_mask, 1.0, np.nan))

    if np.any(~valid_mask):
        for arr in (log_hr, se_comp, t_stat, df_eff, p_comp, q_comp):
            arr[~valid_mask] = np.nan

    nan_g = np.full(G, np.nan, dtype=np.float64)
    return {
        "feature_ids": fids,
        "log_hr": log_hr,
        "se_comp": se_comp,
        "t_stat": t_stat,
        "df_eff": df_eff,
        "p_comp": p_comp,
        "q_comp": q_comp,
        "p_ph": p_comp.copy(),
        "q_ph": q_comp.copy(),
        "p_spa_ph": nan_g.copy(),
        "p_el_spa": nan_g.copy(),
        "q_el_spa": nan_g.copy(),
        "testable": testable,
        "frailty_tau2": 0.0,
        "insufficient_events": insuff,
        "donor_evidence": None,
    }


def _fit_longitudinal_conditional_unclustered_hc3(
    target_s: np.ndarray,
    cond_s: np.ndarray,
    valid_target: np.ndarray,
    slope_identifiable: np.ndarray,
    st_s: np.ndarray,
    Q_z: np.ndarray,
    fg_km: dict[str, Any],
    *,
    c_huber: float,
    min_events: int,
    use_native: bool,
    cond_label: str,
    res_level_fallback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit unclustered patient-level Huber/HC3 conditional models `time_post ~ target + cond + Z`."""
    G, N = target_s.shape
    r_cov = Q_z.shape[1]
    n_prim = int(np.sum(st_s == 1))
    min_nonmed = max(3, min(10, int(0.02 * N)))

    beta_out = np.zeros(G, dtype=np.float64)
    se_out = np.full(G, np.nan, dtype=np.float64)
    t_stat_out = np.zeros(G, dtype=np.float64)
    df_out = np.ones(G, dtype=np.float64)
    p_out = np.ones(G, dtype=np.float64)
    testable_out = np.zeros(G, dtype=bool)
    can_fit = (n_prim >= min_events) and (int(fg_km["M"]) > 0)

    if can_fit and G > 0:
        for g in range(G):
            if not bool(valid_target[g]):
                continue
            # Clean 1-df degradation when conditioning variable is unidentifiable
            if cond_label in ("level_given_slope", "slope_given_level") and not bool(slope_identifiable[g]) and res_level_fallback is not None:
                t_fb = bool(np.asarray(res_level_fallback["testable"], dtype=bool)[g])
                testable_out[g] = t_fb
                beta_out[g] = float(np.asarray(res_level_fallback["log_hr"], dtype=np.float64)[g])
                se_out[g] = float(np.asarray(res_level_fallback["se_comp"], dtype=np.float64)[g]) if t_fb else np.nan
                t_stat_out[g] = float(np.asarray(res_level_fallback["t_stat"], dtype=np.float64)[g])
                df_out[g] = float(np.asarray(res_level_fallback["df_eff"], dtype=np.float64)[g])
                p_out[g] = float(np.asarray(res_level_fallback["p_comp"], dtype=np.float64)[g])
                continue

            x = target_s[g]
            c = cond_s[g]
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(c))):
                continue
            x_c = x - float(np.mean(x))
            c_c = c - float(np.mean(c))
            sx = float(np.max(np.abs(x_c))) if x_c.size > 0 else 0.0
            sc = float(np.max(np.abs(c_c))) if c_c.size > 0 else 0.0
            if not (math.isfinite(sx) and sx > 0.0):
                continue
            x_u = x_c / sx
            vx_u = float(np.dot(x_u, x_u))
            if not (math.isfinite(vx_u) and vx_u > 0.0):
                continue

            c_std: np.ndarray | None = None
            if math.isfinite(sc) and sc > 0.0:
                c_u = c_c / sc
                vc_u = float(np.dot(c_u, c_u))
                cov_xc = float(np.dot(x_u, c_u))
                if (cov_xc * cov_xc) >= 0.999 * (vx_u * vc_u):
                    continue
                x_perp = x_u - Q_z @ (Q_z.T @ x_u) if r_cov > 0 else x_u.copy()
                c_perp = c_u - Q_z @ (Q_z.T @ c_u) if r_cov > 0 else c_u.copy()
                vcp = float(np.dot(c_perp, c_perp))
                if vcp > 1e-12 * vc_u:
                    x_perp = x_perp - (float(np.dot(x_perp, c_perp)) / vcp) * c_perp
                    c_perp_c = c_perp - float(np.mean(c_perp))
                    c_perp_sd = float(np.std(c_perp_c))
                    if math.isfinite(c_perp_sd) and c_perp_sd > 0.0:
                        c_std = c_perp_c / c_perp_sd
                if float(np.dot(x_perp, x_perp)) <= 1e-3 * vx_u:
                    continue
            else:
                if r_cov > 0:
                    x_perp = x_u - Q_z @ (Q_z.T @ x_u)
                    if float(np.dot(x_perp, x_perp)) <= 1e-3 * vx_u:
                        continue

            x_std_m, fs_m, nn_m = _huber_winsorize_and_standardize_lod_safe(x[None, :], c_huber)
            fs = float(fs_m[0])
            if not (math.isfinite(fs) and fs > 0.0 and int(nn_m[0]) >= min_nonmed):
                continue
            xg = x_std_m[0]
            cols = [xg]
            if c_std is not None:
                cols.append(c_std)
            if r_cov > 0:
                cols.append(Q_z)
            X_g = np.column_stack(cols)
            p_dim = X_g.shape[1]
            if n_prim <= p_dim:
                continue

            core = _fit_unclustered_fg_single_sorted(X_g, st_s, fg_km, use_native=use_native)
            if not bool(core.get("converged", False)):
                continue
            beta_g = np.asarray(core["beta"], dtype=np.float64)
            H_g = np.asarray(core["hessian"], dtype=np.float64)
            U_g = np.asarray(core["u_naive"], dtype=np.float64) + np.asarray(core["psi_ipcw"], dtype=np.float64)
            if not (np.all(np.isfinite(beta_g)) and np.all(np.isfinite(H_g)) and np.all(np.isfinite(U_g))):
                continue
            ok_v, V_hc3, V_mod = _compute_finegray_hc3_cov(X_g, beta_g, st_s, fg_km, H_g, U_g)
            if not ok_v:
                continue
            v0 = float(V_hc3[0, 0])
            vm0 = float(V_mod[0, 0])
            if not (math.isfinite(v0) and v0 > 1e-12 * max(vm0, 1e-300)):
                continue
            se_std = math.sqrt(v0)
            b_std = float(beta_g[0])
            df_g = float(max(n_prim - p_dim, 1))
            t_g = b_std / se_std
            p_g = float(t_sf_two_sided(abs(t_g), df_g))
            if not (math.isfinite(t_g) and math.isfinite(p_g)):
                continue
            beta_out[g] = b_std / fs
            se_out[g] = se_std / fs
            t_stat_out[g] = t_g
            df_out[g] = df_g
            p_out[g] = float(np.clip(p_g, 0.0, 1.0))
            testable_out[g] = True

    p_bh_in = np.where(testable_out, p_out, np.nan)
    q_raw = bh_adjust(p_bh_in)
    q_out = np.where(testable_out, q_raw, np.where(valid_target, 1.0, np.nan))

    if np.any(~valid_target):
        for arr in (beta_out, se_out, t_stat_out, df_out, p_out, q_out):
            arr[~valid_target] = np.nan

    nan_g = np.full(G, np.nan, dtype=np.float64)
    return {
        "beta": beta_out,
        "se": se_out,
        "t_stat": t_stat_out,
        "df": df_out,
        "p": p_out,
        "q": q_out,
        "p_spa": nan_g.copy(),
        "p_el_spa": nan_g.copy(),
        "q_el_spa": nan_g.copy(),
        "testable": testable_out,
        "donor_evidence": None,
    }


def _eval_longitudinal_joint_2df_unclustered_hc3(
    A_s: np.ndarray,
    G_s: np.ndarray,
    valid_2df: np.ndarray,
    st_s: np.ndarray,
    Q_z: np.ndarray,
    fg_km: dict[str, Any],
    *,
    c_huber: float,
    min_events: int,
    use_native: bool,
) -> dict[str, Any]:
    """Exact unclustered 2-df HC3 Wald F-test of `(alpha_blup, gamma_blup)` for Cox or Fine-Gray."""
    G, N = A_s.shape
    r_cov = Q_z.shape[1]
    n_prim = int(np.sum(st_s == 1))
    min_nonmed = max(3, min(10, int(0.02 * N)))

    ok_2df = np.zeros(G, dtype=bool)
    beta_2df = np.zeros((G, 2), dtype=np.float64)
    V_hc3_2df = np.full((G, 2, 2), np.nan, dtype=np.float64)
    f_stat_2 = np.zeros(G, dtype=np.float64)
    df2_2 = np.ones(G, dtype=np.float64)
    p_2 = np.ones(G, dtype=np.float64)

    if n_prim < min_events or int(fg_km["M"]) == 0 or G == 0:
        return {
            "ok_2df": ok_2df,
            "beta_2df_std": beta_2df,
            "V_cr2_2df_std": V_hc3_2df,
            "V_post_2df_std": V_hc3_2df.copy(),
            "eta_raw": df2_2.copy(),
            "eta_post": df2_2.copy(),
            "f_stat_2df": f_stat_2,
            "df2_2df": df2_2,
            "p_2df": p_2,
        }

    A_clean = np.where(valid_2df[:, None] & np.isfinite(A_s), A_s, 0.0)
    G_clean = np.where(valid_2df[:, None] & np.isfinite(G_s), G_s, 0.0)
    Xa, fsa, nna = _huber_winsorize_and_standardize_lod_safe(A_clean, c_huber)
    Xg, fsg, nng = _huber_winsorize_and_standardize_lod_safe(G_clean, c_huber)

    p_dim = 2 + r_cov
    if n_prim > p_dim:
        df2_val = float(max(n_prim - p_dim, 1))
        for g in range(G):
            if not bool(valid_2df[g]):
                continue
            if not (fsa[g] > 0.0 and fsg[g] > 0.0 and nna[g] >= min_nonmed and nng[g] >= min_nonmed):
                continue
            # Pre-Huber raw collinearity guard against Q_z and between (A_s[g], G_s[g])
            ra_c = A_s[g] - float(np.mean(A_s[g]))
            rg_c = G_s[g] - float(np.mean(G_s[g]))
            sra = float(np.max(np.abs(ra_c))) if ra_c.size > 0 else 0.0
            srg = float(np.max(np.abs(rg_c))) if rg_c.size > 0 else 0.0
            if not (math.isfinite(sra) and sra > 0.0 and math.isfinite(srg) and srg > 0.0):
                continue
            ra_u = ra_c / sra
            rg_u = rg_c / srg
            vra = float(np.dot(ra_u, ra_u))
            vrg = float(np.dot(rg_u, rg_u))
            ra_p = ra_u - Q_z @ (Q_z.T @ ra_u) if r_cov > 0 else ra_u
            rg_p = rg_u - Q_z @ (Q_z.T @ rg_u) if r_cov > 0 else rg_u
            vrap = float(np.dot(ra_p, ra_p))
            vrgp = float(np.dot(rg_p, rg_p))
            if vrap <= 1e-3 * vra or vrgp <= 1e-3 * vrg:
                continue
            cov_raw = float(np.dot(ra_p, rg_p))
            if (cov_raw * cov_raw) >= 0.999 * (vrap * vrgp):
                continue

            xa = Xa[g]
            xg = Xg[g]
            xa_c = xa - float(np.mean(xa))
            xg_c = xg - float(np.mean(xg))
            va = float(np.dot(xa_c, xa_c))
            vg = float(np.dot(xg_c, xg_c))
            if not (va > 0.0 and vg > 0.0):
                continue
            if r_cov > 0:
                xa_p = xa_c - Q_z @ (Q_z.T @ xa_c)
                xg_p = xg_c - Q_z @ (Q_z.T @ xg_c)
            else:
                xa_p = xa_c
                xg_p = xg_c
            vap = float(np.dot(xa_p, xa_p))
            vgp = float(np.dot(xg_p, xg_p))
            if vap <= 1e-3 * va or vgp <= 1e-3 * vg:
                continue
            cov_ag = float(np.dot(xa_p, xg_p))
            if (cov_ag * cov_ag) >= 0.999 * (vap * vgp):
                continue

            X_g = np.column_stack([xa, xg, Q_z]) if r_cov > 0 else np.column_stack([xa, xg])
            core = _fit_unclustered_fg_single_sorted(X_g, st_s, fg_km, use_native=use_native)
            if not bool(core.get("converged", False)):
                continue
            beta_g = np.asarray(core["beta"], dtype=np.float64)
            H_g = np.asarray(core["hessian"], dtype=np.float64)
            U_g = np.asarray(core["u_naive"], dtype=np.float64) + np.asarray(core["psi_ipcw"], dtype=np.float64)
            if not (np.all(np.isfinite(beta_g)) and np.all(np.isfinite(H_g)) and np.all(np.isfinite(U_g))):
                continue
            ok_v, V_hc3, V_mod = _compute_finegray_hc3_cov(X_g, beta_g, st_s, fg_km, H_g, U_g)
            if not ok_v:
                continue
            V22 = 0.5 * (V_hc3[:2, :2] + V_hc3[:2, :2].T)
            Vm22 = V_mod[:2, :2]
            ev2, U2 = np.linalg.eigh(V22)
            vm_tr = float(Vm22[0, 0] + Vm22[1, 1])
            if not (np.all(np.isfinite(ev2)) and float(ev2[1]) > 0.0 and float(ev2[0]) > 1e-12 * max(float(ev2[1]), vm_tr)):
                continue
            b2 = beta_g[:2]
            V22_inv = (U2 * (1.0 / ev2)[None, :]) @ U2.T
            quad = float(b2 @ V22_inv @ b2)
            f_val = 0.5 * max(quad, 0.0)
            p_val = float(f_sf(f_val, 2.0, df2_val))
            if not (math.isfinite(f_val) and math.isfinite(p_val)):
                continue
            ok_2df[g] = True
            beta_2df[g] = b2
            V_hc3_2df[g] = V22
            f_stat_2[g] = f_val
            df2_2[g] = df2_val
            p_2[g] = float(np.clip(p_val, 0.0, 1.0))

    return {
        "ok_2df": ok_2df,
        "beta_2df_std": beta_2df,
        "V_cr2_2df_std": V_hc3_2df,
        "V_post_2df_std": V_hc3_2df.copy(),
        "eta_raw": df2_2.copy(),
        "eta_post": df2_2.copy(),
        "f_stat_2df": f_stat_2,
        "df2_2df": df2_2,
        "p_2df": p_2,
    }


def run_longitudinal_survival_cr2(
    patient_ids: Any,
    obs_times: Any,
    obs_values: Any,
    surv_patient_ids: Any,
    time: Any,
    status: Any,
    hospitals: Any | None = None,
    covariates: np.ndarray | None = None,
    landmark_time: float = 0.0,
    *,
    clusters: Any | None = None,
    endpoint: str = "cox",
    feature_ids: Any | None = None,
    min_obs_per_patient: int = 1,
    lme_robust: str | bool = False,
    lme_df: float = 4.0,
    primary_event: int = 1,
    competing_event: int = 2,
    ipcw_stratify: bool = False,
    max_ipcw_weight: float = 50.0,
    c_huber: float = 1.8,
    gamma_scale: float = 0.0,
    eb_small_n_threshold: float = 30.0,
    eb_mode: str = "matrix_eb",
    tau2_fixed: float | None = None,
    tau2_max: float = 4.0,
    decompose_covariates: bool = True,
    polish: bool | str = "all",
    min_events: int = 10,
    return_donor_evidence: bool = True,
    backend: str = "auto",
    n_threads: int = 0,
) -> dict[str, object]:
    """QuickMAFFS Causal Two-Stage Longitudinal-Survival Bridge with Strict Zero-Immortal-Time Landmarking.

    Implements Spec 08.3 Part 2 + v1.0.0 longitudinal hardening:
      1. Strictly excludes all patients with `time <= landmark_time` AND all biomarker
         measurements with `obs_times > landmark_time`, shifting remaining survival times
         to `time_post = time - landmark_time > 0` (guaranteeing zero immortal-time bias).
         Patient identifiers are canonicalized so integral floats (`1.0`), ints (`1`),
         and strings (`'1'`) match cleanly, and zero patient-ID overlap raises `ValueError`.
      2. Fits label-blind empirical-Bayes shrunk per-patient linear trajectory models
         `y_{ik} = alpha_i + gamma_i * (t_{ik} - landmark_time) + eps_{ik}` via closed-form
         2x2 LME-EM (`lme_robust=False/'gaussian'` default, or `True/'student_t'` exact
         observation-level Student-t scale-mixture VB-EM with `lme_df` degrees of freedom)
         with exact time-invariant and floor-collapsed slope guards (`slope_identifiable`).
      3. Supports both multi-site hospital-clustered inference (`hospitals`/`clusters` with
         multi-patient clusters -> Mundlak Laplace frailty + HTZ CR2 + Matrix-EB + EL-SPA)
         AND unclustered single-centre cohorts (`hospitals=None` / `clusters=None`, or all
         size-1 clusters with a `UserWarning` -> patient-level Huber/HC3 Cox or Fine-Gray
         for marginal, conditional `slope | level`, `level | slope`, and 2-df joint Wald F).
    """
    if endpoint not in ("cox", "finegray"):
        raise ValueError(f"endpoint must be 'cox' or 'finegray', got {endpoint!r}.")
    if isinstance(landmark_time, (bool, np.bool_)) or not math.isfinite(float(landmark_time)) or float(landmark_time) < 0.0:
        raise ValueError(f"landmark_time must be a finite float >= 0.0, got {landmark_time!r}.")
    t_L = float(landmark_time)
    if (
        isinstance(min_obs_per_patient, (bool, np.bool_))
        or not isinstance(min_obs_per_patient, (int, np.integer))
        or int(min_obs_per_patient) < 1
    ):
        raise ValueError(f"min_obs_per_patient must be an integer >= 1, got {min_obs_per_patient!r}.")
    min_obs_i = int(min_obs_per_patient)
    lme_mode = _normalize_lme_robust(lme_robust)
    lme_df_val = _validate_lme_df(lme_df)
    if backend not in ("auto", "native", "python"):
        raise ValueError(f"backend must be 'auto', 'native', or 'python', got {backend!r}.")
    if isinstance(max_ipcw_weight, (bool, np.bool_)) or np.isnan(float(max_ipcw_weight)) or float(max_ipcw_weight) < 1.0:
        raise ValueError(f"max_ipcw_weight must be >= 1.0 (or +inf), got {max_ipcw_weight!r}.")
    if isinstance(c_huber, (bool, np.bool_)) or np.isnan(float(c_huber)) or float(c_huber) <= 0.0:
        raise ValueError(f"c_huber must be > 0 (or +inf), got {c_huber!r}.")
    if isinstance(min_events, (bool, np.bool_)) or not isinstance(min_events, (int, np.integer)) or int(min_events) < 1:
        raise ValueError(f"min_events must be an integer >= 1, got {min_events!r}.")
    min_events = int(min_events)

    # Resolve optional hospitals / clusters alias
    if hospitals is not None and clusters is not None:
        h_chk = np.asarray(hospitals, dtype=object).reshape(-1)
        c_chk = np.asarray(clusters, dtype=object).reshape(-1)
        if h_chk.shape != c_chk.shape or any(str(a) != str(b) for a, b in zip(h_chk.tolist(), c_chk.tolist())):
            raise ValueError(
                "Both 'hospitals' and 'clusters' were provided with different values; pass only one."
            )
    hosp_in = hospitals if hospitals is not None else clusters

    # Validate longitudinal inputs
    p_obs_raw = np.asarray(patient_ids, dtype=object).reshape(-1)
    t_obs_in = np.asarray(obs_times, dtype=np.float64).reshape(-1)
    M_obs = t_obs_in.size
    if p_obs_raw.shape != (M_obs,):
        raise ValueError(f"patient_ids length ({p_obs_raw.shape[0]}) must match obs_times length ({M_obs}).")
    if M_obs > 0 and not np.all(np.isfinite(t_obs_in)):
        raise ValueError("obs_times must contain only finite values.")

    Y_obs_in = np.asarray(obs_values, dtype=np.float64)
    if Y_obs_in.ndim == 1:
        if Y_obs_in.shape[0] != M_obs:
            raise ValueError(f"1-D obs_values length ({Y_obs_in.shape[0]}) must match obs_times length ({M_obs}).")
        Y_obs_2d = Y_obs_in[None, :]
    elif Y_obs_in.ndim == 2:
        if Y_obs_in.shape[1] != M_obs:
            raise ValueError(
                f"2-D obs_values must have shape (G, M_obs) with M_obs={M_obs}, got {Y_obs_in.shape}."
            )
        Y_obs_2d = Y_obs_in
    else:
        raise ValueError(f"obs_values must be 1-D or 2-D, got shape {Y_obs_in.shape}.")
    G = Y_obs_2d.shape[0]

    if feature_ids is not None:
        fids = tuple(str(x) for x in feature_ids)
        if len(fids) != G:
            raise ValueError(f"len(feature_ids) ({len(fids)}) must match G={G}.")
    else:
        fids = tuple(f"biomarker_{g}" for g in range(G))

    # Validate survival inputs (canonicalize numeric patient IDs for C-08)
    p_surv_raw = np.asarray(surv_patient_ids, dtype=object).reshape(-1)
    N_surv = p_surv_raw.size
    surv_keys = [_canonicalize_patient_id(x, "surv_patient_ids") for x in p_surv_raw.tolist()]
    if len(set(surv_keys)) != N_surv:
        raise ValueError("surv_patient_ids must contain unique patient identifiers.")
    t_surv = np.asarray(time, dtype=np.float64).reshape(-1)
    if t_surv.shape != (N_surv,) or not np.all(np.isfinite(t_surv)) or np.any(t_surv < 0.0):
        raise ValueError(f"time must be finite, non-negative, and length N_surv={N_surv}.")
    hosp_raw: np.ndarray | None
    if hosp_in is not None:
        hosp_raw = np.asarray(hosp_in, dtype=object).reshape(-1)
        if hosp_raw.shape != (N_surv,):
            raise ValueError(f"hospitals length ({hosp_raw.shape[0]}) must match N_surv={N_surv}.")
    else:
        hosp_raw = None
        if endpoint == "finegray" and ipcw_stratify:
            raise ValueError("ipcw_stratify=True requires multi-patient hospitals/clusters.")
    if covariates is not None:
        Z_surv = np.asarray(covariates, dtype=np.float64)
        if Z_surv.ndim == 1:
            Z_surv = Z_surv.reshape(-1, 1)
        elif Z_surv.ndim != 2:
            raise ValueError(f"covariates must be 1-D or 2-D, got shape {Z_surv.shape}.")
        if Z_surv.shape[0] != N_surv or not np.all(np.isfinite(Z_surv)):
            raise ValueError(f"covariates must be finite with N_surv={N_surv} rows.")
    else:
        Z_surv = None

    if endpoint == "cox":
        st_raw = np.asarray(status).reshape(-1)
        if st_raw.shape != (N_surv,):
            raise ValueError(f"status length ({st_raw.shape[0]}) must match N_surv={N_surv}.")
        if st_raw.dtype == np.bool_:
            st_surv = st_raw.astype(np.int64)
        else:
            st_f = np.asarray(st_raw, dtype=np.float64)
            if not np.all(np.isfinite(st_f)) or not np.all((st_f == 0.0) | (st_f == 1.0)):
                raise ValueError("For endpoint='cox', status must be binary {0, 1} or boolean.")
            st_surv = st_f.astype(np.int64)
    else:
        st_surv = _normalize_competing_status(
            status, N_surv, primary_event=primary_event, competing_event=competing_event
        )

    # STRICT ZERO-IMMORTAL-TIME FILTER
    alive_at_landmark = t_surv > t_L
    n_excluded_pre_landmark = int(np.sum(~alive_at_landmark))
    n_obs_excluded_post = int(np.sum(t_obs_in > t_L))

    alive_surv_idx = np.flatnonzero(alive_at_landmark)
    alive_key_to_loc = {surv_keys[int(i)]: loc for loc, i in enumerate(alive_surv_idx)}

    obs_has_any_finite = np.any(np.isfinite(Y_obs_2d), axis=0) if G > 0 else np.zeros(M_obs, dtype=bool)
    obs_pre_mask = (t_obs_in <= t_L) & obs_has_any_finite
    obs_keys = [_canonicalize_patient_id(x, "patient_ids") for x in p_obs_raw.tolist()]
    if N_surv > 0 and M_obs > 0 and len(set(obs_keys) & set(surv_keys)) == 0:
        raise ValueError(
            f"Zero patient IDs overlap between patient_ids ({len(set(obs_keys))} unique) "
            f"and surv_patient_ids ({N_surv} unique). Check patient ID formatting/dtypes "
            f"(sample obs IDs={obs_keys[:3]!r}, surv IDs={surv_keys[:3]!r})."
        )
    obs_alive_loc = np.full(M_obs, -1, dtype=np.int64)
    for k in np.flatnonzero(obs_pre_mask):
        loc = alive_key_to_loc.get(obs_keys[int(k)], -1)
        if loc >= 0:
            obs_alive_loc[int(k)] = loc
    keep_obs_mask = obs_alive_loc >= 0

    n_obs_alive = (
        np.bincount(obs_alive_loc[keep_obs_mask], minlength=alive_surv_idx.size).astype(np.int64)
        if alive_surv_idx.size > 0
        else np.zeros(0, dtype=np.int64)
    )
    keep_alive_pat = n_obs_alive >= min_obs_i
    n_excluded_no_obs = int(np.sum(~keep_alive_pat))

    final_surv_idx = alive_surv_idx[keep_alive_pat]
    N_L = int(final_surv_idx.size)
    if alive_surv_idx.size > 0 and N_L == 0:
        raise ValueError(
            f"Zero landmarked patients matched pre-landmark observations "
            f"(n_alive_at_landmark={alive_surv_idx.size}, landmark_time={t_L}, "
            f"min_obs_per_patient={min_obs_i}, n_obs_pre_landmark={int(np.sum(obs_pre_mask))}). "
            f"Check patient ID alignment, landmark_time, and obs_times."
        )
    landmark_pids = tuple(surv_keys[int(i)] for i in final_surv_idx)

    # Remap observations to final landmark patient indices 0..N_L-1 (guarded for empty risk set)
    if alive_surv_idx.size > 0 and N_L > 0:
        alive_to_final = np.full(alive_surv_idx.size, -1, dtype=np.int64)
        alive_to_final[keep_alive_pat] = np.arange(N_L, dtype=np.int64)
        p_idx_final_all = np.full(M_obs, -1, dtype=np.int64)
        p_idx_final_all[keep_obs_mask] = alive_to_final[obs_alive_loc[keep_obs_mask]]
        used_obs_mask = p_idx_final_all >= 0
    else:
        p_idx_final_all = np.full(M_obs, -1, dtype=np.int64)
        used_obs_mask = np.zeros(M_obs, dtype=bool)
    p_idx_used = p_idx_final_all[used_obs_mask]
    t_obs_used = t_obs_in[used_obs_mask]
    Y_obs_used = Y_obs_2d[:, used_obs_mask]
    n_obs_used = int(t_obs_used.size)

    # Hard invariant assertions guaranteeing zero immortal-time leakage
    if n_obs_used > 0 and float(np.max(t_obs_used)) > t_L:
        raise RuntimeError("Internal invariant violation: post-landmark observation leaked.")
    time_post = t_surv[final_surv_idx] - t_L
    if N_L > 0 and float(np.min(time_post)) <= 0.0:
        raise RuntimeError("Internal invariant violation: pre-landmark survival time leaked.")

    st_post = st_surv[final_surv_idx]
    hosp_post: np.ndarray | None = hosp_raw[final_surv_idx] if hosp_raw is not None else None
    Z_post = Z_surv[final_surv_idx] if Z_surv is not None else None
    n_obs_per_pat = (
        np.bincount(p_idx_used, minlength=N_L).astype(np.int64) if N_L > 0 else np.zeros(0, dtype=np.int64)
    )

    # Determine clustered vs unclustered regime cleanly (Item 3)
    is_clustered = hosp_post is not None
    cl_levels_p: list[Any] = []
    cl_codes_p: np.ndarray | None = None
    H_p = 0
    n_multi_p = 0
    if hosp_post is not None and N_L >= 2:
        cl_levels_p, cl_codes_p = factor_ids(hosp_post, "hospitals")
        H_p = len(cl_levels_p)
        n_multi_p = int(np.sum(np.bincount(cl_codes_p, minlength=H_p) >= 2))
        if n_multi_p == 0:
            if endpoint == "finegray" and ipcw_stratify:
                raise ValueError(
                    "ipcw_stratify=True requires multi-patient hospitals/clusters (all clusters have size 1)."
                )
            warnings.warn(
                "All clusters have size 1; running unclustered patient-level Huber/HC3 "
                "survival inference instead of Mundlak hospital frailty.",
                UserWarning,
                stacklevel=2,
            )
            is_clustered = False
            hosp_post = None

    inference_mode = "clustered_cr2" if is_clustered else "unclustered_hc3"

    # Neutralized return if too few post-landmark patients or (when clustered) < 2 hospitals remain
    if N_L < 2 or G == 0 or (is_clustered and H_p < 2):
        n_pat_obs_early = np.zeros(G, dtype=np.int64)
        if G > 0 and N_L > 0 and p_idx_used.size > 0:
            for g_e in range(G):
                fin_e = np.isfinite(Y_obs_used[g_e])
                if np.any(fin_e):
                    n_pat_obs_early[g_e] = int(np.unique(p_idx_used[fin_e]).size)
        z_g = np.zeros(G, dtype=np.float64)
        o_g = np.ones(G, dtype=np.float64)
        s_g = np.full(G, np.nan, dtype=np.float64)
        n_g = np.full(G, np.nan, dtype=np.float64)
        f_g = np.zeros(G, dtype=bool)
        el_g = o_g.copy() if is_clustered else n_g.copy()
        return {
            "endpoint": endpoint,
            "landmark_time": t_L,
            "feature_ids": fids,
            "clustered": is_clustered,
            "inference_mode": inference_mode,
            "lme_robust": lme_mode,
            "lme_df": lme_df_val,
            "lme_mode": tuple(lme_mode for _ in range(G)),
            "lme_converged": f_g.copy(),
            "lme_n_iter": np.zeros(G, dtype=np.int64),
            "lme_final_diff": n_g.copy(),
            "lme_final_elbo": n_g.copy(),
            "log_hr_level": z_g.copy(),
            "se_level": s_g.copy(),
            "t_stat_level": z_g.copy(),
            "df_level": o_g.copy(),
            "p_level": o_g.copy(),
            "q_level": o_g.copy(),
            "p_spa_level": el_g.copy(),
            "p_el_spa_level": el_g.copy(),
            "q_el_spa_level": el_g.copy(),
            "testable_level": f_g.copy(),
            "log_hr_slope": n_g.copy(),
            "se_slope": n_g.copy(),
            "t_stat_slope": n_g.copy(),
            "df_slope": n_g.copy(),
            "p_slope": n_g.copy(),
            "q_slope": n_g.copy(),
            "p_spa_slope": n_g.copy(),
            "p_el_spa_slope": n_g.copy(),
            "q_el_spa_slope": n_g.copy(),
            "testable_slope": f_g.copy(),
            "beta_slope_given_level": n_g.copy(),
            "log_hr_slope_given_level": n_g.copy(),
            "se_slope_given_level": n_g.copy(),
            "t_stat_slope_given_level": n_g.copy(),
            "df_slope_given_level": n_g.copy(),
            "p_slope_given_level": n_g.copy(),
            "q_slope_given_level": n_g.copy(),
            "p_spa_slope_given_level": n_g.copy(),
            "p_el_spa_slope_given_level": n_g.copy(),
            "q_el_spa_slope_given_level": n_g.copy(),
            "testable_slope_given_level": f_g.copy(),
            "beta_level_given_slope": z_g.copy(),
            "log_hr_level_given_slope": z_g.copy(),
            "se_level_given_slope": s_g.copy(),
            "t_stat_level_given_slope": z_g.copy(),
            "df_level_given_slope": o_g.copy(),
            "p_level_given_slope": o_g.copy(),
            "q_level_given_slope": o_g.copy(),
            "p_spa_level_given_slope": el_g.copy(),
            "p_el_spa_level_given_slope": el_g.copy(),
            "q_el_spa_level_given_slope": el_g.copy(),
            "testable_level_given_slope": f_g.copy(),
            "f_stat_joint": z_g.copy(),
            "df1_joint": o_g.copy(),
            "df2_joint": o_g.copy(),
            "eta_raw_joint": o_g.copy(),
            "eta_post_joint": o_g.copy(),
            "p_joint": o_g.copy(),
            "q_joint": o_g.copy(),
            "joint_2df_active": f_g.copy(),
            "beta_joint_std": np.zeros((G, 2), dtype=np.float64),
            "V_cr2_joint_std": np.full((G, 2, 2), np.nan, dtype=np.float64),
            "V_post_joint_std": np.full((G, 2, 2), np.nan, dtype=np.float64),
            "testable_joint": f_g.copy(),
            "p_comp": o_g.copy(),
            "q_comp": o_g.copy(),
            "testable": f_g.copy(),
            "frailty_tau2": 0.0,
            "alpha_blup": np.zeros((G, N_L), dtype=np.float64),
            "gamma_blup": np.zeros((G, N_L), dtype=np.float64),
            "posterior_var": np.zeros((G, N_L, 2, 2), dtype=np.float64),
            "prior_mean": np.zeros((G, 2), dtype=np.float64),
            "prior_cov": np.zeros((G, 2, 2), dtype=np.float64),
            "resid_var": z_g.copy(),
            "attenuation_level": z_g.copy(),
            "attenuation_slope": z_g.copy(),
            "reliability_identifiable": f_g.copy(),
            "level_identifiable": f_g.copy(),
            "slope_identifiable": f_g.copy(),
            "n_patients_observed": n_pat_obs_early,
            "n_obs_per_patient": n_obs_per_pat,
            "landmark_patient_ids": landmark_pids,
            "n_patients_total": int(N_surv),
            "n_patients_landmark": int(N_L),
            "n_patients_excluded_pre_landmark": int(n_excluded_pre_landmark),
            "n_patients_excluded_no_obs": int(n_excluded_no_obs),
            "n_obs_total": int(M_obs),
            "n_obs_used": int(n_obs_used),
            "n_obs_excluded_post_landmark": int(n_obs_excluded_post),
            "immortal_time_obs_leaked": 0,
            "insufficient_events": True,
            "level_result": None,
            "slope_result": None,
            "donor_evidence": None,
            "donor_evidence_level": None,
            "donor_evidence_slope": None,
            "donor_evidence_slope_given_level": None,
            "donor_evidence_level_given_slope": None,
        }

    # Stage 1: Label-blind empirical-Bayes BLUP trajectory estimation on pre-landmark measurements
    dt_used = t_obs_used - t_L  # <= 0.0
    blup = _fit_longitudinal_blup_trajectories(
        p_idx_used,
        dt_used,
        Y_obs_used,
        N_L,
        lme_robust=lme_mode,
        lme_df=lme_df_val,
    )
    A_blup = blup["alpha_blup"]
    G_blup = blup["gamma_blup"]
    valid_gene = blup["valid_gene"]
    n_pat_obs_g = blup["n_patients_observed"]
    level_identifiable = blup["level_identifiable"]
    slope_identifiable = blup["slope_identifiable"]
    sparse_obs_mask = valid_gene & (n_pat_obs_g < int(math.ceil(0.80 * float(N_L))))
    if np.any(sparse_obs_mask):
        sp_idx = np.flatnonzero(sparse_obs_mask)
        sp_names = [fids[int(i)] for i in sp_idx[:5]]
        min_frac = float(np.min(n_pat_obs_g[sp_idx])) / max(float(N_L), 1.0)
        warnings.warn(
            f"run_longitudinal_survival_cr2: {sp_idx.size} feature(s) ({sp_names}) have pre-landmark "
            f"observations in <80% of landmarked patients (min observed={100.0 * min_frac:.1f}%, "
            f"N_L={N_L}). Untested patients are shrunk to the population prior mean, which can cause "
            f"informed-presence bias or sign flips on asynchronous EHR labs; fit sparse biomarkers "
            f"separately on their observed patient subsets.",
            UserWarning,
            stacklevel=2,
        )
    valid_level = valid_gene & level_identifiable
    valid_slope = valid_gene & slope_identifiable
    valid_both = valid_level & valid_slope
    A_for_stage2 = np.where(valid_level[:, None], A_blup, np.nan)
    G_for_stage2 = np.where(valid_slope[:, None], G_blup, np.nan)

    n_prim_post = int(np.sum(st_post == 1))

    if is_clustered:
        assert hosp_post is not None and cl_codes_p is not None
        # Stage 2 (Clustered): Dispatch level and slope to Mundlak frailty Cox PH or Fine-Gray CR2
        cox_backend = ("native" if has_survival_native() else "python") if backend == "auto" else backend
        if endpoint == "cox":
            res_level = run_survival_mundlak_frailty_cr2(
                A_for_stage2, time_post, st_post,
                clusters=hosp_post, covariates=Z_post, feature_ids=fids,
                is_counts=False, c_huber=c_huber, gamma_scale=gamma_scale,
                eb_small_n_threshold=eb_small_n_threshold, eb_mode=eb_mode,
                crossing_hazards=False, tau2_fixed=tau2_fixed, tau2_max=tau2_max,
                decompose_covariates=decompose_covariates, polish=polish,
                min_events=min_events, return_donor_evidence=return_donor_evidence,
                backend=cox_backend, n_threads=n_threads,
            )
            res_slope = run_survival_mundlak_frailty_cr2(
                G_for_stage2, time_post, st_post,
                clusters=hosp_post, covariates=Z_post, feature_ids=fids,
                is_counts=False, c_huber=c_huber, gamma_scale=gamma_scale,
                eb_small_n_threshold=eb_small_n_threshold, eb_mode=eb_mode,
                crossing_hazards=False, tau2_fixed=tau2_fixed, tau2_max=tau2_max,
                decompose_covariates=decompose_covariates, polish=polish,
                min_events=min_events, return_donor_evidence=return_donor_evidence,
                backend=cox_backend, n_threads=n_threads,
            )
        else:
            res_level = run_survival_finegray_cr2(
                A_for_stage2, time_post, st_post, hosp_post, covariates=Z_post,
                feature_ids=fids, is_counts=False, primary_event=1, competing_event=2,
                ipcw_stratify=ipcw_stratify, max_ipcw_weight=max_ipcw_weight,
                c_huber=c_huber, gamma_scale=gamma_scale,
                eb_small_n_threshold=eb_small_n_threshold, eb_mode=eb_mode,
                tau2_fixed=tau2_fixed, tau2_max=tau2_max,
                decompose_covariates=decompose_covariates, polish=polish,
                min_events=min_events, return_donor_evidence=return_donor_evidence,
                backend=backend, n_threads=n_threads,
            )
            res_slope = run_survival_finegray_cr2(
                G_for_stage2, time_post, st_post, hosp_post, covariates=Z_post,
                feature_ids=fids, is_counts=False, primary_event=1, competing_event=2,
                ipcw_stratify=ipcw_stratify, max_ipcw_weight=max_ipcw_weight,
                c_huber=c_huber, gamma_scale=gamma_scale,
                eb_small_n_threshold=eb_small_n_threshold, eb_mode=eb_mode,
                tau2_fixed=tau2_fixed, tau2_max=tau2_max,
                decompose_covariates=decompose_covariates, polish=polish,
                min_events=min_events, return_donor_evidence=return_donor_evidence,
                backend=backend, n_threads=n_threads,
            )

        testable_lvl = np.asarray(res_level["testable"], dtype=bool)
        testable_slp = np.asarray(res_slope["testable"], dtype=bool)
        p_lvl = np.asarray(res_level["p_ph" if endpoint == "cox" else "p_comp"], dtype=np.float64)
        q_lvl = np.asarray(res_level["q_ph" if endpoint == "cox" else "q_comp"], dtype=np.float64)
        p_slp = np.asarray(res_slope["p_ph" if endpoint == "cox" else "p_comp"], dtype=np.float64)
        q_slp = np.asarray(res_slope["q_ph" if endpoint == "cox" else "q_comp"], dtype=np.float64)
        p_spa_lvl = np.asarray(res_level["p_spa_ph"], dtype=np.float64)
        p_el_lvl = np.asarray(res_level["p_el_spa"], dtype=np.float64)
        q_el_lvl = np.asarray(res_level["q_el_spa"], dtype=np.float64)
        p_spa_slp = np.asarray(res_slope["p_spa_ph"], dtype=np.float64)
        p_el_slp = np.asarray(res_slope["p_el_spa"], dtype=np.float64)
        q_el_slp = np.asarray(res_slope["q_el_spa"], dtype=np.float64)
        can_fit_cond = (n_prim_post >= min_events) and (n_multi_p >= 2)

        # Genuine conditional fits: slope | level and level | slope (2-col only where both are identifiable)
        cond_sgl = _fit_longitudinal_conditional_cr2(
            G_blup, A_blup, valid_both, time_post, st_post, hosp_post, Z_post,
            endpoint=endpoint, fids=fids,
            ipcw_stratify=ipcw_stratify, max_ipcw_weight=max_ipcw_weight,
            c_huber=c_huber, gamma_scale=gamma_scale,
            eb_small_n_threshold=eb_small_n_threshold, eb_mode=eb_mode,
            tau2_fixed=tau2_fixed, tau2_max=tau2_max,
            decompose_covariates=decompose_covariates, polish=polish,
            min_events=min_events, return_donor_evidence=return_donor_evidence,
            cox_backend=cox_backend, fg_backend=backend, n_threads=n_threads,
            can_fit_any=can_fit_cond, cond_label="slope_given_level",
        )
        degrade_sgl = valid_slope & (~valid_level)
        if np.any(degrade_sgl):
            log_hr_slp_arr = np.asarray(res_slope["log_hr"], dtype=np.float64)
            se_slp_arr = np.where(testable_slp, np.asarray(res_slope["se_comp"], dtype=np.float64), np.nan)
            t_slp_arr_c = np.asarray(res_slope["t_stat"], dtype=np.float64)
            df_slp_arr_c = np.asarray(res_slope["df_eff"], dtype=np.float64)
            cond_sgl["beta"][degrade_sgl] = log_hr_slp_arr[degrade_sgl]
            cond_sgl["se"][degrade_sgl] = se_slp_arr[degrade_sgl]
            cond_sgl["t_stat"][degrade_sgl] = t_slp_arr_c[degrade_sgl]
            cond_sgl["df"][degrade_sgl] = df_slp_arr_c[degrade_sgl]
            cond_sgl["p"][degrade_sgl] = p_slp[degrade_sgl]
            cond_sgl["p_spa"][degrade_sgl] = p_spa_slp[degrade_sgl]
            cond_sgl["p_el_spa"][degrade_sgl] = p_el_slp[degrade_sgl]
            cond_sgl["testable"][degrade_sgl] = testable_slp[degrade_sgl]
            t_sgl = cond_sgl["testable"]
            cond_sgl["q"] = np.where(t_sgl, bh_adjust(np.where(t_sgl, cond_sgl["p"], np.nan)), np.where(valid_slope, 1.0, np.nan))
            cond_sgl["q_el_spa"] = np.where(
                t_sgl, bh_adjust(np.where(t_sgl, cond_sgl["p_el_spa"], np.nan)), np.where(valid_slope, 1.0, np.nan)
            )
            ev_slp = res_slope.get("donor_evidence")
            ev_sgl = cond_sgl.get("donor_evidence")
            if isinstance(ev_slp, DonorEvidence) and isinstance(ev_sgl, DonorEvidence):
                orth_new = np.asarray(ev_sgl.orth_scores, dtype=np.float64).copy()
                prec_new = np.asarray(ev_sgl.precision_d, dtype=np.float64).copy()
                orth_slp = np.asarray(ev_slp.orth_scores, dtype=np.float64)
                prec_slp = np.asarray(ev_slp.precision_d, dtype=np.float64)
                orth_new[:, degrade_sgl] = orth_slp[:, degrade_sgl]
                prec_new[:, degrade_sgl] = prec_slp[:, degrade_sgl]
                w_tot = np.sum(prec_new, axis=0)
                h_share = np.where(
                    (w_tot[None, :] > 0.0) & (prec_new > 0.0),
                    prec_new / np.where(w_tot[None, :] > 0.0, w_tot[None, :], 1.0),
                    0.0,
                )
                beta_d_new = np.where(h_share > 1e-12, orth_new / np.where(h_share > 1e-12, h_share, 1.0), np.nan)
                cond_sgl["donor_evidence"] = DonorEvidence(
                    donor_ids=ev_sgl.donor_ids,
                    orth_scores=orth_new,
                    feature_ids=ev_sgl.feature_ids,
                    n_obs=ev_sgl.n_obs,
                    beta_d=beta_d_new,
                    precision_d=prec_new,
                    design_type=ev_sgl.design_type,
                    modality=ev_sgl.modality,
                    metadata=dict(ev_sgl.metadata),
                )
        # For level | slope, fit 2-column conditional only where both are identifiable;
        # cleanly degrade valid_level & ~valid_slope features to 1-df level-only (Item 1).
        cond_lgs = _fit_longitudinal_conditional_cr2(
            A_blup, G_blup, valid_both, time_post, st_post, hosp_post, Z_post,
            endpoint=endpoint, fids=fids,
            ipcw_stratify=ipcw_stratify, max_ipcw_weight=max_ipcw_weight,
            c_huber=c_huber, gamma_scale=gamma_scale,
            eb_small_n_threshold=eb_small_n_threshold, eb_mode=eb_mode,
            tau2_fixed=tau2_fixed, tau2_max=tau2_max,
            decompose_covariates=decompose_covariates, polish=polish,
            min_events=min_events, return_donor_evidence=return_donor_evidence,
            cox_backend=cox_backend, fg_backend=backend, n_threads=n_threads,
            can_fit_any=can_fit_cond, cond_label="level_given_slope",
        )
        degrade_lgs = valid_level & (~valid_slope)
        if np.any(degrade_lgs):
            log_hr_lvl_arr = np.asarray(res_level["log_hr"], dtype=np.float64)
            se_lvl_arr = np.where(testable_lvl, np.asarray(res_level["se_comp"], dtype=np.float64), np.nan)
            t_lvl_arr_c = np.asarray(res_level["t_stat"], dtype=np.float64)
            df_lvl_arr_c = np.asarray(res_level["df_eff"], dtype=np.float64)
            cond_lgs["beta"][degrade_lgs] = log_hr_lvl_arr[degrade_lgs]
            cond_lgs["se"][degrade_lgs] = se_lvl_arr[degrade_lgs]
            cond_lgs["t_stat"][degrade_lgs] = t_lvl_arr_c[degrade_lgs]
            cond_lgs["df"][degrade_lgs] = df_lvl_arr_c[degrade_lgs]
            cond_lgs["p"][degrade_lgs] = p_lvl[degrade_lgs]
            cond_lgs["p_spa"][degrade_lgs] = p_spa_lvl[degrade_lgs]
            cond_lgs["p_el_spa"][degrade_lgs] = p_el_lvl[degrade_lgs]
            cond_lgs["testable"][degrade_lgs] = testable_lvl[degrade_lgs]
            t_lgs = cond_lgs["testable"]
            cond_lgs["q"] = np.where(t_lgs, bh_adjust(np.where(t_lgs, cond_lgs["p"], np.nan)), np.where(valid_level, 1.0, np.nan))
            cond_lgs["q_el_spa"] = np.where(
                t_lgs, bh_adjust(np.where(t_lgs, cond_lgs["p_el_spa"], np.nan)), np.where(valid_level, 1.0, np.nan)
            )
            ev_lvl = res_level.get("donor_evidence")
            ev_lgs = cond_lgs.get("donor_evidence")
            if isinstance(ev_lvl, DonorEvidence) and isinstance(ev_lgs, DonorEvidence):
                orth_new = np.asarray(ev_lgs.orth_scores, dtype=np.float64).copy()
                prec_new = np.asarray(ev_lgs.precision_d, dtype=np.float64).copy()
                orth_lvl = np.asarray(ev_lvl.orth_scores, dtype=np.float64)
                prec_lvl = np.asarray(ev_lvl.precision_d, dtype=np.float64)
                orth_new[:, degrade_lgs] = orth_lvl[:, degrade_lgs]
                prec_new[:, degrade_lgs] = prec_lvl[:, degrade_lgs]
                w_tot = np.sum(prec_new, axis=0)
                h_share = np.where(
                    (w_tot[None, :] > 0.0) & (prec_new > 0.0),
                    prec_new / np.where(w_tot[None, :] > 0.0, w_tot[None, :], 1.0),
                    0.0,
                )
                beta_d_new = np.where(h_share > 1e-12, orth_new / np.where(h_share > 1e-12, h_share, 1.0), np.nan)
                cond_lgs["donor_evidence"] = DonorEvidence(
                    donor_ids=ev_lgs.donor_ids,
                    orth_scores=orth_new,
                    feature_ids=ev_lgs.feature_ids,
                    n_obs=ev_lgs.n_obs,
                    beta_d=beta_d_new,
                    precision_d=prec_new,
                    design_type=ev_lgs.design_type,
                    modality=ev_lgs.modality,
                    metadata=dict(ev_lgs.metadata),
                )

        joint_2df_active = np.zeros(G, dtype=bool)
        f_stat_joint = np.zeros(G, dtype=np.float64)
        df1_joint = np.ones(G, dtype=np.float64)
        df2_joint = np.asarray(res_level["df_eff"], dtype=np.float64).copy()
        eta_raw_joint = np.ones(G, dtype=np.float64)
        eta_post_joint = np.ones(G, dtype=np.float64)
        p_joint = p_lvl.copy()
        beta_joint_std = np.zeros((G, 2), dtype=np.float64)
        V_cr2_joint_std = np.full((G, 2, 2), np.nan, dtype=np.float64)
        V_post_joint_std = np.full((G, 2, 2), np.nan, dtype=np.float64)

        if n_prim_post >= min_events and n_multi_p >= 2 and bool(res_level.get("null_cox_converged", res_level.get("null_fg_converged", False))):
            ord_p = np.lexsort((st_post == 0, time_post))
            t_ps = time_post[ord_p]
            st_ps = st_post[ord_p]
            h_ps = cl_codes_p[ord_p]
            fg_km_p = _build_finegray_km_tables(
                t_ps, st_ps, h_ps, H_p,
                ipcw_stratify=(ipcw_stratify if endpoint == "finegray" else False),
                max_ipcw_weight=(max_ipcw_weight if endpoint == "finegray" else float("inf")),
            )
            Q_zp, _ = _orthonormalize_mundlak_covariates(
                Z_post[ord_p] if Z_post is not None else None, h_ps, H_p, decompose=decompose_covariates
            )
            null_p = _fit_null_finegray_laplace_frailty(
                t_ps, st_ps, Q_zp, h_ps, H_p, fg_km_p,
                tau2_fixed=float(res_level["frailty_tau2"]),
                tau2_max=tau2_max,
            )
            if null_p["converged"]:
                j2 = _eval_longitudinal_joint_2df_cr2(
                    A_blup[:, ord_p], G_blup[:, ord_p], valid_both,
                    t_ps, st_ps, h_ps, H_p, Q_zp, fg_km_p, null_p,
                    c_huber=float(c_huber), eb_mode=eb_mode, eb_thresh=float(eb_small_n_threshold),
                )
                ok2 = j2["ok_2df"]
                joint_2df_active = ok2
                beta_joint_std = j2["beta_2df_std"]
                V_cr2_joint_std = j2["V_cr2_2df_std"]
                V_post_joint_std = j2["V_post_2df_std"]
                eta_raw_joint = j2["eta_raw"]
                eta_post_joint = j2["eta_post"]
                t_lvl_arr = np.asarray(res_level["t_stat"], dtype=np.float64)
                t_slp_arr = np.asarray(res_slope["t_stat"], dtype=np.float64)
                df_slp_arr = np.asarray(res_slope["df_eff"], dtype=np.float64)
                f_stat_joint = np.where(
                    ok2,
                    j2["f_stat_2df"],
                    np.where(testable_lvl, t_lvl_arr * t_lvl_arr, np.where(testable_slp, t_slp_arr * t_slp_arr, 0.0)),
                )
                df1_joint = np.where(ok2, 2.0, 1.0)
                df2_joint = np.where(
                    ok2,
                    j2["df2_2df"],
                    np.where(testable_lvl, df2_joint, np.where(testable_slp, df_slp_arr, 1.0)),
                )
                p_joint = np.where(ok2, j2["p_2df"], np.where(testable_lvl, p_lvl, np.where(testable_slp, p_slp, 1.0)))
        frailty_tau2_out = float(res_level["frailty_tau2"])
    else:
        # Stage 2 (Unclustered): Patient-level Huber/HC3 Cox PH or Fine-Gray inference (Item 3)
        ord_p = np.lexsort((st_post == 0, time_post))
        t_ps = time_post[ord_p]
        st_ps = st_post[ord_p]
        h_zero = np.zeros(N_L, dtype=np.int64)
        fg_km_u = _build_finegray_km_tables(
            t_ps, st_ps, h_zero, 1,
            ipcw_stratify=False,
            max_ipcw_weight=(max_ipcw_weight if endpoint == "finegray" else float("inf")),
        )
        if Z_post is not None and Z_post.shape[1] > 0:
            Z_s = Z_post[ord_p]
            Z_c = Z_s - np.mean(Z_s, axis=0, keepdims=True)
            # Strictly scale-invariant column normalization (survives arbitrary rescaling 1e-150..1e150)
            col_max = np.max(np.abs(Z_c), axis=0)
            keep_zc = np.isfinite(col_max) & (col_max > 0.0)
            if np.any(keep_zc):
                Z_unit = Z_c[:, keep_zc] / col_max[keep_zc][None, :]
                z_u_sd = np.std(Z_unit, axis=0)
                keep_u = z_u_sd > 1e-12
                if np.any(keep_u):
                    u_z, s_z, _ = np.linalg.svd(Z_unit[:, keep_u] / z_u_sd[keep_u][None, :], full_matrices=False)
                    keep_sv = s_z > 1e-10 * float(s_z[0]) if (s_z.size > 0 and float(s_z[0]) > 0.0) else np.zeros(0, dtype=bool)
                    Q_zu = u_z[:, keep_sv]
                else:
                    Q_zu = np.zeros((N_L, 0), dtype=np.float64)
            else:
                Q_zu = np.zeros((N_L, 0), dtype=np.float64)
        else:
            Q_zu = np.zeros((N_L, 0), dtype=np.float64)

        use_fg_native = (backend in ("auto", "native")) and has_finegray_native()
        A_ps = A_blup[:, ord_p]
        G_ps = G_blup[:, ord_p]

        # Unified Newton-MLE + exact MacKinnon-White HC3 for BOTH Cox (st in {0,1}) and Fine-Gray (st in {0,1,2}),
        # guaranteeing exact 0.00e+00 Cox/Fine-Gray parity when competing events are absent.
        res_level = _fit_unclustered_finegray_hc3_batch(
            A_ps, valid_level, st_ps, Q_zu, fg_km_u,
            fids=fids, c_huber=float(c_huber), min_events=min_events, use_native=use_fg_native,
        )
        res_slope = _fit_unclustered_finegray_hc3_batch(
            G_ps, valid_slope, st_ps, Q_zu, fg_km_u,
            fids=fids, c_huber=float(c_huber), min_events=min_events, use_native=use_fg_native,
        )

        testable_lvl = np.asarray(res_level["testable"], dtype=bool)
        testable_slp = np.asarray(res_slope["testable"], dtype=bool)
        p_lvl = np.asarray(res_level["p_comp"], dtype=np.float64)
        q_lvl = np.asarray(res_level["q_comp"], dtype=np.float64)
        p_slp = np.asarray(res_slope["p_comp"], dtype=np.float64)
        q_slp = np.asarray(res_slope["q_comp"], dtype=np.float64)
        nan_g = np.full(G, np.nan, dtype=np.float64)
        p_spa_lvl = nan_g.copy()
        p_el_lvl = nan_g.copy()
        q_el_lvl = nan_g.copy()
        p_spa_slp = nan_g.copy()
        p_el_slp = nan_g.copy()
        q_el_slp = nan_g.copy()

        cond_sgl = _fit_longitudinal_conditional_unclustered_hc3(
            G_ps, A_ps, valid_slope, valid_both, st_ps, Q_zu, fg_km_u,
            c_huber=float(c_huber), min_events=min_events, use_native=use_fg_native,
            cond_label="slope_given_level", res_level_fallback=res_slope,
        )
        cond_lgs = _fit_longitudinal_conditional_unclustered_hc3(
            A_ps, G_ps, valid_level, valid_both, st_ps, Q_zu, fg_km_u,
            c_huber=float(c_huber), min_events=min_events, use_native=use_fg_native,
            cond_label="level_given_slope", res_level_fallback=res_level,
        )

        j2 = _eval_longitudinal_joint_2df_unclustered_hc3(
            A_ps, G_ps, valid_both, st_ps, Q_zu, fg_km_u,
            c_huber=float(c_huber), min_events=min_events, use_native=use_fg_native,
        )
        ok2 = j2["ok_2df"]
        joint_2df_active = ok2
        beta_joint_std = j2["beta_2df_std"]
        V_cr2_joint_std = j2["V_cr2_2df_std"]
        V_post_joint_std = j2["V_post_2df_std"]
        eta_raw_joint = j2["eta_raw"]
        eta_post_joint = j2["eta_post"]
        t_lvl_arr = np.asarray(res_level["t_stat"], dtype=np.float64)
        t_slp_arr = np.asarray(res_slope["t_stat"], dtype=np.float64)
        df_lvl_arr = np.asarray(res_level["df_eff"], dtype=np.float64)
        df_slp_arr = np.asarray(res_slope["df_eff"], dtype=np.float64)
        f_stat_joint = np.where(
            ok2,
            j2["f_stat_2df"],
            np.where(testable_lvl, t_lvl_arr * t_lvl_arr, np.where(testable_slp, t_slp_arr * t_slp_arr, 0.0)),
        )
        df1_joint = np.where(ok2, 2.0, 1.0)
        df2_joint = np.where(
            ok2,
            j2["df2_2df"],
            np.where(testable_lvl, df_lvl_arr, np.where(testable_slp, df_slp_arr, 1.0)),
        )
        p_joint = np.where(ok2, j2["p_2df"], np.where(testable_lvl, p_lvl, np.where(testable_slp, p_slp, 1.0)))
        frailty_tau2_out = 0.0

    testable_joint = joint_2df_active | testable_lvl | testable_slp
    if np.any(~valid_gene):
        p_joint[~valid_gene] = np.nan
        f_stat_joint[~valid_gene] = np.nan
    p_joint_bh = np.where(testable_joint, p_joint, np.nan)
    q_joint_raw = bh_adjust(p_joint_bh)
    q_joint = np.where(testable_joint, q_joint_raw, np.where(valid_gene, 1.0, np.nan))

    return {
        "endpoint": endpoint,
        "landmark_time": t_L,
        "feature_ids": fids,
        "clustered": is_clustered,
        "inference_mode": inference_mode,
        "lme_robust": lme_mode,
        "lme_df": lme_df_val,
        "lme_mode": blup["lme_mode"],
        "lme_converged": blup["lme_converged"],
        "lme_n_iter": blup["lme_n_iter"],
        "lme_final_diff": blup["lme_final_diff"],
        "lme_final_elbo": blup["lme_final_elbo"],
        "log_hr_level": np.asarray(res_level["log_hr"], dtype=np.float64),
        "se_level": np.where(testable_lvl, np.asarray(res_level["se_comp"], dtype=np.float64), np.nan),
        "t_stat_level": np.asarray(res_level["t_stat"], dtype=np.float64),
        "df_level": np.asarray(res_level["df_eff"], dtype=np.float64),
        "p_level": p_lvl,
        "q_level": q_lvl,
        "p_spa_level": p_spa_lvl,
        "p_el_spa_level": p_el_lvl,
        "q_el_spa_level": q_el_lvl,
        "testable_level": testable_lvl,
        "log_hr_slope": np.asarray(res_slope["log_hr"], dtype=np.float64),
        "se_slope": np.where(testable_slp, np.asarray(res_slope["se_comp"], dtype=np.float64), np.nan),
        "t_stat_slope": np.asarray(res_slope["t_stat"], dtype=np.float64),
        "df_slope": np.asarray(res_slope["df_eff"], dtype=np.float64),
        "p_slope": p_slp,
        "q_slope": q_slp,
        "p_spa_slope": p_spa_slp,
        "p_el_spa_slope": p_el_slp,
        "q_el_spa_slope": q_el_slp,
        "testable_slope": testable_slp,
        "beta_slope_given_level": cond_sgl["beta"],
        "log_hr_slope_given_level": cond_sgl["beta"],
        "se_slope_given_level": cond_sgl["se"],
        "t_stat_slope_given_level": cond_sgl["t_stat"],
        "df_slope_given_level": cond_sgl["df"],
        "p_slope_given_level": cond_sgl["p"],
        "q_slope_given_level": cond_sgl["q"],
        "p_spa_slope_given_level": cond_sgl["p_spa"],
        "p_el_spa_slope_given_level": cond_sgl["p_el_spa"],
        "q_el_spa_slope_given_level": cond_sgl["q_el_spa"],
        "testable_slope_given_level": cond_sgl["testable"],
        "beta_level_given_slope": cond_lgs["beta"],
        "log_hr_level_given_slope": cond_lgs["beta"],
        "se_level_given_slope": cond_lgs["se"],
        "t_stat_level_given_slope": cond_lgs["t_stat"],
        "df_level_given_slope": cond_lgs["df"],
        "p_level_given_slope": cond_lgs["p"],
        "q_level_given_slope": cond_lgs["q"],
        "p_spa_level_given_slope": cond_lgs["p_spa"],
        "p_el_spa_level_given_slope": cond_lgs["p_el_spa"],
        "q_el_spa_level_given_slope": cond_lgs["q_el_spa"],
        "testable_level_given_slope": cond_lgs["testable"],
        "f_stat_joint": f_stat_joint,
        "df1_joint": df1_joint,
        "df2_joint": df2_joint,
        "eta_raw_joint": eta_raw_joint,
        "eta_post_joint": eta_post_joint,
        "p_joint": p_joint,
        "q_joint": q_joint,
        "joint_2df_active": joint_2df_active,
        "beta_joint_std": beta_joint_std,
        "V_cr2_joint_std": V_cr2_joint_std,
        "V_post_joint_std": V_post_joint_std,
        "testable_joint": testable_joint,
        "p_comp": p_joint,
        "q_comp": q_joint,
        "testable": testable_joint,
        "frailty_tau2": frailty_tau2_out,
        "alpha_blup": A_blup,
        "gamma_blup": G_blup,
        "posterior_var": blup["posterior_var"],
        "prior_mean": blup["prior_mean"],
        "prior_cov": blup["prior_cov"],
        "resid_var": blup["resid_var"],
        "attenuation_level": blup["attenuation_level"],
        "attenuation_slope": blup["attenuation_slope"],
        "reliability_identifiable": blup["reliability_identifiable"],
        "level_identifiable": level_identifiable,
        "slope_identifiable": slope_identifiable,
        "n_patients_observed": n_pat_obs_g,
        "n_obs_per_patient": n_obs_per_pat,
        "landmark_patient_ids": landmark_pids,
        "n_patients_total": int(N_surv),
        "n_patients_landmark": int(N_L),
        "n_patients_excluded_pre_landmark": int(n_excluded_pre_landmark),
        "n_patients_excluded_no_obs": int(n_excluded_no_obs),
        "n_obs_total": int(M_obs),
        "n_obs_used": int(n_obs_used),
        "n_obs_excluded_post_landmark": int(n_obs_excluded_post),
        "immortal_time_obs_leaked": 0,
        "insufficient_events": bool(res_level["insufficient_events"]),
        "level_result": res_level,
        "slope_result": res_slope,
        "donor_evidence": res_level.get("donor_evidence") if is_clustered else None,
        "donor_evidence_level": res_level.get("donor_evidence") if is_clustered else None,
        "donor_evidence_slope": res_slope.get("donor_evidence") if is_clustered else None,
        "donor_evidence_slope_given_level": cond_sgl["donor_evidence"] if is_clustered else None,
        "donor_evidence_level_given_slope": cond_lgs["donor_evidence"] if is_clustered else None,
    }


__all__ = [
    "LongitudinalTrajectoryEncoder",
    "el_spa_cr2",
    "fit_finegray_single",
    "generate_finegray_feature_receipt",
    "run_longitudinal_survival_cr2",
    "run_survival_cr2",
    "run_survival_finegray_cr2",
    "run_survival_mundlak_frailty_cr2",
]
