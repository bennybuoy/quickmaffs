"""High-level end-to-end pipeline tying together Layers 0-4 of quickmaffs."""
from __future__ import annotations

from collections.abc import Mapping
import math
import warnings

import numpy as np

from .confounding import confounding_preflight_gate, pca_be_surrogate_factors
from .continuous import run_log_wls_de, treat_gamma_star
from .eb import mccarthy_smyth_treat_p
from .huber_nb import fit_huber_nb_glm, run_robust_eb_multicontrast
from .ihw import (
    compute_ortho_multi_features,
    ihw_adjust,
    independent_abundance_covariate,
    np_lfdr_adjust,
)
from .inference import (
    adaptive_cauchy_shrinkage,
    bh_adjust,
    detect_subpopulation_drivers,
    efron_empirical_null,
    permutation_calibration_certificate,
)
from .multicontrast import detect_latent_clusters
from .native_backend import _validate_unit_ids
from .hodge_gauge import (
    asymmetric_ash_shrink,
    pairwise_hodge_size_factors,
    safe_contrast_mode_refinement,
    signal_free_kurtosis_and_geff,
)
from .scale import (
    _contrast_loading,
    dispersion_unbiased_size_factors,
    library_size_factors,
    median_of_ratios_size_factors,
    mode_size_factors,
    molania_library_size_audit,
    normalize_norm_method,
    scale_propagate_from_fit,
)


def _parse_run_de_contrasts(
    contrast: np.ndarray | Mapping[str, np.ndarray] | None,
    contrasts: np.ndarray | Mapping[str, np.ndarray] | None,
    n_cols: int,
) -> tuple[bool, np.ndarray, list[str]]:
    """Validate and normalize single or multi-contrast arguments for run_de()."""
    if contrast is not None and contrasts is not None:
        raise ValueError("Pass either 'contrast' or 'contrasts', not both.")
    if contrast is None and contrasts is None:
        raise ValueError(
            "Must provide either 'contrast' (1-D vector, 2-D matrix, or mapping) "
            "or 'contrasts' (2-D matrix or mapping)."
        )

    if contrasts is not None:
        raw = contrasts
        is_multi = True
    elif isinstance(contrast, Mapping):
        raw = contrast
        is_multi = True
    else:
        arr = np.asarray(contrast, dtype=np.float64)
        if arr.ndim == 2:
            raw = arr
            is_multi = True
        elif arr.ndim <= 1:
            c_1d = arr.reshape(-1)
            if not np.all(np.isfinite(c_1d)):
                raise ValueError("contrast must contain only finite values (no NaN or Inf).")
            return False, c_1d, []
        else:
            raise ValueError(
                f"contrast must be a 1-D (F,) vector or 2-D (Q, F) matrix, got shape {arr.shape}."
            )

    if isinstance(raw, Mapping):
        if len(raw) == 0:
            raise ValueError("contrasts mapping must not be empty.")
        names: list[str] = []
        rows: list[np.ndarray] = []
        for k, v in raw.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError(f"Contrast names must be non-empty strings, got {k!r}.")
            v_arr = np.asarray(v, dtype=np.float64)
            if v_arr.ndim != 1 or v_arr.shape[0] != n_cols:
                raise ValueError(
                    f"Contrast {k!r} must be a 1-D vector of length F={n_cols}, got shape {v_arr.shape}."
                )
            if not np.all(np.isfinite(v_arr)):
                raise ValueError(f"Contrast {k!r} must contain only finite values (no NaN or Inf).")
            names.append(k)
            rows.append(v_arr)
        return True, np.vstack(rows), names

    C_arr = np.asarray(raw, dtype=np.float64)
    if C_arr.ndim == 1:
        C_arr = C_arr.reshape(1, -1)
    elif C_arr.ndim != 2:
        raise ValueError(f"contrasts must be a 2-D (Q, F) matrix, got shape {C_arr.shape}.")
    if C_arr.shape[0] == 0:
        raise ValueError("contrasts must contain at least one contrast row.")
    if C_arr.shape[1] != n_cols:
        hint = (
            " Did you pass an (F, Q) contrast matrix? Transpose with contrasts.T."
            if C_arr.shape[0] == n_cols
            else ""
        )
        raise ValueError(
            f"contrasts must have shape (Q, {n_cols}) matching design columns F={n_cols}, "
            f"got {C_arr.shape}.{hint}"
        )
    if not np.all(np.isfinite(C_arr)):
        raise ValueError("contrasts must contain only finite values (no NaN or Inf).")
    return True, np.ascontiguousarray(C_arr, dtype=np.float64), [
        f"contrast_{r}" for r in range(C_arr.shape[0])
    ]


def _compute_cov_ihw(
    Y: np.ndarray,
    sf: np.ndarray,
    log_offset: np.ndarray | None,
    size_factors: np.ndarray | None,
    off_arr: np.ndarray,
    sf_eff: np.ndarray | None,
) -> np.ndarray:
    """Compute the independent abundance covariate for cross-fitted IHW."""
    if log_offset is None and size_factors is None:
        return independent_abundance_covariate(Y, size_factors=sf)
    if off_arr.ndim == 2 and off_arr.shape == Y.shape:
        # Overflow-safe log-space mean normalized abundance for gene-by-sample offsets
        off_shift = off_arr - float(np.nanmean(off_arr))
        with np.errstate(divide="ignore", invalid="ignore"):
            log_y = np.where(Y > 0.0, np.log(np.where(Y > 0.0, Y, 1.0)) - off_shift, -np.inf)
        max_l = np.max(log_y, axis=1)
        has_pos = np.isfinite(max_l)
        cov_ihw = np.full(Y.shape[0], -np.inf, dtype=np.float64)
        if np.any(has_pos):
            cov_ihw[has_pos] = (
                max_l[has_pos]
                + np.log(np.mean(np.exp(log_y[has_pos] - max_l[has_pos, None]), axis=1))
            )
        bad_row = np.any(~np.isfinite(Y) | (Y < 0.0) | (~np.isfinite(off_arr)), axis=1)
        cov_ihw[bad_row] = np.nan
        all_zero = (~bad_row) & (~has_pos)
        if np.any(all_zero):
            floor = float(np.nanmin(cov_ihw[has_pos])) - 1.0 if np.any(has_pos) else -1.0
            cov_ihw[all_zero] = floor
        return cov_ihw
    if sf_eff is not None and np.all(np.isfinite(sf_eff)) and np.all(sf_eff > 0.0):
        return independent_abundance_covariate(Y, size_factors=sf_eff)
    return independent_abundance_covariate(Y, size_factors=sf)


def _phi_by_sample(
    phi_g: np.ndarray,
    grp_eff_raw: object,
    row_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Broadcast per-group or pooled dispersion array cleanly to (G_sel, N) or (G_sel, 1)."""
    pg = phi_g if row_mask is None else phi_g[row_mask]
    if pg.ndim == 2 and pg.shape[1] > 1 and grp_eff_raw is not None:
        return pg[:, np.asarray(grp_eff_raw, dtype=np.int64)]
    if pg.ndim == 2:
        return pg[:, 0:1]
    return pg[:, None]


def _run_hodge_stage_b_for_contrast(
    fit_c: dict[str, object],
    Y: np.ndarray,
    X_use: np.ndarray,
    c_vec: np.ndarray,
    off: np.ndarray,
    sf: np.ndarray,
    *,
    hodge_info: dict[str, object],
    gamma_scale: float,
    refit_groups: object,
    clusters: np.ndarray | None,
    c_huber: float,
    use_sample_weights: bool,
    max_iter: int,
    tol: float,
    eb_small_n_threshold: float,
    eb_mode: str,
    allow_underdispersion: bool,
    n_threads: int,
    fast_moments: bool,
    backend: str,
    fdr_method: str,
    size_factors: np.ndarray | None,
    cov_ihw: np.ndarray | None = None,
) -> tuple[
    dict[str, object],
    np.ndarray,
    np.ndarray,
    float,
    dict[str, object] | None,
    np.ndarray | None,
]:
    """Scale-invariant, gauge-identifiable Hodge Stage A/B refinement for one contrast."""
    gamma_scale_eff = float(gamma_scale)
    c_arr = np.asarray(c_vec, dtype=np.float64)
    if c_arr.size == 0 or not np.all(np.isfinite(c_arr)):
        return fit_c, off, sf, gamma_scale_eff, None, cov_ihw

    # When identical cluster copies were collapsed by run_robust_eb_multicontrast, compute
    # contrast loadings and Stage B offsets on the reduced unique rows and expand via
    # _copy_expand so LAPACK SVD jitter on duplicate rows never breaks bitwise copy equality.
    copy_keep_raw = fit_c.get("_copy_keep")
    copy_expand_raw = fit_c.get("_copy_expand")
    if copy_keep_raw is not None and copy_expand_raw is not None:
        kh_c = np.asarray(copy_keep_raw, dtype=np.int64).reshape(-1)
        exp_c = np.asarray(copy_expand_raw, dtype=np.int64).reshape(-1)
        X_hodge = X_use[kh_c]
    else:
        kh_c = None
        exp_c = None
        X_hodge = X_use

    # Overflow/underflow-safe column equilibration of X_hodge and c_arr in log space so
    # simultaneous (k * X, k * c) and per-column (X D, D c) rescalings leave (X_cu, c_cu, l_cu)
    # strictly invariant and preserve (X_hodge^+)^T c == s_pre * l_cu identically.
    col_peak = np.max(np.abs(X_hodge), axis=0)
    nz = np.isfinite(col_peak) & (col_peak > 0.0)
    if not np.any(nz) or np.any((~nz) & (c_arr != 0.0)):
        return fit_c, off, sf, gamma_scale_eff, None, cov_ihw

    pos_c = nz & (c_arr != 0.0)
    if not np.any(pos_c):
        return fit_c, off, sf, gamma_scale_eff, None, cov_ihw

    X_cu = np.zeros_like(X_hodge, dtype=np.float64)
    X_nz_pk = X_hodge[:, nz] / col_peak[nz][None, :]
    nz_unorm = np.linalg.norm(X_nz_pk, axis=0)
    X_cu[:, nz] = X_nz_pk / nz_unorm[None, :]
    log_col_norm = np.zeros(X_hodge.shape[1], dtype=np.float64)
    log_col_norm[nz] = np.log(col_peak[nz]) + np.log(nz_unorm)

    log_ratios = np.log(np.abs(c_arr[pos_c])) - log_col_norm[pos_c]
    max_lr = float(np.max(log_ratios))
    if not math.isfinite(max_lr) or max_lr < -700.0 or max_lr > 700.0:
        return fit_c, off, sf, gamma_scale_eff, None, cov_ihw
    s_pre = math.exp(max_lr)
    if not (math.isfinite(s_pre) and s_pre > 0.0):
        return fit_c, off, sf, gamma_scale_eff, None, cov_ihw

    c_cu = np.zeros_like(c_arr, dtype=np.float64)
    c_cu[pos_c] = np.sign(c_arr[pos_c]) * np.exp(log_ratios - max_lr)

    l_cu, c_est = _contrast_loading(X_cu, c_cu)
    l_cu_norm2 = float(np.dot(l_cu, l_cu)) if c_est else 0.0
    if not (c_est and l_cu_norm2 > 1e-24):
        return fit_c, off, sf, gamma_scale_eff, None, cov_ihw

    ln2 = float(np.log(2.0))
    fit_out = fit_c
    off_out = off
    sf_out = sf
    cov_ihw_out = cov_ihw

    test_mask = np.asarray(fit_out["testable"], dtype=bool)
    n_test = int(np.count_nonzero(test_mask))
    if n_test >= 10:
        beta_mat = np.asarray(fit_out["beta"], dtype=np.float64)
        phi_g = np.asarray(fit_out["phi_group"], dtype=np.float64)
        eta_t = np.clip(beta_mat[test_mask] @ X_use.T + off_out[None, :], -25.0, 25.0)
        mu_t = np.exp(eta_t)
        phi_t = _phi_by_sample(phi_g, fit_out.get("groups_effective"), test_mask)
        with np.errstate(divide="ignore", invalid="ignore"):
            res_dg = ((Y[test_mask] - mu_t) / np.maximum(mu_t, 1e-12)).T
            W_dg = (mu_t / np.maximum(1.0 + phi_t * mu_t, 1e-12)).T
        keep_h_k = fit_out.get("_copy_keep")
        if keep_h_k is not None:
            kh = np.asarray(keep_h_k, dtype=np.int64).reshape(-1)
            kappa4_d, geff_ratio = signal_free_kurtosis_and_geff(res_dg[kh], W_dg[kh], X_use[kh])
        else:
            kappa4_d, geff_ratio = signal_free_kurtosis_and_geff(res_dg, W_dg, X_use)
    else:
        kappa4_d, geff_ratio = 0.0, 1.0

    # Stage B is identifiable iff c^T beta_g is invariant to gene baseline abundance alpha_g * 1_N,
    # which holds iff 1_N^T l_cu == 0 (in which case v_dir_unit = l_cu / ptp(l_cu) is already
    # mean-zero with unit span and satisfies l^T v_dir_unit == c_scale identically).
    is_gauge_centered = (
        abs(float(np.sum(l_cu))) <= 1e-10 * math.sqrt(float(X_hodge.shape[0]) * l_cu_norm2)
    )

    stage_b: dict[str, object] | None = None
    sd_b_nat = 0.0
    if n_test >= 30 and is_gauge_centered:
        ptp_l = float(np.ptp(l_cu))
        if math.isfinite(ptp_l) and ptp_l > 1e-15:
            scale_cu = l_cu_norm2 / ptp_l
            c_scale = s_pre * scale_cu
        else:
            c_scale = 0.0
        if math.isfinite(c_scale) and c_scale > 0.0:
            v_dir_unit = l_cu / ptp_l
            v_dir_unit = v_dir_unit - float(np.mean(v_dir_unit))
            x1_span_unit = float(np.ptp(v_dir_unit))
            if not math.isfinite(x1_span_unit) or x1_span_unit <= 1e-12:
                x1_span_unit = 1.0
            beta_c_unit = np.where(
                test_mask,
                (np.asarray(fit_out["lfc_log2"], dtype=np.float64) / c_scale) * ln2,
                np.nan,
            )
            se_c_unit = np.where(
                test_mask,
                (np.asarray(fit_out["se_log2"], dtype=np.float64) / c_scale) * ln2,
                np.nan,
            )
            sb_unit = safe_contrast_mode_refinement(
                beta_c_unit,
                se_c_unit,
                geff_ratio,
                x1_span=x1_span_unit,
                pair_pi0_median=float(hodge_info["pair_pi0_median"]),
                use_native=(str(backend).lower() != "python"),
            )
            delta_unit = float(sb_unit["delta_c"])
            stage_b_refit_ran = False
            if abs(delta_unit) * x1_span_unit > 1e-5:
                stage_b_refit_ran = True
                if kh_c is not None and exp_c is not None:
                    off_red = off_out[kh_c] - delta_unit * v_dir_unit
                    off_red = off_red - float(np.mean(off_red))
                    off_out = off_red[exp_c]
                    sf_red = np.exp(np.clip(off_red, -50.0, 50.0))
                    sf_red = sf_red / float(np.exp(np.mean(np.log(sf_red))))
                    sf_out = sf_red[exp_c]
                else:
                    off_new = off_out - delta_unit * v_dir_unit
                    off_new = off_new - float(np.mean(off_new))
                    off_out = off_new
                    sf_out = np.exp(np.clip(off_out, -50.0, 50.0))
                    sf_out = sf_out / float(np.exp(np.mean(np.log(sf_out))))
                fit_out = run_robust_eb_multicontrast(
                    counts=Y,
                    X=X_use,
                    log_offset=off_out,
                    contrasts=c_arr,
                    groups=refit_groups,
                    clusters=clusters,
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
                )["fit"]
                test_mask2 = np.asarray(fit_out["testable"], dtype=bool)
                if int(np.count_nonzero(test_mask2)) >= 10:
                    beta_mat2 = np.asarray(fit_out["beta"], dtype=np.float64)
                    phi_g2 = np.asarray(fit_out["phi_group"], dtype=np.float64)
                    eta_t2 = np.clip(beta_mat2[test_mask2] @ X_use.T + off_out[None, :], -25.0, 25.0)
                    mu_t2 = np.exp(eta_t2)
                    phi_t2 = _phi_by_sample(phi_g2, fit_out.get("groups_effective"), test_mask2)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        res_dg2 = ((Y[test_mask2] - mu_t2) / np.maximum(mu_t2, 1e-12)).T
                        W_dg2 = (mu_t2 / np.maximum(1.0 + phi_t2 * mu_t2, 1e-12)).T
                    keep_h_k2 = fit_out.get("_copy_keep")
                    if keep_h_k2 is not None:
                        kh2 = np.asarray(keep_h_k2, dtype=np.int64).reshape(-1)
                        kappa4_d, geff_ratio = signal_free_kurtosis_and_geff(res_dg2[kh2], W_dg2[kh2], X_use[kh2])
                    else:
                        kappa4_d, geff_ratio = signal_free_kurtosis_and_geff(res_dg2, W_dg2, X_use)
                if fdr_method == "ihw":
                    cov_ihw_out = _compute_cov_ihw(
                        Y, sf_out, None, size_factors, off_out, sf_out
                    )

            var_stage_b_safe_unit = max(float(sb_unit["var_delta_safe"]), 0.0)
            sd_b_nat = math.sqrt(var_stage_b_safe_unit) * c_scale
            stage_b = dict(sb_unit)
            stage_b["refit_applied"] = bool(stage_b_refit_ran)
            stage_b["delta_c"] = float(sb_unit["delta_c"]) * c_scale
            stage_b["delta_raw"] = float(sb_unit["delta_raw"]) * c_scale
            stage_b["var_delta"] = (float(sb_unit["var_delta"]) * c_scale) * c_scale
            stage_b["var_delta_safe"] = (float(sb_unit["var_delta_safe"]) * c_scale) * c_scale
            stage_b["recommended_gamma_scale"] = float(sb_unit["recommended_gamma_scale"]) * c_scale
            raw_modes = sb_unit.get("modes")
            if isinstance(raw_modes, list):
                scaled_modes: list[object] = []
                for m in raw_modes:
                    if isinstance(m, Mapping):
                        mc = dict(m)
                        if "delta" in mc:
                            mc["delta"] = float(mc["delta"]) * c_scale
                        if "info" in mc:
                            mc["info"] = (float(mc["info"]) / c_scale) / c_scale
                        scaled_modes.append(mc)
                    else:
                        scaled_modes.append(m)
                stage_b["modes"] = scaled_modes

    # Propagate Stage A donor-shared Sigma_gamma / G_eff AND Stage B safe between-mode variance
    Sigma_g_full = np.asarray(hodge_info["Sigma_gamma"], dtype=np.float64)
    Sigma_g_base = Sigma_g_full[np.ix_(kh_c, kh_c)] if kh_c is not None else Sigma_g_full
    Sigma_g = Sigma_g_base / max(geff_ratio, 1e-4)
    var_stage_a_cu = max(float(l_cu @ Sigma_g @ l_cu), 0.0)
    var_stage_a_nat = (var_stage_a_cu * s_pre) * s_pre
    sd_a_nat = math.sqrt(var_stage_a_cu) * s_pre
    gamma_hodge_log2 = float(max(sd_a_nat, sd_b_nat) / ln2)
    gamma_scale_in = float(gamma_scale_eff)
    gamma_scale_eff = float(np.hypot(gamma_scale_eff, gamma_hodge_log2))
    if (
        isinstance(stage_b, Mapping)
        and bool(stage_b.get("modal_ambiguous", False))
        and gamma_scale_eff > gamma_scale_in + 1e-6
    ):
        warnings.warn(
            f"norm_method='hodge' detected modal ambiguity in contrast shift estimation "
            f"(n_modes={stage_b.get('n_modes')}, pi0={float(stage_b.get('pi0', float('nan'))):.3f}) "
            f"and widened gamma_scale_effective from {gamma_scale_in:.4f} to {gamma_scale_eff:.4f} log2 "
            f"(inspect res['hodge_gauge']['stage_b']; compare with norm_method='unbiased' if comparing "
            f"two distinct cell types where most genes change).",
            UserWarning,
            stacklevel=3,
        )
    hodge_diag: dict[str, object] = {
        "pair_pi0_median": float(hodge_info["pair_pi0_median"]),
        "pair_asym_median": float(hodge_info["pair_asym_median"]),
        "kappa4_donor": float(kappa4_d),
        "geff_ratio": float(geff_ratio),
        "var_stage_a_nat": var_stage_a_nat,
        "gamma_hodge_log2": gamma_hodge_log2,
        "gamma_scale_effective": gamma_scale_eff,
        "stage_b": stage_b,
    }
    return fit_out, off_out, sf_out, gamma_scale_eff, hodge_diag, cov_ihw_out


def _finalize_contrast_outputs(
    fit_c: dict[str, object],
    Y: np.ndarray,
    X_use: np.ndarray,
    c_vec: np.ndarray,
    *,
    gamma_scale_eff: float,
    mu_scale_shift: float,
    lfc_threshold: float,
    fdr_method: str,
    ortho_multi: str = "auto",
    ihw_alpha_f: float,
    cov_ihw: np.ndarray | None,
    log_offset_eff: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    shrink_mode: str,
    n_threads: int,
    backend: str,
) -> dict[str, object]:
    """Run Layers 1b + 4 (scale propagation, FDR, shrinkage, empirical null) for one contrast."""
    p_comp = np.asarray(fit_c["p_raw"], dtype=np.float64)
    testable = np.asarray(fit_c["testable"], dtype=bool)
    t_stat = np.asarray(fit_c["t_stat"], dtype=np.float64)
    df_eff = np.asarray(fit_c["df_eff"], dtype=np.float64)
    sc, gamma_star = scale_propagate_from_fit(
        fit_c, Y, X_use, c_vec, gamma_scale_eff, mu_scale_shift, lfc_threshold, n_threads
    )
    tau_f = float(lfc_threshold)
    # Pure unshifted compositional profile-blended SE (mu_scale_shift=0):
    # strictly independent of mu_scale_shift, continuous as tau->0+ and gamma_scale->0+,
    # and identical to sc["se_comp_log2"] whenever mu_scale_shift == 0.
    lfc_raw_tr = np.asarray(fit_c["lfc_log2"], dtype=np.float64)
    se_raw_tr = np.asarray(fit_c["se_log2"], dtype=np.float64)
    use_p = testable & np.isfinite(t_stat) & (t_stat != 0.0) & (lfc_raw_tr != 0.0) & (se_raw_tr > 0.0)
    se_null_p = np.divide(np.abs(lfc_raw_tr), np.abs(t_stat), out=se_raw_tr.copy(), where=use_p)
    prof_p = use_p & (se_null_p < se_raw_tr * (1.0 - 1e-6))
    se_comp_pure = se_raw_tr.copy()
    if math.isfinite(tau_f) and tau_f > 0.0:
        if np.any(prof_p):
            d0_p = np.maximum(np.abs(lfc_raw_tr[prof_p]) - tau_f, 0.0)
            frac_0 = np.minimum(1.0, d0_p / np.abs(lfc_raw_tr[prof_p]))
            se_comp_pure[prof_p] = np.exp(
                (1.0 - frac_0) * np.log(se_raw_tr[prof_p]) + frac_0 * np.log(se_null_p[prof_p])
            )
    else:
        se_comp_pure[use_p] = se_null_p[use_p]

    if math.isfinite(tau_f) and tau_f > 0.0:
        # Exact McCarthy & Smyth (2009) composite-null TREAT on BOTH p_comp and p_scale.
        se_comp_scale = np.asarray(sc["se_comp_log2"], dtype=np.float64)
        tr_ok_comp = (
            testable
            & np.isfinite(lfc_raw_tr)
            & np.isfinite(se_comp_pure)
            & (se_comp_pure >= 0.0)
            & (se_comp_pure < 5e5)
            & np.isfinite(df_eff)
            & (df_eff > 0.0)
        )
        tr_ok = (
            testable
            & np.isfinite(lfc_raw_tr)
            & np.isfinite(se_comp_scale)
            & (se_comp_scale >= 0.0)
            & (se_comp_scale < 5e5)
            & np.isfinite(df_eff)
            & (df_eff > 0.0)
        )
        p_comp = p_comp.copy()
        if np.any(tr_ok_comp):
            p_comp[tr_ok_comp] = np.asarray(
                mccarthy_smyth_treat_p(
                    lfc_raw_tr[tr_ok_comp],
                    se_comp_pure[tr_ok_comp],
                    df_eff[tr_ok_comp],
                    lfc_threshold=tau_f,
                    gamma_scale=0.0,
                    mu_scale_shift=0.0,
                    n_threads=n_threads,
                    use_native=(str(backend).lower() != "python"),
                ),
                dtype=np.float64,
            )
        if np.any(tr_ok):
            p_sc_old = np.asarray(sc["p_scale"], dtype=np.float64)
            p_sc_new = p_sc_old.copy()
            theta_tr = lfc_raw_tr + float(mu_scale_shift)
            crossed_tr = (
                tr_ok
                & (lfc_raw_tr != 0.0)
                & (np.sign(theta_tr) != np.sign(lfc_raw_tr))
                & np.isfinite(theta_tr)
            )
            neutral_crossed = np.zeros(lfc_raw_tr.shape, dtype=bool)
            if np.any(crossed_tr) and np.isfinite(gamma_scale_eff):
                from ._design import explicit_intercept, unbounded_contrast

                x_d, c_d, _ = explicit_intercept(
                    np.asarray(X_use, dtype=np.float64), np.asarray(c_vec, dtype=np.float64)
                )
                const_d = np.flatnonzero((x_d == x_d[0]).all(axis=0) & (x_d[0] != 0))
                if const_d.size:
                    j_c = const_d[0]
                    sh_d = np.where(np.ptp(x_d, axis=0) > 0, x_d.min(axis=0), 0.0)
                    c_d = c_d - c_d[j_c] * sh_d / x_d[0, j_c]
                    x_d = x_d - sh_d
                sc_d = np.max(np.abs(x_d), axis=0)
                sc_d[sc_d == 0] = 1.0
                x_d, c_d = x_d / sc_d, c_d / sc_d
                u_d, s_d, vt_d = np.linalg.svd(x_d, full_matrices=False)
                kp_d = s_d > s_d.max(initial=0.0) * np.finfo(float).eps * max(x_d.shape)
                q_d = u_d[:, kp_d]
                dual_d = (vt_d[kp_d] @ c_d) / s_d[kp_d]
                for g_i in np.flatnonzero(crossed_tr):
                    row_g = Y[g_i : g_i + 1]
                    vals_g = row_g.toarray().ravel() if hasattr(row_g, "toarray") else np.asarray(row_g).ravel()
                    neutral_crossed[g_i] = unbounded_contrast(
                        q_d, vals_g > 0, float(np.sign(lfc_raw_tr[g_i])) * dual_d
                    )
            sc_ok = tr_ok & (~neutral_crossed) & np.isfinite(p_sc_old)
            if np.any(sc_ok):
                if gamma_scale_eff == 0.0 and float(mu_scale_shift) == 0.0:
                    p_sc_new[sc_ok] = p_comp[sc_ok]
                else:
                    p_sc_new[sc_ok] = np.asarray(
                        mccarthy_smyth_treat_p(
                            lfc_raw_tr[sc_ok],
                            se_comp_scale[sc_ok],
                            df_eff[sc_ok],
                            lfc_threshold=tau_f,
                            gamma_scale=gamma_scale_eff,
                            mu_scale_shift=mu_scale_shift,
                            n_threads=n_threads,
                            use_native=(str(backend).lower() != "python"),
                        ),
                        dtype=np.float64,
                    )
            p_sc_new[neutral_crossed] = 1.0
            sc = dict(sc)
            sc["p_scale"] = p_sc_new
            # Recompute gamma_star using exact McCarthy-Smyth TREAT breakpoint
            gs_new = np.asarray(gamma_star, dtype=np.float64).copy()
            gs_new[neutral_crossed] = 0.0
            if np.any(sc_ok):
                gs_new[sc_ok] = treat_gamma_star(
                    lfc_raw_tr[sc_ok],
                    se_comp_scale[sc_ok],
                    df_eff[sc_ok],
                    lfc_threshold=tau_f,
                    mu_scale_shift=float(mu_scale_shift),
                    n_threads=n_threads,
                    use_native=(str(backend).lower() != "python"),
                )
            gamma_star = gs_new
    ihw_info: dict[str, object] | None = None
    np_lfdr_info: dict[str, object] | None = None
    ortho_multi_info: dict[str, object] | None = None
    use_np = (fdr_method == "np_lfdr") or (fdr_method == "bh" and ortho_multi == "on")

    if fdr_method == "ihw":
        assert cov_ihw is not None
        ihw_comp = ihw_adjust(p_comp, cov_ihw, alpha=ihw_alpha_f, testable=testable)
        ihw_scale = ihw_adjust(sc["p_scale"], cov_ihw, alpha=ihw_alpha_f, testable=testable)
        q_comp = ihw_comp["q_ihw"]
        q_scale = ihw_scale["q_ihw"]
        ihw_info = {"comp": ihw_comp, "scale": ihw_scale}
    elif use_np:
        row_valid_om = np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
        if log_offset_eff is not None:
            _off_om = np.asarray(log_offset_eff, dtype=np.float64)
            if _off_om.ndim == 2 and _off_om.shape == Y.shape:
                row_valid_om = row_valid_om & np.all(np.isfinite(_off_om), axis=1)
            elif _off_om.ndim == 1 and _off_om.shape == (Y.shape[1],) and not np.all(np.isfinite(_off_om)):
                row_valid_om[:] = False
        om_feat = compute_ortho_multi_features(
            Y,
            X_use,
            c_vec,
            log_offset=log_offset_eff,
            clusters=clusters,
            valid_mask=row_valid_om,
            ortho_multi=ortho_multi,
        )
        if fdr_method == "bh" and not bool(om_feat["active"]):
            # Exact 0.0-ULP no-op on 2-group contrasts (and 2-group + nuisance designs)
            q_comp = np.where(
                (~testable) & np.isfinite(p_comp),
                1.0,
                bh_adjust(np.where(testable, p_comp, np.nan)),
            )
            q_scale = np.where(
                (~testable) & np.isfinite(sc["p_scale"]),
                1.0,
                bh_adjust(np.where(testable, sc["p_scale"], np.nan)),
            )
            ortho_multi_info = {
                "active": False,
                "r_aux": 0,
                "ortho_overlap": False,
                "max_beta_norm": 0.0,
                "null_budget": 1.0,
                "directional_active": False,
                "mode": ortho_multi,
            }
        else:
            lfc_raw_np = np.asarray(fit_c["lfc_log2"], dtype=np.float64)
            if math.isfinite(tau_f) and tau_f > 0.0:
                with np.errstate(divide="ignore", invalid="ignore"):
                    t_comp_np = np.where(
                        testable,
                        np.sign(lfc_raw_np) * np.maximum(np.abs(lfc_raw_np) - tau_f, 0.0)
                        / np.maximum(se_comp_pure, 1e-12),
                        0.0,
                    )
            else:
                t_comp_np = t_stat
            np_comp = np_lfdr_adjust(
                t_comp_np,
                df_eff,
                p_comp,
                blind_se=om_feat["blind_se"],
                covariates=om_feat["cov_base"],
                ortho_U=om_feat["U"],
                ortho_valid=om_feat["om_valid"],
                alpha=ihw_alpha_f,
                high_disp=float(om_feat["high_disp"]),
                testable=testable,
            )
            lfc_adj = np.asarray(sc["lfc_adjusted_log2"], dtype=np.float64)
            se_tot = np.asarray(sc["se_total_log2"], dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                t_scale = np.where(
                    testable,
                    np.sign(lfc_adj) * np.maximum(np.abs(lfc_adj) - float(lfc_threshold), 0.0)
                    / np.maximum(se_tot, 1e-12),
                    0.0,
                )
            np_scale = np_lfdr_adjust(
                t_scale,
                df_eff,
                sc["p_scale"],
                blind_se=om_feat["blind_se"],
                covariates=om_feat["cov_base"],
                ortho_U=om_feat["U"],
                ortho_valid=om_feat["om_valid"],
                alpha=ihw_alpha_f,
                high_disp=float(om_feat["high_disp"]),
                testable=testable,
            )
            q_comp = np.where((~testable) & np.isfinite(p_comp), 1.0, np_comp["q_np"])
            q_scale = np.where((~testable) & np.isfinite(sc["p_scale"]), 1.0, np_scale["q_np"])
            np_lfdr_info = {"comp": np_comp, "scale": np_scale}
            ortho_multi_info = {
                "active": bool(om_feat["active"]),
                "r_aux": int(om_feat["r_aux"]),
                "ortho_overlap": bool(om_feat["ortho_overlap"]),
                "max_beta_norm": float(np_comp["max_beta_norm"]),
                "null_budget": float(np_comp["null_budget"]),
                "directional_active": bool(np_comp["directional_active"]),
                "mode": ortho_multi,
            }
    else:
        q_comp = np.where(
            (~testable) & np.isfinite(p_comp),
            1.0,
            bh_adjust(np.where(testable, p_comp, np.nan)),
        )
        q_scale = np.where(
            (~testable) & np.isfinite(sc["p_scale"]),
            1.0,
            bh_adjust(np.where(testable, sc["p_scale"], np.nan)),
        )

    if shrink_mode == "ash":
        ash = asymmetric_ash_shrink(
            np.where(testable, sc["lfc_adjusted_log2"], np.nan),
            np.where(testable, sc["se_total_log2"], np.nan),
            fit_c["df_eff"],
            n_threads=n_threads,
            use_native=(backend != "python"),
        )
        lfsr_ash = np.where(testable, ash["lfsr"], np.where(np.isfinite(p_comp), 0.5, np.nan))
        # Exact tie-aware Stephens cumulative mean s-value: s_{(i)} = (1/i) sum_{j<=i} lfsr_{(j)}
        s_val_ash = np.where(np.isfinite(p_comp), 0.5, np.nan)
        fit_idx = np.flatnonzero(testable & np.isfinite(lfsr_ash))
        if fit_idx.size > 0:
            lr_v = lfsr_ash[fit_idx]
            order_lr = np.argsort(lr_v, kind="mergesort")
            lr_s = lr_v[order_lr]
            cum_m = np.cumsum(lr_s) / np.arange(1, lr_s.size + 1, dtype=np.float64)
            if lr_s.size > 1:
                tie_end = np.empty(lr_s.size, dtype=bool)
                tie_end[:-1] = lr_s[:-1] != lr_s[1:]
                tie_end[-1] = True
                end_pos = np.flatnonzero(tie_end)
                grp_id = np.searchsorted(end_pos, np.arange(lr_s.size))
                cum_m = cum_m[end_pos[grp_id]]
            sv_fit = np.empty_like(lr_v)
            sv_fit[order_lr] = cum_m
            s_val_ash[fit_idx] = sv_fit
        shrink = {
            "lfc_shrunk_log2": ash["lfc_shrunk_log2"],
            "s_value": s_val_ash,
            "post_sd_log2": ash["post_sd_log2"],
            "lfsr": lfsr_ash,
        }
    else:
        shrink = adaptive_cauchy_shrinkage(
            sc["lfc_adjusted_log2"],
            sc["se_total_log2"],
            lfc_threshold=lfc_threshold,
            testable=testable,
            n_threads=n_threads,
        )
    emp_null = efron_empirical_null(p_comp, fit_c["lfc_log2"], testable=testable, n_threads=n_threads)
    lfc_shrunk_out = np.where(testable | (~np.isfinite(p_comp)), shrink["lfc_shrunk_log2"], 0.0)
    # Surface untestable standard errors cleanly as NaN (internal fit['se_log2'] preserves sentinel)
    se_comp_out = np.where(testable, se_comp_pure, np.nan)
    se_total_out = np.where(testable, sc["se_total_log2"], np.nan)
    return {
        "lfc_log2": sc["lfc_adjusted_log2"],
        "lfc_shrunk_log2": lfc_shrunk_out,
        "se_comp_log2": se_comp_out,
        "se_total_log2": se_total_out,
        "t_stat": t_stat,
        "df_eff": fit_c["df_eff"],
        "testable": testable.copy(),
        "p_comp": p_comp,
        "q_comp": q_comp,
        "p_scale": sc["p_scale"],
        "q_scale": q_scale,
        "ihw_info": ihw_info,
        "np_lfdr_info": np_lfdr_info,
        "ortho_multi_info": ortho_multi_info,
        "s_value": shrink["s_value"],
        "lfsr": shrink.get("lfsr", shrink["s_value"]),
        "gamma_scale": gamma_scale_eff,
        "gamma_star": gamma_star,
        "empirical_null": emp_null,
    }


def run_de(
    counts: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray | Mapping[str, np.ndarray] | None = None,
    groups: np.ndarray | str | None = None,
    clusters: np.ndarray | None = None,
    log_offset: np.ndarray | None = None,
    anchor_mask: np.ndarray | None = None,
    norm_method: str = "unbiased",
    c_huber: float = 1.8,
    gamma_scale: float = 0.25,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
    use_sample_weights: bool = True,
    add_pca_be: bool = False,
    n_perm_cert: int = 0,
    case_mask: np.ndarray | None = None,
    ctrl_mask: np.ndarray | None = None,
    col_names: list[str] | None = None,
    backend: str = "auto",
    max_iter: int = 50,
    tol: float = 1e-6,
    eb_small_n_threshold: float = 30.0,
    n_threads: int = 0,
    fast_moments: bool = True,
    size_factors: np.ndarray | None = None,
    negative_control_mask: np.ndarray | None = None,
    unorthogonalize: bool = False,
    eb_mode: str = "auto",
    allow_underdispersion: bool = False,
    fdr_method: str = "bh",
    ihw_alpha: float = 0.05,
    check_latent_clusters: bool | str = "auto",
    shrinkage: str = "cauchy",
    contrasts: np.ndarray | Mapping[str, np.ndarray] | None = None,
    ortho_multi: str = "auto",
    min_df_perp: int = 20,
    estimand: str = "arithmetic",
) -> dict[str, object]:
    """Run differential expression with diagnostics and calibration.

    Accepts either a single 1-D ``contrast`` vector of length ``F`` or a multi-contrast
    specification via ``contrasts`` (or a 2-D ``(Q, F)`` matrix / ``dict[str, 1-D vec]``
    passed to ``contrast``). The default ``eb_mode="auto"`` uses robust two-sided
    moderation for independent samples and upward-only moderation for repeated
    clusters. Contrasts share an IRLS fit only when their fitting options agree.

    With add_pca_be=True, skip factor estimation below min_df_perp residual
    degrees of freedom (default 20, zero disables the guard). For estimated
    alignment uncertainty use run_de_cross_fitted_pcabe with joint_fisher=True.

    Size factors specify relative exposures. Their log offsets are centered
    across samples. An explicit log_offset is used in its supplied units.
    """
    from ._identifiers import _offset_row_fingerprint, _raw_scalar_tuple, _unique_str_labels

    if not isinstance(estimand, str) or estimand.strip().lower() not in ("arithmetic", "geometric"):
        raise ValueError(f"estimand must be 'arithmetic' or 'geometric', got {estimand!r}.")
    tau_chk = float(lfc_threshold)
    if (not math.isfinite(tau_chk)) or tau_chk < 0.0:
        raise ValueError(f"lfc_threshold must be finite and >= 0.0, got {lfc_threshold!r}.")
    estimand_mode = estimand.strip().lower()
    if estimand_mode == "geometric":
        if str(fdr_method).strip().lower() == "ihw":
            raise ValueError(
                "estimand='geometric' supports fdr_method='bh' or 'np_lfdr' (with ortho_multi='on'/'auto'); "
                "fdr_method='ihw' is supported on estimand='arithmetic'."
            )
        if bool(add_pca_be):
            raise ValueError("add_pca_be=True is supported on estimand='arithmetic', not estimand='geometric'.")
        if negative_control_mask is not None or anchor_mask is not None:
            raise ValueError("negative_control_mask/anchor_mask are supported on estimand='arithmetic', not estimand='geometric'.")
        if str(shrinkage).strip().lower() == "ash":
            raise ValueError("shrinkage='ash' is supported on estimand='arithmetic', not estimand='geometric'.")
        counts_geom = counts.toarray() if hasattr(counts, "toarray") else counts
        nm_geom = "tmm" if str(norm_method).strip().lower() in ("unbiased", "tmm") else str(norm_method).strip().lower()
        return run_log_wls_de(
            counts=np.asarray(counts_geom, dtype=np.float64),
            X=np.asarray(X, dtype=np.float64),
            contrast=contrast,
            contrasts=contrasts,
            clusters=clusters,
            norm_method=nm_geom,
            size_factors=size_factors,
            log_offset=log_offset,
            c_huber=("adaptive" if c_huber == 1.8 else c_huber),
            lfc_threshold=lfc_threshold,
            gamma_scale=gamma_scale,
            mu_scale_shift=mu_scale_shift,
            fdr_method=str(fdr_method).strip().lower(),
            ortho_multi=ortho_multi,
            ihw_alpha=ihw_alpha,
            n_threads=n_threads,
        )

    _is_df_counts = hasattr(counts, "iloc") and hasattr(counts, "index") and hasattr(counts, "columns")
    _df_gene_ids_raw = _raw_scalar_tuple(counts.index) if _is_df_counts else None
    _df_sample_ids_raw = _raw_scalar_tuple(counts.columns) if _is_df_counts else None
    _df_gene_ids = _unique_str_labels(_df_gene_ids_raw) if _df_gene_ids_raw is not None else None
    _df_sample_ids = _unique_str_labels(_df_sample_ids_raw) if _df_sample_ids_raw is not None else None
    Y = np.asarray(counts, dtype=np.float64)
    X_use = np.asarray(X, dtype=np.float64)
    if Y.ndim != 2 or not Y.shape[1] or X_use.ndim != 2 or X_use.shape[0] != Y.shape[1]:
        raise ValueError("Counts require at least one sample and one design row per sample.")
    if not np.all(np.isfinite(X_use)):
        raise ValueError("Design matrix X must contain only finite values (no NaN or Inf).")
    if Y.size > 0:
        bad_y = (~np.isfinite(Y)) | (Y < 0.0)
        if bool(np.any(bad_y)):
            n_bad_rows = int(np.sum(np.any(bad_y, axis=1)))
            warnings.warn(
                f"counts Y contains negative or non-finite values in {n_bad_rows} of {Y.shape[0]} "
                f"row(s); affected rows will be masked as testable=False.",
                UserWarning,
                stacklevel=2,
            )

    is_multi, c_parsed, contrast_names = _parse_run_de_contrasts(
        contrast, contrasts, X_use.shape[1]
    )
    if is_multi:
        C_use = c_parsed
        c_use = C_use[0]
        if case_mask is not None or ctrl_mask is not None:
            raise ValueError(
                "case_mask/ctrl_mask subpopulation driver analysis is only supported for "
                "single-contrast run_de(); invoke it on an individual contrast."
            )
        if int(n_perm_cert) > 0:
            raise ValueError(
                "n_perm_cert > 0 permutation calibration certificate is only supported for "
                "single-contrast run_de()."
            )
    else:
        c_use = c_parsed
        C_use = None

    nc_full = None
    if negative_control_mask is not None:
        from ._identifiers import _validate_bool_mask
        nc_full = _validate_bool_mask(negative_control_mask, "negative_control_mask", Y.shape[0])
    eb_mode_auto = eb_mode == "auto"
    if eb_mode not in ("auto", "upward_safe", "two_sided", "robust_two_sided", "matrix_eb"):
        raise ValueError(
            f"eb_mode must be 'auto', 'upward_safe', 'two_sided', 'robust_two_sided', or 'matrix_eb', got {eb_mode!r}."
        )
    if not isinstance(allow_underdispersion, (bool, np.bool_)):
        raise TypeError(f"allow_underdispersion must be a bool, got {type(allow_underdispersion).__name__}.")
    allow_underdispersion = bool(allow_underdispersion)
    if not isinstance(fdr_method, str) or fdr_method not in ("bh", "ihw", "np_lfdr"):
        raise ValueError(f"fdr_method must be 'bh', 'ihw', or 'np_lfdr', got {fdr_method!r}.")
    if not isinstance(ortho_multi, str) or ortho_multi not in ("off", "auto", "on"):
        raise ValueError(f"ortho_multi must be 'off', 'auto', or 'on', got {ortho_multi!r}.")
    if fdr_method == "ihw" and ortho_multi == "on":
        raise ValueError(
            "ortho_multi='on' cannot be combined with fdr_method='ihw'; "
            "use fdr_method='np_lfdr' or fdr_method='bh'."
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
    if not isinstance(shrinkage, str) or shrinkage.strip().lower() not in ("cauchy", "ash"):
        raise ValueError(f"shrinkage must be 'cauchy' or 'ash', got {shrinkage!r}.")
    shrink_mode = shrinkage.strip().lower()
    if shrink_mode == "ash" and float(lfc_threshold) > 0.0:
        raise ValueError(
            "shrinkage='ash' currently supports lfc_threshold=0.0; "
            "use shrinkage='cauchy' for nonzero lfc_threshold."
        )
    nm = normalize_norm_method(norm_method, allow_extended=True)

    # Layer 1a: Normalization & Molania library-size audit
    hodge_info: dict[str, object] | None = None
    if size_factors is not None:
        sf_in = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if sf_in.shape != (Y.shape[1],):
            raise ValueError(f"size_factors length ({sf_in.shape[0]}) must match N={Y.shape[1]} samples.")
        if not np.all(np.isfinite(sf_in)) or np.any(sf_in <= 0.0):
            raise ValueError("size_factors must be finite and strictly positive.")
        sf = sf_in
    elif nm == "mor":
        sf = median_of_ratios_size_factors(Y, anchor_mask=anchor_mask)
    elif nm == "library_size":
        sf = library_size_factors(Y, anchor_mask=anchor_mask)
    elif nm == "mode":
        sf = mode_size_factors(Y)
    elif nm == "hodge":
        keep_h, inv_h = None, None
        if clusters is not None:
            cl_h = _validate_unit_ids(clusters, "clusters")
            _, cl_h_inv, cl_h_cnt = np.unique(cl_h, return_inverse=True, return_counts=True)
            if int(cl_h_cnt.size) < int(Y.shape[1]) and int(np.gcd.reduce(cl_h_cnt)) > 1:
                from ._nb_copies import _classes, _selection

                valid_h = np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
                h_fields = [cl_h_inv, X_use]
                if np.any(valid_h):
                    h_fields.append(Y[valid_h].T)
                keep_h, inv_h = _selection(_classes(h_fields))
        if keep_h is not None and inv_h is not None:
            hodge_info_red = pairwise_hodge_size_factors(
                Y[:, keep_h],
                X=X_use[keep_h],
                n_threads=n_threads,
                use_native=(backend != "python"),
            )
            sf = np.asarray(hodge_info_red["size_factors"], dtype=np.float64)[inv_h]
            hodge_info = dict(hodge_info_red)
            hodge_info["size_factors"] = sf
            if "gamma" in hodge_info:
                hodge_info["gamma"] = np.asarray(hodge_info["gamma"], dtype=np.float64)[inv_h]
            if "L_d" in hodge_info:
                hodge_info["L_d"] = np.asarray(hodge_info["L_d"], dtype=np.float64)[inv_h]
            if "Sigma_gamma" in hodge_info:
                sg_red = np.asarray(hodge_info["Sigma_gamma"], dtype=np.float64)
                hodge_info["Sigma_gamma"] = sg_red[np.ix_(inv_h, inv_h)]
            if "phi_dg" in hodge_info:
                hodge_info["phi_dg"] = np.asarray(hodge_info["phi_dg"], dtype=np.float64)[inv_h]
        else:
            hodge_info = pairwise_hodge_size_factors(
                Y,
                X=X_use,
                n_threads=n_threads,
                use_native=(backend != "python"),
            )
            sf = np.asarray(hodge_info["size_factors"], dtype=np.float64)
    else:
        sf = dispersion_unbiased_size_factors(Y, anchor_mask=anchor_mask, n_threads=n_threads)
    log_sf = np.log(sf)
    log_sf -= log_sf.mean()
    lib_audit = molania_library_size_audit(Y, sf, log_size_factors=log_sf, n_threads=n_threads)
    off = log_sf
    if log_offset is not None:
        off = np.asarray(log_offset, dtype=np.float64)

    # Layer 2: Pre-flight collinearity gate + optional PCA-BE latent surrogate factors
    pca_info = None
    if add_pca_be:
        finite_rows = np.all(np.isfinite(Y) & (Y >= 0), axis=1)
        nc_aligned = nc_full[finite_rows] if nc_full is not None else None
        with np.errstate(divide="ignore"):
            log_counts = np.log(Y[finite_rows])
            log_norm = np.logaddexp(0., log_counts - log_sf) / np.log(2.)
        pca_info = pca_be_surrogate_factors(
            log_norm,
            design_X=X_use,
            contrast=C_use if is_multi else c_use,
            log_depth=log_sf,
            negative_control_mask=nc_aligned,
            unorthogonalize=unorthogonalize,
            min_df_perp=min_df_perp,
        )
        k_pc = int(pca_info["k_selected"])
        if k_pc > 0:
            X_use = np.hstack([X_use, pca_info["pcs"]])
            if is_multi:
                assert C_use is not None
                C_use = np.hstack([C_use, np.zeros((C_use.shape[0], k_pc), dtype=np.float64)])
            else:
                c_use = np.concatenate([c_use, np.zeros(k_pc, dtype=np.float64)])
            if col_names is not None:
                col_names = list(col_names) + [f"PC{j+1}" for j in range(k_pc)]
    preflight = confounding_preflight_gate(X_use, col_names=col_names)
    run_latent_check = (
        check_lc_mode is True
        or (
            check_lc_mode == "auto"
            and clusters is None
            and 12 <= Y.shape[1] <= 400
            and Y.shape[0] >= 50
        )
    )
    # Effective exposure scale aligned with model `off` (scale-invariant when explicit size_factors
    # or log_offset are supplied; preserves exact `sf` on the default path).
    off_arr = np.asarray(off, dtype=np.float64)
    if log_offset is None:
        sf_eff = sf if size_factors is None else np.exp(log_sf)
    elif off_arr.ndim == 1 and off_arr.shape == (Y.shape[1],) and np.all(np.isfinite(off_arr)):
        off_c = off_arr - float(np.mean(off_arr))
        sf_eff = np.exp(np.clip(off_c, -700.0, 700.0))
    else:
        sf_eff = None

    latent_clusters = None
    if run_latent_check:
        try:
            valid_lc = np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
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
                        A_norm, X_use, size_factors=np.ones(Y.shape[1], dtype=np.float64)
                    )
            elif sf_eff is not None:
                Y_lc = Y if bool(np.all(valid_lc)) else Y[valid_lc]
                if Y_lc.shape[0] > 0:
                    latent_clusters = detect_latent_clusters(Y_lc, X_use, size_factors=sf_eff)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            latent_clusters = None
    preflight["latent_clusters"] = latent_clusters

    # Resolve eb_mode="auto" AFTER off and X_use (including PCA-BE) are finalized,
    # matching run_robust_eb_multicontrast's exact whole-panel copy-collapse predicate.
    if eb_mode_auto:
        if clusters is None:
            independent = True
        else:
            cl_ids_auto = _validate_unit_ids(clusters, "clusters")
            _, cl_inv_auto, cl_counts_auto = np.unique(
                cl_ids_auto, return_inverse=True, return_counts=True
            )
            n_cl_auto = int(cl_counts_auto.size)
            if n_cl_auto == int(Y.shape[1]):
                independent = True
            elif int(np.gcd.reduce(cl_counts_auto)) > 1:
                from ._nb_copies import _classes, _selection

                fields_cp = [cl_inv_auto, X_use]
                if groups is not None and not isinstance(groups, str):
                    _, g_inv_cp = np.unique(
                        _validate_unit_ids(groups, "groups"), return_inverse=True
                    )
                    if g_inv_cp.shape[0] == Y.shape[1]:
                        fields_cp.append(g_inv_cp)
                design_cp = _classes(fields_cp)
                keep_cp, _ = _selection(design_cp)
                if keep_cp is not None and int(keep_cp.size) == n_cl_auto:
                    if off_arr.ndim == 2 and off_arr.shape == Y.shape:
                        off_fin = np.all(np.isfinite(off_arr), axis=1)
                    elif off_arr.ndim == 1 and off_arr.shape[0] == Y.shape[1]:
                        off_fin = np.full(Y.shape[0], bool(np.all(np.isfinite(off_arr))), dtype=bool)
                    else:
                        off_fin = np.zeros(Y.shape[0], dtype=bool)
                    valid_rows = np.all(np.isfinite(Y) & (Y >= 0.0), axis=1) & off_fin
                    joint_fields = [design_cp]
                    if off_arr.ndim == 1 and off_arr.shape[0] == Y.shape[1]:
                        joint_fields.append(off_arr)
                    elif off_arr.ndim == 2 and off_arr.shape == Y.shape and np.any(valid_rows):
                        joint_fields.append(off_arr[valid_rows].T)
                    if np.any(valid_rows):
                        joint_fields.append(Y[valid_rows].T)
                    keep_y, _ = _selection(_classes(joint_fields))
                    independent = keep_y is not None and int(keep_y.size) == n_cl_auto
                else:
                    independent = False
            else:
                independent = False
        eb_mode = "robust_two_sided" if independent else "upward_safe"

    # ------------------------------------------------------------------
    # Fit each distinct tier once. Q=1 follows the same path as every other row.
    mc = run_robust_eb_multicontrast(
        counts=Y, X=X_use, contrasts=C_use if is_multi else c_use, log_offset=off,
        groups=groups, clusters=clusters, c_huber=c_huber, use_sample_weights=use_sample_weights,
        eb_small_n_threshold=eb_small_n_threshold, eb_mode=eb_mode,
        allow_underdispersion=allow_underdispersion, max_iter=max_iter, tol=tol,
        fast_moments=fast_moments, n_threads=n_threads, backend=backend,
    )
    if is_multi:
        G, Q = Y.shape[0], C_use.shape[0]
        shared_fit = mc["fit"]
        cov_ihw_base = (
            _compute_cov_ihw(Y, sf, log_offset, size_factors, off_arr, sf_eff)
            if fdr_method == "ihw"
            else None
        )

        stacked_lfc = np.empty((G, Q), dtype=np.float64)
        stacked_shrunk = np.empty((G, Q), dtype=np.float64)
        stacked_se_comp = np.empty((G, Q), dtype=np.float64)
        stacked_se_total = np.empty((G, Q), dtype=np.float64)
        stacked_t_stat = np.empty((G, Q), dtype=np.float64)
        stacked_df_eff = np.empty((G, Q), dtype=np.float64)
        stacked_testable = np.empty((G, Q), dtype=bool)
        stacked_p_comp = np.empty((G, Q), dtype=np.float64)
        stacked_q_comp = np.empty((G, Q), dtype=np.float64)
        stacked_p_scale = np.empty((G, Q), dtype=np.float64)
        stacked_q_scale = np.empty((G, Q), dtype=np.float64)
        stacked_s_value = np.empty((G, Q), dtype=np.float64)
        stacked_lfsr = np.empty((G, Q), dtype=np.float64)
        stacked_gamma_star = np.empty((G, Q), dtype=np.float64)
        stacked_gamma_scale = np.empty(Q, dtype=np.float64)

        per_contrast: dict[str, dict[str, object]] = {}
        counts_fp_mc = _offset_row_fingerprint(Y)
        for r, cname in enumerate(contrast_names):
            c_r = C_use[r]
            fit_r = mc["fits"][r]
            gamma_scale_r = float(gamma_scale)
            hodge_diag_r: dict[str, object] | None = None
            sf_r = sf
            off_r = off
            cov_ihw_r = cov_ihw_base

            if hodge_info is not None and log_offset is None:
                fit_r, off_r, sf_r, gamma_scale_r, hodge_diag_r, cov_ihw_r = (
                    _run_hodge_stage_b_for_contrast(
                        fit_r,
                        Y,
                        X_use,
                        c_r,
                        off,
                        sf,
                        hodge_info=hodge_info,
                        gamma_scale=gamma_scale,
                        refit_groups=groups,
                        clusters=clusters,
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
                        fdr_method=fdr_method,
                        size_factors=size_factors,
                        cov_ihw=cov_ihw_base,
                    )
                )
            fin_r = _finalize_contrast_outputs(
                fit_r,
                Y,
                X_use,
                c_r,
                gamma_scale_eff=gamma_scale_r,
                mu_scale_shift=mu_scale_shift,
                lfc_threshold=lfc_threshold,
                fdr_method=fdr_method,
                ortho_multi=ortho_multi,
                ihw_alpha_f=ihw_alpha_f,
                cov_ihw=cov_ihw_r,
                log_offset_eff=off_r,
                clusters=clusters,
                shrink_mode=shrink_mode,
                n_threads=n_threads,
                backend=backend,
            )
            fin_r["hodge_gauge"] = hodge_diag_r
            fin_r["size_factors"] = sf_r
            fin_r["fit"] = fit_r
            off_r_arr = np.asarray(off_r, dtype=np.float64)
            cl_preserved = (
                None
                if clusters is None
                else (tuple(clusters.tolist()) if isinstance(clusters, np.ndarray) else tuple(clusters))
            )
            grp_preserved = (
                fit_r.get("groups_effective")
                if fit_r.get("groups_effective") is not None
                else (
                    None
                    if isinstance(groups, str) or groups is None
                    else (tuple(groups.tolist()) if isinstance(groups, np.ndarray) else tuple(groups))
                )
            )
            x_ro_r = np.array(X_use, dtype=np.float64, copy=True)
            x_ro_r.setflags(write=False)
            c_ro_r = np.array(c_r, dtype=np.float64, copy=True)
            c_ro_r.setflags(write=False)
            off_1d_r = None
            off_fp_r = None
            if off_r_arr.ndim == 1:
                off_1d_r = np.array(off_r_arr, dtype=np.float64, copy=True)
                off_1d_r.setflags(write=False)
            elif off_r_arr.ndim == 2:
                off_fp_r = _offset_row_fingerprint(off_r_arr)
            fin_r["_receipt_meta"] = {
                "modality": "bulk_rnaseq",
                "eb_mode": eb_mode,
                "X": x_ro_r,
                "contrast": c_ro_r,
                "counts_fp": counts_fp_mc,
                "log_offset": off_1d_r,
                "log_offset_is_2d": bool(off_r_arr.ndim == 2),
                "log_offset_2d_fp": off_fp_r,
                "offset_label_dependent": bool(hodge_info is not None and log_offset is None),
                "clusters": cl_preserved,
                "groups": grp_preserved,
                "groups_pooled": bool(np.asarray(fit_r["phi_group"]).shape[1] == 1),
                "c_huber": float(fit_r.get("c_huber_effective", c_huber)),
                "fast_moments": bool(fast_moments),
                "use_sample_weights": bool(fit_r.get("use_sample_weights_effective", use_sample_weights)),
                "allow_underdispersion": bool(allow_underdispersion),
                "mu_scale_shift": float(mu_scale_shift),
                "lfc_threshold": float(lfc_threshold),
                "gamma_scale": float(gamma_scale_r),
                "backend": str(backend),
                "contrast_name": cname,
                **({"gene_ids": _df_gene_ids, "gene_ids_raw": _df_gene_ids_raw} if _df_gene_ids is not None else {}),
                **({"sample_ids": _df_sample_ids, "sample_ids_raw": _df_sample_ids_raw} if _df_sample_ids is not None else {}),
            }
            per_contrast[cname] = fin_r

            stacked_lfc[:, r] = fin_r["lfc_log2"]
            stacked_shrunk[:, r] = fin_r["lfc_shrunk_log2"]
            stacked_se_comp[:, r] = fin_r["se_comp_log2"]
            stacked_se_total[:, r] = fin_r["se_total_log2"]
            stacked_t_stat[:, r] = fin_r["t_stat"]
            stacked_df_eff[:, r] = fin_r["df_eff"]
            stacked_testable[:, r] = fin_r["testable"]
            stacked_p_comp[:, r] = fin_r["p_comp"]
            stacked_q_comp[:, r] = fin_r["q_comp"]
            stacked_p_scale[:, r] = fin_r["p_scale"]
            stacked_q_scale[:, r] = fin_r["q_scale"]
            stacked_s_value[:, r] = fin_r["s_value"]
            stacked_lfsr[:, r] = fin_r["lfsr"]
            stacked_gamma_star[:, r] = fin_r["gamma_star"]
            stacked_gamma_scale[r] = gamma_scale_r

        return {
            "mode": "multi_contrast",
            "contrast_names": contrast_names,
            "contrasts": per_contrast,
            "lfc_log2": stacked_lfc,
            "lfc_shrunk_log2": stacked_shrunk,
            "se_comp_log2": stacked_se_comp,
            "se_total_log2": stacked_se_total,
            "t_stat": stacked_t_stat,
            "df_eff": stacked_df_eff,
            "testable": stacked_testable,
            "p_comp": stacked_p_comp,
            "q_comp": stacked_q_comp,
            "p_scale": stacked_p_scale,
            "q_scale": stacked_q_scale,
            "ortho_multi_info": {
                cname: per_contrast[cname].get("ortho_multi_info") for cname in contrast_names
            }
            if ((fdr_method == "np_lfdr") or (fdr_method == "bh" and ortho_multi == "on"))
            else None,
            "s_value": stacked_s_value,
            "lfsr": stacked_lfsr,
            "gamma_scale": stacked_gamma_scale,
            "gamma_star": stacked_gamma_star,
            "size_factors": sf,
            "lib_audit": lib_audit,
            "preflight": preflight,
            "pca_be": pca_info,
            "subpopulation": None,
            "calibration_certificate": None,
            "fit": shared_fit,
        }

    # ------------------------------------------------------------------
    # Single-Contrast Path
    # ------------------------------------------------------------------
    fit = mc["fit"]

    # Layer 3b: Safe Stage B Contrast-Space Compositional Refinement (only when norm_method="hodge")
    gamma_scale_eff = float(gamma_scale)
    hodge_diag: dict[str, object] | None = None
    cov_ihw: np.ndarray | None = None
    if hodge_info is not None and log_offset is None:
        fit, off, sf, gamma_scale_eff, hodge_diag, cov_ihw = _run_hodge_stage_b_for_contrast(
            fit,
            Y,
            X_use,
            c_use,
            off,
            sf,
            hodge_info=hodge_info,
            gamma_scale=gamma_scale,
            refit_groups=groups,
            clusters=clusters,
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
            fdr_method=fdr_method,
            size_factors=size_factors,
        )

    # Layer 1b + 4: Analytical scale-uncertainty propagation, gamma_star, shrinkage, empirical null
    if fdr_method == "ihw" and cov_ihw is None:
        cov_ihw = _compute_cov_ihw(
            Y,
            sf,
            log_offset,
            size_factors,
            np.asarray(off, dtype=np.float64),
            sf if (hodge_info is not None and log_offset is None) else sf_eff,
        )
    fin = _finalize_contrast_outputs(
        fit,
        Y,
        X_use,
        c_use,
        gamma_scale_eff=gamma_scale_eff,
        mu_scale_shift=mu_scale_shift,
        lfc_threshold=lfc_threshold,
        fdr_method=fdr_method,
        ortho_multi=ortho_multi,
        ihw_alpha_f=ihw_alpha_f,
        cov_ihw=cov_ihw,
        log_offset_eff=off,
        clusters=clusters,
        shrink_mode=shrink_mode,
        n_threads=n_threads,
        backend=backend,
    )

    subpop = None
    if case_mask is not None or ctrl_mask is not None:
        subpop = detect_subpopulation_drivers(Y, sf, case_mask, ctrl_mask, fit["lfc_log2"],
                                              log_size_factors=off, clusters=clusters)

    perm_cert = None
    if n_perm_cert > 0:
        perm_cert = permutation_calibration_certificate(
            counts=Y,
            X=X_use,
            log_offset=off,
            contrast=c_use,
            fit_fn=lambda yc, xc, oc, cc, clusters=None: fit_huber_nb_glm(
                yc,
                xc,
                oc,
                cc,
                groups=groups,
                clusters=clusters,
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
            ),
            n_perm=n_perm_cert,
            clusters=clusters,
        )
        if (fdr_method in ("ihw", "np_lfdr") or ortho_multi == "on") and isinstance(perm_cert, dict):
            perm_cert["fdr_method"] = "bh"
            perm_cert["target_alpha"] = 0.05
            perm_cert["note"] = (
                "Permutation calibration certificate evaluates unweighted BH at alpha=0.05, "
                "not cross-fitted IHW or NP-lfdr-BH."
            )

    off_fin_arr = np.asarray(off, dtype=np.float64)
    cl_preserved_s = (
        None
        if clusters is None
        else (tuple(clusters.tolist()) if isinstance(clusters, np.ndarray) else tuple(clusters))
    )
    grp_preserved_s = (
        fit.get("groups_effective")
        if fit.get("groups_effective") is not None
        else (
            None
            if isinstance(groups, str) or groups is None
            else (tuple(groups.tolist()) if isinstance(groups, np.ndarray) else tuple(groups))
        )
    )
    x_ro_s = np.array(X_use, dtype=np.float64, copy=True)
    x_ro_s.setflags(write=False)
    c_ro_s = np.array(c_use, dtype=np.float64, copy=True)
    c_ro_s.setflags(write=False)
    off_1d_s = None
    off_fp_s = None
    if off_fin_arr.ndim == 1:
        off_1d_s = np.array(off_fin_arr, dtype=np.float64, copy=True)
        off_1d_s.setflags(write=False)
    elif off_fin_arr.ndim == 2:
        off_fp_s = _offset_row_fingerprint(off_fin_arr)
    return {
        "lfc_log2": fin["lfc_log2"],
        "lfc_shrunk_log2": fin["lfc_shrunk_log2"],
        "se_comp_log2": fin["se_comp_log2"],
        "se_total_log2": fin["se_total_log2"],
        "t_stat": fin["t_stat"],
        "df_eff": fin["df_eff"],
        "testable": fin["testable"],
        "p_comp": fin["p_comp"],
        "q_comp": fin["q_comp"],
        "p_scale": fin["p_scale"],
        "q_scale": fin["q_scale"],
        "ihw_info": fin["ihw_info"],
        "np_lfdr_info": fin["np_lfdr_info"],
        "ortho_multi_info": fin["ortho_multi_info"],
        "s_value": fin["s_value"],
        "lfsr": fin["lfsr"],
        "gamma_scale": fin["gamma_scale"],
        "gamma_star": fin["gamma_star"],
        "hodge_gauge": hodge_diag,
        "empirical_null": fin["empirical_null"],
        "size_factors": sf,
        "lib_audit": lib_audit,
        "preflight": preflight,
        "pca_be": pca_info,
        "subpopulation": subpop,
        "calibration_certificate": perm_cert,
        "fit": fit,
        "_receipt_meta": {
            "modality": "bulk_rnaseq",
            "eb_mode": eb_mode,
            "X": x_ro_s,
            "contrast": c_ro_s,
            "counts_fp": _offset_row_fingerprint(Y),
            "log_offset": off_1d_s,
            "log_offset_is_2d": bool(off_fin_arr.ndim == 2),
            "log_offset_2d_fp": off_fp_s,
            "offset_label_dependent": bool(hodge_info is not None and log_offset is None),
            "clusters": cl_preserved_s,
            "groups": grp_preserved_s,
            "groups_pooled": bool(np.asarray(fit["phi_group"]).shape[1] == 1),
            "c_huber": float(fit.get("c_huber_effective", c_huber)),
            "fast_moments": bool(fast_moments),
            "use_sample_weights": bool(fit.get("use_sample_weights_effective", use_sample_weights)),
            "allow_underdispersion": bool(allow_underdispersion),
            "mu_scale_shift": float(mu_scale_shift),
            "lfc_threshold": float(lfc_threshold),
            "gamma_scale": float(gamma_scale_eff),
            "backend": str(backend),
            **({"gene_ids": _df_gene_ids, "gene_ids_raw": _df_gene_ids_raw} if _df_gene_ids is not None else {}),
            **({"sample_ids": _df_sample_ids, "sample_ids_raw": _df_sample_ids_raw} if _df_sample_ids is not None else {}),
        },
    }
