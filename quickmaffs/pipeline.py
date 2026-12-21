"""High-level end-to-end pipeline tying together Layers 0-4 of quickmaffs."""
from __future__ import annotations

from collections.abc import Mapping
import math
import warnings

import numpy as np

from .confounding import confounding_preflight_gate, pca_be_surrogate_factors
from .huber_nb import fit_huber_nb_glm
from .ihw import ihw_adjust, independent_abundance_covariate
from .inference import (
    adaptive_cauchy_shrinkage,
    bh_adjust,
    detect_subpopulation_drivers,
    efron_empirical_null,
    permutation_calibration_certificate,
)
from .multicontrast import detect_latent_clusters, run_multicontrast_cr2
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
    res_all_dg: np.ndarray | None = None,
    W_all_dg: np.ndarray | None = None,
    kurt_cache: dict[bytes, tuple[float, float]] | None = None,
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

    # Overflow/underflow-safe column equilibration of X_use and c_arr in log space so
    # simultaneous (k * X, k * c) and per-column (X D, D c) rescalings leave (X_cu, c_cu, l_cu)
    # strictly invariant and preserve (X_use^+)^T c == s_pre * l_cu identically.
    col_peak = np.max(np.abs(X_use), axis=0)
    nz = np.isfinite(col_peak) & (col_peak > 0.0)
    if not np.any(nz) or np.any((~nz) & (c_arr != 0.0)):
        return fit_c, off, sf, gamma_scale_eff, None, cov_ihw

    pos_c = nz & (c_arr != 0.0)
    if not np.any(pos_c):
        return fit_c, off, sf, gamma_scale_eff, None, cov_ihw

    X_cu = np.zeros_like(X_use, dtype=np.float64)
    X_nz_pk = X_use[:, nz] / col_peak[nz][None, :]
    nz_unorm = np.linalg.norm(X_nz_pk, axis=0)
    X_cu[:, nz] = X_nz_pk / nz_unorm[None, :]
    log_col_norm = np.zeros(X_use.shape[1], dtype=np.float64)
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
        if res_all_dg is not None and W_all_dg is not None and kurt_cache is not None:
            tm_key = test_mask.tobytes()
            cached_k = kurt_cache.get(tm_key)
            if cached_k is None:
                cached_k = signal_free_kurtosis_and_geff(
                    res_all_dg[:, test_mask], W_all_dg[:, test_mask], X_use
                )
                kurt_cache[tm_key] = cached_k
            kappa4_d, geff_ratio = cached_k
        else:
            beta_mat = np.asarray(fit_out["beta"], dtype=np.float64)
            phi_g = np.asarray(fit_out["phi_group"], dtype=np.float64)
            eta_t = np.clip(beta_mat[test_mask] @ X_use.T + off_out[None, :], -25.0, 25.0)
            mu_t = np.exp(eta_t)
            phi_t = _phi_by_sample(phi_g, fit_out.get("groups_effective"), test_mask)
            with np.errstate(divide="ignore", invalid="ignore"):
                res_dg = ((Y[test_mask] - mu_t) / np.maximum(mu_t, 1e-12)).T
                W_dg = (mu_t / np.maximum(1.0 + phi_t * mu_t, 1e-12)).T
            kappa4_d, geff_ratio = signal_free_kurtosis_and_geff(res_dg, W_dg, X_use)
    else:
        kappa4_d, geff_ratio = 0.0, 1.0

    # Stage B is identifiable iff c^T beta_g is invariant to gene baseline abundance alpha_g * 1_N,
    # which holds iff 1_N^T l_cu == 0 (in which case v_dir_unit = l_cu / ptp(l_cu) is already
    # mean-zero with unit span and satisfies l^T v_dir_unit == c_scale identically).
    is_gauge_centered = (
        abs(float(np.sum(l_cu))) <= 1e-10 * math.sqrt(float(X_use.shape[0]) * l_cu_norm2)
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
            )
            delta_unit = float(sb_unit["delta_c"])
            stage_b_refit_ran = False
            if abs(delta_unit) * x1_span_unit > 1e-5:
                stage_b_refit_ran = True
                off_new = off_out - delta_unit * v_dir_unit
                off_new = off_new - float(np.mean(off_new))
                off_out = off_new
                sf_out = np.exp(np.clip(off_out, -50.0, 50.0))
                sf_out = sf_out / float(np.exp(np.mean(np.log(sf_out))))
                fit_out = fit_huber_nb_glm(
                    counts=Y,
                    X=X_use,
                    log_offset=off_out,
                    contrast=c_arr,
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
                )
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
    Sigma_g = np.asarray(hodge_info["Sigma_gamma"], dtype=np.float64) / max(geff_ratio, 1e-4)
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
    ihw_alpha_f: float,
    cov_ihw: np.ndarray | None,
    shrink_mode: str,
    n_threads: int,
    backend: str,
) -> dict[str, object]:
    """Run Layers 1b + 4 (scale propagation, FDR, shrinkage, empirical null) for one contrast."""
    p_comp = np.asarray(fit_c["p_raw"], dtype=np.float64)
    testable = np.asarray(fit_c["testable"], dtype=bool)
    t_stat = np.asarray(fit_c["t_stat"], dtype=np.float64)
    sc, gamma_star = scale_propagate_from_fit(
        fit_c, Y, X_use, c_vec, gamma_scale_eff, mu_scale_shift, lfc_threshold, n_threads
    )
    if fdr_method == "ihw":
        assert cov_ihw is not None
        ihw_comp = ihw_adjust(p_comp, cov_ihw, alpha=ihw_alpha_f, testable=testable)
        ihw_scale = ihw_adjust(sc["p_scale"], cov_ihw, alpha=ihw_alpha_f, testable=testable)
        q_comp = ihw_comp["q_ihw"]
        q_scale = ihw_scale["q_ihw"]
        ihw_info: dict[str, object] | None = {"comp": ihw_comp, "scale": ihw_scale}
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
        ihw_info = None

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
    se_comp_out = np.where(testable, sc["se_comp_log2"], np.nan)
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
    eb_mode: str = "upward_safe",
    allow_underdispersion: bool = False,
    fdr_method: str = "bh",
    ihw_alpha: float = 0.05,
    check_latent_clusters: bool | str = "auto",
    shrinkage: str = "cauchy",
    contrasts: np.ndarray | Mapping[str, np.ndarray] | None = None,
) -> dict[str, object]:
    """Run differential expression with diagnostics and calibration.

    Accepts either a single 1-D ``contrast`` vector of length ``F`` or a multi-contrast
    specification via ``contrasts`` (or a 2-D ``(Q, F)`` matrix / ``dict[str, 1-D vec]``
    passed to ``contrast``). In multi-contrast mode, normalization, preflight diagnostics,
    dispersion estimation, Huberized NB IRLS, and shared CR2 sandwich caches are computed
    once and reused across all ``Q`` contrasts with full scale propagation, IHW/BH FDR,
    shrinkage, and Stage B Hodge refinement per contrast.

    Size factors specify relative exposures. Their log offsets are centered
    across samples. An explicit log_offset is used in its supplied units.
    """
    from ._identifiers import _offset_row_fingerprint, _raw_scalar_tuple, _unique_str_labels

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
    if eb_mode not in ("upward_safe", "two_sided", "matrix_eb"):
        raise ValueError(
            f"eb_mode must be 'upward_safe', 'two_sided', or 'matrix_eb', got {eb_mode!r}."
        )
    if not isinstance(allow_underdispersion, (bool, np.bool_)):
        raise TypeError(f"allow_underdispersion must be a bool, got {type(allow_underdispersion).__name__}.")
    allow_underdispersion = bool(allow_underdispersion)
    if not isinstance(fdr_method, str) or fdr_method not in ("bh", "ihw"):
        raise ValueError(f"fdr_method must be 'bh' or 'ihw', got {fdr_method!r}.")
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

    # ------------------------------------------------------------------
    # Multi-Contrast Fast Path: fit GLM + shared CR2 caches ONCE!
    # ------------------------------------------------------------------
    if is_multi:
        assert C_use is not None
        G = Y.shape[0]
        Q = C_use.shape[0]
        mc = run_multicontrast_cr2(
            counts=Y,
            X=X_use,
            contrasts=C_use,
            log_offset=off,
            size_factors=None,
            groups=groups,
            clusters=clusters,
            c_huber=c_huber,
            use_sample_weights=use_sample_weights,
            eb_small_n_threshold=eb_small_n_threshold,
            eb_mode=eb_mode,
            matrix_eb=False,
            allow_underdispersion=allow_underdispersion,
            norm_method=nm,
            fit=None,
            max_iter=max_iter,
            tol=tol,
            fast_moments=fast_moments,
            n_threads=n_threads,
            backend=backend,
            _compute_omnibus=False,
        )
        shared_fit = mc["fit"]
        cov_ihw_base = (
            _compute_cov_ihw(Y, sf, log_offset, size_factors, off_arr, sf_eff)
            if fdr_method == "ihw"
            else None
        )

        # Precompute shared full-panel residuals/weights once if norm_method="hodge" Stage B is active
        res_all_dg: np.ndarray | None = None
        W_all_dg: np.ndarray | None = None
        kurt_cache: dict[bytes, tuple[float, float]] = {}
        if hodge_info is not None and log_offset is None and G > 0:
            beta_mat_s = np.asarray(shared_fit["beta"], dtype=np.float64)
            phi_g_s = np.asarray(shared_fit["phi_group"], dtype=np.float64)
            grp_eff_s = shared_fit.get("groups_effective")
            eta_all = np.clip(beta_mat_s @ X_use.T + off[None, :], -25.0, 25.0)
            mu_all = np.exp(eta_all)
            phi_all = _phi_by_sample(phi_g_s, grp_eff_s, None)
            with np.errstate(divide="ignore", invalid="ignore"):
                res_all_dg = ((Y - mu_all) / np.maximum(mu_all, 1e-12)).T
                W_all_dg = (mu_all / np.maximum(1.0 + phi_all * mu_all, 1e-12)).T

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
        refit_groups = (
            groups
            if groups is not None
            else (
                "pooled"
                if shared_fit.get("groups_effective") is None
                else shared_fit["groups_effective"]
            )
        )

        counts_fp_mc = _offset_row_fingerprint(Y)
        for r, cname in enumerate(contrast_names):
            c_r = C_use[r]
            fit_r: dict[str, object] = {
                "lfc_log2": mc["contrast_lfc_log2"][:, r],
                "se_log2": mc["contrast_se_log2"][:, r],
                "t_stat": mc["contrast_t_stat"][:, r],
                "df_eff": mc["contrast_df_eff"][:, r],
                "p_raw": mc["contrast_p_raw"][:, r],
                "testable": mc["contrast_testable"][:, r],
                "beta": shared_fit["beta"],
                "phi_group": shared_fit["phi_group"],
                "sample_weights": shared_fit["sample_weights"],
            }
            for _k in (
                "converged",
                "firth_converged",
                "is_separated",
                "groups_effective",
                "phi_raw_group",
                "cluster_weights",
                "cluster_rho",
                "n_clusters",
                "_origin_shift",
                "_copy_keep",
                "_copy_reduced_per_gene",
            ):
                if _k in shared_fit:
                    fit_r[_k] = shared_fit[_k]

            gamma_scale_r = float(gamma_scale)
            hodge_diag_r: dict[str, object] | None = None
            sf_r = sf
            off_r = off
            cov_ihw_r = cov_ihw_base
            hodge_refit_ran = False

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
                        refit_groups=refit_groups,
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
                        res_all_dg=res_all_dg,
                        W_all_dg=W_all_dg,
                        kurt_cache=kurt_cache,
                    )
                )
                hodge_refit_ran = bool(
                    isinstance(hodge_diag_r, dict)
                    and isinstance(hodge_diag_r.get("stage_b"), dict)
                    and hodge_diag_r["stage_b"].get("refit_applied", False)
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
                ihw_alpha_f=ihw_alpha_f,
                cov_ihw=cov_ihw_r,
                shrink_mode=shrink_mode,
                n_threads=n_threads,
                backend=backend,
            )
            fin_r["hodge_gauge"] = hodge_diag_r
            fin_r["size_factors"] = sf_r
            fin_r["fit"] = fit_r
            off_r_arr = np.asarray(off_r, dtype=np.float64)
            from .native_backend import native_available as _qm_native_available

            mc_used_native = (str(backend).lower() != "python") and _qm_native_available()
            # Python multi-contrast sandwich in multicontrast.py evaluates exact moments unless Hodge Stage B refit ran
            fm_r = bool(fast_moments) if (mc_used_native or hodge_refit_ran) else False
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
                "c_huber": float(c_huber),
                "fast_moments": fm_r,
                "use_sample_weights": bool(use_sample_weights),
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
    # Layer 3: Fisher-consistent Huberized Heteroskedastic NB + Clustered CR2/HC2 Sandwich
    fit = fit_huber_nb_glm(
        counts=Y,
        X=X_use,
        log_offset=off,
        contrast=c_use,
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
    )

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
        ihw_alpha_f=ihw_alpha_f,
        cov_ihw=cov_ihw,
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
        if fdr_method == "ihw" and isinstance(perm_cert, dict):
            perm_cert["fdr_method"] = "bh"
            perm_cert["target_alpha"] = 0.05
            perm_cert["note"] = (
                "Permutation calibration certificate evaluates unweighted BH at alpha=0.05, "
                "not cross-fitted IHW."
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
            "c_huber": float(c_huber),
            "fast_moments": bool(fast_moments),
            "use_sample_weights": bool(use_sample_weights),
            "allow_underdispersion": bool(allow_underdispersion),
            "mu_scale_shift": float(mu_scale_shift),
            "lfc_threshold": float(lfc_threshold),
            "gamma_scale": float(gamma_scale_eff),
            "backend": str(backend),
            **({"gene_ids": _df_gene_ids, "gene_ids_raw": _df_gene_ids_raw} if _df_gene_ids is not None else {}),
            **({"sample_ids": _df_sample_ids, "sample_ids_raw": _df_sample_ids_raw} if _df_sample_ids is not None else {}),
        },
    }
