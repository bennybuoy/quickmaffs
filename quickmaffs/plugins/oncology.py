"""First-Class Oncology Plugin for quickmaffs.

Addresses cancer-specific data-generating mechanisms verified in primary TCGA literature:
  1. Coupled Purity-Ploidy-Hypertranscription informed scale priors (Zatzman et al. 2022, PMC9683723;
     Cao et al. 2022, PMC9646498).
  2. Somatic DNA Copy-Number (CNV) & ploidy dosage offset decomposition (cis-CNV vs transcriptional DE).
  3. Calibrated Rare-Driver / Subclone Upper-Tail Enrichment testing (surfacing 2-15% amplified/fusion
     oncogenes instead of burying them under Huberization/Winsorization).
  4. Confined-Normal & Extreme-Asymmetry Guard (TCGA adjacent-normal batch confounding; Molania et al. 2022).
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from ..huber_nb import fit_huber_nb_glm
from ..inference import bh_adjust, detect_subpopulation_drivers
from .._identifiers import factor_ids, missing_id
from ..scale import (
    dispersion_unbiased_size_factors,
    library_size_factors,
    scale_propagate_from_fit,
)


from .._identifiers import _validate_bool_mask


def _chi2_sf_pure(x: float, dof: int) -> float:
    """Exact upper-tail chi-square survival P(X >= x) for all dof >= 1 (zero SciPy)."""
    if not (math.isfinite(x) and dof >= 1):
        return math.nan
    if x <= 0.0:
        return 1.0
    a = 0.5 * float(dof)
    xv = 0.5 * float(x)
    # High-dof Temme asymptotic (exact to <1e-13 for a >= 1e5, handles arbitrarily huge dof in O(1))
    if a >= 1.0e5:
        lam = xv / a
        if lam <= 0.0:
            return 1.0
        if abs(lam - 1.0) < 1e-7:
            d = lam - 1.0
            eta = d * (1.0 - d / 3.0 + 7.0 * d * d / 36.0 - 73.0 * d * d * d / 540.0)
        else:
            val = 2.0 * (lam - 1.0 - math.log(lam))
            eta = math.copysign(math.sqrt(max(val, 0.0)), lam - 1.0)
        z = eta * math.sqrt(0.5 * a)
        # Leading erfc + 1/a Temme correction
        erfc_part = 0.5 * math.erfc(z)
        if abs(eta) < 1e-5:
            c0 = -1.0 / 3.0 + eta / 12.0 - 23.0 * eta * eta / 540.0
        else:
            c0 = 1.0 / (lam - 1.0) - 1.0 / eta
        corr = math.exp(-z * z) * c0 / math.sqrt(2.0 * math.pi * a)
        return min(1.0, max(0.0, erfc_part + corr))

    log_pref = -xv + a * math.log(xv) - math.lgamma(a)
    max_iter = max(400, int(14.0 * math.sqrt(a) + 400))
    if xv < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(max_iter):
            ap += 1.0
            term *= xv / ap
            total += term
            if abs(term) <= abs(total) * 1e-15:
                break
        if total <= 0.0:
            return 1.0
        lp = log_pref + math.log(total)
        p_val = math.exp(lp) if lp > -745.0 else 0.0
        return min(1.0, max(0.0, 1.0 - p_val))

    fpmin = 1e-300
    b = xv + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b if abs(b) >= fpmin else 1.0 / fpmin
    h = d
    for i in range(1, max_iter + 1):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    if h <= 0.0:
        return 0.0
    lq = log_pref + math.log(h)
    q_val = math.exp(lq) if lq > -745.0 else 0.0
    return min(1.0, max(0.0, q_val))


def compute_tms_scale_offset(
    purity: np.ndarray,
    ploidy_tumor: np.ndarray,
    tms: np.ndarray | None = None,
    rnamp_fold: np.ndarray | None = None,
    is_tumor: np.ndarray | None = None,
    ploidy_normal: float = 2.0,
) -> dict[str, np.ndarray]:
    """Convert tumor purity (rho), ploidy (Psi_T), and hypertranscription (TmS or RNAmp)
    into sample-level biological total-mRNA scale factors W_n^perp and tumor transcript fraction pi_n.

    From Cao et al. 2022 (PMC9646498, Methods Eq. 1-2):
      S_T / S_N = TmS  (per haploid genome), so per-cell total RNA ratio is:
      R_cell = TmS * (Psi_T / Psi_N)   (or directly rnamp_fold * (Psi_T / Psi_N) for RNAmp per DNA copy).
    For a bulk tumor sample with DNA cell purity rho_n, total mRNA per cell relative to pure normal is:
      W_n^perp = (1 - rho_n) * 1.0 + rho_n * R_cell
    and the tumor-derived RNA transcript fraction (distinct from DNA purity rho_n!) is:
      pi_n = (rho_n * R_cell) / ((1 - rho_n) + rho_n * R_cell).
    """
    rho = np.clip(np.asarray(purity, dtype=np.float64), 0.0, 1.0)
    psi_t = np.maximum(np.asarray(ploidy_tumor, dtype=np.float64), 0.5)
    N = len(rho)
    if is_tumor is None:
        is_tumor = (rho > 0.0) | np.isnan(rho)
        psi_t = np.where(np.isnan(rho), np.nan, psi_t)
    else:
        is_tumor = _validate_bool_mask(is_tumor, "is_tumor", N)

    if tms is not None:
        r_per_haploid = np.maximum(np.asarray(tms, dtype=np.float64), 0.05)
    elif rnamp_fold is not None:
        r_per_haploid = np.maximum(np.asarray(rnamp_fold, dtype=np.float64), 0.05)
    else:
        # Default fallback if no TmS/RNAmp provided: ploidy-only DNA dosage scaling (TmS = 1)
        r_per_haploid = np.ones(N, dtype=np.float64)

    r_cell = r_per_haploid * (psi_t / ploidy_normal)
    # Normal samples have W_perp = 1.0 and pi = 0.0
    active = is_tumor & (rho != 0)
    tumor_rna = np.multiply(rho, r_cell, out=np.zeros_like(rho), where=active)
    w_perp = np.where(active, 1.0 - rho + tumor_rna, 1.0)
    pi_rna = tumor_rna / w_perp

    return {
        "biological_scale": w_perp,
        "log_biological_scale": np.log(np.maximum(w_perp, 1e-8)),
        "tumor_rna_fraction": pi_rna,
        "per_cell_rna_ratio": np.where(is_tumor, r_cell, 1.0),
    }


def build_cnv_dosage_offset(
    cn_total: np.ndarray,
    purity: np.ndarray,
    is_tumor: np.ndarray | None = None,
    ploidy_normal: float = 2.0,
) -> np.ndarray:
    """Build gene-by-sample natural-log DNA copy-number dosage offset for bulk tumor RNA-seq.

    In a bulk sample with cell purity rho_n and tumor local copy number CN_{gn},
    the effective DNA copy dosage per cell relative to diploid normal is:
      D_{gn} = ((1 - rho_n) * ploidy_normal + rho_n * CN_{gn}) / ploidy_normal.
    Adding log(D_{gn}) to the GLM offset decomposes total mRNA change into:
      total_lfc = cis_cnv_dosage_lfc + transcriptional_per_copy_lfc.
    """
    cn = np.maximum(np.asarray(cn_total, dtype=np.float64), 0.05)  # (G, N)
    rho = np.clip(np.asarray(purity, dtype=np.float64), 0.0, 1.0)
    if is_tumor is None:
        is_tumor = (rho > 0.0) | np.isnan(rho)
    else:
        is_tumor = _validate_bool_mask(is_tumor, "is_tumor", len(rho))
    eff_rho = np.where(is_tumor, rho, 0.0)[None, :]
    dosage = ((1.0 - eff_rho) * ploidy_normal + eff_rho * cn) / ploidy_normal
    return np.where(eff_rho == 0, 0.0, np.log(np.maximum(dosage, 0.05)))


def confined_normal_guard(
    is_tumor: np.ndarray,
    batch: np.ndarray,
) -> dict[str, object]:
    """Detect TCGA-style normal-batch confounding (e.g., all normals in 1 flow-cell chemistry)."""
    b = np.asarray(batch, dtype=object)
    t = _validate_bool_mask(is_tumor, "is_tumor", len(b))
    if isinstance(batch, np.ma.MaskedArray):
        raw_mask = np.asarray(np.ma.getmaskarray(batch), dtype=bool).reshape(-1)
    elif callable(getattr(batch, "isna", None)):
        raw_mask = np.asarray(batch.isna(), dtype=bool).reshape(-1)
    else:
        raw_mask = np.zeros(len(b), dtype=bool)
    complete = (~raw_mask) & np.array([not missing_id(v) for v in b], dtype=bool)
    b, t = b[complete], t[complete]
    uniq_b, b = factor_ids(b, "batch")
    tab = np.zeros((2, len(uniq_b)), dtype=np.int64)
    for j in range(len(uniq_b)):
        tab[0, j] = int(np.sum((~t) & (b == j)))
        tab[1, j] = int(np.sum(t & (b == j)))
    n_batches_with_normals = int(np.sum(tab[0] > 0))
    n_batches_with_tumors = int(np.sum(tab[1] > 0))
    overlap_batches = int(np.sum((tab[0] > 0) & (tab[1] > 0)))
    # Cramer's V (pure NumPy/math, zero SciPy dependency)
    if len(uniq_b) >= 2 and np.all(tab.sum(axis=1) > 0) and np.all(tab.sum(axis=0) > 0):
        obs_f = tab.astype(np.float64)
        n_tot = int(tab.sum())
        expected = np.outer(obs_f.sum(axis=1), obs_f.sum(axis=0)) / float(n_tot)
        diff = obs_f - expected
        chi2_stat = float(np.sum((diff * diff) / expected))
        dof = (tab.shape[0] - 1) * (tab.shape[1] - 1)
        if dof == 1:
            adj = np.maximum(np.abs(diff) - 0.5, 0.0)
            chi2_p_stat = float(np.sum((adj * adj) / expected))
        else:
            chi2_p_stat = chi2_stat
        p_val = _chi2_sf_pure(max(chi2_p_stat, 0.0), int(dof))
        cramers_v = float(np.sqrt(chi2_stat / max(n_tot * (min(tab.shape) - 1), 1)))
    else:
        p_val, cramers_v = 1.0, 0.0

    confined = (n_batches_with_normals <= 1 and n_batches_with_tumors >= 2) or (overlap_batches == 0)
    return {
        "n_missing_batch": int(np.count_nonzero(~complete)),
        "n_batches": len(uniq_b),
        "batches_with_normals": n_batches_with_normals,
        "batches_with_tumors": n_batches_with_tumors,
        "overlap_batches": overlap_batches,
        "cramers_v": cramers_v,
        "chi2_p": float(p_val),
        "confined_normal_warning": bool(confined or cramers_v > 0.4),
    }


def run_oncology_de(
    counts: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    is_tumor: np.ndarray,
    purity: np.ndarray | None = None,
    ploidy_tumor: np.ndarray | None = None,
    tms: np.ndarray | None = None,
    rnamp_fold: np.ndarray | None = None,
    cn_total: np.ndarray | None = None,
    batch: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    housekeeping_mask: np.ndarray | None = None,
    gamma_scale_uninformed: float = 0.25,
    gamma_scale_informed: float = 0.15,
    c_huber: float = 1.8,
    use_sample_weights: bool = True,
    backend: str = "auto",
    *,
    max_iter: int = 50,
    tol: float = 1e-6,
    n_threads: int = 0,
) -> dict[str, object]:
    """End-to-end Oncology Plugin DE analysis.

    - Uses housekeeping/diploid-neutral anchor normalization when provided (immune to global tumor asymmetry).
    - Incorporates coupled purity/ploidy/TmS/RNAmp informed scale offset when supplied. Only tightens
      residual scale uncertainty from `gamma_scale_uninformed` (default 0.25) to `gamma_scale_informed`
      (default 0.15) when per-sample non-constant `tms` or `rnamp_fold` measurements are provided;
      DNA purity + ploidy alone (e.g., constant or unity `tms=1.0`) leaves per-haploid hypertranscription
      unmeasured, emits a `UserWarning`, and keeps `gamma_scale_uninformed`.
    - When somatic copy-number matrix `cn_total` (G x N) is supplied, fits BOTH total transcriptional DE and
      CNV-dosage-adjusted per-DNA-copy DE, reporting `cis_cnv_lfc_log2` alongside `transcriptional_lfc_log2`.
    - Always runs the parallel rare-driver / subclone upper-tail enrichment test so 5-15% oncogene drivers
      are explicitly flagged alongside robust mean-shift DE.
    - Surfaces untestable standard errors (`se_log2`, `se_total_log2`, `transcriptional_se_*`) as `NaN`
      alongside top-level `testable` and `t_stat` masks (matching `run_de`).
    """
    from .._identifiers import _offset_row_fingerprint, _raw_scalar_tuple, _unique_str_labels

    _is_df_onc = hasattr(counts, "iloc") and hasattr(counts, "index") and hasattr(counts, "columns")
    _onc_gids_raw = _raw_scalar_tuple(counts.index) if _is_df_onc else None
    _onc_sids_raw = _raw_scalar_tuple(counts.columns) if _is_df_onc else None
    _onc_gids = _unique_str_labels(_onc_gids_raw) if _onc_gids_raw is not None else None
    _onc_sids = _unique_str_labels(_onc_sids_raw) if _onc_sids_raw is not None else None
    Y = np.asarray(counts, dtype=np.float64)
    G, N = Y.shape
    counts_fp_onc = _offset_row_fingerprint(Y)
    is_tumor = _validate_bool_mask(is_tumor, "is_tumor", N)

    # 1. Anchor normalization (dispersion-unbiased trimmed arithmetic ratio; housekeeping if supplied)
    sf_tech = dispersion_unbiased_size_factors(Y, anchor_mask=housekeeping_mask)

    # 2. Confined-normal batch guard
    normal_guard = confined_normal_guard(is_tumor, batch) if batch is not None else None

    # 3. Informed biological scale adjustment from purity + ploidy + TmS / RNAmp
    has_informed_scale = (purity is not None) and (ploidy_tumor is not None) and (
        tms is not None or rnamp_fold is not None
    )
    has_measured_rna_scale = False
    scale_info = None
    if has_informed_scale:
        p_f = np.asarray(purity, dtype=np.float64).reshape(-1)
        if len(p_f) != N or not np.all(np.isfinite(p_f[is_tumor])):
            raise ValueError(
                "Informed oncology scale inputs (purity, ploidy_tumor, tms/rnamp_fold) "
                "must have length N and be finite for all tumor samples."
            )
        active_tumor = is_tumor & (p_f > 0.0)
        scale_val = tms if tms is not None else rnamp_fold
        scale_val_f = np.asarray(scale_val, dtype=np.float64).reshape(-1)
        for arr_f in (np.asarray(ploidy_tumor, dtype=np.float64).reshape(-1), scale_val_f):
            if len(arr_f) != N or not np.all(np.isfinite(arr_f[active_tumor])):
                raise ValueError(
                    "Informed oncology scale inputs (purity, ploidy_tumor, tms/rnamp_fold) "
                    "must have length N and be finite for all nonzero-purity tumor samples."
                )
        scale_info = compute_tms_scale_offset(
            purity=purity,
            ploidy_tumor=ploidy_tumor,
            tms=tms,
            rnamp_fold=rnamp_fold,
            is_tumor=is_tumor,
        )
        if not np.all(np.isfinite(scale_info["log_biological_scale"])):
            raise ValueError(
                "Informed oncology scale inputs (purity, ploidy_tumor, tms/rnamp_fold) "
                "must be finite for all tumor samples."
            )
        # Only tighten gamma_scale when actual per-sample measured TmS/RNAmp varies across active tumors
        # after the compute_tms_scale_offset 0.05 floor. Ploidy-only DNA dosage scaling (e.g. tms=1.0,
        # constant placeholder, or singleton tumor) leaves per-haploid hypertranscription unmeasured and
        # must retain gamma_scale_uninformed (default 0.25).
        n_active_t = int(np.sum(active_tumor))
        if n_active_t >= 2:
            r_eff_t = np.maximum(scale_val_f[active_tumor], 0.05)
            has_measured_rna_scale = bool(float(np.ptp(r_eff_t)) > 1e-9)
        else:
            has_measured_rna_scale = False
        # Exact total-scale identity: E[Y_gn] = L_seq_n * (W_gn / W_n^perp)
        # where L_seq_n = sum_g Y_gn is raw sequencing depth (TSS), NOT trimmed/median ratio!
        lib_tss = library_size_factors(Y)
        log_offset_total = np.log(lib_tss) - scale_info["log_biological_scale"]
        if has_measured_rna_scale:
            gamma_use = gamma_scale_informed
        else:
            gamma_use = gamma_scale_uninformed
            warnings.warn(
                "run_oncology_de received constant or unity tms/rnamp_fold across active tumor samples "
                "(ploidy-only DNA dosage scaling leaves per-haploid hypertranscription unmeasured); "
                f"keeping gamma_scale={gamma_scale_uninformed:.3g} instead of tightening to "
                f"gamma_scale_informed={gamma_scale_informed:.3g}. Supply per-sample measured tms or "
                "rnamp_fold (or set gamma_scale_uninformed explicitly) to tighten scale uncertainty.",
                UserWarning,
                stacklevel=2,
            )
    else:
        if (purity is not None) and (ploidy_tumor is not None):
            warnings.warn(
                "run_oncology_de received purity and ploidy_tumor without tms or rnamp_fold; "
                "per-haploid hypertranscription is unmeasured, so anchor normalization and "
                f"gamma_scale={gamma_scale_uninformed:.3g} are retained.",
                UserWarning,
                stacklevel=2,
            )
        log_offset_total = np.log(sf_tech)
        gamma_use = gamma_scale_uninformed

    # 4. Primary robust heteroskedastic fit (groups = tumor vs normal)
    groups = is_tumor.astype(np.int64)
    fit_total = fit_huber_nb_glm(
        counts=Y,
        X=X,
        log_offset=log_offset_total,
        contrast=contrast,
        groups=groups,
        clusters=clusters,
        c_huber=c_huber,
        use_sample_weights=use_sample_weights,
        max_iter=max_iter,
        tol=tol,
        n_threads=n_threads,
        backend=backend,
    )

    sc_total, gamma_star = scale_propagate_from_fit(fit_total, Y, X, contrast, gamma_use)

    from ..native_backend import native_available as _onc_native_available

    onc_fast_moments = bool(str(backend).lower() != "python" and _onc_native_available())
    cl_preserved_onc = (
        None
        if clusters is None
        else (tuple(clusters.tolist()) if isinstance(clusters, np.ndarray) else tuple(clusters))
    )
    x_ro_onc = np.array(X, dtype=np.float64, copy=True)
    x_ro_onc.setflags(write=False)
    c_ro_onc = np.array(contrast, dtype=np.float64, copy=True).reshape(-1)
    c_ro_onc.setflags(write=False)
    off_tot_ro = np.array(log_offset_total, dtype=np.float64, copy=True)
    off_tot_ro.setflags(write=False)

    # 5. Optional Somatic CNV-dosage decomposition (per-DNA-copy transcriptional regulation)
    cnv_decomp = None
    if cn_total is not None and purity is not None:
        log_cnv_off = build_cnv_dosage_offset(cn_total, purity, is_tumor=is_tumor)
        cnv_median_shift = np.zeros(N, dtype=np.float64)
        if not has_informed_scale:
            # sf_tech already absorbs sample-level ploidy shift; center CNV dosage per sample so
            # tetraploid copy-neutral tumors do not incur a spurious -1.0 log2 global shift!
            eligible = np.all(np.isfinite(Y) & (Y >= 0), axis=1)
            for col_i in range(N):
                column = log_cnv_off[:, col_i]
                finite = eligible & np.isfinite(column)
                if finite.any():
                    med_v = float(np.median(column[finite]))
                    cnv_median_shift[col_i] = med_v
                    column -= med_v
        log_offset_per_copy = log_offset_total[None, :] + log_cnv_off
        fit_per_copy = fit_huber_nb_glm(
            counts=Y,
            X=X,
            log_offset=log_offset_per_copy,
            contrast=contrast,
            groups=groups,
            clusters=clusters,
            c_huber=c_huber,
            use_sample_weights=use_sample_weights,
            max_iter=max_iter,
            tol=tol,
            n_threads=n_threads,
            backend=backend,
        )
        sc_per_copy, gamma_star_per_copy = scale_propagate_from_fit(fit_per_copy, Y, X, contrast, gamma_use)
        testable_pc = np.asarray(fit_per_copy["testable"], dtype=bool)
        cnv_decomp = {
            "transcriptional_lfc_log2": fit_per_copy["lfc_log2"],
            "transcriptional_se_log2": np.where(testable_pc, fit_per_copy["se_log2"], np.nan),
            "transcriptional_se_total_log2": np.where(testable_pc, sc_per_copy["se_total_log2"], np.nan),
            "transcriptional_t_stat": fit_per_copy["t_stat"].copy(),
            "transcriptional_df_eff": fit_per_copy["df_eff"],
            "transcriptional_testable": testable_pc.copy(),
            "testable": testable_pc.copy(),
            "transcriptional_p_comp": fit_per_copy["p_raw"],
            "transcriptional_q_comp": bh_adjust(fit_per_copy["p_raw"]),
            "transcriptional_p_scale": sc_per_copy["p_scale"],
            "transcriptional_q_scale": bh_adjust(sc_per_copy["p_scale"]),
            "transcriptional_gamma_star": gamma_star_per_copy,
            "cis_cnv_lfc_log2": fit_total["lfc_log2"] - fit_per_copy["lfc_log2"],
            "fit": fit_per_copy,
            "_receipt_meta": {
                "modality": "bulk_oncology_per_copy",
                "X": x_ro_onc,
                "contrast": c_ro_onc,
                "counts_fp": counts_fp_onc,
                "log_offset": None,
                "log_offset_is_2d": True,
                "log_offset_2d_fp": _offset_row_fingerprint(log_offset_per_copy),
                "log_offset_base": off_tot_ro,
                "cnv_median_shift": cnv_median_shift.copy(),
                "offset_label_dependent": False,
                "clusters": cl_preserved_onc,
                "groups": (
                    fit_per_copy.get("groups_effective")
                    if fit_per_copy.get("groups_effective") is not None
                    else groups.copy()
                ),
                "groups_pooled": bool(np.asarray(fit_per_copy["phi_group"]).shape[1] == 1),
                "c_huber": float(c_huber),
                "fast_moments": onc_fast_moments,
                "use_sample_weights": bool(use_sample_weights),
                "allow_underdispersion": False,
                "mu_scale_shift": 0.0,
                "lfc_threshold": 0.0,
                "gamma_scale": float(gamma_use),
                "backend": str(backend),
                **({"gene_ids": _onc_gids, "gene_ids_raw": _onc_gids_raw} if _onc_gids is not None else {}),
                **({"sample_ids": _onc_sids, "sample_ids_raw": _onc_sids_raw} if _onc_sids is not None else {}),
            },
        }

    # 6. Parallel rare-driver / subclone upper-tail enrichment test
    subpop = None
    if np.sum(is_tumor) >= 5 and np.sum(~is_tumor) >= 5:
        # Use exact effective size factor matching the GLM offset (avoids double biological-scale division!)
        eff_sf = np.exp(log_offset_total)
        subpop = detect_subpopulation_drivers(
            counts=Y,
            size_factors=eff_sf,
            case_mask=is_tumor,
            ctrl_mask=~is_tumor,
            lfc_robust=fit_total["lfc_log2"],
        )

    testable_tot = np.asarray(fit_total["testable"], dtype=bool)
    return {
        "lfc_log2": fit_total["lfc_log2"],
        "se_log2": np.where(testable_tot, fit_total["se_log2"], np.nan),
        "se_total_log2": np.where(testable_tot, sc_total["se_total_log2"], np.nan),
        "t_stat": fit_total["t_stat"].copy(),
        "df_eff": fit_total["df_eff"],
        "testable": testable_tot.copy(),
        "p_comp": fit_total["p_raw"],
        "q_comp": bh_adjust(fit_total["p_raw"]),
        "p_scale": sc_total["p_scale"],
        "q_scale": bh_adjust(sc_total["p_scale"]),
        "gamma_used": gamma_use,
        "rna_scale_measured": bool(has_measured_rna_scale),
        "gamma_star": gamma_star,
        "scale_info": scale_info,
        "cnv_decomposition": cnv_decomp,
        "subpopulation": subpop,
        "normal_guard": normal_guard,
        "fit": fit_total,
        "_receipt_meta": {
            "modality": "bulk_oncology_cancer_mode",
            "X": x_ro_onc,
            "contrast": c_ro_onc,
            "counts_fp": counts_fp_onc,
            "log_offset": off_tot_ro,
            "log_offset_is_2d": False,
            "log_offset_2d_fp": None,
            "offset_label_dependent": False,
            "clusters": cl_preserved_onc,
            "groups": (
                fit_total.get("groups_effective")
                if fit_total.get("groups_effective") is not None
                else groups.copy()
            ),
            "groups_pooled": bool(np.asarray(fit_total["phi_group"]).shape[1] == 1),
            "c_huber": float(c_huber),
            "fast_moments": onc_fast_moments,
            "use_sample_weights": bool(use_sample_weights),
            "allow_underdispersion": False,
            "mu_scale_shift": 0.0,
            "lfc_threshold": 0.0,
            "gamma_scale": float(gamma_use),
            "backend": str(backend),
            **({"gene_ids": _onc_gids, "gene_ids_raw": _onc_gids_raw} if _onc_gids is not None else {}),
            **({"sample_ids": _onc_sids, "sample_ids_raw": _onc_sids_raw} if _onc_sids is not None else {}),
        },
    }
