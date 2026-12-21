"""Single-Cell Multiome (scATAC + scRNA) Cis-Regulatory Peak-to-Gene Causal Linkage (Spec 08.2).

Zero-SciPy, deterministic float64 implementation of donor-clustered cross-fitted
Robinson Double Machine Learning with exact Bell-McCaffrey CR2 inference
(``run_multiome_peak_gene_cr2``), fast chromosome-indexed cis-window discovery
(``find_cis_peak_gene_pairs``), GC-content and accessibility-matched
trans-chromosome empirical background calibration (``S_K``-safe empirical null),
optional enhancer CRISPRi Perturb-seq causal triangulation, and unified Layer 2
``DonorEvidence`` / ``FeatureMathReceipt`` Python + Base-R replay
(``generate_multiome_pair_receipt``).

Key mathematical properties:
  1. Zero-densification O(nnz) CSR aggregation from paired single-cell RNA and
     ATAC count matrices to biological donor units ``d`` or ``(donor, cell_state)``
     units ``u`` strictly clustered at the biological donor level ``d in {1..P}``.
  2. Separate dispersion-unbiased size factors (with reliability shrinkage to raw
     library depth on sparse units) and exact Poisson Jensen-debiased log2
     relative abundance profiles ``E_{g,u}`` and ``A_{m,u}``.
  3. O(G + M) batched donor-cross-fitted GCV-Ridge nuisance residualization
     (never refitting nuisance per cis pair; bypassing cross-fitting when
     ``W_effective`` has zero non-constant columns per Wave 0D ``D2``; guarding
     imbalanced custom folds per ``D2``; enforcing unregularized peak
     estimability including full-rank saturation per ``D3``; and scale-invariant
     residual energy gating per ``D4``).
  4. Exact closed-form rank-2 donor-clustered Bell-McCaffrey CR2 variance and
     Satterthwaite degrees of freedom ``tr(G)^2 / tr(G^2)`` in O(U) per peak
     (zero U x P dense indicator allocation; cancellation-free at extreme
     leverage), paired with exact donor permutation calibration when
     ``W_effective`` is empty and ``cell_states is None`` (``exact_perm_2arm_cr2``
     for binary accessibility, exhaustive ``P!`` permutation for ``P <= 8``,
     deterministic MC permutation for ``P > 8``) and ``SPA-CR2`` saddlepoint
     calibration on additive donor scores ``s_{d,mg}``.
  5. Strictly label-blind exact-stratum ``(gc_quintile, mean_atac_decile)``
     trans-chromosome background calibration with per-pair independent
     deterministic RNG streams (never diluting the denominator with unmatched
     GC/accessibility strata).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import ctypes
from dataclasses import replace as _dc_replace
import math
from typing import Any

import numpy as np

from .._identifiers import factor_ids, identifier_values
from .._special import t_sf_two_sided
from ..exact_inference import (
    DonorEvidence,
    exact_perm_2arm_cr2,
    spa_signflip_cr2,
)
from ..inference import bh_adjust
from ..multicontrast import f_sf
from ..receipts import FeatureMathReceipt, generate_feature_receipt
from .multiomic import (
    _DEFAULT_RIDGE_GRID,
    _VALID_DML_BASIS,
    _build_fold_basis,
    _gcv_ridge_predict_batch,
    _norm_isf,
    _prepare_fold_svd,
)
from .perturb import _exact_poisson_log2_bias, _reliability_shrunk_exposure
from .singlecell import (
    _csr_c_buffers,
    _load_sparse_lib,
)


__all__ = [
    "find_cis_peak_gene_pairs",
    "generate_multiome_pair_receipt",
    "run_multiome_peak_gene_cr2",
]


# ---------------------------------------------------------------------------
# Input Validation & Zero-Densification Sparse CSR Aggregation
# ---------------------------------------------------------------------------


def _is_anndata_like(obj: Any) -> bool:
    return hasattr(obj, "X") and hasattr(obj, "obs") and hasattr(obj, "var")


def _is_sparse_csr_like(obj: Any) -> bool:
    if isinstance(obj, np.ndarray):
        return False
    has_csr_attrs = (
        hasattr(obj, "indptr")
        and hasattr(obj, "indices")
        and hasattr(obj, "data")
        and hasattr(obj, "shape")
    )
    if has_csr_attrs:
        return True
    return hasattr(obj, "tocsr") and hasattr(obj, "shape")


def _to_str_labels(values: Sequence[Any] | np.ndarray, name: str, expected_len: int | None = None) -> tuple[str, ...]:
    arr = np.asarray(values, dtype=object)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}.")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"{name} length ({arr.shape[0]}) must match expected length {expected_len}.")
    out: list[str] = []
    for item in arr.tolist():
        if isinstance(item, bytes):
            out.append(item.decode("utf-8"))
        else:
            out.append(str(item))
    return tuple(out)


def _as_finite_float_1d(values: Sequence[float] | np.ndarray, name: str, expected_len: int | None = None) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype == bool or np.issubdtype(raw.dtype, np.bool_):
        raise ValueError(f"{name} must be numeric, not boolean.")
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real-valued.")
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}.")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"{name} length ({arr.shape[0]}) must match expected length {expected_len}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numeric values.")
    return arr


def _validate_scalar_float(
    val: object,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real float, got bool {val!r}.")
    try:
        f = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real float, got {val!r}.") from exc
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    if lo is not None and (f <= lo if strict_lo else f < lo):
        op = ">" if strict_lo else ">="
        raise ValueError(f"{name} must be {op} {lo}, got {f}.")
    if hi is not None and (f >= hi if strict_hi else f > hi):
        op = "<" if strict_hi else "<="
        raise ValueError(f"{name} must be {op} {hi}, got {f}.")
    return f


def _extract_matrix_shape(counts: Any, name: str) -> tuple[int, int, str]:
    """Return ``(n_features, n_cells, kind)`` without densifying sparse/AnnData inputs."""
    if _is_anndata_like(counts):
        shape = tuple(counts.X.shape)
        if len(shape) != 2:
            raise ValueError(f"{name}.X must be 2-D (N_cells, F), got shape {shape}.")
        return int(shape[1]), int(shape[0]), "anndata"
    if _is_sparse_csr_like(counts):
        shape = tuple(counts.shape)
        if len(shape) != 2:
            raise ValueError(f"{name} must be 2-D (F, N_cells), got shape {shape}.")
        return int(shape[0]), int(shape[1]), "sparse"
    arr = np.asarray(counts)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2-D (F, N_cells) matrix, got shape {arr.shape}.")
    if arr.dtype == bool or np.issubdtype(arr.dtype, np.bool_) or np.iscomplexobj(arr):
        raise ValueError(f"{name} must contain real numeric counts.")
    return int(arr.shape[0]), int(arr.shape[1]), "dense"


def _validate_csr_arrays(
    csr: Any,
    n_rows: int,
    n_cols: int,
    name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate CSR ``indptr``, integer ``indices``, and float64 ``data`` buffers strictly."""
    ip_raw = np.asarray(csr.indptr).reshape(-1)
    if ip_raw.dtype == bool or np.issubdtype(ip_raw.dtype, np.bool_) or not np.issubdtype(ip_raw.dtype, np.integer):
        raise ValueError(f"{name} CSR indptr must have an integer dtype, got {ip_raw.dtype}.")
    indptr = np.ascontiguousarray(ip_raw, dtype=np.int64)
    if indptr.shape[0] != n_rows + 1:
        raise ValueError(
            f"{name} CSR indptr length ({indptr.shape[0]}) must equal n_rows + 1 ({n_rows + 1})."
        )
    if int(indptr[0]) != 0:
        raise ValueError(f"{name} CSR indptr[0] must be 0, got {int(indptr[0])}.")
    if n_rows > 0 and np.any(indptr[1:] < indptr[:-1]):
        raise ValueError(f"{name} CSR indptr must be monotonically non-decreasing.")
    nnz = int(indptr[-1])
    if nnz < 0:
        raise ValueError(f"{name} CSR indptr[-1] must be non-negative, got {nnz}.")

    idx_raw = np.asarray(csr.indices).reshape(-1)
    if idx_raw.dtype == bool or np.issubdtype(idx_raw.dtype, np.bool_) or not np.issubdtype(idx_raw.dtype, np.integer):
        raise ValueError(f"{name} CSR indices must have an integer dtype, got {idx_raw.dtype}.")
    if idx_raw.size < nnz:
        raise ValueError(f"{name} CSR indices length ({idx_raw.size}) is smaller than indptr[-1] ({nnz}).")
    indices = np.ascontiguousarray(idx_raw[:nnz], dtype=np.int64)
    if nnz > 0:
        idx_min = int(np.min(indices))
        idx_max = int(np.max(indices))
        if idx_min < 0 or idx_max >= n_cols:
            raise ValueError(
                f"{name} CSR column indices out of bounds for n_cols={n_cols} (min={idx_min}, max={idx_max})."
            )

    dat_raw = np.asarray(csr.data)
    if dat_raw.dtype == bool or np.issubdtype(dat_raw.dtype, np.bool_) or np.iscomplexobj(dat_raw):
        raise ValueError(f"{name} CSR data must contain real numeric counts.")
    dat_flat = np.asarray(dat_raw, dtype=np.float64).reshape(-1)
    if dat_flat.size < nnz:
        raise ValueError(f"{name} CSR data length ({dat_flat.size}) is smaller than indptr[-1] ({nnz}).")
    data = np.ascontiguousarray(dat_flat[:nnz], dtype=np.float64)
    return indptr, indices, data


def _aggregate_counts_to_units(
    counts: Any,
    kind: str,
    cell_uid: np.ndarray,
    n_units: int,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate ``(F, N_cells)`` (or AnnData ``(N_cells, F)``) into ``(F, n_units)`` without densifying CSR.

    Returns ``(Y_unit, valid_rows)`` where rows containing any NaN/Inf/negative value on
    included cells (``cell_uid >= 0``) have ``valid_rows[f] == False`` and ``Y_unit[f, :] = NaN``.
    """
    keep_cell = cell_uid >= 0

    if kind == "anndata":
        X = counts.X
        n_cells, n_feat = int(X.shape[0]), int(X.shape[1])
        if _is_sparse_csr_like(X):
            fmt = getattr(X, "format", None)
            if fmt == "csc":
                if hasattr(X, "tocsr"):
                    X_csr = X.tocsr()
                else:
                    raise ValueError(f"{name}.X in CSC format must implement .tocsr().")
            elif hasattr(X, "indptr") and hasattr(X, "indices") and hasattr(X, "data"):
                X_csr = X
            else:
                X_csr = X.tocsr()
            indptr, indices, data = _validate_csr_arrays(X_csr, n_cells, n_feat, f"{name}.X")
            out = np.zeros((n_feat, n_units), dtype=np.float64)
            valid_rows = np.ones(n_feat, dtype=bool)
            if data.size > 0 and n_units > 0:
                cell_ids = np.repeat(np.arange(n_cells, dtype=np.int64), np.diff(indptr))
                uids = cell_uid[cell_ids]
                in_keep = uids >= 0
                bad = in_keep & ((~np.isfinite(data)) | (data < 0.0))
                if np.any(bad):
                    valid_rows[np.unique(indices[bad])] = False
                good = in_keep & valid_rows[indices]
                if np.any(good):
                    np.add.at(out, (indices[good], uids[good]), data[good])
            if not np.all(valid_rows):
                out[~valid_rows, :] = np.nan
            return out, valid_rows
        # Dense AnnData .X (N_cells, F)
        X_dense = np.asarray(X, dtype=np.float64)
        X_sub = X_dense[keep_cell]
        valid_rows = np.all(np.isfinite(X_sub) & (X_sub >= 0.0), axis=0)
        out = np.zeros((n_feat, n_units), dtype=np.float64)
        if n_units > 0 and np.any(valid_rows):
            X_clean = np.where(valid_rows[None, :], X_dense, 0.0)
            for u in range(n_units):
                m = cell_uid == u
                if np.any(m):
                    out[:, u] = np.sum(X_clean[m, :], axis=0)
        if not np.all(valid_rows):
            out[~valid_rows, :] = np.nan
        return out, valid_rows

    if kind == "sparse":
        fmt = getattr(counts, "format", None)
        if fmt == "csc":
            if hasattr(counts, "tocsr"):
                csr = counts.tocsr()
            else:
                raise ValueError(f"{name} in CSC format must implement .tocsr().")
        elif hasattr(counts, "indptr") and hasattr(counts, "indices") and hasattr(counts, "data"):
            csr = counts
        else:
            csr = counts.tocsr()

        n_feat, n_cells = int(csr.shape[0]), int(csr.shape[1])
        indptr_v, indices_v, data_v = _validate_csr_arrays(csr, n_feat, n_cells, name)
        out = np.zeros((n_feat, n_units), dtype=np.float64)
        if n_feat == 0 or n_units == 0:
            return out, np.ones(n_feat, dtype=bool)

        # Validate entries on kept cells without densifying
        in_col = keep_cell[indices_v]
        bad_pos = np.flatnonzero(in_col & ((~np.isfinite(data_v)) | (data_v < 0.0)))
        valid_rows = np.ones(n_feat, dtype=bool)
        if bad_pos.size > 0:
            valid_rows[np.searchsorted(indptr_v[1:], bad_pos, side="right")] = False

        lib = _load_sparse_lib()
        if lib is not None and data_v.size > 0 and n_cells < (1 << 31):
            indptr_c, indices_c, data_c = _csr_c_buffers(csr)
            cell_gid_i32 = np.ascontiguousarray(cell_uid, dtype=np.int32)
            c_i64_p = ctypes.POINTER(ctypes.c_int64)
            c_i32_p = ctypes.POINTER(ctypes.c_int32)
            c_f64_p = ctypes.POINTER(ctypes.c_double)
            rc = lib.quickmaffs_pseudobulk_csr_f64(
                indptr_c.ctypes.data_as(c_i64_p),
                indices_c.ctypes.data_as(c_i32_p),
                data_c.ctypes.data_as(c_f64_p),
                int(n_feat),
                int(n_cells),
                cell_gid_i32.ctypes.data_as(c_i32_p),
                int(n_units),
                out.ctypes.data_as(c_f64_p),
            )
            if rc != 0:
                raise RuntimeError(f"quickmaffs_pseudobulk_csr_f64 failed with status {rc}.")
        else:
            # Pure-NumPy O(nnz) aggregation fallback (zero SciPy, zero densification)
            if data_v.size > 0:
                row_ids = np.repeat(np.arange(n_feat, dtype=np.int64), np.diff(indptr_v))
                uids = cell_uid[indices_v]
                good = (uids >= 0) & valid_rows[row_ids]
                if np.any(good):
                    np.add.at(out, (row_ids[good], uids[good]), data_v[good])

        if not np.all(valid_rows):
            out[~valid_rows, :] = np.nan
        return out, valid_rows

    # Dense 2-D (F, N_cells)
    Y = np.asarray(counts, dtype=np.float64)
    n_feat = int(Y.shape[0])
    Y_sub = Y[:, keep_cell]
    valid_rows = np.all(np.isfinite(Y_sub) & (Y_sub >= 0.0), axis=1)
    out = np.zeros((n_feat, n_units), dtype=np.float64)
    if n_units > 0 and np.any(valid_rows):
        Y_clean = np.where(valid_rows[:, None], Y, 0.0)
        for u in range(n_units):
            m = cell_uid == u
            if np.any(m):
                out[:, u] = np.sum(Y_clean[:, m], axis=1)
    if not np.all(valid_rows):
        out[~valid_rows, :] = np.nan
    return out, valid_rows


def _by_adjust(p_values: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Yekutieli (2001) FDR adjustment under arbitrary dependence (zero SciPy)."""
    p = np.asarray(p_values, dtype=np.float64)
    q_bh = bh_adjust(p)
    finite = np.isfinite(p)
    m = int(np.sum(finite))
    if m == 0:
        return q_bh
    h_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))
    out = np.full(p.shape, np.nan, dtype=np.float64)
    out[finite] = np.minimum(1.0, q_bh[finite] * h_m)
    return out


def _compute_poisson_debiased_profiles(
    Y_unit: np.ndarray,
    valid_rows: np.ndarray,
    unit_n_cells: np.ndarray,
    *,
    pseudocount: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute reliability-shrunk exposure, size factors, raw totals, and Poisson-debiased log2 profiles.

    For each valid feature ``f`` with total count ``T_f = sum_u Y_{f,u}`` and total exposure
    ``L_tot = sum_u L_u``, forms expected null count ``E_{f,u} = (T_f / L_tot) * L_u`` and
    exact zero-Jensen-bias log2 relative abundance (computed via ``log2(Y + a) - log2(E + a)``
    to prevent ratio underflow even for subnormal ``a > 0``):

        X_{f,u} = log2(Y_{f,u} + a) - log2(E_{f,u} + a) - E_{Y~Pois(E_{f,u})}[log2((Y + a) / (E_{f,u} + a))].

    Returns ``(profiles, size_factors, exposure, L_raw_clamped, L_raw_true)``.
    """
    F, U = Y_unit.shape
    Y_safe = np.where(valid_rows[:, None], Y_unit, 0.0)
    L_raw_true = np.sum(Y_safe, axis=0)
    L_raw = np.maximum(L_raw_true, 1.0)
    L_eff = _reliability_shrunk_exposure(Y_safe, valid_rows, unit_n_cells)
    L_eff = np.maximum(L_eff, 1e-12)
    log_L = np.log(L_eff)
    size_factors = np.exp(log_L - float(np.mean(log_L))) if U > 0 else np.ones(0, dtype=np.float64)

    profiles = np.full((F, U), np.nan, dtype=np.float64)
    if F == 0 or U == 0 or not np.any(valid_rows):
        return profiles, size_factors, L_eff, L_raw, L_raw_true

    L_tot = float(np.sum(L_eff))
    Y_v = Y_safe[valid_rows]
    T_v = np.sum(Y_v, axis=1)  # (F_v,)
    pos_f = T_v > 0.0
    prof_v = np.zeros_like(Y_v)
    if np.any(pos_f) and L_tot > 0.0:
        E_pos = (T_v[pos_f, None] / L_tot) * L_eff[None, :]
        bias_pos = _exact_poisson_log2_bias(E_pos, pseudo=pseudocount)
        prof_v[pos_f] = (
            np.log2(np.maximum(Y_v[pos_f], 0.0) + pseudocount)
            - np.log2(E_pos + pseudocount)
            - bias_pos
        )
    profiles[valid_rows] = prof_v
    return profiles, size_factors, L_eff, L_raw, L_raw_true


def _sum_by_donor_contiguous(
    X: np.ndarray,
    donor_starts: np.ndarray,
    is_singleton: bool,
) -> np.ndarray:
    """Exact O(size(X)) donor-group sum across contiguous donor slices along the last axis."""
    if is_singleton:
        return X
    return np.add.reduceat(X, donor_starts, axis=-1)


# ---------------------------------------------------------------------------
# Fast Chromosome-Indexed Cis-Window Discovery
# ---------------------------------------------------------------------------


def find_cis_peak_gene_pairs(
    gene_chrom: Sequence[Any] | np.ndarray,
    gene_tss: Sequence[float] | np.ndarray,
    peak_chrom: Sequence[Any] | np.ndarray,
    peak_start: Sequence[float] | np.ndarray,
    peak_end: Sequence[float] | np.ndarray,
    *,
    window_bp: float | int = 250_000,
    gene_ids: Sequence[Any] | None = None,
    peak_ids: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Enumerate all cis peak-gene pairs within ``window_bp`` of gene TSS in O((G + M) log M + n_pairs).

    A peak ``m`` with midpoint ``0.5 * (peak_start[m] + peak_end[m])`` is paired with
    gene ``g`` iff ``peak_chrom[m] == gene_chrom[g]`` and
    ``|peak_mid[m] - gene_tss[g]| <= window_bp``.

    Pairs are returned in deterministic canonical order sorted by ``(gene_idx, peak_idx)``.
    """
    win = _validate_scalar_float(window_bp, "window_bp", lo=0.0)
    g_chr = _to_str_labels(gene_chrom, "gene_chrom")
    G = len(g_chr)
    g_tss = _as_finite_float_1d(gene_tss, "gene_tss", expected_len=G)

    p_chr = _to_str_labels(peak_chrom, "peak_chrom")
    M = len(p_chr)
    p_start = _as_finite_float_1d(peak_start, "peak_start", expected_len=M)
    p_end = _as_finite_float_1d(peak_end, "peak_end", expected_len=M)
    if M > 0 and np.any(p_end < p_start):
        raise ValueError("peak_end must be >= peak_start for all peaks.")
    p_mid = 0.5 * (p_start + p_end)

    g_ids = (
        tuple(str(x) for x in identifier_values(gene_ids, "gene_ids"))
        if gene_ids is not None
        else tuple(f"gene_{g}" for g in range(G))
    )
    if len(g_ids) != G or len(set(g_ids)) != G:
        raise ValueError(f"gene_ids must contain G={G} unique identifiers.")
    p_ids = (
        tuple(str(x) for x in identifier_values(peak_ids, "peak_ids"))
        if peak_ids is not None
        else tuple(f"peak_{m}" for m in range(M))
    )
    if len(p_ids) != M or len(set(p_ids)) != M:
        raise ValueError(f"peak_ids must contain M={M} unique identifiers.")

    if G == 0 or M == 0:
        return {
            "peak_idx": np.zeros(0, dtype=np.int64),
            "gene_idx": np.zeros(0, dtype=np.int64),
            "distance_bp": np.zeros(0, dtype=np.float64),
            "abs_distance_bp": np.zeros(0, dtype=np.float64),
            "chrom": (),
            "peak_ids": (),
            "gene_ids": (),
            "pair_ids": (),
            "n_pairs": 0,
            "window_bp": win,
        }

    peaks_by_chr: dict[str, list[int]] = {}
    for m_idx, ch in enumerate(p_chr):
        peaks_by_chr.setdefault(ch, []).append(m_idx)

    genes_by_chr: dict[str, list[int]] = {}
    for g_idx, ch in enumerate(g_chr):
        if ch in peaks_by_chr:
            genes_by_chr.setdefault(ch, []).append(g_idx)

    peak_parts: list[np.ndarray] = []
    gene_parts: list[np.ndarray] = []
    for ch, g_list in genes_by_chr.items():
        p_idx_arr = np.asarray(peaks_by_chr[ch], dtype=np.int64)
        mids_chr = p_mid[p_idx_arr]
        order_p = np.argsort(mids_chr, kind="mergesort")
        p_sorted = p_idx_arr[order_p]
        mids_sorted = mids_chr[order_p]

        g_arr = np.asarray(g_list, dtype=np.int64)
        tss_chr = g_tss[g_arr]
        lo = np.searchsorted(mids_sorted, tss_chr - win, side="left")
        hi = np.searchsorted(mids_sorted, tss_chr + win, side="right")
        counts = hi - lo
        has = counts > 0
        if not np.any(has):
            continue
        g_hit = g_arr[has]
        lo_h = lo[has]
        hi_h = hi[has]
        cnt_h = counts[has]
        total_h = int(np.sum(cnt_h))
        p_pos = np.empty(total_h, dtype=np.int64)
        g_rep = np.repeat(g_hit, cnt_h)
        off = 0
        for l_i, h_i in zip(lo_h.tolist(), hi_h.tolist()):
            ln = h_i - l_i
            p_pos[off : off + ln] = p_sorted[l_i:h_i]
            off += ln
        peak_parts.append(p_pos)
        gene_parts.append(g_rep)

    if not peak_parts:
        return {
            "peak_idx": np.zeros(0, dtype=np.int64),
            "gene_idx": np.zeros(0, dtype=np.int64),
            "distance_bp": np.zeros(0, dtype=np.float64),
            "abs_distance_bp": np.zeros(0, dtype=np.float64),
            "chrom": (),
            "peak_ids": (),
            "gene_ids": (),
            "pair_ids": (),
            "n_pairs": 0,
            "window_bp": win,
        }

    peak_idx = np.concatenate(peak_parts)
    gene_idx = np.concatenate(gene_parts)
    canon = np.lexsort((peak_idx, gene_idx))
    peak_idx = peak_idx[canon]
    gene_idx = gene_idx[canon]

    dist = p_mid[peak_idx] - g_tss[gene_idx]
    abs_dist = np.abs(dist)
    pair_chrom = tuple(g_chr[int(g)] for g in gene_idx.tolist())
    pair_pids = tuple(p_ids[int(m)] for m in peak_idx.tolist())
    pair_gids = tuple(g_ids[int(g)] for g in gene_idx.tolist())
    pair_ids = tuple(f"{pid}->{gid}" for pid, gid in zip(pair_pids, pair_gids))
    return {
        "peak_idx": peak_idx,
        "gene_idx": gene_idx,
        "distance_bp": dist,
        "abs_distance_bp": abs_dist,
        "chrom": pair_chrom,
        "peak_ids": pair_pids,
        "gene_ids": pair_gids,
        "pair_ids": pair_ids,
        "n_pairs": int(peak_idx.size),
        "window_bp": win,
    }


# ---------------------------------------------------------------------------
# Donor Fold Assignment & Exact Donor-Clustered CR2 / Bell-McCaffrey Engine
# ---------------------------------------------------------------------------


def _assign_balanced_donor_folds(
    donor_depth: np.ndarray,
    *,
    n_folds: int | None = None,
    fold_ids: Sequence[int] | np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, int]:
    """Deterministic label-blind balanced donor-level fold partition (never splits a donor)."""
    P = int(donor_depth.shape[0])
    if P < 2:
        return np.zeros(P, dtype=np.int64), max(P, 1)

    if fold_ids is not None:
        raw = np.asarray(fold_ids)
        if raw.ndim != 1 or raw.shape[0] != P:
            raise ValueError(f"fold_ids must be 1-D of length P={P} biological donors, got shape {raw.shape}.")
        if raw.dtype == bool or np.issubdtype(raw.dtype, np.bool_) or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("fold_ids must contain integer fold labels.")
        uniq, inv = np.unique(raw, return_inverse=True)
        L = int(uniq.size)
        if L < 2:
            raise ValueError(f"fold_ids must define at least 2 distinct folds, got {L}.")
        return inv.astype(np.int64), L

    if n_folds is None:
        L = min(5, P)
    else:
        if isinstance(n_folds, (bool, np.bool_)) or not isinstance(n_folds, (int, np.integer)):
            raise ValueError(f"n_folds must be an integer, got {n_folds!r}.")
        L = int(n_folds)
        if L < 2 or L > P:
            raise ValueError(f"n_folds must lie in [2, P={P}], got {L}.")

    if L == P:
        return np.arange(P, dtype=np.int64), P

    rng = np.random.default_rng(int(seed))
    folds = np.empty(P, dtype=np.int64)
    order = np.argsort(donor_depth, kind="mergesort")
    for b0 in range(0, P, L):
        blk = order[b0 : min(P, b0 + L)]
        perm_f = rng.permutation(L)[: blk.size]
        folds[blk] = perm_f
    return folds, L


def _check_custom_fold_imbalance_peaks(
    A_raw: np.ndarray,
    donor_starts: np.ndarray,
    n_u_per_donor: np.ndarray,
    is_singleton: bool,
    donor_folds: np.ndarray,
    L_folds: int,
) -> np.ndarray:
    """Wave 0D D2 between-fold exposure-imbalance guard for custom user ``fold_ids`` (vectorized over peaks).

    Flags any peak whose biological-donor mean profile exhibits severe between-fold
    imbalance (``R^2 >= 0.30`` and ANOVA ``p < 0.01``), matching ``multiomic.py``.
    """
    M_act = int(A_raw.shape[0])
    P = int(donor_folds.shape[0])
    if M_act == 0 or L_folds < 2 or L_folds >= P or P < 4:
        return np.zeros(M_act, dtype=bool)

    A_don = _sum_by_donor_contiguous(A_raw, donor_starts, is_singleton) / n_u_per_donor[None, :]  # (M_act, P)
    A_c = A_don - np.mean(A_don, axis=1, keepdims=True)
    ss_tot = np.einsum("ij,ij->i", A_c, A_c)

    ss_bet = np.zeros(M_act, dtype=np.float64)
    for ell in range(L_folds):
        m_f = donor_folds == ell
        n_f = int(np.sum(m_f))
        if n_f > 0:
            mu_f = np.mean(A_c[:, m_f], axis=1)
            ss_bet += float(n_f) * (mu_f * mu_f)

    pos = ss_tot > 1e-30
    r2 = np.where(pos, ss_bet / np.maximum(ss_tot, 1e-30), 0.0)
    ss_wit = np.maximum(ss_tot - ss_bet, 0.0)
    df1 = float(L_folds - 1)
    df2 = float(P - L_folds)
    with np.errstate(divide="ignore", invalid="ignore"):
        f_vals = np.where(
            pos & (ss_wit > 0.0),
            (ss_bet / df1) / np.maximum(ss_wit / df2, 1e-30),
            np.where(pos & (ss_bet > 0.0), np.inf, 0.0),
        )
    p_vals = np.ones(M_act, dtype=np.float64)
    fin_f = pos & np.isfinite(f_vals)
    if np.any(fin_f):
        p_vals[fin_f] = np.asarray(f_sf(f_vals[fin_f], df1, np.full(int(np.sum(fin_f)), df2)), dtype=np.float64)
    p_vals[pos & np.isposinf(f_vals)] = 0.0
    return pos & (r2 >= 0.30) & (p_vals < 0.01)


def _unregularized_peak_residual_frac_batch(
    A_raw: np.ndarray,
    W_eff: np.ndarray,
    basis_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Wave 0D D3 unregularized peak estimability check ``||M_W a_c||^2 / ||a_c||^2``.

    Explicitly rejects saturated nuisance spans (centered rank ``>= U - 1`` where ``span([1, W]) == R^U``),
    single-column collinearity/duplication, and proper subspace confounding (linear & nonlinear bases).
    Returns ``(res_frac, s_aa)`` of shape ``(M_act,)``.
    """
    M_act, U = A_raw.shape
    A_c = A_raw - np.mean(A_raw, axis=1, keepdims=True)
    s_aa = np.einsum("ij,ij->i", A_c, A_c)
    res_frac = np.where(s_aa > 1e-30, 1.0, 0.0)
    p_w = int(W_eff.shape[1])
    if M_act == 0 or p_w == 0:
        return res_frac, s_aa

    pos_a = s_aa > 1e-30
    if not np.any(pos_a):
        return res_frac, s_aa

    W_c = W_eff - np.mean(W_eff, axis=0, keepdims=True)
    w_ss = np.sum(W_c * W_c, axis=0)
    nz = w_ss > 1e-30
    if np.any(nz):
        W_std = W_c[:, nz] / np.sqrt(w_ss[nz])[None, :]
        A_p = A_c[pos_a]
        s_p = s_aa[pos_a]

        # 1. Single-column collinearity / duplication check (works even when p_w >= U - 2)
        dots = A_p @ W_std  # (M_pos, n_nz)
        r2_max = np.max((dots * dots) / s_p[:, None], axis=1)
        rf = np.maximum(0.0, 1.0 - r2_max)

        # 2. Full unregularized subspace projection (including exact saturation rank >= U - 1!)
        U_w, s_w, _ = np.linalg.svd(W_std, full_matrices=False)
        pos_w = s_w > 1e-12 * max(float(s_w[0]), 1.0)
        r_w = int(np.sum(pos_w))
        if r_w >= U - 1:
            rf[:] = 0.0
        elif r_w > 0:
            proj = A_p @ U_w[:, pos_w]
            sub_frac = np.maximum(0.0, s_p - np.einsum("ij,ij->i", proj, proj)) / s_p
            if r_w < U - 2:
                rf = np.minimum(rf, sub_frac)
            else:
                rf = np.where(sub_frac < 1e-10, np.minimum(rf, sub_frac), rf)

        if basis_mode != "linear" and np.any(rf >= 1e-6):
            Phi_full, _ = _build_fold_basis(W_eff, W_eff[:1], basis_mode)
            if Phi_full.shape[1] > 0:
                Phi_c = Phi_full - np.mean(Phi_full, axis=0, keepdims=True)
                U_phi, s_phi, _ = np.linalg.svd(Phi_c, full_matrices=False)
                pos_phi = s_phi > 1e-12 * max(float(s_phi[0]), 1.0)
                r_phi = int(np.sum(pos_phi))
                if r_phi >= U - 1:
                    rf[:] = 0.0
                elif r_phi > 0:
                    proj_p = A_p @ U_phi[:, pos_phi]
                    sub_p = np.maximum(0.0, s_p - np.einsum("ij,ij->i", proj_p, proj_p)) / s_p
                    if r_phi < U - 2:
                        rf = np.minimum(rf, sub_p)
                    else:
                        rf = np.where(sub_p < 1e-10, np.minimum(rf, sub_p), rf)

        res_frac[pos_a] = rf

    return res_frac, s_aa


def _precompute_peak_cr2_geometry(
    A_tilde: np.ndarray,
    A_raw: np.ndarray,
    W_eff: np.ndarray,
    donor_starts: np.ndarray,
    n_u_per_donor: np.ndarray,
    is_singleton: bool,
    *,
    basis_mode: str,
    min_overlap_ratio: float,
    max_leverage: float,
    imbalanced_peaks: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Precompute exact donor-clustered CR2 & Bell-McCaffrey geometry ONCE per active peak in O(U).

    For centered design ``X_m = [1_U, a_m]`` with ``J_m = a_m^T a_m`` and donor partition
    ``U_d`` (``n_d = |U_d|``), the donor cluster hat block is ``H_{dd} = V_d V_d^T`` with
    ``V_d = [1_{n_d} / sqrt(U), a_d / sqrt(J_m)]`` and ``2 x 2`` Gram matrix
    ``S_d = V_d^T V_d``. Because ``(I_{n_d} - H_{dd})^{-1/2} V_d = V_d (I_2 - S_d)^{-1/2}``,
    the exact CR2 slope weight vector is ``w_d = (1 / sqrt(J_m)) V_d gamma_d`` where
    ``gamma_d = (I_2 - S_d)^{-1/2} e_2`` (exact closed-form 2x2 SPD inverse square root),
    and the ``P x P`` Bell-McCaffrey matrix satisfies ``J_m G = diag(tau) - U_G U_G^T``
    with ``U_G in R^{P x 2}``. Separating the dominant donor ``d* = argmax_d ||v_d||^2``
    analytically cancels ``||v_{d*}||^4`` for full float64 precision even as ``h_max -> 1``.
    """
    M_act, U = A_tilde.shape
    P = int(n_u_per_donor.shape[0])

    unreg_frac, s_aa = _unregularized_peak_residual_frac_batch(A_raw, W_eff, basis_mode)
    J = np.einsum("ij,ij->i", A_tilde, A_tilde)  # (M_act,)
    ov_raw = np.where(s_aa > 1e-30, J / np.maximum(s_aa, 1e-30), 0.0)
    overlap_ratio = np.where(unreg_frac < 1e-6, np.minimum(ov_raw, unreg_frac), ov_raw)

    peak_ok = np.ones(M_act, dtype=bool)
    peak_reason = np.full(M_act, "", dtype="<U32")

    low_var = (~np.isfinite(s_aa)) | (s_aa <= 1e-12)
    peak_ok &= ~low_var
    peak_reason[low_var] = "low_peak_variance"

    if imbalanced_peaks is not None:
        imb_m = peak_ok & imbalanced_peaks
        peak_ok &= ~imb_m
        peak_reason[imb_m] = "imbalanced_fold_assignment"

    bad_ov = peak_ok & (
        (unreg_frac < 1e-6)
        | (~np.isfinite(J))
        | (J <= 1e-12)
        | (ov_raw < min_overlap_ratio)
    )
    peak_ok &= ~bad_ov
    peak_reason[bad_ov] = "overlap_violation"

    # Exact O(M_act * U) donor sums via contiguous reduceat (zero U x P allocation)
    s1 = _sum_by_donor_contiguous(A_tilde, donor_starts, is_singleton)  # (M_act, P)
    s2 = _sum_by_donor_contiguous(A_tilde * A_tilde, donor_starts, is_singleton)  # (M_act, P)

    gamma0 = np.full((M_act, P), np.nan, dtype=np.float64)
    gamma1 = np.full((M_act, P), np.nan, dtype=np.float64)
    max_lev = np.full(M_act, np.nan, dtype=np.float64)
    df_bm = np.full(M_act, np.nan, dtype=np.float64)

    ok_idx = np.flatnonzero(peak_ok)
    if ok_idx.size > 0:
        J_ok = J[ok_idx]  # (K,)
        s1_ok = s1[ok_idx]  # (K, P)
        s2_ok = s2[ok_idx]  # (K, P)

        p_mat = (n_u_per_donor / float(U))[None, :]  # (1, P)
        q_mat = s1_ok / np.sqrt(float(U) * J_ok)[:, None]  # (K, P)
        r_mat = s2_ok / J_ok[:, None]  # (K, P)

        half_tr = 0.5 * (p_mat + r_mat)
        rad = np.hypot(0.5 * (p_mat - r_mat), q_mat)
        lam_max = half_tr + rad  # (K, P)
        max_h = np.max(lam_max, axis=1)  # (K,)
        max_lev[ok_idx] = max_h

        bad_lev = (~np.isfinite(max_h)) | (max_h >= max_leverage) | (max_h >= 1.0 - 1e-6)
        if np.any(bad_lev):
            bad_m = ok_idx[bad_lev]
            peak_ok[bad_m] = False
            peak_reason[bad_m] = "leverage_violation"

        good_sub = ~bad_lev
        if np.any(good_sub):
            g_m = ok_idx[good_sub]
            K_g = int(g_m.size)
            p_g = np.broadcast_to(p_mat, (K_g, P))
            q_g = q_mat[good_sub]
            r_g = r_mat[good_sub]

            # Exact closed-form 2x2 inverse square root of M_d = I_2 - S_d = [[a, b], [b, c]]
            a_g = 1.0 - p_g
            b_g = -q_g
            c_g = 1.0 - r_g
            det_g = np.maximum(a_g * c_g - b_g * b_g, 1e-30)
            s_det = np.sqrt(det_g)
            t_tr = np.sqrt(np.maximum(a_g + c_g + 2.0 * s_det, 1e-30))
            inv_st = 1.0 / (s_det * t_tr)
            g0 = (-b_g) * inv_st
            g1 = (a_g + s_det) * inv_st
            gamma0[g_m] = g0
            gamma1[g_m] = g1

            # Exact cancellation-free O(P) Bell-McCaffrey df:
            # Analytic identity: diag(J_m G)_d = e_2^T (I-S_d)^{-1/2} S_d(I-S_d) (I-S_d)^{-1/2} e_2 = (S_d)_{11} = r_d
            # (zero subtraction of tau - ||v||^2!), and separating max-norm donor d* cancels ||v_{d*}||^4!
            v0 = p_g * g0 + q_g * g1
            v1 = q_g * g0 + r_g * g1
            v_norm2 = v0 * v0 + v1 * v1
            diag_g = r_g

            tr_g = np.sum(diag_g, axis=1)
            row_idx = np.arange(K_g, dtype=np.int64)
            d_star = np.argmax(v_norm2, axis=1)
            v0_s = v0[row_idx, d_star]
            v1_s = v1[row_idx, d_star]

            v0_r = v0.copy()
            v1_r = v1.copy()
            vn2_r = v_norm2.copy()
            v0_r[row_idx, d_star] = 0.0
            v1_r[row_idx, d_star] = 0.0
            vn2_r[row_idx, d_star] = 0.0

            c00_r = np.sum(v0_r * v0_r, axis=1)
            c01_r = np.sum(v0_r * v1_r, axis=1)
            c11_r = np.sum(v1_r * v1_r, axis=1)
            cross_star = 2.0 * (
                v0_s * (c00_r * v0_s + c01_r * v1_s)
                + v1_s * (c01_r * v0_s + c11_r * v1_s)
            )
            rest_off = np.maximum(
                c00_r * c00_r + 2.0 * c01_r * c01_r + c11_r * c11_r - np.sum(vn2_r * vn2_r, axis=1),
                0.0,
            )
            off_frob2 = np.maximum(cross_star + rest_off, 0.0)
            tr_g2 = np.sum(diag_g * diag_g, axis=1) + off_frob2

            max_df_cap = float(max(P - 2, 1)) if U == P else float(max(P, 1))
            good_df = np.isfinite(tr_g) & (tr_g > 0.0) & np.isfinite(tr_g2) & (tr_g2 > 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                raw_df = np.where(good_df, (tr_g * tr_g) / tr_g2, 1.0)
            df_bm[g_m] = np.clip(raw_df, 1.0, max_df_cap)

    return {
        "peak_ok": peak_ok,
        "peak_reason": peak_reason,
        "J": J,
        "s1": s1,
        "s2": s2,
        "gamma0": gamma0,
        "gamma1": gamma1,
        "max_lev": max_lev,
        "overlap_ratio": overlap_ratio,
        "df_bm": df_bm,
    }


def _eval_pairs_cr2_chunked(
    pair_m: np.ndarray,
    pair_g: np.ndarray,
    A_tilde: np.ndarray,
    E_tilde: np.ndarray,
    E_hat: np.ndarray,
    E_check_mean: np.ndarray,
    E_obs_c2: np.ndarray,
    E_obs_2: np.ndarray,
    r0_gene: np.ndarray,
    peak_geom: Mapping[str, np.ndarray],
    donor_starts: np.ndarray,
    is_singleton: bool,
    *,
    return_donor_scores: bool = False,
    chunk_size: int = 4096,
) -> dict[str, np.ndarray]:
    """Vectorized chunked O(U)-per-pair donor-clustered Robinson DML-CR2 evaluator."""
    n_eval = int(pair_m.size)
    U = int(A_tilde.shape[1])
    P = int(donor_starts.shape[0])

    beta = np.full(n_eval, np.nan, dtype=np.float64)
    se_cr2 = np.full(n_eval, np.nan, dtype=np.float64)
    t_stat = np.full(n_eval, np.nan, dtype=np.float64)
    d4_ok = np.zeros(n_eval, dtype=bool)
    scores_d = np.full((P, n_eval), np.nan, dtype=np.float64) if return_donor_scores else None
    beta_d = np.full((P, n_eval), np.nan, dtype=np.float64) if return_donor_scores else None

    J_all = peak_geom["J"]
    s1_all = peak_geom["s1"]
    s2_all = peak_geom["s2"]
    g0_all = peak_geom["gamma0"]
    g1_all = peak_geom["gamma1"]
    inv_sqrt_U = 1.0 / math.sqrt(float(U))

    for s0 in range(0, n_eval, chunk_size):
        s1_c = min(n_eval, s0 + chunk_size)
        mc = pair_m[s0:s1_c]
        gc = pair_g[s0:s1_c]

        A_c = A_tilde[mc]  # (B, U)
        E_c = E_tilde[gc]  # (B, U)
        J_c = J_all[mc]  # (B,)

        prod_c = A_c * E_c  # (B, U)
        q_d = _sum_by_donor_contiguous(prod_c, donor_starts, is_singleton)  # (B, P)
        b_c = np.sum(q_d, axis=1) / J_c  # (B,)

        # Wave 0D D4 scale-invariant relative residual energy gate (matches multiomic.py)
        e_res = E_c - b_c[:, None] * A_c  # (B, U)
        e2 = np.einsum("ij,ij->i", e_res, e_res)
        E_fit = E_hat[gc] + E_check_mean[gc, None] + b_c[:, None] * A_c
        E_fit_c = E_fit - np.mean(E_fit, axis=1, keepdims=True)
        efc2 = np.einsum("ij,ij->i", E_fit_c, E_fit_c)
        ef2 = np.einsum("ij,ij->i", E_fit, E_fit)
        sat_thr = np.maximum(1e-22 * (E_obs_c2[gc] + efc2), 1e-28 * (E_obs_2[gc] + ef2))
        not_sat = np.isfinite(e2) & (e2 > sat_thr)

        # Donor CR2 scores: phi_d = (g0 / sqrt(U J)) (r0 - b s1) + (g1 / J) (q_d - b s2)
        c0 = g0_all[mc] * (inv_sqrt_U / np.sqrt(J_c))[:, None]
        c1 = g1_all[mc] / J_c[:, None]
        sum_e_d = r0_gene[gc] - b_c[:, None] * s1_all[mc]
        sum_ae_d = q_d - b_c[:, None] * s2_all[mc]
        phi_d = c0 * sum_e_d + c1 * sum_ae_d  # (B, P)
        v_cr2 = np.einsum("ij,ij->i", phi_d, phi_d)

        ok_c = not_sat & np.isfinite(v_cr2) & (v_cr2 > 1e-30 * np.maximum(1.0, b_c * b_c))
        se_c = np.where(ok_c, np.sqrt(np.maximum(v_cr2, 0.0)), np.nan)
        t_c = np.where(ok_c, b_c / se_c, np.nan)

        beta[s0:s1_c] = b_c
        se_cr2[s0:s1_c] = se_c
        t_stat[s0:s1_c] = t_c
        d4_ok[s0:s1_c] = ok_c

        if return_donor_scores and scores_d is not None and beta_d is not None:
            sc_c = q_d / J_c[:, None]  # (B, P), sum_d sc_c == b_c
            s2_c = s2_all[mc]
            with np.errstate(divide="ignore", invalid="ignore"):
                bd_c = np.where(s2_c > 1e-12 * J_c[:, None], q_d / s2_c, np.nan)
            scores_d[:, s0:s1_c] = np.where(ok_c[None, :], sc_c.T, np.nan)
            beta_d[:, s0:s1_c] = np.where(ok_c[None, :], bd_c.T, np.nan)

    res: dict[str, np.ndarray] = {
        "beta": beta,
        "se_cr2": se_cr2,
        "t_stat": t_stat,
        "d4_ok": d4_ok,
    }
    if return_donor_scores and scores_d is not None and beta_d is not None:
        res["scores_d"] = scores_d
        res["beta_d"] = beta_d
    return res


# ---------------------------------------------------------------------------
# Exact Finite-Sample Donor Permutation Calibration (Unconfounded Designs)
# ---------------------------------------------------------------------------


def _binary_arm_mask(a: np.ndarray, *, tol_rel: float = 1e-12) -> np.ndarray | None:
    """Return a uint8 ``{0, 1}`` arm mask iff ``a`` takes exactly 2 distinct finite values."""
    if a.ndim != 1 or a.size < 2 or not np.all(np.isfinite(a)):
        return None
    a_min = float(np.min(a))
    a_max = float(np.max(a))
    span = a_max - a_min
    if not (math.isfinite(span) and span > 0.0):
        return None
    tol = tol_rel * max(span, abs(a_min), abs(a_max))
    is_lo = (a - a_min) <= tol
    is_hi = (a_max - a) <= tol
    if not bool(np.all(is_lo | is_hi)) or bool(np.any(is_lo & is_hi)):
        return None
    n1 = int(np.sum(is_hi))
    if n1 <= 0 or n1 >= a.size:
        return None
    return np.ascontiguousarray(is_hi, dtype=np.uint8)


def _all_permutations_matrix(P: int) -> np.ndarray:
    """Build exact ``(P!, P)`` permutation index matrix in pure NumPy (zero SciPy)."""
    perms = np.array([[0]], dtype=np.intp)
    for k in range(1, P):
        m = perms.shape[0]
        out = np.empty((m * (k + 1), k + 1), dtype=np.intp)
        for pos in range(k + 1):
            sl = slice(pos * m, (pos + 1) * m)
            out[sl, :pos] = perms[:, :pos]
            out[sl, pos] = k
            out[sl, pos + 1 :] = perms[:, pos:]
        perms = out
    return perms


def _compute_donor_permutation_p_exact(
    ok_k: np.ndarray,
    p_act_idx: np.ndarray,
    g_act_idx: np.ndarray,
    A_act: np.ndarray,
    A_tilde: np.ndarray,
    E_act: np.ndarray,
    E_tilde: np.ndarray,
    *,
    max_flips: int,
    seed: int,
    exact_backend: str,
) -> tuple[np.ndarray, str]:
    """Compute strictly super-uniform donor permutation p-values for unconfounded single-unit designs.

    Under ``W_effective.shape[1] == 0`` and ``cell_states is None`` (``U == P``):
      - When a peak's accessibility vector ``A_m`` takes exactly 2 distinct values,
        dispatches to ``exact_perm_2arm_cr2`` on ``E_g`` (exact ``C(P, n1)``).
      - For continuous ``A_m`` with ``P <= 8`` and ``P! <= max_flips``, enumerates
        all ``P!`` donor permutations of ``A_m`` against ``E_g``.
      - For continuous ``A_m`` with ``P > 8`` (or ``P! > max_flips``), uses
        deterministic Monte Carlo donor permutations with Phipson-Smyth
        ``(1 + b_ge) / (B + 1)`` calibration.
    """
    K = int(ok_k.size)
    P = int(A_act.shape[1])
    p_out = np.full(K, np.nan, dtype=np.float64)
    if K == 0 or P < 2:
        return p_out, "none"

    peak_groups: dict[int, list[int]] = {}
    for pos in range(K):
        pa = int(p_act_idx[int(ok_k[pos])])
        peak_groups.setdefault(pa, []).append(pos)

    binary_groups: list[tuple[int, np.ndarray, np.ndarray]] = []
    cont_groups: list[tuple[int, np.ndarray]] = []
    for pa, pos_list in peak_groups.items():
        pos_arr = np.asarray(pos_list, dtype=np.int64)
        arm_mask = _binary_arm_mask(A_act[pa])
        if arm_mask is not None:
            binary_groups.append((pa, pos_arr, arm_mask))
        else:
            cont_groups.append((pa, pos_arr))

    used_binary = False
    used_cont_exact = False
    used_mc = False

    for _, pos_arr, arm_mask in binary_groups:
        used_binary = True
        g_arr = g_act_idx[ok_k[pos_arr]]
        E_mat = np.ascontiguousarray(E_act[g_arr, :].T, dtype=np.float64)  # (P, B_m)
        perm2 = exact_perm_2arm_cr2(
            E_mat,
            arm_mask,
            max_perms=max_flips,
            seed=seed,
            backend=exact_backend,
        )
        p_out[pos_arr] = np.asarray(perm2["p_exact"], dtype=np.float64)
        if not bool(np.all(perm2["is_exact"])):
            used_mc = True

    if cont_groups:
        use_exact_all = (P <= 8) and (math.factorial(P) <= int(max_flips))
        prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for pa, pos_arr in cont_groups:
            a_vec = A_tilde[pa]
            mx_a = float(np.max(np.abs(a_vec)))
            if not (math.isfinite(mx_a) and mx_a > 0.0):
                p_out[pos_arr] = 1.0
                continue
            _, exp_a = math.frexp(mx_a)
            u_a = np.ldexp(a_vec, -exp_a)
            norm_a = float(np.linalg.norm(u_a))

            g_arr = g_act_idx[ok_k[pos_arr]]
            E_mat = np.ascontiguousarray(E_tilde[g_arr, :].T, dtype=np.float64)  # (P, B_m)
            mx_e = np.max(np.abs(E_mat), axis=0)
            nz_e = np.isfinite(mx_e) & (mx_e > 0.0)
            if not np.all(nz_e):
                p_out[pos_arr[~nz_e]] = 1.0
                pos_arr = pos_arr[nz_e]
                E_mat = E_mat[:, nz_e]
                mx_e = mx_e[nz_e]
            if pos_arr.size == 0:
                continue

            _, exp_e = np.frexp(mx_e)
            U_e = np.ldexp(E_mat, -exp_e[None, :])
            abs_obs = np.abs(u_a @ U_e)
            norm_e = np.linalg.norm(U_e, axis=0)
            tol = 1e-12 * np.maximum(norm_a * norm_e, abs_obs)
            lo = abs_obs - tol
            b_ge = np.zeros(pos_arr.size, dtype=np.int64)
            prepared.append((pos_arr, u_a, U_e, lo, b_ge))

        if prepared:
            chunk = 4096
            if use_exact_all:
                used_cont_exact = True
                perms = _all_permutations_matrix(P)
                M_perm = int(perms.shape[0])
                for p0 in range(0, M_perm, chunk):
                    perms_c = perms[p0 : min(M_perm, p0 + chunk)]
                    for _, u_a, U_e, lo, b_ge in prepared:
                        dots = np.abs(u_a[perms_c] @ U_e)
                        b_ge += np.sum(dots >= lo[None, :], axis=0, dtype=np.int64)
                inv_m = 1.0 / float(M_perm)
                for pos_arr, _, _, _, b_ge in prepared:
                    p_out[pos_arr] = np.clip(b_ge * inv_m, 0.0, 1.0)
            else:
                used_mc = True
                B_mc = min(int(max_flips), 9999)
                rng = np.random.default_rng(int(seed))
                base_idx = np.broadcast_to(np.arange(P, dtype=np.intp), (min(B_mc, chunk), P))
                rem = B_mc
                while rem > 0:
                    bc = min(rem, chunk)
                    rem -= bc
                    perms_c = rng.permuted(base_idx[:bc], axis=1)
                    for _, u_a, U_e, lo, b_ge in prepared:
                        dots = np.abs(u_a[perms_c] @ U_e)
                        b_ge += np.sum(dots >= lo[None, :], axis=0, dtype=np.int64)
                inv_b = 1.0 / float(B_mc + 1)
                for pos_arr, _, _, _, b_ge in prepared:
                    p_out[pos_arr] = np.clip((1.0 + b_ge) * inv_b, 0.0, 1.0)

    if used_mc:
        method = "mc_perm"
    elif used_binary and not used_cont_exact:
        method = "exact_perm_2arm"
    else:
        method = "exact_perm"
    return p_out, method


# ---------------------------------------------------------------------------
# Label-Blind GC & Accessibility-Matched Trans-Chromosome Background Null
# ---------------------------------------------------------------------------


def _average_rank_bins(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Permutation-equivariant quantile bins ``0..n_bins-1`` via exact average ranks."""
    n = int(values.size)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.argsort(values, kind="mergesort")
    s = values[order]
    is_new = np.concatenate(([True], s[1:] != s[:-1], [True]))
    idx = np.flatnonzero(is_new)
    avg = 0.5 * (idx[:-1] + idx[1:] - 1.0)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(avg, np.diff(idx))
    bins = np.floor((ranks / float(n)) * float(n_bins)).astype(np.int64)
    return np.clip(bins, 0, n_bins - 1)


def _signed_z_from_t_and_df(t_vals: np.ndarray, df_vals: np.ndarray) -> np.ndarray:
    """Exact probability-integral-transformed signed normal z-score from Student-t."""
    t_arr = np.asarray(t_vals, dtype=np.float64)
    df_arr = np.asarray(df_vals, dtype=np.float64)
    out = np.full(t_arr.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(t_arr) & np.isfinite(df_arr) & (df_arr > 0.0)
    if not np.any(ok):
        return out
    t_ok = t_arr[ok]
    p_two = np.asarray(t_sf_two_sided(np.abs(t_ok), df_arr[ok]), dtype=np.float64)
    p_half = np.clip(0.5 * p_two, 1e-300, 0.5)
    z_abs = _norm_isf(p_half)
    out[ok] = np.where(t_ok > 0.0, z_abs, np.where(t_ok < 0.0, -z_abs, 0.0))
    return out


def _pair_bg_seed_u64(bg_seed: int, peak_global: int, gene_global: int) -> int:
    """Deterministic splitmix64 per-pair seed (zero dependence on other pairs' RNA outcomes)."""
    mask64 = 0xFFFFFFFFFFFFFFFF
    x = (int(bg_seed) & mask64) ^ ((int(peak_global) + 1) * 0x9E3779B97F4A7C15 & mask64) ^ (
        (int(gene_global) + 1) * 0xBF58476D1CE4E5B9 & mask64
    )
    x = (x + 0x9E3779B97F4A7C15) & mask64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask64
    return (x ^ (x >> 31)) & mask64


def _sample_matched_trans_peaks(
    testable_pair_idx: np.ndarray,
    pair_peak_act: np.ndarray,
    pair_gene_act: np.ndarray,
    pair_peak_global: np.ndarray,
    pair_gene_global: np.ndarray,
    gene_chrom_act: tuple[str, ...],
    peak_chrom_act: tuple[str, ...],
    peak_ok: np.ndarray,
    peak_mean_atac: np.ndarray,
    peak_gc_act: np.ndarray | None,
    *,
    n_bg_peaks: int,
    bg_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly label-blind sampling of GC & accessibility-matched trans-chromosome background peaks.

    Each pair ``k`` draws from its own independent deterministic RNG keyed only by
    ``(bg_seed, peak_global, gene_global)``, guaranteeing zero cross-pair RNA coupling.
    Returns ``(bg_pair_pos, bg_peak_act, bg_gene_act, bg_exact_stratum_counts)``.
    """
    n_pairs_tot = int(pair_peak_act.size)
    exact_counts = np.zeros(n_pairs_tot, dtype=np.int64)
    if testable_pair_idx.size == 0 or n_bg_peaks <= 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty, exact_counts

    elig = np.flatnonzero(peak_ok)
    if elig.size == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty, exact_counts

    atac_bins_elig = _average_rank_bins(peak_mean_atac[elig], 10)
    if peak_gc_act is not None:
        gc_bins_elig = _average_rank_bins(peak_gc_act[elig], 5)
        n_gc = 5
    else:
        gc_bins_elig = np.zeros(elig.size, dtype=np.int64)
        n_gc = 1

    peak_atac_bin = np.full(peak_ok.size, -1, dtype=np.int64)
    peak_gc_bin = np.full(peak_ok.size, -1, dtype=np.int64)
    peak_atac_bin[elig] = atac_bins_elig
    peak_gc_bin[elig] = gc_bins_elig

    peak_chrom_arr = np.asarray(peak_chrom_act, dtype=object)
    strata_peaks: dict[tuple[int, int], np.ndarray] = {}
    strata_chroms: dict[tuple[int, int], np.ndarray] = {}
    for gb in range(n_gc):
        for ab in range(10):
            mask = (gc_bins_elig == gb) & (atac_bins_elig == ab)
            if np.any(mask):
                p_sub = elig[mask]
                strata_peaks[(gb, ab)] = p_sub
                strata_chroms[(gb, ab)] = peak_chrom_arr[p_sub]

    pair_pos_parts: list[np.ndarray] = []
    bg_m_parts: list[np.ndarray] = []
    bg_g_parts: list[np.ndarray] = []

    for k in testable_pair_idx.tolist():
        m_act = int(pair_peak_act[k])
        g_act = int(pair_gene_act[k])
        g_ch = gene_chrom_act[g_act]
        gb0 = int(peak_gc_bin[m_act])
        ab0 = int(peak_atac_bin[m_act])
        rng_k = np.random.default_rng(
            _pair_bg_seed_u64(bg_seed, int(pair_peak_global[k]), int(pair_gene_global[k]))
        )

        # Strictly restrict empirical trans calibration to the exact matched
        # (gc_quintile, mean_atac_decile) stratum (never dilute with unmatched strata).
        p_st = strata_peaks.get((gb0, ab0))
        if p_st is None:
            continue
        c_st = strata_chroms[(gb0, ab0)]
        trans_p = p_st[c_st != g_ch]
        n_av = int(trans_p.size)
        if n_av == 0:
            continue
        if n_av >= n_bg_peaks:
            sel = rng_k.choice(trans_p, size=n_bg_peaks, replace=False).astype(np.int64, copy=False)
        else:
            sel = trans_p.astype(np.int64, copy=False)
        n_sel = int(sel.size)
        exact_counts[k] = n_sel
        pair_pos_parts.append(np.full(n_sel, k, dtype=np.int64))
        bg_m_parts.append(sel)
        bg_g_parts.append(np.full(n_sel, g_act, dtype=np.int64))

    if not bg_m_parts:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty, exact_counts

    return (
        np.concatenate(pair_pos_parts),
        np.concatenate(bg_m_parts),
        np.concatenate(bg_g_parts),
        exact_counts,
    )


# ---------------------------------------------------------------------------
# Main Public Engine: run_multiome_peak_gene_cr2
# ---------------------------------------------------------------------------


def run_multiome_peak_gene_cr2(
    rna_counts: Any,
    atac_counts: Any,
    donor_ids: Sequence[Any] | np.ndarray | str,
    gene_chrom: Sequence[Any] | np.ndarray,
    gene_tss: Sequence[float] | np.ndarray,
    peak_chrom: Sequence[Any] | np.ndarray,
    peak_start: Sequence[float] | np.ndarray,
    peak_end: Sequence[float] | np.ndarray,
    *,
    cell_states: Sequence[Any] | np.ndarray | str | None = None,
    W: np.ndarray | Sequence[Any] | None = None,
    auto_confounders: bool = True,
    window_bp: float | int = 250_000,
    gene_ids: Sequence[Any] | None = None,
    peak_ids: Sequence[Any] | None = None,
    peak_gc: Sequence[float] | np.ndarray | None = None,
    n_bg_peaks: int = 100,
    bg_seed: int = 0,
    perturb_effects: Mapping[str, Mapping[str, tuple[float, float]]] | None = None,
    n_folds: int | None = None,
    fold_ids: Sequence[int] | np.ndarray | None = None,
    seed: int = 0,
    basis: str = "linear",
    ridge_grid: Sequence[float] | np.ndarray | None = None,
    pseudocount: float = 0.5,
    min_cells_per_unit: int = 1,
    min_donors: int = 6,
    min_overlap_ratio: float = 0.05,
    max_leverage: float = 0.85,
    alpha: float = 0.05,
    compute_exact_signflip: bool = True,
    max_flips: int = 131072,
    exact_backend: str = "auto",
) -> dict[str, Any]:
    """Donor-Clustered Cross-Fitted Robinson DML-CR2 for Single-Cell Multiome Peak-to-Gene Linkage.

    Implements Spec 08.2 (Zero SciPy, deterministic float64):
      1. Zero-densification O(nnz) aggregation of paired single-cell RNA and ATAC
         counts into biological donor units (``cell_states=None``) or
         ``(donor, cell_state)`` units strictly clustered by biological donor ``d``.
      2. Separate dispersion-unbiased size factors (reliability-shrunk toward raw
         depth on sparse units) and exact Poisson Jensen-debiased log2 profiles.
      3. Fast ``O((G + M) log M + n_pairs)`` cis-window enumeration and ``O(G + M)``
         batched donor-cross-fitted GCV-Ridge nuisance residualization (bypassing
         cross-fitting when ``W_effective`` has zero non-constant columns per Wave 0D
         ``D2``; guarding custom imbalanced folds per ``D2``; enforcing unregularized
         estimability per ``D3`` and residual energy gate per ``D4``).
      4. Exact donor-clustered Bell-McCaffrey CR2 variance and Satterthwaite ``df``
         (``tr(G)^2 / tr(G^2)``) in O(U) per peak, Student-t ``p_cr2``, ``q_bh``,
         ``q_by``, exact donor permutation ``p_exact`` when unconfounded
         (``W_effective`` empty and ``cell_states is None``), and ``SPA-CR2``.
      5. Strictly label-blind exact-stratum GC-content & accessibility-matched
         trans-chromosome empirical background calibration (``p_trans_emp``,
         ``q_trans_bh``, ``bg_inflation_sd``, ``p_trans_z_cal``).
      6. Optional enhancer CRISPRi Perturb-seq directional concordance and
         Intersection-Union Test (``p_iut_causal``), plus unified ``DonorEvidence``
         for Layer 2 ``generate_multiome_pair_receipt`` replay.
    """
    basis_l = str(basis).strip().lower()
    if basis_l not in _VALID_DML_BASIS:
        raise ValueError(f"basis must be one of {_VALID_DML_BASIS}, got {basis!r}.")
    alpha_f = _validate_scalar_float(alpha, "alpha", lo=0.0, hi=1.0, strict_lo=True, strict_hi=True)
    pseudo_f = _validate_scalar_float(pseudocount, "pseudocount", lo=0.0, strict_lo=True)
    min_ov = _validate_scalar_float(min_overlap_ratio, "min_overlap_ratio", lo=0.0, hi=1.0, strict_hi=True)
    max_lev = _validate_scalar_float(max_leverage, "max_leverage", lo=0.0, hi=1.0, strict_lo=True, strict_hi=True)
    if isinstance(min_cells_per_unit, (bool, np.bool_)) or int(min_cells_per_unit) < 1:
        raise ValueError(f"min_cells_per_unit must be an integer >= 1, got {min_cells_per_unit!r}.")
    min_cells_i = int(min_cells_per_unit)
    if isinstance(min_donors, (bool, np.bool_)) or int(min_donors) < 3:
        raise ValueError(f"min_donors must be an integer >= 3, got {min_donors!r}.")
    min_donors_i = int(min_donors)
    if isinstance(n_bg_peaks, (bool, np.bool_)) or int(n_bg_peaks) < 0:
        raise ValueError(f"n_bg_peaks must be an integer >= 0, got {n_bg_peaks!r}.")
    n_bg_i = int(n_bg_peaks)
    if isinstance(max_flips, (bool, np.bool_)) or int(max_flips) < 1:
        raise ValueError(f"max_flips must be an integer >= 1, got {max_flips!r}.")
    max_flips_i = int(max_flips)
    if n_folds is not None:
        if isinstance(n_folds, (bool, np.bool_)) or not isinstance(n_folds, (int, np.integer)) or int(n_folds) < 2:
            raise ValueError(f"n_folds must be an integer >= 2, got {n_folds!r}.")

    if ridge_grid is None:
        r_grid = _DEFAULT_RIDGE_GRID
    else:
        r_grid = _as_finite_float_1d(ridge_grid, "ridge_grid")
        if r_grid.size < 1 or np.any(r_grid <= 0.0):
            raise ValueError("ridge_grid must be non-empty and strictly positive.")
        r_grid = np.sort(r_grid)

    G, N_rna, rna_kind = _extract_matrix_shape(rna_counts, "rna_counts")
    M, N_atac, atac_kind = _extract_matrix_shape(atac_counts, "atac_counts")
    if N_rna != N_atac:
        raise ValueError(
            f"Paired multiome counts must have equal cell counts (columns), got "
            f"N_rna={N_rna} (shape=({G}, {N_rna})) vs N_atac={N_atac} (shape=({M}, {N_atac})). "
            "Low-level run_multiome_peak_gene_cr2 expects gene/peak-by-cell (features, cells) "
            "matrices; transpose cell-by-feature CSR via .T.tocsr()."
        )
    N_cells = N_rna
    if N_cells < 1:
        raise ValueError("rna_counts and atac_counts must contain at least 1 cell.")

    # Verify paired AnnData barcode alignment when both inputs expose obs_names
    if rna_kind == "anndata" and atac_kind == "anndata":
        if hasattr(rna_counts, "obs_names") and hasattr(atac_counts, "obs_names"):
            rna_bc = _to_str_labels(list(rna_counts.obs_names), "rna_counts.obs_names", expected_len=N_cells)
            atac_bc = _to_str_labels(list(atac_counts.obs_names), "atac_counts.obs_names", expected_len=N_cells)
            if rna_bc != atac_bc:
                raise ValueError(
                    "Paired AnnData inputs have mismatched cell barcode orderings "
                    "(rna_counts.obs_names != atac_counts.obs_names); align cells before calling."
                )

    # Resolve donor_ids and optional cell_states (supporting AnnData .obs column names + cross-check)
    if rna_kind == "anndata" and isinstance(donor_ids, str):
        raw_donors = rna_counts.obs[donor_ids]
        if atac_kind == "anndata" and donor_ids in atac_counts.obs:
            d_rna_chk = _to_str_labels(raw_donors, "rna_counts.obs[donor_ids]", expected_len=N_cells)
            d_atac_chk = _to_str_labels(atac_counts.obs[donor_ids], "atac_counts.obs[donor_ids]", expected_len=N_cells)
            if d_rna_chk != d_atac_chk:
                raise ValueError(
                    f"AnnData .obs[{donor_ids!r}] differs between rna_counts and atac_counts."
                )
    else:
        raw_donors = donor_ids
    donors_all, donor_codes_cell = factor_ids(raw_donors, "donor_ids")
    if len(donor_codes_cell) != N_cells:
        raise ValueError(f"donor_ids length ({len(donor_codes_cell)}) must match N_cells ({N_cells}).")

    if cell_states is not None:
        if rna_kind == "anndata" and isinstance(cell_states, str):
            raw_states = rna_counts.obs[cell_states]
            if atac_kind == "anndata" and cell_states in atac_counts.obs:
                s_rna_chk = _to_str_labels(raw_states, "rna_counts.obs[cell_states]", expected_len=N_cells)
                s_atac_chk = _to_str_labels(
                    atac_counts.obs[cell_states], "atac_counts.obs[cell_states]", expected_len=N_cells
                )
                if s_rna_chk != s_atac_chk:
                    raise ValueError(
                        f"AnnData .obs[{cell_states!r}] differs between rna_counts and atac_counts."
                    )
        else:
            raw_states = cell_states
        states_all, state_codes_cell = factor_ids(raw_states, "cell_states")
        if len(state_codes_cell) != N_cells:
            raise ValueError(f"cell_states length ({len(state_codes_cell)}) must match N_cells ({N_cells}).")
    else:
        states_all = None
        state_codes_cell = None

    if gene_ids is None and rna_kind == "anndata" and hasattr(rna_counts, "var_names"):
        gene_ids = list(rna_counts.var_names)
    if peak_ids is None and atac_kind == "anndata" and hasattr(atac_counts, "var_names"):
        peak_ids = list(atac_counts.var_names)

    peak_gc_arr: np.ndarray | None = None
    if peak_gc is not None:
        peak_gc_arr = _as_finite_float_1d(peak_gc, "peak_gc", expected_len=M)

    # Step 1: Enumerate candidate cis pairs in O((G + M) log M + n_pairs)
    cis = find_cis_peak_gene_pairs(
        gene_chrom,
        gene_tss,
        peak_chrom,
        peak_start,
        peak_end,
        window_bp=window_bp,
        gene_ids=gene_ids,
        peak_ids=peak_ids,
    )
    n_pairs = int(cis["n_pairs"])
    pair_peak_idx = cis["peak_idx"]
    pair_gene_idx = cis["gene_idx"]
    pair_ids = cis["pair_ids"]
    g_chr_all = _to_str_labels(gene_chrom, "gene_chrom", expected_len=G)
    p_chr_all = _to_str_labels(peak_chrom, "peak_chrom", expected_len=M)

    # Step 2: Build deterministic biological units u sorted canonically by (donor, state)
    key_to_cells: dict[tuple[int, ...], list[int]] = {}
    if state_codes_cell is None:
        for i in range(N_cells):
            key_to_cells.setdefault((int(donor_codes_cell[i]),), []).append(i)
    else:
        for i in range(N_cells):
            key_to_cells.setdefault((int(donor_codes_cell[i]), int(state_codes_cell[i])), []).append(i)

    kept_keys = [k for k in sorted(key_to_cells) if len(key_to_cells[k]) >= min_cells_i]
    U_pre = len(kept_keys)
    if U_pre == 0:
        raise ValueError(f"No biological units passed min_cells_per_unit={min_cells_i}.")

    active_donor_orig = sorted({k[0] for k in kept_keys})
    donor_orig_to_new = {orig: idx for idx, orig in enumerate(active_donor_orig)}
    P_pre = len(active_donor_orig)
    donor_ids_out = tuple(str(donors_all[orig]) for orig in active_donor_orig)

    if states_all is not None:
        active_state_orig = sorted({k[1] for k in kept_keys})
        state_orig_to_new = {orig: idx for idx, orig in enumerate(active_state_orig)}
        S_pre = len(active_state_orig)
        state_ids_out = tuple(str(states_all[orig]) for orig in active_state_orig)
    else:
        state_orig_to_new = {}
        S_pre = 0
        state_ids_out = ()

    cell_uid = np.full(N_cells, -1, dtype=np.int32)
    unit_donor_idx = np.empty(U_pre, dtype=np.int64)
    unit_state_idx = np.empty(U_pre, dtype=np.int64) if states_all is not None else None
    unit_n_cells = np.empty(U_pre, dtype=np.int64)
    unit_labels: list[str] = []

    for u_idx, key in enumerate(kept_keys):
        c_list = key_to_cells[key]
        cell_uid[c_list] = u_idx
        d_new = donor_orig_to_new[key[0]]
        unit_donor_idx[u_idx] = d_new
        unit_n_cells[u_idx] = len(c_list)
        if unit_state_idx is not None:
            s_new = state_orig_to_new[key[1]]
            unit_state_idx[u_idx] = s_new
            unit_labels.append(f"{donor_ids_out[d_new]}__{state_ids_out[s_new]}")
        else:
            unit_labels.append(donor_ids_out[d_new])

    # Validate user W and fold_ids against pre-drop units/donors before excluding empty units
    W_user: np.ndarray | None = None
    if W is not None:
        W_raw = np.asarray(W)
        if W_raw.dtype == bool or np.issubdtype(W_raw.dtype, np.bool_) or np.iscomplexobj(W_raw):
            raise ValueError("W must contain real numeric values.")
        W_arr = np.asarray(W_raw, dtype=np.float64)
        if W_arr.ndim == 1:
            W_arr = W_arr[:, None]
        elif W_arr.ndim != 2:
            raise ValueError(f"W must be 1-D or 2-D, got shape {W_arr.shape}.")
        if not np.all(np.isfinite(W_arr)):
            raise ValueError("W must contain only finite numeric values.")
        if W_arr.shape[0] == U_pre:
            W_user = W_arr
        elif states_all is not None and W_arr.shape[0] == P_pre:
            W_user = W_arr[unit_donor_idx]
        else:
            exp_msg = f"U={U_pre} units (or P={P_pre} donors)" if states_all is not None else f"U={U_pre} units"
            raise ValueError(f"W row count ({W_arr.shape[0]}) must match {exp_msg}.")

    fold_ids_pre: np.ndarray | None = None
    if fold_ids is not None:
        raw_fi = np.asarray(fold_ids)
        if raw_fi.ndim != 1 or raw_fi.shape[0] != P_pre:
            raise ValueError(
                f"fold_ids must be 1-D of length P={P_pre} biological donors, got shape {raw_fi.shape}."
            )
        if raw_fi.dtype == bool or np.issubdtype(raw_fi.dtype, np.bool_) or not np.issubdtype(raw_fi.dtype, np.integer):
            raise ValueError("fold_ids must contain integer fold labels.")
        fold_ids_pre = raw_fi.astype(np.int64, copy=False)

    # Step 3: Zero-densification O(nnz) CSR aggregation, zero-depth unit exclusion & profiling
    Y_rna_u, valid_rna = _aggregate_counts_to_units(rna_counts, rna_kind, cell_uid, U_pre, "rna_counts")
    Y_atac_u, valid_atac = _aggregate_counts_to_units(atac_counts, atac_kind, cell_uid, U_pre, "atac_counts")

    # Exclude ALL zero-depth paired units (rna_lib <= 0 OR atac_lib <= 0) BEFORE
    # size-factor normalization, log2 profiling, fold construction, and CR2!
    rna_lib_pre = np.sum(np.where(valid_rna[:, None], Y_rna_u, 0.0), axis=0)
    atac_lib_pre = np.sum(np.where(valid_atac[:, None], Y_atac_u, 0.0), axis=0)
    keep_u = (rna_lib_pre > 0.0) & (atac_lib_pre > 0.0)
    n_empty_units_dropped = int(U_pre - int(np.sum(keep_u)))

    if n_empty_units_dropped > 0:
        Y_rna_u = np.ascontiguousarray(Y_rna_u[:, keep_u], dtype=np.float64)
        Y_atac_u = np.ascontiguousarray(Y_atac_u[:, keep_u], dtype=np.float64)
        unit_n_cells = unit_n_cells[keep_u]
        unit_labels = [lbl for lbl, ku in zip(unit_labels, keep_u.tolist()) if ku]
        if W_user is not None:
            W_user = W_user[keep_u]
        surv_donor_pre = unit_donor_idx[keep_u]
        active_d_idx = np.unique(surv_donor_pre)
        P = int(active_d_idx.size)
        donor_ids_out = tuple(donor_ids_out[int(d)] for d in active_d_idx.tolist())
        old_to_new_d = np.full(P_pre, -1, dtype=np.int64)
        old_to_new_d[active_d_idx] = np.arange(P, dtype=np.int64)
        unit_donor_idx = old_to_new_d[surv_donor_pre]
        fold_ids_eff = fold_ids_pre[active_d_idx] if fold_ids_pre is not None else None
        if unit_state_idx is not None:
            surv_state_pre = unit_state_idx[keep_u]
            active_s_idx = np.unique(surv_state_pre)
            S_eff = int(active_s_idx.size)
            state_ids_out = tuple(state_ids_out[int(s)] for s in active_s_idx.tolist())
            old_to_new_s = np.full(S_pre, -1, dtype=np.int64)
            old_to_new_s[active_s_idx] = np.arange(S_eff, dtype=np.int64)
            unit_state_idx = old_to_new_s[surv_state_pre]
        else:
            S_eff = 0
        U = int(Y_rna_u.shape[1])
    else:
        U, P, S_eff = U_pre, P_pre, S_pre
        fold_ids_eff = fold_ids_pre

    # Because kept_keys is sorted by (donor_orig, state_orig) and keep_u preserves order,
    # each surviving donor occupies a contiguous slice!
    if P > 0:
        donor_n_cells = np.bincount(unit_donor_idx, weights=unit_n_cells, minlength=P).astype(np.int64)
        n_u_per_donor_i = np.bincount(unit_donor_idx, minlength=P).astype(np.int64)
        n_u_per_donor = n_u_per_donor_i.astype(np.float64)
        donor_starts = np.empty(P, dtype=np.int64)
        donor_starts[0] = 0
        if P > 1:
            np.cumsum(n_u_per_donor_i[:-1], out=donor_starts[1:])
        is_singleton_donor = U == P and bool(np.all(n_u_per_donor_i == 1))
    else:
        donor_n_cells = np.zeros(0, dtype=np.int64)
        n_u_per_donor_i = np.zeros(0, dtype=np.int64)
        n_u_per_donor = np.zeros(0, dtype=np.float64)
        donor_starts = np.zeros(0, dtype=np.int64)
        is_singleton_donor = True

    E_prof, sf_rna, L_rna_eff, L_rna_raw, L_rna_true = _compute_poisson_debiased_profiles(
        Y_rna_u, valid_rna, unit_n_cells, pseudocount=pseudo_f
    )
    A_prof, sf_atac, L_atac_eff, L_atac_raw, L_atac_true = _compute_poisson_debiased_profiles(
        Y_atac_u, valid_atac, unit_n_cells, pseudocount=pseudo_f
    )

    if P > 0:
        donor_rna_true = _sum_by_donor_contiguous(L_rna_true, donor_starts, is_singleton_donor)
        donor_atac_true = _sum_by_donor_contiguous(L_atac_true, donor_starts, is_singleton_donor)
        n_nonempty_donors = int(np.sum((donor_rna_true > 0.0) & (donor_atac_true > 0.0)))
    else:
        n_nonempty_donors = 0

    # Step 4: Construct unit-level confounder matrix W_eff and drop constant columns before D2 check
    w_cols: list[np.ndarray] = []
    w_names: list[str] = []
    if W_user is not None and W_user.shape[1] > 0:
        w_cols.append(W_user)
        w_names.extend([f"W_{j}" for j in range(W_user.shape[1])])

    if auto_confounders and U > 0:
        log_rna_d = np.log(np.maximum(L_rna_raw, 1.0))
        log_atac_d = np.log(np.maximum(L_atac_raw, 1.0))
        log_ratio = log_atac_d - log_rna_d
        w_cols.append(np.column_stack([log_rna_d, log_atac_d, log_ratio]))
        w_names.extend(["log_rna_depth", "log_atac_depth", "log_atac_rna_ratio"])
        if unit_state_idx is not None and S_eff >= 2:
            state_ind = (unit_state_idx[:, None] == np.arange(1, S_eff, dtype=np.int64)[None, :]).astype(np.float64)
            w_cols.append(state_ind)
            w_names.extend([f"cell_state_{state_ids_out[s]}" for s in range(1, S_eff)])

    W_eff_raw = np.hstack(w_cols) if (w_cols and U > 0) else np.empty((U, 0), dtype=np.float64)
    if U > 0 and W_eff_raw.shape[1] > 0:
        w_sd = np.std(W_eff_raw, axis=0, ddof=0)
        keep_w = w_sd > 1e-12
        W_eff = W_eff_raw[:, keep_w]
        w_names = [nm for nm, kw in zip(w_names, keep_w.tolist()) if kw]
    else:
        W_eff = np.empty((U, 0), dtype=np.float64)
        w_names = []
    p_w = int(W_eff.shape[1])

    # Step 5: Donor-level fold partition (strictly never splitting a biological donor!)
    donor_rna_depth = (
        _sum_by_donor_contiguous(L_rna_raw, donor_starts, is_singleton_donor)
        if P > 0
        else np.zeros(0, dtype=np.float64)
    )
    if P >= min_donors_i:
        donor_folds, L_folds = _assign_balanced_donor_folds(
            donor_rna_depth, n_folds=n_folds, fold_ids=fold_ids_eff, seed=seed
        )
    elif P >= 2 and fold_ids_eff is None and (n_folds is None or int(n_folds) <= P):
        donor_folds, L_folds = _assign_balanced_donor_folds(
            donor_rna_depth, n_folds=n_folds, fold_ids=None, seed=seed
        )
    else:
        donor_folds = np.zeros(P, dtype=np.int64)
        L_folds = 1 if P > 0 else 0
    unit_folds = donor_folds[unit_donor_idx] if U > 0 else np.zeros(0, dtype=np.int64)

    # Pre-allocate pair outputs
    testable = np.zeros(n_pairs, dtype=bool)
    untestable_reason: list[str] = ["" for _ in range(n_pairs)]
    beta = np.full(n_pairs, np.nan, dtype=np.float64)
    se_cr2 = np.full(n_pairs, np.nan, dtype=np.float64)
    t_stat = np.full(n_pairs, np.nan, dtype=np.float64)
    df_bm = np.full(n_pairs, np.nan, dtype=np.float64)
    p_cr2 = np.full(n_pairs, np.nan, dtype=np.float64)
    q_bh = np.full(n_pairs, np.nan, dtype=np.float64)
    q_by = np.full(n_pairs, np.nan, dtype=np.float64)
    p_spa = np.full(n_pairs, np.nan, dtype=np.float64)
    p_exact = np.full(n_pairs, np.nan, dtype=np.float64)
    p_rand = np.full(n_pairs, np.nan, dtype=np.float64)
    overlap_ratio = np.full(n_pairs, np.nan, dtype=np.float64)
    max_lev_out = np.full(n_pairs, np.nan, dtype=np.float64)
    J_denom_out = np.full(n_pairs, np.nan, dtype=np.float64)

    bg_n_used = np.zeros(n_pairs, dtype=np.int64)
    bg_n_exact_stratum = np.zeros(n_pairs, dtype=np.int64)
    p_trans_emp = np.full(n_pairs, np.nan, dtype=np.float64)
    q_trans_bh = np.full(n_pairs, np.nan, dtype=np.float64)
    bg_mean_t = np.full(n_pairs, np.nan, dtype=np.float64)
    bg_sd_t = np.full(n_pairs, np.nan, dtype=np.float64)
    bg_z_mean = np.full(n_pairs, np.nan, dtype=np.float64)
    bg_inflation_sd = np.full(n_pairs, np.nan, dtype=np.float64)
    bg_z_calibrated = np.full(n_pairs, np.nan, dtype=np.float64)
    p_trans_z_cal = np.full(n_pairs, np.nan, dtype=np.float64)
    bg_inflation_sd_global = math.nan

    crispri_tested = np.zeros(n_pairs, dtype=bool)
    crispri_lfc = np.full(n_pairs, np.nan, dtype=np.float64)
    crispri_p = np.full(n_pairs, np.nan, dtype=np.float64)
    crispri_concordant = np.zeros(n_pairs, dtype=bool)
    p_iut_causal = np.full(n_pairs, np.nan, dtype=np.float64)
    q_iut_causal = np.full(n_pairs, np.nan, dtype=np.float64)

    donor_scores_soa = np.full((P, n_pairs), np.nan, dtype=np.float64)
    donor_beta_d = np.full((P, n_pairs), np.nan, dtype=np.float64)
    donor_precision_d = np.full((P, n_pairs), np.nan, dtype=np.float64)
    exact_method = "none"

    # Guard: biological donor count (non-empty in both assays) & biological-donor training fold support
    fold_support_ok = True
    if P >= min_donors_i and n_nonempty_donors >= min_donors_i and p_w > 0:
        min_tr_donors = min(3, P - 1)
        for ell in range(L_folds):
            val_d = int(np.sum(donor_folds == ell))
            tr_d = P - val_d
            val_u = int(np.sum(unit_folds == ell))
            tr_u = U - val_u
            if val_d > 0 and (tr_d < min_tr_donors or tr_u < 3):
                fold_support_ok = False
                break

    if P < min_donors_i or n_nonempty_donors < min_donors_i:
        untestable_reason = ["insufficient_donors" for _ in range(n_pairs)]
    elif not fold_support_ok:
        untestable_reason = ["insufficient_fold_support" for _ in range(n_pairs)]
    elif n_pairs > 0:
        # Step 6: O(G + M) Batched Donor-Cross-Fitted Robinson DML Nuisance Residualization
        cand_genes = np.unique(pair_gene_idx)
        act_genes = cand_genes[valid_rna[cand_genes]]
        gene_to_act = np.full(G, -1, dtype=np.int64)
        gene_to_act[act_genes] = np.arange(act_genes.size, dtype=np.int64)

        if n_bg_i > 0:
            peak_pos_any = valid_atac & (np.sum(np.where(valid_atac[:, None], Y_atac_u, 0.0), axis=1) > 0.0)
            cand_peaks = np.unique(pair_peak_idx)
            peak_keep = peak_pos_any.copy()
            peak_keep[cand_peaks] |= valid_atac[cand_peaks]
            act_peaks = np.flatnonzero(peak_keep)
        else:
            cand_peaks = np.unique(pair_peak_idx)
            act_peaks = cand_peaks[valid_atac[cand_peaks]]

        peak_to_act = np.full(M, -1, dtype=np.int64)
        peak_to_act[act_peaks] = np.arange(act_peaks.size, dtype=np.int64)

        G_act = int(act_genes.size)
        M_act = int(act_peaks.size)

        if G_act > 0 and M_act > 0:
            E_act = np.ascontiguousarray(E_prof[act_genes], dtype=np.float64)  # (G_act, U)
            A_act = np.ascontiguousarray(A_prof[act_peaks], dtype=np.float64)  # (M_act, U)

            E_hat = np.empty_like(E_act)
            A_hat = np.empty_like(A_act)

            if p_w == 0:
                # Wave 0D D2: bypass out-of-fold intercept subtraction when W_eff has 0 non-constant columns
                E_hat[:] = np.mean(E_act, axis=1, keepdims=True)
                A_hat[:] = np.mean(A_act, axis=1, keepdims=True)
                imbalanced_peaks = None
            else:
                imbalanced_peaks = (
                    _check_custom_fold_imbalance_peaks(
                        A_act, donor_starts, n_u_per_donor, is_singleton_donor, donor_folds, L_folds
                    )
                    if (fold_ids is not None and 2 <= L_folds < P)
                    else None
                )
                for ell in range(L_folds):
                    val_u = np.flatnonzero(unit_folds == ell)
                    if val_u.size == 0:
                        continue
                    tr_u = np.flatnonzero(unit_folds != ell)
                    svd_f = _prepare_fold_svd(W_eff[tr_u], W_eff[val_u], basis_l)
                    df_max_f = float(tr_u.size - 1)
                    E_hat[:, val_u] = _gcv_ridge_predict_batch(
                        svd_f, E_act[:, tr_u], r_grid, df_max=df_max_f
                    )
                    A_hat[:, val_u] = _gcv_ridge_predict_batch(
                        svd_f, A_act[:, tr_u], r_grid, df_max=df_max_f
                    )

            E_check = E_act - E_hat
            E_check_mean = np.mean(E_check, axis=1)
            E_tilde = E_check - E_check_mean[:, None]

            A_check = A_act - A_hat
            A_tilde = A_check - np.mean(A_check, axis=1, keepdims=True)

            # Gene-level precomputations (O(G_act * U))
            E_raw_c = E_act - np.mean(E_act, axis=1, keepdims=True)
            E_obs_c2 = np.einsum("ij,ij->i", E_raw_c, E_raw_c)
            E_obs_2 = np.einsum("ij,ij->i", E_act, E_act)
            gene_ok = np.isfinite(E_obs_c2) & (E_obs_c2 > 1e-12)
            r0_gene = _sum_by_donor_contiguous(E_tilde, donor_starts, is_singleton_donor)  # (G_act, P)

            # Peak-level precomputations (O(M_act * U)): D3 estimability, leverage, CR2 & Bell-McCaffrey df
            peak_geom = _precompute_peak_cr2_geometry(
                A_tilde,
                A_act,
                W_eff,
                donor_starts,
                n_u_per_donor,
                is_singleton_donor,
                basis_mode=basis_l,
                min_overlap_ratio=min_ov,
                max_leverage=max_lev,
                imbalanced_peaks=imbalanced_peaks,
            )
            peak_ok = peak_geom["peak_ok"]
            peak_reason = peak_geom["peak_reason"]

            p_act_idx = peak_to_act[pair_peak_idx]
            g_act_idx = gene_to_act[pair_gene_idx]

            eval_mask = np.zeros(n_pairs, dtype=bool)
            for k in range(n_pairs):
                pa = int(p_act_idx[k])
                ga = int(g_act_idx[k])
                if ga < 0:
                    untestable_reason[k] = "invalid_gene_counts"
                    continue
                if pa < 0:
                    untestable_reason[k] = "invalid_peak_counts"
                    continue
                overlap_ratio[k] = float(peak_geom["overlap_ratio"][pa])
                max_lev_out[k] = float(peak_geom["max_lev"][pa])
                J_denom_out[k] = float(peak_geom["J"][pa])
                df_bm[k] = float(peak_geom["df_bm"][pa])
                if not bool(gene_ok[ga]):
                    untestable_reason[k] = "low_gene_variance"
                    continue
                if not bool(peak_ok[pa]):
                    untestable_reason[k] = str(peak_reason[pa])
                    continue
                eval_mask[k] = True

            eval_idx = np.flatnonzero(eval_mask)
            if eval_idx.size > 0:
                ev_res = _eval_pairs_cr2_chunked(
                    p_act_idx[eval_idx],
                    g_act_idx[eval_idx],
                    A_tilde,
                    E_tilde,
                    E_hat,
                    E_check_mean,
                    E_obs_c2,
                    E_obs_2,
                    r0_gene,
                    peak_geom,
                    donor_starts,
                    is_singleton_donor,
                    return_donor_scores=True,
                )
                d4_ok_ev = ev_res["d4_ok"]
                beta[eval_idx] = ev_res["beta"]
                se_cr2[eval_idx] = ev_res["se_cr2"]
                t_stat[eval_idx] = ev_res["t_stat"]
                donor_scores_soa[:, eval_idx] = ev_res["scores_d"]
                donor_beta_d[:, eval_idx] = ev_res["beta_d"]
                donor_precision_d[:, eval_idx] = peak_geom["s2"][p_act_idx[eval_idx]].T

                for pos_i, k in enumerate(eval_idx.tolist()):
                    if not bool(d4_ok_ev[pos_i]):
                        untestable_reason[k] = "numerically_saturated"
                        donor_precision_d[:, k] = np.nan

                ok_k = eval_idx[d4_ok_ev]
                if ok_k.size > 0:
                    testable[ok_k] = True
                    p_cr2[ok_k] = np.clip(
                        np.asarray(t_sf_two_sided(np.abs(t_stat[ok_k]), df_bm[ok_k]), dtype=np.float64),
                        0.0,
                        1.0,
                    )
                    q_bh = bh_adjust(p_cr2)
                    q_by = _by_adjust(p_cr2)

                    sc_ok = np.ascontiguousarray(donor_scores_soa[:, ok_k], dtype=np.float64)
                    spa_out = spa_signflip_cr2(sc_ok, backend=exact_backend)
                    p_spa[ok_k] = np.asarray(spa_out["p_spa"], dtype=np.float64)

                    if not compute_exact_signflip:
                        p_rand[ok_k] = p_spa[ok_k]
                        exact_method = "spa_cr2"
                    elif p_w == 0 and cell_states is None:
                        p_perm_ok, exact_method = _compute_donor_permutation_p_exact(
                            ok_k,
                            p_act_idx,
                            g_act_idx,
                            A_act,
                            A_tilde,
                            E_act,
                            E_tilde,
                            max_flips=max_flips_i,
                            seed=seed,
                            exact_backend=exact_backend,
                        )
                        p_exact[ok_k] = p_perm_ok
                        p_rand[ok_k] = p_exact[ok_k]
                    else:
                        # Residualized / multi-state donor scores lack exact finite-sample sign-flip symmetry
                        p_exact[ok_k] = np.nan
                        p_rand[ok_k] = p_spa[ok_k]
                        exact_method = (
                            "exact_perm_unavailable_with_confounders"
                            if p_w > 0
                            else "exact_perm_unavailable_multistate"
                        )

                    # Step 7: Label-blind GC & Accessibility-Matched Trans-Chromosome Background Null
                    if n_bg_i > 0:
                        peak_mean_atac = np.mean(Y_atac_u[act_peaks] / L_atac_eff[None, :], axis=1)
                        peak_gc_act = peak_gc_arr[act_peaks] if peak_gc_arr is not None else None
                        g_chr_act = tuple(g_chr_all[int(g)] for g in act_genes.tolist())
                        p_chr_act = tuple(p_chr_all[int(m)] for m in act_peaks.tolist())

                        bg_pair_k, bg_m_act, bg_g_act, _bg_sampled_exact = _sample_matched_trans_peaks(
                            ok_k,
                            p_act_idx,
                            g_act_idx,
                            pair_peak_idx,
                            pair_gene_idx,
                            g_chr_act,
                            p_chr_act,
                            peak_ok,
                            peak_mean_atac,
                            peak_gc_act,
                            n_bg_peaks=n_bg_i,
                            bg_seed=bg_seed,
                        )
                        if bg_m_act.size > 0:
                            bg_ev = _eval_pairs_cr2_chunked(
                                bg_m_act,
                                bg_g_act,
                                A_tilde,
                                E_tilde,
                                E_hat,
                                E_check_mean,
                                E_obs_c2,
                                E_obs_2,
                                r0_gene,
                                peak_geom,
                                donor_starts,
                                is_singleton_donor,
                                return_donor_scores=False,
                            )
                            bg_t_all = bg_ev["t_stat"]
                            bg_ok_all = bg_ev["d4_ok"] & np.isfinite(bg_t_all)
                            bg_df_all = peak_geom["df_bm"][bg_m_act]
                            bg_z_all = _signed_z_from_t_and_df(bg_t_all, bg_df_all)
                            obs_z_ok = _signed_z_from_t_and_df(t_stat[ok_k], df_bm[ok_k])
                            obs_z_map = {int(k_i): float(zv) for k_i, zv in zip(ok_k.tolist(), obs_z_ok.tolist())}

                            uniq_k, starts, counts_k = np.unique(bg_pair_k, return_index=True, return_counts=True)
                            for k_i, st, cnt in zip(uniq_k.tolist(), starts.tolist(), counts_k.tolist()):
                                sl = slice(st, st + cnt)
                                m_v = bg_ok_all[sl]
                                b_eff = int(np.sum(m_v))
                                bg_n_used[k_i] = b_eff
                                bg_n_exact_stratum[k_i] = b_eff
                                if b_eff == 0:
                                    continue
                                t_bg = bg_t_all[sl][m_v]
                                abs_obs = abs(float(t_stat[k_i]))
                                tol_t = 1e-12 * max(1.0, abs_obs)
                                n_exc = int(np.sum(np.abs(t_bg) >= abs_obs - tol_t))
                                p_trans_emp[k_i] = float(1 + n_exc) / float(1 + b_eff)
                                bg_mean_t[k_i] = float(np.mean(t_bg))
                                if b_eff >= 2:
                                    bg_sd_t[k_i] = float(np.std(t_bg, ddof=1))

                                z_bg = bg_z_all[sl][m_v]
                                z_bg = z_bg[np.isfinite(z_bg)]
                                b_z = int(z_bg.size)
                                if b_z >= 1:
                                    zm = float(np.mean(z_bg))
                                    bg_z_mean[k_i] = zm
                                    if b_z >= 2:
                                        zsd = float(np.std(z_bg, ddof=1))
                                        bg_inflation_sd[k_i] = zsd
                                        z_obs_k = obs_z_map[k_i]
                                        if math.isfinite(z_obs_k) and math.isfinite(zsd):
                                            # Exact finite-B prediction-interval standardization + Student-t_{B-1}.
                                            # Conservative intersection-union excess above trans background mean zm:
                                            # penalizes same-sign background bias without ever inflating |z| when
                                            # z_obs and zm have opposite signs, and floors p_trans_z_cal >= p_cr2.
                                            pred_scale = max(zsd, 1.0) * math.sqrt(1.0 + 1.0 / float(b_z))
                                            if z_obs_k * zm > 0.0:
                                                z_excess = (z_obs_k - zm) if abs(z_obs_k) > abs(zm) else 0.0
                                            else:
                                                z_excess = z_obs_k
                                            z_cal = z_excess / pred_scale
                                            bg_z_calibrated[k_i] = z_cal
                                            p_cal_raw = float(
                                                min(1.0, max(0.0, t_sf_two_sided(abs(z_cal), float(b_z - 1))))
                                            )
                                            p_cr2_k = float(p_cr2[k_i])
                                            p_trans_z_cal[k_i] = (
                                                max(p_cal_raw, p_cr2_k) if math.isfinite(p_cr2_k) else p_cal_raw
                                            )

                            q_trans_bh = bh_adjust(p_trans_emp)
                            fin_inf = bg_inflation_sd[np.isfinite(bg_inflation_sd)]
                            if fin_inf.size > 0:
                                bg_inflation_sd_global = float(np.median(fin_inf))
        else:
            for k in range(n_pairs):
                if gene_to_act[pair_gene_idx[k]] < 0:
                    untestable_reason[k] = "invalid_gene_counts"
                else:
                    untestable_reason[k] = "invalid_peak_counts"

    # Step 8: Optional Enhancer CRISPRi Perturb-seq Causal Triangulation
    if perturb_effects is not None and n_pairs > 0:
        pair_pids = cis["peak_ids"]
        pair_gids = cis["gene_ids"]
        for k in range(n_pairs):
            p_map = perturb_effects.get(pair_pids[k])
            if p_map is None:
                continue
            entry = p_map.get(pair_gids[k])
            if entry is None:
                continue
            if not (isinstance(entry, Sequence) and len(entry) == 2):
                raise ValueError(
                    f"perturb_effects[{pair_pids[k]!r}][{pair_gids[k]!r}] must be a (lfc, p_val) 2-tuple."
                )
            lfc_c = float(entry[0])
            p_c = float(entry[1])
            if not (math.isfinite(lfc_c) and math.isfinite(p_c) and 0.0 <= p_c <= 1.0):
                continue
            crispri_tested[k] = True
            crispri_lfc[k] = lfc_c
            crispri_p[k] = p_c
            if bool(testable[k]) and math.isfinite(float(beta[k])) and math.isfinite(float(p_cr2[k])):
                conc = (float(beta[k]) * lfc_c) < 0.0
                crispri_concordant[k] = conc
                if conc:
                    p_iut_causal[k] = max(float(p_cr2[k]), p_c)
                else:
                    p_iut_causal[k] = 1.0
        q_iut_causal = bh_adjust(p_iut_causal)

    # Step 9: Unified Layer 2 DonorEvidence tensor (SoA P x n_pairs)
    evidence: DonorEvidence | None = None
    if n_pairs > 0 and P > 0:
        evidence = DonorEvidence(
            donor_ids=donor_ids_out,
            orth_scores=donor_scores_soa,
            feature_ids=pair_ids,
            n_obs=donor_n_cells,
            beta_d=donor_beta_d,
            precision_d=donor_precision_d,
            design_type="cr2",
            modality="multiome_peak_gene",
            metadata={
                "window_bp": float(cis["window_bp"]),
                "n_donors": int(P),
                "n_units": int(U),
                "has_cell_states": states_all is not None,
                "n_folds": int(L_folds),
                "basis": basis_l,
                "auto_confounders": bool(auto_confounders),
            },
        )

    return {
        "n_pairs": n_pairs,
        "n_testable": int(np.sum(testable)),
        "peak_idx": pair_peak_idx,
        "gene_idx": pair_gene_idx,
        "peak_ids": cis["peak_ids"],
        "gene_ids": cis["gene_ids"],
        "pair_ids": pair_ids,
        "chrom": cis["chrom"],
        "distance_bp": cis["distance_bp"],
        "abs_distance_bp": cis["abs_distance_bp"],
        "window_bp": float(cis["window_bp"]),
        "n_donors": P,
        "n_nonempty_donors": n_nonempty_donors,
        "n_empty_units_dropped": n_empty_units_dropped,
        "n_units": U,
        "n_cell_states": S_eff,
        "donor_ids": donor_ids_out,
        "unit_labels": tuple(unit_labels),
        "unit_donor_idx": unit_donor_idx,
        "unit_state_idx": unit_state_idx,
        "unit_n_cells": unit_n_cells,
        "donor_n_cells": donor_n_cells,
        "donor_fold_ids": donor_folds,
        "unit_fold_ids": unit_folds,
        "n_folds": L_folds,
        "rna_counts_unit": Y_rna_u,
        "atac_counts_unit": Y_atac_u,
        "rna_size_factors": sf_rna,
        "atac_size_factors": sf_atac,
        "rna_exposure": L_rna_eff,
        "atac_exposure": L_atac_eff,
        "gene_profiles": E_prof,
        "peak_profiles": A_prof,
        "W_effective": W_eff,
        "W_col_names": tuple(w_names),
        "auto_confounders": bool(auto_confounders),
        "basis": basis_l,
        "pseudocount": pseudo_f,
        "alpha": alpha_f,
        "max_flips": max_flips_i,
        "seed": int(seed),
        "testable": testable,
        "untestable_reason": tuple(untestable_reason),
        "beta": beta,
        "se_cr2": se_cr2,
        "t_stat": t_stat,
        "df_bm": df_bm,
        "p_cr2": p_cr2,
        "q_bh": q_bh,
        "q_by": q_by,
        "p_spa": p_spa,
        "p_exact": p_exact,
        "p_rand": p_rand,
        "exact_method": exact_method,
        "overlap_ratio": overlap_ratio,
        "max_leverage": max_lev_out,
        "J_denom": J_denom_out,
        "n_bg_peaks_requested": n_bg_i,
        "bg_n_used": bg_n_used,
        "bg_n_exact_stratum": bg_n_exact_stratum,
        "p_trans_emp": p_trans_emp,
        "q_trans_bh": q_trans_bh,
        "bg_mean_t": bg_mean_t,
        "bg_sd_t": bg_sd_t,
        "bg_z_mean": bg_z_mean,
        "bg_inflation_sd": bg_inflation_sd,
        "bg_inflation_sd_global": bg_inflation_sd_global,
        "bg_z_calibrated": bg_z_calibrated,
        "p_trans_z_cal": p_trans_z_cal,
        "crispri_tested": crispri_tested,
        "crispri_lfc": crispri_lfc,
        "crispri_p": crispri_p,
        "crispri_concordant": crispri_concordant,
        "p_iut_causal": p_iut_causal,
        "q_iut_causal": q_iut_causal,
        "evidence": evidence,
        "donor_evidence": evidence,
    }


# ---------------------------------------------------------------------------
# Layer 2 Human-Auditable Per-Pair Receipt
# ---------------------------------------------------------------------------


def generate_multiome_pair_receipt(
    result: Mapping[str, Any],
    pair: int | str | tuple[str, str] = 0,
    *,
    max_flips: int | None = None,
    seed: int | None = None,
    alpha: float | None = None,
    backend: str = "auto",
) -> FeatureMathReceipt:
    """Emit a verified Layer 2 ``FeatureMathReceipt`` for one cis peak-gene pair.

    Parameters
    ----------
    result : mapping
        Output dictionary from ``run_multiome_peak_gene_cr2``.
    pair : int, str, or (peak_id, gene_id) tuple, default 0
        Pair index, ``"peak_id->gene_id"`` string, or ``(peak_id, gene_id)`` tuple
        (matched directly against ``(peak_ids, gene_ids)`` without delimiter ambiguity).
    max_flips, seed, alpha, backend
        Passed directly to ``quickmaffs.receipts.generate_feature_receipt``.

    Returns
    -------
    FeatureMathReceipt
        Standalone Python and Base-R replay scripts verifiable via
        ``quickmaffs.receipts.verify_receipt_replay(receipt)``.
    """
    ev = result.get("evidence", result.get("donor_evidence"))
    if not isinstance(ev, DonorEvidence):
        raise ValueError(
            "result does not contain a valid DonorEvidence tensor; run run_multiome_peak_gene_cr2 with >= 1 cis pair."
        )
    pair_ids = result["pair_ids"]
    n_pairs = len(pair_ids)
    if isinstance(pair, (int, np.integer)) and not isinstance(pair, (bool, np.bool_)):
        idx = int(pair)
        if idx < 0:
            idx += n_pairs
        if idx < 0 or idx >= n_pairs:
            raise IndexError(f"Pair index {int(pair)} out of bounds for n_pairs={n_pairs}.")
    elif isinstance(pair, tuple) and len(pair) == 2:
        p_target, g_target = str(pair[0]), str(pair[1])
        pair_tuples = list(zip(result["peak_ids"], result["gene_ids"]))
        try:
            idx = pair_tuples.index((p_target, g_target))
        except ValueError as exc:
            raise KeyError(f"Pair {(p_target, g_target)!r} not found in result.") from exc
    elif isinstance(pair, str):
        try:
            idx = list(pair_ids).index(pair)
        except ValueError as exc:
            raise KeyError(f"Pair {pair!r} not found in result['pair_ids'].") from exc
    else:
        raise TypeError(f"pair must be int, str, or (peak_id, gene_id) tuple, got {type(pair).__name__}.")

    alpha_use = float(result.get("alpha", 0.05)) if alpha is None else float(alpha)
    max_flips_use = int(result.get("max_flips", 131072)) if max_flips is None else int(max_flips)
    seed_use = int(result.get("seed", 0)) if seed is None else int(seed)
    n_tests = max(int(result.get("n_testable", n_pairs)), 1)

    # For unconfounded single-unit binary accessibility peaks (W_effective empty,
    # cell_states=None), emit a verified exact two-arm donor permutation receipt!
    W_eff = result.get("W_effective")
    is_unconfounded_single = (
        W_eff is not None
        and np.asarray(W_eff).ndim == 2
        and int(np.asarray(W_eff).shape[1]) == 0
        and result.get("unit_state_idx") is None
        and int(result.get("n_donors", 0)) == int(result.get("n_units", -1))
        and bool(result["testable"][idx])
    )
    if is_unconfounded_single:
        m_idx = int(result["peak_idx"][idx])
        g_idx = int(result["gene_idx"][idx])
        arm_mask = _binary_arm_mask(np.asarray(result["peak_profiles"][m_idx], dtype=np.float64))
        e_vec = np.asarray(result["gene_profiles"][g_idx], dtype=np.float64)
        if arm_mask is not None and np.all(np.isfinite(e_vec)):
            ev_two_arm = DonorEvidence(
                donor_ids=ev.donor_ids,
                orth_scores=e_vec,
                feature_ids=(pair_ids[idx],),
                n_obs=ev.n_obs,
                beta_d=None if ev.beta_d is None else ev.beta_d[:, idx : idx + 1],
                precision_d=None if ev.precision_d is None else ev.precision_d[:, idx : idx + 1],
                arm_labels=arm_mask,
                design_type="two_arm",
                modality=ev.modality,
                metadata=dict(ev.metadata),
            )
            return generate_feature_receipt(
                ev_two_arm,
                feature=0,
                effect=float(result["beta"][idx]),
                se=float(result["se_cr2"][idx]),
                stat=float(result["t_stat"][idx]),
                df=float(result["df_bm"][idx]),
                p_param=float(result["p_cr2"][idx]),
                q_val=float(result["q_bh"][idx]),
                max_flips=max_flips_use,
                seed=seed_use,
                alpha=alpha_use,
                n_tests=n_tests,
                backend=backend,
            )

    rec = generate_feature_receipt(
        ev,
        feature=idx,
        effect=float(result["beta"][idx]),
        se=float(result["se_cr2"][idx]),
        stat=float(result["t_stat"][idx]),
        df=float(result["df_bm"][idx]),
        p_param=float(result["p_cr2"][idx]),
        q_val=float(result["q_bh"][idx]),
        max_flips=max_flips_use,
        seed=seed_use,
        alpha=alpha_use,
        n_tests=n_tests,
        backend=backend,
    )
    exact_method = str(result.get("exact_method", ""))
    if exact_method in ("exact_perm_unavailable_with_confounders", "exact_perm_unavailable_multistate"):
        note = (
            f"Exact finite-sample randomization is unavailable ({exact_method}); "
            "run_multiome_peak_gene_cr2 reports p_exact=NaN, calibrated CR2 p_param, "
            "and asymptotic Rademacher saddlepoint p_spa (receipt replays additive donor-score diagnostics)."
        )
        rec = _dc_replace(rec, warnings=rec.warnings + (note,))
    elif exact_method in ("exact_perm", "mc_perm"):
        note = (
            f"Continuous donor accessibility uses donor permutation ({exact_method}, "
            f"result p_exact={float(result['p_exact'][idx]):.6g}); "
            "this CR2 receipt replays additive donor-score SPA-CR2 and diagnostic Rademacher envelope."
        )
        rec = _dc_replace(rec, warnings=rec.warnings + (note,))
    return rec
