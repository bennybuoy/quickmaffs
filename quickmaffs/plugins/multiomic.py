"""Directional Multi-Omic Evidence Fusion & Mechanistic Decomposition Plugin for quickmaffs.

Pure NumPy + stdlib ``math`` + existing ``quickmaffs`` helpers (ZERO SciPy dependency).

Implements:
  1. ``combine_modalities``:
     - **Paired-donor cross-modality correlation adjustment**: accepts or estimates
       the cross-modality null correlation matrix ``R`` in ``R^{M x M}`` via explicit
       ``paired_corr``, paired sample-level ``residual_pairs``, or robust
       Gnanadesikan-Kettenring MAD correlation on standardized z-scores
       (``estimate_corr_from_z=True``; default ``I_M`` for independent cohorts).
     - **Concordant directional test** (``z_concordant``, ``p_concordant``,
       ``q_concordant``, ``sign_concordant``): exact marginal normal-quantile
       transform ``z_{g,m} = sign(beta_{g,m}) * Phi^{-1}(1 - p_{g,m} / 2)`` from
       Student-t (or supplied) p-values so small-df marginal tails never inflate
       normal Z, combined via correlation-adjusted Stouffer/Brown-Kost:
       ``Z_conc = (w^T z) / sqrt(w^T R w)``. Exact under jointly normal transformed
       scores; opposite-sign signals subtract (cancelling equal opposing evidence to
       ``Z = 0``), and ``sign_concordant`` flags strict all-modality sign agreement.
     - **Omnibus any-direction test** (``p_omnibus``, ``q_omnibus``): Liu & Xie
       (2020, JASA) Cauchy Combination Test (CCT), tail-asymptotically valid under
       arbitrary unknown cross-modality correlation, with exact ``math.fsum``
       order-invariant summation, cancellation-free tail math, and exact single-assay
       passthrough when ``k_g == 1``.
     - **Cross-modality scale-propagated robustness** (``p_concordant_scale``,
       ``q_concordant_scale``, ``p_omnibus_scale``, ``q_omnibus_scale``): propagates
       per-modality global compositional scale uncertainty via
       ``scale_propagated_pvalues``, preserves ``run_de`` separation guards /
       ``mu_scale_shift`` / ``lfc_threshold``, and analytically attenuates sampling
       correlations ``R_scale = D_a R D_a + (I - D_a^2)`` under independent scale
       errors.
  2. ``mechanistic_decomposition``:
     - Unifies Scale-Safe EISA (Intron vs Exon: mRNA stability), RNA vs Protein
       (translational buffering / post-transcriptional stabilization / degradation),
       and Expression vs Splicing-NMD.
     - Tests the paired difference ``delta = beta_sec - beta_pri`` with scale- and
       cancellation-free PSD-safe variance
       ``V_diff = SE_pri^2 + SE_sec^2 - 2 rho SE_pri SE_sec + gamma_pri^2 + gamma_sec^2``
       (treating ``gamma_primary`` and ``gamma_secondary`` as independent layer-specific
       scale uncertainties; if an identical offset shifts both layers equally, supply
       the net differential scale uncertainty), correlated Satterthwaite df
       interpolation bounded in ``[min(df1, df2), df_welch]``, and mutually exclusive
       biological mechanism classification: ``"concordant"``, ``"divergent_amplified"``,
       ``"buffered"``, ``"opposite"``, ``"primary_only"``, ``"secondary_only"``,
       ``"unchanged"``, ``"untestable"``.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .._identifiers import _validate_bool_mask, id_key, identifier_values
from ..exact_inference import DonorEvidence, exact_signflip_cr2, spa_signflip_cr2
from ..inference import bh_adjust
from ..multicontrast import f_sf, matrix_eb_cr2
from ..native_backend import (
    has_core_symbol,
    norm_isf_native,
    norm_sf_native,
    scale_propagated_pvalues_native,
)
from ..receipts import FeatureMathReceipt, generate_feature_receipt
from ..sensitivity import cr2_robustness_frontier

_INV_SQRT_2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_LOG_SQRT_2PI: float = 0.5 * math.log(2.0 * math.pi)
_P_Z_FLOOR: float = 1e-300

_VALID_COMBINE_MODES = ("concordant", "omnibus", "both")
_VALID_ALIGN_MODES = ("common", "inner", "union", "outer")
_MECHANISM_CATEGORIES = (
    "concordant",
    "divergent_amplified",
    "buffered",
    "opposite",
    "primary_only",
    "secondary_only",
    "unchanged",
    "untestable",
)

_VALID_EXTERNAL_PROVENANCE = frozenset({"curated", "external_cohort", "foundation_frozen"})
_VALID_DML_BASIS = ("linear", "quadratic", "spline")
_VALID_DML_EB_MODES = ("auto", "none", "matrix_eb")
_CROSSMODAL_DML_STATES = (
    "opposite_regulation",
    "translational_buffered",
    "post_transcriptionally_amplified",
    "concordant",
    "primary_only",
    "secondary_only",
    "unchanged",
    "untestable",
)
_DEFAULT_RIDGE_GRID = np.logspace(-4.0, 4.0, 33, dtype=np.float64)


# ---------------------------------------------------------------------------
# Pure-NumPy / Native Statistical Primitives (Zero SciPy Dependency)
# ---------------------------------------------------------------------------


def _norm_sf_scalar_pure(x: float) -> float:
    if math.isnan(x):
        return math.nan
    if x == math.inf:
        return 0.0
    if x == -math.inf:
        return 1.0
    return 0.5 * math.erfc(x * _INV_SQRT_2)


def _norm_sf(z: np.ndarray) -> np.ndarray:
    """Exact standard normal survival function P(Z > z), zero SciPy."""
    arr = np.asarray(z, dtype=np.float64)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float64)
    if has_core_symbol("quickmaffs_norm_sf_f64"):
        return np.asarray(norm_sf_native(arr), dtype=np.float64).reshape(arr.shape)
    flat = arr.ravel()
    out = np.fromiter((_norm_sf_scalar_pure(float(v)) for v in flat), dtype=np.float64, count=flat.size)
    return out.reshape(arr.shape)


def _norm_isf_scalar_pure(p: float) -> float:
    """Exact inverse standard normal survival function Phi^{-1}(1 - p) to < 1e-12 down to subnormals."""
    if math.isnan(p) or p < 0.0 or p > 1.0:
        return math.nan
    if p == 0.0:
        return math.inf
    if p == 1.0:
        return -math.inf
    if p == 0.5:
        return 0.0

    sign = 1.0
    q = p
    if q > 0.5:
        sign = -1.0
        q = 1.0 - q

    # Ultra-deep subnormal/near-subnormal tail (q < 1e-290): solve log(sf(x)) = log(q) directly
    if q < 1e-290:
        log_q = math.log(q)
        u = -2.0 * log_q
        x = math.sqrt(max(u - math.log(math.pi * u), 1.0))
        for _ in range(4):
            inv_x2 = 1.0 / (x * x)
            # Asymptotic Mills ratio expansion: sf(x) = phi(x)/x * (1 - x^-2 + 3 x^-4 - 15 x^-6 + 105 x^-8)
            mills = 1.0 + inv_x2 * (-1.0 + inv_x2 * (3.0 + inv_x2 * (-15.0 + inv_x2 * 105.0)))
            log_sf = -0.5 * x * x - _LOG_SQRT_2PI - math.log(x) + math.log(mills)
            # d(log sf)/dx = -phi(x)/sf(x) = -x / mills
            err = log_sf - log_q
            step = err * mills / x
            x += step
            if abs(step) <= 1e-14 * x:
                break
        return sign * x

    # Acklam rational approximation (or asymptotic for deep tails)
    if q >= 0.02425:
        r = 0.5 - q
        r2 = r * r
        num = (
            ((((-3.969683028665376e01 * r2 + 2.209460984245205e02) * r2
               - 2.759285104469687e02) * r2 + 1.383577518672690e02) * r2
             - 3.066479806614716e01) * r2 + 2.506628277459239e00
        ) * r
        den = (
            ((((-5.447609879822406e01 * r2 + 1.615858368580409e02) * r2
               - 1.556989798598866e02) * r2 + 6.680131188771972e01) * r2
             - 1.328068155288572e01) * r2 + 1.0
        )
        x = num / den
    elif q >= 1e-15:
        r = math.sqrt(-2.0 * math.log(q))
        num = (
            ((((-7.784894002430293e-03 * r - 3.223964580411365e-01) * r
               - 2.400758277161838e00) * r - 2.549732539343734e00) * r
             + 4.374664141464968e00) * r + 2.938163982698783e00
        )
        den = (
            (((7.784695709041462e-03 * r + 3.224671290700398e-01) * r
              + 2.445134137142996e00) * r + 3.754408661907416e00) * r + 1.0
        )
        x = -num / den
    else:
        u = -2.0 * math.log(q)
        x = math.sqrt(max(u - math.log(math.pi * u), 1.0))

    # Up to 5 Halley polish steps against erfc(x / sqrt(2)) / 2 = q
    for _ in range(5):
        sf = 0.5 * math.erfc(x * _INV_SQRT_2)
        if sf == 0.0:
            break
        err = sf - q
        if abs(err) <= 1e-15 * q:
            break
        pdf = _INV_SQRT_2PI * math.exp(-0.5 * x * x)
        if pdf == 0.0:
            break
        u_step = err / pdf
        denom = 1.0 - 0.5 * x * u_step
        if denom > 0.1:
            x += u_step / denom
        else:
            x += u_step

    return sign * x


def _norm_isf(p: np.ndarray) -> np.ndarray:
    """Exact inverse standard normal survival function Phi^{-1}(1 - p), zero SciPy."""
    arr = np.asarray(p, dtype=np.float64)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float64)
    if has_core_symbol("quickmaffs_norm_isf_f64"):
        return np.asarray(norm_isf_native(arr), dtype=np.float64).reshape(arr.shape)
    flat = arr.ravel()
    out = np.fromiter((_norm_isf_scalar_pure(float(v)) for v in flat), dtype=np.float64, count=flat.size)
    return out.reshape(arr.shape)


def _student_two_sided_p(t_stat: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Exact two-sided Student-t p-value P(|T_df| >= |t|), zero SciPy."""
    t_arr, df_arr = np.broadcast_arrays(
        np.asarray(t_stat, dtype=np.float64),
        np.asarray(df, dtype=np.float64),
    )
    if t_arr.size == 0:
        return np.empty(t_arr.shape, dtype=np.float64)

    out = np.full(t_arr.shape, np.nan, dtype=np.float64)
    valid_df = (np.isfinite(df_arr) | np.isposinf(df_arr)) & (df_arr > 0.0)
    inf_t = np.isinf(t_arr) & valid_df
    out[inf_t] = 0.0

    fin_mask = np.isfinite(t_arr) & valid_df
    if not np.any(fin_mask):
        return out

    t_fin = np.abs(t_arr[fin_mask])
    df_fin = df_arr[fin_mask]

    if has_core_symbol("quickmaffs_scale_propagated_pvalues_f64"):
        res = scale_propagated_pvalues_native(
            lfc_log2=t_fin,
            se_log2=np.ones(t_fin.size, dtype=np.float64),
            df=df_fin,
            gamma_scale=0.0,
            mu_scale_shift=0.0,
        )
        out[fin_mask] = np.clip(res["p_scale"], 0.0, 1.0)
        return out

    # Pure-Python/NumPy exact path: T^2 ~ F(1, df) for finite df, 2*Phi(-|t|) for df = inf
    p_fin = np.empty(t_fin.size, dtype=np.float64)
    inf_df = np.isposinf(df_fin)
    if np.any(inf_df):
        p_fin[inf_df] = np.clip(2.0 * _norm_sf(t_fin[inf_df]), 0.0, 1.0)
    fin_df = ~inf_df
    if np.any(fin_df):
        t_sub = t_fin[fin_df]
        df_sub = df_fin[fin_df]
        # Avoid t^2 float64 overflow for huge |t| > 1e140 via exact incomplete-beta asymptotics
        huge = t_sub > 1e140
        p_sub = np.empty(t_sub.size, dtype=np.float64)
        if np.any(~huge):
            f_val = t_sub[~huge] * t_sub[~huge]
            p_sub[~huge] = np.clip(np.asarray(f_sf(f_val, 1.0, df_sub[~huge]), dtype=np.float64), 0.0, 1.0)
        if np.any(huge):
            for k_idx in np.flatnonzero(huge):
                nu = float(df_sub[k_idx])
                tv = float(t_sub[k_idx])
                a = 0.5 * nu
                log_b = math.lgamma(a) + math.lgamma(0.5) - math.lgamma(a + 0.5)
                log_p = a * (math.log(nu) - 2.0 * math.log(tv)) - math.log(a) - log_b
                p_sub[k_idx] = 0.0 if log_p < -745.0 else min(1.0, math.exp(log_p))
        p_fin[fin_df] = p_sub
    out[fin_mask] = p_fin
    return out


def _student_cdf_pure(x: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Exact Student-t CDF P(T_df <= x) via two-sided tail, zero SciPy."""
    two_sided = _student_two_sided_p(x, df)
    return np.where(x >= 0.0, 1.0 - 0.5 * two_sided, 0.5 * two_sided)


def _scale_propagated_p_pure(
    lfc: np.ndarray,
    se: np.ndarray,
    df: np.ndarray,
    gamma_scale: float,
) -> np.ndarray:
    """Pure-NumPy Gauss-Legendre convolution for Student-t + Gaussian scale uncertainty."""
    from numpy.polynomial.legendre import leggauss

    d = np.abs(np.asarray(lfc, dtype=np.float64))
    s = np.asarray(se, dtype=np.float64)
    nu = np.asarray(df, dtype=np.float64)
    n = d.size
    out = np.full(n, np.nan, dtype=np.float64)
    good = np.isfinite(d) & np.isfinite(s) & (s > 0.0) & ((np.isfinite(nu) & (nu > 0.0)) | np.isposinf(nu))
    if not np.any(good):
        return out

    dg, sg, nug = d[good], s[good], nu[good]
    p_zero = _student_two_sided_p(dg / sg, nug)
    if gamma_scale <= 0.0:
        out[good] = p_zero
        return out

    pv = np.empty(dg.size, dtype=np.float64)
    # Unit-free scaling so s * T + gamma * Z never overflows/underflows
    scale = np.maximum(sg, gamma_scale)
    s_u = sg / scale
    g_u = gamma_scale / scale
    d_u = dg / scale
    tot_u = np.hypot(s_u, g_u)
    with np.errstate(over="ignore"):
        z_tot = d_u / tot_u
        # Edgeworth kurtosis correction (z * s/tot)^4 / (4*df) matching quickmaffs/scale.py
        edgeworth = (z_tot * (s_u / tot_u)) ** 4 / (4.0 * nug)
    gauss = np.isposinf(nug) | ((nug >= 1e5) & (edgeworth < 1e-8))
    if np.any(gauss):
        pv[gauss] = np.clip(2.0 * _norm_sf(z_tot[gauss]), 0.0, 1.0)

    fin = ~gauss
    if np.any(fin):
        df_f = nug[fin]
        d_f = d_u[fin]
        s_f = s_u[fin]
        g_f = g_u[fin]
        nodes, weights = leggauss(48)
        u = 0.5 * (nodes + 1.0)
        w = 0.5 * weights
        with np.errstate(over="ignore", divide="ignore"):
            pivot = np.clip(d_f / g_f, -44.0, 44.0)
        edges = (-44.0, -12.0, -6.0, 0.0, 6.0, 12.0, 44.0)
        total = np.zeros(d_f.size, dtype=np.float64)
        for left, right in zip(edges, edges[1:]):
            anchor = np.clip(pivot, left, right)[:, None]
            for end in (left, right):
                width = float(end) - anchor
                z_grid = anchor + width * (u[None, :] ** 4)
                jac = 4.0 * np.abs(width) * (u[None, :] ** 3)
                with np.errstate(over="ignore", divide="ignore"):
                    arg = (g_f[:, None] * z_grid - d_f[:, None]) / s_f[:, None]
                prob = _student_cdf_pure(arg, np.broadcast_to(df_f[:, None], arg.shape))
                total += np.sum(w[None, :] * jac * np.exp(-0.5 * z_grid * z_grid) * prob, axis=1)
        # Gaussian lower bound for extreme d / gamma where s << gamma
        p_gauss_lb = np.clip(2.0 * _norm_sf(z_tot[fin]), 0.0, 1.0)
        pv[fin] = np.clip(np.maximum(np.maximum(math.sqrt(2.0 / math.pi) * total, p_zero[fin]), p_gauss_lb), 0.0, 1.0)

    out[good] = pv
    return out


def _scale_propagated_p(
    lfc: np.ndarray,
    se: np.ndarray,
    df: np.ndarray,
    gamma_scale: float,
) -> np.ndarray:
    """Exact scale-propagated two-sided p-value (native fast path + pure-NumPy fallback)."""
    lfc_a, se_a, df_a = np.broadcast_arrays(
        np.asarray(lfc, dtype=np.float64),
        np.asarray(se, dtype=np.float64),
        np.asarray(df, dtype=np.float64),
    )
    if lfc_a.size == 0:
        return np.empty(lfc_a.shape, dtype=np.float64)
    if gamma_scale <= 0.0:
        with np.errstate(divide="ignore", invalid="ignore"):
            t_stat = np.where(se_a > 0.0, lfc_a / se_a, np.nan)
        return _student_two_sided_p(t_stat, df_a)
    if has_core_symbol("quickmaffs_scale_propagated_pvalues_f64"):
        res = scale_propagated_pvalues_native(
            lfc_log2=lfc_a.ravel(),
            se_log2=se_a.ravel(),
            df=df_a.ravel(),
            gamma_scale=float(gamma_scale),
            mu_scale_shift=0.0,
        )
        return np.clip(np.asarray(res["p_scale"], dtype=np.float64), 0.0, 1.0).reshape(lfc_a.shape)
    return _scale_propagated_p_pure(lfc_a.ravel(), se_a.ravel(), df_a.ravel(), float(gamma_scale)).reshape(
        lfc_a.shape
    )


# ---------------------------------------------------------------------------
# Strict Input Validation, Alignment & Correlation Estimation Helpers
# ---------------------------------------------------------------------------


def _as_real_float_array(raw: object, name: str, *, allow_scalar: bool = False, ndim: int | None = 1) -> np.ndarray:
    """Strictly convert real numeric inputs to float64, rejecting masked, bool, complex, or wrong ndim."""
    if np.ma.is_masked(raw):
        raise ValueError(f"{name} must not be a masked array.")
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"{name} must be real numeric, got bool {raw!r}.")
    arr = np.asarray(raw)
    if arr.dtype == bool or np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(f"{name} must be real numeric, not boolean.")
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(f"{name} must be real numeric, not complex.")
    if not (np.issubdtype(arr.dtype, np.number) or arr.size == 0):
        raise ValueError(f"{name} must be real numeric, got dtype {arr.dtype}.")
    out = np.asarray(arr, dtype=np.float64)
    if ndim is not None:
        if allow_scalar and out.ndim == 0:
            return out
        if out.ndim != ndim:
            raise ValueError(f"{name} must be {ndim}D, got shape {out.shape}.")
    return out


def _validate_finite_scalar(
    value: object,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    if np.ma.is_masked(value):
        raise ValueError(f"{name} must be a finite numeric scalar, got masked value.")
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite numeric scalar, got bool {value!r}.")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or np.issubdtype(value.dtype, np.bool_) or np.issubdtype(value.dtype, np.complexfloating):
            raise ValueError(f"{name} must be a finite real numeric scalar, got array of shape {value.shape}, dtype {value.dtype}.")
        value = value.item()
    if isinstance(value, complex):
        raise ValueError(f"{name} must be real numeric, got complex {value!r}.")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite numeric scalar, got {value!r}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if lo is not None and (val <= lo if strict_lo else val < lo):
        op = ">" if strict_lo else ">="
        raise ValueError(f"{name} must be {op} {lo}, got {val}.")
    if hi is not None and (val >= hi if strict_hi else val > hi):
        op = "<" if strict_hi else "<="
        raise ValueError(f"{name} must be {op} {hi}, got {val}.")
    return val


def _extract_modality(rec: Mapping[str, object], name: str) -> dict[str, Any]:
    """Parse and validate a single modality dictionary (including run_de & TMT outputs)."""
    if not isinstance(rec, Mapping):
        raise ValueError(f"Modality '{name}' must be a mapping, got {type(rec).__name__}.")
    nested_fit = rec.get("fit") if isinstance(rec.get("fit"), Mapping) else None
    is_run_de = (
        nested_fit is not None
        and "lfc_log2" in nested_fit
        and "p_comp" in rec
        and "p_scale" in rec
    )

    if "lfc_log2" not in rec or rec["lfc_log2"] is None:
        raise ValueError(f"Modality '{name}' must provide 'lfc_log2'.")
    lfc_top = _as_real_float_array(rec["lfc_log2"], f"modality '{name}' lfc_log2", ndim=1)
    G = int(lfc_top.size)

    # For run_de dicts: top-level lfc_log2 may include mu_scale_shift, whereas p_comp corresponds
    # to fit["lfc_log2"]. Keep both aligned cleanly!
    if is_run_de:
        lfc = _as_real_float_array(nested_fit["lfc_log2"], f"modality '{name}' fit.lfc_log2", ndim=1)
        if lfc.size != G:
            raise ValueError(f"Modality '{name}' fit.lfc_log2 length ({lfc.size}) must match lfc_log2 ({G}).")
        lfc_scale_ref = lfc_top
    else:
        lfc = lfc_top
        lfc_scale_ref = lfc_top

    # SE resolution:
    #   - se_sampling: used for precision weights & mechanistic_decomposition (prefers fit["se_log2"] on run_de)
    #   - se_scale: used for scale_propagated_pvalues (prefers se_comp_log2 on run_de for exact pipeline parity)
    se_top = rec.get("se_log2")
    se_comp = rec.get("se_comp_log2")
    se_fit = nested_fit.get("se_log2") if nested_fit is not None else None

    se_sampling_raw = se_top if se_top is not None else (se_fit if se_fit is not None else se_comp)
    se_scale_raw = se_top if se_top is not None else (se_comp if se_comp is not None else se_fit)

    se_sampling = (
        _as_real_float_array(se_sampling_raw, f"modality '{name}' se_log2", ndim=1)
        if se_sampling_raw is not None
        else None
    )
    se_scale = (
        _as_real_float_array(se_scale_raw, f"modality '{name}' se_comp_log2", ndim=1)
        if se_scale_raw is not None
        else None
    )
    if se_sampling is not None and se_sampling.size != G:
        raise ValueError(f"Modality '{name}' se_log2 length ({se_sampling.size}) must match lfc_log2 ({G}).")
    if se_scale is not None and se_scale.size != G:
        raise ValueError(f"Modality '{name}' se_comp_log2 length ({se_scale.size}) must match lfc_log2 ({G}).")

    # df_eff resolution: df_eff -> df -> fit["df_eff"] -> inf
    df_raw = rec.get("df_eff")
    if df_raw is None:
        df_raw = rec.get("df")
    if df_raw is None and nested_fit is not None:
        df_raw = nested_fit.get("df_eff")
    if df_raw is not None:
        df_arr = _as_real_float_array(df_raw, f"modality '{name}' df_eff", allow_scalar=True, ndim=1)
        if df_arr.ndim == 0:
            df = np.full(G, float(df_arr), dtype=np.float64)
        else:
            df = df_arr
            if df.size != G:
                raise ValueError(f"Modality '{name}' df_eff length ({df.size}) must match lfc_log2 ({G}).")
    else:
        df = np.full(G, np.inf, dtype=np.float64)

    # p_values resolution: p_values -> p_comp -> p_raw -> fit["p_raw"]
    p_raw = rec.get("p_values")
    if p_raw is None:
        p_raw = rec.get("p_comp")
    if p_raw is None:
        p_raw = rec.get("p_raw")
    if p_raw is None and nested_fit is not None:
        p_raw = nested_fit.get("p_raw")
    p_supplied = p_raw is not None
    if p_supplied:
        p_vals = _as_real_float_array(p_raw, f"modality '{name}' p_values", ndim=1)
        if p_vals.size != G:
            raise ValueError(f"Modality '{name}' p_values length ({p_vals.size}) must match lfc_log2 ({G}).")
        if np.any(np.isfinite(p_vals) & ((p_vals < 0.0) | (p_vals > 1.0))):
            raise ValueError(f"Modality '{name}' finite p_values must lie in [0, 1].")
    else:
        if se_sampling is None:
            raise ValueError(f"Modality '{name}' must provide 'se_log2'/'se_comp_log2' or 'p_values'.")
        with np.errstate(divide="ignore", invalid="ignore"):
            t_stat = np.where(
                np.isfinite(lfc) & np.isfinite(se_sampling) & (se_sampling > 0.0),
                lfc / se_sampling,
                np.nan,
            )
        p_vals = _student_two_sided_p(t_stat, df)

    # Pre-computed run_de scale p-values & gamma_scale metadata (preserves separation guards & lfc_threshold)
    precomp_p_scale = None
    precomp_gamma = None
    if is_run_de and rec.get("p_scale") is not None:
        precomp_p_scale = _as_real_float_array(rec["p_scale"], f"modality '{name}' p_scale", ndim=1)
        if precomp_p_scale.size != G:
            precomp_p_scale = None
        if rec.get("gamma_scale") is not None:
            try:
                precomp_gamma = _validate_finite_scalar(rec["gamma_scale"], f"modality '{name}' gamma_scale", lo=0.0)
            except ValueError:
                precomp_gamma = None

    # testable resolution: testable -> valid_protein (& converged) -> fit["testable"]
    t_raw = rec.get("testable")
    t_from_valid_prot = False
    if t_raw is None:
        t_raw = rec.get("valid_protein")
        t_from_valid_prot = t_raw is not None
    if t_raw is None and nested_fit is not None:
        t_raw = nested_fit.get("testable")
    if t_raw is not None:
        testable = _validate_bool_mask(t_raw, f"modality '{name}' testable", G).copy()
        if t_from_valid_prot and rec.get("converged") is not None:
            testable &= _validate_bool_mask(rec["converged"], f"modality '{name}' converged", G)
    else:
        testable = np.ones(G, dtype=bool)

    # Exclude unreplicated TMT sentinel rows (se == 1e6, t_stat == 0, p_raw == 1.0)
    t_stat_raw = rec.get("t_stat")
    if t_stat_raw is None and nested_fit is not None:
        t_stat_raw = nested_fit.get("t_stat")
    if t_stat_raw is not None and se_sampling is not None and p_supplied:
        t_chk = np.asarray(t_stat_raw, dtype=np.float64).reshape(-1)
        if t_chk.size == G:
            sentinel = (se_sampling == 1e6) & (t_chk == 0.0) & (p_vals == 1.0)
            testable &= ~sentinel

    # Enforce finiteness & valid domain on base testable mask (do NOT reject unused NaN SE when p was supplied)
    testable &= np.isfinite(lfc) & np.isfinite(p_vals) & (p_vals >= 0.0) & (p_vals <= 1.0)
    if not p_supplied:
        testable &= (
            (se_sampling is not None)
            & np.isfinite(se_sampling)
            & (se_sampling > 0.0)
            & (np.isfinite(df) | np.isposinf(df))
            & (df > 0.0)
        )

    # gene_ids resolution: gene_ids -> genes -> feature_ids
    g_raw = rec.get("gene_ids")
    if g_raw is None:
        g_raw = rec.get("genes")
    if g_raw is None:
        g_raw = rec.get("feature_ids")
    if g_raw is not None:
        gene_ids = identifier_values(g_raw, f"modality '{name}' gene_ids")
        if len(gene_ids) != G:
            raise ValueError(
                f"Modality '{name}' gene_ids length ({len(gene_ids)}) must match lfc_log2 ({G})."
            )
        keys = [id_key(g) for g in gene_ids]
        if len(set(keys)) != len(keys):
            raise ValueError(f"Modality '{name}' contains duplicate gene_ids.")
    else:
        gene_ids = None
        keys = None

    return {
        "name": name,
        "G": G,
        "lfc": lfc,
        "lfc_scale_ref": lfc_scale_ref,
        "se": se_sampling,
        "se_scale": se_scale,
        "df": df,
        "p_vals": p_vals,
        "p_supplied": p_supplied,
        "precomp_p_scale": precomp_p_scale,
        "precomp_gamma": precomp_gamma,
        "testable": testable,
        "gene_ids": gene_ids,
        "keys": keys,
    }


def _align_modalities(
    parsed: list[dict[str, Any]],
    align: str,
) -> tuple[list[object] | None, np.ndarray, list[np.ndarray]]:
    """Align parsed modalities by gene_ids (common/union) or index."""
    M = len(parsed)
    has_ids = [p["gene_ids"] is not None for p in parsed]
    if any(has_ids) and not all(has_ids):
        raise ValueError("Either all modalities must provide 'gene_ids'/'genes', or none.")

    if not all(has_ids):
        lengths = [p["G"] for p in parsed]
        if len(set(lengths)) != 1:
            raise ValueError(
                f"Modalities without 'gene_ids' must have identical lengths; got {lengths}."
            )
        G = lengths[0]
        present = np.ones((G, M), dtype=bool)
        idx_maps = [np.arange(G, dtype=np.int64) for _ in range(M)]
        return None, present, idx_maps

    lookups: list[dict[tuple, int]] = [
        {k: i for i, k in enumerate(p["keys"])} for p in parsed
    ]

    if align in ("common", "inner"):
        common_keys = set(lookups[0].keys())
        for lk in lookups[1:]:
            common_keys &= lk.keys()
        ordered_keys = [k for k in parsed[0]["keys"] if k in common_keys]
        aligned_ids = [parsed[0]["gene_ids"][lookups[0][k]] for k in ordered_keys]
    else:
        seen: set[tuple] = set()
        ordered_keys = []
        aligned_ids = []
        for p in parsed:
            for g, k in zip(p["gene_ids"], p["keys"]):
                if k not in seen:
                    seen.add(k)
                    ordered_keys.append(k)
                    aligned_ids.append(g)

    G = len(ordered_keys)
    present = np.zeros((G, M), dtype=bool)
    idx_maps: list[np.ndarray] = []
    for m, lk in enumerate(lookups):
        imap = np.full(G, -1, dtype=np.int64)
        for g_idx, k in enumerate(ordered_keys):
            pos = lk.get(k)
            if pos is not None:
                imap[g_idx] = pos
                present[g_idx, m] = True
        idx_maps.append(imap)
    return aligned_ids, present, idx_maps


def _project_psd_corr(R: np.ndarray, *, min_eig: float = 1e-8) -> np.ndarray:
    """Project a symmetric matrix with unit diagonal to a strictly PD correlation matrix."""
    A = 0.5 * (np.asarray(R, dtype=np.float64) + np.asarray(R, dtype=np.float64).T)
    np.fill_diagonal(A, 1.0)
    eigvals, eigvecs = np.linalg.eigh(A)
    if float(eigvals.min()) >= min_eig:
        np.fill_diagonal(A, 1.0)
        return A
    eigvals_c = np.maximum(eigvals, min_eig)
    B = (eigvecs * eigvals_c) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(B), 1e-30))
    C = B / np.outer(d, d)
    C = 0.5 * (C + C.T)
    C = np.clip(C, -1.0, 1.0)
    np.fill_diagonal(C, 1.0)
    return C


def _validate_corr_matrix(R_in: np.ndarray, M: int) -> np.ndarray:
    R = _as_real_float_array(R_in, "paired_corr", ndim=2)
    if R.shape != (M, M):
        raise ValueError(f"paired_corr matrix shape {R.shape} must be ({M}, {M}).")
    if not np.all(np.isfinite(R)):
        raise ValueError("paired_corr matrix must contain only finite values.")
    if not np.allclose(R, R.T, atol=1e-8):
        raise ValueError("paired_corr matrix must be symmetric.")
    if not np.allclose(np.diag(R), 1.0, atol=1e-6):
        raise ValueError("paired_corr matrix must have diagonal entries equal to 1.")
    if np.any((R < -1.0 - 1e-8) | (R > 1.0 + 1e-8)):
        raise ValueError("paired_corr entries must lie in [-1, 1].")
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    R = np.clip(R, -1.0, 1.0)
    eigvals, eigvecs = np.linalg.eigh(R)
    if float(eigvals.min()) < -1e-10:
        raise ValueError(
            f"paired_corr matrix is not positive semidefinite (min eigenvalue {float(eigvals.min()):.3e})."
        )
    if float(eigvals.min()) < 0.0:
        eigvals = np.maximum(eigvals, 0.0)
        R = (eigvecs * eigvals) @ eigvecs.T
        d = np.sqrt(np.maximum(np.diag(R), 1e-30))
        R = R / np.outer(d, d)
        R = 0.5 * (R + R.T)
        np.fill_diagonal(R, 1.0)
    return R


def _signed_z_from_p(p_vals: np.ndarray, lfc: np.ndarray, testable: np.ndarray) -> np.ndarray:
    """Exact marginal normal-quantile signed z-score: sign(lfc) * Phi^{-1}(1 - p/2)."""
    out = np.full(p_vals.shape, np.nan, dtype=np.float64)
    if not np.any(testable):
        return out
    p_t = np.clip(p_vals[testable], _P_Z_FLOOR, 1.0)
    z_mag = _norm_isf(0.5 * p_t)
    sgn = np.sign(lfc[testable])
    out[testable] = sgn * z_mag
    return out


def _estimate_corr_from_residuals(
    residual_pairs: Mapping[str, np.ndarray] | Sequence[np.ndarray],
    mod_names: list[str],
    parsed: list[dict[str, Any]],
    idx_maps: list[np.ndarray],
    testable_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Estimate scale-invariant robust genome-wide cross-modality correlation matrix R (M, M).

    Each array in ``residual_pairs`` must be 2D of shape ``(G_m, N_paired)`` matching
    modality ``m``'s input gene order (and aligned across modalities via ``gene_ids``
    when provided).
    """
    M = len(mod_names)
    if isinstance(residual_pairs, Mapping):
        unknown = set(residual_pairs.keys()) - set(mod_names)
        missing = set(mod_names) - set(residual_pairs.keys())
        if unknown or missing:
            raise ValueError(
                f"residual_pairs keys must match modality names {mod_names}; "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}."
            )
        raw_res = [_as_real_float_array(residual_pairs[nm], f"residual_pairs['{nm}']", ndim=2) for nm in mod_names]
    elif isinstance(residual_pairs, Sequence) and not isinstance(residual_pairs, (str, bytes)):
        if len(residual_pairs) != M:
            raise ValueError(f"residual_pairs length ({len(residual_pairs)}) must match M={M} modalities.")
        raw_res = [_as_real_float_array(arr, f"residual_pairs[{m}]", ndim=2) for m, arr in enumerate(residual_pairs)]
    else:
        raise ValueError("residual_pairs must be a mapping or sequence of 2D residual arrays.")

    n_cols: int | None = None
    G_aligned = testable_mat.shape[0]
    aligned_res: list[np.ndarray] = []
    for m, (arr, pinfo, imap) in enumerate(zip(raw_res, parsed, idx_maps)):
        if arr.shape[1] < 3:
            raise ValueError(
                f"residual_pairs for '{mod_names[m]}' requires at least 3 paired samples, got {arr.shape[1]}."
            )
        if n_cols is None:
            n_cols = arr.shape[1]
        elif arr.shape[1] != n_cols:
            raise ValueError(
                f"residual_pairs column counts must match across modalities ({n_cols} vs {arr.shape[1]})."
            )
        if arr.shape[0] != pinfo["G"]:
            raise ValueError(
                f"residual_pairs for '{mod_names[m]}' has {arr.shape[0]} rows, expected "
                f"modality input length {pinfo['G']}."
            )
        mat = np.full((G_aligned, n_cols), np.nan, dtype=np.float64)
        ok = imap >= 0
        if np.any(ok):
            mat[ok] = arr[imap[ok]]
        aligned_res.append(mat)

    R = np.eye(M, dtype=np.float64)
    per_gene_pair_r: np.ndarray | None = None

    for a in range(M):
        for b in range(a + 1, M):
            both = testable_mat[:, a] & testable_mat[:, b]
            if G_aligned == 0 or not np.any(both):
                r_med = 0.0
                if M == 2:
                    per_gene_pair_r = np.full(G_aligned, np.nan, dtype=np.float64)
            else:
                ra = aligned_res[a]
                rb = aligned_res[b]
                fin = np.isfinite(ra) & np.isfinite(rb)
                cnt = np.sum(fin, axis=1)
                valid_g = both & (cnt >= 3)
                r_vec = np.full(G_aligned, np.nan, dtype=np.float64)
                if np.any(valid_g):
                    fa = np.where(fin[valid_g], ra[valid_g], 0.0)
                    fb = np.where(fin[valid_g], rb[valid_g], 0.0)
                    nv = cnt[valid_g].astype(np.float64)
                    ma = np.sum(fa, axis=1, keepdims=True) / nv[:, None]
                    mb = np.sum(fb, axis=1, keepdims=True) / nv[:, None]
                    ca = np.where(fin[valid_g], ra[valid_g] - ma, 0.0)
                    cb = np.where(fin[valid_g], rb[valid_g] - mb, 0.0)
                    # Scale-invariant row normalization before squaring (handles arbitrary units 1e-200..1e200)
                    sa = np.max(np.abs(ca), axis=1, keepdims=True)
                    sb = np.max(np.abs(cb), axis=1, keepdims=True)
                    nz = (sa[:, 0] > 0.0) & (sb[:, 0] > 0.0)
                    rv = np.full(nv.size, np.nan, dtype=np.float64)
                    if np.any(nz):
                        ua = ca[nz] / sa[nz]
                        ub = cb[nz] / sb[nz]
                        va = np.sum(ua * ua, axis=1)
                        vb = np.sum(ub * ub, axis=1)
                        denom = np.sqrt(va * vb)
                        ok_v = denom > 1e-15
                        rv_nz = np.full(va.size, np.nan, dtype=np.float64)
                        rv_nz[ok_v] = np.clip(np.sum(ua[ok_v] * ub[ok_v], axis=1) / denom[ok_v], -1.0, 1.0)
                        rv[nz] = rv_nz
                    r_vec[valid_g] = rv
                fin_r = r_vec[np.isfinite(r_vec)]
                r_med = float(np.median(fin_r)) if fin_r.size >= 1 else 0.0
                if M == 2:
                    per_gene_pair_r = r_vec
            R[a, b] = R[b, a] = float(np.clip(r_med, -0.999999, 0.999999))

    R = _project_psd_corr(R)
    return R, per_gene_pair_r


def _estimate_corr_from_z_mad(z_mat: np.ndarray, testable_mat: np.ndarray) -> np.ndarray:
    """Robust Gnanadesikan-Kettenring MAD correlation on standardized z-scores.

    For bivariate normal (Z_a, Z_b) with correlation rho:
      Z_+ = Z_a + Z_b ~ N(0, 2(1 + rho)),   Z_- = Z_a - Z_b ~ N(0, 2(1 - rho))
    so (MAD(Z_+)^2 - MAD(Z_-)^2) / (MAD(Z_+)^2 + MAD(Z_-)^2) == rho exactly under
    symmetric bivariate normal H_0, while resisting symmetric/concordant DE tails.
    Requires at least 20 jointly testable genes per pair (falls back to 0.0 otherwise).
    """
    M = z_mat.shape[1]
    R = np.eye(M, dtype=np.float64)
    for a in range(M):
        for b in range(a + 1, M):
            both = testable_mat[:, a] & testable_mat[:, b] & np.isfinite(z_mat[:, a]) & np.isfinite(z_mat[:, b])
            if int(np.sum(both)) < 20:
                rho = 0.0
            else:
                za = z_mat[both, a]
                zb = z_mat[both, b]
                zp = za + zb
                zm = za - zb
                mad_p = float(np.median(np.abs(zp - float(np.median(zp)))))
                mad_m = float(np.median(np.abs(zm - float(np.median(zm)))))
                scale = max(mad_p, mad_m)
                if scale > 0.0:
                    up = mad_p / scale
                    um = mad_m / scale
                    rho = (up * up - um * um) / (up * up + um * um)
                else:
                    rho = 0.0
            R[a, b] = R[b, a] = float(np.clip(rho, -0.999999, 0.999999))
    return _project_psd_corr(R)


def _cauchy_combine_rows(
    p_mat: np.ndarray,
    w_mat: np.ndarray,
    active_mat: np.ndarray,
    min_modalities: int,
) -> np.ndarray:
    """Liu & Xie (2020, JASA) Cauchy Combination Test with exact fsum & safe tail math.

    Features:
      - Exact single-assay passthrough (``k_g == 1`` -> ``p_0`` unchanged).
      - Scale-invariant weight normalization (immune to weight overflow/underflow).
      - Exact ``math.fsum`` summation (order-invariant across M >= 3 assays even with
        cancelling extreme cotangents).
      - ACAT boundary conventions (Liu et al. 2019): any active ``p == 0`` -> ``0.0``;
        all active ``p == 1`` -> ``1.0``; mixed exact ``p == 1`` -> ``1 - 1/k_g``.
    """
    G, M = p_mat.shape
    out = np.full(G, np.nan, dtype=np.float64)
    valid_mat = active_mat & np.isfinite(p_mat) & np.isfinite(w_mat) & (w_mat > 0.0)
    k = np.sum(valid_mat, axis=1)
    eligible = k >= min_modalities
    if not np.any(eligible):
        return out

    for g in np.flatnonzero(eligible):
        act = valid_mat[g]
        pv = p_mat[g, act]
        wv = w_mat[g, act]
        k_g = int(pv.size)
        if k_g == 1:
            out[g] = min(1.0, max(0.0, float(pv[0])))
            continue

        # Overflow/underflow-safe weight normalization
        w_max = float(np.max(wv))
        if not (math.isfinite(w_max) and w_max > 0.0):
            continue
        wu = wv / w_max
        w_sum = math.fsum(float(x) for x in wu)
        if not (math.isfinite(w_sum) and w_sum > 0.0):
            continue
        wn = [float(x) / w_sum for x in wu]

        if np.any(pv == 0.0):
            out[g] = 0.0
            continue
        if np.all(pv >= 1.0):
            out[g] = 1.0
            continue

        terms: list[float] = []
        for p_i, w_i in zip(pv, wn):
            pf = float(p_i)
            if pf >= 1.0:
                pf = 1.0 - 1.0 / float(k_g)
            if pf < 1e-15:
                term = 1.0 / (math.pi * pf)
            elif 1.0 - pf < 1e-15:
                term = -1.0 / (math.pi * (1.0 - pf))
            else:
                term = math.tan((0.5 - pf) * math.pi)
            terms.append(w_i * term)

        t_val = math.fsum(terms)
        if not math.isfinite(t_val):
            out[g] = 0.0 if t_val > 0.0 else (1.0 if t_val < 0.0 else math.nan)
            continue
        if t_val > 0.0:
            p_cct = math.atan(1.0 / t_val) / math.pi
        else:
            p_cct = 0.5 - math.atan(t_val) / math.pi
        if math.isfinite(p_cct):
            out[g] = min(1.0, max(0.0, p_cct))

    return out


def _stouffer_combine_rows(
    z_mat: np.ndarray,
    w_mat: np.ndarray,
    active_mat: np.ndarray,
    corr_matrix: np.ndarray,
    per_gene_rho: np.ndarray | None,
    min_modalities: int,
    atten_mat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Correlation-adjusted directional Stouffer/Brown-Kost Z-combiner.

    Uses scale-invariant row weight normalization (immune to weight overflow/underflow),
    cancellation-free variance for M=2 near ``rho = -1``, and exact scale-error
    correlation attenuation ``R_scale = D_a R D_a + (I - D_a^2)`` when ``atten_mat``
    is supplied.
    """
    G, M = z_mat.shape
    z_out = np.full(G, np.nan, dtype=np.float64)
    p_out = np.full(G, np.nan, dtype=np.float64)
    valid_mat = active_mat & np.isfinite(z_mat) & np.isfinite(w_mat) & (w_mat > 0.0)
    k = np.sum(valid_mat, axis=1)
    eligible = k >= min_modalities
    if not np.any(eligible):
        return z_out, p_out

    # Fast vectorized path when all M modalities are active
    all_active = eligible & (k == M)
    if np.any(all_active):
        Z_a = z_mat[all_active]
        W_raw = w_mat[all_active]
        w_max = np.max(W_raw, axis=1, keepdims=True)
        W_a = W_raw / w_max
        num = np.sum(W_a * Z_a, axis=1)

        if atten_mat is not None:
            A_a = atten_mat[all_active]
            WA = W_a * A_a
            rem = np.sum((W_a * W_a) * np.maximum(1.0 - A_a * A_a, 0.0), axis=1)
        else:
            WA = W_a
            rem = 0.0

        if per_gene_rho is not None and M == 2:
            r_a = per_gene_rho[all_active]
            # Cancellation-free w^T R w near rho = -1
            quad_r = np.where(
                r_a >= 0.0,
                WA[:, 0] ** 2 + WA[:, 1] ** 2 + 2.0 * r_a * WA[:, 0] * WA[:, 1],
                (WA[:, 0] - WA[:, 1]) ** 2 + 2.0 * (1.0 + r_a) * WA[:, 0] * WA[:, 1],
            )
            quad = quad_r + rem
        elif M == 2:
            r01 = float(corr_matrix[0, 1])
            if r01 >= 0.0:
                quad = WA[:, 0] ** 2 + WA[:, 1] ** 2 + 2.0 * r01 * WA[:, 0] * WA[:, 1] + rem
            else:
                quad = (WA[:, 0] - WA[:, 1]) ** 2 + 2.0 * (1.0 + r01) * WA[:, 0] * WA[:, 1] + rem
        else:
            quad = np.einsum("ij,jk,ik->i", WA, corr_matrix, WA) + rem

        safe = quad > 0.0
        z_a = np.full(num.shape, np.nan, dtype=np.float64)
        z_a[safe] = num[safe] / np.sqrt(quad[safe])
        z_a[(~safe) & (num == 0.0)] = 0.0
        z_out[all_active] = z_a
        p_out[all_active] = np.where(np.isfinite(z_a), np.clip(2.0 * _norm_sf(np.abs(z_a)), 0.0, 1.0), np.nan)

    # Subset path for genes active in min_modalities <= k < M
    partial = eligible & (k < M)
    if np.any(partial):
        for g in np.flatnonzero(partial):
            act = valid_mat[g]
            zv = z_mat[g, act]
            wv = w_mat[g, act]
            if zv.size == 1:
                zg = float(zv[0])
                z_out[g] = zg
                p_out[g] = min(1.0, max(0.0, 2.0 * _norm_sf_scalar_pure(abs(zg))))
                continue
            w_max = float(np.max(wv))
            wu = wv / w_max
            num = float(np.dot(wu, zv))
            R_sub = corr_matrix[np.ix_(act, act)]
            if atten_mat is not None:
                av = atten_mat[g, act]
                wau = wu * av
                quad = float(wau @ R_sub @ wau) + float(np.sum((wu * wu) * np.maximum(1.0 - av * av, 0.0)))
            else:
                quad = float(wu @ R_sub @ wu)
            if quad <= 0.0:
                zg = 0.0 if num == 0.0 else math.nan
            else:
                zg = num / math.sqrt(quad)
            z_out[g] = zg
            if math.isfinite(zg):
                p_out[g] = min(1.0, max(0.0, 2.0 * _norm_sf_scalar_pure(abs(zg))))

    return z_out, p_out


def _resolve_modality_mapping_or_seq(
    values: Mapping[str, float] | Sequence[float] | np.ndarray | float | None,
    mod_names: list[str],
    param_name: str,
    *,
    default: float,
    lo: float | None = None,
    strict_lo: bool = False,
) -> np.ndarray:
    M = len(mod_names)
    if values is None:
        return np.full(M, default, dtype=np.float64)
    if isinstance(values, Mapping):
        unknown = set(values.keys()) - set(mod_names)
        if unknown:
            raise ValueError(
                f"{param_name} contains unknown modality names {sorted(unknown)}; expected subset of {mod_names}."
            )
        out = np.empty(M, dtype=np.float64)
        for m, nm in enumerate(mod_names):
            raw = values.get(nm, default)
            out[m] = _validate_finite_scalar(raw, f"{param_name}['{nm}']", lo=lo, strict_lo=strict_lo)
        return out
    if isinstance(values, np.ndarray):
        arr = _as_real_float_array(values, param_name, allow_scalar=True, ndim=1)
        if arr.ndim == 0:
            val = _validate_finite_scalar(float(arr), param_name, lo=lo, strict_lo=strict_lo)
            return np.full(M, val, dtype=np.float64)
        if arr.size != M:
            raise ValueError(f"{param_name} length ({arr.size}) must match M={M} modalities.")
        return np.array(
            [_validate_finite_scalar(float(v), f"{param_name}[{m}]", lo=lo, strict_lo=strict_lo) for m, v in enumerate(arr)],
            dtype=np.float64,
        )
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        if len(values) != M:
            raise ValueError(f"{param_name} length ({len(values)}) must match M={M} modalities.")
        return np.array(
            [_validate_finite_scalar(v, f"{param_name}[{m}]", lo=lo, strict_lo=strict_lo) for m, v in enumerate(values)],
            dtype=np.float64,
        )
    val = _validate_finite_scalar(values, param_name, lo=lo, strict_lo=strict_lo)
    return np.full(M, val, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Public API: combine_modalities
# ---------------------------------------------------------------------------


def combine_modalities(
    modalities: Mapping[str, Mapping[str, object]] | Sequence[Mapping[str, object]],
    *,
    mode: str = "concordant",
    weights: Mapping[str, float] | Sequence[float] | np.ndarray | str | None = None,
    paired_corr: float | np.ndarray | None = None,
    residual_pairs: Mapping[str, np.ndarray] | Sequence[np.ndarray] | None = None,
    gamma_scales: Mapping[str, float] | Sequence[float] | np.ndarray | float | None = None,
    estimate_corr_from_z: bool = False,
    align: str = "common",
    min_modalities: int = 2,
    alpha: float = 0.05,
) -> dict[str, object]:
    """Combine directional and omnibus evidence across M >= 2 omic modalities.

    Parameters
    ----------
    modalities : Mapping[str, Mapping] or Sequence[Mapping]
        Two or more modality result dicts (e.g. from ``run_de``, ``fit_huber_nb_glm``,
        or ``run_tmt_plex_proteomics``). Each modality must provide ``lfc_log2`` and
        at least one of ``se_log2``/``se_comp_log2`` or ``p_values``/``p_comp``/``p_raw``;
        optional keys include ``df_eff``, ``testable``, and ``gene_ids``/``genes``.
    mode : {"concordant", "omnibus", "both"}, default "concordant"
        Primary summary mode for ``p_combined``/``q_combined``/``significant``. All
        combination outputs (concordant, omnibus, and scale-propagated) are always
        returned together.
    weights : None, "equal", "precision", "ivw", Mapping, Sequence, or ndarray
        Per-modality combination weights. ``None``/``"equal"`` uses equal weights
        (1.0 per modality); ``"precision"``/``"ivw"`` uses per-gene inverse-SE weights
        ``w_{g,m} = 1 / SE_{g,m}`` (recovering exact fixed-effects IVW Z for known SEs
        under independent Gaussian modalities; when ``df_eff`` is small, noisy estimated
        SEs correlate with ``|t|`` so fixed/equal weights are recommended for strict
        null calibration). User-supplied weights must be finite and strictly positive.
    paired_corr : float or ndarray, optional
        Known cross-modality null correlation: scalar ``rho`` (equicorrelated),
        ``(M, M)`` PSD correlation matrix, or (when ``M == 2``) ``(G,)`` finite per-gene
        correlation vector in ``[-1, 1]``. Mutually exclusive with ``residual_pairs``
        and ``estimate_corr_from_z=True``.
    residual_pairs : Mapping[str, ndarray] or Sequence[ndarray], optional
        Paired sample-level residuals ``(G_m, N_paired)`` in each modality's input gene
        order on the same paired samples/donors; estimates the empirical genome-wide
        robust cross-modality correlation matrix ``R``.
    gamma_scales : float, Mapping, Sequence, or ndarray, optional
        Per-modality global compositional scale-uncertainty SD (in log2 units) for
        scale-propagated multi-omic combination (``p_concordant_scale``,
        ``q_concordant_scale``, ``p_omnibus_scale``, ``q_omnibus_scale``). Sampling
        correlations in ``R`` are analytically attenuated to
        ``R_scale = D_a R D_a + (I - D_a^2)`` under independent scale errors.
    estimate_corr_from_z : bool, default False
        When ``True`` (and neither ``paired_corr`` nor ``residual_pairs`` is supplied),
        estimates ``R`` via Gnanadesikan-Kettenring MAD correlation of standardized
        z-scores across bulk neutral genes. Default ``False`` assumes independent
        cohorts (``R = I_M``).
    align : {"common", "inner", "union", "outer"}, default "common"
        Gene alignment strategy when ``gene_ids`` are supplied.
    min_modalities : int, default 2
        Minimum number of testable modalities required per gene (``1 <= min_modalities <= M``).
    alpha : float, default 0.05
        BH FDR threshold for ``significant`` and ``significant_scale`` flags.

    Returns
    -------
    dict[str, object]
        Dictionary containing aligned ``gene_ids``, ``modality_names``, ``mode``,
        ``corr_matrix``, ``corr_source``, ``n_modalities_present``,
        ``n_modalities_testable``, ``testable``, concordant outputs (``z_concordant``,
        ``p_concordant``, ``q_concordant``, ``sign_concordant``, ``direction``),
        omnibus Cauchy outputs (``p_omnibus``, ``q_omnibus``), scale-propagated outputs
        (``z_concordant_scale``, ``p_concordant_scale``, ``q_concordant_scale``,
        ``p_omnibus_scale``, ``q_omnibus_scale``, ``gamma_scales``), per-modality
        ``z_scores``, and mode-selected ``p_combined``, ``q_combined``, ``significant``,
        ``significant_scale``.
    """
    if not isinstance(mode, str) or mode.strip().lower() not in _VALID_COMBINE_MODES:
        raise ValueError(f"mode must be one of {_VALID_COMBINE_MODES}, got {mode!r}.")
    mode_l = mode.strip().lower()

    if not isinstance(align, str) or align.strip().lower() not in _VALID_ALIGN_MODES:
        raise ValueError(f"align must be one of {_VALID_ALIGN_MODES}, got {align!r}.")
    align_l = align.strip().lower()

    alpha_f = _validate_finite_scalar(alpha, "alpha", lo=0.0, hi=1.0, strict_lo=True, strict_hi=True)
    if not isinstance(estimate_corr_from_z, (bool, np.bool_)):
        raise ValueError("estimate_corr_from_z must be a bool.")
    est_z = bool(estimate_corr_from_z)

    # Parse modalities collection and reject duplicate stringified modality names
    if isinstance(modalities, Mapping):
        mod_names = [str(k) for k in modalities.keys()]
        if len(set(mod_names)) != len(mod_names):
            raise ValueError(f"Duplicate modality names after string conversion: {mod_names}.")
        mod_dicts = list(modalities.values())
    elif isinstance(modalities, Sequence) and not isinstance(modalities, (str, bytes)):
        mod_dicts = list(modalities)
        mod_names = [f"modality_{i}" for i in range(len(mod_dicts))]
    else:
        raise ValueError("modalities must be a mapping or sequence of at least 2 modality dicts.")

    M = len(mod_dicts)
    if M < 2:
        raise ValueError(f"combine_modalities requires at least 2 modalities, got {M}.")
    if isinstance(min_modalities, (bool, np.bool_)) or not isinstance(min_modalities, (int, np.integer)):
        raise ValueError(f"min_modalities must be an integer, got {min_modalities!r}.")
    min_mod = int(min_modalities)
    if min_mod < 1 or min_mod > M:
        raise ValueError(f"min_modalities must lie in [1, {M}], got {min_mod}.")

    n_corr_sources = int(paired_corr is not None) + int(residual_pairs is not None) + int(est_z)
    if n_corr_sources > 1:
        raise ValueError(
            "Specify at most one of 'paired_corr', 'residual_pairs', or 'estimate_corr_from_z=True'."
        )

    parsed = [_extract_modality(rec, nm) for rec, nm in zip(mod_dicts, mod_names)]
    aligned_ids, present_mat, idx_maps = _align_modalities(parsed, align_l)
    G = present_mat.shape[0]

    # Build aligned (G, M) arrays
    lfc_mat = np.full((G, M), np.nan, dtype=np.float64)
    lfc_scale_ref_mat = np.full((G, M), np.nan, dtype=np.float64)
    se_mat = np.full((G, M), np.nan, dtype=np.float64)
    se_scale_mat = np.full((G, M), np.nan, dtype=np.float64)
    df_mat = np.full((G, M), np.inf, dtype=np.float64)
    p_mat = np.full((G, M), np.nan, dtype=np.float64)
    precomp_p_scale_mat = np.full((G, M), np.nan, dtype=np.float64)
    has_precomp_scale = [p["precomp_p_scale"] is not None for p in parsed]
    testable_mat = np.zeros((G, M), dtype=bool)
    has_se_all = all(p["se"] is not None for p in parsed)

    for m, (pinfo, imap) in enumerate(zip(parsed, idx_maps)):
        ok = imap >= 0
        if np.any(ok):
            src = imap[ok]
            lfc_mat[ok, m] = pinfo["lfc"][src]
            lfc_scale_ref_mat[ok, m] = pinfo["lfc_scale_ref"][src]
            if pinfo["se"] is not None:
                se_mat[ok, m] = pinfo["se"][src]
            if pinfo["se_scale"] is not None:
                se_scale_mat[ok, m] = pinfo["se_scale"][src]
            df_mat[ok, m] = pinfo["df"][src]
            p_mat[ok, m] = pinfo["p_vals"][src]
            if pinfo["precomp_p_scale"] is not None:
                precomp_p_scale_mat[ok, m] = pinfo["precomp_p_scale"][src]
            testable_mat[ok, m] = pinfo["testable"][src]

    # Resolve gamma_scales
    gamma_vec = _resolve_modality_mapping_or_seq(
        gamma_scales, mod_names, "gamma_scales", default=0.0, lo=0.0, strict_lo=False
    )
    has_nonzero_gamma = bool(np.any(gamma_vec > 0.0))
    for m in range(M):
        if gamma_vec[m] > 0.0 and parsed[m]["se_scale"] is None:
            raise ValueError(
                f"Modality '{mod_names[m]}' requires 'se_log2'/'se_comp_log2' when gamma_scales > 0."
            )

    # Resolve weights
    precision_mode = False
    if weights is None or (isinstance(weights, str) and weights.strip().lower() == "equal"):
        w_base = np.ones(M, dtype=np.float64)
        w_mat = np.broadcast_to(w_base[None, :], (G, M)).copy()
    elif isinstance(weights, str):
        wl = weights.strip().lower()
        if wl in ("precision", "ivw"):
            if not has_se_all:
                raise ValueError("weights='precision'/'ivw' requires 'se_log2'/'se_comp_log2' for all modalities.")
            precision_mode = True
            # Precision weights require finite positive SE
            testable_mat &= np.isfinite(se_mat) & (se_mat > 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                w_mat = np.where(testable_mat, 1.0 / se_mat, 0.0)
        else:
            raise ValueError(f"Unrecognized weights={weights!r}; expected None, 'equal', 'precision', 'ivw', or values.")
    else:
        w_base = _resolve_modality_mapping_or_seq(
            weights, mod_names, "weights", default=1.0, lo=0.0, strict_lo=True
        )
        w_mat = np.broadcast_to(w_base[None, :], (G, M)).copy()

    # Exact marginal normal-quantile signed z-scores from two-sided p-values
    z_mat = np.full((G, M), np.nan, dtype=np.float64)
    for m in range(M):
        z_mat[:, m] = _signed_z_from_p(p_mat[:, m], lfc_mat[:, m], testable_mat[:, m])

    # Resolve cross-modality null correlation matrix R
    per_gene_rho: np.ndarray | None = None
    corr_source: str
    if paired_corr is not None:
        corr_source = "explicit"
        pc_arr = _as_real_float_array(paired_corr, "paired_corr", allow_scalar=True, ndim=None)
        if pc_arr.ndim == 0:
            rho_val = _validate_finite_scalar(float(pc_arr), "paired_corr", lo=-1.0, hi=1.0)
            min_allowed = -1.0 / float(M - 1)
            if rho_val < min_allowed - 1e-10:
                raise ValueError(
                    f"Scalar paired_corr={rho_val} is not PSD for M={M} modalities (minimum is {min_allowed:.4f})."
                )
            R = np.full((M, M), max(rho_val, min_allowed), dtype=np.float64)
            np.fill_diagonal(R, 1.0)
            R = _validate_corr_matrix(R, M)
        elif pc_arr.ndim == 1 and M == 2:
            if pc_arr.size != G:
                raise ValueError(
                    f"1D per-gene paired_corr length ({pc_arr.size}) must match aligned gene count G={G}."
                )
            if not np.all(np.isfinite(pc_arr)):
                raise ValueError("Per-gene paired_corr entries must be finite.")
            if np.any((pc_arr < -1.0) | (pc_arr > 1.0)):
                raise ValueError("Per-gene paired_corr entries must lie in [-1, 1].")
            per_gene_rho = pc_arr.copy()
            rho_med = float(np.median(per_gene_rho)) if G > 0 else 0.0
            R = np.array([[1.0, rho_med], [rho_med, 1.0]], dtype=np.float64)
        elif pc_arr.ndim == 2:
            R = _validate_corr_matrix(pc_arr, M)
        else:
            raise ValueError(
                f"paired_corr must be a scalar, ({M}, {M}) matrix, or (for M=2) 1D per-gene array; got shape {pc_arr.shape}."
            )
    elif residual_pairs is not None:
        corr_source = "residual_pairs"
        R, _ = _estimate_corr_from_residuals(residual_pairs, mod_names, parsed, idx_maps, testable_mat)
    elif est_z:
        corr_source = "z_mad"
        R = _estimate_corr_from_z_mad(z_mat, testable_mat)
    else:
        corr_source = "independent"
        R = np.eye(M, dtype=np.float64)

    n_present = np.sum(present_mat, axis=1).astype(np.int64)
    n_testable = np.sum(testable_mat, axis=1).astype(np.int64)
    eligible = n_testable >= min_mod

    # 1. Directional Concordant Test (Correlation-adjusted Stouffer)
    z_conc, p_conc = _stouffer_combine_rows(z_mat, w_mat, testable_mat, R, per_gene_rho, min_mod)
    q_conc = bh_adjust(p_conc)

    # Exact single-assay passthrough for p_concordant when min_modalities == 1 and k_g == 1
    single_g = eligible & (n_testable == 1)
    if np.any(single_g):
        for g in np.flatnonzero(single_g):
            m_only = int(np.flatnonzero(testable_mat[g])[0])
            p_conc[g] = float(p_mat[g, m_only])
        q_conc = bh_adjust(p_conc)

    # Sign concordance: all testable modalities strictly agree on non-zero LFC sign
    sign_concordant = np.zeros(G, dtype=bool)
    if np.any(eligible):
        sgn_mat = np.sign(np.where(testable_mat, lfc_mat, 0.0))
        all_pos = np.all((~testable_mat) | (sgn_mat > 0.0), axis=1)
        all_neg = np.all((~testable_mat) | (sgn_mat < 0.0), axis=1)
        sign_concordant = eligible & (all_pos | all_neg)

    direction = np.where(np.isfinite(z_conc), np.sign(z_conc), 0.0).astype(np.int8)

    # 2. Omnibus Any-Direction Test (Cauchy Combination Test)
    p_omni = _cauchy_combine_rows(p_mat, w_mat, testable_mat, min_mod)
    q_omni = bh_adjust(p_omni)

    # 3. Cross-Modality Scale-Propagated Robustness
    if has_nonzero_gamma:
        p_scale_mat = p_mat.copy()
        z_scale_mat = z_mat.copy()
        w_scale_mat = w_mat.copy()
        scale_testable_mat = testable_mat.copy()
        atten_mat = np.ones((G, M), dtype=np.float64)

        for m in range(M):
            gm = float(gamma_vec[m])
            if gm > 0.0:
                valid_sc = (
                    testable_mat[:, m]
                    & np.isfinite(lfc_scale_ref_mat[:, m])
                    & np.isfinite(se_scale_mat[:, m])
                    & (se_scale_mat[:, m] > 0.0)
                    & (np.isfinite(df_mat[:, m]) | np.isposinf(df_mat[:, m]))
                    & (df_mat[:, m] > 0.0)
                )
                scale_testable_mat[:, m] = valid_sc
                p_scale_mat[~valid_sc, m] = np.nan
                z_scale_mat[~valid_sc, m] = np.nan
                if np.any(valid_sc):
                    pg = parsed[m]["precomp_gamma"]
                    if has_precomp_scale[m] and pg is not None and abs(gm - pg) <= 1e-12:
                        # Exact reuse of run_de's scale-propagated p-values (preserves mu_scale_shift,
                        # lfc_threshold, and empty-arm separation guards)
                        ps = np.clip(precomp_p_scale_mat[valid_sc, m], 0.0, 1.0)
                    else:
                        ps = _scale_propagated_p(
                            lfc_scale_ref_mat[valid_sc, m],
                            se_scale_mat[valid_sc, m],
                            df_mat[valid_sc, m],
                            gamma_scale=gm,
                        )
                        ps = np.maximum(ps, p_mat[valid_sc, m])
                        if has_precomp_scale[m] and pg is not None and gm >= pg:
                            pre_ps = precomp_p_scale_mat[valid_sc, m]
                            ps = np.where(np.isfinite(pre_ps), np.maximum(ps, pre_ps), ps)
                    p_scale_mat[valid_sc, m] = np.clip(ps, 0.0, 1.0)
                    z_scale_mat[:, m] = _signed_z_from_p(p_scale_mat[:, m], lfc_scale_ref_mat[:, m], valid_sc)
                    # Analytical correlation attenuation under independent scale noise:
                    # a_{g,m} = se / hypot(se, gamma)
                    se_v = se_scale_mat[valid_sc, m]
                    se_tot_sc = np.hypot(se_v, gm)
                    atten_mat[valid_sc, m] = se_v / se_tot_sc
                    if precision_mode:
                        se_samp_v = se_mat[valid_sc, m]
                        w_scale_mat[valid_sc, m] = 1.0 / np.hypot(se_samp_v, gm)

        z_conc_scale, p_conc_scale = _stouffer_combine_rows(
            z_scale_mat,
            w_scale_mat,
            scale_testable_mat,
            R,
            per_gene_rho,
            min_mod,
            atten_mat=atten_mat,
        )
        n_test_sc = np.sum(scale_testable_mat, axis=1)
        single_sc = (n_test_sc >= min_mod) & (n_test_sc == 1)
        if np.any(single_sc):
            for g in np.flatnonzero(single_sc):
                m_only = int(np.flatnonzero(scale_testable_mat[g])[0])
                p_conc_scale[g] = float(p_scale_mat[g, m_only])
        q_conc_scale = bh_adjust(p_conc_scale)
        p_omni_scale = _cauchy_combine_rows(p_scale_mat, w_scale_mat, scale_testable_mat, min_mod)
        q_omni_scale = bh_adjust(p_omni_scale)
    else:
        z_conc_scale = z_conc.copy()
        p_conc_scale = p_conc.copy()
        q_conc_scale = q_conc.copy()
        p_omni_scale = p_omni.copy()
        q_omni_scale = q_omni.copy()

    # Mode-selected convenience summaries
    if mode_l == "omnibus":
        p_comb = p_omni
        q_comb = q_omni
        q_comb_scale = q_omni_scale
    else:
        p_comb = p_conc
        q_comb = q_conc
        q_comb_scale = q_conc_scale

    significant = np.isfinite(q_comb) & (q_comb < alpha_f)
    significant_scale = np.isfinite(q_comb_scale) & (q_comb_scale < alpha_f)

    return {
        "gene_ids": aligned_ids,
        "modality_names": mod_names,
        "mode": mode_l,
        "alpha": alpha_f,
        "corr_matrix": R,
        "corr_source": corr_source,
        "gamma_scales": dict(zip(mod_names, [float(x) for x in gamma_vec])),
        "n_modalities_present": n_present,
        "n_modalities_testable": n_testable,
        "testable": eligible,
        "z_scores": z_mat,
        "z_concordant": z_conc,
        "p_concordant": p_conc,
        "q_concordant": q_conc,
        "sign_concordant": sign_concordant,
        "direction": direction,
        "p_omnibus": p_omni,
        "q_omnibus": q_omni,
        "z_concordant_scale": z_conc_scale,
        "p_concordant_scale": p_conc_scale,
        "q_concordant_scale": q_conc_scale,
        "p_omnibus_scale": p_omni_scale,
        "q_omnibus_scale": q_omni_scale,
        "p_combined": p_comb,
        "q_combined": q_comb,
        "significant": significant,
        "significant_scale": significant_scale,
    }


# ---------------------------------------------------------------------------
# 2. Public API: mechanistic_decomposition
# ---------------------------------------------------------------------------


def _correlated_satterthwaite_df(
    v1: np.ndarray,
    v2: np.ndarray,
    df1: np.ndarray,
    df2: np.ndarray,
    rho: np.ndarray,
) -> np.ndarray:
    """Correlated Satterthwaite df interpolation for paired contrast differences.

    Reduces identically to Welch-Satterthwaite ``(v1 + v2)^2 / (v1^2/df1 + v2^2/df2)``
    at ``rho = 0`` OR whenever one variance dominates (``v1 << v2`` or ``v2 << v1``),
    and to exact paired ``min(df1, df2)`` as ``|rho| -> 1`` with ``v1 == v2``,
    remaining strictly bounded in ``[min(df1, df2), df_welch]``.
    """
    # Unit-free scaling so v1, v2 never overflow/underflow
    v_max = np.maximum(v1, v2)
    u1 = np.divide(v1, v_max, out=np.zeros_like(v1), where=v_max > 0.0)
    u2 = np.divide(v2, v_max, out=np.zeros_like(v2), where=v_max > 0.0)
    u_sum = u1 + u2
    w1 = np.divide(u1, u_sum, out=np.full_like(u1, 0.5), where=u_sum > 0.0)
    w2 = 1.0 - w1

    inv_df1 = np.divide(1.0, df1, out=np.zeros_like(df1), where=np.isfinite(df1) & (df1 > 0.0))
    inv_df2 = np.divide(1.0, df2, out=np.zeros_like(df2), where=np.isfinite(df2) & (df2 > 0.0))
    inv_welch = w1 * w1 * inv_df1 + w2 * w2 * inv_df2
    inv_min = np.maximum(inv_df1, inv_df2)

    # Geometric-to-arithmetic variance ratio eta = 2*sqrt(v1*v2)/(v1+v2) in [0, 1]
    # vanishes cleanly when one variance dominates so tiny-variance noisy df cannot collapse df_diff.
    eta = np.divide(2.0 * np.sqrt(np.maximum(u1 * u2, 0.0)), u_sum, out=np.zeros_like(u1), where=u_sum > 0.0)
    lam = np.clip(eta * np.abs(rho), 0.0, 1.0)
    inv_eff = (1.0 - lam) * inv_welch + lam * inv_min
    return np.divide(1.0, inv_eff, out=np.full_like(inv_eff, np.inf), where=inv_eff > 0.0)


def mechanistic_decomposition(
    primary: Mapping[str, object],
    secondary: Mapping[str, object],
    *,
    labels: tuple[str, str] = ("transcription", "post_transcriptional"),
    paired_corr: float | np.ndarray | None = None,
    residual_pairs: tuple[np.ndarray, np.ndarray] | Mapping[str, np.ndarray] | None = None,
    gamma_primary: float = 0.0,
    gamma_secondary: float = 0.0,
    alpha: float = 0.05,
) -> dict[str, object]:
    """Scale-safe mechanistic decomposition of primary vs secondary omic layers.

    Unifies:
      - **Scale-Safe EISA** (``primary=intron``, ``secondary=exon`` -> mRNA stability)
      - **RNA vs Protein** (``primary=rna``, ``secondary=protein`` -> translational
        buffering / post-transcriptional stabilization / degradation)
      - **Expression vs Splicing-NMD**

    Tests the paired difference ``delta_diff = lfc_secondary - lfc_primary`` with
    unit-invariant, cancellation-free PSD-safe variance:
        ``V_diff = SE_pri^2 + SE_sec^2 - 2 * rho * SE_pri * SE_sec + gamma_pri^2 + gamma_sec^2``
    (treating ``gamma_primary`` and ``gamma_secondary`` as independent layer-specific
    scale uncertainties; if an identical offset shifts both layers equally, pass the
    net differential scale uncertainty). Classifies every testable gene into mutually
    exclusive categories:
      - ``"concordant"``: both layers significant in the same direction, no significant divergence.
      - ``"buffered"``: significant divergence with secondary attenuated relative to primary.
      - ``"divergent_amplified"``: significant divergence with secondary amplified beyond primary.
      - ``"opposite"``: significant opposing regulation across layers.
      - ``"primary_only"``: significant in primary alone, no significant divergence.
      - ``"secondary_only"``: significant in secondary alone, no significant divergence.
      - ``"unchanged"``: neither layer nor their difference is significant.
      - ``"untestable"``: missing or untestable in at least one layer.
    """
    if (
        not isinstance(labels, (tuple, list))
        or len(labels) != 2
        or not all(isinstance(lb, str) and lb.strip() for lb in labels)
    ):
        raise ValueError("labels must be a 2-tuple of non-empty strings.")
    labels_t = (labels[0].strip(), labels[1].strip())
    if labels_t[0] == labels_t[1]:
        raise ValueError(f"labels must contain two distinct names, got {labels_t!r}.")

    if paired_corr is not None and residual_pairs is not None:
        raise ValueError("Specify at most one of 'paired_corr' or 'residual_pairs'.")

    g_pri = _validate_finite_scalar(gamma_primary, "gamma_primary", lo=0.0)
    g_sec = _validate_finite_scalar(gamma_secondary, "gamma_secondary", lo=0.0)
    alpha_f = _validate_finite_scalar(alpha, "alpha", lo=0.0, hi=1.0, strict_lo=True, strict_hi=True)

    p_pri = _extract_modality(primary, labels_t[0])
    p_sec = _extract_modality(secondary, labels_t[1])
    if p_pri["se"] is None:
        raise ValueError(f"Primary modality '{labels_t[0]}' must provide 'se_log2' or 'se_comp_log2'.")
    if p_sec["se"] is None:
        raise ValueError(f"Secondary modality '{labels_t[1]}' must provide 'se_log2' or 'se_comp_log2'.")

    aligned_ids, _, idx_maps = _align_modalities([p_pri, p_sec], "common")
    G = idx_maps[0].size
    i_pri, i_sec = idx_maps[0], idx_maps[1]

    lfc_pri = p_pri["lfc"][i_pri] if G > 0 else np.empty(0, dtype=np.float64)
    lfc_sec = p_sec["lfc"][i_sec] if G > 0 else np.empty(0, dtype=np.float64)
    lfc_pri_sc = p_pri["lfc_scale_ref"][i_pri] if G > 0 else np.empty(0, dtype=np.float64)
    lfc_sec_sc = p_sec["lfc_scale_ref"][i_sec] if G > 0 else np.empty(0, dtype=np.float64)
    se_pri = p_pri["se"][i_pri] if G > 0 else np.empty(0, dtype=np.float64)
    se_sec = p_sec["se"][i_sec] if G > 0 else np.empty(0, dtype=np.float64)
    se_pri_sc = (p_pri["se_scale"][i_pri] if p_pri["se_scale"] is not None else se_pri) if G > 0 else np.empty(0, dtype=np.float64)
    se_sec_sc = (p_sec["se_scale"][i_sec] if p_sec["se_scale"] is not None else se_sec) if G > 0 else np.empty(0, dtype=np.float64)
    df_pri = p_pri["df"][i_pri] if G > 0 else np.empty(0, dtype=np.float64)
    df_sec = p_sec["df"][i_sec] if G > 0 else np.empty(0, dtype=np.float64)
    p_pri_base = p_pri["p_vals"][i_pri] if G > 0 else np.empty(0, dtype=np.float64)
    p_sec_base = p_sec["p_vals"][i_sec] if G > 0 else np.empty(0, dtype=np.float64)
    test_pri = p_pri["testable"][i_pri] if G > 0 else np.empty(0, dtype=bool)
    test_sec = p_sec["testable"][i_sec] if G > 0 else np.empty(0, dtype=bool)

    valid_pri = (
        test_pri
        & np.isfinite(se_pri) & (se_pri > 0.0)
        & (np.isfinite(df_pri) | np.isposinf(df_pri)) & (df_pri > 0.0)
    )
    valid_sec = (
        test_sec
        & np.isfinite(se_sec) & (se_sec > 0.0)
        & (np.isfinite(df_sec) | np.isposinf(df_sec)) & (df_sec > 0.0)
    )
    testable = valid_pri & valid_sec

    # Resolve paired correlation rho
    if residual_pairs is not None:
        testable_mat = np.column_stack([valid_pri, valid_sec]) if G > 0 else np.zeros((0, 2), dtype=bool)
        R_est, _ = _estimate_corr_from_residuals(
            residual_pairs, [labels_t[0], labels_t[1]], [p_pri, p_sec], idx_maps, testable_mat
        )
        rho_vec = np.full(G, float(R_est[0, 1]), dtype=np.float64)
        rho_report: float | np.ndarray = float(R_est[0, 1])
    elif paired_corr is None:
        rho_vec = np.zeros(G, dtype=np.float64)
        rho_report = 0.0
    else:
        pc_arr = _as_real_float_array(paired_corr, "paired_corr", allow_scalar=True, ndim=1)
        if pc_arr.ndim == 0:
            rho_s = _validate_finite_scalar(float(pc_arr), "paired_corr", lo=-1.0, hi=1.0)
            rho_vec = np.full(G, rho_s, dtype=np.float64)
            rho_report = rho_s
        else:
            if pc_arr.size != G:
                raise ValueError(
                    f"1D paired_corr length ({pc_arr.size}) must match aligned gene count G={G}."
                )
            if not np.all(np.isfinite(pc_arr)):
                raise ValueError("Per-gene paired_corr entries must be finite.")
            if np.any((pc_arr < -1.0) | (pc_arr > 1.0)):
                raise ValueError("paired_corr entries must lie in [-1, 1].")
            rho_vec = pc_arr.copy()
            rho_report = rho_vec.copy()

    # Per-layer p-values (with optional scale propagation & run_de guard preservation)
    p_pri_out = np.full(G, np.nan, dtype=np.float64)
    p_sec_out = np.full(G, np.nan, dtype=np.float64)
    if np.any(testable):
        if g_pri > 0.0:
            if p_pri["precomp_p_scale"] is not None and p_pri["precomp_gamma"] is not None and abs(g_pri - p_pri["precomp_gamma"]) <= 1e-12:
                p_pri_out[testable] = np.clip(p_pri["precomp_p_scale"][i_pri[testable]], 0.0, 1.0)
            else:
                ps_pri = _scale_propagated_p(lfc_pri_sc[testable], se_pri_sc[testable], df_pri[testable], gamma_scale=g_pri)
                ps_pri = np.maximum(ps_pri, p_pri_base[testable])
                if p_pri["precomp_p_scale"] is not None and p_pri["precomp_gamma"] is not None and g_pri >= p_pri["precomp_gamma"]:
                    pre_p = p_pri["precomp_p_scale"][i_pri[testable]]
                    ps_pri = np.where(np.isfinite(pre_p), np.maximum(ps_pri, pre_p), ps_pri)
                p_pri_out[testable] = np.clip(ps_pri, 0.0, 1.0)
        else:
            p_pri_out[testable] = p_pri_base[testable]

        if g_sec > 0.0:
            if p_sec["precomp_p_scale"] is not None and p_sec["precomp_gamma"] is not None and abs(g_sec - p_sec["precomp_gamma"]) <= 1e-12:
                p_sec_out[testable] = np.clip(p_sec["precomp_p_scale"][i_sec[testable]], 0.0, 1.0)
            else:
                ps_sec = _scale_propagated_p(lfc_sec_sc[testable], se_sec_sc[testable], df_sec[testable], gamma_scale=g_sec)
                ps_sec = np.maximum(ps_sec, p_sec_base[testable])
                if p_sec["precomp_p_scale"] is not None and p_sec["precomp_gamma"] is not None and g_sec >= p_sec["precomp_gamma"]:
                    pre_s = p_sec["precomp_p_scale"][i_sec[testable]]
                    ps_sec = np.where(np.isfinite(pre_s), np.maximum(ps_sec, pre_s), ps_sec)
                p_sec_out[testable] = np.clip(ps_sec, 0.0, 1.0)
        else:
            p_sec_out[testable] = p_sec_base[testable]

    q_pri = bh_adjust(p_pri_out)
    q_sec = bh_adjust(p_sec_out)

    # Exact unit-invariant paired difference test
    delta_diff = np.full(G, np.nan, dtype=np.float64)
    se_diff_comp = np.full(G, np.nan, dtype=np.float64)
    se_diff_tot = np.full(G, np.nan, dtype=np.float64)
    t_diff = np.full(G, np.nan, dtype=np.float64)
    df_diff = np.full(G, np.nan, dtype=np.float64)
    p_diff_comp = np.full(G, np.nan, dtype=np.float64)
    p_diff = np.full(G, np.nan, dtype=np.float64)

    gamma_diff = math.hypot(g_pri, g_sec)
    if np.any(testable):
        b1 = lfc_pri[testable]
        b2 = lfc_sec[testable]
        s1 = se_pri[testable]
        s2 = se_sec[testable]
        nu1 = df_pri[testable]
        nu2 = df_sec[testable]
        r_t = rho_vec[testable]

        diff_t = b2 - b1
        # Unit-free scaling prevents overflow at s ~ 1e160 and underflow at s ~ 1e-175
        unit = np.maximum(np.maximum(s1, s2), gamma_diff)
        s1_u = s1 / unit
        s2_u = s2 / unit
        g_u = gamma_diff / unit
        d_u = diff_t / unit

        # Exact cancellation-free PSD sampling variance in scaled units
        v_u = np.where(
            r_t >= 0.0,
            (s1_u - s2_u) ** 2 + 2.0 * (1.0 - r_t) * s1_u * s2_u,
            s1_u * s1_u + s2_u * s2_u - 2.0 * r_t * s1_u * s2_u,
        )
        v_u = np.maximum(v_u, 0.0)
        se_samp_u = np.sqrt(v_u)
        se_tot_u = np.sqrt(v_u + g_u * g_u)

        se_samp = se_samp_u * unit
        se_tot = se_tot_u * unit
        df_d = _correlated_satterthwaite_df(s1_u * s1_u, s2_u * s2_u, nu1, nu2, r_t)

        # Compositional difference p-value (handles exact zero sampling SE at rho=1, s1==s2 cleanly)
        p_dc = np.empty(diff_t.size, dtype=np.float64)
        nz_s = se_samp_u > 0.0
        if np.any(nz_s):
            p_dc[nz_s] = _student_two_sided_p(d_u[nz_s] / se_samp_u[nz_s], df_d[nz_s])
        if np.any(~nz_s):
            p_dc[~nz_s] = np.where(diff_t[~nz_s] == 0.0, 1.0, 0.0)

        # Scale-propagated difference p-value
        if gamma_diff > 0.0:
            p_ds = np.empty(diff_t.size, dtype=np.float64)
            if np.any(nz_s):
                # Call native/pure on (diff_t, se_samp, gamma_diff) for normal-scale rows
                # and unit-free coordinates for extreme-exponent rows (1e-175..1e160)
                normal_scale = nz_s & (unit > 1e-100) & (unit < 1e100)
                extreme_scale = nz_s & (~normal_scale)
                if np.any(normal_scale):
                    p_ds[normal_scale] = _scale_propagated_p(
                        diff_t[normal_scale], se_samp[normal_scale], df_d[normal_scale], gamma_scale=gamma_diff
                    )
                if np.any(extreme_scale):
                    for idx_e in np.flatnonzero(extreme_scale):
                        p_ds[idx_e] = float(
                            _scale_propagated_p(
                                np.array([d_u[idx_e]]),
                                np.array([se_samp_u[idx_e]]),
                                np.array([df_d[idx_e]]),
                                gamma_scale=float(g_u[idx_e]),
                            )[0]
                        )
            if np.any(~nz_s):
                # Exact zero sampling variance + Gaussian scale noise gamma_diff
                p_ds[~nz_s] = np.clip(2.0 * _norm_sf(np.abs(d_u[~nz_s]) / g_u[~nz_s]), 0.0, 1.0)
            p_ds = np.clip(np.maximum(p_ds, p_dc), 0.0, 1.0)
        else:
            p_ds = p_dc.copy()

        t_tot = np.empty(diff_t.size, dtype=np.float64)
        nz_tot = se_tot_u > 0.0
        t_tot[nz_tot] = d_u[nz_tot] / se_tot_u[nz_tot]
        d_zero = diff_t[~nz_tot]
        t_tot[~nz_tot] = np.where(d_zero > 0.0, np.inf, np.where(d_zero < 0.0, -np.inf, 0.0))

        delta_diff[testable] = diff_t
        se_diff_comp[testable] = se_samp
        se_diff_tot[testable] = se_tot
        t_diff[testable] = t_tot
        df_diff[testable] = df_d
        p_diff_comp[testable] = p_dc
        p_diff[testable] = p_ds

    q_diff_comp = bh_adjust(p_diff_comp)
    q_diff = bh_adjust(p_diff)

    # Mutually exclusive biological mechanism classification
    mechanism = np.full(G, "untestable", dtype="<U20")
    if np.any(testable):
        sig_pri = testable & np.isfinite(q_pri) & (q_pri < alpha_f)
        sig_sec = testable & np.isfinite(q_sec) & (q_sec < alpha_f)
        sig_diff = testable & np.isfinite(q_diff) & (q_diff < alpha_f)
        prod_sgn = np.sign(lfc_pri) * np.sign(lfc_sec)
        abs_pri = np.abs(lfc_pri)
        abs_sec = np.abs(lfc_sec)

        mechanism[testable] = "unchanged"

        # Non-divergent significant states
        no_div = testable & (~sig_diff)
        mechanism[no_div & sig_pri & (~sig_sec)] = "primary_only"
        mechanism[no_div & (~sig_pri) & sig_sec] = "secondary_only"
        mechanism[no_div & sig_pri & sig_sec & (prod_sgn >= 0.0)] = "concordant"
        mechanism[no_div & sig_pri & sig_sec & (prod_sgn < 0.0)] = "opposite"

        # Divergent states (q_diff < alpha): smooth, consistent opposite-sign handling
        opp_same_or_large = sig_diff & (prod_sgn < 0.0) & (
            (sig_pri & sig_sec)
            | ((~sig_pri) & (~sig_sec))
            | (sig_pri & (~sig_sec) & (abs_sec >= 0.5 * abs_pri))
            | ((~sig_pri) & sig_sec & (abs_pri >= 0.5 * abs_sec))
        )
        rem_div = sig_diff & (~opp_same_or_large)
        mechanism[opp_same_or_large] = "opposite"
        mechanism[rem_div & (abs_sec < abs_pri)] = "buffered"
        mechanism[rem_div & (abs_sec >= abs_pri)] = "divergent_amplified"

    counts = {cat: int(np.sum(mechanism == cat)) for cat in _MECHANISM_CATEGORIES}

    return {
        "gene_ids": aligned_ids,
        "labels": labels_t,
        "alpha": alpha_f,
        "paired_corr": rho_report,
        "gamma_primary": g_pri,
        "gamma_secondary": g_sec,
        "testable": testable,
        "lfc_primary_log2": lfc_pri,
        "lfc_secondary_log2": lfc_sec,
        "se_primary_log2": se_pri,
        "se_secondary_log2": se_sec,
        "p_primary": p_pri_out,
        "q_primary": q_pri,
        "p_secondary": p_sec_out,
        "q_secondary": q_sec,
        "delta_diff_log2": delta_diff,
        "se_diff_comp_log2": se_diff_comp,
        "se_diff_log2": se_diff_tot,
        "t_diff": t_diff,
        "df_diff": df_diff,
        "p_diff_comp": p_diff_comp,
        "q_diff_comp": q_diff_comp,
        "p_diff": p_diff,
        "q_diff": q_diff,
        "mechanism": mechanism,
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# Wave 3: External-Provenance Module Aggregation & Cross-Modal DML-CR2
# ---------------------------------------------------------------------------


def _validate_external_provenance(provenance: object, context: str = "module") -> str:
    """Enforce hard external/frozen provenance gate (zero in-sample leakage)."""
    if not isinstance(provenance, str):
        raise ValueError(
            f"{context} requires an explicit external provenance string in "
            f"{sorted(_VALID_EXTERNAL_PROVENANCE)}; got {provenance!r}. "
            "In-sample or target-fitted module loadings are forbidden because they "
            "violate Neyman orthogonality E[zeta | D, W] = 0."
        )
    norm = provenance.strip().lower()
    if norm not in _VALID_EXTERNAL_PROVENANCE:
        raise ValueError(
            f"{context} provenance {provenance!r} is rejected. Allowed frozen external "
            f"sources are {sorted(_VALID_EXTERNAL_PROVENANCE)}; in-sample, unsplit, "
            "or target-leaked module loadings are strictly forbidden."
        )
    return norm


def _parse_module_weights_dict(
    raw_weights: object,
    context: str,
) -> tuple[list[tuple[Any, tuple[Any, ...], float]], float]:
    """Parse a feature->weight mapping or feature sequence and enforce positive L1 mass."""
    entries: list[tuple[Any, tuple[Any, ...], float]] = []
    seen: set[tuple[Any, ...]] = set()
    if isinstance(raw_weights, Mapping):
        if len(raw_weights) == 0:
            raise ValueError(f"{context} must contain at least one feature weight.")
        for fid, raw_w in raw_weights.items():
            f_clean = identifier_values([fid], f"{context} feature_id")[0]
            fk = id_key(f_clean)
            if fk in seen:
                raise ValueError(f"{context} contains duplicate feature identifier {fid!r}.")
            seen.add(fk)
            w = _validate_finite_scalar(raw_w, f"{context} weight[{fid!r}]")
            entries.append((f_clean, fk, w))
    elif isinstance(raw_weights, Sequence) and not isinstance(raw_weights, (str, bytes)):
        fids = identifier_values(raw_weights, f"{context} features")
        if len(fids) == 0:
            raise ValueError(f"{context} must contain at least one feature.")
        for f_clean in fids:
            fk = id_key(f_clean)
            if fk in seen:
                raise ValueError(f"{context} contains duplicate feature identifier {f_clean!r}.")
            seen.add(fk)
            entries.append((f_clean, fk, 1.0))
    else:
        raise ValueError(
            f"{context} weights must be a mapping {{feature_id: weight}} or sequence of feature_ids; "
            f"got {type(raw_weights).__name__}."
        )

    l1_mass = math.fsum(abs(w) for _, _, w in entries)
    if not math.isfinite(l1_mass) or l1_mass <= 0.0:
        raise ValueError(
            f"{context} has zero total L1 weight mass (sum |w| = {l1_mass}); "
            "every module weight vector must have strictly positive L1 mass."
        )
    return entries, l1_mass


def aggregate_external_modules(
    modalities: Mapping[str, Mapping[str, Any]],
    modules: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    provenance: str | None = None,
    donor_ids: Sequence[Any] | None = None,
    min_coverage: float = 0.50,
    standardize_features: bool = False,
) -> dict[str, Any]:
    """NaN-safe donor-level aggregation of externally frozen multi-omic modules.

    Enforces Method Receipt 06 Section 2.1:
      1. **Hard Provenance Gate**: every module weight vector must carry verified
         external/frozen provenance in ``{"curated", "external_cohort", "foundation_frozen"}``.
         In-sample, unsplit, or unverified loadings raise ``ValueError``.
      2. **Zero-Mass Guard**: rejects any module/modality weight vector with
         ``sum |w_g| <= 0`` or non-finite weights.
      3. **Multi-Sample Donor Aggregation & NaN-Safe Indexing**: aggregates multiple
         samples/cells per donor ``d`` strictly over finite observations, then computes
         ``Y_{d,k}^{(m)} = sum_{g in obs} w_{g,k}^{(m)} Y_{d,g}^{(m)} / sum_{g in obs} |w_{g,k}^{(m)}|``
         whenever observed weight coverage ``>= min_coverage`` (default ``0.50``),
         indexing strictly over finite entries so unobserved ``NaN``s are never
         multiplied by ``0.0``.

    Parameters
    ----------
    modalities : mapping of str -> mapping
        Ordered mapping ``{modality_name: spec}`` where each ``spec`` provides:
        - ``"values"`` (or ``"matrix"`` / ``"X"``): 2D real array ``(G_m, N_m)`` (NaNs allowed).
        - ``"feature_ids"`` (or ``"gene_ids"`` / ``"genes"``): length-``G_m`` unique IDs.
        - ``"donor_ids"`` (optional, or ``"sample_ids"``): length-``N_m`` donor IDs
          (repeated donor IDs are averaged NaN-safely within donor ``d``).
    modules : mapping or sequence of mappings
        External module definitions. Each module entry may specify:
        - ``"modality_weights"``: ``{mod_name: {feat: w}}`` (modality-specific signed weights), OR
        - ``"weights"``: ``{feat: w}`` (shared signed weights across modalities), OR
        - ``"features"`` / ``"genes"``: sequence of feature IDs (equal ``+1.0`` weights),
        plus optional per-module ``"provenance"`` / ``"source"`` (required unless
        top-level ``provenance`` is supplied; invalid per-module provenance always raises).
    provenance : {"curated", "external_cohort", "foundation_frozen"}, optional
        Default external provenance tag applied to modules that do not set their own.
    donor_ids : sequence, optional
        Canonical donor ordering ``(P,)`` to align all modalities against.
    min_coverage : float, default 0.50
        Minimum fraction of total module L1 weight mass observed in donor ``d`` for
        ``R_{d,k}^{(m)} = 1``; donors below threshold receive ``NaN``.
    standardize_features : bool, default False
        If True, applies strictly label-blind per-feature z-scoring across observed
        donors within each modality before weighted module aggregation.

    Returns
    -------
    dict
        Structured external-module bundle compatible with ``run_crossmodal_dml_cr2``.
    """
    if not isinstance(modalities, Mapping) or len(modalities) < 1:
        raise ValueError("modalities must be a non-empty mapping of {modality_name: spec}.")
    min_cov = _validate_finite_scalar(min_coverage, "min_coverage", lo=0.0, hi=1.0, strict_lo=True)
    if not isinstance(standardize_features, (bool, np.bool_)):
        raise TypeError("standardize_features must be a boolean.")
    default_prov = (
        _validate_external_provenance(provenance, "default provenance")
        if provenance is not None
        else None
    )

    mod_names = tuple(str(k) for k in modalities.keys())
    M = len(mod_names)

    # Parse modalities and establish canonical donor order
    parsed_mods: list[dict[str, Any]] = []
    canonical_donors: list[Any] | None = None
    canonical_donor_keys: list[tuple[Any, ...]] | None = None
    if donor_ids is not None:
        canonical_donors = identifier_values(donor_ids, "donor_ids")
        canonical_donor_keys = [id_key(d) for d in canonical_donors]
        if len(set(canonical_donor_keys)) != len(canonical_donor_keys):
            raise ValueError("Canonical donor_ids must contain unique identifiers.")
        if len(canonical_donors) < 1:
            raise ValueError("donor_ids must be non-empty.")

    discovered_donors: list[Any] = []
    discovered_keys: set[tuple[Any, ...]] = set()

    for m_name in mod_names:
        spec = modalities[m_name]
        if not isinstance(spec, Mapping):
            raise ValueError(f"Modality '{m_name}' must be a mapping, got {type(spec).__name__}.")
        raw_val = spec.get("values")
        if raw_val is None:
            raw_val = spec.get("matrix")
        if raw_val is None:
            raw_val = spec.get("X")
        if raw_val is None:
            raise ValueError(f"Modality '{m_name}' must provide 'values' (or 'matrix'/'X').")
        mat = _as_real_float_array(raw_val, f"modality '{m_name}' values", ndim=2)
        if np.any(np.isinf(mat)):
            raise ValueError(f"Modality '{m_name}' values must not contain +/-inf (use NaN for missing).")
        G_m, N_m = mat.shape
        if G_m < 1 or N_m < 1:
            raise ValueError(f"Modality '{m_name}' values must be non-empty, got shape {mat.shape}.")

        raw_fids = spec.get("feature_ids")
        if raw_fids is None:
            raw_fids = spec.get("gene_ids")
        if raw_fids is None:
            raw_fids = spec.get("genes")
        if raw_fids is None:
            raise ValueError(f"Modality '{m_name}' must provide 'feature_ids' (or 'gene_ids'/'genes').")
        fids = identifier_values(raw_fids, f"modality '{m_name}' feature_ids")
        if len(fids) != G_m:
            raise ValueError(
                f"Modality '{m_name}' feature_ids length ({len(fids)}) must match rows ({G_m})."
            )
        fkeys = [id_key(f) for f in fids]
        if len(set(fkeys)) != len(fkeys):
            raise ValueError(f"Modality '{m_name}' contains duplicate feature_ids.")
        fkey_to_row = {fk: idx for idx, fk in enumerate(fkeys)}

        raw_dids = spec.get("donor_ids")
        if raw_dids is None:
            raw_dids = spec.get("sample_ids")
        if raw_dids is not None:
            dids_m = identifier_values(raw_dids, f"modality '{m_name}' donor_ids")
            if len(dids_m) != N_m:
                raise ValueError(
                    f"Modality '{m_name}' donor_ids length ({len(dids_m)}) must match columns ({N_m})."
                )
        elif canonical_donors is not None and len(canonical_donors) == N_m:
            dids_m = list(canonical_donors)
        else:
            dids_m = [f"donor_{i}" for i in range(N_m)]
        dkeys_m = [id_key(d) for d in dids_m]
        if canonical_donors is None:
            for d_val, dk in zip(dids_m, dkeys_m):
                if dk not in discovered_keys:
                    discovered_keys.add(dk)
                    discovered_donors.append(d_val)

        parsed_mods.append(
            {
                "name": m_name,
                "mat": mat,
                "fkey_to_row": fkey_to_row,
                "dkeys": dkeys_m,
            }
        )

    if canonical_donors is None:
        canonical_donors = discovered_donors
        canonical_donor_keys = [id_key(d) for d in canonical_donors]
    assert canonical_donor_keys is not None
    P = len(canonical_donors)
    donor_key_to_idx = {dk: i for i, dk in enumerate(canonical_donor_keys)}
    donor_id_strs = tuple(str(d) for d in canonical_donors)

    # Aggregate multi-sample/multi-cell observations within each donor d per modality m
    donor_mats: list[np.ndarray] = []
    n_obs = np.zeros((P, M), dtype=np.int64)
    for m, pm in enumerate(parsed_mods):
        mat = pm["mat"]
        G_m, N_m = mat.shape
        col_to_d = [donor_key_to_idx.get(dk, -1) for dk in pm["dkeys"]]
        # Fast path when columns align 1:1 with canonical donors in exact order
        if N_m == P and col_to_d == list(range(P)):
            dmat = mat.copy()
            n_obs[:, m] = 1
        else:
            groups: list[list[int]] = [[] for _ in range(P)]
            for col_i, d_idx in enumerate(col_to_d):
                if d_idx >= 0:
                    groups[d_idx].append(col_i)
            dmat = np.full((G_m, P), np.nan, dtype=np.float64)
            for d_idx, cols in enumerate(groups):
                n_obs[d_idx, m] = len(cols)
                if len(cols) == 1:
                    dmat[:, d_idx] = mat[:, cols[0]]
                elif len(cols) > 1:
                    sub = mat[:, cols]
                    fin = np.isfinite(sub)
                    cnt = np.sum(fin, axis=1)
                    any_obs = cnt > 0
                    if np.any(any_obs):
                        sub_obs = sub[any_obs]
                        fin_obs = fin[any_obs]
                        s_val = np.zeros(sub_obs.shape[0], dtype=np.float64)
                        for j_c in range(sub_obs.shape[1]):
                            fj = fin_obs[:, j_c]
                            if np.any(fj):
                                s_val[fj] += sub_obs[fj, j_c]
                        dmat[any_obs, d_idx] = s_val / cnt[any_obs].astype(np.float64)
        if standardize_features:
            for g_i in range(G_m):
                row = dmat[g_i]
                fin = np.isfinite(row)
                n_f = int(np.sum(fin))
                if n_f >= 2:
                    vals_f = row[fin]
                    mu_g = float(np.mean(vals_f))
                    sd_g = float(np.std(vals_f, ddof=1))
                    if sd_g > 1e-12:
                        dmat[g_i, fin] = (vals_f - mu_g) / sd_g
                    else:
                        dmat[g_i, fin] = 0.0
                elif n_f == 1:
                    dmat[g_i, fin] = 0.0
        donor_mats.append(dmat)

    # Parse modules and validate provenance + L1 mass strictly
    raw_mod_list: list[tuple[str, Any]] = []
    if isinstance(modules, Mapping):
        if len(modules) < 1:
            raise ValueError("modules must be non-empty.")
        for mid, spec in modules.items():
            raw_mod_list.append((str(mid), spec))
    elif isinstance(modules, Sequence) and not isinstance(modules, (str, bytes)):
        if len(modules) < 1:
            raise ValueError("modules must be non-empty.")
        for idx, spec in enumerate(modules):
            if not isinstance(spec, Mapping):
                raise ValueError(f"modules[{idx}] must be a mapping, got {type(spec).__name__}.")
            mid = spec.get("id") if spec.get("id") is not None else spec.get("name")
            if mid is None:
                raise ValueError(f"modules[{idx}] must specify 'id' or 'name'.")
            raw_mod_list.append((str(mid), spec))
    else:
        raise ValueError("modules must be a mapping or sequence of module specifications.")

    module_ids_list: list[str] = []
    seen_mids: set[str] = set()
    prov_map: dict[str, str] = {}
    parsed_modules: list[list[tuple[list[tuple[Any, tuple[Any, ...], float]], float]]] = []

    for mid, spec in raw_mod_list:
        if mid in seen_mids:
            raise ValueError(f"Duplicate module id {mid!r}.")
        seen_mids.add(mid)
        module_ids_list.append(mid)

        mod_prov_raw = None
        if isinstance(spec, Mapping) and (
            "provenance" in spec
            or "source" in spec
            or "modality_weights" in spec
            or "weights" in spec
            or "features" in spec
            or "genes" in spec
        ):
            if "provenance" in spec:
                mod_prov_raw = spec["provenance"]
            elif "source" in spec:
                mod_prov_raw = spec["source"]
            else:
                mod_prov_raw = default_prov
            prov_verified = _validate_external_provenance(mod_prov_raw, f"module '{mid}'")
            prov_map[mid] = prov_verified

            per_m_specs: list[tuple[list[tuple[Any, tuple[Any, ...], float]], float]] = []
            if "modality_weights" in spec and spec["modality_weights"] is not None:
                mw = spec["modality_weights"]
                if not isinstance(mw, Mapping):
                    raise ValueError(f"module '{mid}' modality_weights must be a mapping.")
                for m_name in mod_names:
                    if m_name not in mw:
                        raise ValueError(
                            f"module '{mid}' modality_weights missing modality '{m_name}'."
                        )
                    per_m_specs.append(
                        _parse_module_weights_dict(mw[m_name], f"module '{mid}'[{m_name}]")
                    )
            else:
                shared_raw = spec.get("weights")
                if shared_raw is None:
                    shared_raw = spec.get("features")
                if shared_raw is None:
                    shared_raw = spec.get("genes")
                if shared_raw is None:
                    raise ValueError(
                        f"module '{mid}' must provide 'modality_weights', 'weights', 'features', or 'genes'."
                    )
                shared_parsed = _parse_module_weights_dict(shared_raw, f"module '{mid}'")
                per_m_specs = [shared_parsed for _ in range(M)]
            parsed_modules.append(per_m_specs)
        else:
            prov_verified = _validate_external_provenance(default_prov, f"module '{mid}'")
            prov_map[mid] = prov_verified
            shared_parsed = _parse_module_weights_dict(spec, f"module '{mid}'")
            parsed_modules.append([shared_parsed for _ in range(M)])

    K = len(module_ids_list)
    Y_tensor = np.full((K, P, M), np.nan, dtype=np.float64)
    obs_mask = np.zeros((K, P, M), dtype=bool)
    weight_cov = np.zeros((K, P, M), dtype=np.float64)
    n_feat_matched = np.zeros((K, M), dtype=np.int64)
    total_l1 = np.zeros((K, M), dtype=np.float64)

    for k in range(K):
        for m in range(M):
            entries, l1_tot = parsed_modules[k][m]
            total_l1[k, m] = l1_tot
            fkey_to_row = parsed_mods[m]["fkey_to_row"]
            dmat = donor_mats[m]

            matched_rows: list[int] = []
            matched_w: list[float] = []
            for _, fk, w_val in entries:
                row_i = fkey_to_row.get(fk)
                if row_i is not None:
                    matched_rows.append(row_i)
                    matched_w.append(w_val)

            n_feat_matched[k, m] = len(matched_rows)
            if not matched_rows:
                continue

            sub_vals = dmat[np.asarray(matched_rows, dtype=np.int64), :]  # (G_match, P)
            w_arr = np.asarray(matched_w, dtype=np.float64)
            abs_w = np.abs(w_arr)

            # Strictly index over finite observed entries per donor (never 0.0 * NaN!)
            for d in range(P):
                col = sub_vals[:, d]
                obs_idx = np.flatnonzero(np.isfinite(col))
                if obs_idx.size == 0:
                    continue
                obs_mass = float(math.fsum(abs_w[obs_idx].tolist()))
                cov = obs_mass / l1_tot
                weight_cov[k, d, m] = cov
                if cov + 1e-12 >= min_cov and obs_mass > 0.0:
                    num = float(math.fsum((w_arr[obs_idx] * col[obs_idx]).tolist()))
                    Y_tensor[k, d, m] = num / obs_mass
                    obs_mask[k, d, m] = True

    module_scores = {m_name: Y_tensor[:, :, m].copy() for m, m_name in enumerate(mod_names)}
    return {
        "_is_external_module_bundle": True,
        "module_scores": module_scores,
        "Y_tensor": Y_tensor,
        "observed_mask": obs_mask,
        "weight_coverage": weight_cov,
        "n_obs": n_obs,
        "module_ids": tuple(module_ids_list),
        "donor_ids": donor_id_strs,
        "modality_names": mod_names,
        "provenance": prov_map,
        "n_features_matched": n_feat_matched,
        "total_weight_l1": total_l1,
        "min_coverage": min_cov,
        "standardize_features": bool(standardize_features),
    }


def _assign_donor_folds(
    D: np.ndarray,
    *,
    n_folds: int | None = None,
    fold_ids: Sequence[int] | np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, int]:
    """Deterministic atomic donor fold partition (zero outcome Y access)."""
    P = int(D.shape[0])
    if fold_ids is not None:
        raw = np.asarray(fold_ids)
        if raw.ndim != 1 or raw.shape[0] != P:
            raise ValueError(f"fold_ids must be 1D of length P={P}, got shape {raw.shape}.")
        if raw.dtype == bool or np.issubdtype(raw.dtype, np.bool_) or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("fold_ids must contain integer fold labels.")
        uniq, inv = np.unique(raw, return_inverse=True)
        L = int(uniq.size)
        if L < 2:
            raise ValueError(f"fold_ids must define at least 2 distinct folds, got {L}.")
        return inv.astype(np.int64), L

    if n_folds is None:
        if P <= 9:
            L = max(P, 2)
        else:
            L = min(5, max(2, P // 2))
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
    uniq_d = np.unique(D)
    if uniq_d.size == 2:
        # Stratified balanced assignment across binary arms
        idx0 = rng.permutation(np.flatnonzero(D == uniq_d[0]))
        idx1 = rng.permutation(np.flatnonzero(D == uniq_d[1]))
        ordered = np.concatenate([idx0, idx1])
        for pos, d_idx in enumerate(ordered):
            folds[d_idx] = pos % L
    else:
        # Quantile-block stratified randomization for continuous exposure (zero monotone fold shift)
        order = np.argsort(D, kind="mergesort")
        for b0 in range(0, P, L):
            blk = order[b0 : min(P, b0 + L)]
            perm_f = rng.permutation(L)[: blk.size]
            folds[blk] = perm_f
    return folds, L


def _build_fold_basis(
    W_tr: np.ndarray,
    W_val: np.ndarray,
    basis_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct standardized confounder basis strictly from training fold W_tr."""
    n_tr, p_w = W_tr.shape
    n_val = W_val.shape[0]
    if p_w == 0:
        return np.empty((n_tr, 0), dtype=np.float64), np.empty((n_val, 0), dtype=np.float64)

    mu = np.mean(W_tr, axis=0)
    sd = np.std(W_tr, axis=0, ddof=0)
    keep = sd > 1e-12
    if not np.any(keep):
        return np.empty((n_tr, 0), dtype=np.float64), np.empty((n_val, 0), dtype=np.float64)

    Z_tr = (W_tr[:, keep] - mu[keep][None, :]) / sd[keep][None, :]
    Z_val = (W_val[:, keep] - mu[keep][None, :]) / sd[keep][None, :]

    if basis_mode == "linear":
        return Z_tr, Z_val

    extra_tr: list[np.ndarray] = [Z_tr]
    extra_val: list[np.ndarray] = [Z_val]
    for j in range(Z_tr.shape[1]):
        col_tr = Z_tr[:, j]
        col_val = Z_val[:, j]
        n_uniq = int(np.unique(col_tr).size)
        if basis_mode == "quadratic":
            if n_uniq >= 3:
                q_tr = col_tr * col_tr
                q_val = col_val * col_val
                qm = float(np.mean(q_tr))
                qs = float(np.std(q_tr, ddof=0))
                if qs > 1e-12:
                    extra_tr.append(((q_tr - qm) / qs)[:, None])
                    extra_val.append(((q_val - qm) / qs)[:, None])
        elif basis_mode == "spline":
            # Linear hinge spline basis at training-only quartiles + quadratic term (bounded extrapolation)
            if n_uniq >= 3:
                q_tr = col_tr * col_tr
                q_val = col_val * col_val
                qm = float(np.mean(q_tr))
                qs = float(np.std(q_tr, ddof=0))
                if qs > 1e-12:
                    extra_tr.append(((q_tr - qm) / qs)[:, None])
                    extra_val.append(((q_val - qm) / qs)[:, None])
            if n_uniq >= 5:
                knots = np.quantile(col_tr, [0.25, 0.50, 0.75], method="averaged_inverted_cdf")
                for kn in np.unique(knots):
                    h_tr = np.maximum(0.0, col_tr - float(kn))
                    h_val = np.maximum(0.0, col_val - float(kn))
                    hm = float(np.mean(h_tr))
                    hs = float(np.std(h_tr, ddof=0))
                    if hs > 1e-12:
                        extra_tr.append(((h_tr - hm) / hs)[:, None])
                        extra_val.append(((h_val - hm) / hs)[:, None])
    return np.hstack(extra_tr), np.hstack(extra_val)


def _prepare_fold_svd(
    W_tr: np.ndarray,
    W_val: np.ndarray,
    basis_mode: str,
) -> dict[str, Any]:
    """Build fold basis & thin SVD once per unique (fold, obs_mask, basis_mode)."""
    Phi_tr, Phi_val = _build_fold_basis(W_tr, W_val, basis_mode)
    n_tr, p_b = Phi_tr.shape
    if p_b == 0:
        return {"n_tr": n_tr, "p_b": 0, "Phi_val": Phi_val}
    U, s, Vt = np.linalg.svd(Phi_tr, full_matrices=False)
    pos = s > 1e-12 * max(float(s[0]), 1.0)
    return {
        "n_tr": n_tr,
        "p_b": int(np.sum(pos)),
        "U": U[:, pos],
        "s": s[pos],
        "s2": s[pos] * s[pos],
        "Vt": Vt[pos, :],
        "Phi_val": Phi_val,
    }


def _gcv_ridge_predict(
    svd_cache: dict[str, Any],
    y_tr: np.ndarray,
    ridge_grid: np.ndarray,
    df_max: float,
) -> tuple[np.ndarray, float, float]:
    """Closed-form SVD GCV-selected Ridge prediction with unpenalized intercept."""
    n_tr = int(svd_cache["n_tr"])
    Phi_val = svd_cache["Phi_val"]
    n_val = int(Phi_val.shape[0])
    y_mean = float(np.mean(y_tr))
    y_c = y_tr - y_mean
    y2 = float(y_c @ y_c)

    if svd_cache["p_b"] == 0 or y2 <= 1e-30:
        return np.full(n_val, y_mean, dtype=np.float64), math.inf, 1.0

    U = svd_cache["U"]
    s = svd_cache["s"]
    s2 = svd_cache["s2"]
    Vt = svd_cache["Vt"]

    z = U.T @ y_c
    z2 = z * z
    r_perp2 = max(0.0, y2 - float(np.sum(z2)))

    # Explicit lambda = +inf (intercept-only) candidate
    denom_inf = max(1.0 - 1.0 / float(n_tr), 1e-6)
    best_gcv = (y2 / float(n_tr)) / (denom_inf * denom_inf)
    best_lam = math.inf
    best_df = 1.0

    # Evaluate finite ridge candidates in descending order (tie-break toward stronger shrinkage)
    for lam_val in ridge_grid[::-1]:
        lam = float(lam_val)
        inv_d = 1.0 / (s2 + lam)
        df_val = 1.0 + float(np.sum(s2 * inv_d))
        if df_val > df_max + 1e-9:
            continue
        one_minus = 1.0 - df_val / float(n_tr)
        if one_minus <= 1e-6:
            continue
        shrink_r = lam * inv_d
        rss = r_perp2 + float(np.sum((shrink_r * shrink_r) * z2))
        gcv = (rss / float(n_tr)) / (one_minus * one_minus)
        if gcv < best_gcv * (1.0 - 1e-12):
            best_gcv = gcv
            best_lam = lam
            best_df = df_val

    if not math.isfinite(best_lam):
        return np.full(n_val, y_mean, dtype=np.float64), math.inf, 1.0

    coef = Vt.T @ ((s / (s2 + best_lam)) * z)
    pred = y_mean + Phi_val @ coef
    return pred, best_lam, best_df


def _gcv_ridge_predict_batch(
    svd_cache: dict[str, Any],
    Y_tr: np.ndarray,
    ridge_grid: np.ndarray,
    df_max: float,
) -> np.ndarray:
    """Batched BLAS-DGEMM closed-form SVD GCV-selected Ridge prediction for (B, n_tr) targets."""
    B = int(Y_tr.shape[0])
    n_tr = int(svd_cache["n_tr"])
    Phi_val = svd_cache["Phi_val"]
    n_val = int(Phi_val.shape[0])

    y_mean = np.mean(Y_tr, axis=1)  # (B,)
    if B == 0 or svd_cache["p_b"] == 0:
        return np.broadcast_to(y_mean[:, None], (B, n_val)).copy()

    Y_c = Y_tr - y_mean[:, None]  # (B, n_tr)
    y2 = np.einsum("ij,ij->i", Y_c, Y_c)  # (B,)

    U = svd_cache["U"]  # (n_tr, r)
    s = svd_cache["s"]  # (r,)
    s2 = svd_cache["s2"]  # (r,)
    Vt = svd_cache["Vt"]  # (r, p_b)

    # Single BLAS DGEMM projecting all B features onto training SVD basis
    Z = Y_c @ U  # (B, r)
    Z2 = Z * Z
    r_perp2 = np.maximum(0.0, y2 - np.sum(Z2, axis=1))

    denom_inf = max(1.0 - 1.0 / float(n_tr), 1e-6)
    best_gcv = (y2 / float(n_tr)) / (denom_inf * denom_inf)
    best_idx = np.full(B, -1, dtype=np.int64)

    # Evaluate finite ridge candidates in descending order (exact tie-break parity with _gcv_ridge_predict)
    lams_desc = ridge_grid[::-1]
    inv_d = 1.0 / (s2[:, None] + lams_desc[None, :])  # (r, G_lam)
    df_vals = 1.0 + np.sum(s2[:, None] * inv_d, axis=0)  # (G_lam,)
    one_minus = 1.0 - df_vals / float(n_tr)
    valid_lam = (df_vals <= df_max + 1e-9) & (one_minus > 1e-6)

    pred = np.broadcast_to(y_mean[:, None], (B, n_val)).copy()
    if not np.any(valid_lam):
        return pred

    lams_v = lams_desc[valid_lam]
    inv_d_v = inv_d[:, valid_lam]
    om_v = one_minus[valid_lam]
    shrink_r = lams_v[None, :] * inv_d_v
    shrink_r2 = shrink_r * shrink_r  # (r, L_v)

    # Single BLAS DGEMM for RSS across all B features and all L_v valid lambdas
    rss_mat = r_perp2[:, None] + Z2 @ shrink_r2  # (B, L_v)
    gcv_mat = (rss_mat / float(n_tr)) / (om_v[None, :] * om_v[None, :])

    # Vectorized argmin with exact sequential 1e-12 tie-break fallback ONLY on near-tied rows
    gcv_all = np.empty((B, lams_v.size + 1), dtype=np.float64)
    gcv_all[:, 0] = best_gcv
    gcv_all[:, 1:] = gcv_mat
    min_col = np.argmin(gcv_all, axis=1)  # 0 => +inf, j+1 => lams_v[j]
    min_val = gcv_all[np.arange(B), min_col]
    # Any row where an earlier column is within relative 1e-11 of min_val runs exact sequential tie-break
    near_tie = np.sum(gcv_all <= min_val[:, None] * (1.0 + 1e-11), axis=1) > 1
    best_idx = min_col - 1
    if np.any(near_tie):
        tie_rows = np.flatnonzero(near_tie)
        bg = best_gcv[tie_rows].copy()
        bi = np.full(tie_rows.size, -1, dtype=np.int64)
        gm_t = gcv_mat[tie_rows]
        for j in range(lams_v.size):
            g_col = gm_t[:, j]
            better = g_col < bg * (1.0 - 1e-12)
            if np.any(better):
                bg[better] = g_col[better]
                bi[better] = j
        best_idx[tie_rows] = bi

    # Degenerate constant rows stay at lambda = +inf (scale-invariant relative to y_mean^2)
    best_idx[y2 <= 1e-28 * (float(n_tr) * y_mean * y_mean)] = -1

    fin_mask = best_idx >= 0
    if not np.any(fin_mask):
        return pred

    # Precompute Vt @ Phi_val.T once per fold: (r, n_val)
    Vt_Phi_T = Vt @ Phi_val.T
    for j in np.unique(best_idx[fin_mask]):
        rows = np.flatnonzero(best_idx == j)
        lam = float(lams_v[int(j)])
        W_proj = (s / (s2 + lam))[:, None] * Vt_Phi_T  # (r, n_val)
        pred[rows] = y_mean[rows, None] + Z[rows] @ W_proj
    return pred


def _select_gcv_lambdas_batch(
    gcv_inf: np.ndarray,
    gcv_mat: np.ndarray,
    y2: np.ndarray,
    y_mean_sq_n: np.ndarray | None = None,
) -> np.ndarray:
    """Return best lambda index in {-1 (+inf), 0..L-1} with exact descending 1e-12 tie-breaking."""
    N_rows, L_lam = gcv_mat.shape
    gcv_all = np.empty((N_rows, L_lam + 1), dtype=np.float64)
    gcv_all[:, 0] = gcv_inf
    gcv_all[:, 1:] = gcv_mat
    min_col = np.argmin(gcv_all, axis=1)
    min_val = gcv_all[np.arange(N_rows), min_col]
    near_tie = np.sum(gcv_all <= min_val[:, None] * (1.0 + 1e-11), axis=1) > 1
    best_idx = min_col - 1
    if np.any(near_tie):
        tie_rows = np.flatnonzero(near_tie)
        bg = gcv_inf[tie_rows].copy()
        bi = np.full(tie_rows.size, -1, dtype=np.int64)
        gm_t = gcv_mat[tie_rows]
        for j in range(L_lam):
            g_col = gm_t[:, j]
            better = g_col < bg * (1.0 - 1e-12)
            if np.any(better):
                bg[better] = g_col[better]
                bi[better] = j
        best_idx[tie_rows] = bi
    if y_mean_sq_n is not None:
        best_idx[y2 <= 1e-28 * y_mean_sq_n] = -1
    else:
        best_idx[y2 <= 0.0] = -1
    return best_idx


def _batch_linear_multimask_oof(
    obs_mat: np.ndarray,
    Y_targets: np.ndarray,
    grp_of_target: np.ndarray,
    D_arr: np.ndarray,
    W_arr: np.ndarray,
    folds_global: np.ndarray,
    L_global: int,
    r_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized L-fold GCV-Ridge OOF predictions across M_g distinct partial masks (linear basis).

    Returns ``(d_hat_all, y_hat_all, grp_ok, grp_handled)`` where:
      - ``grp_handled[g]`` is True iff group ``g`` was solved via this fast path (well-conditioned Gram
        or failed fold support cleanly); False means fall back to exact per-group SVD.
      - ``grp_ok[g]`` is True iff all active folds had >= 4 training donors and positive training D variance.
    """
    M_g, P = obs_mat.shape
    N_t = int(Y_targets.shape[0])
    p_w = int(W_arr.shape[1])
    d_hat_all = np.full((M_g, P), np.nan, dtype=np.float64)
    y_hat_all = np.full((N_t, P), np.nan, dtype=np.float64)
    grp_ok = np.ones(M_g, dtype=bool)
    grp_handled = np.ones(M_g, dtype=bool)
    if M_g == 0:
        return d_hat_all, y_hat_all, grp_ok, grp_handled

    lams_desc = r_grid[::-1]  # (L_lam,)
    # Stack D (first M_g rows) + Y_targets (next N_t rows) -> single unified tensor per fold!
    Y_comb = np.vstack([np.broadcast_to(D_arr[None, :], (M_g, P)), Y_targets])  # (M_g + N_t, P)
    grp_comb = np.concatenate([np.arange(M_g, dtype=np.int64), grp_of_target])
    hat_comb = np.full_like(Y_comb, np.nan)

    for ell in range(L_global):
        is_va_p = folds_global == ell
        va_m = obs_mat & is_va_p[None, :]  # (M_g, P)
        has_va = np.any(va_m, axis=1) & grp_ok & grp_handled
        if not np.any(has_va):
            continue

        tr_m = obs_mat & (~is_va_p)[None, :]  # (M_g, P)
        tr_f = tr_m.astype(np.float64)
        n_tr_g = np.sum(tr_f, axis=1)

        # Check >= 4 training donors and positive training D variance
        bad_n = has_va & (n_tr_g < 4.0)
        if np.any(bad_n):
            grp_ok[bad_n] = False
            has_va &= ~bad_n
        if not np.any(has_va):
            continue

        g_act = np.flatnonzero(has_va)
        tr_fa = tr_f[g_act]  # (Ma, P)
        n_tra = n_tr_g[g_act]  # (Ma,)
        d_mean_a = (tr_fa @ D_arr) / n_tra
        d_diff_a = (D_arr[None, :] - d_mean_a[:, None]) * tr_fa
        d_var_a = np.sum(d_diff_a * d_diff_a, axis=1)
        bad_d = d_var_a <= 1e-12
        if np.any(bad_d):
            grp_ok[g_act[bad_d]] = False
            g_act = g_act[~bad_d]
            if g_act.size == 0:
                continue
            tr_fa = tr_f[g_act]
            n_tra = n_tr_g[g_act]

        if p_w == 0:
            # W=None (no confounders): bypass out-of-fold intercept subtraction after fold support check
            # and use exact full-sample observed centering (zero within-fold correlation!).
            act_map = np.full(M_g, -1, dtype=np.int64)
            act_map[g_act] = np.arange(g_act.size, dtype=np.int64)
            loc_c = act_map[grp_comb]
            c_idx = np.flatnonzero(loc_c >= 0)
            obs_c = obs_mat[grp_comb[c_idx]]
            n_obs_c = np.maximum(np.sum(obs_c, axis=1).astype(np.float64), 1.0)
            y_mean_full = np.sum(np.where(obs_c, Y_comb[c_idx], 0.0), axis=1) / n_obs_c
            va_c = va_m[grp_comb[c_idx]]
            hat_comb[c_idx] = np.where(va_c, y_mean_full[:, None], hat_comb[c_idx])
            continue

        # Training-only W standardization & batched thin SVD across all Ma groups (no Gram squaring!)
        W_mu = (tr_fa @ W_arr) / n_tra[:, None]  # (Ma, p_w)
        W_diff = W_arr[None, :, :] - W_mu[:, None, :]  # (Ma, P, p_w)
        W_sd = np.sqrt(np.sum((W_diff * W_diff) * tr_fa[:, :, None], axis=1) / n_tra[:, None])
        keep_all = np.all(W_sd > 1e-12, axis=1)
        safe_sd = np.where(W_sd > 1e-12, W_sd, 1.0)
        Z_all = W_diff / safe_sd[:, None, :]  # (Ma, P, p_w)
        Z_tr = Z_all * tr_fa[:, :, None]  # (Ma, P, p_w)
        U_a, s_a, Vt_a = np.linalg.svd(Z_tr, full_matrices=False)  # (Ma, P, r), (Ma, r), (Ma, r, p_w)
        # Guard: if any W column dropped or any singular value falls below exact SVD cutoff, fall back to per-group SVD
        well_cond = keep_all & (s_a[:, -1] > 1e-12 * np.maximum(s_a[:, 0], 1.0))
        if not np.all(well_cond):
            grp_handled[g_act[~well_cond]] = False
            g_act = g_act[well_cond]
            if g_act.size == 0:
                continue
            tr_fa = tr_fa[well_cond]
            n_tra = n_tra[well_cond]
            Z_all = Z_all[well_cond]
            U_a = U_a[well_cond]
            s_a = s_a[well_cond]
            Vt_a = Vt_a[well_cond]

        s2_a = s_a * s_a  # (Ma, r)
        # Map every target row belonging to an active group
        act_map = np.full(M_g, -1, dtype=np.int64)
        act_map[g_act] = np.arange(g_act.size, dtype=np.int64)
        loc_c = act_map[grp_comb]
        c_idx = np.flatnonzero(loc_c >= 0)
        if c_idx.size == 0:
            continue

        # Process in chunks to keep memory in L3 cache
        chunk_n = 2048
        for s0 in range(0, c_idx.size, chunk_n):
            c_sub = c_idx[s0 : min(c_idx.size, s0 + chunk_n)]
            loc_sub = loc_c[c_sub]
            tr_c = tr_fa[loc_sub]  # (nc, P)
            n_tr_c = n_tra[loc_sub]  # (nc,)
            Y_raw_c = np.where(tr_c > 0.0, Y_comb[c_sub], 0.0)
            y_mean = np.sum(Y_raw_c, axis=1) / n_tr_c
            Y_c = (Y_raw_c - y_mean[:, None]) * tr_c
            y2 = np.sum(Y_c * Y_c, axis=1)

            U_c = U_a[loc_sub]  # (nc, P, r)
            s2_c = s2_a[loc_sub]  # (nc, r)
            s_c = s_a[loc_sub]  # (nc, r)
            Vt_c = Vt_a[loc_sub]  # (nc, r, p_w)

            z_c = (Y_c[:, None, :] @ U_c)[:, 0, :]  # (nc, r)
            z2_c = z_c * z_c
            r_perp2 = np.maximum(0.0, y2 - np.sum(z2_c, axis=1))

            inv_d = 1.0 / (s2_c[:, :, None] + lams_desc[None, None, :])  # (nc, r, L_lam)
            df_vals = 1.0 + np.sum(s2_c[:, :, None] * inv_d, axis=1)  # (nc, L_lam)
            one_minus = 1.0 - df_vals / n_tr_c[:, None]
            valid_l = (df_vals <= (n_tr_c[:, None] - 1.0) + 1e-9) & (one_minus > 1e-6)
            shrink_r2 = (lams_desc[None, None, :] * inv_d) ** 2
            rss_mat = r_perp2[:, None] + np.sum(z2_c[:, :, None] * shrink_r2, axis=1)
            gcv_mat = np.where(
                valid_l,
                (rss_mat / n_tr_c[:, None]) / np.maximum(one_minus * one_minus, 1e-12),
                np.inf,
            )
            denom_inf = np.maximum(1.0 - 1.0 / n_tr_c, 1e-6)
            gcv_inf = (y2 / n_tr_c) / (denom_inf * denom_inf)

            best_idx = _select_gcv_lambdas_batch(
                gcv_inf, gcv_mat, y2, y_mean_sq_n=n_tr_c * y_mean * y_mean
            )
            is_fin = best_idx >= 0
            lam_sel = np.where(is_fin, lams_desc[np.maximum(best_idx, 0)], 1.0)
            w_z = np.where(is_fin[:, None], (s_c / (s2_c + lam_sel[:, None])) * z_c, 0.0)
            coef = (w_z[:, None, :] @ Vt_c)[:, 0, :]  # (nc, p_w)
            pred_c = y_mean[:, None] + (Z_all[loc_sub] @ coef[:, :, None])[:, :, 0]  # (nc, P)
            va_c = va_m[grp_comb[c_sub]]
            hat_comb[c_sub] = np.where(va_c, pred_c, hat_comb[c_sub])

    d_hat_all[:] = hat_comb[:M_g]
    y_hat_all[:] = hat_comb[M_g:]
    return d_hat_all, y_hat_all, grp_ok, grp_handled


def _bell_mccaffrey_df_contrasts_batch(
    c_vecs: Sequence[np.ndarray],
    obs_sub: np.ndarray,
    D_tilde_sub: np.ndarray,
    J_sub: np.ndarray,
    h_sub: np.ndarray,
    df_bm_sub: np.ndarray,
    omega_sub: np.ndarray,
    *,
    chunk_size: int = 256,
) -> list[np.ndarray]:
    """Batched exact O(P * M^2) Bell-McCaffrey Satterthwaite df for cross-modal contrasts.

    Uses the exact symmetric low-rank representation of the Bell-McCaffrey quadratic form:
        B = diag(d) + F K F^T,   F in R^{P x 4*m_act},   K in R^{4*m_act x 4*m_act}
    and thin QR factorization F = Q_F R_F to evaluate tr(B) and tr(B^2) to machine precision
    in O(P * m_act^2) time and O(P * m_act) memory for ALL P (zero P > 512 cliff or fallback).
    """
    K_s, P, M = obs_sub.shape
    n_c = len(c_vecs)
    outs = [np.empty(K_s, dtype=np.float64) for _ in range(n_c)]
    if K_s == 0:
        return outs

    active_lists = [[m for m in range(M) if abs(float(cv[m])) > 0.0] for cv in c_vecs]
    needed_mods = sorted({m for act in active_lists for m in act})
    if not needed_mods:
        for ci in range(n_c):
            outs[ci][:] = 1.0
        return outs

    # Compress to donors observed in at least one needed modality across the batch
    any_obs_p = np.any(obs_sub[:, :, needed_mods], axis=(0, 2))
    if not np.all(any_obs_p):
        p_keep = np.flatnonzero(any_obs_p)
        obs_sub = obs_sub[:, p_keep, :]
        D_tilde_sub = D_tilde_sub[:, p_keep, :]
        h_sub = h_sub[:, p_keep, :]
        P = int(p_keep.size)

    if P == 0:
        for ci in range(n_c):
            outs[ci][:] = 1.0
        return outs

    max_act = max((len(act) for act in active_lists), default=1)
    # Bound working memory of (kc, P, 4 * max_act) tensors to <= 32 MiB for ALL P
    eff_chunk = max(1, min(int(chunk_size), int(4_000_000 // max(P * max(4 * max_act, 1), 1))))

    for k0 in range(0, K_s, eff_chunk):
        k1 = min(K_s, k0 + eff_chunk)
        kc = k1 - k0
        obs_c = obs_sub[k0:k1]  # (kc, P, M) bool
        mask_f = obs_c.astype(np.float64)
        n_m = np.maximum(np.sum(mask_f, axis=1), 1.0)  # (kc, M)
        dt_c = np.where(obs_c, np.nan_to_num(D_tilde_sub[k0:k1], nan=0.0), 0.0)
        h_c = np.where(obs_c, np.nan_to_num(h_sub[k0:k1], nan=0.0), 0.0)
        J_c = J_sub[k0:k1]  # (kc, M)
        om_c = omega_sub[k0:k1]  # (kc, M, M)

        # Build Q_m (kc, P, 2), a_m (kc, P), and pairwise 2x2 overlaps QtQ_{ab} once per chunk
        Q_map: dict[int, np.ndarray] = {}
        a_map: dict[int, np.ndarray] = {}
        for m in needed_mods:
            Q_m = np.empty((kc, P, 2), dtype=np.float64)
            Q_m[:, :, 0] = mask_f[:, :, m] / np.sqrt(n_m[:, m])[:, None]
            Q_m[:, :, 1] = dt_c[:, :, m] / np.sqrt(np.maximum(J_c[:, m], 1e-300))[:, None]
            Q_map[m] = Q_m
            a_map[m] = np.where(
                obs_c[:, :, m],
                dt_c[:, :, m] / (J_c[:, m][:, None] * np.sqrt(np.maximum(1.0 - h_c[:, :, m], 1e-6))),
                0.0,
            )

        QtQ_map: dict[tuple[int, int], np.ndarray] = {}
        for ia, ma in enumerate(needed_mods):
            Qa = Q_map[ma]
            for ib in range(ia, len(needed_mods)):
                mb = needed_mods[ib]
                Qb = Q_map[mb]
                prod = np.swapaxes(Qa, 1, 2) @ Qb  # (kc, 2, 2)
                QtQ_map[(ma, mb)] = prod
                if ma != mb:
                    QtQ_map[(mb, ma)] = np.swapaxes(prod, 1, 2)

        for ci, act in enumerate(active_lists):
            if not act:
                outs[ci][k0:k1] = 1.0
                continue
            if len(act) == 1:
                outs[ci][k0:k1] = df_bm_sub[k0:k1, act[0]]
                continue

            cv = c_vecs[ci]
            m_act = len(act)
            m2 = 2 * m_act
            W_ab = np.empty((kc, m_act, m_act), dtype=np.float64)
            for ia, ma in enumerate(act):
                ca = float(cv[ma])
                for ib, mb in enumerate(act):
                    W_ab[:, ia, ib] = (ca * float(cv[mb])) * om_c[:, ma, mb]

            # v_a = sum_b W_{ab} a_b, d_diag = sum_a a_a * v_a
            a_stack = [a_map[m] for m in act]
            Q_stack = [Q_map[m] for m in act]
            v_stack: list[np.ndarray] = []
            d_diag = np.zeros((kc, P), dtype=np.float64)
            for ia in range(m_act):
                va = np.zeros((kc, P), dtype=np.float64)
                for ib in range(m_act):
                    va += W_ab[:, ia, ib][:, None] * a_stack[ib]
                v_stack.append(va)
                d_diag += a_stack[ia] * va

            # F = [a_1 Q_1, ..., a_m Q_m, v_1 Q_1, ..., v_m Q_m] in (kc, P, 4 * m_act)
            F = np.empty((kc, P, 2 * m2), dtype=np.float64)
            for ia in range(m_act):
                F[:, :, 2 * ia : 2 * ia + 2] = a_stack[ia][:, :, None] * Q_stack[ia]
                F[:, :, m2 + 2 * ia : m2 + 2 * ia + 2] = v_stack[ia][:, :, None] * Q_stack[ia]

            K_core = np.zeros((kc, 2 * m2, 2 * m2), dtype=np.float64)
            for ia, ma in enumerate(act):
                for ib, mb in enumerate(act):
                    K_core[:, 2 * ia : 2 * ia + 2, 2 * ib : 2 * ib + 2] = (
                        W_ab[:, ia, ib][:, None, None] * QtQ_map[(ma, mb)]
                    )
            eye_m2 = np.eye(m2, dtype=np.float64)
            K_core[:, :m2, m2:] = -eye_m2[None, :, :]
            K_core[:, m2:, :m2] = -eye_m2[None, :, :]

            # Column-normalize F before batched thin QR so mixed modality scales preserve precision
            col_norms = np.linalg.norm(F, axis=1)  # (kc, 2*m2)
            scale = np.where(col_norms > 0.0, col_norms, 1.0)
            F_s = F / scale[:, None, :]
            K_scaled = (scale[:, :, None] * K_core) * scale[:, None, :]

            Q_F, R_F = np.linalg.qr(F_s, mode="reduced")  # (kc, P, r), (kc, r, 2*m2)
            C = (R_F @ K_scaled) @ np.swapaxes(R_F, 1, 2)  # (kc, r, r)
            C = 0.5 * (C + np.swapaxes(C, 1, 2))
            QC = Q_F @ C  # (kc, P, r)
            u = np.einsum("kpr,kpr->kp", Q_F, QC)  # (kc, P)

            diag_b = d_diag + u
            tr_b = np.sum(diag_b, axis=1)
            off_frob2 = np.maximum(np.sum(C * C, axis=(1, 2)) - np.sum(u * u, axis=1), 0.0)
            tr_b2 = np.sum(diag_b * diag_b, axis=1) + off_frob2

            union_cnt = np.sum(np.any(obs_c[:, :, act], axis=2), axis=1)
            max_df = np.maximum(union_cnt - 2, 1).astype(np.float64)
            fallback_df = np.maximum(np.min(n_m[:, act], axis=1) - 2.0, 1.0)
            good = np.isfinite(tr_b) & (tr_b > 0.0) & np.isfinite(tr_b2) & (tr_b2 > 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                raw_df = np.where(good, (tr_b * tr_b) / tr_b2, fallback_df)
            outs[ci][k0:k1] = np.where(good, np.minimum(np.maximum(raw_df, 1.0), max_df), fallback_df)

    return outs


def _bell_mccaffrey_df_scalar(d_tilde: np.ndarray, J: float, h: np.ndarray) -> float:
    """Exact O(n) Bell-McCaffrey Satterthwaite df for second-stage centered OLS [1, d_tilde]."""
    n = int(d_tilde.shape[0])
    if n <= 2 or not (math.isfinite(J) and J > 0.0):
        return 1.0
    one_m_h = np.maximum(1.0 - h, 1e-6)
    w = (d_tilde * d_tilde) / (J * J * one_m_h)
    tr_b = 1.0 / J
    s_w = float(np.sum(w))
    s_wd = float(np.sum(w * d_tilde))
    s_wd2 = float(np.sum(w * d_tilde * d_tilde))
    tr_b2 = (
        float(np.sum(w * w * (1.0 - 2.0 * h)))
        + (s_w * s_w) / float(n * n)
        + (2.0 * s_wd * s_wd) / (float(n) * J)
        + (s_wd2 * s_wd2) / (J * J)
    )
    if not (math.isfinite(tr_b2) and tr_b2 > 0.0):
        return float(max(n - 2, 1))
    df_val = (tr_b * tr_b) / tr_b2
    return float(min(max(df_val, 1.0), float(n - 2)))


def _bell_mccaffrey_df_contrast(
    c_vec: np.ndarray,
    obs_list: list[np.ndarray],
    d_tilde_list: list[np.ndarray],
    J_vec: np.ndarray,
    h_list: list[np.ndarray],
    df_bm_mod: np.ndarray,
    omega_work: np.ndarray,
    P: int,
) -> float:
    """Exact Bell-McCaffrey Satterthwaite df for cross-modal linear contrast c^T theta."""
    active = [m for m in range(c_vec.size) if abs(float(c_vec[m])) > 0.0]
    if not active:
        return 1.0
    if len(active) == 1:
        return float(df_bm_mod[active[0]])

    # Exact fast-path when all active modalities share identical observed donors and D_tilde
    m0 = active[0]
    obs0 = obs_list[m0]
    d0 = d_tilde_list[m0]
    shared_exact = True
    for m in active[1:]:
        if obs_list[m].shape != obs0.shape or not np.array_equal(obs_list[m], obs0):
            shared_exact = False
            break
        if not np.allclose(d_tilde_list[m], d0, rtol=1e-10, atol=1e-12):
            shared_exact = False
            break
    if shared_exact:
        return float(df_bm_mod[m0])

    # Exact O(P_union * M^2) QR-factored Bell-McCaffrey contraction for ALL P (zero P > 512 fallback!)
    union_obs = np.unique(np.concatenate([obs_list[m] for m in active]))
    P_u = int(union_obs.size)
    if P_u == 0:
        return 1.0
    M_c = int(c_vec.size)
    obs_one = np.zeros((1, P_u, M_c), dtype=bool)
    dt_one = np.zeros((1, P_u, M_c), dtype=np.float64)
    h_one = np.zeros((1, P_u, M_c), dtype=np.float64)
    for m in active:
        pos_m = np.searchsorted(union_obs, obs_list[m])
        obs_one[0, pos_m, m] = True
        dt_one[0, pos_m, m] = d_tilde_list[m]
        h_one[0, pos_m, m] = h_list[m]
    res_one = _bell_mccaffrey_df_contrasts_batch(
        (c_vec,),
        obs_one,
        dt_one,
        np.asarray(J_vec, dtype=np.float64)[None, :],
        h_one,
        np.asarray(df_bm_mod, dtype=np.float64)[None, :],
        np.asarray(omega_work, dtype=np.float64)[None, :, :],
        chunk_size=1,
    )
    return float(res_one[0][0])


def _resolve_modality_index(ref: int | str, modality_names: tuple[str, ...], param_name: str) -> int:
    M = len(modality_names)
    if isinstance(ref, (bool, np.bool_)):
        raise ValueError(f"{param_name} must be a modality index or name, got bool {ref!r}.")
    if isinstance(ref, (int, np.integer)):
        idx = int(ref)
        if idx < 0:
            idx += M
        if idx < 0 or idx >= M:
            raise ValueError(f"{param_name} index {int(ref)} out of bounds for M={M}.")
        return idx
    if isinstance(ref, str):
        try:
            return modality_names.index(ref)
        except ValueError as exc:
            raise ValueError(
                f"{param_name} name {ref!r} not found in modalities {modality_names}."
            ) from exc
    raise ValueError(f"{param_name} must be int or str, got {type(ref).__name__}.")


def _resolve_gamma_vector(
    gamma_scale: Mapping[str, float] | Sequence[float] | float,
    modality_names: tuple[str, ...],
) -> np.ndarray:
    M = len(modality_names)
    if isinstance(gamma_scale, Mapping):
        unknown = set(gamma_scale.keys()) - set(modality_names)
        if unknown:
            raise ValueError(f"gamma_scale contains unknown modality names {sorted(unknown)}.")
        return np.array(
            [
                _validate_finite_scalar(gamma_scale.get(nm, 0.0), f"gamma_scale['{nm}']", lo=0.0)
                for nm in modality_names
            ],
            dtype=np.float64,
        )
    arr = _as_real_float_array(gamma_scale, "gamma_scale", allow_scalar=True, ndim=1)
    if arr.ndim == 0:
        val = _validate_finite_scalar(float(arr), "gamma_scale", lo=0.0)
        return np.full(M, val, dtype=np.float64)
    if arr.size != M:
        raise ValueError(f"gamma_scale length ({arr.size}) must match M={M} modalities.")
    out = np.empty(M, dtype=np.float64)
    for m in range(M):
        out[m] = _validate_finite_scalar(float(arr[m]), f"gamma_scale[{m}]", lo=0.0)
    return out


def _compute_contrast_rv_cr2(
    c_vec: np.ndarray,
    D_tilde_k: np.ndarray,
    Y_tilde_k: np.ndarray,
    obs_k: np.ndarray,
    scores_k: np.ndarray,
    *,
    alpha: float,
    gamma_c: float,
) -> float:
    """Compute exact RV_CR2* omitted-confounder breakdown for a DML-CR2 module contrast."""
    P, M = D_tilde_k.shape
    active = [m for m in range(M) if abs(float(c_vec[m])) > 0.0]
    if not active:
        return math.nan
    shared = np.ones(P, dtype=bool)
    for m in active:
        shared &= obs_k[:, m]
    idx_sh = np.flatnonzero(shared)
    if idx_sh.size < 4:
        return math.nan

    d0 = D_tilde_k[idx_sh, active[0]]
    same_d = all(
        np.allclose(D_tilde_k[idx_sh, m], d0, rtol=1e-10, atol=1e-12) for m in active[1:]
    )
    if same_d and np.all(obs_k[:, active] == shared[:, None]):
        X_reg = np.column_stack([np.ones(idx_sh.size, dtype=np.float64), d0])
        y_reg = np.zeros(idx_sh.size, dtype=np.float64)
        for m in active:
            y_reg += float(c_vec[m]) * Y_tilde_k[idx_sh, m]
        res = cr2_robustness_frontier(
            X_reg,
            y_reg,
            contrast=1,
            clusters=np.arange(idx_sh.size, dtype=np.int64),
            alpha=float(alpha),
            gamma_scale=float(gamma_c),
            compute_frontier=False,
        )
        return float(np.asarray(res["rv_cr2"], dtype=np.float64).reshape(-1)[0])

    # Under heterogeneous modality missingness, second-stage DML contrast has no single
    # shared regression design X_reg; return NaN rather than certifying a mismatched surrogate.
    return math.nan


def run_crossmodal_dml_cr2(
    Y_modalities: Mapping[str, Any] | np.ndarray,
    D: np.ndarray | Sequence[float],
    W: np.ndarray | Sequence[Any] | None = None,
    *,
    provenance: str | None = None,
    donor_ids: Sequence[Any] | None = None,
    module_ids: Sequence[Any] | None = None,
    modality_names: Sequence[str] | None = None,
    n_folds: int | None = None,
    fold_ids: Sequence[int] | np.ndarray | None = None,
    seed: int = 0,
    basis: str = "linear",
    ridge_grid: Sequence[float] | np.ndarray | None = None,
    concordance_weights: Sequence[float] | np.ndarray | None = None,
    discordance_pair: tuple[int | str, int | str] = (0, 1),
    gamma_scale: Mapping[str, float] | Sequence[float] | float = 0.0,
    gamma_diff: float | None = None,
    eb_mode: str = "auto",
    alpha: float = 0.05,
    min_overlap_ratio: float = 0.05,
    max_leverage: float = 0.80,
    compute_wild_signflip: bool = True,
    compute_rv_cr2: bool = False,
    max_flips: int = 131072,
) -> dict[str, Any]:
    """Donor-Cross-Fitted Neyman-Orthogonal DML-CR2 for Multi-Omic Modules & Discordance.

    Implements Method Receipt 06 (Zero SciPy, deterministic IEEE-754 float64):
      1. **Atomic Donor Cross-Fitting**: assigns all ``M`` modalities of donor ``d``
         to the identical fold ``ell(d)`` (5-fold when ``P >= 10``; leave-one-donor-out
         ``L = P`` with linear GCV-Ridge when ``6 <= P <= 9``; refuses ``P_shared < 6``).
      2. **Robinson Reduced-Form Neyman-Orthogonal Score**: fits closed-form SVD
         GCV-selected Ridge learners ``l_hat(W)`` for ``E[Y^(m) | W]`` and ``e_hat(W)``
         for ``E[D | W]`` strictly inside training folds (including all basis scaling
         and spline knots), forming centered out-of-fold residuals ``Y_tilde, D_tilde``.
      3. **Exact Second-Stage Intercept+Slope Leverage & Full M x M CR2 Covariance**:
         ``h_{d,k}^{(m)} = 1 / n_{k,m} + (D_tilde_{d,k}^{(m)})^2 / J_k^{(m)}``,
         ``phi_{d,k}^{CR2,(m)} = D_tilde * (Y_tilde - theta * D_tilde) / (J * sqrt(1 - h))``,
         ``Sigma_CR2_k = sum_d phi_{d,k}^{CR2} (phi_{d,k}^{CR2})^T`` (optionally
         moderated via ``matrix_eb_cr2`` when ``eb_mode="auto"`` and ``P < 30, K >= 10``).
      4. **Three Complementary Multi-Omic Tests & Exclusive State Classifier**:
         - **Omnibus Cross-Modal HTZ CR2 F-Test** (joint ``M``-df test of ``theta_k = 0``),
         - **Average Co-Regulation Contrast + IUT Directional Concordance Test**
           (``p_IUT = min(1, 2 min(max_m p_m^+, max_m p_m^-))``),
         - **Signed Cross-Modal Discordance Test** (``c_disc = (-1, +1)`` on
           ``discordance_pair`` with mutually exclusive precedence classifier
           and optional ``RV_CR2*`` epistemic robustness certificates).
      5. **Unified Layer 2 Auditability**: exports ``DonorEvidence`` tensors for
         concordant, discordant, and per-modality scores, wired to
         ``generate_module_receipt`` and ``verify_receipt_replay``.
    """
    basis_l = str(basis).strip().lower()
    if basis_l not in _VALID_DML_BASIS:
        raise ValueError(f"basis must be one of {_VALID_DML_BASIS}, got {basis!r}.")
    eb_l = str(eb_mode).strip().lower()
    if eb_l not in _VALID_DML_EB_MODES:
        raise ValueError(f"eb_mode must be one of {_VALID_DML_EB_MODES}, got {eb_mode!r}.")
    alpha_f = _validate_finite_scalar(alpha, "alpha", lo=0.0, hi=1.0, strict_lo=True, strict_hi=True)
    min_ov = _validate_finite_scalar(min_overlap_ratio, "min_overlap_ratio", lo=0.0, hi=1.0, strict_hi=True)
    max_lev = _validate_finite_scalar(max_leverage, "max_leverage", lo=0.0, hi=1.0, strict_lo=True)
    if ridge_grid is None:
        r_grid = _DEFAULT_RIDGE_GRID
    else:
        r_grid = _as_real_float_array(ridge_grid, "ridge_grid", ndim=1)
        if r_grid.size < 1 or not np.all(np.isfinite(r_grid)) or np.any(r_grid <= 0.0):
            raise ValueError("ridge_grid must be a non-empty 1D array of strictly positive finite floats.")
        r_grid = np.sort(r_grid)

    # Parse Y_modalities (either aggregate_external_modules bundle, dict of (K, P), or (K, P, M) tensor)
    n_obs_bundle: np.ndarray | None = None
    prov_map: dict[str, str]
    if isinstance(Y_modalities, Mapping) and Y_modalities.get("_is_external_module_bundle"):
        if provenance is not None:
            _validate_external_provenance(provenance, "run_crossmodal_dml_cr2 provenance")
        Y_tensor = _as_real_float_array(Y_modalities["Y_tensor"], "Y_tensor", ndim=3)
        mod_names = tuple(str(x) for x in Y_modalities["modality_names"])
        mod_ids = tuple(str(x) for x in Y_modalities["module_ids"])
        don_ids = tuple(str(x) for x in Y_modalities["donor_ids"])
        if donor_ids is not None:
            chk_don = tuple(str(x) for x in identifier_values(donor_ids, "donor_ids"))
            if chk_don != don_ids:
                raise ValueError(
                    "Explicit donor_ids do not match external module bundle donor_ids; "
                    "align D, W, and bundle donor_ids before calling run_crossmodal_dml_cr2."
                )
        if module_ids is not None:
            chk_mod = tuple(str(x) for x in identifier_values(module_ids, "module_ids"))
            if chk_mod != mod_ids:
                raise ValueError("Explicit module_ids do not match external module bundle module_ids.")
        if modality_names is not None:
            chk_mn = tuple(str(x) for x in modality_names)
            if chk_mn != mod_names:
                raise ValueError("Explicit modality_names do not match external module bundle modality_names.")
        raw_prov = Y_modalities.get("provenance")
        if not isinstance(raw_prov, Mapping) or len(raw_prov) != len(mod_ids):
            raise ValueError("External module bundle is missing valid per-module provenance.")
        prov_map = {
            mid: _validate_external_provenance(raw_prov.get(mid), f"module '{mid}'")
            for mid in mod_ids
        }
        if Y_modalities.get("n_obs") is not None:
            n_obs_bundle = np.asarray(Y_modalities["n_obs"], dtype=np.int64)
    elif isinstance(Y_modalities, Mapping):
        if len(Y_modalities) < 2:
            raise ValueError("run_crossmodal_dml_cr2 requires at least M >= 2 modalities.")
        ver_prov = _validate_external_provenance(provenance, "run_crossmodal_dml_cr2 provenance")
        mod_names = tuple(str(k) for k in Y_modalities.keys())
        arrs: list[np.ndarray] = []
        shape_ref: tuple[int, int] | None = None
        for m_name in mod_names:
            a = _as_real_float_array(Y_modalities[m_name], f"Y_modalities['{m_name}']", ndim=None)
            if a.ndim == 1:
                a = a[None, :]
            elif a.ndim != 2:
                raise ValueError(
                    f"Y_modalities['{m_name}'] must be 1D (P,) or 2D (K, P), got shape {a.shape}."
                )
            if shape_ref is None:
                shape_ref = a.shape
            elif a.shape != shape_ref:
                raise ValueError(
                    f"Y_modalities['{m_name}'] shape {a.shape} must match {shape_ref}."
                )
            arrs.append(a)
        assert shape_ref is not None
        Y_tensor = np.stack(arrs, axis=2)  # (K, P, M)
        K_raw, P_raw, _ = Y_tensor.shape
        mod_ids = (
            tuple(str(x) for x in identifier_values(module_ids, "module_ids"))
            if module_ids is not None
            else tuple(f"module_{k}" for k in range(K_raw))
        )
        don_ids = (
            tuple(str(x) for x in identifier_values(donor_ids, "donor_ids"))
            if donor_ids is not None
            else tuple(f"donor_{d}" for d in range(P_raw))
        )
        prov_map = {mid: ver_prov for mid in mod_ids}
    else:
        ver_prov = _validate_external_provenance(provenance, "run_crossmodal_dml_cr2 provenance")
        Y_tensor = _as_real_float_array(Y_modalities, "Y_modalities", ndim=3)
        K_raw, P_raw, M_raw = Y_tensor.shape
        mod_names = (
            tuple(str(x) for x in modality_names)
            if modality_names is not None
            else tuple(f"modality_{m}" for m in range(M_raw))
        )
        mod_ids = (
            tuple(str(x) for x in identifier_values(module_ids, "module_ids"))
            if module_ids is not None
            else tuple(f"module_{k}" for k in range(K_raw))
        )
        don_ids = (
            tuple(str(x) for x in identifier_values(donor_ids, "donor_ids"))
            if donor_ids is not None
            else tuple(f"donor_{d}" for d in range(P_raw))
        )
        prov_map = {mid: ver_prov for mid in mod_ids}

    if np.any(np.isinf(Y_tensor)):
        raise ValueError("Y_modalities must not contain +/-inf (use NaN for missing values).")
    K, P, M = Y_tensor.shape
    if M < 2:
        raise ValueError(f"run_crossmodal_dml_cr2 requires at least M >= 2 modalities, got M={M}.")
    if K < 1:
        raise ValueError("run_crossmodal_dml_cr2 requires at least K >= 1 module.")
    if len(mod_names) != M or len(set(mod_names)) != M:
        raise ValueError(f"modality_names must have M={M} unique names, got {mod_names}.")
    if len(mod_ids) != K or len(set(mod_ids)) != K:
        raise ValueError(f"module_ids must have K={K} unique identifiers.")
    if len(don_ids) != P or len(set(don_ids)) != P:
        raise ValueError(f"donor_ids must have P={P} unique identifiers.")

    D_arr = _as_real_float_array(D, "D", ndim=1)
    if D_arr.shape != (P,):
        raise ValueError(f"D must have length P={P}, got shape {D_arr.shape}.")
    if not np.all(np.isfinite(D_arr)):
        raise ValueError("D must contain only finite numeric values.")

    if W is None:
        W_arr = np.empty((P, 0), dtype=np.float64)
    else:
        W_raw = _as_real_float_array(W, "W", ndim=None)
        if W_raw.ndim == 1:
            W_arr = W_raw[:, None]
        elif W_raw.ndim == 2:
            W_arr = W_raw
        else:
            raise ValueError(f"W must be 1D (P,) or 2D (P, p_w), got shape {W_raw.shape}.")
        if W_arr.shape[0] != P:
            raise ValueError(f"W row count ({W_arr.shape[0]}) must match P={P}.")
        if not np.all(np.isfinite(W_arr)):
            raise ValueError("W must contain only finite numeric values.")

    # Resolve contrast weights, discordance pair, and scale uncertainties
    if concordance_weights is None:
        c_conc = np.full(M, 1.0 / float(M), dtype=np.float64)
    else:
        cw = _as_real_float_array(concordance_weights, "concordance_weights", ndim=1)
        if cw.shape != (M,) or not np.all(np.isfinite(cw)) or np.any(cw < 0.0) or float(np.sum(cw)) <= 0.0:
            raise ValueError("concordance_weights must be finite, non-negative, length M, with positive sum.")
        c_conc = cw / float(np.sum(cw))

    if not (isinstance(discordance_pair, Sequence) and not isinstance(discordance_pair, (str, bytes)) and len(discordance_pair) == 2):
        raise ValueError("discordance_pair must be a 2-tuple (primary, secondary).")
    pri_idx = _resolve_modality_index(discordance_pair[0], mod_names, "discordance_pair[0]")
    sec_idx = _resolve_modality_index(discordance_pair[1], mod_names, "discordance_pair[1]")
    if pri_idx == sec_idx:
        raise ValueError("discordance_pair modalities must be distinct.")
    c_disc = np.zeros(M, dtype=np.float64)
    c_disc[pri_idx] = -1.0
    c_disc[sec_idx] = 1.0

    gamma_vec = _resolve_gamma_vector(gamma_scale, mod_names)
    gamma_conc = float(math.sqrt(float(np.sum((c_conc * gamma_vec) ** 2))))
    if gamma_diff is None:
        gamma_disc = float(math.hypot(float(gamma_vec[pri_idx]), float(gamma_vec[sec_idx])))
    else:
        gamma_disc = _validate_finite_scalar(gamma_diff, "gamma_diff", lo=0.0)

    # Atomic donor fold partition
    if P >= 2:
        folds_global, L_global = _assign_donor_folds(D_arr, n_folds=n_folds, fold_ids=fold_ids, seed=seed)
    else:
        folds_global = np.zeros(P, dtype=np.int64)
        L_global = 1

    def _check_fold_imbalance_subset(obs_bool: np.ndarray, folds_use: np.ndarray, L_use: int) -> tuple[bool, float, float, float]:
        """Detect severe between-fold exposure imbalance on observed donors (multi-donor folds only)."""
        obs_idx = np.flatnonzero(obs_bool)
        n_obs_sub = int(obs_idx.size)
        if n_obs_sub < 4 or L_use < 2:
            return False, 0.0, 0.0, 1.0
        f_sub = folds_use[obs_idx]
        uniq_f = np.unique(f_sub)
        L_eff = int(uniq_f.size)
        if L_eff < 2 or L_eff >= n_obs_sub:
            return False, 0.0, 0.0, 1.0
        d_sub = D_arr[obs_idx]
        d_c = d_sub - float(np.mean(d_sub))
        ss_tot = float(d_c @ d_c)
        if ss_tot <= 1e-30:
            return False, 0.0, 0.0, 1.0
        ss_bet = 0.0
        for uf in uniq_f:
            m_f = f_sub == uf
            n_f = int(np.sum(m_f))
            if n_f > 0:
                mu_f = float(np.mean(d_c[m_f]))
                ss_bet += float(n_f) * mu_f * mu_f
        r2_f = ss_bet / ss_tot
        ss_wit = max(ss_tot - ss_bet, 0.0)
        f_val = (
            (ss_bet / float(L_eff - 1)) / max(ss_wit / float(n_obs_sub - L_eff), 1e-30)
            if ss_wit > 0.0
            else math.inf
        )
        p_val = (
            0.0
            if not math.isfinite(f_val)
            else float(f_sf(np.array([f_val]), float(L_eff - 1), np.array([float(n_obs_sub - L_eff)]))[0])
        )
        return (r2_f >= 0.30 and p_val < 0.01), r2_f, f_val, p_val

    # Guard against severely imbalanced user-supplied fold_ids when W is present (cross-fitted HC2 validity)
    p_w_global = int(W_arr.shape[1])
    fold_imbalance_blocked = False
    if p_w_global > 0 and fold_ids is not None and 2 <= L_global < P:
        imb_flag, r2_fold, f_fold, p_imb = _check_fold_imbalance_subset(
            np.ones(P, dtype=bool), folds_global, L_global
        )
        if imb_flag:
            warnings.warn(
                f"Severely imbalanced user-supplied fold_ids relative to exposure D "
                f"(between-fold R^2={r2_fold:.3f}, F={f_fold:.2f}, p={p_imb:.2e}); "
                "out-of-fold nuisance correlation invalidates second-stage HC2/CR2 calibration. "
                "Neutralizing modules (untestable_reason='imbalanced_fold_assignment'); "
                "omit fold_ids to use stratified balanced folds.",
                UserWarning,
                stacklevel=2,
            )
            fold_imbalance_blocked = True

    obs_mask = np.isfinite(Y_tensor)  # (K, P, M)
    n_obs_km = np.sum(obs_mask, axis=1).astype(np.int64)  # (K, M)
    shared_all_mask = np.all(obs_mask, axis=2)  # (K, P)
    n_shared_k = np.sum(shared_all_mask, axis=1).astype(np.int64)  # (K,)

    # Pre-allocate core tensors
    theta = np.full((K, M), np.nan, dtype=np.float64)
    J_denom = np.full((K, M), np.nan, dtype=np.float64)
    overlap_ratio = np.full((K, M), np.nan, dtype=np.float64)
    max_lev_km = np.full((K, M), np.nan, dtype=np.float64)
    df_bm = np.full((K, M), np.nan, dtype=np.float64)
    testable_km = np.zeros((K, M), dtype=bool)
    overlap_violation = np.zeros(K, dtype=bool)
    untestable_reason: list[str] = ["" for _ in range(K)]
    n_folds_module = np.full(K, L_global, dtype=np.int64)
    basis_module: list[str] = [basis_l for _ in range(K)]

    h_leverage = np.full((K, P, M), np.nan, dtype=np.float64)
    phi_cr2 = np.zeros((K, P, M), dtype=np.float64)
    D_tilde = np.full((K, P, M), np.nan, dtype=np.float64)
    Y_tilde = np.full((K, P, M), np.nan, dtype=np.float64)
    resid_e = np.full((K, P, M), np.nan, dtype=np.float64)
    scores_mod = np.zeros((P, K, M), dtype=np.float64)
    sigma_cr2 = np.full((K, M, M), np.nan, dtype=np.float64)
    sigma_model = np.full((K, M, M), np.nan, dtype=np.float64)
    omega_work_all = np.full((K, M, M), np.nan, dtype=np.float64)

    # Fold SVD cache keyed by (obs_bytes, fold_mode_tag, fold_idx, basis_eff)
    svd_cache_map: dict[tuple[bytes, str, int, str], dict[str, Any]] = {}
    d_pred_cache: dict[tuple[bytes, str, str], tuple[np.ndarray, bool]] = {}
    collin_cache: dict[tuple[bytes, str], float] = {}

    def _unregularized_d_residual_frac(obs_bool: np.ndarray, basis_eff: str) -> float:
        """Exact unregularized OLS/SVD estimability check: ||M_W d_c||^2 / ||d_c||^2."""
        if p_w_global == 0:
            return 1.0
        ckey = (obs_bool.tobytes(), basis_eff)
        if ckey in collin_cache:
            return collin_cache[ckey]
        obs_idx = np.flatnonzero(obs_bool)
        n_km = int(obs_idx.size)
        d_c = D_arr[obs_idx] - float(np.mean(D_arr[obs_idx]))
        s_dd = float(d_c @ d_c)
        if s_dd <= 1e-30:
            collin_cache[ckey] = 0.0
            return 0.0

        W_obs = W_arr[obs_idx]
        W_c = W_obs - np.mean(W_obs, axis=0, keepdims=True)
        w_ss = np.sum(W_c * W_c, axis=0)
        nz = w_ss > 1e-30
        res_frac = 1.0
        if np.any(nz):
            W_nz = W_c[:, nz]
            w_ss_nz = w_ss[nz]
            # 1. Explicit single-column collinearity / duplication check (works even when p_w >= n - 2)
            dots = d_c @ W_nz
            r2_max = float(np.max((dots * dots) / (s_dd * w_ss_nz)))
            res_frac = min(res_frac, max(0.0, 1.0 - r2_max))
            # 2. Full unregularized subspace projection whenever span([1, W]) is a proper subspace (rank <= n - 2)
            W_std = W_nz / np.sqrt(w_ss_nz)[None, :]
            U_w, s_w, _ = np.linalg.svd(W_std, full_matrices=False)
            pos_w = s_w > 1e-12 * max(float(s_w[0]), 1.0)
            r_w = int(np.sum(pos_w))
            if 0 < r_w <= n_km - 2:
                proj = U_w[:, pos_w].T @ d_c
                sub_frac = max(0.0, s_dd - float(proj @ proj)) / s_dd
                # At boundary rank == n - 2 (1 residual df), require stricter < 1e-10 exactness to avoid random FPs
                if r_w < n_km - 2 or sub_frac < 1e-10:
                    res_frac = min(res_frac, sub_frac)

        if basis_eff != "linear" and res_frac >= 1e-6:
            Phi_full, _ = _build_fold_basis(W_obs, W_obs[:1], basis_eff)
            if Phi_full.shape[1] > 0:
                Phi_c = Phi_full - np.mean(Phi_full, axis=0, keepdims=True)
                U_p, s_p, _ = np.linalg.svd(Phi_c, full_matrices=False)
                pos_p = s_p > 1e-12 * max(float(s_p[0]), 1.0)
                r_p = int(np.sum(pos_p))
                if 0 < r_p <= n_km - 2:
                    proj_p = U_p[:, pos_p].T @ d_c
                    sub_p = max(0.0, s_dd - float(proj_p @ proj_p)) / s_dd
                    if r_p < n_km - 2 or sub_p < 1e-10:
                        res_frac = min(res_frac, sub_p)

        collin_cache[ckey] = res_frac
        return res_frac

    def _get_oof_d_and_svds(
        obs_bool: np.ndarray,
        folds_use: np.ndarray,
        L_use: int,
        basis_eff: str,
        df_cap_val: int | None,
    ) -> tuple[np.ndarray | None, dict[int, dict[str, Any]], bool]:
        """Compute (or fetch cached) out-of-fold D predictions and fold SVDs for obs_bool."""
        obs_bytes = obs_bool.tobytes()
        mode_tag = f"{L_use}:{df_cap_val}"
        cache_key = (obs_bytes, mode_tag, basis_eff)
        fold_svds: dict[int, dict[str, Any]] = {}

        if cache_key in d_pred_cache:
            d_hat_cached, ok_cached = d_pred_cache[cache_key]
            if not ok_cached:
                return None, fold_svds, False
            if p_w_global > 0:
                for ell in range(L_use):
                    val_m = obs_bool & (folds_use == ell)
                    if np.any(val_m):
                        fold_svds[ell] = svd_cache_map[(obs_bytes, mode_tag, ell, basis_eff)]
            return d_hat_cached, fold_svds, True

        d_hat = np.full(P, np.nan, dtype=np.float64)
        for ell in range(L_use):
            val_idx = np.flatnonzero(obs_bool & (folds_use == ell))
            if val_idx.size == 0:
                continue
            tr_idx = np.flatnonzero(obs_bool & (folds_use != ell))
            if tr_idx.size < 4:
                d_pred_cache[cache_key] = (d_hat, False)
                return None, {}, False
            d_tr = D_arr[tr_idx]
            d_tr_c = d_tr - float(np.mean(d_tr))
            if float(d_tr_c @ d_tr_c) <= 1e-12:
                d_pred_cache[cache_key] = (d_hat, False)
                return None, {}, False

            if p_w_global == 0:
                continue

            s_key = (obs_bytes, mode_tag, ell, basis_eff)
            if s_key not in svd_cache_map:
                svd_cache_map[s_key] = _prepare_fold_svd(W_arr[tr_idx], W_arr[val_idx], basis_eff)
            svd_f = svd_cache_map[s_key]
            fold_svds[ell] = svd_f
            df_max_f = (
                max(1.0, min(float(tr_idx.size - 2), float(df_cap_val)))
                if df_cap_val is not None
                else float(tr_idx.size - 1)
            )
            pred_d = _gcv_ridge_predict_batch(svd_f, d_tr[None, :], r_grid, df_max=df_max_f)[0]
            d_hat[val_idx] = pred_d

        # W=None (p_w == 0): bypass cross-fitted fold-mean intercept and use exact full-sample mean centering
        if p_w_global == 0:
            obs_idx = np.flatnonzero(obs_bool)
            d_hat[obs_idx] = float(np.mean(D_arr[obs_idx]))

        d_pred_cache[cache_key] = (d_hat, True)
        return d_hat, fold_svds, True

    def _finalize_group_second_stage(
        obs_b: np.ndarray,
        k_list: list[int],
        m_list: list[int],
        d_hat: np.ndarray,
        Y_grp: np.ndarray,
        Y_hat_grp: np.ndarray,
        basis_eff: str = "linear",
    ) -> None:
        ks_arr = np.asarray(k_list, dtype=np.int64)
        ms_arr = np.asarray(m_list, dtype=np.int64)
        obs_idx = np.flatnonzero(obs_b)
        n_km = int(obs_idx.size)

        d_check = D_arr[obs_idx] - d_hat[obs_idx]
        dt = d_check - float(np.mean(d_check))
        J_m = float(dt @ dt)
        d_obs_c = D_arr[obs_idx] - float(np.mean(D_arr[obs_idx]))
        s_dd = float(d_obs_c @ d_obs_c)
        ov_r = J_m / max(s_dd, 1e-30) if s_dd > 1e-30 else 0.0

        # Unregularized estimability / collinearity check against realised nuisance design W
        unreg_res_frac = _unregularized_d_residual_frac(obs_b, basis_eff)
        eff_ov_r = min(ov_r, unreg_res_frac) if unreg_res_frac < 1e-6 else ov_r
        J_denom[ks_arr, ms_arr] = J_m
        overlap_ratio[ks_arr, ms_arr] = eff_ov_r

        if (unreg_res_frac < 1e-6) or (not (math.isfinite(J_m) and J_m > 1e-12)) or (ov_r < min_ov):
            overlap_violation[ks_arr] = True
            for k_i, m_i in zip(k_list, m_list):
                km_fail_reason[(k_i, m_i)] = "overlap_violation"
            return

        h_m = (1.0 / float(n_km)) + (dt * dt) / J_m
        max_h_m = float(np.max(h_m))
        max_lev_km[ks_arr, ms_arr] = max_h_m
        h_leverage[ks_arr[:, None], obs_idx[None, :], ms_arr[:, None]] = h_m[None, :]
        if max_h_m >= max_lev:
            overlap_violation[ks_arr] = True
            for k_i, m_i in zip(k_list, m_list):
                km_fail_reason[(k_i, m_i)] = "leverage_violation"
            return

        df_bm_val = _bell_mccaffrey_df_scalar(dt, J_m, h_m)
        Y_obs = Y_grp[:, obs_idx]  # (B, n_km)
        Y_check = Y_obs - Y_hat_grp[:, obs_idx]  # (B, n_km)
        y_check_mean = np.mean(Y_check, axis=1, keepdims=True)
        Yt = Y_check - y_check_mean
        th_grp = (Yt @ dt) / J_m  # (B,)
        E_grp = Yt - th_grp[:, None] * dt[None, :]
        Y_fitted = Y_hat_grp[:, obs_idx] + y_check_mean + th_grp[:, None] * dt[None, :]

        # Relative residual energy gate: neutralize exact / numerically saturated fits before CR2
        # Compare residual energy against BOTH centered outcome/fitted variation (invariant to huge constant
        # intercepts like +1e11) AND float64 cancellation floor relative to raw outcome magnitude.
        Y_obs_c = Y_obs - np.mean(Y_obs, axis=1, keepdims=True)
        Y_fit_c = Y_fitted - np.mean(Y_fitted, axis=1, keepdims=True)
        e2 = np.einsum("ij,ij->i", E_grp, E_grp)
        yc2 = np.einsum("ij,ij->i", Y_obs_c, Y_obs_c)
        yfc2 = np.einsum("ij,ij->i", Y_fit_c, Y_fit_c)
        y2 = np.einsum("ij,ij->i", Y_obs, Y_obs)
        yh2 = np.einsum("ij,ij->i", Y_fitted, Y_fitted)
        sat_thr = np.maximum(1e-22 * (yc2 + yfc2), 1e-28 * (y2 + yh2))
        saturated = (~np.isfinite(e2)) | (e2 <= sat_thr)

        theta[ks_arr, ms_arr] = th_grp
        D_tilde[ks_arr[:, None], obs_idx[None, :], ms_arr[:, None]] = dt[None, :]
        Y_tilde[ks_arr[:, None], obs_idx[None, :], ms_arr[:, None]] = Yt
        resid_e[ks_arr[:, None], obs_idx[None, :], ms_arr[:, None]] = E_grp
        df_bm[ks_arr, ms_arr] = df_bm_val

        if np.any(saturated):
            for b_i in np.flatnonzero(saturated):
                km_fail_reason[(k_list[int(b_i)], m_list[int(b_i)])] = "numerically_saturated"
        ok_rows = np.flatnonzero(~saturated)
        if ok_rows.size > 0:
            phi_scale = dt / (J_m * np.sqrt(np.maximum(1.0 - h_m, 1e-6)))
            Phi_ok_g = E_grp[ok_rows] * phi_scale[None, :]
            Sc_ok_g = Yt[ok_rows] * (dt / J_m)[None, :]
            ks_ok = ks_arr[ok_rows]
            ms_ok = ms_arr[ok_rows]
            phi_cr2[ks_ok[:, None], obs_idx[None, :], ms_ok[:, None]] = Phi_ok_g
            scores_mod[obs_idx[:, None], ks_ok[None, :], ms_ok[None, :]] = Sc_ok_g.T
            testable_km[ks_ok, ms_ok] = True

    # Batched BLAS-DGEMM Robinson DML grouped by shared (obs_mask, fold_mode, df_cap, basis)
    folds_loo = np.arange(P, dtype=np.int64)
    km_fail_reason: dict[tuple[int, int], str] = {}

    valid_sh = n_shared_k >= 6
    for k in np.flatnonzero(~valid_sh):
        untestable_reason[int(k)] = "insufficient_shared_donors"
    if fold_imbalance_blocked:
        for k in np.flatnonzero(valid_sh):
            untestable_reason[int(k)] = "imbalanced_fold_assignment"
        valid_sh = np.zeros(K, dtype=bool)

    small_p_k = valid_sh & (n_shared_k <= 9)
    use_loo_k = small_p_k & (fold_ids is None and n_folds is None)
    if np.any(use_loo_k):
        n_folds_module[use_loo_k] = P
    for k in np.flatnonzero(small_p_k):
        basis_module[int(k)] = "linear"

    # Fast-path partition: complete-support standard-P tasks vs partial/small-P tasks
    std_complete = (valid_sh & (~small_p_k))[:, None] & (n_obs_km == P)
    task_groups: dict[tuple[bytes, bool, int | None, str], tuple[np.ndarray, list[int], list[int]]] = {}

    if np.any(std_complete):
        ks_c, ms_c = np.nonzero(std_complete)
        obs_all = np.ones(P, dtype=bool)
        task_groups[(obs_all.tobytes(), False, None, basis_l)] = (
            obs_all,
            ks_c.tolist(),
            ms_c.tolist(),
        )

    other_mask = valid_sh[:, None] & (~std_complete)
    if np.any(other_mask):
        ks_o, ms_o = np.nonzero(other_mask)
        for k_i, m_i in zip(ks_o.tolist(), ms_o.tolist()):
            if int(n_obs_km[k_i, m_i]) < 6:
                km_fail_reason[(k_i, m_i)] = "insufficient_modality_donors"
                continue
            obs_b = obs_mask[k_i, :, m_i]
            is_loo = bool(use_loo_k[k_i])
            df_cap_v = int(n_shared_k[k_i] - 3) if bool(small_p_k[k_i]) else None
            b_eff = "linear" if bool(small_p_k[k_i]) else basis_l
            g_key = (obs_b.tobytes(), is_loo, df_cap_v, b_eff)
            grp = task_groups.get(g_key)
            if grp is None:
                task_groups[g_key] = (obs_b, [k_i], [m_i])
            else:
                grp[1].append(k_i)
                grp[2].append(m_i)

    # Per-group missingness-induced fold-imbalance guard when W is present (catches masks turning balanced folds into 9:1)
    if p_w_global > 0:
        imbalanced_keys: list[tuple[bytes, bool, int | None, str]] = []
        for g_key, (obs_b, k_list, m_list) in task_groups.items():
            _, is_loo, _, _ = g_key
            if is_loo:
                continue
            if int(np.sum(obs_b)) < P:
                imb_g, _, _, _ = _check_fold_imbalance_subset(obs_b, folds_global, L_global)
                if imb_g:
                    imbalanced_keys.append(g_key)
                    for k_i, m_i in zip(k_list, m_list):
                        km_fail_reason[(k_i, m_i)] = "imbalanced_fold_assignment"
        for gk in imbalanced_keys:
            task_groups.pop(gk, None)

    # Multi-mask linear-basis vectorized fast path for small partial-mask groups (eliminates O(M_masks) Python SVD loops)
    handled_keys: set[tuple[bytes, bool, int | None, str]] = set()
    p_w = int(W_arr.shape[1])
    if p_w <= 16:
        mm_keys = [
            gk
            for gk, (_, kl, _) in task_groups.items()
            if (not gk[1]) and (gk[2] is None) and (gk[3] == "linear") and (len(kl) <= 64)
        ]
        if len(mm_keys) >= 8:
            M_mm = len(mm_keys)
            obs_mm = np.vstack([task_groups[gk][0] for gk in mm_keys])  # (M_mm, P)
            k_flat: list[int] = []
            m_flat: list[int] = []
            grp_flat: list[int] = []
            grp_slices: list[tuple[int, int]] = []
            cur = 0
            for gi, gk in enumerate(mm_keys):
                _, kl, ml = task_groups[gk]
                cnt_g = len(kl)
                k_flat.extend(kl)
                m_flat.extend(ml)
                grp_flat.extend([gi] * cnt_g)
                grp_slices.append((cur, cur + cnt_g))
                cur += cnt_g
            Y_mm = np.ascontiguousarray(
                Y_tensor[np.asarray(k_flat, dtype=np.int64), :, np.asarray(m_flat, dtype=np.int64)],
                dtype=np.float64,
            )
            d_hat_mm, y_hat_mm, grp_ok_mm, grp_handled_mm = _batch_linear_multimask_oof(
                obs_mm,
                Y_mm,
                np.asarray(grp_flat, dtype=np.int64),
                D_arr,
                W_arr,
                folds_global,
                L_global,
                r_grid,
            )
            for gi, gk in enumerate(mm_keys):
                if not bool(grp_handled_mm[gi]):
                    continue
                handled_keys.add(gk)
                obs_b, k_list, m_list = task_groups[gk]
                if not bool(grp_ok_mm[gi]):
                    for k_i, m_i in zip(k_list, m_list):
                        km_fail_reason[(k_i, m_i)] = "insufficient_fold_support"
                    continue
                s0, s1 = grp_slices[gi]
                _finalize_group_second_stage(obs_b, k_list, m_list, d_hat_mm[gi], Y_mm[s0:s1], y_hat_mm[s0:s1], basis_eff="linear")

    # Execute batched BLAS-DGEMM GCV-Ridge cross-fitting for large groups & any fallback groups
    for g_key, (obs_b, k_list, m_list) in task_groups.items():
        if g_key in handled_keys:
            continue
        _, is_loo, df_cap_v, b_eff = g_key
        ks_arr = np.asarray(k_list, dtype=np.int64)
        ms_arr = np.asarray(m_list, dtype=np.int64)
        folds_k = folds_loo if is_loo else folds_global
        L_k = P if is_loo else L_global

        d_hat, fold_svds, ok_folds = _get_oof_d_and_svds(obs_b, folds_k, L_k, b_eff, df_cap_v)
        if not ok_folds or d_hat is None:
            for k_i, m_i in zip(k_list, m_list):
                km_fail_reason[(k_i, m_i)] = "insufficient_fold_support"
            continue

        # Gather all B features in this group: Y_grp shape (B, P)
        Y_grp = np.ascontiguousarray(Y_tensor[ks_arr, :, ms_arr], dtype=np.float64)
        B_grp = Y_grp.shape[0]
        Y_hat_grp = np.empty((B_grp, P), dtype=np.float64)
        if p_w_global == 0:
            obs_idx_g = np.flatnonzero(obs_b)
            Y_hat_grp[:, obs_idx_g] = np.mean(Y_grp[:, obs_idx_g], axis=1, keepdims=True)
        else:
            for ell, svd_f in fold_svds.items():
                val_idx = np.flatnonzero(obs_b & (folds_k == ell))
                tr_idx = np.flatnonzero(obs_b & (folds_k != ell))
                df_max_f = (
                    max(1.0, min(float(tr_idx.size - 2), float(df_cap_v)))
                    if df_cap_v is not None
                    else float(tr_idx.size - 1)
                )
                Y_hat_grp[:, val_idx] = _gcv_ridge_predict_batch(
                    svd_f, Y_grp[:, tr_idx], r_grid, df_max=df_max_f
                )

        _finalize_group_second_stage(obs_b, k_list, m_list, d_hat, Y_grp, Y_hat_grp, basis_eff=b_eff)

    # Apply untestable reasons in deterministic (k, m) order matching scalar path
    if km_fail_reason:
        for (k_i, _), reason in sorted(km_fail_reason.items()):
            if not untestable_reason[k_i]:
                untestable_reason[k_i] = reason

    # Vectorized M x M CR2 covariance, working covariance, & optional matrix_eb_cr2 moderation
    all_mod_ok = np.all(testable_km, axis=1)
    eta_raw = np.full(K, np.nan, dtype=np.float64)
    ok_idx = np.flatnonzero(all_mod_ok)
    n_ok = int(ok_idx.size)

    eb_apply = False
    if eb_l == "matrix_eb" and n_ok >= 2:
        eb_apply = True
    elif eb_l == "auto" and P < 30 and n_ok >= 10:
        eb_apply = True

    if n_ok > 0:
        Phi_ok = phi_cr2[ok_idx]  # (n_ok, P, M)
        Sig_ok = np.einsum("kpm,kpn->kmn", Phi_ok, Phi_ok)
        Sig_ok = 0.5 * (Sig_ok + np.swapaxes(Sig_ok, -1, -2))
        sigma_cr2[ok_idx] = Sig_ok
        eta_raw[ok_idx] = np.min(df_bm[ok_idx], axis=1)

        # PSD working residual covariance Om_k (needed for matrix_eb_cr2 & heterogeneous BM df)
        sh_ok = shared_all_mask[ok_idx]
        E_sh_ok = np.where(sh_ok[:, :, None], np.nan_to_num(resid_e[ok_idx], nan=0.0), 0.0)
        denom_sh = np.maximum(n_shared_k[ok_idx] - 2, 1).astype(np.float64)
        Om_ok = np.einsum("kpm,kpn->kmn", E_sh_ok, E_sh_ok) / denom_sh[:, None, None]
        Om_ok = 0.5 * (Om_ok + np.swapaxes(Om_ok, -1, -2))
        omega_work_all[ok_idx] = Om_ok

        if eb_apply:
            U_ok = np.where(
                obs_mask[ok_idx],
                np.nan_to_num(D_tilde[ok_idx], nan=0.0) / J_denom[ok_idx, None, :],
                0.0,
            )
            G_u_ok = np.einsum("kpm,kpn->kmn", U_ok, U_ok)
            Vm_ok = G_u_ok * Om_ok
            Vm_ok = 0.5 * (Vm_ok + np.swapaxes(Vm_ok, -1, -2))
            ev_m, V_e = np.linalg.eigh(Vm_ok)
            tr_m = np.sum(np.maximum(ev_m, 0.0), axis=1)
            pos_tr = tr_m > 0.0
            if np.any(pos_tr):
                ev_c = np.maximum(ev_m[pos_tr], 1e-10 * tr_m[pos_tr, None])
                Vm_p = np.einsum("kij,kj,klj->kil", V_e[pos_tr], ev_c, V_e[pos_tr])
                Vm_ok[pos_tr] = 0.5 * (Vm_p + np.swapaxes(Vm_p, -1, -2))
            sigma_model[ok_idx] = Vm_ok

    if eb_apply:
        eb_res = matrix_eb_cr2(
            sigma_cr2,
            sigma_model,
            eta_raw,
            cluster_scores=phi_cr2,
            eb_mask=all_mod_ok,
            n_clusters=P,
            allow_downward=False,
        )
        sigma_post = np.asarray(eb_res["V_post"], dtype=np.float64)
        df_post = np.asarray(eb_res["eta_post"], dtype=np.float64)
    else:
        sigma_post = sigma_cr2.copy()
        df_post = eta_raw.copy()

    # Vectorized Omnibus HTZ, per-modality marginal, IUT concordance, and signed discordance tests
    testable = np.zeros(K, dtype=bool)
    se_cr2 = np.full((K, M), np.nan, dtype=np.float64)
    se_post = np.full((K, M), np.nan, dtype=np.float64)
    cross_corr = np.full((K, M, M), np.nan, dtype=np.float64)
    t_mod = np.full((K, M), np.nan, dtype=np.float64)
    p_mod = np.full((K, M), np.nan, dtype=np.float64)
    p_mod_pos = np.full((K, M), np.nan, dtype=np.float64)
    p_mod_neg = np.full((K, M), np.nan, dtype=np.float64)

    wald_omni = np.full(K, np.nan, dtype=np.float64)
    f_omni = np.full(K, np.nan, dtype=np.float64)
    df2_omni = np.full(K, np.nan, dtype=np.float64)
    p_omni = np.full(K, np.nan, dtype=np.float64)

    delta_conc = np.full(K, np.nan, dtype=np.float64)
    se_conc = np.full(K, np.nan, dtype=np.float64)
    t_conc = np.full(K, np.nan, dtype=np.float64)
    df_conc = np.full(K, np.nan, dtype=np.float64)
    p_conc = np.full(K, np.nan, dtype=np.float64)
    p_iut_pos = np.full(K, np.nan, dtype=np.float64)
    p_iut_neg = np.full(K, np.nan, dtype=np.float64)
    p_iut = np.full(K, np.nan, dtype=np.float64)
    conc_dir = np.zeros(K, dtype=np.int8)

    delta_disc = np.full(K, np.nan, dtype=np.float64)
    se_disc = np.full(K, np.nan, dtype=np.float64)
    t_disc = np.full(K, np.nan, dtype=np.float64)
    df_disc = np.full(K, np.nan, dtype=np.float64)
    p_disc = np.full(K, np.nan, dtype=np.float64)

    scores_conc = np.zeros((P, K), dtype=np.float64)
    scores_disc = np.zeros((P, K), dtype=np.float64)

    if n_ok > 0:
        Sig_p_ok = 0.5 * (sigma_post[ok_idx] + np.swapaxes(sigma_post[ok_idx], -1, -2))
        fin_sig = np.all(np.isfinite(Sig_p_ok), axis=(1, 2))
        ev_ok = np.full((n_ok, M), np.nan, dtype=np.float64)
        if np.any(fin_sig):
            ev_ok[fin_sig], _ = np.linalg.eigh(Sig_p_ok[fin_sig])
        tr_ok = np.sum(np.maximum(np.nan_to_num(ev_ok, nan=0.0), 0.0), axis=1)
        sig_valid = fin_sig & (tr_ok > 0.0) & (ev_ok[:, 0] > 1e-10 * tr_ok)
        eta_ok = df_post[ok_idx]
        df_valid = np.isfinite(eta_ok) & (eta_ok > float(M - 1))

        for pos_i in np.flatnonzero(~sig_valid):
            k_i = int(ok_idx[pos_i])
            if not untestable_reason[k_i]:
                untestable_reason[k_i] = "singular_covariance"
        for pos_i in np.flatnonzero(sig_valid & (~df_valid)):
            k_i = int(ok_idx[pos_i])
            if not untestable_reason[k_i]:
                untestable_reason[k_i] = "insufficient_df_for_omnibus"

        t_pos = np.flatnonzero(sig_valid & df_valid)
        t_idx = ok_idx[t_pos]
        if t_idx.size > 0:
            testable[t_idx] = True
            Sig_t = Sig_p_ok[t_pos]  # (K_t, M, M)
            Sig_cr2_t = sigma_cr2[t_idx]
            eta_t = df_post[t_idx]  # (K_t,)
            th_t = theta[t_idx]  # (K_t, M)

            diag_cr2 = np.maximum(np.diagonal(Sig_cr2_t, axis1=1, axis2=2), 0.0)
            diag_post = np.maximum(np.diagonal(Sig_t, axis1=1, axis2=2), 0.0)
            se_cr2_t = np.sqrt(diag_cr2)
            se_post_t = np.sqrt(diag_post)
            se_cr2[t_idx] = se_cr2_t
            se_post[t_idx] = se_post_t
            cc_t = np.clip(Sig_t / (se_post_t[:, :, None] * se_post_t[:, None, :]), -1.0, 1.0)
            diag_m = np.arange(M, dtype=np.int64)
            cc_t[:, diag_m, diag_m] = 1.0
            cross_corr[t_idx] = cc_t

            # 1. Vectorized per-modality marginal tests
            df_m_eff = np.maximum(df_bm[t_idx], eta_t[:, None]) if eb_apply else df_bm[t_idx]
            for m in range(M):
                gm = float(gamma_vec[m])
                se_m_samp = se_post_t[:, m]
                se_m_tot = np.hypot(se_m_samp, gm)
                th_m = th_t[:, m]
                with np.errstate(divide="ignore", invalid="ignore"):
                    tm = np.where(se_m_tot > 0.0, th_m / se_m_tot, 0.0)
                t_mod[t_idx, m] = tm
                if gm > 0.0:
                    pm_two = _scale_propagated_p(th_m, se_m_samp, df_m_eff[:, m], gamma_scale=gm)
                else:
                    pm_two = _student_two_sided_p(tm, df_m_eff[:, m])
                p_mod[t_idx, m] = pm_two
                half_p = 0.5 * pm_two
                p_mod_pos[t_idx, m] = np.where(th_m > 0.0, half_p, np.where(th_m < 0.0, 1.0 - half_p, 0.5))
                p_mod_neg[t_idx, m] = np.where(th_m > 0.0, 1.0 - half_p, np.where(th_m < 0.0, half_p, 0.5))

            # 2. Vectorized joint M-df Omnibus Cross-Modal HTZ / Wald CR2 test
            Sig_omni = Sig_t + np.diag(gamma_vec * gamma_vec)[None, :, :]
            Sig_omni = 0.5 * (Sig_omni + np.swapaxes(Sig_omni, -1, -2))
            ev_o, Uv_o = np.linalg.eigh(Sig_omni)
            proj_o = np.einsum("kji,kj->ki", Uv_o, th_t)
            Q_t = np.sum((proj_o * proj_o) / ev_o, axis=1)
            df2_t = eta_t - float(M) + 1.0
            F_t = (df2_t / (float(M) * eta_t)) * Q_t
            wald_omni[t_idx] = Q_t
            f_omni[t_idx] = F_t
            df2_omni[t_idx] = df2_t
            p_omni[t_idx] = np.clip(np.asarray(f_sf(F_t, float(M), df2_t), dtype=np.float64), 0.0, 1.0)

            # 3 & 4. Batched contrast Bell-McCaffrey df (O(1) on shared supports, batched rank-2 on heterogeneous)
            act_conc = [m for m in range(M) if abs(float(c_conc[m])) > 0.0]
            act_disc = [m for m in range(M) if abs(float(c_disc[m])) > 0.0]
            obs_t = obs_mask[t_idx]  # (K_t, P, M)

            def _shared_support_mask(act_m: list[int]) -> np.ndarray:
                if len(act_m) <= 1:
                    return np.ones(t_idx.size, dtype=bool)
                ref_m = obs_t[:, :, act_m[0]]
                sh = np.ones(t_idx.size, dtype=bool)
                for m_i in act_m[1:]:
                    sh &= np.all(obs_t[:, :, m_i] == ref_m, axis=1)
                return sh

            sh_conc = _shared_support_mask(act_conc)
            sh_disc = _shared_support_mask(act_disc)
            df_c_raw = np.empty(t_idx.size, dtype=np.float64)
            df_d_raw = np.empty(t_idx.size, dtype=np.float64)
            if np.any(sh_conc):
                df_c_raw[sh_conc] = df_bm[t_idx[sh_conc], act_conc[0]] if act_conc else 1.0
            if np.any(sh_disc):
                df_d_raw[sh_disc] = df_bm[t_idx[sh_disc], act_disc[0]] if act_disc else 1.0

            need_het = (~sh_conc) | (~sh_disc)
            if np.any(need_het):
                het_pos = np.flatnonzero(need_het)
                het_k = t_idx[het_pos]
                df_het_c, df_het_d = _bell_mccaffrey_df_contrasts_batch(
                    (c_conc, c_disc),
                    obs_mask[het_k],
                    D_tilde[het_k],
                    J_denom[het_k],
                    h_leverage[het_k],
                    df_bm[het_k],
                    omega_work_all[het_k],
                )
                mc_h = ~sh_conc[het_pos]
                md_h = ~sh_disc[het_pos]
                if np.any(mc_h):
                    df_c_raw[het_pos[mc_h]] = df_het_c[mc_h]
                if np.any(md_h):
                    df_d_raw[het_pos[md_h]] = df_het_d[md_h]

            # 3. Weighted-Average Co-Regulation Contrast + IUT Directional Concordance
            dc_t = th_t @ c_conc
            v_conc_samp = np.maximum(np.einsum("i,kij,j->k", c_conc, Sig_t, c_conc), 0.0)
            se_conc_samp = np.sqrt(v_conc_samp)
            se_conc_tot = np.hypot(se_conc_samp, gamma_conc)
            df_c_eff = np.maximum(df_c_raw, eta_t) if eb_apply else df_c_raw
            with np.errstate(divide="ignore", invalid="ignore"):
                tc_t = np.where(se_conc_tot > 0.0, dc_t / se_conc_tot, 0.0)
            delta_conc[t_idx] = dc_t
            se_conc[t_idx] = se_conc_tot
            df_conc[t_idx] = df_c_eff
            t_conc[t_idx] = tc_t
            if gamma_conc > 0.0:
                p_conc[t_idx] = _scale_propagated_p(dc_t, se_conc_samp, df_c_eff, gamma_scale=gamma_conc)
            else:
                p_conc[t_idx] = _student_two_sided_p(tc_t, df_c_eff)
            scores_conc[:, t_idx] = np.einsum("pkm,m->pk", scores_mod[:, t_idx, :], c_conc)

            # IUT strict same-direction concordance across all M modalities
            pp_max = np.max(p_mod_pos[t_idx], axis=1)
            pn_max = np.max(p_mod_neg[t_idx], axis=1)
            p_iut_pos[t_idx] = pp_max
            p_iut_neg[t_idx] = pn_max
            p_iut[t_idx] = np.minimum(1.0, 2.0 * np.minimum(pp_max, pn_max))
            conc_dir[t_idx] = np.where(pp_max < pn_max, 1, np.where(pn_max < pp_max, -1, 0)).astype(np.int8)

            # 4. Signed Cross-Modal Discordance Contrast c_disc = (-1, +1) on (pri_idx, sec_idx)
            dd_t = th_t @ c_disc
            v_disc_samp = np.maximum(np.einsum("i,kij,j->k", c_disc, Sig_t, c_disc), 0.0)
            se_disc_samp = np.sqrt(v_disc_samp)
            se_disc_tot = np.hypot(se_disc_samp, gamma_disc)
            df_d_eff = np.maximum(df_d_raw, eta_t) if eb_apply else df_d_raw
            with np.errstate(divide="ignore", invalid="ignore"):
                td_t = np.where(se_disc_tot > 0.0, dd_t / se_disc_tot, 0.0)
            delta_disc[t_idx] = dd_t
            se_disc[t_idx] = se_disc_tot
            df_disc[t_idx] = df_d_eff
            t_disc[t_idx] = td_t
            if gamma_disc > 0.0:
                p_disc[t_idx] = _scale_propagated_p(dd_t, se_disc_samp, df_d_eff, gamma_scale=gamma_disc)
            else:
                p_disc[t_idx] = _student_two_sided_p(td_t, df_d_eff)
            scores_disc[:, t_idx] = np.einsum("pkm,m->pk", scores_mod[:, t_idx, :], c_disc)

    # BH multiplicity adjustment across modules
    q_omni = bh_adjust(p_omni)
    q_conc = bh_adjust(p_conc)
    q_iut = bh_adjust(p_iut)
    q_disc = bh_adjust(p_disc)
    q_mod = np.full((K, M), np.nan, dtype=np.float64)
    for m in range(M):
        q_mod[:, m] = bh_adjust(p_mod[:, m])

    # Build unified DonorEvidence tensors (SoA P x K) & optional wild sign-flip/SPA companions
    n_obs_ev = (
        np.sum(n_obs_bundle, axis=1).astype(np.int64)
        if n_obs_bundle is not None
        else np.ones(P, dtype=np.int64)
    )
    scores_conc_ev = np.where(testable[None, :], scores_conc, np.nan)
    scores_disc_ev = np.where(testable[None, :], scores_disc, np.nan)

    ev_conc = DonorEvidence(
        donor_ids=don_ids,
        orth_scores=scores_conc_ev,
        feature_ids=mod_ids,
        n_obs=n_obs_ev,
        design_type="cr2",
        modality="multiomic_concordant",
        metadata={
            "modality_names": mod_names,
            "concordance_weights": c_conc.tolist(),
            "basis": basis_l,
            "n_folds": L_global,
        },
    )
    ev_disc = DonorEvidence(
        donor_ids=don_ids,
        orth_scores=scores_disc_ev,
        feature_ids=mod_ids,
        n_obs=n_obs_ev,
        design_type="cr2",
        modality="multiomic_discordant",
        metadata={
            "modality_names": mod_names,
            "discordance_pair": (mod_names[pri_idx], mod_names[sec_idx]),
            "basis": basis_l,
            "n_folds": L_global,
        },
    )
    ev_mods: dict[str, DonorEvidence] = {}
    for m, m_name in enumerate(mod_names):
        n_obs_m = n_obs_bundle[:, m] if n_obs_bundle is not None else np.ones(P, dtype=np.int64)
        s_m_ev = np.where(testable_km[None, :, m], scores_mod[:, :, m], np.nan)
        ev_mods[m_name] = DonorEvidence(
            donor_ids=don_ids,
            orth_scores=s_m_ev,
            feature_ids=mod_ids,
            n_obs=n_obs_m,
            design_type="cr2",
            modality=m_name,
            metadata={"basis": basis_l, "n_folds": L_global},
        )

    p_conc_exact = np.full(K, np.nan, dtype=np.float64)
    p_conc_spa = np.full(K, np.nan, dtype=np.float64)
    p_disc_exact = np.full(K, np.nan, dtype=np.float64)
    p_disc_spa = np.full(K, np.nan, dtype=np.float64)
    if compute_wild_signflip and np.any(testable):
        sf_c = exact_signflip_cr2(ev_conc, max_flips=max_flips, seed=seed)
        sp_c = spa_signflip_cr2(ev_conc)
        p_conc_exact = np.asarray(sf_c["p_exact"], dtype=np.float64)
        p_conc_spa = np.asarray(sp_c["p_spa"], dtype=np.float64)

        sf_d = exact_signflip_cr2(ev_disc, max_flips=max_flips, seed=seed)
        sp_d = spa_signflip_cr2(ev_disc)
        p_disc_exact = np.asarray(sf_d["p_exact"], dtype=np.float64)
        p_disc_spa = np.asarray(sp_d["p_spa"], dtype=np.float64)

    # Strict mutually exclusive biological state classification (Spec 06.2.3)
    state = np.full(K, "untestable", dtype="<U34")
    if np.any(testable):
        th_p = theta[:, pri_idx]
        th_s = theta[:, sec_idx]
        qp = q_mod[:, pri_idx]
        qs = q_mod[:, sec_idx]
        sig_p = testable & np.isfinite(qp) & (qp <= alpha_f)
        sig_s = testable & np.isfinite(qs) & (qs <= alpha_f)
        sig_d = testable & np.isfinite(q_disc) & (q_disc <= alpha_f)
        sig_c = testable & np.isfinite(q_conc) & (q_conc <= alpha_f)
        sig_iut = testable & np.isfinite(q_iut) & (q_iut <= alpha_f)
        prod_ps = th_p * th_s
        abs_p = np.abs(th_p)
        abs_s = np.abs(th_s)

        state[testable] = "unchanged"

        # Discordant branch (highest precedence when q_disc <= alpha)
        opp_branch = sig_d & (prod_ps < 0.0) & (
            (sig_p & sig_s)
            | ((~sig_p) & (~sig_s))
            | (sig_p & (~sig_s) & (abs_s >= 0.5 * abs_p))
            | ((~sig_p) & sig_s & (abs_p >= 0.5 * abs_s))
        )
        rem_d = sig_d & (~opp_branch)
        state[opp_branch] = "opposite_regulation"
        state[rem_d & (abs_s < abs_p)] = "translational_buffered"
        state[rem_d & (abs_s >= abs_p)] = "post_transcriptionally_amplified"

        # Non-discordant branch (q_disc > alpha)
        no_d = testable & (~sig_d)
        conc_branch = (
            no_d
            & (prod_ps > 0.0)
            & (
                (sig_c & ((np.maximum(qp, qs) <= 2.0 * alpha_f) | sig_iut))
                | (sig_p & sig_s)
            )
        )
        state[conc_branch] = "concordant"
        rem_nd = no_d & (~conc_branch)
        state[rem_nd & sig_p & sig_s & (prod_ps < 0.0)] = "opposite_regulation"
        state[rem_nd & sig_p & (~sig_s)] = "primary_only"
        state[rem_nd & (~sig_p) & sig_s] = "secondary_only"

    state_counts = {st: int(np.sum(state == st)) for st in _CROSSMODAL_DML_STATES}
    is_dir_conc = testable & np.isfinite(q_iut) & (q_iut <= alpha_f)
    is_disc = testable & np.isfinite(q_disc) & (q_disc <= alpha_f)

    # Optional RV_CR2* epistemic robustness certificates
    rv_conc: np.ndarray | None = None
    rv_disc: np.ndarray | None = None
    rv_mod: np.ndarray | None = None
    if compute_rv_cr2:
        rv_conc = np.full(K, np.nan, dtype=np.float64)
        rv_disc = np.full(K, np.nan, dtype=np.float64)
        rv_mod = np.full((K, M), np.nan, dtype=np.float64)
        for k in range(K):
            if not testable[k]:
                continue
            rv_conc[k] = _compute_contrast_rv_cr2(
                c_conc, D_tilde[k], Y_tilde[k], obs_mask[k], scores_conc[:, k],
                alpha=alpha_f, gamma_c=gamma_conc,
            )
            rv_disc[k] = _compute_contrast_rv_cr2(
                c_disc, D_tilde[k], Y_tilde[k], obs_mask[k], scores_disc[:, k],
                alpha=alpha_f, gamma_c=gamma_disc,
            )
            for m in range(M):
                cm = np.zeros(M, dtype=np.float64)
                cm[m] = 1.0
                rv_mod[k, m] = _compute_contrast_rv_cr2(
                    cm, D_tilde[k], Y_tilde[k], obs_mask[k], scores_mod[:, k, m],
                    alpha=alpha_f, gamma_c=float(gamma_vec[m]),
                )

    return {
        "module_ids": mod_ids,
        "donor_ids": don_ids,
        "modality_names": mod_names,
        "provenance": prov_map,
        "n_modules": K,
        "n_donors": P,
        "n_modalities": M,
        "n_folds": L_global,
        "n_folds_module": n_folds_module,
        "fold_ids": folds_global,
        "basis": basis_l,
        "basis_module": tuple(basis_module),
        "eb_mode": eb_l,
        "eb_applied": eb_apply,
        "alpha": alpha_f,
        "concordance_weights": c_conc,
        "discordance_pair": (mod_names[pri_idx], mod_names[sec_idx]),
        "gamma_scale": gamma_vec,
        "gamma_concordant": gamma_conc,
        "gamma_discordant": gamma_disc,
        "testable": testable,
        "testable_modality": testable_km,
        "n_obs_donor_modality": n_obs_km,
        "n_shared_donors": n_shared_k,
        "overlap_ratio": overlap_ratio,
        "max_leverage": max_lev_km,
        "overlap_violation": overlap_violation,
        "untestable_reason": tuple(untestable_reason),
        "theta": theta,
        "se_cr2": se_cr2,
        "se_post": se_post,
        "sigma_cr2": sigma_cr2,
        "sigma_post": sigma_post,
        "cross_modal_corr": cross_corr,
        "df_bm": df_bm,
        "df_post": df_post,
        "t_modality": t_mod,
        "p_modality": p_mod,
        "q_modality": q_mod,
        "p_modality_pos": p_mod_pos,
        "p_modality_neg": p_mod_neg,
        "h_leverage": h_leverage,
        "phi_cr2": phi_cr2,
        "D_tilde": D_tilde,
        "Y_tilde": Y_tilde,
        "J_denom": J_denom,
        "wald_omnibus": wald_omni,
        "f_omnibus": f_omni,
        "df1_omnibus": M,
        "df2_omnibus": df2_omni,
        "p_omnibus": p_omni,
        "q_omnibus": q_omni,
        "delta_concordant": delta_conc,
        "se_concordant": se_conc,
        "t_concordant": t_conc,
        "df_concordant": df_conc,
        "p_concordant": p_conc,
        "q_concordant": q_conc,
        "p_concordant_exact": p_conc_exact,
        "p_concordant_spa": p_conc_spa,
        "p_iut_pos": p_iut_pos,
        "p_iut_neg": p_iut_neg,
        "p_iut": p_iut,
        "q_iut": q_iut,
        "concordant_direction": conc_dir,
        "is_directionally_concordant": is_dir_conc,
        "delta_discordant": delta_disc,
        "se_discordant": se_disc,
        "t_discordant": t_disc,
        "df_discordant": df_disc,
        "p_discordant": p_disc,
        "q_discordant": q_disc,
        "p_discordant_exact": p_disc_exact,
        "p_discordant_spa": p_disc_spa,
        "is_discordant": is_disc,
        "state": state,
        "state_counts": state_counts,
        "rv_cr2_concordant": rv_conc,
        "rv_cr2_discordant": rv_disc,
        "rv_cr2_modality": rv_mod,
        "evidence_concordant": ev_conc,
        "evidence_discordant": ev_disc,
        "evidence_modalities": ev_mods,
    }


def generate_module_receipt(
    result: Mapping[str, Any],
    module: int | str = 0,
    *,
    contrast: str = "concordant",
    compute_rv_cr2: bool = False,
    max_flips: int = 131072,
    seed: int = 0,
    alpha: float | None = None,
    backend: str = "auto",
) -> FeatureMathReceipt:
    """Emit a Layer 2 ``FeatureMathReceipt`` for a multi-omic DML-CR2 module discovery.

    Parameters
    ----------
    result : mapping
        Output dictionary from ``run_crossmodal_dml_cr2``.
    module : int or str, default 0
        Module index or module ID inside ``result["module_ids"]``.
    contrast : {"concordant", "discordant"} or modality name, default "concordant"
        Which cross-modal or single-modality contrast ledger to audit.
    compute_rv_cr2 : bool, default False
        If True and ``rv_cr2`` was not already precomputed in ``result``, computes the
        exact ``RV_CR2*`` omitted-confounder breakdown bound on demand.
    max_flips, seed, alpha, backend
        Passed directly to ``quickmaffs.receipts.generate_feature_receipt``.

    Returns
    -------
    FeatureMathReceipt
        Verifiable via ``quickmaffs.receipts.verify_receipt_replay(receipt)``.
    """
    mod_ids = result["module_ids"]
    mod_names = result["modality_names"]
    K = int(result["n_modules"])
    alpha_use = float(result["alpha"]) if alpha is None else float(alpha)

    if isinstance(module, (int, np.integer)) and not isinstance(module, (bool, np.bool_)):
        k = int(module)
        if k < 0:
            k += K
        if k < 0 or k >= K:
            raise IndexError(f"Module index {int(module)} out of bounds for K={K}.")
    elif isinstance(module, str):
        try:
            k = list(mod_ids).index(module)
        except ValueError as exc:
            raise KeyError(f"Module {module!r} not found in result['module_ids'].") from exc
    else:
        raise TypeError(f"module must be int or str, got {type(module).__name__}.")

    alpha_match = abs(alpha_use - float(result["alpha"])) <= 1e-12

    if contrast == "concordant":
        ev = result["evidence_concordant"]
        eff = float(result["delta_concordant"][k])
        se = float(result["se_concordant"][k])
        stat = float(result["t_concordant"][k])
        df = float(result["df_concordant"][k])
        p_param = float(result["p_concordant"][k])
        q_val = float(result["q_concordant"][k])
        rv_arr = result.get("rv_cr2_concordant")
        rv_val = float(rv_arr[k]) if (rv_arr is not None and alpha_match) else None
        if rv_val is None and (compute_rv_cr2 or rv_arr is not None) and bool(result["testable"][k]):
            obs_k = np.isfinite(result["D_tilde"][k])
            rv_val = _compute_contrast_rv_cr2(
                result["concordance_weights"],
                result["D_tilde"][k],
                result["Y_tilde"][k],
                obs_k,
                ev.scores_soa[:, k],
                alpha=alpha_use,
                gamma_c=float(result["gamma_concordant"]),
            )
    elif contrast == "discordant":
        ev = result["evidence_discordant"]
        eff = float(result["delta_discordant"][k])
        se = float(result["se_discordant"][k])
        stat = float(result["t_discordant"][k])
        df = float(result["df_discordant"][k])
        p_param = float(result["p_discordant"][k])
        q_val = float(result["q_discordant"][k])
        rv_arr = result.get("rv_cr2_discordant")
        rv_val = float(rv_arr[k]) if (rv_arr is not None and alpha_match) else None
        if rv_val is None and (compute_rv_cr2 or rv_arr is not None) and bool(result["testable"][k]):
            M = int(result["n_modalities"])
            pri_nm, sec_nm = result["discordance_pair"]
            c_d = np.zeros(M, dtype=np.float64)
            c_d[list(mod_names).index(pri_nm)] = -1.0
            c_d[list(mod_names).index(sec_nm)] = 1.0
            obs_k = np.isfinite(result["D_tilde"][k])
            rv_val = _compute_contrast_rv_cr2(
                c_d,
                result["D_tilde"][k],
                result["Y_tilde"][k],
                obs_k,
                ev.scores_soa[:, k],
                alpha=alpha_use,
                gamma_c=float(result["gamma_discordant"]),
            )
    elif contrast in mod_names:
        m = list(mod_names).index(contrast)
        ev = result["evidence_modalities"][contrast]
        eff = float(result["theta"][k, m])
        se = float(math.hypot(float(result["se_post"][k, m]), float(result["gamma_scale"][m])))
        stat = float(result["t_modality"][k, m])
        df = float(max(result["df_bm"][k, m], result["df_post"][k]) if result["eb_applied"] else result["df_bm"][k, m])
        p_param = float(result["p_modality"][k, m])
        q_val = float(result["q_modality"][k, m])
        rv_arr = result.get("rv_cr2_modality")
        rv_val = float(rv_arr[k, m]) if (rv_arr is not None and alpha_match) else None
        if rv_val is None and (compute_rv_cr2 or rv_arr is not None) and bool(result["testable"][k]):
            M = int(result["n_modalities"])
            cm = np.zeros(M, dtype=np.float64)
            cm[m] = 1.0
            obs_k = np.isfinite(result["D_tilde"][k])
            rv_val = _compute_contrast_rv_cr2(
                cm,
                result["D_tilde"][k],
                result["Y_tilde"][k],
                obs_k,
                ev.scores_soa[:, k],
                alpha=alpha_use,
                gamma_c=float(result["gamma_scale"][m]),
            )
    else:
        raise ValueError(
            f"contrast must be 'concordant', 'discordant', or a modality in {mod_names}; got {contrast!r}."
        )

    return generate_feature_receipt(
        ev,
        feature=k,
        effect=eff,
        se=se,
        stat=stat,
        df=df,
        p_param=p_param,
        q_val=q_val,
        rv_cr2=rv_val,
        max_flips=max_flips,
        seed=seed,
        alpha=alpha_use,
        n_tests=K,
        backend=backend,
    )


__all__ = [
    "aggregate_external_modules",
    "combine_modalities",
    "generate_module_receipt",
    "mechanistic_decomposition",
    "run_crossmodal_dml_cr2",
]
