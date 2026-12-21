"""Anytime-Valid Sequential e-CR2 Inference & Post-Clustering Count-Thinning CR2.

Provides two core finite-sample validity layers with zero SciPy dependency:

  1. **Sequential Donor/Biobank Accrual (``e_cr2_sequential``, ``e_process_update``,
     ``e_bh_adjust``):**
     - Exact scale-invariant mixture-t likelihood-ratio e-values (Pérez-Ortiz,
       Lardy, de Heide, & Grünwald 2024; JZS Cauchy / Gaussian / multi-scale
       mixtures) evaluated overflow-safely from ``log(|t|)`` with exact finite
       tail limit ``(1 + sig^2)^(nu / 2)`` as ``|t| -> inf`` for every finite
       ``nu > 0``, exact smooth half-line ``tan``-transformed Gauss-Legendre
       quadrature for Cauchy priors (matching both ``E_{H_0}[E] == 1`` and the
       exact Cauchy density ratio pointwise to ``< 1e-8``), and exact Gaussian
       limit reserved strictly for ``df == inf``.
     - Sequential product e-processes (``e_process_update``) across disjoint
       donor accrual batches ``B_1, B_2, ...`` forming an exact nonnegative
       test martingale ``M_g^{(k)} = prod_{b=1}^k E_{g, b}`` (with absorbing
       zero-wealth convention so ``0 * inf == 0`` never produces ``NaN``).
     - Exact Wang & Ramdas (2022) ``e_bh_adjust`` with overflow-safe
       ``(m / rank) / E`` ordering and exact threshold semantics.

  2. **Post-Clustering scRNA-seq Marker Inference (``thin_counts``,
     ``count_thin_split_cr2``):**
     - Exact Poisson Binomial count thinning and Negative-Binomial
       Beta-Binomial count splitting (Neufeld et al. 2023) with exact log-Gamma
       ratio sampling for arbitrarily small Beta shapes (zero silent clamping),
       strict integer dtype validation, canonical CSR coalescing, and
       within-donor / pooled MoM dispersion estimation.
     - Eliminates post-clustering double-dipping by learning cell clusters
       strictly on ``Y_train`` and running donor-clustered QuickMAFFS CR2
       (``fit_singlecell_cr2`` or dense ``run_de``) strictly on ``Y_test``.

Zero SciPy dependency throughout.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from ._identifiers import _validate_bool_mask
from .pipeline import run_de
from .plugins.singlecell import _SimpleCSR, _as_genes_by_cells_csr, _is_sparse_like, fit_singlecell_cr2

_SQRT_PI: float = math.sqrt(math.pi)
_DEFAULT_CAUCHY_SCALE: float = 1.0 / math.sqrt(2.0)  # Standard JZS r = sqrt(2)/2
_MAX_EXACT_FLOAT64_INT: int = 1 << 53
_MAX_INT64: int = (1 << 63) - 1


# =============================================================================
# Validation Helpers
# =============================================================================


def _validate_alpha(alpha: object) -> float:
    if isinstance(alpha, (bool, np.bool_, str, bytes)):
        raise ValueError(f"alpha must be a float strictly in (0, 1), got {alpha!r}.")
    try:
        af = float(alpha)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"alpha must be a float strictly in (0, 1), got {alpha!r}.") from exc
    if not math.isfinite(af) or not (0.0 < af < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1), got {af!r}.")
    return af


def _validate_positive_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    ival = int(value)
    if ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ival}.")
    return ival


# =============================================================================
# Part 1: Sequential Donor/Biobank Accrual (e_cr2_sequential, e_process, e_bh)
# =============================================================================


def e_bh_adjust(
    e_values: np.ndarray,
    alpha: float = 0.05,
    *,
    testable: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact Wang & Ramdas (2022) e-BH procedure for arbitrary dependence.

    Given non-negative e-values ``E_1, ..., E_G`` (with ``NaN`` marking untestable
    hypotheses and ``+inf`` allowed as infinite evidence), sorts testable e-values
    in descending order ``E_{(1)} >= ... >= E_{(m)}`` and computes exact,
    overflow-safe monotone e-BH q-values:
        ``q_{(k)} = min(1, min_{j >= k} (m / j) / E_{(j)})``
    and rejects exactly ``q <= alpha`` (equivalently ``E_{(k)} >= m / (alpha * k)``).
    """
    if np.ma.is_masked(e_values):
        raise ValueError("e_values contains masked entries.")
    e_arr = np.asarray(e_values, dtype=np.float64)
    alpha_f = _validate_alpha(alpha)

    shape = e_arr.shape
    e_flat = e_arr.ravel()
    not_nan = ~np.isnan(e_flat)
    if np.any(not_nan & (e_flat < 0.0)):
        raise ValueError("e_values must be non-negative (>= 0.0) or NaN.")

    active = not_nan.copy()
    if testable is not None:
        if np.ma.is_masked(testable):
            raise ValueError("testable contains masked entries.")
        raw_t = np.asarray(testable)
        if raw_t.shape != shape:
            raise ValueError(f"testable shape {raw_t.shape} must match e_values shape {shape}.")
        active &= _validate_bool_mask(raw_t, "testable", e_flat.size)

    m = int(np.sum(active))
    q_out = np.full(e_flat.size, np.nan, dtype=np.float64)
    rej_out = np.zeros(e_flat.size, dtype=bool)
    if m == 0:
        return {
            "e_qvalues": q_out.reshape(shape),
            "rejected": rej_out.reshape(shape),
            "n_rejected": 0,
            "n_testable": 0,
            "alpha": alpha_f,
            "threshold_e": math.inf,
        }

    e_act = e_flat[active]
    order = np.argsort(-e_act, kind="mergesort")
    e_desc = e_act[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)

    # Overflow-safe order: (m / ranks) / E_{(j)} preserves finite q = 1e-308 when E = 1e308!
    m_over_rank = float(m) / ranks
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        raw_q = np.where(
            np.isposinf(e_desc),
            0.0,
            np.where(e_desc > 0.0, m_over_rank / e_desc, 1.0),
        )
    q_desc = np.minimum.accumulate(raw_q[::-1])[::-1]
    q_desc = np.clip(q_desc, 0.0, 1.0)

    # Exact rejection semantics directly from q_desc (zero tolerance relaxation, zero mutation)
    rej_desc = q_desc <= alpha_f
    k_star = int(np.sum(rej_desc))

    q_act = np.empty(m, dtype=np.float64)
    r_act = np.empty(m, dtype=bool)
    q_act[order] = q_desc
    r_act[order] = rej_desc

    q_out[active] = q_act
    rej_out[active] = r_act

    return {
        "e_qvalues": q_out.reshape(shape),
        "rejected": rej_out.reshape(shape),
        "n_rejected": int(k_star),
        "n_testable": int(m),
        "alpha": alpha_f,
        "threshold_e": (float(m) / (alpha_f * float(k_star))) if k_star > 0 else math.inf,
    }


def _log_e_gauss_t(
    abs_t: np.ndarray,
    nu: np.ndarray,
    sig2: np.ndarray,
) -> np.ndarray:
    """Exact overflow-safe log E_Gauss(t; nu, sig2) evaluated from |t| (never overflows t^2!).

    For finite ``nu > 0``:
        ``log E = -0.5 * log1p(sig2) + 0.5 * (nu + 1) * log1p(ratio)``
    where
        ``ratio = sig2 / (1 + nu * (1 + sig2) / t^2)``.
    As ``|t| -> inf``, ``ratio -> sig2``, yielding the exact bounded finite-df limit
    ``log E = 0.5 * nu * log1p(sig2)`` (never spurious ``+inf``!).
    The Gaussian formula ``-0.5*log1p(sig2) + 0.5*(sig2/(1+sig2))*t^2`` is reserved
    strictly for exact ``df == inf``.
    """
    at_b, nu_b, s2_b = np.broadcast_arrays(
        np.asarray(abs_t, dtype=np.float64),
        np.asarray(nu, dtype=np.float64),
        np.asarray(sig2, dtype=np.float64),
    )
    out = np.empty_like(at_b, dtype=np.float64)
    is_zero_s = s2_b <= 0.0
    is_inf_nu = np.isposinf(nu_b)
    is_inf_t = np.isposinf(at_b)
    is_zero_t = at_b == 0.0

    out[is_zero_s] = 0.0

    # Exact t == 0 -> -0.5 * log1p(sig2) for every nu in (0, inf]
    zt_mask = (~is_zero_s) & is_zero_t
    if np.any(zt_mask):
        out[zt_mask] = -0.5 * np.log1p(s2_b[zt_mask])

    # Exact df == inf (normal z-statistic)
    g_mask = (~is_zero_s) & (~is_zero_t) & is_inf_nu
    if np.any(g_mask):
        at_g = at_b[g_mask]
        s2_g = s2_b[g_mask]
        inf_g = np.isposinf(at_g)
        res_g = np.empty_like(at_g)
        res_g[inf_g] = np.inf
        if np.any(~inf_g):
            at_gf = at_g[~inf_g]
            s2_gf = s2_g[~inf_g]
            with np.errstate(over="ignore"):
                t2_gf = at_gf * at_gf
            res_g[~inf_g] = -0.5 * np.log1p(s2_gf) + 0.5 * (s2_gf / (1.0 + s2_gf)) * t2_gf
        out[g_mask] = res_g

    # Finite df > 0, |t| == inf -> exact bounded limit (nu / 2) * log1p(sig2)
    fin_inf_t = (~is_zero_s) & (~is_inf_nu) & is_inf_t
    if np.any(fin_inf_t):
        out[fin_inf_t] = 0.5 * nu_b[fin_inf_t] * np.log1p(s2_b[fin_inf_t])

    # Finite df > 0, finite |t| > 0 -> log-space ratio (completely overflow-proof for |t| up to 1e308!)
    f_mask = (~is_zero_s) & (~is_zero_t) & (~is_inf_nu) & (~is_inf_t)
    if np.any(f_mask):
        at_f = at_b[f_mask]
        nu_f = nu_b[f_mask]
        s2_f = s2_b[f_mask]
        # log(nu * (1 + sig2) / t^2) = log(nu) + log1p(sig2) - 2 * log(|t|)
        log_k = np.log(nu_f) + np.log1p(s2_f) - 2.0 * np.log(at_f)
        # ratio = sig2 / (1 + exp(log_k)) computed overflow-safely
        ratio = np.empty_like(at_f)
        hi_k = log_k > 36.0   # exp(log_k) > 4e15 -> ratio ~ sig2 * exp(-log_k)
        lo_k = log_k < -36.0  # exp(log_k) < 2e-16 -> ratio ~ sig2
        mid_k = (~hi_k) & (~lo_k)
        if np.any(hi_k):
            ratio[hi_k] = s2_f[hi_k] * np.exp(-np.minimum(log_k[hi_k], 745.0))
        if np.any(lo_k):
            ratio[lo_k] = s2_f[lo_k]
        if np.any(mid_k):
            ratio[mid_k] = s2_f[mid_k] / (1.0 + np.exp(log_k[mid_k]))
        out[f_mask] = -0.5 * np.log1p(s2_f) + 0.5 * (nu_f + 1.0) * np.log1p(ratio)

    return out


def _cauchy_halfline_quadrature(n_quad: int) -> tuple[np.ndarray, np.ndarray]:
    """Smooth half-line tan-transformed Gauss-Legendre quadrature for Cauchy(0, 1) scale mixture.

    Evaluates ``(2 / sqrt(pi)) * int_0^inf exp(-x^2) h(1 / (2 x^2)) dx`` via
    ``x = tan((pi / 2) * u), u in (0, 1)`` — completely smooth (no kink at ``x = 0``),
    achieving both exact ``sum(w) == 1.0`` (hence ``E_{H_0}[E] == 1.0`` to machine precision)
    and ``< 1e-8`` pointwise accuracy for the true Cauchy integral even at ``t = 0``.
    """
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_quad)
    u = 0.5 * (1.0 + gl_x)
    du = 0.5 * gl_w
    ang = (0.5 * math.pi) * u
    x = np.tan(ang)
    cos_a = np.cos(ang)
    dx_du = (0.5 * math.pi) / (cos_a * cos_a)
    # Keep nodes with non-underflowing exp(-x^2)
    keep = x < 26.0
    xk = x[keep]
    log_w = math.log(2.0 / _SQRT_PI) - (xk * xk) + np.log(dx_du[keep]) + np.log(du[keep])
    lmax = float(np.max(log_w))
    wk = np.exp(log_w - lmax)
    wk = wk / float(np.sum(wk))
    inv_2x2 = 1.0 / (2.0 * xk * xk)
    return inv_2x2, wk


def e_cr2_sequential(
    t_stat: np.ndarray,
    df: float | np.ndarray,
    *,
    n_eff: float | np.ndarray | None = None,
    prior: str = "cauchy",
    prior_scale: float | np.ndarray = _DEFAULT_CAUCHY_SCALE,
    n_quad: int = 48,
    alpha: float = 0.05,
    testable: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact mixture-t likelihood-ratio e-values for clustered CR2 t-statistics.

    Evaluates:
        ``E_{g, P} = integral [ f_{t_nu}(T_{g, P}; delta * sqrt(n_eff)) / f_{t_nu}(T_{g, P}; 0) ] dPi(delta)``
    where ``delta ~ N(0, tau^2)`` yields the exact closed-form density ratio of
    ``sqrt(1 + n_eff * tau^2) * T_nu`` to ``T_nu``, and ``delta ~ Cauchy(0, r)`` uses
    exact smooth half-line ``tan``-transformed Gauss-Legendre quadrature over
    ``tau^2 = r^2 / (2 x^2)``.

    Under the exact Student-t_nu null pivot ``T ~ t_nu(0)``, ``E_{H_0}[E] == 1.0`` holds
    to machine precision for every ``df > 0``, ``prior_scale > 0``, and ``n_eff > 0``.
    Under sequential accrual of an exact scale-invariant t-test filtration (fixed
    ``prior_scale``, growing ``n_eff``), this forms an exact test martingale
    (Pérez-Ortiz et al. 2024). Note: when upstream CR2 t-statistics come from
    unreplicated/degenerate designs, ensure upstream variance is valid before converting.
    """
    if np.ma.is_masked(t_stat):
        raise ValueError("t_stat contains masked entries.")
    t_arr = np.asarray(t_stat, dtype=np.float64)
    shape = t_arr.shape
    alpha_f = _validate_alpha(alpha)

    if prior not in ("cauchy", "gaussian", "mixture"):
        raise ValueError(f"prior must be 'cauchy', 'gaussian', or 'mixture', got {prior!r}.")

    df_arr = np.broadcast_to(np.asarray(df, dtype=np.float64), shape)
    if n_eff is None:
        neff_arr = np.where(np.isposinf(df_arr), 1.0, df_arr + 1.0)
    else:
        neff_arr = np.broadcast_to(np.asarray(n_eff, dtype=np.float64), shape)

    t_flat = t_arr.ravel()
    df_flat = df_arr.ravel()
    neff_flat = neff_arr.ravel()

    active = (~np.isnan(t_flat)) & (~np.isnan(df_flat)) & (df_flat > 0.0) & np.isfinite(neff_flat) & (neff_flat > 0.0)
    if testable is not None:
        raw_t = np.asarray(testable)
        if raw_t.shape != shape:
            raise ValueError(f"testable shape {raw_t.shape} must match t_stat shape {shape}.")
        active &= _validate_bool_mask(raw_t, "testable", t_flat.size)

    if prior == "mixture":
        ps_arr = np.asarray(prior_scale, dtype=np.float64).reshape(-1)
        if ps_arr.size == 0 or not np.all(np.isfinite(ps_arr)) or np.any(ps_arr <= 0.0):
            raise ValueError("For prior='mixture', prior_scale must be a non-empty array of positive finite SDs.")
        scales_sq = ps_arr * ps_arr
        weights_q = np.full(ps_arr.size, 1.0 / float(ps_arr.size), dtype=np.float64)
    else:
        if isinstance(prior_scale, (bool, np.bool_, str, bytes)) or np.ndim(prior_scale) != 0:
            raise ValueError(f"prior_scale must be a positive finite scalar for prior={prior!r}, got {prior_scale!r}.")
        ps_f = float(prior_scale)  # type: ignore[arg-type]
        if not math.isfinite(ps_f) or ps_f <= 0.0:
            raise ValueError(f"prior_scale must be positive finite, got {ps_f!r}.")
        if prior == "gaussian":
            scales_sq = np.array([ps_f * ps_f], dtype=np.float64)
            weights_q = np.array([1.0], dtype=np.float64)
        else:
            nq = _validate_positive_int(n_quad, "n_quad", minimum=8)
            inv_2x2, weights_q = _cauchy_halfline_quadrature(nq)
            scales_sq = (ps_f * ps_f) * inv_2x2

    log_e_out = np.full(t_flat.size, np.nan, dtype=np.float64)
    e_out = np.full(t_flat.size, np.nan, dtype=np.float64)
    p_any_out = np.full(t_flat.size, np.nan, dtype=np.float64)

    if np.any(active):
        abs_t_act = np.abs(t_flat[active])
        df_act = df_flat[active]
        neff_act = neff_flat[active]

        if scales_sq.size == 1:
            log_e_act = _log_e_gauss_t(abs_t_act, df_act, neff_act * float(scales_sq[0]))
        else:
            sig2_mat = neff_act[:, None] * scales_sq[None, :]
            log_e_q = _log_e_gauss_t(abs_t_act[:, None], df_act[:, None], sig2_mat)
            log_w = np.log(weights_q)[None, :]
            terms = log_e_q + log_w
            inf_row = np.any(np.isposinf(terms), axis=1)
            log_e_act = np.empty(abs_t_act.size, dtype=np.float64)
            log_e_act[inf_row] = np.inf
            if np.any(~inf_row):
                t_fin = terms[~inf_row]
                m_row = np.max(t_fin, axis=1, keepdims=True)
                log_e_act[~inf_row] = m_row[:, 0] + np.log(np.sum(np.exp(t_fin - m_row), axis=1))

        e_act = np.where(log_e_act > 709.0, np.inf, np.exp(np.minimum(log_e_act, 709.0)))
        p_any_act = np.where(log_e_act <= 0.0, 1.0, np.exp(-np.minimum(log_e_act, 745.0)))

        log_e_out[active] = log_e_act
        e_out[active] = e_act
        p_any_out[active] = p_any_act

    e_shaped = e_out.reshape(shape)
    ebh = e_bh_adjust(e_shaped, alpha=alpha_f)

    return {
        "e_values": e_shaped,
        "log_e_values": log_e_out.reshape(shape),
        "p_anytime": p_any_out.reshape(shape),
        "e_qvalues": ebh["e_qvalues"],
        "rejected": ebh["rejected"],
        "n_rejected": ebh["n_rejected"],
        "alpha": alpha_f,
        "prior": prior,
        "prior_scale": prior_scale,
    }


def e_process_update(
    e_batch: np.ndarray | None = None,
    prev_state: dict[str, Any] | None = None,
    *,
    log_e_batch: np.ndarray | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Update an exact sequential product e-process across disjoint donor accrual batches.

    Maintains the exact nonnegative test martingale ``M_g^{(k)} = prod_{b=1}^k E_{g, b}``
    in log-space with an **absorbing zero-wealth convention** (``0 * inf == 0``, i.e.
    once ``log_e_process == -inf`` it stays ``-inf`` rather than turning into ``NaN`` and
    shrinking the e-BH hypothesis family size).

    Notes
    -----
    - ``e_process`` (current martingale value) is passed to ``e_bh_adjust`` for anytime-valid
      FDR control at any stopping time ``tau`` (provided any missing ``NaN`` batch indicators
      are predictable / not outcome-dependent).
    - ``e_max`` (running maximum) is used solely for individual Ville anytime p-values
      ``p_anytime = min(1, 1 / e_max)`` and is NOT passed to ``e_bh_adjust``.
    """
    alpha_f = _validate_alpha(alpha)
    if (e_batch is None) == (log_e_batch is None):
        raise ValueError("Provide exactly one of e_batch or log_e_batch.")

    if log_e_batch is not None:
        lb = np.asarray(log_e_batch, dtype=np.float64)
        obs_b = ~np.isnan(lb)
    else:
        eb = np.asarray(e_batch, dtype=np.float64)
        if np.any((~np.isnan(eb)) & (eb < 0.0)):
            raise ValueError("e_batch must be non-negative (>= 0.0) or NaN.")
        obs_b = ~np.isnan(eb)
        lb = np.full_like(eb, np.nan, dtype=np.float64)
        with np.errstate(divide="ignore"):
            lb[obs_b] = np.where(eb[obs_b] == 0.0, -np.inf, np.log(np.where(eb[obs_b] > 0.0, eb[obs_b], 1.0)))

    shape = lb.shape
    if prev_state is None:
        log_proc = lb.copy()
        log_max = lb.copy()
        seen = obs_b.astype(np.int64)
        step = 1
    else:
        prev_lp = np.asarray(prev_state["log_e_process"], dtype=np.float64)
        prev_lm = np.asarray(prev_state["log_e_max"], dtype=np.float64)
        prev_seen = np.asarray(prev_state["n_batches_seen"], dtype=np.int64)
        if prev_lp.shape != shape:
            raise ValueError(f"Batch shape {shape} does not match previous e-process shape {prev_lp.shape}.")
        prev_ok = prev_seen > 0
        both_or_either = prev_ok | obs_b
        add_prev = np.where(prev_ok, prev_lp, 0.0)
        add_cur = np.where(obs_b, lb, 0.0)
        # Absorbing zero wealth: if either factor is 0 (-inf), product is 0 (-inf), never NaN (-inf + inf)!
        zero_hit = (prev_ok & np.isneginf(add_prev)) | (obs_b & np.isneginf(add_cur))
        with np.errstate(invalid="ignore"):
            summed = np.where(zero_hit, -np.inf, add_prev + add_cur)
        log_proc = np.where(both_or_either, summed, np.nan)
        prev_m_val = np.where(prev_ok, prev_lm, -np.inf)
        log_max = np.where(
            both_or_either,
            np.maximum(prev_m_val, np.where(both_or_either, log_proc, -np.inf)),
            np.nan,
        )
        seen = prev_seen + obs_b.astype(np.int64)
        step = int(prev_state.get("step", 1)) + 1

    valid = seen > 0
    e_proc = np.full(shape, np.nan, dtype=np.float64)
    e_max = np.full(shape, np.nan, dtype=np.float64)
    p_any = np.full(shape, np.nan, dtype=np.float64)
    if np.any(valid):
        lp_v = log_proc[valid]
        lm_v = log_max[valid]
        e_proc[valid] = np.where(
            np.isneginf(lp_v), 0.0, np.where(lp_v > 709.0, np.inf, np.exp(np.clip(lp_v, -745.0, 709.0)))
        )
        e_max[valid] = np.where(
            np.isneginf(lm_v), 0.0, np.where(lm_v > 709.0, np.inf, np.exp(np.clip(lm_v, -745.0, 709.0)))
        )
        p_any[valid] = np.where(lm_v <= 0.0, 1.0, np.exp(-np.minimum(lm_v, 745.0)))

    ebh = e_bh_adjust(e_proc, alpha=alpha_f)
    return {
        "e_process": e_proc,
        "log_e_process": log_proc,
        "e_max": e_max,
        "log_e_max": log_max,
        "p_anytime": p_any,
        "e_qvalues": ebh["e_qvalues"],
        "rejected": ebh["rejected"],
        "n_rejected": ebh["n_rejected"],
        "n_batches_seen": seen,
        "step": step,
        "alpha": alpha_f,
    }


# =============================================================================
# Part 2: Post-Clustering NB / Poisson Count Thinning + CR2 (count_thin_split_cr2)
# =============================================================================


def _coalesce_csr(csr: Any) -> _SimpleCSR:
    """Return a canonical CSR copy with sorted, duplicate-free column indices per row."""
    G, N = csr.shape
    indptr = np.asarray(csr.indptr, dtype=np.int64)
    indices = np.asarray(csr.indices, dtype=np.int64)
    data = np.asarray(csr.data)

    new_indptr = np.zeros(G + 1, dtype=np.int64)
    idx_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []

    for g in range(G):
        s0, s1 = int(indptr[g]), int(indptr[g + 1])
        if s0 == s1:
            new_indptr[g + 1] = new_indptr[g]
            continue
        cg = indices[s0:s1]
        vg = data[s0:s1]
        # Fast path: strictly increasing column indices (already canonical)
        if cg.size == 1 or bool(np.all(cg[1:] > cg[:-1])):
            idx_chunks.append(cg.astype(np.int32, copy=True))
            val_chunks.append(vg.copy())
            new_indptr[g + 1] = new_indptr[g] + cg.size
        else:
            order = np.argsort(cg, kind="mergesort")
            cs = cg[order]
            vs = vg[order]
            uniq_c, first_idx = np.unique(cs, return_index=True)
            summed_v = np.add.reduceat(vs, first_idx)
            idx_chunks.append(uniq_c.astype(np.int32, copy=False))
            val_chunks.append(summed_v)
            new_indptr[g + 1] = new_indptr[g] + uniq_c.size

    if idx_chunks:
        out_idx = np.concatenate(idx_chunks)
        out_val = np.concatenate(val_chunks)
    else:
        out_idx = np.empty(0, dtype=np.int32)
        out_val = np.empty(0, dtype=data.dtype)
    return _SimpleCSR(out_val, out_idx, new_indptr, (G, N))


def _validate_nonneg_integers(arr: np.ndarray, name: str = "counts") -> np.ndarray:
    """Strictly validate non-negative integer counts in their original dtype, returning int64."""
    raw = np.asarray(arr)
    if np.ma.is_masked(raw):
        raise ValueError(f"{name} contains masked entries.")
    if np.issubdtype(raw.dtype, np.bool_):
        raise ValueError(f"{name} must contain integer counts, not booleans.")
    if np.issubdtype(raw.dtype, np.unsignedinteger):
        if raw.size > 0 and int(np.max(raw)) > _MAX_INT64:
            raise ValueError(f"{name} contains unsigned integer exceeding int64 max ({_MAX_INT64}).")
        return raw.astype(np.int64, copy=False)
    if np.issubdtype(raw.dtype, np.signedinteger):
        if raw.size > 0 and int(np.min(raw)) < 0:
            raise ValueError(f"{name} must be non-negative.")
        return raw.astype(np.int64, copy=False)
    if np.issubdtype(raw.dtype, np.floating):
        if not np.all(np.isfinite(raw)) or np.any(raw < 0.0):
            raise ValueError(f"{name} must contain only finite non-negative entries.")
        if raw.size > 0 and float(np.max(raw)) > float(_MAX_EXACT_FLOAT64_INT):
            raise ValueError(
                f"{name} float entries exceed exact float64 integer limit 2^53 ({_MAX_EXACT_FLOAT64_INT})."
            )
        if np.any(raw != np.floor(raw)):
            raise ValueError(f"Count thinning requires exact integer-valued {name}.")
        return raw.astype(np.int64)
    raise ValueError(f"Unsupported dtype {raw.dtype} for {name}.")


def _sample_beta_exact(a: float, b: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """Exact Beta(a, b) sampler accurate for arbitrarily small a, b > 0 without clamping.

    Uses ``rng.beta(a, b)`` when ``min(a, b) >= 1e-3``, and the exact log-Gamma-ratio
    identity ``log Gamma(a) = log Gamma(a + 1) + log(U) / a`` -> ``expit(log X - log Y)``
    whenever ``min(a, b) < 1e-3``, preserving exact mean ``a / (a + b)`` and exact law
    even at extreme dispersions ``phi > 1e3``.
    """
    if min(a, b) >= 1e-3:
        return rng.beta(a, b, size=size)
    # Exact log Gamma(a, 1): if a < 1, Gamma(a) = Gamma(a + 1) * U^(1/a)
    u1 = np.maximum(rng.random(size=size), 1e-300)
    u2 = np.maximum(rng.random(size=size), 1e-300)
    log_x = (np.log(rng.gamma(a + 1.0, 1.0, size=size)) + np.log(u1) / a) if a < 1.0 else np.log(rng.gamma(a, 1.0, size=size))
    log_y = (np.log(rng.gamma(b + 1.0, 1.0, size=size)) + np.log(u2) / b) if b < 1.0 else np.log(rng.gamma(b, 1.0, size=size))
    diff = log_y - log_x
    # P = X / (X + Y) = 1 / (1 + exp(log_y - log_x))
    out = np.empty(size, dtype=np.float64)
    hi = diff > 36.0
    lo = diff < -36.0
    mid = (~hi) & (~lo)
    out[hi] = np.exp(-np.minimum(diff[hi], 745.0))
    out[lo] = 1.0 - np.exp(np.maximum(diff[lo], -745.0))
    out[mid] = 1.0 / (1.0 + np.exp(diff[mid]))
    return np.clip(out, 0.0, 1.0)


def _estimate_within_donor_nb_dispersion(
    counts: Any,
    donors: np.ndarray | None = None,
    *,
    is_sparse: bool = False,
) -> tuple[np.ndarray, str]:
    """Cluster-blind within-donor method-of-moments NB dispersion estimator phi_g >= 0.

    Falls back to pooled-cell MoM dispersion if every donor has < 2 cells (never silently
    returns all-zero Poisson dispersion on singleton-donor inputs!).
    """
    G, N = counts.shape
    if G == 0 or N < 2:
        return np.zeros(G, dtype=np.float64), "unidentifiable"

    if donors is None:
        d_inv = np.zeros(N, dtype=np.int64)
        n_d = 1
        disp_mode = "pooled_mom"
    else:
        d_arr = np.asarray(donors)
        if d_arr.ndim != 1 or d_arr.shape[0] != N:
            raise ValueError(f"clusters/donors length {d_arr.shape} must match N={N} cells.")
        _, d_inv = np.unique(d_arr, return_inverse=True)
        n_d = int(np.max(d_inv)) + 1
        cnt_check = np.bincount(d_inv, minlength=n_d)
        if not np.any(cnt_check >= 2):
            # All donors are singletons -> fall back to pooled MoM across all N >= 2 cells
            d_inv = np.zeros(N, dtype=np.int64)
            n_d = 1
            disp_mode = "pooled_mom_singleton_fallback"
        else:
            disp_mode = "within_donor_mom"

    if not is_sparse:
        Y = np.asarray(counts, dtype=np.float64)
        lib = np.sum(Y, axis=0)
        mean_lib = float(np.mean(lib[lib > 0.0])) if np.any(lib > 0.0) else 1.0
        sf = np.where(lib > 0.0, lib / max(mean_lib, 1e-12), 1.0)
        num = np.zeros(G, dtype=np.float64)
        den = np.zeros(G, dtype=np.float64)
        for d in range(n_d):
            m = d_inv == d
            md = int(np.sum(m))
            if md < 2:
                continue
            Yd = Y[:, m]
            sfd = sf[m]
            sf_sum = float(np.sum(sfd))
            if sf_sum <= 0.0:
                continue
            rate = np.sum(Yd, axis=1) / sf_sum
            mu = rate[:, None] * sfd[None, :]
            bessel = float(md) / float(md - 1)
            num += bessel * np.sum((Yd - mu) ** 2, axis=1) - np.sum(mu, axis=1)
            den += np.sum(mu * mu, axis=1)
        phi = np.where(den > 1e-12, np.maximum(num / np.maximum(den, 1e-12), 0.0), 0.0)
        return phi, disp_mode

    # Canonical sparse CSR path (already coalesced by caller)
    indptr = np.asarray(counts.indptr, dtype=np.int64)
    indices = np.asarray(counts.indices, dtype=np.int64)
    data = np.asarray(counts.data, dtype=np.float64)

    lib = np.zeros(N, dtype=np.float64)
    np.add.at(lib, indices, data)
    mean_lib = float(np.mean(lib[lib > 0.0])) if np.any(lib > 0.0) else 1.0
    sf = np.where(lib > 0.0, lib / max(mean_lib, 1e-12), 1.0)

    sf_sum_d = np.bincount(d_inv, weights=sf, minlength=n_d).astype(np.float64)
    sf_sq_d = np.bincount(d_inv, weights=sf * sf, minlength=n_d).astype(np.float64)
    cnt_d = np.bincount(d_inv, minlength=n_d).astype(np.int64)
    bessel_d = np.where(cnt_d >= 2, cnt_d / np.maximum(cnt_d - 1.0, 1.0), 0.0)
    valid_d = (cnt_d >= 2) & (sf_sum_d > 0.0)

    phi = np.zeros(G, dtype=np.float64)
    for g in range(G):
        s0, s1 = int(indptr[g]), int(indptr[g + 1])
        if s0 == s1:
            continue
        cols_g = indices[s0:s1]
        vals_g = data[s0:s1]
        dg = d_inv[cols_g]
        sum_y = np.bincount(dg, weights=vals_g, minlength=n_d)
        sum_y2 = np.bincount(dg, weights=vals_g * vals_g, minlength=n_d)
        sum_ysf = np.bincount(dg, weights=vals_g * sf[cols_g], minlength=n_d)
        rate = np.where(valid_d, sum_y / np.maximum(sf_sum_d, 1e-12), 0.0)
        sse = np.maximum(sum_y2 - 2.0 * rate * sum_ysf + (rate * rate) * sf_sq_d, 0.0)
        sum_mu = rate * sf_sum_d
        sum_mu2 = (rate * rate) * sf_sq_d
        num_g = float(np.sum(np.where(valid_d, bessel_d * sse - sum_mu, 0.0)))
        den_g = float(np.sum(np.where(valid_d, sum_mu2, 0.0)))
        if den_g > 1e-12 and num_g > 0.0:
            phi[g] = num_g / den_g
    return phi, disp_mode


def thin_counts(
    counts: Any,
    *,
    epsilon: float = 0.5,
    dispersion: float | np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    model: str = "nb",
    seed: int = 0,
) -> dict[str, Any]:
    """Exact Poisson Binomial or Negative-Binomial Beta-Binomial count thinning (zero SciPy).

    Splits an integer count matrix ``Y`` of shape ``(G, N)`` (dense ``np.ndarray`` or
    sparse CSR, coalescing noncanonical duplicate CSR entries automatically) into
    ``Y_train + Y_test == Y``:
      - ``model="poisson"`` (or known ``phi_g == 0``):
        ``Y_train ~ Binomial(Y, epsilon)``, ``Y_test = Y - Y_train``.
      - ``model="nb"`` (Neufeld et al. 2023 Beta-Binomial Count Splitting):
        ``Y_train | Y ~ BetaBinomial(Y, epsilon / phi_g, (1 - epsilon) / phi_g)``,
        ``Y_test = Y - Y_train``. Exact independence holds under the true NB dispersion
        ``phi_g``; when ``dispersion=None``, uses plug-in cluster-blind MoM dispersion
        and reports ``dispersion_mode``.
    """
    if isinstance(epsilon, (bool, np.bool_, str, bytes)):
        raise ValueError(f"epsilon must be a float strictly in (0, 1), got {epsilon!r}.")
    eps = float(epsilon)
    if not math.isfinite(eps) or not (0.0 < eps < 1.0):
        raise ValueError(f"epsilon must be strictly in (0, 1), got {eps!r}.")
    if model not in ("nb", "poisson"):
        raise ValueError(f"model must be 'nb' or 'poisson', got {model!r}.")
    seed_i = _validate_positive_int(seed, "seed", minimum=0)

    is_sparse = _is_sparse_like(counts)
    preserve_int = False
    if is_sparse:
        csr_raw = _as_genes_by_cells_csr(counts)
        csr = _coalesce_csr(csr_raw)
        G, N = csr.shape
        y_int_all = _validate_nonneg_integers(csr.data, "counts")
        preserve_int = np.issubdtype(np.asarray(csr_raw.data).dtype, np.integer)
    else:
        raw_dense = np.asarray(counts)
        if raw_dense.ndim != 2:
            raise ValueError(f"counts must be a 2D (G, N) matrix, got shape {raw_dense.shape}.")
        G, N = raw_dense.shape
        Y_int = _validate_nonneg_integers(raw_dense, "counts")
        preserve_int = np.issubdtype(raw_dense.dtype, np.integer)

    if model == "poisson":
        phi_vec = np.zeros(G, dtype=np.float64)
        disp_mode = "poisson"
    elif dispersion is not None:
        d_arr = np.asarray(dispersion, dtype=np.float64)
        if d_arr.ndim == 0:
            phi_vec = np.full(G, float(d_arr), dtype=np.float64)
        elif d_arr.reshape(-1).shape == (G,):
            phi_vec = d_arr.reshape(-1).copy()
        else:
            raise ValueError(f"dispersion must be scalar or length G={G}, got shape {d_arr.shape}.")
        if not np.all(np.isfinite(phi_vec)) or np.any(phi_vec < 0.0):
            raise ValueError("dispersion must be finite and >= 0.")
        disp_mode = "supplied"
    else:
        src_for_disp = csr if is_sparse else Y_int
        phi_vec, disp_mode = _estimate_within_donor_nb_dispersion(
            src_for_disp, donors=clusters, is_sparse=is_sparse
        )

    rng = np.random.default_rng(seed_i)

    def _draw_beta_binom(y_vals: np.ndarray, phi_g: float) -> np.ndarray:
        if phi_g == 0.0:
            return rng.binomial(y_vals, eps)
        r_g = 1.0 / phi_g
        a_g = eps * r_g
        b_g = (1.0 - eps) * r_g
        if not (math.isfinite(a_g) and math.isfinite(b_g)):
            return rng.binomial(y_vals, eps)
        probs = _sample_beta_exact(a_g, b_g, y_vals.size, rng)
        return rng.binomial(y_vals, probs)

    out_dtype = np.int64 if preserve_int else np.float64

    if is_sparse:
        indptr = np.asarray(csr.indptr, dtype=np.int64)
        indices = np.asarray(csr.indices, dtype=np.int32)
        y1_data = np.zeros_like(y_int_all, dtype=np.int64)
        for g in range(G):
            s0, s1 = int(indptr[g]), int(indptr[g + 1])
            if s0 == s1:
                continue
            yg = y_int_all[s0:s1]
            pos = yg > 0
            if np.any(pos):
                y1_data[s0:s1][pos] = _draw_beta_binom(yg[pos], float(phi_vec[g]))
        y2_data = y_int_all - y1_data

        def _build_csr_from_masked(vals_int: np.ndarray) -> _SimpleCSR:
            keep = vals_int > 0
            new_indptr = np.zeros(G + 1, dtype=np.int64)
            for g in range(G):
                s0, s1 = int(indptr[g]), int(indptr[g + 1])
                new_indptr[g + 1] = new_indptr[g] + int(np.sum(keep[s0:s1]))
            return _SimpleCSR(
                vals_int[keep].astype(out_dtype),
                indices[keep].copy(),
                new_indptr,
                (G, N),
            )

        Y1_out: Any = _build_csr_from_masked(y1_data)
        Y2_out: Any = _build_csr_from_masked(y2_data)
    else:
        Y1_int = np.zeros_like(Y_int, dtype=np.int64)
        for g in range(G):
            row = Y_int[g]
            nz = row > 0
            if np.any(nz):
                Y1_int[g, nz] = _draw_beta_binom(row[nz], float(phi_vec[g]))
        Y2_int = Y_int - Y1_int
        Y1_out = Y1_int.astype(out_dtype, copy=False)
        Y2_out = Y2_int.astype(out_dtype, copy=False)

    return {
        "Y_train": Y1_out,
        "Y_test": Y2_out,
        "dispersion": phi_vec,
        "dispersion_mode": disp_mode,
        "epsilon": eps,
        "model": model,
    }


def _col_sums(mat: Any, is_sparse: bool) -> np.ndarray:
    _, N = mat.shape
    if not is_sparse:
        return np.sum(np.asarray(mat, dtype=np.float64), axis=0)
    csr = _as_genes_by_cells_csr(mat)
    totals = np.zeros(N, dtype=np.float64)
    np.add.at(totals, np.asarray(csr.indices, dtype=np.int64), np.asarray(csr.data, dtype=np.float64))
    return totals


def _subset_cols(mat: Any, col_mask: np.ndarray, is_sparse: bool) -> Any:
    if not is_sparse:
        return np.asarray(mat, dtype=np.float64)[:, col_mask]
    csr = _as_genes_by_cells_csr(mat)
    G, N = csr.shape
    col_map = np.full(N, -1, dtype=np.int32)
    kept = np.flatnonzero(col_mask)
    col_map[kept] = np.arange(kept.size, dtype=np.int32)
    indptr = np.asarray(csr.indptr, dtype=np.int64)
    indices = np.asarray(csr.indices, dtype=np.int64)
    data = np.asarray(csr.data, dtype=np.float64)

    mapped = col_map[indices]
    keep_nz = mapped >= 0
    new_indptr = np.zeros(G + 1, dtype=np.int64)
    for g in range(G):
        s0, s1 = int(indptr[g]), int(indptr[g + 1])
        new_indptr[g + 1] = new_indptr[g] + int(np.sum(keep_nz[s0:s1]))
    return _SimpleCSR(
        data[keep_nz].copy(),
        mapped[keep_nz].astype(np.int32),
        new_indptr,
        (G, int(kept.size)),
    )


def count_thin_split_cr2(
    counts: Any,
    donors: np.ndarray,
    *,
    cluster_fn: Callable[[Any], np.ndarray] | None = None,
    labels: np.ndarray | None = None,
    Y_test: Any | None = None,
    pre_split: bool = False,
    epsilon: float = 0.5,
    dispersion: float | np.ndarray | None = None,
    model: str = "nb",
    target_cluster: Any | None = None,
    contrast_pair: tuple[Any, Any] | None = None,
    backend: str = "singlecell",
    eb_mode: str = "upward_safe",
    gamma_scale: float = 0.0,
    alpha: float = 0.05,
    seed: int = 0,
    **fit_kwargs: Any,
) -> dict[str, Any]:
    """Post-Clustering Count-Thinning Donor-Clustered QuickMAFFS CR2 Inference.

    Eliminates single-cell post-clustering double-dipping by splitting ``counts`` into
    independent ``(Y_train, Y_test)`` via Poisson/Negative-Binomial count thinning,
    learning cluster assignments strictly on ``Y_train``, and running donor-clustered
    QuickMAFFS CR2 strictly on ``Y_test``.
    """
    alpha_f = _validate_alpha(alpha)
    if not isinstance(pre_split, (bool, np.bool_)):
        raise TypeError(f"pre_split must be a bool, got {type(pre_split).__name__}.")
    pre_split_b = bool(pre_split)
    if backend not in ("singlecell", "dense"):
        raise ValueError(f"backend must be 'singlecell' or 'dense', got {backend!r}.")
    if target_cluster is not None and contrast_pair is not None:
        raise ValueError("Specify at most one of target_cluster or contrast_pair.")

    donors_arr = np.asarray(donors)
    if donors_arr.ndim != 1 or donors_arr.size < 2:
        raise ValueError("donors must be a 1D array of length N >= 2.")
    N = donors_arr.size

    thin_info: dict[str, Any] | None = None
    if cluster_fn is not None:
        if labels is not None or Y_test is not None:
            raise ValueError("Pass either cluster_fn OR pre-split (labels, Y_test), not both.")
        thin_info = thin_counts(
            counts,
            epsilon=epsilon,
            dispersion=dispersion,
            clusters=donors_arr,
            model=model,
            seed=seed,
        )
        labels_arr = np.asarray(cluster_fn(thin_info["Y_train"]))
        Y_test_use = thin_info["Y_test"]
    else:
        if labels is None:
            raise ValueError(
                "Provide cluster_fn(Y_train) -> labels, or pre-split labels with Y_test / pre_split=True."
            )
        if Y_test is None and not pre_split_b:
            raise ValueError(
                "Double-dipping guard: passing pre-computed labels without Y_test or pre_split=True "
                "is forbidden. Pass cluster_fn(Y_train) -> labels, or explicitly supply the "
                "independent Y_test matrix (or pre_split=True if counts is already Y_test)."
            )
        labels_arr = np.asarray(labels)
        Y_test_use = Y_test if Y_test is not None else counts

    if labels_arr.ndim != 1 or labels_arr.shape[0] != N:
        raise ValueError(f"cluster labels must be 1D of length N={N}, got shape {labels_arr.shape}.")

    is_sparse_test = _is_sparse_like(Y_test_use)
    G_out = int(Y_test_use.shape[0])
    if Y_test_use.shape[1] != N:
        raise ValueError(f"Y_test column count {Y_test_use.shape[1]} must match donors length N={N}.")

    # Determine requested contrast family BEFORE dropping zero-count cells (Finding #20)
    uniq_init = np.unique(labels_arr)
    if uniq_init.size < 2:
        raise ValueError(f"cluster_fn / labels must yield at least 2 clusters, got {uniq_init.size}.")

    col_tot = _col_sums(Y_test_use, is_sparse_test)
    keep_cells = col_tot > 0.0
    if not np.all(keep_cells):
        Y_test_f = _subset_cols(Y_test_use, keep_cells, is_sparse_test)
        labels_f = labels_arr[keep_cells]
        donors_f = donors_arr[keep_cells]
    else:
        Y_test_f = Y_test_use
        labels_f = labels_arr
        donors_f = donors_arr

    if np.unique(donors_f).size < 2:
        raise ValueError("Fewer than 2 donors survived count thinning on Y_test.")

    def _untestable_de(n_cells_c: int, n_donors_c: int) -> dict[str, Any]:
        return {
            "lfc_log2": np.zeros(G_out, dtype=np.float64),
            "se_comp_log2": np.full(G_out, np.inf, dtype=np.float64),
            "p_comp": np.ones(G_out, dtype=np.float64),
            "q_comp": np.ones(G_out, dtype=np.float64),
            "rejected": np.zeros(G_out, dtype=bool),
            "n_rejected": 0,
            "n_cells_tested": int(n_cells_c),
            "n_donors": int(n_donors_c),
            "testable": False,
        }

    def _fit_binary_contrast(Y_mat: Any, is_sp: bool, grp_bin: np.ndarray, d_vec: np.ndarray) -> dict[str, Any]:
        n_c = int(grp_bin.size)
        n_d = int(np.unique(d_vec).size)
        if n_d < 2 or int(np.sum(grp_bin == 1)) == 0 or int(np.sum(grp_bin == 0)) == 0:
            return _untestable_de(n_c, n_d)
        X_des = np.column_stack([np.ones(n_c, dtype=np.float64), grp_bin.astype(np.float64)])
        c_vec = np.array([0.0, 1.0], dtype=np.float64)
        if backend == "singlecell":
            de = fit_singlecell_cr2(
                Y_mat,
                X_des,
                c_vec,
                clusters=d_vec,
                groups=grp_bin.astype(np.int32),
                mode="cell_csr",
                gamma_scale=gamma_scale,
                eb_mode=eb_mode,
                **fit_kwargs,
            )
        else:
            Y_dense = Y_mat.toarray() if is_sp else np.asarray(Y_mat, dtype=np.float64)
            de = run_de(
                Y_dense,
                X_des,
                c_vec,
                groups=grp_bin.astype(np.int32),
                clusters=d_vec,
                gamma_scale=gamma_scale,
                eb_mode=eb_mode,
                check_latent_clusters=False,
                **fit_kwargs,
            )
        q_c = np.asarray(de["q_comp"], dtype=np.float64)
        de["rejected"] = np.isfinite(q_c) & (q_c <= alpha_f)
        de["n_rejected"] = int(np.sum(de["rejected"]))
        de["n_cells_tested"] = n_c
        de["n_donors"] = n_d
        return de

    meta_common: dict[str, Any] = {
        "labels": labels_arr,
        "unique_clusters": uniq_init,
        "n_cells_input": int(N),
        "epsilon": float(thin_info["epsilon"]) if thin_info is not None else float(epsilon),
        "model": thin_info["model"] if thin_info is not None else model,
        "dispersion": thin_info["dispersion"] if thin_info is not None else None,
        "dispersion_mode": thin_info["dispersion_mode"] if thin_info is not None else "pre_split",
        "alpha": alpha_f,
    }

    if contrast_pair is not None:
        c1, c0 = contrast_pair
        sub_mask = (labels_f == c1) | (labels_f == c0)
        if int(np.sum(labels_f == c1)) == 0 or int(np.sum(labels_f == c0)) == 0:
            raise ValueError(f"Both clusters in contrast_pair={contrast_pair!r} must have surviving cells.")
        Y_sub = _subset_cols(Y_test_f, sub_mask, is_sparse_test)
        d_sub = donors_f[sub_mask]
        if np.unique(d_sub).size < 2:
            raise ValueError("Fewer than 2 donors present in contrast_pair subset.")
        grp_bin = (labels_f[sub_mask] == c1).astype(np.int32)
        de_res = _fit_binary_contrast(Y_sub, is_sparse_test, grp_bin, d_sub)
        out = dict(de_res)
        out.update(meta_common)
        out["n_cells_tested"] = int(grp_bin.size)
        out["n_donors"] = int(np.unique(d_sub).size)
        out["contrast"] = (c1, c0)
        return out

    if target_cluster is not None or uniq_init.size == 2:
        t_cl = target_cluster if target_cluster is not None else uniq_init[1]
        if int(np.sum(labels_f == t_cl)) == 0 or int(np.sum(labels_f != t_cl)) == 0:
            raise ValueError(f"target_cluster={t_cl!r} must have both in-cluster and out-of-cluster surviving cells.")
        grp_bin = (labels_f == t_cl).astype(np.int32)
        de_res = _fit_binary_contrast(Y_test_f, is_sparse_test, grp_bin, donors_f)
        out = dict(de_res)
        out.update(meta_common)
        out["n_cells_tested"] = int(labels_f.size)
        out["n_donors"] = int(np.unique(donors_f).size)
        out["target_cluster"] = t_cl
        return out

    # Multi-cluster K > 2 (determined from initial labels; emptied clusters marked untestable cleanly)
    per_cluster: dict[Any, dict[str, Any]] = {}
    for cl in uniq_init:
        grp_bin = (labels_f == cl).astype(np.int32)
        per_cluster[cl] = _fit_binary_contrast(Y_test_f, is_sparse_test, grp_bin, donors_f)
    out = dict(meta_common)
    out["n_cells_tested"] = int(labels_f.size)
    out["n_donors"] = int(np.unique(donors_f).size)
    out["per_cluster"] = per_cluster
    out["n_rejected_by_cluster"] = {cl: int(res["n_rejected"]) for cl, res in per_cluster.items()}
    return out
