"""Zero-SciPy Safe Two-Stage Pairwise-Hodge Compositional Gauge & Asymmetric ASH Shrinkage.

Implements QuickMAFFS's compositional gauge alignment, finite-rank co-expression
debiasing, donor residual kurtosis estimation, and asymmetric unimodal empirical
Bayes shrinkage with **zero SciPy dependencies** (runs cleanly under
``sys.modules["scipy"] = None``).

Attribution
-----------
The Pairwise-Hodge signed-NB-deviance shift estimator, canonical donor ordering, finite-rank-debiased ``G_eff / G`` and leverage-standardized
``kappa4_donor`` estimators, Stage B contrast-space spike-and-slab mode refinement, and
asymmetric Student-t-equivalent scale-mixture NPMLE shrinkage are inspired by Alexander
Tarashansky / OpenEvidence ``isocline`` (MIT License,
https://github.com/openevidence/isocline). QuickMAFFS extends these methods with:
  1. Multi-mode candidate enumeration + spike-and-slab EM with log-space tail evaluation with
     Laplace-integrated mode weights, unbiased smooth Gaussian-core mode-mass
     estimation (eliminating half-normal slab stealing of the null core), and a
     **Safe Modal-Ambiguity Guard** that detects approaching 50% compositional
     identifiability cliffs (``>= 36%`` asymmetric competing blocks or Laplace mode
     disagreement), prevents minority-mode genome inversion, and propagates
     between-mode compositional uncertainty into ``var_delta_safe`` and
     ``recommended_gamma_scale``.
  2. Strict zero-SciPy exact deep-tail Student-t -> normal equivalence (``|t| = 250+``
     without underflow) reusing QuickMAFFS's pure-NumPy special functions.
  3. Native C++20 + OpenMP dispatch via ``quickmaffs.manifold_backend``.
"""
from __future__ import annotations

import math

import numpy as np

from ._special import norm_sf, t_sf_two_sided
from .inference import _norm_isf
from .manifold_backend import (
    _half_sample_mode_1d,
    _mills_tail_cf_vec,
    asymmetric_ash_em,
    pairwise_hodge_shifts,
)
from .scale import _log_student_tail, _neg_ndtri_exp

__all__ = [
    "asymmetric_ash_shrink",
    "fit_smooth_dispersion_trend",
    "pairwise_hodge_gauge",
    "pairwise_hodge_size_factors",
    "safe_contrast_mode_refinement",
    "signal_free_kurtosis_and_geff",
]

_HALF_LOG_2PI: float = 0.5 * math.log(2.0 * math.pi)
_LN2: float = math.log(2.0)
_SQRT_2: float = math.sqrt(2.0)
_STAGE_B_SLAB_VARS: np.ndarray = np.array(
    [1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0],
    dtype=np.float64,
)


def _logsumexp_axis1(a: np.ndarray) -> np.ndarray:
    """Overflow/underflow-safe pure-NumPy ``log(sum(exp(a), axis=1))``."""
    m = np.max(a, axis=1, keepdims=True)
    fin = np.isfinite(m)
    m_safe = np.where(fin, m, 0.0)
    s = np.sum(np.exp(a - m_safe), axis=1)
    with np.errstate(divide="ignore"):
        out = m_safe[:, 0] + np.log(s)
    return np.where(fin[:, 0] & (s > 0.0), out, -np.inf)


# ---------------------------------------------------------------------------
# 1. Smooth Initial Dispersion Trend & Signal-Free Kurtosis / G_eff
# ---------------------------------------------------------------------------


def fit_smooth_dispersion_trend(
    C_dg: np.ndarray,
    L_d: np.ndarray,
    kappa_d: np.ndarray,
    rho_d: np.ndarray,
    psi_g: np.ndarray,
    gamma_d: np.ndarray,
    X: np.ndarray,
) -> np.ndarray:
    """Estimate smooth mean-dispersion trend ``tau2_trend(log_mean_g)`` (zero SciPy)."""
    C_arr = np.asarray(C_dg, dtype=np.float64)
    L_arr = np.asarray(L_d, dtype=np.float64).reshape(-1)
    k_arr = np.asarray(kappa_d, dtype=np.float64).reshape(-1)
    r_arr = np.asarray(rho_d, dtype=np.float64).reshape(-1)
    p_arr = np.asarray(psi_g, dtype=np.float64).reshape(-1)
    g_arr = np.asarray(gamma_d, dtype=np.float64).reshape(-1)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]

    D, G = C_arr.shape
    p = X_arr.shape[1]
    active = L_arr > 0.0
    Da = int(np.count_nonzero(active))
    if Da <= p or G == 0:
        return np.full(G, 0.05, dtype=np.float64)

    eff_L = np.maximum(L_arr * np.exp(np.clip(g_arr, -50.0, 50.0)), 1e-12)
    Xa = X_arr[active]
    col_norm = np.linalg.norm(Xa, axis=0)
    nz_cols = col_norm > 0.0
    if not np.any(nz_cols):
        Q = np.ones((Da, 1), dtype=np.float64) / math.sqrt(float(Da))
    else:
        U, s, _ = np.linalg.svd(Xa[:, nz_cols] / col_norm[nz_cols][None, :], full_matrices=False)
        keep = s > float(s[0]) * 1e-12
        Q = U[:, keep]
    rank_x = Q.shape[1]
    if Da <= rank_x:
        return np.full(G, 0.05, dtype=np.float64)

    La = eff_L[active]
    ka = k_arr[active]
    ra = r_arr[active]
    Ca = C_arr[active]

    y_init = np.log((Ca + 0.5 * ka[:, None]) / La[:, None])
    beta0 = Q.T @ y_init
    mu0 = La[:, None] * np.exp(np.clip(Q @ beta0, -20.0, 20.0))
    one_m_h = np.maximum(1.0 - np.sum(Q * Q, axis=1), 0.05)[:, None]
    ss_num = np.sum(
        (Ca - mu0) ** 2 - one_m_h * (ka[:, None] * mu0 + ra[:, None] * p_arr[None, :] * (mu0 * mu0)),
        axis=0,
    )
    ss_den = np.sum(one_m_h * (mu0 * mu0), axis=0)
    tau2_mom = np.where(ss_den > 1e-12, np.maximum(0.0, ss_num / np.maximum(ss_den, 1e-12)), 0.05)

    tot_g = np.sum(Ca, axis=0)
    expr = tot_g > 0.0
    n_expr = int(np.count_nonzero(expr))
    tau2_trend = np.full(G, 0.05, dtype=np.float64)
    if n_expr >= 20:
        lm = np.log1p(np.mean(Ca[:, expr] / La[:, None], axis=0) * float(np.median(La)))
        t_raw = np.clip(tau2_mom[expr], 1e-4, 4.0)
        nu = max(Da - rank_x, 1)
        med_to_mean = 1.0 / max((1.0 - 2.0 / (9.0 * float(nu))) ** 3, 0.4)
        n_bins = min(10, max(2, int(math.sqrt(float(n_expr)) / 6.0)))
        qs = np.unique(np.quantile(lm, np.linspace(0.02, 0.98, n_bins)))
        if qs.size >= 2:
            edges = np.concatenate([[-np.inf], 0.5 * (qs[:-1] + qs[1:]), [np.inf]])
            bx: list[float] = []
            bv: list[float] = []
            for b in range(qs.size):
                mb = (lm >= edges[b]) & (lm < edges[b + 1])
                if int(np.count_nonzero(mb)) >= 8:
                    bx.append(float(np.median(lm[mb])))
                    tb = t_raw[mb]
                    lo, hi = np.quantile(tb, [0.10, 0.90])
                    bv.append(float(np.clip(float(np.mean(np.clip(tb, lo, hi))), 1e-3, 4.0)))
            if len(bx) >= 2:
                tau2_trend[expr] = np.interp(lm, bx, bv)
            else:
                tau2_trend[expr] = float(np.clip(float(np.median(t_raw)) * med_to_mean, 1e-3, 4.0))
        else:
            tau2_trend[expr] = float(np.clip(float(np.median(t_raw)) * med_to_mean, 1e-3, 4.0))
    else:
        tau2_trend[:] = float(np.clip(float(np.median(tau2_mom)), 1e-3, 4.0))
    return tau2_trend


def signal_free_kurtosis_and_geff(
    res_dg: np.ndarray,
    W_dg: np.ndarray,
    X: np.ndarray,
) -> tuple[float, float]:
    """Exact permutation- and affine-invariant ``P_perp`` residual kurtosis and ``G_eff / G``.

    Parameters
    ----------
    res_dg : ndarray of shape (D, G)
        Donor-by-gene working residuals.
    W_dg : ndarray of shape (D, G)
        Donor-by-gene working weights (`>= 0`).
    X : ndarray of shape (D, p)
        Donor design matrix.

    Returns
    -------
    tuple[float, float]
        ``(kappa4_donor, geff_ratio)`` where ``kappa4_donor in [0, 20]`` and
        ``geff_ratio in [1e-4, 1.0]``.
    """
    res_arr = np.asarray(res_dg, dtype=np.float64)
    W_arr = np.asarray(W_dg, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if res_arr.ndim != 2 or W_arr.shape != res_arr.shape:
        raise ValueError(
            f"res_dg and W_dg must be 2-D of matching shape, got {res_arr.shape} and {W_arr.shape}."
        )
    D, G = res_arr.shape
    if X_arr.ndim != 2 or X_arr.shape[0] != D:
        raise ValueError(f"X must have shape ({D}, p), got {X_arr.shape}.")
    if D < 3 or G < 10:
        return 0.0, 1.0

    w_safe = np.where(np.isfinite(W_arr) & (W_arr > 0.0), W_arr, 0.0)
    w_bar = np.maximum(np.median(w_safe, axis=1), 1e-12)
    sqrt_wbar = np.sqrt(w_bar)

    # Column-equilibrated SVD projection in weighted donor space:
    # invariant to donor/gene permutations AND arbitrary affine shifts / unit scaling of X!
    X_w = X_arr * sqrt_wbar[:, None]
    col_norms_x = np.linalg.norm(X_w, axis=0)
    nz_cols = np.isfinite(col_norms_x) & (col_norms_x > 0.0)
    if not np.any(nz_cols):
        return 0.0, 1.0
    X_w_sc = X_w[:, nz_cols] / col_norms_x[nz_cols][None, :]
    U_x, s_x, _ = np.linalg.svd(X_w_sc, full_matrices=False)
    if s_x.size == 0 or s_x[0] <= 0.0:
        return 0.0, 1.0
    keep_x = s_x > float(s_x[0]) * 1e-12
    Q_w = U_x[:, keep_x]
    rank_x = int(Q_w.shape[1])
    nu = D - rank_x
    if nu < 2:
        return 0.0, 1.0

    # Exact O(D * r) diagonal and O(D * G * r) projection without allocating a dense (D, D) P_perp
    h_diag = np.sum(Q_w * Q_w, axis=1)
    one_m_h = 1.0 - h_diag
    diag_p = np.maximum(one_m_h, 1e-6)

    res_clean = np.where(np.isfinite(res_arr), res_arr, 0.0)
    Yw = res_clean * np.sqrt(w_safe)
    R = Yw - Q_w @ (Q_w.T @ Yw)
    col_norms = np.linalg.norm(R, axis=0)
    valid = np.isfinite(col_norms) & (col_norms > 1e-10)
    Gv = int(np.count_nonzero(valid))
    if Gv < 20:
        return 0.0, 1.0

    Rv = R[:, valid]
    E_unit = Rv / col_norms[valid][None, :]

    # 1. Exact permutation-invariant finite-rank-debiased G_eff / G
    # ||E_unit E_unit^T||_F^2 == ||E_unit^T E_unit||_F^2; form the smaller Gram matrix
    if D <= Gv:
        gram = E_unit @ E_unit.T
    else:
        gram = E_unit.T @ E_unit
    frob2 = float(np.sum(gram * gram))
    if nu > 1 and Gv > 1:
        num = frob2 - float(Gv) - float(Gv) * float(Gv - 1) / float(nu)
        den = float(Gv) * float(Gv - 1) * (1.0 - 1.0 / float(nu))
        rho2_bar = max(0.0, num / max(den, 1e-12))
        geff_ratio = float(1.0 / (1.0 + float(Gv - 1) * rho2_bar))
    else:
        geff_ratio = 1.0

    # 2. Exact closed-form permutation-invariant donor-space leverage-standardized kurtosis
    U = Rv / np.sqrt(diag_p)[:, None]
    u2_mean = np.mean(U * U, axis=0)
    u4_mean = np.mean((U * U) ** 2, axis=0)
    gene_m4 = u4_mean / np.maximum(u2_mean * u2_mean, 1e-24)

    # Exact O(D * r^2) Frobenius norm of C_corr = P_perp / sqrt(outer(diag_p, diag_p))
    Q_tilde = Q_w / np.sqrt(diag_p)[:, None]
    Sq = Q_tilde.T @ Q_tilde  # (r, r)
    c_off_sq = max(float(np.sum(Sq * Sq)) - float(np.sum((h_diag / diag_p) ** 2)), 0.0)
    c_frob2 = float(np.sum((one_m_h / diag_p) ** 2)) + c_off_sq
    d2 = float(D * D)
    m4_gauss = 3.0 * d2 / (d2 + 2.0 * c_frob2)

    # Exact row-wise sum_j P_perp[i, j]^4 without allocating a full (D, D) matrix when D is large
    if D <= 2048:
        P_perp = np.eye(D, dtype=np.float64) - Q_w @ Q_w.T
        P_perp = 0.5 * (P_perp + P_perp.T)
        c4_rows = np.sum(P_perp ** 4, axis=1)
    else:
        c4_rows = np.empty(D, dtype=np.float64)
        blk = 256
        for i0 in range(0, D, blk):
            i1 = min(i0 + blk, D)
            P_blk = -(Q_w[i0:i1] @ Q_w.T)
            idx_loc = np.arange(i1 - i0)
            P_blk[idx_loc, idx_loc + i0] += 1.0
            c4_rows[i0:i1] = np.sum(P_blk ** 4, axis=1)
    c4_bar = max(float(np.mean(c4_rows / (diag_p * diag_p))), 1e-6)

    cap_hi = float(np.quantile(gene_m4, 0.98))
    m4_obs = float(np.mean(np.minimum(gene_m4, cap_hi)))
    excess = max(0.0, m4_obs - m4_gauss)
    sens = max(c4_bar * (d2 / (d2 + 2.0 * c_frob2)), 0.05)
    kappa4_donor = float(np.clip(excess / sens, 0.0, 20.0))
    return kappa4_donor, float(np.clip(geff_ratio, 1e-4, 1.0))


# ---------------------------------------------------------------------------
# 2. Pairwise-Hodge Compositional Gauge & Size Factors
# ---------------------------------------------------------------------------


def pairwise_hodge_gauge(
    C_dg: np.ndarray,
    L_d: np.ndarray,
    kappa_d: np.ndarray,
    phi_dg: np.ndarray,
    *,
    geff_ratio: float = 1.0,
    n_threads: int = 0,
    use_native: bool = True,
) -> dict[str, object]:
    """Overdispersed Pairwise-Hodge compositional gauge with donor-shared sandwich covariance.

    All active pairs through 32 rows. Above that, each donor is compared with
    the pooled counts of all other donors. The star has linear edge work and
    a closed-form centred solution. The returned covariance is still dense.

    Returns
    -------
    dict[str, object]
        ``{"gamma", "Sigma_gamma", "pair_pi0_median", "pair_asym_median",
        "pair_pi0_q25", "pair_asym_max", "n_pairs"}``.
    """
    return _run_panels([_hodge_steps(C_dg, L_d, kappa_d, phi_dg, geff_ratio=geff_ratio, dense=True)],
                       n_threads, use_native)[0]


def _run_panels(panels, n_threads, use_native):
    """Advance independent fits together at Hodge, initial GLM and optional refit barriers."""
    from .native_backend import _manifold_nb_batch

    results = [None] * len(panels)
    pending = dict.fromkeys(range(len(panels)))
    while pending:
        shifts, fits = {}, {}
        for i, value in pending.items():
            try:
                kind, job = panels[i].send(value)
            except StopIteration as done:
                results[i] = done.value
                continue
            (shifts if kind == "shift" else fits)[i] = job
        pending = {}
        if shifts:
            # Disjoint union of ragged graphs in one native OpenMP edge loop.
            counts, libs, scales, phi, edges = zip(*shifts.values())
            starts = np.cumsum([0] + [len(x) for x in libs[:-1]])
            pairs = np.concatenate([e + start for e, start in zip(edges, starts)])
            batch = pairwise_hodge_shifts(
                *(np.concatenate(x) for x in (counts, libs, scales, phi)), pairs,
                max_iter=40, n_threads=n_threads, use_native=use_native)
            start = 0
            for i, e in zip(shifts, edges):
                pending[i] = {key: arr[start:start+len(e)] for key, arr in batch.items()}
                start += len(e)
        if fits:
            pending.update(zip(fits, _manifold_nb_batch(list(fits.values()))))
    return results


def _hodge_steps(C_dg, L_d, kappa_d, phi_dg, *, geff_ratio=1.0, dense=False):
    C_arr = np.asarray(C_dg, dtype=np.float64)
    L_arr = np.asarray(L_d, dtype=np.float64).reshape(-1)
    k_arr = np.asarray(kappa_d, dtype=np.float64).reshape(-1)
    phi_arr = np.asarray(phi_dg, dtype=np.float64)
    D, G = C_arr.shape

    active_d = np.where(np.isfinite(L_arr) & (L_arr > 0.0))[0]
    Da = int(active_d.size)
    if Da <= 1 or G == 0:
        return {
            "gamma": np.zeros(D, dtype=np.float64),
            **({"Sigma_gamma": np.zeros((D, D))} if dense else {"_v_donor": np.zeros(D)}),
            "pair_pi0_median": 1.0,
            "pair_asym_median": 0.0,
            "pair_pi0_q25": 1.0,
            "pair_asym_max": 0.0,
            "n_pairs": 0,
        }

    phi_arr = np.broadcast_to(phi_arr, C_arr.shape)
    if L_arr.size != D or k_arr.size != D:
        raise ValueError("Hodge exposure and scale must match donor count")
    # Resolve equal signatures by sorted gene content. For the star, raw
    # content is a final tie-breaker only for deterministic pool summation.
    sig = np.c_[L_arr[active_d], np.sum(C_arr[active_d]**2, axis=1),
                C_arr[active_d].max(axis=1), k_arr[active_d]]
    order = np.lexsort(sig[:, ::-1].T)
    active_ord = active_d[order]
    ties = np.flatnonzero(np.all(np.diff(sig[order], axis=0) == 0, axis=1))
    ambiguous, copies = [], []

    def signature(i):
        ix = np.lexsort((phi_arr[i], C_arr[i]))
        return C_arr[i, ix].tobytes(), phi_arr[i, ix].tobytes()

    for block in np.split(ties, np.flatnonzero(np.diff(ties) > 1)+1):
        if not block.size:
            continue
        sl = slice(block[0], block[-1]+2)
        rows = active_ord[sl]
        if np.all(C_arr[rows] == C_arr[rows[0]]) and np.all(phi_arr[rows] == phi_arr[rows[0]]):
            copies.append(sl)
            continue
        keys = {i: (signature(i), C_arr[i].tobytes(), phi_arr[i].tobytes()) for i in rows}
        active_ord[sl] = sorted(rows, key=keys.get)
        for i in range(sl.start, sl.stop):
            if i > sl.start and keys[active_ord[i]] == keys[active_ord[i-1]]:
                if copies and copies[-1].stop == i:
                    copies[-1] = slice(copies[-1].start, i+1)
                else:
                    copies.append(slice(i-1, i+1))
            if Da <= 32:
                for j in range(i+1, sl.stop):
                    if keys[active_ord[i]][0] == keys[active_ord[j]][0]:
                        ambiguous.append((i, j))
    C, L, k, phi = (v[active_ord] for v in (C_arr, L_arr, k_arr, phi_arr))
    if Da <= 32:
        edges = np.column_stack(np.triu_indices(Da, 1))
    else:
        # The variance of a sum has linear shot noise and quadratic NB terms.
        # Pool the latter with squared library weights under a common rate.
        def others(x):
            # Avoid subtracting two nearly equal totals for a mega-donor.
            result = np.zeros_like(x)
            result[1:] = np.cumsum(x[:-1], axis=0)
            result[:-1] += np.cumsum(x[:0:-1], axis=0)[::-1]
            return result
        ref_L = others(L)
        share = L / (L + ref_L)
        ref_k = others(k*L) / np.maximum(ref_L, 1e-30)
        ref_phi = others(phi * L[:, None]**2) / np.maximum(ref_L[:, None]**2, 1e-30)
        C, L = np.vstack((C, others(C))), np.r_[L, ref_L]
        k, phi = np.r_[k, ref_k], np.vstack((phi, ref_phi))
        edges = np.column_stack((np.arange(Da), Da + np.arange(Da)))
    shift_res = yield "shift", (C, L, k, phi, edges)
    deltas = shift_res["deltas"]
    curvs = shift_res["curvs"]
    pi0_pairs = shift_res["pi0"]
    asym_pairs = shift_res["asym"]

    geff_c = max(float(geff_ratio), 1e-4)
    precision = np.maximum(curvs * geff_c, 1e-8)
    if Da <= 32:
        i, j = edges.T
        # A pair with identical marginal signatures has no canonical
        # orientation. Symmetrise its vote to avoid arbitrary mode flips.
        for left, right in ambiguous:
            deltas[(i == left) & (j == right)] = 0.
        lap = np.zeros((Da, Da))
        lap[i, j] = lap[j, i] = -precision
        np.fill_diagonal(lap, -lap.sum(axis=1))
        w = precision * deltas
        rhs = np.bincount(i, w, Da) - np.bincount(j, w, Da)
        gamma_a = np.linalg.pinv(lap, rcond=1e-10, hermitian=True) @ rhs
        half = .5 / precision
        v_donor = (np.bincount(i, half, Da) + np.bincount(j, half, Da)) / (Da - 1)
    else:
        # Each edge compares one donor with a much more precise reference.
        # Convert each leave-one-out log rate ratio to the same inclusive
        # reference: r_i / r_all = exp(delta) / (1-w_i+w_i exp(delta)).
        gamma_a = deltas - np.log1p(share * np.expm1(deltas))
        v_donor = 1. / precision
    for sl in copies:
        gamma_a[sl] = gamma_a[sl].mean()
        v_donor[sl] = v_donor[sl].mean()
    gamma_a -= gamma_a.mean()
    gamma = np.zeros(D, dtype=np.float64)
    gamma[active_ord] = gamma_a
    if dense:
        # Public API exposes P diag(v) P. Manifold calls contract it in
        # factored form and never allocate a D x D covariance.
        sigma = np.zeros((D, D), dtype=np.float64)
        sigma[np.ix_(active_ord, active_ord)] = (
            np.diag(v_donor) + (v_donor.mean() - (v_donor[:, None] + v_donor)) / Da)
        covariance = {"Sigma_gamma": sigma}
    else:
        variance = np.zeros(D)
        variance[active_ord] = v_donor
        covariance = {"_v_donor": variance}

    abs_asym = np.abs(asym_pairs)
    return {
        "gamma": gamma,
        **covariance,
        "pair_pi0_median": float(np.median(pi0_pairs)) if pi0_pairs.size else 1.0,
        "pair_asym_median": float(np.median(abs_asym)) if abs_asym.size else 0.0,
        "pair_pi0_q25": float(np.quantile(pi0_pairs, 0.25)) if pi0_pairs.size else 1.0,
        "pair_asym_max": float(np.max(abs_asym)) if abs_asym.size else 0.0,
        "n_pairs": len(edges),
    }


def pairwise_hodge_size_factors(
    counts_gn: np.ndarray,
    X: np.ndarray | None = None,
    *,
    n_threads: int = 0,
    use_native: bool = True,
) -> dict[str, object]:
    """Compute geometric-mean-normalized Pairwise-Hodge size factors for ``(G, N)`` counts.

    Parameters
    ----------
    counts_gn : ndarray of shape (G, N)
        QuickMAFFS standard gene-by-sample non-negative count matrix.
    X : ndarray of shape (N, p), optional
        Sample design matrix for smooth initial dispersion estimation (defaults to
        intercept-only ``ones((N, 1))``).
    n_threads : int, default=0
        OpenMP thread count.
    use_native : bool, default=True
        Use compiled C++20 ``libquickmaffs_manifold`` when available.

    Returns
    -------
    dict[str, object]
        ``{"size_factors", "gamma", "Sigma_gamma", "L_d", "phi_dg",
        "pair_pi0_median", "pair_asym_median"}``.
    """
    Y = np.asarray(counts_gn, dtype=np.float64)
    if Y.ndim != 2:
        raise ValueError(f"counts_gn must be 2-D (G, N), got shape {Y.shape}.")
    G, N = Y.shape
    if N == 0:
        return {
            "size_factors": np.empty(0, dtype=np.float64),
            "gamma": np.empty(0, dtype=np.float64),
            "Sigma_gamma": np.empty((0, 0), dtype=np.float64),
            "L_d": np.empty(0, dtype=np.float64),
            "phi_dg": np.empty((0, G), dtype=np.float64),
            "pair_pi0_median": 1.0,
            "pair_asym_median": 0.0,
        }

    valid_rows = np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
    Y_clean = Y if bool(np.all(valid_rows)) else Y[valid_rows]
    C_dg = np.ascontiguousarray(Y_clean.T, dtype=np.float64)
    D, G_use = C_dg.shape
    L_d = np.sum(C_dg, axis=1)
    kappa_d = np.ones(D, dtype=np.float64)
    rho_d = np.ones(D, dtype=np.float64)
    psi_g = np.zeros(G_use, dtype=np.float64)

    if X is None:
        X_use = np.ones((D, 1), dtype=np.float64)
    else:
        X_use = np.asarray(X, dtype=np.float64)
        if X_use.ndim == 1:
            X_use = X_use[:, None]
        if X_use.ndim != 2 or X_use.shape[0] != D:
            raise ValueError(f"X must have shape ({D}, p), got {X_use.shape}.")

    tau2_0 = fit_smooth_dispersion_trend(
        C_dg, L_d, kappa_d, rho_d, psi_g, np.zeros(D, dtype=np.float64), X_use
    )
    phi_dg = np.ascontiguousarray(np.broadcast_to(tau2_0[None, :], (D, G_use)), dtype=np.float64)

    hodge = pairwise_hodge_gauge(
        C_dg,
        L_d,
        kappa_d,
        phi_dg,
        geff_ratio=1.0,
        n_threads=n_threads,
        use_native=use_native,
    )
    gamma = np.asarray(hodge["gamma"], dtype=np.float64)
    Sigma_gamma = np.asarray(hodge["Sigma_gamma"], dtype=np.float64)

    active = L_d > 0.0
    if np.any(active):
        log_sf = np.zeros(D, dtype=np.float64)
        log_sf[active] = np.log(L_d[active]) + gamma[active]
        log_sf[active] -= float(np.mean(log_sf[active]))
        size_factors = np.exp(np.clip(log_sf, -700.0, 700.0))
    else:
        size_factors = np.ones(D, dtype=np.float64)

    if G_use != G:
        phi_full = np.full(
            (D, G), float(np.median(tau2_0)) if G_use > 0 else 0.05, dtype=np.float64
        )
        phi_full[:, valid_rows] = phi_dg
        phi_dg = phi_full

    return {
        "size_factors": size_factors,
        "gamma": gamma,
        "Sigma_gamma": Sigma_gamma,
        "L_d": L_d,
        "phi_dg": phi_dg,
        "pair_pi0_median": float(hodge["pair_pi0_median"]),
        "pair_asym_median": float(hodge["pair_asym_median"]),
    }


# ---------------------------------------------------------------------------
# 3. Safe Stage B Contrast-Space Compositional Mode Refinement
# ---------------------------------------------------------------------------


def _kde_local_maxima_1d(x: np.ndarray, sv_med: float, max_peaks: int = 4) -> list[float]:
    """Fast deterministic pure-NumPy 1-D Gaussian KDE peak finder (zero SciPy)."""
    n = int(x.size)
    if n < 20:
        return []
    q02, q25, q75, q98 = np.quantile(x, [0.02, 0.25, 0.75, 0.98])
    span = float(q98 - q02)
    if span <= 1e-8:
        return [float(np.median(x))]
    iqr_sd = float(q75 - q25) / 1.3489795
    std_x = float(np.std(x))
    s_rob = min(iqr_sd, std_x) if iqr_sd > 1e-8 else std_x
    bw = max(0.65 * s_rob * (float(n) ** -0.2), 0.75 * sv_med, 0.06)
    n_grid = 129
    grid = np.linspace(q02 - bw, q98 + bw, n_grid, dtype=np.float64)
    dens = np.zeros(n_grid, dtype=np.float64)
    inv_bw = 1.0 / bw
    chunk = 4096
    for start in range(0, n, chunk):
        u = (grid[:, None] - x[None, start : start + chunk]) * inv_bw
        dens += np.sum(np.exp(-0.5 * np.minimum(u * u, 100.0)), axis=1)
    is_peak = (dens[1:-1] >= dens[:-2]) & (dens[1:-1] > dens[2:])
    peak_idx = np.flatnonzero(is_peak) + 1
    if peak_idx.size == 0:
        return [float(grid[int(np.argmax(dens))])]
    order = peak_idx[np.argsort(dens[peak_idx])[::-1]]
    return [float(grid[i]) for i in order[:max_peaks]]


def _log_norm_cdf_pair(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(log Phi(x), log Phi(-x))`` jointly in one pass (zero SciPy, `< 1e-15`)."""
    arr = np.asarray(x, dtype=np.float64)
    ax = np.abs(arr)
    log_pos_abs = np.empty_like(ax)
    log_neg_abs = np.empty_like(ax)

    mid = ax < 5.0
    if np.any(mid):
        sf_m = np.asarray(norm_sf(ax[mid], n_threads=1, use_native=True), dtype=np.float64)
        log_pos_abs[mid] = np.log1p(-sf_m)
        log_neg_abs[mid] = np.log(np.maximum(sf_m, 1e-300))

    tail = ~mid
    if np.any(tail):
        t = ax[tail]
        r1, _ = _mills_tail_cf_vec(t)
        ln_t = -_HALF_LOG_2PI - 0.5 * (t * t) - np.log(t + r1)
        log_neg_abs[tail] = ln_t
        log_pos_abs[tail] = np.where(t < 8.5, np.log1p(-np.exp(np.maximum(ln_t, -700.0))), 0.0)

    pos = arr >= 0.0
    log_phi_pos = np.where(pos, log_pos_abs, log_neg_abs)
    log_phi_neg = np.where(pos, log_neg_abs, log_pos_abs)
    return log_phi_pos, log_phi_neg


def _stage_b_loglik_and_resp(
    bv: np.ndarray,
    sv: np.ndarray,
    delta: float,
    pi0: float,
    pi_pos: np.ndarray,
    pi_neg: np.ndarray,
    *, use_native: bool = True,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Spike-and-slab log likelihood and responsibilities with log-space tail handling.

    The native kernel interpolates signed slab densities near the centre.
    The NumPy reference evaluates the full mixture in log space.
    """
    if use_native:
        from .manifold_backend import _stage_b_native
        result = _stage_b_native(bv, sv, sv, _STAGE_B_SLAB_VARS, 0, delta, pi0, pi_pos, pi_neg)
        if result is not None:
            return result
    z = (bv + delta) / sv
    z2 = z * z
    vt = 1.0 + _STAGE_B_SLAB_VARS
    sphi = np.sqrt(_STAGE_B_SLAB_VARS / vt)

    log_f0 = -0.5 * z2 - _HALF_LOG_2PI
    log_base = (
        _LN2
        - _HALF_LOG_2PI
        - 0.5 * np.log(vt)[None, :]
        - 0.5 * (z2[:, None] / vt[None, :])
    )
    zs = z[:, None] * sphi[None, :]
    log_phi_pos, log_phi_neg = _log_norm_cdf_pair(zs)

    log_c0 = math.log(max(pi0, 1e-300)) + log_f0
    log_cp = np.log(np.maximum(pi_pos, 1e-300))[None, :] + log_base + log_phi_pos
    log_cn = np.log(np.maximum(pi_neg, 1e-300))[None, :] + log_base + log_phi_neg

    all_log = np.concatenate([log_c0[:, None], log_cp, log_cn], axis=1)
    lse = _logsumexp_axis1(all_log)
    r0 = np.exp(log_c0 - lse)
    r_pos = np.exp(log_cp - lse[:, None])
    r_neg = np.exp(log_cn - lse[:, None])
    ll = float(np.sum(lse))
    return ll, r0, r_pos, r_neg


def _core_mass_and_asym(bv: np.ndarray, sv: np.ndarray, delta: float) -> tuple[float, float]:
    """Exact smooth Gaussian-core unbiased mode mass and signed tail asymmetry.

    For ``Z ~ N(0, 1)``, ``E[exp(-0.5 * Z^2)] = 1 / sqrt(2)`` and
    ``E[sign(Z) * (1 - exp(-0.5 * Z^2))] = 0``, so:
      - ``pi0_core = min(1, sqrt(2) * mean(exp(-0.5 * z^2)))`` estimates the exact
        fraction of genes belonging to the ``N(0, 1)`` core at ``delta`` without
        half-normal slab stealing!
      - ``asym_core = mean(sign(z) * (1 - exp(-0.5 * z^2)))`` estimates the exact
        net signed fraction of shifted genes outside the null core.
    """
    z = (bv + delta) / sv
    k_g = np.exp(-0.5 * np.minimum(z * z, 700.0))
    pi0_core = float(min(1.0, _SQRT_2 * float(np.mean(k_g))))
    sgn = np.where(z > 0.0, 1.0, np.where(z < 0.0, -1.0, 0.0))
    asym_core = float(np.mean(sgn * (1.0 - k_g)))
    return pi0_core, asym_core


def _stage_b_em_from_init(
    bv: np.ndarray,
    sv: np.ndarray,
    inv_s2: np.ndarray,
    delta_init: float,
    *,
    max_iter: int = 35,
    use_native: bool = True,
) -> dict[str, object]:
    """Run Stage B EM from one starting shift and evaluate observed curvature."""
    K = _STAGE_B_SLAB_VARS.size
    delta = float(delta_init)
    pi0 = 0.65
    pi_pos = np.full(K, 0.35 / float(2 * K), dtype=np.float64)
    pi_neg = np.full(K, 0.35 / float(2 * K), dtype=np.float64)

    if use_native and max_iter > 0:
        from .manifold_backend import _stage_b_native
        result = _stage_b_native(bv, sv, inv_s2, _STAGE_B_SLAB_VARS, max_iter, delta, pi0, pi_pos, pi_neg)
        if result is not None:
            delta, pi0, pi_pos, pi_neg = result
            max_iter = 0
    for _ in range(max_iter):
        _, r0, r_pos, r_neg = _stage_b_loglik_and_resp(bv, sv, delta, pi0, pi_pos, pi_neg, use_native=use_native)
        pi0_new = float(np.clip(float(np.mean(r0)), 0.05, 0.999))
        pi_pos_new = np.maximum(np.mean(r_pos, axis=0), 1e-5)
        pi_neg_new = np.maximum(np.mean(r_neg, axis=0), 1e-5)
        tot_p = pi0_new + float(np.sum(pi_pos_new)) + float(np.sum(pi_neg_new))
        pi0_new /= tot_p
        pi_pos_new /= tot_p
        pi_neg_new /= tot_p

        w_g = r0 * inv_s2
        curv_work = float(np.sum(w_g))
        if curv_work <= 1e-12:
            pi0, pi_pos, pi_neg = pi0_new, pi_pos_new, pi_neg_new
            break
        step = float(np.clip(-float(np.sum(w_g * (bv + delta))) / curv_work, -1.0, 1.0))
        delta += step

        dp = max(
            abs(pi0_new - pi0),
            float(np.max(np.abs(pi_pos_new - pi_pos))),
            float(np.max(np.abs(pi_neg_new - pi_neg))),
        )
        pi0, pi_pos, pi_neg = pi0_new, pi_pos_new, pi_neg_new
        if abs(step) < 1e-7 and dp < 1e-4:
            break

    # Symmetric Gaussian-core WLS polish (4 steps) eliminates asymmetric pull from half-normal
    # slabs overlapping the positive/negative shoulder of the null core!
    delta_sym = delta
    for _ in range(4):
        z_s = (bv + delta_sym) / sv
        w_s = np.exp(-0.5 * np.minimum(z_s * z_s, 700.0)) * inv_s2
        c_s = float(np.sum(w_s))
        if c_s <= 1e-12:
            break
        st_s = float(np.clip(-float(np.sum(w_s * (bv + delta_sym))) / c_s, -0.5, 0.5))
        delta_sym += st_s
        if abs(st_s) < 1e-10:
            break
    # Keep polished delta only if it stays in the same basin and does not degrade core mass
    pi0_core_em, _ = _core_mass_and_asym(bv, sv, delta)
    pi0_core_sym, _ = _core_mass_and_asym(bv, sv, delta_sym)
    if abs(delta_sym - delta) <= 0.25 and pi0_core_sym >= pi0_core_em - 1e-4:
        delta = delta_sym

    # Final evaluation AT converged (delta, pi) — never stale!
    ll, r0, r_pos, r_neg = _stage_b_loglik_and_resp(bv, sv, delta, pi0, pi_pos, pi_neg, use_native=use_native)
    curv_work = float(np.sum(r0 * inv_s2))
    pi0_core, asym_core = _core_mass_and_asym(bv, sv, delta)

    # Observed log-likelihood curvature I_obs = -d^2 ell / d delta^2 via central difference
    eps_d = max(1e-4, 0.02 * float(np.median(sv)))
    ll_p, _, _, _ = _stage_b_loglik_and_resp(bv, sv, delta + eps_d, pi0, pi_pos, pi_neg, use_native=use_native)
    ll_m, _, _, _ = _stage_b_loglik_and_resp(bv, sv, delta - eps_d, pi0, pi_pos, pi_neg, use_native=use_native)
    curv_obs = -(ll_p - 2.0 * ll + ll_m) / (eps_d * eps_d)
    is_local_max = (ll_p <= ll + 1e-7) and (ll_m <= ll + 1e-7) and (curv_obs > 0.0)
    info = max(curv_obs, 0.1 * curv_work, 1e-6) if is_local_max else max(curv_work, 1e-6)

    pi_pos_sum = float(np.sum(pi_pos))
    pi_neg_sum = float(np.sum(pi_neg))
    return {
        "delta": float(delta),
        "ll": float(ll),
        "info": float(info),
        "curv_work": float(curv_work),
        "curv_obs": float(curv_obs),
        "is_local_max": bool(is_local_max),
        "pi0": float(pi0_core),
        "pi0_em": float(pi0),
        "asym": float(asym_core),
        "asym_em": float(pi_pos_sum - pi_neg_sum),
    }


def safe_contrast_mode_refinement(
    beta_c: np.ndarray,
    se_c: np.ndarray,
    geff_ratio: float,
    *,
    x1_span: float = 1.0,
    pair_pi0_median: float = 1.0,
    use_native: bool = True,
) -> dict[str, object]:
    """Stage B contrast-space compositional mode refinement with Safe Modal-Ambiguity Guard.

    Enumerates competing modes (Stage A anchor, full-genome HSM, median, precision-core
    HSM, and KDE density maxima), optimizes each in exact log-space, evaluates Laplace-
    integrated mode weights ``w_j ~ exp(rho * ll_j) * (rho * I_j)^{-1/2}`` alongside
    unbiased smooth Gaussian-core mode support ``pi0_core``, and fails safe when
    bimodal ambiguity or a large asymmetric shifted block (``>= 36%``) threatens the
    50% compositional identifiability boundary (never inverting onto a minority DE block,
    and inflating ``var_delta_safe`` / ``recommended_gamma_scale`` so downstream
    ``q_scale`` stays calibrated).

    Parameters
    ----------
    beta_c : ndarray of shape (G,)
        Contrast log-fold-change estimates (natural-log units) from Stage A fit.
    se_c : ndarray of shape (G,)
        Corresponding contrast standard errors (natural-log units).
    geff_ratio : float
        Finite-rank-debiased effective-gene ratio ``G_eff / G`` in ``(0, 1]``.
    x1_span : float, default=1.0
        Span ``max(x1) - min(x1)`` of the contrast covariate for strict unit-scale invariance.
    pair_pi0_median : float, default=1.0
        Median Stage A pairwise null fraction diagnostic.

    Returns
    -------
    dict[str, object]
        Dictionary containing ``delta_c``, ``delta_raw``, ``var_delta``, ``var_delta_safe``,
        ``recommended_gamma_scale`` (log2 units), ``modal_ambiguous``, ``pi0``, ``asym``,
        ``competing_block_frac``, ``ambiguity_A``, ``ambiguity_B``, ``mode_separation``,
        ``n_modes``, and ``modes``.
    """
    beta_arr = np.asarray(beta_c, dtype=np.float64).reshape(-1)
    se_arr = np.asarray(se_c, dtype=np.float64).reshape(-1)
    if beta_arr.shape != se_arr.shape:
        raise ValueError(
            f"beta_c and se_c must have identical shape, got {beta_arr.shape} and {se_arr.shape}."
        )

    span = abs(float(x1_span))
    if not math.isfinite(span) or span <= 1e-12:
        span = 1.0
    rho = float(np.clip(float(geff_ratio), 1e-4, 1.0))

    valid = np.isfinite(beta_arr) & np.isfinite(se_arr) & (se_arr > 1e-12)
    if int(np.count_nonzero(valid)) < 30:
        return {
            "delta_c": 0.0,
            "delta_raw": 0.0,
            "var_delta": 0.0,
            "var_delta_safe": 0.0,
            "recommended_gamma_scale": 0.0,
            "modal_ambiguous": False,
            "pi0": 1.0,
            "asym": 0.0,
            "competing_block_frac": 0.0,
            "ambiguity_A": 0.0,
            "ambiguity_B": 0.0,
            "mode_separation": 0.0,
            "n_modes": 0,
            "modes": [],
        }

    # Operate in strictly unit-scale-invariant span-normalized natural-log units
    bv = beta_arr[valid] * span
    sv = se_arr[valid] * span
    inv_s2 = 1.0 / (sv * sv)
    sv_med = float(np.median(sv))

    # 1. Enumerate deterministic, permutation-invariant candidate starts
    se_cut = float(np.quantile(sv, 0.75))
    core_init = sv <= se_cut
    raw_inits: list[float] = [
        0.0,
        -_half_sample_mode_1d(bv),
        -float(np.median(bv)),
    ]
    if int(np.count_nonzero(core_init)) >= 20:
        raw_inits.append(-_half_sample_mode_1d(bv[core_init]))
    for peak_x in _kde_local_maxima_1d(bv, sv_med, max_peaks=4):
        raw_inits.append(-peak_x)

    inits: list[float] = []
    for d0 in sorted(raw_inits):
        if not math.isfinite(d0):
            continue
        if all(abs(d0 - prev) > 0.05 for prev in inits):
            inits.append(d0)

    # 2. Optimize each candidate start and deduplicate converged modes
    converged = [_stage_b_em_from_init(bv, sv, inv_s2, d0, use_native=use_native) for d0 in inits]
    merge_tol = max(0.10, 0.4 * sv_med)
    # Sort descending by unbiased core mass then log-likelihood
    converged.sort(key=lambda m: (float(m["pi0"]), float(m["ll"])), reverse=True)
    modes: list[dict[str, object]] = []
    for cand in converged:
        dc = float(cand["delta"])
        if all(abs(dc - float(kept["delta"])) > merge_tol for kept in modes):
            modes.append(cand)

    # 3. Laplace-integrated posterior weights across distinct modes
    #    w_j \propto exp(rho * ll_j) * (rho * I_j)^(-1/2)
    log_ws = np.array(
        [
            rho * float(m["ll"]) - 0.5 * math.log(max(rho * float(m["info"]), 1e-12))
            for m in modes
        ],
        dtype=np.float64,
    )
    lw_shift = log_ws - float(np.max(log_ws))
    w_raw = np.exp(np.maximum(lw_shift, -700.0))
    w_modes = w_raw / max(float(np.sum(w_raw)), 1e-300)
    for m, wm in zip(modes, w_modes):
        m["weight"] = float(wm)

    deltas_m = np.array([float(m["delta"]) for m in modes], dtype=np.float64)
    infos_m = np.array([float(m["info"]) for m in modes], dtype=np.float64)
    delta_laplace = float(np.sum(w_modes * deltas_m))
    var_within_lap = float(np.sum(w_modes / np.maximum(rho * infos_m, 1e-12)))
    var_between_lap = float(np.sum(w_modes * ((deltas_m - delta_laplace) ** 2)))
    V_laplace = var_within_lap + var_between_lap
    ambiguity_A = float(max(0.0, 1.0 - float(np.sum(w_modes * w_modes))))
    ambiguity_B = float(var_between_lap / max(V_laplace, 1e-30))

    # 4. Select primary mode by largest unbiased Gaussian-core mass `pi0`
    #    (immune to high-count upregulated DE blocks having slightly smaller SE / higher LL!)
    #    Tie-break within 1.5% core mass by Laplace log-weight.
    max_pi0 = max(float(m["pi0"]) for m in modes)
    top_group = [i for i, m in enumerate(modes) if float(m["pi0"]) >= max_pi0 - 0.015]
    best_i = max(top_group, key=lambda i: float(log_ws[i]))
    best_m = modes[best_i]
    delta_best = float(best_m["delta"])
    pi0_best = float(best_m["pi0"])
    asym_best = float(best_m["asym"])
    abs_asym_best = abs(asym_best)
    var_within_best = 1.0 / max(rho * float(best_m["info"]), 1e-12)

    # Strongest distinct competing mode separated by >= 0.30 nats
    alt_candidates = [
        (i, m)
        for i, m in enumerate(modes)
        if i != best_i and abs(float(m["delta"]) - delta_best) >= 0.30
    ]
    if alt_candidates:
        alt_i, alt_m = max(
            alt_candidates,
            key=lambda im: (float(im[1]["pi0"]), float(log_ws[im[0]])),
        )
        mode_sep = abs(float(alt_m["delta"]) - delta_best)
        pi0_alt = float(alt_m["pi0"])
        comp_share = pi0_alt / max(pi0_best + pi0_alt, 1e-12)
        # Did raw Laplace evidence disagree with the largest-gene-count mode?
        laplace_best_i = int(np.argmax(log_ws))
        laplace_disagrees = (laplace_best_i != best_i) and (
            abs(float(modes[laplace_best_i]["delta"]) - delta_best) >= 0.30
        )
    else:
        alt_m = None
        mode_sep = 0.0
        pi0_alt = 0.0
        comp_share = 0.0
        laplace_disagrees = False

    # Competing asymmetric block fraction (exact across all regimes!):
    # - 0% null:           pi0=1.00, asym=0.00, comp_share=0.00 -> 0.00
    # - 15% asym 4x:       pi0=0.85, asym=0.15, comp_share=0.15 -> 0.15
    # - 30% asym 4x:       pi0=0.70, asym=0.30, comp_share=0.30 -> 0.30 (< 0.36 -> safe!)
    # - 50% sym 4x (25/25):pi0=0.50, asym=0.00, comp_share=0.33 -> 0.33 (< 0.36 -> safe!)
    # - 40% asym 4x:       pi0=0.60, asym=0.40, comp_share=0.40 -> 0.40 (>= 0.36 -> AMBIGUOUS!)
    # - 45% asym 4x:       pi0=0.55, asym=0.45, comp_share=0.45 -> 0.45 (>= 0.36 -> AMBIGUOUS!)
    # - 50% asym 4x:       pi0=0.50, asym=0.50, comp_share=0.50 -> 0.50 (>= 0.36 -> AMBIGUOUS!)
    competing_block_frac = max(abs_asym_best, comp_share)

    # 5. Safe Modal-Ambiguity Guard
    stage_a_storm = float(pair_pi0_median) < 0.58
    laplace_ambig = (ambiguity_A > 0.05) or (ambiguity_B > 0.25) or laplace_disagrees
    # Note: for 50% symmetric DE (25% up + 25% down), pi0_best ~ 0.50, abs_asym_best ~ 0.0,
    # comp_share ~ 0.33, so neither condition triggers falsely!
    cliff_ambig = (
        (pi0_best < 0.46)
        or (competing_block_frac >= 0.36 and (mode_sep >= 0.30 or abs_asym_best >= 0.36))
        or (stage_a_storm and competing_block_frac >= 0.34 and mode_sep >= 0.30)
    )
    modal_ambiguous = bool(laplace_ambig or cliff_ambig)

    if not modal_ambiguous:
        delta_safe_span = delta_best
        var_delta_safe_span = max(var_within_best, V_laplace)
    else:
        # Smooth cliff proximity s in (0, 1] as competing block approaches 0.50
        cliff_s = float(np.clip((competing_block_frac - 0.35) / 0.15, 0.0, 1.0))
        if pi0_best < 0.50 or laplace_disagrees:
            cliff_s = 1.0
        lap_s = float(np.clip(max(ambiguity_A / 0.5, ambiguity_B), 0.0, 1.0))
        ambig_strength = max(cliff_s, lap_s, 0.35)

        # P0 #6: Fail-closed heterogeneous-SE & minority-mode jump guard:
        # When modes are ambiguous, withhold any directional jump >= 0.30 nats away from
        # Stage A's anchor (0.0), or whenever pi0_best < 0.50 or Laplace evidence disagrees.
        if pi0_best < 0.50 or laplace_disagrees or abs(delta_best) >= 0.30:
            delta_safe_span = 0.0
        else:
            lead = (pi0_best - pi0_alt) if alt_m is not None else (pi0_best - 0.50)
            maj_margin = float(np.clip((pi0_best - 0.50) / 0.04, 0.0, 1.0))
            lead_margin = float(np.clip(lead / 0.06, 0.0, 1.0))
            lap_retain = float(np.clip(1.0 - 2.0 * ambiguity_A, 0.0, 1.0))
            delta_safe_span = delta_best * maj_margin * lead_margin * lap_retain

        # Propagate full two-mode compositional uncertainty into var_delta_safe
        eff_sep = (
            mode_sep
            if mode_sep >= 0.30
            else max(abs(delta_best), float(np.quantile(np.abs(bv + delta_best), 0.85)))
        )
        w_comp = float(np.clip(competing_block_frac, 0.35, 0.50))
        # Exact two-mode Bernoulli variance w*(1-w)*sep^2 scaled smoothly toward 0.25*sep^2 at 50/50
        var_cliff = ambig_strength * w_comp * (1.0 - w_comp) * (eff_sep * eff_sep)
        var_damp_bias = (delta_safe_span - delta_best) ** 2
        var_delta_safe_span = max(
            var_within_best + var_cliff + var_damp_bias,
            V_laplace,
            var_within_best + (0.35 * ambig_strength * eff_sep) ** 2,
        )

    inv_span = 1.0 / span
    inv_span2 = inv_span * inv_span
    delta_out = delta_safe_span * inv_span
    delta_raw_out = delta_best * inv_span
    var_delta_out = var_within_best * inv_span2
    var_delta_safe_out = var_delta_safe_span * inv_span2
    rec_gamma_scale = math.sqrt(max(var_delta_safe_out, 0.0)) / _LN2

    return {
        "delta_c": float(delta_out),
        "delta_raw": float(delta_raw_out),
        "var_delta": float(var_delta_out),
        "var_delta_safe": float(var_delta_safe_out),
        "recommended_gamma_scale": float(rec_gamma_scale),
        "modal_ambiguous": bool(modal_ambiguous),
        "pi0": float(pi0_best),
        "asym": float(asym_best),
        "competing_block_frac": float(competing_block_frac),
        "ambiguity_A": float(ambiguity_A),
        "ambiguity_B": float(ambiguity_B),
        "mode_separation": float(mode_sep),
        "n_modes": len(modes),
        "modes": [
            {
                "delta": float(m["delta"]) * inv_span,
                "ll": float(m["ll"]),
                "info": float(m["info"]) * (span * span),
                "pi0": float(m["pi0"]),
                "asym": float(m["asym"]),
                "weight": float(m["weight"]),
            }
            for m in modes
        ],
    }


# ---------------------------------------------------------------------------
# 4. Zero-SciPy Asymmetric Student-t -> Normal-Equivalent ASH Shrinkage
# ---------------------------------------------------------------------------


def _log_student_sf_one_sided(
    t_abs: np.ndarray,
    df: np.ndarray,
    *,
    n_threads: int = 0,
    use_native: bool = True,
) -> np.ndarray:
    """Fast exact zero-SciPy ``log P(T_df >= t_abs)`` without underflow at ``|t| = 250+``."""
    sf_two = np.asarray(
        t_sf_two_sided(t_abs, df, n_threads=n_threads, use_native=use_native),
        dtype=np.float64,
    )
    out = np.empty_like(sf_two)
    ok_direct = np.isfinite(sf_two) & (sf_two > 1e-290)
    if np.any(ok_direct):
        out[ok_direct] = np.log(sf_two[ok_direct]) - _LN2
    deep = ~ok_direct
    if np.any(deep):
        out[deep] = _log_student_tail(t_abs[deep], df[deep]) - _LN2
    return np.minimum(out, -_LN2)


def asymmetric_ash_shrink(
    beta_hat: np.ndarray,
    se_hat: np.ndarray,
    df_vec: np.ndarray,
    *,
    n_threads: int = 0,
    use_native: bool = True,
) -> dict[str, np.ndarray]:
    """Zero-SciPy Asymmetric Unimodal Scale-Mixture NPMLE Shrinkage.

    Converts Student-t evidence ``(|beta| / se, df)`` to exact normal-equivalent
    effective standard errors ``se_eff`` using QuickMAFFS's deep-tail zero-SciPy
    log Student-t tail (never underflowing even at ``|t| = 250+``), constructs an
    untruncated geometric half-normal scale grid ``[w_min, w_max]``, and runs the
    log-space asymmetric ASH EM solver (native C++20 when available, else exact
    pure-NumPy).

    Parameters
    ----------
    beta_hat : ndarray of shape (G,)
        Observed effect sizes (typically ``log2`` fold changes).
    se_hat : ndarray of shape (G,)
        Observed standard errors (same scale as ``beta_hat``).
    df_vec : ndarray of shape (G,)
        Effective degrees of freedom per gene (`>= 0.5`).
    n_threads : int, default=0
        OpenMP thread count.
    use_native : bool, default=True
        Use compiled C++20 ``libquickmaffs_manifold`` when available.

    Returns
    -------
    dict[str, np.ndarray]
        ``{"lfc_shrunk_log2", "post_sd_log2", "lfsr"}``, each matching broadcast shape.
    """
    beta = np.asarray(beta_hat, dtype=np.float64)
    se = np.asarray(se_hat, dtype=np.float64)
    df = np.asarray(df_vec, dtype=np.float64)
    orig_shape = np.broadcast_shapes(beta.shape, se.shape, df.shape)
    b_flat = np.broadcast_to(beta, orig_shape).ravel()
    s_flat = np.broadcast_to(se, orig_shape).ravel()
    d_flat = np.broadcast_to(df, orig_shape).ravel()
    G = int(b_flat.size)

    valid = (
        np.isfinite(b_flat)
        & np.isfinite(s_flat)
        & (s_flat > 1e-12)
        & np.isfinite(d_flat)
        & (d_flat >= 0.5)
    )
    if int(np.count_nonzero(valid)) < 10:
        return {
            "lfc_shrunk_log2": b_flat.copy().reshape(orig_shape),
            "post_sd_log2": s_flat.copy().reshape(orig_shape),
            "lfsr": np.full(orig_shape, 0.5, dtype=np.float64),
        }

    bv = b_flat[valid]
    sv = s_flat[valid]
    dv = d_flat[valid]
    t_abs = np.abs(bv) / sv

    log_p_one = _log_student_sf_one_sided(t_abs, dv, n_threads=n_threads, use_native=use_native)

    z_eq = np.empty_like(t_abs)
    normal_range = log_p_one > -50.0
    if np.any(normal_range):
        if use_native:
            p_norm = np.clip(np.exp(log_p_one[normal_range]), 1e-300, 0.5)
            z_eq[normal_range] = np.maximum(_norm_isf(p_norm, n_threads=n_threads), 0.0)
        else:
            z_eq[normal_range] = np.fromiter(
                (max(_neg_ndtri_exp(float(lp)), 0.0) for lp in log_p_one[normal_range]),
                dtype=np.float64,
                count=int(np.count_nonzero(normal_range)),
            )
    extreme = ~normal_range
    if np.any(extreme):
        lp_ext = np.maximum(log_p_one[extreme], -1e6)
        z_eq[extreme] = np.fromiter(
            (_neg_ndtri_exp(float(lp)) for lp in lp_ext),
            dtype=np.float64,
            count=lp_ext.size,
        )

    # P0 #5: Exact smooth derivative-matched t -> 0 limit:
    #   se_eff(t -> 0) = s * phi(0) / f_t(0; df) = s * exp(lgamma(df/2) - lgamma((df+1)/2) + 0.5*log(df/2))
    # Remove any artificial upper SE cap so extreme low-df tails (e.g. t=250, df=1 -> se_eff=82.843*s)
    # preserve exact Student-t -> normal equivalence!
    def _df_zero_scale(nu: float) -> float:
        if not math.isfinite(nu) or nu >= 1e6:
            return 1.0 + (0.25 / nu if math.isfinite(nu) and nu > 0.0 else 0.0)
        return math.exp(math.lgamma(0.5 * nu) - math.lgamma(0.5 * (nu + 1.0)) + 0.5 * math.log(0.5 * nu))

    df_scale_0 = np.fromiter(
        (_df_zero_scale(float(nu)) for nu in dv),
        dtype=np.float64,
        count=dv.size,
    )
    ratio_z = np.zeros_like(bv)
    nz = z_eq > 1e-6
    np.divide(np.abs(bv), z_eq, out=ratio_z, where=nz)
    se_eff = np.where(nz, np.maximum(sv, ratio_z), sv * df_scale_0)

    w_min = max(float(np.quantile(se_eff, 0.05)) / 2.0, 1e-4)
    # Overflow-safe excess spread via hypot-free scaling
    scale_b = max(float(np.max(np.abs(bv))), float(np.max(se_eff)), 1.0)
    excess_sc = np.maximum((bv / scale_b) ** 2 - (se_eff / scale_b) ** 2, 0.0)
    max_excess_sd = scale_b * math.sqrt(float(np.max(excess_sc)))
    w_max = max(2.0 * max(max_excess_sd, w_min), 4.0 * w_min)
    n_grid = int(np.clip(math.ceil(math.log(w_max / w_min) / math.log(math.sqrt(2.0))) + 1, 6, 32))
    w_grid = np.geomspace(w_min, w_max, n_grid)

    post_mean, post_sd, lfsr_v = asymmetric_ash_em(
        bv,
        se_eff,
        w_grid,
        max_iter=400,
        tol=1e-7,
        n_threads=n_threads,
        use_native=use_native,
    )

    out_mean = np.zeros(G, dtype=np.float64)
    out_sd = s_flat.copy()
    out_lfsr = np.ones(G, dtype=np.float64)
    out_mean[valid] = post_mean
    out_sd[valid] = post_sd
    out_lfsr[valid] = lfsr_v
    return {
        "lfc_shrunk_log2": out_mean.reshape(orig_shape),
        "post_sd_log2": out_sd.reshape(orig_shape),
        "lfsr": out_lfsr.reshape(orig_shape),
    }
