"""Fixed-weight sensitivity and orthogonal adjustment (native ABI 1).

Effects, scale shifts and offsets supplied to the sensitivity functions must
share units. Use unshrunk estimates and raw RSS from the same working fit.
Estimated prior parameters give plug-in inference. These functions do not
reconstruct geometry from moderated SEs or implement CR2 or robust EB.

Use weighted_geometry and sensitivity_bounds to assess omitted confounding
without choosing proxies. benchmark_covariates compares observed blocks at
1x, 2x and 3x by default. For adjustment, supply prespecified negative
controls as z to orthogonal_latent. No genes are selected automatically.

Build from the checkout root before use with
    gcc -std=c99 -O3 -Wall -Wextra -Werror -fPIC -shared -fopenmp \
        native/quickmaffs_causal_sens.c -lm -o native/libquickmaffs_causal_sens.so
"""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache

import numpy as np

from ._native_loader import load_native_library

_ABI = 1
_U, _L, _D, _P = ct.c_uint32, ct.c_uint64, ct.c_double, ct.c_void_p
_STATUS = np.array(
    [
        "OK",
        "BAD_INPUT",
        "ALIAS",
        "WEAK_IDENTIFICATION",
        "INSUFFICIENT_DF",
        "NO_ANCHOR",
        "DEGENERATE",
        "NO_CONVERGENCE",
        "UNBOUNDED",
        "UNSUPPORTED",
        "UNIDENTIFIED",
    ]
)
_MODES = ("wls", "precision_only", "control_ruv", "bounded_proxy", "dml")
_ALLOW_UNCALIBRATED_GENE_SPLIT = 1 << 16
_UNCALIBRATED = 16


def _record(fields, integers="", pairs=""):
    return np.dtype(
        [(k, "f8", (2,)) if k in pairs.split() else (k, "f8") for k in fields.split()]
        + [(k, "u4") for k in integers.split()],
        align=True,
    )


_INPUT = _record("theta rss info df d0 s02 a b mult mu gamma q alpha", "mode evidence")
_OUTPUT = _record(
    "bias se nu point_lo point_hi rv_q rv_diag rv_box p gamma_star conf_star witness_b",
    "status flags",
    "p gamma_star conf_star",
)
_DETAILS = _record(
    "a b margin scale_bound_star lower upper short_gamma long_gamma log_p joint_margin",
    pairs="short_gamma long_gamma joint_margin",
)
_OPTIONS = _record("tau_min scale_bound mult_y")
_GEOM = _record("theta rss info df x y", "status block_rank")


def _fields(kind, names):
    return [(key, kind) for key in names.split()]


class _CoupledConfig(ct.Structure):
    _fields_ = (
        _fields(_D, "pi_z r_y_max winsor_lo winsor_hi")
        + _fields(_L, "g_total")
        + _fields(_U, "coupled_flags reserved")
    )


_COUPLED = np.dtype(
    [("base", _OUTPUT)]
    + _fields("f8", "t_adj_lo s02_contracted s02_lo s02_hi d0_lo d0_hi d0_worst s02_worst"),
    align=True,
)


class _LatIn(ct.Structure):
    _fields_ = (
        _fields(_L, "g n p m seed")
        + _fields(_U, "mode k folds min_df")
        + _fields(_D, "min_overlap ridge noise_op delta")
        + _fields(_P, "y x t z w signal_cap fold")
    )


class _LatOut(ct.Structure):
    _fields_ = _fields(_P, "theta se df p rss info overlap bias_cap scores status evidence")


class _LatDetails(ct.Structure):
    _fields_ = _fields(_P, "cluster unadjusted lower_overlap sigma_k eta")


@lru_cache(None)
def _lib():
    lib = load_native_library("quickmaffs_causal_sens", env_var="QUICKMAFFS_CAUSAL_SENS_SO")
    if lib is None:
        raise RuntimeError("Build the quickmaffs_causal_sens library first")
    lib.qm_sensitivity_ex_c.argtypes = [_U, _L, _P, _P, _U, _P, _P]
    lib.qm_geometry_c.argtypes = [_U, ct.POINTER(_LatIn), _P, _P, _P, _U]
    lib.qm_latent_ex_c.argtypes = [
        _U,
        ct.POINTER(_LatIn),
        ct.POINTER(_LatOut),
        _U,
        ct.POINTER(_LatDetails),
    ]
    lib.qm_thin_c.argtypes = [_L, _L, _P, _P, _D, _L, _P, _U]
    return lib


def _ptr(x):
    return None if x is None else x.ctypes.data_as(_P)


def _check(code):
    if code:
        raise ValueError(f"causal_sens native input rejected ({_STATUS[code]})")


def _uint(x):
    if not isinstance(x, (int, np.integer)) or not 0 <= x < 2**32:
        raise ValueError("expected an unsigned 32-bit integer")
    return int(x)


def _array(x, ndim=1):
    a = np.require(np.asarray(x, dtype=np.float64), requirements=["C", "A"])
    if a.ndim != ndim or not np.isfinite(a).all():
        raise ValueError(f"expected a finite {ndim}-dimensional array")
    return a


def _design(y, x, w):
    y = _array(np.atleast_2d(y), 2)
    g, n = y.shape
    x = _array(np.ones((n, 1)) if x is None else x, 2)
    if not g or not n or x.shape[0] != n:
        raise ValueError("expected genes by samples and samples by covariates")
    if w is not None:
        w = _array(np.broadcast_to(w, y.shape), 2)
        if np.any(w <= 0):
            raise ValueError("weights must be positive")
    return y, x, w


def weighted_geometry(y, design, contrast, *, weights=None, omit=None, n_threads=0):
    """Fit a contrast. Omit lists all nuisance column indices in one benchmark block."""
    y, x, w = _design(y, design, weights)
    c = _array(contrast)
    g, n = y.shape
    if c.size != x.shape[1]:
        raise ValueError("contrast length must equal design width")
    mask = None
    if omit is not None:
        mask = np.zeros(c.size, np.uint8)
        mask[np.atleast_1d(omit)] = 1
    data = _LatIn(g, n, c.size, y=_ptr(y), x=_ptr(x), w=_ptr(w))
    out = np.empty(g, _GEOM)
    _check(_lib().qm_geometry_c(_ABI, data, _ptr(c), _ptr(mask), _ptr(out), _uint(n_threads)))
    result = {key: out[key] for key in out.dtype.names}
    result.update(
        status_name=_STATUS[out["status"]],
        rss_raw=out["rss"],
        contrast_info=out["info"],
        df_residual=out["df"],
        df_prior=0.0,
        s2_prior=0.0,
        moderation_kind="wls",
    )
    return result


def sensitivity_bounds(
    theta,
    rss_raw=None,
    contrast_info=None,
    df_residual=None,
    *,
    df_prior=None,
    s2_prior=None,
    a=0.0,
    b=0.0,
    q=1.0,
    alpha=0.05,
    mu_scale=0.0,
    gamma_scale=0.0,
    tau_min=0.0,
    scale_bound=0.0,
    conf_grid=None,
    frontier=True,
    n_threads=0,
    _benchmark=None,
):
    """Broadcast scenarios over raw geometry or a weighted_geometry result.

    rv_q gives the equal-strength partial R² needed to remove fraction q
    of the effect. rv_alpha_diag and rv_alpha_box give finite-sample
    significance thresholds for equal and independently bounded strengths.
    gamma_star uses [0,a] by [0,b]. conf_star uses a square at gamma_scale.
    Both are returned with numerical brackets. The p-value uses the fixed
    pair and stops at the first direction reversal. frontier=False skips the
    Gaussian root searches for large tables. margin is the zero-scale
    adverse margin. joint_margin and witness_b refer to gamma_scale when
    frontier=True. Check status before inference.
    """
    src, op = _sensitivity_inputs(
        theta, rss_raw, contrast_info, df_residual, df_prior, s2_prior, a, b, q, alpha,
        mu_scale, gamma_scale, tau_min, scale_bound, conf_grid, frontier, _benchmark,
    )
    shape = src.shape
    out, det = np.empty(shape, _OUTPUT), np.empty(shape, _DETAILS)
    _check(
        _lib().qm_sensitivity_ex_c(
            _ABI, src.size, _ptr(src), _ptr(out), _uint(n_threads), _ptr(op), _ptr(det)
        )
    )
    return _sensitivity_result(out, det)


def _sensitivity_inputs(
    theta, rss_raw, contrast_info, df_residual, df_prior, s2_prior, a, b, q, alpha,
    mu_scale, gamma_scale, tau_min, scale_bound, conf_grid, frontier, _benchmark,
):
    if isinstance(theta, dict):
        fit = theta
        if fit.get("moderation_kind", "wls") not in ("wls", "conjugate", "fixed_prior"):
            raise ValueError("unsupported moderation or covariance model")
        theta, rss_raw, contrast_info, df_residual = (
            fit[k] for k in ("theta", "rss_raw", "contrast_info", "df_residual")
        )
        if df_prior is None:
            df_prior = fit.get("df_prior")
        if s2_prior is None and fit.get("moderation_kind") != "wls":
            s2_prior = fit.get("s2_prior")
    if any(v is None for v in (rss_raw, contrast_info, df_residual)):
        raise ValueError("raw RSS, contrast information and residual df are required")
    if df_prior is None:
        df_prior = 0.0
    if s2_prior is None:
        if np.any(np.asarray(df_prior) != 0):
            raise ValueError("missing prior variance")
        s2_prior = 0.0
    kd, ky = (1.0, 1.0) if _benchmark is None else _benchmark
    vals = [
        theta,
        rss_raw,
        contrast_info,
        df_residual,
        df_prior,
        s2_prior,
        a,
        b,
        kd,
        mu_scale,
        gamma_scale,
        q,
        alpha,
        tau_min,
        scale_bound,
        ky,
    ]
    if conf_grid is not None:
        vals = [np.asarray(val)[..., None] for val in vals]
        vals[6] = vals[7] = _array(conf_grid)
    vals = np.broadcast_arrays(*vals)
    shape = vals[0].shape
    src, op = np.empty(shape, _INPUT), np.empty(shape, _OPTIONS)
    for name, val in zip(_INPUT.names[:-2], vals):
        src[name] = val
    src["mode"] = int(not frontier) | (2 if _benchmark is not None else 0)
    src["evidence"] = 0
    for name, val in zip(_OPTIONS.names, vals[-3:]):
        op[name] = val
    return src, op


def _sensitivity_result(out, det):
    res = {key: arr[key] for arr in (out, det) for key in arr.dtype.names}
    for key in ("p", "gamma_star", "conf_star", "short_gamma", "long_gamma", "joint_margin"):
        res[key + "_bracket"] = res[key]
        res[key] = res[key].mean(axis=-1)
    res.update(
        status_name=_STATUS[out["status"]],
        rv_alpha_diag=res["rv_diag"],
        rv_alpha_box=res["rv_box"],
        short_df=res["nu"] + 1,
        saturated=(res["flags"] & 1) != 0,
        short_gamma_star=res["short_gamma"],
        long_gamma_star=res["long_gamma"],
    )
    return res


def coupled_sensitivity_bounds(
    theta,
    rss_raw=None,
    contrast_info=None,
    df_residual=None,
    *,
    df_prior=None,
    s2_prior=None,
    a=0.0,
    b=0.0,
    q=1.0,
    alpha=0.05,
    mu_scale=0.0,
    gamma_scale=0.0,
    tau_min=0.0,
    scale_bound=0.0,
    conf_grid=None,
    frontier=True,
    n_threads=0,
    pi_z=0.0,
    r_y_max=None,
    winsor_tail_p=(0.0, 0.0),
    panel_mode=False,
    g_total=0,
):
    """Bound sensitivity when an omitted variable changes a log-F prior.

    Supply the short fit as for sensitivity_bounds. pi_z bounds the fraction
    of shifted genes. The genome-wide cap is max(r_y_max, b), replacing b
    by the trial strength during robustness searches. A zero prior df keeps
    the fit unmoderated. Set frontier=False for genome-wide screening.

    Summary mode uses a trimmed mean and g_total genes (0 for an infinite
    population). Panel mode takes one row per gene and uses Winsorised
    order statistics of log(RSS/df) + log(df/2) - digamma(df/2). The model
    holds this df correction and the sampling variance fixed as RSS falls.
    Pass the observed prior explicitly, fitted on the same panel.

    d0_worst and s02_worst maximise SE at the specified pair. s02_lo and
    s02_hi are conditional on d0_worst. t_adj_lo clips at sign reversal.
    Use p_coupled_hi for the upper tail bound, which can come from another
    prior. The p field is the bracket midpoint, as in sensitivity_bounds.
    Robustness thresholds can plateau, particularly above pi_z=0.5 in
    summary mode. Check status before interpreting any row.
    """
    if not isinstance(g_total, (int, np.integer)) or not 0 <= g_total < 2**64:
        raise ValueError("g_total must be an unsigned 64-bit integer")
    lo, hi = winsor_tail_p
    cfg = _CoupledConfig(pi_z, 0 if r_y_max is None else r_y_max, lo, hi, int(g_total),
                         int(bool(panel_mode)), 0)
    src, op = _sensitivity_inputs(
        theta, rss_raw, contrast_info, df_residual, df_prior, s2_prior, a, b, q, alpha,
        mu_scale, gamma_scale, tau_min, scale_bound, conf_grid, frontier, None,
    )
    if panel_mode and (src.ndim != 1 or conf_grid is not None):
        raise ValueError("panel_mode requires one vector of genes without conf_grid")
    out, det = np.empty(src.shape, _COUPLED), np.empty(src.shape, _DETAILS)
    run = _lib().qm_causal_sens_coupled_c
    run.argtypes = [_U, _L, _P, ct.POINTER(_CoupledConfig), _P, _P, _P, _U]
    _check(run(_ABI, src.size, _ptr(src), cfg, _ptr(op), _ptr(out), _ptr(det), _uint(n_threads)))
    res = _sensitivity_result(out["base"], det)
    res.update({key: out[key] for key in _COUPLED.names[1:]})
    res.update(
        rv_alpha_diag_coupled=res["rv_diag"],
        rv_alpha_box_coupled=res["rv_box"],
        p_coupled_hi=res["p_bracket"][..., 1],
    )
    return res


def benchmark_covariates(
    y, design, contrast, blocks, *, weights=None, multiples=(1, 2, 3), n_threads=0, **options
):
    """Formal conditional projection bounds. Pass a mapping of names to column groups.

    Multiples may be scalars or (k_D,k_Y) pairs. Unrestricted treatment
    benchmarks and zero-rank blocks cannot win the finite-margin comparison.
    """
    rows = []
    for name, indices in blocks.items():
        geo = weighted_geometry(
            y, design, contrast, weights=weights, omit=indices, n_threads=n_threads
        )
        for multiple in multiples:
            kd, ky = (multiple, multiple) if np.isscalar(multiple) else multiple
            if not (kd > 0 and ky > 0):
                raise ValueError("benchmark multiples must be positive")
            row = sensitivity_bounds(
                geo,
                a=geo["x"],
                b=geo["y"],
                _benchmark=(kd, ky),
                frontier=False,
                n_threads=n_threads,
                **options,
            )
            row.update(
                name=name,
                k_d=kd,
                k_y=ky,
                x=geo["x"],
                y=geo["y"],
                block_rank=geo["block_rank"],
                conservative=geo["block_rank"] > 1,
            )
            row["status_name"] = np.where(
                geo["status"],
                geo["status_name"],
                np.where(geo["block_rank"] == 0, "UNAVAILABLE", row["status_name"]),
            )
            rows.append(row)
    if not rows:
        raise ValueError("empty benchmark table")
    scores = np.stack([np.where(r["status_name"] == "OK", r["margin"], -np.inf) for r in rows])
    win = np.where(np.isfinite(scores.max(axis=0)), scores.argmax(axis=0), -1)
    return {
        "table": rows,
        "winner_index": win,
        "winner": np.array([r["name"] for r in rows] + [None], dtype=object)[win],
    }


def orthogonal_latent(
    y,
    treatment,
    x=None,
    z=None,
    *,
    mode="control_ruv",
    allow_uncalibrated_gene_split=False,
    k=1,
    weights=None,
    min_overlap=0.01,
    min_df=1,
    noise_op=None,
    signal_cap=None,
    delta=0.0,
    fold=None,
    clusters=None,
    folds=5,
    ridge=1.0,
    seed=42,
    n_threads=0,
):
    """Fit G by N outcomes, nuisance X (default intercept) and N by M controls.

    Passing z to control_ruv declares independent, treatment-null anchors
    spanning the nuisance space. These assumptions cannot be checked from
    the matrix alone. Missing anchors or collinearity with treatment withhold
    adjusted inference. Use mode="wls" for an explicit unadjusted fit.

    precision_only preserves the restricted slope but can inflate rejection
    rates. Diagnostic replay requires allow_uncalibrated_gene_split=True.
    Use status to check replay success. Its p-values are uncalibrated and
    testable is always false. bounded_proxy needs
    bounds in whitened units. dml requires pretreatment proxies, cross-fits
    by independent unit and reports asymptotic sandwich inference. Set
    ridge=None for nested tuning. Cluster scores are supported only in DML.
    Scores refer to the first weight profile and are unavailable in DML.
    """
    mode = mode.lower()
    idx = _MODES.index(mode)
    if mode == "precision_only":
        if allow_uncalibrated_gene_split is not True:
            raise ValueError(
                "precision_only is disabled because gene splitting cannot prevent "
                "co-expression leakage. Supply prespecified negative controls to "
                "control_ruv or use sensitivity_bounds. For diagnostic replay only, "
                "pass allow_uncalibrated_gene_split=True."
            )
        idx |= _ALLOW_UNCALIBRATED_GENE_SPLIT
    y, x, w = _design(y, x, weights)
    g, n = y.shape
    t = _array(treatment)
    z = _array(np.empty((n, 0)) if z is None else z, 2)
    if t.size != n or z.shape[0] != n:
        raise ValueError("sample counts must match")
    if mode == "wls" or (mode == "dml" and not z.shape[1]):
        k = 0
    if _uint(k) > n:
        raise ValueError("factor rank exceeds sample count")
    if signal_cap is not None:
        signal_cap = _array(np.broadcast_to(signal_cap, (g,)))
    if mode != "dml" and (clusters is not None or fold is not None):
        raise ValueError("folds and clusters require DML")
    if mode == "dml":

        def encode(values):
            labels = np.asarray(values)
            if labels.shape != (n,) or (
                labels.dtype.kind in "fc" and not np.isfinite(labels).all()
            ):
                raise ValueError("expected complete sample labels")
            return np.unique(labels, return_inverse=True)[1].astype(np.int32)

        clusters = encode(np.arange(n) if clusters is None else clusters)
        if fold is None:
            units = int(clusters.max()) + 1
            folds = min(_uint(folds), units)
            if folds < 2:
                raise ValueError("need at least two independent units")
            fold = np.random.default_rng(seed).permutation(units)[clusters] % folds
        fold = encode(fold)
        folds = int(fold.max()) + 1
    inp = _LatIn(
        g,
        n,
        x.shape[1],
        z.shape[1],
        seed,
        idx,
        k,
        _uint(folds),
        _uint(min_df),
        min_overlap,
        -1 if ridge is None else ridge,
        np.nan if noise_op is None else noise_op,
        delta,
        *map(_ptr, (y, x, t, z, w, signal_cap, fold)),
    )
    res = {key: np.empty(g) for key, _ in _LatOut._fields_ + _LatDetails._fields_[1:]}
    res.update(
        scores=np.empty((n, k)), status=np.empty(g, np.uint32), evidence=np.empty(g, np.uint32)
    )
    out = _LatOut(*[_ptr(res[key]) for key, _ in _LatOut._fields_])
    extra = _LatDetails(_ptr(clusters), *[_ptr(res[key]) for key, _ in _LatDetails._fields_[1:]])
    _check(_lib().qm_latent_ex_c(_ABI, inp, out, _uint(n_threads), extra))
    uncalibrated = (res["evidence"] & _UNCALIBRATED) != 0
    res.update(
        status_name=_STATUS[res["status"]],
        high_vif=(res["evidence"] & 2) != 0,
        uncalibrated=uncalibrated,
        testable=(res["status"] == 0) & ~uncalibrated,
        fold=fold,
        mode=mode,
        moderation_kind={
            "dml": "asymptotic",
            "bounded_proxy": "bounded_proxy",
            "precision_only": "uncalibrated_gene_split",
        }.get(mode, "wls"),
        rss_raw=res["rss"],
        contrast_info=res["info"],
        df_residual=res["df"],
    )
    return res


def thin_counts(counts, phi=0.0, *, fraction=0.5, offset=0.0, seed=42, n_threads=0):
    """Poisson/binomial or NB/beta-binomial splitting, conditional on known dispersion.

    Independence requires correct dispersion and independent entries. Keep
    control selection and normalisation separate between the two splits.
    """
    counts = _array(counts, 2)
    if np.any((counts < 0) | (counts >= 2**53) | (counts != np.floor(counts))):
        raise ValueError("expected exactly representable nonnegative integer counts")
    counts = counts.astype(np.uint64)
    g, n = counts.shape
    phi = _array(np.broadcast_to(phi, (g,)))
    train = np.empty_like(counts)
    _check(
        _lib().qm_thin_c(
            g, n, _ptr(counts), _ptr(phi), fraction, seed, _ptr(train), _uint(n_threads)
        )
    )
    return {
        "train": train,
        "test": counts - train,
        "phi_test": phi / (1 - fraction),
        "offset_test": np.asarray(offset) + np.log1p(-fraction),
    }


def proxy_sensitivity_curve(y, treatment, x=None, z=None, *, noise_grid, signal_grid, **kwargs):
    """Evaluate explicit hypothetical error and signal caps without choosing a bound.

    Each entry is a conditional bounded_proxy result. Only a justified
    scenario can be used for inference. The returned axes are noise,
    signal and gene, in that order.
    """
    noise = _array(noise_grid)
    signals = _array(signal_grid)
    if not noise.size or not signals.size or np.any(noise < 0) or np.any(signals < 0):
        raise ValueError("provide nonempty grids of nonnegative caps")
    keys = ("bias_cap", "lower_overlap", "theta", "p", "status_name")
    rows = []
    for e in noise:
        row = []
        for cap in signals:
            fit = orthogonal_latent(
                y, treatment, x, z, mode="bounded_proxy", noise_op=e, signal_cap=cap, **kwargs
            )
            row.append({k: fit[k] for k in keys})
        rows.append(row)
    return dict(
        noise_grid=noise,
        signal_grid=signals,
        sensitivity_only=True,
        **{k: np.array([[v[k] for v in row] for row in rows]) for k in keys},
    )
