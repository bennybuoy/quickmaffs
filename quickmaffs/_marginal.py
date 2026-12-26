"""Marginal survival and fixed-dispersion splicing options shared with native R.

These explicitly selected estimators omit frailty and across-feature moderation.
"""
import numpy as np

from ._identifiers import factor_ids
from ._special import t_sf_two_sided
from .exact_inference import DonorEvidence
from .inference import bh_adjust


def _units(ids, samples):
    units, index = factor_ids(samples if ids is None else ids, "clusters")
    if len(units) < 2:
        raise ValueError("At least two independent units are required")
    return units, index


def marginal_survival(y, time, status, z, mode, groups, features, samples,
                      return_donor_evidence=True):
    """Breslow or pooled-IPCW partial likelihood with cluster sandwich errors."""
    from .plugins.survival import fit_finegray_single
    from .survival_backend import el_spa_cr2

    if not np.isin(status, range(2 if mode == "cox" else 3)).all() or not np.any(status == 1):
        raise ValueError("Invalid event codes or no observed primary event")
    units, index = _units(groups, samples)
    h = len(units)
    g = len(y)
    scores = np.full((h, g), np.nan)
    beta, se, ll = np.full((3, g), np.nan)
    for i, row in enumerate(y):
        design = row[:, None] if z is None else np.column_stack((row, z))
        fit = fit_finegray_single(design, time, status, backend="native")
        beta[i], ll[i] = fit["beta"][0], fit["loglik"]
        if not fit["converged"]:
            continue
        try:
            bread = np.linalg.inv(fit["hessian"])
        except np.linalg.LinAlgError:
            continue
        e = np.bincount(index, weights=fit["u_fg"] @ bread[:, 0], minlength=h)
        scores[:, i] = e + beta[i]/h
        se[i] = np.sqrt(e @ e * h / (h - 1))
    testable = np.isfinite(se) & (se > 0)
    df = np.full(g, float(h-1))
    stat = np.divide(beta, se, out=np.full(g, np.nan), where=testable)
    p = t_sf_two_sided(stat, df)
    spa = np.full(g, np.nan)
    if testable.any():
        spa[testable] = el_spa_cr2(scores[:, testable], eb_mode="none", c_u=1.5,
                                   skew_calibration=False)["p_el_spa"]
    out = dict(beta=beta, se=se, se_comp=se, t_stat=stat, df_eff=df,
               testable=testable, p_raw=p, p_comp=p, q_comp=bh_adjust(p),
               loglik=ll, p_el_spa=spa, estimator="marginal")
    out["log_hr" if mode == "cox" else "log_shr"] = beta
    if return_donor_evidence:
        out["donor_evidence"] = DonorEvidence(units, scores, features, modality="survival")
    return out


def fixed_splicing(y, totals, x, contrast, method, introns, groups, features,
                   samples, return_donor_evidence, phi, n_threads=1):
    """Fixed-phi profile deviance, guarded by the donor CR2 variance ratio."""
    from .plugins.splicing import _bb_ql_profile_dispatch
    from .splicing_backend import splicing_ql_cm_v3_native

    units, ids = _units(groups, samples)
    g, n = y.shape
    p = x.shape[1]
    if (p >= n or np.linalg.matrix_rank(x) != p or not np.any(contrast)
            or not np.isfinite(y).all() or (y < 0).any()):
        raise ValueError("Expected finite counts and full-rank design with residual df")
    dual = x @ np.linalg.solve(x.T @ x, contrast)
    if p == 2 and contrast[0] == 0 and np.all(x[:, 0] == 1) and len(np.unique(x[:, 1])) == 2:
        z = x[:, 1] - x[:, 1].mean()
        q = np.column_stack((np.full(n, 1/np.sqrt(n)), z/np.linalg.norm(z)))
    else:
        basis = np.linalg.qr(contrast[:, None], mode="complete")[0]
        q = np.linalg.qr(x @ np.roll(basis, -1, axis=1))[0]
    if q[:, -1] @ dual < 0:
        q[:, -1] *= -1
    q0 = q[:, :-1]
    if method == "ql_cm" and introns is not None:
        _, original = factor_ids(introns, "intron_cluster_ids")
        # Number the groups by first occurrence to match per-group phi.
        order = np.argsort(np.unique(original, return_index=True)[1])
        group = np.argsort(order)[original]
        ix = np.argsort(group, kind="stable")
        rev = np.argsort(ix)
        offsets = np.r_[0, np.bincount(group).cumsum()]
        if np.any(np.diff(offsets) < 2):
            raise ValueError("Each intron group needs at least two junctions")
        counts = np.add.reduceat(y[ix], offsets[:-1], axis=0)
        if totals is not None and not np.array_equal(totals, counts[group]):
            raise ValueError("Inconsistent intron totals")
    elif method == "ql_bb" and totals is not None:
        counts = totals
        if (counts < y).any() or not np.isfinite(counts).all():
            raise ValueError("Invalid inclusion totals")
    else:
        raise ValueError("Supply intron groups for ql_cm or totals for ql_bb")
    dispersion = np.broadcast_to(np.asarray(phi, float), (len(counts),))
    if not np.isfinite(dispersion).all() or (dispersion < 0).any():
        raise ValueError("Expected finite non-negative phi")
    if method == "ql_cm":
        r = splicing_ql_cm_v3_native(y[ix], counts, offsets, q, q0, dispersion, ids,
                                       len(units), want_pi_full=True, n_threads=n_threads)
        null, full, ok = (r[key][group] for key in ("cl_dev_null", "cl_dev_full", "cl_conv"))
        pi, df, ratio, dd, scores = (r[key][rev] for key in
            ("j_pi_full", "j_df_hc2", "j_r_hc2", "j_dd_add", "j_cl_scores"))
    else:
        r = _bb_ql_profile_dispatch(y, counts, q, q0, dispersion, None, None, None,
                                    ids, len(units), 50, 1e-11, True, False, "native", n_threads)
        null, full, pi, df, ratio, scores = (r[key] for key in
            ("dev_null", "dev_full", "psi_full", "df_hc2_null", "r_hc2_null", "cluster_scores"))
        ok = r["conv_null"] & r["conv_full"]
        dd = null-full
    delta = pi @ dual
    stat = np.sign(delta)*np.sqrt(np.maximum(0, dd)/np.maximum(1, ratio))
    ok = ok & np.isfinite(stat) & np.isfinite(df) & (df > 0)
    raw = np.full(g, np.nan)
    raw[ok] = t_sf_two_sided(stat[ok], df[ok])
    out = dict(delta_psi=delta, dev_null=null, dev_full=full, df_eff=df, t_stat=stat,
               testable=ok, p_raw=raw, q_bh=bh_adjust(raw), phi=dispersion)
    if return_donor_evidence:
        out["donor_evidence"] = DonorEvidence(units, scores.T, features, modality="splicing")
    return out
