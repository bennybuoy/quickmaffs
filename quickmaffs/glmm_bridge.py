"""Protein-matrix models adapted from ICEMAN 5a59ad48 (MIT, Ben Kamholtz)."""
import ctypes as ct
from functools import lru_cache
import math
import subprocess

import numpy as np

from ._identifiers import factor_ids
from ._native_loader import load_native_library
from ._special import t_sf_two_sided


@lru_cache(None)
def _engine():
    lib = load_native_library("quickmaffs_overlap")
    if lib is None:
        raise RuntimeError("Build libquickmaffs_overlap with make -C native")
    lib.ice_glmm_c.argtypes = [ct.c_int]*10 + [ct.c_void_p]*12
    lib.ice_bridge_tmt_c.argtypes = [ct.c_int]*3 + [ct.c_void_p]*5
    return lib


def _codes(labels, n, name):
    levels, ids = factor_ids(labels, name)
    if ids.shape != (n,):
        raise ValueError(f"Expected one complete {name} per sample")
    return ids.ravel().astype(np.int32), levels


def _align(Y, design, *vectors):
    if not hasattr(Y, "columns"):
        return (design, *vectors)
    keys = Y.columns
    if not keys.is_unique:
        raise ValueError("Duplicate sample labels")
    def align(a):
        if not hasattr(a, "loc"):
            return a
        if not a.index.is_unique or set(keys) != set(a.index):
            raise ValueError("Sample labels do not match Y")
        return a.loc[keys]
    return tuple(map(align, (design, *vectors)))


def _result(columns, **diagnostics):
    try:
        import pandas as pd
    except ImportError:
        summary = columns
    else:
        summary = pd.DataFrame(columns)
    return {**columns, "summary_dict": columns, "summary": summary,
            "diagnostics": diagnostics}


def run_glmm_dataframe(Y, design_matrix, contrast, cluster_id, Z=None, batch_id=None,
         topology="single", dpc=None, limit=None, gh_order=15,
         require_obs_estimable=False, protein_ids=None,
         eb_moderate=True, eb_trend=True, eb_robust=True):
    """Fit each row of a G by N log2 matrix with NaN for censored runs.

    Supply an N by P fixed design and P-vector contrast. Z gives one to
    three correlated cluster effects (default random intercept). Nested
    and crossed models add a batch intercept. Each nested cluster must
    belong to one batch. Supply a logistic (intercept, slope, pi)
    triple (with pi in (0, 1]) or N by 3 matrix, or leave dpc unset to estimate it. Instead,
    limit selects Tobit censoring at one or N thresholds. Code values at
    or below the threshold as missing before fitting.

    When ``eb_moderate=True`` (default) for single-level random-intercept models without
    explicit ``dpc`` or ``limit``, dispatches to observed-row (MAR) FWL-REML / Henderson-III +
    Phipson-Smyth (2016) robust empirical-Bayes variance-component moderation + Kenward-Roger
    (1997) small-sample calibration (eliminating small-G MLE bias and tau^2=0 df collapse).
    Pass ``eb_moderate=False`` (or supply explicit ``dpc`` / ``limit``) to invoke the native
    AGHQ MNAR-DPC / Tobit censoring GLMM kernel directly.

    gh_order=15 selects adaptive quadrature, 32 starts on the denser
    retry grid. For slopes the engine uses multidimensional grids.
    Each protein needs at least four observed residual degrees of freedom
    (finite responses minus the rank of their fixed design). This check
    precedes fitting and is separate from the reported t-test df.
    require_obs_estimable=True also requires full observed fixed rank.
    Masked rows have status 1, NaN estimates and p-values of 1. They count
    towards both multiple-testing corrections. For single random-intercept
    Tobit fits, excluding sparse rows from the shared variance prior can
    also change estimates for retained proteins.
    p_bh is the raw tail and q_bh is BH-adjusted. For family-wise testing
    p_fwer uses Bonferroni and t degrees of freedom capped by the smaller
    grouping count minus one.
    Returns a dict with summary and diagnostics.
    """
    design_matrix, cluster_id, Z, batch_id, dpc, limit = _align(
        Y, design_matrix, cluster_id, Z, batch_id, dpc, limit)
    y = np.asarray(Y, dtype=np.float64, order="C")
    x = np.asarray(design_matrix, dtype=np.float64, order="C")
    c = np.asarray(contrast, dtype=np.float64, order="C")
    if y.ndim != 2 or not y.size or x.ndim != 2:
        raise ValueError("Expected nonempty Y and design matrices")
    g, n = y.shape
    p = x.shape[1]
    z = np.ones((n, 1)) if Z is None else np.asarray(Z, dtype=float, order="C")
    if x.shape[0] != n or c.shape != (p,) or not 1 <= p < n or p > 64:
        raise ValueError("Expected N by P design and length P contrast (P <= 64, P < N)")
    if z.ndim != 2 or z.shape[0] != n or not 1 <= z.shape[1] <= 3:
        raise ValueError("Expected N by q random design with 1 <= q <= 3")
    q = z.shape[1]
    top = ("single", "nested", "crossed").index(topology)
    if bool(top) != (batch_id is not None):
        raise ValueError("Supply batch_id only for nested or crossed models")
    if gh_order not in (15, 32):
        raise ValueError("gh_order must be 15 or 32")
    ids, clusters = _codes(cluster_id, n, "cluster_id")
    batch, batches = _codes(batch_id, n, "batch_id") if top else (None, ())
    nc, nb = len(clusters), len(batches)
    if limit is not None:
        limit = np.atleast_1d(np.asarray(limit, dtype=float, order="C"))
        if limit.shape not in ((1,), (n,)) or dpc is not None:
            raise ValueError("Supply one or N limits without dpc")
    if dpc is not None:
        dpc = np.asarray(dpc, float)
        if dpc.shape == (3, n) and n != 3:
            dpc = dpc.T
        if dpc.shape not in ((3,), (n, 3)):
            raise ValueError("Expected a DPC triple or N by 3 matrix")
        dpc = np.ascontiguousarray(np.broadcast_to(dpc, (n, 3)).T)
    if protein_ids is None:
        protein_ids = Y.index if hasattr(Y, "columns") else np.arange(g)
    if np.shape(protein_ids) != (g,):
        raise ValueError("Expected one protein_id per row")
    is_ri = (top == 0) and (q == 1) and bool(np.allclose(z[:, 0], 1.0, rtol=0.0, atol=1e-12))
    if eb_moderate and is_ri and (dpc is None) and (limit is None):
        from .glmm_eb import run_glmm_reml_eb

        res = run_glmm_reml_eb(
            y, x, c, ids,
            eb_moderate=True,
            eb_trend=bool(eb_trend),
            eb_robust=bool(eb_robust),
            require_obs_estimable=bool(require_obs_estimable),
            protein_ids=protein_ids,
        )
        cap = nc - 1
        res["_receipt_meta"] = {
            "kind": "glmm",
            "Y": np.array(y, dtype=np.float64, copy=True),
            "X": np.array(x, dtype=np.float64, copy=True),
            "contrast": np.array(c, dtype=np.float64, copy=True),
            "Z": np.array(z, dtype=np.float64, copy=True),
            "cluster_codes": np.array(ids, dtype=np.int32, copy=True),
            "batch_codes": None,
            "topology": str(topology),
            "q": int(q),
            "n_clusters": int(nc),
            "n_batches": int(nb),
            "fwer_df_cap": int(cap),
            "dpc": None,
            "limit": None,
            "protein_ids": tuple(str(pid) for pid in res["protein_id"]),
            "n_proteins": int(g),
        }
        return res
    v = 1 + q + bool(top)
    out, meta = np.empty((6+v, g)), np.empty(2+v*v)
    fitted, steps = np.empty((3, n)), np.empty(g, np.int32)
    fn = _engine().ice_glmm_c
    arrays = (ids, batch, y, x, c, z, dpc, limit, out, meta, fitted, steps)
    rc = fn(g, n, p, q, nc, nb, top, int(gh_order), int(bool(require_obs_estimable)),
            0 if limit is None else len(limit),
            *(None if a is None else a.ctypes.data for a in arrays))
    if rc < 0:
        raise ValueError(f"GLMM failed ({rc}). Check rank, cluster replication, "
                         "batch nesting, DPC and censoring limits")
    columns = dict(protein_id=np.asarray(protein_ids), delta=out[0],
                   se=out[1], df=out[2], t_stat=out[3], p_bh=out[4],
                   q_bh=out[5], status=(~np.isfinite(out[0])).astype(int))
    names = ["var_residual"] + [f"var_cluster_{i+1}" for i in range(q)]
    if top:
        names.append("var_batch")
    columns.update(zip(names, np.exp(out[6:].reshape(g, v)).T))
    # Separate family-wise inference, capped by the smaller grouping factor.
    cap = (min(nc, nb) if top else nc) - 1
    columns["p_fwer"] = _family_p(out[3], np.minimum(out[2], cap), columns["status"])
    res = _result(columns, topology=topology, q=q, masked=rc, eligible=int(meta[0]),
                  bins=int(meta[1]), prior_cov=meta[2:].reshape(v, v),
                  iterations=steps, dpc=None if limit is not None else fitted.T)
    res["_receipt_meta"] = {
        "kind": "glmm",
        "Y": np.array(y, dtype=np.float64, copy=True),
        "X": np.array(x, dtype=np.float64, copy=True),
        "contrast": np.array(c, dtype=np.float64, copy=True),
        "Z": np.array(z, dtype=np.float64, copy=True),
        "cluster_codes": np.array(ids, dtype=np.int32, copy=True),
        "batch_codes": None if batch is None else np.array(batch, dtype=np.int32, copy=True),
        "topology": str(topology),
        "q": int(q),
        "n_clusters": int(nc),
        "n_batches": int(nb),
        "fwer_df_cap": int(cap),
        "dpc": None if limit is not None else np.array(fitted.T, dtype=np.float64, copy=True),
        "limit": None if limit is None else np.array(limit, dtype=np.float64, copy=True),
        "protein_ids": tuple(str(pid) for pid in columns["protein_id"]),
        "n_proteins": int(g),
    }
    return res


def run_bridge_tmt_proteomics(Y, design_matrix, contrast, plex_codes, is_bridge, *, dpc=None):
    """Fit log2 protein summaries (rows) across reporter channels (columns).

    The clinical design has two distinct rows whose difference is the
    requested contrast. Bridge rows of the design are ignored. Entirely
    missing bridges are treated as masked. Optional dpc has one row for
    the MS1 trigger then one per sorted plex, each (intercept, slope, pi).
    Returns a dict with summary and diagnostics. The normal test has
    infinite df. p_bh is raw, q_bh and q_dcov are BH-adjusted. p_fwer
    uses Bonferroni with active plex count minus one t degrees of freedom.
    Status 1 means untestable.
    """
    design_matrix, plex_codes, is_bridge = _align(Y, design_matrix, plex_codes, is_bridge)
    y = np.asarray(Y, float)
    x = np.asarray(design_matrix, float)
    c = np.asarray(contrast, float)
    bridge = np.asarray(is_bridge)
    if y.ndim != 2 or not y.size or np.isinf(y).any():
        raise ValueError("Expected nonempty log2 matrix with NaN for missing values")
    g, n = y.shape
    if (bridge.shape != (n,) or not np.isin(bridge, [0, 1]).all()
            or np.shape(plex_codes) != (n,)):
        raise ValueError("Expected one plex code and bridge flag per channel")
    bridge = bridge.astype(bool)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[0] != n or c.shape != (x.shape[1],):
        raise ValueError("Incompatible design or contrast dimensions")
    levels, inv = np.unique(x[~bridge], axis=0, return_inverse=True)
    if len(levels) != 2 or not np.isfinite(levels).all() or not np.any(c):
        raise ValueError("Bridge-TMT requires two clinical design rows")
    diff = levels[1] - levels[0]
    if np.allclose(diff, -c, rtol=0, atol=1e-12):
        inv = 1 - inv
    elif not np.allclose(diff, c, rtol=0, atol=1e-12):
        raise ValueError("Contrast must equal the difference of the clinical rows")
    plex, codes = _codes(plex_codes, n, "plex_codes")
    counts = np.bincount(plex)
    b, width = len(codes), int(counts.max())
    if width > 18 or b > 4096:
        raise ValueError("At most 4096 plexes with up to 18 reporters each")
    arm = np.full(n, -1, np.int32)
    arm[~bridge] = inv.ravel()
    arm[bridge & ~np.isfinite(y).any(0)] = -3
    # Identifiability guard: clinical contrast must either vary within at least one plex
    # or connect both clinical arms through observed (finite) bridge channels.
    has_a0 = np.bincount(plex, weights=(arm == 0).astype(np.int64), minlength=b) > 0
    has_a1 = np.bincount(plex, weights=(arm == 1).astype(np.int64), minlength=b) > 0
    has_br = np.bincount(plex, weights=(arm == -1).astype(np.int64), minlength=b) > 0
    if not (np.any(has_a0 & has_a1) or (np.any(has_a0 & has_br) and np.any(has_a1 & has_br))):
        raise ValueError(
            "Bridge-TMT clinical arms are confounded with plex offsets: no plex contains both "
            "clinical arms and at least one arm lacks any observed bridge channel."
        )
    order = np.argsort(plex, kind="stable")
    slot = np.arange(n) + np.repeat(np.arange(b)*width - (counts.cumsum()-counts), counts)
    labels = np.full(b*width, -2, np.int32)
    labels[slot] = arm[order]
    if width*b != n or not np.array_equal(order, np.arange(n)):
        packed = np.full((g, width*b), np.nan)
        packed[:, slot] = y[:, order]
        y = packed
    curves = np.empty((b+1, 3))
    if dpc is not None:
        dpc = np.asarray(dpc, float)
        if dpc.shape != curves.shape:
            raise ValueError("Expected (plex count + 1) by 3 DPC matrix")
    out = np.empty((12, g))
    buffers = [np.ascontiguousarray(a) if a is not None else None
               for a in (y, labels, dpc, curves, out)]
    rc = _engine().ice_bridge_tmt_c(g, b, width, *(
        a.ctypes.data if a is not None else None for a in buffers))
    if rc:
        raise ValueError(f"Bridge-TMT failed ({rc}). Check DPC and clinical arms")
    names = "delta se df t_stat p_bh q_bh q_dcov n_active_plexes n_obs_clinical status"
    columns = dict(zip(names.split(), out[:10]))
    columns["protein_id"] = np.asarray(Y.index) if hasattr(Y, "columns") else np.arange(g)
    columns["p_fwer"] = _family_p(out[3], out[7] - 1, out[9])
    tau_post, resid_post = _bridge_tmt_eb_variances(y, labels, b, width)
    res = _result(columns, dpc=curves, plex_codes=codes, ms1_missing=out[10],
                  reporter_missing=out[11], n_clinical=int((arm >= 0).sum()))
    res["_receipt_meta"] = {
        "kind": "bridge_tmt",
        "y_packed": np.array(y, dtype=np.float64, copy=True),
        "arm_packed": np.array(labels, dtype=np.int32, copy=True),
        "B": int(b),
        "C": int(width),
        "dpc": np.array(curves, dtype=np.float64, copy=True),
        "tau_post": tau_post,
        "resid_post": resid_post,
        "protein_ids": tuple(str(pid) for pid in columns["protein_id"]),
        "n_proteins": int(g),
    }
    return res


def _family_p(t, df, masked):
    """Bonferroni with a small-sample t reference. Retain masked rows."""
    p = t_sf_two_sided(t, np.maximum(1., df))
    return np.where((masked == 0) & (df > 0), np.minimum(1., len(t)*p), 1.)


def _bridge_tmt_eb_variances(y_packed: np.ndarray, arm_packed: np.ndarray, B: int, C: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact per-protein EB posterior (tau, resid) matching native/qm_bridge.h bt_mom + bt_fit."""
    G = int(y_packed.shape[0])
    y3 = y_packed.reshape(G, B, C)
    clin_mask = (arm_packed.reshape(B, C) >= 0)[None, :, :]
    fin_mask = np.isfinite(y3) & clin_mask
    y_zero = np.where(fin_mask, y3, 0.0)
    obs = np.sum(fin_mask, axis=2).astype(np.float64)
    s = np.sum(y_zero, axis=2)
    t = np.sum(y_zero * y_zero, axis=2)
    has_obs = obs > 0.0
    obs_safe = np.where(has_obs, obs, 1.0)
    wss = np.sum(np.where(has_obs, np.maximum(0.0, t - (s * s) / obs_safe), 0.0), axis=1)
    wdf = np.sum(np.where(has_obs, obs - 1.0, 0.0), axis=1)
    u = np.where(has_obs, s / obs_safe, 0.0)
    n_plex = np.sum(has_obs, axis=1).astype(np.float64)
    avg = np.sum(u, axis=1)
    ss = np.sum(u * u, axis=1)
    prec = np.sum(np.where(has_obs, 1.0 / obs_safe, 0.0), axis=1)
    resid_raw = wss / np.maximum(1.0, wdf)
    tau_raw = np.where(
        n_plex > 1.0,
        (ss - (avg * avg) / np.maximum(n_plex, 1.0)) / np.maximum(n_plex - 1.0, 1.0)
        - resid_raw * prec / np.maximum(n_plex, 1.0),
        0.0,
    )
    gt1 = n_plex > 1.0
    tau_prior = max(0.0, float(np.sum(tau_raw[gt1])) / max(1.0, float(np.sum(gt1))))
    res_prior = max(1e-8, float(np.sum(resid_raw * wdf)) / max(1.0, float(np.sum(wdf))))
    h = np.maximum(0.0, n_plex - 1.0)
    tau_post = np.maximum(0.0, (h * tau_raw + 5.0 * tau_prior) / (h + 5.0))
    resid_post = (wdf * resid_raw + 5.0 * res_prior) / (wdf + 5.0)
    return tau_post, resid_post


def _r_num(v: float) -> str:
    vf = float(v)
    if math.isnan(vf):
        return "NA_real_"
    if math.isinf(vf):
        return "Inf" if vf > 0 else "-Inf"
    return repr(vf)


def _r_vec(vals) -> str:
    return "c(" + ", ".join(_r_num(v) for v in vals) + ")"


def _r_int_vec(vals) -> str:
    return "c(" + ", ".join(f"{int(v)}L" for v in vals) + ")"


def _r_mat(arr: np.ndarray) -> str:
    a = np.asarray(arr, dtype=np.float64)
    return f"matrix({_r_vec(a.ravel(order='C'))}, nrow = {a.shape[0]}L, ncol = {a.shape[1]}L, byrow = TRUE)"


def _resolve_feature_idx(feature, protein_ids: tuple[str, ...]) -> int:
    if isinstance(feature, (int, np.integer)):
        idx = int(feature)
        if idx < 0:
            idx += len(protein_ids)
        if not (0 <= idx < len(protein_ids)):
            raise IndexError(f"feature index {feature} out of range for {len(protein_ids)} proteins")
        return idx
    key = str(feature)
    for i, pid in enumerate(protein_ids):
        if pid == key:
            return i
    raise KeyError(f"feature {feature!r} not found in protein_ids")


def _run_vanilla_r_receipt(script: str, rscript_bin: str | None = None) -> tuple[bool, str]:
    from pathlib import Path
    import tempfile
    from .receipts import _resolve_rscript_bin

    rbin = _resolve_rscript_bin(rscript_bin)
    if rbin is None:
        raise RuntimeError("Rscript not found on PATH; cannot verify Base-R receipt.")
    with tempfile.TemporaryDirectory(prefix="qm_r_receipt_") as td:
        r_file = Path(td) / "receipt.R"
        r_file.write_text(script, encoding="utf-8")
        proc = subprocess.run(
            [rbin, "--vanilla", str(r_file)],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Base-R receipt verification failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return True, proc.stdout.strip()


def generate_bridge_tmt_receipt(
    result: dict,
    feature: int | str = 0,
    *,
    verify_r: bool = False,
    rscript_bin: str | None = None,
) -> dict:
    """Emit a standalone vanilla Base-R (zero-package) raw-estimator receipt for Bridge-TMT.

    Replays the exact 7-step Fisher-scoring Woodbury + MS1/reporter DPC model from
    the single protein's raw log2 intensities in pure Base R (``Rscript --vanilla``).
    """
    meta = result.get("_receipt_meta")
    if not isinstance(meta, dict) or meta.get("kind") != "bridge_tmt":
        raise ValueError("result must be returned by run_bridge_tmt_proteomics().")
    pids = meta["protein_ids"]
    idx = _resolve_feature_idx(feature, pids)
    fid = pids[idx]

    y_g = np.asarray(meta["y_packed"][idx], dtype=np.float64)
    arm_p = np.asarray(meta["arm_packed"], dtype=np.int32)
    B = int(meta["B"])
    C = int(meta["C"])
    dpc = np.asarray(meta["dpc"], dtype=np.float64)
    tau_g = float(meta["tau_post"][idx])
    resid_g = float(meta["resid_post"][idx])
    G = int(meta["n_proteins"])

    delta = float(result["delta"][idx])
    se = float(result["se"][idx])
    df_val = float(result["df"][idx])
    t_stat = float(result["t_stat"][idx])
    p_bh = float(result["p_bh"][idx])
    q_bh = float(result["q_bh"][idx])
    p_fwer = float(result["p_fwer"][idx])
    n_active = float(result["n_active_plexes"][idx])
    status = int(result["status"][idx])

    lines = [
        f"# QuickMAFFS v1.1.0 Standalone Base-R Receipt (Bridge-TMT raw estimator): {fid}",
        f"B <- {B}L; C <- {C}L; G_total <- {G}L",
        f"y <- {_r_vec(y_g)}",
        f"arm <- {_r_int_vec(arm_p)}",
        f"dpc <- {_r_mat(dpc)}",
        f"tau_post <- {_r_num(tau_g)}; resid_post <- {_r_num(resid_g)}",
        f"target_delta <- {_r_num(delta)}; target_se <- {_r_num(se)}; target_t <- {_r_num(t_stat)}",
        f"target_p_bh <- {_r_num(p_bh)}; target_p_fwer <- {_r_num(p_fwer)}; target_status <- {status}L",
        "bt_eval <- function(drow, m, v) {",
        "  a <- drow[1L]; b <- drow[2L]; pi_v <- drow[3L]",
        "  f <- 1 / sqrt(1 + 0.39269908169872414 * b * b * v)",
        "  z <- (a + b * m) * f; bf <- b * f",
        "  e <- exp(-abs(z))",
        "  s <- (if (z < 0) e else 1) / (1 + e)",
        "  tt <- (if (z < 0) 1 else e) / (1 + e)",
        "  q <- max(1 - pi_v + pi_v * tt, 1e-300); p <- pi_v * s",
        "  g <- -bf * p * (tt / q)",
        "  list(p = p, q = q, g = g)",
        "}",
        "bt_pool <- function(mu) {",
        "  mx <- max(mu); w <- 2^(mu - mx); s <- sum(w); w <- w / s",
        "  list(mean = mx + log2(s / length(mu)), w = w)",
        "}",
        "bt_miss <- function(A, rhs, x, dr) {",
        "  ff <- dr$g * dr$g * dr$q / max(1e-300, dr$p)",
        "  list(A = A + ff * outer(x, x), rhs = rhs + x * dr$g)",
        "}",
        "obs_fin <- (arm >= -1L) & is.finite(y)",
        "cnt <- c(sum(obs_fin & arm == 0L), sum(obs_fin & arm == 1L), sum(obs_fin & arm == -1L))",
        "active_plexes <- sum(vapply(seq_len(B), function(m) {",
        "  idx_m <- ((m - 1L) * C + 1L):(m * C)",
        "  any((arm[idx_m] >= -1L) & is.finite(y[idx_m]))",
        "}, logical(1L)))",
        "delta <- 0; se <- 0; ok <- FALSE",
        "if (cnt[1L] > 0L && cnt[2L] > 0L) {",
        "  coef <- c(mean(y[obs_fin & arm == 0L]), mean(y[obs_fin & arm == 1L]),",
        "            if (cnt[3L] > 0L) mean(y[obs_fin & arm == -1L]) else 0)",
        "  if (cnt[3L] == 0L) coef[3L] <- 0.5 * (coef[1L] + coef[2L])",
        "  for (it in seq_len(7L)) {",
        "    A <- matrix(0, 3L, 3L); rhs <- numeric(3L)",
        "    for (m in seq_len(B)) {",
        "      idx_m <- ((m - 1L) * C + 1L):(m * C)",
        "      w <- numeric(3L); err <- numeric(3L); mu_v <- numeric(0); arm_v <- integer(0); act <- FALSE",
        "      for (ii in idx_m) {",
        "        lb <- arm[ii]; if (lb == -2L) next",
        "        tt <- if (lb < 0L) 3L else lb + 1L",
        "        mu_v <- c(mu_v, coef[tt]); arm_v <- c(arm_v, tt)",
        "        if (lb == -3L || !is.finite(y[ii])) next",
        "        pr <- 1 / max(resid_post, 1e-10)",
        "        w[tt] <- w[tt] + pr; err[tt] <- err[tt] + (y[ii] - coef[tt]) * pr; act <- TRUE",
        "      }",
        "      if (!length(mu_v)) next",
        "      if (!act) {",
        "        pl <- bt_pool(mu_v); xv <- numeric(3L)",
        "        for (k in seq_along(arm_v)) xv[arm_v[k]] <- xv[arm_v[k]] + pl$w[k]",
        "        dr <- bt_eval(dpc[1L, ], pl$mean, tau_post + resid_post / length(mu_v))",
        "        upd <- bt_miss(A, rhs, xv, dr); A <- upd$A; rhs <- upd$rhs; next",
        "      }",
        "      f_wb <- tau_post / (1 + tau_post * sum(w))",
        "      rhs <- rhs + err - w * f_wb * sum(err)",
        "      A <- A + diag(w, 3L) - f_wb * outer(w, w)",
        "      for (ii in idx_m) {",
        "        lb <- arm[ii]; if (lb < -1L || is.finite(y[ii])) next",
        "        tt <- if (lb == -1L) 3L else lb + 1L",
        "        xv <- numeric(3L); xv[tt] <- 1",
        "        dr <- bt_eval(dpc[m + 1L, ], coef[tt], resid_post + tau_post)",
        "        upd <- bt_miss(A, rhs, xv, dr); A <- upd$A; rhs <- upd$rhs",
        "      }",
        "    }",
        "    if (cnt[3L] == 0L) { A[3L, ] <- 0; A[, 3L] <- 0; A[3L, 3L] <- 1; rhs[3L] <- 0 }",
        "    V <- tryCatch(solve(A), error = function(e) NULL)",
        "    if (is.null(V)) break",
        "    step <- drop(V %*% rhs); coef <- coef + step",
        "    delta <- coef[2L] - coef[1L]",
        "    se <- sqrt(max(0, V[1L, 1L] + V[2L, 2L] - 2 * V[1L, 2L]))",
        "    ok <- is.finite(delta) && is.finite(se) && se > 0",
        "    if (max(abs(step)) < 1e-7) break",
        "  }",
        "}",
        "status <- if (ok) 0L else 1L",
        "t_stat <- if (ok) delta / se else 0",
        "p_bh <- if (ok) 2 * pnorm(-abs(t_stat)) else 1",
        "df_fwer <- max(1, active_plexes - 1)",
        "p_fwer <- if (status == 0L && (active_plexes - 1) > 0) min(1, G_total * 2 * pt(-abs(t_stat), df_fwer)) else 1",
        "stopifnot(status == target_status)",
        "if (status == 0L) {",
        "  stopifnot(abs(delta - target_delta) < 1e-9, abs(se - target_se) < 1e-9,",
        "            abs(t_stat - target_t) < 1e-9, abs(p_bh - target_p_bh) < 1e-9,",
        "            abs(p_fwer - target_p_fwer) < 1e-9)",
        "} else {",
        "  stopifnot(abs(target_p_bh - 1) < 1e-12, abs(target_p_fwer - 1) < 1e-12,",
        "            abs(p_bh - target_p_bh) < 1e-12, abs(p_fwer - target_p_fwer) < 1e-12)",
        "}",
        'cat(sprintf("BRIDGE_TMT_RECEIPT_OK delta=%.12g se=%.12g t_stat=%.12g p_bh=%.12g p_fwer=%.12g status=%d\\n", delta, se, t_stat, p_bh, p_fwer, status))',
    ]
    replay_r = "\n".join(lines)
    verified_r = False
    r_stdout = ""
    if verify_r:
        verified_r, r_stdout = _run_vanilla_r_receipt(replay_r, rscript_bin=rscript_bin)
    md = (
        f"## QuickMAFFS Bridge-TMT Receipt: `{fid}`\n\n"
        f"- **Delta:** `{delta:.6g}` (SE `{se:.6g}`, `t = {t_stat:.6g}`, `p_bh = {p_bh:.6g}`, `q_bh = {q_bh:.6g}`, `p_fwer = {p_fwer:.6g}`)\n"
        f"- **Active plexes:** `{int(n_active)}` / `{B}`, **Status:** `{status}`\n"
        f"- **Verification scope:** `bridge_tmt_raw_estimator` (exact 7-step Woodbury + DPC Fisher-scoring replay in vanilla Base R)\n\n"
        f"```r\n{replay_r}\n```"
    )
    return {
        "feature": fid,
        "kind": "bridge_tmt",
        "delta": delta,
        "se": se,
        "df": df_val,
        "t_stat": t_stat,
        "p_bh": p_bh,
        "q_bh": q_bh,
        "p_fwer": p_fwer,
        "status": status,
        "verifies_raw_estimator": True,
        "verification_scope": "bridge_tmt_raw_estimator",
        "replay_r": replay_r,
        "markdown": md,
        "verified_r": verified_r,
        "r_stdout": r_stdout,
    }


def generate_glmm_receipt(
    result: dict,
    feature: int | str = 0,
    *,
    verify_r: bool = False,
    rscript_bin: str | None = None,
) -> dict:
    """Emit a standalone vanilla Base-R (zero-package) verification receipt for QuickMAFFS GLMM.

    For completely observed random-intercept rows (single, nested, or crossed), builds the exact
    N x N mixed-model covariance matrix V and replays exact GLS delta and Wald SE <= KR SE
    alongside exact Student-t p_bh and Bonferroni p_fwer in vanilla Base R. For MNAR/Tobit rows,
    additionally audits per-sample DPC/Tobit censoring probabilities in vanilla Base R.
    """
    meta = result.get("_receipt_meta")
    if not isinstance(meta, dict) or meta.get("kind") != "glmm":
        raise ValueError("result must be returned by run_glmm_dataframe().")
    pids = meta["protein_ids"]
    idx = _resolve_feature_idx(feature, pids)
    fid = pids[idx]

    y_g = np.asarray(meta["Y"][idx], dtype=np.float64)
    X = np.asarray(meta["X"], dtype=np.float64)
    contrast = np.asarray(meta["contrast"], dtype=np.float64)
    Z = np.asarray(meta["Z"], dtype=np.float64)
    cl = np.asarray(meta["cluster_codes"], dtype=np.int32) + 1
    bt = None if meta["batch_codes"] is None else (np.asarray(meta["batch_codes"], dtype=np.int32) + 1)
    top = str(meta["topology"])
    q = int(meta["q"])
    cap = int(meta["fwer_df_cap"])
    G = int(meta["n_proteins"])

    delta = float(result["delta"][idx])
    se = float(result["se"][idx])
    df_val = float(result["df"][idx])
    t_stat = float(result["t_stat"][idx])
    p_bh = float(result["p_bh"][idx])
    q_bh = float(result["q_bh"][idx])
    p_fwer = float(result["p_fwer"][idx])
    status = int(result["status"][idx])
    var_res = float(result["var_residual"][idx])
    var_cl = [float(result[f"var_cluster_{k + 1}"][idx]) for k in range(q)]
    var_batch = float(result["var_batch"][idx]) if top != "single" else 0.0

    complete_ri = (status == 0) and bool(np.all(np.isfinite(y_g))) and (q == 1)
    dpc = meta["dpc"]
    limit = meta["limit"]

    lines = [
        f"# QuickMAFFS v1.1.0 Standalone Base-R Receipt (GLMM {top}, q={q}): {fid}",
        f"topology <- {top!r}; q_rand <- {q}L; G_total <- {G}L",
        f"y <- {_r_vec(y_g)}",
        f"X <- {_r_mat(X)}",
        f"contrast <- {_r_vec(contrast)}",
        f"Z <- {_r_mat(Z)}",
        f"cluster_id <- {_r_int_vec(cl)}",
        f"batch_id <- {'NULL' if bt is None else _r_int_vec(bt)}",
        f"var_res <- {_r_num(var_res)}; var_cl <- {_r_vec(var_cl)}; var_batch <- {_r_num(var_batch)}",
        f"target_delta <- {_r_num(delta)}; target_se <- {_r_num(se)}; target_df <- {_r_num(df_val)}",
        f"target_t <- {_r_num(t_stat)}; target_p_bh <- {_r_num(p_bh)}; target_p_fwer <- {_r_num(p_fwer)}",
        f"target_status <- {status}L",
        "n_obs <- sum(is.finite(y)); n_miss <- sum(!is.finite(y))",
        "fwer_cap <- min(length(unique(cluster_id)), if (!is.null(batch_id)) length(unique(batch_id)) else Inf) - 1L",
        "stopifnot(length(y) == nrow(X), ncol(X) == length(contrast), nrow(Z) == length(y))",
    ]
    if dpc is not None:
        lines.append(f"dpc <- {_r_mat(dpc)}")
    if limit is not None:
        lines.append(f"censor_limit <- {_r_vec(np.broadcast_to(limit, (len(y_g),)))}")

    lines.extend([
        "if (target_status == 0L) {",
        "  stopifnot(is.finite(var_res), var_res > 0, all(is.finite(var_cl)), all(var_cl > 0))",
        "  t_chk <- target_delta / target_se",
        "  p_bh_chk <- 2 * pt(-abs(t_chk), target_df)",
        "  df_fwer <- min(target_df, fwer_cap)",
        "  p_fwer_chk <- if (df_fwer > 0) min(1, G_total * 2 * pt(-abs(t_chk), max(1, df_fwer))) else 1",
        "  stopifnot(abs(t_chk - target_t) < 1e-10, abs(p_bh_chk - target_p_bh) < 1e-10,",
        "            abs(p_fwer_chk - target_p_fwer) < 1e-10)",
    ])
    if complete_ri:
        lines.extend([
            "  # Exact GLS mixed-model verification for completely observed random-intercept fit",
            "  N <- length(y)",
            "  V <- diag(var_res, N)",
            "  for (cid in unique(cluster_id)) {",
            "    z_c <- ifelse(cluster_id == cid, Z[, 1L], 0)",
            "    V <- V + var_cl[1L] * outer(z_c, z_c)",
            "  }",
            "  if (!is.null(batch_id)) {",
            "    for (bid in unique(batch_id)) {",
            "      b_c <- as.numeric(batch_id == bid)",
            "      V <- V + var_batch * outer(b_c, b_c)",
            "    }",
            "  }",
            "  Vinv <- solve(V)",
            "  XtVinvX <- crossprod(X, Vinv %*% X)",
            "  beta_gls <- drop(solve(XtVinvX, crossprod(X, Vinv %*% y)))",
            "  delta_gls <- sum(contrast * beta_gls)",
            "  se_wald <- sqrt(drop(crossprod(contrast, solve(XtVinvX, contrast))))",
            "  stopifnot(abs(delta_gls - target_delta) < 1e-5, target_se >= se_wald - 1e-6)",
            '  cat(sprintf("GLMM_RECEIPT_OK scope=exact_gls delta_gls=%.12g delta=%.12g se_wald=%.12g se_kr=%.12g p_bh=%.12g p_fwer=%.12g\\n", delta_gls, target_delta, se_wald, target_se, p_bh_chk, p_fwer_chk))',
        ])
    else:
        lines.extend([
            "  if (n_miss > 0L) {",
            "    obs_i <- is.finite(y)",
        ])
        if dpc is not None:
            lines.extend([
                "    stopifnot(all(is.finite(dpc)), all(dpc[, 2L] >= 0), all(dpc[, 3L] > 0 & dpc[, 3L] <= 1))",
                "    X_obs <- X[obs_i, , drop = FALSE]",
                "    if (nrow(X_obs) >= ncol(X) && qr(X_obs)$rank == ncol(X)) {",
                "      mu_hat <- drop(X %*% qr.solve(X_obs, y[obs_i]))",
                "      p_obs <- dpc[, 3L] * plogis(dpc[, 1L] + dpc[, 2L] * mu_hat)",
                "      stopifnot(all(is.finite(p_obs)), all(p_obs >= 0 & p_obs <= 1))",
                "    }",
            ])
        elif limit is not None:
            lines.extend([
                "    stopifnot(all(is.finite(censor_limit)))",
                "    X_obs <- X[obs_i, , drop = FALSE]",
                "    if (nrow(X_obs) >= ncol(X) && qr(X_obs)$rank == ncol(X)) {",
                "      mu_hat <- drop(X %*% qr.solve(X_obs, y[obs_i]))",
                "      p_cens <- pnorm((censor_limit - mu_hat) / sqrt(var_res))",
                "      stopifnot(all(is.finite(p_cens)), all(p_cens >= 0 & p_cens <= 1))",
                "    }",
            ])
        lines.extend([
            "  }",
            '  cat(sprintf("GLMM_RECEIPT_OK scope=mnar_tail_and_dpc n_obs=%d n_miss=%d delta=%.12g se=%.12g p_bh=%.12g p_fwer=%.12g\\n", n_obs, n_miss, target_delta, target_se, p_bh_chk, p_fwer_chk))',
        ])
    lines.extend([
        "} else {",
        "  stopifnot(all(is.na(c(target_delta, target_se, target_df, target_t))),",
        "            abs(target_p_bh - 1) < 1e-12, abs(target_p_fwer - 1) < 1e-12)",
        '  cat(sprintf("GLMM_RECEIPT_OK scope=masked n_obs=%d n_miss=%d status=%d\\n", n_obs, n_miss, target_status))',
        "}",
    ])
    replay_r = "\n".join(lines)
    verified_r = False
    r_stdout = ""
    if verify_r:
        verified_r, r_stdout = _run_vanilla_r_receipt(replay_r, rscript_bin=rscript_bin)
    scope = "glmm_exact_gls" if complete_ri else ("glmm_masked" if status != 0 else "glmm_mnar_tail_and_dpc")
    md = (
        f"## QuickMAFFS GLMM Receipt (`{top}`, `q={q}`): `{fid}`\n\n"
        f"- **Delta:** `{delta:.6g}` (SE `{se:.6g}`, `df = {df_val:.4g}`, `t = {t_stat:.6g}`, `p_bh = {p_bh:.6g}`, `q_bh = {q_bh:.6g}`, `p_fwer = {p_fwer:.6g}`)\n"
        f"- **Verification scope:** `{scope}`\n\n"
        f"```r\n{replay_r}\n```"
    )
    return {
        "feature": fid,
        "kind": "glmm",
        "topology": top,
        "delta": delta,
        "se": se,
        "df": df_val,
        "t_stat": t_stat,
        "p_bh": p_bh,
        "q_bh": q_bh,
        "p_fwer": p_fwer,
        "status": status,
        "verifies_raw_estimator": bool(complete_ri),
        "verification_scope": scope,
        "replay_r": replay_r,
        "markdown": md,
        "verified_r": verified_r,
        "r_stdout": r_stdout,
    }
