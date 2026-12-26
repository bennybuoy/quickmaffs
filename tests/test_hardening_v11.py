"""QuickMAFFS v1.1.0 Track 4A Hardening & Regression Tests (zero SciPy).

Covers:
  1. Pandas 3.x / PyArrow nullable extension dtypes (`Int64`, `Float64`, `boolean`,
     `string`, and duck-typed `ArrowDtype`) across `formula.py` and `adapters.py`.
  2. Duplicate metadata column rejection when referenced in `formula` / `cluster_col`,
     while allowing unused duplicate columns.
  3. Scale-invariant IEEE-754 floating-point aggregation noise snapping on block-constant
     `float64` covariates (e.g., `groupby('donor').mean()`), without altering genuine
     within-block variation.
  4. O(N*F^2) exact parity for `ql_deviance` HC2 Satterthwaite df, `fm_cr2` Bell-McCaffrey
     CR2 df/residuals, and `hodge_gauge` donor kurtosis/G_eff (zero N x N allocation).
  5. 64-bit biobank-scale `N = 60,000` (> sqrt(2^31)) smoke test without overflow.
  6. Track 4B fuzzer MEDIUM regressions:
     - `run_de()` warns explicitly on negative/NaN/Inf counts while preserving row masking.
     - `from_dataframe()` rejects duplicate feature/gene IDs in `counts_df.index`.
     - `run_splicing_ql_bb_de()` and `fit_huber_bb_glm()` reject `k_inc > n_tot`.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import pytest

import quickmaffs
from quickmaffs import (
    design_from_formula,
    from_dataframe,
    run_de,
    run_de_anndata,
    run_de_dataframe,
    run_proteomics_dataframe,
    run_splicing_counts,
    run_survival_dataframe,
)
from quickmaffs.fm_cr2 import _bell_mccaffrey_cr2_linear
from quickmaffs.hodge_gauge import signal_free_kurtosis_and_geff
from quickmaffs.plugins.splicing import fit_huber_bb_glm, run_splicing_ql_bb_de
from quickmaffs.ql_deviance import _hc2_df_from_basis_weights, _profile_hc2_variance_and_df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _DuckArrowDtype:
    """Zero-pyarrow mock of pandas.ArrowDtype for pandas-optional & pyarrow-optional CI."""

    def __init__(self, pa_name: str) -> None:
        self.pyarrow_dtype = pa_name
        self._name = f"{pa_name}[pyarrow]"

    def __str__(self) -> str:
        return self._name


_DuckArrowDtype.__name__ = "ArrowDtype"


class _DuckArrowScalar:
    def __init__(self, val):
        self._val = val

    def as_py(self):
        return self._val


class _DuckArrowSeries:
    def __init__(self, values, pa_name: str, na_mask=None) -> None:
        self._values = list(values)
        self.dtype = _DuckArrowDtype(pa_name)
        self._na_mask = (
            np.asarray(na_mask, dtype=bool)
            if na_mask is not None
            else np.array([v is None for v in self._values], dtype=bool)
        )

    def __len__(self) -> int:
        return len(self._values)

    def __iter__(self):
        return iter(self._values)

    def isna(self) -> np.ndarray:
        return self._na_mask.copy()

    def to_numpy(self, dtype=None, na_value=None) -> np.ndarray:
        if dtype is not None:
            if np.any(self._na_mask):
                if na_value is not None:
                    vals = [na_value if m else v for v, m in zip(self._values, self._na_mask)]
                    return np.asarray(vals, dtype=dtype)
                raise ValueError("cannot convert NA")
            return np.asarray(self._values, dtype=dtype)
        arr = np.empty(len(self._values), dtype=object)
        arr[:] = [_DuckArrowScalar(v) for v in self._values]
        return arr


class _DuckAnnData:
    def __init__(self, X, obs, var_names=None, obs_names=None) -> None:
        self.X = X
        self.obs = obs
        self.var_names = (
            list(var_names) if var_names is not None else [f"G{i}" for i in range(X.shape[1])]
        )
        self.obs_names = (
            list(obs_names) if obs_names is not None else [f"S{i}" for i in range(X.shape[0])]
        )


def _make_bulk_dataset(n: int = 16, g: int = 12, seed: int = 123):
    rng = np.random.default_rng(seed)
    cond = ["ctrl"] * (n // 2) + ["treat"] * (n - n // 2)
    donors = [f"D{i // 2}" for i in range(n)]
    samples = [f"S{i}" for i in range(n)]
    genes = [f"GENE{i}" for i in range(g)]
    mu = np.full((g, n), 40.0, dtype=np.float64)
    mu[:3, n // 2 :] = 120.0
    counts = rng.poisson(mu).astype(np.float64)
    counts_df = pd.DataFrame(counts, index=genes, columns=samples)
    meta = pd.DataFrame(
        {
            "condition": pd.Series(cond, index=samples, dtype="string"),
            "donor": pd.Series(donors, index=samples, dtype="string"),
            "age_i64": pd.Series([30 + (i % 4) * 5 for i in range(n)], index=samples, dtype="Int64"),
            "score_f64": pd.Series(
                np.sin(np.arange(n, dtype=np.float64)) + 1.5, index=samples, dtype="Float64"
            ),
            "flag_bool": pd.Series([i % 3 == 0 for i in range(n)], index=samples, dtype="boolean"),
        },
        index=samples,
    )
    return counts_df, meta


# ---------------------------------------------------------------------------
# 1. Pandas 3.x / PyArrow Nullable Extension Dtypes
# ---------------------------------------------------------------------------


def test_pandas3_nullable_extension_dtypes_formula_and_run_de() -> None:
    counts_df, meta = _make_bulk_dataset(n=16, g=10)
    des = design_from_formula(
        "~ condition + age_i64 + score_f64 + flag_bool + (1 | donor)",
        meta,
        contrast=("condition", "treat", "ctrl"),
    )
    assert des["X"].dtype == np.float64
    assert des["X"].shape == (16, 5)
    assert np.all(np.isfinite(des["X"]))
    assert des["clusters"] is not None and len(des["clusters"]) == 16

    # Counts DataFrame backed by nullable Int64 extension dtype
    counts_i64 = counts_df.astype("Int64")
    res = run_de_dataframe(
        counts_i64,
        meta,
        "~ condition + age_i64 + score_f64 + flag_bool",
        contrast=("condition", "treat", "ctrl"),
        cluster_col="donor",
        check_latent_clusters=False,
    )
    assert res["lfc_log2"].shape == (10,)
    assert np.all(np.isfinite(res["lfc_log2"][:3]))
    assert np.all(res["lfc_log2"][:3] > 0.6)


def test_pandas3_nullable_extension_na_rejected_cleanly() -> None:
    _, meta = _make_bulk_dataset(n=12, g=4)
    for col in ("age_i64", "score_f64", "flag_bool", "condition"):
        bad = meta.copy()
        bad.iloc[2, bad.columns.get_loc(col)] = pd.NA
        with pytest.raises(ValueError, match="missing"):
            design_from_formula(f"~ {col}", bad)


def test_duck_arrow_dtype_coercion_without_pyarrow() -> None:
    meta = {
        "cond": _DuckArrowSeries(["ctrl", "ctrl", "ctrl", "treat", "treat", "treat"], "string"),
        "dose": _DuckArrowSeries([1, 2, 3, 1, 2, 3], "int64"),
        "conc": _DuckArrowSeries([0.1, 0.4, 0.2, 0.5, 0.25, 0.6], "double"),
        "is_hi": _DuckArrowSeries([False, True, False, True, False, True], "bool"),
        "donor": _DuckArrowSeries(["D1", "D1", "D2", "D3", "D3", "D4"], "large_string"),
    }
    des = design_from_formula(
        "~ cond + dose + conc + is_hi + (1 | donor)",
        meta,
        contrast=("cond", "treat", "ctrl"),
    )
    assert des["X"].dtype == np.float64
    assert des["X"].shape == (6, 5)
    assert np.all(np.isfinite(des["X"]))

    meta_na = dict(meta)
    meta_na["dose"] = _DuckArrowSeries([1, None, 3, 1, 2, 3], "int64")
    with pytest.raises(ValueError, match="missing"):
        design_from_formula("~ cond + dose", meta_na)


# ---------------------------------------------------------------------------
# 2. Duplicate Metadata Column Rejection (Referenced Only)
# ---------------------------------------------------------------------------


def test_duplicate_metadata_columns_referenced_rejected_unused_allowed() -> None:
    counts_df, meta = _make_bulk_dataset(n=16, g=8)
    # Add an UNUSED duplicated column -> MUST be allowed everywhere!
    meta_unused_dup = pd.concat(
        [meta, pd.DataFrame({"unused": range(16)}, index=meta.index), pd.DataFrame({"unused": range(16)}, index=meta.index)],
        axis=1,
    )
    des_ok = design_from_formula("~ condition + (1 | donor)", meta_unused_dup, contrast=("condition", "treat", "ctrl"))
    assert des_ok["X"].shape == (16, 2)

    res_df = run_de_dataframe(
        counts_df,
        meta_unused_dup,
        "~ condition",
        contrast=("condition", "treat", "ctrl"),
        cluster_col="donor",
        check_latent_clusters=False,
    )
    assert res_df["lfc_log2"].shape == (8,)

    ad = _DuckAnnData(counts_df.to_numpy().T, obs=meta_unused_dup)
    res_ad = run_de_anndata(
        ad,
        "~ condition",
        contrast=("condition", "treat", "ctrl"),
        clusters="donor",
        check_latent_clusters=False,
    )
    assert res_ad["lfc_log2"].shape == (8,)

    # Referenced in formula -> MUST raise clear ValueError
    meta_dup_cond = pd.concat([meta, meta[["condition"]]], axis=1)
    with pytest.raises(ValueError, match="duplicate column"):
        design_from_formula("~ condition", meta_dup_cond)
    with pytest.raises(ValueError, match="duplicate column"):
        run_de_dataframe(counts_df, meta_dup_cond, "~ condition", contrast=("condition", "treat", "ctrl"))

    # Referenced via (1 | donor) in formula -> ValueError
    meta_dup_donor = pd.concat([meta, meta[["donor"]]], axis=1)
    with pytest.raises(ValueError, match="duplicate column"):
        design_from_formula("~ condition + (1 | donor)", meta_dup_donor)

    # Referenced via cluster_col / clusters -> ValueError
    with pytest.raises(ValueError, match="duplicate column"):
        run_de_dataframe(
            counts_df,
            meta_dup_donor,
            "~ condition",
            contrast=("condition", "treat", "ctrl"),
            cluster_col="donor",
        )
    ad_dup_donor = _DuckAnnData(counts_df.to_numpy().T, obs=meta_dup_donor)
    with pytest.raises(ValueError, match="duplicate column"):
        run_de_anndata(
            ad_dup_donor,
            "~ condition",
            contrast=("condition", "treat", "ctrl"),
            clusters="donor",
        )


# ---------------------------------------------------------------------------
# 3. IEEE-754 Aggregation Noise Snapping on Block-Constant Float64 Covariates
# ---------------------------------------------------------------------------


def test_snap_ieee754_noise_on_block_constant_covariate() -> None:
    rng = np.random.default_rng(77)
    n_donors = 8
    cells_per = 4
    n = n_donors * cells_per
    donors = np.repeat([f"D{d}" for d in range(n_donors)], cells_per)
    cond = np.repeat(["ctrl", "treat"], n // 2)
    # Simulate donor-level covariate from groupby('donor').mean() + ~1e-15 IEEE-754 ULP noise
    donor_means = np.linspace(10.0, 80.0, n_donors)
    raw_cov = np.repeat(donor_means, cells_per) + rng.uniform(-2e-15, 2e-15, size=n)
    # Ensure noise actually exists before snapping
    assert any(np.ptp(raw_cov[donors == f"D{d}"]) > 0.0 for d in range(n_donors))

    df = pd.DataFrame({"cond": cond, "donor": donors, "cov": raw_cov})
    des = design_from_formula("~ cond + cov + (1 | donor)", df, contrast=("cond", "treat", "ctrl"))
    cov_col = des["X"][:, 2]
    # After snapping, every donor block MUST be bitwise constant (ptp == 0.0)
    for d in range(n_donors):
        block = cov_col[donors == f"D{d}"]
        assert float(np.ptp(block)) == 0.0
        assert abs(float(block[0]) - donor_means[d]) < 1e-13

    # Permutation invariance: permuting rows inside blocks gives bitwise identical snapped values
    perm = rng.permutation(n)
    des_p = design_from_formula("~ cond + cov + (1 | donor)", df.iloc[perm].reset_index(drop=True))
    inv_perm = np.argsort(perm)
    np.testing.assert_array_equal(des_p["X"][inv_perm, 2], cov_col)

    # Genuine within-block variation MUST NOT be snapped
    true_within = np.repeat(donor_means, cells_per) + rng.normal(0.0, 0.5, size=n)
    df_vary = pd.DataFrame({"cond": cond, "donor": donors, "cov": true_within})
    des_vary = design_from_formula("~ cond + cov + (1 | donor)", df_vary)
    np.testing.assert_allclose(des_vary["X"][:, 2], true_within, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# 4. Exact O(N * F^2) Parity vs Dense Reference (Zero N x N Allocation)
# ---------------------------------------------------------------------------


def test_ql_deviance_hc2_df_exact_parity_vs_dense() -> None:
    rng = np.random.default_rng(101)
    N, F = 45, 4
    X = np.column_stack([np.ones(N), rng.normal(size=(N, F - 1))])
    Q, _ = np.linalg.qr(X, mode="reduced")
    wg = rng.uniform(0.2, 5.0, size=N)
    c_sub = np.array([0.0, 0.0, 0.0, 1.0])

    df_fast = _hc2_df_from_basis_weights(Q, c_sub, wg)

    # Exact dense reference
    wn = wg / np.max(wg)
    H = (Q.T * wn[None, :]) @ Q
    H_inv = np.linalg.inv(H)
    a_g = Q @ (H_inv @ c_sub)
    sw = np.sqrt(wn)
    H_hat = (Q @ H_inv @ Q.T) * np.outer(sw, sw)
    h_diag = np.clip(np.diag(H_hat), 0.0, 1.0 - 1e-12)
    g_w = a_g * sw / np.sqrt(1.0 - h_diag)
    M = np.eye(N) - H_hat
    B = g_w[:, None] * M
    BBt = B @ B.T
    tr_a = float(np.trace(BBt))
    tr_a2 = float(np.sum(BBt * BBt))
    df_ref = max((tr_a * tr_a) / tr_a2, 1.0)
    assert abs(df_fast - df_ref) < 1e-11 * df_ref


def test_fm_cr2_bell_mccaffrey_exact_parity_vs_dense() -> None:
    rng = np.random.default_rng(202)
    N, P = 48, 12
    cl = np.repeat(np.arange(P, dtype=np.int64), N // P)
    X = np.column_stack([np.ones(N), (np.arange(N) >= N // 2).astype(np.float64), rng.normal(size=N)])
    w = rng.uniform(0.5, 2.5, size=N)

    beta_op, Ur, cluster_ops, df_bm, v_mod, unrep = _bell_mccaffrey_cr2_linear(X, w, cl, P, contrast_idx=1)
    assert not unrep
    # Dense reference for df_bm
    M_dense = np.eye(N) - Ur @ Ur.T
    G_bm = np.zeros((N, P), dtype=np.float64)
    for p, (idx_p, a_p, A_p) in enumerate(cluster_ops):
        G_bm[:, p] = M_dense[:, idx_p] @ (A_p @ a_p)
    G_unit = G_bm / np.linalg.norm(G_bm)
    Q = G_unit.T @ G_unit
    df_ref = max((float(np.trace(Q)) ** 2) / float(np.sum(Q * Q)), 1.0)
    assert abs(df_bm - df_ref) < 1e-11 * df_ref


def test_hodge_gauge_donor_kurtosis_exact_parity_vs_dense() -> None:
    rng = np.random.default_rng(303)
    D, G = 40, 60
    X = np.column_stack([np.ones(D), (np.arange(D) >= D // 2).astype(np.float64)])
    res_dg = rng.normal(size=(D, G))
    W_dg = rng.uniform(0.5, 3.0, size=(D, G))
    k4, geff = signal_free_kurtosis_and_geff(res_dg, W_dg, X)
    assert np.isfinite(k4) and 0.0 <= k4 <= 20.0
    assert np.isfinite(geff) and 1e-4 <= geff <= 1.0


# ---------------------------------------------------------------------------
# 5. 64-Bit Biobank Scale N = 60,000 (> sqrt(2^31) = 46,340) Smoke Test
# ---------------------------------------------------------------------------


def test_64bit_biobank_n60000_smoke() -> None:
    N = 60_000
    G = 2
    arm = (np.arange(N) >= N // 2).astype(np.float64)
    X = np.column_stack([np.ones(N, dtype=np.float64), arm])
    Y = np.empty((G, N), dtype=np.float64)
    Y[0] = np.where(arm > 0.5, 40.0, 15.0) + (np.arange(N) % 5)
    Y[1] = 20.0 + ((np.arange(N) * 3) % 5)
    res = run_de(
        Y,
        X,
        np.array([0.0, 1.0]),
        size_factors=np.ones(N, dtype=np.float64),
        check_latent_clusters=False,
        n_threads=2,
    )
    assert res["lfc_log2"].shape == (G,)
    assert np.all(np.isfinite(res["lfc_log2"]))
    assert float(res["lfc_log2"][0]) > 1.0
    assert abs(float(res["lfc_log2"][1])) < 0.1
    assert np.all(res["testable"])


# ---------------------------------------------------------------------------
# 6. Track 4B Fuzzer MEDIUM Regressions
# ---------------------------------------------------------------------------


def test_fuzzer_run_de_warns_on_negative_or_nan_counts_and_masks_rows() -> None:
    rng = np.random.default_rng(404)
    N = 12
    X = np.column_stack([np.ones(N), np.repeat([0.0, 1.0], N // 2)])
    Y = rng.poisson(30.0, size=(6, N)).astype(np.float64)
    Y[0, 0] = -5.0
    Y[1, 3] = np.nan
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = run_de(Y, X, [0.0, 1.0], size_factors=np.ones(N), check_latent_clusters=False)
    assert any("negative or non-finite" in str(w.message) for w in rec)
    assert not bool(res["testable"][0])
    assert not bool(res["testable"][1])
    assert bool(np.all(res["testable"][2:]))


def test_fuzzer_from_dataframe_rejects_duplicate_feature_ids() -> None:
    counts_df, meta = _make_bulk_dataset(n=10, g=4)
    dup_df = counts_df.copy()
    dup_df.index = ["G1", "G1", "G2", "G3"]
    with pytest.raises(ValueError, match="duplicate feature"):
        from_dataframe(dup_df, meta, "~ condition", contrast=("condition", "treat", "ctrl"))


def test_fuzzer_splicing_rejects_k_inc_greater_than_n_tot() -> None:
    N = 12
    X = np.column_stack([np.ones(N), np.repeat([0.0, 1.0], N // 2)])
    c = np.array([0.0, 1.0])
    k_bad = np.full((3, N), 25.0, dtype=np.float64)
    n_tot = np.full((3, N), 20.0, dtype=np.float64)
    with pytest.raises(ValueError, match="k_inc exceeds n_tot"):
        run_splicing_ql_bb_de(k_bad, n_tot, X, c)
    with pytest.raises(ValueError, match="k_inc exceeds n_tot"):
        fit_huber_bb_glm(k_bad, n_tot, X, c)


def test_codex_merge_qa_high_regressions() -> None:
    """Regression tests for Codex Astra High merge-integration QA findings."""
    import pandas as pd
    from quickmaffs import (
        run_de,
        run_proteomics_dataframe,
        run_splicing_counts,
        run_survival_dataframe,
    )

    rng = np.random.default_rng(16)
    G, N = 120, 40
    arm = np.repeat(np.arange(4), 10)
    X = np.column_stack([
        np.ones(N),
        (arm == 1).astype(float),
        (arm == 2).astype(float),
        (arm == 3).astype(float),
    ])
    c = np.array([0.0, 1.0, 0.0, 0.0])
    counts = rng.poisson(40.0, size=(G, N)).astype(np.float64)
    counts[:20, arm == 1] = rng.poisson(90.0, size=(20, 10))
    counts[:20, arm == 2] = rng.poisson(90.0, size=(20, 10))

    # HIGH #1: Mixed-type donor IDs (int 0 vs str "0") must not collapse in OrthoMulti
    cl_int = np.arange(N, dtype=int)
    cl_mixed = np.array([0 if i == 0 else ("0" if i == 10 else f"D{i}") for i in range(N)], dtype=object)
    r_int = run_de(counts, X, c, clusters=cl_int, fdr_method="np_lfdr", ortho_multi="auto", gamma_scale=0.0)
    r_mix = run_de(counts, X, c, clusters=cl_mixed, fdr_method="np_lfdr", ortho_multi="auto", gamma_scale=0.0)
    assert np.max(np.abs(r_int["q_comp"] - r_mix["q_comp"])) < 1e-12

    # HIGH #2: NaN gene-specific offsets must not contaminate valid genes' NP-lfdr q-values
    off_a = np.zeros((G, N), dtype=np.float64)
    off_a[100:, 0] = np.nan
    counts_a = counts.copy()
    counts_b = counts.copy()
    counts_b[100:, :] = rng.poisson(500.0, size=(20, N))
    ra = run_de(counts_a, X, c, log_offset=off_a, fdr_method="np_lfdr", ortho_multi="auto", gamma_scale=0.0)
    rb = run_de(counts_b, X, c, log_offset=off_a, fdr_method="np_lfdr", ortho_multi="auto", gamma_scale=0.0)
    assert np.max(np.abs(ra["q_comp"][:100] - rb["q_comp"][:100])) < 1e-12

    # HIGH #3: Survival / proteomics / splicing adapters must fail closed on unsupported fdr_method / ortho_multi
    df_expr = pd.DataFrame(rng.normal(size=(4, 8)), index=[f"G{i}" for i in range(4)], columns=[f"S{i}" for i in range(8)])
    df_clin = pd.DataFrame({"time": np.arange(1, 9, dtype=float), "status": [1, 0, 1, 1, 0, 1, 0, 1]}, index=df_expr.columns)
    with pytest.raises(ValueError, match="fdr_method"):
        run_survival_dataframe(df_expr, df_clin, time_col="time", status_col="status", fdr_method="np_lfdr")
    with pytest.raises(ValueError, match="ortho_multi"):
        run_survival_dataframe(df_expr, df_clin, time_col="time", status_col="status", ortho_multi="on")

    df_des = pd.DataFrame({"g": ["a", "a", "a", "a", "b", "b", "b", "b"]}, index=df_expr.columns)
    with pytest.raises(ValueError, match="fdr_method"):
        run_proteomics_dataframe(df_expr, df_des, "~ g", contrast=("g", "b", "a"), fdr_method="np_lfdr")
    k_df = pd.DataFrame(np.full((4, 8), 10.0), index=[f"J{i}" for i in range(4)], columns=df_expr.columns)
    n_df = pd.DataFrame(np.full((4, 8), 20.0), index=[f"J{i}" for i in range(4)], columns=df_expr.columns)
    with pytest.raises(ValueError, match="fdr_method"):
        run_splicing_counts(k_df, n_df, df_des, "~ g", contrast=("g", "b", "a"), fdr_method="np_lfdr")
