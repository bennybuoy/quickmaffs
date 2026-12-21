"""Tests for quickmaffs.run_de_dataframe, adapter ID forwarding, and r/ helper hygiene.

Runs cleanly under strict zero-SciPy isolation (no pandas or scipy required).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

import quickmaffs

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_bulk_cohort(seed: int = 42, G: int = 32, n_donors: int = 12):
    rng = np.random.default_rng(seed)
    N = 2 * n_donors
    donors = np.repeat([f"D{i}" for i in range(n_donors)], 2)
    cond = np.tile(["ctrl", "case"], n_donors)
    batch = np.tile(["B1", "B1", "B2", "B2"], n_donors // 2)
    mu = np.full((G, N), 55.0, dtype=np.float64)
    mu[:4, cond == "case"] = 210.0
    counts = rng.poisson(mu).astype(np.float64)
    genes = [f"GENE_{i}" for i in range(G)]
    samples = [f"S{i}" for i in range(N)]
    meta = {"condition": cond, "batch": batch, "donor": donors}
    return counts, meta, genes, samples


def test_run_de_dataframe_single_contrast_and_receipt_parity() -> None:
    counts, meta, genes, samples = _make_bulk_cohort()

    # Exact parity against manual from_dataframe + run_de
    inp = quickmaffs.from_dataframe(
        counts, meta, "~ condition + batch + (1 | donor)",
        contrast=("condition", "case", "ctrl"),
    )
    ref = quickmaffs.run_de(
        inp["counts"], inp["X"], inp["contrast"],
        clusters=inp["clusters"], gamma_scale=0.25,
    )
    res = quickmaffs.run_de_dataframe(
        counts, meta, "~ condition + batch + (1 | donor)",
        contrast=("condition", "case", "ctrl"),
        gamma_scale=0.25,
        feature_ids=genes,
        sample_ids=samples,
    )
    assert np.allclose(res["lfc_log2"], ref["lfc_log2"], atol=1e-12)
    assert np.allclose(res["se_comp_log2"], ref["se_comp_log2"], atol=1e-12, equal_nan=True)
    assert np.allclose(res["p_comp"], ref["p_comp"], atol=1e-12, equal_nan=True)
    assert res["lfc_log2"][0] > 1.5 and res["q_comp"][0] < 0.05
    assert list(res["summary_dict"]["feature_id"]) == genes

    # Matching cluster_col= without formula (1 | ...) yields identical results
    res_cc = quickmaffs.run_de_dataframe(
        counts, meta, "~ condition + batch",
        contrast=("condition", "case", "ctrl"),
        cluster_col="donor",
        gamma_scale=0.25,
        feature_ids=genes,
        sample_ids=samples,
    )
    assert np.allclose(res_cc["lfc_log2"], res["lfc_log2"], atol=1e-12)
    assert np.allclose(res_cc["se_comp_log2"], res["se_comp_log2"], atol=1e-12, equal_nan=True)

    # Layer 2 Base-R receipt export & isolated Python replay verification
    rec = quickmaffs.generate_bulk_feature_receipt(res, feature="GENE_0", counts=counts)
    ver = quickmaffs.verify_receipt_replay(rec, verify_r=False)
    assert ver["verified"] is True
    assert rec.feature_id == "GENE_0"


def test_run_de_dataframe_multicontrast_and_guards() -> None:
    counts, _, genes, samples = _make_bulk_cohort(seed=7, G=24, n_donors=12)
    cond3 = np.tile(["norm", "tumor", "met"], 8)
    meta3 = {
        "condition": cond3,
        "donor": np.repeat([f"D{i}" for i in range(8)], 3),
        "other": np.repeat([f"O{i}" for i in range(6)], 4),
    }

    res_mc = quickmaffs.run_de_dataframe(
        counts, meta3, "~ condition",
        contrasts={
            "tumor_vs_norm": ("condition", "tumor", "norm"),
            "met_vs_norm": ("condition", "met", "norm"),
        },
        cluster_col="donor",
        feature_ids=genes,
        sample_ids=samples,
    )
    assert res_mc["mode"] == "multi_contrast"
    assert res_mc["summary_dict"]["contrast"].shape[0] == 2 * len(genes)
    rec_mc = quickmaffs.generate_bulk_feature_receipt(
        res_mc, feature="GENE_0", counts=counts, contrast_name="tumor_vs_norm"
    )
    assert quickmaffs.verify_receipt_replay(rec_mc, verify_r=False)["verified"] is True

    # Error guards
    with pytest.raises(ValueError, match="contrast"):
        quickmaffs.run_de_dataframe(counts, meta3, "~ condition")
    with pytest.raises(ValueError, match="cluster_col"):
        quickmaffs.run_de_dataframe(
            counts, meta3, "~ condition",
            contrast=("condition", "tumor", "norm"),
            cluster_col="donor", clusters="donor",
        )
    with pytest.raises(ValueError, match="Conflicting cluster"):
        quickmaffs.run_de_dataframe(
            counts, meta3, "~ condition + (1 | donor)",
            contrast=("condition", "tumor", "norm"),
            cluster_col="other",
        )
    with pytest.raises(ValueError, match="feature_ids"):
        quickmaffs.run_de_dataframe(
            counts, meta3, "~ condition",
            contrast=("condition", "tumor", "norm"),
            feature_ids=genes[:3],
        )
    # Mixed str + NaN clusters must raise ValueError (never stringify to "nan")
    bad_cl = ["D0"] * (len(samples) - 1) + [np.nan]
    with pytest.raises(ValueError):
        quickmaffs.run_de_dataframe(
            counts, meta3, "~ condition",
            contrast=("condition", "tumor", "norm"),
            clusters=bad_cl,
        )
    # Masked array clusters must raise ValueError
    masked_cl = np.ma.array(np.arange(len(samples)), mask=[True] + [False] * (len(samples) - 1))
    with pytest.raises(ValueError, match="masked"):
        quickmaffs.run_de_dataframe(
            counts, meta3, "~ condition",
            contrast=("condition", "tumor", "norm"),
            clusters=masked_cl,
        )


def test_run_de_dataframe_pandas_shuffled_alignment() -> None:
    pd = pytest.importorskip("pandas")
    counts, meta, genes, samples = _make_bulk_cohort(seed=11)
    rng = np.random.default_rng(11)
    perm = rng.permutation(len(samples))

    counts_df = pd.DataFrame(counts, index=genes, columns=samples)
    meta_df = pd.DataFrame(meta, index=samples)
    meta_shuf = meta_df.iloc[perm]

    res_ord = quickmaffs.run_de_dataframe(
        counts_df, meta_df, "~ condition + batch",
        contrast=("condition", "case", "ctrl"), cluster_col="donor",
    )
    res_shuf = quickmaffs.run_de_dataframe(
        counts_df, meta_shuf, "~ condition + batch",
        contrast=("condition", "case", "ctrl"), cluster_col="donor",
    )
    assert isinstance(res_shuf["summary"], pd.DataFrame)
    assert np.allclose(res_shuf["lfc_log2"], res_ord["lfc_log2"], atol=1e-12)
    assert np.allclose(res_shuf["se_comp_log2"], res_ord["se_comp_log2"], atol=1e-12, equal_nan=True)
    rec = quickmaffs.generate_bulk_feature_receipt(res_shuf, feature="GENE_0", counts=counts_df)
    assert quickmaffs.verify_receipt_replay(rec, verify_r=False)["verified"] is True


def test_adapter_explicit_feature_and_sample_id_forwarding() -> None:
    rng = np.random.default_rng(99)
    G, N = 8, 24
    fids = [f"FEAT_{i}" for i in range(G)]
    sids = [f"SAMP_{i}" for i in range(N)]

    # Proteomics
    prot = rng.normal(20.0, 1.0, size=(G, N))
    prot[0, 12:] += 2.0
    des_p = {"cond": np.array(["ctrl"] * 12 + ["case"] * 12), "plex": np.repeat([f"P{i}" for i in range(6)], 4)}
    res_p = quickmaffs.run_proteomics_dataframe(
        prot, des_p, "~ cond", contrast=("cond", "case", "ctrl"),
        cluster_col="plex", mnar=True,
        orientation="features_by_samples", allow_positional=True,
        feature_ids=fids, sample_ids=sids,
    )
    assert list(res_p["feature_ids"]) == fids
    assert list(res_p["sample_ids"]) == sids
    assert list(res_p["donor_evidence"].feature_ids) == fids

    # Splicing
    k_mat = rng.binomial(35, 0.4, size=(G, N)).astype(np.float64)
    n_mat = np.full((G, N), 35.0, dtype=np.float64)
    res_s = quickmaffs.run_splicing_counts(
        k_mat, n_mat, des_p, "~ cond", contrast=("cond", "case", "ctrl"),
        donor_col="plex", orientation="features_by_samples", allow_positional=True,
        feature_ids=fids, sample_ids=sids,
    )
    assert list(res_s["feature_ids"]) == fids
    assert list(res_s["donor_evidence"].feature_ids) == fids

    # Survival
    expr = rng.normal(size=(G, 48))
    clin = {
        "time": rng.exponential(4.0, 48) + 0.1,
        "status": rng.choice([0, 1, 2], 48, p=[0.25, 0.45, 0.30]),
        "hosp": np.repeat([f"H{i}" for i in range(6)], 8),
    }
    res_surv = quickmaffs.run_survival_dataframe(
        expr, clin, time_col="time", status_col="status", cluster_col="hosp",
        orientation="features_by_samples", allow_positional=True,
        feature_ids=fids,
    )
    assert list(res_surv["feature_ids"]) == fids
    cols = quickmaffs.to_dataframe(res_surv)
    assert "log_shr" in cols and "p_el_spa" in cols


def test_r_helper_package_hygiene() -> None:
    r_root = REPO_ROOT / "r"
    req_files = [
        r_root / "DESCRIPTION",
        r_root / "NAMESPACE",
        r_root / "LICENSE",
        r_root / "R" / "zzz.R",
        r_root / "R" / "wrappers.R",
        r_root / "man" / "quickmaffs.Rd",
        r_root / "tests" / "test_quickmaffs_r.R",
        REPO_ROOT / "skills" / "quickmaffs" / "SKILL.md",
    ]
    for p in req_files:
        assert p.is_file(), f"Missing R package file: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"em-dash found in {p}"
        assert "\u2013" not in txt, f"en-dash found in {p}"
        for leak in ("/home/", "/mnt/", "/Users/"):
            assert leak not in txt, f"private path {leak!r} found in {p}"
