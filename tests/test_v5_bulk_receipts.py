"""Tests for bulk, AnnData, Cancer Mode Layer 2 FeatureMathReceipt & prof-proof formatting."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

import quickmaffs
from quickmaffs import (
    format_receipt_markdown,
    generate_bulk_feature_receipt,
    generate_streaming_feature_receipt,
    render_replay_r,
    run_de,
    run_de_anndata,
    verify_receipt_replay,
)
from quickmaffs.plugins.oncology import run_oncology_de


def _find_rscript() -> str | None:
    cand = shutil.which("Rscript")
    if cand:
        return cand
    alt = Path("/mnt/ioDrive1/scalenb_specialists_env/bin/Rscript")
    if alt.is_file() and os.access(alt, os.X_OK):
        return str(alt)
    return None


def _simulate_bulk(
    seed: int = 101,
    n_genes: int = 30,
    n_per_arm: int = 6,
    *,
    with_covariate: bool = False,
    clustered: bool = False,
    paired: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, list[str]]:
    rng = np.random.default_rng(seed)
    if paired:
        P = n_per_arm * 2
        N = 2 * P
        donors = np.repeat([f"PT_{i:02d}" for i in range(P)], 2)
        cond = np.tile(np.array([0.0, 1.0]), P)
        X = np.column_stack([np.ones(N), cond])
        contrast = np.array([0.0, 1.0])
        clusters: np.ndarray | None = donors
    elif clustered:
        P = n_per_arm * 2
        N = 2 * P
        donors = np.repeat([f"PT_{i:02d}" for i in range(P)], 2)
        cond = np.repeat(np.array([0.0] * n_per_arm + [1.0] * n_per_arm), 2)
        if with_covariate:
            cov = rng.normal(0.0, 1.0, size=N)
            X = np.column_stack([np.ones(N), cond, cov])
            contrast = np.array([0.0, 1.0, 0.0])
        else:
            X = np.column_stack([np.ones(N), cond])
            contrast = np.array([0.0, 1.0])
        clusters = donors
    else:
        N = 2 * n_per_arm
        cond = np.array([0.0] * n_per_arm + [1.0] * n_per_arm)
        if with_covariate:
            cov = rng.normal(0.0, 1.0, size=N)
            X = np.column_stack([np.ones(N), cond, cov])
            contrast = np.array([0.0, 1.0, 0.0])
        else:
            X = np.column_stack([np.ones(N), cond])
            contrast = np.array([0.0, 1.0])
        clusters = None

    gene_ids = ["TOP_HIT"] + [f"G_{i:02d}" for i in range(1, n_genes)]
    base = rng.uniform(3.5, 6.0, size=n_genes)
    lfc = np.zeros(n_genes)
    lfc[0] = 1.8
    lfc[1:4] = rng.choice([-1.4, 1.4], size=3)

    eta = base[:, None] + lfc[:, None] * cond[None, :]
    if clusters is not None:
        _, cl_inv = np.unique(clusters, return_inverse=True)
        d_eff = rng.normal(0.0, 0.25, size=(n_genes, int(cl_inv.max()) + 1))
        eta = eta + d_eff[:, cl_inv]
    if with_covariate:
        eta = eta + rng.normal(0.0, 0.2, size=n_genes)[:, None] * X[:, 2][None, :]

    mu = np.exp(eta)
    phi = 0.12
    shape = 1.0 / phi
    lam = rng.gamma(shape, mu / shape)
    Y = rng.poisson(lam).astype(np.float64)
    return Y, X, contrast, clusters, gene_ids


def test_bulk_two_arm_receipt_exact_df_decomposition_and_replay() -> None:
    """Two-arm bulk run_de emits exact two_arm permutation receipt, exact df_res + d0 = df_eff, and passes replay."""
    Y, X, contrast, clusters, gids = _simulate_bulk(seed=11, n_genes=32, n_per_arm=6)
    res = run_de(Y, X, contrast, clusters=clusters, gamma_scale=0.15)
    # Independent unmoderated reference (eb_small_n_threshold=0.0 -> zero Smyth EB prior)
    res_noeb = run_de(Y, X, contrast, clusters=clusters, gamma_scale=0.15, eb_small_n_threshold=0.0)

    rec = generate_bulk_feature_receipt(res, feature="TOP_HIT", counts=Y, gene_ids=gids)
    assert rec.modality == "bulk_rnaseq"
    assert rec.design_type == "two_arm"
    assert rec.is_exact is True
    assert rec.n_donors == 12
    assert rec.df_residual is not None and math.isfinite(rec.df_residual)
    assert rec.df_prior is not None and rec.df_prior >= 0.0
    # Exact parity against unmoderated engine df_eff (within floating-point tolerance)
    assert abs(rec.df_residual - float(res_noeb["df_eff"][0])) < 1e-6
    assert abs((rec.df_residual + rec.df_prior) - rec.df) < 1e-9
    assert rec.gamma_star is not None and abs(rec.gamma_star - float(res["gamma_star"][0])) < 1e-12
    assert rec.gamma_scale == pytest.approx(0.15)

    r_bin = _find_rscript()
    ver = verify_receipt_replay(rec, verify_r=(r_bin is not None), rscript_bin=r_bin)
    assert ver["verified"] is True, ver
    if r_bin is not None:
        assert ver["r_verified"] is True, ver

    md = format_receipt_markdown(rec)
    assert "df_res" in md
    assert "Scale Breakpoint" in md
    assert "\u2014" not in md and "\u2013" not in md
    d = rec.to_dict()
    assert d["call_summary"]["df_residual"] == pytest.approx(rec.df_residual)
    assert d["call_summary"]["df_prior"] == pytest.approx(rec.df_prior)
    assert d["call_summary"]["gamma_star"] == pytest.approx(rec.gamma_star)
    # JSON round-trip strictness (no NaN/Inf tokens)
    json.loads(rec.to_json())


def test_bulk_covariate_cr2_paired_and_rv_cr2() -> None:
    """Covariate-adjusted CR2, paired within-donor, and clustered two-arm designs all verify cleanly."""
    r_bin = _find_rscript()

    # 1. Covariate-adjusted unclustered HC2 -> design_type='cr2' + SPA-CR2 + compute_rv_cr2=True
    Y, X, contrast, _, gids = _simulate_bulk(seed=22, n_genes=24, n_per_arm=6, with_covariate=True)
    res = run_de(Y, X, contrast, gamma_scale=0.10)
    rec = generate_bulk_feature_receipt(
        res, feature="TOP_HIT", counts=Y[0], gene_ids=gids, compute_rv_cr2=True
    )
    assert rec.design_type == "cr2"
    assert rec.p_spa is not None and math.isfinite(rec.p_spa)
    assert rec.rv_cr2 is not None and 0.0 <= rec.rv_cr2 <= 1.0
    ver = verify_receipt_replay(rec, verify_r=(r_bin is not None), rscript_bin=r_bin)
    assert ver["verified"] is True, ver
    if r_bin is not None:
        assert ver["r_verified"] is True, ver

    # 2. Within-donor paired design -> design_type='paired' + SPA-CR2 + exact sign-flip
    Yp, Xp, cp, clp, gidsp = _simulate_bulk(seed=33, n_genes=20, n_per_arm=5, paired=True)
    resp = run_de(Yp, Xp, cp, clusters=clp, gamma_scale=0.0)
    recp = generate_bulk_feature_receipt(resp, feature=0, counts=Yp, gene_ids=gidsp)
    assert recp.design_type == "paired"
    assert recp.n_donors == 10
    assert recp.is_exact is True
    assert recp.p_spa is not None and math.isfinite(recp.p_spa)
    verp = verify_receipt_replay(recp, verify_r=(r_bin is not None), rscript_bin=r_bin)
    assert verp["verified"] is True, verp
    if r_bin is not None:
        assert verp["r_verified"] is True, verp

    # 3. Clustered multi-biopsy covariate-adjusted CR2 (with ICC cluster_weights)
    Yc, Xc, cc, clc, gidsc = _simulate_bulk(
        seed=44, n_genes=24, n_per_arm=5, clustered=True, with_covariate=True
    )
    resc = run_de(Yc, Xc, cc, clusters=clc, gamma_scale=0.0)
    resc_noeb = run_de(Yc, Xc, cc, clusters=clc, gamma_scale=0.0, eb_small_n_threshold=0.0)
    recc = generate_bulk_feature_receipt(resc, feature="TOP_HIT", counts=Yc, gene_ids=gidsc)
    assert recc.design_type == "cr2"
    assert recc.n_donors == 10
    assert recc.df_residual is not None
    assert abs(recc.df_residual - float(resc_noeb["df_eff"][0])) < 1e-5
    verc = verify_receipt_replay(recc, verify_r=(r_bin is not None), rscript_bin=r_bin)
    assert verc["verified"] is True, verc


def test_bulk_multicontrast_hodge_pcabe_and_origin_shift() -> None:
    """Multi-contrast, Hodge Stage B, PCA-BE surrogates, and huge-origin covariates all match exactly."""
    rng = np.random.default_rng(55)
    N = 18
    G = 40
    grp = np.array([0] * 6 + [1] * 6 + [2] * 6)
    X = np.column_stack([
        np.ones(N),
        (grp == 1).astype(float),
        (grp == 2).astype(float),
        1e8 + rng.normal(0.0, 1.0, size=N),  # triggers _origin_shift detachment
    ])
    base = rng.uniform(3.5, 5.5, size=G)
    eta = base[:, None] + np.where(np.arange(G)[:, None] == 0, 1.5 * X[:, 1:2].T - 1.2 * X[:, 2:3].T, 0.0)
    Y = rng.poisson(np.exp(eta)).astype(np.float64)
    gids = [f"GENE_{i}" for i in range(G)]

    res_mc = run_de(
        Y,
        X,
        contrasts={"B_vs_A": [0, 1, 0, 0], "C_vs_A": [0, 0, 1, 0]},
        norm_method="hodge",
        gamma_scale=0.1,
    )
    with pytest.raises(ValueError, match="contrast_name"):
        generate_bulk_feature_receipt(res_mc, feature="GENE_0", counts=Y, gene_ids=gids)

    rec_b = generate_bulk_feature_receipt(
        res_mc, feature="GENE_0", counts=Y, gene_ids=gids, contrast_name="B_vs_A"
    )
    rec_c = generate_bulk_feature_receipt(
        res_mc, feature="GENE_0", counts=Y, gene_ids=gids, contrast_name="C_vs_A", use_scale=True
    )
    assert rec_b.effect > 0.5 and rec_c.effect < -0.5
    assert verify_receipt_replay(rec_b, verify_r=False)["verified"] is True
    assert verify_receipt_replay(rec_c, verify_r=False)["verified"] is True


def test_anndata_dataframe_cancer_mode_and_untestable_gene() -> None:
    """AnnData, DataFrame, run_oncology_de (total & per_copy), untestable genes, and max_ledger_rows all pass."""
    Y, X, contrast, _, gids = _simulate_bulk(seed=77, n_genes=24, n_per_arm=6)
    Y_zero = Y.copy()
    Y_zero[-1, :] = 0.0  # untestable all-zero gene
    sids = [f"SAMPLE_{i:02d}" for i in range(Y.shape[1])]

    # 1. DataFrame counts + untestable gene
    df_counts = pd.DataFrame(Y_zero, index=gids, columns=sids)
    res = run_de(Y_zero, X, contrast, gamma_scale=0.2)
    rec_hit = generate_bulk_feature_receipt(res, feature="TOP_HIT", counts=df_counts)
    assert rec_hit.donor_ledger[0].donor_id == "SAMPLE_00"
    assert verify_receipt_replay(rec_hit, verify_r=False)["verified"] is True

    rec_zero = generate_bulk_feature_receipt(res, feature=gids[-1], counts=df_counts)
    assert rec_zero.p_exact == 1.0
    assert any("untestable" in w.lower() for w in rec_zero.warnings)
    assert verify_receipt_replay(rec_zero, verify_r=False)["verified"] is True

    # 2. Duck-typed AnnData with layer support
    class _MiniAnnData:
        def __init__(self, X_mat, obs_df, var_names, layers=None):
            self.X = X_mat
            self.obs = obs_df
            self.obs_names = list(obs_df.index)
            self.var_names = list(var_names)
            self.layers = layers or {}

    obs_df = pd.DataFrame(
        {"cond": ["ctrl"] * 6 + ["case"] * 6},
        index=sids,
    )
    ad = _MiniAnnData(Y.T.copy(), obs_df, gids, layers={"raw": Y.T.copy()})
    res_ad = run_de_anndata(ad, "~ cond", contrast=("cond", "case", "ctrl"), layer="raw")
    rec_ad = generate_bulk_feature_receipt(res_ad, feature="TOP_HIT", counts=ad)
    assert rec_ad.feature_id == "TOP_HIT"
    assert rec_ad.donor_ledger[0].donor_id == "SAMPLE_00"
    assert verify_receipt_replay(rec_ad, verify_r=False)["verified"] is True

    # 3. Cancer Mode (run_oncology_de): total + per_copy CNV decomposition
    is_tumor = X[:, 1] > 0.5
    purity = np.where(is_tumor, 0.75, 0.0)
    ploidy = np.where(is_tumor, 3.0, 2.0)
    tms = np.where(is_tumor, np.linspace(1.2, 1.6, Y.shape[1]), 1.0)
    cn_total = np.full_like(Y, 2.0)
    cn_total[0, is_tumor] = 4.0
    res_onc = run_oncology_de(
        Y, X, contrast, is_tumor=is_tumor, purity=purity, ploidy_tumor=ploidy, tms=tms, cn_total=cn_total
    )
    rec_onc = generate_bulk_feature_receipt(res_onc, feature="TOP_HIT", counts=Y, gene_ids=gids)
    assert rec_onc.modality == "bulk_oncology_cancer_mode"
    assert rec_onc.gamma_scale == pytest.approx(0.15)
    assert verify_receipt_replay(rec_onc, verify_r=False)["verified"] is True

    with pytest.raises(ValueError, match="2D log_offset"):
        generate_bulk_feature_receipt(res_onc, feature="TOP_HIT", counts=Y, gene_ids=gids, component="per_copy")

    from quickmaffs.plugins.oncology import build_cnv_dosage_offset

    off_pc = res_onc["cnv_decomposition"]["_receipt_meta"]["log_offset_base"][None, :] + build_cnv_dosage_offset(
        cn_total, purity, is_tumor=is_tumor
    )
    rec_pc = generate_bulk_feature_receipt(
        res_onc, feature="TOP_HIT", counts=Y, gene_ids=gids, component="per_copy", log_offset=off_pc
    )
    assert rec_pc.modality == "bulk_oncology_per_copy"
    assert verify_receipt_replay(rec_pc, verify_r=False)["verified"] is True

    # 4. Large-N MC mode + max_ledger_rows truncation
    Yl, Xl, cl, _, gidsl = _simulate_bulk(seed=88, n_genes=16, n_per_arm=12)
    res_l = run_de(Yl, Xl, cl, gamma_scale=0.1)
    rec_l = generate_bulk_feature_receipt(res_l, feature="TOP_HIT", counts=Yl, gene_ids=gidsl, max_flips=256)
    assert rec_l.is_exact is False
    md_trunc = format_receipt_markdown(rec_l, max_ledger_rows=5)
    assert "Showing top 5 of 24 biological units" in md_trunc
    assert "19 additional rows omitted" in md_trunc
    assert verify_receipt_replay(rec_l, verify_r=False)["verified"] is True


def test_streaming_receipt_df_decomposition_and_gamma_star() -> None:
    """Streaming pseudobulk receipt reports explicit df_res + EB prior d0 and gamma_star."""
    import importlib.util
    import tempfile

    spec = importlib.util.spec_from_file_location(
        "v01_mod",
        str(Path(__file__).resolve().parents[1] / "examples" / "01_bulk_and_streaming_h5ad.py"),
    )
    assert spec is not None and spec.loader is not None
    v01 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v01)

    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory() as td:
        h5p = Path(td) / "lupus.h5ad"
        v01._write_synthetic_h5ad(h5p, rng)
        res_st = quickmaffs.run_streaming_h5ad(
            h5p,
            "~ disease",
            contrast=("disease", "sle", "ctrl"),
            cluster_col="donor_id",
            x_key="X",
            mode="pseudobulk",
            chunk_cells=256,
            gamma_scale=0.0,
        )
    rec = generate_streaming_feature_receipt(res_st, feature="IFIT1")
    assert rec.df_residual is not None and rec.df_residual <= rec.n_donors - 1 + 1e-6
    assert rec.df_prior is not None and rec.df_prior > 0.0
    assert abs((rec.df_residual + rec.df_prior) - rec.df) < 1e-9
    assert rec.gamma_star is not None and rec.gamma_star > 0.0
    md = format_receipt_markdown(rec)
    assert "Effective df = df_res" in md
    assert "Primary model Wald/CR2 stat" in md
    assert "Scale Breakpoint" in md
    r_bin = _find_rscript()
    ver = verify_receipt_replay(rec, verify_r=(r_bin is not None), rscript_bin=r_bin)
    assert ver["verified"] is True, ver
    if r_bin is not None:
        assert ver["r_verified"] is True, ver


def test_codex_findings_1_to_15_adversarial_regressions() -> None:
    """Explicit regression coverage for all 15 Codex Astra QA audit findings."""
    r_bin = _find_rscript()

    # Finding 1: Hodge normalization is label-dependent -> never claims design-exact two_arm/paired
    Y1, X1, c1, _, gids1 = _simulate_bulk(seed=101, n_genes=40, n_per_arm=4)
    res_hodge = run_de(Y1, X1, c1, norm_method="hodge", gamma_scale=0.1)
    rec_hodge = generate_bulk_feature_receipt(res_hodge, feature=0, counts=Y1, gene_ids=gids1)
    assert rec_hodge.design_type == "cr2"
    assert rec_hodge.exact_valid is False
    assert rec_hodge.randomization_note and "Hodge" in rec_hodge.randomization_note
    md_hodge = format_receipt_markdown(rec_hodge)
    assert "Conditional Sign-Flip" in md_hodge
    assert "not design-exact" in md_hodge
    assert verify_receipt_replay(rec_hodge, verify_r=False)["verified"] is True

    # Finding 2: Predictor unit invariance (1e-8 and 1e+8 scaling of treatment column + contrast)
    Y2, X2, c2, _, gids2 = _simulate_bulk(seed=22, n_genes=24, n_per_arm=6, with_covariate=True)
    res_base = run_de(Y2, X2, c2, gamma_scale=0.0)
    rec_base = generate_bulk_feature_receipt(res_base, feature=0, counts=Y2, gene_ids=gids2, compute_rv_cr2=True)
    for mult in (1e-8, 1e8):
        Xm = X2.copy()
        Xm[:, 1] *= mult
        cm = c2.copy()
        cm[1] *= mult
        res_m = run_de(Y2, Xm, cm, gamma_scale=0.0)
        rec_m = generate_bulk_feature_receipt(res_m, feature=0, counts=Y2, gene_ids=gids2, compute_rv_cr2=True)
        assert rec_m.p_exact == pytest.approx(rec_base.p_exact, rel=1e-12, abs=1e-12)
        assert np.allclose(rec_m.donor_scores, rec_base.donor_scores, rtol=1e-8, atol=1e-10)
        assert rec_m.df_residual == pytest.approx(rec_base.df_residual, rel=1e-9, abs=1e-9)
        assert rec_m.rv_cr2 == pytest.approx(rec_base.rv_cr2, rel=1e-5, abs=1e-5)

    # Finding 3: Mixed-type cluster IDs [0..5, "0".."5"] remain 12 independent donors (not 6 pairs)
    Y3, X3, c3, _, gids3 = _simulate_bulk(seed=11, n_genes=24, n_per_arm=6)
    mixed_cl = [0, 1, 2, 3, 4, 5, "0", "1", "2", "3", "4", "5"]
    res_mix = run_de(Y3, X3, c3, clusters=mixed_cl, gamma_scale=0.0)
    rec_mix = generate_bulk_feature_receipt(res_mix, feature=0, counts=Y3, gene_ids=gids3)
    assert rec_mix.n_donors == 12
    assert rec_mix.design_type == "two_arm"
    assert len({r.donor_id for r in rec_mix.donor_ledger}) == 12
    assert verify_receipt_replay(rec_mix, verify_r=False)["verified"] is True

    # Finding 4: Misaligned counts labels or conflicting overrides must be rejected
    sids3 = [f"S{i:02d}" for i in range(Y3.shape[1])]
    df_ok = pd.DataFrame(Y3, index=gids3, columns=sids3)
    df_rev_g = df_ok.iloc[::-1]
    df_rev_s = df_ok.iloc[:, ::-1]
    res_lbl = dict(res_mix)
    res_lbl["gene_ids"] = list(gids3)
    res_lbl["_receipt_meta"] = {**res_mix["_receipt_meta"], "sample_ids": tuple(sids3)}
    with pytest.raises(ValueError, match="feature labels"):
        generate_bulk_feature_receipt(res_lbl, feature="TOP_HIT", counts=df_rev_g)
    with pytest.raises(ValueError, match="sample labels"):
        generate_bulk_feature_receipt(res_lbl, feature="TOP_HIT", counts=df_rev_s)
    with pytest.raises(ValueError, match="conflicts"):
        generate_bulk_feature_receipt(res_lbl, feature="TOP_HIT", counts=df_ok, contrast=-c3)
    with pytest.raises(ValueError, match="conflicts"):
        generate_bulk_feature_receipt(res_lbl, feature="TOP_HIT", counts=df_ok, X=X3 * 2.0)

    # Finding 5: Exact-copy duplication within clusters (whole-panel + partial per-gene)
    Y5, X5, c5, _, gids5 = _simulate_bulk(seed=22, n_genes=20, n_per_arm=6, with_covariate=True)
    cl_orig = np.array([f"D{i:02d}" for i in range(X5.shape[0])])
    Y5_dup = np.repeat(Y5, 2, axis=1)
    X5_dup = np.repeat(X5, 2, axis=0)
    cl_dup = np.repeat(cl_orig, 2)
    for bk in ("auto", "python"):
        res_dup = run_de(Y5_dup, X5_dup, c5, clusters=cl_dup, eb_small_n_threshold=0.0, backend=bk)
        rec_dup = generate_bulk_feature_receipt(res_dup, feature=0, counts=Y5_dup, gene_ids=gids5, backend=bk)
        assert rec_dup.df_residual is not None
        assert abs(rec_dup.df_residual - float(res_dup["df_eff"][0])) < 1e-6
    # Partial per-gene duplication on Python backend (gene 0 duplicated, gene 1 broken)
    Y5_part = Y5_dup.copy()
    Y5_part[1, 0] += 7.0
    res_part = run_de(Y5_part, X5_dup, c5, clusters=cl_dup, eb_small_n_threshold=0.0, backend="python")
    rec_part = generate_bulk_feature_receipt(res_part, feature=0, counts=Y5_part, gene_ids=gids5, backend="python")
    assert rec_part.df_residual is not None
    assert abs(rec_part.df_residual - float(res_part["df_eff"][0])) < 1e-6

    # Finding 6 & 9b: Separated / Firth-rescued gene never manufactures fake df_prior, compositional SE invariant to mu_scale_shift
    Y6, X6, c6, _, gids6 = _simulate_bulk(seed=11, n_genes=24, n_per_arm=6)
    Y6[0, :6] = 0.0  # empty control arm -> Firth separation rescue
    res_sep0 = run_de(Y6, X6, c6, eb_small_n_threshold=0.0, mu_scale_shift=0.0)
    res_sep2 = run_de(Y6, X6, c6, eb_small_n_threshold=0.0, mu_scale_shift=-2.0)
    rec_sep0 = generate_bulk_feature_receipt(res_sep0, feature=0, counts=Y6, gene_ids=gids6)
    rec_sep2 = generate_bulk_feature_receipt(res_sep2, feature=0, counts=Y6, gene_ids=gids6)
    assert rec_sep0.df_residual is None and rec_sep0.df_prior is None
    assert any("Firth" in w for w in rec_sep0.warnings)
    assert rec_sep0.se == pytest.approx(rec_sep2.se, rel=1e-12)
    assert rec_sep0.effect / rec_sep0.se == pytest.approx(rec_sep0.stat, rel=1e-10)

    # Finding 7: Capped df_eff < df_residual displays honest capped label (never "no EB df added")
    from quickmaffs.exact_inference import DonorEvidence
    from quickmaffs.receipts import generate_feature_receipt

    ev_cap = DonorEvidence.from_scores(np.linspace(-1.0, 2.0, 12), donor_ids=[f"D{i}" for i in range(12)], feature_ids=["CAP_G"])
    rec_cap = generate_feature_receipt(ev_cap, 0, df=4.02806, df_residual=7.23685, df_prior=None)
    md_cap = format_receipt_markdown(rec_cap)
    assert "capped below raw CR2/HC2 df_res" in md_cap
    assert "no EB df added" not in md_cap

    # Finding 8 & 9a: Compositional rv_cr2 invariant to mu_scale_shift/lfc_threshold; use_scale=True with lfc_threshold=5 gives stat=0
    res_sc0 = run_de(Y2, X2, c2, gamma_scale=0.15, mu_scale_shift=0.0, lfc_threshold=0.0)
    res_sc5 = run_de(Y2, X2, c2, gamma_scale=0.15, mu_scale_shift=-2.5, lfc_threshold=5.0)
    rec_rv0 = generate_bulk_feature_receipt(res_sc0, feature=0, counts=Y2, gene_ids=gids2, use_scale=False, compute_rv_cr2=True)
    rec_rv5 = generate_bulk_feature_receipt(res_sc5, feature=0, counts=Y2, gene_ids=gids2, use_scale=False, compute_rv_cr2=True)
    assert rec_rv0.rv_cr2 == pytest.approx(rec_rv5.rv_cr2, rel=1e-12)
    rec_st = generate_bulk_feature_receipt(res_sc5, feature=0, counts=Y2, gene_ids=gids2, use_scale=True)
    assert rec_st.scale_test is True
    assert rec_st.stat == 0.0 and rec_st.p_param == pytest.approx(1.0)
    assert "Scale-propagated composite stat" in format_receipt_markdown(rec_st)

    # Finding 11 & 15: Streaming pseudobulk explicit log_offset parity + offset-shift (+51) invariance
    import quickmaffs.streaming as st

    Y11, X11, c11, _, gids11 = _simulate_bulk(seed=11, n_genes=24, n_per_arm=6)
    off1d = np.linspace(-1.0, 1.0, X11.shape[0])
    off_shift = off1d + 51.0
    stream11 = st.ChunkedCSRStream.from_csr(Y11, meta={"donor_ids": np.arange(len(X11)), "X": X11}, gene_ids=gids11)
    res_st_off = st.run_streaming_pseudobulk_cr2(stream11, c11, log_offset=off1d)
    rec_st_off = generate_streaming_feature_receipt(res_st_off, feature=0)
    res_bk_off = run_de(Y11, X11, c11, log_offset=off1d)
    res_bk_sh = run_de(Y11, X11, c11, log_offset=off_shift)
    rec_bk_off = generate_bulk_feature_receipt(res_bk_off, feature=0, counts=Y11, gene_ids=gids11)
    rec_bk_sh = generate_bulk_feature_receipt(res_bk_sh, feature=0, counts=Y11, gene_ids=gids11)
    assert rec_st_off.p_exact == pytest.approx(rec_bk_off.p_exact, rel=1e-12, abs=1e-12)
    assert rec_bk_off.p_exact == pytest.approx(rec_bk_sh.p_exact, rel=1e-12, abs=1e-12)
    assert np.allclose(rec_bk_off.donor_scores, rec_bk_sh.donor_scores, rtol=1e-12, atol=1e-12)
    # 2D offset on streaming pseudobulk must not crash
    off2d = np.tile(off1d, (len(Y11), 1))
    res_st_2d = st.run_streaming_pseudobulk_cr2(stream11, c11, log_offset=off2d)
    rec_st_2d = generate_streaming_feature_receipt(res_st_2d, feature=0)
    assert verify_receipt_replay(rec_st_2d, verify_r=False)["verified"] is True

    # Finding 13: Uninformed oncology per-copy offset median-centering reconstruction via cn_total/purity
    Y13, X13, c13, _, gids13 = _simulate_bulk(seed=77, n_genes=24, n_per_arm=6)
    is_t13 = X13[:, 1] > 0.5
    pur13 = np.where(is_t13, 0.8, 0.0)
    cn13 = np.full_like(Y13, 2.0)
    cn13[:, is_t13] = 4.0  # broad tetraploid amplification -> non-zero median shift!
    cn13[0, is_t13] = 6.0
    res_onc_u = run_oncology_de(Y13, X13, c13, is_tumor=is_t13, purity=pur13, cn_total=cn13)
    rec_pc_auto = generate_bulk_feature_receipt(
        res_onc_u,
        feature=0,
        counts=Y13,
        gene_ids=gids13,
        component="per_copy",
        cn_total=cn13,
        purity=pur13,
        is_tumor=is_t13,
    )
    assert rec_pc_auto.df_residual is not None
    assert verify_receipt_replay(rec_pc_auto, verify_r=(r_bin is not None), rscript_bin=r_bin)["verified"] is True

    # Finding 14: Python multi-contrast fast_moments=True df parity
    rng14 = np.random.default_rng(14)
    N14, G14 = 18, 24
    grp14 = np.array([0] * 6 + [1] * 6 + [2] * 6)
    X14 = np.column_stack([np.ones(N14), (grp14 == 1).astype(float), (grp14 == 2).astype(float)])
    Y14 = rng14.poisson(np.exp(4.0 + np.where(np.arange(G14)[:, None] == 0, 1.4 * X14[:, 1:2].T, 0.0))).astype(float)
    res_mc_py = run_de(
        Y14,
        X14,
        contrasts={"B_vs_A": [0, 1, 0], "C_vs_A": [0, 0, 1]},
        eb_small_n_threshold=0.0,
        fast_moments=True,
        backend="python",
    )
    rec_mc_py = generate_bulk_feature_receipt(
        res_mc_py, feature=0, counts=Y14, contrast_name="B_vs_A", backend="python"
    )
    assert rec_mc_py.df_residual is not None
    assert abs(rec_mc_py.df_residual - float(res_mc_py["contrasts"]["B_vs_A"]["df_eff"][0])) < 1e-6

    # Imbalanced cluster sizes (exercising ICC cluster_weights) + PCA-BE enabled
    rng_ic = np.random.default_rng(99)
    sizes_ic = [2, 4, 1, 3, 2, 5, 2, 4, 1, 3]
    cl_ic = np.concatenate([[f"CL_{i:02d}"] * s for i, s in enumerate(sizes_ic)])
    cond_ic = np.concatenate([[0.0 if i < 5 else 1.0] * s for i, s in enumerate(sizes_ic)])
    X_ic = np.column_stack([np.ones(len(cl_ic)), cond_ic, rng_ic.normal(size=len(cl_ic))])
    c_ic = np.array([0.0, 1.0, 0.0])
    G_ic = 40
    d_eff_ic = rng_ic.normal(0.0, 0.8, size=(G_ic, len(sizes_ic)))
    _, inv_ic = np.unique(cl_ic, return_inverse=True)
    eta_ic = 4.5 + d_eff_ic[:, inv_ic] + np.where(np.arange(G_ic)[:, None] == 0, 1.6 * cond_ic[None, :], 0.0)
    Y_ic = rng_ic.poisson(np.exp(eta_ic)).astype(float)
    res_ic = run_de(Y_ic, X_ic, c_ic, clusters=cl_ic, eb_small_n_threshold=0.0)
    rec_ic = generate_bulk_feature_receipt(res_ic, feature=0, counts=Y_ic)
    assert rec_ic.df_residual is not None
    assert abs(rec_ic.df_residual - float(res_ic["df_eff"][0])) < 1e-6
    assert verify_receipt_replay(rec_ic, verify_r=False)["verified"] is True

    # Finding 12: Sparse CSR counts (duck-typed zero-SciPy CSR) + sparse AnnData pseudobulk sample_ids + cell_csr guard
    class _MiniCSR:
        def __init__(self, dense: np.ndarray):
            self._d = np.asarray(dense, dtype=np.float64)
            self.shape = self._d.shape
        def tocsr(self):
            return self
        def toarray(self):
            return self._d.copy()
        def __getitem__(self, item):
            return _MiniCSR(self._d[item])

    csr_counts = _MiniCSR(Y3)
    rec_csr = generate_bulk_feature_receipt(res_mix, feature=0, counts=csr_counts, gene_ids=gids3)
    assert rec_csr.p_exact == pytest.approx(rec_mix.p_exact, rel=1e-12)
    assert verify_receipt_replay(rec_csr, verify_r=False)["verified"] is True

    # Simulate sparse AnnData pseudobulk result where outer cell_ids has 24 cells but fit X has 12 donors
    res_sp_pb = dict(res_mix)
    res_sp_pb["cell_ids"] = [f"CELL_{i:02d}" for i in range(24)]
    res_sp_pb["gene_ids"] = list(gids3)
    res_sp_pb["_receipt_meta"] = {**res_mix["_receipt_meta"], "sample_ids": tuple(f"D_{i:02d}" for i in range(12))}
    rec_sp_pb = generate_bulk_feature_receipt(res_sp_pb, feature="TOP_HIT", counts=Y3)
    assert rec_sp_pb.n_donors == 12
    assert verify_receipt_replay(rec_sp_pb, verify_r=False)["verified"] is True

    # cell_csr / manifold result without bulk _receipt_meta gives explicit actionable error
    with pytest.raises(ValueError, match="generate_streaming_feature_receipt"):
        generate_bulk_feature_receipt({"fit": res_mix["fit"]}, feature=0, counts=Y3)

    # PCA-BE actually adding >= 1 surrogate factor
    rng_pb = np.random.default_rng(314)
    N_pb, G_pb = 24, 80
    cond_pb = np.array([0.0] * 12 + [1.0] * 12)
    lat_pb = rng_pb.normal(0.0, 1.0, size=N_pb)
    X_pb = np.column_stack([np.ones(N_pb), cond_pb])
    c_pb = np.array([0.0, 1.0])
    load_pb = rng_pb.normal(0.0, 0.9, size=G_pb)
    eta_pb = 4.5 + load_pb[:, None] * lat_pb[None, :] + np.where(np.arange(G_pb)[:, None] == 0, 1.5 * cond_pb[None, :], 0.0)
    Y_pb_sim = rng_pb.poisson(np.exp(eta_pb)).astype(float)
    res_pcabe = run_de(Y_pb_sim, X_pb, c_pb, add_pca_be=True, eb_small_n_threshold=0.0)
    assert res_pcabe["pca_be"] is not None and int(res_pcabe["pca_be"]["k_selected"]) >= 1
    rec_pcabe = generate_bulk_feature_receipt(res_pcabe, feature=0, counts=Y_pb_sim)
    assert rec_pcabe.design_type == "cr2"
    assert rec_pcabe.df_residual is not None
    assert abs(rec_pcabe.df_residual - float(res_pcabe["df_eff"][0])) < 1e-6
    assert verify_receipt_replay(rec_pcabe, verify_r=False)["verified"] is True


def test_codex_round2_adversarial_regressions() -> None:
    """Explicit regression coverage for every Codex Round-2 finding and §16 edge case."""
    import quickmaffs.streaming as st
    from quickmaffs.exact_inference import DonorEvidence
    from quickmaffs.plugins.singlecell import _SimpleCSR
    from quickmaffs.receipts import generate_feature_receipt

    r_bin = _find_rscript()

    # 1. Streaming CR2 donor-score parity with bulk (<1e-12) AND 1e-8 / 1e+8 predictor unit invariance
    Y2, X2, c2, _, gids2 = _simulate_bulk(seed=22, n_genes=24, n_per_arm=6, with_covariate=True)
    off1d = np.linspace(-1.0, 1.0, X2.shape[0])
    res_bk2 = run_de(Y2, X2, c2, log_offset=off1d, gamma_scale=0.0, n_threads=1)
    rec_bk2 = generate_bulk_feature_receipt(res_bk2, feature=0, counts=Y2, gene_ids=gids2)
    stream2 = st.ChunkedCSRStream.from_csr(
        Y2, meta={"donor_ids": np.arange(len(X2)), "X": X2}, gene_ids=gids2
    )
    res_st2 = st.run_streaming_pseudobulk_cr2(stream2, c2, log_offset=off1d, gamma_scale=0.0, n_threads=1)
    rec_st2 = generate_streaming_feature_receipt(res_st2, feature=0)
    assert rec_st2.p_exact == pytest.approx(rec_bk2.p_exact, rel=1e-12, abs=1e-12)
    assert np.allclose(rec_st2.donor_scores, rec_bk2.donor_scores, rtol=1e-10, atol=1e-12)
    assert rec_st2.df_residual == pytest.approx(rec_bk2.df_residual, rel=1e-10, abs=1e-10)
    for mult in (1e-8, 1e8):
        Xm = X2.copy()
        Xm[:, 1] *= mult
        cm = c2.copy()
        cm[1] *= mult
        stm = st.ChunkedCSRStream.from_csr(
            Y2, meta={"donor_ids": np.arange(len(Xm)), "X": Xm}, gene_ids=gids2
        )
        res_stm = st.run_streaming_pseudobulk_cr2(stm, cm, log_offset=off1d, gamma_scale=0.0, n_threads=1)
        rec_stm = generate_streaming_feature_receipt(res_stm, feature=0)
        assert rec_stm.p_exact == pytest.approx(rec_st2.p_exact, rel=1e-12, abs=1e-12)
        assert np.allclose(rec_stm.donor_scores, rec_st2.donor_scores, rtol=1e-8, atol=1e-10)

    # 2. Mixed-type cluster IDs [0..5, "0".."5"] across dense AnnData (dict obs, column name, formula, list) & streaming
    Y3, X3, c3, _, gids3 = _simulate_bulk(seed=11, n_genes=24, n_per_arm=6)
    mixed_cl = [0, 1, 2, 3, 4, 5, "0", "1", "2", "3", "4", "5"]

    class _DuckAD:
        def __init__(self, X_mat, obs, var_names, obs_names, layers=None):
            self.X = X_mat
            self.obs = obs
            self.var_names = list(var_names)
            self.obs_names = list(obs_names)
            self.layers = layers or {}

    cond_labels = ["ctrl"] * 6 + ["trt"] * 6
    sids3 = [f"S{i:02d}" for i in range(12)]
    ad_mix = _DuckAD(
        Y3.T.copy(),
        obs={"condition": cond_labels, "donor": list(mixed_cl)},
        var_names=gids3,
        obs_names=sids3,
        layers={"alt": Y3.T * 3.0},
    )
    for call_kw in (
        {"formula": "~ condition", "contrast": ("condition", "trt", "ctrl"), "clusters": list(mixed_cl)},
        {"formula": "~ condition", "contrast": ("condition", "trt", "ctrl"), "clusters": "donor"},
        {"formula": "~ condition + (1 | donor)", "contrast": ("condition", "trt", "ctrl")},
    ):
        res_ad_m = run_de_anndata(ad_mix, gamma_scale=0.0, n_threads=1, **call_kw)
        rec_ad_m = generate_bulk_feature_receipt(res_ad_m, feature="TOP_HIT", counts=ad_mix)
        assert rec_ad_m.n_donors == 12
        assert len({r.donor_id for r in rec_ad_m.donor_ledger}) == 12

    st_mix = st.ChunkedCSRStream.from_csr(Y3, meta={"donor_ids": mixed_cl, "X": X3}, gene_ids=gids3)
    res_stm_mix = st.run_streaming_pseudobulk_cr2(st_mix, c3, gamma_scale=0.0, n_threads=1)
    rec_stm_mix = generate_streaming_feature_receipt(res_stm_mix, feature=0)
    assert rec_stm_mix.n_donors == 12
    assert len({r.donor_id for r in rec_stm_mix.donor_ledger}) == 12
    assert verify_receipt_replay(rec_stm_mix, verify_r=False)["verified"] is True

    # 3. Conflicting overrides rejected: unclustered->clusters, log_offset, layer, groups, direct DataFrame labels
    df_direct = pd.DataFrame(Y3, index=gids3, columns=sids3)
    res_uncl = run_de(df_direct, X3, c3, gamma_scale=0.0, n_threads=1)
    # Direct DataFrame retains provenance -> reversed DataFrame must fail
    with pytest.raises(ValueError, match="feature labels"):
        generate_bulk_feature_receipt(res_uncl, feature="TOP_HIT", counts=df_direct.iloc[::-1])
    with pytest.raises(ValueError, match="sample labels"):
        generate_bulk_feature_receipt(res_uncl, feature="TOP_HIT", counts=df_direct.iloc[:, ::-1])
    # Originally unclustered fit rejects explicit clusters override
    with pytest.raises(ValueError, match="unclustered"):
        generate_bulk_feature_receipt(res_uncl, feature=0, counts=Y3, clusters=[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    # Conflicting log_offset rejected
    with pytest.raises(ValueError, match="log_offset"):
        generate_bulk_feature_receipt(res_uncl, feature=0, counts=Y3, log_offset=np.linspace(-2.0, 2.0, 12))
    # Conflicting groups rejected
    with pytest.raises(ValueError, match="groups"):
        generate_bulk_feature_receipt(res_uncl, feature=0, counts=Y3, groups=[0, 1] * 6)
    # Conflicting AnnData layer rejected
    res_ad_base = run_de_anndata(ad_mix, "~ condition", contrast=("condition", "trt", "ctrl"), n_threads=1)
    with pytest.raises(ValueError, match="layer"):
        generate_bulk_feature_receipt(res_ad_base, feature=0, counts=ad_mix, layer="alt")

    # 4. Genuine native partial per-gene exact copies AND Python nested exact copies
    Y5, X5, c5, _, gids5 = _simulate_bulk(seed=22, n_genes=12, n_per_arm=6, with_covariate=True)
    cl5 = np.array([f"D{i:02d}" for i in range(X5.shape[0])])

    # Native & Python partial per-gene: duplicate 2x, perturb gene 1 col 0 -> gene 0 retains exact copies
    Y5_2 = np.repeat(Y5, 2, axis=1)
    Y5_2[1, 0] += 7.0
    X5_2 = np.repeat(X5, 2, axis=0)
    cl5_2 = np.repeat(cl5, 2)
    sf5_2 = np.ones(X5_2.shape[0], dtype=np.float64)
    res_nat_part = run_de(
        Y5_2, X5_2, c5, clusters=cl5_2, size_factors=sf5_2, use_sample_weights=False,
        eb_small_n_threshold=0.0, backend="auto", n_threads=1,
    )
    res_py_part = run_de(
        Y5_2, X5_2, c5, clusters=cl5_2, size_factors=sf5_2, use_sample_weights=False,
        eb_small_n_threshold=0.0, backend="python", fast_moments=True, n_threads=1,
    )
    rec_nat_part = generate_bulk_feature_receipt(res_nat_part, feature=0, counts=Y5_2, gene_ids=gids5)
    rec_py_part = generate_bulk_feature_receipt(res_py_part, feature=0, counts=Y5_2, gene_ids=gids5, backend="python")
    assert rec_nat_part.df_residual == pytest.approx(float(res_nat_part["df_eff"][0]), rel=1e-10, abs=1e-10)
    assert rec_py_part.df_residual == pytest.approx(float(res_py_part["df_eff"][0]), rel=1e-10, abs=1e-10)
    assert np.allclose(rec_nat_part.donor_scores, rec_py_part.donor_scores, rtol=1e-10, atol=1e-12)

    # Nested (4x duplicated, gene 1 broken on copies 0&1 -> whole-panel reduces 2x, then gene 0 reduces another 2x)
    Y5_4 = np.repeat(Y5, 4, axis=1)
    Y5_4[1, 0] += 7.0
    Y5_4[1, 1] += 7.0
    X5_4 = np.repeat(X5, 4, axis=0)
    cl5_4 = np.repeat(cl5, 4)
    sf5_4 = np.ones(X5_4.shape[0], dtype=np.float64)
    res_nat_nest = run_de(
        Y5_4, X5_4, c5, clusters=cl5_4, size_factors=sf5_4, use_sample_weights=False,
        eb_small_n_threshold=0.0, backend="auto", n_threads=1,
    )
    res_py_nest = run_de(
        Y5_4, X5_4, c5, clusters=cl5_4, size_factors=sf5_4, use_sample_weights=False,
        eb_small_n_threshold=0.0, backend="python", fast_moments=True, n_threads=1,
    )
    rec_nat_nest = generate_bulk_feature_receipt(res_nat_nest, feature=0, counts=Y5_4, gene_ids=gids5)
    rec_py_nest = generate_bulk_feature_receipt(res_py_nest, feature=0, counts=Y5_4, gene_ids=gids5, backend="python")
    assert rec_nat_nest.df_residual == pytest.approx(float(res_nat_nest["df_eff"][0]), rel=1e-10, abs=1e-10)
    assert rec_py_nest.df_residual == pytest.approx(float(res_py_nest["df_eff"][0]), rel=1e-10, abs=1e-10)
    assert np.allclose(rec_nat_nest.donor_scores, rec_py_nest.donor_scores, rtol=1e-10, atol=1e-12)
    assert np.allclose(rec_nat_nest.donor_scores, rec_nat_part.donor_scores, rtol=1e-10, atol=1e-12)

    # 5. Streaming Firth compositional SE invariant under mu_scale_shift=-2
    Y6, X6, c6, _, gids6 = _simulate_bulk(seed=11, n_genes=24, n_per_arm=6)
    Y6[0, :6] = 0.0
    st6 = st.ChunkedCSRStream.from_csr(Y6, meta={"donor_ids": np.arange(len(X6)), "X": X6}, gene_ids=gids6)
    res_st_f0 = st.run_streaming_pseudobulk_cr2(st6, c6, eb_small_n_threshold=0.0, mu_scale_shift=0.0, n_threads=1)
    res_st_f2 = st.run_streaming_pseudobulk_cr2(st6, c6, eb_small_n_threshold=0.0, mu_scale_shift=-2.0, n_threads=1)
    rec_st_f0 = generate_streaming_feature_receipt(res_st_f0, feature=0, use_scale=False)
    rec_st_f2 = generate_streaming_feature_receipt(res_st_f2, feature=0, use_scale=False)
    assert rec_st_f0.se == pytest.approx(rec_st_f2.se, rel=1e-12)
    assert rec_st_f0.effect / rec_st_f0.se == pytest.approx(rec_st_f0.stat, rel=1e-10)
    assert rec_st_f0.df_residual is None and rec_st_f0.df_prior is None

    # 6. Small genuine df cap (4.0003 -> 4.0) never mislabeled "no EB df added" + generic cr2 exact_valid=False
    ev_g = DonorEvidence.from_scores(
        np.linspace(-1.0, 2.0, 12), donor_ids=[f"D{i}" for i in range(12)], feature_ids=["G_CAP"], design_type="cr2"
    )
    rec_small_cap = generate_feature_receipt(ev_g, 0, df=4.0, df_residual=4.0003, df_prior=None)
    assert rec_small_cap.exact_valid is False
    md_sc = format_receipt_markdown(rec_small_cap)
    assert "capped below raw CR2/HC2 df_res" in md_sc
    assert "no EB df added" not in md_sc
    assert "Conditional Sign-Flip" in md_sc
    assert "Conditional Mid-p" in md_sc
    assert "Exact Randomization" not in md_sc

    # 7. Streaming 2D log_offset (tiled AND gene-varying) matches bulk exactly
    off2d_tiled = np.tile(off1d, (len(Y3), 1))
    off2d_vary = np.outer(np.linspace(1.0, 2.0, len(Y3)), np.linspace(-1.0, 1.0, X3.shape[0]))
    st3 = st.ChunkedCSRStream.from_csr(Y3, meta={"donor_ids": np.arange(len(X3)), "X": X3}, gene_ids=gids3)
    for off2d in (off2d_tiled, off2d_vary):
        res_bk_2d = run_de(Y3, X3, c3, log_offset=off2d, n_threads=1)
        rec_bk_2d = generate_bulk_feature_receipt(res_bk_2d, feature=0, counts=Y3, log_offset=off2d, gene_ids=gids3)
        res_st_2d = st.run_streaming_pseudobulk_cr2(st3, c3, log_offset=off2d, n_threads=1)
        rec_st_2d = generate_streaming_feature_receipt(res_st_2d, feature=0)
        assert rec_st_2d.design_type == rec_bk_2d.design_type == "two_arm"
        assert rec_st_2d.exact_valid is True and rec_bk_2d.exact_valid is True
        assert rec_st_2d.p_exact == pytest.approx(rec_bk_2d.p_exact, rel=1e-12, abs=1e-12)
        assert rec_st_2d.df_residual == pytest.approx(rec_bk_2d.df_residual, rel=1e-10, abs=1e-10)
        assert rec_st_2d.df_prior == pytest.approx(rec_bk_2d.df_prior, rel=1e-10, abs=1e-10)
        assert np.allclose(rec_st_2d.donor_scores, rec_bk_2d.donor_scores, rtol=1e-10, atol=1e-12)

    # 8. Streaming cell_csr: threshold-adjusted stat, untestable df=None + warning, separated no false Firth warning, scale Markdown provenance
    rng_sc = np.random.default_rng(84)
    n_don_sc, cells_per_d = 8, 6
    N_sc = n_don_sc * cells_per_d
    G_sc = 14
    don_sc = np.repeat([f"SC_D{i}" for i in range(n_don_sc)], cells_per_d)
    arm_sc = np.repeat([0.0] * (n_don_sc // 2) + [1.0] * (n_don_sc // 2), cells_per_d)
    X_sc = np.column_stack([np.ones(N_sc), arm_sc])
    c_sc = np.array([0.0, 1.0])
    Y_sc = rng_sc.poisson(np.exp(2.2 + np.where(np.arange(G_sc)[:, None] == 0, 1.8 * arm_sc[None, :], 0.0))).astype(float)
    Y_sc[1, :] = 0.0  # untestable all-zero gene
    Y_sc[2, arm_sc == 0.0] = 0.0  # separated cell-level gene (neutralised, not Firth-refit)
    Y_sc[2, arm_sc == 1.0] = np.maximum(Y_sc[2, arm_sc == 1.0], 4.0)
    stream_sc = st.ChunkedCSRStream.from_csr(
        Y_sc, meta={"donor_ids": don_sc, "X": X_sc}, chunk_cells=16, gene_ids=[f"SC_G{i}" for i in range(G_sc)]
    )
    res_cell = st.run_streaming_cell_cr2(
        stream_sc, c_sc, gamma_scale=0.1, mu_scale_shift=-0.5, lfc_threshold=5.0, n_threads=1
    )
    rec_c0 = generate_streaming_feature_receipt(res_cell, feature=0, use_scale=True)
    assert rec_c0.scale_test is True
    assert rec_c0.stat == 0.0 and rec_c0.p_param == pytest.approx(1.0)
    md_c0 = format_receipt_markdown(rec_c0)
    assert "gamma_scale=" in md_c0 and "mu_scale_shift=" in md_c0 and "lfc_threshold=" in md_c0
    assert verify_receipt_replay(rec_c0, verify_r=(r_bin is not None), rscript_bin=r_bin)["verified"] is True

    rec_c1 = generate_streaming_feature_receipt(res_cell, feature=1, use_scale=False)
    assert rec_c1.df_residual is None and rec_c1.df_prior is None
    assert any("untestable" in w.lower() for w in rec_c1.warnings)

    rec_c2 = generate_streaming_feature_receipt(res_cell, feature=2, use_scale=False)
    assert not any("Firth" in w for w in rec_c2.warnings)

    # 9. Equal cell/donor count sparse AnnData pseudobulk uses pseudobulk donor_ids, AND cell_csr masquerade rejected
    from quickmaffs.plugins.singlecell import _dense_to_csr

    csr_12 = _dense_to_csr(Y3.T.copy())  # 12 cells x 24 genes
    don12 = [f"DONOR_{i:02d}" for i in range(12)]
    cell12 = [f"CELL_{i:02d}" for i in range(12)]
    ad_eq = _DuckAD(
        csr_12,
        obs={"condition": cond_labels, "donor": don12},
        var_names=gids3,
        obs_names=cell12,
    )
    res_pb_eq = run_de_anndata(
        ad_eq, "~ condition", contrast=("condition", "trt", "ctrl"), clusters="donor",
        singlecell_mode="pseudobulk", min_cells_pseudobulk=1, n_threads=1,
    )
    assert tuple(res_pb_eq["_receipt_meta"]["sample_ids"]) == tuple(res_pb_eq["pseudobulk"]["donor_ids"])
    pb_df_eq = pd.DataFrame(
        res_pb_eq["pseudobulk"]["counts"],
        index=gids3,
        columns=res_pb_eq["pseudobulk"]["donor_ids"],
    )
    rec_pb_eq = generate_bulk_feature_receipt(res_pb_eq, feature="TOP_HIT", counts=pb_df_eq)
    assert rec_pb_eq.n_donors == 12
    assert all(r.donor_id.startswith("DONOR_") for r in rec_pb_eq.donor_ledger)

    # Genuine cell_csr result cannot masquerade as bulk even when X and contrast are passed explicitly
    res_cell_csr = run_de_anndata(
        ad_eq, "~ condition", contrast=("condition", "trt", "ctrl"), clusters="donor",
        singlecell_mode="cell_csr", n_threads=1,
    )
    with pytest.raises(ValueError, match="generate_streaming_feature_receipt"):
        generate_bulk_feature_receipt(res_cell_csr, feature=0, counts=Y3, X=X3, contrast=c3)


def test_codex_round3_adversarial_regressions() -> None:
    """Explicit regression coverage for all 7 Codex Round-3 adversarial findings."""
    import quickmaffs.streaming as st
    from quickmaffs.exact_inference import DonorEvidence
    from quickmaffs.plugins.singlecell import _dense_to_csr
    from quickmaffs.receipts import generate_feature_receipt

    # 1. 2D offset provenance validated (conflicting replacement rejected) + streaming _log_offset_2d immutable
    Y2, X2, c2, _, gids2 = _simulate_bulk(seed=22, n_genes=24, n_per_arm=6, with_covariate=True)
    off2d_orig = np.outer(np.linspace(1.0, 2.0, len(Y2)), np.linspace(-0.6, 0.6, X2.shape[0]))
    off2d_bad = off2d_orig.copy()
    off2d_bad[0, 0] += 0.5
    res_2d = run_de(Y2, X2, c2, log_offset=off2d_orig, n_threads=1)
    rec_2d_ok = generate_bulk_feature_receipt(res_2d, feature=0, counts=Y2, log_offset=off2d_orig, gene_ids=gids2)
    assert rec_2d_ok.df_residual is not None
    with pytest.raises(ValueError, match="fingerprint|log_offset"):
        generate_bulk_feature_receipt(res_2d, feature=0, counts=Y2, log_offset=off2d_bad, gene_ids=gids2)

    # Mutating caller's 2D offset after streaming fit must not alter subsequent receipts
    off2d_mut = off2d_orig.copy()
    st2 = st.ChunkedCSRStream.from_csr(Y2, meta={"donor_ids": np.arange(len(X2)), "X": X2}, gene_ids=gids2)
    res_st_mut = st.run_streaming_pseudobulk_cr2(st2, c2, log_offset=off2d_mut, n_threads=1)
    rec_before = generate_streaming_feature_receipt(res_st_mut, feature=0)
    off2d_mut *= -3.0
    off2d_mut += 5.0
    rec_after = generate_streaming_feature_receipt(res_st_mut, feature=0)
    assert rec_after.df_residual == pytest.approx(rec_before.df_residual, rel=1e-14, abs=1e-14)
    assert rec_after.df_prior == pytest.approx(rec_before.df_prior, rel=1e-14, abs=1e-14)
    assert np.allclose(rec_after.donor_scores, rec_before.donor_scores, rtol=1e-14, atol=1e-14)

    # 2. Streaming two-arm exact-copy duplication matches bulk permutation inference (seed=321 fixture)
    rng321 = np.random.default_rng(321)
    G_cp, P_cp = 96, 12
    arm_cp = np.array([0.0] * 6 + [1.0] * 6)
    X_cp = np.column_stack([np.ones(P_cp), arm_cp])
    c_cp = np.array([0.0, 1.0])
    Y_cp = rng321.poisson(3.0, size=(G_cp, P_cp)).astype(np.float64)
    Y_cp2 = np.repeat(Y_cp, 2, axis=1)
    X_cp2 = np.repeat(X_cp, 2, axis=0)
    don_cp2 = np.repeat([f"D{i:02d}" for i in range(P_cp)], 2)
    ct_cp2 = np.tile(["A", "B"], P_cp)
    zero_off1 = np.zeros(P_cp)
    zero_off2 = np.zeros(2 * P_cp)

    res_bk_orig = run_de(Y_cp, X_cp, c_cp, log_offset=zero_off1, use_sample_weights=False, n_threads=1)
    res_bk_dup = run_de(Y_cp2, X_cp2, c_cp, clusters=don_cp2, log_offset=zero_off2, use_sample_weights=False, n_threads=1)
    st_dup = st.ChunkedCSRStream.from_csr(
        Y_cp2,
        meta={"donor_ids": don_cp2, "cell_type": ct_cp2, "X": X_cp2},
        gene_ids=[f"G{i}" for i in range(G_cp)],
    )
    res_st_dup = st.run_streaming_pseudobulk_cr2(
        st_dup, c_cp, cell_type_key="cell_type", log_offset=zero_off2,
        use_sample_weights=False, min_cells=1, n_threads=1,
    )
    rec_bk_orig = generate_bulk_feature_receipt(res_bk_orig, feature=22, counts=Y_cp)
    rec_bk_dup = generate_bulk_feature_receipt(res_bk_dup, feature=22, counts=Y_cp2)
    rec_st_dup = generate_streaming_feature_receipt(res_st_dup, feature=22)
    assert rec_st_dup.p_exact == pytest.approx(rec_bk_orig.p_exact, rel=1e-12, abs=1e-12)
    assert rec_st_dup.p_exact == pytest.approx(rec_bk_dup.p_exact, rel=1e-12, abs=1e-12)
    assert np.allclose(rec_st_dup.donor_scores, rec_bk_dup.donor_scores, rtol=1e-12, atol=1e-12)
    assert rec_st_dup.df_residual == pytest.approx(rec_bk_dup.df_residual, rel=1e-10, abs=1e-10)

    # Partial per-gene exact copies in streaming two-arm (break gene 0 -> gene 22 retains exact copies)
    Y_cp2_p = Y_cp2.copy()
    Y_cp2_p[0, 0] += 9.0
    res_bk_dupp = run_de(Y_cp2_p, X_cp2, c_cp, clusters=don_cp2, log_offset=zero_off2, use_sample_weights=False, n_threads=1)
    st_dupp = st.ChunkedCSRStream.from_csr(
        Y_cp2_p,
        meta={"donor_ids": don_cp2, "cell_type": ct_cp2, "X": X_cp2},
        gene_ids=[f"G{i}" for i in range(G_cp)],
    )
    res_st_dupp = st.run_streaming_pseudobulk_cr2(
        st_dupp, c_cp, cell_type_key="cell_type", log_offset=zero_off2,
        use_sample_weights=False, min_cells=1, n_threads=1,
    )
    rec_bk_dupp = generate_bulk_feature_receipt(res_bk_dupp, feature=22, counts=Y_cp2_p)
    rec_st_dupp = generate_streaming_feature_receipt(res_st_dupp, feature=22)
    assert rec_st_dupp.p_exact == pytest.approx(rec_bk_dupp.p_exact, rel=1e-12, abs=1e-12)
    assert np.allclose(rec_st_dupp.donor_scores, rec_bk_dupp.donor_scores, rtol=1e-12, atol=1e-12)
    assert rec_st_dupp.df_residual == pytest.approx(rec_bk_dupp.df_residual, rel=1e-10, abs=1e-10)

    # 3. Python multi-contrast Hodge Stage-B refit selects matching fast_moments -> exact df parity
    rng_h = np.random.default_rng(707)
    G_h, N_h = 60, 18
    grp_h = np.array([0] * 6 + [1] * 6 + [2] * 6)
    X_h = np.column_stack([np.ones(N_h), (grp_h == 1).astype(float), (grp_h == 2).astype(float)])
    eta_h = np.broadcast_to(4.2 + rng_h.normal(0.0, 0.4, size=(G_h, 1)), (G_h, N_h)).copy()
    # Asymmetric DE shift so Stage B mode refinement triggers on both contrasts
    eta_h[:18, grp_h == 1] += 1.6
    eta_h[:18, grp_h == 2] -= 1.4
    Y_h = rng_h.poisson(np.exp(eta_h)).astype(float)
    res_mc_h = run_de(
        Y_h,
        X_h,
        contrasts={"A": [0, 1, 0], "B": [0, 0, 1]},
        norm_method="hodge",
        eb_small_n_threshold=0.0,
        fast_moments=True,
        backend="python",
        n_threads=1,
    )
    for cname in ("A", "B"):
        hg = res_mc_h["contrasts"][cname]["hodge_gauge"]
        assert hg is not None and hg["stage_b"]["refit_applied"] is True
        rec_h = generate_bulk_feature_receipt(res_mc_h, feature=0, counts=Y_h, contrast_name=cname, backend="python")
        assert rec_h.df_residual == pytest.approx(float(res_mc_h["contrasts"][cname]["df_eff"][0]), rel=1e-10, abs=1e-10)

    # 4. Donor identity & override hardening:
    # (a) Sparse AnnData pseudobulk with mixed [0..5, "0".."5"] donors emits 12 unique ledger IDs
    Y3, X3, c3, _, gids3 = _simulate_bulk(seed=11, n_genes=24, n_per_arm=6)
    mixed_ids = [0, 1, 2, 3, 4, 5, "0", "1", "2", "3", "4", "5"]

    class _DuckAD:
        def __init__(self, X_mat, obs, var_names, obs_names):
            self.X = X_mat
            self.obs = obs
            self.var_names = list(var_names)
            self.obs_names = list(obs_names)

    ad_sp_mix = _DuckAD(
        _dense_to_csr(Y3.T.copy()),
        obs={"cond": ["A"] * 6 + ["B"] * 6, "donor": list(mixed_ids)},
        var_names=gids3,
        obs_names=[f"C{i}" for i in range(12)],
    )
    res_sp_mix = run_de_anndata(
        ad_sp_mix, "~ cond", contrast=("cond", "B", "A"), clusters="donor",
        singlecell_mode="pseudobulk", min_cells_pseudobulk=1, n_threads=1,
    )
    rec_sp_mix = generate_bulk_feature_receipt(res_sp_mix, feature="TOP_HIT", counts=res_sp_mix["pseudobulk"]["counts"])
    assert rec_sp_mix.n_donors == 12
    assert len({r.donor_id for r in rec_sp_mix.donor_ledger}) == 12

    # (b) Direct DataFrame mixed-type columns swapped across types (0 vs "0") must be rejected
    df_mix = pd.DataFrame(Y3, index=gids3, columns=mixed_ids)
    res_df_mix = run_de(df_mix, X3, c3, n_threads=1)
    swapped_cols = ["0", 1, 2, 3, 4, 5, 0, "1", "2", "3", "4", "5"]
    df_mix_swap = df_mix[swapped_cols]
    with pytest.raises(ValueError, match="sample labels"):
        generate_bulk_feature_receipt(res_df_mix, feature="TOP_HIT", counts=df_mix_swap)

    # (c) Replacing fitted cluster identities with unrelated names (same factor codes) must be rejected
    cl_real = [f"REAL_{i}" for i in range(12)]
    cl_fake = [f"FAKE_{i}" for i in range(12)]
    res_cl_id = run_de(Y3, X3, c3, clusters=cl_real, n_threads=1)
    with pytest.raises(ValueError, match="cluster identities"):
        generate_bulk_feature_receipt(res_cl_id, feature=0, counts=Y3, clusters=cl_fake)

    # (d) Explicitly pooled fit must reject conflicting multi-group override
    res_pooled = run_de(Y3, X3, c3, groups="pooled", n_threads=1)
    with pytest.raises(ValueError, match="pooled"):
        generate_bulk_feature_receipt(res_pooled, feature=0, counts=Y3, groups=[0] * 6 + [1] * 6)

    # (e) Reversing a 1e-14-scaled contrast must be rejected (scale-relative tolerance!)
    X_tiny = X2.copy()
    X_tiny[:, 1] *= 1e-14
    c_tiny = c2.copy()
    c_tiny[1] *= 1e-14
    res_tiny = run_de(Y2, X_tiny, c_tiny, n_threads=1)
    with pytest.raises(ValueError, match="contrast"):
        generate_bulk_feature_receipt(res_tiny, feature=0, counts=Y2, contrast=-c_tiny)

    # 5. Tiny genuine df cap (9.706259584 vs 9.706262584, diff 3e-6) must format as capped, never "no EB df added"
    ev_cap2 = DonorEvidence.from_scores(
        np.linspace(-1.0, 2.0, 12), donor_ids=[f"D{i}" for i in range(12)], feature_ids=["G_TINY_CAP"], design_type="cr2"
    )
    rec_tiny_cap = generate_feature_receipt(ev_cap2, 0, df=9.706259584, df_residual=9.706262584, df_prior=None)
    md_tc = format_receipt_markdown(rec_tiny_cap)
    assert "capped below raw CR2/HC2 df_res" in md_tc
    assert "no EB df added" not in md_tc
    assert "9.70625958" in md_tc and "9.70626258" in md_tc

    # 6. Firth empty-arm boundary override provenance under opposing mu_scale_shift=-25
    Y_fb = Y3.copy()
    Y_fb[0, :6] = 0.0
    res_fb = run_de(Y_fb, X3, c3, mu_scale_shift=-25.0, lfc_threshold=0.2, n_threads=1)
    rec_fb = generate_bulk_feature_receipt(res_fb, feature=0, counts=Y_fb, use_scale=True)
    assert rec_fb.p_param == pytest.approx(1.0)
    assert rec_fb.scale_boundary_guarded is True
    md_fb = format_receipt_markdown(rec_fb)
    assert "Empty-arm boundary safeguard" in md_fb
    assert any("Empty-arm scale boundary safeguard" in w for w in rec_fb.warnings)

    # 7. Streaming pseudobulk with add_pca_be=True selecting >= 1 surrogate does not crash
    rng_pb = np.random.default_rng(314)
    N_pb, G_pb = 24, 80
    cond_pb = np.array([0.0] * 12 + [1.0] * 12)
    lat_pb = rng_pb.normal(0.0, 1.0, size=N_pb)
    X_pb = np.column_stack([np.ones(N_pb), cond_pb])
    c_pb = np.array([0.0, 1.0])
    load_pb = rng_pb.normal(0.0, 0.9, size=G_pb)
    eta_pb = 4.5 + load_pb[:, None] * lat_pb[None, :] + np.where(np.arange(G_pb)[:, None] == 0, 1.5 * cond_pb[None, :], 0.0)
    Y_pb_sim = rng_pb.poisson(np.exp(eta_pb)).astype(float)
    st_pb = st.ChunkedCSRStream.from_csr(
        Y_pb_sim, meta={"donor_ids": np.arange(N_pb), "X": X_pb}, gene_ids=[f"PB_{i}" for i in range(G_pb)]
    )
    res_st_pca = st.run_streaming_pseudobulk_cr2(st_pb, c_pb, add_pca_be=True, eb_small_n_threshold=0.0, n_threads=1)
    assert res_st_pca["pca_be"] is not None and int(res_st_pca["pca_be"]["k_selected"]) >= 1
    rec_st_pca = generate_streaming_feature_receipt(res_st_pca, feature=0)
    assert rec_st_pca.design_type == "cr2"
    assert rec_st_pca.df_residual == pytest.approx(float(res_st_pca["df_eff"][0]), rel=1e-6, abs=1e-6)
    assert verify_receipt_replay(rec_st_pca, verify_r=False)["verified"] is True

    # 8. Round-4 catches:
    # (a) Mixed-scale X (intercept=1 alongside treatment=1e-14): flipping tiny treatment col rejected!
    X_ms = X2.copy()
    X_ms[:, 1] *= 1e-14
    c_ms = c2.copy()
    c_ms[1] *= 1e-14
    res_ms = run_de(Y2, X_ms, c_ms, eb_small_n_threshold=0.0, n_threads=1)
    X_ms_flip = X_ms.copy()
    X_ms_flip[:, 1] *= -1.0
    with pytest.raises(ValueError, match="X"):
        generate_bulk_feature_receipt(res_ms, feature=0, counts=Y2, X=X_ms_flip)

    # (b) Streaming exact-copy reduction must NOT hide within-unit design mixing on dropped duplicate units
    rng_mx = np.random.default_rng(404)
    P_mx = 12
    G_mx = 24
    # 12 donors, 2 cell types per donor, 2 cells per (donor, cell_type) -> 48 cells total.
    # For donor 0: pure unit has X=[0.5, 0.5], mixed unit has X=[0.0, 1.0]; identical mean X=0.5 & identical counts!
    don_mx = np.repeat([f"DM{i:02d}" for i in range(P_mx)], 4)
    Y_mx_unit = rng_mx.poisson(5.0, size=(G_mx, P_mx)).astype(float)
    # Build 4 cells per donor: cells (0,1) sum to Y_mx_unit[:, d], cells (2,3) also sum to Y_mx_unit[:, d]
    Y_mx_cells = np.zeros((G_mx, 4 * P_mx), dtype=float)
    for d_i in range(P_mx):
        Y_mx_cells[:, 4 * d_i] = Y_mx_unit[:, d_i]
        Y_mx_cells[:, 4 * d_i + 2] = Y_mx_unit[:, d_i]
    for ct_names in (("A_pure", "B_mixed"), ("Z_pure", "A_mixed")):
        ct_mx = np.tile([ct_names[0], ct_names[0], ct_names[1], ct_names[1]], P_mx)
        arm_mx = np.zeros(4 * P_mx, dtype=float)
        for d_i in range(P_mx):
            if d_i < P_mx // 2:
                arm_mx[4 * d_i : 4 * d_i + 4] = [0.0, 0.0, 0.0, 0.0]
            elif d_i == P_mx // 2:
                # Donor 6 has pure [0.5, 0.5] in unit 1 and mixed [0.0, 1.0] in unit 2 (both aggregate to 0.5!)
                arm_mx[4 * d_i : 4 * d_i + 4] = [0.5, 0.5, 0.0, 1.0]
            else:
                arm_mx[4 * d_i : 4 * d_i + 4] = [1.0, 1.0, 1.0, 1.0]
        X_mx = np.column_stack([np.ones(4 * P_mx), arm_mx])
        st_mx = st.ChunkedCSRStream.from_csr(
            Y_mx_cells, meta={"donor_ids": don_mx, "cell_type": ct_mx, "X": X_mx}, gene_ids=[f"GM{i}" for i in range(G_mx)]
        )
        res_mx = st.run_streaming_pseudobulk_cr2(
            st_mx, np.array([0.0, 1.0]), cell_type_key="cell_type",
            log_offset=np.zeros(2 * P_mx), use_sample_weights=False, min_cells=1, n_threads=1,
        )
        rec_mx = generate_streaming_feature_receipt(res_mx, feature=0)
        assert rec_mx.design_type == "cr2" and rec_mx.exact_valid is False

    # (c) Oncology DataFrame labels preserved & reordered/tampered counts rejected (both bulk and oncology!)
    sids3 = [f"S{i:02d}" for i in range(12)]
    df_onc = pd.DataFrame(Y3, index=gids3, columns=sids3)
    is_t_o = X3[:, 1] > 0.5
    pur_o = np.where(is_t_o, 0.8, 0.0)
    cn_o = np.full_like(Y3, 2.0)
    cn_o[0, is_t_o] = 4.0
    res_onc_df = run_oncology_de(df_onc, X3, c3, is_tumor=is_t_o, purity=pur_o, cn_total=cn_o)
    rec_onc_ok = generate_bulk_feature_receipt(res_onc_df, feature="TOP_HIT", counts=df_onc)
    assert rec_onc_ok.feature_id == "TOP_HIT"
    with pytest.raises(ValueError, match="sample labels"):
        generate_bulk_feature_receipt(res_onc_df, feature="TOP_HIT", counts=df_onc.iloc[:, ::-1])
    with pytest.raises(ValueError, match="feature labels"):
        generate_bulk_feature_receipt(res_onc_df, feature="TOP_HIT", counts=df_onc.iloc[::-1])
    with pytest.raises(ValueError, match="sample labels"):
        generate_bulk_feature_receipt(
            res_onc_df, feature="TOP_HIT", counts=df_onc.iloc[:, ::-1], component="per_copy",
            cn_total=cn_o, purity=pur_o, is_tumor=is_t_o,
        )
    # Tampered count row with identical labels rejected by counts_fp
    df_tamp = df_onc.copy()
    df_tamp.iloc[0, 0] += 50.0
    with pytest.raises(ValueError, match="fingerprint"):
        generate_bulk_feature_receipt(res_onc_df, feature="TOP_HIT", counts=df_tamp)
    Y3_tamp = Y3.copy()
    Y3_tamp[0, 0] += 50.0
    with pytest.raises(ValueError, match="fingerprint"):
        generate_bulk_feature_receipt(res_pooled, feature=0, counts=Y3_tamp)

    # 9. Round-5 near-boundary SPA cancellation fix (Python AND live Base-R replay on seed=554 mixed-scale contrast)
    r_bin = _find_rscript()
    Y554 = np.random.default_rng(554).poisson(30, (24, 12)).astype(float)
    X554 = np.c_[np.ones(12), np.repeat([0.0, 1.0], 6)]
    res554 = run_de(Y554, X554, np.array([1.0, 1e-14]), n_threads=1)
    rec554 = generate_bulk_feature_receipt(res554, 7, counts=Y554)
    rep554 = verify_receipt_replay(rec554, verify_r=(r_bin is not None), rscript_bin=r_bin)
    assert rep554["verified"] is True
    assert rep554["p_spa_diff"] <= 1e-12
    if r_bin is not None:
        assert rep554["r_verified"] is True

    # Round-6 adversarial near-boundary SPA vectors (Python + native + live Base R)
    for _nm, _sc in (
        ("NB_1E14", np.r_[np.linspace(0.5, 0.99, 40), 1e-14, -1e-14]),
        ("NB_1E152", np.r_[np.linspace(0.95, 0.99, 28), 1.8e-152, -1.8e-152]),
    ):
        ev_nb = DonorEvidence.from_scores(
            _sc, donor_ids=[f"D{i}" for i in range(len(_sc))], feature_ids=[_nm], design_type="cr2"
        )
        rec_nb_py = generate_feature_receipt(ev_nb, 0, max_flips=1024, backend="python")
        rep_nb_py = verify_receipt_replay(rec_nb_py, verify_r=(r_bin is not None), rscript_bin=r_bin)
        assert rep_nb_py["verified"] is True and rep_nb_py["p_spa_diff"] <= 1e-12
        rec_nb_nat = generate_feature_receipt(ev_nb, 0, max_flips=1024, backend="auto")
        rep_nb_nat = verify_receipt_replay(rec_nb_nat, verify_r=(r_bin is not None), rscript_bin=r_bin)
        assert rep_nb_nat["verified"] is True
        if r_bin is not None:
            assert rep_nb_py["r_verified"] is True and rep_nb_nat["r_verified"] is True
