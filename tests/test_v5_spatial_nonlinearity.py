"""Unit tests for QuickMAFFS v5.0.1 spatial non-linearity (q-1)-df curvature test,
same-donor joint border-peak summarizer, and negative-control cross-reactivity audit.
"""
from __future__ import annotations

import sys

import numpy as np
import pytest

import quickmaffs
from quickmaffs import (
    audit_spatial_negative_controls,
    run_spatial_gradient_cr2,
    summarize_spatial_border_peaks,
)


def _make_multi_donor_spatial(seed: int = 20261212, P: int = 5, n_per_donor: int = 400):
    rng = np.random.default_rng(seed)
    coords_l, don_l, sec_l, sdist_l, area_l = [], [], [], [], []
    Y_blocks = []
    # 20 genes:
    #   0..9  : pure null (flat across boundary)
    #   10..14: pure moderate linear gradient (beta = +0.35 * t_lin) -> significant omnibus, NULL nonlinear!
    #   15..19: strong border-wall peak at d = 0 (exp(-(d/12)^2)) -> significant BOTH omnibus AND nonlinear!
    G = 20
    for d in range(P):
        x = rng.uniform(-60.0, 60.0, size=n_per_donor)
        y = rng.uniform(-60.0, 60.0, size=n_per_donor)
        xy = np.column_stack([x, y])
        sdist = x.copy()  # signed distance in [-60, +60]
        t_lin = np.tanh(sdist / 25.0)
        area = rng.uniform(50.0, 120.0, size=n_per_donor)
        sf = rng.lognormal(0.0, 0.2, size=n_per_donor)

        lam = np.full((G, n_per_donor), 3.0, dtype=np.float64) * sf[None, :]
        # Linear genes 10..14
        lam[10:15] *= np.exp(0.35 * t_lin)[None, :]
        # Border-wall peak genes 15..19
        bump = np.exp(-((sdist / 12.0) ** 2))
        lam[15:20] *= np.exp(1.25 * bump)[None, :]

        # NB counts (phi = 0.2)
        shape = 1.0 / 0.2
        rates = rng.gamma(shape, lam / shape)
        Y_d = rng.poisson(rates).astype(np.float64)

        coords_l.append(xy)
        don_l.append(np.full(n_per_donor, f"D{d}", dtype=object))
        sec_l.append(np.full(n_per_donor, f"D{d}_S0", dtype=object))
        sdist_l.append(sdist)
        area_l.append(area)
        Y_blocks.append(Y_d)

    Y = np.hstack(Y_blocks)
    coords = np.vstack(coords_l)
    donors = np.concatenate(don_l).astype(str)
    sections = np.concatenate(sec_l).astype(str)
    sdist = np.concatenate(sdist_l)
    area = np.concatenate(area_l)
    genes = [f"G{i}" for i in range(G)]
    return Y, coords, donors, sections, sdist, area, genes


def test_spatial_nonlinearity_distinguishes_border_peak_from_linear_and_null():
    Y, coords, donors, sections, sdist, area, genes = _make_multi_donor_spatial(seed=101)
    t_grad = np.tanh(sdist / 25.0)
    res = run_spatial_gradient_cr2(
        Y, coords, donor_ids=donors, section_ids=sections,
        gradient_values=t_grad, apply_tanh=False, standardize_gradient=False,
        gene_names=genes, spline_df=3, matern_max_rank=32, nystrom_landmarks=96,
        r=4, conjunction_method="bonferroni", background_covariate=area,
    )
    assert "p_nonlinear" in res and "q_nonlinear_bh" in res and "donor_F_nonlinear" in res
    q_omn = np.asarray(res["q_pc_bh"], dtype=np.float64)
    q_nl = np.asarray(res["q_nonlinear_bh"], dtype=np.float64)

    # Pure null genes (0..9): 0 BH FPs on both omnibus and nonlinear
    assert int(np.sum(q_omn[:10] <= 0.05)) == 0
    assert int(np.sum(q_nl[:10] <= 0.05)) == 0

    # Pure moderate linear genes (10..14): significant omnibus, NOT falsely flagged as nonlinear!
    assert int(np.sum(q_omn[10:15] <= 0.05)) >= 4
    assert int(np.sum(q_nl[10:15] <= 0.05)) == 0

    # Border-wall peak genes (15..19): significant BOTH omnibus AND nonlinear!
    assert int(np.sum(q_omn[15:20] <= 0.05)) == 5
    assert int(np.sum(q_nl[15:20] <= 0.05)) == 5

    # Joint border-peak summary: border genes have 5/5 joint peaks, linear genes have 0/5!
    pk = summarize_spatial_border_peaks(
        res, Y, donors, sdist, decay_scale=25.0, border_half_width=25.0, deep_threshold=40.0
    )
    for gi in range(15, 20):
        d = pk[f"G{gi}"]
        assert d["n_donors_joint_peak"] == 5
        assert d["n_donors_joint_peak_sig_nl"] == 5
        assert abs(d["med_peak_d"]) <= 8.0
    for gi in range(10, 15):
        assert pk[f"G{gi}"]["n_donors_joint_peak"] == 0


def test_summarize_border_peaks_strict_same_donor_intersection():
    """Verify separate spline/empirical peaks in disjoint donors produce joint_peak == 0."""
    Y, coords, donors, sections, sdist, area, genes = _make_multi_donor_spatial(seed=202, P=4, n_per_donor=300)
    t_grad = np.tanh(sdist / 25.0)
    res = run_spatial_gradient_cr2(
        Y, coords, donor_ids=donors, section_ids=sections,
        gradient_values=t_grad, apply_tanh=False, standardize_gradient=False,
        gene_names=genes, spline_df=3, matern_max_rank=24, nystrom_landmarks=80,
        r=3, conjunction_method="bonferroni", background_covariate=area,
    )
    # Construct synthetic mismatch on G0: D0 & D1 have spline peak only; D2 & D3 have empirical peak only
    res_mod = dict(res)
    theta_mod = np.array(res["donor_theta"], copy=True)
    # Copy peak spline coeffs from G15 onto D0, D1 of G0; zero out D2, D3
    theta_mod[0, 0] = theta_mod[0, 15]
    theta_mod[1, 0] = theta_mod[1, 15]
    theta_mod[2, 0] = 0.0
    theta_mod[3, 0] = 0.0
    res_mod["donor_theta"] = theta_mod

    Y_mod = Y.copy()
    Y_mod[0] = 2.0  # flat empirical everywhere first
    # Boost empirical border ONLY in D2, D3 (not D0, D1)
    m_border = (np.isin(donors, ["D2", "D3"])) & (np.abs(sdist) <= 12.0)
    Y_mod[0, m_border] = 12.0

    pk = summarize_spatial_border_peaks(res_mod, Y_mod, donors, sdist, decay_scale=25.0)
    g0 = pk["G0"]
    assert g0["n_donors_spline_peak"] == 2
    assert g0["n_donors_emp_peak"] == 2
    assert g0["n_donors_joint_peak"] == 0


def test_audit_spatial_negative_controls_flags_off_target_probe():
    rng = np.random.default_rng(7)
    N = 2000
    donors = np.repeat(["D0", "D1", "D2", "D3"], N // 4)
    is_target = rng.random(N) < 0.5
    area = rng.uniform(50.0, 100.0, size=N)
    # 5 NegControls: first 4 uniform per area; 5th physically 10x enriched in target (like NegControlProbe_00035)
    Y = np.zeros((5, N), dtype=np.float64)
    for g in range(4):
        Y[g] = rng.poisson(0.002 * area)
    Y[4] = rng.poisson(np.where(is_target, 0.020 * area, 0.002 * area))
    audit = audit_spatial_negative_controls(
        Y, [f"Neg_{i}" for i in range(5)], np.ones(5, dtype=bool), is_target, donors, area, fold_threshold=3.0
    )
    assert audit["n_flagged_cross_reactive"] == 1
    assert audit["flagged_features"][0]["feature"] == "Neg_4"
    assert audit["flagged_features"][0]["median_bg_rate_ratio"] > 5.0


def test_spatial_donor_spa_recovers_moderate_multidonor_signal_at_large_P():
    """At P=16, donor-level SPA sign-flip recovers moderate donor-consistent gradients cleanly with 0 null FPs."""
    rng = np.random.default_rng(303)
    P, n_d, G = 16, 150, 20
    coords_l, don_l, sec_l, grad_l, area_l, Y_l = [], [], [], [], [], []
    for d in range(P):
        x = rng.uniform(-50.0, 50.0, size=n_d)
        y = rng.uniform(-50.0, 50.0, size=n_d)
        g_val = np.tanh(x / 25.0)
        area = rng.uniform(50.0, 100.0, size=n_d)
        lam = np.full((G, n_d), 3.0, dtype=np.float64)
        # Genes 15..17 (+0.22) and 18..19 (-0.22) balanced so library size stays invariant; 0..14 are pure null
        lam[15:18] *= np.exp(0.22 * g_val)[None, :]
        lam[18:20] *= np.exp(-0.22 * g_val)[None, :]
        Y_d = rng.poisson(rng.gamma(5.0, lam / 5.0)).astype(np.float64)
        coords_l.append(np.column_stack([x, y]))
        don_l.append(np.full(n_d, f"D{d:02d}", dtype=object))
        sec_l.append(np.full(n_d, f"D{d:02d}_S0", dtype=object))
        grad_l.append(g_val)
        area_l.append(area)
        Y_l.append(Y_d)

    res = run_spatial_gradient_cr2(
        np.hstack(Y_l), np.vstack(coords_l),
        donor_ids=np.concatenate(don_l).astype(str),
        section_ids=np.concatenate(sec_l).astype(str),
        gradient_values=np.concatenate(grad_l),
        apply_tanh=False, standardize_gradient=False,
        gene_names=[f"G{i}" for i in range(G)],
        spline_df=1, matern_max_rank=24, nystrom_landmarks=64,
        r=12, conjunction_method="bonferroni",
        background_covariate=np.concatenate(area_l),
    )
    assert res["donor_signflip_method"] == "exact"
    assert np.allclose(res["p_donor_signflip"], res["p_donor_spa"], equal_nan=True)
    q_spa = np.asarray(res["q_donor_signflip_bh"], dtype=np.float64)
    assert int(np.sum(q_spa[:15] <= 0.05)) == 0
    assert int(np.sum(q_spa[15:20] <= 0.05)) == 5


def test_codex_qa_hardening_guards():
    """Lock in Codex QA hardening invariants: gradient_transform check, CSC guard, same-direction audit."""
    Y, coords, donors, sections, sdist, area, genes = _make_multi_donor_spatial(seed=404, P=4, n_per_donor=250)
    t_grad = np.tanh(sdist / 25.0)
    res = run_spatial_gradient_cr2(
        Y, coords, donor_ids=donors, section_ids=sections,
        gradient_values=t_grad, apply_tanh=False, standardize_gradient=False,
        gene_names=genes, spline_df=3, matern_max_rank=24, nystrom_landmarks=64,
        r=3, conjunction_method="bonferroni", background_covariate=area,
    )
    # 1. Mismatched gradient_transform must fail loudly instead of evaluating on wrong scale
    with pytest.raises(ValueError, match="does not match gradient_transform"):
        summarize_spatial_border_peaks(res, Y, donors, sdist, gradient_transform="identity")

    # 2. CSC-like sparse object must be rejected in both helpers
    class _FakeCSC:
        format = "csc"
        indptr = np.zeros(Y.shape[1] + 1, dtype=np.int64)
        indices = np.zeros(0, dtype=np.int32)
        data = np.zeros(0, dtype=np.float64)

    with pytest.raises(ValueError, match="gene-major CSR"):
        summarize_spatial_border_peaks(res, _FakeCSC(), donors, sdist, decay_scale=25.0)
    with pytest.raises(ValueError, match="gene-major CSR"):
        audit_spatial_negative_controls(
            _FakeCSC(), genes, np.ones(len(genes), dtype=bool), sdist > 0, donors, area
        )

    # 3. Same-direction & min_donors_eligible guards on negative-control audit
    rng = np.random.default_rng(11)
    N = 2000
    don4 = np.repeat(["D0", "D1", "D2", "D3"], N // 4)
    tgt = rng.random(N) < 0.5
    bg = np.full(N, 80.0, dtype=np.float64)
    Yc = np.zeros((3, N), dtype=np.float64)
    # Row 0: opposite-direction 10x enrichment (2 donors high, 2 donors low) -> NOT flagged
    high_d = np.isin(don4, ["D0", "D1"])
    rate0 = np.where(high_d, np.where(tgt, 0.02, 0.002), np.where(tgt, 0.002, 0.02))
    Yc[0] = rng.poisson(rate0 * bg)
    # Row 1: enriched in only 1 eligible donor (other 3 have zero counts) -> NOT flagged
    only_d0 = don4 == "D0"
    Yc[1] = np.where(only_d0, rng.poisson(np.where(tgt, 0.02, 0.002) * bg), 0.0)
    # Row 2: consistent same-direction enrichment across all 4 donors -> FLAGGED
    Yc[2] = rng.poisson(np.where(tgt, 0.02, 0.002) * bg)

    audit = audit_spatial_negative_controls(
        Yc, ["OppDir", "SingleDonor", "Consistent"], np.ones(3, dtype=bool), tgt, don4, bg
    )
    assert audit["n_flagged_compartment_enriched"] == 1
    assert [f["feature"] for f in audit["flagged_features"]] == ["Consistent"]
    assert audit["flagged_features"][0]["direction"] == "target_enriched"


