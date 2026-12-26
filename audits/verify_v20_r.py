"""Run after R CMD INSTALL with R_LIBS and PATH pointing at the test install.

Base R generates the fixtures, tests all registered calls and writes binary64
arrays. Compare all returned fields, including shapes and nonfinite locations,
to the Python bindings of the same kernels. Neither side needs SciPy.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.modules["scipy"] = None

import numpy as np
import quickmaffs as qm
from quickmaffs import _native_continuous as cont
from quickmaffs import _native_glmm_eb as glmm
from quickmaffs import _native_robust_eb as eb
from quickmaffs.continuous import _canonicalize_design_and_contrasts


def references(Y, X, pred, weights, counts, s2, donor, plex, cells, coords, summary_data,
               el_mat, bim_counts, bim_arm, bim_depth):
    g, n = Y.shape
    c = np.array([0., 1.])
    partial = Y.copy()
    partial[0, 0] = np.nan
    robust = qm.fit_f_dist_robustly(s2, np.full(g, 6.))
    assert robust["native"]
    treat = eb.mccarthy_smyth_treat_p_native(Y[0], np.full(n, .45), np.full(n, 12.), .5, -.1)
    norm, shifts = cont.mode_center_log2(partial)
    Q, cq, est, back, hat, v, rank = _canonicalize_design_and_contrasts(X, c[None, :])
    voom = cont.voom_weights(Y, np.ones(g, bool), Q, n - rank, counts.sum(0), None)
    full = np.all(np.isfinite(partial) & (weights > 0), axis=1)
    wls = cont.wls_huber_batch(partial, weights, X, c[None, :], Q, cq, est, back, hat, v,
                               n - rank, True, 0., np.flatnonzero(full), np.flatnonzero(~full))
    opts = dict(eb_moderate=True, eb_trend=True, eb_robust=True, d0_cap=50.)
    k = len(np.unique(donor))
    stage = glmm.reml_batch(partial, X, c, donor, k)
    fit = glmm.fit_batch(stage, g, len(c), k, np.full(g, stage["scale"]), **opts)
    rc, pair = glmm.pair_batch(Y, pred, None, donor, k, **opts)
    assert rc == 0
    poisson = qm.thinning.thin_counts(counts.T.astype(np.uint64), rho=(2, 5), seed=1729, split_id=3)
    gaussian = qm.thinning.thin_gaussian(Y.T, noise_sd=.75, rho=.4, seed=1729, split_id=3)
    i = np.arange(cells.shape[1])
    plan = qm.spatial_reml.spatial_plan(coords, i // 12, i // 6, i % 2, cells.sum(0))
    csr = np.arange(len(cells)+1)*i.size, np.tile(i, len(cells)), cells.ravel()
    spatial = qm.spatial_reml.spatial_de(csr, plan)
    multi = qm.joint_multiomic
    crossed = multi.run_glmm_crossed_eb(Y, X, c, donor, plex)
    ids = np.arange(n)
    tissue = ["lung"] * n
    joint = multi.run_joint_rna_prot(Y, pred, X, c, donor=donor, plex=plex, sample_ids=(ids, ids),
                                     tissue=(tissue, tissue), condition=(X[:, 1], X[:, 1]))
    paired = dict(X=X, contrast=c, donor=ids, sample_ids=(ids, ids),
                  tissue=(tissue, tissue), condition=(X[:, 1], X[:, 1]))
    protein = np.where(pred[:4] > 0, pred[:4], np.nan)
    limit = multi.run_joint_rna_prot(Y[:4], protein, missing="limit", limit=0, **paired)
    state = np.isnan(protein).astype(np.uint8)
    state[:, 0], protein[:, 0] = 2, np.nan
    curve = np.array([X[:, 1]/4, np.ones(n), np.full(n, .875)])
    dpc = multi.run_joint_rna_prot(Y[:4], protein, missing="dpc", dpc=curve, state=state, **paired)
    dpc_cal = multi.run_joint_rna_prot(
        Y[:4], protein, missing="dpc", dpc=curve, state=state,
        kappa_se=0.2, dpc_cov=np.array([0.05, -0.01, 0.02]), cal_df=23.0, **paired,
    )
    bounds = qm.causal_sens.sensitivity_bounds([-1.4, .5], [12., 18.], 8, 22, a=.1, b=.15,
                                               gamma_scale=.05)
    coupled = qm.causal_sens.coupled_sensitivity_bounds(
        [-1.4, .5], [12., 18.], 8, 22, df_prior=6., s2_prior=.6, a=.1, b=.15,
        gamma_scale=.05, pi_z=.25, r_y_max=.3, winsor_tail_p=(.05, .10),
        g_total=100, panel_mode=False,
    )
    donor_el = qm.spatial_reml.donor_el_test(el_mat, mu0=0.0, inference="ael")
    bim_bc = qm.thinning.thinned_bimodality(
        bim_counts.T.astype(np.uint32), bim_arm.astype(np.int32), bim_depth,
        seed=42, repeats=1, draws=500, h_stop=20,
    )
    # Compare the full C JSON before the Python wrapper adds derived fields.
    job = qm.proof_carrier._Job
    return dict(
        robust_eb=robust, treat_p=treat, contrast_arm_leverage=eb.contrast_arm_leverage_native(X, c[None, :]),
        tmm_norm_factors=cont.tmm_norm_factors(counts), mode_center_log2=dict(norm=norm, shifts=shifts),
        voom_weights=voom, continuous_wls_huber=wls, glmm_eb_fit=fit, glmm_pair_eb=pair,
        thin_poisson_split=poisson._asdict(), thin_gaussian_split=gaussian._asdict(),
        spatial_match_eval=spatial, glmm_crossed_eb=crossed, joint_rna_prot=joint,
        e2g_split=multi.e2g_split(Y, pred, plex, donor),
        joint_limit=limit, joint_dpc=dpc, joint_dpc_cal=dpc_cal,
        known_cov=multi.run_joint_rna_prot(summary=summary_data, mode="known_cov"),
        causal_sens_bounds=bounds, causal_sens_coupled=coupled,
        spatial_donor_el=donor_el, thinned_bimodality_bc=bim_bc,
        proof_preflight=job(Y, X, c, units=ids, family="log", selection="none", assignment="random").export(0),
        repeated_preflight=job(Y, X, c, units=donor, family="log", topology="repeated").export(0),
        count_preflight=job(counts, X, c, units=ids, family="counts", exposure=counts.sum(0)).export(0),
    )


def main():
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["Rscript", "--vanilla", str(ROOT / "r/tests/test_v20_native.R")],
                       env={**os.environ, "QM_V20_PARITY_DIR": tmp}, check=True)
        inputs, outputs = {}, {}
        for path in Path(tmp).iterdir():
            key, dims = path.name.rsplit(".", 1)
            if dims == "json":
                outputs[key] = json.loads(path.read_text())
                continue
            a = np.fromfile(path, dtype=np.float64).reshape(tuple(map(int, dims.split("x"))))
            if key.startswith("input."):
                inputs[key.split(".")[1]] = a
            else:
                outputs[key] = a
        expected = references(**inputs)
        assert {k.split(".")[0] for k in outputs} == set(expected)
        errors = {}
        for key, actual in outputs.items():
            name, _, field = key.partition(".")
            ref = expected[name][field] if field else expected[name]
            if isinstance(actual, dict):
                assert actual == ref, key
                continue
            assert ref is not None, key
            ref = np.atleast_1d(ref)
            assert actual.shape == ref.shape, (key, actual.shape, ref.shape)
            finite = np.isfinite(ref)
            assert np.array_equal(actual[~finite], ref[~finite], equal_nan=True), key
            error = np.max(np.abs(actual[finite] - ref[finite]), initial=0.)
            assert np.isfinite(error), key
            errors[key] = error
        worst = max(errors, key=errors.get)
        print(f"Compared {len(errors)} numeric fields and 3 fingerprints. "
              f"Max absolute error {errors[worst]:.17g} ({worst})")
        assert errors[worst] < 1e-12, sorted(errors.items(), key=lambda x: -x[1])[:10]


if __name__ == "__main__":
    main()
