"""Vignette 04: TMT-Plex / GH-16 MNAR Proteomics & Alternative Splicing (Zero SciPy).

Demonstrates:
  1. 1-line TMT-plex clustered GH-16 MNAR proteomics differential abundance
     (``run_proteomics_dataframe`` with ``cluster_col="plex_id"`` and ``mnar=True``),
     controlling plex-level false positives while rescuing low-abundance
     MNAR-censored biomarkers.
  2. 1-line alternative splicing / differential transcript usage (DTU)
     (``run_splicing_counts`` with intron-cluster ``QL-CM`` / ``QL-BB``).
  3. Exporting and verifying Layer 2 cluster-score Base-R replay receipts for
     both domains.

Run with strict zero-SciPy enforcement:
  python -c "import runpy, sys; sys.modules['scipy'] = None; runpy.run_path('examples/04_proteomics_and_splicing.py', run_name='__main__')"
"""
from __future__ import annotations

import sys
import time

import numpy as np

import quickmaffs
# Private helper used solely to simulate synthetic MNAR dropout probabilities without SciPy
from quickmaffs._special import norm_sf


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(202604)

    print(f"QuickMAFFS v{quickmaffs.__version__} | Vignette 04: Proteomics (TMT-Plex/MNAR) & Splicing")
    print(f"SciPy active in sys.modules: {'scipy' in sys.modules and sys.modules['scipy'] is not None}")

    # ------------------------------------------------------------------
    # Part A: 1-line TMT-plex clustered GH-16 MNAR proteomics
    # ------------------------------------------------------------------
    n_plex = 10
    ch_per_plex = 4
    n_samp = n_plex * ch_per_plex
    n_prot = 40

    prot_names = ["PMS2_LOW", "TP53_HIGH", "MLH1_LOSS", "STAT1_UP"] + [
        f"PROT_NULL_{i:02d}" for i in range(n_prot - 4)
    ]
    plex_ids = np.repeat([f"PLEX_{p:02d}" for p in range(n_plex)], ch_per_plex)
    plex_idx = np.repeat(np.arange(n_plex), ch_per_plex)
    cond = np.repeat(["normal"] * (n_plex // 2) + ["tumor"] * (n_plex // 2), ch_per_plex)
    is_tumor = (cond == "tumor").astype(np.float64)

    base_mu = rng.uniform(19.5, 24.5, size=n_prot)
    base_mu[0] = 20.6  # PMS2_LOW drops near LOD in tumour
    lfc_p = np.zeros(n_prot, dtype=np.float64)
    lfc_p[:4] = np.array([-2.6, 2.2, -2.1, 1.9])

    plex_re = rng.normal(0.0, 0.45, size=(n_prot, n_plex))
    eps = rng.normal(0.0, 0.22, size=(n_prot, n_samp))
    y_lat = base_mu[:, None] + lfc_p[:, None] * is_tumor[None, :] + plex_re[:, plex_idx] + eps

    # Abundance-dependent probit MNAR censoring around LOD ~ 19.0
    # norm_sf(-z) == Phi(+z), so high-abundance proteins are detected and low-abundance drop out
    p_det = norm_sf(-1.25 * (y_lat - 18.8))
    y_obs = np.where(rng.random(y_lat.shape) <= p_det, y_lat, np.nan)

    intensity_dict = {prot_names[g]: y_obs[g] for g in range(n_prot)}
    design_prot = {"condition": cond, "plex_id": plex_ids}

    res_prot = quickmaffs.run_proteomics_dataframe(
        intensity_dict,
        design_prot,
        "~ condition",
        contrast=("condition", "tumor", "normal"),
        cluster_col="plex_id",
        mnar=True,
    )

    null_fp = int(np.sum(res_prot["q_fdr"][4:] <= 0.05))
    print("\n[Part A] TMT-Plex Clustered GH-16 MNAR Proteomics (10 plexes x 4 ch, 40 proteins):")
    print(f"  Null false positives (q_fdr <= 0.05): {null_fp} / {n_prot - 4}")
    for pname in ("PMS2_LOW", "TP53_HIGH", "PROT_NULL_00"):
        idx = list(res_prot["feature_ids"]).index(pname)
        n_miss = int(np.sum(np.isnan(y_obs[idx])))
        print(
            f"  {pname:<14s} miss={n_miss:2d}/{n_samp}  lfc={res_prot['lfc_log2'][idx]:+.3f}  "
            f"p_raw={res_prot['p_raw'][idx]:.3e}  q_fdr={res_prot['q_fdr'][idx]:.3e}"
        )

    rec_prot = quickmaffs.generate_feature_receipt(
        res_prot["donor_evidence"],
        feature="PMS2_LOW",
        effect=float(res_prot["lfc_log2"][0]),
        se=float(res_prot["se_log2"][0]),
        stat=float(res_prot["t_stat"][0]),
        df=float(res_prot["df_eff"][0]),
        p_param=float(res_prot["p_raw"][0]),
        q_val=float(res_prot["q_fdr"][0]),
    )
    ver_prot = quickmaffs.verify_receipt_replay(rec_prot, verify_r=False)
    print(
        f"  Layer 2 proteomics receipt (PMS2_LOW): scope={rec_prot.verification_scope}, "
        f"p_exact={rec_prot.p_exact:.4g}, py_replay_ok={ver_prot['verified']}"
    )

    # ------------------------------------------------------------------
    # Part B: 1-line alternative splicing / DTU (run_splicing_counts)
    # ------------------------------------------------------------------
    n_pat_s = 12
    n_clusters_s = 12
    n_jx = n_clusters_s * 2
    jx_names = [
        "SF3B1_CRYPTIC_1",
        "SF3B1_CANON_1",
        "SF3B1_CRYPTIC_2",
        "SF3B1_CANON_2",
    ] + [f"JX_NULL_{i:02d}" for i in range(n_jx - 4)]
    intron_clusters = np.repeat([f"CLU_{c:02d}" for c in range(n_clusters_s)], 2)

    geno = np.array(["wt"] * 6 + ["sf3b1_mut"] * 6)
    mut_mask = geno == "sf3b1_mut"

    counts_k = np.zeros((n_jx, n_pat_s), dtype=np.float64)
    counts_n = np.zeros((n_jx, n_pat_s), dtype=np.float64)
    for c in range(n_clusters_s):
        cov = rng.integers(60, 140, size=n_pat_s)
        if c in (0, 1):
            psi = np.where(mut_mask, 0.42, 0.04)
        else:
            psi = np.full(n_pat_s, 0.25)
        k1 = rng.binomial(cov, psi)
        k2 = cov - k1
        counts_k[2 * c] = k1
        counts_k[2 * c + 1] = k2
        counts_n[2 * c] = cov
        counts_n[2 * c + 1] = cov

    k_dict = {jx_names[e]: counts_k[e] for e in range(n_jx)}
    n_dict = {jx_names[e]: counts_n[e] for e in range(n_jx)}
    design_spl = {"genotype": geno}

    res_spl = quickmaffs.run_splicing_counts(
        k_dict,
        n_dict,
        design_spl,
        "~ genotype",
        contrast=("genotype", "sf3b1_mut", "wt"),
        intron_cluster_ids=intron_clusters,
        return_donor_evidence=True,
    )

    p_spl = res_spl["p_raw"]
    q_spl = res_spl["q_bh"]
    n_null_spl_fp = int(np.sum(q_spl[4:] <= 0.05))
    print("\n[Part B] Alternative Splicing / DTU (6 SF3B1-mut vs 6 WT, 24 junctions / 12 clusters):")
    print(f"  Null junction FPs (q_bh <= 0.05): {n_null_spl_fp} / {n_jx - 4}")
    for jname in ("SF3B1_CRYPTIC_1", "SF3B1_CRYPTIC_2", "JX_NULL_00"):
        idx = list(res_spl["feature_ids"]).index(jname)
        print(
            f"  {jname:<18s} delta_psi={res_spl['delta_psi'][idx]:+.3f}  "
            f"p_raw={p_spl[idx]:.3e}  q_bh={q_spl[idx]:.3e}"
        )

    rec_spl = quickmaffs.generate_splicing_feature_receipt(res_spl, feature="SF3B1_CRYPTIC_1")
    ver_spl = quickmaffs.verify_receipt_replay(rec_spl, verify_r=False)
    r_spl = quickmaffs.render_replay_r(rec_spl)
    print(
        f"  Layer 2 splicing receipt (SF3B1_CRYPTIC_1): "
        f"p_exact={rec_spl.p_exact:.4g}, r_mode={rec_spl.r_replay_mode}, py_replay_ok={ver_spl['verified']}"
    )
    print("  Base-R replay preview:")
    for line in r_spl.splitlines()[:5]:
        print(f"    {line}")

    print(f"\nCompleted Vignette 04 cleanly in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
