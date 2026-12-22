"""Vignette 01: Bulk RNA-seq DE & 1-Line Out-of-Core .h5ad Streaming (Zero SciPy).

Demonstrates:
  1. Donor-clustered bulk RNA-seq DE with Huber outlier resistance and
     scale-robustness breakpoints (``from_dataframe`` + ``run_de``).
  2. 1-line out-of-core ``.h5ad`` streaming directly off disk without loading
     the count matrix into RAM and without ``anndata`` or ``scipy``
     (``run_streaming_h5ad``).
  3. Exporting and verifying standalone Layer 2 cluster-score Base-R replay
     receipts for both bulk DE (``generate_bulk_feature_receipt``) and
     out-of-core streaming (``generate_streaming_feature_receipt`` +
     ``render_replay_r``).

Run with strict zero-SciPy enforcement:
  python -c "import runpy, sys; sys.modules['scipy'] = None; runpy.run_path('examples/01_bulk_and_streaming_h5ad.py', run_name='__main__')"
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import time

import numpy as np

import quickmaffs


def _write_synthetic_h5ad(path: Path, rng: np.random.Generator) -> list[str]:
    """Create a tiny self-contained CSR .h5ad file using h5py alone (zero SciPy/AnnData)."""
    import h5py

    n_donors = 12
    cells_per_donor = 80
    n_cells = n_donors * cells_per_donor
    n_genes = 60

    ifn_genes = ["IFIT1", "ISG15", "MX1", "OAS1", "RSAD2"]
    gene_names = ifn_genes + [f"CTRL_GENE_{i:02d}" for i in range(n_genes - len(ifn_genes))]

    donor_ids = np.repeat([f"DONOR_{d:02d}" for d in range(n_donors)], cells_per_donor)
    disease = np.repeat(["ctrl"] * (n_donors // 2) + ["sle"] * (n_donors // 2), cells_per_donor)

    # Donor random effects + strong Type I IFN signal in SLE donors
    donor_idx = np.repeat(np.arange(n_donors), cells_per_donor)
    donor_re = rng.normal(0.0, 0.20, size=(n_donors, n_genes))
    base_mu = rng.uniform(0.45, 1.40, size=n_genes)

    log_mu = np.log(base_mu)[None, :] + donor_re[donor_idx, :]
    sle_mask = disease == "sle"
    log_mu[sle_mask, : len(ifn_genes)] += 1.45

    dense_counts = rng.poisson(np.exp(log_mu)).astype(np.float32)

    # Encode cell-major (N_cells, G) CSR directly into HDF5
    indptr = np.zeros(n_cells + 1, dtype=np.int64)
    idx_chunks: list[np.ndarray] = []
    dat_chunks: list[np.ndarray] = []
    for i in range(n_cells):
        nz = np.flatnonzero(dense_counts[i] > 0.0)
        idx_chunks.append(nz.astype(np.int32))
        dat_chunks.append(dense_counts[i, nz])
        indptr[i + 1] = indptr[i] + nz.size

    indices = np.concatenate(idx_chunks) if idx_chunks else np.zeros(0, dtype=np.int32)
    data = np.concatenate(dat_chunks) if dat_chunks else np.zeros(0, dtype=np.float32)

    with h5py.File(path, "w") as f:
        xg = f.create_group("X")
        xg.attrs["encoding-type"] = "csr_matrix"
        xg.attrs["shape"] = [n_cells, n_genes]
        xg.create_dataset("data", data=data)
        xg.create_dataset("indices", data=indices)
        xg.create_dataset("indptr", data=indptr)

        vg = f.create_group("var")
        vg.attrs["_index"] = "_index"
        vg.create_dataset("_index", data=np.array(gene_names, dtype="S"))

        og = f.create_group("obs")
        og.create_dataset("donor_id", data=np.array(donor_ids, dtype="S"))
        og.create_dataset("disease", data=np.array(disease, dtype="S"))

    return gene_names


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)

    print(f"QuickMAFFS v{quickmaffs.__version__} | Vignette 01: Bulk RNA-seq & Out-of-Core .h5ad Streaming")
    print(f"SciPy active in sys.modules: {'scipy' in sys.modules and sys.modules['scipy'] is not None}")

    # ------------------------------------------------------------------
    # Part A: Donor-clustered bulk RNA-seq DE with outlier & scale bounds
    # ------------------------------------------------------------------
    n_donors = 12
    n_biopsies = 2
    n_genes = 40

    de_names = ["ISG15", "MKI67", "ESR1", "COL1A1", "SPP1"]
    gene_ids = de_names + [f"NULL_{i:02d}" for i in range(n_genes - len(de_names))]

    donors = np.repeat([f"P{d:02d}" for d in range(n_donors)], n_biopsies)
    condition = np.repeat(["normal"] * (n_donors // 2) + ["tumor"] * (n_donors // 2), n_biopsies)
    donor_codes = np.repeat(np.arange(n_donors), n_biopsies)

    base_expr = rng.uniform(40.0, 250.0, size=n_genes)
    donor_eff = rng.normal(0.0, 0.25, size=(n_genes, n_donors))
    lfc_true = np.zeros(n_genes, dtype=np.float64)
    lfc_true[: len(de_names)] = np.array([2.1, 1.8, -1.9, 1.7, 2.0])

    is_tumor = (condition == "tumor").astype(np.float64)
    mu = base_expr[:, None] * np.exp(donor_eff[:, donor_codes] + np.log(2.0) * lfc_true[:, None] * is_tumor[None, :])
    phi = 0.12
    gamma_rate = rng.gamma(shape=1.0 / phi, scale=mu * phi)
    counts = rng.poisson(gamma_rate).astype(np.float64)

    # Inject a 100x single-sample outlier into a null gene to show Huber resistance
    counts[len(de_names), 0] *= 100.0

    metadata = {"condition": condition, "donor": donors}
    inputs = quickmaffs.from_dataframe(
        counts,
        metadata,
        "~ condition + (1 | donor)",
        contrast=("condition", "tumor", "normal"),
    )
    # gamma_scale=0.25 is already the built-in default (+/- 0.25 log2 SD ~ +/- 19%
    # unmeasured total-RNA shift). Every call still returns both relative p_comp/q_comp
    # and scale-bounded p_scale/q_scale plus per-gene gamma_star.
    res_bulk = quickmaffs.run_de(
        counts=inputs["counts"],
        X=inputs["X"],
        contrast=inputs["contrast"],
        clusters=inputs["clusters"],
    )

    n_sig_comp = int(np.sum(res_bulk["q_comp"] <= 0.05))
    n_sig_scale = int(np.sum(res_bulk["q_scale"] <= 0.05))
    outlier_q = float(res_bulk["q_comp"][len(de_names)])
    print("\n[Part A] Bulk RNA-seq (12 donors x 2 biopsies, 40 genes, 100x outlier injected):")
    print(f"  BH hits (gamma=0.00): {n_sig_comp} | Scale-robust hits (gamma=0.25): {n_sig_scale}")
    print(f"  100x-outlier null gene q_comp = {outlier_q:.4f} (resisted by Huber NB)")
    for g in range(len(de_names)):
        print(
            f"  {gene_ids[g]:<8s} lfc={res_bulk['lfc_log2'][g]:+6.2f}  "
            f"q_comp={res_bulk['q_comp'][g]:.3e}  q_scale={res_bulk['q_scale'][g]:.3e}  "
            f"gamma*={res_bulk['gamma_star'][g]:.2f}"
        )
    rec_bulk = quickmaffs.generate_bulk_feature_receipt(
        res_bulk,
        feature=de_names[0],
        counts=inputs["counts"],
        gene_ids=gene_ids,
    )
    ver_bulk = quickmaffs.verify_receipt_replay(rec_bulk, verify_r=False)
    df_res_str = f"{rec_bulk.df_residual:.2f}" if rec_bulk.df_residual is not None else "NA"
    df_inc_str = f"{rec_bulk.df_prior:.2f}" if rec_bulk.df_prior is not None else "NA"
    print(
        f"  Layer 2 bulk receipt ({rec_bulk.feature_id}): "
        f"design={rec_bulk.design_type}, df={rec_bulk.df:.2f} "
        f"(df_res={df_res_str} + eb_inc={df_inc_str}), "
        f"p_exact={rec_bulk.p_exact:.4g}, py_replay_ok={ver_bulk['verified']}"
    )

    # ------------------------------------------------------------------
    # Part B: 1-line out-of-core .h5ad streaming + Base-R replay receipt
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmpdir:
        h5_path = Path(tmpdir) / "synthetic_lupus_pbmc.h5ad"
        _write_synthetic_h5ad(h5_path, rng)

        # Set gamma_scale=0.0 when external spike-ins are present or when you
        # explicitly want relative-composition changes only (default is 0.25).
        res_stream = quickmaffs.run_streaming_h5ad(
            h5_path,
            "~ disease",
            contrast=("disease", "sle", "ctrl"),
            cluster_col="donor_id",
            x_key="X",
            mode="pseudobulk",
            chunk_cells=256,
            gamma_scale=0.0,
        )

    stream_gids = list(res_stream["gene_ids"])
    ifit1_idx = stream_gids.index("IFIT1")
    n_stream_sig = int(np.sum(res_stream["q_comp"] <= 0.05))
    print("\n[Part B] 1-Line Out-of-Core .h5ad Streaming (960 cells, 12 donors, chunk_cells=256):")
    print(f"  Streamed BH hits (q_comp <= 0.05): {n_stream_sig} / {len(stream_gids)}")
    print(
        f"  IFIT1: lfc={res_stream['lfc_log2'][ifit1_idx]:+.3f}, "
        f"p_comp={res_stream['p_comp'][ifit1_idx]:.3e}, "
        f"q_comp={res_stream['q_comp'][ifit1_idx]:.3e}"
    )

    rec = quickmaffs.generate_streaming_feature_receipt(res_stream, feature="IFIT1")
    ver = quickmaffs.verify_receipt_replay(rec, verify_r=False)
    r_snippet = quickmaffs.render_replay_r(rec)
    print(
        f"  Layer 2 cluster-score receipt ({rec.feature_id}): "
        f"scope={rec.verification_scope}, p_exact={rec.p_exact:.4g}, "
        f"r_mode={rec.r_replay_mode}, py_replay_ok={ver['verified']}"
    )
    print("  Base-R replay preview:")
    for line in r_snippet.splitlines()[:6]:
        print(f"    {line}")

    print(f"\nCompleted Vignette 01 cleanly in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
