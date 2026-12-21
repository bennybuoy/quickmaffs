"""Vignette 03: Spatial Gradients, CRISPR Perturb-seq & Multiome Cis Linkage (Zero SciPy).

Demonstrates three 1-line drop-in ecosystem adapters on lightweight duck-typed
AnnData/MuData containers (identical API to real ``anndata.AnnData`` and
``mudata.MuData``, running with zero SciPy and zero external packages):
  1. Sub-cellular spatial boundary-gradient testing across biological donors
     (``run_spatial_anndata`` + ``generate_spatial_gene_receipt``).
  2. Guide-clustered CRISPR Perturb-seq with Leave-One-Guide-Out (LOGO)
     off-target flagging (``run_perturb_anndata`` + ``generate_perturb_feature_receipt``).
  3. Donor-clustered cross-fitted scATAC + scRNA cis-regulatory peak-to-gene
     linkage with GC/accessibility-matched trans decoys (``run_multiome_mudata`` +
     ``generate_multiome_pair_receipt``).

Run with strict zero-SciPy enforcement:
  python -c "import runpy, sys; sys.modules['scipy'] = None; runpy.run_path('examples/03_spatial_perturb_multiome.py', run_name='__main__')"
"""
from __future__ import annotations

from dataclasses import dataclass, field
import sys
import time
from typing import Any

import numpy as np

import quickmaffs
# Private helper used solely to build synthetic sparse CSR toy matrices without SciPy
from quickmaffs.plugins.singlecell import _dense_to_csr


@dataclass
class _MiniAnnData:
    """Minimal zero-dependency duck-typed AnnData container."""

    X: Any
    obs: dict[str, np.ndarray]
    var: dict[str, np.ndarray] = field(default_factory=dict)
    obs_names: np.ndarray | None = None
    var_names: np.ndarray | None = None
    obsm: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class _MiniMuData:
    """Minimal zero-dependency duck-typed MuData container."""

    mod: dict[str, _MiniAnnData]
    obs: dict[str, np.ndarray]
    obs_names: np.ndarray


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(202603)

    print(f"QuickMAFFS v{quickmaffs.__version__} | Vignette 03: Spatial, Perturb-seq & Multiome")
    print(f"SciPy active in sys.modules: {'scipy' in sys.modules and sys.modules['scipy'] is not None}")

    # ------------------------------------------------------------------
    # Part A: 1-line donor-replicated spatial gradient (run_spatial_anndata)
    # ------------------------------------------------------------------
    n_donors_sp = 3
    grid_side = 12
    spots_per_donor = grid_side * grid_side
    n_spots = n_donors_sp * spots_per_donor
    n_genes_sp = 12
    sp_genes = np.array(["SPP1", "COL1A1"] + [f"SP_NULL_{i:02d}" for i in range(n_genes_sp - 2)])

    gx, gy = np.meshgrid(np.arange(grid_side, dtype=np.float64), np.arange(grid_side, dtype=np.float64))
    xy_one = np.column_stack([gx.ravel(), gy.ravel()]) * 15.0
    coords_all = np.vstack([xy_one for _ in range(n_donors_sp)])
    donor_sp = np.repeat([f"BR_{d}" for d in range(n_donors_sp)], spots_per_donor)
    # Signed distance across a tumour boundary at x = 82.5 um
    boundary_dist = (coords_all[:, 0] - 82.5) / 50.0

    sp_counts = np.zeros((n_spots, n_genes_sp), dtype=np.float64)
    for g in range(n_genes_sp):
        slope_g = 1.15 if g == 0 else (-1.05 if g == 1 else 0.0)
        mu_g = np.exp(1.6 + slope_g * boundary_dist)
        sp_counts[:, g] = rng.poisson(mu_g)

    spatial_adata = _MiniAnnData(
        X=_dense_to_csr(sp_counts),
        obs={"donor_id": donor_sp, "boundary_dist": boundary_dist},
        obs_names=np.array([f"spot_{i}" for i in range(n_spots)]),
        var_names=sp_genes,
        obsm={"spatial": coords_all},
    )

    res_sp = quickmaffs.run_spatial_anndata(
        spatial_adata,
        mode="gradient",
        donor_col="donor_id",
        gradient_col="boundary_dist",
    )
    print("\n[Part A] Spatial Tumour-Border Gradient (3 donors, 432 spots, sparse CSR):")
    for gname in ("SPP1", "COL1A1", "SP_NULL_00"):
        idx = list(res_sp["gene_ids"]).index(gname)
        print(
            f"  {gname:<10s} slope={res_sp['slope_log2'][idx]:+.3f}  "
            f"p_pc_dir={res_sp['p_pc_dir'][idx]:.3e}  q_pc_bh={res_sp['q_pc_bh'][idx]:.3e}"
        )

    rec_sp = quickmaffs.generate_spatial_gene_receipt(res_sp, feature="SPP1")
    ver_sp = quickmaffs.verify_receipt_replay(rec_sp, verify_r=False)
    print(
        f"  Layer 2 spatial receipt (SPP1): scope={rec_sp.verification_scope}, "
        f"p_exact={rec_sp.p_exact:.4g}, py_replay_ok={ver_sp['verified']}"
    )

    # ------------------------------------------------------------------
    # Part B: 1-line guide-clustered CRISPR Perturb-seq (run_perturb_anndata)
    # ------------------------------------------------------------------
    n_t_guides = 4
    n_nt_guides = 6
    cells_per_guide = 30
    n_cells_pt = (n_t_guides + n_nt_guides) * cells_per_guide
    n_genes_pt = 18

    pt_genes = np.array(
        ["GBP1", "IRF1", "CXCL10", "ROGUE_OFFTARGET"]
        + [f"PT_NULL_{i:02d}" for i in range(n_genes_pt - 4)]
    )
    guide_names = [f"STAT1_g{i + 1}" for i in range(n_t_guides)] + [
        f"NT_g{i + 1}" for i in range(n_nt_guides)
    ]
    guide_vec = np.repeat(guide_names, cells_per_guide)
    target_vec = np.where(np.char.startswith(guide_vec, "STAT1_"), "STAT1", "non-targeting")

    base_pt = rng.uniform(2.0, 6.0, size=n_genes_pt)
    mu_pt = np.broadcast_to(base_pt[None, :], (n_cells_pt, n_genes_pt)).copy()
    is_stat1 = target_vec == "STAT1"
    # True replicated STAT1 knockdown effects across all 4 guides
    mu_pt[is_stat1, 0] *= 0.25
    mu_pt[is_stat1, 1] *= 0.30
    mu_pt[is_stat1, 2] *= 0.28
    # Single-guide rogue off-target artefact restricted to STAT1_g1 only
    mu_pt[guide_vec == "STAT1_g1", 3] *= 6.0

    pt_counts = rng.poisson(mu_pt).astype(np.float64)
    perturb_adata = _MiniAnnData(
        X=_dense_to_csr(pt_counts),
        obs={"guide_id": guide_vec, "target_gene": target_vec},
        obs_names=np.array([f"pcell_{i}" for i in range(n_cells_pt)]),
        var_names=pt_genes,
    )

    res_pt = quickmaffs.run_perturb_anndata(
        perturb_adata,
        guide_col="guide_id",
        target_col="target_gene",
        nt_label="non-targeting",
    )
    print("\n[Part B] Guide-Clustered CRISPR Perturb-seq (4 STAT1 guides vs 6 NT guides):")
    for gname in ("GBP1", "IRF1", "ROGUE_OFFTARGET", "PT_NULL_00"):
        idx = list(res_pt["gene_ids"]).index(gname)
        print(
            f"  {gname:<16s} lfc={res_pt['lfc_log2'][idx]:+.3f}  "
            f"q_comp={res_pt['q_comp'][idx]:.3e}  "
            f"off_target_flag={bool(res_pt['off_target_outlier_flag'][idx])}"
        )

    rec_pt = quickmaffs.generate_perturb_feature_receipt(res_pt, feature="GBP1")
    ver_pt = quickmaffs.verify_receipt_replay(rec_pt, verify_r=False)
    print(
        f"  Layer 2 perturb receipt (GBP1): p_exact={rec_pt.p_exact:.4g}, "
        f"r_mode={rec_pt.r_replay_mode}, py_replay_ok={ver_pt['verified']}"
    )

    # ------------------------------------------------------------------
    # Part C: 1-line scATAC + scRNA Multiome linkage (run_multiome_mudata)
    # ------------------------------------------------------------------
    n_donors_mo = 10
    states_mo = ["T_cell", "Monocyte"]
    cells_per_unit = 15
    n_cells_mo = n_donors_mo * len(states_mo) * cells_per_unit

    n_genes_mo = 16
    peaks_per_gene = 4
    n_peaks_mo = n_genes_mo * peaks_per_gene

    donor_mo = np.repeat(
        [f"D{d:02d}" for d in range(n_donors_mo)], len(states_mo) * cells_per_unit
    )
    state_mo = np.tile(np.repeat(states_mo, cells_per_unit), n_donors_mo)
    bc_mo = np.array([f"mo_cell_{i:04d}" for i in range(n_cells_mo)])

    chroms = [f"chr{(g % 4) + 1}" for g in range(n_genes_mo)]
    gene_tss = np.array([100_000 + (g // 4) * 900_000 for g in range(n_genes_mo)], dtype=np.float64)
    gene_ids_mo = np.array([f"GENE_{g}" for g in range(n_genes_mo)])

    peak_chrom: list[str] = []
    peak_start: list[float] = []
    peak_end: list[float] = []
    peak_ids_mo: list[str] = []
    for g in range(n_genes_mo):
        for k in range(peaks_per_gene):
            off = (k + 1) * 12_000
            peak_chrom.append(chroms[g])
            peak_start.append(float(gene_tss[g] + off))
            peak_end.append(float(gene_tss[g] + off + 500))
            peak_ids_mo.append(f"PEAK_{g}_{k}")
    peak_gc = rng.uniform(0.42, 0.58, size=n_peaks_mo)

    # Donor-level accessibility & paired true cis enhancer effects on PEAK_0_0->GENE_0 and PEAK_1_0->GENE_1
    unit_idx = np.repeat(np.arange(n_donors_mo * len(states_mo)), cells_per_unit)
    n_units = n_donors_mo * len(states_mo)
    atac_lat = rng.normal(0.0, 0.75, size=(n_units, n_peaks_mo))
    rna_lat = rng.normal(0.0, 0.35, size=(n_units, n_genes_mo))
    rna_lat[:, 0] += 1.45 * atac_lat[:, 0]
    rna_lat[:, 1] += 1.35 * atac_lat[:, peaks_per_gene]

    atac_counts = rng.poisson(np.exp(1.2 + atac_lat[unit_idx, :])).astype(np.float64)
    rna_counts = rng.poisson(np.exp(1.8 + rna_lat[unit_idx, :])).astype(np.float64)

    rna_ad = _MiniAnnData(
        X=_dense_to_csr(rna_counts),
        obs={"donor_id": donor_mo, "cell_type": state_mo},
        var={"chrom": np.array(chroms), "tss": gene_tss},
        obs_names=bc_mo,
        var_names=gene_ids_mo,
    )
    atac_ad = _MiniAnnData(
        X=_dense_to_csr(atac_counts),
        obs={"donor_id": donor_mo, "cell_type": state_mo},
        var={
            "chrom": np.array(peak_chrom),
            "start": np.array(peak_start),
            "end": np.array(peak_end),
            "gc": peak_gc,
        },
        obs_names=bc_mo,
        var_names=np.array(peak_ids_mo),
    )
    mdata = _MiniMuData(
        mod={"rna": rna_ad, "atac": atac_ad},
        obs={"donor_id": donor_mo, "cell_type": state_mo},
        obs_names=bc_mo,
    )

    res_mo = quickmaffs.run_multiome_mudata(
        mdata,
        donor_col="donor_id",
        cell_type_col="cell_type",
        n_bg_peaks=12,
        seed=7,
    )
    print(f"\n[Part C] Paired scATAC + scRNA Multiome ({res_mo['n_pairs']} cis pairs, 10 donors):")
    for pid in ("PEAK_0_0->GENE_0", "PEAK_1_0->GENE_1", "PEAK_2_0->GENE_2"):
        idx = list(res_mo["pair_ids"]).index(pid)
        print(
            f"  {pid:<18s} beta={res_mo['beta'][idx]:+.3f}  "
            f"p_cr2={res_mo['p_cr2'][idx]:.3e}  q_bh={res_mo['q_bh'][idx]:.3e}  "
            f"p_trans_emp={res_mo['p_trans_emp'][idx]:.3f}"
        )

    rec_mo = quickmaffs.generate_multiome_pair_receipt(res_mo, pair="PEAK_0_0->GENE_0")
    ver_mo = quickmaffs.verify_receipt_replay(rec_mo, verify_r=False)
    r_mo = quickmaffs.render_replay_r(rec_mo)
    print(
        f"  Layer 2 multiome receipt (PEAK_0_0->GENE_0): "
        f"p_exact={rec_mo.p_exact:.4g}, r_mode={rec_mo.r_replay_mode}, py_replay_ok={ver_mo['verified']}"
    )
    print("  Base-R replay preview:")
    for line in r_mo.splitlines()[:5]:
        print(f"    {line}")

    print(f"\nCompleted Vignette 03 cleanly in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
