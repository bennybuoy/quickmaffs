"""Method Receipt 12 (Spec 08.4) Standalone Verification Script (Zero SciPy).

Independently verifies QuickMAFFS v5.0 Spec 08.4 Out-of-Core Streaming 100M-Cell Atlas Engine
with strict `sys.modules["scipy"] = None`:
  1. Single-pass `run_streaming_pseudobulk_cr2` exact parity (< 1e-13) vs in-memory `run_de`
     across disk-backed `.npz` shards (`chunk_cells=37, 128, 512`), exact within-unit burst
     SS `S2_pb`, and `mode="perturb"` parity vs `run_perturb_v4_cr2`.
  2. Direct native C++17 chunk accumulator (`quickmaffs_csr_irls_chunk_accum_f64` &
     `quickmaffs_csr_cr2_chunk_accum_f64`) textbook parity (< 1e-12 vs dense plain-NumPy).
  3. Multi-pass `run_streaming_cell_cr2` (native C++17 AND pure-NumPy fallback) exact parity
     (< 1e-10 on `beta`, `lfc_log2`, `se_comp_log2`, `df_eff`, `p_comp`) vs in-memory
     `fit_singlecell_cr2(mode="cell_csr")` across disk-backed `.npz` shards and EB modes,
     plus exact chunk-size invariance (`50` vs `200` vs single chunk: < 1e-12).
  4. Zero-SciPy disk-backed `.h5ad` streaming parity via `ChunkedCSRStream.from_h5ad`
     (when `h5py` is installed).
  5. Multi-donor streaming null calibration (0 BH FPs) + Layer 2 `FeatureMathReceipt`
     isolated `verify_receipt_replay()` PASS.
  6. Bounded-memory 1,000,000-cell 16-shard streaming benchmark proving peak Python RAM
     stays strictly < 200 MB for both pseudobulk and cell-level NB-CR2.
"""
from __future__ import annotations

import ctypes
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

sys.modules["scipy"] = None  # Strict zero-SciPy enforcement
import importlib.util as _importlib_util
_QM_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_QM_REPO_ROOT / "native" / "libquickmaffs_core.so").is_file() or _importlib_util.find_spec("quickmaffs") is None:
    if str(_QM_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_QM_REPO_ROOT))

import numpy as np

from quickmaffs.huber_nb import _nb_huber_moments_ext_vec
from quickmaffs.pipeline import run_de
from quickmaffs.plugins.perturb import run_perturb_v4_cr2
from quickmaffs.plugins.singlecell import (
    _SimpleCSR,
    _csr_c_buffers,
    _dense_to_csr,
    aggregate_pseudobulk,
    fit_singlecell_cr2,
)
from quickmaffs.receipts import verify_receipt_replay
from quickmaffs.streaming import (
    ChunkedCSRStream,
    _load_streaming_sparse_lib,
    generate_streaming_feature_receipt,
    run_streaming_cell_cr2,
    run_streaming_pseudobulk_cr2,
    streaming_native_available,
    write_csr_shards,
)


def _sim_sc(seed: int, G: int, P: int, n_per_d: int, n_de: int = 5, within_donor: bool = True):
    rng = np.random.default_rng(seed)
    N = P * n_per_d
    d_idx = np.repeat(np.arange(P, dtype=np.int64), n_per_d)
    donors = np.array([f"D{p:02d}" for p in d_idx])
    cov_z = rng.normal(0.0, 1.0, size=N)
    if within_donor:
        cond = np.tile(np.repeat([0.0, 1.0], n_per_d // 2), P)
        X = np.column_stack([np.ones(N), cond, cov_z])
        contrast = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        arm = np.repeat([0.0, 1.0], P // 2)
        cond = arm[d_idx]
        X = np.column_stack([np.ones(N), cond])
        contrast = np.array([0.0, 1.0], dtype=np.float64)

    mu0 = rng.uniform(0.5, 5.0, size=G)
    beta_t = np.zeros(G)
    if n_de > 0:
        beta_t[:n_de] = np.where((np.arange(n_de) % 2) == 0, 1.15, -1.15)
    d_eff = rng.normal(0.0, 0.22, size=(G, P))
    sf = np.exp(rng.normal(0.0, 0.2, size=N))
    eta = (
        np.log(mu0)[:, None]
        + beta_t[:, None] * cond[None, :]
        + (0.1 * cov_z[None, :] if within_donor else 0.0)
        + d_eff[:, d_idx]
        + np.log(sf)[None, :]
    )
    r_nb = 1.0 / 0.25
    Y = rng.poisson(rng.gamma(r_nb, np.exp(eta) / r_nb)).astype(np.float64)
    return Y, _dense_to_csr(Y), X, contrast, donors, [f"GENE_{g:03d}" for g in range(G)]


def _checked_max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Return finite max |a - b|, raising AssertionError if any entry is NaN/Inf."""
    diff = np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))
    assert np.all(np.isfinite(diff)), "Non-finite value encountered during parity check!"
    return float(np.max(diff))


def _proc_rss_bytes() -> int:
    """Read current Linux process VmRSS in bytes (includes C++ native allocations)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def main() -> None:
    assert streaming_native_available(), "libquickmaffs_sparse.so missing Spec 08.4 symbols!"
    lib = _load_streaming_sparse_lib()
    assert lib is not None

    # 1. Single-pass streaming pseudobulk + burst SS parity (< 1e-13) + mode="perturb"
    Y_b, csr_b, X_b, c_b, don_b, gids_b = _sim_sc(1201, G=32, P=10, n_per_d=50, within_donor=False)
    pb_ref = aggregate_pseudobulk(csr_b, don_b, min_cells=1)
    X_pb_ref = np.array([np.mean(X_b[pb_ref["cell_group_idx"] == k], axis=0) for k in range(10)])
    S2_ref = np.column_stack([np.sum(Y_b[:, pb_ref["cell_group_idx"] == k] ** 2, axis=1) for k in range(10)])
    de_ref = run_de(pb_ref["counts"], X_pb_ref, c_b)

    max_pb_err = 0.0
    max_s2_err = 0.0
    with tempfile.TemporaryDirectory() as td:
        for csz in (37, 128, 512):
            sdir = Path(td) / f"pb_{csz}"
            write_csr_shards(csr_b, {"donor_ids": don_b, "X": X_b}, sdir, chunk_cells=csz, gene_ids=gids_b)
            st = ChunkedCSRStream.from_npz_shards(sdir)
            de_st = run_streaming_pseudobulk_cr2(st, c_b, min_cells=1)
            max_s2_err = max(max_s2_err, _checked_max_abs_diff(de_st["S2_pb"], S2_ref))
            for k in ("lfc_log2", "se_comp_log2", "df_eff", "p_comp", "q_comp"):
                max_pb_err = max(max_pb_err, _checked_max_abs_diff(de_st[k], de_ref[k]))
        assert max_pb_err < 1e-13 and max_s2_err < 1e-11
        rep_pb = verify_receipt_replay(generate_streaming_feature_receipt(de_st, feature=0))
        assert rep_pb["verified"]

        # mode="perturb" exact parity
        rng_p = np.random.default_rng(1202)
        guides = np.repeat([f"sgT{i}" for i in range(4)] + [f"sgC{i}" for i in range(4)], 35)
        tm = np.array([g.startswith("sgT") for g in guides], dtype=bool)
        Yp = rng_p.poisson(4.0, size=(24, guides.size)).astype(np.float64)
        Yp[0, tm] = rng_p.poisson(10.0, size=int(np.sum(tm)))
        pb_g = aggregate_pseudobulk(_dense_to_csr(Yp), guides, min_cells=1)
        ug = pb_g["donor_ids"]
        ut = np.array([str(g).startswith("sgT") for g in ug], dtype=bool)
        ref_p = run_perturb_v4_cr2(pb_g["counts"], guide_ids=ug, target_mask=ut, control_mask=~ut, mode="auto", seed=3)
        pdir = Path(td) / "perturb"
        write_csr_shards(_dense_to_csr(Yp), {"guide_ids": guides, "target_mask": tm, "control_mask": ~tm}, pdir, chunk_cells=53)
        got_p = run_streaming_pseudobulk_cr2(ChunkedCSRStream.from_npz_shards(pdir), mode="perturb", min_cells=1, seed=3)
        p_pert_err = _checked_max_abs_diff(got_p["p_comp"], ref_p["p_comp"])
        assert p_pert_err < 1e-13
    print(f"[PASS] 1. Single-pass streaming pseudobulk exact parity (run_de err={max_pb_err:.2e}, S2 err={max_s2_err:.2e}, perturb err={p_pert_err:.2e})")

    # 2. Direct C++17 chunk accumulator textbook verification (< 1e-12 vs plain-NumPy)
    Y_w, csr_w, X_w, c_w, don_w, gids_w = _sim_sc(1203, G=16, P=8, n_per_d=40, within_donor=True)
    N_w, F_w = X_w.shape
    _, cl_inv_w = np.unique(don_w, return_inverse=True)
    cl_i32 = cl_inv_w.astype(np.int32)
    off_w = np.log(np.maximum(np.sum(Y_w, axis=0), 1.0))
    off_w -= off_w.mean()
    rng_k = np.random.default_rng(1204)
    beta_k = rng_k.normal(0.0, 0.3, size=(16, F_w))
    phi_k = rng_k.uniform(0.05, 0.8, size=(16, 1))
    c_hub = 1.8

    # Textbook NumPy IRLS + CR2 reference
    mu_ref = np.exp(np.clip(off_w[None, :] + beta_k @ X_w.T, -20.0, 40.0))
    v_ref = mu_ref + phi_k * (mu_ref ** 2)
    sd_ref = np.sqrt(v_ref)
    a_r, m_r, q2_r, _, _, _ = _nb_huber_moments_ext_vec(mu_ref, phi_k, c_hub)
    psi_r = np.clip((Y_w - mu_ref) / sd_ref, -c_hub, c_hub) - a_r
    g_sc_r = (mu_ref / sd_ref) * psi_r
    bw_r = (mu_ref * mu_ref / v_ref) * np.maximum(m_r, 1e-8)
    H_ref = np.einsum("gn,ni,nj->gij", bw_r, X_w, X_w)
    g_ref = g_sc_r @ X_w
    A_ref = np.zeros((16, 8, F_w, F_w), dtype=np.float64)
    S_ref = np.zeros((16, 8, F_w), dtype=np.float64)
    for p_i in range(8):
        pm = cl_i32 == p_i
        A_ref[:, p_i] = np.einsum("gn,ni,nj->gij", bw_r[:, pm], X_w[pm], X_w[pm])
        S_ref[:, p_i] = g_sc_r[:, pm] @ X_w[pm]

    H_acc = np.zeros((16, F_w, F_w), dtype=np.float64)
    g_acc = np.zeros((16, F_w), dtype=np.float64)
    A_acc = np.zeros((16, 8, F_w, F_w), dtype=np.float64)
    S_acc = np.zeros((16, 8, F_w), dtype=np.float64)
    c_i64_p, c_i32_p, c_f64_p, c_u8_p = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint8)
    st_k = ChunkedCSRStream.from_csr(csr_w, {"X": X_w, "off": off_w, "cl": cl_i32}, chunk_cells=71)
    for ch, cm in st_k:
        ip, ix, da = _csr_c_buffers(ch)
        Xc = np.ascontiguousarray(cm["X"], dtype=np.float64)
        oc = np.ascontiguousarray(cm["off"], dtype=np.float64)
        cc = np.ascontiguousarray(cm["cl"], dtype=np.int32)
        nc = int(ch.shape[1])
        assert lib.quickmaffs_csr_irls_chunk_accum_f64(
            ip.ctypes.data_as(c_i64_p), ix.ctypes.data_as(c_i32_p), da.ctypes.data_as(c_f64_p),
            Xc.ctypes.data_as(c_f64_p), oc.ctypes.data_as(c_f64_p), c_f64_p(), c_i32_p(),
            beta_k.ctypes.data_as(c_f64_p), phi_k.ctypes.data_as(c_f64_p), c_u8_p(),
            16, nc, F_w, 1, c_hub, 0, 0,
            H_acc.ctypes.data_as(c_f64_p), g_acc.ctypes.data_as(c_f64_p),
            c_f64_p(), c_f64_p(), c_f64_p(), c_i64_p(),
        ) == 0
        assert lib.quickmaffs_csr_cr2_chunk_accum_f64(
            ip.ctypes.data_as(c_i64_p), ix.ctypes.data_as(c_i32_p), da.ctypes.data_as(c_f64_p),
            Xc.ctypes.data_as(c_f64_p), oc.ctypes.data_as(c_f64_p), c_f64_p(),
            cc.ctypes.data_as(c_i32_p), c_i32_p(), c_f64_p(),
            beta_k.ctypes.data_as(c_f64_p), phi_k.ctypes.data_as(c_f64_p), c_f64_p(), c_u8_p(),
            16, nc, F_w, 8, 1, c_hub, 2.5, 0, 0,
            A_acc.ctypes.data_as(c_f64_p), S_acc.ctypes.data_as(c_f64_p),
            c_f64_p(), c_f64_p(), c_f64_p(), c_f64_p(), c_u8_p(),
            c_f64_p(), c_f64_p(), c_f64_p(), c_f64_p(), c_f64_p(), c_f64_p(),
            c_f64_p(), c_f64_p(), c_f64_p(), c_f64_p(), c_f64_p(),
        ) == 0
    h_err = float(np.max(np.abs(H_acc - H_ref)))
    g_err = float(np.max(np.abs(g_acc - g_ref)))
    a_err = float(np.max(np.abs(A_acc - A_ref)))
    s_err = float(np.max(np.abs(S_acc - S_ref)))
    assert max(h_err, g_err, a_err, s_err) < 1e-12
    print(f"[PASS] 2. Native C++17 chunk accumulators exact textbook parity (H={h_err:.2e}, g={g_err:.2e}, A_cl={a_err:.2e}, score_cl={s_err:.2e})")

    # 3. Multi-pass cell-level CR2 parity (native + Python fallback) & chunk invariance
    Y_c, csr_c, X_c, c_c, don_c, gids_c = _sim_sc(1205, G=24, P=10, n_per_d=40, within_donor=True)
    ref_nat = fit_singlecell_cr2(
        csr_c, X_c, c_c, clusters=don_c, mode="cell_csr", norm_method="libsize",
        eb_mode="upward_safe", max_iter=25, tol=1e-6, fast_moments=True,
    )
    with tempfile.TemporaryDirectory() as td:
        sdir = Path(td) / "cell_shards"
        write_csr_shards(csr_c, {"donor_ids": don_c, "X": X_c}, sdir, chunk_cells=64, gene_ids=gids_c)
        got_nat = run_streaming_cell_cr2(
            ChunkedCSRStream.from_npz_shards(sdir), c_c, norm_method="libsize",
            eb_mode="upward_safe", max_iter=25, tol=1e-6, fast_moments=True, use_native=True,
        )
    nat_errs = {
        "beta": float(np.max(np.abs(got_nat["beta"] - ref_nat["fit"]["beta"]))),
        "lfc": float(np.max(np.abs(got_nat["lfc_log2"] - ref_nat["lfc_log2"]))),
        "se": float(np.max(np.abs(got_nat["se_comp_log2"] - ref_nat["se_comp_log2"]))),
        "df": float(np.max(np.abs(got_nat["df_eff"] - ref_nat["df_eff"]))),
        "p": float(np.max(np.abs(got_nat["p_comp"] - ref_nat["p_comp"]))),
    }
    assert max(nat_errs.values()) < 1e-10, f"Native cell parity exceeded 1e-10: {nat_errs}"

    # Chunk-size invariance: 50 vs 200 vs single chunk (< 1e-12)
    r50 = run_streaming_cell_cr2(ChunkedCSRStream.from_csr(csr_c, {"donor_ids": don_c, "X": X_c}, chunk_cells=50), c_c, max_iter=25)
    r200 = run_streaming_cell_cr2(ChunkedCSRStream.from_csr(csr_c, {"donor_ids": don_c, "X": X_c}, chunk_cells=200), c_c, max_iter=25)
    r1 = run_streaming_cell_cr2(ChunkedCSRStream.from_csr(csr_c, {"donor_ids": don_c, "X": X_c}, chunk_cells=X_c.shape[0]), c_c, max_iter=25)
    inv_err = max(
        float(np.max(np.abs(r50[k] - r1[k]))) for k in ("beta", "lfc_log2", "se_comp_log2", "df_eff", "p_comp")
    )
    inv_err = max(
        inv_err,
        max(float(np.max(np.abs(r200[k] - r1[k]))) for k in ("beta", "lfc_log2", "se_comp_log2", "df_eff", "p_comp")),
    )
    assert inv_err < 1e-12, f"Chunk invariance err={inv_err:.3e}"

    # Pure-NumPy fallback parity vs fast_moments=False (< 1e-10)
    Y_py, csr_py, X_py, c_py, don_py, _ = _sim_sc(1206, G=8, P=6, n_per_d=24, within_donor=True)
    ref_py = fit_singlecell_cr2(
        csr_py, X_py, c_py, clusters=don_py, mode="cell_csr", norm_method="libsize",
        eb_mode="upward_safe", max_iter=25, tol=1e-6, fast_moments=False,
    )
    got_py = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(csr_py, {"donor_ids": don_py, "X": X_py}, chunk_cells=48),
        c_py, norm_method="libsize", eb_mode="upward_safe", max_iter=25, tol=1e-6,
        fast_moments=False, use_native=False,
    )
    py_err = max(
        float(np.max(np.abs(got_py["beta"] - ref_py["fit"]["beta"]))),
        float(np.max(np.abs(got_py["lfc_log2"] - ref_py["lfc_log2"]))),
        float(np.max(np.abs(got_py["se_comp_log2"] - ref_py["se_comp_log2"]))),
        float(np.max(np.abs(got_py["df_eff"] - ref_py["df_eff"]))),
        float(np.max(np.abs(got_py["p_comp"] - ref_py["p_comp"]))),
    )
    assert py_err < 1e-10, f"Python fallback parity err={py_err:.3e}"
    print(
        f"[PASS] 3. Multi-pass cell-CR2 parity verified (native max={max(nat_errs.values()):.2e}, "
        f"python max={py_err:.2e}, chunk_invariance={inv_err:.2e})"
    )

    # 4. Zero-SciPy disk-backed .h5ad streaming verification
    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError:
        print("[SKIP] 4. h5py not installed; .h5ad streaming skipped")
    else:
        with tempfile.TemporaryDirectory() as td:
            h5_p = Path(td) / "verify.h5ad"
            csr_cg = _dense_to_csr(Y_py.T)
            with h5py.File(h5_p, "w") as f:
                xg = f.create_group("X")
                xg.attrs["encoding-type"] = "csr_matrix"
                xg.attrs["shape"] = np.array(Y_py.T.shape, dtype=np.int64)
                xg.create_dataset("data", data=csr_cg.data)
                xg.create_dataset("indices", data=csr_cg.indices)
                xg.create_dataset("indptr", data=csr_cg.indptr)
                obs = f.create_group("obs")
                obs.create_dataset("donor_ids", data=np.asarray(don_py, dtype="S"))
                obs.create_dataset("c1", data=X_py[:, 1])
                obs.create_dataset("c2", data=X_py[:, 2])
            st_h5 = ChunkedCSRStream.from_h5ad(
                h5_p, chunk_cells=41,
                meta_fn=lambda m, s, e: {**m, "X": np.column_stack([np.ones(e - s), m["c1"], m["c2"]])},
            )
            got_h5 = run_streaming_cell_cr2(st_h5, c_py, norm_method="libsize", max_iter=25, fast_moments=False)
            h5_err = float(np.max(np.abs(got_h5["p_comp"] - ref_py["p_comp"])))
            assert h5_err < 1e-10
            print(f"[PASS] 4. Zero-SciPy .h5ad streaming exact parity (p_comp err={h5_err:.2e})")

    # 5. Multi-donor streaming null calibration + Layer 2 receipt replay
    Y_n, csr_n, X_n, c_n, don_n, gids_n = _sim_sc(1207, G=80, P=10, n_per_d=40, n_de=0, within_donor=True)
    res_null = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(csr_n, {"donor_ids": don_n, "X": X_n}, chunk_cells=80, gene_ids=gids_n),
        c_n, norm_method="libsize", max_iter=25,
    )
    n_fp = int(np.sum(res_null["q_comp"] <= 0.05))
    assert n_fp == 0, f"Null BH FPs={n_fp} > 0"
    rep_cell = verify_receipt_replay(generate_streaming_feature_receipt(got_nat, feature=0))
    assert rep_cell["verified"]
    print(f"[PASS] 5. Streaming null calibration & Layer 2 receipt replay (null BH FPs={n_fp}/80, replay verified=True)")

    # 6. High-scale 1,000,000-cell 16-shard bounded-RAM benchmark (< 200 MB RAM)
    def make_1m_fac(G_bm: int):
        def fac():
            for s in range(16):
                rng = np.random.default_rng(77000 + s)
                n_c = 62500
                donors = np.repeat(np.arange(12, dtype=np.int32), n_c // 12 + 1)[:n_c]
                arm = (donors >= 6).astype(np.float64)
                cond = (np.arange(n_c) & 1).astype(np.float64)
                indptr = np.empty(G_bm + 1, dtype=np.int64)
                indptr[0] = 0
                idx_p, dat_p = [], []
                for g in range(G_bm):
                    n_nz = int(rng.binomial(n_c, 0.14 if g == 0 else 0.08))
                    cols = rng.choice(n_c, size=n_nz, replace=False).astype(np.int32)
                    cols.sort()
                    rate = np.where((g == 0) & ((cols & 1) == 1), 1.4, 0.35)
                    vals = (1 + rng.poisson(rate)).astype(np.float64)
                    idx_p.append(cols)
                    dat_p.append(vals)
                    indptr[g + 1] = indptr[g] + n_nz
                csr_s = _SimpleCSR(np.concatenate(dat_p), np.concatenate(idx_p), indptr, (G_bm, n_c))
                yield csr_s, {
                    "donor_ids": donors,
                    "X": np.column_stack([np.ones(n_c), cond]),
                    "X_b": np.column_stack([np.ones(n_c), arm]),
                }
        return fac

    rss_before = _proc_rss_bytes()
    tracemalloc.start()
    t0 = time.perf_counter()
    bm_pb = run_streaming_pseudobulk_cr2(
        ChunkedCSRStream.from_callable(make_1m_fac(64), n_genes=64, chunk_cells=62500),
        np.array([0.0, 1.0]), design_key="X_b", min_cells=100,
    )
    dt_pb = time.perf_counter() - t0
    _, pk_pb = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after_pb = _proc_rss_bytes()
    assert bm_pb["n_cells_streamed"] == 1_000_000 and pk_pb < 200 * 1024 * 1024

    tracemalloc.start()
    t0 = time.perf_counter()
    bm_c = run_streaming_cell_cr2(
        ChunkedCSRStream.from_callable(make_1m_fac(16), n_genes=16, chunk_cells=62500),
        np.array([0.0, 1.0]), norm_method="libsize", disp_method="mom",
        max_iter=15, tol=1e-5, fast_moments=True, stefanski_boos=False,
    )
    dt_c = time.perf_counter() - t0
    _, pk_c = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after_c = _proc_rss_bytes()
    rss_delta_mb = max(rss_after_pb - rss_before, rss_after_c - rss_before, 0) / 1e6
    assert bm_c["n_cells_streamed"] == 1_000_000 and pk_c < 200 * 1024 * 1024
    assert rss_delta_mb < 200.0, f"Native+Python RSS delta {rss_delta_mb:.1f} MB exceeded 200 MB"
    assert int(np.sum(bm_c["converged"])) == 16 and bm_c["q_comp"][0] < 0.01
    print(
        f"[PASS] 6. 1,000,000-cell 16-shard bounded-RAM benchmark: "
        f"PB(G=64)={dt_pb:.2f}s ({pk_pb / 1e6:.1f} MB py), "
        f"Cell-CR2(G=16)={dt_c:.2f}s ({pk_c / 1e6:.1f} MB py, RSS+{rss_delta_mb:.1f} MB, 16/16 conv, gene0 q={bm_c['q_comp'][0]:.2e})"
    )
    print("ALL_RECEIPT_12_STREAMING_V5_VERIFIED")


if __name__ == "__main__":
    main()
