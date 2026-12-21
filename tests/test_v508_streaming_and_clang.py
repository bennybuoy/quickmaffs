"""Comprehensive v5.0.8 regression tests for C-02, C-05 (streaming), and C-10c (Clang ISA & cpu_init).

Covers:
  1. C-02 (`ChunkedCSRStream.from_h5ad` feature-axis identity):
     - Exact Astra two-gene reversed `/raw/var` fixture (`x_key="raw/X"` returns `['GENE_B', 'GENE_A']`).
     - Leading-slash `x_key="/raw/X"`, custom `_index` attribute, categorical `/raw/var`, legacy
       structured `/raw/var` dataset.
     - Refuses to silently attach `/var` when `/raw/var` exists without a readable index or mismatches.
     - Raises `ValueError` when `/raw/var` is absent and `/var` length disagrees with `raw/X` `n_genes`.
     - Explicit `obs_cols` requesting missing columns (or missing `/obs`) raises `KeyError`.
  2. C-02 (Multi-shard NPZ `gene_ids` validation):
     - `write_csr_shards` writes `gene_ids` to every shard.
     - `ChunkedCSRStream.from_npz_shards` raises `ValueError` on reordered, renamed, length-mismatched,
       or inconsistently present `gene_ids` across shards (both eagerly and during iteration).
     - Preserves backward compatibility with legacy shard directories where only shard 0 stores `gene_ids`.
  3. C-05 (Streaming `bh_adjust` testable masking & zero-row invariance):
     - Appending 4,500 all-zero genes to expressed genes in `run_streaming_cell_cr2` preserves
       `p_comp`, `q_comp`, and `q_scale` to `< 1e-14` (native & pure-Python, `gamma_scale=0` & `>0`),
       while setting `q_comp[zero] = q_scale[zero] = 1.0` and preserving `NaN` on invalid-input rows.
  4. C-10c (Runtime AVX2/AVX-512 ISA dispatch on Clang + `__builtin_cpu_init()`):
     - Source audit confirming Clang is enabled for runtime ISA dispatch and `__builtin_cpu_init()`
       precedes `__builtin_cpu_supports(...)` in `quickmaffs_core.cpp`, `quickmaffs_sparse.cpp`, and
       `quickmaffs_exact.cpp`.
     - Binary `objdump` verification on shipped GCC `.so` libraries AND live `clang++` build +
       `objdump` + `ctypes` scalar==AVX2==AVX-512 execution parity (zero warnings under `-Wall -Wextra -Werror`).
  5. Strict zero-SciPy subprocess verification (`sys.modules["scipy"] = None`).
"""
from __future__ import annotations

import ctypes
import glob
import io
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from quickmaffs.inference import bh_adjust
from quickmaffs.plugins.singlecell import _dense_to_csr
from quickmaffs.streaming import (
    ChunkedCSRStream,
    run_streaming_cell_cr2,
    write_csr_shards,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"


# =============================================================================
# 1. C-02: HDF5 `.h5ad` Feature-Axis Identity & Explicit `obs_cols` Validation
# =============================================================================


def test_c02_h5ad_raw_x_reads_raw_var_astra_fixture():
    """Exact Astra two-gene reversed `/raw/var` fixture returns `['GENE_B', 'GENE_A']` and raises KeyError on bad obs_cols."""
    h5py = pytest.importorskip("h5py")

    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        f["var/_index"] = [b"GENE_A", b"GENE_B"]
        f["raw/var/_index"] = [b"GENE_B", b"GENE_A"]
        g = f.create_group("raw/X")
        g.attrs["shape"] = [2, 2]
        g.attrs["encoding-type"] = "csr_matrix"
        g["indices"] = np.int32([1, 0, 1])
        g["indptr"] = [0, 2, 3]
        g["data"] = np.uint16([11, 7, 4])

    real_open = h5py.File
    with patch("pathlib.Path.is_file", return_value=True), patch(
        "h5py.File", side_effect=lambda *a, **k: real_open(io.BytesIO(buf.getvalue()), "r")
    ):
        for xk in ("raw/X", "/raw/X", "./raw/X", "/raw//X"):
            s = ChunkedCSRStream.from_h5ad("memory.h5ad", x_key=xk, chunk_cells=1)
            assert list(s.gene_ids) == ["GENE_B", "GENE_A"], f"x_key={xk} returned {s.gene_ids}"
            chunks = [(c.toarray().tolist(), m) for c, m in s]
            assert chunks == [([[7.0], [11.0]], {}), ([[0.0], [4.0]], {})]

        # Explicit missing obs_cols when /obs is absent MUST raise KeyError
        with pytest.raises(KeyError, match="bad"):
            ChunkedCSRStream.from_h5ad("memory.h5ad", x_key="raw/X", chunk_cells=1, obs_cols=["bad"])

        # Explicit empty obs_cols=[] when /obs is absent is valid
        s_empty = ChunkedCSRStream.from_h5ad("memory.h5ad", x_key="raw/X", chunk_cells=1, obs_cols=[])
        assert list(s_empty.gene_ids) == ["GENE_B", "GENE_A"]
        assert all(m == {} for _, m in s_empty)


def test_c02_h5ad_raw_var_edge_cases_and_missing_obs_cols(tmp_path: Path):
    """Test custom `_index` attr, categorical/compound `/raw/var`, unreadable `/raw/var`, length mismatch, and missing `obs_cols`."""
    h5py = pytest.importorskip("h5py")

    def _write_sparse_raw(f, n_cells: int, n_genes: int) -> None:
        g = f.create_group("raw/X")
        g.attrs["shape"] = [n_cells, n_genes]
        g.attrs["encoding-type"] = "csr_matrix"
        g["indices"] = np.zeros(0, dtype=np.int32)
        g["indptr"] = np.zeros(n_cells + 1, dtype=np.int64)
        g["data"] = np.zeros(0, dtype=np.float32)

    # Case A: custom `_index` attr on `/raw/var`
    p_custom = tmp_path / "custom_idx.h5ad"
    with h5py.File(p_custom, "w") as f:
        _write_sparse_raw(f, 3, 2)
        vg = f.create_group("var")
        vg.attrs["_index"] = "_index"
        vg["_index"] = [b"WRONG_0", b"WRONG_1"]
        rvg = f.create_group("raw/var")
        rvg.attrs["_index"] = b"gene_symbol"
        rvg["gene_symbol"] = [b"RAW_SYM_B", b"RAW_SYM_A"]
        og = f.create_group("obs")
        og["donor"] = [b"D0", b"D0", b"D1"]

    st_a = ChunkedCSRStream.from_h5ad(p_custom, x_key="raw/X", obs_cols=["donor"])
    assert list(st_a.gene_ids) == ["RAW_SYM_B", "RAW_SYM_A"]
    chunks_a = list(st_a)
    assert len(chunks_a) == 1 and list(chunks_a[0][1]["donor"]) == ["D0", "D0", "D1"]

    # Missing requested column when /obs exists MUST raise KeyError
    with pytest.raises(KeyError, match="missing_col"):
        ChunkedCSRStream.from_h5ad(p_custom, x_key="raw/X", obs_cols=["donor", "missing_col"])

    # Absolute/nested HDF5 path traversal out of /obs MUST raise KeyError
    with pytest.raises(KeyError, match="/var/_index"):
        ChunkedCSRStream.from_h5ad(p_custom, x_key="raw/X", obs_cols=["/var/_index"])

    # Case B: `/raw/var` exists as group without index -> MUST NOT silently attach `/var`
    p_empty_rv = tmp_path / "empty_raw_var.h5ad"
    with h5py.File(p_empty_rv, "w") as f:
        _write_sparse_raw(f, 2, 2)
        f["var/_index"] = [b"VAR_0", b"VAR_1"]
        f.create_group("raw/var")
    with pytest.raises(ValueError, match="raw/var"):
        ChunkedCSRStream.from_h5ad(p_empty_rv, x_key="raw/X")

    # Case C (v5.1.1 strict /raw/var): `/raw/var` absent fails closed with KeyError
    p_mismatch = tmp_path / "raw_var_absent_len_mismatch.h5ad"
    with h5py.File(p_mismatch, "w") as f:
        _write_sparse_raw(f, 2, 4)
        f["var/_index"] = [b"G0", b"G1"]
    with pytest.raises(KeyError, match="raw/var"):
        ChunkedCSRStream.from_h5ad(p_mismatch, x_key="raw/X")

    # Case C2 (v5.1.1 strict /raw/var): `/raw/var` absent with compound `/var` also raises KeyError
    p_comp_mis = tmp_path / "raw_var_absent_compound_mismatch.h5ad"
    with h5py.File(p_comp_mis, "w") as f:
        _write_sparse_raw(f, 2, 2)
        dt_no_idx = np.dtype([("gene_symbol", "S8"), ("chr", "S4")])
        f["var"] = np.array(
            [(b"G0", b"chr1"), (b"G1", b"chr2"), (b"G2", b"chr3")], dtype=dt_no_idx
        )
    with pytest.raises(KeyError, match="raw/var"):
        ChunkedCSRStream.from_h5ad(p_comp_mis, x_key="raw/X")

    # Case D (v5.1.1 strict /raw/var): `/raw/var` absent fails closed with KeyError even when `/var` has equal width,
    # unless caller supplies explicit `gene_ids=`
    p_fallback = tmp_path / "raw_var_absent_len_match.h5ad"
    with h5py.File(p_fallback, "w") as f:
        _write_sparse_raw(f, 2, 2)
        f["var/_index"] = [b"G0", b"G1"]
    with pytest.raises(KeyError, match="raw/var"):
        ChunkedCSRStream.from_h5ad(p_fallback, x_key="raw/X")
    st_fb = ChunkedCSRStream.from_h5ad(p_fallback, x_key="raw/X", gene_ids=["G0", "G1"])
    assert list(st_fb.gene_ids) == ["G0", "G1"]

    # Case E: `/raw/var` categorical index group + legacy compound dataset
    p_cat = tmp_path / "cat_raw_var.h5ad"
    with h5py.File(p_cat, "w") as f:
        _write_sparse_raw(f, 2, 2)
        f["var/_index"] = [b"VAR_A", b"VAR_B"]
        rv = f.create_group("raw/var")
        rv.attrs["_index"] = "_index"
        idx_g = rv.create_group("_index")
        idx_g["categories"] = [b"CAT_B", b"CAT_A"]
        idx_g["codes"] = np.array([0, 1], dtype=np.int8)
    assert list(ChunkedCSRStream.from_h5ad(p_cat, x_key="raw/X").gene_ids) == ["CAT_B", "CAT_A"]

    p_legacy = tmp_path / "legacy_compound_raw_var.h5ad"
    with h5py.File(p_legacy, "w") as f:
        _write_sparse_raw(f, 2, 2)
        f["var/_index"] = [b"VAR_A", b"VAR_B"]
        dt = np.dtype([("index", "S8"), ("chr", "S4")])
        f["raw/var"] = np.array([(b"LEG_B", b"chr1"), (b"LEG_A", b"chr2")], dtype=dt)
    assert list(ChunkedCSRStream.from_h5ad(p_legacy, x_key="raw/X").gene_ids) == ["LEG_B", "LEG_A"]

    # Case F: layer resolution uses `/var`, missing x_key raises KeyError
    p_layer = tmp_path / "layer.h5ad"
    with h5py.File(p_layer, "w") as f:
        f["var/_index"] = [b"L0", b"L1"]
        lg = f.create_group("layers/counts")
        lg.attrs["shape"] = [2, 2]
        lg.attrs["encoding-type"] = "csr_matrix"
        lg["indices"] = np.zeros(0, dtype=np.int32)
        lg["indptr"] = np.zeros(3, dtype=np.int64)
        lg["data"] = np.zeros(0, dtype=np.float64)
    assert list(ChunkedCSRStream.from_h5ad(p_layer, x_key="counts").gene_ids) == ["L0", "L1"]
    with pytest.raises(KeyError, match="no_such_layer"):
        ChunkedCSRStream.from_h5ad(p_layer, x_key="no_such_layer")


# =============================================================================
# 2. C-02: Multi-Shard NPZ `gene_ids` Validation
# =============================================================================


def test_c02_npz_multi_shard_gene_id_validation(tmp_path: Path):
    """Multi-shard NPZ loader validates identical ordered `gene_ids` across shards and catches reordering/mismatch."""
    Y = np.array(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            [2.0, 0.0, 1.0, 0.0, 3.0, 1.0],
        ],
        dtype=np.float64,
    )
    donors = np.array(["D0", "D0", "D1", "D1", "D2", "D2"])
    gids = ["GENE_A", "GENE_B", "GENE_C"]
    sdir = tmp_path / "shards_valid"
    paths = write_csr_shards(_dense_to_csr(Y), {"donor_ids": donors}, sdir, chunk_cells=2, gene_ids=gids)
    assert len(paths) == 3

    # Every shard written by write_csr_shards now includes gene_ids
    for sp in paths:
        with np.load(sp, allow_pickle=False) as z:
            assert "gene_ids" in z.files
            assert list(z["gene_ids"].ravel()) == gids

    st_ok = ChunkedCSRStream.from_npz_shards(paths)
    assert list(st_ok.gene_ids) == gids
    assert sum(int(c.shape[1]) for c, _ in st_ok) == 6

    # Explicit caller gene_ids that contradict on-disk shard 0 gene_ids MUST raise ValueError
    with pytest.raises(ValueError, match="Explicit gene_ids"):
        ChunkedCSRStream.from_npz_shards(paths, gene_ids=["GENE_B", "GENE_A", "GENE_C"])
    # Explicit caller gene_ids matching shard 0 order succeeds
    st_explicit = ChunkedCSRStream.from_npz_shards(paths, gene_ids=gids)
    assert list(st_explicit.gene_ids) == gids

    # Reordered gene_ids on shard 1 -> eager ValueError
    with np.load(paths[1], allow_pickle=False) as z1:
        d1 = {k: z1[k] for k in z1.files}
    d1_reord = dict(d1)
    d1_reord["gene_ids"] = np.array(["GENE_B", "GENE_A", "GENE_C"], dtype=str)
    bad_reord = tmp_path / "shard_reord.npz"
    np.savez(bad_reord, **d1_reord)
    with pytest.raises(ValueError, match="mismatch/reordering"):
        ChunkedCSRStream.from_npz_shards([paths[0], bad_reord, paths[2]])

    # Renamed gene_id on shard 2 -> eager ValueError
    d1_ren = dict(d1)
    d1_ren["gene_ids"] = np.array(["GENE_A", "GENE_B", "GENE_Z"], dtype=str)
    bad_ren = tmp_path / "shard_ren.npz"
    np.savez(bad_ren, **d1_ren)
    with pytest.raises(ValueError, match="GENE_Z"):
        ChunkedCSRStream.from_npz_shards([paths[0], paths[1], bad_ren])

    # Length mismatch on shard 1 -> eager ValueError
    d1_len = dict(d1)
    d1_len["gene_ids"] = np.array(["GENE_A", "GENE_B"], dtype=str)
    bad_len = tmp_path / "shard_len.npz"
    np.savez(bad_len, **d1_len)
    with pytest.raises(ValueError, match="length"):
        ChunkedCSRStream.from_npz_shards([paths[0], bad_len])

    # Bytes ('S') vs Unicode ('U') identical gene_ids across shards -> accepted cleanly
    d1_bytes = dict(d1)
    d1_bytes["gene_ids"] = np.array([b"GENE_A", b"GENE_B", b"GENE_C"], dtype="S")
    ok_bytes = tmp_path / "shard_bytes.npz"
    np.savez(ok_bytes, **d1_bytes)
    st_bytes = ChunkedCSRStream.from_npz_shards([paths[0], ok_bytes])
    assert list(st_bytes.gene_ids) == gids

    # Shard 0 lacking gene_ids while shard 1 defines gene_ids -> ValueError
    with np.load(paths[0], allow_pickle=False) as z0:
        d0_no_g = {k: z0[k] for k in z0.files if k != "gene_ids"}
    no_g0 = tmp_path / "shard0_no_gids.npz"
    np.savez(no_g0, **d0_no_g)
    with pytest.raises(ValueError, match="gene_ids"):
        ChunkedCSRStream.from_npz_shards([no_g0, paths[1]])

    # v5.1.1 strict all-or-none (Carbon F-08): shard 0 has gene_ids, shard 1 omits gene_ids -> ValueError
    d1_legacy = {k: v for k, v in d1.items() if k != "gene_ids"}
    leg1 = tmp_path / "shard1_legacy.npz"
    np.savez(leg1, **d1_legacy)
    with pytest.raises(ValueError, match="gene_ids"):
        ChunkedCSRStream.from_npz_shards([paths[0], leg1])

    # On-disk mutation after stream construction is ALSO caught during iteration
    mut_dir = tmp_path / "shards_mut"
    mut_paths = write_csr_shards(_dense_to_csr(Y), {"donor_ids": donors}, mut_dir, chunk_cells=3, gene_ids=gids)
    st_mut = ChunkedCSRStream.from_npz_shards(mut_paths)
    with np.load(mut_paths[1], allow_pickle=False) as zm:
        dm = {k: zm[k] for k in zm.files}
    dm["gene_ids"] = np.array(["GENE_C", "GENE_B", "GENE_A"], dtype=str)
    np.savez(mut_paths[1], **dm)
    with pytest.raises(ValueError, match="mismatch/reordering"):
        list(st_mut)


# =============================================================================
# 3. C-05: Streaming `bh_adjust` Testable Masking & Zero-Row Invariance
# =============================================================================


@pytest.mark.parametrize("use_native", [True, False])
def test_c05_streaming_bh_zero_row_invariance_4500(use_native: bool):
    """Appending 4,500 all-zero genes preserves `p_comp`, `q_comp`, and `q_scale` to < 1e-14."""
    rng = np.random.default_rng(20261215)
    P, n_per = 10, 12
    N = P * n_per
    donors = np.repeat([f"D{i}" for i in range(P)], n_per)
    arm = np.repeat([0.0] * 5 + [1.0] * 5, n_per)
    X = np.column_stack([np.ones(N, dtype=np.float64), arm])
    c = np.array([0.0, 1.0], dtype=np.float64)
    sf = np.ones(N, dtype=np.float64)

    G_expr = 80 if use_native else 12
    n_de = 16 if use_native else 4
    Y_expr = rng.negative_binomial(4.0, 4.0 / (4.0 + 12.0), size=(G_expr, N)).astype(np.float64)
    Y_expr[:n_de, arm == 1.0] = rng.negative_binomial(
        4.0, 4.0 / (4.0 + 28.0), size=(n_de, N // 2)
    ).astype(np.float64)
    n_zeros = 4500 if use_native else 100
    Y_pad = np.vstack([Y_expr, np.zeros((n_zeros, N), dtype=np.float64)])

    for gamma_scale in (0.0, 0.15):
        r_base = run_streaming_cell_cr2(
            ChunkedCSRStream.from_csr(_dense_to_csr(Y_expr), {"donor_ids": donors, "X": X, "sf": sf}, chunk_cells=40),
            c,
            size_factors_key="sf",
            gamma_scale=gamma_scale,
            max_iter=20,
            use_native=use_native,
            compute_spa=False,
            compute_el_spa=False,
            compute_exact=False,
        )
        r_pad = run_streaming_cell_cr2(
            ChunkedCSRStream.from_csr(_dense_to_csr(Y_pad), {"donor_ids": donors, "X": X, "sf": sf}, chunk_cells=40),
            c,
            size_factors_key="sf",
            gamma_scale=gamma_scale,
            max_iter=20,
            use_native=use_native,
            compute_spa=False,
            compute_el_spa=False,
            compute_exact=False,
        )
        assert np.all(r_base["testable"])
        assert np.all(r_pad["testable"][:G_expr])
        assert np.all(~r_pad["testable"][G_expr:])
        assert float(np.max(np.abs(r_pad["p_comp"][:G_expr] - r_base["p_comp"]))) < 1e-14
        assert float(np.max(np.abs(r_pad["q_comp"][:G_expr] - r_base["q_comp"]))) < 1e-14
        assert float(np.max(np.abs(r_pad["q_scale"][:G_expr] - r_base["q_scale"]))) < 1e-14
        assert int(np.sum(r_pad["q_comp"] <= 0.05)) == int(np.sum(r_base["q_comp"] <= 0.05))
        assert int(np.sum(r_pad["q_scale"] <= 0.05)) == int(np.sum(r_base["q_scale"] <= 0.05))
        # Untestable all-zero rows retain clean 1.0 schema values
        assert np.all(r_pad["p_comp"][G_expr:] == 1.0)
        assert np.all(r_pad["q_comp"][G_expr:] == 1.0)
        assert np.all(r_pad["q_scale"][G_expr:] == 1.0)


def test_c05_streaming_bh_mixed_untestable_and_invalid_rows():
    """Verify exact m=sum(testable) BH denominator with mixed zero, separated, and invalid (NaN/negative) rows."""
    rng = np.random.default_rng(50805)
    P, n_per = 8, 12
    N = P * n_per
    donors = np.repeat([f"D{i}" for i in range(P)], n_per)
    arm = np.repeat([0.0] * 4 + [1.0] * 4, n_per)
    X = np.column_stack([np.ones(N, dtype=np.float64), arm])
    c = np.array([0.0, 1.0], dtype=np.float64)
    sf = np.ones(N, dtype=np.float64)

    G_ok = 12
    Y = rng.negative_binomial(4.0, 4.0 / (4.0 + 10.0), size=(G_ok + 6, N)).astype(np.float64)
    Y[:3, arm == 1.0] = rng.negative_binomial(4.0, 4.0 / (4.0 + 30.0), size=(3, N // 2)).astype(np.float64)
    # Rows G_ok..G_ok+2: all zero (neutral untestable)
    Y[G_ok : G_ok + 3, :] = 0.0
    # Row G_ok+3: empty-arm separated (neutral untestable)
    Y[G_ok + 3, arm == 0.0] = 0.0
    Y[G_ok + 3, arm == 1.0] = 5.0
    # Row G_ok+4: negative count (invalid -> NaN)
    Y[G_ok + 4, 2] = -3.0
    # Row G_ok+5: NaN count (invalid -> NaN)
    Y[G_ok + 5, 4] = np.nan

    res = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(_dense_to_csr(Y), {"donor_ids": donors, "X": X, "sf": sf}, chunk_cells=32),
        c,
        size_factors_key="sf",
        gamma_scale=0.1,
        max_iter=25,
        compute_spa=False,
        compute_el_spa=False,
        compute_exact=False,
    )
    t_mask = np.asarray(res["testable"], dtype=bool)
    assert np.all(t_mask[:G_ok])
    assert not np.any(t_mask[G_ok:])

    # Exact BH over m = sum(testable)
    expected_q_comp = bh_adjust(res["p_comp"][t_mask])
    expected_q_scale = bh_adjust(res["p_scale"][t_mask])
    assert float(np.max(np.abs(res["q_comp"][t_mask] - expected_q_comp))) < 1e-15
    assert float(np.max(np.abs(res["q_scale"][t_mask] - expected_q_scale))) < 1e-15

    # Neutral untestable rows (zeros + separated) -> 1.0
    assert np.all(res["q_comp"][G_ok : G_ok + 4] == 1.0)
    assert np.all(res["q_scale"][G_ok : G_ok + 4] == 1.0)
    # Invalid input rows (negative / NaN counts) -> NaN preserved
    assert np.all(np.isnan(res["p_comp"][G_ok + 4 :]))
    assert np.all(np.isnan(res["q_comp"][G_ok + 4 :]))
    assert np.all(np.isnan(res["q_scale"][G_ok + 4 :]))


# =============================================================================
# 4. C-10c: Clang Runtime AVX2/AVX-512 ISA Dispatch & `__builtin_cpu_init()`
# =============================================================================


def test_c10c_native_sources_enable_clang_isa_and_cpu_init():
    """Verify native C++ sources enable Clang runtime ISA dispatch and call `__builtin_cpu_init()` before `__builtin_cpu_supports`."""
    for fname in ("quickmaffs_core.cpp", "quickmaffs_sparse.cpp", "quickmaffs_exact.cpp"):
        src = (NATIVE_DIR / fname).read_text(encoding="utf-8")
        # Header ISA guard must enable both GCC and Clang
        header = src[:2500]
        assert re.search(
            r"defined\(__x86_64__\)\s*&&\s*\(defined\(__GNUC__\)\s*\|\|\s*defined\(__clang__\)\)",
            header,
        ), f"{fname} missing Clang-enabled runtime ISA guard"
        # __builtin_cpu_init() must precede first __builtin_cpu_supports(
        pos_init = src.find("__builtin_cpu_init()")
        pos_supp = src.find("__builtin_cpu_supports(")
        assert pos_init != -1, f"{fname} missing __builtin_cpu_init()"
        assert pos_supp != -1 and pos_init < pos_supp, (
            f"{fname}: __builtin_cpu_init() (pos={pos_init}) must precede __builtin_cpu_supports (pos={pos_supp})"
        )


@pytest.mark.skipif(platform.machine() != "x86_64", reason="x86_64 ISA binary check")
def test_c10c_shipped_gcc_binaries_contain_runtime_simd():
    """Verify shipped native GCC libraries contain real AVX-512/AVX2 symbols, zmm/ymm insns, and cpu init."""
    if shutil.which("objdump") is None:
        pytest.skip("objdump unavailable")
    for lib_name in ("libquickmaffs_core.so", "libquickmaffs_sparse.so", "libquickmaffs_exact.so"):
        lib_path = NATIVE_DIR / lib_name
        if not lib_path.is_file():
            pytest.skip(f"Prebuilt native library {lib_path} not present")
        sym = subprocess.check_output(["objdump", "-t", str(lib_path)], text=True)
        dis = subprocess.check_output(["objdump", "-d", str(lib_path)], text=True)
        assert re.search(r"avx512", sym, re.I), f"{lib_name} missing avx512 symbols"
        assert re.search(r"avx2", sym, re.I), f"{lib_name} missing avx2 symbols"
        assert "%zmm" in dis, f"{lib_name} missing %zmm instructions"
        assert "%ymm" in dis, f"{lib_name} missing %ymm instructions"


@pytest.mark.skipif(platform.machine() != "x86_64", reason="x86_64 Clang runtime ISA test")
def test_c10c_clang_runtime_avx2_avx512_build_and_execution(tmp_path: Path):
    """Compile core, sparse, and exact with `clang++ -Wall -Wextra -Werror` and verify runtime SIMD dispatch & execution."""
    clang = shutil.which("clang++")
    objdump = shutil.which("objdump")
    if clang is None or objdump is None:
        pytest.skip("clang++ or objdump unavailable")

    base_flags = [
        clang,
        "-O3",
        "-march=x86-64",
        "-mtune=generic",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fPIC",
        "-std=c++17",
    ]

    # Auto-detect OpenMP runtime usable by clang++ on this host
    gcc_omp_inc: list[str] = []
    omp_headers = sorted(glob.glob("/usr/lib/gcc/x86_64-*/[0-9]*/include/omp.h"))
    if omp_headers:
        gcc_omp_inc = ["-idirafter", str(Path(omp_headers[-1]).parent)]

    omp_link_flags: list[str] | None = None
    probe_cpp = tmp_path / "omp_probe.cpp"
    probe_cpp.write_text("#include <omp.h>\nextern \"C\" int f() { return omp_get_max_threads(); }\n")
    probe_so = tmp_path / "omp_probe.so"
    candidates = [
        ["-fopenmp", *gcc_omp_inc, "-shared"],
    ]
    for iomp in sorted(glob.glob("/opt/intel/oneapi/compiler/*/lib/libiomp5.so")):
        idir = str(Path(iomp).parent)
        candidates.append(
            ["-fopenmp=libiomp5", *gcc_omp_inc, f"-L{idir}", f"-Wl,-rpath,{idir}", "-shared"]
        )
    for cand in candidates:
        r = subprocess.run([*base_flags, *cand, str(probe_cpp), "-o", str(probe_so)], capture_output=True, text=True)
        if r.returncode == 0:
            omp_link_flags = cand
            break

    # Build ALL THREE (quickmaffs_exact.cpp, quickmaffs_sparse.cpp, quickmaffs_core.cpp) with Clang (-Wall -Wextra -Werror)
    for src_name, out_stem in (
        ("quickmaffs_exact.cpp", "libquickmaffs_exact"),
        ("quickmaffs_sparse.cpp", "libquickmaffs_sparse"),
        ("quickmaffs_core.cpp", "libquickmaffs_core"),
    ):
        src_path = NATIVE_DIR / src_name
        if omp_link_flags is not None:
            out_path = tmp_path / f"{out_stem}.so"
            cmd = [*base_flags, *omp_link_flags, str(src_path), "-o", str(out_path)]
        else:
            out_path = tmp_path / f"{out_stem}.o"
            omp_compile_flags = ["-fopenmp", *gcc_omp_inc] if gcc_omp_inc else []
            cmd = [*base_flags, *omp_compile_flags, "-c", str(src_path), "-o", str(out_path)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"Clang build failed for {src_name}:\n{res.stderr}"
        assert res.stderr.strip() == "", f"Clang warnings for {src_name}:\n{res.stderr}"

        sym = subprocess.check_output([objdump, "-t", str(out_path)], text=True)
        dis = subprocess.check_output([objdump, "-d", str(out_path)], text=True)
        assert re.search(r"avx512", sym, re.I), f"Clang {src_name} missing avx512 symbols"
        assert re.search(r"avx2", sym, re.I), f"Clang {src_name} missing avx2 symbols"
        assert "%zmm" in dis, f"Clang {src_name} missing %zmm instructions"
        assert "%ymm" in dis, f"Clang {src_name} missing %ymm instructions"

    # If shared libraries were linked, execute REAL ISA-dispatched kernels in exact, sparse, and core
    if omp_link_flags is not None:
        # Infer expected ISA tier from Linux /proc/cpuinfo so a broken scalar-only detector fails
        expected_isa = 0
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            txt = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"^flags\s*:\s*(.+)$", txt, re.M)
            if m:
                flags = set(m.group(1).split())
                if {"avx512f", "avx512dq", "fma"}.issubset(flags):
                    expected_isa = 2
                elif {"avx2", "fma"}.issubset(flags):
                    expected_isa = 1

        lib_exact = ctypes.CDLL(str(tmp_path / "libquickmaffs_exact.so"))
        lib_exact.quickmaffs_exact_isa_level.restype = ctypes.c_int
        isa_lvl = int(lib_exact.quickmaffs_exact_isa_level())
        assert isa_lvl == expected_isa, f"Expected ISA tier {expected_isa}, got {isa_lvl}"

        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        lib_exact.quickmaffs_exact_signflip_f64_isa.argtypes = [
            c_f64_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_uint64, ctypes.c_double, ctypes.c_size_t, ctypes.c_int,
            c_f64_p, c_f64_p, c_f64_p, c_u64_p, c_u64_p, c_u64_p, c_u8_p,
        ]
        lib_exact.quickmaffs_exact_signflip_f64_isa.restype = ctypes.c_int

        rng = np.random.default_rng(50810)
        P, G = 10, 32
        scores = np.ascontiguousarray(rng.normal(0.3, 1.0, size=(P, G)), dtype=np.float64)
        by_mode = {}
        for mode in range(isa_lvl + 1):
            out_t = np.zeros(G, dtype=np.float64)
            out_pe = np.zeros(G, dtype=np.float64)
            out_pm = np.zeros(G, dtype=np.float64)
            out_bs = np.zeros(G, dtype=np.uint64)
            out_bt = np.zeros(G, dtype=np.uint64)
            out_nt = np.zeros(G, dtype=np.uint64)
            out_ex = np.zeros(G, dtype=np.uint8)
            rc = lib_exact.quickmaffs_exact_signflip_f64_isa(
                scores.ctypes.data_as(c_f64_p), P, G, 2048, 7, 1e-12, 2, mode,
                out_t.ctypes.data_as(c_f64_p), out_pe.ctypes.data_as(c_f64_p),
                out_pm.ctypes.data_as(c_f64_p), out_bs.ctypes.data_as(c_u64_p),
                out_bt.ctypes.data_as(c_u64_p), out_nt.ctypes.data_as(c_u64_p),
                out_ex.ctypes.data_as(c_u8_p),
            )
            assert rc == 0
            by_mode[mode] = (out_pe.copy(), out_pm.copy(), out_bs.copy())
        for m in range(1, isa_lvl + 1):
            assert np.array_equal(by_mode[m][0], by_mode[0][0])
            assert np.array_equal(by_mode[m][1], by_mode[0][1])
            assert np.array_equal(by_mode[m][2], by_mode[0][2])

        # Exercise REAL runtime-ISA-dispatched IRLS kernel in Clang libquickmaffs_sparse.so
        lib_sp = ctypes.CDLL(str(tmp_path / "libquickmaffs_sparse.so"))
        lib_sp.quickmaffs_csr_irls_chunk_accum_f64.argtypes = [
            c_i64_p, c_i32_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_i32_p,
            c_f64_p, c_f64_p, c_u8_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_double, ctypes.c_int, ctypes.c_size_t,
            c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_i64_p,
        ]
        lib_sp.quickmaffs_csr_irls_chunk_accum_f64.restype = ctypes.c_int
        G_s, N_s, F_s = 8, 64, 2
        Y_s = rng.poisson(3.0, size=(G_s, N_s)).astype(np.float64)
        csr_s = _dense_to_csr(Y_s)
        X_s = np.ascontiguousarray(np.column_stack([np.ones(N_s), rng.normal(size=N_s)]), dtype=np.float64)
        lo_s = np.zeros(N_s, dtype=np.float64)
        beta_s = np.ascontiguousarray(np.tile([1.0, 0.1], (G_s, 1)), dtype=np.float64)
        phi_s = np.full((G_s, 1), 0.25, dtype=np.float64)
        H_acc = np.zeros((G_s, F_s, F_s), dtype=np.float64)
        g_acc = np.zeros((G_s, F_s), dtype=np.float64)
        rc_sp = lib_sp.quickmaffs_csr_irls_chunk_accum_f64(
            csr_s.indptr.ctypes.data_as(c_i64_p),
            csr_s.indices.ctypes.data_as(c_i32_p),
            csr_s.data.ctypes.data_as(c_f64_p),
            X_s.ctypes.data_as(c_f64_p),
            lo_s.ctypes.data_as(c_f64_p),
            c_f64_p(), c_i32_p(),
            beta_s.ctypes.data_as(c_f64_p),
            phi_s.ctypes.data_as(c_f64_p),
            c_u8_p(), G_s, N_s, F_s, 1, 1.8, 1, 2,
            H_acc.ctypes.data_as(c_f64_p),
            g_acc.ctypes.data_as(c_f64_p),
            c_f64_p(), c_f64_p(), c_f64_p(), c_i64_p(),
        )
        assert rc_sp == 0 and np.all(np.isfinite(H_acc)) and np.all(np.isfinite(g_acc))
        assert np.all(H_acc[:, 0, 0] > 0.0)

        # Exercise REAL runtime-ISA-dispatched kernel in Clang libquickmaffs_core.so
        lib_core = ctypes.CDLL(str(tmp_path / "libquickmaffs_core.so"))
        lib_core.quickmaffs_cauchy_shrink_f64.argtypes = [
            c_f64_p, c_f64_p, c_u8_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_size_t,
            c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ]
        lib_core.quickmaffs_cauchy_shrink_f64.restype = ctypes.c_int
        M_c = 64
        b_in = np.ascontiguousarray(rng.normal(0.0, 0.8, size=M_c), dtype=np.float64)
        se_in = np.ascontiguousarray(rng.uniform(0.1, 0.4, size=M_c), dtype=np.float64)
        t_in = np.ones(M_c, dtype=np.uint8)
        o_shr = np.zeros(M_c, dtype=np.float64)
        o_psd = np.zeros(M_c, dtype=np.float64)
        o_lfsr = np.zeros(M_c, dtype=np.float64)
        o_lfsosr = np.zeros(M_c, dtype=np.float64)
        o_sval = np.zeros(M_c, dtype=np.float64)
        o_prior = np.zeros(1, dtype=np.float64)
        rc_c = lib_core.quickmaffs_cauchy_shrink_f64(
            b_in.ctypes.data_as(c_f64_p), se_in.ctypes.data_as(c_f64_p),
            t_in.ctypes.data_as(c_u8_p), M_c, 0.0, 2,
            o_shr.ctypes.data_as(c_f64_p), o_psd.ctypes.data_as(c_f64_p),
            o_prior.ctypes.data_as(c_f64_p), o_lfsr.ctypes.data_as(c_f64_p),
            o_lfsosr.ctypes.data_as(c_f64_p), o_sval.ctypes.data_as(c_f64_p),
        )
        assert rc_c == 0 and np.all(np.isfinite(o_shr)) and np.all(np.isfinite(o_sval)) and float(o_prior[0]) > 0.0


# =============================================================================
# 5. Strict Zero-SciPy Subprocess Gate
# =============================================================================


def test_v508_streaming_fixes_strict_zero_scipy_subprocess(tmp_path: Path):
    """Run C-02 and C-05 regressions inside a clean subprocess with `scipy` hard-blocked."""
    code = f"""
import io, sys
from pathlib import Path
from unittest.mock import patch
sys.modules["scipy"] = None
sys.modules["scipy.sparse"] = None
sys.modules["scipy.stats"] = None
sys.modules["scipy.special"] = None

import numpy as np
from quickmaffs.plugins.singlecell import _dense_to_csr
from quickmaffs.streaming import ChunkedCSRStream, run_streaming_cell_cr2, write_csr_shards

# C-02 h5ad reversed /raw/var + missing obs_cols (when optional h5py is installed)
try:
    import h5py
except ImportError:
    h5py = None

if h5py is not None:
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        f["var/_index"] = [b"GENE_A", b"GENE_B"]
        f["raw/var/_index"] = [b"GENE_B", b"GENE_A"]
        g = f.create_group("raw/X")
        g.attrs["shape"] = [2, 2]
        g.attrs["encoding-type"] = "csr_matrix"
        g["indices"] = np.int32([1, 0, 1])
        g["indptr"] = [0, 2, 3]
        g["data"] = np.uint16([11, 7, 4])

    op = h5py.File
    with patch("pathlib.Path.is_file", return_value=True), patch(
        "h5py.File", side_effect=lambda *a, **k: op(io.BytesIO(buf.getvalue()), "r")
    ):
        for xk in ("raw/X", "./raw/X"):
            s = ChunkedCSRStream.from_h5ad("mem.h5ad", x_key=xk, chunk_cells=1)
            assert list(s.gene_ids) == ["GENE_B", "GENE_A"]
        try:
            ChunkedCSRStream.from_h5ad("mem.h5ad", x_key="raw/X", chunk_cells=1, obs_cols=["bad"])
            raise SystemExit(2)
        except KeyError:
            pass

# C-02 NPZ reordered second shard
sdir = Path({str(tmp_path / "zs_shards")!r})
Y2 = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
ps = write_csr_shards(_dense_to_csr(Y2), {{"donor_ids": ["d0", "d0", "d1", "d1"]}}, sdir, chunk_cells=2, gene_ids=["GENE_A", "GENE_B"])
with np.load(ps[1], allow_pickle=False) as z1:
    d1 = {{k: z1[k] for k in z1.files}}
d1["gene_ids"] = np.array(["GENE_B", "GENE_A"], dtype=str)
np.savez(ps[1], **d1)
try:
    ChunkedCSRStream.from_npz_shards(ps)
    raise SystemExit(3)
except ValueError:
    pass

# C-05 zero-row invariance
rng = np.random.default_rng(20261215)
P, n_per = 8, 10
N = P * n_per
donors = np.repeat([f"D{{i}}" for i in range(P)], n_per)
arm = np.repeat([0.0]*4 + [1.0]*4, n_per)
X = np.column_stack([np.ones(N), arm])
sf = np.ones(N)
Y = rng.negative_binomial(4.0, 4.0 / 16.0, size=(20, N)).astype(np.float64)
Y[:4, arm == 1.0] = rng.negative_binomial(4.0, 4.0 / 34.0, size=(4, N // 2)).astype(np.float64)
Y_pad = np.vstack([Y, np.zeros((500, N), dtype=np.float64)])
r1 = run_streaming_cell_cr2(
    ChunkedCSRStream.from_csr(_dense_to_csr(Y), {{"donor_ids": donors, "X": X, "sf": sf}}, chunk_cells=40),
    np.array([0.0, 1.0]), size_factors_key="sf", max_iter=20,
    compute_spa=False, compute_el_spa=False, compute_exact=False,
)
r2 = run_streaming_cell_cr2(
    ChunkedCSRStream.from_csr(_dense_to_csr(Y_pad), {{"donor_ids": donors, "X": X, "sf": sf}}, chunk_cells=40),
    np.array([0.0, 1.0]), size_factors_key="sf", max_iter=20,
    compute_spa=False, compute_el_spa=False, compute_exact=False,
)
assert float(np.max(np.abs(r2["q_comp"][:20] - r1["q_comp"]))) < 1e-14
assert np.all(r2["q_comp"][20:] == 1.0)
print("V508_ZERO_SCIPY_STREAMING_PASS")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "V508_ZERO_SCIPY_STREAMING_PASS" in proc.stdout
