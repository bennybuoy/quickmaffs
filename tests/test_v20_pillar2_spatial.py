"""Portable unit tests and opt-in GSE303070 verification routines (see report)."""

import math
import os
import resource
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from quickmaffs.spatial_reml import (
    donor_test,
    spatial_by,
    spatial_de,
    spatial_effects,
    spatial_infer,
    spatial_plan,
)

WORK = Path(os.environ.get("QUICKMAFFS_GSE303070_WORK_DIR") or "__unset_gse303070_work_dir__")
STUDY = Path(os.environ.get("QUICKMAFFS_GSE303070_STUDY_DIR") or "__unset_gse303070_study_dir__")
MARKERS = ["EPCAM", "KRT8", "KRT18", "COL1A1", "COL3A1", "DCN"]
CACHE = Path(".pytest_cache")


def source(key):
    return STUDY / ("gse303070_" + key)


def audit_cohort():
    import pandas as pd

    cols = [
        "Barcode",
        "Donor",
        "Slide",
        "fov",
        "nCount_RNA",
        "CenterX_global_px",
        "CenterY_global_px",
        "niches",
        "Manual_toplevel_pred",
        "Quality",
        "Sex",
        "Sidedness",
        "MMR status",
        "Sample_type",
        "Mean.PanCK",
    ]
    a = pd.read_csv(WORK / "meta_aligned.csv", usecols=cols, dtype={"Slide": str})
    r = pd.read_csv(WORK / "rps4y1_per_cell.csv", usecols=["Barcode", "RPS4Y1"])
    assert len(a) == 602266 and a.Barcode.is_unique and (a.Sample_type == "T").all()
    assert a.Barcode.equals(r.Barcode)
    assert source("cell_barcodes.txt").read_text().splitlines() == a.Barcode.tolist()
    z = a.niches.map({"Epithelial mass": 1, "Stroma": 0}).fillna(-1).to_numpy(np.int8)
    assert np.array_equal(
        np.flatnonzero(z >= 0), np.load(WORK / "contrast_col_idx.npy")
    )
    names, donor = np.unique(a.Donor, return_inverse=True)
    slides, slide = np.unique(a.Slide, return_inverse=True)
    _, fov = np.unique(
        donor * 1000000 + slide * 10000 + a.fov.to_numpy(), return_inverse=True
    )
    assert a.fov.nunique() == 51
    assert len(slides) == 8 and fov.max() == 261 and len(names) == 15
    panel = a.Slide.isin(["10501A", "120131", "148191A", "3461G"]).astype(int)
    meta = a.assign(panel=panel).groupby("Donor")
    assert (
        (meta[["Sex", "MMR status", "Sidedness", "panel"]].nunique() == 1).all().all()
    )
    donors = meta.first()
    assert np.array_equal(names, donors.index)
    lib = a.nCount_RNA.to_numpy(float)
    assert np.array_equal(lib, np.load(WORK / "lib_full.npy"))
    m = Matrix()
    total, common = np.zeros_like(lib), np.zeros_like(lib)
    neg = np.zeros_like(lib)
    assert np.array_equal(
        np.fromfile(source("csr_shape.bin"), np.int32), [1322, len(a)]
    )
    assert len(m.genes) == len(set(m.genes)) == 1322
    assert len(m.shared) == len(set(m.shared)) == 864
    for gene in m.genes:
        _, i, v = m.rows([gene])
        assert (np.diff(i) > 0).all() and i[0] >= 0 and i[-1] < len(lib)
        assert np.isfinite(v).all() and (v >= 0).all()
        total[i] += v
        if gene in m.shared:
            common[i] += v
        if gene.startswith("Neg"):
            neg[i] += v
        if gene == "RPS4Y1":
            assert np.array_equal(np.bincount(i, v, len(lib)), r.RPS4Y1)
    assert np.array_equal(total, lib)
    assert len(set(m.shared).intersection(m.genes)) == 864
    print(
        "library, common min, neg share",
        total.sum(),
        common.min(),
        neg.sum() / lib.sum(),
    )
    print("niches", np.bincount(z + 1), "panel", donors.panel.to_list())
    print(pd.crosstab(a.Donor, a.Slide))
    print(r.RPS4Y1.groupby([a.Donor, a.Manual_toplevel_pred == "Epi"]).mean().unstack())
    print(
        "PanCK vs Epi per FOV",
        a.assign(epi=(a.Manual_toplevel_pred == "Epi").astype(int), field=fov)
        .groupby("field")[["epi", "Mean.PanCK"]]
        .corr()
        .iloc[::2, 1]
        .describe(),
    )
    np.savez(
        CACHE / "cohort.npz",
        names=names.astype(str),
        donor=donor,
        fov=fov,
        slide=slide,
        lib=lib,
        z=z,
        common=common,
        rps=r.RPS4Y1.to_numpy(float),
        xy=a[["CenterX_global_px", "CenterY_global_px"]].to_numpy(float),
        high=(a.Quality == "High").to_numpy(),
        epi=(a.Manual_toplevel_pred == "Epi").to_numpy(),
        panel=donors.panel.to_numpy(),
        sex=(donors.Sex == "M").to_numpy(),
        mmr=(donors["MMR status"] == "dMMR").to_numpy(),
        side=(donors.Sidedness == "RHS").to_numpy(),
    )


class Matrix:
    def __init__(self):
        self.genes = source("union_genes.txt").read_text().splitlines()
        self.shared = source("shared_genes.txt").read_text().splitlines()
        ptr = np.fromfile(source("csr_indptr.f64"))
        assert np.isfinite(ptr).all() and (ptr == np.floor(ptr)).all()
        self.p = ptr.astype(np.int64)
        self.i = np.memmap(source("csr_indices.i32"), "i", "r")
        self.v = np.memmap(source("csr_data.f64"), "d", "r")
        assert self.p[0] == 0 and len(self.v) == len(self.i) == self.p[-1] == 80700919

    def rows(self, names):
        j = [self.genes.index(g) for g in names]
        slices = [slice(self.p[k], self.p[k + 1]) for k in j]
        p = np.r_[0, np.cumsum([s.stop - s.start for s in slices])]
        assert p[-1] <= 16000000
        return (
            p,
            np.concatenate([self.i[s] for s in slices]),
            np.concatenate([self.v[s] for s in slices]),
        )


def cohort():
    with np.load(CACHE / "cohort.npz") as f:
        return dict(f)


def plan_for(a, width=2048, mode="matched", z=None, shift=0, lib=None):
    return spatial_plan(
        a["xy"] + shift,
        a["donor"],
        a["fov"],
        (None if mode == "between" else a["z"]) if z is None else z,
        a["lib"] if lib is None else lib,
        slide_ids=a["slide"],
        tile_width=width,
        mode=mode,
        min_cells=1 if mode == "between" else 3,
    )


def orbit_p(stat):
    v = np.abs(stat)
    ordered = np.sort(v, axis=0)
    return np.stack(
        [
            1 - np.searchsorted(row, x - 1e-13 * np.max(x), side="left") / len(row)
            for row, x in zip(ordered.T, v.T)
        ],
        axis=1,
    )


def assignments(panel):
    blocks = [np.flatnonzero(panel == h) for h in (0, 1)]
    labels = np.zeros((1200, 15), int)
    for j, (left, right) in enumerate(product(*(combinations(b, 3) for b in blocks))):
        labels[j, list(left + right)] = 1
    weights = np.zeros_like(labels, float)
    for b in blocks:
        weights[:, b] = (len(b) / 15) * np.where(labels[:, b], 1 / 3, -1 / (len(b) - 3))
    return labels, weights


def golden():
    a = cohort()
    csr = Matrix().rows(["RPS4Y1"])
    for w, counts in [
        (1024, (2369, 215, 96237)),
        (4096, (699, 235, 179696)),
        (2048, (1271, 226, 149834)),
    ]:
        p = plan_for(a, w)
        print(w, p.support)
        assert (
            tuple(p.support[k] for k in ("n_tiles", "n_fovs", "n_included")) == counts
        )
    result = spatial_de(csr, p)
    print(result)
    assert result["n_extreme"][0] == 16918 and result["n_assignments"][0] == 32768
    assert abs(result["effect"][0] - 0.04090787874367971) < 1e-10
    assert abs(result["se"][0] - 0.061730677074626296) < 1e-10
    b = plan_for(a, mode="between")
    labels, weights = assignments(a["panel"])
    y = spatial_effects(csr, b)
    stat = weights @ y.T
    exact = orbit_p(stat)
    native = donor_test(y, labels[0], a["panel"])
    assert abs(native["p_exact"][0] - exact[0, 0]) < 1e-12
    print("donor exact", (exact <= 0.05 + 1e-12).sum(), native)
    assert (exact <= 0.05 + 1e-12).sum() == 60
    signs = np.array(list(product([-1, 1], repeat=15)))
    v = signs @ result["donor_effect"].T
    hits = (orbit_p(v) <= 0.05 + 1e-12).sum()
    print("matched exact", hits)
    assert hits == 1638
    y = np.log2(1 + 1000 * a["rps"] / a["lib"])
    wy = p.weight * y
    mask = p.tile >= 0
    for ids in (np.arange(len(y)), p.tile, a["fov"], a["donor"]):
        unit = np.bincount(ids[mask], wy[mask])
        print(
            "score normal",
            len(np.unique(ids[mask])),
            (np.abs(v) > 1.95996398454 * np.linalg.norm(unit)).sum(),
        )
    print("RSS KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def synthetic(d=5, g=24):
    rng = np.random.default_rng(309)
    donor = np.repeat(np.arange(d), 12)
    f = np.repeat(np.arange(2 * d), 6)
    z = np.tile([1, 1, 1, 0, 0, 0], 2 * d)
    xy = np.column_stack((np.repeat(np.arange(2 * d) - 5, 6), np.zeros(12 * d)))
    lib = np.full(12 * d, 1000.0)
    y = rng.integers(0, 10, (g, len(z)))
    j, i = np.nonzero(y)
    return (
        (xy, donor, f, z, lib),
        (np.r_[0, np.cumsum(np.bincount(j))], i, y[j, i]),
        np.log2(1 + y),
    )


def test_nesting_exact_cr2_sign_and_batches():
    args, csr, y = synthetic()
    plan = spatial_plan(*args, slide_ids=args[1] // 2)
    assert plan.support["n_components"] == 3
    effects = np.diff(y.reshape(24, 5, 2, 2, 3).mean((2, 4)), axis=2)[:, :, 0] * -1
    result = spatial_de(csr, plan, n_threads=1)
    np.testing.assert_allclose(result["donor_effect"], effects, atol=1e-14)
    np.testing.assert_allclose(result["se"], effects.std(1, ddof=1) / np.sqrt(5))
    from quickmaffs._special import t_sf_two_sided

    np.testing.assert_allclose(
        result["p_model"],
        t_sf_two_sided(result["effect"] / result["se"], 4, use_native=False),
        atol=1e-12,
    )
    for threads in (2, 8, 16):
        new = spatial_de(csr, plan, n_threads=threads)
        for k in ("n_extreme", "donor_effect", "p_exact", "q_by"):
            assert np.array_equal(new[k], result[k])
    for test, v in [
        ("exact_signflip", effects),
        ("component", effects @ np.eye(3)[np.arange(5) // 2]),
    ]:
        r = spatial_de(csr, plan, inference=test)
        signs = np.array(list(product([-1, 1], repeat=v.shape[1])))
        expected = (np.abs(v @ signs.T) >= np.abs(v.sum(1))[:, None] - 1e-12).sum(1)
        np.testing.assert_array_equal(r["n_extreme"], expected)
    sign = spatial_de(csr, plan, inference="sign_test")
    for j, row in enumerate(effects):
        k = min((row > 1e-13).sum(), (row < -1e-13).sum())
        n = int((np.abs(row) > 1e-13).sum())
        assert sign["n_independent"][j] == n
        assert sign["p_exact"][j] == min(
            1, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n
        )
    partial = (csr[0][:3], csr[1][: csr[0][2]], csr[2][: csr[0][2]])
    np.testing.assert_array_equal(
        spatial_de(partial, plan)["effect"], result["effect"][:2]
    )


def test_between_and_interaction():
    args, csr, y = synthetic(8)
    b = spatial_plan(*args, mode="between")
    t = np.tile([0, 1, 0, 1], 2)
    blocks = np.repeat([8, 9], 4)
    r = spatial_de(csr, b, treatment=t, blocks=blocks)
    effects = y.reshape(24, 8, -1).mean(2)
    np.testing.assert_allclose(r["donor_effect"], effects)
    w = np.array(
        [
            np.where(np.isin(np.arange(8), a + c), 0.25, -0.25)
            for a in combinations(range(4), 2)
            for c in combinations(range(4, 8), 2)
        ]
    )
    obs = effects @ ((2 * t - 1) / 4)
    np.testing.assert_allclose(r["effect"], obs, atol=1e-14)
    expected = (np.abs(effects @ w.T) >= np.abs(obs)[:, None] - 1e-12).sum(1)
    np.testing.assert_array_equal(r["n_extreme"], expected)
    np.testing.assert_array_equal(r["n_assignments"], 36)
    m = spatial_plan(*args)
    interaction = spatial_de(csr, m, treatment=t)
    np.testing.assert_allclose(
        interaction["effect"], spatial_effects(csr, m) @ ((2 * t - 1) / 4)
    )
    assert not donor_test(effects, [1] + [0] * 7)["testable"].any()
    assert not donor_test(effects, np.zeros(8))["testable"].any()
    assert donor_test([[1, 2, np.nan, 3]], [1, 0, 1, 0])["p_exact"][0] == 1


def test_missing_singletons_negative_grid_and_invalid_csr():
    args, csr, _ = synthetic()
    xy, d, f, z, lib = args
    for k in (0, 4):
        broken = list(args)
        broken[k] = broken[k].copy()
        broken[k][0] = np.nan
        with pytest.raises(ValueError):
            spatial_plan(*broken)
    with pytest.raises(ValueError):
        spatial_plan(xy, d, f % 2, z, lib)
    with pytest.raises(ValueError):
        spatial_plan(xy, d, f, z, np.zeros(len(lib)))
    for sections in (np.arange(len(d)), f):
        p = spatial_plan(xy, d, sections, np.where(d > 0, -1, z), lib)
        r = spatial_de(csr, p)
        assert (r["p_exact"] == 1).all() and not r["testable"].any()
    xy[:3, 0] = -0.1
    xy[3:6, 0] = 0.1
    p = spatial_plan(xy, d, f, z, lib)
    assert p.support["n_active"] == 4 and np.all(p.weight[:12] == 0)
    for raw in [
        ([0.0, 1.1], [1], [2]),
        ([0, 2], [0, 0], [1, 2]),
        ([0, 1], [60], [1]),
        ([0, 1], [1], [np.nan]),
        ([0, 2], [1], [1]),
        ([0, 1], [0], [-1]),
        ([0, 1], [2**32], [0]),
        ([0, 3, 1], [0], [1]),
        ([0, 1], [1], []),
    ]:
        with pytest.raises(ValueError):
            spatial_de(raw, p)
    zero = spatial_de(([0, 0], [], []), p)
    assert zero["p_exact"][0] == 1 and zero["n_extreme"][0] == 16
    np.testing.assert_allclose(spatial_by([0.01, np.nan, 0.03]), [0.055, 1, 0.0825])


def test_large_cohort_reproducible_mc():
    args, csr, _ = synthetic(22, 2)
    plan = spatial_plan(*args, seed=42)
    for kw in ({}, {"treatment": np.arange(22) % 2}):
        a = spatial_de(csr, plan, n_threads=1, **kw)
        b = spatial_de(csr, plan, n_threads=2, **kw)
        assert np.array_equal(a["n_extreme"], b["n_extreme"])
        assert (a["p_exact"] > 0).all()
        if not kw:
            assert a["monte_carlo"] and (a["n_assignments"] == 10000).all()


def test_roundoff_zero_replication_and_plan_ownership():
    import copy

    args, _, _ = synthetic(15)
    plan = spatial_plan(*args)
    assert copy.copy(plan) is plan and copy.deepcopy(plan) is plan
    with pytest.raises(AttributeError):
        plan.donor_ids = plan.donor_ids[:1]
    csr = [np.array([0, 180]), np.arange(180), np.full(180, 3.0)]
    r = spatial_de(csr, plan)
    assert (r["donor_effect"] == 0).all() and r["p_exact"][0] == 1
    csr[2][0] += 1
    assert spatial_de(csr, plan)["p_min"][0] == 1
    assert not spatial_de(csr, plan, inference="sign_test")["testable"][0]
    y = [[1] * 6 + [np.nextafter(1.0, 2.0)] * 6]
    assert donor_test(y, [0] * 6 + [1] * 6)["n_extreme"][0] == 2


def panel_run(mode, repeats=1, threads=4):
    a, m = cohort(), Matrix()
    labels, weights = assignments(a["panel"])
    previous = None
    elapsed = []
    for k in range(repeats):
        t = perf_counter()
        p = plan_for(a, mode=mode)
        geometry = perf_counter() - t
        conv = compute = 0.0
        nnz = 0
        results = []
        for start in range(0, 864, 96):
            clock = perf_counter()
            csr = m.rows(m.shared[start : start + 96])
            nnz += csr[0][-1]
            conv += perf_counter() - clock
            clock = perf_counter()
            results.append(spatial_effects(csr, p, n_threads=threads))
            compute += perf_counter() - clock
            del csr
        clock = perf_counter()
        y = np.vstack(results)
        if mode == "between":
            res = donor_test(y, labels[0], a["panel"], adjust=None, n_threads=threads)
        else:
            res = spatial_infer(y, p, adjust=None, n_threads=threads)
        raw, hits = res["p_exact"], res["n_extreme"]
        infer = perf_counter() - clock
        clock = perf_counter()
        q = spatial_by(raw)
        by = perf_counter() - clock
        elapsed.append(perf_counter() - t)
        print(
            mode,
            k,
            nnz,
            "times",
            geometry,
            conv,
            compute,
            infer,
            by,
            "total",
            elapsed[-1],
            "BY",
            (q <= 0.05).sum(),
            "KiB",
            resource.getrusage(0).ru_maxrss,
        )
        if k == 0:
            np.savez(CACHE / (mode + ".npz"), y=y, raw=raw, hits=hits, q=q)
        else:
            assert np.array_equal(previous, hits)
        previous = hits
    if mode == "between":
        if repeats >= 6:
            assert np.median(elapsed[1:6]) < 30
        null = orbit_p(weights @ y.T)
        assert np.all((null <= 0.05 + 1e-12).sum(0) == 60)
        assert np.allclose(null[0], raw)
        print(
            "panel null",
            np.unique((null <= 0.05 + 1e-12).sum(0), return_counts=True),
            sum(np.any(spatial_by(row) <= 0.05) for row in null),
        )
        np.save(CACHE / "label_null.npy", null)
        idx = a["panel"] == 1
        for key in ["mmr", "side", "sex"]:
            arm = a[key][idx]
            r = donor_test(y[:, idx], arm)
            print(
                key,
                arm.sum(),
                r["n_assignments"][0],
                r["p_min"][0],
                r["p_exact"].min(),
                (r["q_by"] <= 0.05).sum(),
            )


def rotation_null():
    a, m = cohort(), Matrix()
    rng = np.random.default_rng(391)
    phase = rng.random(262) * 2 * np.pi
    f = a["fov"]
    x, y = [v - (np.bincount(f, v) / np.bincount(f))[f] for v in a["xy"].T]
    # The last 24 rotations complement the first 24. Rebuild both halves.
    csr = m.rows(["RPS4Y1"] + MARKERS)
    stats, support = [], []
    start = perf_counter()
    for j in range(48):
        theta = phase + 2 * np.pi * j / 48
        z = x * np.cos(theta)[f] + y * np.sin(theta)[f] >= 0
        p = plan_for(a, z=z)
        assert p.support["n_active"] == 15
        stats.append(spatial_effects(csr, p).mean(1))
        support.append(p.support["n_included"])
    assert np.allclose(np.array(stats[:24]), -np.array(stats[24:]))
    pv = orbit_p(np.array(stats))
    orientation = rng.integers(48)
    print(
        "rotation",
        min(support),
        max(support),
        (pv <= 0.05).sum(0),
        orientation,
        pv[orientation],
        sum((spatial_by(v) <= 0.05).any() for v in pv),
        perf_counter() - start,
        resource.getrusage(0).ru_maxrss,
    )
    assert ((pv <= 0.05).mean(0) <= 0.05).all()


def group_sum(ids, values):
    return np.array([np.bincount(ids, v) for v in values])


def dense_controls(a):
    ptr, i, v = Matrix().rows(["RPS4Y1"] + MARKERS)
    y = np.zeros((7, 602266))
    for j in range(7):
        sl = slice(ptr[j], ptr[j + 1])
        y[j, i[sl]] = np.log2(1 + 1000 * v[sl] / a["lib"][i[sl]])
    return y


def block_null():
    a = cohort()
    rng = np.random.default_rng(451)
    y = dense_controls(a)
    d, f = a["donor"], a["fov"]
    signs = np.array(list(product([-1, 1], repeat=15)))
    start = perf_counter()
    for width in (512, 1024, 2048, 4096):
        xy = np.floor(a["xy"] / width).astype(int)
        # A frozen random block colouring, then independent complements
        # per donor. Both colours must occur in an eligible FOV.
        _, block = np.unique(np.column_stack((f, xy)), axis=0, return_inverse=True)
        z = rng.integers(0, 2, block.max() + 1)[block.reshape(-1)]
        # One synthetic tile per FOV to retain whole-block allocations.
        p = spatial_plan(np.zeros_like(xy), d, f, z, a["lib"])
        assert p.support["n_active"] == 15
        wy = p.weight * y
        donor = group_sum(d, wy)
        v = signs @ donor.T
        pv = orbit_p(v)
        counts = []
        for ids in (np.arange(len(f)), block, f, d):
            unit = group_sum(ids, wy)
            counts.append(
                (np.abs(v) > 1.95996398454 * np.linalg.norm(unit, axis=1)).sum(0)
            )
        print(
            "blocks",
            width,
            block.max() + 1,
            p.support["n_included"],
            p.support["n_fovs"],
            "RPS",
            [int(c[0]) for c in counts],
            "exact",
            (pv <= 0.05).sum(0),
            "any BY",
            sum((spatial_by(r) <= 0.05).any() for r in pv),
        )
        assert ((pv <= 0.05).mean(0) <= 0.05).all()
    print("block time", perf_counter() - start, resource.getrusage(0).ru_maxrss)


def biology():
    a, m = cohort(), Matrix()
    csr = m.rows(MARKERS + ["RPS4Y1"])
    d, f, z = a["donor"], a["fov"], a["z"]
    print("zero common library", (a["common"] == 0).sum())
    keep = a["common"] > 0
    cases = {
        "broad": {"mode": "broad"},
        "1024": {"width": 1024},
        "4096": {"width": 4096},
        "shift": {"shift": 1024},
        "high": {"z": np.where(a["high"], z, -1)},
        "epi": {"z": np.where(a["epi"], z, -1)},
        "common": {"lib": np.where(keep, a["common"], 1), "z": np.where(keep, z, -1)},
        "matched": {},
    }
    direction = np.array([1, 1, 1, -1, -1, -1])
    for case, kw in cases.items():
        p = plan_for(a, **kw)
        r = spatial_de(csr, p)
        v = r["donor_effect"][:6]
        support = (v * direction[:, None] > 0).sum(1)
        print(
            case,
            p.support["n_included"],
            p.support["n_fovs"],
            p.support["n_active"],
            r["effect"][:6].round(6),
            support,
        )
        if case in ("broad", "matched"):
            saved = np.load(CACHE / (case + ".npz"))
            idx = [m.shared.index(g) for g in MARKERS]
            assert np.array_equal(saved["y"][idx], v)
            print("panel q", saved["q"][idx], "p", r["p_exact"][:6])
            assert (np.sign(r["effect"][:6]) == direction).all()
    assert (support >= 12).sum() >= 5
    for panel in (0, 1):
        sub = v[:, a["panel"] == panel]
        print("panel", panel, sub.mean(1), (sub * direction[:, None] > 0).sum(1))
    loo = (v.sum(1)[:, None] - v) / 14
    print("LOO", loo.min(1), loo.max(1))
    ix = list(a["names"]).index("Donor67")
    print(
        "Donor67",
        p.fovs[ix],
        np.count_nonzero((d == ix) & (p.weight != 0)),
        r["donor_effect"][:, ix],
        ((r["donor_effect"].sum(1) - r["donor_effect"][:, ix]) / 14),
    )
    print("components", spatial_de(csr, p, inference="component")["p_exact"])
    print("sign", spatial_de(csr, p, inference="sign_test")["p_exact"])
    print("RPS", repr(float(r["effect"][-1])), repr(float(r["se"][-1])))
    y = dense_controls(a)
    print("pooled", y[:, z == 1].mean(1) - y[:, z == 0].mean(1))
    for label in (1, 0):
        k = z == label
        total = group_sum(d[k], y[:, k])
        print("paired means", label, (total / np.bincount(d[k])).mean(1))
    wy = p.weight * y
    # RPS naive variance from unbiased within-tile, within-arm variances.
    mask = p.tile >= 0
    group = p.tile[mask] * 2 + z[mask]
    cnt = np.bincount(group)
    res = y[0, mask] - (np.bincount(group, y[0, mask]) / cnt)[group]
    norm = np.sqrt(np.sum((res * p.weight[mask]) ** 2 * (cnt / (cnt - 1))[group]))
    signs = np.array(list(product([-1, 1], repeat=15)))
    obs = signs @ r["donor_effect"][-1]
    print("cell Welch", norm, (np.abs(obs) > 1.95996398454 * norm).sum())
    # Separable Bartlett spatial HAC on tile scores, truncated at 2 widths.
    _, first = np.unique(p.tile[mask], return_index=True)
    xy = np.floor(a["xy"][mask][first] / 2048)
    field = f[mask][first]
    scores = np.bincount(p.tile[mask], wy[0, mask])
    var = 0.0
    for h in np.unique(field):
        loc = xy[field == h]
        kernel = np.maximum(1 - np.abs(loc[:, None] - loc[None, :]) / 2, 0).prod(2)
        var += scores[field == h] @ kernel @ scores[field == h]
    print("HAC", np.sqrt(var), (np.abs(obs) > 1.95996398454 * np.sqrt(var)).sum())
    from quickmaffs.fm_cr2 import _bell_mccaffrey_cr2_linear

    op, _, ops, df, _, _ = _bell_mccaffrey_cr2_linear(
        np.ones((15, 1)), np.ones(15), np.arange(15), 15, 0
    )
    residual = v - (v @ op)[:, None]
    se = np.sqrt(sum((residual[:, i] @ A @ b) ** 2 for i, b, A in ops))
    print("CR2", df, np.max(np.abs(se - r["se"][:6])))
    from quickmaffs.glmm_eb import run_glmm_reml_eb

    _, first = np.unique(f[mask], return_index=True)
    fd = d[mask][first]
    within = group_sum(f, wy)[:, np.unique(f[mask])] * p.fovs[fd]
    model = run_glmm_reml_eb(within, np.ones((len(fd), 1)), np.ones(1), fd)
    print("KR", model["status"], model["delta"], model["se"], model["p_bh"])
    print("biology KiB", resource.getrusage(0).ru_maxrss)


def sanitizers():
    """Independent C driver, compiled from stdin to an ignored test artefact."""
    import os
    import subprocess

    driver = r"""
#include "qm_spatial.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <omp.h>
int main(void) {
    enum {G=32,D=8,F=16,N=97};
    double x[N],y[N],lib[N],v[G*N],out[7][G],z[G*D];
    int32_t d[N],f[N],slide[N],i[G*N],active[G],status[G];
    int32_t arm[D]={0,1,0,1,1,0,1,0},blocks[D]={0,0,0,0,1,1,1,1};
    int8_t niche[N];
    int64_t ptr[G+1];
    uint64_t hit[G],den[G];
    for(int k=0;k<N;k++){
        d[k]=k==96?7:k/12; f[k]=k/6; slide[k]=d[k]/2;
        x[k]=(k/6-8)*100.0; y[k]=2*x[k]; lib[k]=1000; niche[k]=k%2;
    }
    for(int g=0;g<=G;g++) ptr[g]=g*N;
    for(int j=0;j<G*N;j++){i[j]=j%N;v[j]=(j*17)%31;}
    qm_spatial_cells a={x,y,lib,d,f,niche};
    qm_spatial_config c={1,D,F+1,3,2,4,0,N,2048,75};
    qm_gene_csr csr={G,G*N,ptr,i,v};
    qm_spatial_result r={out[0],out[1],out[2],out[3],out[4],z,out[5],active,status,hit,den};
    qm_spatial_plan *p=NULL;
    qm_spatial_support s;
    for(int mode=0;mode<=2;mode++){
        assert(!qm_spatial_plan_create_ex(&c,&a,mode,slide,&p));
        assert(!qm_spatial_diagnostics(p,&s));
        if(mode==QM_SPATIAL_MATCHED){
            assert(s.n_active==8 && s.n_components==4 && s.n_included==96 && s.n_fovs==16);
            assert(!qm_spatial_fit(p,&csr,&r) && den[0]==256);
            assert(!qm_spatial_fit_ex(p,&csr,QM_SPATIAL_DONOR_SLIDE_COMPONENT,4,&r) && den[0]==16);
            assert(!qm_spatial_fit_ex(p,&csr,QM_SPATIAL_SIGN_TEST,4,&r));
        }
        assert(!qm_spatial_accumulate(p,&csr,4,z));
        assert(!qm_spatial_donor_test(z,G,D,arm,blocks,&r) && den[0]==36);
        assert(!qm_spatial_by(r.p_exact,G,out[6]));
        double design[2*D], contrast[2]={0,1};
        for(int j=0;j<D;j++){design[j*2]=1;design[j*2+1]=arm[j];}
        assert(!qm_spatial_model(z,G,D,design,2,contrast,&r) && !status[0]);
        assert(!qm_spatial_donor_test_ex(z,G,D,arm,blocks,2,42,&r) && den[0]==36);
        v[0]=NAN;assert(qm_spatial_accumulate(p,&csr,4,z));v[0]=0;
        i[0]=-1;assert(qm_spatial_accumulate(p,&csr,4,z));i[0]=0;
        ptr[1]=-1;assert(qm_spatial_accumulate(p,&csr,4,z));ptr[1]=N;
        qm_spatial_plan_free(p);
    }
    for(int k=12;k<N;k++) niche[k]=-1;
    assert(!qm_spatial_plan_create(&c,&a,&p));
    assert(!qm_spatial_fit(p,&csr,&r) && status[0] && r.p_exact[0]==1);
    qm_spatial_plan_free(p);
    x[0]=NAN;assert(qm_spatial_plan_create(&c,&a,&p));x[0]=0;
    lib[0]=0;assert(qm_spatial_plan_create(&c,&a,&p));lib[0]=1;
    x[0]=1e300;assert(qm_spatial_plan_create(&c,&a,&p));x[0]=0;
    f[0]=2;assert(qm_spatial_plan_create(&c,&a,&p));
    printf("C driver passed, OpenMP max %d\n",omp_get_max_threads());
    return 0;
}
"""
    binary = CACHE / "pillar2_sanitized"
    subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-no-pie",
            "-fopenmp",
            "-Inative",
            "native/quickmaffs_spatial.c",
            "-x",
            "c",
            "-",
            "-lm",
            "-o",
            str(binary),
        ],
        input=driver,
        text=True,
        check=True,
    )
    subprocess.run(
        [str(binary)],
        check=True,
        env=dict(
            os.environ,
            ASAN_OPTIONS="halt_on_error=1:detect_leaks=1",
            UBSAN_OPTIONS="halt_on_error=1",
        ),
    )


def million():
    # Synthetic 1M cells, 864 features, fixed 10% density. Contiguous donors,
    # 25 FOVs per donor. Repeat a 48-row batch 18 times to measure throughput.
    j = np.arange(1_000_000, dtype=np.int32)
    xy = np.column_stack((j // 4 % 100, j // 400 % 25)) * 100
    start = perf_counter()
    p = spatial_plan(xy, j // 50000, j // 2000, j % 2, np.full(len(j), 1000.0))
    clock = perf_counter()
    size = 100000
    i = np.concatenate(
        [np.arange(k % 10, 1_000_000, 10, dtype=np.int32) for k in range(48)]
    )
    csr = (np.arange(49) * size, i, (i % 7 + 1).astype(float))
    begin = perf_counter()
    for _ in range(18):
        result = spatial_effects(csr, p)
        assert np.isfinite(result).all()
    elapsed = perf_counter() - begin
    print(
        "million",
        p.support,
        clock - start,
        begin - clock,
        elapsed,
        864 * size / elapsed,
        resource.getrusage(0).ru_maxrss,
    )


def upper95(k, n):
    from quickmaffs._special import betainc_reg

    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(40):
        x = (lo + hi) / 2
        if betainc_reg(k + 1, n - k, x, use_native=False) < 0.95:
            lo = x
        else:
            hi = x
    return hi


def simulated_p(y, signs):
    """Independent sign-rank reference. Stop counting only once p exceeds .05."""
    cutoff = np.abs(y.sum(1)) - 1e-12 * np.abs(y).sum(1)
    hits = np.zeros(len(y), int)
    for k in range(0, len(signs), 512):
        idx = np.flatnonzero(hits <= 0.05 * len(signs))
        if not len(idx):
            break
        for j in range(0, len(idx), 1024):
            rows = idx[j : j + 1024]
            stats = y[rows] @ signs[k : k + 512].T
            hits[rows] += (np.abs(stats) >= cutoff[rows, None]).sum(1)
    return np.where(hits <= 0.05 * len(signs), hits / len(signs), 1.0)


def sim_grid():
    """Simulate the push-forward of a random Fourier field through the frozen plan.

    Changing the two intercept ICCs changes only the annihilated subspace.
    Residuals here are donor-level projected innovations, not raw cell counts.
    """
    start = perf_counter()
    a = cohort()
    p = plan_for(a)
    mask = p.weight != 0
    w, d, f = p.weight[mask], a["donor"][mask], a["fov"][mask]
    xy = a["xy"][mask] / 2048
    rng = np.random.default_rng(92201)
    white = np.bincount(d, w * w)
    fd = d[np.unique(f, return_index=True)[1]]
    # Covariance of two Fourier coefficients per frequency (sin/cos).
    # Independent Gaussian coefficients per field, 16 frequencies.
    freq = rng.normal(size=(16, 2))
    field_var = [white]
    for radius in (0.5, 1, 2, 4, 8):
        phase = xy @ freq.T / radius
        projection = (
            np.array(
                [
                    np.bincount(f, w * v, minlength=262)[np.unique(f)]
                    for trig in (np.sin, np.cos)
                    for v in trig(phase).T
                ]
            )
            / 4
        )
        var = np.bincount(fd, (projection**2).sum(0))
        field_var.append(var)
        draws = rng.normal(size=(10000, len(projection)))
        pair = np.array([[0.0, 0.0], [1.0, 0.0]]) @ freq.T / radius
        basis = np.column_stack([np.sin(pair), np.cos(pair)]) / 4
        print(
            "field",
            radius,
            "predicted",
            basis[0] @ basis[1],
            "sample",
            np.corrcoef(draws @ basis.T, rowvar=False)[0, 1],
        )
    # Test cancellation directly for each target variance fraction. The
    # remaining covariance (field plus residual) is kept at unit variance.
    worst = 0.0
    for icc, ficc in product([0, 0.001, 0.01, 0.1], [0, 0.01, 0.1]):
        base = 1 / (1 - icc - ficc)
        offsets = (
            np.sqrt(icc * base) * rng.normal(size=15)[d]
            + np.sqrt(ficc * base) * rng.normal(size=262)[f]
        )
        worst = max(worst, np.max(np.abs(np.bincount(d, w * offsets))))
    print("intercept cancellation", worst)
    assert worst < 1e-12
    rows = []
    for D in (6, 10, 15, 30):
        # Random orientation generators and the observation for D>20.
        if D > 20:
            signs = rng.choice([-1.0, 1.0], (10000, D))
            signs[0] = 1
        else:
            signs = np.ones((2 ** (D - 1), D))
            signs[:, 1:] = np.array(list(product([-1, 1], repeat=D - 1)))
        rng.shuffle(signs)
        for j, slope, kind in product(range(6), (0, 0.1, 0.5), range(4)):
            n = 16000 if kind < 2 else 2000
            shape = (n, D)
            noise = [
                lambda shape=shape: rng.normal(size=shape),
                lambda shape=shape: rng.standard_t(3, size=shape) / np.sqrt(3),
                lambda shape=shape: rng.exponential(size=shape) - 1,
                lambda shape=shape: (
                    (rng.negative_binomial(0.1, 0.5, size=shape) - 0.1) / np.sqrt(0.2)
                ),
            ][kind]()
            # Two independent copies of donor geometries for D=30.
            indices = np.arange(D) % 15
            y = noise * np.sqrt(0.75 * white[indices])
            y += rng.normal(size=shape) * np.sqrt(
                0.25 * field_var[j][indices] + slope**2
            )
            pv = simulated_p(y, signs)
            # Families of four independent genes. Spike the last feature in
            # the mixed suite so every donor has a strictly positive response.
            family = pv.reshape(-1, 4)
            crit = 0.05 * np.arange(1, 5) / (4 * (1 + 1 / 2 + 1 / 3 + 1 / 4))
            complete = (np.sort(family, axis=1) <= crit).any(1)
            mixed = family.copy()
            alt = y[3::4] + (1 + np.max(np.abs(y[3::4]), axis=1))[:, None]
            mixed[:, 3] = simulated_p(alt, signs)
            k = np.max(np.where(np.sort(mixed, axis=1) <= crit, np.arange(1, 5), 0), 1)
            false = (mixed[:, :3] <= np.r_[0, crit][k, None]).sum(1)
            rows.append(
                [
                    D,
                    j,
                    slope,
                    kind,
                    n,
                    (pv <= 0.05).sum(),
                    complete.sum(),
                    (false > 0).sum(),
                    np.mean(false / np.maximum(k, 1)),
                ]
            )
            if kind == 3:
                print("grid", D, j, slope, round(perf_counter() - start, 2))
        np.save(CACHE / "grid.npy", np.array(rows))
    summarise_grid()
    print("sim KiB", resource.getrusage(0).ru_maxrss)


def summarise_grid():
    rows = np.load(CACHE / "grid.npy")
    for kind in range(4):
        part = rows[rows[:, 3] == kind]
        print("regimes", kind, len(part), "max FDP", part[:, 8].max())
        for col in (5, 6, 7):
            r = part[part[:, col].argmax()]
            n = int(r[4]) // (1 if col == 5 else 4)
            upper = upper95(int(r[col]), n)
            print("maximum", col, r[:3], int(r[col]), n, upper)
            if kind < 2:
                assert len(part) == 72 and upper <= 0.06


def label_baselines():
    a = cohort()
    d, f = a["donor"], a["fov"]
    y = np.log2(1 + 1000 * a["rps"] / a["lib"])
    labels, _ = assignments(a["panel"])
    fy = np.bincount(f, y) / np.bincount(f)
    fd = d[np.unique(f, return_index=True)[1]]
    dy = np.bincount(fd, fy) / np.bincount(fd)
    for values, group in [(y, d), (fy, fd), (dy, np.arange(15))]:
        obs, var = np.zeros((2, len(labels)))
        sums = np.stack(
            [
                np.bincount(group),
                np.bincount(group, values),
                np.bincount(group, values**2),
            ]
        )
        for h in [0, 1]:
            panel = a["panel"] == h
            w = panel.mean()
            for arm in [0, 1]:
                n, s, ss = sums @ ((labels == arm) & panel).T
                obs += w * (2 * arm - 1) * s / n
                var += w * w * (ss - s * s / n) / (n * (n - 1))
        print("normal", len(group), (np.abs(obs) > 1.95996398454 * np.sqrt(var)).sum())
    # Conventional donor pseudobulk from counts and summed exposures.
    pb = np.log2(1 + 1000 * np.bincount(d, a["rps"]) / np.bincount(d, a["lib"]))
    z = a["z"]
    by_arm = []
    for arm in [0, 1]:
        idx = z == arm
        by_arm.append(
            np.log2(
                1
                + 1000
                * np.bincount(d[idx], a["rps"][idx])
                / np.bincount(d[idx], a["lib"][idx])
            )
        )
    paired = by_arm[1] - by_arm[0]
    signs = np.array(list(product([-1, 1], repeat=15)))
    print(
        "pseudobulk label",
        donor_test(pb[None], labels[0], a["panel"])["p_exact"],
        "paired",
        paired.mean(),
        (np.abs(signs @ paired) >= abs(paired.sum()) - 1e-13).mean(),
    )


def thread_checks():
    a, m = cohort(), Matrix()
    p = plan_for(a)
    saved = np.load(CACHE / "matched.npz")
    for threads in (1, 2, 8, 16):
        start = perf_counter()
        for j in range(0, 864, 96):
            csr = m.rows(m.shared[j : j + 96])
            r = spatial_de(csr, p, n_threads=threads, adjust=None)
            assert np.array_equal(r["n_extreme"], saved["hits"][j : j + 96])
            assert np.array_equal(r["donor_effect"], saved["y"][j : j + 96])
            del csr
        print(
            "identical 864",
            threads,
            perf_counter() - start,
            resource.getrusage(0).ru_maxrss,
        )


def test_secondary_model_matches_dense_cr2():
    from quickmaffs.spatial_reml import donor_model

    rng = np.random.default_rng(39)
    x = np.column_stack((np.ones(15), np.arange(15) % 2, rng.normal(size=15)))
    y = rng.normal(size=(12, 15))
    c = np.array([0, 1, 0.3])
    r = donor_model(y, x, c)
    op = np.linalg.pinv(x)
    a = c @ op
    resid = np.eye(15) - x @ op
    u = a / np.sqrt(resid.diagonal())
    q = u[:, None] * resid * u
    np.testing.assert_allclose(r["se"], np.linalg.norm(y @ resid * u, axis=1))
    np.testing.assert_allclose(r["effect"], y @ a)
    np.testing.assert_allclose(r["df"], np.trace(q) ** 2 / (q * q).sum())
    assert not donor_model(y, x[:, [0, 0]], [0, 1])["testable"].any()
    x[:, 2] = np.arange(15) == 1
    assert not donor_model(y, x, c)["testable"].any()


def sensitivity_panel():
    """Recompute whole-family discoveries and check the native assignment orbit."""
    m, a = Matrix(), cohort()
    match = plan_for(a)
    keep = a["common"] > 0
    common = plan_for(
        a, z=np.where(keep, a["z"], -1), lib=np.where(keep, a["common"], 1)
    )
    p1, p2, sizes = [], [], []
    for j in range(0, 864, 96):
        csr = m.rows(m.shared[j : j + 96])
        sizes.append(len(csr[1]))
        p1.extend(spatial_de(csr, match, inference="component", adjust=None)["p_exact"])
        p2.extend(spatial_de(csr, common, adjust=None)["p_exact"])
        del csr
    primary = np.load(CACHE / "matched.npz")["q"] <= 0.05
    alt = spatial_by(p2) <= 0.05
    print(
        "component BY",
        (spatial_by(p1) <= 0.05).sum(),
        "common BY",
        alt.sum(),
        "both",
        (primary & alt).sum(),
        "max batch",
        max(sizes),
    )
    labels, _ = assignments(a["panel"])
    panel = a["panel"]
    donors = np.load(CACHE / "between.npz")["y"][m.shared.index("RPS4Y1")]
    # Rearrange only within panels so the first treatment vector represents
    # each of the 1200 assignments once. Refit the entire orbit in C.
    reference = np.argsort(2 * panel + labels[0])
    pseudo = np.empty((1200, 15))
    pseudo[:, reference] = donors[np.argsort(2 * panel + labels, axis=1)]
    test = donor_test(pseudo, labels[0], panel)
    null = np.load(CACHE / "label_null.npy")[:, m.shared.index("RPS4Y1")]
    np.testing.assert_allclose(test["p_exact"], null, atol=1e-14)
    print("C exhaustive label", (test["p_exact"] <= 0.05).sum())
    matched = np.load(CACHE / "matched.npz")["y"]
    hits = np.load(CACHE / "matched.npz")["hits"]
    signs = np.array(list(product([-1, 1], repeat=15)))
    for j in range(0, 864, 48):
        unit = matched[j : j + 48]
        ref = (np.abs(signs @ unit.T) >= np.abs(unit.sum(1)) - 1e-13).sum(0)
        np.testing.assert_array_equal(hits[j : j + 48], ref)
    print("all sign counts agree", resource.getrusage(0).ru_maxrss)


def probe_qc():
    from types import SimpleNamespace

    import pandas as pd

    from quickmaffs.plugins.spatial import audit_spatial_negative_controls

    a, m = cohort(), Matrix()
    names = [s for s in m.genes if s.startswith("Neg")]
    assert not set(names).intersection(m.shared)
    meta = pd.read_csv(WORK / "meta_aligned.csv", usecols=["Area", "Mean.PanCK"])
    for key in ("slide", "fov"):
        rank = (
            meta.assign(group=a[key], epi=a["epi"])
            .groupby("group")[["epi", "Mean.PanCK"]]
            .corr(method="spearman")
            .iloc[::2, 1]
        )
        print("PanCK nonpositive", key, len(rank), (rank <= 0).sum(), rank.isna().sum())
    mask = a["z"] >= 0
    ptr, i, v = m.rows(names)
    idx = mask[i]
    p = np.r_[0, np.cumsum(np.add.reduceat(idx.astype(int), ptr[:-1]))]
    counts = SimpleNamespace(
        indptr=p, indices=(np.cumsum(mask) - 1)[i[idx]], data=v[idx]
    )
    audit = audit_spatial_negative_controls(
        counts,
        names,
        np.ones(len(names), bool),
        a["z"][mask] == 1,
        a["donor"][mask],
        meta.Area.to_numpy()[mask],
        total_counts_per_cell=a["lib"][mask],
    )
    for key in ("flagged_features", "flagged_global_spikes"):
        print(
            "probes",
            len(names),
            key,
            len(audit[key]),
            [v["feature"] for v in audit[key]],
        )


def test_monte_carlo_numerator_and_sign_tail():
    args, csr, _ = synthetic(30, 3)
    p = spatial_plan(*args, seed=75)
    r = spatial_de(csr, p)
    # Independently regenerate the first 9999 SplitMix64 words and compare
    # direct dot products with the C loop and its plus-one correction.
    words = np.arange(1, 10000, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15) + 75
    words = (words ^ (words >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    words = (words ^ (words >> 27)) * np.uint64(0x94D049BB133111EB)
    words ^= words >> 31
    signs = np.ones((9999, 30))
    signs[:, 1:] -= 2.0 * ((words[:, None] >> np.arange(29, dtype=np.uint64)) & 1)
    vals = r["donor_effect"]
    hits = 1 + (np.abs(signs @ vals.T) >= np.abs(vals.sum(1)) - 1e-12).sum(0)
    np.testing.assert_array_equal(hits, r["n_extreme"])
    assert np.all(r["p_exact"] == hits / 10000)
    label = donor_test(vals, np.arange(30) % 2)
    assert label["monte_carlo"] and np.all(label["n_assignments"] == 10000)
    args, _, _ = synthetic(70, 1)
    z = args[3]
    idx = np.flatnonzero(z)
    result = spatial_de(
        ([0, len(idx)], idx, np.ones(len(idx))),
        spatial_plan(*args),
        inference="sign_test",
    )
    assert result["p_exact"][0] == pytest.approx(2.0**-69, abs=0, rel=1e-12)


def benchmark():
    """Opt-in benchmark on the local cohort. Does not run in ordinary pytest."""
    CACHE.mkdir(exist_ok=True)
    audit_cohort()
    golden()
    panel_run("between", 6)
    panel_run("matched")
    panel_run("broad")
    label_baselines()
    biology()
    probe_qc()
    sensitivity_panel()
    block_null()
    rotation_null()
    thread_checks()
    million()
    sim_grid()
    cell_noise_stress()
    assert resource.getrusage(0).ru_maxrss * 1024 < 2_000_000_000


def cell_noise_stress():
    """Independent asymmetric cell shocks on frozen real tissue support."""
    a = cohort()
    p = plan_for(a)
    keep = p.weight != 0
    w, d = p.weight[keep], a["donor"][keep]
    rng = np.random.default_rng(6039)
    for kind in ("centred exponential", "negative binomial"):
        projected = []
        t = perf_counter()
        for _ in range(125):
            if kind == "centred exponential":
                noise = rng.exponential(size=(16, len(w))) - 1
            else:
                counts = rng.negative_binomial(0.1, 0.5, size=(16, len(w)))
                noise = np.log2(1 + counts)
            projected.extend(np.bincount(d, w * row) for row in noise)
        res = spatial_infer(projected, p, adjust=None)
        print(
            "Cell-level",
            kind,
            (res["p_exact"] <= 0.05).sum(),
            len(projected),
            perf_counter() - t,
            resource.getrusage(0).ru_maxrss,
        )


def test_inference_from_summaries():
    args, csr, _ = synthetic()
    p = spatial_plan(*args, slide_ids=args[1] // 2)
    y = spatial_effects(csr, p)
    for test in ("component", "sign_test", "exact_signflip"):
        a = spatial_de(csr, p, inference=test)
        b = spatial_infer(y, p, inference=test)
        for key in ("p_exact", "p_model", "n_extreme", "se", "donor_effect"):
            np.testing.assert_array_equal(a[key], b[key])
    y[1, 0] = np.nan
    assert not spatial_infer(y, p)["testable"][1]
    with pytest.raises(ValueError):
        spatial_infer(y[:, :-1], p)
