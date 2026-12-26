"""Track 21C unit tests and opt-in, read-only cohort and simulation replays."""

import gzip
import os
import resource
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from quickmaffs import spatial_reml as sp
from quickmaffs import thinning as th


def test_radial_frames_and_edges():
    x = [0, 14, 15, 59, 60, 250, 251, 0]
    xy = np.column_stack([x, np.zeros(len(x))])
    d, z = sp.radial_niche(xy * 8, [1] + [0] * 7, [1] * 7 + [0], um_per_unit=0.125)
    np.testing.assert_equal(d, x[:-1] + [np.inf])
    np.testing.assert_equal(z, [-1, -1, 1, 1, 0, 0, -1, -1])
    with pytest.raises(ValueError):
        sp.radial_niche(xy, [2] * 8, [1] * 8)


def test_radial_brute_force():
    rng = np.random.default_rng(123)
    xy = rng.integers(-400, 400, (500, 2))
    frame = rng.integers(0, 8, len(xy))
    anchor = rng.random(len(xy)) < 0.25
    d, _ = sp.radial_niche(xy, anchor, frame)
    for i, point in enumerate(xy):
        delta = xy[anchor & (frame == frame[i])] - point
        assert d[i] == pytest.approx(np.min(np.linalg.norm(delta, axis=1)))


# Cohort replay. Read raw sources in bounded batches and carry only Fold B
# nonzeros in candidate cells into the final gene-major CSR.
ROOT = Path(os.environ.get("QUICKMAFFS_OPEN_VALIDATION_DIR") or "__unset_open_validation_dir__")
MYELOID = ["CD14", "CD68", "CD163"]
EPITHELIAL = ["EPCAM", "KRT8", "KRT18", "KRT19"]
SCALE = 0.120280945


def _otsu(values):
    w, edges = np.histogram(np.log1p(values), bins=256)
    mass = w.cumsum()[:-1] / w.sum()
    moment = (w * np.arange(len(w))).cumsum() / w.sum()
    score = (moment[:-1] - moment[-1] * mass) ** 2 / np.maximum(
        mass * (1 - mass), 1e-16
    )
    return np.log1p(values) >= edges[score.argmax() + 1]


def _cores(path):
    import pandas as pd

    df = pd.read_csv(path)
    xy = df[["X_mm", "Y_mm"]].to_numpy()
    core = np.full(len(xy), -1)
    for i in range(len(xy)):
        if core[i] >= 0:
            continue
        queue = [i]
        core[i] = i
        while queue:
            distances = np.linalg.norm(xy - xy[queue.pop()], axis=1)
            add = np.flatnonzero((core < 0) & (distances < 0.65))
            core[add] = i
            queue.extend(add)
    assert df.FOV.is_unique
    return dict(zip(df.FOV, core))


def _cosmx_meta(path, cols):
    import pandas as pd

    return pd.read_csv(
        path,
        dtype={"Slide": str},
        usecols=[
            "CenterX_global_px",
            "CenterY_global_px",
            "fov",
            "Mean.PanCK",
            "nCount_RNA",
            *cols,
        ],
    )


def _geometry(meta, donor, slide, valid, stringent=False, compartment=False):
    import pandas as pd

    xy = meta[["CenterX_global_px", "CenterY_global_px"]].to_numpy()
    frame = pd.factorize(pd.MultiIndex.from_arrays([donor, slide]))[0]
    positive = np.zeros(len(meta), bool)
    for k in np.unique(frame):
        use = (frame == k) & valid
        if use.any():
            panck = meta["Mean.PanCK"].to_numpy()[use]
            positive[use] = panck >= np.quantile(panck, .95) if stringent else _otsu(panck)
    if compartment:
        z = positive.astype(np.int8)
    else:
        d, z = sp.radial_niche(xy, positive, frame, um_per_unit=SCALE)
        assert np.all(d[z >= 0] >= 15)
    z[~valid] = -1
    return (
        xy,
        np.asarray(donor),
        np.asarray(slide),
        meta.fov.to_numpy(),
        z,
        meta.nCount_RNA.to_numpy(),
    )


def _discover(compartment, *, boundary="otsu"):
    base = ROOT / "cosmx_crc_gse303070"
    meta = _cosmx_meta(
        base / "GSE303070_All_cells_metadata.csv.gz",
        ["Donor", "Slide", "Barcode", "MMR status", "Sample_type"],
    )
    keys = (base / "gse303070_cell_barcodes.txt").read_text().splitlines()
    meta = meta.set_index("Barcode")
    assert meta.index.is_unique
    meta = meta.loc[keys]
    assert meta.index.is_unique and (meta.Sample_type == "T").all()
    genes = (base / "gse303070_union_genes.txt").read_text().splitlines()
    shared = set((base / "gse303070_shared_genes.txt").read_text().splitlines())
    assert set(genes) >= shared and len(set(genes)) == len(genes)
    n = len(meta)
    shape = np.fromfile(base / "gse303070_csr_shape.bin", np.int32)
    np.testing.assert_equal(shape, [len(genes), n])
    geo = _geometry(meta, meta.Donor, meta.Slide, np.ones(n, bool), compartment=compartment)
    mmr = meta.groupby("Donor")["MMR status"]
    assert (mmr.nunique() == 1).all() and set(mmr.first()) == {"pMMR", "dMMR"}
    treatment = (mmr.first() == "dMMR").astype(int).to_numpy()
    panel = meta.Slide.isin(["10501A", "120131", "148191A", "3461G"]).to_numpy()
    del meta, keys
    ptr = np.fromfile(base / "gse303070_csr_indptr.f64", "d").astype(np.int64)
    total = np.zeros(n)
    with (
        open(base / "gse303070_csr_indices.i32", "rb") as fi,
        open(base / "gse303070_csr_data.f64", "rb") as fv,
    ):

        def row(g):
            size = ptr[g + 1] - ptr[g]
            fi.seek(int(ptr[g]) * 4)
            fv.seek(int(ptr[g]) * 8)
            cells, y = np.fromfile(fi, "i", size), np.fromfile(fv, "d", size)
            assert len(cells) == size == len(y) and (np.diff(cells) > 0).all()
            folds = th.thin_csr(
                y,
                cells,
                [0, size],
                (1, n),
                seed=21,
                orientation="genes_by_cells",
                gene_ids=[g],
            )
            return cells, y, folds

        if boundary == "rna":
            # Sensitivity to a discordant stain. Use the Xenium rule across
            # every slide, with no per-slide reversal of the PanCK labels.
            import pandas as pd

            epi = np.zeros(n)
            for marker in EPITHELIAL:
                idx, _, folds = row(genes.index(marker))
                epi[idx] += folds.discovery
            if compartment:
                geo[4][:] = epi >= 2
            else:
                frame = pd.factorize(pd.MultiIndex.from_arrays([geo[1], geo[2]]))[0]
                _, geo[4][:] = sp.radial_niche(geo[0], epi >= 2, frame, um_per_unit=SCALE)
        if not compartment:
            myeloid = np.zeros(n, bool)
            for name in MYELOID:
                i, _, folds = row(genes.index(name))
                myeloid[i[folds.discovery > 0]] = True
            geo[4][~myeloid] = -1
        rows = {}
        for g, name in enumerate(genes):
            i, y, folds = row(g)
            total[i] += y
            if name in shared or name.startswith("Neg"):
                if name.startswith("Neg"):
                    assert (panel[i] == name.startswith("Negative")).all()
                use = (geo[4][i] >= 0) & (folds.inference > 0)
                rows[name] = i[use], folds.inference[use]
        np.testing.assert_equal(total, geo[5])
    return geo, rows, panel, treatment


def _split_chunk(ptr, gene, y, names, offset, compartment):
    n = len(ptr) - 1
    a, b, _ = th.thin_csr(
        y,
        gene,
        ptr,
        (n, len(names)),
        seed=21,
        cell_ids=np.arange(offset, offset + n),
        n_threads=4,
    )
    cells = np.repeat(np.arange(n, dtype=np.int32), np.diff(ptr))

    def marker_count(markers):
        hit = np.isin(gene, [names.index(m) for m in markers])
        return np.bincount(cells[hit], a[hit], minlength=n)

    myeloid = marker_count(MYELOID) >= 1
    positive = marker_count(EPITHELIAL) >= 2
    take = b > 0
    if not compartment:
        take &= myeloid[cells]
    return (
        myeloid,
        positive,
        (gene[take], cells[take] + offset, b[take].astype(np.uint32)),
    )


def _pack(parts, names, keep):
    # Avoid sorting the whole atlas in one allocation. Release each input
    # batch after grouping it by gene, then sort metadata positions per row.
    batches = []
    while parts:
        chunk, size = [], 0
        while parts and size < 1_000_000:
            chunk.append(parts.pop())
            size += len(chunk[-1][0])
        gene, cell, count = (np.concatenate(items) for items in zip(*chunk))
        ptr = np.r_[0, np.bincount(gene, minlength=len(names)).cumsum()]
        order = gene.argsort(kind="stable")
        batches.append((ptr, cell[order], count[order]))
    rows = {}
    for i in np.flatnonzero(keep):
        cells, counts = (
            np.concatenate([batch[j][batch[0][i] : batch[0][i + 1]] for batch in batches])
            for j in (1, 2)
        )
        order = cells.argsort()
        rows[names[i]] = cells[order], counts[order]
    return rows


def _cosmx(tma, compartment, *, boundary="otsu"):
    parts, geometry = [], []
    offset = 0
    for run in [1, 2] if tma else [1]:
        base = ROOT / ("cosmx_crc_zenodo21844902" if tma else "cosmx_crc_gse348495")

        def path(kind):
            stem = (
                f"colonTMA_JHK_{run}_{kind}_file"
                if tma
                else f"GSE348495_Colorectal_cancer_{kind}"
            )
            return base / (stem + ".csv.gz")

        meta = _cosmx_meta(
            path("metadata"),
            [
                "slide_ID",
                "cell_ID",
                "qcFlagsCellCounts",
                "nCount_negprobes",
                "nCount_falsecode",
            ]
            + ([] if tma else ["sample_name"]),
        )
        assert meta.slide_ID.nunique() == 1
        donor = meta.fov.map(_cores(path("fov_positions"))) if tma else meta.sample_name
        assert not donor.isna().any()
        # Both TMA exports use slide_ID=1. Namespace by run.
        geo = _geometry(
            meta,
            str(run) + "_" + donor.astype(str),
            np.full(len(meta), run),
            (meta.qcFlagsCellCounts == "Pass").to_numpy(),
            stringent=boundary == "p95",
            compartment=compartment,
        )
        geometry.append(geo)
        epithelial = np.zeros(len(meta), bool)
        eligible = (meta.qcFlagsCellCounts == "Pass").to_numpy().copy()
        keys = meta.fov.to_numpy(np.int64) * 2**32 + meta.cell_ID.to_numpy(np.int64)
        assert len(np.unique(keys)) == len(keys)
        order = keys.argsort()
        sorted_keys = keys[order]
        identifiers = meta[["fov", "cell_ID"]].to_numpy()
        seen = np.zeros(len(meta), bool)
        discrepant = 0
        failed_library_after_qc = 0
        with gzip.open(path("exprMat"), "rt") as src:
            header = src.readline().strip().split(",")
            assert header[:2] == ["fov", "cell_ID"]
            if offset:
                assert names == header[2:]
            names = header[2:]
            neg = np.array([x.startswith("Neg") and x != "NegativeAdd" for x in names])
            system = np.array([x.startswith("SystemControl") for x in names])
            keep = ~system

            while lines := list(islice(src, 1024)):
                flat = np.fromstring(
                    ",".join(s.strip() for s in lines), sep=",", dtype=np.int32
                )
                y = flat.reshape(len(lines), len(header))
                idx = order[
                    np.searchsorted(
                        sorted_keys, y[:, 0].astype(np.int64) * 2**32 + y[:, 1]
                    )
                ]
                np.testing.assert_equal(
                    y[:, :2], identifiers[idx]
                )
                assert not seen[idx].any() and len(np.unique(idx)) == len(idx)
                seen[idx] = True
                y = y[:, 2:]
                np.testing.assert_equal(
                    y[:, system].sum(1), meta.nCount_falsecode.to_numpy()[idx]
                )
                np.testing.assert_equal(
                    y[:, neg].sum(1), meta.nCount_negprobes.to_numpy()[idx]
                )
                excess = y[:, ~(system | neg)].sum(1) - geo[5][idx]
                if tma:
                    discrepant += int(np.count_nonzero(excess))
                    failed_library_after_qc += int(eligible[idx[excess != 0]].sum())
                    geo[4][idx[excess != 0]] = -1
                    eligible[idx[excess != 0]] = False
                else:
                    assert not excess.any()
                cell, gene = np.nonzero(y)
                ptr = np.r_[0, np.bincount(cell, minlength=len(idx)).cumsum()]
                # Key the split to metadata positions even for a permuted CSV.
                a, b, _ = th.thin_csr(
                    y[cell, gene],
                    gene,
                    ptr,
                    y.shape,
                    seed=21,
                    cell_ids=idx + offset,
                    n_threads=4,
                )
                if not compartment:
                    mark = np.isin(gene, [names.index(m) for m in MYELOID]) & (a > 0)
                    myeloid = np.bincount(cell[mark], minlength=len(idx)) > 0
                    geo[4][idx[~myeloid]] = -1
                    eligible[idx[~myeloid]] = False
                if boundary == "rna":
                    epi = np.isin(gene, [names.index(m) for m in EPITHELIAL])
                    epithelial[idx] = (
                        np.bincount(cell[epi], a[epi], minlength=len(idx)) >= 2
                    )
                take = eligible[idx[cell]] & (b > 0)
                parts.append(
                    (
                        gene[take].astype("i"),
                        (idx[cell[take]] + offset).astype("i"),
                        b[take].astype(np.uint32),
                    )
                )
        assert seen.all()
        if boundary == "rna":
            epithelial &= (meta.qcFlagsCellCounts == "Pass").to_numpy()
            _, geo[4][:] = sp.radial_niche(
                geo[0], epithelial, geo[1], um_per_unit=SCALE
            )
            geo[4][~eligible] = -1
        print("run, library mismatches, mismatches after QC", run, discrepant,
              failed_library_after_qc)
        offset += len(meta)
    return (
        tuple(map(np.concatenate, zip(*geometry))),
        _pack(parts, names, keep),
        None,
        None,
    )


def _xenium(compartment):
    import h5py
    import pyarrow.parquet as pq

    parts, geometry = [], []
    offset = 0
    files = sorted((ROOT / "xenium_luad_gse342824").glob("*_cell_feature_matrix.h5"))
    assert len(files) == 10
    for run, path in enumerate(files):
        donor, state = path.name.split("_")[1:3]
        assert donor == f"XE{run // 2 + 1}" and state == ("PD" if run % 2 else "TN")
        with gzip.open(
            str(path).replace("cell_feature_matrix.h5", "cells.parquet.gz")
        ) as src:
            tab = pq.read_table(
                src,
                columns=[
                    "cell_id",
                    "x_centroid",
                    "y_centroid",
                    "transcript_counts",
                    "control_probe_counts",
                ],
            )
        xy = np.column_stack([tab["x_centroid"], tab["y_centroid"]])
        lib = tab["transcript_counts"].to_numpy()
        ctrl = tab["control_probe_counts"].to_numpy()
        n = len(lib)
        with h5py.File(path) as h5:
            m = h5["matrix"]
            labels = m["features/name"][:].astype(str).tolist()
            types = m["features/feature_type"][:]
            if run:
                assert labels == names
                np.testing.assert_equal(types, previous)
            names, previous = labels, types
            assert len(names) == len(set(names))
            gene_mask = types == b"Gene Expression"
            probe = types == b"Negative Control Probe"
            ptr = m["indptr"][:].astype(np.int64)
            barcodes = m["barcodes"][:]
            assert np.array_equal(barcodes, np.asarray(tab["cell_id"]).astype("S"))
            assert len(np.unique(barcodes)) == n
            myeloid, positive = np.zeros((2, n), bool)
            for i in range(0, n, 16384):
                j = min(i + 16384, n)
                sl = slice(ptr[i], ptr[j])
                gene = m["indices"][sl]
                y = m["data"][sl]
                chunk = ptr[i : j + 1] - ptr[i]
                cell = np.repeat(np.arange(j - i), np.diff(chunk))
                for mask, expected in [(gene_mask, lib), (probe, ctrl)]:
                    np.testing.assert_equal(
                        np.bincount(cell, y * mask[gene], minlength=j - i),
                        expected[i:j],
                    )
                myeloid[i:j], positive[i:j], part = _split_chunk(
                    chunk, gene, y, names, offset + i, compartment
                )
                parts.append(part)
        if compartment:
            z = positive.astype(np.int8)
        else:
            _, z = sp.radial_niche(xy, positive, np.zeros(n, int))
            z[~myeloid] = -1
        z[lib == 0] = -1
        fov = np.unique(np.floor(xy / 1000), axis=0, return_inverse=True)[1].reshape(-1)
        print(donor, state, n, int((lib == 0).sum()), len(np.unique(fov)))
        geometry.append((xy, np.full(n, run // 2), np.full(n, run), fov, z, lib))
        offset += n
    return (
        tuple(map(np.concatenate, zip(*geometry))),
        _pack(parts, names, gene_mask | probe),
        None,
        None,
    )


def _csr(rows, names):
    cells, count = zip(*(rows[name] for name in names))
    return (
        np.r_[0, np.cumsum(list(map(len, cells)))],
        np.concatenate(cells),
        np.concatenate(count),
    )


def replay(cohort, reference=None, *, boundary="otsu", compartment=False):
    """Run a single cohort. Pass discovery output as reference to each replay.

    compartment=True compares high and low PanCK, with a Fold A RNA proxy
    in Xenium. This separate contrast omits the myeloid and distance filters.
    For 303070, boundary="rna" applies that same proxy to every slide.
    Use the "all" signature only for exploratory agreement. Core IDs in
    21844902 and sample names in 348495 are unverified patient proxies.
    """
    if boundary != "otsu" and not (
        (cohort == "303070" and boundary == "rna")
        or (cohort == "348495" and not compartment and boundary in ("rna", "p95"))
    ):
        raise ValueError("Unsupported alternative boundary for this cohort or contrast")
    start = perf_counter()
    geo, rows, panel, treatment = {
        "303070": lambda c: _discover(c, boundary=boundary),
        "21844902": lambda c: _cosmx(True, c),
        "348495": lambda c: _cosmx(False, c, boundary=boundary),
        "342824": _xenium,
    }[cohort](compartment)
    xy, donor, slide, fov, z, lib = geo
    print(
        cohort,
        len(z),
        len(np.unique(donor)),
        len(np.unique(slide)),
        len(set(zip(donor, slide, fov))),
        np.bincount(z + 1),
    )

    def plan_for(mask):
        # Zero-exposure Xenium cells are excluded. Placeholder satisfies the
        # existing native plan's positivity requirement on inactive cells.
        return sp.spatial_plan(
            xy,
            donor,
            fov,
            np.where(mask, z, -1),
            np.maximum(lib, 1),
            slide_ids=slide,
            tile_width=250 if cohort == "342824" else 2048,
            min_cells=3,
            min_fovs=2,
            mode="matched",
            seed=21,
        )

    def control(name):
        # Keep NegativeAdd as an extra control, even though it is absent
        # from the TMA metadata's nCount_negprobes.
        return name.startswith("Neg")

    controls = [name for name in rows if control(name)]
    assert controls
    names = [name for name in rows if not control(name)]
    plan = plan_for(True)
    print(plan.support, plan.fovs.tolist())
    families = [(names, plan)]
    if panel is None:
        families.append((controls, plan))
    else:
        for v2 in (False, True):
            group = [g for g in controls if g.startswith("Negative") == v2]
            families.append((group, plan_for(panel == v2)))
    if cohort == "342824" and not compartment:
        # A second estimand gives TN and PD equal weight within pair.
        tn, pd = (plan_for(slide % 2 == state) for state in (0, 1))
        paired = (tn.fovs > 0) & (pd.fovs > 0)
        both = plan_for(paired[donor])
        print("paired support", tn.fovs.tolist(), pd.fovs.tolist(), both.support)
    discovered = {}
    for family, design in families:
        # Accumulate in batches but adjust once over the full family.
        if compartment:
            summaries = np.vstack([
                sp.spatial_effects(_csr(rows, family[i : i + 64]), design)
                for i in range(0, len(family), 64)
            ])
        else:
            csr = _csr(rows, family)
        if cohort == "342824" and not compartment:
            delta = sp.spatial_effects(csr, pd) - sp.spatial_effects(csr, tn)
            for mode in ("donor", "component"):
                contrast = sp.spatial_infer(delta, both, inference=mode)
                print("PD minus TN", family[0], mode, int(contrast["testable"].sum()),
                      int((contrast["q_by"] <= .05).sum()))
        if family is names and treatment is not None and not compartment:
            out = sp.spatial_de(csr, design, treatment=treatment)
            print("MMR", int((out["q_by"] <= 0.05).sum()))
        print(
            family[0],
            len(family),
            design.support["n_active"],
            design.support["n_components"],
        )
        for mode in ("donor", "component"):
            if compartment:
                out = sp.spatial_infer(summaries, design, inference=mode, adjust="BY")
            else:
                out = sp.spatial_de(csr, design, inference=mode, adjust="BY")
            hits = out["q_by"] <= 0.05
            print(
                mode,
                int(out["testable"].sum()),
                int(hits.sum()),
                float(out["p_exact"].min()),
                float(out["q_by"].min()),
            )
            if family is not names:
                print("control hits", [g for g, hit in zip(family, hits) if hit])
                continue
            effects = out["effect"]
            if compartment and mode == "donor":
                # Existing Pillar 2 read-outs. Keep the full-panel BY family.
                for marker in ("EPCAM", "KRT8", "KRT18", "COL1A1", "COL3A1", "DCN"):
                    if marker in family:
                        j = family.index(marker)
                        print("marker", marker, effects[j], out["q_by"][j])
            if not out["testable"].any():
                print("no testable directions")
                continue
            if mode == "donor":
                discovered["all"] = {
                    g: int(np.sign(e)) for g, e in zip(names, effects) if e
                }
            discovered[mode] = {
                g: int(np.sign(e)) for g, e, h in zip(names, effects, hits) if h
            }
            if reference is None:
                print("discovery", discovered[mode])
                continue
            # Freeze discovery directions. Count each replication unit once.
            for tag, signature in reference.items():
                if tag not in (mode, "all"):
                    continue
                idx = [i for i, g in enumerate(family) if g in signature]
                if not idx:
                    print("no shared discoveries", tag)
                    continue
                direction = np.array([signature[family[i]] for i in idx])
                print(
                    tag,
                    "same/total",
                    int((effects[idx] * direction > 0).sum()),
                    len(idx),
                    "also BY", int(((effects[idx] * direction > 0) & hits[idx]).sum()),
                )
                active = design.fovs > 0
                y = out["donor_effect"][idx][:, active] * direction[:, None]
                if mode == "component":
                    comp = design.component[active]
                    y = np.stack(
                        [y[:, comp == c].sum(1) for c in np.unique(comp)], axis=1
                    )
                score = np.sign(y).mean(axis=0)
                test = th.donor_replication(score, sign_invariant=True)
                print(
                    "scores",
                    score.tolist(),
                    test,
                    "direction positive",
                    score.sum() > 0,
                )
                if tag != "all":
                    print(
                        "replication gate",
                        bool(
                            test["testable"]
                            and score.sum() > 0
                            and test["p_replication"] < 1e-4
                        ),
                    )
    print(
        "seconds / peak KiB",
        perf_counter() - start,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return discovered


def simulation(mixed=None, *, clustered=True, null_seeds=range(21, 26), repeats=4):
    """Null panels, or one mixed panel with muscat-generated alternatives."""
    donor = np.repeat(np.arange(20), 300)
    arm = donor // 10
    null_calls = []
    for seed in [26] if mixed is not None else null_seeds:
        start = perf_counter()
        rng = np.random.default_rng(seed)
        lib = rng.lognormal(0, 0.3, len(arm))
        for group in [0, 1]:
            lib[arm == group] *= (1 + 0.5 * group) / lib[arm == group].mean()
        y = np.empty((4000, len(lib)), np.uint32)
        if mixed is not None:
            y[:900] = mixed(lib)
        for i in range(0 if mixed is None else 900, 4000, 100):
            mu = 2.5 * lib * (1 + 3 * arm if mixed is None or i < 1900 else 1)
            y[i : i + 100] = rng.negative_binomial(5, 5 / (5 + mu), (100, len(lib)))
        result = th.thinned_bimodality(
            y.T, arm, lib, donor=donor if clustered else None,
            seed=seed, repeats=repeats, n_threads=4,
        )
        print(
            "seed, testable, seconds",
            seed,
            result["testable"].sum(),
            perf_counter() - start,
        )
        assert result["testable"].all()
        if mixed is None:
            null_calls.append(
                ((result["p_perm"] <= 0.05).sum(), (result["q_bh"] <= 0.05).sum())
            )
        for law, q in [("perm", "q_bh"), ("welch", "q_welch_bh")]:
            p = result["p_" + law]
            hit = result[q] <= 0.05
            print(
                law,
                int((p <= 0.05).sum()),
                int(hit.sum()),
                [int(a.sum()) for a in np.split(hit, [300, 600, 900, 1900])],
            )

    if mixed is None:
        fpr, calls = np.mean(null_calls, axis=0) / [4000, 1]
        return dict(
            fpr=fpr, mean_false_bh=calls, passed=bool(fpr <= 0.05 and calls <= 0.25)
        )
    recall = (result["q_bh"][:900] <= 0.05).mean()
    return dict(recall=recall, passed=bool(recall >= 0.65))


def muscat_alternatives(lib):
    """Opt-in R replay of pinned muscat .sim and .nb with arm mean matching."""
    import hashlib
    import os
    import subprocess
    import urllib.request

    source = (
        "https://raw.githubusercontent.com/HelenaLC/muscat/"
        "e8a1bfae44fb9a3397452217c040eda0b7c25c8e/R/utils-simData.R"
    )
    with urllib.request.urlopen(source, timeout=30) as src:
        code = src.read()
    if hashlib.sha256(code).hexdigest() != (
        "1efff691dacc65a8c1eaad191c8b6c12c0b258f3933aec6369ddcc2bdd661bc8"
    ):
        raise ValueError("Unexpected simulator revision")
    # Only the two reviewed base-R functions. Replay each allocation decision
    # before calling .sim so that expected rate in each arm is 2.5 per depth.
    script = code.decode().split(".nb <- function", 1)[1]
    script = ".nb <- function" + script + "\nL <- c(" + ",".join(map(str, lib)) + ")\n"
    script += """
    set.seed(26)
    f <- file("/dev/stdout","wb",raw=TRUE)
    original_nb <- .nb
    .nb <- function(cs, ...) {
        x <- original_nb(cs, ...)
        rates[,cs] <<- sweep(do.call(rbind, x$means), 2, L[cs], "/")
        x
    }
    for (category in c("db","dp","dm")) {
        for (batch in 1:10) {
            # Alternating signs put the high subpopulation in opposite arms.
            lfc <- rep(log2(7) * (-1)^batch, 30)
            before <- .Random.seed
            prop <- switch(category,
                db = if (sample(c(TRUE,FALSE),1)) c(3.5,4) else c(4,3.5),
                dp = 1 + 6 * sample(c(.25,.75),2) * c(lfc[1]>0,lfc[1]<0),
                dm = 1 + 3 * c(lfc[1]<0,lfc[1]>0))
            .Random.seed <- before
            m <- matrix(rep(2.5*L, each=30), nrow=30)
            rates <- matrix(NA_real_,30,6000)
            sim <- .sim(category, 1:3000, 3001:6000, m/prop[1], m/prop[2],
                        rep(.2,30), lfc, .5, .25, .5)
            for (cells in list(1:3000,3001:6000))
                stopifnot(max(abs(rowMeans(rates[, cells]) - 2.5)) < 1e-12)
            ix <- as.integer(colnames(sim$cs))
            stopifnot(identical(sort(ix),1:6000))
            writeBin(as.integer(t(sim$cs[,order(ix)])),f,size=4)
        }
    }
    close(f)
    """
    raw = subprocess.check_output(
        ["Rscript", "--vanilla", "-"],
        input=script.encode(),
        env=dict(os.environ, TMPDIR=str(Path.cwd())),
    )
    return np.frombuffer(raw, np.int32).reshape(900, 6000)


def _reference_counts(y, depth, donor, gene, seed, repeats):
    """Independent fold/score implementation, sharing only public RNG words."""
    blocks, pool = [], []
    for d in np.unique(donor):
        cells = np.flatnonzero(donor == d)
        cells = cells[np.argsort(depth[cells], kind="stable")]
        m = max(1, len(cells) // 288)
        for j in range(m):
            partition = cells[j::m]
            pilot = partition[::3]
            inference = np.delete(partition, np.arange(0, len(partition), 3))
            mu = y[pilot].sum() / depth[pilot].sum() * depth[inference]
            pool.extend(mu)
            blocks.append((d, inference, mu))
    target = np.quantile(pool, 0.15)
    cap = sorted(pool)[len(pool) // 4] if repeats > 1 else np.inf

    def thin(n, p, domain, draw, cell):
        words = np.empty(int(n) + 1, np.uint64)
        th._call("rng_vector", seed, domain, draw, cell, gene, len(words), words)
        return sum(int(w) < p * 2**64 for w in words[:-1])

    moments = {}
    for d, idx, mu in blocks:
        if (mu >= target).sum() < 8:
            continue
        inputs = [
            (cell, thin(y[cell], min(1, cap / v), 9, 0, cell), target / min(cap, v))
            for cell, v in zip(idx, mu) if v >= target
        ]
        for draw in range(repeats):
            sample = [thin(n, p, 7, draw, cell) for cell, n, p in inputs]
            k = len(sample)
            s1, s2 = sum(sample), sum(v * v for v in sample)
            u = (s1**2 - s2) / (k * (k - 1))
            moments.setdefault(d, []).append(((s2 - s1) / k - u, u))
    scores = {}
    for d, pairs in moments.items():
        numerator, denominator = np.mean(pairs, axis=0)
        if denominator > 0.02:
            scores[d] = np.arcsinh(numerator / denominator)
    return target, cap, np.array(list(scores.values())), np.array(list(scores))


@pytest.mark.parametrize("ncase, size, repeats", [(3, 73, 1), (4, 73, 4), (3, 601, 4)])
def test_exact_score_and_welch(ncase, size, repeats):
    from itertools import combinations
    import math

    donor = np.repeat(np.arange(3 + ncase), size)
    arm = donor >= 3
    rng = np.random.default_rng(951)
    depth = rng.integers(5, 15, len(donor)).astype(float)
    y = rng.poisson(depth * (0.5 + arm))
    out = th.thinned_bimodality(
        y[:, None], arm, depth, donor=donor, seed=37, gene_ids=[42], repeats=repeats
    )
    target, cap, scores, active = _reference_counts(y, depth, donor, 42, 37, repeats)
    assert out["mu_cap"][0] == pytest.approx(cap)
    assert out["n_blocks"][0] == (3 + ncase) * max(1, size // 288)
    assert out["mu_star"][0] == pytest.approx(target)
    assert out["n0"][0] == 3 and out["n1"][0] == ncase
    assert not out["monte_carlo"][0]

    def welch(label):
        a, b = scores[~label], scores[label]
        v, w = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        effect = b.mean() - a.mean()
        return (
            effect,
            abs(effect) / np.sqrt(v + w),
            (v + w) ** 2 / (v * v / (len(a) - 1) + w * w / (len(b) - 1)),
        )

    effect, t, df = welch(active >= 3)
    for field, value in zip(["effect", "statistic", "df"], [effect, t, df]):
        assert out[field][0] == pytest.approx(value, abs=1e-12)
    # Integrate the Student density directly as a separate tail check.
    x, w = np.polynomial.legendre.leggauss(48)
    density = math.gamma((df + 1) / 2) / math.gamma(df / 2) / np.sqrt(df * np.pi)
    tail = 1 - t * density * np.dot(
        w, (1 + (t * (x + 1) / 2) ** 2 / df) ** (-(df + 1) / 2)
    )
    assert out["p_welch"][0] == pytest.approx(tail, abs=1e-12)
    stats = [welch(np.isin(active, group))[1] for group in combinations(active, ncase)]
    assert out["assignments"][0] == len(stats)
    assert out["p_perm"][0] == np.mean(np.asarray(stats) >= t - 1e-12)


def test_block_mc_reordering_and_families():
    rng = np.random.default_rng(78)
    arm = np.repeat([0, 1], 600)
    y = rng.poisson(6, (len(arm), 6))
    y[:, 0] = 0
    depth = np.ones(len(y))
    out = th.thinned_bimodality(y, arm, depth, draws=101, h_stop=0)
    assert out["status"][0] == -7 and out["p_perm"][0] == out["p_welch"][0] == 1
    assert out["monte_carlo"][1:].any()
    mc = out["monte_carlo"]
    np.testing.assert_equal(out["p_perm"][mc], (out["hits"][mc] + 1) / 102)
    idx = rng.permutation(len(y))
    rev = np.arange(6)[::-1]
    other = th.thinned_bimodality(
        y[idx][:, rev],
        arm[idx],
        depth[idx],
        draws=101,
        h_stop=0,
        cell_ids=idx,
        gene_ids=rev,
        n_threads=4,
    )
    for key in out:
        np.testing.assert_equal(out[key], other[key][::-1])
    np.testing.assert_allclose(
        th.adjust([0.03, 0.02, 0.001, 1], "bh"), [0.04, 0.04, 0.004, 1]
    )
    assert (out["q_by"] >= out["q_bh"]).all()


def test_tied_complements_and_block_counts():
    donor = np.repeat(np.arange(20), 24)
    arm = donor >= 10
    y = np.full(len(donor), 4)
    # Equal pilot scores, paired duplicate donor summaries within arm.
    y[1::24] += (donor[1::24] // 2 + 1) * 2
    out = th.thinned_bimodality(y[:, None], arm, np.ones(len(y)), donor=donor)
    assert out["n_blocks"][0] == 20
    assert out["assignments"][0] == 184756
    assert out["hits"][0] == 2 and out["p_perm"][0] == 2 / 184756


def test_thinning_rejects_bad_designs():
    y = np.ones((576, 1))
    arm = np.repeat([0, 1], 288)
    depth = np.ones(len(y))
    for kw in [
        dict(donor=np.zeros(576)),
        dict(donor=np.arange(576)),
        dict(cell_ids=np.zeros(576)),
        dict(repeats=0),
        dict(draws=0),
    ]:
        with pytest.raises(ValueError):
            th.thinned_bimodality(y, arm, depth, **kw)
    for invalid in [0, -1, np.inf, np.nan]:
        with pytest.raises(ValueError):
            th.thinned_bimodality(y, arm, np.full(576, invalid))
    with pytest.raises(ValueError):
        th.thinned_bimodality(y[:-1], arm[:-1], depth[:-1])


def test_donor_alias_and_sensitivity():
    xy = np.zeros((36, 2))
    d = np.repeat(np.arange(3), 12)
    f = np.tile(np.repeat([0, 1], 6), 3)
    z = np.arange(36) % 2
    plan = sp.spatial_plan(xy, d, f, z, np.ones(36), slide_ids=d // 2)
    csr = ([0, 18], np.flatnonzero(z), np.ones(18))
    primary = sp.spatial_de(csr, plan, inference="donor")
    flip = sp.spatial_infer(primary["donor_effect"], plan, inference="exact_signflip")
    assert primary["p_exact"][0] == flip["p_exact"][0] == 0.25
    assert sp.spatial_de(csr, plan, inference="component")["p_exact"][0] == 0.5


def test_constant_arms_permutation():
    d = np.repeat(np.arange(8), 24)
    y = np.full(len(d), 4)
    y[4 * 24 + 1 :: 24] = 20
    out = th.thinned_bimodality(y[:, None], d >= 4, np.ones(len(y)), donor=d)
    assert out["p_perm"][0] == 2 / 70
    assert out["p_welch"][0] == 1 and np.isnan(out["df"][0])
    assert np.isinf(out["statistic"][0])


def test_pool_before_denominator_guard():
    # Two 288-cell blocks per donor. The first has zero cross-products but
    # a non-zero factorial moment. Both must contribute to the donor ratio.
    donor = np.repeat(np.arange(6), 576)
    y = np.full(len(donor), 2)
    for d, block in enumerate(y.reshape(6, 576)):
        block[2::6] = block[4::6] = 0
        block[2] = 4 + d
    out = th.thinned_bimodality(y[:, None], donor >= 3, np.ones(len(y)), donor=donor)
    peak = np.arange(4, 10)
    expected = np.arcsinh((peak * (peak - 1) / 192 - 2) / 4)
    assert out["n_blocks"][0] == 12
    assert out["effect"][0] == pytest.approx(expected[3:].mean() - expected[:3].mean())


def test_pack_sparse_batches():
    parts = [
        (np.array([1, 0, 1]), np.array([5, 1, 2]), np.array([9, 2, 3])),
        (np.array([0, 1]), np.array([0, 4]), np.array([1, 6])),
    ]
    names = ["a", "b", "empty", "excluded"]
    rows = _pack(parts, names, [True, True, True, False])
    assert list(rows) == names[:3]
    ptr, cells, values = _csr(rows, names[:3])
    np.testing.assert_equal(ptr, [0, 2, 5, 5])
    np.testing.assert_equal(cells, [0, 1, 2, 4, 5])
    np.testing.assert_equal(values, [1, 2, 3, 6, 9])


def test_depth_units_do_not_change_eligibility_at_target():
    donor = np.repeat(np.arange(10), [30] + [27] * 9)
    y = np.ones((len(donor), 1))
    for scale in (1000., 1000.2):
        out = th.thinned_bimodality(
            y, donor >= 5, np.full(len(donor), scale), donor=donor
        )
        assert out["n0"][0] == out["n1"][0] == 5


def test_equal_arm_sizes_near_constant_scores():
    donor = np.repeat(np.arange(20), 24)
    peak = 50_000_000 if np.finfo(np.longdouble).nmant > 52 else 5_000_000
    y = np.tile([1, peak, 0], 160)
    y[241::24] += 1
    y[244::24] -= 1
    out = th.thinned_bimodality(y[:, None], donor >= 10, np.ones(len(y)), donor=donor)
    assert np.isinf(out["statistic"][0])
    assert out["hits"][0] == 2
