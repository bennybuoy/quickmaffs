"""Unit tests plus opt-in, local-only reproduction functions for the report."""

import os
import resource
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from quickmaffs import thinning as th

ROOT = Path(__file__).resolve().parents[1]
V = Path(os.environ.get("QUICKMAFFS_OPEN_VALIDATION_DIR") or "__unset_open_validation_dir__")
SEED = 20261225


def _panel(m, names, panel, *, gex=None, chunk=4096):
    """Stream every count. Retain only predeclared read-outs and row totals."""
    n, g = map(int, m.attrs["shape"])
    lookup = np.full(g, -1, np.int32)
    for j, gene in enumerate(panel):
        (idx,) = np.flatnonzero(names == gene.encode())
        lookup[idx] = j
    a = np.zeros((n, len(panel) + 1))
    b = np.zeros_like(a)
    ptr = m["indptr"][:]
    stored = 0
    for i in range(0, n, chunk):
        end = min(i + chunk, n)
        sl = slice(ptr[i], ptr[end])
        ix, y = m["indices"][sl], m["data"][sl]
        p = ptr[i : end + 1] - ptr[i]
        if gex is not None:
            keep = ix < gex
            p = np.r_[0, keep.cumsum()][p]
            ix, y = ix[keep], y[keep]
        assert np.all(np.diff(p) > 0)
        ids = np.arange(i, end, dtype=np.uint32)
        f = th.thin_csr(
            y,
            ix,
            p,
            (end - i, gex or g),
            cell_ids=ids,
            seed=SEED,
            family="binomial_conditional",
            n_threads=4,
        )
        assert np.array_equal(f.discovery + f.inference, y)
        stored += y.size
        col = lookup[ix]
        sel = np.flatnonzero(col >= 0)
        row = i + np.searchsorted(p[1:], sel, side="right")
        for out, values in ((a, f.discovery), (b, f.inference)):
            out[row, col[sel]] = values[sel]
            out[i:end, -1] = np.add.reduceat(values, p[:-1])
        if i % (32 * chunk) == 0:
            print(
                "progress",
                end,
                stored,
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
    print(
        "conserved",
        n,
        gex or g,
        stored,
        int(a[:, -1].sum()),
        int(b[:, -1].sum()),
        "peak KiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return a, b


def _contrast(x, ids, pos, neg):
    return np.stack(
        [
            x[(ids == i) & pos].mean(0) - x[(ids == i) & neg].mean(0)
            for i in np.unique(ids)
            if np.any((ids == i) & pos) and np.any((ids == i) & neg)
        ]
    )


def atlas():
    import h5py

    panel = ["CD3D", "MS4A1", "CD3E", "CD79A", "IFIT1", "IFI44L", "ISG15", "MX1"]
    with h5py.File(V / "poc8_streaming_atlas/lupus_1.26m.h5ad") as f:
        v = f["raw/var/feature_name"]
        names = v["categories"][:][v["codes"][:]]
        ids = f["obs/donor_id/codes"][:]
        disease = f["obs/disease/codes"][:]
        assert len(np.unique(ids)) == len(np.unique(ids * 2 + disease)) == 261
        a, b = _panel(f["raw/X"], names, panel)
    donors, first = np.unique(ids, return_index=True)
    print(
        "arms",
        np.bincount(disease),
        np.bincount(disease[first]),
        "cells per donor",
        np.bincount(ids).min(),
        np.bincount(ids).max(),
    )
    train = donors[::2]
    # Learn a threshold on two features on the training donors, never use
    # the tested markers in transferred assignments.
    for t, y in (("reuse", a + b), ("split", a)):
        score = y[:, 0] - y[:, 1]
        fit = np.isin(ids, train) & (score != 0)
        cut = (score[fit & (score > 0)].mean() + score[fit & (score < 0)].mean()) / 2
        val = ~np.isin(ids, train) & (score != 0)
        x = y if t == "reuse" else b
        delta = _contrast(x[:, 2:4], ids, val & (score > cut), val & (score <= cut))
        print(
            t,
            "threshold",
            cut,
            "n cells",
            val.sum(),
            "D",
            len(delta),
            "mean delta",
            delta.mean(0),
            "directions",
            (delta * [1, -1] > 0).sum(0),
        )
        pb = np.stack([x[ids == i, 4:8].mean(0) for i in donors])
        for group in (np.isin(donors, train), ~np.isin(donors, train)):
            case = disease[first] == 0
            print(
                "SLE/normal",
                (group & case).sum(),
                (group & ~case).sum(),
                pb[group & case].mean(0) - pb[group & ~case].mean(0),
            )


def _pc(x, k=1):
    xc = x - x.mean(0)
    return xc @ np.linalg.eigh(xc.T @ xc)[1][:, -k:][:, ::-1]


def _corr(x, y):
    x, y = x - x.mean(0), y - y.mean(0)
    return (y.T @ x) / np.sqrt((x @ x) * np.sum(y * y, axis=0))


def bmmc():
    import h5py

    panel = ["HBB", "GYPA", "LYZ", "CD3D", "MS4A1", "CD74", "ALAS2", "ISG15", "MX1"]
    with h5py.File(V / "poc6_multiome_e2g/GSE194122_multiome_BMMC.h5ad") as f:
        ids = f["obs/DonorID"][:]
        atac = f["obs/ATAC_pseudotime_order"][:].astype(float)
        gex = f["obs/GEX_pseudotime_order"][:]
        mask = np.isfinite(atac) & np.isfinite(gex)
        print(
            "ATAC/GEX",
            np.isfinite(atac).sum(),
            np.isfinite(gex).sum(),
            mask.sum(),
            np.unique(ids[mask], return_counts=True),
        )
        types = f["var/__categories/feature_types"][:][f["var/feature_types"][:]]
        assert np.array_equal(np.flatnonzero(types == b"GEX"), np.arange(13431))
        a, b = _panel(f["layers/counts"], f["var/_index"][:], panel, gex=13431)
    # Do not use availability of GEX order in discovery.
    for label, disc, test in (("reuse", a + b, a + b), ("split", a, b)):
        t = _pc(np.log1p(disc[:, :6]))[:, 0]
        t *= np.sign(_corr(t, disc[:, 0]))
        results = []
        for d in np.unique(ids):
            sel = (ids == d) & np.isfinite(atac)
            legacy = (ids == d) & mask
            results.append(
                [
                    _corr(t[sel], atac[sel]),
                    _corr(t[legacy], gex[legacy]),
                    _corr(t[sel], test[sel, 6]),
                    _corr(atac[sel], test[sel, 6]),
                ]
            )
        print(
            label,
            "ATAC GEX ALAS2 external-ALAS2 median",
            np.median(results, 0),
            "positive",
            (np.array(results) > 0).sum(0),
        )


def spatial():
    import pandas as pd

    prefix = str(V / "cosmx_crc_gse303070/gse303070_")
    meta = pd.read_csv(
        V.parents[1] / "vibe_mistral5_flash_gse303070/work/meta_aligned.csv",
        dtype={"Slide": str},
        usecols=[
            "Barcode",
            "nCount_RNA",
            "Area",
            "CenterX_global_px",
            "CenterY_global_px",
            "Donor",
            "Slide",
            "fov",
            "MMR status",
        ],
    )
    assert np.array_equal(
        meta.Barcode, Path(prefix + "cell_barcodes.txt").read_text().splitlines()
    )
    shared = set(Path(prefix + "shared_genes.txt").read_text().splitlines())
    union = Path(prefix + "union_genes.txt").read_text().splitlines()
    panel = [
        "EPCAM",
        "KRT8",
        "KRT18",
        "COL1A1",
        "COL1A2",
        "DCN",
        "KRT19",
        "CDH1",
        "COL3A1",
        "LUM",
    ]
    assert set(panel) <= shared
    n = len(meta)
    a, b = np.zeros((n, len(panel))), np.zeros((n, len(panel)))
    ix = np.memmap(prefix + "csr_indices.i32", np.int32, "r")
    y = np.memmap(prefix + "csr_data.f64", np.float64, "r")
    ptr = np.fromfile(prefix + "csr_indptr.f64", np.float64).astype(np.int64)
    library = np.zeros(n)
    control = np.zeros(2)
    # Chunk by gene. Accumulate full library size only for the alignment audit.
    for start in range(0, len(union), 64):
        end = min(start + 64, len(union))
        sl = slice(ptr[start], ptr[end])
        p = ptr[start : end + 1] - ptr[start]
        f = th.thin_csr(
            y[sl],
            ix[sl],
            p,
            (end - start, n),
            orientation="genes_by_cells",
            gene_ids=np.arange(start, end),
            family="binomial_conditional",
            seed=SEED,
            n_threads=4,
        )
        assert np.array_equal(f.discovery + f.inference, y[sl])
        library += np.bincount(ix[sl], y[sl], minlength=n)
        for j, name in enumerate(union[start:end]):
            region = slice(p[j], p[j + 1])
            for l, out in enumerate((a, b)):
                if name in panel:
                    out[ix[sl][region], panel.index(name)] = f[l][region]
                if name.startswith("Negative"):
                    control[l] += f[l][region].sum()
    assert np.array_equal(library, meta.nCount_RNA)
    ids = pd.factorize(meta.Donor)[0]
    area = meta.Area.to_numpy(float)
    assert np.all(area > 0) and np.all(ids >= 0)
    section = ["Donor", "Slide", "fov"]
    coords = meta[["CenterX_global_px", "CenterY_global_px"]]
    xy = np.floor((coords - meta.groupby(section)[list(coords)].transform("min")) / 400)
    bins = meta.groupby(section + [xy.iloc[:, 0], xy.iloc[:, 1]]).ngroup().to_numpy()
    print(
        "CRC",
        n,
        len(shared),
        len(union),
        len(y),
        len(np.unique(ids)),
        meta.groupby(section).ngroups,
        meta.groupby("Donor")["MMR status"].first().value_counts(),
        "negative probe sums",
        control,
    )
    for label, disc, test in (("reuse", a + b, a + b), ("split", a, b)):
        score = disc[:, :3].sum(1) - disc[:, 3:6].sum(1)
        gradient = (np.bincount(bins, score) / np.bincount(bins, area))[bins]
        x = 1000 * test[:, 6:] / area[:, None]
        delta = _contrast(x, ids, gradient > 0, gradient < 0)
        # Continuous counterpart including zero-score bins. Estimate within
        # each field and control for log area within each donor.
        fields = meta.groupby(section).ngroup().to_numpy()
        values = np.column_stack((gradient, np.log(area), x))
        for v in values.T:
            v -= (np.bincount(fields, v) / np.bincount(fields))[fields]
        slopes = []
        for donor in np.unique(ids):
            block = values[ids == donor]
            block[:, 0] /= block[:, 0].std()
            slopes.append(np.linalg.lstsq(block[:, :2], block[:, 2:], rcond=None)[0][0])
        slopes = np.stack(slopes)
        print(
            label,
            "slopes",
            slopes.mean(0),
            "directions",
            (slopes * [1, 1, -1, -1] > 0).sum(0),
        )
        print(
            label,
            "cells",
            (gradient > 0).sum(),
            (gradient < 0).sum(),
            "D",
            len(delta),
            "delta",
            delta.mean(0),
            "directions",
            (delta * [1, 1, -1, -1] > 0).sum(0),
        )


def _kmeans(scores, k=2):
    order = scores[:, 0].argsort()
    centres = scores[order[np.arange(k) * len(order) // k + len(order) // (2 * k)]]
    prev = None
    for _ in range(50):
        labels = (2 * scores @ centres.T - np.sum(centres**2, axis=1)).argmax(1)
        if np.array_equal(labels, prev):
            break
        prev = labels
        centres = np.stack(
            [
                scores[labels == i].mean(0) if np.any(labels == i) else centres[i]
                for i in range(k)
            ]
        )
    return labels


def _pvalues(y, design, a=None):
    return np.array(
        [
            th.gaussian_test(y[:, j], design, a=None if a is None else a[:, j])[
                "p_value"
            ]
            for j in range(y.shape[1])
        ]
    )


def _auc(p, truth):
    from numpy import searchsorted

    neg = np.sort(p[~truth])
    pos = p[truth]
    return 1 - (
        searchsorted(neg, pos) + searchsorted(neg, pos, side="right")
    ).mean() / (2 * len(neg))


def _summary(p, truth):
    return np.array(
        [
            p[0] <= 0.05,
            p[0] <= 0.01,
            th.adjust(p).min() <= 0.05,
            th.adjust(p, "by").min() <= 0.05,
            _auc(p, truth),
            (p <= 0.05).mean(),
            np.isnan(p).mean(),
        ],
        float,
    )


def null_calibration(reps=10000):
    """N01, G=128 N=256. Entire dataset is the replication unit."""
    rng = np.random.default_rng(SEED)
    summaries = []
    for i in range(reps):
        y = rng.standard_normal((256, 128))
        f = th.thin_gaussian(y, noise_sd=1, seed=SEED, split_id=i)
        labels = _kmeans(_pc(f.discovery, 10))
        design = th.cluster_design(labels)

        # Vectorised two-group partial F, checked against native fits.
        def test(x, labels=labels):
            left, right = x[labels == 0], x[labels == 1]
            diff = left.mean(0) - right.mean(0)
            rss = left.var(0) * len(left) + right.var(0) * len(right)
            return diff**2 / (1 / len(left) + 1 / len(right)) * 254 / rss

        stat = test(f.inference)
        direct = th.gaussian_test(f.inference[:, 0], design)
        assert abs(stat[0] - direct["f_stat"]) < 1e-9
        truth = rng.permutation(np.arange(128)) < 64
        summaries.append((stat, truth, direct["p_value"]))
        if (i + 1) in (500, 10000):
            from quickmaffs.multicontrast import f_sf

            p = f_sf(np.array([v[0] for v in summaries]), 1, 254)
            assert np.allclose(p[:, 0], [v[2] for v in summaries], atol=1e-7)
            metrics = np.array([_summary(row, v[1]) for row, v in zip(p, summaries)])
            print(
                "N01",
                i + 1,
                metrics.sum(0),
                metrics.mean(0),
                metrics.std(0) / np.sqrt(i + 1),
            )


def white_noise():
    from math import erfc, sqrt

    rng = np.random.default_rng(SEED)
    y = rng.standard_normal((2048, 128))
    f = th.thin_gaussian(y, noise_sd=1, seed=SEED)
    for label, disc, test in (("reuse", y, y), ("split", f.discovery, f.inference)):
        # Deliberately allow one selected feature to drive a 1-D clustering.
        labels = _kmeans(disc[:, :1])
        ranks = test[:, 0].argsort().argsort() + 1
        m = labels.sum()
        z = (ranks[labels == 1].sum() - m * 2049 / 2) / sqrt(m * (2048 - m) * 2049 / 12)
        print(label, "single-feature Wilcoxon", m, z, erfc(abs(z) / sqrt(2)))
        pc = _pc(disc, 10)
        designs = {str(k): th.cluster_design(_kmeans(pc, k)) for k in (2, 4, 8)}
        designs.update(th.manifold_design(pc[:, 0], pc[:, 1] > 0))
        for name, design in designs.items():
            p = _pvalues(test, design)
            print(
                label,
                name,
                p.min(),
                (p < 0.05).sum(),
                (th.adjust(p) < 0.05).sum(),
                (th.adjust(p, "by") < 0.05).sum(),
            )


def legacy_be():
    """Run actual sva, with a protected binary column, on paired white noise."""
    r = r"""
    suppressPackageStartupMessages(library(sva))
    args <- commandArgs(TRUE)
    Y <- matrix(scan(args[1], quiet=TRUE), 256, byrow=TRUE)
    mod <- cbind(1, rep(0:1,128))
    k <- num.sv(t(Y),mod,method="be",B=20,seed=20261225)
    write(k, args[2])
    if (k > 0) {
        pc <- svd(qr.resid(qr(mod),Y),nu=k,nv=0)$u
        set.seed(20261225)
        sv <- sva(t(Y),mod,n.sv=k)$sv
        write.table(cbind(pc,sv),args[3],row.names=FALSE,col.names=FALSE)
    }
    """
    rng = np.random.default_rng(SEED)
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        files = [str(Path(folder) / s) for s in ("y", "k", "z")]
        for i in range(40):
            y = rng.standard_normal((256, 128))
            f = th.thin_gaussian(y, noise_sd=1, seed=SEED, split_id=i)
            base = np.column_stack((np.ones(256), np.arange(256) % 2))
            # Identical selected factors for the circular and held-out tests.
            np.savetxt(files[0], f.discovery)
            subprocess.run(["Rscript", "--vanilla", "-e", r, *files], check=True)
            k = int(Path(files[1]).read_text())
            print("BE", i, k)
            if k:
                for method, factors in zip(
                    ("BE", "SVA"), np.split(np.loadtxt(files[2]), 2, axis=1)
                ):
                    design = th.factor_design(factors, x0=base)
                    for label, test in (("reuse", f.discovery), ("split", f.inference)):
                        p = _pvalues(test, design)
                        print(
                            method,
                            label,
                            p.min(),
                            (p < 0.05).sum(),
                            (th.adjust(p) < 0.05).sum(),
                            (th.adjust(p, "by") < 0.05).sum(),
                        )
                return
    raise AssertionError("no selected white-noise factors")


def _power(p, truth, direction):
    hits = th.adjust(p, "by") <= 0.05
    return [
        _auc(p, truth),
        hits[truth].mean(),
        hits[~truth].sum() / max(1, hits.sum()),
        direction[hits & truth].mean() if (hits & truth).any() else np.nan,
    ]


def _signs(x, coords, gene_basis, flip):
    """Within each donor compare two equally sized halves, then exact signs."""
    from math import comb

    tail = np.ones((33, 33))
    for n in range(1, 33):
        for j in range(n + 1):
            tail[n, j] = min(
                1.0, 2 * sum(comb(n, i) for i in range(min(j, n - j) + 1)) / 2**n
            )
    rank = coords.reshape(32, 64, -1).argsort(1).argsort(1)
    w = np.where(rank < 32, -1.0, 1.0)
    score = (w.transpose(0, 2, 1) @ x.reshape(32, 64, -1))[
        :, gene_basis, np.arange(x.shape[1])
    ]
    pos = (score > 0).sum(0)
    return tail[(score != 0).sum(0), pos], (score.sum(0) * flip > 0)


def _structure(x):
    # Randomised SVD with a fixed probe matrix, three power iterations.
    z = x - x.mean(0)
    q = np.random.default_rng(SEED).standard_normal((x.shape[1], 16))
    for _ in range(3):
        q = np.linalg.qr(z.T @ (z @ q), mode="reduced")[0]
    return _pc(z @ q, 10)


def power(scenario, reps=500):
    rng = np.random.default_rng(SEED + scenario)
    n, g, m = 2048, 512, 51
    results = []
    for i in range(reps):
        sign = np.where(np.arange(g) % 2, -1.0, 1.0)
        truth = np.arange(g) < m
        if scenario == 4:
            truth = np.arange(g) < 3 * m
            factors = rng.standard_normal((n, 3))
            y = rng.standard_normal((n, g))
            y[:, truth] += np.repeat(factors, m, axis=1) * sign[truth]
            f = th.thin_gaussian(y, noise_sd=1, seed=SEED, split_id=i)
            pcs = _structure(f.discovery)[:, :3]
            scores = []
            for x, z in ((f.inference, pcs), (y, factors)):
                from quickmaffs.multicontrast import f_sf

                x = x - x.mean(0)
                q = np.linalg.qr(z - z.mean(0))[0]
                ss = np.sum((q.T @ x) ** 2, axis=0)
                stat = ss / 3 * (n - 4) / (np.sum(x * x, axis=0) - ss)
                p = f_sf(stat, 3, n - 4)
                # Factor orientation is arbitrary. Assess fitted direction
                # in the original cell space against the planted component.
                proj = (factors.T @ q) @ (q.T @ x)
                direction = proj[np.arange(g) // m % 3, np.arange(g)] * sign > 0
                scores.append(_power(p, truth, direction))
        else:
            t = rng.random(n)
            if scenario == 1:
                coords = ((t > 0.5).astype(float) - 0.5)[:, None]
                choice = np.zeros(g, int)
            else:
                coords = np.column_stack(
                    (t - 0.5, np.sin(2 * np.pi * t), np.exp(-((t - 0.5) ** 2) / 0.02))
                )
                coords -= coords.mean(0)
                coords /= coords.std(0)
                choice = np.arange(g) % 3
            mu = np.full((n, g), 5.0)
            mu[:, truth] *= 2 ** (coords[:, choice[truth]] * sign[truth])
            y = rng.negative_binomial(10, 10 / (10 + mu))
            f = th.thin_counts(y, family="nb_known", size=10, seed=SEED, split_id=i)
            x = f.discovery.astype(float)
            pc = _structure(np.log1p(x))
            if scenario == 1:
                labels = _kmeans(pc)
                axis = pc @ (pc[labels == 1].mean(0) - pc[labels == 0].mean(0))
                z = axis[:, None]
                selected = choice
            else:
                u = pc[:, 0].argsort().argsort() / n
                z = np.column_stack(
                    (u, np.sin(2 * np.pi * u), np.exp(-((u - 0.5) ** 2) / 0.02))
                )
                z -= z.mean(0)
                z /= z.std(0)
                selected = np.abs(z.T @ x).argmax(0)
            orient = np.sign((coords.T @ z)[choice, selected])
            scores = [
                _power(p, truth, direction)
                for p, direction in (
                    _signs(f.inference.astype(float), z, selected, sign * orient),
                    _signs(y.astype(float), coords, choice, sign),
                )
            ]
        results.append(scores)
        if i + 1 in (1, 10, 100, 500):
            r = np.array(results)
            print(
                "power",
                scenario,
                i + 1,
                "mean",
                r.mean(0),
                "se",
                r.std(0) / np.sqrt(i + 1),
                "paired loss",
                (r[:, 1] - r[:, 0]).mean(0),
            )


def cluster_power():
    power(1)


def time_power():
    power(2)


def factor_power():
    power(4)


DRIVER = r"""
#include "qm_thinning.h"
#include <assert.h>
#include <math.h>
#include <stddef.h>

int main(void) {
    uint64_t y[] = {0,12,2,3,8,7,4,9}, a[8], b[8], ge;
    uint32_t ci[] = {0,1,2,3,4,5,6,7}, gi[] = {0};
    int32_t ix[8] = {0}, dn, dd;
    int64_t ptr[] = {0,1,2,3,4,5,6,7,8}, off[] = {0,4,8};
    uint64_t num[] = {1}, den[] = {1000000000000ULL};
    uint64_t w[] = {1,1,1,1,1,1,1,1};
    double p, f, z[] = {0,1,0,1,1,0,1,0}, metric[] = {1};
    double spline[] = {0,0,1,1,2,4,3,9,4,16,5,25,6,36,7,49};
    double mm[] = {1,0,0,1};
    for (int family=1; family<=4; family++) {
        assert(!qm_thin_csr_u64_v1(8,1,8,y,ix,ptr,ci,gi,0,family,1,2,num,den,7,0,4,a,b));
        for (int i=0;i<8;i++) assert(a[i]+b[i]==y[i]);
    }
    assert(!qm_allocation_mc_v1(8,2,1,off,b,w,0,z,metric,0,42,0,99,4,&ge,&p));
    assert(!qm_allocation_mc_v1(8,2,2,off,b,w,2,spline,mm,0,42,0,99,4,&ge,&p));
    uint64_t fixed[] = {0,0,1,2,3,4,2,3};
    assert(!qm_conditional_pair_mc_v1(4,2,y,fixed,spline,mm,0,42,0,99,4,&ge,&p));
    assert(qm_conditional_pair_mc_v1(1,1,y,y,z,metric,0,1,0,9,1,&ge,&p)==QM_THIN_ENOTEST);
    double data[] = {0,1,3,1,6,9,2,1}, sd[] = {1}, A[8], B[8];
    double one[] = {1,1,1,1,1,1,1,1}, L[64] = {0};
    for (int i=0;i<8;i++) L[9*i]=1;
    assert(!qm_thin_gaussian_block_v1(8,data,L,.5,123,1,2,4,A,B));
    assert(!qm_thin_gaussian_diag_v1(8,1,data,sd,ci,gi,.5,123,1,4,A,B));
    for (int i=0;i<8;i++) assert(fabs(A[i]+B[i]-data[i])<1e-12);
    assert(!qm_gaussian_partial_f_v1(8,1,1,B,one,NULL,z,&f,&dn,&dd,&p));
    assert(!qm_gaussian_partial_f_v1(8,1,2,B,one,A,spline,&f,&dn,&dd,&p));
    /* Frozen PC/SV association and adjusted external treatment designs. */
    assert(!qm_gaussian_partial_f_v1(8,1,1,B,one,NULL,A,&f,&dn,&dd,&p));
    assert(!qm_gaussian_partial_f_v1(8,2,1,B,spline,A,z,&f,&dn,&dd,&p));
    assert(qm_gaussian_partial_f_v1(8,1,1,B,one,A,A,&f,&dn,&dd,&p)==QM_THIN_ENOTEST);
    assert(qm_donor_sign_v1(1,B,0,1,0,0,&ge,&p)==QM_THIN_ENOTEST);
    assert(!qm_donor_sign_v1(8,B,0,1,0,0,&ge,&p));
    assert(!qm_donor_sign_v1(8,B,0,1,0,99,&ge,&p));
    a[0] = 123;
    ix[7] = 1;
    assert(qm_thin_csr_u64_v1(8,1,8,y,ix,ptr,ci,gi,0,1,1,2,num,den,7,0,1,a,b)==QM_THIN_ECSR);
    assert(a[0]==123);
    ix[7] = 0;
    y[7] = UINT64_MAX;
    assert(qm_thin_csr_u64_v1(8,1,8,y,ix,ptr,ci,gi,0,2,1,2,num,den,7,0,1,a,b)==QM_THIN_EOVERFLOW);
    assert(a[0]==123);
    return 0;
}
"""


def sanitizers():
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        exe = str(Path(d) / "driver")
        subprocess.run(
            [
                "gcc",
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-g",
                "-O1",
                "-fopenmp",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-fno-sanitize-recover=all",
                "-no-pie",
                "-I",
                "native",
                "-x",
                "c",
                "-",
                "native/quickmaffs_thinning.c",
                "-lm",
                "-o",
                exe,
            ],
            input=DRIVER,
            text=True,
            cwd=ROOT,
            check=True,
        )
        subprocess.run([exe], check=True)
    print("ASan + UBSan driver passed")


@pytest.mark.skipif(
    not shutil.which("Rscript"), reason="requires R headers and Rscript"
)
def test_r_parity():
    # Test-only .Call adapter. Native uint64 values cross the boundary as raw bytes.
    bridge = r"""
    #include "qm_thinning.h"
    #include <Rinternals.h>
    #include <string.h>
    SEXP compare(SEXP family, SEXP raw_seed) {
        uint64_t seed;
        memcpy(&seed,RAW(raw_seed),8);
        uint32_t ci[]={4,1,9}, gi[]={3,2};
        int64_t ptr[]={0,2,4,6};
        int32_t ix[]={0,1,0,1,0,1};
        uint64_t y[]={12,0,7,123,5,88}, a[6], b[6], c[]={4,3}, d[]={1,7};
        double x[]={12,0,7,123,5,88}, sd[]={1,2}, A[6], B[6];
        int mode=asInteger(family);
        SEXP out=PROTECT(allocVector(RAWSXP,96));
        if (mode==5) {
            if (qm_thin_gaussian_diag_v1(3,2,x,sd,ci,gi,.5,seed,2,2,A,B)) error("split");
            memcpy(RAW(out),A,48); memcpy(RAW(out)+48,B,48);
        } else {
            if (qm_thin_csr_u64_v1(3,2,6,y,ix,ptr,ci,gi,0,mode,1,2,c,d,seed,2,2,a,b)) error("split");
            memcpy(RAW(out),a,48); memcpy(RAW(out)+48,b,48);
        }
        UNPROTECT(1);
        return out;
    }
    """
    home = subprocess.check_output(
        ["Rscript", "--vanilla", "-e", "cat(R.home('include'))"], text=True
    )
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        so = str(Path(folder) / "check.so")
        subprocess.run(
            [
                "gcc",
                "-std=c99",
                "-fPIC",
                "-shared",
                "-I",
                home,
                "-I",
                "native",
                "-x",
                "c",
                "-",
                "-Lnative",
                "-lquickmaffs_thinning",
                "-Wl,-rpath," + str(ROOT / "native"),
                "-o",
                so,
            ],
            input=bridge,
            text=True,
            check=True,
            cwd=ROOT,
        )
        r = """dyn.load(commandArgs(TRUE)[1])
        for(i in 1:5) cat(paste(as.character(.Call("compare",i,as.raw(rep(255,8)))),collapse=""),"\\n",sep="")"""
        rows = subprocess.check_output(
            ["Rscript", "--vanilla", "-e", r, so], text=True
        ).splitlines()
        assert len(rows) == 5
        y = [[12, 0], [7, 123], [5, 88]]
        opts = {
            "cell_ids": [4, 1, 9],
            "gene_ids": [3, 2],
            "seed": 2**64 - 1,
            "split_id": 2,
        }
        for family, row in zip([*th._FAMILY, "gaussian"], rows):
            if family == "gaussian":
                f = th.thin_gaussian(y, noise_sd=[1, 2], **opts)
            else:
                size = [4, (3, 7)] if family.startswith("nb") else None
                f = th.thin_counts(y, family=family, size=size, **opts)
            assert bytes.fromhex(row) == f.discovery.tobytes() + f.inference.tobytes()


def test_golden_vectors():
    for domain, values in enumerate(
        (
            "b639a9d0093cf47a 31d09dd6cbf449da dd08513d30dea952 f34df8341dd77e64",
            "0bd2c752fb42e55e 2591560075e999c0 dc0abbbd5d27b9ae dca10b16574d8359",
        ),
        1,
    ):
        x = np.empty(4, np.uint64)
        th._call("rng_vector", 0, domain, 0, 0, 0, 4, x)
        assert x.tolist() == [int(v, 16) for v in values.split()]
    assert th.thin_counts([[12]]).discovery.item() == 8
    assert th.thin_counts([[12]], family="nb_known", size=4).discovery.item() == 4


@pytest.mark.parametrize(
    "family,size",
    [
        ("poisson", None),
        ("nb_known", (1, 10**9)),
        ("nb_plugin", 4),
        ("binomial_conditional", None),
    ],
)
def test_invariance(family, size):
    y = np.random.default_rng(42).poisson(3, (131, 7))
    opts = {
        "family": family,
        "size": size,
        "rho": (7, 20),
        "seed": 2**64 - 1,
        "split_id": 2**32 - 1,
    }
    f = th.thin_counts(y, **opts)
    assert np.array_equal(f.discovery + f.inference, y)
    if family == "nb_plugin":
        assert f.receipt["split_mode"] == "approximate"
    for nt in (1, 2, 4, 8, 16):
        g = th.thin_counts(
            y[::-1, ::-1],
            cell_ids=np.arange(131)[::-1],
            gene_ids=np.arange(7)[::-1],
            n_threads=nt,
            **opts,
        )
        assert np.array_equal(g.discovery[::-1, ::-1], f.discovery)
    for trans in (0, 1):
        v = y.T if trans else y
        row, col = np.nonzero(v)
        ptr = np.r_[0, np.cumsum(np.bincount(row, minlength=len(v)))]
        h = th.thin_csr(
            v[row, col],
            col,
            ptr,
            v.shape,
            **opts,
            orientation="genes_by_cells" if trans else "cells_by_genes",
        )
        assert np.array_equal(
            h.discovery, (f.discovery.T if trans else f.discovery)[row, col]
        )
    assert th.thin_csr([], [], [0, 0], (1, 3), **opts).discovery.size == 0


@pytest.mark.parametrize("chunk", [1, 127, 4096, 65536])
def test_stream(chunk):
    from quickmaffs.streaming import ChunkedCSRStream

    y = np.random.default_rng(SEED).poisson(1.0, (139, 4))
    raw = ChunkedCSRStream.from_csr(y.T, chunk_cells=chunk)
    f = th.thin_stream(raw, family="nb_known", size=3)
    ref = th.thin_counts(y, family="nb_known", size=3)
    for stream, expect in zip(f, ref):
        for _ in range(2):
            start = 0
            for csr, _ in stream:
                rows = np.repeat(np.arange(4), np.diff(csr.indptr))
                assert np.array_equal(csr.data, expect[start + csr.indices, rows])
                start += csr.shape[1]
            assert start == len(y)


@pytest.mark.parametrize("value", [-1, 1.2, float("nan"), np.inf, 2**64, -np.inf])
def test_bad_counts(value):
    with pytest.raises((ValueError, OverflowError)):
        th.thin_counts([[value]])


def test_validation():
    for kwargs in (
        {"seed": -1},
        {"split_id": 2**32},
        {"rho": 1},
        {"cell_ids": [1, 1]},
        {"gene_ids": [2**32]},
        {"n_threads": 0},
        {"seed": 2**64},
    ):
        with pytest.raises((ValueError, OverflowError)):
            th.thin_counts([[1], [2]], **kwargs)
    with pytest.raises(ValueError):
        th.thin_counts([[2**53 + 1, 0.0]])
    for ix, ptr in (([1, 1], [0, 2]), ([0, 2], [0, 2]), ([0, 1], [0, 4])):
        with pytest.raises(ValueError):
            th.thin_csr([1, 1], ix, ptr, (1, 2))
    with pytest.raises(OverflowError):
        th.thin_counts([[2**63]], family="nb_known", size=4)
    with pytest.raises(ValueError):
        th.thin_gaussian([[1, 2]], chol=[[1, 0.5], [0, 1]])


def test_exact_orbits_and_urn():
    from fractions import Fraction as Q
    from math import comb

    checked = 0
    for u in range(13):
        for v in range(u, 13):
            for a in range(u + 1):
                for b in range(a, v + 1):
                    ratio = Q(b <= u)
                    if b <= u:
                        for k in range(a, b):
                            ratio *= Q(u - k, v - k)
                    assert ratio == Q(comb(v, a) * comb(u, b), comb(u, a) * comb(v, b))
                    checked += 1
    assert checked == 3185
    for rho in (Q(1, 5), Q(1, 2), Q(4, 5)):
        for size in (Q(1, 10), Q(1), Q(4)):
            probs = [Q(1)]
            for k in range(32):
                new = [Q(0)] * (k + 2)
                for j, prob in enumerate(probs):
                    success = (rho * size + j) / (size + k)
                    new[j] += prob * (1 - success)
                    new[j + 1] += prob * success
                probs = new

                def rising(x, n):
                    from math import prod

                    return prod(x + i for i in range(n))

                expected = [
                    comb(k + 1, j)
                    * rising(size * rho, j)
                    * rising(size * (1 - rho), k + 1 - j)
                    / rising(size, k + 1)
                    for j in range(k + 2)
                ]
                assert probs == expected


def test_nb_covariance():
    rng = np.random.default_rng(SEED)
    y = rng.negative_binomial(2, 2 / 7, (100000, 1))
    for size, expected in [(2, 0), (8, 1.0), (0.5, -1.0), (None, 1.0)]:
        f = th.thin_counts(
            y,
            family="binomial_conditional" if size is None else "nb_known",
            size=size,
            seed=SEED,
        )
        cov = np.cov(f.discovery.ravel(), f.inference.ravel())[0, 1]
        assert abs(cov) < 0.1 if expected == 0 else expected * cov > 1
        if size == 2:
            assert abs(f.inference.var() - 8.75) < 0.2


def test_allocation_reference():
    # Three draws to one of three cells. Extremes 0,2,3 all count (15/27).
    kw = {"donors": [0] * 3, "draws": 50000, "seed": SEED}
    r = th.allocation_test([2, 1, 0], [1, 0, 0], **kw)
    assert abs(r["p_value"] - 15 / 27) < 0.01
    assert (
        th.allocation_test(
            [1, 0, 0, 0],
            [[1, 0], [-1, 0], [0, 1e-8], [0, -1e-8]],
            donors=[0] * 4,
            draws=100,
        )["p_value"]
        == 1
    )
    # Two equal unit NB sizes give a uniform allocation on 0..4.
    r = th.allocation_test([0, 4], [1, 0], donors=[0, 0], inference_size=1, draws=50000)
    assert abs(r["p_value"] - 0.4) < 0.01
    assert not th.allocation_test([0, 0], [0, 1], donors=[0, 0])["testable"]
    with pytest.raises(ValueError):
        th.allocation_test(
            [1, 0], [0, 1], donors=[0, 0], exposure=[1, 2], inference_size=1
        )


def test_conditional_pairs():
    # Crossed assignment has w1/w0=1/3 and the larger squared residual.
    kw = {"donors": [1, 1], "exchangeable": True, "draws": 50000, "seed": SEED}
    for nt in [1, 4]:
        r = th.conditional_pairs([3, 1], [0, 1], [1, 0], n_threads=nt, **kw)
        assert abs(r["p_value"] - 0.25) < 0.01
        if nt == 1:
            ref = r
        assert r == ref
    with pytest.raises(ValueError):
        th.conditional_pairs([3, 1], [0, 1], [1, 0], exchangeable=True, donors=[1, 2])
    assert not th.conditional_pairs([0, 0], [0, 0], [1, 0], **kw)["testable"]


def test_gaussian_designs():
    rng = np.random.default_rng(SEED)
    f = th.thin_gaussian(rng.normal(size=(128, 4)), noise_sd=1, conditional=True)
    t = f.discovery[:, 0]
    design = th.manifold_design(t, t > 0)
    assert set(design) == {"global", "shape", "branch"}
    for d in design.values():
        assert th.gaussian_test(f.inference[:, 1], d, a=f.discovery[:, 1])["testable"]
    assert not th.gaussian_test(f.inference[:, 0], th.freeze(t), a=t)["testable"]
    assert not th.gaussian_test(t, th.cluster_design([1] * len(t)))["testable"]
    z = np.array([0, 0, 1, 1])
    assert not th.gaussian_test([0, 1, 2, 3], th.freeze(z), a=1 + 2.0**-46 * z)[
        "testable"
    ]
    d = th.factor_design(t, treatment=np.arange(128) % 2)
    digest = d.digest
    with pytest.raises(ValueError):
        f.inference[:] = 0
    assert d.digest == digest and not d.z.flags.writeable
    assert not th.gaussian_test(np.zeros_like(f.inference[:, 0]), d)["testable"]
    with pytest.raises(TypeError):
        f.receipt["seed"] = 1


def test_gaussian_f_and_block():
    r = th.gaussian_test([1, 2, 3, 5], th.cluster_design([0, 0, 1, 1]))
    assert r["f_stat"] == pytest.approx(5)
    assert r["p_value"] == pytest.approx(1 - np.sqrt(5 / 7))
    L = np.array([[1.0, 0], [0.8, 0.6]])
    f = th.thin_gaussian([[1.0, 2.0]], chol=L)
    assert np.allclose(f.discovery + f.inference, [[1.0, 2.0]])
    rng = np.random.default_rng(1)
    b, a, z = rng.normal(size=(3, 30))
    d = th.freeze(z)
    s = np.arange(1.0, 31)
    r = th.gaussian_test(b, d, a=a, chol_shape=np.diag(s))
    null = np.column_stack((np.ones(30), a)) / s[:, None]
    full = np.column_stack((null, z / s))
    rss = [np.linalg.lstsq(x, b / s, rcond=None)[1][0] for x in (null, full)]
    assert r["f_stat"] == pytest.approx(27 * (rss[0] / rss[1] - 1))


def test_donors_and_multiplicity():
    train, val = th.donor_holdout([0, 0, 1, 2, 3], [0, 1])
    assert train.tolist() == [0, 1, 2] and val.tolist() == [3, 4]
    assert (
        th.donor_replication(np.ones(10), sign_invariant=True)["p_replication"]
        == 1 / 512
    )
    assert not th.donor_replication([1], sign_invariant=True)["testable"]
    with pytest.raises(ValueError):
        th.donor_replication([1, 2], sign_invariant=False)
    assert np.allclose(th.adjust([0.01, 0.04, np.nan]), [0.03, 0.08, 1])
    assert np.allclose(th.adjust([0.01, 0.04], "by"), [0.03, 0.06])
    assert th.merge_splits([0.01] * 8) == pytest.approx(0.2)
    assert th.merge_splits([0.01] * 8, "quantile") == pytest.approx(0.02)


def adversarial():
    """One prespecified null gene, 10,000 independent rows of 256 observations.
    Other genes are immaterial to these deliberately gene-driven selectors.
    """
    from math import comb

    from quickmaffs.multicontrast import f_sf

    rng = np.random.default_rng(SEED)
    reps, n = 10000, 256

    def rates(tag, p):
        print(tag, (p <= 0.05).sum(), (p <= 0.01).sum(), np.isnan(p).sum())

    def simple(y, z):
        x = y - y.mean(1, keepdims=True)
        z = z - z.mean(1, keepdims=True)
        with np.errstate(invalid="ignore"):
            ss = (x * z).sum(1) ** 2 / (z * z).sum(1)
        return f_sf((n - 2) * ss / ((x * x).sum(1) - ss), 1, n - 2)

    sigma = rng.uniform(0.25, 4.0, (reps, 1))
    y = rng.normal(size=(reps, n)) * sigma
    f = th.thin_gaussian(y, noise_sd=1, conditional=True, seed=SEED)
    rates("N02 wrong independent", simple(f.inference, f.discovery > 0))
    p = np.array(
        [
            th.gaussian_test(b, th.cluster_design(a > 0), a=a)["p_value"]
            for a, b in zip(f.discovery, f.inference)
        ]
    )
    rates("N02 conditional", p)
    for corr in (0.3, 0.8):
        # Second gene correlated with the first. Inject Cholesky-shaped
        # noise via two shared native independent standard normal streams.
        y = rng.normal(size=(reps, n))
        second = corr * y + np.sqrt(1 - corr**2) * rng.normal(size=y.shape)
        a, b, _ = th.thin_gaussian(y, noise_sd=1, seed=SEED, split_id=3)
        other = th.thin_gaussian(second, noise_sd=1, seed=SEED, split_id=4)
        rates(("N03 diag", corr), simple(b, other.discovery > 0))
        shaped = (
            0.5 * second
            + corr * (a - y * 0.5)
            + np.sqrt(1 - corr**2) * (other.discovery - 0.5 * second)
        )
        rates(("N03 shaped", corr), simple(b, shaped > 0))

    # Compare paired held-out sums at fixed high/low discovery ranks.
    # Exact two-sided binomial sign test, ties dropped.
    tails = np.ones((17, 17))
    for d in range(1, 17):
        for j in range(d + 1):
            tails[d, j] = min(
                1, 2 * sum(comb(d, i) for i in range(min(j, d - j) + 1)) / 2**d
            )

    def signs(f):
        w = np.where(
            f.discovery.reshape(-1, 16, 16).argsort(2).argsort(2) < 8, -1.0, 1.0
        )
        diff = (f.inference.reshape(-1, 16, 16) * w).sum(2)
        return tails[(diff != 0).sum(1), (diff > 0).sum(1)]

    for i, mean in enumerate((0.05, 0.2, 1, 5, 20)):
        y = rng.poisson(mean, (reps, n))
        rates(("N04", mean), signs(th.thin_counts(y, seed=SEED, split_id=i)))
    for i, alpha in enumerate((0.01, 0.1, 0.5, 1, 2)):
        y = rng.negative_binomial(1 / alpha, 1 / (1 + 5 * alpha), (reps, n))
        for method, size in (("binomial_conditional", None), ("nb_known", 1 / alpha)):
            fold = th.thin_counts(y, seed=SEED, split_id=i, family=method, size=size)
            rates(("N05", alpha, method), signs(fold))
            if method == "binomial_conditional" and alpha == 0.5:
                pairs = np.repeat(np.arange(16), 16)
                p = [
                    th.conditional_pairs(
                        row,
                        a,
                        a >= 2,
                        donors=pairs,
                        exchangeable=True,
                        seed=SEED,
                        split_id=j,
                        draws=199,
                    )["p_value"]
                    for j, (row, a) in enumerate(zip(y, fold.discovery))
                ]
                rates("N05 weighted", np.array(p))
        if alpha == 0.5:
            for ratio in (0.25, 0.5, 2, 4):
                approx = th.thin_counts(
                    y, family="nb_plugin", size=1 / (alpha * ratio), seed=SEED
                )
                assert approx.receipt["split_mode"] == "approximate"
                rates(("N06", ratio), signs(approx))
    # Transfer to independent donors. Cell-level means simulated directly
    # using the exact Gaussian sampling distribution given cluster sizes.
    for d in (8, 16, 32):
        for icc in (0.1, 0.3, 0.6):
            for ratio in (1, 10, 50):
                sizes = np.full(d, 64)
                sizes[0] *= ratio
                x = rng.normal(size=(reps, d)) * np.sqrt(icc + (1 - icc) / sizes)
                t = np.sum(x, 1) ** 2 / np.sum(x * x, 1)
                rates(
                    ("N07/08 donor GLS", d, icc, ratio),
                    f_sf((d - 1) * t / (d - t), 1, d - 1)
                    if ratio == 1
                    else _known_z(x / np.sqrt(icc + (1 - icc) / sizes)),
                )
    # Exponential Matern (nu=1/2) on a 16 by 16 grid.
    grid = np.indices((16, 16)).reshape(2, -1)
    dist = np.sqrt(((grid[:, :, None] - grid[:, None, :]) ** 2).sum(0))
    for r in (0, 2, 4, 8):
        L = np.linalg.cholesky(np.exp(-dist / r) if r else np.eye(n))
        y = rng.normal(size=(reps, n))
        noise = th.thin_gaussian(y, noise_sd=1, seed=SEED, split_id=9)
        z = ((noise.discovery @ L.T) > 0).astype(float)
        # Whiten both design columns. Remove the whitened intercept.
        inv = np.linalg.inv(L)
        intercept = inv @ np.ones(n)
        Q = np.linalg.qr(np.column_stack((intercept, np.ones(n))))[0]
        # Householder mapping of whitened intercept to the constant vector.
        v = Q[:, 0] - np.ones(n) / np.sqrt(n)
        h = np.eye(n) - 2 * np.outer(v, v) / (v @ v)
        rates(("N09 block", r), simple(noise.inference @ h, z @ inv.T @ h))
    y = rng.normal(size=(reps, n))
    a, b, _ = th.thin_gaussian(y, noise_sd=1, seed=SEED, split_id=10)
    p = []
    for i in range(reps):
        u = a[i] * rng.choice([-1, 1])
        branch = u > rng.uniform(-0.5, 0.5)
        p.append(
            th.gaussian_test(b[i], th.manifold_design(u, branch)["global"])["p_value"]
        )
    rates("N10 branch", np.array(p))
    censored = y.copy()
    censored[rng.random(y.shape) < 1 / (1 + np.exp(y))] = np.nan
    with pytest.raises(ValueError):
        th.thin_gaussian(censored, noise_sd=1)
    print("N12 MNAR refused")
    # Full matrix QC and HVG ranking deliberately peek at B.
    keep = y > -0.5
    labels = (a > 0) * keep
    rates("N13 full QC", simple(b, labels))
    rates("N13 A only", simple(b, a > 0))
    other = rng.normal(size=y.shape)
    rates("N14 included", simple(y, y + other > 0))
    rates("N14 excluded", simple(y, other > 0))


def _known_z(x):
    from math import erfc

    return np.array([erfc(abs(z) / np.sqrt(2)) for z in x.sum(1) / np.sqrt(x.shape[1])])


def secondary_cohorts():
    import h5py
    import pandas as pd

    results = []
    for channel in (1, 2):
        with h5py.File(
            V / f"poc4_a549_perturb/GSE337804_A549_ch_{channel}.RDS.h5ad"
        ) as f:
            labels = f["obs/sgrna_symbol"][:]
            names = f["raw/var/_index"][:]
            targets, sizes = np.unique(labels, return_counts=True)
            targets = targets[(sizes >= 20) & np.isin(targets, names)]
            ctrl = labels == b"non-targeting"
            a, b = _panel(f["raw/X"], names, [s.decode() for s in targets], chunk=1024)
            print(
                "A549",
                channel,
                ctrl.sum(),
                len(targets),
                "target cells",
                np.isin(labels, targets).sum(),
            )
            row = {}
            for j, target in enumerate(targets):
                select = labels == target
                row[target] = [
                    x[select, j].mean() - x[ctrl, j].mean() for x in (a + b, b)
                ]
            results.append(row)
    shared = sorted(results[0].keys() & results[1].keys())
    x, y = [np.stack([r[t] for t in shared]) for r in results]
    print(
        "A549 shared",
        len(shared),
        "negative both",
        ((x < 0) & (y < 0)).sum(0),
        "same sign",
        (x * y > 0).sum(0),
        "r",
        [_corr(x[:, j], y[:, j]) for j in range(2)],
    )
    path = (
        V / "poc7_cptac_proteomics/data/luad_cptac_2020/data_protein_quantification.txt"
    )
    raw = pd.read_csv(path, sep="\t", index_col=0)
    complete = raw.dropna().to_numpy(float).T
    print(
        "LUAD", raw.shape, "missing", raw.isna().sum().sum(), "complete", complete.shape
    )
    with pytest.raises(ValueError):
        th.thin_gaussian(raw.to_numpy(float), noise_sd=1)
    # Continuous sensitivity check, no certification on selected complete cases.
    y = complete[:, :128]
    f = th.thin_gaussian(y, noise_sd=1, conditional=True, seed=SEED)
    for label, disc, test, a in (
        ("reuse", y, y, None),
        ("split", f.discovery, f.inference, f.discovery),
    ):
        p = _pvalues(test, th.factor_design(_pc(disc, 3)), a)
        print(
            "LUAD exploratory",
            label,
            np.nanmin(p),
            (p < 0.05).sum(),
            (th.adjust(p) < 0.05).sum(),
        )
    with h5py.File(
        V / "cosmx_gastric_gse308624/GSE308624_gastric_cancer_smi.h5ad"
    ) as f:
        x = f["X"]
        values = x["data"][:10000] if hasattr(x, "keys") else x[:10]
        print("gastric fractional", (values != values.astype(int)).sum(), values.size)
        with pytest.raises(ValueError):
            th.thin_counts(values.reshape(-1, 1))


def _injected(label, ids, exposure, score):
    """S06. Generate Poisson panels by exact donor x arm aggregation.
    Each cell keeps its observed library exposure. Zero exposure contributes zero.
    """
    rng = np.random.default_rng(SEED)
    _, group = np.unique(ids, return_inverse=True)
    e = np.column_stack(
        [np.bincount(group, weights=exposure * (score == arm)) for arm in (-1, 1)]
    )
    eligible = np.all(e > 0, axis=1)
    e = e[eligible]
    # Constant fitted baseline = one transcript per average observed library.
    # Test 8 balanced markers and 56 negative controls under signed 2x effects.
    e = e / exposure.mean()
    truth = np.arange(64) < 8
    sign = (-1.0) ** np.arange(64)
    expected = e[:, :, None] * 2 ** (
        np.array([-0.5, 0.5])[None, :, None] * (sign * truth)
    )
    y = rng.poisson(expected)
    f = th.thin_counts(y.reshape(-1, 64), seed=SEED)
    print("S06", label, len(ids), len(e), (score != 0).sum())
    for name, test in (("full", y), ("split", f.inference.reshape(y.shape))):
        pi = e[:, 1] / e.sum(1)
        total = test.sum(1)
        u = (test[:, 1] - total * pi[:, None]).sum(0)
        v = (total * (pi * (1 - pi))[:, None]).sum(0)
        # Conditional multinomial score with normal approximation, descriptive.
        from math import erfc

        p = np.array([erfc(abs(z) / np.sqrt(2)) for z in u / np.sqrt(v)])
        print(name, _power(p, truth, sign * u > 0), (th.adjust(p, "by") <= 0.05).sum())


def semi_synthetic():
    import h5py
    import pandas as pd

    prefix = str(V / "cosmx_crc_gse303070/gse303070_")
    meta = pd.read_csv(
        V.parents[1] / "vibe_mistral5_flash_gse303070/work/meta_aligned.csv",
        dtype={"Slide": str},
        usecols=[
            "nCount_RNA",
            "CenterX_global_px",
            "CenterY_global_px",
            "Donor",
            "Slide",
            "fov",
        ],
    )
    genes = Path(prefix + "union_genes.txt").read_text().splitlines()
    ix = np.memmap(prefix + "csr_indices.i32", np.int32, "r")
    y = np.memmap(prefix + "csr_data.f64", np.float64, "r")
    ptr = np.fromfile(prefix + "csr_indptr.f64", np.float64).astype(np.int64)
    section = ["Donor", "Slide", "fov"]
    coords = meta[["CenterX_global_px", "CenterY_global_px"]]
    xy = np.floor((coords - meta.groupby(section)[list(coords)].transform("min")) / 400)
    bins = meta.groupby(section + [xy.iloc[:, 0], xy.iloc[:, 1]]).ngroup().to_numpy()
    score = np.zeros(len(meta))
    for gene, sign in zip(("EPCAM", "COL1A1"), (1, -1)):
        i = genes.index(gene)
        sl = slice(ptr[i], ptr[i + 1])
        score[ix[sl]] += sign * y[sl]
    _injected(
        "CRC",
        meta.Donor.to_numpy(),
        meta.nCount_RNA.to_numpy(),
        np.sign(np.bincount(bins, score)[bins]),
    )
    for dataset, rel, panel in [
        ("BMMC", "poc6_multiome_e2g/GSE194122_multiome_BMMC.h5ad", ("HBB", "LYZ")),
        ("lupus", "poc8_streaming_atlas/lupus_1.26m.h5ad", ("CD3D", "MS4A1")),
    ]:
        with h5py.File(V / rel) as f:
            if dataset == "BMMC":
                m = f["layers/counts"]
                ids = f["obs/DonorID"][:]
                names = f["var/_index"][:13431]
            else:
                m = f["raw/X"]
                ids = f["obs/donor_id/codes"][:]
                v = f["raw/var/feature_name"]
                names = v["categories"][:][v["codes"][:]]
            pos, neg = [np.flatnonzero(names == s.encode()).item() for s in panel]
            ptr = m["indptr"][:]
            exposure, score = np.zeros(len(ids)), np.zeros(len(ids))
            for j in range(0, len(ids), 4096):
                end = min(j + 4096, len(ids))
                sl = slice(ptr[j], ptr[end])
                ix, y = m["indices"][sl], m["data"][sl]
                start = ptr[j:end] - ptr[j]
                exposure[j:end] = np.add.reduceat(y * (ix < len(names)), start)
                score[j:end] = np.add.reduceat(
                    y * ((ix == pos).astype(int) - (ix == neg)), start
                )
            _injected(dataset, ids, exposure, np.sign(score))


def test_split_workflow():
    y = np.random.default_rng(3).poisson(2, (12, 3))

    def clusters(a):
        assert not a.flags.writeable
        return th.cluster_design(a[:, 0] > 0)

    for family, size in (
        ("poisson", None),
        ("binomial_conditional", None),
        ("nb_known", 4),
    ):
        f = th.thin_counts(y, family=family, size=size)
        opts = {"donors": np.repeat([0, 1], 6), "exchangeable": True, "draws": 99}
        if size:
            with pytest.raises(ValueError):
                th.selective_de(f, clusters, inference_size=size, **opts)
            opts["inference_size"] = size // 2
        out = th.selective_de(f, clusters, **opts)
        assert out["holm"].shape == (1, 3)
        assert out["receipt"]["family_size"] == 3
    f = th.thin_gaussian(y, noise_sd=1)
    out = th.selective_de(f, lambda a: th.manifold_design(a[:, 0], a[:, 1] > 0))
    assert out["holm"].shape == (3, 3)
    assert all(f"p_{key}" in out for key in ("global", "branch", "shape"))
    f = th.thin_counts(y, family="nb_plugin", size=2)
    with pytest.raises(ValueError):
        th.selective_de(f, clusters)


def test_no_full_support_in_discovery():
    from quickmaffs.streaming import ChunkedCSRStream

    y = np.ones((2, 100))
    s = ChunkedCSRStream.from_csr(
        y, meta={"library": y.sum(0), "donor": np.arange(100)}
    )
    folds = th.thin_stream(s, metadata=["donor"])
    a, meta = next(iter(folds.discovery))
    assert list(meta) == ["donor"]
    assert np.all(a.data > 0) and len(a.data) < y.size


def additional_signals():
    """S03, S04 treatment, S05, 500 independent panels each."""
    from math import comb

    from quickmaffs.multicontrast import f_sf

    rng = np.random.default_rng(SEED)
    n, g, m = 256, 128, 12
    truth = np.arange(g) < m

    def score(y, design):
        Q = np.linalg.qr(design.x0)[0]
        resid = y - Q @ (Q.T @ y)
        z = design.z - Q @ (Q.T @ design.z)
        q = np.linalg.qr(z)[0]
        ss = np.sum((q.T @ resid) ** 2, axis=0)
        df = n - Q.shape[1] - q.shape[1]
        p = f_sf(
            ss / np.maximum(np.sum(resid**2, axis=0) - ss, 1e-15) * df / q.shape[1],
            q.shape[1],
            df,
        )
        return _power(p, truth, np.ones(g, bool))[:3]

    out = []
    grid = np.indices((8, 8)).reshape(2, -1)
    dist = np.sqrt(((grid[:, :, None] - grid[:, None, :]) ** 2).sum(0))
    L = np.linalg.cholesky(np.exp(-dist / 2))
    boundary = (grid[0] - 3.5) / 3.5
    weights = np.stack((boundary, np.exp(-(boundary**2) / 0.05)), axis=1)
    weights -= weights.mean(0)
    weights /= weights.std(0)
    tails = np.array(
        [
            min(1, 2 * sum(comb(32, i) for i in range(min(j, 32 - j) + 1)) / 2**32)
            for j in range(33)
        ]
    )
    for i in range(500):
        # External noisy coordinates, selected using the discovery measurements.
        t = rng.random(n)
        side = (rng.random(n) > 0.5) * 2 - 1
        branch = side * (t > 0.5)
        shape = np.column_stack((branch, t - 0.5, branch * (t - 0.75)))
        shape /= shape.std(0)
        y = rng.normal(size=(n, g))
        y[:, :m] += np.repeat(shape, 4, axis=1)
        a, b, _ = th.thin_gaussian(y, noise_sd=1, seed=SEED, split_id=i + 500)
        u = a[:, 4:8].mean(1)
        arm = (a[:, :4].mean(1) > 0) & (u > 0)
        branch_power = score(b, th.manifold_design(u, arm)["global"])
        latent = rng.normal(size=n)
        treatment = (latent + rng.normal(size=n) > 0).astype(float)
        y = rng.normal(size=(n, g)) + latent[:, None]
        y[:, :m] += treatment[:, None]
        a, b, _ = th.thin_gaussian(y, noise_sd=1, seed=SEED, split_id=i + 1000)
        nuisance = _pc(a)
        treatment_power = score(b, th.factor_design(nuisance, treatment=treatment))
        oracle = score(y, th.factor_design(latent, treatment=treatment))
        # Independent donor fields. Known shape permits an independent split
        # in whitened coordinates. Estimate both trends per section.
        y = L @ rng.normal(size=(32, 64, g))
        y[:, :, :m] += np.repeat(weights, 6, axis=1)
        x = np.linalg.solve(L, y)
        a, b, _ = th.thin_gaussian(
            x.reshape(-1, g), noise_sd=1, seed=SEED, split_id=i + 1500
        )
        z = np.linalg.solve(L, np.column_stack((np.ones(64), weights)))
        coef = np.linalg.pinv(z)[1:]
        pick = np.abs(coef @ a.reshape(32, 64, g).mean(0)).argmax(0)
        vals = (coef @ b.reshape(32, 64, g))[:, pick, np.arange(g)]
        p = tails[(vals > 0).sum(0)]
        spatial_power = _power(p, truth, vals.mean(0) > 0)
        sigma = np.sqrt(0.5 * (coef**2).sum(1)[pick])
        from math import erfc

        section_p = np.array([erfc(abs(v) / np.sqrt(2)) for v in vals[0] / sigma])
        section = _power(section_p, truth, vals[0] > 0)
        out.append(
            branch_power + treatment_power + oracle + spatial_power + section[:3]
        )
    print(
        "S03 treatment oracle spatial section",
        np.nanmean(out, 0),
        np.nanstd(out, 0) / np.sqrt(500),
    )


def stability():
    rng = np.random.default_rng(SEED)
    for rho in (0.2, 0.35, 0.5, 0.65, 0.8):
        for n, g in ((256, 128), (256, 512), (1024, 128), (1024, 512)):
            y = rng.normal(size=(n, g))
            p = []
            for i in range(8):
                f = th.thin_gaussian(y, noise_sd=1, rho=rho, seed=SEED, split_id=i)
                labels = _kmeans(_structure(f.discovery))
                p.append(_pvalues(f.inference, th.cluster_design(labels)))
            print(
                "stability",
                rho,
                n,
                g,
                (np.array(p) <= 0.05).sum(),
                (th.merge_splits(p) <= 0.05).sum(),
                (th.merge_splits(p, "quantile") <= 0.05).sum(),
            )


def _legacy_panel():
    rng = np.random.default_rng(SEED)
    y = rng.negative_binomial(10, 2 / 3, (1024, 128))
    pilot = rng.negative_binomial(10, 2 / 3, y.shape)
    return y, pilot


def _nb_lr(y, design):
    """Fixed-size NB log-likelihood ratio versus a constant, Fisher scoring."""
    from quickmaffs._special import chi2_sf

    size = 10
    X = np.column_stack((design.x0, design.z))
    beta = np.zeros((X.shape[1], y.shape[1]))
    beta[0] = np.log(y.mean(0))

    def ll(mu):
        return (y * np.log(mu) - (size + y) * np.log(size + mu)).sum(0)

    null = ll(y.mean(0))
    for _ in range(50):
        mu = np.exp(X @ beta)
        w = size / (size + mu)
        info = np.einsum("ij,ik,il->jkl", w * mu, X, X)
        step = np.linalg.solve(info, ((w * (y - mu)).T @ X)[..., None])[..., 0].T
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    assert np.abs(step).max() < 1e-6
    return chi2_sf(2 * (ll(np.exp(X @ beta)) - null), X.shape[1] - 1)


def legacy_counts():
    import quickmaffs
    from quickmaffs.plugins.manifold import run_manifold_de

    y, pilot = _legacy_panel()
    ids = np.repeat(np.arange(16), 64)

    def report(label, p):
        print(
            label,
            np.nanmin(p),
            (p <= 0.05).sum(),
            (th.adjust(p) <= 0.05).sum(),
            (th.adjust(p, "by") <= 0.05).sum(),
        )

    for method, source in (
        ("reuse", None),
        ("nb_plugin", y),
        ("nb_pilot", pilot),
        ("known", None),
    ):
        if source is not None:
            mu = source.mean(0)
            size = mu * mu / np.maximum(source.var(0) - mu, 0.01)
            f = th.thin_counts(y, family="nb_plugin", size=np.round(size, 4), seed=SEED)
            a, b = f.discovery, f.inference
        elif method == "known":
            f = th.thin_counts(y, family="nb_known", size=10, seed=SEED)
            a, b = f.discovery, f.inference
        else:
            a = b = y
        pc = _pc(np.log1p(a.astype(float)), 10)
        cluster = _kmeans(pc)
        pb = _contrast(b, ids, cluster == 1, cluster == 0)
        report(
            method + " pseudobulk",
            np.array(
                [
                    th.donor_replication(x, sign_invariant=True)["p_replication"]
                    for x in pb.T
                ]
            ),
        )
        design = np.column_stack((np.ones(len(y)), cluster))
        if source is not None:
            result = th.approximate_de(f, design, [0.0, 1.0], donors=ids, n_threads=4)
        else:
            result = quickmaffs.run_de(
                b.T.astype(float),
                design,
                np.array([0.0, 1.0]),
                clusters=ids,
                n_threads=4,
            )
        report(method + " CR2", result["p_comp"])
        if method in ("known", "reuse"):
            if method == "reuse":
                report(
                    "naive trajectory",
                    _nb_lr(y, th.manifold_design(pc[:, 0])["global"]),
                )
            donor_x = np.column_stack((np.ones(16), np.arange(16) % 2))
            m = run_manifold_de(
                b.astype(float),
                donor_x,
                np.array([0.0, 1.0]),
                ids,
                embedding=pc,
                n_threads=4,
            )
            report(method + " manifold arm omnibus", m["p_omni"])


def seurat():
    import os

    y, _ = _legacy_panel()
    f = th.thin_counts(y, family="nb_known", size=10, seed=SEED)
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        for name, a, b in (("reuse", y, y), ("known", f.discovery, f.inference)):
            cluster = _kmeans(_pc(np.log1p(a.astype(float)), 10))
            path = str(Path(folder) / "data")
            np.savetxt(path, np.column_stack((cluster, b)), fmt="%d")
            code = r"""
            suppressPackageStartupMessages(library(Seurat))
            x <- as.matrix(read.table(commandArgs(TRUE)[1]))
            y <- t(x[,-1])
            rownames(y) <- paste0("g",seq_len(nrow(y)))
            colnames(y) <- paste0("c",seq_len(ncol(y)))
            obj <- NormalizeData(CreateSeuratObject(counts=y),verbose=FALSE)
            Idents(obj) <- factor(x[,1])
            res <- FindMarkers(obj, ident.1="1", ident.2="0", test.use="wilcox",
                               logfc.threshold=0, min.pct=0, verbose=FALSE)
            p <- res$p_val
            print(c(as.character(packageVersion("Seurat")),length(p),min(p),sum(p<=.05),
                    sum(p.adjust(p,"holm")<=.05),sum(p.adjust(p,"BY")<=.05)))
            """
            print(name)
            subprocess.run(
                [os.environ.get("SEURAT_R", "Rscript"), "--vanilla", "-e", code, path],
                check=True,
            )


def sensitivity():
    """Weak-signal and replication boundaries. Fixed 100 panels per setting."""
    from math import comb

    from quickmaffs.multicontrast import f_sf

    rng = np.random.default_rng(SEED)
    g, m = 128, 12
    for effect in (0.5, 1.0, 2.0):
        curves = []
        for j in range(100):
            truth = np.arange(g) < m
            sign = (-1.0) ** np.arange(g)
            labels = rng.random(512) > 0.5
            row = []
            for mean in (0.2, 5.0):
                mu = mean * 2 ** ((labels[:, None] - 0.5) * sign * effect * truth)
                y = rng.negative_binomial(10, 10 / (10 + mu))
                f = th.thin_counts(y, family="nb_known", size=10, seed=SEED, split_id=j)
                disc = _structure(np.log1p(f.discovery.astype(float)))
                axis = disc[:, 0]
                for d in (8, 16, 32):
                    ranks = axis.reshape(d, -1).argsort(1).argsort(1)
                    s = (
                        np.where(ranks < 256 // d, -1.0, 1.0)[:, None, :]
                        @ f.inference.reshape(d, -1, g)
                    )[:, 0]
                    pos = (s > 0).sum(0)
                    trials = (s != 0).sum(0)
                    p = np.array(
                        [
                            min(
                                1.0,
                                2
                                * sum(comb(int(n), i) for i in range(min(k, n - k) + 1))
                                / 2 ** int(n),
                            )
                            for k, n in zip(pos, trials)
                        ]
                    )
                    row.append((th.adjust(p, "by")[truth] <= 0.05).mean())
            factors = rng.normal(size=(512, 3))
            y = rng.normal(size=(512, g))
            y[:, : 3 * m] += effect * np.repeat(factors, m, axis=1) * sign[: 3 * m]
            f = th.thin_gaussian(y, noise_sd=1, seed=SEED, split_id=j)
            q = np.linalg.qr(_structure(f.discovery)[:, :3])[0]
            b = f.inference - f.inference.mean(0)
            ss = ((q.T @ b) ** 2).sum(0)
            p = f_sf(ss / 3 * 508 / ((b * b).sum(0) - ss), 3, 508)
            row.append((th.adjust(p, "by")[: 3 * m] <= 0.05).mean())
            curves.append(row)
        print("sensitivity", effect, np.mean(curves, axis=0))


def _paired_omnibus(x, basis):
    """Conditional quadratic tail bound for independent, exchangeable pairs.

    Under the null, condition on the unordered held-out counts in each
    consecutive within-donor pair. Differences have independent fair signs.
    U=sum(s_i v_i), V=sum(v_i v_i'), T=U' V^+ U. For h in (0,1), integrate
    cosh(t) <= exp(t^2/2) with t=sqrt(h) g' V^(-1/2) v_i over a standard
    normal g. E exp(h T/2) <= (1-h)^(-k/2). Optimise the tail bound for
    the fixed observed threshold, h=1-k/T. k may upper-bound rank.
    """
    x = np.asarray(x, float)
    diff = x[::2] - x[1::2]
    z = basis[::2] - basis[1::2]
    k = z.shape[1]
    u = diff.T @ z
    v = ((diff * diff).T @ (z[:, :, None] * z[:, None, :]).reshape(len(z), -1)).reshape(
        -1, k, k
    )
    stat = np.einsum("gi,gij,gj->g", u, np.linalg.pinv(v, hermitian=True), u)
    ratio = np.maximum(1.0, stat / k)
    return np.exp(0.5 * k * (np.log(ratio) + 1 - ratio)), u


def omnibus_power():
    """Paired validation with actual clusters and natural spline omnibus.
    Same null panel within a replicate across the two signal models.
    """
    rng = np.random.default_rng(SEED + 80)
    n, g, m = 2048, 512, 51
    sign = (-1.0) ** np.arange(g)
    truth = np.arange(g) < m
    results = []
    for i in range(500):
        t = rng.random(n)
        cluster = (rng.random(n) > 0.5).astype(float)
        curve = np.column_stack(
            (t - 0.5, np.sin(2 * np.pi * t), np.exp(-((t - 0.5) ** 2) / 0.02))
        )
        curve -= curve.mean(0)
        curve /= curve.std(0)
        signals = np.column_stack(
            ((cluster[:, None] - 0.5) * sign[:m], curve[:, np.arange(m) % 3] * sign[:m])
        )
        mu = 5 * 2**signals
        y = np.column_stack(
            (
                rng.negative_binomial(10, 10 / (10 + mu)),
                rng.negative_binomial(10, 2 / 3, (n, g - m)),
            )
        )
        folds = th.thin_counts(y, family="nb_known", size=10, seed=SEED, split_id=i)
        row = []
        for model in range(2):
            indices = np.r_[model * m : (model + 1) * m, 2 * m : g + m]
            a = folds.discovery[:, indices].astype(float)
            pcs = _structure(np.log1p(a))
            if model == 0:
                estimated = _kmeans(pcs).astype(float)
                if _corr(estimated, cluster) < 0:
                    estimated = 1 - estimated
                designs = (th.cluster_design(estimated), th.cluster_design(cluster))
            else:
                u = pcs[:, 0].argsort().argsort() / n
                designs = (
                    th.manifold_design(u)["global"],
                    th.manifold_design(t)["global"],
                )
            for data, d in zip((folds.inference, y), designs):
                p, score = _paired_omnibus(data[:, indices], d.z)
                row.append(
                    _power(p, truth, score[:, 0] * sign > 0)[: 3 if model else 4]
                )
        results.append(np.concatenate(row))
        if i + 1 in (1, 20, 100, 250, 500):
            print(
                "omnibus",
                i + 1,
                np.mean(results, 0),
                np.std(results, 0) / np.sqrt(i + 1),
            )


def test_wrapper_whitening_and_global_mc_ids():
    y = np.arange(16.0).reshape(8, 2)
    d = th.cluster_design(np.arange(8) % 2)
    L = np.kron(np.linalg.cholesky(np.eye(8) + 0.3), np.eye(2))
    f = th.thin_gaussian(y, chol=L)
    with pytest.raises(ValueError):
        th.selective_de(f, lambda a: d)
    r = th.selective_de(f, lambda a: d, block_chol=L)
    assert r["p_cluster"][0] == pytest.approx(
        th.gaussian_test(f.inference[:, 0], d, chol_shape=L[::2, ::2])["p_value"]
    )
    L[1, 0] = 0.5
    with pytest.raises(ValueError):
        th.selective_de(
            th.thin_gaussian(y, chol=L, conditional=True), lambda a: d, block_chol=L
        )
    records = []
    for idx in ([0, 1], [1, 0]):
        f = th.thin_counts(y[:, idx], gene_ids=np.array([98, 42])[idx])
        records.append(th.selective_de(f, lambda a: d, donors=np.zeros(8), draws=99))
    assert np.array_equal(records[0]["p_cluster"], records[1]["p_cluster"][::-1])


def paired_be(reps=500):
    """Paired full-versus-split BE including all zero-dimension decisions."""
    code = r"""
    suppressPackageStartupMessages(library(sva))
    setwd(commandArgs(TRUE)[1])
    mod <- cbind(1, rep(0:1,128))
    for(j in 0:(2*as.integer(commandArgs(TRUE)[2])-1)) {
        Y <- matrix(readBin(paste0(j,".bin"),numeric(),256*128),256,byrow=TRUE)
        k <- num.sv(t(Y),mod,method="be",B=20,seed=20261225)
        write(k,paste0(j,".k"))
        if (k > 0) {
            pc <- svd(qr.resid(qr(mod),Y),nu=k,nv=0)$u
            set.seed(20261225)
            sv <- sva(t(Y),mod,n.sv=k)$sv
            write.table(cbind(pc,sv),paste0(j,".txt"),row.names=FALSE,col.names=FALSE)
        }
    }
    """
    rng = np.random.default_rng(SEED)
    base = np.column_stack((np.ones(256), np.arange(256) % 2))
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        data = []
        for i in range(reps):
            y = rng.standard_normal((256, 128))
            f = th.thin_gaussian(y, noise_sd=1, seed=SEED, split_id=i)
            for disc, test in ((y, y), (f.discovery, f.inference)):
                disc.tofile(Path(folder) / f"{len(data)}.bin")
                data.append(test)
        subprocess.run(
            ["Rscript", "--vanilla", "-e", code, folder, str(reps)],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        totals = np.zeros((2, 2, 7), int)
        for j, test in enumerate(data):
            k = int((Path(folder) / f"{j}.k").read_text())
            if j < 24:
                print("pair", j // 2, j % 2, k)
            if k:
                scores = np.loadtxt(Path(folder) / f"{j}.txt", ndmin=2)
                for method, z in enumerate(np.split(scores, 2, axis=1)):
                    p = _pvalues(test, th.factor_design(z, x0=base))
                    hits = (
                        (p <= 0.05).sum(),
                        (th.adjust(p) <= 0.05).sum(),
                        (th.adjust(p, "by") <= 0.05).sum(),
                    )
                    totals[j % 2, method] += [
                        1,
                        p[0] <= 0.05,
                        p[0] <= 0.01,
                        hits[1] > 0,
                        *hits,
                    ]
                    if j < 24:
                        print(*hits)
        print("paired BE", reps, totals)


def donor_null():
    """N14. Learn a classifier threshold on training donors, then compare
    its use on held-out donors with and without the tested feature.
    """
    rng = np.random.default_rng(SEED)
    ids = np.repeat(np.arange(32), 64)
    train, valid = th.donor_holdout(ids, range(16))
    y = rng.normal(size=(len(ids), 2))
    assert len(train) == len(valid)
    totals = np.zeros((2, 3), int)
    for i in range(10000):
        y[:] = rng.normal(size=y.shape)
        for j, contrast in enumerate(([1.0, 1.0], [0.0, 1.0])):
            score = y @ contrast
            cut = np.median(score[train])
            select = (score[valid] > cut).reshape(16, 64)
            x = y[valid, 0].reshape(16, 64)
            num = select.sum(1)
            delta = (select * x).sum(1) / num - ((~select) * x).sum(1) / (64 - num)
            # Under the external-only rule these Gaussian donor differences
            # have independent fair signs. The first rule deliberately leaks.
            res = th.donor_replication(
                delta, sign_invariant=True, draws=199, seed=SEED, split_id=i
            )
            p = res["p_replication"]
            totals[j] += [p <= 0.05, p <= 0.01, not res["testable"]]
    print("N14 transferred", totals)


def test_exact_small_orbit_and_randomisation_streams():
    """Enumerate the eight weighted orientations outside C."""
    from itertools import product
    from math import comb

    y = np.array([2, 1, 3, 5, 5, 2])
    a = np.array([0, 1, 2, 1, 1, 2])
    z = np.array([[1.0, 0], [-1.0, 0], [0, 1], [0, -1], [1, 1], [-1, -1]])
    observed = np.sum(((y - a) @ z) ** 2)
    total = hits = 0
    for mask in product((False, True), repeat=3):
        oriented = y.copy().reshape(3, 2)
        oriented[list(mask)] = oriented[list(mask), ::-1]
        counts = oriented.ravel()
        weight = 1
        for u, v in zip(counts, a):
            weight *= comb(int(u), int(v))
        total += weight
        if np.sum(((counts - a) @ z) ** 2) >= observed:
            hits += weight
    assert 0 < hits < total
    r = th.conditional_pairs(
        y,
        a,
        z,
        donors=np.repeat(np.arange(3), 2),
        exchangeable=True,
        seed=SEED,
        draws=100000,
        n_threads=4,
    )
    assert abs(r["p_value"] - hits / total) < 0.008
    assert r["p_value"] == (r["n_ge"] + 1) / 100001
    with pytest.raises(ValueError):
        th.conditional_pairs(y, a, z, donors=[None] * 6, exchangeable=True)


def test_reinforced_allocation_is_ordered_urn():
    """Use a linear Python sampler to check native prefix-tree search bit for bit."""
    counts = np.array([1, 0, 2, 1, 2], np.uint64)
    weights = np.array([1, 3, 2, 4, 1], np.uint64)
    z = np.array([1.0, -2.0, 4.0, 6.0, 5.0])
    observed = abs(z @ counts)
    for step in (0, 3):
        hits = 0
        for draw in range(199):
            x = np.empty(12, np.uint64)
            th._call("rng_vector", SEED, 5, 42, draw, 3, len(x), x)
            it = iter(x.tolist())
            w = weights.tolist()
            stat = 0.0
            for _ in range(int(counts.sum())):
                u = next(it)
                while u < 2**64 % sum(w):
                    u = next(it)
                i = np.searchsorted(np.cumsum(w), u % sum(w), side="right")
                w[i] += step
                stat += z[i]
            hits += abs(stat) >= observed
        r = th._mc(
            "allocation_mc",
            (
                5,
                1,
                1,
                np.array([0, 5], np.int64),
                counts,
                weights,
                step,
                z,
                np.ones((1, 1)),
            ),
            3,
            SEED,
            42,
            199,
            4,
            "urn",
        )
        assert r["n_ge"] == hits


def test_pcg_limb_reference():
    """Arbitrary-precision independent transition with non-zero upper limbs."""
    seed, domain, split, cell, gene = (
        2**64 - 1,
        2**31 - 1,
        2**32 - 1,
        2**32 - 1,
        2345678901,
    )
    mask = 2**64 - 1

    def mix(s):
        z = s = (s + 0x9E3779B97F4A7C15) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return s, z ^ (z >> 31)

    h, l = domain << 32 | split, cell << 32 | gene
    s, lo = mix(mix(seed ^ h)[1] ^ l)
    hi = mix(s)[1]
    inc = ((h << 64 | l) << 1) + 1
    state = (hi << 64 | lo) + inc
    multiplier = 0x2360ED051FC65DA44385DF649FCCF645
    state = (state * multiplier + inc) % 2**128
    raw = np.empty(256, np.uint64)
    th._call("rng_vector", seed, domain, split, cell, gene, len(raw), raw)
    for v in raw.tolist():
        state = (state * multiplier + inc) % 2**128
        x = (state ^ (state >> 64)) & mask
        rot = state >> 122
        assert v == ((x >> rot) | (x << (64 - rot))) & mask


if __name__ == "__main__":
    import argparse

    jobs = {
        f.__name__: f
        for f in (
            sanitizers,
            white_noise,
            null_calibration,
            adversarial,
            stability,
            legacy_be,
            paired_be,
            donor_null,
            legacy_counts,
            seurat,
            cluster_power,
            time_power,
            factor_power,
            omnibus_power,
            additional_signals,
            sensitivity,
            atlas,
            bmmc,
            spatial,
            secondary_cohorts,
            semi_synthetic,
        )
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+", choices=jobs)
    for job in parser.parse_args().jobs:
        jobs[job]()
