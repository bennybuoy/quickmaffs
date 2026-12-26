"""Track 21B regression and local specimen-matched validation gates."""
import ctypes as ct
import gzip
from functools import lru_cache
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from quickmaffs import joint_multiomic as jm


ROOT = Path(__file__).resolve().parents[1]


def test_between_family():
    rng = np.random.default_rng(210)
    a = np.repeat(np.arange(16), 8)
    b = np.tile(np.arange(8), 16)
    x = rng.normal(size=(24, len(a))) + b
    y = rng.normal(size=x.shape) + rng.normal(size=(24, 8))[:, b]
    y[0] = np.nan
    y[1, b >= 5] = np.nan
    y[2] += 5*x[2]
    r = jm.e2g_split(y, x, a, b, threads=1)
    parallel = jm.e2g_split(y, x, a, b, threads=4)
    for key in r:
        np.testing.assert_array_equal(r[key], parallel[key])
    assert r['testable'][1] and r['df_between_cap'][1] == 3
    assert np.isnan(r['t_between'][:2]).all()
    assert np.all(r['p_between'][:2] == 1)
    assert r['q_between'][2] < .05
    np.testing.assert_allclose(r['q_between'], _bh(r['p_between']))
    assert np.all(r['df_between_cap'][2:] == 6)


def _bh(p):
    order = np.argsort(p)
    q = np.empty_like(p)
    q[order] = np.minimum.accumulate((len(p)*p[order]/np.arange(1, len(p)+1))[::-1])[::-1]
    return np.minimum(q, 1)


def test_boundary():
    rng = np.random.default_rng(2104)
    a = np.repeat(np.arange(10), 120)
    b = np.tile(np.arange(6), 200)
    x = rng.normal(size=1200) + rng.normal(size=6)[b]
    for var in (0., .1, 1.):
        total = calls = face = unbounded = 0
        for _ in range(10):
            y = (rng.normal(size=(500, 10))[:, a] + np.sqrt(var)*rng.normal(size=(500, 6))[:, b]
                 + 2*rng.normal(size=(500, 1200)))
            fit = jm.e2g_split(y, x, a, b, eb=False)
            assert fit['testable'].all()
            assert np.isfinite(fit['t_between']).all()
            total += len(y)
            calls += (fit['p_between'] <= .05).sum()
            if var == .1:
                zero = fit['var_B'] == 0
                if zero.any():
                    ref = jm.e2g_split(y[zero], x, a, b, eb=False, cap=False)
                    face += zero.sum()
                    unbounded += (ref['p_between'] <= .05).sum()
        print('boundary', var, calls, total, unbounded, face)
        assert calls / total <= .058
        if var == .1:
            assert face and unbounded / face > .20


DATA = Path(os.environ.get("QUICKMAFFS_OPEN_VALIDATION_DIR") or "__unset_open_validation_dir__")
COHORTS = [DATA/'poc1_metabric_cptac/cptac_ucec'] + [
    DATA/'poc7_cptac_proteomics/data'/name
    for name in ('brca_cptac_2020', 'coad_cptac_2019', 'luad_cptac_2020')]


def _table(path):
    with path.open() as stream:
        for line in stream:
            if not line.startswith('#'):
                yield line.rstrip('\r\n').split('\t')


def _assay(path):
    rows = _table(path)
    hdr = next(rows)
    start = 1 + int(hdr[1].lower().startswith('entrez'))
    ids = hdr[start:]
    assert len(set(ids)) == len(ids)
    genes = {}
    for row in rows:
        name = row[0].split('|')[0]
        genes[name] = None if name in genes else row[start:]
    return ids, {k: v for k, v in genes.items() if v is not None}


@lru_cache(None)
def _panel(folder):
    samples = _table(folder/'data_clinical_sample.txt')
    header = next(samples)
    meta = [dict(zip(header, row)) for row in samples]
    by_id = {r['SAMPLE_ID']: r for r in meta}
    assert len(by_id) == len(meta)
    mrna = next(p for p in folder.glob('data_mrna_seq*.txt') if 'zscore' not in p.name)
    assays = [_assay(p) for p in (mrna, folder/'data_protein_quantification.txt',
                                  folder/'data_cna.txt')]
    ids = np.array(sorted(set(by_id).intersection(*(a[0] for a in assays))))
    patients = np.array([by_id[i]['PATIENT_ID'] for i in ids])
    assert len(set(patients)) == len(ids)
    for i in ids:
        sample = by_id[i]
        assert sample.get('SAMPLE_CLASS', 'Tumor') == 'Tumor'
        assert sample.get('PROTEOMICS_TUMOR_NORMAL', 'Tumor') == 'Tumor'
        assert sample.get('PATHOLOGY_STATUS', 'Malignant') == 'Malignant'
    clinical = _table(folder/'data_clinical_patient.txt')
    fields = next(clinical)
    labels = {row[fields.index('PATIENT_ID')]: dict(zip(fields, row)) for row in clinical}
    assert all(i in labels for i in patients)
    if 'SEX' in fields:
        sex = np.array([labels[i]['SEX'].lower() for i in patients])
        # Flag discordance for review, never relabel a tumour by expression.
        names, expr = assays[0]
        for marker in ('XIST', 'RPS4Y1'):
            if marker not in expr:
                continue
            values = np.array([float(expr[marker][names.index(i)].replace('NA', 'nan'))
                               for i in ids])
            groups = [values[(sex == label) & np.isfinite(values)] for label in ('female', 'male')]
            if all(len(group) for group in groups):
                midpoint = np.mean([np.median(group) for group in groups])
                valid = np.isin(sex, ['male', 'female']) & np.isfinite(values)
                female = values > midpoint if marker == 'XIST' else values < midpoint
                print(marker, 'discordant', ((female != (sex == 'female')) & valid).sum(), valid.sum())
    genes = sorted(set(assays[0][1]).intersection(assays[1][1]))
    mats = []
    for labels, rows in assays:
        idx = [labels.index(i) for i in ids]
        assert np.array_equal(np.array(labels)[idx], ids)
        empty = ['NA']*len(labels)
        mats.append(np.array([[np.nan if row[i] in ('NA', '', 'NaN') else float(row[i])
                               for i in idx] for row in (rows.get(g, empty) for g in genes)]))
    r, y, cna = mats
    use = np.isfinite(r).all(1) & (r.std(1) > 0) & (np.isfinite(y).mean(1) >= .5)
    genes = np.array(genes)[use]
    r, y, cna = r[use], y[use], cna[use]
    # Hold out every second non-control gene for calibration.
    controls = np.char.startswith(genes, 'RPL') | np.char.startswith(genes, 'RPS') | np.char.startswith(genes, 'PSM')
    train = ~controls & (np.arange(len(r)) % 2 == 0)
    keep = train & np.isfinite(y).all(1) & (y.std(1) > 0)
    rr, yy = r[keep], y[keep]
    corr = ((rr-rr.mean(1)[:, None])*(yy-yy.mean(1)[:, None])).mean(1)/rr.std(1)/yy.std(1)
    ratios = yy.std(1)/rr.std(1)
    kappa = np.median(ratios[corr >= .7])
    # Compare the correct pairs with a one-specimen cyclic displacement.
    zr = (rr-rr.mean(1)[:, None])/rr.std(1)[:, None]
    zy = (yy-yy.mean(1)[:, None])/yy.std(1)[:, None]
    print('matched/shifted', corr.mean(), (zr*np.roll(zy, 1, axis=1)).mean())
    assert corr.mean() > (zr*np.roll(zy, 1, axis=1)).mean()
    # Sample-specific detection logits. Relative RNA is a proxy for latent
    # protein abundance, since intensities for absent reporters are unknown.
    z = kappa*(r[train]-r[train].mean(1)[:, None])
    detected = np.isfinite(y[train])
    a, b = np.zeros((2, len(ids)))
    for _ in range(12):
        pr = 1/(1+np.exp(-a-b*z))
        v = pr*(1-pr)
        u = (detected-pr).sum(0)
        t = ((detected-pr)*z).sum(0)
        A, B, C = v.sum(0), (v*z).sum(0), (v*z*z).sum(0)
        a += (C*u-B*t)/(A*C-B*B)
        b += (A*t-B*u)/(A*C-B*B)
    print(folder.name, len(ids), len(r), controls.sum(), 'cal', train.sum(),
          (corr>=.7).sum(), kappa, 'slopes', np.percentile(b, [0,50,100]))
    dpc = np.array([a, np.where(b > 0, b, np.median(b)), np.ones(len(ids))])
    return ids, patients, genes, r, y, cna, controls, train, kappa, dpc, [by_id[i] for i in ids]


def _paired(r, y, ids, patients, arm, kappa, dpc, gamma, contrast=1.):
    x = np.c_[np.ones(len(arm)), arm]
    tissue = np.repeat('tumour', len(arm))
    return jm.run_joint_rna_prot(
        r, y, x, [0, contrast], sample_ids=(ids, ids), donor=patients,
        condition=(arm, arm), tissue=(tissue, tissue), state=np.isnan(y),
        missing='dpc', dpc=dpc, kappa=kappa, gamma_scale=gamma)


def _marginal_q(y, arm):
    from quickmaffs._special import t_sf_two_sided
    a, b = y[:, arm == 1], y[:, arm == 0]
    v = np.nanvar(a, axis=1, ddof=1)/np.isfinite(a).sum(1)
    w = np.nanvar(b, axis=1, ddof=1)/np.isfinite(b).sum(1)
    df = (v+w)**2/(v*v/(np.isfinite(a).sum(1)-1)+w*w/(np.isfinite(b).sum(1)-1))
    t = (np.nanmean(a, axis=1)-np.nanmean(b, axis=1))/np.sqrt(v+w)
    return _bh(t_sf_two_sided(t, df))


@pytest.mark.skipif(not DATA.exists(), reason="Local CPTAC files required")
def test_cptac_null():
    ids, patients, genes, r, y, _, controls, train, k, dpc, meta = _panel(COHORTS[0])
    arm = np.array([s['MSI_STATUS'] == 'MSI-H' for s in meta], int)
    assert arm.sum() == 25 and len(arm) == 95
    rng = np.random.default_rng(2102)
    miss = np.isnan(y).mean(1)
    available = np.flatnonzero(~train & ~controls & (miss >= .1) & (miss <= .4))
    idx = rng.choice(available, 24, replace=False)
    r, y = r[idx], y[idx]
    print('MSI', arm.sum(), len(arm)-arm.sum(), 'mask', np.isnan(y).sum(), y.size,
          'eligible', len(available), genes[idx], flush=True)
    # A shared shift of 3.5 RNA standard errors puts the separate tests
    # in a power-sensitive range. Preserve donor residuals and NA masks.
    shift = 3.5*r.std(1, ddof=1)[:, None]*np.sqrt(1/25+1/70)
    p = scale = venn = fdr = failed = 0
    reps = 200
    for _ in range(reps):
        z = rng.permutation(arm)
        null = _paired(r, y, ids, patients, z, k, dpc, .25)
        p += (null['p'] <= .05).sum()
        scale += (null['p_scale'] <= .05).sum()
        rr, yy = r+z*shift, y+z*k*shift
        fit = _paired(rr, yy, ids, patients, z, k, dpc, .15)
        failed += (~fit['testable']).sum() + (~null['testable']).sum()
        venn += ((_marginal_q(rr, z) <= .05) != (_marginal_q(yy, z) <= .05)).sum()
        fdr += np.any(fit['q_scale'] <= .05)
    n = reps*len(r)
    print('null raw/scale, venn, n, fdr, reps, failed', p, scale, venn, n, fdr, reps, failed)
    assert failed == 0
    assert p/n <= .058 and scale/n <= .05
    assert venn/n > .25 and fdr/reps <= .05


@lru_cache(None)
def _arms():
    # GRCh38 p-arm acen ends in 100 kb, autosomes 1..22.
    # https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/cytoBand.txt.gz
    ends = [0, 1234, 939, 909, 500, 488, 598, 601, 452, 430, 398, 534,
            355, 177, 172, 190, 368, 251, 185, 262, 281, 120, 150]
    groups = {}
    with gzip.open(DATA/'poc6_multiome_e2g/gencode.v32.basic.annotation.gtf.gz', 'rt') as stream:
        for line in stream:
            if '\tgene\t' not in line:
                continue
            chrom, _, _, lo, hi, *_, attributes = line.split('\t')
            if not chrom[3:].isdigit():
                continue
            name = attributes.split('gene_name "')[1].split('"')[0]
            group = chrom + ('p' if (int(lo)+int(hi))/2 < ends[int(chrom[3:])]*100000 else 'q')
            groups[name] = group if name not in groups else ''
    return groups


@pytest.mark.skipif(not DATA.exists(), reason="Local CPTAC files required")
def test_cptac_dosage():
    passed = 0
    for folder in COHORTS:
        ids, patients, genes, r, y, cna, controls, _, k, dpc, meta = _panel(folder)
        # Python rejects misordered IDs before calling C. Also exercise the
        # lower-level ABI with the matched cohort's IDs in reverse order.
        buf = jm._Buffers()
        n = len(ids)
        h = buf.plan(jm._Pair, 1, n, np.ones((n, 1)), patients, None, 1)
        h.c = buf.put([1.], (1,))
        q = jm._Pair(h, rid=buf.put(np.arange(n), (n,), np.int64),
                     pid=buf.put(np.arange(n)[::-1], (n,), np.int64),
                     rna=r.ctypes.data, prot=y.ctypes.data)
        assert jm._run(q)['status'][0] == jm.STATUS.index('UNPAIRED')
        families = dict(locus=[], arm=[], concordant=[])
        arms = np.array([_arms().get(name, '') for name in genes])
        for i in np.flatnonzero(controls & (arms != '')):
            peers = (arms == arms[i]) & ~controls & np.isfinite(cna).all(1)
            if peers.sum() < 20 or not np.isfinite(cna[i]).all():
                continue
            broad = np.median(cna[peers], axis=0)
            corr = (np.corrcoef(cna[i], broad)[0, 1]
                    if broad.std() and cna[i].std() else 0.)
            for family, dosage, ok in (
                ('locus', cna[i], np.ones(len(ids), bool)),
                ('arm', broad, np.ones(len(ids), bool)),
                ('concordant', cna[i], np.sign(cna[i]) == np.sign(broad)),
            ):
                a = dosage[ok]
                if min((a > 0).sum(), (a < 0).sum()) < 6:
                    continue
                # Two ordinal CNA steps, from single loss to single gain.
                res = _paired(r[i:i+1, ok], y[i:i+1, ok], ids[ok], patients[ok],
                              a, k, dpc[:, ok], .15, 2.)
                families[family].append((genes[i]+' '+arms[i], int((a < 0).sum()),
                                         int((a == 0).sum()), int((a > 0).sum()), float(corr),
                                         *(float(res[key][0]) for key in
                                           ('beta_R', 'estimate', 'gamma_star', 'p_scale'))))
        for family, records in families.items():
            q = _bh(np.array([v[-1] for v in records]))
            hits = [(v, float(qi)) for v, qi in zip(records, q)
                    if qi <= .05 and v[5] > 0 and v[6] < 0 and v[7] > .2]
            supported = [(v, qi) for v, qi in hits if v[4] >= .5]
            print(folder.name, family, len(q), 'hits', len(hits), 'arm-linked', len(supported),
                  sorted(supported, key=lambda h: h[-1])[:1], flush=True)
            if family == 'locus':
                passed += bool(supported)
    assert passed >= 3


# Expose the production objective only in the test translation unit.
_DRIVER = r"""
#include "quickmaffs_joint_multiomic.c"
#include <assert.h>
double value(int order, int n, int nd, int np, int *a, int *b, double *design,
             double *rna, double *protein, uint8_t *state, double *dpc, double *x) {
  qm_pair pair = {.h={.n=n,.a=a,.b=b,.x=design},.missing=2,.dpc=dpc};
  Joint j = {.q=&pair,.p=2,.n=n,.nd=nd,.np=np,.m=nd+np,.k=10+(np>0),
             .r=rna,.y=protein,.state=state,.quad_order=order};
  Pool *work=pools(1,8192);
  j.pool=*work;
  double result=joint_value(&j,x);
  release(work);
  return result;
}
"""


@pytest.fixture(scope='module')
def native_value(tmp_path_factory):
    path = tmp_path_factory.mktemp('objective')/'objective.so'
    subprocess.run(['cc', '-std=c99', '-Wall', '-Wextra', '-Werror', '-O2', '-shared',
                    '-fPIC', '-I', ROOT/'native', '-x', 'c', '-', '-lm', '-o', path],
                   input=_DRIVER, text=True, check=True)
    fn = ct.CDLL(str(path)).value
    fn.argtypes = [ct.c_int]*4 + [ct.c_void_p]*8
    fn.restype = ct.c_double
    return fn


def _problem(dim, missing, rho, layout='single'):
    i = np.arange(10)
    donor = np.zeros(10, np.int32)
    plex = donor.copy()
    if dim == 2 and layout == 'single':
        # A singleton has only a plex loading after exact collapse,
        # so the remaining donor and plex columns are independent.
        donor[-1] = 1
    if layout == 'nested':
        donor[5:] = 1
    if layout == 'crossed':
        plex[5:] = 1
    if layout == 'singleton':
        donor[1:3] = 1
    nd = int(donor.max())+1
    np_ = int(plex.max())+1 if dim == 2 else 0
    design = np.c_[np.ones(10), i%2]
    r = np.cos(i)
    y = .4*np.sin(i)+.25*(i%2)
    state = (i >= 10-missing).astype(np.uint8)
    if layout == 'singleton':
        state[1:3] = [2, 1]
    dpc = np.array([np.full(10, .75), np.full(10, .9), np.full(10, .87)])
    sp, sr, ar, slope, ap = .48, .7, .31, .2, .19
    v = sp**2*rho/(1-rho)
    bp = np.sqrt(.4*v) if np_ else 0
    at = np.sqrt(v-bp**2-(ap-slope*ar)**2/(1+(9 if dim == 2 else 10)*(ar/sr)**2))
    x = np.array([.1, -.2, .3, .25, np.log(sr), slope*sr, np.log(sp),
                  np.log(ar), ap, np.log(at), np.log(bp) if np_ else 0.])
    args = (donor, plex, design, r, y, state, dpc, x)

    def objective(order, beta):
        x[3] = beta
        return order, len(i), nd, np_, *(v.ctypes.data for v in args)

    # Independent Gaussian conditioning in the original bivariate model.
    # Tilt the tensor rule by the observed Gaussian factors so the 64-node
    # reference still resolves the very narrow high-ICC posterior.
    I = np.eye(10)
    A = (donor[:, None] == donor).astype(float)
    B = (plex[:, None] == plex).astype(float)
    V = sr**2*I+ar**2*A
    cross = ar*ap*A+slope*sr**2*I
    e = r-design@x[:2]
    offset = cross@np.linalg.solve(V, e)
    base = .5*(np.linalg.slogdet(V)[1]+e@np.linalg.solve(V, e))
    o = state == 0
    base -= np.log(dpc[2, o]/(1+np.exp(-dpc[0, o]-dpc[1, o]*y[o]))).sum()
    K = (at**2+ap**2)*A+bp**2*B+(slope*sr)**2*I-cross@np.linalg.solve(V, cross)
    noise = np.full(10, sp**2)
    for a in np.unique(donor):
        active = np.flatnonzero((a == donor) & (state <= 1))
        if len(active) == 1:
            j = active[0]
            noise[j] += K[j, j]-bp**2
            K[j, j] = bp**2
    K[state > 1, :] = 0
    K[:, state > 1] = 0
    W = K[o][:, o]+np.diag(noise[o])
    base += .5*np.linalg.slogdet(W)[1]
    proj = K[:, o]@np.linalg.inv(W)
    lam, E = np.linalg.eigh(K-proj@K[o])
    keep = lam > 1e-10
    load = E[:, keep]*np.sqrt(lam[keep])
    if layout == 'single':
        assert load.shape[1] == dim
    nodes, weights = np.polynomial.hermite_e.hermegauss(64)
    weights /= np.sqrt(2*np.pi)
    rank = load.shape[1]
    grid = np.stack(np.meshgrid(*([nodes]*rank)), axis=-1).reshape(-1, rank)
    mass = np.prod(np.meshgrid(*([weights]*rank)), axis=0).ravel()
    random = grid@load.T

    def reference(beta):
        mu = design@np.array([x[2], beta])+offset
        z = y[o]-mu[o]
        mu += proj@z
        likelihood = np.ones(len(grid))
        for j in np.flatnonzero(state == 1):
            eta = dpc[0, j]+dpc[1, j]*(mu[j]+random[:, j, None]+np.sqrt(noise[j])*nodes)
            likelihood *= 1-dpc[2, j]+dpc[2, j]*((1/(1+np.exp(eta)))@weights)
        return base + .5*z@np.linalg.solve(W, z)-np.log(mass@likelihood)

    return objective, reference


def _optimum(fn):
    # Protein arm coefficient with other parameters fixed.
    beta, d = .25, .0001
    for _ in range(6):
        f = fn(beta)
        a, b = fn(beta-d)-f, fn(beta+d)-f
        step = .5*d*(b-a)/(b+a)
        beta -= step
        if abs(step) < 1e-9:
            break
    return beta


@pytest.mark.parametrize('dim', [1, 2])
def test_oracle(native_value, dim):
    errors = []
    for missing in (3, 5, 7):
        for rho in (.3, .55, .8):
            inputs, ref = _problem(dim, missing, rho)
            exact, optimum = ref(.25), _optimum(ref)
            row = []
            for rule in (0, 15, 21):
                def f(beta):
                    return native_value(*inputs(rule, beta))
                row.extend((abs(exact-f(.25)), abs(optimum-_optimum(f))))
            errors.append(row)
    err = np.array(errors)
    print('oracle', dim, 'max paired errors (likelihood, contrast)', err.max(0))
    assert err[:, 4].max() < (1e-10 if dim == 1 else 1e-8)
    assert np.all(err[:, :2] > 50*err[:, 4:])
    assert np.all(err[:, :2] > err[:, 2:4])


@pytest.mark.parametrize('layout', ['nested', 'crossed', 'singleton'])
def test_component_layouts(native_value, layout):
    inputs, reference = _problem(2, 5, .55, layout)
    exact = reference(.25)
    lap = native_value(*inputs(0, .25))
    aghq = native_value(*inputs(21, .25))
    print(layout, 'Laplace, AGHQ errors', lap-exact, aghq-exact)
    assert abs(aghq-exact) < min(1e-7, abs(lap-exact))


def test_native_safety(tmp_path):
    # Run the v2.0 safety scenarios with the expanded split output buffer.
    from test_v20_pillar3_multiomic import _DRIVER as legacy
    main = legacy.replace('31*G', 'QM_JOINT_CROSS_COLS*G').replace(
        'cr.mode=3;', '''cr.mode=3;
        --out.nval;
        assert(qm_glmm_crossed_eb_c(&cr,&out) < 0);
        ++out.nval;''').replace('cr.h=h;cr.mode=0;', '''
        assert(v[32*G]==6 && isfinite(v[34*G]) && v[36*G]>=v[35*G]);
        cr.h=h;cr.mode=0;''')
    main = main.replace('puts("Pillar 3 sanitizer driver passed");', r"""
    /* Crossed donors and plexes, then nested, then singleton collapse. */
    double params[11]={0,.1,0,.2,0,.2,-.5,-.5,.1,-.5,-.5}, curve[3*N];
    for(int i=0;i<N;i++){
      d[i]=i/8; b[i]=i%2; curve[i]=3; curve[i+N]=1; curve[i+2*N]=.85;
      state[i]=(i%3==0); y[i]=.3*rna[i];
    }
    for(int k=0;k<3;k++){
      assert(isfinite(value(21,N,12,2,d,b,x,rna,y,state,curve,params)));
      for(int i=0;i<N;i++){
        b[i]=d[i]%2;
        if(k==1 && i%8) state[i]=2;
      }
    }
    /* Zero-intercept loss is exactly 1/2 at every variance. */
    int32_t one=0;
    double X=1, loss=2, event[2]={0,20}, R=0, Y=NAN, par[6]={0};
    uint8_t absent=3;
    qm_pair one_pair={.h={.n=1,.x=&X,.b=&one},.summary=event};
    Joint j={.q=&one_pair,.n=1,.m=1,.np=1,.p=1,.k=6,.quad_order=21,
             .r=&R,.y=&Y,.state=&absent,.loss=&loss};
    Pool *work=pools(1,1024);
    j.pool=*work;
    assert(fabs(joint_value(&j,par)-log(2.))<1e-14);
    release(work);
    """)
    exe = tmp_path/'sanitize'
    subprocess.run(['gcc', '-std=c99', '-O1', '-Wall', '-Wextra', '-Werror', '-fopenmp',
                    '-fno-omit-frame-pointer', '-fsanitize=address,undefined',
                    '-fno-sanitize-recover=all', '-no-pie', '-I', ROOT/'native',
                    '-x', 'c', '-', '-lm', '-o', exe], input=_DRIVER+main, text=True, check=True)
    subprocess.run([exe], check=True)


def test_rule_flags():
    rng = np.random.default_rng(211)
    i = np.arange(80)
    plex, arm = i//8, i%2
    r = rng.normal(size=(1, len(i)))
    y = .4*r+rng.normal(size=r.shape)*.45+rng.normal(size=10)[plex]
    kw = dict(X=np.c_[np.ones(len(i)), arm], contrast=[0, 1], donor=i, plex=plex,
              sample_ids=(i, i), tissue=(arm, arm), condition=(arm, arm))
    for n, rule in ((0, 1), (12, 8), (28, 16)):
        opts = dict(dpc=[[.5], [.25], [.9]], missing='dpc') if n else {}
        z = jm.run_joint_rna_prot(r, np.where(i%8*10+plex < n, np.nan, y), **kw, **opts)
        assert z['testable'][0] and z['integration_flags'][0] == rule
    loss = np.where(plex == 0, 3, 0)
    z = jm.run_joint_rna_prot(r, np.where(loss, np.nan, y), **kw, state=loss,
                               plex_loss=np.tile([[0.], [-.4]], (1, 10)))
    assert z['testable'][0] and z['integration_flags'][0] == 18
    assert z['flags'][0] == 3


def test_profile_escalation(tmp_path):
    # Force the inexpensive initial rule to exercise the post-fit check.
    source = _DRIVER + r"""
    int polish(double *rna, double *protein, double *design, uint8_t *state,
               int *plex, double *x, int initial) {
      double norm[2]={1,1}, cov[64], limit[80]={0};
      qm_pair pair={.h={.n=80,.x=design,.b=plex},.missing=1,.limit=limit};
      Pool *work=pools(1,8192);
      Joint j={.q=&pair,.n=80,.p=2,.np=10,.m=10,.k=8,.r=rna,.y=protein,
               .state=state,.norm=norm,.pool=*work,.quad_order=initial};
      int status=profile(&j,x,cov);
      release(work);
      return status ? -status : j.quad_order;
    }
    """
    lib = tmp_path/'polish.so'
    subprocess.run(['cc', '-std=c99', '-O2', '-shared', '-fPIC', '-I', ROOT/'native',
                    '-x', 'c', '-', '-lm', '-o', lib], input=source, text=True, check=True)
    fn = ct.CDLL(str(lib)).polish
    fn.argtypes = [ct.c_void_p]*6+[ct.c_int]
    rng = np.random.default_rng(222)
    plex = np.arange(80, dtype=np.int32)//8
    arm = np.arange(80)%2
    r = rng.normal(size=80)
    y = .2*r + rng.normal(size=80)*.5 + rng.normal(size=10)[plex] + .2*arm
    data = (r, y, np.c_[np.ones(80), arm], (y < 0).astype(np.uint8), plex)
    estimates = []
    for initial in (0, 21):
        x = np.zeros(8)
        assert fn(*(v.ctypes.data for v in data), x.ctypes.data, initial) == 21
        estimates.append(x)
    np.testing.assert_allclose(*estimates, atol=5e-5)


def _continuous_arm(folder, ids, genes, controls):
    """Arm medians from continuous ratios, excluding the control genes."""
    names, rows = _assay(next(folder.glob('data_log2*cna.txt')))
    cols = [names.index(i) for i in ids]
    excluded = set(genes[controls])
    groups = {}
    for name, row in rows.items():
        arm = _arms().get(name)
        if not arm or name in excluded:
            continue
        values = [row[i] for i in cols]
        if any(v in ('', 'NA', 'NaN') for v in values):
            continue
        groups.setdefault(arm, []).append(np.array(values, float))
    return {arm: np.median(arr, axis=0) for arm, arr in groups.items() if len(arr) >= 20}


def _check_continuous(folder, ids, patients, genes, r, y, controls, k, dpc):
    arms = _continuous_arm(folder, ids, genes, controls)
    records = []
    for i in np.flatnonzero(controls):
        arm = _arms().get(genes[i])
        if arm not in arms:
            continue
        a = arms[arm]
        if np.ptp(a) < 1:
            continue
        fit = _paired(r[i:i+1], y[i:i+1], ids, patients, a, k, dpc, .15)
        records.append((genes[i]+' '+arm, float(a.min()), float(a.max()),
                        *(float(fit[key][0]) for key in
                          ('beta_R', 'estimate', 'gamma_star', 'p_scale'))))
    q = _bh(np.array([v[-1] for v in records]))
    hits = [(v, float(qi)) for v, qi in zip(records, q)
            if qi <= .05 and v[3] > 0 and v[4] < 0 and v[5] > .2]
    print(folder.name, 'continuous', len(q), len(hits), sorted(hits, key=lambda h: h[-1])[:2])
    return bool(hits)


@pytest.mark.skipif(not DATA.exists(), reason="Local CPTAC files required")
def test_cptac_continuous_arms():
    # Sensitivity to thresholds in discrete CNA calls. Require the
    # one-log2-unit contrast to lie within the observed arm range.
    passed = 0
    for folder in COHORTS:
        ids, patients, genes, r, y, _, controls, _, k, dpc, _ = _panel(folder)
        passed += _check_continuous(folder, ids, patients, genes, r, y, controls, k, dpc)
    assert passed >= 3
