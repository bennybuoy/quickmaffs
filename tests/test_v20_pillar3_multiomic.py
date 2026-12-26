"""Independent dense references and reproducible native safety driver."""
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from quickmaffs.joint_multiomic import (
    STATUS, run_composition_decompose as mix, run_glmm_crossed_eb as cross,
    run_joint_rna_prot as joint,
)


def sample(seed=10, nested=False):
    rng = np.random.default_rng(seed)
    d = np.repeat(np.arange(16), 8)
    b = d // 2 if nested else np.tile(np.arange(8), 16)
    x = rng.normal(size=len(d))
    X = np.c_[np.ones(len(x)), x]
    y = rng.normal(size=(24, 16))[:, d] + rng.normal(size=(24, 8))[:, b]
    y += .4*x + rng.normal(size=y.shape)*.7
    return y, X, d, b


@pytest.mark.parametrize("nested", [False, True])
def test_reml_kr_against_dense(nested):
    y, X, d, b = sample(nested=nested)
    w = np.linspace(.4, 2, len(d))
    y[0, 8] = np.nan
    r = cross(y, X, [0, 1], d, b, topology="nested" if nested else "crossed",
              weights=w, eb=False)
    assert r["testable"].all()
    for g in range(3):
        good = np.isfinite(y[g])
        x, z, a, l = X[good], y[g, good], d[good], b[good]
        K = np.array([np.diag(1/w[good]), np.equal.outer(a, a), np.equal.outer(l, l)])
        v = np.array([r["var_"+j][g] for j in ("e", "A", "B")])
        V = np.einsum("i,ijk->jk", v, K)
        M = np.linalg.inv(V)
        cov = np.linalg.inv(x.T@M@x)
        u = (M@x@cov)[:, 1]
        P = M - M@x@cov@x.T@M
        ll = -.5*(np.linalg.slogdet(V)[1] + np.linalg.slogdet(x.T@M@x)[1] + z@P@z)
        assert r["log_reml"][g] == pytest.approx(ll, abs=1e-8)
        assert r["estimate"][g] == pytest.approx(u@z, abs=1e-9)
        pk = P@K[v > 0]
        score = (z@pk@P@z-np.trace(pk, axis1=1, axis2=2))/2
        info = .5*np.einsum("ijk,lkj->il", pk, pk)
        assert np.max(abs(score)/np.sqrt(np.diag(info))) < 1.1e-7
        omega = np.linalg.inv(info)
        U = K[v > 0]@u
        kr = cov[1, 1]+2*np.sum(omega*(U@P@U.T))
        assert r["se"][g]**2 == pytest.approx(kr, abs=1e-9)
        assert r["df_raw"][g] == pytest.approx(2*cov[1, 1]**2/((U@u)@omega@(U@u)))
        # Independent dense, single-factor unit-ratio precision shares.
        ceilings = []
        for ids in (a, l):
            Z = np.equal.outer(ids, np.unique(ids)).astype(float)
            M_ref = np.linalg.inv(K[0] + Z@Z.T)
            h = x @ np.linalg.inv(x.T@M_ref@x)[:, 1]
            means = (Z.T@(w[good]*h)) / (Z.T@w[good])
            within = np.sum(w[good]*(h-Z@means)**2) / (h@M_ref@h)
            between_df = Z.shape[1] - 1
            ceilings.append(between_df + within*max(0, r["df_raw"][g]-between_df))
        assert r["df_cap"][g] == pytest.approx(min(ceilings), abs=1e-9)
        assert r["df"][g] == pytest.approx(min(r["df_raw"][g], *ceilings))


def test_cross_modes_boundary_and_reproducibility():
    y, X, d, b = sample()
    y[2] = 1
    y[3] = np.nan
    y[4] = np.random.default_rng(92).normal(size=128)
    y[4] = (y[4].reshape(16, 8)-y[4].reshape(16, 8).mean(axis=0)).ravel()
    a = cross(y, X, [0, 1], d, b, threads=1)
    r = cross(y, X[:, :1], None, d, b, mode="A", predictor=X[:, 1], threads=4)
    for k in a:
        np.testing.assert_equal(a[k], r[k])
    assert a["var_A"][4] == 0 or a["var_B"][4] == 0
    assert np.all(a["p"][2:4] == 1)
    assert np.isnan(a["se"][2:4]).all()
    assert 0 < a["d0_e"][0] <= 50
    assert np.nanmax(a["df"]) > 7
    np.testing.assert_allclose(a["df"], np.minimum(a["df_raw"], a["df_cap"]))
    s = cross(y, X[:, :1], None, d, b, mode="split", predictor=X[:, 1], eb=False)
    assert np.isfinite(s["p_heterogeneity"][0])
    assert s["beta_within"][0] == s["estimate"][0]
    v = cross(y, X[:, :1], None, d, b, mode="B", predictor=X[:, 1], eb=False)
    fixed = cross(y, np.c_[X, np.eye(8)[b, 1:]], [0, 1]+[0]*7, d,
                  topology="donor", eb=False)
    np.testing.assert_allclose(v["estimate"], fixed["estimate"], atol=1e-8)
    assert v["var_B"][0] == 0
    bad = cross(y, np.c_[X, X], [0, 1, 0, 0], d, b)
    assert not bad["testable"].any()


def test_summary_scale_bounds_singularities_and_masked_bh():
    z = [[.3, 2., .1, .2, .05, 10], [0, 1, .1, .1, .2, 10],
         [0, 1, 0, 0, 0, 6], [0, 1, 1, 1, 0, 3]]
    r = joint(z, mode="known_cov")
    assert r["se"][0]**2 == pytest.approx(.2)
    assert r["q"][0] == pytest.approx(4*r["p"][0])
    assert r["status"].tolist() == [0, 10, 10, 5]
    assert np.isinf(joint(z, mode="known_cov", shape=[1, 1, 1])["gamma_star"][0])
    for scale in ["sd", "bounded"]:
        r = joint(z, mode="independent", scale_model=scale, vk=.1)
        assert r["se"][0]**2 == pytest.approx(.319)
        a = joint(z, mode="independent", scale_model=scale, vk=.1,
                  gamma_scale=r["gamma_star"][0])
        assert a["p_scale"][0] == pytest.approx(.05, abs=1e-10)
    assert joint(z, mode="known_cov", shape=[1, 2, 1])["status"][0] == 9


def paired_data():
    rng = np.random.default_rng(18)
    d = np.arange(120)
    arm = d % 2
    x = np.c_[np.ones(len(d)), arm]
    r = rng.normal(size=(5, len(d))) + arm
    p = .65*r + rng.normal(size=r.shape) + .8*arm
    kw = dict(X=x, contrast=[0, 1], donor=d, sample_ids=(d, d),
              condition=(arm, arm), tissue=(arm*0, arm*0))
    return r, p, kw


def test_paired_likelihood_and_identity_guards():
    r, p, kw = paired_data()
    fit = joint(r, p, **kw)
    assert fit["testable"].all()
    x = kw["X"]
    beta = (p-r)@np.linalg.pinv(x).T
    rss = np.sum((p-r-beta@x.T)**2, axis=1)
    expected = rss / (len(x) - x.shape[1]) * np.linalg.inv(x.T@x)[1, 1]
    np.testing.assert_allclose(fit["estimate"], beta[:, 1], atol=2e-5)
    np.testing.assert_allclose(fit["se"]**2, expected, rtol=1e-4)
    for name in ("sample_ids", "condition", "donor", "tissue"):
        with pytest.raises(ValueError):
            joint(r, p, **{**kw, name: (np.arange(120), np.arange(120)+1)})


def test_mnar_and_plex_state_machine():
    r, p, kw = paired_data()
    y = np.where(p > 0, p, np.nan)
    hard = joint(r, y, **kw, missing="limit", limit=0, sensitivity=[-.2])
    assert hard["testable"].all()
    assert np.all(hard["n_nondetect"] == (p <= 0).sum(1))
    assert (joint(r, y, **kw)["status"] == STATUS.index("CURVE")).all()
    dpc = joint(r, y, **kw, missing="dpc", dpc=[[0], [1], [1]])
    assert dpc["testable"].all()
    plex = np.arange(120)//10
    y = p + np.random.default_rng(3).normal(size=(5, 12))[:, plex]
    state = np.zeros_like(y)
    state[:, :10] = 3
    state[:, 10] = 2
    y[state != 0] = np.nan
    assert (joint(r, y, **kw, plex=plex, state=state)["status"] == 13).all()
    z = joint(r, y, **kw, plex=plex, state=state,
              plex_loss=np.tile([[-2.], [-.5]], (1, 12)))
    assert z["testable"].all() and (z["flags"] == 3).all()
    state[:, 1] = 2
    assert (joint(r, y, **kw, plex=plex, state=state)["status"] == 13).all()


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("mode", ["bulk", "pseudobulk"])
def test_mixture_closure_jackknife_and_reversal(paired, mode):
    rng = np.random.default_rng(20)
    n = 32
    arm = np.arange(n) % 2
    d = np.arange(n)//(2 if paired else 1)
    pi = rng.dirichlet([1, 2, 3], n)
    y = rng.uniform(2, 6, (4, n, 3))+pi
    bulk = (pi*y).sum(2)
    Y = y if mode == "pseudobulk" else bulk
    a = mix(Y, pi, arm, d, mode=mode)
    b = mix(Y, pi, 1-arm, d, mode=mode)
    assert a["testable"].all()
    for name in ("intrinsic", "composition"):
        np.testing.assert_allclose(a[name], -b[name], atol=1e-12)
    if mode == "pseudobulk":
        np.testing.assert_allclose(a["total"], bulk[:, 1::2].mean(1)-bulk[:, ::2].mean(1))
    np.testing.assert_allclose(a["closure_error"], 0, atol=1e-12)
    np.testing.assert_allclose(a["se"]**2, a["var_intrinsic"]+a["var_composition"]+2*a["cov_IC"])
    assert (mix(Y, np.tile([1, 0, 0], (n, 1)), arm, d, mode=mode)["status"] == 11).all()
    if mode == "bulk":
        assert (mix(Y, pi, arm, d, covariates=np.ones((n, 1)))["status"] == 11).all()
        assert (mix(Y[:, :9], pi[:9], arm[:9], np.arange(9))["status"] == 5).all()


def test_steep_detection_curve():
    # Independent integration over logistic thresholds with 192 Legendre nodes
    # gives delta 0.74485658 and profile SE 0.44725681.
    rng = np.random.default_rng(3)
    ids = np.arange(60)
    arm = ids % 2
    r = rng.normal(size=60)-.15*arm
    p = rng.normal(size=60)+.5*arm
    p[rng.random(60) > 1/(1+np.exp(-20*p))] = np.nan
    z = joint(r[None], p[None], np.c_[np.ones(60), arm], [0, 1], donor=ids,
              tissue=(arm, arm), condition=(arm, arm), sample_ids=(ids, ids),
              missing="dpc", dpc=[[0], [20], [1]])
    assert z["estimate"][0] == pytest.approx(.74485658, abs=1e-4)
    assert z["se"][0] == pytest.approx(.44725681, abs=1e-4)
    assert z["p"][0] == pytest.approx(.10591107, abs=1e-4)


def test_cap_is_invariant_to_fixed_basis():
    y, X, d, b = sample()
    z = np.c_[X, d % 2]
    rot = z @ np.array([[1, 0, 0], [0, 1, 1], [0, 1, -1.]])
    a = cross(y, z, [0, 0, 1], d, topology="donor")
    b = cross(y, rot, [0, 1, -1], d, topology="donor")
    assert np.all(a["df_cap"] == 14)
    np.testing.assert_allclose(a["p"], b["p"], atol=1e-7)


def test_crossed_cap_respects_allocation_and_within_grid():
    y, _, d, b = sample()
    within = (-1.)**(d+b)
    for pred, limit in [(d % 2, 14), (b % 2, 6), (within, None)]:
        X = np.c_[np.ones(len(d)), pred]
        r = cross(y, X, [0, 1], d, b)
        u = cross(y, X, [0, 1], d, b, cap=False)
        assert r["testable"].all()
        for k in ("estimate", "se", "statistic", "df_raw", "df_cap"):
            np.testing.assert_array_equal(r[k], u[k])
        if limit is None:
            assert np.all(r["df"] > 14)
            np.testing.assert_allclose(r["df"], u["df"], atol=1e-10)
        else:
            assert np.all(r["df_cap"] == limit)
            np.testing.assert_allclose(r["df"], np.minimum(u["df"], limit))


def test_cap_at_zero_variance_and_small_factor():
    # Extreme imbalance must not turn an allocated arm into a sample-level test.
    d = np.repeat(np.arange(6), [2, 2, 2, 2, 100, 100])
    x = (-1.)**np.arange(len(d))
    y = np.array([x + .2*(d % 2)])
    X = np.c_[np.ones(len(d)), d % 2]
    r = cross(y, X, [0, 1], d, topology="donor", eb=False)
    assert r["var_A"][0] == 0
    assert r["df_raw"][0] > 100 and r["df"][0] == 4
    y, X, d, b = sample()
    d = d % 4
    X[:, 1] = (-1.)**b
    r = cross(y, X, [0, 1], d, topology="donor", eb=False)
    assert r["testable"].all()
    np.testing.assert_allclose(r["df"], r["df_raw"])
    X[:, 1] = d % 2
    r = cross(y, X, [0, 1], d, topology="donor", eb=False)
    assert np.all(r["status"] == STATUS.index("DF"))


def test_weak_within_identification_and_additive_grid():
    # Near-aliasing with a nuisance must not unlock the entire residual df.
    d = np.repeat(np.arange(6), 20)
    v = (-1.)**np.arange(d.size)
    w = (-1.)**(np.arange(d.size)//2)
    arm = d % 2
    used = []
    for eps in (0, 1e-6, .001, .01, .1):
        X = np.c_[np.ones(d.size), arm+eps*v, arm+.01*w]
        r = cross((v*w)[None], X, [0, 1, 0], d, topology="donor", eb=False)
        assert r["df_raw"][0] == pytest.approx(117)
        used.append(r["df"][0])
    assert used[0] == 4 and used[1] == pytest.approx(5, abs=2e-6)
    assert np.all(np.diff(used) > 0) and used[-1] > 110

    # Each factor varies within the other, but their sum has no interaction.
    _, _, d, b = sample()
    X = np.c_[np.ones(d.size), (-1.)**d + (-1.)**b]
    y = (-1.)**(d//2+b//2)
    r = cross(y[None], X, [0, 1], d, b, eb=False)
    assert r["df_raw"][0] == pytest.approx(126)
    assert r["df"][0] == 16 + 8 - 1 - 2


def test_split_uses_separate_heterogeneity_limit():
    from quickmaffs._special import t_sf_two_sided

    y, X, d, b = sample()
    r = cross(y, X[:, :1], None, d, b, mode="split", predictor=X[:, 1])
    means = X[:, 1].reshape(16, 8).mean(axis=0)[b]
    design = np.c_[X[:, 0], X[:, 1]-means, means]
    diff = cross(y, design, [0, -1, 1], d, b)
    assert np.all(diff["df_cap"] == 6) and np.all(r["df"] > 6)
    np.testing.assert_allclose(r["p_heterogeneity"], diff["p"], atol=1e-9)
    np.testing.assert_allclose(diff["p"], t_sf_two_sided(diff["statistic"], diff["df"]))


def test_sparse_support_and_prespecified_strata():
    y, X, d, _ = sample()
    y = y[:16]
    y[:8, :4] = np.nan
    y[8:, 4:8] = np.nan
    a = cross(y, X, [0, 1], d, topology="donor")
    assert a["testable"].all()
    assert (a["d0_e"] == 0).all()
    rng = np.random.default_rng(1)
    y = rng.normal(size=(1, 10, 2))
    donor = np.arange(10)
    donor[2] = 0
    z = mix(y, rng.dirichlet([1, 1], 10), np.arange(10) % 2, donor,
            mode="pseudobulk")
    assert z["status"][0] == STATUS.index("SUPPORT")


def test_alignment_and_exact_identifier_equality():
    r, p, kw = paired_data()
    ids = np.arange(120, dtype=np.int64)
    ids[0] = 9007199254740997
    with pytest.raises(ValueError):
        joint(r, p, **{**kw, "sample_ids": (ids, ids.astype(float))})
    buf = np.empty(6*8+1, dtype=np.uint8)
    x = np.ndarray((1, 6), dtype=np.float64, offset=1, buffer=buf)
    x[0] = [0, 1, .1, .1, 0, 10]
    a = joint(x, mode="known_cov")
    assert a["p"][0] == pytest.approx(.0493321956399218)


def test_repeated_donors_and_plex_laplace():
    rng = np.random.default_rng(124)
    d = np.repeat(np.arange(12), 8)
    plex = np.tile(np.arange(8), 12)
    arm = d % 2
    u = rng.normal(size=(2, 12))
    r = u[0, d]+rng.normal(size=len(d))
    p = u[1, d]+rng.normal(size=8)[plex]+rng.normal(size=len(d))+.4*r
    ids = np.arange(len(d))
    kw = dict(X=np.c_[np.ones(len(d)), arm], contrast=[0, 1], donor=d,
              plex=plex, sample_ids=(ids, ids), tissue=(arm, arm), condition=(arm, arm))
    z = joint(r[None], p[None], **kw)
    assert z["testable"][0] and z["flags"][0] & 1
    assert z["estimate"][0] == pytest.approx((p-r)[arm == 1].mean() -
                                              (p-r)[arm == 0].mean(), abs=2e-5)


def test_weak_identification_and_unknown_weights():
    n = 24
    donor = np.arange(n)
    pi = .5 + 1e-12*np.sin(donor)
    y = np.cos(donor)[None]
    z = mix(y, np.c_[pi, 1-pi], donor % 2, donor)
    assert z["status"][0] == STATUS.index("WEAK_ID")
    with pytest.raises(ValueError):
        mix(y, None, donor % 2, donor)


# Run as a script for the standalone C sanitizer check. This deliberately
# bypasses ctypes and checks the ABI and each kernel's output buffers.
_DRIVER = r"""
#include "qm_joint_multiomic.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
enum { G=16,N=96 };
static double y[G*N],pred[G*N],x[N*2],v[31*G],rna[G*N],pi[2*N],z[G*N*2];
static int32_t d[N],b[N],arm[N],st[G],flags[G];
static int64_t id[N],other[N];
static uint8_t state[G*N];
static double rnd(void){return (double)rand()/RAND_MAX-.5;}
int main(void){
 srand(127);
 double c[]={0,1},lim[N]={0};
 qm_out out={1,sizeof out,v,st,flags,31*G,G};
 qm_plan h={.abi=1,.bytes=sizeof(qm_cross),.g=G,.n=N,.p=2,.na=12,.nb=8,
 .top=4,.threads=4,.eb=1,.a=d,.b=b,.x=x,.c=c,.alpha=.05};
 for(int i=0;i<N;i++){
 d[i]=i/8;b[i]=i%8;id[i]=other[i]=i;arm[i]=d[i]%2;
 x[2*i]=1;x[2*i+1]=arm[i];pi[2*i]=.5+.6*rnd();pi[2*i+1]=1-pi[2*i];
 }
 for(int k=0;k<G*N;k++){
 int i=k%N;
 pred[k]=rnd();y[k]=rnd()+.25*pred[k]+.1*b[i]+.05*d[i];rna[k]=rnd();
 z[2*k]=rnd()+3;z[2*k+1]=rnd()+4;
 }
 qm_cross cr={h,1,y,pred,NULL};cr.h.p=1;
 double ones[N];for(int i=0;i<N;i++)ones[i]=1;
 cr.h.x=ones;
 assert(!qm_glmm_crossed_eb_c(&cr,&out)&&st[0]==0&&v[18*G]>0);
 cr.mode=3;
 assert(!qm_glmm_crossed_eb_c(&cr,&out)&&st[0]==0&&isfinite(v[30*G]));
 cr.h=h;cr.mode=0;cr.pred=NULL;
 assert(!qm_glmm_crossed_eb_c(&cr,&out)&&st[0]==0&&v[2*G]<=10);
 out.nval=1;assert(qm_glmm_crossed_eb_c(&cr,&out)<0);out.nval=31*G;
 for(int i=0;i<N;i++){y[i]=3;y[N+i]=NAN;}
 assert(!qm_glmm_crossed_eb_c(&cr,&out)&&st[0]&&st[1]&&isnan(v[G]));
 cr.h.x=ones;cr.h.p=1;cr.h.c=c+1;cr.h.top=1;cr.h.na=5;
 for(int i=0;i<N;i++)d[i]=i%5;
 assert(!qm_glmm_crossed_eb_c(&cr,&out)&&st[2]==0&&v[2*G+2]<=4);
 /* Exactly balanced, zero donor variance, positive residual variance. */
 cr.h.na=8;cr.h.eb=0;
 for(int i=0;i<N;i++){d[i]=i/12;y[i]=(i%2)?1:-1;}
 assert(!qm_glmm_crossed_eb_c(&cr,&out)&&st[0]==0&&v[13*G]==0);
 cr.h.na=4;for(int i=0;i<N;i++)d[i]=i%4;
 assert(!qm_glmm_crossed_eb_c(&cr,&out)&&st[2]==QM_JOINT_DF);
 for(int i=0;i<N;i++){
 d[i]=i;double p=.6*rna[i]+rnd()+.8*arm[i];
 state[i]=p<=0;y[i]=p>0?p:NAN;
 }
 h.g=1;h.na=N;h.nb=0;h.bytes=sizeof(qm_pair);
 qm_pair q={.h=h,.rid=id,.pid=other,.rna=rna,.prot=y,.state=state,
 .limit=lim,.missing=1,.gamma_scale=.25};
 assert(!qm_joint_rna_prot_c(&q,&out)&&st[0]==0&&v[21]>0&&isfinite(v[21]));
 other[0]=-1;assert(!qm_joint_rna_prot_c(&q,&out)&&st[0]==QM_JOINT_UNPAIRED);
 h.g=G;h.bytes=sizeof(qm_mix);h.p=0;
 qm_mix m={h,1,2,arm,pi,z};
 assert(!qm_composition_decompose_c(&m,&out)&&st[0]==0&&fabs(v[25*G])<1e-10);
 m.mode=0;
 assert(!qm_composition_decompose_c(&m,&out)&&st[0]==0);
 for(int i=0;i<2*N;i++)pi[i]=.5;
 assert(!qm_composition_decompose_c(&m,&out)&&st[0]==QM_JOINT_NONID);
 puts("Pillar 3 sanitizer driver passed");
}
"""


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(dir=root) as td:
        exe = Path(td) / "driver"
        subprocess.run(["gcc", "-std=c99", "-O1", "-g", "-Wall", "-Wextra",
                        "-Werror", "-fopenmp", "-fno-omit-frame-pointer",
                        "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                        "-no-pie", "-Inative", "native/quickmaffs_joint_multiomic.c",
                        "-x", "c", "-", "-lm", "-o", exe], cwd=root,
                       input=_DRIVER, text=True, check=True)
        subprocess.run([exe], check=True, env={**os.environ,
                       "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
                       "UBSAN_OPTIONS": "halt_on_error=1"})
