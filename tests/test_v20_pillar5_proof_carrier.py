"""Frozen Pillar 5 traps. QM_RELEASE=1 adds 10,000 null panels and the 20k benchmark.
Run with the standalone native library built and sys.modules['scipy'] = None.
"""
import ctypes as ct
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import pytest

from quickmaffs import proof_carrier as pc

R = os.environ.get("QUICKMAFFS_RSCRIPT") or shutil.which("Rscript") or "Rscript"
ROOT = Path(__file__).resolve().parents[1]
RELEASE = os.getenv("QM_RELEASE") == "1"
C = [0., 1.]


def design(n=24):
    return np.column_stack([np.ones(n), np.arange(n) >= n//2])


def normal(seed, G=64, n=24):
    return np.random.Generator(np.random.PCG64(seed)).standard_normal((G, n))


def log(n=24):
    return dict(units=np.arange(n), family="log", selection="none")


def replay(bundle):
    if shutil.which(R) is None and not Path(R).is_file():
        pytest.skip("Rscript unavailable")
    timings = pc.verify_proof(bundle["directory"], bundle["manifest_sha256"],
                              scope=bundle["scope"], rscript=R)
    print(bundle["scope"], timings)
    return timings


def test_T01_frozen_power():
    status = pc._bind("latent_status", [ct.c_void_p])
    X = design()
    panel = dict(family="log", controls=np.ones(512), spherical=True)
    clean = 10000 if RELEASE else 100
    alarms = detected = 0
    start = time.perf_counter()
    for seed in range(clean):
        y = normal(50000+seed, 512)
        job = pc._Job(y, X, C, **panel)
        value = status(job.handles[0])
        assert value in (10, 11)
        alarms += value == 11
        if seed < 100:
            donor = normal(70000+seed, 512, 8)
            hidden = np.sqrt(.65)*donor.repeat(3, axis=1)+np.sqrt(.35)*y
            job = pc._Job(hidden, X, C, **panel)
            detected += status(job.handles[0]) == 11
            if seed == 0:
                fp = job.fingerprint()
                assert fp["route"] == "REFUSE_PENDING_UNIT_METADATA"
                assert "units" not in fp
                assert pc.fingerprint(y, X, C, **panel)["latent"] == "CLEAR"
    print("T01", detected, alarms, clean, time.perf_counter()-start)
    assert detected >= 99
    assert pc.binomial_tail(detected, 100, .95) < .05
    if RELEASE:
        assert 1-pc.binomial_tail(alarms+1, clean, .001) < .05
    p = .5+math.asin(-1/11)/math.pi
    assert pc.binomial_tail(295, 512, p) <= .0005/276 < pc.binomial_tail(294, 512, p)


def test_negative_controls():
    for n in (8, 24):
        y = normal(31, 512, n)
        sd = np.geomspace(.05, 20, n)
        if n == 8:
            collapsed = pc.fingerprint(y*sd, design(n), C, weight=1/sd**2, **log(n))
            assert collapsed["reason"] == "INSUFFICIENT_SUPPORT"
            sd = np.tile([.05, .05, 20, 20], 2)
        f = pc.fingerprint(y*sd, design(n), C, weight=1/sd**2, spherical=True,
                           controls=np.ones(512), **log(n))
        assert f["latent"] == "CLEAR" and f["eligible"]
    nb = np.random.default_rng(81).negative_binomial(10, .35, (512, 24))
    f = pc.fingerprint(nb, design(), C, family="counts", controls=np.ones(512),
                       exposure=np.ones(24), spherical=True)
    assert f["latent"] == "LATENT_NULL_UNVERIFIED" and f["family"] == "COUNT"
    assert f["reason"] == "REFUSE_UNSUPPORTED_REGIME"
    for top, route in [("repeated", "GLMM_EB"), ("crossed", "CROSSED_GLMM_EB"), ("spatial", "SPATIAL_REML")]:
        f = pc.fingerprint(y, design(), C, family="log", units=np.tile(np.arange(12), 2), topology=top)
        assert f["route"] == route and f["pairs"] == pytest.approx(12)
        assert f["valid"] == len(y) and not f["supported"]


def test_T02_batch():
    y, X = normal(2), design()
    for batch, reason in [(X[:, 1], "CONTRAST_ALIASED"), (np.arange(24)%2, "CLEAR")]:
        r = pc.autopilot(y, np.c_[X, batch], [0, 1, 0], batch=batch, **log())
        assert r["fingerprint"]["reason"] == reason
        if reason != "CLEAR":
            assert not r["confirmatory"] and r["fit"] is None


def test_T03_spike():
    y = np.random.default_rng(3).poisson(35, (40, 12))
    kw = dict(family="counts", exposure=np.ones(12), units=np.arange(12))
    assert pc.fingerprint(y, design(12), C, **kw)["rows"][0]["status"] == "CLEAR"
    y[0, 8] = 10**9
    r = pc.autopilot(y, design(12), C, **kw)
    assert r["fingerprint"]["rows"][0]["influential_sample"] == 8 and not r["confirmatory"]
    assert not pc.autopilot(y, design(12), C, **log(12))["fit"][0]["testable"]
    x = design(12)
    x[:, 1] = np.arange(12) == 7
    assert pc.fingerprint(y, x, C, **kw)["reason"] == "SINGLE_UNIT_IDENTIFICATION"


def test_T04_mnar():
    x = design(80)
    limit = x[:, 1]*1.2-1.
    original = normal(4, 8, 80)+np.linspace(-.4, .5, 8)[:, None]
    y = np.where(original < limit, np.nan, original)
    assert pc.fingerprint(original, x, C, **log(80))["eligible"]
    f = pc.fingerprint(y, x, C, **log(80))
    assert f["reason"] == "MISSING_UNKNOWN" and f["arm_missingness"][1] > f["arm_missingness"][0]
    assert f["missingness_slope"] > 0
    r = pc.autopilot(y, x, C, units=np.arange(80), family="censored", sigma=1, limit=limit)
    assert r["fingerprint"]["route"] == "TOBIT"
    # Independent optimisation of the observed likelihood in vanilla R.
    expr = """y <- matrix(scan('stdin',quiet=TRUE),ncol=80,byrow=TRUE)
    mle <- function(a,l) optimize(function(m)
      -sum(dnorm(a,m,1,log=TRUE),na.rm=TRUE)-sum(is.na(a))*pnorm(l-m,log.p=TRUE),
      c(-10,10),tol=1e-11)$minimum
    options(digits=17)
    cat(apply(y,1,function(z)mle(z[41:80],.2)-mle(z[1:40],-1)))"""
    if shutil.which(R) is None and not Path(R).is_file():
        pytest.skip("Rscript unavailable")
    data = " ".join("NA" if np.isnan(v) else repr(float(v)) for v in y.ravel())
    ref = subprocess.check_output([R, "--vanilla", "-e", expr], text=True, input=data)
    np.testing.assert_allclose([a["effect"] for a in r["fit"]], np.fromstring(ref, sep=" "), atol=1e-7, rtol=0)


def test_T05_leakage():
    y = normal(5, 1000)
    score = abs(y[:, :12].mean(1)-y[:, 12:].mean(1))
    chosen = np.argsort(score)[-50:]
    fp = pc.fingerprint(y[chosen], design(), C, family="log", selection="reused")
    assert fp["reason"] == "REFUSE_SELECTION_LEAKAGE"
    rng = np.random.default_rng(51)
    nb = rng.negative_binomial(5, .1, y.shape)
    split = rng.binomial(nb, .5)
    chosen_nb = np.argsort(abs(split[:, :12].mean(1)-split[:, 12:].mean(1)))[-50:]
    f = pc.fingerprint((nb-split)[chosen_nb], design(), C, family="counts", exposure=np.ones(24),
                       selection="nb_thinning")
    assert f["reason"] == "REFUSE_SELECTION_LEAKAGE"
    holdout = pc.fingerprint(normal(6, 1000)[chosen], design(), C, selection="holdout",
                             family="log", units=np.arange(24))
    assert holdout["eligible"]


def test_T06_per_feature_graph():
    plex = np.repeat(np.arange(4), 8)
    bridge = np.arange(32)%8 >= 6
    arm = np.where(bridge, -1, plex//2)
    pool = np.where(bridge, 0, -1)
    X = np.column_stack((np.ones(32), arm == 1))
    y = normal(6, 4, 32)
    opts = dict(plex=plex, arm=arm, bridge_pool=pool, **log(32))
    assert pc.fingerprint(y, X, C, **opts)["valid"] == 4
    y[0, bridge & (plex > 1)] = np.nan
    y[2, bridge & (plex == 0)] = np.nan
    y[3, bridge & (plex > 1) & (np.arange(32) != 22)] = np.nan
    f = pc.fingerprint(y, X, C, **opts)
    assert [r["status"] for r in f["rows"]] == ["BRIDGE_COLLAPSE", "CLEAR", "CLEAR",
                                                   "SINGLE_UNIT_IDENTIFICATION"]
    assert f["masks"] == 4 and f["valid"] == 2


def test_T07_svd():
    y = normal(7)
    x = np.c_[design(), np.arange(24)]
    kw = log()
    a = pc.autopilot(y, x, [0,1,0], **kw)
    b = pc.autopilot(y, np.c_[x, x[:,2]*1e12], [0,1,0,0], **kw)
    assert b["fingerprint"]["rank"] == 3
    np.testing.assert_allclose([r["effect"] for r in a["fit"]], [r["effect"] for r in b["fit"]])
    assert pc.fingerprint(y, np.c_[x,x[:,1]], [0,1,0,0], **kw)["reason"] == "CONTRAST_ALIASED"
    assert pc.fingerprint(y, x, [0,0,0], **kw)["reason"] == "INVALID_CONTRAST"
    w = np.linspace(0, 2, 24)
    fp = pc.fingerprint(y, x, [0,1,0], weight=w, **kw)
    np.testing.assert_allclose(x.T@fp["dual"], [0,1,0], atol=1e-12)


@pytest.mark.parametrize("df", [3, 4, 19, 20])
def test_T08_floor(df):
    n = df+2
    f = pc.fingerprint(normal(8, n=n), design(n), C, **log(n))
    assert f["residual_df"] == df
    assert f["pca_be_eligible"] == (df>=20)
    assert f["reason"] == ("INSUFFICIENT_RESIDUAL_DF" if df==3 else "CLEAR")


def test_T09_fixed_depth():
    # Fixed 10,000 reads. Independent spike-in reference halves after the shift.
    y = np.tile([100, 9900], (24,1)).T
    kw = dict(exposure=np.ones(24), family="counts", estimand="absolute")
    anchors = [1,0]
    assert abs(pc.fingerprint(y, design(), C, anchors=anchors, **kw)["scale_discrepancy"]) < 1e-12
    y[:, 12:] = [[50], [9950]]
    assert pc.fingerprint(y, design(), C, **kw)["reason"] == "ABSOLUTE_SCALE_UNIDENTIFIED"
    fp = pc.fingerprint(y, design(), C, anchors=anchors, **kw)
    for key in ["scale_discrepancy", "scale_min", "scale_max"]:
        assert fp[key] == pytest.approx(1, abs=1e-12)
    assert fp["scale_warning"]


def test_T10_variance(tmp_path):
    y = normal(10, 512)
    assert not pc.fingerprint(y, design(), C, comparable=True, **log())["heterogeneous"]
    y[256:] *= 8
    y[-2:] *= 100
    r = pc.autopilot(y, design(), C, comparable=True, **log())
    assert r["fingerprint"]["heterogeneous"]
    assert r["fit"][400]["prior_variance"] > r["fit"][0]["prior_variance"]*25
    b = pc.emit_proof(r, [0, 400], scope=3, directory=tmp_path)
    replay(b)
    raw = (tmp_path/"receipt.json").read_bytes()
    data = (tmp_path/"evidence.qmb").read_bytes()
    assert pc._verify(raw,len(raw),data,len(data),1)==-6


def test_validation_and_diagnostic(tmp_path):
    kw = dict(family="counts", exposure=np.ones(8))
    for v in (-1., .5, np.inf, float(2**53+2)):
        assert pc.fingerprint(np.full((2,8),v), design(8), C, **kw)["reason"] == "INVALID_INPUT"
    assert pc.fingerprint(np.ones((2,8)), design(8), C)["family"] == "AMBIGUOUS_INTEGER"
    assert pc.fingerprint(np.ones((2,8)), design(8), C, family="counts")["reason"] == "INVALID_INPUT"
    r = pc.autopilot(np.full((2,8),np.nan), design(8), C, **kw)
    assert not r["confirmatory"]
    replay(pc.emit_proof(r, scope=0, directory=tmp_path))
    with pytest.raises(ValueError):
        pc.emit_proof(r, [0], scope=4, directory=tmp_path)


def test_sentinel_and_tamper(tmp_path):
    r = pc.autopilot([2**np.arange(8)], design(8), C, assignment="random", **log(8))
    cal = r["calibration"]
    assert cal["assignments"] == 70 and cal["fpr"] == cal["fwer"] == 2/70
    assert cal["status"] == "PASS" and not r["confirmatory"]
    for scope in (1,4,3):
        proof = pc.emit_proof(r, [0], directory=tmp_path, scope=scope)
        replay(proof)
    raw = (tmp_path/"receipt.json").read_bytes()
    manifest = json.loads(raw)
    head = manifest["headline_features"][0]
    assert head["p_randomisation_exact"] == 2/70 and head["strict"] == 0 and head["ties"] == 2
    qmb = tmp_path/"evidence.qmb"
    data = qmb.read_bytes()
    for i in (0, 13*8, 37*8, 38*8, len(data)-1):
        b = bytearray(data)
        b[i] ^= 1
        assert pc._verify(raw, len(raw), bytes(b), len(b), 3) == -6
    assert pc._verify(raw,len(raw),data,len(data)-8,3) == -6
    assert pc._verify(raw,len(raw),data,len(data),4) == -6
    manifest["assumptions"]["samples"].reverse()
    (tmp_path/"receipt.json").write_bytes(pc._json(manifest))
    with pytest.raises(ValueError, match="manifest"):
        pc.verify_proof(tmp_path, proof["manifest_sha256"])
    (tmp_path/"receipt.json").write_bytes(raw)
    qmb.write_bytes(bytes(b))
    assert subprocess.run([R, "--vanilla", "verify.R", "receipt.json", "evidence.qmb"],
                          cwd=tmp_path, capture_output=True).returncode != 0
    with pytest.raises(ValueError, match="integrity"):
        pc.verify_proof(tmp_path, proof["manifest_sha256"])


def test_assignment_and_determinism(tmp_path):
    y = normal(14, 128, 8)
    y[0, 4:] += 5
    strata = np.tile(np.arange(4), 2)
    for mode in ("paired", "stratified"):
        r = pc.autopilot(y, design(8), C, strata=strata, assignment=mode, **log(8))
        assert r["calibration"]["assignments"] == 16
    blocked = pc.autopilot(y, design(8), C, assignment="stratified", strata=design(8)[:,1],
                           enumeration_limit=0, **log(8))
    assert blocked["calibration"]["status"]=="CALIBRATION_UNIDENTIFIED"
    hashes = set()
    for t in (1, 2, 4, 8):
        r = pc.autopilot(y, design(8), C, assignment="random", n_threads=t, tau=.2,
                         enumeration_limit=0, n_perm=64, seed=65, **log(8))
        b = pc.emit_proof(r, [0,3], directory=tmp_path, scope=2)
        hashes.add((r["calibration"]["assignment_sha256"], b["content_sha256"],
                    sha256((tmp_path/"evidence.qmb").read_bytes()).hexdigest()))
    assert len(hashes) == 1
    replay(b)
    assert pc.sensitivity(.1, 1, 12, .2)["gamma_star"] == 0
    assert pc.sensitivity(3,1,8)["gamma_star"] == pytest.approx(.992311440, abs=1e-8)


def test_whole_pipeline(tmp_path):
    if shutil.which(R) is None and not Path(R).is_file():
        pytest.skip("Rscript unavailable")
    y = normal(55, 12, 8)
    r = pc.autopilot(y, design(8), C, assignment="random", proof_dir=tmp_path, features=[0,2],
                     rscript=R, **log(8))
    print("full", r["calibration"],r["replay_seconds"])
    assert r["confirmatory"] and len(r["influence"]) == 16
    ref = pc.run_certified(y[:,1:],design(8)[1:],C,**log(7))
    for key in ("effect","se","p_parametric"):
        assert r["influence"][0][key] == pytest.approx(ref["fit"][0][key])
    assert pc.run_certified(y,design(8),C,**log(8))["reason"]=="CALIBRATION_UNIDENTIFIED"


def test_null_calibration():
    r = pc.autopilot(normal(1337, 64), design(), C, assignment="random", enumeration_limit=0,
                     n_perm=4096, seed=1701, **log())
    cal = r["calibration"]
    print("null",cal)
    assert cal["assignments"] == 4096 and cal["status"] == "PASS"
    if shutil.which(R) is None and not Path(R).is_file():
        pytest.skip("Rscript unavailable")
    expr = f"options(digits=17);cat(binom.test({cal['sample_hits']},4096,conf.level=.99)$conf.int)"
    cp = subprocess.check_output([R, "--vanilla", "-e", expr], text=True)
    np.testing.assert_allclose([cal["lower"],cal["upper"]],np.fromstring(cp,sep=" "),atol=1e-13,rtol=0)


def test_workload(tmp_path):
    G = 20000 if RELEASE else 128
    y = normal(120, G)
    y[:3,12:] += 2
    start = time.perf_counter()
    r = pc.autopilot(y, design(), C, assignment="random", n_perm=256, weight=np.linspace(.9, 1.1, 24),
                     offset=np.linspace(-.1, .1, 24), **log())
    elapsed = time.perf_counter()-start
    assert r["calibration"]["assignments"] == 256
    print("workload", G, elapsed, r["calibration"])
    b = pc.emit_proof(r, range(10), directory=tmp_path, scope="conditional_fit")
    timings = replay(b)
    if RELEASE:
        assert max(timings.values()) < 5


# This translation unit is compiled from stdin, so no extra test files are needed.
DRIVER = r'''
#include "quickmaffs_proof_carrier.c"
#include <assert.h>
static unsigned int seed = 42;
static double noise(void) {
    seed=seed*1664525u+1013904223u;
    return (double)seed/4294967296.-.5;
}
static int sink(void *ctx,const uint8_t *p,size_t n){
    (void)p; *(size_t*)ctx+=n;return 0;
}
int main(void) {
    enum {N=24,G=20000};
    double X[N*2],C[2]={0,1},*y=calloc(G*N,sizeof(double)),limit[N],sigma[N],exposure[N];
    int32_t arm[N],unit_id[N],pool[N],plex[N];
    uint8_t controls[512];
    memset(controls,1,sizeof controls);
    for(int i=0;i<N;i++){
        unit_id[i]=i;X[2*i]=1;arm[i]=i>=12;X[2*i+1]=arm[i];pool[i]=-1;plex[i]=i/6;
        sigma[i]=exposure[i]=1;limit[i]=-.25+.25*arm[i];
    }
    for(int i=0;i<G*N;i++)y[i]=noise();
    Data d={.abi_version=QM_PROOF_ABI_VERSION,.struct_size=sizeof(Data),.G=G,.N=N,.P=2,.Q=1,
        .X=X,.C=C,.Y=y,.unit=unit_id,.family=QM_PROOF_LOG,.arm=arm,.flags=QM_PROOF_SELECTION_DECLARED,.assignment=QM_PROOF_RANDOM};
    Opt o;qm_proof_defaults(&o);o.permutations=3;
    FP *f=NULL;Fit *fit=NULL;Cert *cert=NULL;
    assert(!qm_regime_fingerprint_c(&d,&o,&f)&&f->valid==G);
    assert(!qm_fit_certified_c(&d,&o,f,&fit)&&fit->valid>0);
    assert(!qm_self_audit_cert_c(&d,&o,f,fit,&cert)&&cert->b==3);
    size_t bytes=0;uint64_t g=0;
    assert(!qm_emit_proof_receipt(&d,&o,f,fit,cert,&g,1,sink,&bytes)&&bytes>0);
    assert(!qm_proof_export_json(cert,QM_PROOF_CERT,sink,&bytes));
    qm_certificate_free(cert);qm_fit_free(fit);qm_fingerprint_free(f);
    d.G=512;d.flags=QM_PROOF_SPHERICAL;d.unit=NULL;d.controls=controls;
    for(int i=0;i<512*N;i+=3){double t=noise();for(int j=0;j<3;j++)y[i+j]=t+.2*noise();}
    assert(!qm_regime_fingerprint_c(&d,&o,&f)&&f->latent==QM_PROOF_DETECTED);
    qm_fingerprint_free(f);
    d.controls=NULL;d.unit=unit_id;d.flags=QM_PROOF_LEAKAGE;
    assert(!qm_regime_fingerprint_c(&d,&o,&f)&&!strcmp(f->reason,"REFUSE_SELECTION_LEAKAGE"));
    qm_fingerprint_free(f);d.flags=QM_PROOF_SELECTION_DECLARED;
    for(int i=0;i<N;i++)X[2*i+1]=0;
    assert(!qm_regime_fingerprint_c(&d,&o,&f)&&!strcmp(f->reason,"CONTRAST_ALIASED"));
    qm_fingerprint_free(f);
    for(int i=0;i<N;i++)X[2*i+1]=arm[i];
    for(int i=0;i<512*N;i++)y[i]=i%7;
    d.family=QM_PROOF_COUNT;d.offset=exposure;y[1]=1e9;
    assert(!qm_regime_fingerprint_c(&d,&o,&f)&&f->rows[0].spike>.99);
    qm_fingerprint_free(f);
    d.family=QM_PROOF_LOG;d.offset=NULL;
    for(int i=0;i<512*N;i++){double t=noise();y[i]=t<limit[i%N]?NAN:t;}
    assert(!qm_regime_fingerprint_c(&d,&o,&f)&&!strcmp(f->reason,"MISSING_UNKNOWN"));
    qm_fingerprint_free(f);
    d.family=QM_PROOF_CENSORED;d.dpc=sigma;d.limit=limit;
    assert(!qm_regime_fingerprint_c(&d,&o,&f)&&!qm_fit_certified_c(&d,&o,f,&fit));
    qm_fit_free(fit);qm_fingerprint_free(f);
    d.family=QM_PROOF_LOG;d.limit=d.dpc=NULL;d.plex=plex;d.bridge_pool=pool;
    for(int i=0;i<512*N;i++)y[i]=noise();
    for(int i=0;i<N;i+=6){arm[i]=-1;pool[i]=0;y[i]=NAN;}
    assert(!qm_regime_fingerprint_c(&d,&o,&f)&&!strcmp(f->rows[0].design->reason,"BRIDGE_COLLAPSE"));
    qm_fingerprint_free(f);
    X[0]=NAN;
    assert(!qm_regime_fingerprint_c(&d,&o,&f)&&!strcmp(f->reason,"INVALID_INPUT"));
    qm_fingerprint_free(f);d.G=UINT64_MAX;
    assert(qm_regime_fingerprint_c(&d,&o,&f)==QM_PROOF_ESIZE);
    free(y);puts("driver PASS");return 0;
}
'''


@pytest.mark.parametrize("parallel", [False, True])
def test_sanitizers(tmp_path, parallel):
    import sys
    if sys.platform != "linux" or shutil.which("gcc") is None:
        pytest.skip("GCC ASan/UBSan check runs on Linux GCC")
    exe = tmp_path/"driver"
    cmd = ["gcc","-std=c99","-Wall","-Wextra","-Werror","-O0","-g",
           "-fsanitize=address,undefined","-fno-omit-frame-pointer","-no-pie","-fno-sanitize-recover=all"]
    if parallel:
        cmd.append("-fopenmp")
    subprocess.run(cmd+["-I",ROOT/"native","-x","c","-","-lm","-o",exe],
                   input=DRIVER,text=True,check=True)
    env = dict(os.environ, OMP_NUM_THREADS="4", ASAN_OPTIONS="detect_leaks=1:halt_on_error=1",
               UBSAN_OPTIONS="halt_on_error=1")
    run = subprocess.run([exe],env=env,check=True,capture_output=True,text=True)
    assert run.stdout.strip()=="driver PASS" and not run.stderr
