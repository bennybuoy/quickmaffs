"""Black-box S4 replay and re-sealed numerical forgeries. No SciPy."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import pytest

from quickmaffs import proof_carrier as pc


R = os.environ.get("QUICKMAFFS_RSCRIPT") or shutil.which("Rscript") or "Rscript"


def _require_r():
    if shutil.which(R) is None and not Path(R).is_file():
        pytest.skip("Rscript unavailable")
    return R
NATIVE = Path(__file__).resolve().parents[1] / "native"
FILES = ("receipt.json", "evidence.qmb", "verify.c", "verify.R")
FLAGS = ["cc", "-std=c99", "-O2", "-ffp-contract=off"]


def inputs(kind, G=12):
    rng = np.random.default_rng(987)
    if kind in ("linear", "nb"):
        u = np.arange(8)
    else:
        u = np.repeat(np.arange(6), [2, 3, 2, 3, 2, 3] if kind == "cr2" else 3)
    arm = (u >= u.max()/2).astype(float)
    n = len(u)
    X = np.c_[np.ones(n), arm]
    opts = dict(units=u, family="counts" if kind == "nb" else "log",
                assignment="random" if n == 8 else "cluster", selection="none", tau=.1)
    y = rng.normal(size=(G, n))
    if kind == "nb":
        opts["exposure"] = np.linspace(.9, 1.1, n)
        y = rng.negative_binomial(4, .2, (G, n))
        y[0, arm == 1] += 80
    else:
        if kind in ("mixed", "crossed", "weighted", "boundary"):
            opts["topology"] = "repeated" if kind in ("mixed", "boundary") else "crossed"
            if opts["topology"] == "crossed":
                opts["batch"] = np.arange(n) % 3
            y[1:] += rng.normal(size=(G-1, 6))[:, u]
            if kind == "weighted":
                opts["weight"] = np.linspace(.8, 1.15, n)
            if kind == "boundary":
                y[0] = np.tile([-1., 0., 1.], 6)
        if kind == "cr2":
            y[-1] = 1  # masked for every assignment
        y[0, arm == 1] += 5
    return y, X, opts


def build(root, kind, scope=4, G=12):
    y, X, opts = inputs(kind, G)
    result = pc.run_certified(y, X, [0, 1], **opts)
    bundle = pc.emit_proof(result, [0, 1], directory=root, scope=scope)
    return result, bundle


def execute(root, cmd, success=True):
    t = time.perf_counter()
    run = subprocess.run([*cmd, "receipt.json", "evidence.qmb"], cwd=root, text=True,
                         capture_output=True, env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))
    elapsed = time.perf_counter()-t
    if success:
        assert run.returncode == 0 and run.stdout.strip() == "PASS" and not run.stderr, run.stderr
    else:
        assert run.returncode != 0 and not run.stdout, run
    return elapsed


@pytest.mark.parametrize("kind", ["linear", "nb", "cr2", "mixed", "crossed", "weighted"])
def test_standalone(tmp_path, kind):
    result, bundle = build(tmp_path, kind)
    manifest = json.loads((tmp_path/"receipt.json").read_bytes())
    if kind == "linear":
        assert manifest["schema"] == "qm.proof/2.0"
    else:
        assert manifest["schema"] == "qm.proof/2.1"
        assert manifest["regime"] == {"nb": "S4_NB_HUBER", "cr2": "S4_CR2_CLUSTERED"}.get(kind, "S4_GLMM_EB")
        data = np.fromfile(tmp_path/"evidence.qmb", "<f8")
        assert data[0] == 2021 and data[7] == (70 if kind == "nb" else 20)
        assert (tmp_path/"receipt.json").read_bytes().startswith(b'{"content_sha256":"'+bundle["content_sha256"].encode())
    subprocess.run([*FLAGS, "verify.c", "-lm", "-o", "verify"], cwd=tmp_path, check=True)
    r_exe = _require_r()
    timings = [execute(tmp_path, cmd) for cmd in (["./verify"], [r_exe, "--vanilla", "verify.R"])]
    print(kind, "C and R seconds", timings, result["calibration"]["assignments"])
    assert max(timings) < 5


def seal(path):
    return sha256(path.read_bytes()).hexdigest()


def reseal(root, x):
    """Give a forged proof fresh hashes, including the externally supplied pins."""
    x.tofile(root/"evidence.qmb")
    evidence = seal(root/"evidence.qmb")
    raw = (root/"receipt.json").read_bytes()
    old = json.loads(raw)["evidence_sha256"]
    raw = raw.replace(old.encode(), evidence.encode())
    pos = len(b'{"content_sha256":"')
    raw = raw[:pos]+sha256(raw[pos+64:]).hexdigest().encode()+raw[pos+64:]
    (root/"receipt.json").write_bytes(raw)
    digest = seal(root/"receipt.json")
    (root/"verify.R").write_text(pc._r_source(digest, x.tobytes()))
    (root/"verify.c").write_text(pc._c_source(digest, int(x[1]), True))
    (root/"SHA256SUMS").write_text("".join(f"{seal(root/name)}  {name}\n" for name in FILES))
    return pc._verify(raw, len(raw), x.tobytes(), x.nbytes, int(x[1]))


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    import sys
    if sys.platform != "linux" or shutil.which("gcc") is None:
        pytest.skip("GCC ASan/UBSan driver check runs on Linux GCC")
    # Same standalone translation unit with the trusted pin supplied by
    # the test process. The unmodified bundles above use compile-time pins.
    root = tmp_path_factory.mktemp("san")
    src = pc._c_source("pin", 3, True).replace('"pin"', 'getenv("EXPECTED")', 1)
    exe = root/"driver"
    subprocess.run(["gcc", "-std=c99", "-O0", "-ffp-contract=off", "-g", "-no-pie",
                    "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                    "-fno-omit-frame-pointer", "-x", "c", "-", "-lm", "-o", exe],
                   input=src, text=True, check=True)
    return exe


def check_driver(root, driver, ok):
    env = dict(os.environ, EXPECTED=seal(root/"receipt.json"),
               ASAN_OPTIONS="detect_leaks=1:halt_on_error=1", UBSAN_OPTIONS="halt_on_error=1")
    result = subprocess.run([driver, "receipt.json", "evidence.qmb"], cwd=root,
                            capture_output=True, text=True, env=env)
    assert result.returncode == (0 if ok else 1) and result.stderr == "", result.stderr
    assert result.stdout == ("PASS\n" if ok else "")


def reject(root, x, driver):
    assert reseal(root, x) == -6
    check_driver(root, driver, False)
    execute(root, [_require_r(), "--vanilla", "verify.R"], False)


def proof(root, kind, driver, scope=4, G=12):
    build(root, kind, scope, G)
    x = np.fromfile(root/"evidence.qmb", "<f8")
    assert reseal(root, x) == 0
    check_driver(root, driver, True)
    execute(root, [_require_r(), "--vanilla", "verify.R"])
    return x


def test_T1_integrity(tmp_path):
    r_exe = _require_r()
    _, bundle = build(tmp_path, "cr2")
    subprocess.run([*FLAGS, "verify.c", "-lm", "-o", "verify"], cwd=tmp_path, check=True)
    for name in FILES:
        path = tmp_path/name
        data = bytearray(path.read_bytes())
        i = -5 if name == "receipt.json" else len(data)//2
        data[i] ^= 1
        path.write_bytes(data)
        for cmd in (["./verify"], [r_exe, "--vanilla", "verify.R"]):
            execute(tmp_path, cmd, False)
        raw, ev = [(tmp_path/f).read_bytes() for f in FILES[:2]]
        if name in FILES[:2]:
            assert pc._verify(raw, len(raw), ev, len(ev), 4) == -6
        with pytest.raises(ValueError):
            pc.verify_proof(tmp_path, bundle["manifest_sha256"], scope=4, rscript=r_exe)
        data[i] ^= 1
        path.write_bytes(data)


def test_T2_decode(tmp_path, driver):
    x = proof(tmp_path, "cr2", driver)
    for j, value in [(3, np.nan), (-1, np.inf), (10, -np.inf), (6, 2.5)]:
        forged = x.copy()
        forged[j] = value
        reject(tmp_path, forged, driver)


def test_T3_stationarity(tmp_path, driver):
    x = proof(tmp_path, "nb", driver)
    records = len(x)-2*(17+8)
    # Intercept and treatment coefficient. Change the headline to agree
    # with the forged log2 contrast, so checking the effect alone cannot help.
    x[records-12*2:records-12*2+2] += 1e-7
    x[records+1] += 1e-7/np.log(2.)
    reject(tmp_path, x, driver)


@pytest.mark.parametrize("scope", [3, 4])
def test_T4_family_prior(tmp_path, driver, scope):
    x = proof(tmp_path, "nb", driver, scope)
    j = len(x)-2*(17+8)-12*3-2
    assert x[j] > 0 and x[j+1] > 0
    x[j+(scope-3)] += 1e-7
    reject(tmp_path, x, driver)


def test_T5_masked_denominator(tmp_path, driver):
    x = proof(tmp_path, "cr2", driver)
    row = x[-2*(17+15):]
    assert row[16] == pytest.approx(row[5]*12)
    row[16] *= 11/12
    reject(tmp_path, x, driver)


def test_T6_identification(tmp_path, driver):
    y, X, opts = inputs("cr2")
    for a in (np.where(np.arange(15)==0, 1, X[:, 1]), (opts["units"]==0).astype(int)):
        fp = pc.fingerprint(y, np.c_[np.ones(15), a], [0, 1], **opts)
        assert not fp["supported"]
        assert fp["reason"] in ("INVALID_CLUSTER_ASSIGNMENT", "SINGLE_UNIT_IDENTIFICATION")
    x = proof(tmp_path, "cr2", driver)
    x[16+15*2+2] = 1
    reject(tmp_path, x, driver)


def test_T7_face_and_cap(tmp_path, driver):
    x = proof(tmp_path, "boundary", driver, G=5)
    row = len(x)-2*(17+18)
    assert x[row-5] == 1 and x[row+4] == 4
    forged = x.copy()
    forged[row+4] = 16
    reject(tmp_path, forged, driver)
    assert x[row-4] == 3
    x[row-4] = 1
    x[row-5-3*5+4] = 0
    reject(tmp_path, x, driver)


def test_T8_orbit(tmp_path, driver):
    x = proof(tmp_path, "cr2", driver)
    stream = 16+15*2+2+4*15
    x[stream+7:stream+13] = x[stream:stream+6]
    reject(tmp_path, x, driver)


@pytest.mark.parametrize("kind", ["within", "blocked", "count_covariate"])
def test_replay_layout_and_nuisance(tmp_path, kind, driver):
    rng = np.random.default_rng(606)
    if kind == "count_covariate":
        arm = np.arange(10) % 2
        X = np.c_[np.ones(10), arm, np.linspace(-1, 1, 10)]
        y = rng.negative_binomial(6, .12, size=(12, 10))
        y[0, 0] = 1200
        result = pc.run_certified(y, X, [0, 1, 0], family="counts", units=np.arange(10),
                                  exposure=np.ones(10), selection="none", assignment="paired",
                                  strata=np.arange(10)//2)
        scope = 4
    else:
        unit = np.repeat(np.arange(6), 2)
        # Two assignments with six donors plus twelve stratum IDs take
        # exactly as many doubles as two unblocked sample assignments.
        arm = np.arange(12) % 2 if kind == "within" else unit % 2
        scope = 3 if kind == "within" else 4
        opts = {} if scope == 3 else dict(assignment="cluster", strata=np.array([0, 0, 1, 2, 1, 2])[unit])
        y = rng.normal(size=(5, 12))
        result = pc.run_certified(y, np.c_[np.ones(12), arm], [0, 1], family="log",
                                  topology="repeated", units=unit, selection="none", **opts)
    bundle = pc.emit_proof(result, [1], scope=scope, directory=tmp_path)
    assert bundle["scope"].startswith("S"+str(scope))
    assert result["calibration"]["assignments"] == {"within": 0, "blocked": 2, "count_covariate": 32}[kind]
    check_driver(tmp_path, driver, True)
    execute(tmp_path, [_require_r(), "--vanilla", "verify.R"])


def test_crossed_plex_c_api(tmp_path):
    """Exercise native handle ownership from preflight to final byte write."""
    driver = r'''
#include "qm_proof_carrier.h"
#include <assert.h>
#include <math.h>
static int sink(void *ctx,const uint8_t *bytes,size_t n) {
    assert(bytes != NULL);
    *(size_t *)ctx += n;
    return 0;
}
int main(void) {
    enum {N=18,G=12};
    double y[G*N],X[N*2],c[2]={0,1};
    int32_t unit[N],plex[N],arm[N];
    for(int i=0;i<N;i++){
        unit[i]=i/3;
        plex[i]=i%3;
        arm[i]=(i>=9);
        X[2*i]=1;
        X[2*i+1]=arm[i];
        for(int g=0;g<G;g++)
            y[g*N+i]=sin(2.1*i+g)+cos(unit[i]+g)+.1*plex[i];
    }
    qm_data_v2 d={.abi_version=QM_PROOF_ABI_VERSION,.struct_size=sizeof d,.G=G,.N=N,.P=2,.Q=1,
        .X=X,.C=c,.Y=y,.arm=arm,.unit=unit,.plex=plex,.family=QM_PROOF_LOG,
        .flags=QM_PROOF_SELECTION_DECLARED,.topology=QM_PROOF_CROSSED,.assignment=QM_PROOF_CLUSTER};
    qm_proof_options_v2 opt;
    qm_proof_defaults(&opt);
    opt.requested_scope=QM_PROOF_FULL;
    qm_fingerprint_v2 *fp=NULL;
    qm_fit_v2 *fit=NULL;
    qm_certificate_v2 *cert=NULL;
    assert(!qm_regime_fingerprint_c(&d,&opt,&fp));
    assert(!qm_fit_certified_c(&d,&opt,fp,&fit));
    assert(!qm_self_audit_cert_c(&d,&opt,fp,fit,&cert));
    size_t size=0;
    uint64_t g=0;
    assert(!qm_emit_proof_receipt(&d,&opt,fp,fit,cert,&g,1,sink,&size));
    assert(size>0 && d.plex==plex && !d.batch);
    qm_certificate_free(cert);
    qm_fit_free(fit);
    qm_fingerprint_free(fp);
    return 0;
}
'''
    import sys
    if sys.platform != "linux" or shutil.which("gcc") is None:
        pytest.skip("GCC ASan/UBSan check runs on Linux GCC")
    exe = tmp_path/"plex"
    subprocess.run(["gcc", "-std=c99", "-O0", "-Wall", "-Wextra", "-Werror", "-g", "-no-pie",
                    "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                    "-fno-omit-frame-pointer", "-I", NATIVE, NATIVE/"quickmaffs_proof_carrier.c",
                    "-x", "c", "-", "-lm", "-o", exe], input=driver, text=True, check=True)
    result = subprocess.run([exe], capture_output=True, text=True,
                            env=dict(os.environ, ASAN_OPTIONS="detect_leaks=1:halt_on_error=1",
                                     UBSAN_OPTIONS="halt_on_error=1"))
    assert result.returncode == 0 and not result.stderr, result.stderr
