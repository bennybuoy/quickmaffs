"""Crossed log-integral oracles and independent calibration panels for 22C."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from pathlib import Path
import subprocess

import numpy as np
import pytest

from quickmaffs import joint_multiomic as jm

ROOT = Path(__file__).resolve().parents[1]


def _design(arm, donor=None, plex=None):
    i = np.arange(len(arm))
    return dict(X=np.c_[np.ones(len(i)), arm], contrast=[0, 1],
                donor=i if donor is None else donor, plex=plex, sample_ids=(i, i),
                tissue=(i, i), condition=(arm, arm), missing="dpc")


def _panels(rng, size, reps, jackknife):
    # Each independent calibrator has a known intensity, eight detection
    # trials and a paired response. Fit a binomial logit and a coupling OLS.
    x = np.linspace(-1.8, 1.8, size)
    design = np.c_[np.ones(size), x]
    y = x + rng.normal(0, .68, (reps, size))
    coef = y @ np.linalg.pinv(design).T
    se = np.sqrt(np.sum((y-coef@design.T)**2, axis=1)/((size-2)*(x@x)))
    hits = rng.binomial(8, 1/(1+np.exp(-1.2*x)), (reps, size))
    eta = np.zeros((reps, 2))
    for _ in range(12):
        p = 1/(1+np.exp(-eta@design.T))
        fisher = (design.T * (8*p*(1-p))[:, None, :]) @ design
        score = (hits-8*p) @ design
        step = np.linalg.solve(fisher, score[..., None])[..., 0]
        eta += step
    assert np.abs(step).max() < 1e-10 and np.all(eta[:, 1] > 0)
    if not jackknife:
        return zip(coef[:, 1], se, eta, np.linalg.inv(fisher))

    # Delete a calibration *feature*, keeping all eight trials together.
    # Warm start the deleted binomial fits at the full-panel solution.
    # Closed-form deletion for the linear regression uses its hat diagonal.
    pinv = np.linalg.pinv(design)
    leverage = (design*pinv.T).sum(axis=1)
    deleted_k = coef[:, 1, None] - (y-coef@design.T)*pinv[1]/(1-leverage)
    deleted_logit = np.empty((reps, size, 2))
    for j in range(size):
        keep = np.arange(size) != j
        X = design[keep]
        est = eta.copy()
        for _ in range(8):
            prob = 1/(1+np.exp(-est@X.T))
            info = (X.T * (8*prob*(1-prob))[:, None, :]) @ X
            score = (hits[:, keep]-8*prob) @ X
            change = np.linalg.solve(info, score[..., None])[..., 0]
            est += change
            if np.abs(change).max() < 1e-11:
                break
        assert np.abs(change).max() < 1e-10
        deleted_logit[:, j] = est
    factor = (size-1)/size
    deleted_k -= deleted_k.mean(axis=1, keepdims=True)
    deleted_logit -= deleted_logit.mean(axis=1, keepdims=True)
    se = np.sqrt(factor*np.sum(deleted_k**2, axis=1))
    cov = factor*(deleted_logit.transpose(0, 2, 1)@deleted_logit)
    return zip(coef[:, 1], se, eta, cov)


def _null_batch(size, batch, jackknife=True):
    rng = np.random.default_rng(2200+size+100*batch)
    reps = 2000
    arm = np.arange(96) % 2
    kw = _design(arm)
    r = 2*arm + rng.normal(size=(reps, len(arm)))
    y = 2*arm + .4*(r-2*arm) + np.sqrt(.84)*rng.normal(size=r.shape)
    miss = rng.random(y.shape) > 1/(1+np.exp(-1.2*y))
    y[miss] = np.nan
    rates = [miss[:, arm == a].mean() for a in range(2)]
    naive = adjusted = 0
    for i, (k, se, (a, b), cov) in enumerate(_panels(rng, size, reps, jackknife)):
        opts = dict(kw, kappa=k, dpc=[[a], [b], [1.]])
        raw = jm.run_joint_rna_prot(r[i:i+1], y[i:i+1], **opts)
        fit = jm.run_joint_rna_prot(r[i:i+1], y[i:i+1], **opts,
                                     kappa_se=se, dpc_cov=cov, cal_df=size-2)
        assert raw["testable"][0] and fit["testable"][0]
        naive += raw["p"][0] <= .05
        adjusted += fit["p"][0] <= .05
    print("jackknife" if jackknife else "model-based", size, batch, "low/high missing", rates, "naive/adjusted",
          naive, adjusted, reps, flush=True)
    return naive, adjusted, reps, *rates


@pytest.mark.parametrize("size", [25, 40])
def test_calibration_null(size):
    # Same draws as the model-based diagnostic (_null_batch(..., False)).
    # Keep the original 2,000-panel pilot as batch zero. Five fixed
    # batches reduce Monte Carlo SE at 5% from 0.49 to 0.22 percentage points.
    with ThreadPoolExecutor(max_workers=4) as executor:
        batches = np.array(list(executor.map(lambda b: _null_batch(size, b), range(5))))
    naive, adjusted, reps = batches[:, :3].sum(axis=0)
    low, high = batches[:, 3:].mean(axis=0)
    print("pooled", size, low, high, naive, adjusted, reps, flush=True)
    assert .49 < low < .51 and high < .2
    assert naive/reps > .10 and .025 < adjusted/reps <= .055


def _crossed(d, blocks, repeats):
    i = np.arange(blocks*d*d*repeats)
    block = i//(repeats*d*d)
    donor = i//(repeats*d)
    plex = d*block + i//repeats % d
    return donor, plex, i % 2


@pytest.mark.parametrize("d", [2, 3, 4])
def test_crossed_profile(d):
    rng = np.random.default_rng(22000+d)
    blocks = 4
    donor, plex, arm = _crossed(d, blocks, 2)
    r = rng.normal(size=len(arm)) + rng.normal(size=blocks*d)[donor]
    y = (.35*r + .3*arm + rng.normal(size=blocks*d)[donor]
         + rng.normal(size=blocks*d)[plex] + rng.normal(size=len(arm)))
    score = (1.5*y + rng.logistic(size=len(y))).reshape(blocks, -1)
    y[(score < np.median(score, axis=1, keepdims=True)).ravel()] = np.nan
    kw = _design(arm, donor, plex)
    kw.update(dpc=[[0.], [1.5], [1.]])
    if d == 2:
        kw.update(dpc_cov=[.05, -.01, .02], kappa_se=.05, cal_df=23)
    fit = jm.run_joint_rna_prot(r[None], y[None], threads=1, **kw)
    print("crossed", 2*d, fit["status"], fit["se"], fit["integration_flags"], flush=True)
    assert fit["status"][0] == 0 and fit["integration_flags"][0] == 48
    assert fit["n_nondetect"][0] == len(arm)//2
    assert 0 < fit["se"][0] < np.inf
    batch = jm.run_joint_rna_prot(np.tile(r, (4, 1)), np.tile(y, (4, 1)),
                                  threads=4, **kw)
    for key, value in fit.items():
        if isinstance(value, np.ndarray):
            assert batch[key].tobytes() == np.tile(value, 4).tobytes(), key


_DRIVER = r"""
#include "quickmaffs_joint_multiomic.c"
#include <assert.h>
double crossed_component(int d, int order, const double *y, const uint8_t *state,
               const double *curve, double da, double db) {
  int n = 2*d*d, m = 2*d;
  qm_pair q = {.h={.n=n}, .dpc=curve, .missing=2};
  Joint j = {.q=&q,.n=n,.state=state,.y=y};
  Component c = {.m=m,.donors=d,.j=&j,.order=order,
                 .nodes=order==21 ? node21 : node15,
                 .logw=order==21 ? log_w21 : log_w15};
  Pool *pool = pools(1, 2048*(m+2) + 4*m*m + 32*n);
  assert(pool);
  Term *rows = (Term *)take(pool,n*((sizeof(Term)+7)/8));
  FOR(i,n) {
    rows[i]=(Term){c.terms,0,1,da,db,i/(2*d),d+i/2%d,i};
    c.terms=rows+i;
  }
  T7Rule rules[9]={0};
  j.rules=rules;
  prepare_t7(rules+m,m,pool);
  double val=integrate(&c,*pool,NULL);
  release(pool);
  return val;
}
"""


@pytest.fixture(scope="module")
def component(tmp_path_factory):
    path = tmp_path_factory.mktemp("crossed")/"oracle.so"
    subprocess.run(["cc", "-std=c99", "-O3", "-shared", "-Wall", "-Wextra", "-Werror",
                    "-fPIC", "-I", ROOT/"native", "-x", "c", "-", "-lm", "-o", path],
                   input=_DRIVER, text=True, check=True)
    fn = ct.CDLL(str(path)).crossed_component
    fn.argtypes = [ct.c_int]*2 + [ct.c_void_p]*3 + [ct.c_double]*2
    fn.restype = ct.c_double
    return fn


def _oracle(y, state, dpc, load, rng):
    # Independent mode, information and logistic-normal integration. Draw
    # 50,000 independent Gaussian vectors and their antithetic partners.
    m = load.shape[1]
    obs = state == 0
    A, B = load[obs], load[~obs]
    a, b, _ = dpc[:, ~obs]
    nodes, mass = np.polynomial.hermite_e.hermegauss(64)
    mass /= np.sqrt(2*np.pi)
    mode = np.zeros(m)
    for _ in range(12):
        t = 1/(1+np.exp(a[:, None]+b[:, None]*((B@mode)[:, None]+nodes)))
        prob = t@mass
        grad = b*((t*(1-t))@mass)/prob
        curv = grad**2 + b**2*((t*(1-t)*(2*t-1))@mass)/prob
        information = np.eye(m) + A.T@A + (B.T*curv)@B
        step = np.linalg.solve(information, mode+A.T@(A@mode-y[obs])+B.T@grad)
        mode -= step
    assert np.linalg.norm(step) < 1e-12
    chol = np.linalg.cholesky(information)
    z = rng.normal(size=(50000, m))
    draws = np.r_[z, -z]
    u = mode + np.linalg.solve(chol.T, draws.T).T
    logw = .5*np.sum(draws**2-u**2, axis=1) - np.log(chol.diagonal()).sum()
    logw -= .5*np.sum((u@A.T-y[obs])**2, axis=1)
    for i, row in enumerate(B):
        logits = a[i] + b[i]*((u@row)[:, None]+nodes)
        logw += np.log((1/(1+np.exp(logits)))@mass)
    weights = np.exp(logw-logw.max()).reshape(2, -1).mean(axis=0)
    se = weights.std(ddof=1)/np.sqrt(len(weights))/weights.mean()
    return -logw.max()-np.log(weights.mean()), se


@pytest.mark.parametrize("d", [2, 3, 4])
def test_high_dimensional_oracle(component, d):
    rng = np.random.default_rng(22200+d)
    donor, plex, arm = _crossed(d, 1, 2)
    # Two reporters in every donor-by-plex cell, exactly one non-detect.
    n = len(arm)
    state = arm.astype(np.uint8)
    dpc = np.tile([[0.], [1.5], [1.]], (1, n))
    da, db = .3, .25
    load = np.c_[da*np.eye(d)[donor], db*np.eye(d)[plex]]
    y = rng.normal(size=n) + load@rng.normal(size=2*d)

    def value(order):
        return component(d, order, y.ctypes.data, state.ctypes.data, dpc.ctypes.data, da, db)

    ref, se = _oracle(y, state, dpc, load, rng)
    errors = [value(order)-ref for order in (0, 15, 21)]
    print("dimension", 2*d, "oracle SE", se, "Laplace, 512, 2048 errors", errors)
    assert se < 2.5e-5 and max(map(abs, errors[1:])) < 1e-4
    state.fill(0)
    V = np.eye(n)+load@load.T
    exact = .5*(np.linalg.slogdet(V)[1]+y@np.linalg.solve(V, y))
    assert abs(value(0)-exact) < 1e-12
    assert value(15) == value(21) == value(0)


def _example():
    rng = np.random.default_rng(22)
    arm = np.arange(96) % 2
    r = rng.normal(size=(3, len(arm))) + 2*arm
    p = rng.normal(size=r.shape) + 2*arm
    p[rng.random(p.shape) > 1/(1+np.exp(-1.2*p))] = np.nan
    return r, p, _design(arm)


@pytest.mark.parametrize("cov", [np.array([[.15, .01], [.01, .06]]), np.diag([.15, 0.])])
def test_shift_and_product_df(cov):
    r, p, kw = _example()
    curve = np.array([[0.], [1.2], [1.]])
    raw = jm.run_joint_rna_prot(r, p, dpc=curve, **kw)
    kw.update(kappa_se=.1, cal_df=23)
    fit = jm.run_joint_rna_prot(r, p, dpc=curve, dpc_cov=cov, **kw)
    assert fit["testable"].all()
    model = raw["se"]**2
    extra = (fit["var_P"]+fit["var_R"]-2*fit["cov_RP"]-model
             + .01*(fit["beta_R"]**2+fit["var_R"]))
    np.testing.assert_allclose(fit["se"]**2, model+extra, rtol=1e-13)
    np.testing.assert_allclose(fit["df"], (model+extra)**2/(model**2/raw["df"]+extra**2/23),
                               rtol=1e-13)
    A = np.array([[1., -10.], [0., 1.]])
    curve[0] -= 10*curve[1]
    shifted = jm.run_joint_rna_prot(r, p+10, dpc=curve, dpc_cov=A@cov@A.T, **kw)
    for key, value in fit.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_allclose(shifted[key], value, rtol=0, atol=1e-10, err_msg=key)
    print("shift max df difference", np.max(np.abs(fit["df"]-shifted["df"])))


def _cov(fit):
    return np.array([[fit["var_R"][0], fit["cov_RP"][0]],
                     [fit["cov_RP"][0], fit["var_P"][0]]])


def test_profile_derivative_against_refits():
    r, p, kw = _example()
    kw["X"][:, 1] *= 1000
    kw["contrast"] = [0, 1000]
    curve = np.array([[-4.8], [1.2], [1.]])
    cov = np.array([[.2, -.032], [-.032, .018]])

    def run(delta, **opts):
        result = jm.run_joint_rna_prot(r[:1], p[:1]+4, dpc=curve+delta, **kw, **opts)
        assert result["testable"][0]
        return result

    def beta(delta):
        fit = run(delta)
        return np.array([fit["beta_R"][0], fit["beta_P"][0]])

    h = .002
    jac = np.stack([(beta(step)-beta(-step))/(2*h)
                    for step in h*np.eye(3)[:2, :, None]], axis=1)
    actual = _cov(run(0, dpc_cov=cov))-_cov(run(0))
    expected = jac@cov@jac.T
    print("profile vs refit", actual, expected)
    assert actual[1, 1] > .001
    np.testing.assert_allclose(actual, expected, rtol=.01, atol=1e-6)


def test_shapes_and_guards():
    r, p, kw = _example()
    n = r.shape[1]
    kw["dpc"] = [[0], [1.2], [1]]
    cov = np.array([[.05, -.01], [-.01, .02]])
    packed = cov.ravel()[[0, 1, 3]]
    matrices = np.tile(cov, (n, 1, 1))

    def run(a, **opts):
        return jm.run_joint_rna_prot(r[:1], p[:1], dpc_cov=a, **kw, **opts)

    global_fit = run(cov)
    sample_fit = run(matrices)
    assert global_fit["testable"][0] and sample_fit["testable"][0]
    assert global_fit["var_P"][0] != sample_fit["var_P"][0]
    np.testing.assert_array_equal(_cov(global_fit), _cov(run(packed)))
    for rows in (matrices.reshape(n, 4).T, np.tile(packed[:, None], (1, n))):
        np.testing.assert_array_equal(_cov(run(rows)), _cov(sample_fit))
    # A group without non-detects must contribute exactly zero.
    inactive = matrices.copy()
    inactive[np.isnan(p[0])] = 0
    np.testing.assert_array_equal(_cov(run(inactive)), _cov(run(None)))
    for bad in ([-1, 0, 1], [1, 2, 1], [0, 1e-15, 1], [1, np.nan, 1]):
        assert run(bad)["status"][0] == jm.STATUS.index("COV")
    for opts in (dict(kappa_se=-1), dict(kappa_se=np.nan), dict(cal_df=-1),
                 dict(cal_df=np.inf), dict(vk=.5, kappa_se=1)):
        with pytest.raises(ValueError):
            run(cov, **opts)
    with pytest.raises(ValueError):
        run([[1, .1], [.2, 1]])
    with pytest.raises(ValueError):
        run(matrices[:2])
    with pytest.raises(ValueError):
        run(None, dpc_group=np.arange(n))
    plex = np.arange(n)//12
    kw["plex"] = plex
    fit = run(matrices[:8], dpc_group=plex)
    assert fit["testable"][0]
    np.testing.assert_array_equal(_cov(fit), _cov(run(np.tile(packed[:, None], (1, 8)),
                                                    dpc_group=plex)))


def test_summary_and_legacy_abi():
    summary = np.array([[2., 2., .1, .2, .05, 20.]])
    fit = jm.run_joint_rna_prot(summary, mode="known_cov", kappa_se=.2, cal_df=23)
    calibration = .04*(4+.1)
    assert fit["se"][0]**2 == pytest.approx(.2+calibration)
    assert fit["df"][0] == pytest.approx((.2+calibration)**2/(.2**2/20+calibration**2/23))
    q = jm._Pair(jm._Plan(1, jm._Pair.dpc_cov.offset, 1, alpha=.05),
                 mode=2, summary=summary.ctypes.data, cal_df=-1, n_dpc_groups=-1)
    legacy = jm._run(q)
    assert legacy["testable"][0] and legacy["se"][0]**2 == pytest.approx(.2)
    q.h.bytes += 1
    with pytest.raises(ValueError):
        jm._run(q)


def test_native_safety(tmp_path):
    main = r"""
int main(void) {
  enum { N=48, G=4 };
  double x[N*2], r[G*N], y[G*N], dpc[N*3], values[24*G], contrast[2]={0,1};
  double cov[3]={.08,.01,.02};
  int64_t ids[N];
  uint8_t state[N*G];
  qmi donor[N], status[G], flags[G], groups[N]={0};
  FOR(i,N) {
    x[2*i]=1; x[2*i+1]=i%2;
    donor[i]=i; ids[i]=i;
    dpc[i]=0; dpc[N+i]=1.5; dpc[2*N+i]=1;
    FOR(g,G) {
      int k=g*N+i;
      r[k]=cos(i)+.3*(i%2);
      state[k]=(i%3==0);
      y[k]=state[k]?NAN:sin(i)+.4*r[k]+.1*g;
    }
  }
  qm_pair pair={.h={.abi=1,.bytes=sizeof(qm_pair),.g=G,.n=N,.p=2,.na=N,
                   .threads=4,.a=donor,.x=x,.c=contrast,.alpha=.05},
                .rid=ids,.pid=ids,.state=state,.rna=r,.prot=y,.missing=2,.dpc=dpc,
                .dpc_cov=cov,.dpc_group=groups,.n_dpc_groups=1,.cal_df=23};
  qm_out out={1,sizeof(qm_out),values,status,flags,24*G,G};
  assert(!qm_joint_rna_prot_c(&pair,&out));
  FOR(i,G) assert(status[i]==QM_JOINT_OK && isfinite(values[G+i]));
  groups[0]=1;
  assert(qm_joint_rna_prot_c(&pair,&out)<0);
  size_t old=offsetof(qm_pair,dpc_cov);
  qm_pair *legacy=malloc(old);
  pair.h.bytes=old;
  memcpy(legacy,&pair,old);
  assert(!qm_joint_rna_prot_c(legacy,&out));
  free(legacy);
  double curve[96];
  FOR(i,32) { curve[i]=0; curve[32+i]=1.5; curve[64+i]=1; }
  assert(isfinite(crossed_component(4,21,r,state,curve,.3,.25)));
  /* Two distinct active widths (4,6) and a repeated 4 in one gene.
     The order comparison must reuse both prefixes in the same pool. */
  enum { M=34 };
  int32_t a[M], b[M];
  int pos=0, offset=0;
  for (int d=2; d<=4; d++) {
    int width=d==4 ? 2 : d;
    FOR(row,2*width*width) {
      a[pos]=offset+row/(2*width);
      b[pos]=offset+(row/2)%width;
      state[pos]=pos%2;
      y[pos]=state[pos] ? NAN : sin(pos);
      dpc[pos]=0; dpc[M+pos]=1.5; dpc[2*M+pos]=1;
      pos++;
    }
    offset+=width;
  }
  pair.h.n=M; pair.h.a=a; pair.h.b=b;
  Pool *work=pools(1,2048*16+8192);
  Joint j={.q=&pair,.n=M,.nd=7,.np=7,.m=14,.k=11,.p=2,.state=state,
           .r=r,.y=y,.pool=*work,.quad_order=15};
  double params[11]={0,0,0,0,0,.3,0,-1,0,-1,-1}, probe=0;
  assert(prepare_rules(&j,params,&probe,&j.pool)==2);
  size_t used=j.pool.used;
  double coarse=joint_value(&j,params);
  assert(isfinite(coarse) && isfinite(joint_eval(&j,params,21,NULL)));
  assert(joint_value(&j,params)==coarse && j.pool.used==used);
  release(work);
  for (int m=31;m<=33;m++) {
    Pool *pool=pools(1,2048*(m+2));
    T7Rule rule={0};
    prepare_t7(&rule,m,pool);
    FOR(i,1024*(m+1)) assert(isfinite(rule.z[i]));
    FOR(i,2) assert(isfinite(rule.log_norm[i]));
    release(pool);
  }
  return 0;
}
"""
    import shutil, sys
    if sys.platform != "linux" or shutil.which("gcc") is None:
        pytest.skip("GCC ASan/UBSan check runs on Linux GCC")
    exe = tmp_path/"check"
    subprocess.run(["gcc", "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror", "-fopenmp",
                    "-fno-omit-frame-pointer", "-fsanitize=address,undefined",
                    "-fno-sanitize-recover=all", "-no-pie", "-I", ROOT/"native",
                    "-x", "c", "-", "-lm", "-o", exe], input=_DRIVER+main, text=True, check=True)
    subprocess.run([exe], check=True)


def test_complete_gaussian_dpc_noop():
    r, p, opts = _example()
    y = np.nan_to_num(p)
    base = jm.run_joint_rna_prot(r, y, **dict(opts, missing="complete"))
    known = jm.run_joint_rna_prot(r, y, dpc=[[0], [1.2], [1.]],
                                   dpc_cov=[.15, .01, .06], **opts)
    for key in ("beta_P", "var_P", "se", "df", "p"):
        np.testing.assert_array_equal(known[key], base[key])
