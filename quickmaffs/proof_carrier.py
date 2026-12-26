"""Proof carrier v2. Build native/libquickmaffs_proof_carrier.so first.

Rows are features. Supply explicitly declared units, selection history and
assignment mechanism. Spherical controls must be fixed in advance, independent
and correctly whitened. A diagnostic route is not an estimator capability.
"""
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time

import numpy as np

from ._native_loader import load_native_library

_NATIVE = Path(__file__).resolve().parents[1] / "native"
_lib = load_native_library("quickmaffs_proof_carrier", env_var="QUICKMAFFS_PROOF_CARRIER_SO")
_ptr, _u32, _u64, _real = ct.c_void_p, ct.c_uint32, ct.c_uint64, ct.c_double
_Write = ct.CFUNCTYPE(ct.c_int, _ptr, _ptr, ct.c_size_t)
_VERSION = 0x00020000
_SCOPES = ("S0_INTEGRITY", "S1_SCORE", "S2_CONDITIONAL_FIT", "S3_RAW_ESTIMATOR", "S4_FULL_CERTIFICATE")


def _fields(kind, names):
    return [(name, kind) for name in names.split()]


class _Data(ct.Structure):
    _fields_ = (_fields(_u32, "abi_version struct_size") + _fields(_u64, "G N P Q")
                + _fields(_ptr, "Y X C offset weight unit batch plex bridge_pool stratum arm "
                          "observed controls anchors limit dpc coords Z")
                + _fields(_u32, "family estimand assignment topology")
                + _fields(_u64, "flags coord_dim z_dim") + _fields(_ptr, "metadata")
                + _fields(_u64, "metadata_bytes"))


class _Options(ct.Structure):
    _fields_ = (_fields(_u32, "abi_version struct_size")
                + _fields(_real, "alpha latent_alpha tau gamma_scale mu_scale_shift rv_fraction fpr_limit")
                + _fields(_u64, "seed permutations enumeration_limit")
                + _fields(_u32, "min_residual_df min_factor_df n_threads requested_scope")
                + _fields(_u64, "flags"))


def _bind(name, args, result=ct.c_int):
    if _lib is None:
        def unavailable(*args):
            raise RuntimeError("Build the quickmaffs_proof_carrier library first")
        return unavailable
    fn = getattr(_lib, "qm_" + name)
    fn.argtypes, fn.restype = args, result
    return fn


_defaults = _bind("proof_defaults", [_ptr], None)
_preflight = _bind("regime_fingerprint_c", [_ptr]*3)
_fit = _bind("fit_certified_c", [_ptr]*4)
_audit = _bind("self_audit_cert_c", [_ptr]*5)
_influence = _bind("influence_c", [_ptr, _ptr, _u64, _Write, _ptr])
_emit = _bind("emit_proof_receipt", [_ptr]*6 + [_u64, _Write, _ptr])
_verify = _bind("verify_proof_c", [ct.c_char_p, _u64, ct.c_char_p, _u64, _u32])
_export = _bind("proof_export_json", [_ptr, _u32, _Write, _ptr])
_free = [_bind(name + "_free", [_ptr], None) for name in ("fingerprint", "fit", "certificate")]
binomial_tail = _bind("binomial_tail", [ct.c_int, ct.c_int, _real], _real)
_sensitivity = _bind("sensitivity", [_real]*5 + [_ptr]*3)


def _check(code):
    if code:
        raise ValueError("proof carrier " + {-1: "invalid input", -2: "size limit", -3: "allocation failed",
                         -4: "numerical failure", -5: "unsupported regime or scope",
                         -6: "integrity or replay failed", -7: "unidentified feature"}.get(code, str(code)))


def sensitivity(effect, se, df, tau=0., alpha=.05):
    """Student–Gaussian scale breakpoint, bracket and quadrature error estimate."""
    lo, hi, err = _real(), _real(), _real()
    _check(_sensitivity(effect, se, df, tau, alpha, ct.byref(lo), ct.byref(hi), ct.byref(err)))
    return dict(gamma_star=hi.value, lower=lo.value, quadrature_error=err.value)


def _collect(fn, *args):
    buf = bytearray()

    @_Write
    def append(_, ptr, n):
        buf.extend(ct.string_at(ptr, n))
        return 0

    _check(fn(*args, append, None))
    return bytes(buf)


def _ids(x):
    x = np.asarray(x)
    if x.ndim != 1 or any(i is None or (isinstance(i, (float, np.floating)) and not np.isfinite(i)) for i in x):
        raise ValueError("missing or invalid unit ID")
    return np.unique(x, return_inverse=True)[1]


def _names(ids, n):
    names = list(map(str, range(n) if ids is None else ids))
    if len(names) != n or len(set(names)) != n:
        raise ValueError("IDs must be unique and aligned")
    return names


class _Job:
    """Own immutable input copies until all dependent native handles are freed."""
    def __init__(self, Y, X, contrast, *, units=None, batch=None, family="auto", estimand="relative",
                 assignment="observational", topology="independent", selection="unknown",
                 controls=None, spherical=False, comparable=False, anchors=None, exposure=None,
                 offset=None, weight=None, observed=None, plex=None, arm=None, bridge_pool=None,
                 strata=None, limit=None, sigma=None, coords=None, Z=None,
                 sample_ids=None, feature_ids=None, alpha=.05, tau=0., mu_scale_shift=0.,
                 rv_fraction=1., seed=1, n_perm=256, enumeration_limit=4096, n_threads=0):
        self.handles = [_ptr(), _ptr(), _ptr()]
        self.arrays = {}
        Y, X, contrast = map(np.asarray, (Y, X, contrast))
        G, N = Y.shape
        if X.ndim != 2 or X.shape[0] != N or contrast.shape != (X.shape[1],):
            raise ValueError("expected Y[G,N], X[N,P], contrast[P]")
        if family == "counts" and Y.dtype.kind in "iu" and np.any(Y > 2**53):
            raise ValueError("counts exceed binary64 exact range")
        if arm is None and N and np.isfinite(X).all():
            u1 = np.linalg.lstsq(X, np.ones(N), rcond=None)[0]
            if (np.max(np.abs(X @ u1 - 1.0)) <= 1e-10
                    and abs(float(contrast @ u1)) <= 1e-10):
                # The contrast fixes the orientation, even in a cell-means basis.
                candidates = list(X.T)
                if X.shape[1] == 2:
                    other = np.any(X != X[0], axis=1)
                    if other.any() and np.all(X[other] == X[other][0]):
                        candidates.append(other)
                for column in candidates:
                    if not (np.isin(column, [0, 1]).all() and column.min() != column.max()):
                        continue
                    for candidate in (column, 1 - column):
                        v = np.linalg.lstsq(X, candidate, rcond=None)[0]
                        if (np.max(np.abs(X @ v - candidate)) <= 1e-10
                                and abs(contrast @ v - 1) <= 1e-10):
                            arm = candidate
                            break
                    if arm is not None:
                        break
        if topology == "crossed" and plex is not None and bridge_pool is None:
            if batch is not None:
                raise ValueError("supply one crossed factor B")
            batch, plex = plex, None
        if plex is not None:
            if bridge_pool is None or arm is None:
                raise ValueError("bridge design needs arm and pool IDs")
            # Include every plex and each distinct pool in the rank witness.
            plex = _ids(plex)
            pool, arm = np.asarray(bridge_pool), np.asarray(arm)
            if pool.shape != (N,) or arm.shape != (N,) or not np.array_equal(pool >= 0, arm == -1):
                raise ValueError("bridge channels require pool>=0 and arm=-1")
            extra = [plex == i for i in np.unique(plex)] + [pool == i for i in np.unique(pool[pool >= 0])]
            X = np.column_stack([X, *extra])
            contrast = np.r_[contrast, np.zeros(len(extra))]
            bridge_pool = np.full(N, -1)
            bridge_pool[arm == -1] = _ids(pool[arm == -1])
        P = X.shape[1]
        d = self.data = _Data(_VERSION, ct.sizeof(_Data), G, N, P, 1)
        o = self.opt = _Options()
        _defaults(ct.byref(o))
        for value in (seed, n_perm, enumeration_limit, n_threads):
            if not isinstance(value, (int, np.integer)) or not 0 <= value < 2**64:
                raise ValueError("invalid integer option")
        if n_threads > 1024:
            raise ValueError("thread limit")
        o.seed, o.permutations, o.enumeration_limit, o.n_threads = seed, n_perm, enumeration_limit, n_threads
        o.alpha, o.tau, o.mu_scale_shift, o.rv_fraction = alpha, tau, mu_scale_shift, rv_fraction
        d.family = ("auto", "counts", "log", "censored").index(family)
        d.estimand = ("relative", "geometric", "absolute").index(estimand)
        d.assignment = ("observational", "random", "stratified", "paired", "cluster").index(assignment)
        d.topology = ("independent", "repeated", "crossed", "spatial").index(topology)
        d.flags = (int(bool(spherical)) | (8 if comparable else 0)
                   | {"unknown": 0, "none": 16, "reused": 18, "nb_thinning": 18, "holdout": 20}[selection])
        if exposure is not None:
            if offset is not None or family != "counts":
                raise ValueError("supply exposure only for counts")
            offset = exposure
        if sigma is not None:
            sigma = np.broadcast_to(sigma, (N,))

        def attach(name, x, shape, dtype=np.float64):
            if x is None:
                return
            if np.shape(x) != shape or np.iscomplexobj(x):
                raise ValueError(f"invalid {name}, expected real {shape}")
            if dtype == np.uint8 and not np.isin(x, [0, 1]).all():
                raise ValueError("mask must be binary")
            a = np.array(x, dtype=dtype, order="C", copy=True)
            a.flags.writeable = False
            self.arrays[name] = a
            setattr(d, name, a.ctypes.data)

        attach("Y", Y, (G, N))
        attach("X", X, (N, P))
        attach("C", contrast, (P,))
        for key, a in (("unit", units), ("plex", plex), ("batch", batch), ("stratum", strata)):
            if a is not None:
                attach(key, _ids(a), (N,), np.int32)
        if arm is not None and not np.isin(arm, [-1, 0, 1]).all():
            raise ValueError("invalid arm")
        attach("arm", arm, (N,), np.int32)
        attach("bridge_pool", bridge_pool, (N,), np.int32)
        for key, a in (("offset", offset), ("weight", weight), ("limit", limit), ("dpc", sigma)):
            attach(key, a, (N,))
        attach("observed", observed, (G, N), np.uint8)
        attach("controls", controls, (G,), np.uint8)
        attach("anchors", anchors, (G,), np.uint8)
        for key, dim, a in (("coords", "coord_dim", coords), ("Z", "z_dim", Z)):
            if a is not None:
                setattr(d, dim, np.shape(a)[1])
                attach(key, a, (N, getattr(d, dim)))
        self.features = _names(feature_ids, G)
        self.meta = dict(samples=_names(sample_ids, N), selection=selection, assignment=assignment,
                         topology=topology, family=family, estimand=estimand)
        self.args = ct.byref(d), ct.byref(o)
        _check(_preflight(*self.args, ct.byref(self.handles[0])))

    def __del__(self):
        for free, ptr in reversed(list(zip(_free, getattr(self, "handles", ())))):
            if ptr:
                free(ptr)

    def export(self, i):
        return json.loads(_collect(_export, self.handles[i], i+1))

    def fingerprint(self):
        fp = self.export(0)
        fp["pca_be_eligible"] = fp.get("residual_df", -1) >= self.opt.min_factor_df
        fp["scale_warning"] = abs(fp.get("scale_discrepancy") or 0.) > .25
        fp["selection"] = self.meta["selection"]
        fp["covariance"] = "CR2" if "unit" in self.arrays and len(set(self.arrays["unit"])) < self.data.N else "model"
        if fp["route"] == "S4_GLMM_EB":
            fp["covariance"] = "Kenward-Roger"
        return fp


def fingerprint(Y, X, contrast, **kwargs):
    return _Job(Y, X, contrast, **kwargs).fingerprint()


def run_certified(Y, X, contrast, *, fingerprint=None, calibration="randomisation", fail_closed=True, **kwargs):
    """Run a fresh preflight. Never trust cached decisions or promote an unreplayed result."""
    if not fail_closed or calibration != "randomisation":
        raise ValueError("only fail-closed randomisation audits supported")
    job = _Job(Y, X, contrast, **kwargs)
    fp = job.fingerprint()
    if fingerprint is not None and fp != fingerprint:
        raise ValueError("stale fingerprint")
    result = dict(fingerprint=fp, confirmatory=False, reason=fp["reason"], fit=None, calibration=None, _job=job)
    if not fp["supported"]:
        return result
    f, fit, audit = job.handles
    _check(_fit(*job.args, f, ct.byref(fit)))
    _check(_audit(*job.args, f, fit, ct.byref(audit)))
    result["fit"] = job.export(1)
    cal = result["calibration"] = job.export(2)
    if cal["assignments"]:
        cal["lambda_fpr"] = cal["fpr"]/job.opt.alpha

    if fp["eligible"]:
        result["reason"] = "REPLAY_REQUIRED" if cal.get("parametric_status") == "PASS" else cal.get("parametric_status", cal["status"])
    return result


def influence(result, features):
    """Delete each declared unit, refitting the WLS family and its prior."""
    job = result["_job"]
    ids = [job.features.index(g) if isinstance(g, str) else int(g) for g in features]
    route = result["fingerprint"]["route"]
    if route.startswith("S4_"):
        # Drop observations physically. Zero precision would change the
        # design rank, ANOVA strata and the minimum residual df check.
        rows = []
        a = job.arrays
        for unit in np.unique(a["unit"]):
            ix = a["unit"] != unit
            args = {("units" if key == "unit" else key): a[key][ix]
                    for key in ("unit", "arm", "batch", "offset", "weight") if key in a}
            fit = None
            if ix.sum() >= job.data.P+4:
                sub = _Job(a["Y"][:, ix], a["X"][ix], a["C"], **args, selection="none",
                           family=job.meta["family"], topology=job.meta["topology"], tau=job.opt.tau)
                fp = sub.fingerprint()
                if fp["route"] == route and fp["supported"]:
                    _check(_fit(*sub.args, sub.handles[0], ct.byref(sub.handles[1])))
                    fit = sub.export(1)
            for g in ids:
                row = dict(unit=int(unit), feature=g, testable=False)
                if fit and fit[g]["testable"]:
                    row.update(fit[g], sign=int(np.sign(fit[g]["effect"])))
                rows.append(row)
        return rows
    head = (_u64 * len(ids))(*ids)
    return json.loads(_collect(_influence, job.handles[0], head, len(ids)))


def autopilot(Y, X, contrast, *, proof_dir=None, features=(), scope="full_certificate",
              rscript="Rscript", **kwargs):
    """Optionally emit and replay a proof. Confirmation applies only to the
    named features and calibration target in a passing full certificate."""
    result = run_certified(Y, X, contrast, **kwargs)
    # Only a diagnostic (scope zero) receipt is possible after refusal.
    if proof_dir is None or (result["fit"] is None and _scope(scope) != 0):
        return result
    bundle = emit_proof(result, features, directory=proof_dir, scope=scope)
    result["proof"] = bundle
    result["replay_seconds"] = verify_proof(proof_dir, bundle["manifest_sha256"],
                                            scope=scope, rscript=rscript)
    if _scope(scope) == 4:
        result["influence"] = influence(result, features)
        cal = result["calibration"]
        result["confirmatory"] = bool(result["fingerprint"]["eligible"] and cal["status"] == "PASS"
                                       and cal["parametric_status"] == "PASS"
                                       and all(r["testable"] for r in result["influence"]))
        if result["confirmatory"]:
            result["reason"] = "REPLAYED"
        elif cal["status"] != "PASS":
            result["reason"] = "RANDOMISATION_" + cal["status"]
        elif cal["parametric_status"] == "PASS":
            result["reason"] = "UNRESOLVED_UNIT_INFLUENCE"
    return result


def _digest(data):
    return sha256(data).hexdigest()


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()


def _scope(scope):
    for i, name in enumerate(_SCOPES):
        if scope in (name, name[:2], name[3:].lower(), i):
            return i
    raise ValueError("unknown proof scope")


def _c_source(trusted, required, modern=False):
    src = (_NATIVE / "quickmaffs_proof_carrier.c").read_text(encoding="utf-8")

    def section(key):
        return src.split(f"/* BEGIN {key} */")[1].split(f"/* END {key} */")[0]

    prefix = f'#define QM_STANDALONE\n#define REQUIRED {required}\n#define TRUSTED "{trusted}"\n'
    if modern:
        def between(start, end):
            return src[src.index(start):src.index(end, src.index(start))]

        return "".join([prefix, "#include <limits.h>\n", (_NATIVE / "qm_proof_carrier.h").read_text(encoding="utf-8"),
                        section("PORTABLE"), between("typedef qm_data_v2", "void qm_proof_defaults"),
                        between("/* Integrate in z=", "static void release("),
                        between("static int unit(", "static double dot("),
                        between("typedef struct {\n    double p;\n    int g;", "/* BEGIN MODELS"),
                        section("MODELS"), between("static uint64_t mix(", "static long double statistic("),
                        between("static int orbit21(", "int qm_self_audit_cert_c("),
                        between("static int integer21(", "/* BEGIN REPLAY"), section("REPLAY")])
    return prefix + "#define QM_LEGACY_ONLY\n" + section("PORTABLE") + section("REPLAY")


def _r_source(trusted, evidence):
    modern = np.frombuffer(evidence, "<f8", 1)[0] == 2021
    template = _R.split("if (x[1]==0)")[0] + _R21 if modern else _R
    return template.replace("@TRUST@", trusted).replace("@EVIDENCE@", _digest(evidence))


def emit_proof(result, features=(), *, directory="proof", scope="conditional_fit"):
    """Write a standalone bundle. Retain the returned manifest digest outside the bundle."""
    job = result["_job"]
    required = _scope(scope)
    job.opt.requested_scope = required
    indices = [job.features.index(g) if isinstance(g, str) else int(g) for g in features]
    if len(set(indices)) != len(indices) or any(i < 0 or i >= job.data.G for i in indices):
        raise ValueError("invalid headline indices")
    head = (_u64 * len(indices))(*indices)
    evidence = _collect(_emit, *job.args, *job.handles, head, len(head))
    modern = np.frombuffer(evidence, "<f8", 1)[0] == 2021
    fp = job.fingerprint()
    cal = job.export(2) if job.handles[2] else {}
    n = job.data.N
    headlines = []
    if required:
        rows = np.frombuffer(evidence, "<f8")[-len(indices)*(17+n):].reshape(-1, 17+n)
        for i, row in zip(indices, rows):
            keys = ("index effect raw_variance se df p_parametric prior_variance prior_df rv_q_working_ols "
                    "gamma_lower gamma_star quadrature_error absolute_difference strict ties random_p p_adjusted")
            h = dict(zip(keys.split(), row.tolist()))
            h.update(feature_id=job.features[i], contrast_id="arm1-arm0", raw_df=n-2,
                     rv_q_target_fraction=job.opt.rv_fraction, rv_model="unmoderated WLS",
                     rv_cr2=None, rv_significance=None, statistic=h["effect"]/h["se"],
                     tail="Student", convergence="closed form", active_mask="all")
            if modern:
                h["observed_statistic"] = h.pop("absolute_difference")
                h["rv_q"] = h.pop("rv_q_working_ols")
                h["raw_df"] = h["df"]-h["prior_df"] if fp["route"] == "S4_NB_HUBER" else None
                h.update(contrast_id="declared", rv_model="unmoderated NB2" if fp["route"] == "S4_NB_HUBER"
                         else "studentised contrast", convergence="replayed fit", active_mask="testable")
            value = h.pop("random_p")
            if cal["assignments"] and (not modern or required == 4):
                h["p_randomisation_exact" if cal["exact"] else "p_randomisation_mc"] = value
            headlines.append(h)
    section = dict(name="proof", bytes=len(evidence), encoding="binary64-le", sha256=_digest(evidence))
    manifest = dict(schema="qm.proof/2.1" if modern else "qm.proof/2.0", scope=_SCOPES[required], verifies_raw_estimator=required >= 3,
                    estimator=dict(family=fp["route"], covariance=fp["covariance"],
                                   test="TREAT" if job.opt.tau else "point", algorithm_version=1),
                    design={key: fp.get(key) for key in ("rank", "residual_df", "estimability_error", "reason")},
                    headline_features=headlines, calibration=cal, assumptions=job.meta,
                    evidence_sections=[section], alpha=job.opt.alpha, tau=job.opt.tau,
                    mu_scale_shift=job.opt.mu_scale_shift, seed=job.opt.seed,
                    normalisation="supplied offset" if job.data.offset else "identity",
                    filtering="fixed family, masked p=1", unit_definition="declared unit" if job.data.unit else "unknown",
                    units=job.arrays["unit"].tolist() if job.data.unit else None,
                    tolerances=dict(atol=1e-10, rtol=1e-8, relative_p=1e-7, relative_gamma=1e-7),
                    calibration_replayed=required == 4)
    if modern:
        manifest["regime"] = fp["route"]
        manifest["tolerances"]["rtol"] = 0
        manifest["assignment_statistic"] = "1 - p_parametric"
    if required == 1:
        manifest["numerical_scope"] = "absolute differences and assignment tails only"
    elif required == 2:
        manifest["numerical_scope"] = "conditional on the EB prior, excludes family-wide BH and calibration"
    if not required:
        manifest["diagnostic"] = fp
    if required == 4:
        manifest["diagnostic"] = {k: fp[k] for k in ("positive","negative_support","max_leverage","max_share")}
        manifest["calibration"]["primary"] = "inclusive randomisation"
        manifest["calibration"]["fpr_limit"] = job.opt.fpr_limit
    run = _digest(_json([platform.platform(), platform.python_version(), np.__version__]))
    suffix = b'","evidence_sha256":"' + _digest(evidence).encode() + b'",'
    if modern:
        layout = 0
        if required == 4:
            layout = int(job.data.assignment == 4 and job.data.family != 1) + 2*int(bool(job.data.stratum))
        suffix += b'"assignment_layout":' + str(layout).encode() + b','
    suffix += _json(manifest)[1:-1]
    trailer = b',"run_sha256":"' + run.encode() + b'"}'
    content = _digest(suffix + trailer if modern else suffix)
    raw = b'{"content_sha256":"' + content.encode() + suffix + trailer
    _check(_verify(raw, len(raw), evidence, len(evidence), required))
    trusted = _digest(raw)
    files = {"receipt.json": raw, "evidence.qmb": evidence,
             "verify.c": _c_source(trusted, required, modern).encode(),
             "verify.R": _r_source(trusted, evidence).encode()}
    files["SHA256SUMS"] = "".join(f"{_digest(body)}  {name}\n" for name, body in files.items()).encode()
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (path / name).write_bytes(body)
    return dict(directory=path, manifest_sha256=trusted, content_sha256=content, scope=_SCOPES[required])


def verify_proof(directory, trusted_sha256, *, scope="conditional_fit", rscript="Rscript"):
    """Authenticate the manifest against a caller-held digest. Regenerate both
    verifier sources before running, so an edited bundle cannot supply code."""
    path = Path(directory).resolve()
    raw = (path/"receipt.json").read_bytes()
    evidence = (path/"evidence.qmb").read_bytes()
    if _digest(raw) != trusted_sha256:
        raise ValueError("manifest digest mismatch")
    required = _scope(scope)
    _check(_verify(raw, len(raw), evidence, len(evidence), required))
    manifest = json.loads(raw)
    actual = _scope(manifest["scope"])
    modern = np.frombuffer(evidence, "<f8", 1)[0] == 2021
    if manifest["schema"] != ("qm.proof/2.1" if modern else "qm.proof/2.0"):
        raise ValueError("manifest schema mismatch")
    if modern and actual != np.frombuffer(evidence, "<f8", 2)[1]:
        raise ValueError("manifest scope mismatch")
    source = _c_source(trusted_sha256, actual, modern)
    r = _r_source(trusted_sha256, evidence)
    supplied_c, supplied_r = (path/"verify.c").read_bytes(), (path/"verify.R").read_bytes()
    if supplied_r != r.encode() or supplied_c != source.encode():
        # Accept the exact original 2.0 templates from abb6120. Always
        # execute newly generated code, including for historical receipts.
        prefix = f'#define QM_STANDALONE\n#define REQUIRED {actual}\n#define TRUSTED "{trusted_sha256}"\n'.encode()
        old_r = supplied_r.replace(trusted_sha256.encode(), b"@TRUST@").replace(
            _digest(evidence).encode(), b"@EVIDENCE@")
        if (modern or not supplied_c.startswith(prefix) or trusted_sha256.encode() not in supplied_r
                or _digest(evidence).encode() not in supplied_r
                or _digest(supplied_c[len(prefix):]) != "60fd545a411c88609e752f154a29c6dd71b3dfe8c7ae0fa1a408c89b4425d17b"
                or _digest(old_r) != "81298e5c78a48aae9284e2e6b476a1f73984f7141b1c62fad7f6fb5a3c2af830"):
            raise ValueError("modified verifier")
    timings = {}
    with tempfile.TemporaryDirectory(dir=path) as work:
        work = Path(work)
        (work/"verify.c").write_text(source)
        (work/"verify.R").write_text(r)
        subprocess.run(["cc", "-std=c99", "-O2", "-ffp-contract=off", "verify.c", "-lm", "-o", "verify"],
                       cwd=work, check=True)
        for engine, cmd in (("C", ["./verify"]), ("R", [shutil.which(rscript) or rscript, "--vanilla", "verify.R"])):
            start = time.perf_counter()
            out = subprocess.run([*cmd, path/"receipt.json", path/"evidence.qmb"], cwd=work,
                                 check=True, capture_output=True, text=True)
            timings[engine] = time.perf_counter()-start
            if out.stdout.strip() != "PASS" or out.stderr:
                raise ValueError(out.stderr or out.stdout)
    return timings


_R = r'''# Standalone R 4.5+. Standard distribution only.
options(warn=2)
args <- commandArgs(TRUE)
stopifnot(length(args)==2L, unname(tools::sha256sum(args[1]))=="@TRUST@",
          unname(tools::sha256sum(args[2]))=="@EVIDENCE@")
files <- c("receipt.json","evidence.qmb","verify.c","verify.R")
root <- dirname(args[1])
sums <- readLines(file.path(root,"SHA256SUMS"))
stopifnot(identical(sums,paste(unname(tools::sha256sum(file.path(root,files))),files,sep="  ")),
          file.size(args[2])%%8==0)
x <- readBin(args[2], "double", n=file.size(args[2])/8, endian="little")
if (x[1]==0) { cat("PASS\n"); quit(status=0) }
n <- x[2]; G <- x[3]; H <- x[4]; B <- x[5]; exact <- x[6]
tau <- x[7]; alpha <- x[8]; shift <- x[9]; fraction <- x[10]
pos <- 13
take <- function(k) { j <- pos + seq_len(k); pos <<- pos + k; x[j] }
arm <- take(n); w <- take(n); off <- take(n)
stream <- matrix(take(B*(n+1)), nrow=n+1)
X <- cbind(1, arm)
covar <- solve(crossprod(X, w*X))[2,2]
centre <- function(y) { z <- y-off; z-z[1] }
fit <- function(y) lm.wfit(X, centre(y), w)
# Cross-multiply the centred arm totals before dividing by the common
# denominator. Use the same inclusive comparison for ranks and headlines.
statistic <- function(z,a) {
    n1 <- sum(a); n0 <- n-n1
    abs(sum(z[a==1])*n0 - sum(z[a==0])*n1)/(n0*n1)
}
tie_tol <- function(z) 8*.Machine$double.eps*max(abs(z))
right_tail <- function(t,tol) {
    (length(t)-findInterval(t-tol,sort(t),left.open=TRUE))/length(t)
}
residual_floor <- function(Z) (64*.Machine$double.eps*n)^2*colSums(w*Z^2)
near <- function(a,b) abs(a-b)<=1e-10+1e-8*abs(b)
if (x[1]>=3) {
    if (x[1]==4) meta <- take(7)
    Y <- matrix(take(n*G), nrow=n)
    Z <- apply(Y,2,centre)
    floor_ss <- residual_floor(Z)
    if (x[1]==4) {
        # Generate the full assignment orbit independently in Base R.
        stopifnot(n<=16,B<=4096,exact==1,all(w==1),all(off==0),x[13]==0,
                  sum(arm)>=2,n-sum(arm)>=2)
        A <- combn(n,sum(arm),function(j) as.numeric(seq_len(n) %in% j))
        keys <- function(M) sort(as.vector(2^(seq_len(n)-1) %*% M))
        stopifnot(all(stream[seq_len(n),] %in% 0:1),ncol(A)==B,
                  all(keys(A)==keys(stream[seq_len(n),,drop=FALSE])))
        run <- function(a) {
            z <- cbind(1,a)
            f <- lm.fit(z,Z)
            resid <- matrix(f$residuals,nrow=n)
            ss <- colSums(resid^2)
            keep <- ss>floor_ss & apply(resid^2/(1-1/ave(w,a,FUN=sum)),2,max)<.99*ss
            v <- ss[keep]/(n-2)
            pv <- pd <- 0
            if(length(v)>=4) {
                pv <- median(v)
                pd <- 2/(.25+mad(log(v),center=log(pv))^2)
            }
            df <- n-2+pd
            se <- sqrt((ss+pv*pd)*sum(1/table(a))/df)
            stat <- apply(Z,2,statistic,a=a)
            p <- rep(1,G)
            p[keep] <- pmin(1,pt((tau-stat[keep])/se[keep],df)+pt((-tau-stat[keep])/se[keep],df))
            keep <- keep & p>0 & p<=1
            c(stat,keep,keep & p<=alpha)
        }
        res <- apply(A,2,run)
        mask <- res[G+seq_len(G),,drop=FALSE]==0
        p <- matrix(1,G,B)
        for (g in seq_len(G)) p[g,] <- right_tail(res[g,],tie_tol(Z[,g]))
        p[mask] <- 1
        hits <- mean(p<=alpha)
        fwer <- mean(apply(p,2,function(z) any(p.adjust(z,"BH")<=alpha)))
        param <- mean(res[2*G+seq_len(G),,drop=FALSE])
        status <- function(u) if(u>meta[5]) 2 else as.integer(mean(mask)>.1 || B<1/alpha)
        stopifnot(all(meta[1:4]==c(hits,fwer,mean(mask),param)),
                  status(hits)==meta[6],status(param)==meta[7])
    }
    lev <- w / ave(w,arm,FUN=sum)
    ss <- apply(Y,2,function(y) w*fit(y)$residuals^2)
    v <- colSums(ss)/(n-2)
    v[colSums(ss)<=floor_ss] <- 0
    keep <- v>0 & apply(ss/(1-lev),2,max)<.99*colSums(ss)
    z <- sort(v[v>0])
    m <- length(z)
    hetero <- x[13]==1 && m>=2 && pf(z[1]/z[m],n-2,n-2)*m*(m-1)<=.05
    stopifnot(hetero==x[11])
    group <- rep(0,G)
    if (hetero) {
        i <- seq_len(m-1); s <- cumsum(log(z))
        j <- which.max(s[i]^2/i+(s[m]-s[i])^2/(m-i))
        cutoff <- sqrt(z[j])*sqrt(z[j+1])
        stopifnot(near(cutoff,x[12]))
        group <- as.integer(v>cutoff)
    }
    priors <- lapply(0:1,function(j) {
        a <- v[keep & group==j]
        if (length(a)<4) return(c(0,0))
        c(median(a),2/(.25+mad(log(a),center=log(median(a)))^2))
    })
    prior <- function(g) priors[[group[g]+1]]
    all_p <- vapply(seq_len(G),function(i) {
        if (!keep[i]) return(1)
        est <- prior(i)
        df <- n-2+est[2]
        se <- sqrt(covar*((n-2)*v[i]+prod(est))/df)
        b <- abs(fit(Y[,i])$coefficients[2])
        p <- pmin(1,sum(pt(c(tau-b,-tau-b)/se,df)))
        if (p<=0) 1 else p
    },numeric(1))
    adj <- p.adjust(all_p,"BH")
}
for (h in seq_len(H)) {
    r <- take(17); y <- take(n); g <- r[1]+1
    z <- centre(y)
    obs <- statistic(z,arm)
    tol <- tie_tol(z)
    stopifnot(near(obs,r[13]))
    if (B>0) {
        t <- apply(stream[seq_len(n),,drop=FALSE],2,function(a) statistic(z,a))
        strict <- sum(t>obs+tol)
        inclusive <- sum(t>=obs-tol)
        stopifnot(strict==r[14],inclusive-strict==r[15],
                  (inclusive+1-exact)/(B+1-exact)==r[16])
        if (exact && G==1 && n==8 && all(y==2^(0:7)) && all(w==1) && all(off==0) && B==70)
            stopifnot(sum(right_tail(t,tol)<=.05)==2)
    }
    if (x[1]==1) next
    f <- fit(y); beta <- f$coefficients[2]; variance <- sum(w*f$residuals^2)/(n-2)
    pv <- r[7]; d0 <- r[8]
    if (x[1]>=3) {
        est <- prior(g)
        stopifnot(all(y==Y[,g]),near(pv,est[1]),near(d0,est[2]),
                  abs(log(adj[g])-log(r[17]))<1e-7,(adj[g]<=alpha)==(r[17]<=alpha))
        pv <- est[1]; d0 <- est[2]
    }
    df <- n-2+d0
    se <- sqrt(covar*((n-2)*variance+d0*pv)/df)
    prob <- function(b) pmin(1,sum(pt(c(tau-abs(b),-tau-abs(b))/se,df)))
    p <- prob(beta)
    fq <- fraction*abs(beta)/sqrt(covar*variance*(n-2))
    rv <- 2*fq/(sqrt(fq^2+4)+fq)
    stopifnot(near(beta,r[2]),near(variance,r[3]),near(se,r[4]),near(df,r[5]),
              abs(log(p)-log(r[6]))<=if(p<1e-100) 1e-6 else 9.99e-8,
              (p<=alpha)==(r[6]<=alpha),abs(rv-r[9])<=1e-8)
    D <- abs(beta+shift)
    if (D<=tau || prob(D)>=alpha) stopifnot(r[10]==0,r[11]==0) else {
        convolution <- function(gamma) {
            integrand <- function(u) {
                sd <- sqrt(se^2*df/u+gamma^2)
                (pnorm((tau-D)/sd)+pnorm((-tau-D)/sd))*dchisq(u,df)
            }
            integrate(integrand,0,Inf,rel.tol=1e-11,abs.tol=1e-13)$value
        }
        stopifnot(r[11]>0, r[10]<=r[11], r[11]-r[10]<=1.01e-10*r[11],
                  convolution(r[11]*(1-1e-7))<=alpha,convolution(r[11]*(1+1e-7))>=alpha)
    }
}
stopifnot(pos==length(x))
cat("PASS\n")
'''


_R21 = r'''stopifnot(all(is.finite(x)),length(x)>=16,x[1]==2021,
          all(x[1:9]==floor(x[1:9])),x[2] %in% 3:4,x[3] %in% 1:3)
scope <- x[2]; model <- x[3]; n <- x[4]; G <- x[5]; H <- x[6]; P <- x[7]; B <- x[8]
tau <- x[10]; alpha <- x[11]; shift <- x[12]; fraction <- x[13]; gate <- x[14]; aux <- x[16]
stopifnot(n>=6,n<=32768,G>=1,G<=2147483647,H>=1,H<=G,P>=1,P<=64,n-P>=4,
          B>=0,B<=1e6,(B>0)==(scope==4),x[9]==(B>0),tau>=0,alpha>0,alpha<1,
          fraction>=0,gate>0,gate<1,x[15] %in% (c(2,0,14)[model]+0:1),aux==floor(aux),aux>0)
pos <- 16
take <- function(k) {
    stopifnot(k>=0,pos+k<=length(x))
    j <- pos+seq_len(k); pos <<- pos+k; x[j]
}
near <- function(a,b) stopifnot(length(a)==length(b),all(abs(a-b)<1e-10))
lognear <- function(a,b) stopifnot(all(abs(log(a)-log(b))<1e-7),all((a<=alpha)==(b<=alpha)))
X <- matrix(take(n*P),n,P,byrow=TRUE); cc <- take(P)
arm <- take(n); w <- take(n); off <- take(n); unit <- take(n)+1
A <- switch(as.integer(model),n,aux,aux%/%65536)
D <- if(model==3) aux%%65536 else 0
stopifnot(A>=1,A<=n,D<=n,all(w>0),all(arm %in% 0:1),all(unit %in% seq_len(A)),
          length(unique(unit))==A,qr(X)$rank==P)
if(D) { batch <- take(n)+1; stopifnot(all(batch %in% seq_len(D)),length(unique(batch))==D) }
nw <- switch(as.integer(model),2+G*(P+1),0,6+4*G)
rest <- length(x)-pos-nw-n*G-H*(17+n)-7*(B>0)
header <- rawToChar(readBin(args[1],"raw",n=220))
layout <- as.numeric(sub('^.*"assignment_layout":([0-3]),.*$', '\\1',header))
cluster <- layout%%2==1
L <- if(cluster) A else n
stopifnot((B>0 || layout==0),model!=1 || !cluster,model!=2 || !B || cluster,
          rest==B*(L+1)+n*(layout>=2))
block <- if(layout>=2) take(n)+1 else rep(1,n)
stopifnot(all(block %in% seq_len(L)))
if(B) {
    stream <- matrix(take(B*(L+1)),L+1)
    meta <- take(7)
    labels <- stream[seq_len(L),,drop=FALSE]
    v <- qr.solve(sqrt(w)*X,sqrt(w)*arm)
    u1 <- qr.solve(sqrt(w)*X,sqrt(w))
    cv <- sum(cc*v)
    stopifnot(max(abs(X%*%v-arm))<=1e-10,abs(abs(cv)-1)<=1e-10,
              max(abs(X%*%u1-1))<=1e-10,abs(sum(cc*u1))<=1e-10)
    direction <- sign(cv)
    ix <- if(cluster) unit else seq_len(n)
    key <- match(seq_len(L),ix)
    stopifnot(all(arm==arm[key][ix]),all(block==block[key][ix]),all(labels %in% 0:1),
              all(stream[L+1,] %in% (seq_len(G)-1)),!anyDuplicated(labels,MARGIN=2))
    total <- 1
    for(i in split(seq_len(L),block[key])) {
        k <- sum(arm[key[i]])
        stopifnot(all(colSums(labels[i,,drop=FALSE])==k))
        total <- total*choose(length(i),k)
    }
    stopifnot(total==B,B>1,sum(arm[key])>=2,sum(arm[key])<=L-2)
    assignments <- labels[ix,,drop=FALSE]
}
Y <- matrix(take(n*G),G,n,byrow=TRUE)
witness <- take(nw)
treat <- function(b,se,df) pmin(1,pt((tau-abs(b))/se,df)+pt((-tau-abs(b))/se,df))
finish <- function(effect,raw,se,df,keep,prior=0,d0=0,den=se*sqrt(df)) {
    G <- length(effect)
    prob <- rep(1,G)
    prob[keep] <- treat(effect[keep],se[keep],rep_len(df,G)[keep])
    keep <- keep & prob>0 & prob<=1
    prob[!keep] <- 1
    f <- fraction*abs(effect)/den
    list(p=prob,keep=keep,rows=cbind(effect,raw,se,df,prob,prior,d0,2*f/(sqrt(f^2+4)+f)))
}
# Construct the 32-node Gauss-Legendre rule independently by Golub-Welsch.
i <- 1:31
J <- matrix(0,32,32); J[cbind(i,i+1)] <- i/sqrt(4*i^2-1)
rule <- eigen(J+t(J),symmetric=TRUE)
fmom <- function(a,b) {
    l <- log(qf(.05,a,b)); h <- log(qf(.9,a,b))
    z <- (h+l+(h-l)*rule$values)/2
    f <- exp(z)
    mass <- (h-l)*rule$vectors[1,]^2*f*df(f,a,b)
    mean <- .05*l+.1*h+sum(mass*z)
    c(mean,.05*l*l+.1*h*h+sum(mass*z*z)-mean^2)
}
eb <- function(ms,nu,ok) {
    G <- length(ms)
    good <- which(ok & ms>0 & nu>=.999999)
    d <- s <- rep(0,G)
    if(length(good)<10) return(list(s=s,d=d,pair=c(0,0)))
    v <- nu[good]; ref <- median(v)
    bias <- function(z) digamma(z/2)-log(z/2)
    z <- log(ms[good])-bias(v)+bias(ref)
    lim <- quantile(z,c(.05,.9),names=FALSE)
    z <- pmin(lim[2],pmax(lim[1],z))
    emp <- var(z); a <- .1; b <- 50
    for(it in 1:48){
        mid <- sqrt(a*b); est <- fmom(ref,mid)
        if(est[2]>emp) a <- mid else b <- mid
    }
    s[good] <- prior <- exp(mean(z)-est[1])
    q <- p.adjust(pf(ms[good]/prior,v,mid,lower.tail=FALSE),"BH")
    d[good] <- mid*pmin(1,2*q)
    list(s=s,d=d,pair=c(prior,mid))
}
# Batched symmetric systems. Each column of a packed matrix is a
# vector over the entire family. The elimination never iterates over genes.
systems <- function(X) {
    p <- ncol(X)
    ix <- matrix(seq_len(p*p),p,p)
    xx <- X[,row(ix),drop=FALSE]*X[,col(ix),drop=FALSE]
    invert <- function(W) {
        M <- W%*%xx
        V <- matrix(as.numeric(diag(p)),nrow(W),p*p,byrow=TRUE)
        for(j in seq_len(p)){
            jj <- ix[j,]; pivot <- M[,ix[j,j]]
            stopifnot(all(pivot>0))
            M[,jj] <- M[,jj,drop=FALSE]/pivot
            V[,jj] <- V[,jj,drop=FALSE]/pivot
            for(k in seq_len(p)[-j]){
                kk <- ix[k,]; t <- M[,ix[k,j]]
                M[,kk] <- M[,kk,drop=FALSE]-t*M[,jj,drop=FALSE]
                V[,kk] <- V[,kk,drop=FALSE]-t*V[,jj,drop=FALSE]
            }
        }
        V
    }
    mul <- function(V,b) {
        out <- matrix(0,nrow(V),p)
        for(j in seq_len(p)) out[,j] <- rowSums(V[,ix[j,],drop=FALSE]*b)
        out
    }
    list(inv=invert,mul=mul,hat=function(V,W) W*(V%*%t(xx)),xx=xx)
}
if(model==1) {
    stopifnot(aux==2500,all(off>0),all(w==1),all(Y>=0 & Y<=2^53 & Y==floor(Y)),G*B*n<=2e6)
    expressed <- rowSums(Y)>0
    disp <- witness[2+seq_len(G)]
    reported <- matrix(tail(witness,G*P),G,P,byrow=TRUE)
    stopifnot(any(expressed),all(disp[!expressed]==0),all(reported[!expressed,]==0))
    disp <- disp[expressed]
    reported <- reported[expressed,,drop=FALSE]
    stopifnot(all(disp>=1e-4 & disp<=100))
    Yall <- Y
    Y <- Y[expressed,,drop=FALSE]
    E <- matrix(off,nrow(Y),n,byrow=TRUE)
    j <- which.max(abs(cc))
    U <- (X-X[,j]%o%(cc/cc[j]))[,-j,drop=FALSE]
    W <- Y+.5
    if(P>1){
        sys <- systems(U)
        beta <- sys$mul(sys$inv(W),(W*log(W/E))%*%U)
        mu <- E*exp(beta%*%t(U))
        W <- mu/(1+disp*mu)
        h <- sys$hat(sys$inv(W),W)
    } else { mu <- E; h <- 0 }
    # Stable digamma difference avoids subtracting two log(size) terms.
    delta <- function(x) {
        s <- 0*x
        while(any(x<24)){
            k <- x<24; s[k] <- s[k]+log1p(1/x[k])-1/x[k]; x[k] <- x[k]+1
        }
        t <- 1/x^2
        s-.5/x-t*(1/12-t*(1/120-t*(1/252-t/240)))
    }
    size <- 1/disp
    score <- rowSums(size*(delta(size)-delta(Y+size)-log1p((Y-mu)/(size+mu)))+
                     (Y-mu+.5*h*disp*mu)/(1+disp*mu))
    stopifnot(all((score<=1e-10 | disp>=100-1e-12) & (score>=-1e-10 | disp<=1e-4+1e-17)))
    Ynb <- Y
    Y <- Yall
}
nb <- function(X,check) {
    Y <- Ynb
    G <- nrow(Y)
    sys <- systems(X)
    W <- (Y+.5)/(1+disp*(Y+.5))
    inv <- sys$inv(W); beta <- sys$mul(inv,(W*log((Y+.5)/E))%*%X)
    u <- matrix(1,G,n)
    dev <- function(mu) pmax(2*(Y*log(pmax(Y,1e-300)/mu)-(Y+1/disp)*log1p(disp*(Y-mu)/(1+disp*mu))),0)
    for(stage in 0:2){
        if(stage){
            W <- u*mu/(1+disp*mu); inv <- sys$inv(W)
        }
        h <- sys$hat(inv,W)
        if(stage) u <- pmax(pmin(2.5/sqrt(dev(mu)/pmax(1-h,.0001)),1),.0001)
        z <- Y+.5*h
        for(it in 1:80){
            mu <- E*exp(beta%*%t(X))
            t <- 1+disp*mu
            grad <- (u*(mu-z)/t)%*%X
            D <- u*mu*(1+disp*z)/t^2
            inv <- sys$inv(D)
            converged <- rowSums(abs(grad)>1e-12*pmax(1,rowSums(z)))==0
            if(all(converged))break
            grad[converged,] <- 0
            step <- sys$mul(inv,grad)
            delta <- step%*%t(X)
            scale <- pmax(1,abs(delta[cbind(seq_len(G),max.col(abs(delta),ties.method="first"))])/2)
            beta <- beta-step/scale
        }
        stopifnot(all(abs(grad)<=1e-12*pmax(1,rowSums(z))))
    }
    if(check) {
        near(beta,reported)
        fitted <- E*exp(reported%*%t(X))
        stopifnot(all(abs((u*(fitted-z)/(1+disp*fitted))%*%X)<=1e-9*pmax(1,rowSums(z))))
        # Evaluate deviance and information at the independently checked
        # coefficients. At high counts a one-ulp change in the linear
        # predictor can otherwise perturb the entire family's EB prior.
        beta <- reported
        mu <- fitted
        D <- u*mu*(1+disp*z)/(1+disp*mu)^2
        inv <- sys$inv(D)
    }
    nu <- rowSums(u)-P; ss <- rowSums(u*dev(mu)); raw <- ss/nu
    norm1 <- function(M){
        a <- rep(0,G)
        for(j in seq_len(P))a <- pmax(a,rowSums(abs(M[,(j-1)*P+seq_len(P),drop=FALSE])))
        a
    }
    ok <- nu>=4 & ss>0 & norm1(D%*%sys$xx)*norm1(inv)<=1e12
    prior <- eb(raw,nu,ok)
    if(check)near(prior$pair,witness[1:2])
    df <- nu+prior$d
    C <- drop(inv%*%as.numeric(outer(cc,cc)))/log(2)^2
    se <- sqrt(C*(ss+prior$s*prior$d)/df)
    fit <- finish(drop(beta%*%cc)/log(2),raw,se,df,ok,prior$s,prior$d,sqrt(C*ss))
    # Return the original BH family, including masked rows with p = 1.
    ans <- list(p=rep(1,length(expressed)),keep=rep(FALSE,length(expressed)),
                rows=matrix(0,length(expressed),ncol(fit$rows)))
    ans$p[expressed] <- fit$p
    ans$keep[expressed] <- fit$keep
    ans$rows[expressed,] <- fit$rows
    ans
}
if(model==2)stopifnot(A>=if(B) 4 else 3,B<=4096)
response <- function(Q,a) {
    y <- t(Y)-off
    one <- crossprod(Q,sqrt(w))
    ref <- numeric(G)
    level <- 0
    if(sum((sqrt(w)-Q%*%one)^2)<=1e-22*sum(w)){
        ref <- y[1,]
        y <- sweep(y,2,ref)
        level <- sum(a*one)
        if(abs(level)<=1e-11)level <- 0
    }
    list(y=sqrt(w)*y,restore=level*ref)
}
cr2 <- function(X,check) {
    fit <- qr(sqrt(w)*X); stopifnot(fit$rank==P)
    Q <- qr.Q(fit); a <- drop(forwardsolve(t(qr.R(fit)),cc))
    resp <- response(Q,a); Yw <- resp$y
    b <- crossprod(Q,Yw); e <- Yw-Q%*%b
    psi <- matrix(0,A,G); F <- matrix(0,P,P); den <- 0
    for(i in seq_len(A)){
        ix <- unit==i; U <- Q[ix,,drop=FALSE]
        eig <- eigen(crossprod(U),symmetric=TRUE)
        l <- eig$values; V <- eig$vectors
        stopifnot(max(l)<1-1e-8)
        z <- crossprod(V,a)/sqrt(1-l)
        f <- V%*%(l*z)
        psi[i,] <- crossprod(U%*%V%*%z,e[ix,,drop=FALSE])
        den <- den+sum((U%*%a)^2)^2+2*drop(crossprod(f,F%*%f))
        F <- F+tcrossprod(f)
    }
    df <- sum(a^2)^2/den
    stopifnot(df>=2-1e-12)
    raw <- colSums(psi^2)
    floor2 <- (64*.Machine$double.eps*n)^2*colSums(Yw^2)
    finish(drop(crossprod(a,b))+resp$restore,raw,sqrt(raw),max(2,df),
           raw>floor2 & colSums(e^2)>floor2)
}
basis <- function(Z) {
    s <- svd(Z)
    j <- s$d>1e-13*max(1,s$d)
    list(U=s$u[,j,drop=FALSE],V=s$v[,j,drop=FALSE],d=s$d[j],rank=sum(j))
}
if(model==3){
    Z <- sqrt(w)*diag(A)[unit,,drop=FALSE]
    ids <- list(seq_len(A))
    if(D){
        Z <- cbind(Z,sqrt(w)*diag(D)[batch,,drop=FALSE])
        ids[[2]] <- A+seq_len(D)
    }
    K <- 1+length(ids)
    faces <- lapply(if(D)c(1,3,5,7) else c(1,3),function(f)which(as.logical(intToBits(f)[seq_len(K)])))
}
# Compute the constrained within-only dual by SVD. The ceiling uses
# the unit reference ratio even when a fitted component vanishes.
reference <- function(z,d,mass,base,combined) {
    s <- basis(z)
    coords <- crossprod(s$V,d)
    if(max(abs(d-s$V%*%coords))>1e-10*max(abs(d),sqrt(base)))return(c(s$rank,0,0))
    within <- base+sum((coords/s$d)^2)
    u <- solve(diag(length(d))+crossprod(z),d)
    total <- base+sum(d*u)
    between <- if(combined)0 else sum(u^2*(1+1/mass))
    c(s$rank,max(0,1-between/total),min(1,total/within))
}
# Direct residual-space likelihood, independent of the C Woodbury solver.
# The final block contains the residual sum of squares outside span(M_X Z).
facefit <- function(ms,nu,L,z,rss,Ks,prior,d0,start=NULL) {
    k <- length(ms); r <- length(z)
    design <- do.call(cbind,lapply(Ks,as.vector))
    allK <- do.call(cbind,Ks)
    transpose <- as.vector(t(matrix(seq_len(r*r),r)))
    diagonal <- 1+(seq_len(r)-1)*(r+1)
    evalfit <- function(v,objective=FALSE) {
        V <- matrix(design%*%v,r,r)
        R <- chol(V); W <- chol2inv(R)
        t <- drop(W%*%z)
        u <- drop(L%*%v)
        val <- -sum(log(diag(R)))-.5*(sum(z*t)+nu[1]*log(v[1])+rss/v[1]+sum(d0*(log(u)+prior/u)))
        if(objective)return(val)
        T <- matrix(W%*%allK,r*r,k)
        H <- matrix(crossprod(allK,t),r,k)
        tr <- colSums(T[diagonal,,drop=FALSE])
        J <- crossprod(T,T[transpose,,drop=FALSE])/2
        ai <- crossprod(H,W%*%H)
        score <- (drop(crossprod(H,t))-tr)/2
        score[1] <- score[1]+(rss/v[1]-nu[1])/(2*v[1])
        J[1,1] <- J[1,1]+nu[1]/(2*v[1]^2)
        ai[1,1] <- ai[1,1]+rss/v[1]^3
        score <- score+drop(crossprod(L,d0*(prior-u)/(2*u^2)))
        J <- J+crossprod(L,d0/(2*u^2)*L)
        ai <- ai+crossprod(L,d0*prior/u^3*L)
        list(score=score,J=J,obs=ai-J,obj=val)
    }
    best <- -Inf
    for(face in faces){
        v <- rep(0,k); v[1] <- ms[1]
        for(j in face[-1])v[j] <- max(.01*v[1],(ms[j]-v[1])/L[j,j])
        if(length(face)==1)v[1] <- (sum(z^2)+rss+sum(d0*prior))/(r+nu[1]+sum(d0))
        for(it in 1:64){
            f <- evalfit(v)
            err <- f$score/sqrt(diag(f$J))
            if(max(abs(err[face]))<=1e-11){
                if(all(err<=1e-11) && f$obj>best){best <- f$obj; ans <- v}
                break
            }
            if(length(face)==1)break
            H <- f$obs[face,face,drop=FALSE]
            if(H[1,1]<=0 || H[1,1]*H[2,2]<=H[1,2]^2 || (length(face)==3 && det(H)<=0))
                H <- f$J[face,face,drop=FALSE]
            step <- solve(H,f$score[face])
            ratio <- -step/v[face]
            if(max(ratio)>1e7)break
            a <- 1/max(1,1.000001*ratio)
            repeat{
                u <- v; u[face] <- u[face]+a*step
                if(all(u[face]>0) && evalfit(u,TRUE)>=f$obj-1e-13*(1+abs(f$obj)))break
                a <- a/2
                if(a<1e-10)break
            }
            if(a<1e-10 || (min(u[face])<1e-9*ms[1] && max(ratio)>1e4))break
            v <- u
        }
    }
    stopifnot(is.finite(best))
    if(!is.null(start)){
        active <- which(start>0)
        for(it in 1:2){
            f <- evalfit(start)
            err <- f$score/sqrt(diag(f$J))
            stopifnot(all(err<=1e-10),all(abs(err[active])<=1e-10))
            start[active] <- start[active]+solve(f$obs[active,active,drop=FALSE],f$score[active])
        }
        near(ans,start)
    }
    ans
}
mixed <- function(X,check){
    fit <- qr(sqrt(w)*X); stopifnot(fit$rank==P)
    Q <- qr.Q(fit); a <- drop(forwardsolve(t(qr.R(fit)),cc))
    resp <- response(Q,a); Yw <- resp$y
    base <- sum(a^2); d <- drop(crossprod(Z,Q%*%a))
    RZ <- Z-Q%*%crossprod(Q,Z)
    y <- Yw-Q%*%crossprod(Q,Yw)
    full <- basis(RZ)
    proj <- function(U,y) U%*%crossprod(U,y)
    rss <- colSums((y-proj(full$U,y))^2)
    yy <- colSums(y^2)
    ok <- yy>1e-26*colSums(Yw^2) & rss>1e-26*yy
    rank <- tr2 <- numeric(K)
    rank[1] <- n-P-full$rank
    if(rank[1]<=0){
        stopifnot(!check)
        return(list(p=rep(1,G),keep=rep(FALSE,G)))
    }
    ms <- matrix(0,G,K); ms[,1] <- rss/rank[1]
    L <- diag(K); L[,1] <- 1
    for(j in seq_along(ids)){
        idx <- ids[[j]]; U <- RZ[,idx,drop=FALSE]; ss <- yy; other <- 0
        if(D){
            z <- basis(RZ[,-idx,drop=FALSE]); other <- z$rank
            U <- U-proj(z$U,U); ss <- colSums((y-proj(z$U,y))^2)
        }
        rank[j+1] <- full$rank-other
        if(rank[j+1]<1)ok[] <- FALSE
        ms[,j+1] <- pmax(0,ss-rss)/max(1,rank[j+1])
        tr2[j+1] <- sum(crossprod(U)^2)
        L[j+1,j+1] <- sum(U^2)/max(1,rank[j+1])
    }
    limits <- lapply(if(D)c(list(seq_len(A+D)),ids) else ids,function(ix)
        reference(RZ[,ix,drop=FALSE],d[ix],colSums(Z[,ix,drop=FALSE]^2),base,D>0 && length(ix)==A+D))
    M <- crossprod(RZ)
    coords <- crossprod(full$U,y)
    Ks <- c(list(diag(full$rank)),lapply(ids,function(ix)tcrossprod(crossprod(full$U,RZ[,ix,drop=FALSE]))))
    orthogonal <- all(abs(M%*%M-M*rep(diag(L)[-1],c(A,if(D)D)))<1e-11)
    nu <- matrix(rank,G,K,byrow=TRUE)
    prior <- d0 <- matrix(0,G,K)
    pri <- numeric(6)
    if(check){
        supplied <- matrix(witness[6+seq_len(3*G)],G,3,byrow=TRUE)
        code <- tail(witness,G)
        stopifnot(all(supplied>=0),all(code==(supplied>0)%*%c(1,2,4)),all((code>0)==ok))
        if(!D)stopifnot(all(supplied[,3]==0))
    }
    for(pass in 1:2){
        v <- matrix(0,G,K)
        if(orthogonal){
            # Balanced designs diagonalise into independent ANOVA strata.
            # Pool the residual with each inactive stratum on every face.
            tot <- ms*matrix(rank,G,K,byrow=TRUE)+prior*d0
            wt <- matrix(rank,G,K,byrow=TRUE)+d0
            best <- rep(-Inf,G)
            for(face in faces){
                pooled <- setdiff(seq_len(K),face[-1])
                u <- tot/wt
                u[,pooled] <- rowSums(tot[,pooled,drop=FALSE])/rowSums(wt[,pooled,drop=FALSE])
                cand <- u%*%t(solve(L)); cand[,setdiff(seq_len(K),face)] <- 0
                score <- ((tot-wt*u)/(2*u^2))%*%L/sqrt((wt/(2*u^2))%*%(L^2))
                obj <- -rowSums(wt*log(pmax(u,1e-300))+tot/u)
                valid <- which(ok & rowSums(cand[,face,drop=FALSE]<=0)==0 &
                               rowSums(score>1e-11)==0 & obj>best)
                v[valid,] <- cand[valid,]; best[valid] <- obj[valid]
            }
            stopifnot(all(is.finite(best[ok])))
            if(check && pass==2){
                reported <- supplied[,seq_len(K),drop=FALSE]
                for(it in 1:2){
                    u <- reported%*%t(L)
                    score <- ((tot-wt*u)/(2*u^2))%*%L/sqrt((wt/(2*u^2))%*%(L^2))
                    stopifnot(all(score[ok,]<=1e-10),all(abs(score[reported>0])<=1e-10))
                    # Exact face update in the diagonal basis.
                    reported <- v
                }
            }
        }else for(g in which(ok)){
            v[g,] <- facefit(ms[g,],rank,L,coords[,g],rss[g],Ks,prior[g,],d0[g,],
                             if(check && pass==2)supplied[g,seq_len(K)])
        }
        if(pass==1){
            for(j in seq_len(K)){
                if(j>1){
                    t <- rank[j]; u <- drop(v%*%L[j,])
                    nu[ok,j] <- (t*u[ok])^2/(t*u[ok]^2+v[ok,j]^2*(tr2[j]-t*L[j,j]^2))
                }
                ebj <- eb(ms[,j],nu[,j],ok)
                prior[,j] <- ebj$s; d0[,j] <- ebj$d
                pri[c(j,3+j)] <- ebj$pair
            }
            if(check)near(pri,witness[1:6])
        }
    }
    if(check){
        near(v,supplied[,seq_len(K),drop=FALSE])
        stopifnot(all((v>0)==(supplied[,seq_len(K),drop=FALSE]>0)))
    }
    effect <- drop(crossprod(Q%*%a,Yw)); se <- df <- numeric(G)
    z <- crossprod(RZ,y); factors <- rep(2:K,c(A,if(D)D))
    for(g in which(ok)){
        b <- v[g,]; face <- which(b>0)
        u <- sqrt(b[factors]/b[1])
        T <- outer(u,u)*chol2inv(chol(diag(A+D)+M*outer(u,u)))
        H <- (M-M%*%T%*%M)/b[1]
        zc <- drop(T%*%d); wc <- d-drop(M%*%zc)
        effect[g] <- effect[g]-sum(zc*z[,g])
        grad <- c(base+sum(zc*(d-wc)),vapply(ids,function(i)sum(wc[i]^2),numeric(1)))
        I <- matrix(0,K,K)
        for(j in 2:K){
            ix <- ids[[j-1]]
            for(k in 2:K)I[j,k] <- .5*sum(H[ix,ids[[k-1]]]^2)
            I[1,j] <- I[j,1] <- (.5*sum(diag(H)[ix])-sum(b[-1]*I[j,-1]))/b[1]
        }
        tr <- (n-P-sum(diag(H)*b[factors]))/b[1]
        I[1,1] <- (.5*tr-sum(b[-1]*I[1,-1]))/b[1]
        I <- I+crossprod(L,d0[g,]/(2*drop(L%*%b)^2)*L)
        O <- matrix(0,K,K); O[face,face] <- solve(I[face,face,drop=FALSE])
        F <- cbind(-zc,wc*diag(K)[factors,-1,drop=FALSE])
        raw <- sum(grad*b)
        se[g] <- sqrt(raw+2*sum(crossprod(F,H%*%F)*O))
        nu0 <- 2*raw^2/sum(grad*(O%*%grad))
        df[g] <- min(nu0,vapply(limits,function(l) l[1]+min(l[2]*max(0,nu0-l[1]),nu0*l[3]),numeric(1)))
    }
    finish(effect+resp$restore,v[,1],se,df,ok & df>=1,prior[,1],d0[,1])
}
run <- list(nb,cr2,mixed)[[model]]
obs <- run(X,TRUE)
q <- p.adjust(obs$p,"BH")
strict <- ties <- numeric(G)
if(B){
    stat <- matrix(0,G,B); masked <- param <- 0
    # With a binary treatment column and intercept, complementing both
    # arms only negates the effect. TREAT and the moderation are unchanged.
    paired <- P>=2 && all(X[,1]==1) && all(abs(cc)==as.numeric(seq_len(P)==2)) &&
              all(X[,2]==(if(direction*cc[2]>0) arm else 1-arm))
    cache <- new.env(parent=emptyenv())
    if(paired){
        cache[[paste(arm,collapse="")]] <- obs
    }
    for(b in seq_len(B)){
        ab <- assignments[,b]
        if(paired && ab[1]!=arm[1])ab <- 1-ab
        key <- paste(ab,collapse="")
        fit <- if(paired)cache[[key]] else NULL
        if(is.null(fit)){
            fit <- run(X+direction*(ab-arm)%o%cc,FALSE)
            if(paired)cache[[key]] <- list(p=fit$p,keep=fit$keep)
        }
        stat[,b] <- 1-fit$p
        masked <- masked+sum(!fit$keep); param <- param+sum(fit$p<=alpha)
    }
    tol <- 64*.Machine$double.eps
    strict <- rowSums(stat>(1-obs$p)+tol)
    ties <- rowSums(stat>=(1-obs$p)-tol)-strict
    prob <- matrix(apply(stat,1,function(s)(B-findInterval(s-tol,sort(s),left.open=TRUE))/B),B,G)
    hits <- mean(prob<=alpha)
    fwer <- mean(apply(prob,1,function(p)any(p.adjust(p,"BH")<=alpha)))
    masked <- masked/(G*B); param <- param/(G*B)
    status <- function(p) if(p>gate) 2 else as.integer(masked>.1 || B<1/alpha)
    stopifnot(all(meta==c(hits,fwer,masked,param,gate,status(hits),status(param))))
}
used <- logical(G)
for(i in seq_len(H)){
    r <- take(17); g <- r[1]+1
    stopifnot(g==floor(g),g>=1,g<=G,!used[g],obs$keep[g],all(take(n)==Y[g,]),
              r[14]==strict[g],r[15]==ties[g],r[16]==(if(B)(strict[g]+ties[g])/B else 1))
    used[g] <- TRUE
    near(r[c(2:5,7:9)],obs$rows[g,c(1:4,6:8)])
    lognear(r[6],obs$p[g]); lognear(r[17],q[g]); near(r[13],1-obs$p[g])
    b <- abs(obs$rows[g,1]+shift); se <- obs$rows[g,3]; nu <- obs$rows[g,4]
    if(b<=tau || treat(b,se,nu)>=alpha)stopifnot(r[10]==0,r[11]==0) else {
        integral <- function(gamma){
            k <- nu/2
            fn <- function(z){
                u <- z/sqrt(k); sd <- sqrt(se^2*exp(-u)+gamma^2)
                (pnorm((tau-b)/sd)+pnorm((-tau-b)/sd))*
                    exp(k*(u-expm1(u))+(k-.5)*log(k)-k-lgamma(k))
            }
            integrate(fn,-50,15,rel.tol=1e-11,abs.tol=1e-13)$value
        }
        stopifnot(r[11]>0,r[10]<=r[11],r[11]-r[10]<=1.01e-10*r[11],
                  integral(r[11]*(1-1e-7))<=alpha,integral(r[11]*(1+1e-7))>=alpha)
    }
}
stopifnot(pos==length(x))
cat("PASS\n")
'''
