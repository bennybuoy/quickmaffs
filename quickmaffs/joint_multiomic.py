"""NumPy buffers for the Pillar 3 C99 ABI. All inference is native.

Build from the repository root with
gcc -std=c99 -O3 -Wall -Wextra -Werror -fPIC -shared -fopenmp \
native/quickmaffs_joint_multiomic.c -lm -o native/libquickmaffs_joint_multiomic.so
"""
import ctypes as ct
from functools import lru_cache

import numpy as np

from ._native_loader import load_native_library

_I, _D, _P, _S = ct.c_int32, ct.c_double, ct.c_void_p, ct.c_size_t
_ABI = [("abi", ct.c_uint32), ("bytes", ct.c_uint32)]


def _fields(names, dtype):
    return [(name, dtype) for name in names.split()]


class _Plan(ct.Structure):
    _fields_ = (_ABI + _fields("g n p na nb top threads eb", _I)
                + _fields("a b stratum x c", _P) + [("alpha", _D)])


class _Cross(ct.Structure):
    _fields_ = [("h", _Plan), ("mode", _I)] + _fields("y pred w", _P)


class _Pair(ct.Structure):
    _fields_ = ([("h", _Plan)] + _fields("mode missing scale", _I)
                + _fields("rid pid state rna prot limit dpc summary kappa vk shape", _P)
                + [("gamma_scale", _D)] + _fields("dpc_cov dpc_group", _P)
                + [("n_dpc_groups", _I), ("cal_df", _D)])


class _Mix(ct.Structure):
    _fields_ = [("h", _Plan)] + _fields("mode k", _I) + _fields("arm pi y", _P)


class _Out(ct.Structure):
    _fields_ = _ABI + _fields("val status flags", _P) + _fields("nval nrow", _S)


STATUS = ("OK MASK XRANK VRANK SUPPORT DF NOFIT CURVE UNPAIRED SCALE COV "
          "NONID INTEGRATION PLEX_EVENT WEAK_ID").split()
_COMMON = "estimate se df statistic p q df_raw n_observed n_A n_B rank rcond "
_BETWEEN = "df_between_raw df_between_cap df_between t_between p_between q_between"
_NAMES = {
    _Cross: ("glmm_crossed_eb", "var_e var_A var_B var_e_post var_A_post var_B_post "
             "d0_e d0_A d0_B df_cap kkt_error iterations log_reml beta_within "
             "beta_between cov_within_between se_within se_between p_heterogeneity"),
    _Pair: ("joint_rna_prot", "beta_R beta_P var_R var_P cov_RP kappa se_scale "
            "p_scale q_scale gamma_star n_nondetect n_structural"),
    _Mix: ("composition_decompose", "intrinsic composition total var_intrinsic "
           "var_composition cov_IC p_intrinsic q_intrinsic p_composition "
           "q_composition wald_joint p_joint q_joint closure_error"),
}


@lru_cache(None)
def _native(cls):
    lib = load_native_library("quickmaffs_joint_multiomic", env_var="QUICKMAFFS_JOINT_MULTIOMIC_SO")
    if lib is None:
        raise RuntimeError("Build the quickmaffs_joint_multiomic library first")
    fn = getattr(lib, "qm_" + _NAMES[cls][0] + "_c")
    fn.argtypes = [ct.POINTER(cls), ct.POINTER(_Out)]
    fn.restype = ct.c_int
    return fn


def _run(q):
    g = q.h.g
    columns = (_COMMON + _NAMES[type(q)][1]).split()
    split = isinstance(q, _Cross) and q.mode == 3
    if split:
        columns.extend(_BETWEEN.split())
    data = np.empty((len(columns), g))
    if split:
        data[-1, 0] = np.nan  # detect an older library writing only 31 columns
    status = np.empty(g, np.int32)
    flags = np.empty_like(status)
    out = _Out(1, ct.sizeof(_Out), data.ctypes.data, status.ctypes.data,
               flags.ctypes.data, data.size, g)
    rc = _native(type(q))(ct.byref(q), ct.byref(out))
    if rc == -2:
        raise MemoryError("native workspace allocation failed")
    if rc:
        raise ValueError(f"invalid Pillar 3 input or ABI ({rc})")
    if split and np.isnan(data[-1, 0]):
        raise RuntimeError("Rebuild libquickmaffs_joint_multiomic for split inference")
    return dict(zip(columns, data), status=status, flags=flags, testable=status == 0)


def _matrix(y, ndim=2):
    y = np.require(y, dtype=float, requirements=["C", "A"])
    if y.ndim != ndim or min(y.shape) < 1 or max(y.shape) >= 2**31:
        raise ValueError("invalid matrix dimensions")
    return y


def _labels(x, n):
    x = np.asarray(x, dtype=object)
    if x.shape != (n,) or any(v is None or str(v).strip().lower() in
                              ("", "nan", "nat", "<na>") for v in x):
        raise ValueError("invalid or missing identifier")
    return x


class _Buffers:
    """Retain contiguous owners for the duration of a call."""
    def __init__(self):
        self.keep = []

    def put(self, x, shape, dtype=float):
        a = np.require(np.broadcast_to(x, shape), dtype=dtype, requirements=["C", "A"])
        self.keep.append(a)
        return a.ctypes.data

    def factor(self, x, n):
        if x is None:
            return 0, None
        labels = _labels(x, n)
        levels, codes = np.unique(labels, return_inverse=True)
        return len(levels), self.put(codes, (n,), np.int32)

    def plan(self, cls, g, n, X, donor, second, threads, alpha=.05):
        if not 0 < alpha < 1 or not 0 <= threads <= 1024:
            raise ValueError("invalid alpha or thread count")
        h = _Plan(1, ct.sizeof(cls), g, n, threads=threads, alpha=alpha)
        if X is not None:
            X = _matrix(X)
            if len(X) != n or not np.isfinite(X).all():
                raise ValueError("design must have n finite rows")
            h.p, h.x = X.shape[1], self.put(X, X.shape)
        h.na, h.a = self.factor(donor, n)
        h.nb, h.b = self.factor(second, n)
        return h


def run_glmm_crossed_eb(Y, X, contrast, donor, second_factor=None, *,
                        predictor=None, weights=None, topology="crossed",
                        mode="general", eb=True, threads=0, stratum=None,
                        kr=True, cap=True):
    """Fit continuous feature rows with random intercepts and optional precisions.

    Modes A, B and split use an intercept in X and test the supplied predictor.
    B adds fixed lineage indicators. General mode takes a numeric contrast
    over X and the optional appended predictor. Use stratum to separate
    incompatible assay or missingness regimes. EB is penalised REML.

    df_raw is the Satterthwaite df. With cap=True, df is the smaller of
    df_raw and df_cap. Each random factor limits the between-level share
    at a reference variance ratio of one, even at zero fitted variance.
    A contrast requiring between-level information is limited to the
    residual factor rank. A pure within-factor contrast keeps its raw df.
    A joint check also guards weak or absent within-grid identification.
    This calibration does not imply extra independent donors or plexes.
    Disabling KR or the design cap is intended for diagnostic comparisons.

    In split mode the primary test remains beta_within. beta_between has
    independent df_between_raw, df_between_cap and df_between, with the
    residual lineage rank as a hard ceiling when cap=True. t_between gives
    the signed statistic. p_between is two-sided and q_between applies BH
    across all input rows separately from the within test. Rows with a
    failed fit or design ceiling below four have t_between and df_between
    missing and p_between = q_between = 1, even if the within test succeeds.
    """
    Y = _matrix(Y)
    g, n = Y.shape
    b = _Buffers()
    h = b.plan(_Cross, g, n, X, donor, second_factor, threads)
    h.top = ("none", "donor", "second", "nested", "crossed").index(topology)
    h.eb = int(bool(eb)) + 2 * (not kr) + 4 * (not cap)
    if stratum is not None:
        _, h.stratum = b.factor(stratum, g)
    code = ("general", "A", "B", "split").index(mode)
    if not code:
        if np.shape(contrast) != (h.p + (predictor is not None),):
            raise ValueError("contrast must span every design column")
        h.c = b.put(contrast, np.shape(contrast))
    q = _Cross(h, code, Y.ctypes.data)
    if predictor is not None:
        q.pred = b.put(predictor, Y.shape)
    if weights is not None:
        q.w = b.put(weights, Y.shape)
    return _run(q)


def e2g_split(Y, enhancer, donor, lineage, *, X=None, weights=None, eb=True,
              kr=True, cap=True, threads=0):
    """Test within-lineage enhancer deviations and between-lineage means.

    Supply an intercept in X when adding nuisance covariates. The weighted
    means use each response row's observed cells. See run_glmm_crossed_eb
    for the separate between-lineage degrees of freedom and BH family.
    """
    Y = _matrix(Y)
    if X is None:
        X = np.ones((Y.shape[1], 1))
    return run_glmm_crossed_eb(Y, X, None, donor, lineage, mode="split",
                               predictor=enhancer, weights=weights, eb=eb,
                               kr=kr, cap=cap, threads=threads)


def _dpc_calibration(q, buffers, covariance, group):
    n = q.h.n
    a = np.asarray(covariance, dtype=float)
    if a.shape == (3,):
        a = a[:, None]
    elif a.shape == (2, 2):
        a = a.reshape(4, 1)
    elif a.ndim == 3 and a.shape[1:] == (2, 2):
        a = a.reshape(len(a), 4).T
    if a.ndim != 2 or a.shape[0] not in (3, 4):
        raise ValueError("dpc_cov needs packed columns or 2 by 2 matrices")
    if a.shape[0] == 4:
        tol = 1e-12 * np.sqrt(np.abs(a[0])) * np.sqrt(np.abs(a[3]))
        if not np.all(np.abs(a[1] - a[2]) <= tol):
            raise ValueError("dpc_cov must be symmetric")
        a = a[[0, 1, 3]]
    groups = a.shape[1]
    if group is None:
        if groups not in (1, n):
            raise ValueError("grouped dpc_cov requires dpc_group")
    else:
        levels, q.dpc_group = buffers.factor(group, n)
        if groups != levels or groups not in (1, n, q.h.nb):
            raise ValueError("dpc_cov columns must match dpc_group levels")
    q.n_dpc_groups = groups
    q.dpc_cov = buffers.put(a, (3, groups))


def run_joint_rna_prot(rna=None, protein=None, X=None, contrast=None, *,
                       donor=None, plex=None, sample_ids=None, tissue=None,
                       condition=None, mode="paired", summary=None, state=None,
                       kappa=1., vk=0., missing="complete", limit=None, dpc=None,
                       gamma_scale=.25, scale_model="sd", shape=None, alpha=.05,
                       threads=0, sensitivity=None, plex_loss=None,
                       kappa_se=None, dpc_cov=None, dpc_group=None, cal_df=None):
    """Test protein minus kappa times RNA, with marginal scale boundaries.

    For paired log2 data provide sample_ids, tissue and condition as pairs
    of vectors (RNA, protein), and donor as a shared vector or pair of
    vectors. Both modalities must already be in the same order. Missing
    states are observed (0), non-detect (1), structural (2), lost plex (3).
    Lost plexes require plex_loss[2, n_plex] giving calibrated logit intercept
    and slope on the plex effect in sorted plex order. A sensitivity sequence
    of alternative limit or dpc arrays flags changes in BH decisions.

    integration_flags reports the native rule (1 Gaussian/Laplace,
    8 order 15, 16 order 21, 32 crossed Student-t7 QMC) and lost plex bit 2.
    With no latent effects
    no rule bit is set. For complete data with plex_loss, flags retains
    the legacy random-effect bit, including for adaptive quadrature.

    For independent or known_cov summary mode supply six columns in order
    beta_R, beta_P, var_R, var_P, cov_RP, df. Independent forces cov_RP=0.
    Supply independent coupling uncertainty as vk (variance) or kappa_se.
    For missing="dpc", dpc_cov is the covariance of the original logit
    intercept and slope. Use (2,2) or (var_a, cov_ab, var_b) for a shared
    curve, (3,n), (4,n) or (n,2,2) per sample, or (3,n_plex) or
    (n_plex,2,2) with dpc_group=plex in sorted level order. Groups are
    independent. Shifting protein by t also transforms the covariance by
    A @ dpc_cov @ A.T with A = [[1,-t],[0,1]]. Positive cal_df combines
    model and calibration variance by Welch-Satterthwaite. Zero or None
    retains the model df. Shape is (RR,RP,PP)
    for stochastic scale or (RNA radius,0,protein radius) for bounded.
    """
    code = ("paired", "independent", "known_cov").index(mode.lower().removesuffix(
        "_summary").removesuffix("_raw"))
    miss = ("complete", "limit", "dpc").index(missing)
    scale = ("sd", "bounded").index(scale_model)
    b = _Buffers()
    if code:
        if summary is None:
            summary = rna
        summary = _matrix(summary)
        if summary.shape[1] != 6 or miss or sensitivity is not None:
            raise ValueError("summary requires six columns and no missingness model")
        g, n = len(summary), 0
        h = b.plan(_Pair, g, n, None, None, None, threads, alpha)
        q = _Pair(h, code, miss, scale, summary=summary.ctypes.data)
    else:
        rna, protein = _matrix(rna), _matrix(protein)
        g, n = rna.shape
        if rna.shape != protein.shape:
            raise ValueError("paired matrices must have the same shape")
        for name, pair in (("sample_ids", sample_ids), ("tissue", tissue),
                           ("condition", condition), ("donor", donor)):
            if name == "donor" and np.shape(pair) == (n,):
                pair = (pair, pair)
            if np.shape(pair) != (2, n) or not np.array_equal(
                    _labels(pair[0], n), _labels(pair[1], n)):
                raise ValueError(f"unpaired {name}")
            if name == "donor":
                donor = pair[0]
        if len(set(_labels(sample_ids[0], n))) != n:
            raise ValueError("duplicate specimen")
        h = b.plan(_Pair, g, n, X, donor, plex, threads, alpha)
        if np.shape(contrast) != (h.p,) or not np.isfinite(contrast).all():
            raise ValueError("invalid contrast")
        h.c = b.put(contrast, (h.p,))
        q = _Pair(h, code, miss, scale, rna=rna.ctypes.data, prot=protein.ctypes.data)
        # Encode exact, validated specimen keys separately for the C guard.
        index = {v: i for i, v in enumerate(_labels(sample_ids[0], n))}
        q.rid = b.put(np.arange(n), (n,), np.int64)
        q.pid = b.put([index[v] for v in _labels(sample_ids[1], n)], (n,), np.int64)
        if state is None:
            state = np.isnan(protein)
        if not np.isin(state, [0, 1, 2, 3]).all() or np.isinf(protein).any():
            raise ValueError("invalid detection states or infinite protein")
        q.state = b.put(state, (g, n), np.uint8)
        if plex_loss is not None:
            if not h.nb or np.shape(plex_loss) != (2, h.nb):
                raise ValueError("plex_loss needs two calibration rows by plex")
            q.summary = b.put(plex_loss, (2, h.nb))
        if miss == 1 and limit is not None:
            q.limit = b.put(limit, (n,))
        if miss == 2 and dpc is not None:
            q.dpc = b.put(dpc, (3, n))
    if kappa_se is not None:
        se = np.asarray(kappa_se, dtype=float)
        if np.any(np.asarray(vk) != 0):
            raise ValueError("provide kappa_se or nonzero vk, not both")
        if not np.isfinite(se).all() or np.any(se < 0):
            raise ValueError("kappa_se must be finite and nonnegative")
        with np.errstate(over="raise"):
            try:
                vk = np.square(se)
            except FloatingPointError as exc:
                raise ValueError("kappa_se squared exceeds float range") from exc
    if cal_df is not None:
        if np.ndim(cal_df) or not np.isfinite(cal_df) or cal_df < 0:
            raise ValueError("cal_df must be a finite nonnegative scalar")
        q.cal_df = float(cal_df)
    if dpc_cov is not None:
        if miss != 2 or not q.dpc:
            raise ValueError("dpc_cov requires a detection curve and missing='dpc'")
        _dpc_calibration(q, b, dpc_cov, dpc_group)
    elif dpc_group is not None:
        raise ValueError("dpc_group requires dpc_cov")
    q.kappa = b.put(kappa, (g,))
    q.vk = b.put(vk, (g,))
    q.gamma_scale = gamma_scale
    if shape is not None:
        q.shape = b.put(shape, (g, 3))
    result = _run(q)
    result.update(mode=mode, scale_model=scale_model)
    result["integration_flags"] = result["flags"].copy()
    if not miss and plex_loss is not None:
        # ABI 1 loss-only callers use 1 for the random-effect path.
        native = result["integration_flags"]
        result["flags"][(native & 56) != 0] = (native[(native & 56) != 0] & ~56) | 1
    if sensitivity is not None:
        if not miss:
            raise ValueError("a sensitivity grid needs a detection model")
        for alt in sensitivity:
            if miss == 1:
                q.limit = b.put(alt, (n,))
            else:
                q.dpc = b.put(alt, (3, n))
            other = _run(q)
            change = ((result["testable"] != other["testable"]) |
                      ((result["q"] <= alpha) != (other["q"] <= alpha)) |
                      ((result["q_scale"] <= alpha) != (other["q_scale"] <= alpha)))
            result["flags"][change] |= 4
    result["MNAR_SENSITIVE"] = (result["flags"] & 4) != 0
    return result


def run_composition_decompose(Y, proportions, arm, donor, *, covariates=None,
                              mode="bulk", threads=0):
    """Decompose additive abundance using donor-delete-one uncertainty.

    Y is feature x donor (bulk) or feature x donor x type (pseudobulk).
    Supply RNA-contribution fractions when modelling RNA, with no extra
    intercept or arm column in bulk covariates. A missing type may have
    NaN abundance only if its weight is zero.
    """
    code = ("bulk", "pseudobulk").index(mode)
    Y = _matrix(Y, 2 + code)
    g, n = Y.shape[:2]
    b = _Buffers()
    h = b.plan(_Mix, g, n, covariates, donor, None, threads)
    if np.shape(arm) != (n,) or not np.isin(arm, [0, 1]).all():
        raise ValueError("arm must contain binary labels")
    if proportions is None:
        raise ValueError("known proportions are required")
    pi = _matrix(proportions)
    if len(pi) != n or (code and pi.shape[1] != Y.shape[2]):
        raise ValueError("incompatible proportions")
    return _run(_Mix(h, code, pi.shape[1], b.put(arm, (n,), np.int32),
                     pi.ctypes.data, Y.ctypes.data))
