"""Exact Finite-Sample Randomization, Saddlepoint (SPA-CR2), and GH-16 MNAR Inference.

Zero-SciPy Python interface and ctypes wrapper around ``native/libquickmaffs_exact.so``
(C++17 OpenMP + Runtime FMV AVX-512 / AVX2 / Scalar) implementing:

1. ``DonorEvidence``: Unified SoA ``(P, G)`` per-donor / per-cluster evidence tensor
   spanning bulk RNA-seq, proteomics, splicing, survival, spatial, and multi-omic modules.
2. ``exact_signflip_cr2``: Exact Gray-code sign-flip randomization for ``P <= 18``
   (2^(P-1) half-space symmetry, exact conservative ``(b_strict + b_tie) / 2^(P-1)``
   and Lancaster mid-p ``(b_strict + 0.5 * b_tie) / 2^(P-1)``, exact floor ``2^(1-P_eff)``)
   plus deterministic ``xoshiro256++`` SIMD Monte Carlo fallback ``(b_ge + 1) / (B + 1)``.
3. ``exact_perm_2arm_cr2``: Exact two-arm combinatorial permutation test via minimal-change
   revolving-door enumeration (with balanced-arm symmetry halving) and deterministic
   partial Fisher-Yates Monte Carlo fallback.
4. ``spa_signflip_cr2``: Exact symmetric-score Cumulant-Generating Saddlepoint
   Approximation (Lugannani-Rice tail with cancellation-free Legendre dual, small-w
   4th-order Edgeworth continuity, deep-tail Mills remainder, and exact boundary
   saturation clamp ``[2^(1-P_eff), 1.0]``).
5. ``leave_one_donor_out``: Exact jackknife leave-one-donor-out score statistics,
   p-values, and signed donor influence percentages.
6. ``gh_mnar_loglik_eval``: 16-point log-space Gauss-Hermite quadrature for proteomics
   MNAR detection likelihood ``log int [1 - d(alpha + beta * y)] N(y; mu, sigma^2) dy``
   (probit or logistic link, optional MCAR mixture) with exact analytical gradients
   ``d/d(mu)`` and ``d/d(log sigma)``.

Exact Sign-Flip & Studentized Equivalence:
    For Rademacher sign flips ``sigma in {-1, +1}^P``, ``Q = sum_d (sigma_d s_d)^2``
    is invariant, so the one-sample studentized t-statistic
    ``|t(sigma)| = sqrt(P - 1) * |T(sigma)| / sqrt(P * Q - T(sigma)^2)`` is a strictly
    increasing function of ``|T(sigma)| = |sum_d sigma_d s_d|``. Exact sign-flip
    exceedance counts on ``|T|`` are therefore mathematically identical to exact
    studentized cluster t-statistic randomization counts.

Zero SciPy imports anywhere in this module.
"""
from __future__ import annotations

from collections.abc import Sequence
import ctypes
from dataclasses import dataclass, field
from functools import lru_cache
import itertools
import math
import os
from pathlib import Path
from typing import Any
import warnings

import numpy as np

from ._identifiers import _validate_fit_params
from ._special import norm_log_cdf, norm_sf, t_sf_two_sided

_LN2: float = math.log(2.0)
_SQRT2: float = math.sqrt(2.0)
_INV_SQRT2: float = 1.0 / _SQRT2
_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_HALF_LOG_2PI: float = 0.5 * math.log(2.0 * math.pi)

_MAX_EXACT_SIGNFLIP_P: int = 18

# 16-point physicists' Gauss-Hermite nodes and log(w_k / sqrt(pi)), exact to 17 digits.
_GH16_X: np.ndarray = np.array(
    [
        -4.6887389393058188,
        -3.8694479048601229,
        -3.1769991619799560,
        -2.5462021578474814,
        -1.9517879909162539,
        -1.3802585391988809,
        -0.8229514491446559,
        -0.27348104613815244,
        0.27348104613815244,
        0.8229514491446559,
        1.3802585391988809,
        1.9517879909162539,
        2.5462021578474814,
        3.1769991619799560,
        3.8694479048601229,
        4.6887389393058188,
    ],
    dtype=np.float64,
)

_GH16_LOG_W: np.ndarray = np.array(
    [
        -22.621843735297293,
        -15.848470719591083,
        -11.087655627444740,
        -7.5502380023407696,
        -4.9244203139835481,
        -3.0515673958337790,
        -1.8430209362213679,
        -1.2497776047982965,
        -1.2497776047982965,
        -1.8430209362213679,
        -3.0515673958337790,
        -4.9244203139835481,
        -7.5502380023407696,
        -11.087655627444740,
        -15.848470719591083,
        -22.621843735297293,
    ],
    dtype=np.float64,
)

__all__ = [
    "DonorEvidence",
    "active_exact_backend_path",
    "exact_native_isa",
    "exact_perm_2arm_cr2",
    "exact_signflip_cr2",
    "gh_mnar_loglik_eval",
    "gh_mnar_newton_batch",
    "gh_mnar_null_fisher_native",
    "has_exact_native",
    "leave_one_donor_out",
    "spa_signflip_cr2",
]


# ---------------------------------------------------------------------------
# Native Shared Library Loader (`libquickmaffs_exact.so`)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _find_exact_library_path() -> Path | None:
    from ._native_loader import find_native_library

    return find_native_library(
        "libquickmaffs_exact.so",
        env_var="QUICKMAFFS_EXACT_SO",
        required_symbol="quickmaffs_exact_isa_level",
        verify_load=True,
    )


@lru_cache(maxsize=None)
def _bind_exact_library(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.quickmaffs_exact_isa_level.argtypes = []
    lib.quickmaffs_exact_isa_level.restype = ctypes.c_int

    signflip_args = [
        c_f64_p,  # scores_soa [P * G]
        ctypes.c_size_t,  # p_donors
        ctypes.c_size_t,  # g_features
        ctypes.c_size_t,  # max_flips
        ctypes.c_uint64,  # seed
        ctypes.c_double,  # tol_rel
        ctypes.c_size_t,  # n_threads
        c_f64_p,  # out_t_obs
        c_f64_p,  # out_p_exact
        c_f64_p,  # out_p_mid
        c_u64_p,  # out_b_strict
        c_u64_p,  # out_b_tie
        c_u64_p,  # out_n_total
        c_u8_p,  # out_is_exact
    ]
    lib.quickmaffs_exact_signflip_f64.argtypes = signflip_args
    lib.quickmaffs_exact_signflip_f64.restype = ctypes.c_int

    signflip_isa_args = list(signflip_args)
    signflip_isa_args.insert(7, ctypes.c_int)  # isa_mode
    lib.quickmaffs_exact_signflip_f64_isa.argtypes = signflip_isa_args
    lib.quickmaffs_exact_signflip_f64_isa.restype = ctypes.c_int

    perm_args = [
        c_f64_p,  # scores_soa [N * G]
        c_u8_p,  # arm1_mask [N]
        ctypes.c_size_t,  # n_samples
        ctypes.c_size_t,  # g_features
        ctypes.c_size_t,  # max_perms
        ctypes.c_uint64,  # seed
        ctypes.c_double,  # tol_rel
        ctypes.c_size_t,  # n_threads
        c_f64_p,  # out_diff_obs
        c_f64_p,  # out_t_obs
        c_f64_p,  # out_p_exact
        c_f64_p,  # out_p_mid
        c_u64_p,  # out_b_strict
        c_u64_p,  # out_b_tie
        c_u64_p,  # out_n_total
        c_u8_p,  # out_is_exact
    ]
    lib.quickmaffs_exact_perm_2arm_f64.argtypes = perm_args
    lib.quickmaffs_exact_perm_2arm_f64.restype = ctypes.c_int

    perm_isa_args = list(perm_args)
    perm_isa_args.insert(8, ctypes.c_int)  # isa_mode
    lib.quickmaffs_exact_perm_2arm_f64_isa.argtypes = perm_isa_args
    lib.quickmaffs_exact_perm_2arm_f64_isa.restype = ctypes.c_int

    lib.quickmaffs_spa_signflip_f64.argtypes = [
        c_f64_p,  # scores_soa [P * G]
        ctypes.c_size_t,  # p_donors
        ctypes.c_size_t,  # g_features
        ctypes.c_double,  # tol
        ctypes.c_size_t,  # max_iter
        ctypes.c_double,  # boundary_tol
        ctypes.c_size_t,  # n_threads
        c_f64_p,  # out_t_obs
        c_f64_p,  # out_p_spa
        c_f64_p,  # out_zeta_hat
        c_f64_p,  # out_w
        c_f64_p,  # out_u
        c_u8_p,  # out_saturated
        c_u8_p,  # out_converged
    ]
    lib.quickmaffs_spa_signflip_f64.restype = ctypes.c_int

    lib.quickmaffs_gh16_mnar_eval_f64.argtypes = [
        c_f64_p,  # mu
        c_f64_p,  # sigma
        c_f64_p,  # alpha_s
        c_f64_p,  # beta_s
        ctypes.c_size_t,  # n_obs
        ctypes.c_int,  # link
        ctypes.c_int,  # scalar_det
        ctypes.c_size_t,  # n_threads
        c_f64_p,  # out_loglik
        c_f64_p,  # out_d_mu
        c_f64_p,  # out_d_log_sigma
    ]
    lib.quickmaffs_gh16_mnar_eval_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_gh_mnar_newton_f64"):
        lib.quickmaffs_gh_mnar_newton_f64.argtypes = [
            c_f64_p,  # y_mat [G * N]
            c_f64_p,  # sigma_mat [G * N]
            c_u8_p,   # disc_mask nullable [G * N]
            c_f64_p,  # q_null nullable [N * r_null]
            c_f64_p,  # v_c nullable [N]
            c_f64_p,  # alpha_s [N]
            c_f64_p,  # beta_s [N]
            c_f64_p,  # pi0_s [N]
            c_f64_p,  # c_huber_eff nullable [G]
            ctypes.c_size_t,  # g_count
            ctypes.c_size_t,  # n_runs
            ctypes.c_size_t,  # r_null
            ctypes.c_double,  # tau_beta
            ctypes.c_int,     # link
            ctypes.c_int,     # null_only
            ctypes.c_int,     # max_iter
            ctypes.c_double,  # tol
            ctypes.c_size_t,  # n_threads
            c_f64_p,  # out_delta_hat
            c_f64_p,  # out_f_lrt
            c_f64_p,  # out_ll_null
            c_f64_p,  # out_ll_full
            c_f64_p,  # out_null_scores [G * N]
            c_u8_p,   # out_ok
        ]
        lib.quickmaffs_gh_mnar_newton_f64.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_gh_mnar_null_fisher_f64"):
        lib.quickmaffs_gh_mnar_null_fisher_f64.argtypes = [
            c_f64_p,  # y_mat [G * N]
            c_f64_p,  # sigma0 [G]
            c_f64_p,  # alpha_s [N]
            c_f64_p,  # beta_s [N]
            c_f64_p,  # pi0_s [N]
            ctypes.c_size_t,  # g_count
            ctypes.c_size_t,  # n_runs
            ctypes.c_int,     # link
            ctypes.c_size_t,  # n_threads
            c_f64_p,  # out_mu0 [G]
            c_f64_p,  # out_info0 [G]
        ]
        lib.quickmaffs_gh_mnar_null_fisher_f64.restype = ctypes.c_int

    return lib


def _load_exact_lib(backend: str = "native") -> ctypes.CDLL | None:
    if backend not in ("auto", "native", "cpp"):
        raise ValueError(f"Unknown exact backend {backend!r}; expected 'auto', 'native', or 'cpp'.")
    path = _find_exact_library_path()
    return _bind_exact_library(path) if path is not None else None


def active_exact_backend_path(backend: str = "native") -> str | None:
    """Return path to the loaded ``libquickmaffs_exact`` shared library, or None."""
    lib = _load_exact_lib(backend)
    return lib._name if lib is not None else None


def has_exact_native() -> bool:
    """Return True if ``libquickmaffs_exact`` is built and loadable."""
    return _find_exact_library_path() is not None


def has_exact_symbol(symbol: str) -> bool:
    """Return True if ``libquickmaffs_exact`` is loadable and exports ``symbol``."""
    lib = _load_exact_lib("auto")
    return lib is not None and hasattr(lib, symbol)


def exact_native_isa() -> str:
    """Return the active runtime SIMD ISA of ``libquickmaffs_exact``."""
    lib = _load_exact_lib("auto")
    if lib is None:
        return "python"
    lvl = int(lib.quickmaffs_exact_isa_level())
    return {2: "avx512", 1: "avx2", 0: "scalar"}.get(lvl, "scalar")


def _as_aligned_f64(arr: object) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not out.flags.aligned:
        out = out.copy()
    return out


# ---------------------------------------------------------------------------
# Unified DonorEvidence Tensor
# ---------------------------------------------------------------------------


@dataclass
class DonorEvidence:
    """Unified per-donor / per-cluster evidence tensor in SoA ``(P, G)`` layout.

    Parameters
    ----------
    donor_ids : sequence of str or int
        Length-``P`` identifiers for independent biological units (donors/clusters).
    orth_scores : ndarray of shape ``(P, G)`` or ``(P,)``
        Orthogonalized per-donor score contributions ``s_{dg}`` stored in SoA
        row-major ``(P, G)`` layout so across-feature SIMD lanes are contiguous.
    feature_ids : sequence of str, optional
        Length-``G`` feature identifiers. Defaults to ``("feature_0", ...)``.
    n_obs : ndarray of shape ``(P,)`` or ``(P, G)``, optional
        Number of observations (samples, cells, spectra) contributing to each donor.
    beta_d : ndarray of shape ``(P, G)`` or ``(P,)``, optional
        Per-donor contrast effect estimates ``beta_{dg}``.
    precision_d : ndarray of shape ``(P, G)`` or ``(P,)``, optional
        Per-donor information weights / precisions ``w_{dg} >= 0``.
    arm_labels : sequence or ndarray of length ``P``, optional
        Binary arm assignment ``{0, 1}`` for unpaired two-arm permutation designs.
    design_type : {"signflip", "paired", "two_arm", "cr2"}, default "signflip"
        Randomization design class governing exact tail calibration.
    modality : str, default "generic"
        Assay modality tag (e.g. ``"rnaseq"``, ``"proteomics"``, ``"splicing"``,
        ``"survival"``, ``"spatial"``, ``"multiomic"``).
    metadata : dict, optional
        Arbitrary provenance metadata (contrast name, nuisance notes, etc.).
    """

    donor_ids: tuple[str, ...]
    orth_scores: np.ndarray
    feature_ids: tuple[str, ...] | None = None
    n_obs: np.ndarray | None = None
    beta_d: np.ndarray | None = None
    precision_d: np.ndarray | None = None
    arm_labels: np.ndarray | None = None
    design_type: str = "signflip"
    modality: str = "generic"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        raw_donors = tuple(str(d) for d in self.donor_ids)
        P = len(raw_donors)
        if P < 1:
            raise ValueError("DonorEvidence requires at least P >= 1 donor.")
        object.__setattr__(self, "donor_ids", raw_donors)

        s = np.asarray(self.orth_scores, dtype=np.float64)
        if s.ndim == 1:
            s = s.reshape(P, 1)
        elif s.ndim != 2:
            raise ValueError(
                f"orth_scores must be 1D (P,) or 2D (P, G), got shape {s.shape}."
            )
        if s.shape[0] != P:
            raise ValueError(
                f"orth_scores first axis ({s.shape[0]}) must match len(donor_ids) ({P})."
            )
        s = _as_aligned_f64(s)
        G = s.shape[1]
        object.__setattr__(self, "orth_scores", s)

        if self.feature_ids is None:
            fids = tuple(f"feature_{g}" for g in range(G))
        else:
            fids = tuple(str(f) for f in self.feature_ids)
            if len(fids) != G:
                raise ValueError(
                    f"len(feature_ids) ({len(fids)}) must match G ({G})."
                )
        object.__setattr__(self, "feature_ids", fids)

        if self.n_obs is None:
            n_obs_arr = np.ones(P, dtype=np.int64)
        else:
            n_obs_arr = np.asarray(self.n_obs, dtype=np.int64)
            if n_obs_arr.ndim == 1:
                if n_obs_arr.shape[0] != P:
                    raise ValueError(
                        f"1D n_obs length ({n_obs_arr.shape[0]}) must match P ({P})."
                    )
            elif n_obs_arr.ndim == 2:
                if n_obs_arr.shape != (P, G):
                    raise ValueError(
                        f"2D n_obs shape {n_obs_arr.shape} must match (P, G)=({P}, {G})."
                    )
            else:
                raise ValueError(f"n_obs must be 1D or 2D, got ndim={n_obs_arr.ndim}.")
            if np.any(n_obs_arr < 0):
                raise ValueError("n_obs entries must be non-negative.")
        object.__setattr__(self, "n_obs", np.ascontiguousarray(n_obs_arr, dtype=np.int64))

        for name in ("beta_d", "precision_d"):
            val = getattr(self, name)
            if val is not None:
                arr = np.asarray(val, dtype=np.float64)
                if arr.ndim == 1:
                    if G != 1 or arr.shape[0] != P:
                        raise ValueError(
                            f"{name} shape {arr.shape} incompatible with (P, G)=({P}, {G})."
                        )
                    arr = arr.reshape(P, 1)
                elif arr.shape != (P, G):
                    raise ValueError(
                        f"{name} shape {arr.shape} must match (P, G)=({P}, {G})."
                    )
                object.__setattr__(self, name, _as_aligned_f64(arr))

        if self.arm_labels is not None:
            mask = _normalize_arm_mask(self.arm_labels, P)
            object.__setattr__(self, "arm_labels", mask)

        if self.design_type not in ("signflip", "paired", "two_arm", "cr2"):
            raise ValueError(
                f"design_type must be one of 'signflip', 'paired', 'two_arm', 'cr2'; "
                f"got {self.design_type!r}."
            )
        if self.design_type == "two_arm" and self.arm_labels is None:
            raise ValueError("design_type='two_arm' requires arm_labels.")

    @classmethod
    def from_scores(
        cls,
        orth_scores: np.ndarray,
        *,
        donor_ids: Sequence[Any] | None = None,
        feature_ids: Sequence[Any] | None = None,
        scores_layout: str = "soa",
        **kwargs: Any,
    ) -> DonorEvidence:
        """Construct ``DonorEvidence`` from a score array in ``'soa'`` ``(P, G)`` or ``'aos'`` ``(G, P)`` layout."""
        arr = np.asarray(orth_scores, dtype=np.float64)
        if arr.ndim == 1:
            s_soa = arr.reshape(-1, 1)
        elif arr.ndim == 2:
            if scores_layout == "soa":
                s_soa = arr
            elif scores_layout == "aos":
                s_soa = arr.T
            else:
                raise ValueError(f"scores_layout must be 'soa' or 'aos', got {scores_layout!r}.")
        else:
            raise ValueError(f"orth_scores must be 1D or 2D, got ndim={arr.ndim}.")
        P = s_soa.shape[0]
        dids = tuple(f"donor_{d}" for d in range(P)) if donor_ids is None else tuple(str(d) for d in donor_ids)
        return cls(donor_ids=dids, orth_scores=s_soa, feature_ids=feature_ids, **kwargs)

    @property
    def n_donors(self) -> int:
        return int(self.orth_scores.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.orth_scores.shape[1])

    @property
    def scores_soa(self) -> np.ndarray:
        return self.orth_scores

    @property
    def t_obs(self) -> np.ndarray:
        return np.sum(self.orth_scores, axis=0)

    @property
    def se_score(self) -> np.ndarray:
        return np.sqrt(np.sum(self.orth_scores * self.orth_scores, axis=0))

    @property
    def stat_score(self) -> np.ndarray:
        t = self.t_obs
        se = self.se_score
        out = np.zeros_like(t, dtype=np.float64)
        bad = (~np.isfinite(t)) | (~np.isfinite(se))
        nz = (~bad) & (se > 0.0)
        out[nz] = t[nz] / se[nz]
        out[bad] = np.nan
        return out

    @property
    def effective_n_donors(self) -> np.ndarray:
        finite = np.all(np.isfinite(self.orth_scores), axis=0)
        p_eff = np.sum(self.orth_scores != 0.0, axis=0).astype(np.int64)
        p_eff[~finite] = 0
        return p_eff

    def feature_index(self, feature: int | str) -> int:
        if isinstance(feature, (int, np.integer)) and not isinstance(feature, (bool, np.bool_)):
            idx = int(feature)
            if idx < 0:
                idx += self.n_features
            if idx < 0 or idx >= self.n_features:
                raise IndexError(f"Feature index {int(feature)} out of bounds for G={self.n_features}.")
            return idx
        if isinstance(feature, str):
            assert self.feature_ids is not None
            try:
                idx = self.feature_ids.index(feature)
            except ValueError as exc:
                raise KeyError(f"Feature {feature!r} not found in DonorEvidence.") from exc
            n_matches = self.feature_ids.count(feature)
            if n_matches > 1:
                warnings.warn(
                    f"Feature name {feature!r} appears {n_matches} times in DonorEvidence.feature_ids; "
                    f"selecting the first occurrence at index {idx}. Pass an integer index or disambiguate "
                    "duplicate feature IDs to avoid ambiguity.",
                    UserWarning,
                    stacklevel=2,
                )
            return idx
        raise TypeError(f"feature must be int index or str name, got {type(feature).__name__}.")

    def select_feature(self, feature: int | str) -> DonorEvidence:
        idx = self.feature_index(feature)
        assert self.feature_ids is not None
        assert self.n_obs is not None
        n_obs_sub = self.n_obs[:, idx : idx + 1] if self.n_obs.ndim == 2 else self.n_obs.copy()
        return DonorEvidence(
            donor_ids=self.donor_ids,
            orth_scores=self.orth_scores[:, idx : idx + 1].copy(),
            feature_ids=(self.feature_ids[idx],),
            n_obs=n_obs_sub,
            beta_d=None if self.beta_d is None else self.beta_d[:, idx : idx + 1].copy(),
            precision_d=None if self.precision_d is None else self.precision_d[:, idx : idx + 1].copy(),
            arm_labels=None if self.arm_labels is None else self.arm_labels.copy(),
            design_type=self.design_type,
            modality=self.modality,
            metadata=dict(self.metadata),
        )


# ---------------------------------------------------------------------------
# Input Validation & Normalization Helpers
# ---------------------------------------------------------------------------


def _extract_scores_soa(
    scores_or_evidence: DonorEvidence | np.ndarray | Sequence[Any],
    *,
    scores_layout: str = "soa",
) -> tuple[np.ndarray, bool]:
    """Return ``(scores_soa [P, G], is_1d_input)``."""
    if isinstance(scores_or_evidence, DonorEvidence):
        return scores_or_evidence.scores_soa, False
    arr = np.asarray(scores_or_evidence, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] < 1:
            raise ValueError("scores must contain at least P >= 1 donor/sample.")
        return _as_aligned_f64(arr.reshape(-1, 1)), True
    if arr.ndim != 2:
        raise ValueError(f"scores must be 1D (P,) or 2D (P, G), got shape {arr.shape}.")
    if scores_layout == "soa":
        s_soa = arr
    elif scores_layout == "aos":
        s_soa = arr.T
    else:
        raise ValueError(f"scores_layout must be 'soa' or 'aos', got {scores_layout!r}.")
    if s_soa.shape[0] < 1:
        raise ValueError("scores must contain at least P >= 1 donor/sample.")
    return _as_aligned_f64(s_soa), False


def _normalize_arm_mask(arm_labels: Sequence[Any] | np.ndarray, n_samples: int) -> np.ndarray:
    arr = np.asarray(arm_labels)
    if arr.ndim != 1 or arr.shape[0] != n_samples:
        raise ValueError(f"arm_labels must be 1D of length N={n_samples}, got shape {arr.shape}.")
    if arr.dtype == np.bool_:
        mask = arr.astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.integer) and np.all((arr == 0) | (arr == 1)):
        mask = arr.astype(np.uint8)
    else:
        uniq = np.unique(arr)
        if uniq.size != 2:
            raise ValueError(
                f"arm_labels must contain exactly 2 distinct arms, got {uniq.size}: {uniq.tolist()}."
            )
        mask = (arr == uniq[1]).astype(np.uint8)
    n1 = int(np.sum(mask))
    n0 = n_samples - n1
    if n0 == 0 or n1 == 0:
        raise ValueError(f"Both arms must be non-empty; got n0={n0}, n1={n1}.")
    return np.ascontiguousarray(mask, dtype=np.uint8)


def _validate_positive_int(name: str, val: int, upper: int = (1 << 63) - 1) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {val!r}.")
    ival = int(val)
    if ival < 1 or ival > upper:
        raise ValueError(f"{name} must be in [1, {upper}], got {ival}.")
    return ival


def _validate_seed(seed: int) -> int:
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer in [0, 2^64 - 1], got {seed!r}.")
    s = int(seed)
    if s < 0 or s >= (1 << 64):
        raise ValueError(f"seed must be in [0, 2^64 - 1], got {s}.")
    return s


def _validate_backend(backend: str) -> str:
    if backend not in ("auto", "native", "python"):
        raise ValueError(f"backend must be 'auto', 'native', or 'python', got {backend!r}.")
    return backend


def _p_floor_from_scores(
    s_soa: np.ndarray,
    is_exact: np.ndarray,
    n_total: np.ndarray,
    p_valid_ref: np.ndarray | None = None,
) -> np.ndarray:
    G = s_soa.shape[1]
    if G == 0:
        return np.empty(0, dtype=np.float64)
    valid = ~np.isnan(p_valid_ref) if p_valid_ref is not None else np.all(np.isfinite(s_soa), axis=0)
    p_eff = np.count_nonzero(s_soa, axis=0)
    exp_clamped = np.where(p_eff <= 1, 0, np.where(p_eff <= 1075, 1 - p_eff, -1076))
    exact_floor = np.where(p_eff > 1075, 0.0, np.ldexp(1.0, exp_clamped))
    mc_floor = 1.0 / (n_total.astype(np.float64) + 1.0)
    return np.where(valid, np.where(is_exact, exact_floor, mc_floor), np.nan)


def _compute_score_skewness(
    s_soa: np.ndarray,
    *,
    max_p_warn: int = 12,
    skew_threshold: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale-invariant, overflow-safe sample moment skewness & small-P warning per column."""
    P, G = s_soa.shape
    if G == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.bool_)
    valid = np.all(np.isfinite(s_soa), axis=0)
    skew = np.full(G, np.nan, dtype=np.float64)
    warn = np.zeros(G, dtype=np.bool_)
    if not np.any(valid):
        return skew, warn
    v_idx = np.flatnonzero(valid)
    S_v = s_soa[:, v_idx]
    mx = np.max(np.abs(S_v), axis=0)
    nz = mx > 0.0
    sk_v = np.zeros(v_idx.size, dtype=np.float64)
    if np.any(nz) and P >= 3:
        nz_i = np.flatnonzero(nz)
        _, exp_s = np.frexp(mx[nz_i])
        U = np.ldexp(S_v[:, nz_i], -exp_s[None, :])
        # Subtract first row before mean-centering so constant columns (e.g. [0.1, 0.1, 0.1])
        # yield exact zero without rounded-mean sign artifacts, and without overflow at +-1e308.
        U_rel = U - U[0:1, :]
        rmx = np.max(np.abs(U_rel), axis=0)
        rnz = rmx > 0.0
        if np.any(rnz):
            rnz_i = np.flatnonzero(rnz)
            _, exp_r = np.frexp(rmx[rnz_i])
            Ur = np.ldexp(U_rel[:, rnz_i], -exp_r[None, :])
            d = Ur - np.mean(Ur, axis=0, keepdims=True)
            dmx = np.max(np.abs(d), axis=0)
            dnz = dmx > 0.0
            if np.any(dnz):
                dnz_i = np.flatnonzero(dnz)
                _, exp_d = np.frexp(dmx[dnz_i])
                dn = np.ldexp(d[:, dnz_i], -exp_d[None, :])
                m2 = np.mean(dn * dn, axis=0)
                m3 = np.mean(dn * dn * dn, axis=0)
                pos_m2 = m2 > 0.0
                sk_sub = np.zeros(dnz_i.size, dtype=np.float64)
                sk_sub[pos_m2] = m3[pos_m2] / (m2[pos_m2] * np.sqrt(m2[pos_m2]))
                sk_v[nz_i[rnz_i[dnz_i]]] = sk_sub
    skew[v_idx] = sk_v
    if P <= max_p_warn:
        warn[v_idx] = np.abs(sk_v) > float(skew_threshold)
    return skew, warn


def _maybe_squeeze_dict(res: dict[str, np.ndarray], is_1d: bool) -> dict[str, np.ndarray]:
    if not is_1d:
        return res
    return {k: np.asarray(v[0]) for k, v in res.items()}


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Backends (Zero SciPy)
# ---------------------------------------------------------------------------


def _exact_signflip_python(
    s_soa: np.ndarray,
    *,
    max_flips: int,
    seed: int,
    tol_rel: float,
) -> dict[str, np.ndarray]:
    P, G = s_soa.shape
    use_exact = (P <= _MAX_EXACT_SIGNFLIP_P) and ((1 << (P - 1)) <= max_flips)
    n_tot_val = (1 << (P - 1)) if use_exact else max_flips

    t_obs = np.full(G, np.nan, dtype=np.float64)
    p_exact = np.full(G, np.nan, dtype=np.float64)
    p_mid = np.full(G, np.nan, dtype=np.float64)
    b_strict = np.zeros(G, dtype=np.uint64)
    b_tie = np.zeros(G, dtype=np.uint64)
    n_total = np.zeros(G, dtype=np.uint64)
    is_exact_arr = np.zeros(G, dtype=np.bool_)

    if G == 0:
        return {
            "t_obs": t_obs,
            "p_exact": p_exact,
            "p_mid": p_mid,
            "b_strict": b_strict,
            "b_tie": b_tie,
            "n_total": n_total,
            "is_exact": is_exact_arr,
            "p_floor": np.empty(0, dtype=np.float64),
        }

    # Precompute sign matrix / chunks once across all features
    if use_exact:
        M = 1 << (P - 1)
        # Process in chunks of up to 4096 sign vectors to keep memory bounded
        chunk = min(M, 4096)
        bits = np.arange(P - 1, dtype=np.uint64)[None, :]
        for g in range(G):
            col = s_soa[:, g]
            if not np.all(np.isfinite(col)):
                continue
            max_abs = float(np.max(np.abs(col)))
            n_total[g] = np.uint64(M)
            is_exact_arr[g] = True
            if max_abs == 0.0:
                t_obs[g] = 0.0
                b_strict[g] = 0
                b_tie[g] = np.uint64(M)
                p_exact[g] = 1.0
                p_mid[g] = 0.5
                continue
            _, scale_exp = math.frexp(max_abs)
            u = np.ldexp(col, -scale_exp)
            sum_u = float(np.sum(u))
            t_obs[g] = math.ldexp(sum_u, scale_exp)
            abs_u = abs(sum_u)
            l1_u = float(np.sum(np.abs(u)))
            tol_u = tol_rel * l1_u
            lo = abs_u - tol_u
            hi = abs_u + tol_u
            bs = 0
            bt = 1  # identity m = 0
            for m0 in range(1, M, chunk):
                m1 = min(M, m0 + chunk)
                idx = np.arange(m0, m1, dtype=np.uint64)[:, None]
                sgn_tail = np.where(((idx >> bits) & 1) != 0, -1.0, 1.0)
                t_flips = u[0] + sgn_tail @ u[1:]
                av = np.abs(t_flips)
                gt = av > hi
                ge = av >= lo
                bs += int(np.sum(gt))
                bt += int(np.sum(ge & ~gt))
            b_strict[g] = np.uint64(bs)
            b_tie[g] = np.uint64(bt)
            p_exact[g] = min(1.0, max(0.0, (bs + bt) / float(M)))
            p_mid[g] = min(1.0, max(0.0, (bs + 0.5 * bt) / float(M)))
    else:
        rng = np.random.default_rng(seed)
        chunk = min(max_flips, 4096)
        # Active columns
        valid_mask = np.all(np.isfinite(s_soa), axis=0)
        max_abs_all = np.max(np.abs(np.where(valid_mask[None, :], s_soa, 0.0)), axis=0)
        active = valid_mask & (max_abs_all > 0.0)
        zero_cols = valid_mask & (max_abs_all == 0.0)

        t_obs[zero_cols] = 0.0
        b_tie[zero_cols] = np.uint64(max_flips)
        n_total[zero_cols] = np.uint64(max_flips)
        p_exact[zero_cols] = 1.0
        p_mid[zero_cols] = 0.5

        if np.any(active):
            act_idx = np.flatnonzero(active)
            _, scale_exp_act = np.frexp(max_abs_all[act_idx])
            U = np.ldexp(s_soa[:, act_idx], -scale_exp_act[None, :])
            sum_u_act = np.sum(U, axis=0)
            t_raw = np.ldexp(sum_u_act, scale_exp_act)
            abs_u = np.abs(sum_u_act)
            l1_u = np.sum(np.abs(U), axis=0)
            tol_u = tol_rel * l1_u
            lo = abs_u - tol_u
            hi = abs_u + tol_u
            bs_acc = np.zeros(act_idx.size, dtype=np.uint64)
            bt_acc = np.zeros(act_idx.size, dtype=np.uint64)
            rem = max_flips
            while rem > 0:
                b_cur = min(rem, chunk)
                rem -= b_cur
                if P > 1:
                    sgn_tail = rng.choice(np.array([-1.0, 1.0]), size=(b_cur, P - 1))
                    t_flips = U[0:1, :] + sgn_tail @ U[1:, :]
                else:
                    t_flips = np.broadcast_to(U[0:1, :], (b_cur, act_idx.size))
                av = np.abs(t_flips)
                gt = av > hi[None, :]
                ge = av >= lo[None, :]
                bs_acc += np.sum(gt, axis=0, dtype=np.uint64)
                bt_acc += np.sum(ge & ~gt, axis=0, dtype=np.uint64)
            denom = float(max_flips + 1)
            t_obs[act_idx] = t_raw
            b_strict[act_idx] = bs_acc
            b_tie[act_idx] = bt_acc
            n_total[act_idx] = np.uint64(max_flips)
            p_exact[act_idx] = np.clip((bs_acc + bt_acc + 1.0) / denom, 0.0, 1.0)
            p_mid[act_idx] = np.clip((bs_acc + 0.5 * (bt_acc + 1.0)) / denom, 0.0, 1.0)

    p_floor = _p_floor_from_scores(s_soa, is_exact_arr, n_total)
    return {
        "t_obs": t_obs,
        "p_exact": p_exact,
        "p_mid": p_mid,
        "b_strict": b_strict,
        "b_tie": b_tie,
        "n_total": n_total,
        "is_exact": is_exact_arr,
        "p_floor": p_floor,
    }


def _exact_perm_2arm_python(
    s_soa: np.ndarray,
    arm1_mask: np.ndarray,
    *,
    max_perms: int,
    seed: int,
    tol_rel: float,
) -> dict[str, np.ndarray]:
    N, G = s_soa.shape
    n1 = int(np.sum(arm1_mask))
    n0 = N - n1
    balanced = n0 == n1
    small_is_arm1 = n1 <= n0
    k_small = n1 if small_is_arm1 else n0

    full_comb = math.comb(N, k_small) if (N <= 66 or k_small <= 4) else (max_perms + 1)
    if N > 66 and k_small > 4:
        # Overflow-safe capped check for whether binom(N, k_small) <= max_perms
        res_c = 1
        for i in range(1, k_small + 1):
            res_c = (res_c * (N - k_small + i)) // i
            if res_c > max_perms:
                res_c = max_perms + 1
                break
        full_comb = res_c
    use_exact = full_comb <= max_perms

    diff_obs = np.full(G, np.nan, dtype=np.float64)
    t_obs = np.full(G, np.nan, dtype=np.float64)
    p_exact = np.full(G, np.nan, dtype=np.float64)
    p_mid = np.full(G, np.nan, dtype=np.float64)
    b_strict = np.zeros(G, dtype=np.uint64)
    b_tie = np.zeros(G, dtype=np.uint64)
    n_total = np.zeros(G, dtype=np.uint64)
    is_exact_arr = np.zeros(G, dtype=np.bool_)
    p_floor = np.full(G, np.nan, dtype=np.float64)

    if G == 0:
        return {
            "diff_obs": diff_obs,
            "t_obs": t_obs,
            "p_exact": p_exact,
            "p_mid": p_mid,
            "b_strict": b_strict,
            "b_tie": b_tie,
            "n_total": n_total,
            "is_exact": is_exact_arr,
            "p_floor": p_floor,
        }

    arm1_idx = np.flatnonzero(arm1_mask == 1)
    arm0_idx = np.flatnonzero(arm1_mask == 0)
    small_idx = arm1_idx if small_is_arm1 else arm0_idx
    other_idx = arm0_idx if small_is_arm1 else arm1_idx
    row_order = np.concatenate([small_idx, other_idx])
    S_ord = s_soa[row_order, :]

    valid_mask = np.all(np.isfinite(S_ord), axis=0)
    S_safe = np.where(valid_mask[None, :], S_ord, 0.0)
    max_raw = np.max(np.abs(S_safe), axis=0)
    nonzero_raw = valid_mask & (max_raw > 0.0)
    _, raw_exp = np.frexp(np.where(nonzero_raw, max_raw, 1.0))
    Vs = np.ldexp(S_safe, -raw_exp[None, :])
    inv_n = 1.0 / float(N)
    mean0 = np.sum(Vs * inv_n, axis=0)
    R = Vs - mean0[None, :]
    corr = np.sum(R * inv_n, axis=0)
    C_scaled = R - corr[None, :]
    max_abs = np.max(np.abs(np.where(valid_mask[None, :], C_scaled, 0.0)), axis=0)
    active = valid_mask & (max_abs > 0.0)
    const_cols = valid_mask & (max_abs == 0.0)

    n_tot_val = full_comb if use_exact else max_perms
    floor_val = (2.0 / float(full_comb) if balanced else 1.0 / float(full_comb)) if use_exact else (1.0 / (float(max_perms) + 1.0))

    diff_obs[const_cols] = 0.0
    t_obs[const_cols] = 0.0
    b_tie[const_cols] = np.uint64(n_tot_val)
    n_total[const_cols] = np.uint64(n_tot_val)
    is_exact_arr[const_cols] = use_exact
    p_exact[const_cols] = 1.0
    p_mid[const_cols] = 0.5
    p_floor[const_cols] = floor_val

    if np.any(active):
        act_idx = np.flatnonzero(active)
        R_act = R[:, act_idx]
        C_act = C_scaled[:, act_idx]
        raw_exp_act = raw_exp[act_idx]
        max_u_act, c_exp_act = np.frexp(max_abs[act_idx])
        U = np.ldexp(C_act, -c_exp_act[None, :])

        mean_small = np.sum(R_act[:k_small, :], axis=0) / float(k_small)
        mean_other = np.sum(R_act[k_small:, :], axis=0) / float(N - k_small)
        d_scaled = (mean_small - mean_other) if small_is_arm1 else (mean_other - mean_small)
        d_raw = np.ldexp(d_scaled, raw_exp_act)
        t_small = np.ldexp(np.sum(C_act[:k_small, :], axis=0), raw_exp_act)
        t_raw = t_small if small_is_arm1 else -t_small

        abs_u = np.abs(np.sum(U[:k_small, :], axis=0))
        tol_u = tol_rel * np.maximum(max_u_act, abs_u)
        lo = abs_u - tol_u
        hi = abs_u + tol_u

        if use_exact:
            bs_acc = np.zeros(act_idx.size, dtype=np.uint64)
            bt_acc = np.zeros(act_idx.size, dtype=np.uint64)
            if balanced:
                # Fix row 0 inside subset, enumerate (k_small - 1) from 1..N-1, then double
                for comb in itertools.combinations(range(1, N), k_small - 1):
                    idx_tup = (0,) + comb
                    av = np.abs(np.sum(U[list(idx_tup), :], axis=0))
                    gt = av > hi
                    ge = av >= lo
                    bs_acc += gt.astype(np.uint64)
                    bt_acc += (ge & ~gt).astype(np.uint64)
                bs_acc *= np.uint64(2)
                bt_acc *= np.uint64(2)
            else:
                for comb in itertools.combinations(range(N), k_small):
                    av = np.abs(np.sum(U[list(comb), :], axis=0))
                    gt = av > hi
                    ge = av >= lo
                    bs_acc += gt.astype(np.uint64)
                    bt_acc += (ge & ~gt).astype(np.uint64)
            denom = float(full_comb)
            p_ex = np.clip((bs_acc + bt_acc) / denom, 0.0, 1.0)
            p_md = np.clip((bs_acc + 0.5 * bt_acc) / denom, 0.0, 1.0)
        else:
            rng = np.random.default_rng(seed)
            bs_acc = np.zeros(act_idx.size, dtype=np.uint64)
            bt_acc = np.zeros(act_idx.size, dtype=np.uint64)
            for _ in range(max_perms):
                sub = rng.choice(N, size=k_small, replace=False)
                av = np.abs(np.sum(U[sub, :], axis=0))
                gt = av > hi
                ge = av >= lo
                bs_acc += gt.astype(np.uint64)
                bt_acc += (ge & ~gt).astype(np.uint64)
            denom = float(max_perms + 1)
            p_ex = np.clip((bs_acc + bt_acc + 1.0) / denom, 0.0, 1.0)
            p_md = np.clip((bs_acc + 0.5 * (bt_acc + 1.0)) / denom, 0.0, 1.0)

        diff_obs[act_idx] = d_raw
        t_obs[act_idx] = t_raw
        b_strict[act_idx] = bs_acc
        b_tie[act_idx] = bt_acc
        n_total[act_idx] = np.uint64(n_tot_val)
        is_exact_arr[act_idx] = use_exact
        p_exact[act_idx] = p_ex
        p_mid[act_idx] = p_md
        p_floor[act_idx] = floor_val

    return {
        "diff_obs": diff_obs,
        "t_obs": t_obs,
        "p_exact": p_exact,
        "p_mid": p_mid,
        "b_strict": b_strict,
        "b_tie": b_tie,
        "n_total": n_total,
        "is_exact": is_exact_arr,
        "p_floor": p_floor,
        "studentized": np.zeros(G, dtype=np.bool_),
    }


def _welch_df_pval_for_split(
    U: np.ndarray,
    idx1: np.ndarray | Sequence[int],
    n0: int,
    n1: int,
) -> np.ndarray:
    """Two-sided Welch-Satterthwaite Student-t p-value on centered, scale-normalized U (N, G_act).

    Smaller values correspond to more extreme two-arm separation. Used as an
    asymptotically pivotal permutation test statistic (Chung & Romano 2013 +
    Welch-Satterthwaite df calibration) that remains finite-sample exact under
    homoskedastic exchangeability and asymptotically calibrated under
    Behrens-Fisher heteroskedasticity.
    """
    N = U.shape[0]
    mask1 = np.zeros(N, dtype=np.bool_)
    mask1[list(idx1) if isinstance(idx1, tuple) else idx1] = True
    u1 = U[mask1, :]
    u0 = U[~mask1, :]
    m1 = np.mean(u1, axis=0)
    m0 = np.mean(u0, axis=0)
    d1 = u1 - m1[None, :]
    d0 = u0 - m0[None, :]
    v1 = np.sum(d1 * d1, axis=0) / float(n1 - 1)
    v0 = np.sum(d0 * d0, axis=0) / float(n0 - 1)
    a1 = v1 / float(n1)
    a0 = v0 / float(n0)
    var_diff = a1 + a0
    diff = np.abs(m1 - m0)

    out = np.ones(U.shape[1], dtype=np.float64)
    zero_var = var_diff <= 1e-28
    out[zero_var & (diff > 1e-14)] = 0.0
    pos = ~zero_var
    if np.any(pos):
        vd_p = var_diff[pos]
        a1_p = a1[pos]
        a0_p = a0[pos]
        t_abs = diff[pos] / np.sqrt(vd_p)
        denom_df = (a1_p * a1_p) / float(n1 - 1) + (a0_p * a0_p) / float(n0 - 1)
        nu = np.where(denom_df > 1e-300, (vd_p * vd_p) / np.maximum(denom_df, 1e-300), float(max(N - 2, 1)))
        nu = np.maximum(nu, 1.0)
        out[pos] = np.asarray(t_sf_two_sided(t_abs, nu), dtype=np.float64)
    return out


def _welch_df_pval_batch(
    U: np.ndarray,
    idx1_batch: np.ndarray,
    idx0_batch: np.ndarray,
    n0: int,
    n1: int,
) -> np.ndarray:
    """Vectorized batch Welch-Satterthwaite Student-t two-sided p-values for ``B`` splits.

    ``U`` has shape ``(N, G_act)``, ``idx1_batch`` has shape ``(B, n1)``, and ``idx0_batch``
    has shape ``(B, n0)``. Returns shape ``(B, G_act)`` with exact two-pass centered variances
    and a single C++20-backed ``t_sf_two_sided`` evaluation per batch.
    """
    N = U.shape[0]
    B = idx1_batch.shape[0]
    G_act = U.shape[1]
    u1 = U[idx1_batch, :]  # (B, n1, G_act)
    u0 = U[idx0_batch, :]  # (B, n0, G_act)
    m1 = np.mean(u1, axis=1)
    m0 = np.mean(u0, axis=1)
    d1 = u1 - m1[:, None, :]
    d0 = u0 - m0[:, None, :]
    v1 = np.sum(d1 * d1, axis=1) / float(n1 - 1)
    v0 = np.sum(d0 * d0, axis=1) / float(n0 - 1)
    a1 = v1 / float(n1)
    a0 = v0 / float(n0)
    var_diff = a1 + a0
    diff = np.abs(m1 - m0)

    out = np.ones((B, G_act), dtype=np.float64)
    zero_var = var_diff <= 1e-28
    out[zero_var & (diff > 1e-14)] = 0.0
    pos = ~zero_var
    if np.any(pos):
        vd_p = var_diff[pos]
        a1_p = a1[pos]
        a0_p = a0[pos]
        t_abs = diff[pos] / np.sqrt(vd_p)
        denom_df = (a1_p * a1_p) / float(n1 - 1) + (a0_p * a0_p) / float(n0 - 1)
        nu = np.where(
            denom_df > 1e-300,
            (vd_p * vd_p) / np.maximum(denom_df, 1e-300),
            float(max(N - 2, 1)),
        )
        nu = np.maximum(nu, 1.0)
        out[pos] = np.asarray(t_sf_two_sided(t_abs, nu), dtype=np.float64)
    return out


def _exact_perm_2arm_studentized_python(
    s_soa: np.ndarray,
    arm1_mask: np.ndarray,
    *,
    max_perms: int,
    seed: int,
    tol_rel: float,
) -> dict[str, np.ndarray]:
    """Welch-Satterthwaite studentized two-arm permutation test (exact or deterministic MC)."""
    N, G = s_soa.shape
    n1 = int(np.sum(arm1_mask))
    n0 = N - n1
    balanced = n0 == n1
    k_small = min(n0, n1)

    if N <= 66 or k_small <= 4:
        full_comb = math.comb(N, k_small)
    else:
        res_c = 1
        for i in range(1, k_small + 1):
            res_c = (res_c * (N - k_small + i)) // i
            if res_c > max_perms:
                res_c = max_perms + 1
                break
        full_comb = res_c
    use_exact = full_comb <= max_perms

    diff_obs = np.full(G, np.nan, dtype=np.float64)
    t_obs = np.full(G, np.nan, dtype=np.float64)
    p_exact = np.full(G, np.nan, dtype=np.float64)
    p_mid = np.full(G, np.nan, dtype=np.float64)
    b_strict = np.zeros(G, dtype=np.uint64)
    b_tie = np.zeros(G, dtype=np.uint64)
    n_total = np.zeros(G, dtype=np.uint64)
    is_exact_arr = np.zeros(G, dtype=np.bool_)
    p_floor = np.full(G, np.nan, dtype=np.float64)
    stud_arr = np.ones(G, dtype=np.bool_)

    if G == 0:
        return {
            "diff_obs": diff_obs,
            "t_obs": t_obs,
            "p_exact": p_exact,
            "p_mid": p_mid,
            "b_strict": b_strict,
            "b_tie": b_tie,
            "n_total": n_total,
            "is_exact": is_exact_arr,
            "p_floor": p_floor,
            "studentized": stud_arr,
        }

    valid_mask = np.all(np.isfinite(s_soa), axis=0)
    S_safe = np.where(valid_mask[None, :], s_soa, 0.0)
    max_raw = np.max(np.abs(S_safe), axis=0)
    nonzero_raw = valid_mask & (max_raw > 0.0)
    _, raw_exp = np.frexp(np.where(nonzero_raw, max_raw, 1.0))
    Vs = np.ldexp(S_safe, -raw_exp[None, :])
    inv_n = 1.0 / float(N)
    mean0 = np.sum(Vs * inv_n, axis=0)
    R = Vs - mean0[None, :]
    corr = np.sum(R * inv_n, axis=0)
    C_scaled = R - corr[None, :]
    max_abs = np.max(np.abs(np.where(valid_mask[None, :], C_scaled, 0.0)), axis=0)
    active = valid_mask & (max_abs > 0.0)
    const_cols = valid_mask & (max_abs == 0.0)

    n_tot_val = full_comb if use_exact else max_perms
    floor_val = (
        (2.0 / float(full_comb) if balanced else 1.0 / float(full_comb))
        if use_exact
        else (1.0 / (float(max_perms) + 1.0))
    )

    diff_obs[const_cols] = 0.0
    t_obs[const_cols] = 0.0
    b_tie[const_cols] = np.uint64(n_tot_val)
    n_total[const_cols] = np.uint64(n_tot_val)
    is_exact_arr[const_cols] = use_exact
    p_exact[const_cols] = 1.0
    p_mid[const_cols] = 0.5
    p_floor[const_cols] = floor_val

    if np.any(active):
        act_idx = np.flatnonzero(active)
        R_act = R[:, act_idx]
        C_act = C_scaled[:, act_idx]
        raw_exp_act = raw_exp[act_idx]
        _, c_exp_act = np.frexp(max_abs[act_idx])
        U = np.ldexp(C_act, -c_exp_act[None, :])

        arm1_idx = np.flatnonzero(arm1_mask == 1)
        arm0_idx = np.flatnonzero(arm1_mask == 0)
        d_raw = np.ldexp(
            np.mean(R_act[arm1_idx, :], axis=0) - np.mean(R_act[arm0_idx, :], axis=0),
            raw_exp_act,
        )
        t_small = np.ldexp(
            np.sum(C_act[arm1_idx if n1 <= n0 else arm0_idx, :], axis=0),
            raw_exp_act,
        )
        t_raw = t_small if n1 <= n0 else -t_small

        p_obs = _welch_df_pval_for_split(U, arm1_idx, n0, n1)
        tol_p = tol_rel * p_obs
        lo = p_obs - tol_p
        hi = p_obs + tol_p

        bs_acc = np.zeros(act_idx.size, dtype=np.uint64)
        bt_acc = np.zeros(act_idx.size, dtype=np.uint64)
        # Keep batch buffer <= ~16 MB even for wide feature blocks while saturating C++ t_sf_two_sided
        batch_sz = max(1, min(2048, 262144 // max(1, N * act_idx.size)))

        if use_exact:
            all_idx_arr = np.arange(N, dtype=np.int64)
            if balanced:
                comb_iter = ((0, *c) for c in itertools.combinations(range(1, N), n1 - 1))
                scale_mult = np.uint64(2)
            else:
                comb_iter = itertools.combinations(range(N), n1)
                scale_mult = np.uint64(1)
            while True:
                chunk = list(itertools.islice(comb_iter, batch_sz))
                if not chunk:
                    break
                b_n = len(chunk)
                idx1_b = np.asarray(chunk, dtype=np.int64)
                mask_b = np.ones((b_n, N), dtype=np.bool_)
                mask_b[np.arange(b_n)[:, None], idx1_b] = False
                idx0_b = np.broadcast_to(all_idx_arr[None, :], (b_n, N))[mask_b].reshape(b_n, n0)
                pw_b = _welch_df_pval_batch(U, idx1_b, idx0_b, n0, n1)
                lt = pw_b < lo[None, :]
                le = pw_b <= hi[None, :]
                bs_acc += np.sum(lt, axis=0, dtype=np.uint64)
                bt_acc += np.sum(le & ~lt, axis=0, dtype=np.uint64)
            bs_acc *= scale_mult
            bt_acc *= scale_mult
            denom = float(full_comb)
            p_ex = np.clip((bs_acc + bt_acc) / denom, 0.0, 1.0)
            p_md = np.clip((bs_acc + 0.5 * bt_acc) / denom, 0.0, 1.0)
        else:
            rng = np.random.default_rng(seed)
            done = 0
            while done < max_perms:
                b_n = min(batch_sz, max_perms - done)
                perm_b = np.argpartition(rng.random((b_n, N)), n1, axis=1)
                idx1_b = perm_b[:, :n1]
                idx0_b = perm_b[:, n1:]
                pw_b = _welch_df_pval_batch(U, idx1_b, idx0_b, n0, n1)
                lt = pw_b < lo[None, :]
                le = pw_b <= hi[None, :]
                bs_acc += np.sum(lt, axis=0, dtype=np.uint64)
                bt_acc += np.sum(le & ~lt, axis=0, dtype=np.uint64)
                done += b_n
            denom = float(max_perms + 1)
            p_ex = np.clip((bs_acc + bt_acc + 1.0) / denom, 0.0, 1.0)
            p_md = np.clip((bs_acc + 0.5 * (bt_acc + 1.0)) / denom, 0.0, 1.0)

        diff_obs[act_idx] = d_raw
        t_obs[act_idx] = t_raw
        b_strict[act_idx] = bs_acc
        b_tie[act_idx] = bt_acc
        n_total[act_idx] = np.uint64(n_tot_val)
        is_exact_arr[act_idx] = use_exact
        p_exact[act_idx] = p_ex
        p_mid[act_idx] = p_md
        p_floor[act_idx] = floor_val

    return {
        "diff_obs": diff_obs,
        "t_obs": t_obs,
        "p_exact": p_exact,
        "p_mid": p_mid,
        "b_strict": b_strict,
        "b_tie": b_tie,
        "n_total": n_total,
        "is_exact": is_exact_arr,
        "p_floor": p_floor,
        "studentized": stud_arr,
    }


def _spa_legendre_term_py(v: float) -> float:
    if v <= 0.0:
        return 0.0
    if v < 0.1:
        v2 = v * v
        return v2 * (
            0.5
            + v2
            * (
                -0.25
                + v2
                * (
                    (1.0 / 9.0)
                    + v2 * ((-17.0 / 360.0) + v2 * ((31.0 / 1575.0) - v2 * (691.0 / 85050.0)))
                )
            )
        )
    if v < 1.0:
        sh = math.sinh(0.5 * v)
        return v * math.tanh(v) - math.log1p(2.0 * sh * sh)
    if v > 350.0:
        return _LN2
    e = math.exp(-2.0 * v)
    return _LN2 - math.log1p(e) - (2.0 * v * e) / (1.0 + e)


def _spa_eval_k1_delta_k2_py(x: np.ndarray, z: float) -> tuple[float, float, float]:
    k1 = 0.0
    delta = 0.0
    k2 = 0.0
    for xd in x:
        fxd = float(xd)
        v = z * fxd
        if v < 0.5:
            th = math.tanh(v)
            omth = 1.0 - th
            sech2 = 1.0 - th * th
        elif v <= 350.0:
            e = math.exp(-2.0 * v)
            inv = 1.0 / (1.0 + e)
            th = (1.0 - e) * inv
            omth = (2.0 * e) * inv
            sech2 = 4.0 * e * inv * inv
        else:
            th = 1.0
            omth = 0.0
            sech2 = 0.0
        k1 += fxd * th
        delta += fxd * omth
        k2 += (fxd * fxd) * sech2
    return k1, delta, k2


def _binom_log_tail_le_half_py(n: int, k: int) -> float:
    """Exact log(sum_{j=0}^{k} C(n, j) * 2^(-n)) for 0 <= k <= n // 2 (pure lgamma, zero SciPy)."""
    if k < 0:
        return -math.inf
    if k >= n:
        return 0.0
    log_pk = (
        math.lgamma(n + 1.0)
        - math.lgamma(k + 1.0)
        - math.lgamma((n - k) + 1.0)
        - float(n) * _LN2
    )
    term = 1.0
    acc = 1.0
    for j in range(k, 0, -1):
        term *= float(j) / float(n - j + 1)
        acc += term
        if term <= 1e-17 * acc:
            break
    return log_pk + math.log(acc)


def _binom_one_sided_tail_py(n: int, k: int) -> float:
    """Exact one-sided inclusive Binomial(n, 1/2) tail sum_{j=0}^{k} C(n, j) * 2^(-n)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if k <= n // 2:
        lp = _binom_log_tail_le_half_py(n, k)
        return math.exp(lp) if lp > -746.0 else 0.0
    lp_comp = _binom_log_tail_le_half_py(n, n - 1 - k)
    comp = math.exp(lp_comp) if lp_comp > -746.0 else 0.0
    return min(1.0, max(0.0, 1.0 - comp))


def _safe_ldexp_py(x: float, exp: int) -> float:
    """Overflow-safe math.ldexp returning +/-inf on exponent overflow instead of OverflowError."""
    if x == 0.0 or not math.isfinite(x):
        return x
    try:
        return math.ldexp(x, exp)
    except OverflowError:
        return math.copysign(math.inf, x)


def _binom_two_sided_tail_py(n: int, k_obs: int) -> float:
    """Exact two-sided inclusive Binomial(n, 1/2) tail min(1, 2^(1-n) * sum_{j=0}^{k_obs} C(n, j))."""
    if k_obs < 0:
        return 0.0
    if 2 * k_obs + 1 >= n:
        return 1.0
    lp = _binom_log_tail_le_half_py(n, k_obs) + _LN2
    if lp >= 0.0:
        return 1.0
    return math.exp(lp) if lp > -746.0 else 0.0


def _spa_interior_solve_py(
    x: np.ndarray,
    tau: float,
    m_max: float,
    gap: float,
    max_u: float,
    kappa2: float,
    kappa4_pos: float,
    scale_exp: int,
    pf: float,
    p_bdry: float,
    *,
    tol: float,
    max_iter: int,
) -> tuple[float, float, float, float, bool]:
    """Solve non-dominant, non-lattice interior SPA equation K'(z) = tau."""
    if gap <= 0.0:
        return min(1.0, max(pf, p_bdry)), math.inf, math.sqrt(2.0 * float(x.size) * _LN2), 0.0, True

    z0 = tau / math.sqrt(kappa2)
    if z0 < 1e-4:
        kappa4_ex = -2.0 * kappa4_pos / (kappa2 * kappa2)
        phi_z0 = _INV_SQRT_2PI * math.exp(-0.5 * z0 * z0)
        p_one = 0.5 * math.erfc(z0 * _INV_SQRT2) + phi_z0 * (kappa4_ex / 24.0) * (z0**3 - 3.0 * z0)
        return min(1.0, max(pf, 2.0 * p_one)), _safe_ldexp_py(tau / kappa2, -scale_exp), z0, z0, True

    kappa4 = -2.0 * kappa4_pos
    z_lb_atanh = (0.5 / max_u) * math.log((m_max + tau) / gap)
    z = max(tau / kappa2, z_lb_atanh)
    z_lo = z
    thresh = gap / (2.0 * float(x.size))
    s_cut_cands = x[x >= thresh]
    s_cut = float(np.min(s_cut_cands)) if s_cut_cands.size > 0 else max_u
    z_hi = max(z * (1.0 + 1e-12), (0.5 / s_cut) * math.log((4.01 * m_max) / gap))
    if not math.isfinite(z_hi):
        return min(1.0, max(pf, p_bdry)), math.inf, math.sqrt(2.0 * float(x.size) * _LN2), 0.0, True

    use_gap = tau > 0.5 * m_max
    f_tol = tol * min(tau, gap)
    conv = False
    k1, delta, k2 = 0.0, 0.0, 0.0
    for _ in range(max_iter):
        k1, delta, k2 = _spa_eval_k1_delta_k2_py(x, z)
        f = (gap - delta) if use_gap else (k1 - tau)
        if abs(f) <= f_tol or (z_hi - z_lo) <= 1e-14 * max(1e-300, z):
            conv = True
            break
        if f < 0.0:
            z_lo = z
        else:
            z_hi = z
        z_next = 0.5 * (z_lo + z_hi)
        if k2 > 1e-300:
            z_nr = z - f / k2
            if math.isfinite(z_nr) and z_lo < z_nr < z_hi:
                z_next = z_nr
        z = z_next
    k1, delta, k2 = _spa_eval_k1_delta_k2_py(x, z)
    rem = (delta - gap) if use_gap else (tau - k1)
    R = sum(_spa_legendre_term_py(z * float(xd)) for xd in x) + z * rem
    R = max(0.0, R)
    w = math.sqrt(2.0 * R)
    u = z * math.sqrt(max(0.0, k2))

    if w < 1e-4:
        diff = (kappa4 / (8.0 * kappa2 * math.sqrt(kappa2))) * z
        phi_w = _INV_SQRT_2PI * math.exp(-0.5 * w * w)
        p_two = 2.0 * (0.5 * math.erfc(w * _INV_SQRT2) - phi_w * diff)
    elif w <= 25.0:
        phi_w = _INV_SQRT_2PI * math.exp(-0.5 * w * w)
        if u > 1e-300:
            p_two = 2.0 * (0.5 * math.erfc(w * _INV_SQRT2) - phi_w * (1.0 / w - 1.0 / u))
        else:
            p_two = 1.0
    else:
        inv_w = 1.0 / w
        inv_w2 = inv_w * inv_w
        mills_rem = inv_w * inv_w2 * (1.0 - inv_w2 * (3.0 - inv_w2 * (15.0 - 105.0 * inv_w2)))
        corr = (1.0 / u if u > 1e-300 else math.inf) - mills_rem
        if not math.isfinite(corr):
            p_two = 1.0
        elif corr <= 0.0:
            p_two = 0.0
        else:
            log_p2 = -0.5 * w * w - _HALF_LOG_2PI + math.log(corr) + _LN2
            p_two = math.exp(log_p2) if log_p2 > -746.0 else 0.0

    return min(1.0, max(pf, p_two)), _safe_ldexp_py(z, -scale_exp), w, u, conv


def _spa_peel_dominant_py(
    rem_signed: list[float],
    *,
    tol: float,
    max_iter: int,
) -> tuple[float, bool]:
    """Exact one-sided Rademacher tail Pr(sum eps_j r_j >= sum r_j) after peeling dominant score."""
    p_acc = 0.0
    w_mul = 1.0
    conv_out = True
    cur = list(rem_signed)
    while True:
        m = len(cur)
        if m == 0:
            p_acc += w_mul
            break
        n_p = 0
        max_a = 0.0
        min_a = math.inf
        i_max = 0
        for idx_i, v in enumerate(cur):
            av = abs(v)
            if v > 0.0:
                n_p += 1
            if av > max_a:
                max_a = av
                i_max = idx_i
            if av < min_a:
                min_a = av
        n_n = m - n_p
        if n_p == 0:
            p_acc += w_mul
            break
        if n_n == 0:
            p_acc += w_mul * (math.ldexp(1.0, -m) if m <= 1074 else 0.0)
            break
        if max_a - min_a <= 1e-11 * max_a:
            p_acc += w_mul * _binom_one_sided_tail_py(m, n_n)
            break
        max_au, sexp = math.frexp(max_a)
        u_cur = [math.ldexp(v, -sexp) for v in cur]
        other_l1 = 0.0
        for idx_i, uv in enumerate(u_cur):
            if idx_i != i_max:
                other_l1 += abs(uv)
        if max_au > other_l1:
            if cur[i_max] < 0.0:
                p_acc += 0.5 * w_mul
            w_mul *= 0.5
            cur[i_max] = cur[-1]
            cur.pop()
            continue
        # For small remainders (m <= 12, at most 4096 states), exact enumeration handles ties & negative thresholds with 0 error
        if m <= 12:
            u_arr_m = np.array(u_cur, dtype=np.float64)
            t_obs_m = float(np.sum(u_arr_m))
            tol_m = 1e-12 * float(np.sum(np.abs(u_arr_m)))
            n_states = 1 << m
            idx_m = np.arange(n_states, dtype=np.uint64)[:, None]
            bits_m = np.arange(m, dtype=np.uint64)[None, :]
            sgn_m = np.where(((idx_m >> bits_m) & 1) != 0, -1.0, 1.0)
            sums_m = sgn_m @ u_arr_m
            cnt_ge = int(np.sum(sums_m >= t_obs_m - tol_m))
            p_acc += w_mul * (float(cnt_ge) / float(n_states))
            break
        # Non-dominant, non-lattice larger remainder: solve interior SPA cleanly
        s_p = sum(uv for uv in u_cur if uv > 0.0)
        s_n = sum(-uv for uv in u_cur if uv < 0.0)
        # Neumaier compensated sum avoids cancellation on large opposite pairs
        t_sum = 0.0
        t_comp = 0.0
        for uv in u_cur:
            tmp = t_sum + uv
            t_comp += (t_sum - tmp) + uv if abs(t_sum) >= abs(uv) else (uv - tmp) + t_sum
            t_sum = tmp
        t_rem = t_sum + t_comp
        if t_rem == 0.0:
            p_1 = 0.5
        else:
            x_r = np.array([abs(uv) for uv in u_cur], dtype=np.float64)
            k2_r = float(np.sum(x_r * x_r))
            k4p_r = float(np.sum((x_r * x_r) ** 2))
            pf_r = math.ldexp(1.0, 1 - m) if m <= 1075 else 0.0
            n_maj_r = n_p if t_rem >= 0.0 else n_n
            p_bdry_r = math.ldexp(1.0, 1 - n_maj_r) if n_maj_r <= 1075 else 0.0
            p2_r, _, _, _, conv_r = _spa_interior_solve_py(
                x_r,
                abs(t_rem),
                s_p + s_n,
                2.0 * min(s_p, s_n),
                max_au,
                k2_r,
                k4p_r,
                sexp,
                pf_r,
                p_bdry_r,
                tol=tol,
                max_iter=max_iter,
            )
            conv_out = conv_r
            if t_rem > 0.0:
                p_floor_1 = math.ldexp(1.0, -n_p) if n_p <= 1074 else 0.0
                p_1 = min(1.0, max(p_floor_1, 0.5 * p2_r))
            else:
                p_1 = min(1.0, max(0.5, 1.0 - 0.5 * p2_r))
        p_acc += w_mul * p_1
        break
    return min(1.0, max(0.0, p_acc)), conv_out


def _two_sum_py(a: float, b: float) -> tuple[float, float]:
    """Knuth error-free TwoSum: s + err == a + b exactly in real arithmetic."""
    s = a + b
    bb = s - a
    err = (a - (s - bb)) + (b - bb)
    return s, err


def _dd_add_py(c_hi: float, c_lo: float, x: float) -> tuple[float, float]:
    """Add float x to compensated pair (c_hi, c_lo) without catastrophic cancellation."""
    s_hi, s_lo = _two_sum_py(c_hi, x)
    return _two_sum_py(s_hi, s_lo + c_lo)


def _exact_one_sided_halfspace_py(r_desc: np.ndarray, c: float, tol: float) -> float:
    """Exact Pr(sum_{j=0}^{m-1} eps_j r_j >= c) via 2^(m-1) half-space enumeration."""
    m = int(r_desc.size)
    if m == 0:
        return 1.0 if c <= tol else 0.0
    r_sum = float(np.sum(r_desc))
    if c > r_sum + tol:
        return 0.0
    if c <= -r_sum + tol:
        return 1.0
    if m == 1:
        v0 = float(r_desc[0])
        return 0.5 * ((1.0 if v0 >= c - tol else 0.0) + (1.0 if -v0 >= c - tol else 0.0))
    M = 1 << (m - 1)
    bits = np.arange(m - 1, dtype=np.uint64)[None, :]
    r0 = float(r_desc[0])
    r_tail = r_desc[1:]
    cnt = 0
    for m0 in range(0, M, 4096):
        m1 = min(M, m0 + 4096)
        idx = np.arange(m0, m1, dtype=np.uint64)[:, None]
        sgn = np.where(((idx >> bits) & 1) != 0, -1.0, 1.0)
        vals = r0 + sgn @ r_tail
        cnt += int(np.sum(vals >= c - tol))
        cnt += int(np.sum(-vals >= c - tol))
    return float(cnt) / float(1 << m)


def _spa_one_sided_near_dom_py(
    r_desc: np.ndarray,
    c_hi: float,
    c_lo: float,
    tol_c: float,
    *,
    tol: float,
    max_iter: int,
    depth: int = 0,
    max_depth: int = 5,
    exact_m: int = 15,
    peel_ratio: float = 0.5,
) -> tuple[float, bool]:
    """Exact recursive atom-peeling + one-sided SPA for Pr(sum eps_j r_j >= c_hi + c_lo).

    Eliminates the bimodal Lugannani-Rice anti-conservative dip on near-dominant
    score vectors (0.5 * rest_l1 <= max_u < rest_l1) while preserving zero-cancellation
    accuracy via Knuth TwoSum threshold tracking.
    """
    m = int(r_desc.size)
    c = c_hi + c_lo
    if m == 0:
        return (1.0 if c <= tol_c else 0.0), True
    r_sum = float(np.sum(r_desc))
    if c > r_sum + tol_c:
        return 0.0, True
    if c <= -r_sum + tol_c:
        return 1.0, True
    mx = float(r_desc[0])
    mn = float(r_desc[-1])
    if mx == mn:
        k_max = int(math.floor(0.5 * (float(m) - (c - tol_c) / mx)))
        return _binom_one_sided_tail_py(m, k_max), True
    if m <= exact_m:
        return _exact_one_sided_halfspace_py(r_desc, c, tol_c), True
    if mx - mn <= 1e-11 * mx:
        # Conservatively widen tolerance by worst-case lattice perturbation m * (mx - mn)
        tol_lat = tol_c + float(m) * (mx - mn)
        k_max = int(math.floor(0.5 * (float(m) - (c - tol_lat) / mx)))
        return _binom_one_sided_tail_py(m, k_max), True
    rest = r_sum - mx
    # Always peel strictly dominant atoms; peel near-dominant atoms up to max_depth
    if mx >= rest or (depth < max_depth and mx >= peel_ratio * rest):
        rem = r_desc[1:]
        next_depth = depth if mx >= rest else (depth + 1)
        cp_hi, cp_lo = _dd_add_py(c_hi, c_lo, -mx)
        cm_hi, cm_lo = _dd_add_py(c_hi, c_lo, mx)
        p_plus, cv_p = _spa_one_sided_near_dom_py(
            rem, cp_hi, cp_lo, tol_c, tol=tol, max_iter=max_iter,
            depth=next_depth, max_depth=max_depth, exact_m=exact_m, peel_ratio=peel_ratio,
        )
        p_minus, cv_m = _spa_one_sided_near_dom_py(
            rem, cm_hi, cm_lo, tol_c, tol=tol, max_iter=max_iter,
            depth=next_depth, max_depth=max_depth, exact_m=exact_m, peel_ratio=peel_ratio,
        )
        return 0.5 * (p_plus + p_minus), (cv_p and cv_m)
    if abs(c) <= tol_c:
        # Preserve discrete point-mass P(S = 0) / 2 when leading atom(s) sit atop an equal lattice
        tail_idx = min(m - 1, max(1, max_depth - depth))
        if depth < max_depth and m >= 2 and (float(r_desc[tail_idx]) - mn <= 1e-11 * mn):
            rem = r_desc[1:]
            cp_hi, cp_lo = _dd_add_py(c_hi, c_lo, -mx)
            cm_hi, cm_lo = _dd_add_py(c_hi, c_lo, mx)
            p_plus, cv_p = _spa_one_sided_near_dom_py(
                rem, cp_hi, cp_lo, tol_c, tol=tol, max_iter=max_iter,
                depth=depth + 1, max_depth=max_depth, exact_m=exact_m, peel_ratio=peel_ratio,
            )
            p_minus, cv_m = _spa_one_sided_near_dom_py(
                rem, cm_hi, cm_lo, tol_c, tol=tol, max_iter=max_iter,
                depth=depth + 1, max_depth=max_depth, exact_m=exact_m, peel_ratio=peel_ratio,
            )
            return 0.5 * (p_plus + p_minus), (cv_p and cv_m)
        return 0.5, True
    tau = abs(c)
    gap = r_sum - tau
    if gap <= tol_c:
        p_one_pos = math.ldexp(1.0, -m) if m <= 1074 else 0.0
        conv = True
    else:
        k2 = float(np.sum(r_desc * r_desc))
        k4p = float(np.sum((r_desc * r_desc) ** 2))
        pf_m = math.ldexp(1.0, 1 - m) if m <= 1075 else 0.0
        p2, _, _, _, conv = _spa_interior_solve_py(
            r_desc, tau, r_sum, gap, mx, k2, k4p, 0, pf_m, pf_m, tol=tol, max_iter=max_iter
        )
        p_one_pos = 0.5 * p2
    if c > 0.0:
        return min(1.0, max(math.ldexp(1.0, -m) if m <= 1074 else 0.0, p_one_pos)), conv
    return min(1.0, max(0.5, 1.0 - p_one_pos)), conv


def _apply_near_dominant_spa_refinement(
    s_soa: np.ndarray,
    res: dict[str, np.ndarray],
    *,
    tol: float,
    max_iter: int,
) -> None:
    """Apply exact tightened near-dominance peeling (0.5 * rest_l1 <= max_u < rest_l1) in place."""
    P, G = s_soa.shape
    if G == 0 or P < 2:
        return
    p_spa = res["p_spa"]
    sat = res["saturated"]
    conv = res["converged"]
    cand = (~sat) & np.isfinite(p_spa) & np.all(np.isfinite(s_soa), axis=0)
    if not np.any(cand):
        return
    c_idx = np.flatnonzero(cand)
    S_c = s_soa[:, c_idx]
    mx_raw = np.max(np.abs(S_c), axis=0)
    nz = mx_raw > 0.0
    if not np.any(nz):
        return
    c_idx = c_idx[nz]
    S_c = S_c[:, nz]
    mx_raw = mx_raw[nz]
    _, exps = np.frexp(mx_raw)
    U_abs = np.abs(np.ldexp(S_c, -exps[None, :]))
    max_u = np.max(U_abs, axis=0)
    rest_u = np.sum(U_abs, axis=0) - max_u
    near_local = (max_u >= 0.5 * rest_u) & (max_u < rest_u)
    # Also catch multimodal 2- or 3-atom L2 dominance (e.g. [5, 5, 0.5*14] or [6, 5, 4, 0.3*17])
    if P >= 6:
        p_eff_c = np.count_nonzero(U_abs, axis=0)
        U2 = U_abs * U_abs
        s2_tot = np.sum(U2, axis=0)
        top3 = np.partition(U2, P - 3, axis=0)[-3:, :]
        top3_share = np.sum(top3, axis=0) / np.maximum(s2_tot, 1e-300)
        near_local = near_local | ((p_eff_c >= 6) & (max_u < rest_u) & (top3_share >= 0.92))
    if not np.any(near_local):
        return

    for loc_i in np.flatnonzero(near_local):
        g = int(c_idx[loc_i])
        col = s_soa[:, g]
        n_pos = int(np.sum(col > 0.0))
        n_neg = int(np.sum(col < 0.0))
        p_eff = n_pos + n_neg
        if p_eff < 2 or n_pos == 0 or n_neg == 0:
            continue
        sexp = int(exps[loc_i])
        u_col = np.ldexp(col, -sexp)
        u_nz = u_col[u_col != 0.0]
        # Sort descending by magnitude so cancelling large opposite pairs cancel first
        order = np.argsort(np.abs(u_nz))[::-1]
        u_desc = u_nz[order]
        r_desc = np.abs(u_desc)
        mx_g = float(r_desc[0])
        mn_g = float(r_desc[-1])
        # Equal-magnitude lattice is already handled exactly by exact binomial tail
        if mx_g - mn_g <= 1e-11 * mx_g:
            continue
        # Neumaier compensated sum on descending-magnitude scores
        d_sum = 0.0
        d_comp = 0.0
        for uv in u_desc:
            fuv = float(uv)
            tmp = d_sum + fuv
            d_comp += (d_sum - tmp) + fuv if abs(d_sum) >= abs(fuv) else (fuv - tmp) + d_sum
            d_sum = tmp
        tau_hi, tau_lo = _two_sum_py(d_sum, d_comp)
        if tau_hi < 0.0 or (tau_hi == 0.0 and tau_lo < 0.0):
            tau_hi, tau_lo = -tau_hi, -tau_lo
        tau = tau_hi + tau_lo
        if tau == 0.0:
            p_spa[g] = 1.0
            conv[g] = True
            continue
        pf = math.ldexp(1.0, 1 - p_eff) if p_eff <= 1075 else 0.0
        tol_c = 1e-12 * float(np.sum(r_desc))
        a0 = float(r_desc[0])
        rem = r_desc[1:]
        c1_hi, c1_lo = _dd_add_py(tau_hi, tau_lo, -a0)
        c2_hi, c2_lo = _dd_add_py(tau_hi, tau_lo, a0)
        p1, cv1 = _spa_one_sided_near_dom_py(rem, c1_hi, c1_lo, tol_c, tol=tol, max_iter=max_iter)
        p2, cv2 = _spa_one_sided_near_dom_py(rem, c2_hi, c2_lo, tol_c, tol=tol, max_iter=max_iter)
        p_spa[g] = min(1.0, max(pf, p1 + p2))
        conv[g] = bool(cv1 and cv2)


def _spa_signflip_python(
    s_soa: np.ndarray,
    *,
    tol: float,
    max_iter: int,
    boundary_tol: float,
) -> dict[str, np.ndarray]:
    _ = boundary_tol  # Retained for API compatibility; endpoint saturation requires exact sign concordance
    P, G = s_soa.shape
    t_obs = np.full(G, np.nan, dtype=np.float64)
    p_spa = np.full(G, np.nan, dtype=np.float64)
    zeta_hat = np.full(G, np.nan, dtype=np.float64)
    w_arr = np.full(G, np.nan, dtype=np.float64)
    u_arr = np.full(G, np.nan, dtype=np.float64)
    saturated = np.zeros(G, dtype=np.bool_)
    converged = np.zeros(G, dtype=np.bool_)
    p_floor = np.full(G, np.nan, dtype=np.float64)

    for g in range(G):
        col = s_soa[:, g]
        if not np.all(np.isfinite(col)):
            continue
        abs_col = np.abs(col)
        idx_max = int(np.argmax(abs_col)) if P > 0 else 0
        max_abs = float(abs_col[idx_max]) if P > 0 else 0.0
        if max_abs == 0.0:
            t_obs[g] = 0.0
            p_spa[g] = 1.0
            zeta_hat[g] = 0.0
            w_arr[g] = 0.0
            u_arr[g] = 0.0
            converged[g] = True
            p_floor[g] = 1.0
            continue
        n_pos = int(np.sum(col > 0.0))
        n_neg = int(np.sum(col < 0.0))
        p_eff = n_pos + n_neg
        max_u, scale_exp = math.frexp(max_abs)
        u_col = np.ldexp(col, -scale_exp)
        s_pos = float(np.sum(u_col[u_col > 0.0]))
        s_neg = float(np.sum(-u_col[u_col < 0.0]))
        # Neumaier compensated sum prevents cancellation of small terms against large opposite pairs
        diff_sum = 0.0
        diff_comp = 0.0
        for uv in u_col:
            fuv = float(uv)
            tmp = diff_sum + fuv
            diff_comp += (diff_sum - tmp) + fuv if abs(diff_sum) >= abs(fuv) else (fuv - tmp) + diff_sum
            diff_sum = tmp
        diff_u = diff_sum + diff_comp
        t_obs[g] = _safe_ldexp_py(diff_u, scale_exp)
        tau = abs(diff_u)
        m_max = s_pos + s_neg
        gap = 2.0 * min(s_pos, s_neg)
        x = np.abs(u_col)
        x = x[x > 0.0]
        min_u = float(np.min(x))
        pf = math.ldexp(1.0, 1 - p_eff) if p_eff <= 1075 else 0.0
        n_maj = n_pos if diff_u >= 0.0 else n_neg
        p_bdry = math.ldexp(1.0, 1 - n_maj) if n_maj <= 1075 else 0.0
        p_floor[g] = pf

        # Exact zero observed statistic
        if tau == 0.0:
            p_spa[g] = 1.0
            zeta_hat[g] = 0.0
            w_arr[g] = 0.0
            u_arr[g] = 0.0
            converged[g] = True
            continue

        # True all-concordant endpoint saturation ONLY when zero discordant active scores exist
        if p_eff <= 1 or n_pos == 0 or n_neg == 0:
            p_spa[g] = min(1.0, max(0.0, pf))
            zeta_hat[g] = math.inf
            w_arr[g] = math.sqrt(2.0 * float(p_eff) * _LN2)
            u_arr[g] = 0.0
            saturated[g] = True
            converged[g] = True
            continue

        # Cancellation-free remaining L1 norm excluding the single dominant donor idx_max
        rest_l1_u = 0.0
        for d_i in range(P):
            if d_i != idx_max:
                rest_l1_u += abs(float(u_col[d_i]))

        # Reverse-triangle dominance guard & exact peeling when max_i |s_i| >= sum_{j != argmax} |s_j|
        if max_u >= rest_l1_u:
            sgn_dom = 1.0 if float(col[idx_max]) > 0.0 else -1.0
            n_dom_agree = (n_pos - 1) if sgn_dom > 0.0 else (n_neg - 1)
            if n_dom_agree == 0:
                # Orbit minimum (e.g. [100, -1, -1, -1] or [1, -1e-13, ..., -1e-13]) -> exact p = 1.0
                p_spa[g] = 1.0
                zeta_hat[g] = 0.0
                w_arr[g] = 0.0
                u_arr[g] = 0.0
                saturated[g] = True
                converged[g] = True
                continue
            rem_signed = [
                sgn_dom * float(col[d_i])
                for d_i in range(P)
                if d_i != idx_max and float(col[d_i]) != 0.0
            ]
            p_dom, conv_dom = _spa_peel_dominant_py(rem_signed, tol=tol, max_iter=max_iter)
            p_spa[g] = min(1.0, max(pf, p_dom))
            zeta_hat[g] = 0.0
            w_arr[g] = 0.0
            u_arr[g] = 0.0
            saturated[g] = False
            converged[g] = conv_dom
            continue

        # Exact equal-magnitude active score lattice -> exact two-sided inclusive binomial tail
        if max_u - min_u <= 1e-11 * max_u:
            k_obs = min(n_pos, n_neg)
            p_lat = _binom_two_sided_tail_py(p_eff, k_obs)
            z_lat = (0.5 / max_u) * math.log(float(p_eff - k_obs) / float(k_obs))
            r_lat = (
                float(p_eff - k_obs) * math.log(2.0 * float(p_eff - k_obs) / float(p_eff))
                + float(k_obs) * math.log(2.0 * float(k_obs) / float(p_eff))
            )
            w_lat = math.sqrt(max(0.0, 2.0 * r_lat))
            u_lat = (z_lat * max_u) * 2.0 * math.sqrt(float(k_obs * (p_eff - k_obs)) / float(p_eff))
            p_spa[g] = min(1.0, max(pf, p_lat))
            zeta_hat[g] = _safe_ldexp_py(z_lat, -scale_exp)
            w_arr[g] = w_lat
            u_arr[g] = u_lat
            saturated[g] = False
            converged[g] = True
            continue

        kappa2 = float(np.sum(x * x))
        kappa4_pos = float(np.sum((x * x) ** 2))
        p_val, z_val, w_val, u_val, conv = _spa_interior_solve_py(
            x,
            tau,
            m_max,
            gap,
            max_u,
            kappa2,
            kappa4_pos,
            scale_exp,
            pf,
            p_bdry,
            tol=tol,
            max_iter=max_iter,
        )
        p_spa[g] = p_val
        zeta_hat[g] = z_val
        w_arr[g] = w_val
        u_arr[g] = u_val
        converged[g] = conv

    return {
        "t_obs": t_obs,
        "p_spa": p_spa,
        "zeta_hat": zeta_hat,
        "w": w_arr,
        "u": u_arr,
        "saturated": saturated,
        "converged": converged,
        "p_floor": p_floor,
    }


def _inv_mills_scalar_py(u: float) -> tuple[float, float]:
    if u > 0.0:
        sf = 0.5 * math.erfc(u * _INV_SQRT2)
        lc = math.log1p(-sf)
        im = 0.0 if u > 38.0 else (_INV_SQRT_2PI * math.exp(-0.5 * u * u)) / (1.0 - sf)
        return lc, im
    if u > -8.0:
        cdf = 0.5 * math.erfc(-u * _INV_SQRT2)
        lc = math.log(cdf)
        im = (_INV_SQRT_2PI * math.exp(-0.5 * u * u)) / cdf
        return lc, im
    t = -u
    if t > 1e150:
        return -math.inf, t
    cf = 0.0
    for k in range(40, 0, -1):
        cf = float(k) / (t + cf)
    im = t + cf
    lc = -0.5 * t * t - _HALF_LOG_2PI - math.log(im)
    return lc, im


def _gh16_mnar_eval_python(
    mu: np.ndarray,
    sigma: np.ndarray,
    alpha_s: np.ndarray,
    beta_s: np.ndarray,
    *,
    link: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = mu.size
    out_ll = np.full(n, np.nan, dtype=np.float64)
    out_dmu = np.full(n, np.nan, dtype=np.float64)
    out_dls = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        m_i = float(mu[i])
        s_i = float(sigma[i])
        a_i = float(alpha_s[i])
        b_i = float(beta_s[i])
        if not (math.isfinite(m_i) and math.isfinite(s_i) and math.isfinite(a_i) and math.isfinite(b_i)) or s_i < 0.0:
            continue
        if s_i == 0.0 or b_i == 0.0:
            z = a_i if b_i == 0.0 else (a_i + b_i * m_i)
            if link == 0:
                lm, im = _inv_mills_scalar_py(-z)
                dlm = -im
            else:
                if z <= 0.0:
                    ez = math.exp(z)
                    lm = -math.log1p(ez)
                    dlm = -ez / (1.0 + ez)
                else:
                    emz = math.exp(-z)
                    lm = -z - math.log1p(emz)
                    dlm = -1.0 / (1.0 + emz)
            out_ll[i] = lm
            out_dmu[i] = 0.0 if b_i == 0.0 else dlm * b_i
            out_dls[i] = 0.0
            continue

        z0 = a_i + b_i * m_i
        s2 = _SQRT2 * s_i
        slope = b_i * s2
        ell = np.empty(16, dtype=np.float64)
        dlog_dz = np.empty(16, dtype=np.float64)
        for k in range(16):
            z_k = z0 + slope * float(_GH16_X[k])
            if link == 0:
                lm, im = _inv_mills_scalar_py(-z_k)
                dlm = -im
            else:
                if z_k <= 0.0:
                    ez = math.exp(z_k)
                    lm = -math.log1p(ez)
                    dlm = -ez / (1.0 + ez)
                else:
                    emz = math.exp(-z_k)
                    lm = -z_k - math.log1p(emz)
                    dlm = -1.0 / (1.0 + emz)
            ell[k] = float(_GH16_LOG_W[k]) + lm
            dlog_dz[k] = dlm
        m_ell = float(np.max(ell))
        if not math.isfinite(m_ell):
            out_ll[i] = m_ell
            k_dom = 0 if slope >= 0.0 else 15
            out_dmu[i] = float(dlog_dz[k_dom]) * b_i
            out_dls[i] = float(dlog_dz[k_dom]) * slope * float(_GH16_X[k_dom])
            continue
        w_post = np.exp(ell - m_ell)
        sum_exp = float(np.sum(w_post))
        pi = w_post / sum_exp
        out_ll[i] = m_ell + math.log(sum_exp)
        out_dmu[i] = float(np.sum(pi * dlog_dz * b_i))
        out_dls[i] = float(np.sum(pi * dlog_dz * (slope * _GH16_X)))

    return out_ll, out_dmu, out_dls


# ---------------------------------------------------------------------------
# Public API Functions
# ---------------------------------------------------------------------------


def exact_signflip_cr2(
    scores_or_evidence: DonorEvidence | np.ndarray | Sequence[Any],
    *,
    max_flips: int = 131072,
    seed: int = 0,
    tol_rel: float = 1e-12,
    n_threads: int = 0,
    backend: str = "auto",
    scores_layout: str = "soa",
    isa_mode: int = -1,
) -> dict[str, np.ndarray]:
    """Exact Gray-code sign-flip randomization test (with SIMD MC fallback).

    For ``P <= 18`` and ``2^(P-1) <= max_flips``, enumerates all ``M = 2^(P-1)``
    half-space sign vectors (fixing donor 0 to ``+1`` by two-sided symmetry) via
    cache-resident two-level Gray code. Because the identity sign vector
    ``(+1, ..., +1)`` is included in the ``M`` enumerated configurations and
    satisfies ``|T_obs| >= |T_obs| - tol``, the conservative exact p-value is:

        p_exact = (b_strict + b_tie) / 2^(P-1) = (b_other + 1) / 2^(P-1)

    with exact minimum floor ``2^(1 - P_eff)``, and the Lancaster exact mid-p is:

        p_mid = (b_strict + 0.5 * b_tie) / 2^(P-1).

    For ``P > 18`` or ``2^(P-1) > max_flips``, runs deterministic ``xoshiro256++``
    Monte Carlo with ``B = max_flips`` draws and Phipson-Smyth correction:

        p_exact = (b_strict + b_tie + 1) / (B + 1).

    Parameters
    ----------
    scores_or_evidence : DonorEvidence or ndarray
        Donor scores in SoA ``(P, G)`` layout (or ``(P,)`` for a single feature,
        or ``(G, P)`` when ``scores_layout='aos'``).
    max_flips : int, default 131072
        Maximum flips before switching from exact Gray-code enumeration to MC.
    seed : int, default 0
        Deterministic unsigned 64-bit seed for Monte Carlo mode.
    tol_rel : float, default 1e-12
        Scale-invariant tie tolerance relative to ``max(1, |T_obs| / max_d |s_d|)``.
    n_threads : int, default 0
        OpenMP thread count (0 uses all available hardware threads).
    backend : {"auto", "native", "python"}, default "auto"
        Execution backend.
    scores_layout : {"soa", "aos"}, default "soa"
        Memory layout when passing a raw 2D ndarray.
    isa_mode : int, default -1
        Native ISA selector for benchmarking/parity (``-1=auto, 0=scalar, 1=avx2, 2=avx512``).

    Returns
    -------
    dict of ndarray
        Keys: ``t_obs``, ``p_exact``, ``p_mid``, ``b_strict``, ``b_tie``,
        ``n_total``, ``is_exact``, ``p_floor``.
    """
    _validate_fit_params(n_threads=n_threads)
    max_flips_i = _validate_positive_int("max_flips", max_flips)
    seed_i = _validate_seed(seed)
    backend = _validate_backend(backend)
    tol_f = float(tol_rel)
    if not math.isfinite(tol_f) or tol_f < 0.0:
        raise ValueError(f"tol_rel must be finite and >= 0, got {tol_rel!r}.")

    s_soa, is_1d = _extract_scores_soa(scores_or_evidence, scores_layout=scores_layout)
    P, G = s_soa.shape

    use_native = backend == "native" or (backend == "auto" and has_exact_native())
    if use_native:
        lib = _load_exact_lib("native")
        if lib is None:
            raise RuntimeError("libquickmaffs_exact shared library is not available.")
        out_t_obs = np.empty(G, dtype=np.float64)
        out_p_exact = np.empty(G, dtype=np.float64)
        out_p_mid = np.empty(G, dtype=np.float64)
        out_b_strict = np.empty(G, dtype=np.uint64)
        out_b_tie = np.empty(G, dtype=np.uint64)
        out_n_total = np.empty(G, dtype=np.uint64)
        out_is_exact = np.empty(G, dtype=np.uint8)
        if G > 0:
            c_f64_p = ctypes.POINTER(ctypes.c_double)
            c_u64_p = ctypes.POINTER(ctypes.c_uint64)
            c_u8_p = ctypes.POINTER(ctypes.c_uint8)
            rc = lib.quickmaffs_exact_signflip_f64_isa(
                s_soa.ctypes.data_as(c_f64_p),
                int(P),
                int(G),
                int(max_flips_i),
                int(seed_i),
                tol_f,
                int(n_threads),
                int(isa_mode),
                out_t_obs.ctypes.data_as(c_f64_p),
                out_p_exact.ctypes.data_as(c_f64_p),
                out_p_mid.ctypes.data_as(c_f64_p),
                out_b_strict.ctypes.data_as(c_u64_p),
                out_b_tie.ctypes.data_as(c_u64_p),
                out_n_total.ctypes.data_as(c_u64_p),
                out_is_exact.ctypes.data_as(c_u8_p),
            )
            if rc != 0:
                raise RuntimeError(f"quickmaffs_exact_signflip_f64_isa failed with status {rc}.")
        is_exact_bool = out_is_exact.astype(np.bool_)
        res = {
            "t_obs": out_t_obs,
            "p_exact": out_p_exact,
            "p_mid": out_p_mid,
            "b_strict": out_b_strict,
            "b_tie": out_b_tie,
            "n_total": out_n_total,
            "is_exact": is_exact_bool,
            "p_floor": _p_floor_from_scores(s_soa, is_exact_bool, out_n_total, out_p_exact),
        }
    else:
        res = _exact_signflip_python(
            s_soa, max_flips=max_flips_i, seed=seed_i, tol_rel=tol_f
        )

    skew, skew_warn = _compute_score_skewness(s_soa)
    res["score_skewness"] = skew
    res["skew_warning"] = skew_warn
    return _maybe_squeeze_dict(res, is_1d)


def exact_perm_2arm_cr2(
    scores_or_evidence: DonorEvidence | np.ndarray | Sequence[Any],
    arm_labels: Sequence[Any] | np.ndarray | None = None,
    *,
    max_perms: int = 131072,
    seed: int = 0,
    tol_rel: float = 1e-12,
    n_threads: int = 0,
    backend: str = "auto",
    scores_layout: str = "soa",
    isa_mode: int = -1,
    studentized: bool | str = "auto",
) -> dict[str, np.ndarray]:
    """Exact two-arm combinatorial permutation test (revolving-door + Fisher-Yates MC).

    Tests exchangeability of donor/sample scores across two arms of sizes ``(n0, n1)``
    using minimal-change revolving-door combination enumeration when
    ``binom(N, n1) <= max_perms`` (halving work for balanced ``n0 == n1`` designs
    by complement symmetry) and deterministic partial Fisher-Yates MC otherwise.

    When ``studentized=True`` (or ``studentized="auto"`` on any unequal-arm
    design with ``n1 != n0`` and ``min(n0, n1) >= 3``),
    uses Chung & Romano (2013) Welch-Satterthwaite studentized permutation so
    Behrens-Fisher arm heteroskedasticity remains calibrated while preserving exact
    finite-sample validity under homoskedastic exchangeability.

    Parameters
    ----------
    scores_or_evidence : DonorEvidence or ndarray
        Sample/donor scores in SoA ``(N, G)`` layout (or ``(N,)``, or ``(G, N)``
        when ``scores_layout='aos'``).
    arm_labels : sequence or ndarray of length ``N``, optional
        Binary arm assignment (required unless provided on ``DonorEvidence.arm_labels``).
    max_perms : int, default 131072
        Threshold on ``binom(N, n1)`` for exact enumeration; also MC draw count ``B``.
    seed : int, default 0
        Deterministic unsigned 64-bit seed for Monte Carlo mode.
    tol_rel : float, default 1e-12
        Scale- and shift-invariant relative tie tolerance.
    n_threads : int, default 0
        OpenMP thread count (0 uses all available hardware threads).
    backend : {"auto", "native", "python"}, default "auto"
        Execution backend.
    scores_layout : {"soa", "aos"}, default "soa"
        Memory layout when passing a raw 2D ndarray.
    isa_mode : int, default -1
        Native ISA selector (``-1=auto, 0=scalar, 1=avx2, 2=avx512``).
    studentized : bool or "auto", default "auto"
        ``True`` forces Welch-Satterthwaite studentized permutation (requires
        ``min(n0, n1) >= 2``); ``False`` forces classic unstudentized difference-in-means
        permutation; ``"auto"`` activates studentized permutation strictly by design
        imbalance (``n1 != n0`` and ``min(n0, n1) >= 3``), preserving permutation
        invariance and exact unstudentized parity on balanced (``n1 == n0``) designs.

    Returns
    -------
    dict of ndarray
        Keys: ``diff_obs``, ``t_obs``, ``p_exact``, ``p_mid``, ``b_strict``,
        ``b_tie``, ``n_total``, ``is_exact``, ``p_floor``, ``studentized``.
    """
    _validate_fit_params(n_threads=n_threads)
    max_perms_i = _validate_positive_int("max_perms", max_perms)
    seed_i = _validate_seed(seed)
    backend = _validate_backend(backend)
    tol_f = float(tol_rel)
    if not math.isfinite(tol_f) or tol_f < 0.0:
        raise ValueError(f"tol_rel must be finite and >= 0, got {tol_rel!r}.")
    if isinstance(studentized, (bool, np.bool_)):
        stud_mode: bool | str = bool(studentized)
    elif studentized == "auto":
        stud_mode = "auto"
    else:
        raise ValueError(f"studentized must be True, False, or 'auto', got {studentized!r}.")

    s_soa, is_1d = _extract_scores_soa(scores_or_evidence, scores_layout=scores_layout)
    N, G = s_soa.shape
    if N < 2:
        raise ValueError(f"Two-arm permutation test requires N >= 2, got N={N}.")

    if arm_labels is None:
        if isinstance(scores_or_evidence, DonorEvidence) and scores_or_evidence.arm_labels is not None:
            mask = scores_or_evidence.arm_labels
        else:
            raise ValueError("arm_labels must be provided for exact_perm_2arm_cr2.")
    else:
        mask = _normalize_arm_mask(arm_labels, N)

    n1 = int(np.sum(mask))
    n0 = N - n1
    balanced = n0 == n1
    min_arm = min(n0, n1)
    max_arm = max(n0, n1)
    if stud_mode is True:
        if min_arm < 2:
            raise ValueError(
                f"studentized=True requires at least 2 observations per arm (min(n0, n1) >= 2); "
                f"got n0={n0}, n1={n1}."
            )
        use_studentized = True
    elif stud_mode == "auto":
        use_studentized = (n1 != n0) and (min_arm >= 3)
    else:
        use_studentized = False

    if use_studentized:
        res = _exact_perm_2arm_studentized_python(
            s_soa, mask, max_perms=max_perms_i, seed=seed_i, tol_rel=tol_f
        )
        return _maybe_squeeze_dict(res, is_1d)

    use_native = backend == "native" or (backend == "auto" and has_exact_native())
    if use_native:
        lib = _load_exact_lib("native")
        if lib is None:
            raise RuntimeError("libquickmaffs_exact shared library is not available.")
        out_diff = np.empty(G, dtype=np.float64)
        out_t_obs = np.empty(G, dtype=np.float64)
        out_p_exact = np.empty(G, dtype=np.float64)
        out_p_mid = np.empty(G, dtype=np.float64)
        out_b_strict = np.empty(G, dtype=np.uint64)
        out_b_tie = np.empty(G, dtype=np.uint64)
        out_n_total = np.empty(G, dtype=np.uint64)
        out_is_exact = np.empty(G, dtype=np.uint8)
        if G > 0:
            c_f64_p = ctypes.POINTER(ctypes.c_double)
            c_u64_p = ctypes.POINTER(ctypes.c_uint64)
            c_u8_p = ctypes.POINTER(ctypes.c_uint8)
            rc = lib.quickmaffs_exact_perm_2arm_f64_isa(
                s_soa.ctypes.data_as(c_f64_p),
                mask.ctypes.data_as(c_u8_p),
                int(N),
                int(G),
                int(max_perms_i),
                int(seed_i),
                tol_f,
                int(n_threads),
                int(isa_mode),
                out_diff.ctypes.data_as(c_f64_p),
                out_t_obs.ctypes.data_as(c_f64_p),
                out_p_exact.ctypes.data_as(c_f64_p),
                out_p_mid.ctypes.data_as(c_f64_p),
                out_b_strict.ctypes.data_as(c_u64_p),
                out_b_tie.ctypes.data_as(c_u64_p),
                out_n_total.ctypes.data_as(c_u64_p),
                out_is_exact.ctypes.data_as(c_u8_p),
            )
            if rc != 0:
                raise RuntimeError(f"quickmaffs_exact_perm_2arm_f64_isa failed with status {rc}.")
        is_exact_bool = out_is_exact.astype(np.bool_)
        valid = ~np.isnan(out_p_exact)
        # Compute floor strictly from reported out_n_total (avoids huge math.comb float overflow in MC mode!)
        denom_exact = np.where(out_n_total > 0, out_n_total.astype(np.float64), 1.0)
        floor_exact = (2.0 / denom_exact) if balanced else (1.0 / denom_exact)
        floor_mc = 1.0 / (float(max_perms_i) + 1.0)
        p_floor = np.where(valid, np.where(is_exact_bool, floor_exact, floor_mc), np.nan)
        res = {
            "diff_obs": out_diff,
            "t_obs": out_t_obs,
            "p_exact": out_p_exact,
            "p_mid": out_p_mid,
            "b_strict": out_b_strict,
            "b_tie": out_b_tie,
            "n_total": out_n_total,
            "is_exact": is_exact_bool,
            "p_floor": p_floor,
            "studentized": np.zeros(G, dtype=np.bool_),
        }
    else:
        res = _exact_perm_2arm_python(
            s_soa, mask, max_perms=max_perms_i, seed=seed_i, tol_rel=tol_f
        )

    return _maybe_squeeze_dict(res, is_1d)


def spa_signflip_cr2(
    scores_or_evidence: DonorEvidence | np.ndarray | Sequence[Any],
    *,
    tol: float = 1e-13,
    max_iter: int = 100,
    boundary_tol: float = 1e-11,
    n_threads: int = 0,
    backend: str = "auto",
    scores_layout: str = "soa",
) -> dict[str, np.ndarray]:
    """Exact Cumulant-Generating Saddlepoint Approximation (SPA-CR2) for symmetric donor scores.

    Solves ``K'(zeta_hat) = |T_obs|`` for ``K(zeta) = sum_d log cosh(zeta * s_d)``
    via safeguarded Newton-Raphson with bisection fallback and evaluates the
    two-sided Lugannani-Rice tail probability clamped to ``[2^(1 - P_eff), 1.0]``.

    Parameters
    ----------
    scores_or_evidence : DonorEvidence or ndarray
        Donor scores in SoA ``(P, G)`` layout (or ``(P,)`` or ``(G, P)`` with ``scores_layout='aos'``).
    tol : float, default 1e-13
        Saddlepoint root convergence tolerance.
    max_iter : int, default 100
        Maximum safeguarded Newton/bisection iterations.
    boundary_tol : float, default 1e-11
        Relative boundary saturation threshold: if ``|T_obs| >= (1 - boundary_tol) * sum |s_d|``,
        returns exact ``p_spa = 2^(1 - P_eff)`` with ``saturated=True``.
    n_threads : int, default 0
        OpenMP thread count.
    backend : {"auto", "native", "python"}, default "auto"
        Execution backend.
    scores_layout : {"soa", "aos"}, default "soa"
        Memory layout when passing a raw 2D ndarray.

    Returns
    -------
    dict of ndarray
        Keys: ``t_obs``, ``p_spa``, ``zeta_hat``, ``w``, ``u``, ``saturated``,
        ``converged``, ``p_floor``.
    """
    _validate_fit_params(n_threads=n_threads)
    max_iter_i = _validate_positive_int("max_iter", max_iter)
    backend = _validate_backend(backend)
    tol_f = float(tol)
    bdry_f = float(boundary_tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}.")
    if not math.isfinite(bdry_f) or not (0.0 < bdry_f < 1.0):
        raise ValueError(f"boundary_tol must be strictly in (0, 1), got {boundary_tol!r}.")

    s_soa, is_1d = _extract_scores_soa(scores_or_evidence, scores_layout=scores_layout)
    P, G = s_soa.shape

    use_native = backend == "native" or (backend == "auto" and has_exact_native())
    if use_native:
        lib = _load_exact_lib("native")
        if lib is None:
            raise RuntimeError("libquickmaffs_exact shared library is not available.")
        out_t_obs = np.empty(G, dtype=np.float64)
        out_p_spa = np.empty(G, dtype=np.float64)
        out_zeta = np.empty(G, dtype=np.float64)
        out_w = np.empty(G, dtype=np.float64)
        out_u = np.empty(G, dtype=np.float64)
        out_sat = np.empty(G, dtype=np.uint8)
        out_conv = np.empty(G, dtype=np.uint8)
        if G > 0:
            c_f64_p = ctypes.POINTER(ctypes.c_double)
            c_u8_p = ctypes.POINTER(ctypes.c_uint8)
            rc = lib.quickmaffs_spa_signflip_f64(
                s_soa.ctypes.data_as(c_f64_p),
                int(P),
                int(G),
                tol_f,
                int(max_iter_i),
                bdry_f,
                int(n_threads),
                out_t_obs.ctypes.data_as(c_f64_p),
                out_p_spa.ctypes.data_as(c_f64_p),
                out_zeta.ctypes.data_as(c_f64_p),
                out_w.ctypes.data_as(c_f64_p),
                out_u.ctypes.data_as(c_f64_p),
                out_sat.ctypes.data_as(c_u8_p),
                out_conv.ctypes.data_as(c_u8_p),
            )
            if rc != 0:
                raise RuntimeError(f"quickmaffs_spa_signflip_f64 failed with status {rc}.")
        p_floor = _p_floor_from_scores(s_soa, np.ones(G, dtype=np.bool_), np.ones(G, dtype=np.uint64), out_p_spa)
        res = {
            "t_obs": out_t_obs,
            "p_spa": out_p_spa,
            "zeta_hat": out_zeta,
            "w": out_w,
            "u": out_u,
            "saturated": out_sat.astype(np.bool_),
            "converged": out_conv.astype(np.bool_),
            "p_floor": p_floor,
        }
    else:
        res = _spa_signflip_python(
            s_soa, tol=tol_f, max_iter=max_iter_i, boundary_tol=bdry_f
        )

    _apply_near_dominant_spa_refinement(s_soa, res, tol=tol_f, max_iter=max_iter_i)
    skew, skew_warn = _compute_score_skewness(s_soa)
    res["score_skewness"] = skew
    res["skew_warning"] = skew_warn
    return _maybe_squeeze_dict(res, is_1d)


def leave_one_donor_out(
    scores_or_evidence: DonorEvidence | np.ndarray | Sequence[Any],
    *,
    method: str = "auto",
    arm_labels: Sequence[Any] | np.ndarray | None = None,
    max_flips: int = 131072,
    seed: int = 0,
    n_threads: int = 0,
    backend: str = "auto",
    scores_layout: str = "soa",
    studentized: bool | str = "auto",
) -> dict[str, np.ndarray]:
    """Compute exact leave-one-donor-out (jackknife) statistics, p-values, and influence.

    Parameters
    ----------
    scores_or_evidence : DonorEvidence or ndarray
        Donor scores in SoA ``(P, G)`` layout (or ``(P,)``).
    method : {"auto", "exact", "spa", "param"}, default "auto"
        Leave-one-out p-value engine. For sign-flip designs, ``"auto"`` uses
        exact Gray-code sign-flip when ``P - 1 <= 18`` and ``2^(P-2) <= max_flips``,
        else ``"spa"``. For two-arm designs (when ``arm_labels`` is set or
        ``design_type == "two_arm"``), ``"auto"`` uses exact permutation via
        ``exact_perm_2arm_cr2`` when ``C(P - 1, min(n0_sub, n1_sub)) <= max_flips``,
        and switches to analytical Welch-Satterthwaite / Student-t p-values when
        exact enumeration exceeds ``max_flips`` (pass ``method="exact"`` to force
        per-donor Monte Carlo permutations).
    arm_labels : sequence or ndarray of length ``P``, optional
        Binary arm labels for two-arm jackknife.
    max_flips : int, default 131072
        Maximum flips/permutations per jackknife split.
    seed : int, default 0
        Seed for Monte Carlo fallback.
    n_threads : int, default 0
        OpenMP thread count.
    backend : {"auto", "native", "python"}, default "auto"
        Execution backend.
    scores_layout : {"soa", "aos"}, default "soa"
        Memory layout when passing a raw 2D ndarray.

    Returns
    -------
    dict of ndarray
        Keys:
        - ``loo_t_sum``: shape ``(P, G)`` (or ``(P,)`` for 1D input)
        - ``loo_se``: shape ``(P, G)``
        - ``loo_stat``: shape ``(P, G)`` standardized leave-one-out score statistic
        - ``loo_p``: shape ``(P, G)`` leave-one-out two-sided p-value
        - ``influence_pct``: shape ``(P, G)`` signed percentage share of total score ``100 * s_d / T_obs``
        - ``loo_max_p``: shape ``(G,)`` (or scalar for 1D input) worst-case LOO p-value
        - ``max_abs_influence_pct``: shape ``(G,)`` maximum absolute donor share
        - ``sign_concordance``: shape ``(G,)`` fraction of nonzero donors matching ``sign(T_obs)``
    """
    if method not in ("auto", "exact", "spa", "param"):
        raise ValueError(f"method must be 'auto', 'exact', 'spa', or 'param', got {method!r}.")
    _validate_fit_params(n_threads=n_threads)
    max_flips_i = _validate_positive_int("max_flips", max_flips)
    seed_i = _validate_seed(seed)
    backend = _validate_backend(backend)
    if isinstance(studentized, (bool, np.bool_)):
        stud_mode: bool | str = bool(studentized)
    elif studentized == "auto":
        stud_mode = "auto"
    else:
        raise ValueError(f"studentized must be True, False, or 'auto', got {studentized!r}.")

    s_soa, is_1d = _extract_scores_soa(scores_or_evidence, scores_layout=scores_layout)
    P, G = s_soa.shape

    eff_arms: np.ndarray | None = None
    if arm_labels is not None:
        eff_arms = _normalize_arm_mask(arm_labels, P)
    elif isinstance(scores_or_evidence, DonorEvidence) and scores_or_evidence.design_type == "two_arm":
        eff_arms = scores_or_evidence.arm_labels

    loo_t_sum = np.full((P, G), np.nan, dtype=np.float64)
    loo_se = np.full((P, G), np.nan, dtype=np.float64)
    loo_stat = np.full((P, G), np.nan, dtype=np.float64)
    loo_p = np.full((P, G), np.nan, dtype=np.float64)
    influence_pct = np.full((P, G), np.nan, dtype=np.float64)

    valid_g = np.all(np.isfinite(s_soa), axis=0)

    # Influence percentages and sign concordance (power-of-two ldexp preserves exact integer zero sums!)
    sign_conc = np.full(G, np.nan, dtype=np.float64)
    for g in range(G):
        if not valid_g[g]:
            continue
        col = s_soa[:, g]
        mx_col = float(np.max(np.abs(col))) if P > 0 else 0.0
        if mx_col > 0.0:
            _, exp_col = math.frexp(mx_col)
            col_n = np.ldexp(col, -exp_col)
        else:
            col_n = np.zeros(P, dtype=np.float64)
        if eff_arms is not None:
            # Centered score contribution to two-arm difference
            c = col_n - float(np.mean(col_n))
            signed_contrib = np.where(eff_arms == 1, c, -c)
            tot = float(np.sum(signed_contrib))
            if abs(tot) > 0.0:
                influence_pct[:, g] = 100.0 * (signed_contrib / tot)
            else:
                l1_c = float(np.sum(np.abs(signed_contrib)))
                influence_pct[:, g] = 100.0 * (np.abs(signed_contrib) / l1_c) if l1_c > 0.0 else 0.0
            nz = signed_contrib != 0.0
            if np.any(nz) and tot != 0.0:
                sign_conc[g] = float(np.mean(np.sign(signed_contrib[nz]) == np.sign(tot)))
            else:
                sign_conc[g] = 0.0
        else:
            tot = float(np.sum(col_n))
            l1_n = float(np.sum(np.abs(col_n)))
            if abs(tot) > 0.0:
                influence_pct[:, g] = 100.0 * (col_n / tot)
            elif l1_n > 0.0:
                influence_pct[:, g] = 100.0 * (np.abs(col_n) / l1_n)
            else:
                influence_pct[:, g] = 0.0
            nz = col_n != 0.0
            if np.any(nz) and tot != 0.0:
                sign_conc[g] = float(np.mean(np.sign(col_n[nz]) == np.sign(tot)))
            else:
                sign_conc[g] = 0.0

    if P == 1:
        loo_t_sum[:, valid_g] = 0.0
        loo_se[:, valid_g] = 0.0
        loo_stat[:, valid_g] = 0.0
        loo_p[:, valid_g] = 1.0
    elif eff_arms is not None:
        # Two-arm leave-one-donor-out (per-arm centered deviation scaling prevents variance underflow!)
        for d in range(P):
            keep = np.ones(P, dtype=np.bool_)
            keep[d] = False
            sub_s = s_soa[keep, :]
            sub_arm = eff_arms[keep]
            n1_sub = int(np.sum(sub_arm))
            n0_sub = (P - 1) - n1_sub
            if n0_sub == 0 or n1_sub == 0:
                loo_t_sum[d, valid_g] = 0.0
                loo_se[d, valid_g] = 0.0
                loo_stat[d, valid_g] = 0.0
                loo_p[d, valid_g] = 1.0
                continue
            sub_valid = np.all(np.isfinite(sub_s), axis=0)
            sub_safe = np.where(sub_valid[None, :], sub_s, 0.0)
            s1_arm = sub_safe[sub_arm == 1, :]
            s0_arm = sub_safe[sub_arm == 0, :]
            # Power-of-two scaling per arm prevents underflow/overflow of both means and centered residuals
            sc1 = np.max(np.abs(s1_arm), axis=0)
            sc0 = np.max(np.abs(s0_arm), axis=0)
            sc_tot = np.maximum(sc1, sc0)
            _, exp_tot = np.frexp(np.where(sc_tot > 0.0, sc_tot, 1.0))
            exp_tot = np.where(sc_tot > 0.0, exp_tot, 0)
            _, exp1 = np.frexp(np.where(sc1 > 0.0, sc1, 1.0))
            exp1 = np.where(sc1 > 0.0, exp1, 0)
            _, exp0 = np.frexp(np.where(sc0 > 0.0, sc0, 1.0))
            exp0 = np.where(sc0 > 0.0, exp0, 0)
            u1_tot = np.ldexp(s1_arm, -exp_tot[None, :])
            u0_tot = np.ldexp(s0_arm, -exp_tot[None, :])
            diff_tot = np.mean(u1_tot, axis=0) - np.mean(u0_tot, axis=0)
            loo_t_sum[d, :] = np.where(sub_valid, np.ldexp(diff_tot, exp_tot), np.nan)
            if n0_sub >= 2 or n1_sub >= 2:
                u1_own = np.ldexp(s1_arm, -exp1[None, :])
                u0_own = np.ldexp(s0_arm, -exp0[None, :])
                dev1_raw = np.ldexp(u1_own - np.mean(u1_own, axis=0, keepdims=True), exp1[None, :])
                dev0_raw = np.ldexp(u0_own - np.mean(u0_own, axis=0, keepdims=True), exp0[None, :])
                dev_max = np.maximum(np.max(np.abs(dev1_raw), axis=0), np.max(np.abs(dev0_raw), axis=0))
                _, exp_dev = np.frexp(np.where(dev_max > 0.0, dev_max, 1.0))
                exp_dev = np.where(dev_max > 0.0, exp_dev, 0)
                d1_s = np.ldexp(dev1_raw, -exp_dev[None, :])
                d0_s = np.ldexp(dev0_raw, -exp_dev[None, :])
                df_p = float(n0_sub + n1_sub - 2)
                se_dev = np.sqrt(
                    np.maximum(0.0, ((np.sum(d1_s * d1_s, axis=0) + np.sum(d0_s * d0_s, axis=0)) / df_p) * (1.0 / n0_sub + 1.0 / n1_sub))
                )
                se_phys = np.ldexp(se_dev, exp_dev)
            else:
                se_dev = np.zeros(G, dtype=np.float64)
                exp_dev = np.zeros(G, dtype=np.int64)
                se_phys = np.zeros(G, dtype=np.float64)
            loo_se[d, :] = np.where(sub_valid, se_phys, np.nan)
            stat_d = np.zeros(G, dtype=np.float64)
            nz = sub_valid & (se_dev > 0.0)
            if np.any(nz):
                # Dimensionless stat = (diff_tot / se_dev) * 2^(exp_tot - exp_dev)
                with np.errstate(over="ignore", under="ignore"):
                    stat_d[nz] = np.ldexp(diff_tot[nz] / se_dev[nz], exp_tot[nz] - exp_dev[nz])
            zero_se_nz = sub_valid & (se_dev == 0.0) & (diff_tot != 0.0)
            stat_d[zero_se_nz] = np.copysign(np.inf, diff_tot[zero_se_nz])
            stat_d[~sub_valid] = np.nan
            loo_stat[d, :] = stat_d
            k_sm_sub = min(n0_sub, n1_sub)
            n_sub_tot = n0_sub + n1_sub
            if stud_mode is True and k_sm_sub < 2:
                raise ValueError(
                    f"studentized=True requires at least 2 observations per arm after "
                    f"leave-one-donor-out (min(n0, n1) >= 2); got n0={n0_sub}, n1={n1_sub}."
                )
            use_welch_loo = (
                (stud_mode is True and k_sm_sub >= 2)
                or (stud_mode == "auto" and n1_sub != n0_sub and k_sm_sub >= 3)
            )
            use_analytical = (method == "param")
            if method == "auto":
                if n_sub_tot <= 66 or k_sm_sub <= 4:
                    use_analytical = math.comb(n_sub_tot, k_sm_sub) > max_flips_i
                else:
                    rc_c = 1
                    for ci in range(1, k_sm_sub + 1):
                        rc_c = (rc_c * (n_sub_tot - k_sm_sub + ci)) // ci
                        if rc_c > max_flips_i:
                            use_analytical = True
                            break
            p_welch_cached: np.ndarray | None = None
            if use_welch_loo and n0_sub >= 2 and n1_sub >= 2:
                p_w = np.full(G, np.nan, dtype=np.float64)
                se_w = np.full(G, np.nan, dtype=np.float64)
                st_w = np.full(G, np.nan, dtype=np.float64)
                if np.any(sub_valid):
                    v_idx = np.flatnonzero(sub_valid)
                    sv_mat = sub_safe[:, v_idx]
                    mx_v = np.max(np.abs(sv_mat), axis=0)
                    _, ex_v = np.frexp(np.where(mx_v > 0.0, mx_v, 1.0))
                    uv = np.ldexp(sv_mat, -ex_v[None, :])
                    uv = uv - np.mean(uv, axis=0, keepdims=True)
                    m_uv = np.max(np.abs(uv), axis=0)
                    act_v = m_uv > 0.0
                    p_sub = np.ones(v_idx.size, dtype=np.float64)
                    se_sub = np.zeros(v_idx.size, dtype=np.float64)
                    st_sub = np.zeros(v_idx.size, dtype=np.float64)
                    if np.any(act_v):
                        _, ex_c = np.frexp(m_uv[act_v])
                        U_v = np.ldexp(uv[:, act_v], -ex_c[None, :])
                        i1_sub = np.flatnonzero(sub_arm == 1)
                        i0_sub = np.flatnonzero(sub_arm == 0)
                        u1_w = U_v[i1_sub, :]
                        u0_w = U_v[i0_sub, :]
                        m1_w = np.mean(u1_w, axis=0)
                        m0_w = np.mean(u0_w, axis=0)
                        d1_w = u1_w - m1_w[None, :]
                        d0_w = u0_w - m0_w[None, :]
                        v1_w = np.sum(d1_w * d1_w, axis=0) / float(n1_sub - 1)
                        v0_w = np.sum(d0_w * d0_w, axis=0) / float(n0_sub - 1)
                        a1_w = v1_w / float(n1_sub)
                        a0_w = v0_w / float(n0_sub)
                        vd_w = a1_w + a0_w
                        diff_w = m1_w - m0_w
                        se_unit_w = np.sqrt(np.maximum(vd_w, 0.0))
                        scale_exp_w = ex_v[act_v] + ex_c
                        se_sub[act_v] = np.ldexp(se_unit_w, scale_exp_w)
                        pos_w = se_unit_w > 0.0
                        st_a = np.zeros(U_v.shape[1], dtype=np.float64)
                        with np.errstate(over="ignore", under="ignore"):
                            st_a[pos_w] = diff_w[pos_w] / se_unit_w[pos_w]
                        zero_nz_w = (~pos_w) & (diff_w != 0.0)
                        st_a[zero_nz_w] = np.copysign(np.inf, diff_w[zero_nz_w])
                        st_sub[act_v] = st_a
                        if use_analytical:
                            p_sub[act_v] = _welch_df_pval_for_split(U_v, i1_sub, n0_sub, n1_sub)
                    p_w[v_idx] = p_sub
                    se_w[v_idx] = se_sub
                    st_w[v_idx] = st_sub
                loo_se[d, :] = se_w
                loo_stat[d, :] = st_w
                p_welch_cached = p_w
            if use_analytical:
                # Analytical two-arm LOO (method='param', or method='auto' when exact
                # combinations exceed max_flips): Welch-Satterthwaite when studentized
                # is active, pooled Student-t otherwise.
                if p_welch_cached is not None:
                    loo_p[d, :] = p_welch_cached
                elif n0_sub + n1_sub > 2:
                    loo_p[d, :] = t_sf_two_sided(stat_d, float(n0_sub + n1_sub - 2))
                else:
                    loo_p[d, sub_valid] = 1.0
            else:
                res_d = exact_perm_2arm_cr2(
                    sub_s,
                    sub_arm,
                    max_perms=max_flips_i,
                    seed=seed_i,
                    n_threads=n_threads,
                    backend=backend,
                    studentized=stud_mode,
                )
                loo_p[d, :] = res_d["p_exact"]
    else:
        # Sign-flip / CR2 leave-one-donor-out (scale-normalized before squaring!)
        for d in range(P):
            # Sum remaining donors directly so deleting a dominant donor (e.g. 1e18) or sole NaN
            # never cancels or poisons the retained donors' score sum and SE!
            keep = np.ones(P, dtype=np.bool_)
            keep[d] = False
            sub_s = s_soa[keep, :]
            sub_valid = np.all(np.isfinite(sub_s), axis=0)
            sub_safe = np.where(sub_valid[None, :], sub_s, 0.0)
            scale_d = np.max(np.abs(sub_safe), axis=0)
            safe_sc = np.where(scale_d > 0.0, scale_d, 1.0)
            u_sub = sub_safe / safe_sc[None, :]
            t_u = np.sum(u_sub, axis=0)
            q_u = np.sum(u_sub * u_sub, axis=0)
            se_u = np.sqrt(np.maximum(0.0, q_u))
            loo_t_sum[d, :] = np.where(sub_valid, t_u * scale_d, np.nan)
            loo_se[d, :] = np.where(sub_valid, se_u * scale_d, np.nan)
            stat_d = np.zeros(G, dtype=np.float64)
            nz = sub_valid & (se_u > 0.0)
            stat_d[nz] = t_u[nz] / se_u[nz]
            stat_d[~sub_valid] = np.nan
            loo_stat[d, :] = stat_d

        p_sub = P - 1
        eff_method = method
        if eff_method == "auto":
            if p_sub <= _MAX_EXACT_SIGNFLIP_P and (1 << (p_sub - 1)) <= max_flips_i:
                eff_method = "exact"
            else:
                eff_method = "spa"

        if eff_method == "param":
            if p_sub >= 2:
                # Studentized one-sample t-stat computed on scale-normalized retained scores
                for d in range(P):
                    keep = np.ones(P, dtype=np.bool_)
                    keep[d] = False
                    sub_s = s_soa[keep, :]
                    sub_valid = np.all(np.isfinite(sub_s), axis=0)
                    sub_safe = np.where(sub_valid[None, :], sub_s, 0.0)
                    scale_d = np.max(np.abs(sub_safe), axis=0)
                    safe_sc = np.where(scale_d > 0.0, scale_d, 1.0)
                    u_sub = sub_safe / safe_sc[None, :]
                    mean_u = np.mean(u_sub, axis=0)
                    sd_u = np.sqrt(
                        np.maximum(0.0, np.sum((u_sub - mean_u[None, :]) ** 2, axis=0) / float(p_sub - 1))
                    )
                    t_stud = np.zeros(G, dtype=np.float64)
                    nz = sub_valid & (sd_u > 0.0)
                    t_stud[nz] = math.sqrt(float(p_sub)) * mean_u[nz] / sd_u[nz]
                    zero_sd_nz = sub_valid & (sd_u == 0.0) & (mean_u != 0.0)
                    t_stud[zero_sd_nz] = np.copysign(np.inf, mean_u[zero_sd_nz])
                    t_stud[~sub_valid] = np.nan
                    loo_p[d, :] = t_sf_two_sided(t_stud, float(p_sub - 1))
            else:
                loo_p[:, valid_g] = 1.0
        else:
            # Stack all P leave-one-out (P-1, G) matrices into one (P-1, P*G) SoA tensor!
            stacked = np.empty((p_sub, P * G), dtype=np.float64)
            for d in range(P):
                if d > 0:
                    stacked[:d, d * G : (d + 1) * G] = s_soa[:d, :]
                if d + 1 < P:
                    stacked[d:, d * G : (d + 1) * G] = s_soa[d + 1 :, :]
            if eff_method == "exact":
                res_all = exact_signflip_cr2(
                    stacked,
                    max_flips=max_flips_i,
                    seed=seed_i,
                    n_threads=n_threads,
                    backend=backend,
                )
                loo_p = res_all["p_exact"].reshape(P, G)
            else:
                res_all = spa_signflip_cr2(
                    stacked,
                    n_threads=n_threads,
                    backend=backend,
                )
                loo_p = res_all["p_spa"].reshape(P, G)

    loo_max_p = np.where(valid_g, np.max(np.where(np.isfinite(loo_p), loo_p, -1.0), axis=0), np.nan)
    max_abs_inf = np.where(
        valid_g,
        np.max(np.abs(np.where(np.isfinite(influence_pct), influence_pct, 0.0)), axis=0),
        np.nan,
    )

    if is_1d:
        return {
            "loo_t_sum": loo_t_sum[:, 0],
            "loo_se": loo_se[:, 0],
            "loo_stat": loo_stat[:, 0],
            "loo_p": loo_p[:, 0],
            "influence_pct": influence_pct[:, 0],
            "loo_max_p": np.asarray(loo_max_p[0]),
            "max_abs_influence_pct": np.asarray(max_abs_inf[0]),
            "sign_concordance": np.asarray(sign_conc[0]),
        }
    return {
        "loo_t_sum": loo_t_sum,
        "loo_se": loo_se,
        "loo_stat": loo_stat,
        "loo_p": loo_p,
        "influence_pct": influence_pct,
        "loo_max_p": loo_max_p,
        "max_abs_influence_pct": max_abs_inf,
        "sign_concordance": sign_conc,
    }


def gh_mnar_loglik_eval(
    mu: np.ndarray | float,
    sigma: np.ndarray | float,
    alpha_s: np.ndarray | float,
    beta_s: np.ndarray | float,
    *,
    link: str = "probit",
    p_mcar: float = 0.0,
    n_threads: int = 0,
    backend: str = "auto",
) -> dict[str, np.ndarray]:
    """Evaluate 16-point Gauss-Hermite MNAR missingness log-likelihood and exact gradients.

    Computes for each observation:
        loglik = log int [1 - d(alpha_s + beta_s * y)] N(y; mu, sigma^2) dy

    with ``d(z) = Phi(z)`` (``link="probit"``) or ``d(z) = sigmoid(z)``
    (``link="logistic"``), together with exact analytical gradients
    ``d(loglik)/d(mu)`` and ``d(loglik)/d(log sigma) = sigma * d(loglik)/d(sigma)``.

    If ``0 < p_mcar < 1``, forms the exact log-space MCAR/MNAR mixture
    ``P(miss) = p_mcar + (1 - p_mcar) * I_GH16`` and propagates exact chain-rule
    gradients weighted by the posterior MNAR responsibility.

    Parameters
    ----------
    mu, sigma, alpha_s, beta_s : float or ndarray
        Broadcastable parameters (``sigma >= 0``).
    link : {"probit", "logistic"}, default "probit"
        Detection curve link function.
    p_mcar : float, default 0.0
        Optional MCAR missingness floor in ``[0, 1)``.
    n_threads : int, default 0
        OpenMP thread count.
    backend : {"auto", "native", "python"}, default "auto"
        Execution backend.

    Returns
    -------
    dict of ndarray
        Keys: ``loglik``, ``d_mu``, ``d_log_sigma`` matching broadcasted input shape.
    """
    _validate_fit_params(n_threads=n_threads)
    backend = _validate_backend(backend)
    if link not in ("probit", "logistic"):
        raise ValueError(f"link must be 'probit' or 'logistic', got {link!r}.")
    link_id = 0 if link == "probit" else 1

    p_mcar_f = float(p_mcar)
    if not math.isfinite(p_mcar_f) or not (0.0 <= p_mcar_f < 1.0):
        raise ValueError(f"p_mcar must be in [0, 1), got {p_mcar!r}.")

    mu_a = np.asarray(mu, dtype=np.float64)
    sig_a = np.asarray(sigma, dtype=np.float64)
    alp_a = np.asarray(alpha_s, dtype=np.float64)
    bet_a = np.asarray(beta_s, dtype=np.float64)

    out_shape = np.broadcast_shapes(mu_a.shape, sig_a.shape, alp_a.shape, bet_a.shape)
    scalar_det = (alp_a.ndim == 0) and (bet_a.ndim == 0)

    mu_flat = _as_aligned_f64(np.broadcast_to(mu_a, out_shape).ravel())
    sig_flat = _as_aligned_f64(np.broadcast_to(sig_a, out_shape).ravel())
    n_obs = mu_flat.size

    if scalar_det:
        alp_c = _as_aligned_f64(alp_a.reshape(1))
        bet_c = _as_aligned_f64(bet_a.reshape(1))
    else:
        alp_c = _as_aligned_f64(np.broadcast_to(alp_a, out_shape).ravel())
        bet_c = _as_aligned_f64(np.broadcast_to(bet_a, out_shape).ravel())

    use_native = backend == "native" or (backend == "auto" and has_exact_native())
    if use_native:
        lib = _load_exact_lib("native")
        if lib is None:
            raise RuntimeError("libquickmaffs_exact shared library is not available.")
        out_ll = np.empty(n_obs, dtype=np.float64)
        out_dmu = np.empty(n_obs, dtype=np.float64)
        out_dls = np.empty(n_obs, dtype=np.float64)
        if n_obs > 0:
            c_f64_p = ctypes.POINTER(ctypes.c_double)
            rc = lib.quickmaffs_gh16_mnar_eval_f64(
                mu_flat.ctypes.data_as(c_f64_p),
                sig_flat.ctypes.data_as(c_f64_p),
                alp_c.ctypes.data_as(c_f64_p),
                bet_c.ctypes.data_as(c_f64_p),
                int(n_obs),
                int(link_id),
                1 if scalar_det else 0,
                int(n_threads),
                out_ll.ctypes.data_as(c_f64_p),
                out_dmu.ctypes.data_as(c_f64_p),
                out_dls.ctypes.data_as(c_f64_p),
            )
            if rc != 0:
                raise RuntimeError(f"quickmaffs_gh16_mnar_eval_f64 failed with status {rc}.")
    else:
        alp_flat = np.broadcast_to(alp_a, out_shape).ravel()
        bet_flat = np.broadcast_to(bet_a, out_shape).ravel()
        out_ll, out_dmu, out_dls = _gh16_mnar_eval_python(
            mu_flat, sig_flat, alp_flat, bet_flat, link=link_id
        )

    if p_mcar_f > 0.0 and n_obs > 0:
        log_p = math.log(p_mcar_f)
        log_1mp = math.log1p(-p_mcar_f)
        log_mnar = log_1mp + out_ll
        log_mix = np.logaddexp(log_p, log_mnar)
        # Posterior MNAR responsibility w_mnar in [0, 1] (0.0 cleanly when log_mnar == -inf!)
        w_mnar = np.where(
            np.isfinite(log_mix) & np.isfinite(log_mnar),
            np.exp(log_mnar - log_mix),
            np.where(np.isfinite(log_mix) & np.isneginf(log_mnar), 0.0, np.nan),
        )
        out_ll = log_mix
        out_dmu = np.where(w_mnar > 0.0, w_mnar * out_dmu, np.where(np.isfinite(w_mnar), 0.0, np.nan))
        out_dls = np.where(w_mnar > 0.0, w_mnar * out_dls, np.where(np.isfinite(w_mnar), 0.0, np.nan))

    return {
        "loglik": out_ll.reshape(out_shape),
        "d_mu": out_dmu.reshape(out_shape),
        "d_log_sigma": out_dls.reshape(out_shape),
    }


def gh_mnar_newton_batch(
    Y: np.ndarray,
    sigma_runs: np.ndarray,
    Q_null: np.ndarray,
    v_c: np.ndarray | None,
    alpha_s: np.ndarray,
    beta_s: np.ndarray,
    pi0_s: np.ndarray,
    *,
    disconnected_mask: np.ndarray | None = None,
    c_huber_eff: np.ndarray | float = math.inf,
    tau_beta: float = 6.0,
    link: str = "probit",
    null_only: bool = False,
    max_iter: int = 40,
    tol: float = 1e-7,
    n_threads: int = 0,
    backend: str = "native",
) -> dict[str, np.ndarray]:
    """Fused C++17 OpenMP + FMV AVX-512/AVX2 GH-16 MNAR damped Newton solver."""
    _validate_fit_params(max_iter=max_iter, n_threads=n_threads)
    if link not in ("probit", "logistic"):
        raise ValueError(f"link must be 'probit' or 'logistic', got {link!r}.")
    link_id = 0 if link == "probit" else 1

    lib = _load_exact_lib("native" if backend == "auto" else backend)
    if lib is None or not hasattr(lib, "quickmaffs_gh_mnar_newton_f64"):
        raise RuntimeError("libquickmaffs_exact does not export quickmaffs_gh_mnar_newton_f64; compile native/quickmaffs_exact.cpp.")

    Y_c = _as_aligned_f64(Y)
    if Y_c.ndim != 2:
        raise ValueError(f"Y must be 2D (G, N), got shape {Y_c.shape}.")
    G, N = Y_c.shape

    sig_a = np.asarray(sigma_runs, dtype=np.float64)
    if sig_a.ndim == 1:
        if sig_a.shape[0] != G:
            raise ValueError(f"1D sigma_runs length {sig_a.shape[0]} != G={G}.")
        sig_c = _as_aligned_f64(np.broadcast_to(sig_a[:, None], (G, N)))
    elif sig_a.shape == (G, N):
        sig_c = _as_aligned_f64(sig_a)
    else:
        raise ValueError(f"sigma_runs shape {sig_a.shape} incompatible with ({G}, {N}).")

    Qn_a = np.asarray(Q_null, dtype=np.float64)
    if Qn_a.ndim != 2 or Qn_a.shape[0] != N:
        raise ValueError(f"Q_null shape {Qn_a.shape} incompatible with N={N}.")
    r_null = int(Qn_a.shape[1])
    Qn_c = _as_aligned_f64(Qn_a) if r_null > 0 else None

    vc_c = _as_aligned_f64(np.asarray(v_c, dtype=np.float64).reshape(N)) if v_c is not None else None
    alp_c = _as_aligned_f64(np.asarray(alpha_s, dtype=np.float64).reshape(N))
    bet_c = _as_aligned_f64(np.asarray(beta_s, dtype=np.float64).reshape(N))
    pi0_c = _as_aligned_f64(np.asarray(pi0_s, dtype=np.float64).reshape(N))

    if disconnected_mask is not None:
        disc_c = np.ascontiguousarray(np.asarray(disconnected_mask, dtype=np.uint8))
        if disc_c.shape != (G, N):
            raise ValueError(f"disconnected_mask shape {disc_c.shape} != ({G}, {N}).")
    else:
        disc_c = None

    if not null_only:
        ch_a = np.asarray(c_huber_eff, dtype=np.float64)
        ch_c = _as_aligned_f64(np.full(G, float(ch_a), dtype=np.float64) if ch_a.ndim == 0 else ch_a.reshape(G))
        if np.any(np.isnan(ch_c)) or np.any(ch_c <= 0.0):
            raise ValueError("c_huber_eff entries must be strictly positive (or +inf).")
    else:
        ch_c = None

    out_delta = np.zeros(G, dtype=np.float64)
    out_flrt = np.zeros(G, dtype=np.float64)
    out_ll0 = np.zeros(G, dtype=np.float64)
    out_ll1 = np.zeros(G, dtype=np.float64)
    out_ns = np.zeros((G, N), dtype=np.float64)
    out_ok = np.zeros(G, dtype=np.uint8)

    if G > 0:
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        null_f64 = c_f64_p()
        null_u8 = c_u8_p()
        rc = lib.quickmaffs_gh_mnar_newton_f64(
            Y_c.ctypes.data_as(c_f64_p),
            sig_c.ctypes.data_as(c_f64_p),
            disc_c.ctypes.data_as(c_u8_p) if disc_c is not None else null_u8,
            Qn_c.ctypes.data_as(c_f64_p) if Qn_c is not None else null_f64,
            vc_c.ctypes.data_as(c_f64_p) if vc_c is not None else null_f64,
            alp_c.ctypes.data_as(c_f64_p),
            bet_c.ctypes.data_as(c_f64_p),
            pi0_c.ctypes.data_as(c_f64_p),
            ch_c.ctypes.data_as(c_f64_p) if ch_c is not None else null_f64,
            int(G),
            int(N),
            int(r_null),
            float(tau_beta),
            int(link_id),
            1 if null_only else 0,
            int(max_iter),
            float(tol),
            int(n_threads),
            out_delta.ctypes.data_as(c_f64_p) if not null_only else null_f64,
            out_flrt.ctypes.data_as(c_f64_p) if not null_only else null_f64,
            out_ll0.ctypes.data_as(c_f64_p) if not null_only else null_f64,
            out_ll1.ctypes.data_as(c_f64_p) if not null_only else null_f64,
            out_ns.ctypes.data_as(c_f64_p),
            out_ok.ctypes.data_as(c_u8_p) if not null_only else null_u8,
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_gh_mnar_newton_f64 failed with status {rc}.")

    return {
        "delta_hat": out_delta,
        "f_lrt": out_flrt,
        "ll_null": out_ll0,
        "ll_full": out_ll1,
        "null_scores": out_ns,
        "ok": out_ok.astype(bool),
    }


def gh_mnar_null_fisher_native(
    Y: np.ndarray,
    sigma0: np.ndarray,
    alpha_s: np.ndarray,
    beta_s: np.ndarray,
    pi0_s: np.ndarray,
    *,
    link: str = "probit",
    n_threads: int = 0,
    backend: str = "native",
) -> tuple[np.ndarray, np.ndarray]:
    """Fused C++17 OpenMP + FMV AVX-512/AVX2 Spec 07.3 1D arm-blind GH-16 null mode & Fisher info."""
    _validate_fit_params(n_threads=n_threads)
    if link not in ("probit", "logistic"):
        raise ValueError(f"link must be 'probit' or 'logistic', got {link!r}.")
    link_id = 0 if link == "probit" else 1

    lib = _load_exact_lib("native" if backend == "auto" else backend)
    if lib is None or not hasattr(lib, "quickmaffs_gh_mnar_null_fisher_f64"):
        raise RuntimeError(
            "libquickmaffs_exact does not export quickmaffs_gh_mnar_null_fisher_f64; compile native/quickmaffs_exact.cpp."
        )

    Y_c = _as_aligned_f64(Y)
    if Y_c.ndim != 2:
        raise ValueError(f"Y must be 2D (G, N), got shape {Y_c.shape}.")
    G, N = Y_c.shape
    sig_c = _as_aligned_f64(np.asarray(sigma0, dtype=np.float64).reshape(G))
    alp_c = _as_aligned_f64(np.asarray(alpha_s, dtype=np.float64).reshape(N))
    bet_c = _as_aligned_f64(np.asarray(beta_s, dtype=np.float64).reshape(N))
    pi0_c = _as_aligned_f64(np.asarray(pi0_s, dtype=np.float64).reshape(N))

    out_mu0 = np.full(G, np.nan, dtype=np.float64)
    out_info0 = np.zeros(G, dtype=np.float64)
    if G > 0:
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        rc = lib.quickmaffs_gh_mnar_null_fisher_f64(
            Y_c.ctypes.data_as(c_f64_p),
            sig_c.ctypes.data_as(c_f64_p),
            alp_c.ctypes.data_as(c_f64_p),
            bet_c.ctypes.data_as(c_f64_p),
            pi0_c.ctypes.data_as(c_f64_p),
            int(G),
            int(N),
            int(link_id),
            int(n_threads),
            out_mu0.ctypes.data_as(c_f64_p),
            out_info0.ctypes.data_as(c_f64_p),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_gh_mnar_null_fisher_f64 failed with status {rc}.")
    return out_mu0, out_info0
