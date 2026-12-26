"""Layer 2 Human-Auditable Per-Feature Mathematical Receipts and Replay Verification.

For any feature backed by a ``DonorEvidence`` tensor, emits a self-contained
Markdown and JSON receipt (``FeatureMathReceipt``) containing:

1. Feature Call Summary (effect, SE, test statistic, effective df, parametric p,
   exact randomization p and mid-p, SPA-CR2 p, optional BH q-value, optional
   ``RV_CR2*`` confounder immunity bound, and exact exceedance/tie counts).
2. Per-Donor Evidence Ledger (donor_id, n_obs, beta_d, precision_d, orth_score,
   leave-one-donor-out stat and p-value, and signed donor influence share).
3. Copy-pasteable standalone pure-Python (NumPy + stdlib math only, zero quickmaffs
   and zero SciPy imports) AND base-R replay snippets with exact IEEE-754 donor
   scores embedded.
4. Automated isolated verification (``verify_receipt_replay``) executing the
   standalone Python replay block in an isolated namespace with ``quickmaffs`` and
   ``scipy`` blocked, asserting exact agreement on ``stat``, ``p_spa``, and
   combinatorial counts ``(b_strict, b_tie, n_total, p_exact)``.

Zero SciPy imports anywhere in this module.
"""
from __future__ import annotations

import builtins
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

import numpy as np

from ._special import norm_sf, t_sf_two_sided
from .exact_inference import (
    DonorEvidence,
    _compute_score_skewness,
    exact_perm_2arm_cr2,
    exact_signflip_cr2,
    leave_one_donor_out,
    spa_signflip_cr2,
)

__all__ = [
    "DonorLedgerRow",
    "FeatureMathReceipt",
    "format_receipt_markdown",
    "generate_bulk_feature_receipt",
    "generate_feature_receipt",
    "render_replay_python",
    "render_replay_r",
    "verify_receipt_replay",
]


@dataclass(frozen=True)
class DonorLedgerRow:
    """Single biological donor/cluster row in a feature's evidence ledger."""

    donor_id: str
    n_obs: int
    beta_d: float | None
    precision_d: float | None
    orth_score: float
    loo_stat: float
    loo_p: float
    influence_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "donor_id": self.donor_id,
            "n_obs": int(self.n_obs),
            "beta_d": _json_float(self.beta_d),
            "precision_d": _json_float(self.precision_d),
            "orth_score": _json_float(self.orth_score),
            "loo_stat": _json_float(self.loo_stat),
            "loo_p": _json_float(self.loo_p),
            "influence_pct": _json_float(self.influence_pct),
        }


@dataclass(frozen=True)
class FeatureMathReceipt:
    """Self-contained Layer 2 mathematical audit receipt for a single feature."""

    feature_id: str
    modality: str
    design_type: str
    n_donors: int
    n_active_donors: int
    effect: float
    se: float
    stat: float
    score_stat: float
    df: float
    p_param: float
    p_exact: float
    p_mid: float
    p_spa: float | None
    q_val: float | None
    rv_cr2: float | None
    t_obs: float
    b_strict: int
    b_tie: int
    n_total: int
    is_exact: bool
    p_floor: float
    spa_zeta_hat: float | None
    spa_saturated: bool
    seed: int
    arm_labels: tuple[int, ...] | None
    donor_scores: tuple[float, ...]
    donor_ledger: tuple[DonorLedgerRow, ...]
    max_donor_influence_pct: float
    loo_max_p: float
    sign_concordance: float
    assumptions: tuple[str, ...]
    warnings: tuple[str, ...]
    replay_python: str
    replay_r: str
    verification_scope: str = "cluster_score_replay"
    verifies_raw_estimator: bool = False
    r_replay_mode: str = "exact_enum"
    diff_obs: float | None = None
    two_arm_studentized: bool = False
    score_skewness: float | None = None
    skew_warning: bool = False
    df_residual: float | None = None
    df_prior: float | None = None
    gamma_star: float | None = None
    gamma_scale: float | None = None
    exact_valid: bool | None = None
    randomization_note: str | None = None
    scale_test: bool = False
    mu_scale_shift: float | None = None
    lfc_threshold: float | None = None
    scale_boundary_guarded: bool = False
    eb_mode: str | None = None
    eb_sample: tuple | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_id": self.feature_id,
            "modality": self.modality,
            "design_type": self.design_type,
            "n_donors": int(self.n_donors),
            "n_active_donors": int(self.n_active_donors),
            "verification_scope": self.verification_scope,
            "verifies_raw_estimator": bool(self.verifies_raw_estimator),
            "r_replay_mode": self.r_replay_mode,
            "provenance": {
                "verification_scope": self.verification_scope,
                "verifies_raw_estimator": bool(self.verifies_raw_estimator),
                "r_replay_mode": self.r_replay_mode,
            },
            "call_summary": {
                "effect": _json_float(self.effect),
                "se": _json_float(self.se),
                "stat": _json_float(self.stat),
                "score_stat": _json_float(self.score_stat),
                "df": _json_float(self.df),
                "df_residual": _json_float(self.df_residual),
                "df_prior": _json_float(self.df_prior),
                "eb_mode": self.eb_mode,
                "p_param": _json_float(self.p_param),
                "p_exact": _json_float(self.p_exact),
                "p_mid": _json_float(self.p_mid),
                "p_spa": _json_float(self.p_spa),
                "q_val": _json_float(self.q_val),
                "rv_cr2": _json_float(self.rv_cr2),
                "gamma_star": _json_float(self.gamma_star),
                "gamma_scale": _json_float(self.gamma_scale),
                "scale_test": bool(self.scale_test),
                "mu_scale_shift": _json_float(self.mu_scale_shift),
                "lfc_threshold": _json_float(self.lfc_threshold),
                "scale_boundary_guarded": bool(self.scale_boundary_guarded),
            },
            "randomization_audit": {
                "t_obs": _json_float(self.t_obs),
                "diff_obs": _json_float(self.diff_obs),
                "b_strict": int(self.b_strict),
                "b_tie": int(self.b_tie),
                "b_ge": int(self.b_strict + self.b_tie),
                "n_total": int(self.n_total),
                "is_exact": bool(self.is_exact),
                "exact_valid": self.exact_valid,
                "randomization_note": self.randomization_note,
                "two_arm_studentized": bool(self.two_arm_studentized),
                "p_floor": _json_float(self.p_floor),
                "spa_zeta_hat": _json_float(self.spa_zeta_hat),
                "spa_saturated": bool(self.spa_saturated),
                "seed": int(self.seed),
                "arm_labels": None if self.arm_labels is None else list(self.arm_labels),
            },
            "diagnostics": {
                "max_donor_influence_pct": _json_float(self.max_donor_influence_pct),
                "loo_max_p": _json_float(self.loo_max_p),
                "sign_concordance": _json_float(self.sign_concordance),
                "score_skewness": _json_float(self.score_skewness),
                "skew_warning": bool(self.skew_warning),
                "assumptions": list(self.assumptions),
                "warnings": list(self.warnings),
            },
            "donor_scores": [_json_float(v) for v in self.donor_scores],
            "donor_ledger": [row.to_dict() for row in self.donor_ledger],
            "replay_python": self.replay_python,
            "replay_r": self.replay_r,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def to_markdown(self, *, max_ledger_rows: int | None = None) -> str:
        return format_receipt_markdown(self, max_ledger_rows=max_ledger_rows)


def _json_float(val: float | None) -> float | str | None:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "Inf" if f > 0 else "-Inf"
    return f


def _fmt_num(val: float | None, *, digits: int = 6, sci: bool = False) -> str:
    if val is None:
        return "NA"
    f = float(val)
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "+Inf" if f > 0 else "-Inf"
    if sci and f != 0.0 and (abs(f) < 1e-3 or abs(f) >= 1e5):
        return f"{f:.{digits}e}"
    return f"{f:.{digits}g}"


def _fmt_py_float_list(vals: tuple[float, ...]) -> str:
    parts = []
    for v in vals:
        f = float(v)
        if math.isnan(f):
            parts.append("float('nan')")
        elif math.isinf(f):
            parts.append("float('inf')" if f > 0 else "float('-inf')")
        else:
            parts.append(repr(f))
    return "[" + ", ".join(parts) + "]"


def _fmt_r_float_list(vals: tuple[float, ...]) -> str:
    parts = []
    for v in vals:
        f = float(v)
        if math.isnan(f):
            parts.append("NA_real_")
        elif math.isinf(f):
            parts.append("Inf" if f > 0 else "-Inf")
        else:
            parts.append(f"{f:.17g}")
    return "c(" + ", ".join(parts) + ")"


# ---------------------------------------------------------------------------
# Standalone Copy-Paste Replay Renderers (Pure Python/NumPy & Base R)
# ---------------------------------------------------------------------------


def _expected_r_replay_mode(design_type: str, is_exact: bool) -> str:
    if is_exact:
        return "exact_enum"
    if design_type == "two_arm":
        return "independent_r_mc"
    return "spa_only"


_PY_WELCH_HELPER_LINES: tuple[str, ...] = (
    "def _bcf(a, b, x):",
    "    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)",
    "    d = 1.0 / (1e-300 if abs(d) < 1e-300 else d); h = d",
    "    for m in range(1, 200):",
    "        m2 = 2 * m",
    "        aa = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2))",
    "        d = 1.0 + aa * d; d = 1.0 / (1e-300 if abs(d) < 1e-300 else d)",
    "        c = 1.0 + aa / c; c = 1e-300 if abs(c) < 1e-300 else c; h *= d * c",
    "        aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))",
    "        d = 1.0 + aa * d; d = 1.0 / (1e-300 if abs(d) < 1e-300 else d)",
    "        c = 1.0 + aa / c; c = 1e-300 if abs(c) < 1e-300 else c; dl = d * c; h *= dl",
    "        if abs(dl - 1.0) < 1e-14: break",
    "    return h",
    "def _t2p(t_abs, nu):",
    "    if not math.isfinite(t_abs): return 0.0 if math.isinf(t_abs) else math.nan",
    "    if t_abs == 0.0: return 1.0",
    "    r = t_abs / math.sqrt(nu); x = 1.0 / (1.0 + r * r) if r < 1e150 else 0.0",
    "    if x <= 0.0: return 0.0",
    "    if x >= 1.0: return 1.0",
    "    a, b = 0.5 * nu, 0.5",
    "    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))",
    "    return min(1.0, max(0.0, bt * _bcf(a, b, x) / a if x < (a + 1.0) / (a + b + 2.0) else 1.0 - bt * _bcf(b, a, 1.0 - x) / b))",
    "def _welch_p(u_vec, ix1):",
    "    m_mask = np.zeros(len(u_vec), dtype=bool); m_mask[list(ix1)] = True",
    "    u1, u0 = u_vec[m_mask], u_vec[~m_mask]; m1, m0 = float(u1.mean()), float(u0.mean()); d = abs(m1 - m0)",
    "    v1 = float(np.sum((u1 - m1)**2)) / (len(u1) - 1); v0 = float(np.sum((u0 - m0)**2)) / (len(u0) - 1)",
    "    a1, a0 = v1 / len(u1), v0 / len(u0); vd = a1 + a0",
    "    if vd <= 1e-28: return 0.0 if d > 1e-14 else 1.0",
    "    dd = (a1 * a1) / (len(u1) - 1) + (a0 * a0) / (len(u0) - 1)",
    "    nu = max((vd * vd) / dd if dd > 1e-300 else float(max(len(u_vec) - 2, 1)), 1.0)",
    "    return _t2p(d / math.sqrt(vd), nu)",
)


def render_replay_python(receipt: FeatureMathReceipt) -> str:
    """Render a concise copy-pasteable pure-Python (NumPy-only) replay script.

    Never echoes Python's precomputed ``receipt.p_exact``; non-exact designs execute
    real independent Monte Carlo draws from ``donor_scores``.
    """
    scores_lit = _fmt_py_float_list(receipt.donor_scores)

    if receipt.design_type == "two_arm" and receipt.arm_labels is not None:
        arm_lit = "[" + ", ".join(str(int(a)) for a in receipt.arm_labels) + "]"
        common = [
            "import itertools, math, numpy as np" if receipt.is_exact else "import math, numpy as np",
            f"s = np.array({scores_lit}, dtype=float)",
            f"arm = np.array({arm_lit}, dtype=int)",
            "N, n1, n0 = len(s), int(arm.sum()), int((arm == 0).sum())",
            "all_fin = bool(np.all(np.isfinite(s)))",
            "mx_raw = float(np.max(np.abs(s))) if all_fin else math.nan",
            "_, rexp = math.frexp(mx_raw) if (math.isfinite(mx_raw) and mx_raw > 0) else (0.0, 0)",
            "vs = np.ldexp(s, -rexp) if all_fin else np.zeros(N)",
            "m0 = float(np.sum(vs / N)); r = vs - m0; c = r - float(np.sum(r / N))",
            "diff_obs = math.ldexp(float(r[arm == 1].mean() - r[arm == 0].mean()), rexp) if all_fin else math.nan",
            "ss = float(np.sum((r[arm == 1] - r[arm == 1].mean())**2) + np.sum((r[arm == 0] - r[arm == 0].mean())**2)) if all_fin else math.nan",
            "se = (math.ldexp(math.sqrt((ss / (N - 2)) * (1.0 / n0 + 1.0 / n1)), rexp) if N > 2 else 0.0) if all_fin else math.nan",
            "stat = ((diff_obs / se) if se > 0 else (math.copysign(math.inf, diff_obs) if diff_obs != 0 else 0.0)) if all_fin else math.nan",
            "t_obs = math.ldexp(float(c[arm == 1].sum()) if n1 <= n0 else -float(c[arm == 0].sum()), rexp) if all_fin else math.nan",
            "mx = float(np.max(np.abs(c))) if all_fin else math.nan",
        ]
        if receipt.two_arm_studentized:
            common = common + list(_PY_WELCH_HELPER_LINES)
            if receipt.is_exact:
                return "\n".join(
                    common
                    + [
                        "M = math.comb(N, min(n0, n1))",
                        "if not all_fin: b_strict, b_tie, p_exact, p_mid = 0, 0, math.nan, math.nan",
                        "elif mx == 0.0: b_strict, b_tie, p_exact, p_mid = 0, M, 1.0, 0.5",
                        "else:",
                        "    _, cexp = math.frexp(mx); u = np.ldexp(c, -cexp)",
                        "    p_obs_w = _welch_p(u, np.flatnonzero(arm == 1)); tol = 1e-12 * p_obs_w",
                        "    vals = np.array([_welch_p(u, idx) for idx in itertools.combinations(range(N), n1)], dtype=float)",
                        "    lt = vals < p_obs_w - tol; le = vals <= p_obs_w + tol",
                        "    b_strict, b_tie = int(np.sum(lt)), int(np.sum(le & ~lt))",
                        "    p_exact, p_mid = (b_strict + b_tie) / M, (b_strict + 0.5 * b_tie) / M",
                        "n_total = M",
                        'print(f"stat={stat:.15g} diff={diff_obs:.15g} b={b_strict + b_tie}/{n_total} p_exact={p_exact:.15g}")',
                    ]
                )
            return "\n".join(
                common
                + [
                    "mc_draws_py = 10000; rng_py = np.random.default_rng(20261215)",
                    "if not all_fin: b_ge_py, p_mc_py = 0, math.nan",
                    "elif mx == 0.0: b_ge_py, p_mc_py = mc_draws_py, 1.0",
                    "else:",
                    "    _, cexp = math.frexp(mx); u = np.ldexp(c, -cexp)",
                    "    p_obs_w = _welch_p(u, np.flatnonzero(arm == 1)); tol = 1e-12 * p_obs_w",
                    "    b_ge_py = sum(1 for _ in range(mc_draws_py) if _welch_p(u, rng_py.choice(N, size=n1, replace=False)) <= p_obs_w + tol)",
                    "    p_mc_py = (b_ge_py + 1.0) / (mc_draws_py + 1.0)",
                    'print(f"stat={stat:.15g} diff={diff_obs:.15g} mc_draws_py={mc_draws_py} p_mc_py={p_mc_py:.15g}")',
                ]
            )
        if receipt.is_exact:
            return "\n".join(
                common
                + [
                    "k = min(n0, n1); M = math.comb(N, k)",
                    "if not all_fin: b_strict, b_tie, p_exact, p_mid = 0, 0, math.nan, math.nan",
                    "elif mx == 0.0: b_strict, b_tie, p_exact, p_mid = 0, M, 1.0, 0.5",
                    "else:",
                    "    _, cexp = math.frexp(mx); u = np.ldexp(c, -cexp)",
                    "    au = abs(float(u[arm == (1 if n1 <= n0 else 0)].sum())); tol = 1e-12 * max(float(np.max(np.abs(u))), au)",
                    "    vals = np.array([abs(float(u[list(idx)].sum())) for idx in itertools.combinations(range(N), k)])",
                    "    b_strict, b_tie = int(np.sum(vals > au + tol)), int(np.sum(np.abs(vals - au) <= tol))",
                    "    p_exact, p_mid = (b_strict + b_tie) / M, (b_strict + 0.5 * b_tie) / M",
                    "n_total = M",
                    'print(f"stat={stat:.15g} diff={diff_obs:.15g} b={b_strict + b_tie}/{n_total} p_exact={p_exact:.15g}")',
                ]
            )
        return "\n".join(
            common
            + [
                "mc_draws_py = 10000; rng_py = np.random.default_rng(20261215); k = min(n0, n1)",
                "if not all_fin: b_ge_py, p_mc_py = 0, math.nan",
                "elif mx == 0.0: b_ge_py, p_mc_py = mc_draws_py, 1.0",
                "else:",
                "    _, cexp = math.frexp(mx); u = np.ldexp(c, -cexp)",
                "    au = abs(float(u[arm == (1 if n1 <= n0 else 0)].sum())); tol = 1e-12 * max(float(np.max(np.abs(u))), au)",
                "    b_ge_py = 0",
                "    for b0 in range(0, mc_draws_py, 2000):",
                "        bc = min(2000, mc_draws_py - b0)",
                "        idx_b = np.argpartition(rng_py.random((bc, N)), k - 1, axis=1)[:, :k]",
                "        b_ge_py += int(np.sum(np.abs(np.sum(u[idx_b], axis=1)) >= au - tol))",
                "    p_mc_py = (b_ge_py + 1.0) / (mc_draws_py + 1.0)",
                'print(f"stat={stat:.15g} diff={diff_obs:.15g} mc_draws_py={mc_draws_py} p_mc_py={p_mc_py:.15g}")',
            ]
        )

    # Sign-flip / CR2 / paired replay (exact binary enumeration if is_exact, else independent MC + exact SPA-CR2)
    lines = [
        "import math, numpy as np",
        f"s = np.array({scores_lit}, dtype=float)",
        "P, a = len(s), np.abs(s); mx = float(a.max()) if (P and np.all(np.isfinite(s))) else math.nan",
        "_, sexp = math.frexp(mx) if (math.isfinite(mx) and mx > 0.0) else (0.0, 0)",
        "u = np.ldexp(s, -sexp) if (math.isfinite(mx) and mx > 0.0) else np.zeros(P)",
        "t_obs = math.ldexp(float(u.sum()), sexp) if math.isfinite(mx) else math.nan",
        "stat = float(u.sum()) / float(np.sqrt(np.sum(u * u))) if (math.isfinite(mx) and mx > 0.0) else (0.0 if math.isfinite(mx) else math.nan)",
    ]
    if receipt.is_exact:
        lines.extend(
            [
                "M = 1 << (P - 1)",
                "if not math.isfinite(mx): b_strict, b_tie, p_exact, p_mid = 0, 0, math.nan, math.nan",
                "elif mx == 0.0: b_strict, b_tie, p_exact, p_mid = 0, M, 1.0, 0.5",
                "else:",
                "    au = abs(float(u.sum())); tol = 1e-12 * float(np.sum(np.abs(u))); b_strict, b_tie = 0, 1",
                "    for m0 in range(1, M, 4096):",
                "        idx = np.arange(m0, min(M, m0 + 4096), dtype=np.uint64)[:, None]",
                "        fl = np.abs(u[0] + np.where(((idx >> np.arange(P - 1, dtype=np.uint64)) & 1) != 0, -1.0, 1.0) @ u[1:])",
                "        b_strict += int(np.sum(fl > au + tol)); b_tie += int(np.sum(np.abs(fl - au) <= tol))",
                "    p_exact, p_mid = (b_strict + b_tie) / M, (b_strict + 0.5 * b_tie) / M",
                "n_total = M",
            ]
        )
    else:
        lines.extend(
            [
                "mc_draws_py = 10000; rng_py = np.random.default_rng(20261215)",
                "if not math.isfinite(mx): b_ge_py, p_mc_py = 0, math.nan",
                "elif mx == 0.0: b_ge_py, p_mc_py = mc_draws_py, 1.0",
                "else:",
                "    au = abs(float(u.sum())); tol = 1e-12 * float(np.sum(np.abs(u))); b_ge_py = 0",
                "    for b0 in range(0, mc_draws_py, 2000):",
                "        bc = min(2000, mc_draws_py - b0)",
                "        sg = np.where(rng_py.integers(0, 2, size=(bc, P - 1)) != 0, -1.0, 1.0) if P > 1 else np.zeros((bc, 0))",
                "        fl = np.abs(u[0] + (sg @ u[1:] if P > 1 else 0.0))",
                "        b_ge_py += int(np.sum(fl >= au - tol))",
                "    p_mc_py = (b_ge_py + 1.0) / (mc_draws_py + 1.0)",
            ]
        )

    # Exact scale-invariant SPA-CR2 Lugannani-Rice replay on u = ldexp(s, -sexp)
    # (with E1 strict dominance peeling, E2 lattice binomial, and tightened near-dominant peeling)
    lines.extend(
        [
            "def _btail(n, k):",
            "    if k < 0: return 0.0",
            "    if k >= n: return 1.0",
            "    kk = k if k <= n // 2 else (n - 1 - k)",
            "    lp = math.lgamma(n + 1) - math.lgamma(kk + 1) - math.lgamma(n - kk + 1) - n * math.log(2.0)",
            "    t, acc = 1.0, 1.0",
            "    for j in range(kk, 0, -1):",
            "        t *= j / (n - j + 1); acc += t",
            "        if t <= 1e-17 * acc: break",
            "    v = math.exp(lp + math.log(acc)) if lp + math.log(acc) > -746.0 else 0.0",
            "    return v if k <= n // 2 else min(1.0, max(0.0, 1.0 - v))",
            "def _tsum(a0, b0):",
            "    sv = a0 + b0; bb = sv - a0; return sv, (a0 - (sv - bb)) + (b0 - bb)",
            "def _dd_add(ch, cl, xv):",
            "    sh, sl = _tsum(ch, xv); return _tsum(sh, sl + cl)",
            "def _spa_int(nz, tu, S1, gap, pf):",
            "    S2 = float(np.sum(nz * nz))",
            "    if tu / math.sqrt(S2) < 1e-4:",
            "        z0 = tu / math.sqrt(S2); k4 = -2.0 * float(np.sum(nz**4)) / (S2 * S2)",
            "        return min(1.0, max(pf, 2.0 * (0.5 * math.erfc(z0 / math.sqrt(2.0)) + math.exp(-0.5 * z0 * z0) / math.sqrt(2.0 * math.pi) * (k4 / 24.0) * (z0**3 - 3.0 * z0))))",
            "    mx_u = float(nz.max()); cands = nz[nz >= gap / (2.0 * len(nz))]; sc = float(cands.min()) if len(cands) else mx_u",
            "    lo = max(tu / S2, (0.5 / mx_u) * math.log((S1 + tu) / gap)); hi = max(lo * (1.0 + 1e-12), (0.5 / sc) * math.log(4.01 * S1 / gap)); z = lo; ug = tu > 0.5 * S1",
            "    def _ev(zv):",
            "        k1 = dl = k2 = 0.0",
            "        for xd in nz:",
            "            fxd = float(xd); v = zv * fxd",
            "            if v < 0.5: th = math.tanh(v); om = 1.0 - th; s2 = 1.0 - th * th",
            "            elif v <= 350.0: e = math.exp(-2.0 * v); iv = 1.0 / (1.0 + e); th = (1.0 - e) * iv; om = (2.0 * e) * iv; s2 = 4.0 * e * iv * iv",
            "            else: th, om, s2 = 1.0, 0.0, 0.0",
            "            k1 += fxd * th; dl += fxd * om; k2 += (fxd * fxd) * s2",
            "        return k1, dl, k2",
            "    for _ in range(100):",
            "        kp, dl, kpp = _ev(z); fv = (gap - dl) if ug else (kp - tu)",
            "        if abs(fv) <= 1e-13 * min(tu, gap) or (hi - lo) <= 1e-14 * max(1e-300, z): break",
            "        if fv < 0.0: lo = z",
            "        else: hi = z",
            "        zn = (z - fv / kpp) if kpp > 1e-300 else 0.5 * (lo + hi); z = zn if lo < zn < hi else 0.5 * (lo + hi)",
            "    kp, dl, kpp = _ev(z); rem = (dl - gap) if ug else (tu - kp)",
            "    def _lt(vv):",
            "        if vv <= 0.0: return 0.0",
            "        if vv < 0.1:",
            "            v2 = vv * vv",
            "            return v2 * (0.5 + v2 * (-0.25 + v2 * ((1.0 / 9.0) + v2 * ((-17.0 / 360.0) + v2 * ((31.0 / 1575.0) - v2 * (691.0 / 85050.0))))))",
            "        if vv < 1.0: sh = math.sinh(0.5 * vv); return vv * math.tanh(vv) - math.log1p(2.0 * sh * sh)",
            "        if vv > 350.0: return math.log(2.0)",
            "        ee = math.exp(-2.0 * vv); return math.log(2.0) - math.log1p(ee) - (2.0 * vv * ee) / (1.0 + ee)",
            "    R = max(0.0, sum(_lt(z * float(xd)) for xd in nz) + z * rem)",
            "    w, u_lr = math.sqrt(2.0 * R), z * math.sqrt(max(0.0, kpp))",
            "    if w <= 25.0: p2 = 2.0 * (0.5 * math.erfc(w / math.sqrt(2.0)) - math.exp(-0.5 * w * w) / math.sqrt(2.0 * math.pi) * (1.0 / w - 1.0 / u_lr)) if u_lr > 1e-300 else 1.0",
            "    else: p2 = 1.0 if u_lr <= 1e-300 else math.exp(-0.5 * w * w - 0.5 * math.log(2.0 * math.pi) + math.log(max(1e-300, 1.0 / u_lr - (1.0 - (3.0 - (15.0 - 105.0 / w**2) / w**2) / w**2) / w**3)) + math.log(2.0))",
            "    return min(1.0, max(pf, p2))",
            "def _ex1s(rd, cv, tc):",
            "    m = len(rd)",
            "    if m == 0: return 1.0 if cv <= tc else 0.0",
            "    rs = float(np.sum(rd))",
            "    if cv > rs + tc: return 0.0",
            "    if cv <= -rs + tc: return 1.0",
            "    if m == 1: return 0.5 * ((1.0 if rd[0] >= cv - tc else 0.0) + (1.0 if -rd[0] >= cv - tc else 0.0))",
            "    Mm = 1 << (m - 1); bt = np.arange(m - 1, dtype=np.uint64)[None, :]; cnt = 0",
            "    for m0 in range(0, Mm, 4096):",
            "        ix = np.arange(m0, min(Mm, m0 + 4096), dtype=np.uint64)[:, None]",
            "        vv = rd[0] + np.where(((ix >> bt) & 1) != 0, -1.0, 1.0) @ rd[1:]",
            "        cnt += int(np.sum(vv >= cv - tc)) + int(np.sum(-vv >= cv - tc))",
            "    return cnt / float(1 << m)",
            "def _spa1s(rd, ch, cl, tc, dp=0):",
            "    m = len(rd); cv = ch + cl",
            "    if m == 0: return 1.0 if cv <= tc else 0.0",
            "    rs = float(np.sum(rd))",
            "    if cv > rs + tc: return 0.0",
            "    if cv <= -rs + tc: return 1.0",
            "    mxr, mnr = float(rd[0]), float(rd[-1])",
            "    if mxr == mnr: return _btail(m, int(math.floor(0.5 * (m - (cv - tc) / mxr))))",
            "    if m <= 15: return _ex1s(rd, cv, tc)",
            "    if mxr - mnr <= 1e-11 * mxr: return _btail(m, int(math.floor(0.5 * (m - (cv - (tc + m * (mxr - mnr))) / mxr))))",
            "    rst = rs - mxr",
            "    if mxr >= rst or (dp < 5 and mxr >= 0.5 * rst):",
            "        nd = dp if mxr >= rst else dp + 1",
            "        cph, cpl = _dd_add(ch, cl, -mxr); cmh, cml = _dd_add(ch, cl, mxr)",
            "        return 0.5 * (_spa1s(rd[1:], cph, cpl, tc, nd) + _spa1s(rd[1:], cmh, cml, tc, nd))",
            "    if abs(cv) <= tc:",
            "        ti = min(m - 1, max(1, 5 - dp))",
            "        if dp < 5 and m >= 2 and (float(rd[ti]) - mnr <= 1e-11 * mnr):",
            "            cph, cpl = _dd_add(ch, cl, -mxr); cmh, cml = _dd_add(ch, cl, mxr)",
            "            return 0.5 * (_spa1s(rd[1:], cph, cpl, tc, dp + 1) + _spa1s(rd[1:], cmh, cml, tc, dp + 1))",
            "        return 0.5",
            "    tv = abs(cv); gv = rs - tv",
            "    p1p = (math.ldexp(1.0, -m) if m <= 1074 else 0.0) if gv <= tc else 0.5 * _spa_int(rd, tv, rs, gv, math.ldexp(1.0, 1 - m) if m <= 1075 else 0.0)",
            "    return min(1.0, max(math.ldexp(1.0, -m) if m <= 1074 else 0.0, p1p)) if cv > 0.0 else min(1.0, max(0.5, 1.0 - p1p))",
            "if not math.isfinite(mx): p_spa = math.nan",
            "elif mx == 0.0: p_spa = 1.0",
            "else:",
            "    n_pos, n_neg = int(np.sum(s > 0)), int(np.sum(s < 0)); pa = n_pos + n_neg",
            "    s_pos, s_neg = float(np.sum(u[u > 0])), float(np.sum(-u[u < 0])); tu = abs(float(u.sum())); S1 = s_pos + s_neg; gap = 2.0 * min(s_pos, s_neg)",
            "    pf = math.ldexp(1.0, 1 - pa) if pa <= 1075 else 0.0",
            "    nz = np.abs(u); nz = nz[nz > 0]; idx_m = int(np.argmax(np.abs(u))); mx_u = float(abs(u[idx_m])); rest_l1 = float(np.sum(np.abs(u))) - mx_u",
            "    top3_l2 = float(np.sum(np.sort(nz * nz)[-3:])) / max(float(np.sum(nz * nz)), 1e-300) if pa >= 6 else 0.0",
            "    if tu == 0.0: p_spa = 1.0",
            "    elif pa <= 1 or n_pos == 0 or n_neg == 0: p_spa = min(1.0, max(0.0, pf))",
            "    elif mx_u >= rest_l1:",
            "        sgn_d = 1.0 if s[idx_m] > 0 else -1.0; n_ag = (n_pos - 1) if sgn_d > 0 else (n_neg - 1)",
            "        if n_ag == 0: p_spa = 1.0",
            "        else:",
            "            cur = [sgn_d * float(s[i]) for i in range(P) if i != idx_m and s[i] != 0.0]; p_acc, w_m = 0.0, 1.0",
            "            while True:",
            "                m = len(cur)",
            "                if m == 0: p_acc += w_m; break",
            "                np_c = sum(1 for v in cur if v > 0); nn_c = m - np_c; ac = [abs(v) for v in cur]; ma, mi = max(ac), min(ac); im = ac.index(ma)",
            "                if np_c == 0: p_acc += w_m; break",
            "                if nn_c == 0: p_acc += w_m * (math.ldexp(1.0, -m) if m <= 1074 else 0.0); break",
            "                if ma - mi <= 1e-11 * ma: p_acc += w_m * _btail(m, nn_c); break",
            "                mau, se_c = math.frexp(ma); uc = [math.ldexp(v, -se_c) for v in cur]; ol1 = sum(abs(uc[i]) for i in range(m) if i != im)",
            "                if mau > ol1:",
            "                    if cur[im] < 0: p_acc += 0.5 * w_m",
            "                    w_m *= 0.5; cur[im] = cur[-1]; cur.pop(); continue",
            "                if m <= 12:",
            "                    ua = np.array(uc, dtype=float); tm = float(ua.sum()); tolm = 1e-12 * float(np.sum(np.abs(ua)))",
            "                    ix = np.arange(1 << m, dtype=np.uint64)[:, None]; sm = np.where(((ix >> np.arange(m, dtype=np.uint64)[None, :]) & 1) != 0, -1.0, 1.0) @ ua",
            "                    p_acc += w_m * (int(np.sum(sm >= tm - tolm)) / float(1 << m)); break",
            "                sp_r, sn_r, tr = sum(v for v in uc if v > 0), sum(-v for v in uc if v < 0), float(sum(uc))",
            "                if tr == 0.0: p1 = 0.5",
            "                else:",
            "                    p2r = _spa_int(np.abs(uc), abs(tr), sp_r + sn_r, 2.0 * min(sp_r, sn_r), math.ldexp(1.0, 1 - m) if m <= 1075 else 0.0)",
            "                    p1 = min(1.0, max(math.ldexp(1.0, -np_c) if np_c <= 1074 else 0.0, 0.5 * p2r)) if tr > 0 else min(1.0, max(0.5, 1.0 - 0.5 * p2r))",
            "                p_acc += w_m * p1; break",
            "            p_spa = min(1.0, max(pf, p_acc))",
            "    elif mx_u - float(nz.min()) <= 1e-11 * mx_u:",
            "        ko = min(n_pos, n_neg); p_spa = 1.0 if 2 * ko + 1 >= pa else min(1.0, max(pf, 2.0 * _btail(pa, ko)))",
            "    elif mx_u >= 0.5 * rest_l1 or (pa >= 6 and top3_l2 >= 0.92):",
            "        u_nz = u[u != 0.0]; u_desc = u_nz[np.argsort(np.abs(u_nz))[::-1]]; rd = np.abs(u_desc)",
            "        ds, dc = 0.0, 0.0",
            "        for uv in u_desc:",
            "            fuv = float(uv); tmp = ds + fuv; dc += (ds - tmp) + fuv if abs(ds) >= abs(fuv) else (fuv - tmp) + ds; ds = tmp",
            "        th, tl = _tsum(ds, dc)",
            "        if th < 0.0 or (th == 0.0 and tl < 0.0): th, tl = -th, -tl",
            "        tc = 1e-12 * float(np.sum(rd)); a0 = float(rd[0]); rem_d = rd[1:]",
            "        c1h, c1l = _dd_add(th, tl, -a0); c2h, c2l = _dd_add(th, tl, a0)",
            "        p_spa = min(1.0, max(pf, _spa1s(rem_d, c1h, c1l, tc) + _spa1s(rem_d, c2h, c2l, tc)))",
            "    else: p_spa = _spa_int(nz, tu, S1, gap, pf)",
        ]
    )
    if receipt.is_exact:
        lines.append(
            'print(f"stat={stat:.15g} b={b_strict + b_tie}/{n_total} p_exact={p_exact:.15g} p_spa={p_spa:.15g}")'
        )
    else:
        lines.append("# Note: P > 18 skips exhaustive 2^(P-1) enumeration; replays independent MC, stat, and deterministic p_spa.")
        lines.append('print(f"stat={stat:.15g} mc_draws_py={mc_draws_py} p_mc_py={p_mc_py:.15g} p_spa={p_spa:.15g}")')
    return "\n".join(lines)


# The receipt starts at the variance ratios. Refit both robust priors in R,
# independently of QuickMAFFS and limma. The GL rule is the eigensystem of
# the Legendre Jacobi matrix, with the two clipped tails added as atoms.
_ROBUST_EB_R = r"""
# robust_two_sided empirical Bayes, conditional on the fitted variance ratios
j <- 1:63
J <- matrix(0, 64, 64)
J[cbind(j, j+1)] <- j / sqrt(4*j*j-1)
gl <- eigen(J + t(J), symmetric=TRUE)
moments <- function(d, d0) {
  limits <- log(qf(c(.05, .9), d, d0))
  if (is.finite(d0)) {
    bound <- log(d0/d) + qlogis(c(1e-15, 1-1e-15))
    limits <- pmax(bound[1], pmin(bound[2], limits))
  }
  z <- mean(limits) + diff(limits) * gl$values / 2
  w <- diff(limits) * gl$vectors[1,]^2 * exp(z) * df(exp(z), d, d0)
  z <- c(z, limits)
  w <- c(w, .05, .1)
  m <- sum(z*w)
  c(m, sum(w*(z-m)^2))
}
robust_prior <- function(x, d, target, grid) {
  n <- length(x)
  d <- pmax(d, 1)
  cap <- function(z) max(.01, min(100, z))
  if (median(x) <= 0) return(c(50, 1))
  x <- pmax(x, median(x)*1e-12)
  e <- log(x) - digamma(d/2) + log(d/2)
  excess <- var(e) - mean(trigamma(d/2))
  d0 <- Inf
  s0 <- cap(exp(mean(e)))
  if (excess > 2e-6) {
    lo <- log(1e-3)
    hi <- log(1e6)
    for (step in 1:48) {
      mid <- (lo+hi)/2
      if (trigamma(exp(mid)/2) > excess) lo <- mid else hi <- mid
    }
    d0 <- exp((lo+hi)/2)
    s0 <- cap(exp(mean(e) + digamma(d0/2) - log(d0/2)))
  }
  D <- max(d)
  if (n >= 10) {
    # Map heterogeneous residual df on the fitted log-F interpolation grid.
    if (D-min(d) > 1e-6*D) {
      ix <- which(d < D-1e-9)
      u <- pf(x[ix]/s0, d[ix], d0, lower.tail=FALSE)
      l <- seq(grid[1], grid[2], length.out=256)
      v <- pf(exp(l), D, d0, lower.tail=FALSE)
      upper <- u <= .5
      mapped <- numeric(length(ix))
      mapped[upper] <- approx(log(pmax(rev(v), 1e-300)), rev(l),
                               log(u[upper]), rule=2, ties=max)$y
      mapped[!upper] <- approx(log(pmax(1-v, 1e-300)), l,
                                log(1-u[!upper]), rule=2, ties=max)$y
      tail <- u < min(v)
      if (any(tail)) {
        it <- ix[tail]
        lp <- pf(x[it]/s0, d[it], d0, lower.tail=FALSE, log.p=TRUE)
        mapped[tail] <- log(qf(lp, D, d0, lower.tail=FALSE, log.p=TRUE))
      }
      x[ix] <- exp(mapped)*s0
    }
    z <- log(x)
    cuts <- quantile(z, c(.05,.9))
    zw <- pmax(cuts[1], pmin(cuts[2], z))
    v <- var(zw)
    if (v <= moments(D, Inf)[2]) {
      d0 <- Inf
    } else {
      lo <- if (is.finite(d0)) d0/(1+d0) else 1e-4/(1+1e-4)
      hi <- 1-1e-10
      if (v >= moments(D, lo/(1-lo))[2]) hi <- lo
      for (step in 1:42) {
        mid <- (lo+hi)/2
        if (moments(D, mid/(1-mid))[2] > v) lo <- mid else hi <- mid
      }
      d0 <- (lo+hi)/(2-lo-hi)
    }
    centre <- mean(zw)-moments(D, d0)[1]
    s0 <- cap(exp(centre))
    f <- exp(z-centre)
    o <- order(f)
    block <- integer(n)
    start <- 1L
    for (i in seq_len(n)) {
      base <- f[o[start]]
      if (abs(f[o[i]]-base) > 1e-12*max(1, base)) start <- i
      block[o[i]] <- start
    }
    lp <- pf(f, D, d0, lower.tail=FALSE, log.p=TRUE)
    prob <- exp(pmin(0, lp-log((n-rank(block)+.5)/n)))
    desc <- order(-f)
    if (is.infinite(d0)) {
      prior <- ifelse(prob < 1, prob*n*D, Inf)
      prior[desc] <- cummax(prior[desc])
      prior <- ave(prior, block, FUN=min)
    } else {
      outlier <- 0
      if (min(lp) >= -1e12 && min(lp) < 0) {
        outlier <- max(1e-6, log(.5)*d0/min(lp))
        tail <- pf(max(f), D, outlier, lower.tail=FALSE, log.p=TRUE)
        if (is.finite(tail) && tail < -1e-12) outlier <- log(.5)*outlier/tail
      }
      raw <- (prob*d0 + (1-prob)*outlier)[desc]
      running <- cumsum(raw)/seq_len(n)
      k <- which.min(running)
      raw[seq_len(k)] <- running[k]
      prior <- numeric(n)
      prior[desc] <- cummax(raw)
      prior <- ave(prior, block, FUN=mean)
    }
  } else prior <- rep(d0, n)
  weight <- if (target < 0) 0 else if (target == 0) d0 else prior[target]
  c(min(weight, 50), s0)
}
"""


def _eb_sample(ratio, df, mask, index, upper):
    """Capture the training sample, target membership and interpolation endpoints."""
    from .huber_nb import _qf_scalar, smyth_eb_parameters

    x = ratio[mask]
    d = np.maximum(np.broadcast_to(df, mask.shape)[mask], 1.)
    target = int(mask[:index+1].sum()) if mask[index] else (-1 if ratio[index] >= upper else 0)
    grid = ()
    if len(x) >= 10 and np.ptp(d) > 1e-6 * d.max() and np.median(x) > 0:
        d0, _, infinite = smyth_eb_parameters(np.maximum(x, np.median(x)*1e-12), d)
        d0 = math.inf if infinite else d0
        grid = (math.log(max(_qf_scalar(1e-12, d.max(), d0), 1e-30)),
                math.log(max(_qf_scalar(1-1e-12, d.max(), d0), 1e-20)))
    return tuple(map(float, x)), tuple(map(float, d)), target, grid


def _bulk_eb_sample(data, gene, se):
    if data is None:
        return None
    rows = data.get("rows")
    i = gene if rows is None else int(np.searchsorted(rows, gene))
    if rows is not None and (i >= len(rows) or rows[i] != gene):
        return None
    if "layouts" in data:
        data = data["layouts"].get(i)
    if data is None or not data["apply"][i]:
        return None
    contrast = _eb_sample(data["ratio"], data["df"], data["fit"], i, 1e3)
    residual = None
    if "log_inputs" in data:
        residual = _eb_sample(*data["log_inputs"], i, 1e4)
    local = None
    if data["strata"] is not None:
        train = data["fit"] & (data["strata"] == data["strata"][i])
        if train.sum() >= 2 and not np.array_equal(train, data["fit"]):
            local = _eb_sample(data["ratio"], data["df"], train, i, 1e3)
    return (contrast, residual, local, float(data["df"][i]), float(data["var"][i]),
            float(data["model"][i]), float(data["floor"][i]), float(data["units"]), se)


def _render_robust_eb_r(receipt):
    if receipt.eb_sample is None:
        return ""
    contrast, residual, local, df_raw, raw, model, floor, units, se = receipt.eb_sample
    lines = [_ROBUST_EB_R]
    for name, sample in (("contrast", contrast), ("residual", residual), ("stratum", local)):
        if sample is None:
            continue
        ratios, dfs, target, grid = sample
        lines.append(f"{name} <- robust_prior({_fmt_r_float_list(ratios)},\n"
                     f"  {_fmt_r_float_list(dfs)}, {int(target)}, {_fmt_r_float_list(grid)})")
    lines.append("df_prior <- min(contrast[1], residual[1])" if residual else "df_prior <- contrast[1]")
    lines.append("s0 <- stratum[2]" if local else "s0 <- contrast[2]")
    lines.extend([
        f"df_post <- {df_raw:.17g} + df_prior",
        f"v_post <- ({df_raw:.17g} * {raw:.17g} + df_prior * s0 * {model:.17g}) / df_post",
        f"se_comp <- sqrt(max(1e-18, {floor:.17g}, v_post)) * {units:.17g}",
        f"stopifnot(isTRUE(all.equal(se_comp, {se:.17g}, tolerance=1e-6)))",
        'cat(sprintf("se_comp=%.15g\\n", se_comp))',
        f"stopifnot(isTRUE(all.equal(df_post, {receipt.df:.17g}, tolerance=1e-6)))",
        'cat(sprintf("df_prior=%.15g df_post=%.15g\\n", df_prior, df_post))',
    ])
    return "\n".join(lines) + "\n"


def render_replay_r(receipt: FeatureMathReceipt) -> str:
    """Render a copy-pasteable base-R replay snippet (zero external R packages).

    Never echoes Python's precomputed ``receipt.p_exact``; non-exact two-arm designs
    execute real independent Monte Carlo permutations inside R.
    """
    scores_r = _fmt_r_float_list(receipt.donor_scores)

    if receipt.design_type == "two_arm" and receipt.arm_labels is not None:
        arm_r = "c(" + ", ".join(str(int(a)) for a in receipt.arm_labels) + ")"
        lines = [
            f"s <- {scores_r}",
            f"arm <- {arm_r}",
            "n1 <- sum(arm == 1L); n0 <- sum(arm == 0L); N <- length(s)",
            "all_fin <- all(is.finite(s))",
            "if (all_fin) {",
            "  mx_raw <- max(abs(s)); vs <- if (mx_raw > 0) s / mx_raw else rep(0, N)",
            "  m0 <- sum(vs / N); r <- vs - m0; cc <- r - sum(r / N)",
            "  diff_sc <- mean(r[arm == 1L]) - mean(r[arm == 0L]); diff_obs <- diff_sc * mx_raw",
            "  ss <- sum((r[arm == 1L] - mean(r[arm == 1L]))^2) + sum((r[arm == 0L] - mean(r[arm == 0L]))^2)",
            "  se_sc <- if (N > 2L) sqrt((ss / (N - 2L)) * (1 / n0 + 1 / n1)) else 0",
            "  stat <- if (se_sc > 0) diff_sc / se_sc else if (diff_sc != 0) sign(diff_sc) * Inf else 0",
            "  t_obs <- (if (n1 <= n0) sum(cc[arm == 1L]) else -sum(cc[arm == 0L])) * mx_raw; mx <- max(abs(cc))",
            "} else { diff_obs <- NA_real_; se_sc <- NA_real_; stat <- NA_real_; t_obs <- NA_real_; mx <- NA_real_ }",
        ]
        if receipt.two_arm_studentized:
            lines.extend(
                [
                    "welch_p <- function(u_vec, ix1) {",
                    "  u1 <- u_vec[ix1]; u0 <- u_vec[-ix1]; m1 <- mean(u1); m0 <- mean(u0); d <- abs(m1 - m0)",
                    "  v1 <- sum((u1 - m1)^2) / (length(u1) - 1L); v0 <- sum((u0 - m0)^2) / (length(u0) - 1L)",
                    "  a1 <- v1 / length(u1); a0 <- v0 / length(u0); vd <- a1 + a0",
                    "  if (vd <= 1e-28) return(if (d > 1e-14) 0 else 1)",
                    "  dd <- (a1 * a1) / (length(u1) - 1L) + (a0 * a0) / (length(u0) - 1L)",
                    "  nu <- max(if (dd > 1e-300) (vd * vd) / dd else max(length(u_vec) - 2L, 1L), 1)",
                    "  2 * pt(-d / sqrt(vd), df = nu)",
                    "}",
                ]
            )
            if receipt.is_exact:
                lines.extend(
                    [
                        "M <- choose(N, min(n0, n1))",
                        "if (!all_fin) { b_strict <- 0L; b_tie <- 0L; p_exact <- NA_real_; p_mid <- NA_real_ } else if (mx == 0) { b_strict <- 0L; b_tie <- as.integer(M); p_exact <- 1; p_mid <- 0.5 } else {",
                        "  u <- cc / mx; p_obs_w <- welch_p(u, which(arm == 1L)); tol <- 1e-12 * p_obs_w",
                        "  vals <- apply(combn(seq_len(N), n1), 2L, function(ix) welch_p(u, ix))",
                        "  lt <- vals < p_obs_w - tol; le <- vals <= p_obs_w + tol",
                        "  b_strict <- sum(lt); b_tie <- sum(le & !lt)",
                        "  p_exact <- (b_strict + b_tie) / M; p_mid <- (b_strict + 0.5 * b_tie) / M",
                        "}",
                        'cat(sprintf("stat=%.15g diff=%.15g b=%.0f/%.0f p_exact=%.15g\\n", stat, diff_obs, as.numeric(b_strict + b_tie), as.numeric(M), p_exact))',
                    ]
                )
            else:
                lines.extend(
                    [
                        "B_r <- 10000L; set.seed(20261215L)",
                        "if (!all_fin) { b_ge_r <- NA_integer_; p_mc_r <- NA_real_ } else if (mx == 0) { b_ge_r <- B_r; p_mc_r <- 1 } else {",
                        "  u <- cc / mx; p_obs_w <- welch_p(u, which(arm == 1L)); tol <- 1e-12 * p_obs_w",
                        "  b_ge_r <- sum(replicate(B_r, welch_p(u, sample.int(N, n1, replace = FALSE)) <= p_obs_w + tol))",
                        "  p_mc_r <- (b_ge_r + 1) / (B_r + 1)",
                        "}",
                        'cat(sprintf("stat=%.15g diff=%.15g mc_draws_r=%d p_mc_r=%.15g\\n", stat, diff_obs, B_r, p_mc_r))',
                    ]
                )
            return _render_robust_eb_r(receipt) + "\n".join(lines)

        if receipt.is_exact:
            lines.extend(
                [
                    "k <- min(n0, n1); M <- choose(N, k)",
                    "if (!all_fin) { b_strict <- 0L; b_tie <- 0L; p_exact <- NA_real_; p_mid <- NA_real_ } else if (mx == 0) { b_strict <- 0L; b_tie <- as.integer(M); p_exact <- 1; p_mid <- 0.5 } else {",
                    "  u <- cc / mx; au <- abs(sum(u[arm == if (n1 <= n0) 1L else 0L])); tol <- 1e-12 * max(max(abs(u)), au)",
                    "  vals <- abs(combn(u, k, sum))",
                    "  b_strict <- sum(vals > au + tol); b_tie <- sum(abs(vals - au) <= tol)",
                    "  p_exact <- (b_strict + b_tie) / M; p_mid <- (b_strict + 0.5 * b_tie) / M",
                    "}",
                    'cat(sprintf("stat=%.15g diff=%.15g b=%.0f/%.0f p_exact=%.15g\\n", stat, diff_obs, as.numeric(b_strict + b_tie), as.numeric(M), p_exact))',
                ]
            )
        else:
            lines.extend(
                [
                    "B_r <- 10000L; set.seed(20261215L); k <- min(n0, n1)",
                    "if (!all_fin) { b_ge_r <- NA_integer_; p_mc_r <- NA_real_ } else if (mx == 0) { b_ge_r <- B_r; p_mc_r <- 1 } else {",
                    "  u <- cc / mx; au <- abs(sum(u[arm == if (n1 <= n0) 1L else 0L])); tol <- 1e-12 * max(max(abs(u)), au)",
                    "  b_ge_r <- sum(replicate(B_r, abs(sum(sample(u, k, replace = FALSE))) >= au - tol))",
                    "  p_mc_r <- (b_ge_r + 1) / (B_r + 1)",
                    "}",
                    'cat(sprintf("stat=%.15g diff=%.15g mc_draws_r=%d p_mc_r=%.15g\\n", stat, diff_obs, B_r, p_mc_r))',
                ]
            )
        return _render_robust_eb_r(receipt) + "\n".join(lines)

    lines = [
        f"s <- {scores_r}",
        "all_fin <- all(is.finite(s)); P <- length(s); a <- abs(s)",
        "mx <- if (all_fin && P > 0L) max(a) else NA_real_",
        "u <- if (all_fin && mx > 0) s / mx else rep(0, P)",
        "t_obs <- if (all_fin) sum(s) else NA_real_; stat <- if (!all_fin) NA_real_ else if (mx > 0) sum(u) / sqrt(sum(u^2)) else 0",
    ]
    if receipt.is_exact:
        lines.extend(
            [
                "M <- bitwShiftL(1L, P - 1L)",
                "if (!all_fin) { b_strict <- 0L; b_tie <- 0L; p_exact <- NA_real_; p_mid <- NA_real_ } else if (mx == 0) { b_strict <- 0L; b_tie <- M; p_exact <- 1; p_mid <- 0.5 } else {",
                "  au <- abs(sum(u)); tol <- 1e-12 * sum(abs(u))",
                "  grid <- as.matrix(expand.grid(replicate(P - 1L, c(1, -1), simplify = FALSE)))",
                "  fl <- abs(u[1L] + as.numeric(grid %*% u[-1L]))",
                "  b_strict <- sum(fl > au + tol); b_tie <- sum(abs(fl - au) <= tol)",
                "  p_exact <- (b_strict + b_tie) / M; p_mid <- (b_strict + 0.5 * b_tie) / M",
                "}",
            ]
        )
    lines.extend(
        [
            "tsum_r <- function(a0, b0) { sv <- a0 + b0; bb <- sv - a0; c(sv, (a0 - (sv - bb)) + (b0 - bb)) }",
            "dd_add_r <- function(ch, cl, xv) { p <- tsum_r(ch, xv); tsum_r(p[1L], p[2L] + cl) }",
            "spa_int <- function(nz, tu, S1, gap, pf) {",
            "  S2 <- sum(nz^2)",
            "  if (tu / sqrt(S2) < 1e-4) {",
            "    z0 <- tu / sqrt(S2); k4 <- -2 * sum(nz^4) / (S2^2)",
            "    return(min(1, max(pf, 2 * (pnorm(-z0) + dnorm(z0) * (k4 / 24) * (z0^3 - 3 * z0)))))",
            "  }",
            "  sc <- min(nz[nz >= gap / (2 * length(nz))]); lo <- max(tu / S2, 0.5 / max(nz) * log((S1 + tu) / gap)); hi <- max(lo * (1 + 1e-12), 0.5 / sc * log(4.01 * S1 / gap)); z <- lo; ug <- tu > 0.5 * S1",
            "  ev_r <- function(zv) { v <- zv * nz; sm <- v < 0.5; md <- (!sm) & (v <= 350); th_s <- tanh(ifelse(sm, v, 0)); e_m <- exp(-2 * ifelse(md, v, 1)); iv <- 1 / (1 + e_m); th <- ifelse(sm, th_s, ifelse(md, (1 - e_m) * iv, 1)); om <- ifelse(sm, 1 - th_s, ifelse(md, 2 * e_m * iv, 0)); s2 <- ifelse(sm, 1 - th_s^2, ifelse(md, 4 * e_m * iv^2, 0)); c(sum(nz * th), sum(nz * om), sum(nz^2 * s2)) }",
            "  for (it in 1:100) { e <- ev_r(z); kp <- e[1L]; dl <- e[2L]; kpp <- e[3L]; fv <- if (ug) gap - dl else kp - tu; if (abs(fv) <= 1e-13 * min(tu, gap) || (hi - lo) <= 1e-14 * max(1e-300, z)) break; if (fv < 0) lo <- z else hi <- z; zn <- if (kpp > 1e-300) z - fv / kpp else 0.5 * (lo + hi); z <- if (is.finite(zn) && zn > lo && zn < hi) zn else 0.5 * (lo + hi) }",
            "  e <- ev_r(z); kp <- e[1L]; dl <- e[2L]; kpp <- e[3L]; rem <- if (ug) dl - gap else tu - kp",
            "  v <- z * nz; vs <- ifelse(v < 0.1, v, 0); vc <- pmin(v, 350); e2 <- ifelse(v <= 350, exp(-2 * vc), 0)",
            "  R <- max(0, sum(ifelse(v < 0.1, vs * tanh(vs) - log1p(2 * sinh(0.5 * vs)^2), log(2) - log1p(e2) - 2 * vc * e2 / (1 + e2))) + z * rem)",
            "  w <- sqrt(2 * R); u_lr <- z * sqrt(max(0, kpp))",
            "  p2 <- if (u_lr <= 1e-300) 1 else if (w <= 25) 2 * (pnorm(-w) - dnorm(w) * (1 / w - 1 / u_lr)) else exp(-0.5 * w^2 - 0.5 * log(2 * pi) + log(max(1e-300, 1 / u_lr - (1 - (3 - (15 - 105 / w^2) / w^2) / w^2) / w^3)) + log(2))",
            "  min(1, max(pf, p2))",
            "}",
            "ex1s_r <- function(rd, cv, tc) {",
            "  m <- length(rd); if (m == 0L) return(if (cv <= tc) 1 else 0)",
            "  rs <- sum(rd); if (cv > rs + tc) return(0); if (cv <= -rs + tc) return(1)",
            "  if (m == 1L) return(0.5 * (as.numeric(rd[1L] >= cv - tc) + as.numeric(-rd[1L] >= cv - tc)))",
            "  gr <- as.matrix(expand.grid(replicate(m - 1L, c(1, -1), simplify = FALSE)))",
            "  vv <- rd[1L] + as.numeric(gr %*% rd[-1L])",
            "  (sum(vv >= cv - tc) + sum(-vv >= cv - tc)) / (2^m)",
            "}",
            "spa1s_r <- function(rd, ch, cl, tc, dp = 0L) {",
            "  m <- length(rd); cv <- ch + cl; if (m == 0L) return(if (cv <= tc) 1 else 0)",
            "  rs <- sum(rd); if (cv > rs + tc) return(0); if (cv <= -rs + tc) return(1)",
            "  mxr <- rd[1L]; mnr <- rd[m]",
            "  if (mxr == mnr) return(pbinom(floor(0.5 * (m - (cv - tc) / mxr)), m, 0.5))",
            "  if (m <= 15L) return(ex1s_r(rd, cv, tc))",
            "  if (mxr - mnr <= 1e-11 * mxr) return(pbinom(floor(0.5 * (m - (cv - (tc + m * (mxr - mnr))) / mxr)), m, 0.5))",
            "  rst <- rs - mxr",
            "  if (mxr >= rst || (dp < 5L && mxr >= 0.5 * rst)) {",
            "    nd <- if (mxr >= rst) dp else dp + 1L",
            "    cp <- dd_add_r(ch, cl, -mxr); cm <- dd_add_r(ch, cl, mxr)",
            "    return(0.5 * (spa1s_r(rd[-1L], cp[1L], cp[2L], tc, nd) + spa1s_r(rd[-1L], cm[1L], cm[2L], tc, nd)))",
            "  }",
            "  if (abs(cv) <= tc) {",
            "    ti <- min(m, max(2L, 6L - dp))",
            "    if (dp < 5L && m >= 2L && (rd[ti] - mnr <= 1e-11 * mnr)) {",
            "      cp <- dd_add_r(ch, cl, -mxr); cm <- dd_add_r(ch, cl, mxr)",
            "      return(0.5 * (spa1s_r(rd[-1L], cp[1L], cp[2L], tc, dp + 1L) + spa1s_r(rd[-1L], cm[1L], cm[2L], tc, dp + 1L)))",
            "    }",
            "    return(0.5)",
            "  }",
            "  tv <- abs(cv); gv <- rs - tv",
            "  p1p <- if (gv <= tc) 2^(-m) else 0.5 * spa_int(rd, tv, rs, gv, 2^(1 - m))",
            "  if (cv > 0) min(1, max(2^(-m), p1p)) else min(1, max(0.5, 1 - p1p))",
            "}",
            "if (!all_fin) { p_spa <- NA_real_ } else if (mx == 0) { p_spa <- 1 } else {",
            "  n_pos <- sum(s > 0); n_neg <- sum(s < 0); pa <- n_pos + n_neg",
            "  s_pos <- sum(u[u > 0]); s_neg <- sum(-u[u < 0]); tu <- abs(sum(u)); S1 <- s_pos + s_neg; gap <- 2 * min(s_pos, s_neg)",
            "  pf <- if (pa >= 1L) 2^(1 - pa) else 1; nz <- abs(u); nz <- nz[nz > 0]; idx_m <- which.max(abs(u)); mx_u <- abs(u[idx_m]); rest_l1 <- sum(abs(u[-idx_m]))",
            "  top3_l2 <- if (pa >= 6L) sum(tail(sort(nz^2), 3L)) / max(sum(nz^2), 1e-300) else 0",
            "  if (tu == 0) { p_spa <- 1 } else if (pa <= 1L || n_pos == 0L || n_neg == 0L) { p_spa <- min(1, max(0, pf)) } else if (mx_u >= rest_l1) {",
            "    sgn_d <- if (s[idx_m] > 0) 1 else -1; n_ag <- if (sgn_d > 0) n_pos - 1L else n_neg - 1L",
            "    if (n_ag == 0L) { p_spa <- 1 } else {",
            "      cur <- sgn_d * s[-idx_m]; cur <- cur[cur != 0]; p_acc <- 0; w_m <- 1",
            "      repeat {",
            "        m <- length(cur); if (m == 0L) { p_acc <- p_acc + w_m; break }",
            "        np_c <- sum(cur > 0); nn_c <- m - np_c; ac <- abs(cur); ma <- max(ac); mi <- min(ac); im <- which.max(ac)",
            "        if (np_c == 0L) { p_acc <- p_acc + w_m; break }",
            "        if (nn_c == 0L) { p_acc <- p_acc + w_m * 2^(-m); break }",
            "        if (ma - mi <= 1e-11 * ma) { p_acc <- p_acc + w_m * pbinom(nn_c, m, 0.5); break }",
            "        uc <- cur / ma; ol1 <- sum(abs(uc[-im]))",
            "        if (1 > ol1) { if (cur[im] < 0) p_acc <- p_acc + 0.5 * w_m; w_m <- 0.5 * w_m; cur <- cur[-im]; next }",
            "        if (m <= 12L) { gr <- as.matrix(expand.grid(replicate(m, c(1, -1), simplify = FALSE))); sm <- as.numeric(gr %*% uc); tm <- sum(uc); p_acc <- p_acc + w_m * mean(sm >= tm - 1e-12 * sum(abs(uc))); break }",
            "        sp_r <- sum(uc[uc > 0]); sn_r <- sum(-uc[uc < 0]); tr <- sum(uc)",
            "        p1 <- if (tr == 0) 0.5 else { p2r <- spa_int(abs(uc), abs(tr), sp_r + sn_r, 2 * min(sp_r, sn_r), 2^(1 - m)); if (tr > 0) min(1, max(2^(-np_c), 0.5 * p2r)) else min(1, max(0.5, 1 - 0.5 * p2r)) }",
            "        p_acc <- p_acc + w_m * p1; break",
            "      }",
            "      p_spa <- min(1, max(pf, p_acc))",
            "    }",
            "  } else if (mx_u - min(nz) <= 1e-11 * mx_u) {",
            "    ko <- min(n_pos, n_neg); p_spa <- if (2L * ko + 1L >= pa) 1 else min(1, max(pf, 2 * pbinom(ko, pa, 0.5)))",
            "  } else if (mx_u >= 0.5 * rest_l1 || (pa >= 6L && top3_l2 >= 0.92)) {",
            "    u_nz <- u[u != 0]; u_desc <- u_nz[order(abs(u_nz), decreasing = TRUE)]; rd <- abs(u_desc)",
            "    ds <- 0; dc <- 0; for (uv in u_desc) { tmp <- ds + uv; dc <- dc + if (abs(ds) >= abs(uv)) (ds - tmp) + uv else (uv - tmp) + ds; ds <- tmp }",
            "    tp <- tsum_r(ds, dc); if (tp[1L] < 0 || (tp[1L] == 0 && tp[2L] < 0)) tp <- -tp",
            "    tc <- 1e-12 * sum(rd); a0 <- rd[1L]; rem_d <- rd[-1L]",
            "    c1 <- dd_add_r(tp[1L], tp[2L], -a0); c2 <- dd_add_r(tp[1L], tp[2L], a0)",
            "    p_spa <- min(1, max(pf, spa1s_r(rem_d, c1[1L], c1[2L], tc) + spa1s_r(rem_d, c2[1L], c2[2L], tc)))",
            "  } else { p_spa <- spa_int(nz, tu, S1, gap, pf) }",
            "}",
        ]
    )
    if receipt.is_exact:
        lines.append(
            'cat(sprintf("stat=%.15g b=%d/%d p_exact=%.15g p_spa=%.15g\\n", stat, b_strict + b_tie, M, p_exact, p_spa))'
        )
    else:
        lines.append("# Note: P > 18 skips exhaustive 2^(P-1) enumeration; replays deterministic stat and p_spa (spa_only).")
        lines.append(
            f'cat(sprintf("stat=%.15g mc_draws=%d p_spa=%.15g\\n", stat, {int(receipt.n_total)}L, p_spa))'
        )
    return _render_robust_eb_r(receipt) + "\n".join(lines)


# ---------------------------------------------------------------------------
# Receipt Generation & Markdown Formatting
# ---------------------------------------------------------------------------


def generate_feature_receipt(
    evidence: DonorEvidence,
    feature: int | str = 0,
    *,
    effect: float | None = None,
    se: float | None = None,
    stat: float | None = None,
    df: float | None = None,
    df_residual: float | None = None,
    df_prior: float | None = None,
    eb_mode: str | None = None,
    eb_sample: tuple | None = None,
    p_param: float | None = None,
    q_val: float | None = None,
    rv_cr2: float | None = None,
    gamma_star: float | None = None,
    gamma_scale: float | None = None,
    scale_test: bool = False,
    mu_scale_shift: float | None = None,
    lfc_threshold: float | None = None,
    scale_boundary_guarded: bool = False,
    exact_valid: bool | None = None,
    randomization_note: str | None = None,
    extra_warnings: Sequence[str] | None = None,
    max_flips: int = 131072,
    seed: int = 0,
    alpha: float = 0.05,
    n_tests: int | None = None,
    backend: str = "auto",
    studentized: bool | str = "auto",
) -> FeatureMathReceipt:
    """Generate a complete Layer 2 ``FeatureMathReceipt`` for one feature in ``DonorEvidence``.

    Parameters
    ----------
    evidence : DonorEvidence
        Per-donor evidence tensor (single-feature or multi-feature).
    feature : int or str, default 0
        Feature index or feature name inside ``evidence``.
    effect, se, stat, df, p_param : float, optional
        Optional parametric summary overrides (e.g. from GLM-NB / Precursor-LMM / Cox).
        When omitted, derived directly from ``evidence`` donor scores.
    q_val : float, optional
        Multiple-testing adjusted q-value (e.g. BH or IHW).
    rv_cr2 : float, optional
        Optional ``RV_CR2*`` omitted-confounder robustness value from ``quickmaffs.sensitivity``.
    max_flips : int, default 131072
        Maximum exact flips/permutations before switching to deterministic MC.
    seed : int, default 0
        Deterministic seed for MC mode.
    alpha : float, default 0.05
        Nominal significance level for diagnostic fragility / resolution warnings.
    n_tests : int, optional
        Total features tested in the study (used to warn on combinatorial BH resolution).
    backend : {"auto", "native", "python"}, default "auto"
        Execution backend for exact and SPA kernels.

    Returns
    -------
    FeatureMathReceipt
    """
    if not isinstance(evidence, DonorEvidence):
        raise TypeError(f"evidence must be a DonorEvidence instance, got {type(evidence).__name__}.")
    ev1 = evidence.select_feature(feature)
    assert ev1.feature_ids is not None
    assert ev1.n_obs is not None

    fid = ev1.feature_ids[0]
    P = ev1.n_donors
    scores = ev1.scores_soa[:, 0].copy()
    p_active = int(np.sum(scores != 0.0)) if np.all(np.isfinite(scores)) else 0
    n_obs_1d = ev1.n_obs[:, 0] if ev1.n_obs.ndim == 2 else ev1.n_obs
    beta_1d = None if ev1.beta_d is None else ev1.beta_d[:, 0]
    prec_1d = None if ev1.precision_d is None else ev1.precision_d[:, 0]

    # Exact randomization & SPA-CR2
    diff_obs_val: float | None = None
    two_arm_stud_val = False
    score_skew_val: float | None = None
    skew_warn_val = False
    if ev1.design_type == "two_arm":
        assert ev1.arm_labels is not None
        rand_res = exact_perm_2arm_cr2(
            scores,
            ev1.arm_labels,
            max_perms=max_flips,
            seed=seed,
            backend=backend,
            studentized=studentized,
        )
        t_obs_val = float(rand_res["t_obs"])
        diff_obs = float(rand_res["diff_obs"])
        diff_obs_val = diff_obs
        two_arm_stud_val = bool(rand_res.get("studentized", False))
        arm = ev1.arm_labels
        n1 = int(np.sum(arm == 1))
        n0 = P - n1
        all_fin = bool(np.all(np.isfinite(scores)))
        if all_fin:
            mx_raw = float(np.max(np.abs(scores)))
            _, rexp = math.frexp(mx_raw) if mx_raw > 0.0 else (0.0, 0)
            vs = np.ldexp(scores, -rexp)
            r_sc = vs - float(np.sum(vs / float(P)))
            ss = float(
                np.sum((r_sc[arm == 1] - np.mean(r_sc[arm == 1])) ** 2)
                + np.sum((r_sc[arm == 0] - np.mean(r_sc[arm == 0])) ** 2)
            )
            se_default = math.ldexp(math.sqrt((ss / (P - 2)) * (1.0 / n0 + 1.0 / n1)), rexp) if P > 2 else 0.0
            if se_default > 0.0:
                score_stat_val = diff_obs / se_default
            elif diff_obs != 0.0:
                score_stat_val = math.copysign(math.inf, diff_obs)
            else:
                score_stat_val = 0.0
        else:
            se_default = math.nan
            score_stat_val = math.nan
        eff_default = diff_obs
        df_default = float(max(P - 2, 1))
        if P > 2 and math.isfinite(score_stat_val):
            p_param_default = float(t_sf_two_sided(score_stat_val, df_default))
        elif P > 2 and math.isinf(score_stat_val):
            p_param_default = 0.0
        elif not all_fin:
            p_param_default = math.nan
        else:
            p_param_default = 1.0
        p_spa_val: float | None = None
        spa_zeta_val: float | None = None
        spa_sat = False
        arm_tuple: tuple[int, ...] | None = tuple(int(a) for a in arm.tolist())
    else:
        rand_res = exact_signflip_cr2(
            scores, max_flips=max_flips, seed=seed, backend=backend
        )
        spa_res = spa_signflip_cr2(scores, backend=backend)
        t_obs_val = float(rand_res["t_obs"])
        all_fin = bool(np.all(np.isfinite(scores)))
        if all_fin:
            mx = float(np.max(np.abs(scores)))
            if mx > 0.0:
                _, sexp = math.frexp(mx)
                u_s = np.ldexp(scores, -sexp)
                q_u = float(np.sum(u_s * u_s))
                t_u = float(np.sum(u_s))
                se_score = math.ldexp(math.sqrt(q_u), sexp)
                score_stat_val = t_u / math.sqrt(q_u)
            else:
                q_u = 0.0
                t_u = 0.0
                se_score = 0.0
                score_stat_val = 0.0
        else:
            q_u = math.nan
            t_u = math.nan
            se_score = math.nan
            score_stat_val = math.nan
        eff_default = t_obs_val
        se_default = se_score
        df_default = float(max(P - 1, 1))
        if P >= 2 and p_active >= 2 and all_fin:
            denom_sq = float(P) * q_u - t_u * t_u
            if denom_sq > 0.0:
                t_stud = math.sqrt(float(P - 1)) * t_u / math.sqrt(denom_sq)
                p_param_default = float(t_sf_two_sided(t_stud, float(P - 1)))
            elif t_u != 0.0:
                p_param_default = 0.0
            else:
                p_param_default = 1.0
        elif all_fin:
            p_param_default = float(2.0 * norm_sf(abs(score_stat_val)))
        else:
            p_param_default = math.nan
        p_spa_val = float(spa_res["p_spa"])
        spa_zeta_val = float(spa_res["zeta_hat"])
        spa_sat = bool(spa_res["saturated"])
        score_skew_val = float(rand_res["score_skewness"])
        skew_warn_val = bool(rand_res["skew_warning"])
        arm_tuple = None

    eff_final = eff_default if effect is None else float(effect)
    se_final = se_default if se is None else float(se)
    if stat is not None:
        stat_final = float(stat)
    elif effect is not None or se is not None:
        stat_final = (
            eff_final / se_final
            if (math.isfinite(se_final) and se_final > 0.0)
            else (math.nan if not math.isfinite(eff_final) else 0.0)
        )
    else:
        stat_final = score_stat_val
    df_final = df_default if df is None else float(df)
    if p_param is not None:
        p_param_final = float(p_param)
    elif effect is not None or se is not None or stat is not None or df is not None:
        if math.isfinite(stat_final) and math.isfinite(df_final) and df_final > 0.0:
            p_param_final = float(t_sf_two_sided(stat_final, df_final))
        elif math.isfinite(stat_final):
            p_param_final = float(2.0 * norm_sf(abs(stat_final)))
        else:
            p_param_final = math.nan
    else:
        p_param_final = p_param_default

    # Leave-one-donor-out ledger
    loo_res = leave_one_donor_out(
        ev1,
        method="auto",
        max_flips=max_flips,
        seed=seed,
        backend=backend,
        studentized=studentized,
    )
    ledger_rows: list[DonorLedgerRow] = []
    for d in range(P):
        ledger_rows.append(
            DonorLedgerRow(
                donor_id=ev1.donor_ids[d],
                n_obs=int(n_obs_1d[d]),
                beta_d=None if beta_1d is None else float(beta_1d[d]),
                precision_d=None if prec_1d is None else float(prec_1d[d]),
                orth_score=float(scores[d]),
                loo_stat=float(loo_res["loo_stat"][d, 0]),
                loo_p=float(loo_res["loo_p"][d, 0]),
                influence_pct=float(loo_res["influence_pct"][d, 0]),
            )
        )

    p_exact_val = float(rand_res["p_exact"])
    p_mid_val = float(rand_res["p_mid"])
    b_strict_val = int(rand_res["b_strict"])
    b_tie_val = int(rand_res["b_tie"])
    n_total_val = int(rand_res["n_total"])
    is_exact_val = bool(rand_res["is_exact"])
    p_floor_val = float(rand_res["p_floor"])
    max_inf = float(loo_res["max_abs_influence_pct"][0])
    loo_max_p = float(loo_res["loo_max_p"][0])
    sign_conc = float(loo_res["sign_concordance"][0])

    # Explicit assumptions and audit warnings (Receipt 01 Section 3)
    assumptions = [
        f"Independent biological units: {P} donors/clusters treated as independent under H0.",
        "Nuisance-orthogonalized score invariance: nuisance fits and normalization offsets are label-blind or CR2-orthogonalized.",
    ]
    if ev1.design_type == "two_arm":
        if two_arm_stud_val:
            assumptions.append(
                "Two-arm Welch-Satterthwaite studentized permutation (Chung & Romano 2013): finite-sample exact under homoskedastic exchangeability and asymptotically calibrated under Behrens-Fisher heteroskedasticity (extreme variance ratios at tiny arms min(n0, n1) <= 3 may still exhibit finite-sample distortion)."
            )
        else:
            assumptions.append(
                "Two-arm exchangeability: sample scores are exchangeable across arms under H0 (homoskedastic when arm sizes differ)."
            )
    else:
        assumptions.append(
            "Conditional sign-flip symmetry: under H0, each donor score s_d is symmetric around zero conditional on |s_d|."
        )

    warnings_list: list[str] = []
    if math.isfinite(p_floor_val) and p_floor_val > alpha:
        warnings_list.append(
            f"Combinatorial resolution ceiling: minimum achievable p_exact={p_floor_val:.4g} exceeds alpha={alpha:.4g}."
        )
    if n_tests is not None and n_tests > 1 and math.isfinite(p_floor_val) and p_floor_val > alpha / float(n_tests):
        warnings_list.append(
            f"Multiplicity granularity notice: p_floor={p_floor_val:.4g} exceeds alpha/G={alpha / float(n_tests):.4g}; "
            "report p_exact alongside moderated parametric p_param."
        )
    if math.isfinite(max_inf) and max_inf > 50.0:
        warnings_list.append(
            f"Single-donor dominance flag: one donor accounts for {max_inf:.1f}% (> 50%) of total score mass."
        )
    if math.isfinite(p_exact_val) and p_exact_val <= alpha and math.isfinite(loo_max_p) and loo_max_p > alpha:
        warnings_list.append(
            f"Leave-one-donor-out sensitivity: worst-case LOO p={loo_max_p:.4g} crosses alpha={alpha:.4g}."
        )
    if ev1.design_type == "two_arm" and arm_tuple is not None and not two_arm_stud_val:
        n1_c = sum(arm_tuple)
        n0_c = P - n1_c
        if n0_c != n1_c:
            warnings_list.append(
                f"Unbalanced two-arm design ({n0_c} vs {n1_c}): verify homoskedasticity before relying on unstudentized label permutation."
            )
    if skew_warn_val and score_skew_val is not None and math.isfinite(score_skew_val):
        warnings_list.append(
            f"Small-cluster score skewness flag: |score_skewness|={abs(score_skew_val):.2f} > 1.0 at P={P} (<= 12); "
            "conditional sign-flip symmetry under H0 may be violated."
        )

    if rv_cr2 is not None and math.isfinite(float(rv_cr2)) and float(rv_cr2) < 0.05:
        warnings_list.append(
            f"Epistemic CR2 leverage sensitivity (RV_CR2*={float(rv_cr2):.4f} on [0, 1] scale; 0=fragile, 1=immune): "
            f"a worst-case CR2 leverage-targeting omitted confounder explaining {100.0 * float(rv_cr2):.2f}% of residual "
            f"treatment and outcome variance could push p > {alpha:.4g} (much stricter than point-estimate RV when arm/depth leverage is imbalanced)."
        )

    if extra_warnings:
        for _w in extra_warnings:
            if _w:
                warnings_list.append(str(_w))

    r_mode_val = _expected_r_replay_mode(ev1.design_type, is_exact_val)
    df_res_opt = None if df_residual is None else float(df_residual)
    df_pri_opt = None if df_prior is None else float(df_prior)
    gs_opt = None if gamma_star is None else float(gamma_star)
    gsc_opt = None if gamma_scale is None else float(gamma_scale)
    ev_meta = ev1.metadata if isinstance(ev1.metadata, Mapping) else {}
    exact_valid_opt: bool | None = (
        bool(exact_valid)
        if exact_valid is not None
        else (
            bool(ev_meta["exact_valid"])
            if "exact_valid" in ev_meta and ev_meta["exact_valid"] is not None
            else (False if ev1.design_type == "cr2" else None)
        )
    )
    rand_note_opt: str | None = (
        str(randomization_note)
        if randomization_note
        else (str(ev_meta["randomization_note"]) if ev_meta.get("randomization_note") else None)
    )
    mu_sh_opt = None if mu_scale_shift is None else float(mu_scale_shift)
    lfc_thr_opt = None if lfc_threshold is None else float(lfc_threshold)

    # Construct draft receipt first to render replay strings from exact canonical fields
    draft = FeatureMathReceipt(
        feature_id=fid,
        modality=ev1.modality,
        design_type=ev1.design_type,
        n_donors=P,
        n_active_donors=p_active,
        effect=eff_final,
        se=se_final,
        stat=stat_final,
        score_stat=score_stat_val,
        df=df_final,
        p_param=p_param_final,
        p_exact=p_exact_val,
        p_mid=p_mid_val,
        p_spa=p_spa_val,
        q_val=None if q_val is None else float(q_val),
        rv_cr2=None if rv_cr2 is None else float(rv_cr2),
        t_obs=t_obs_val,
        b_strict=b_strict_val,
        b_tie=b_tie_val,
        n_total=n_total_val,
        is_exact=is_exact_val,
        p_floor=p_floor_val,
        spa_zeta_hat=spa_zeta_val,
        spa_saturated=spa_sat,
        seed=int(seed),
        arm_labels=arm_tuple,
        donor_scores=tuple(float(v) for v in scores.tolist()),
        donor_ledger=tuple(ledger_rows),
        max_donor_influence_pct=max_inf,
        loo_max_p=loo_max_p,
        sign_concordance=sign_conc,
        assumptions=tuple(assumptions),
        warnings=tuple(warnings_list),
        replay_python="",
        replay_r="",
        verification_scope="cluster_score_replay",
        verifies_raw_estimator=False,
        r_replay_mode=r_mode_val,
        diff_obs=diff_obs_val,
        two_arm_studentized=two_arm_stud_val,
        score_skewness=score_skew_val,
        skew_warning=skew_warn_val,
        df_residual=df_res_opt,
        df_prior=df_pri_opt,
        eb_mode=eb_mode, eb_sample=eb_sample,
        gamma_star=gs_opt,
        gamma_scale=gsc_opt,
        exact_valid=exact_valid_opt,
        randomization_note=rand_note_opt,
        scale_test=bool(scale_test),
        mu_scale_shift=mu_sh_opt,
        lfc_threshold=lfc_thr_opt,
        scale_boundary_guarded=bool(scale_boundary_guarded),
    )
    py_code = render_replay_python(draft)
    r_code = render_replay_r(draft)
    return FeatureMathReceipt(
        feature_id=draft.feature_id,
        modality=draft.modality,
        design_type=draft.design_type,
        n_donors=draft.n_donors,
        n_active_donors=draft.n_active_donors,
        effect=draft.effect,
        se=draft.se,
        stat=draft.stat,
        score_stat=draft.score_stat,
        df=draft.df,
        p_param=draft.p_param,
        p_exact=draft.p_exact,
        p_mid=draft.p_mid,
        p_spa=draft.p_spa,
        q_val=draft.q_val,
        rv_cr2=draft.rv_cr2,
        t_obs=draft.t_obs,
        b_strict=draft.b_strict,
        b_tie=draft.b_tie,
        n_total=draft.n_total,
        is_exact=draft.is_exact,
        p_floor=draft.p_floor,
        spa_zeta_hat=draft.spa_zeta_hat,
        spa_saturated=draft.spa_saturated,
        seed=draft.seed,
        arm_labels=draft.arm_labels,
        donor_scores=draft.donor_scores,
        donor_ledger=draft.donor_ledger,
        max_donor_influence_pct=draft.max_donor_influence_pct,
        loo_max_p=draft.loo_max_p,
        sign_concordance=draft.sign_concordance,
        assumptions=draft.assumptions,
        warnings=draft.warnings,
        replay_python=py_code,
        replay_r=r_code,
        verification_scope=draft.verification_scope,
        verifies_raw_estimator=draft.verifies_raw_estimator,
        r_replay_mode=draft.r_replay_mode,
        diff_obs=draft.diff_obs,
        two_arm_studentized=draft.two_arm_studentized,
        score_skewness=draft.score_skewness,
        skew_warning=draft.skew_warning,
        df_residual=draft.df_residual,
        df_prior=draft.df_prior,
        eb_mode=draft.eb_mode, eb_sample=draft.eb_sample,
        gamma_star=draft.gamma_star,
        gamma_scale=draft.gamma_scale,
        exact_valid=draft.exact_valid,
        randomization_note=draft.randomization_note,
        scale_test=draft.scale_test,
        mu_scale_shift=draft.mu_scale_shift,
        lfc_threshold=draft.lfc_threshold,
        scale_boundary_guarded=draft.scale_boundary_guarded,
    )


def format_receipt_markdown(
    receipt: FeatureMathReceipt,
    *,
    max_ledger_rows: int | None = None,
) -> str:
    """Format a ``FeatureMathReceipt`` as clean, auditable GitHub-Flavored Markdown."""
    mode_str = "Exact Combinatorial" if receipt.is_exact else f"Deterministic MC (seed={receipt.seed})"
    if receipt.exact_valid is False:
        design_mode_str = f"Conditional Score Sign-Flip Diagnostic; {mode_str}"
    else:
        design_mode_str = mode_str
    b_ge = receipt.b_strict + receipt.b_tie
    count_str = (
        f"{b_ge} / {receipt.n_total} (strict={receipt.b_strict}, tie={receipt.b_tie})"
        if receipt.is_exact
        else f"({b_ge} + 1) / ({receipt.n_total} + 1)"
    )

    if receipt.scale_test:
        sc_parts: list[str] = []
        if receipt.gamma_scale is not None and math.isfinite(receipt.gamma_scale):
            sc_parts.append(f"gamma_scale={_fmt_num(receipt.gamma_scale)}")
        if receipt.mu_scale_shift is not None and math.isfinite(receipt.mu_scale_shift):
            sc_parts.append(f"mu_scale_shift={_fmt_num(receipt.mu_scale_shift)}")
        if receipt.lfc_threshold is not None and math.isfinite(receipt.lfc_threshold):
            sc_parts.append(f"lfc_threshold={_fmt_num(receipt.lfc_threshold)}")
        sc_desc = f"{', '.join(sc_parts)}; " if sc_parts else ""
        stat_note = (
            f"Scale-propagated composite stat ({sc_desc}Student-t/Gaussian convolution; "
            f"unmoderated length-P score replay stat: `{_fmt_num(receipt.score_stat)}`)"
        )
    elif (
        math.isfinite(receipt.stat)
        and math.isfinite(receipt.score_stat)
        and abs(receipt.stat - receipt.score_stat) > 1e-6 * max(1.0, abs(receipt.stat), abs(receipt.score_stat))
    ):
        stat_note = (
            f"Primary model Wald/CR2 stat (unmoderated length-P score replay stat: "
            f"`{_fmt_num(receipt.score_stat)}`)"
        )
    else:
        stat_note = f"Score replay stat: `{_fmt_num(receipt.score_stat)}`"

    df_tol = 1e-9 * max(1.0, abs(receipt.df) if math.isfinite(receipt.df) else 1.0)
    if (
        receipt.df_residual is not None
        and math.isfinite(receipt.df_residual)
        and receipt.df_prior is not None
        and math.isfinite(receipt.df_prior)
        and receipt.df_prior > df_tol
        and math.isfinite(receipt.df)
        and abs((receipt.df_residual + receipt.df_prior) - receipt.df) <= max(df_tol, 1e-6 * max(1.0, abs(receipt.df)))
    ):
        df_note = (
            f"Effective df = df_res (`{_fmt_num(receipt.df_residual)}`) + "
            f"EB df increment (`{_fmt_num(receipt.df_prior)}`)"
        )
    elif (
        receipt.df_residual is not None
        and math.isfinite(receipt.df_residual)
        and math.isfinite(receipt.df)
        and abs(receipt.df - receipt.df_residual) <= df_tol
    ):
        df_note = f"Effective df = df_res (`{_fmt_num(receipt.df_residual)}`; Bell-McCaffrey CR2 / HC2, no EB df added)"
    elif (
        receipt.df_residual is not None
        and math.isfinite(receipt.df_residual)
        and math.isfinite(receipt.df)
        and receipt.df < receipt.df_residual - df_tol
    ):
        df_s = _fmt_num(receipt.df)
        dfr_s = _fmt_num(receipt.df_residual)
        if df_s == dfr_s:
            df_s = _fmt_num(receipt.df, digits=9)
            dfr_s = _fmt_num(receipt.df_residual, digits=9)
        df_note = (
            f"Effective df (`{df_s}`) capped below raw CR2/HC2 df_res "
            f"(`{dfr_s}`) by small-arm / stability guard"
        )
    elif math.isfinite(receipt.df) and receipt.df > max(receipt.n_donors - 1, 0) + 1e-6:
        if str(receipt.modality).startswith("spatial"):
            df_note = (
                "Effective df (median per-donor within-section spatial residual df; "
                "exceeds P-1 via within-donor spatial degrees of freedom)"
            )
        else:
            df_note = (
                "Effective df (includes across-feature empirical Bayes df moderation; "
                "exceeds P-1 via variance borrowing)"
            )
    else:
        df_note = "Effective df"

    p_exact_label = (
        "Conditional Sign-Flip `p_exact`" if receipt.exact_valid is False else "Exact Randomization `p_exact`"
    )
    p_mid_label = (
        "Conditional Mid-p `p_mid`" if receipt.exact_valid is False else "Exact Mid-p `p_mid`"
    )
    p_exact_note = (
        f"Conditional score sign-flip (not design-exact); count `{count_str}`, floor `{_fmt_num(receipt.p_floor, sci=True)}`"
        if receipt.exact_valid is False
        else f"Count `{count_str}`, floor `{_fmt_num(receipt.p_floor, sci=True)}`"
    )

    lines = [
        f"# Feature Math Receipt: `{receipt.feature_id}`",
        "",
        f"- **Modality:** `{receipt.modality}`",
        f"- **Design:** `{receipt.design_type}` ({design_mode_str})",
        f"- **Biological Units:** `P = {receipt.n_donors}` (`P_active = {receipt.n_active_donors}` nonzero)",
        f"- **Verification Scope:** `{receipt.verification_scope}` (`verifies_raw_estimator={receipt.verifies_raw_estimator}`; replays exported length-P donor scores, not raw-data estimators)",
        f"- **R Replay Mode:** `{receipt.r_replay_mode}`",
        "",
        "## 1. Call Summary & Certificates",
        "",
        "| Metric | Value | Notes |",
        "| :--- | ---: | :--- |",
        f"| Effect (`effect`) | `{_fmt_num(receipt.effect)}` | {'Scale-adjusted contrast estimate' if receipt.scale_test else 'Contrast estimate'} |",
        f"| Standard Error (`se`) | `{_fmt_num(receipt.se)}` | {'Total SE (compositional + scale uncertainty)' if receipt.scale_test else 'CR2 / score standard error'} |",
        f"| Test Statistic (`stat`) | `{_fmt_num(receipt.stat)}` | {stat_note} |",
        f"| Degrees of Freedom (`df`) | `{_fmt_num(receipt.df)}` | {df_note} |",
        f"| Parametric `p_param` | `{_fmt_num(receipt.p_param, sci=True)}` | {'Empty-arm boundary safeguard (p_scale forced to 1.0; convolution tail overridden)' if (receipt.scale_test and receipt.scale_boundary_guarded) else ('Scale-propagated Student-t/Gaussian convolution tail' if receipt.scale_test else 'Parametric tail reference')} |",
        f"| {p_exact_label} | `{_fmt_num(receipt.p_exact, sci=True)}` | {p_exact_note} |",
        f"| {p_mid_label} | `{_fmt_num(receipt.p_mid, sci=True)}` | Lancaster mid-p |",
        f"| Saddlepoint `p_spa` | `{_fmt_num(receipt.p_spa, sci=True)}` | `zeta_hat={_fmt_num(receipt.spa_zeta_hat)}`, `saturated={receipt.spa_saturated}` |",
        f"| Adjusted `q_val` | `{_fmt_num(receipt.q_val, sci=True)}` | Multiple-testing q-value |",
        f"| Confounder Bound `rv_cr2` | `{_fmt_num(receipt.rv_cr2)}` | CR2 robustness value (if computed) |",
    ]
    if receipt.gamma_star is not None:
        if receipt.gamma_scale is not None and math.isfinite(receipt.gamma_scale):
            gs_note = (
                f"Max unmeasured log2 scale-shift SD tolerated at alpha=0.05 "
                f"(`gamma_scale={_fmt_num(receipt.gamma_scale)}`)"
            )
        else:
            gs_note = "Max unmeasured log2 scale-shift SD tolerated at alpha=0.05"
        lines.append(f"| Scale Breakpoint (`gamma_star`) | `{_fmt_num(receipt.gamma_star)}` | {gs_note} |")
    lines.extend([
        "",
        "### Stability Diagnostics",
        "",
        f"- **Sign Concordance:** `{100.0 * receipt.sign_concordance:.1f}%` of active donors match the overall sign.",
        f"- **Max Single-Donor Influence:** `{receipt.max_donor_influence_pct:.2f}%`",
        f"- **Worst-Case Leave-One-Donor-Out p:** `{_fmt_num(receipt.loo_max_p, sci=True)}`",
    ])
    if receipt.score_skewness is not None:
        lines.append(
            f"- **Score Skewness:** `{_fmt_num(receipt.score_skewness)}` (`skew_warning={receipt.skew_warning}`)"
        )
    lines.extend([
        "",
        "## 2. Per-Donor Evidence Ledger",
        "",
    ])
    ledger_to_show = receipt.donor_ledger
    truncated_ledger = False
    if max_ledger_rows is not None and max_ledger_rows > 0 and len(receipt.donor_ledger) > int(max_ledger_rows):
        ranked = sorted(
            enumerate(receipt.donor_ledger),
            key=lambda kv: (-(abs(kv[1].influence_pct) if math.isfinite(kv[1].influence_pct) else -1.0), kv[0]),
        )
        ledger_to_show = tuple(row for _, row in ranked[: int(max_ledger_rows)])
        truncated_ledger = True
        lines.append(
            f"*Showing top {int(max_ledger_rows)} of {len(receipt.donor_ledger)} biological units by |influence_pct|; "
            "the full length-P score vector is embedded verbatim in Section 4 replay scripts.*"
        )
        lines.append("")
    lines.extend([
        "| `donor_id` | `n_obs` | `beta_d` | `precision_d` | `orth_score` | `loo_stat` | `loo_p` | `influence_pct` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in ledger_to_show:
        lines.append(
            f"| `{row.donor_id}` | {row.n_obs} | {_fmt_num(row.beta_d)} | {_fmt_num(row.precision_d)} "
            f"| {_fmt_num(row.orth_score)} | {_fmt_num(row.loo_stat)} | {_fmt_num(row.loo_p, sci=True)} "
            f"| {row.influence_pct:+.2f}% |"
        )
    if truncated_ledger:
        lines.append("")
        lines.append(f"*({len(receipt.donor_ledger) - len(ledger_to_show)} additional rows omitted from preview table.)*")

    lines.extend(["", "## 3. Explicit Assumptions & Audit Flags", ""])
    for item in receipt.assumptions:
        lines.append(f"- **Assumption:** {item}")
    if receipt.exact_valid is False:
        note_txt = (
            receipt.randomization_note
            or "Design does not support unconditional exact label randomization; p_exact is a conditional CR2 score sign-flip diagnostic."
        )
        lines.append(f"- **Randomization Scope:** {note_txt}")
    if receipt.warnings:
        for w in receipt.warnings:
            lines.append(f"- **Warning:** {w}")
    else:
        lines.append("- **Audit Status:** No dominance, resolution, or LOO fragility flags triggered.")

    lines.extend(
        [
            "",
            "## 4. Independent Standalone Replay (Zero QuickMAFFS / Zero SciPy)",
            "",
            "### Pure Python (NumPy + stdlib math)",
            "",
            "```python",
            receipt.replay_python,
            "```",
            "",
            "### Base R (Zero Packages)",
            "",
            "```r",
            receipt.replay_r,
            "```",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Isolated Replay Verification (`verify_receipt_replay`)
# ---------------------------------------------------------------------------


def _restricted_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    root = name.split(".", 1)[0]
    if root in ("quickmaffs", "scipy"):
        raise ImportError(f"Isolated receipt replay forbids importing {name!r}.")
    return builtins.__import__(name, globals_, locals_, fromlist, level)


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _resolve_rscript_bin(rscript_bin: str | None = None) -> str | None:
    if rscript_bin is not None:
        val = str(rscript_bin).strip()
        p = Path(val)
        return str(p) if (val and _is_executable_file(p)) else None
    for env_key in ("RSCRIPT_BIN", "QUICKMAFFS_RSCRIPT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            p = Path(val)
            return str(p) if _is_executable_file(p) else None
    found = shutil.which("Rscript")
    if found and _is_executable_file(Path(found)):
        return found
    return None


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def _parse_r_float(tok: str) -> float:
    low = tok.strip().lower()
    if low in ("na", "nan", "na_real_"):
        return math.nan
    if low in ("inf", "+inf"):
        return math.inf
    if low == "-inf":
        return -math.inf
    return float(tok)


def _mc_consistent(
    p1: float,
    b1: int,
    k1: int,
    p2: float,
    b2: int,
    *,
    z_sigma: float = 4.0,
) -> tuple[bool, float, float]:
    """Two-sample binomial SE consistency check between independent MC p-values."""
    if math.isnan(p1) and math.isnan(p2):
        return True, 0.0, 0.0
    if not (math.isfinite(p1) and math.isfinite(p2)):
        return False, math.inf, 0.0
    k2_est = max(0.0, min(float(b2), p2 * float(b2 + 1) - 1.0))
    p_pool = (float(k1) + k2_est + 1.0) / float(b1 + b2 + 2)
    p_pool = min(1.0, max(0.0, p_pool))
    var_diff = (
        p_pool * (1.0 - p_pool) * (1.0 / float(b1 + 1) + 1.0 / float(b2 + 1))
        + 1.0 / (float(b1 + 1) ** 2)
        + 1.0 / (float(b2 + 1) ** 2)
    )
    se_diff = math.sqrt(max(var_diff, 1e-300))
    diff = abs(p1 - p2)
    return diff <= z_sigma * se_diff, diff, se_diff


def verify_receipt_replay(
    receipt: FeatureMathReceipt,
    *,
    atol: float = 1e-11,
    raise_on_fail: bool = True,
    verify_r: bool = False,
    rscript_bin: str | None = None,
) -> dict[str, Any]:
    """Execute ``receipt.replay_python`` in an isolated namespace (and optionally R) and assert agreement.

    Blocks both ``quickmaffs`` and ``scipy`` imports during execution to guarantee
    true zero-dependency replay auditability. Checks:
      - Honest provenance metadata (``verification_scope == "cluster_score_replay"``,
        ``verifies_raw_estimator is False``, and canonical ``r_replay_mode``)
      - ``|stat_replay - receipt.score_stat| < atol``
      - For ``two_arm`` receipts: ``|diff_obs_replay - receipt.diff_obs| < max(atol, 1e-10)``
      - ``|t_obs_replay - receipt.t_obs| < atol * max(1, |receipt.t_obs|)``
      - When ``receipt.p_spa`` is finite: ``|p_spa_replay - receipt.p_spa| < atol``
      - When ``receipt.is_exact`` is True: exact integer match on ``b_strict``,
        ``b_tie``, ``n_total`` and ``|p_exact_replay - receipt.p_exact| < 1e-14``.
      - When ``receipt.is_exact`` is False: Phipson-Smyth algebraic consistency AND
        statistical consistency (``<= 4 * SE``) against independent MC replay draws
        (never echoing Python's precomputed ``p_exact``).
    """
    if not isinstance(receipt, FeatureMathReceipt):
        raise TypeError(f"receipt must be a FeatureMathReceipt, got {type(receipt).__name__}.")

    failures: list[str] = []

    # 0. Verify honest provenance metadata
    if receipt.verification_scope != "cluster_score_replay":
        failures.append(f"unexpected verification_scope={receipt.verification_scope!r}")
    if receipt.verifies_raw_estimator is not False:
        failures.append(f"verifies_raw_estimator must be False for score replay, got {receipt.verifies_raw_estimator!r}")
    expected_r_mode = _expected_r_replay_mode(receipt.design_type, receipt.is_exact)
    if receipt.r_replay_mode != expected_r_mode:
        failures.append(f"r_replay_mode={receipt.r_replay_mode!r} does not match expected {expected_r_mode!r}")

    # 1. Verify receipt.replay_python and receipt.replay_r match canonical renderings
    #    (prevents tampered donor_scores / donor_ledger / flags with stale replay text).
    expected_py = render_replay_python(receipt)
    expected_r = render_replay_r(receipt)
    if receipt.replay_python != expected_py:
        failures.append("replay_python does not match canonical rendering from receipt donor_scores/fields")
    if receipt.replay_r != expected_r:
        failures.append("replay_r does not match canonical rendering from receipt donor_scores/fields")
    if len(receipt.donor_ledger) != len(receipt.donor_scores):
        failures.append("donor_ledger length does not match donor_scores")
    else:
        for idx_d, (row_d, sc_d) in enumerate(zip(receipt.donor_ledger, receipt.donor_scores)):
            if not ((math.isnan(row_d.orth_score) and math.isnan(sc_d)) or row_d.orth_score == sc_d):
                failures.append(f"donor_ledger[{idx_d}].orth_score differs from donor_scores[{idx_d}]")
                break

    # 2. Execute canonical replay snippet in an isolated zero-quickmaffs, zero-scipy namespace
    iso_builtins = dict(vars(builtins))
    iso_builtins["__import__"] = _restricted_import
    captured: list[str] = []
    iso_builtins["print"] = lambda *args, **kwargs: captured.append(" ".join(str(a) for a in args))

    ns: dict[str, Any] = {"__builtins__": iso_builtins}
    saved_scipy = sys.modules.get("scipy", None)
    had_scipy = "scipy" in sys.modules
    try:
        sys.modules["scipy"] = None  # type: ignore[assignment]
        exec(compile(expected_py, "<receipt_replay>", "exec"), ns, ns)
    finally:
        if had_scipy:
            sys.modules["scipy"] = saved_scipy  # type: ignore[assignment]
        else:
            sys.modules.pop("scipy", None)

    def _float_match(rep: float, rec: float, *, rel: float, abs_min: float) -> tuple[bool, float]:
        if math.isnan(rep) and math.isnan(rec):
            return True, 0.0
        if math.isinf(rep) and math.isinf(rec) and (rep > 0) == (rec > 0):
            return True, 0.0
        if not (math.isfinite(rep) and math.isfinite(rec)):
            return False, math.inf
        diff = abs(rep - rec)
        return diff <= max(abs_min, rel * abs(rec)), diff

    stat_rep = float(ns["stat"])
    t_obs_rep = float(ns["t_obs"])
    stat_ok, stat_diff = _float_match(stat_rep, receipt.score_stat, rel=atol, abs_min=atol)
    t_obs_ok, t_obs_diff = _float_match(t_obs_rep, receipt.t_obs, rel=atol, abs_min=atol)
    if not stat_ok:
        failures.append(f"stat mismatch: replay={stat_rep!r} vs receipt={receipt.score_stat!r} (diff={stat_diff:.3e})")
    if not t_obs_ok:
        failures.append(f"t_obs mismatch: replay={t_obs_rep!r} vs receipt={receipt.t_obs!r} (diff={t_obs_diff:.3e})")

    diff_obs_diff: float | None = None
    if receipt.design_type == "two_arm":
        if receipt.diff_obs is None:
            failures.append("two_arm receipt missing required diff_obs")
        elif "diff_obs" in ns:
            diff_rep = float(ns["diff_obs"])
            d_ok, diff_obs_diff = _float_match(diff_rep, receipt.diff_obs, rel=max(atol, 1e-10), abs_min=max(atol, 1e-10))
            if not d_ok:
                failures.append(
                    f"diff_obs mismatch: replay={diff_rep!r} vs receipt={receipt.diff_obs!r} (diff={diff_obs_diff:.3e})"
                )

    p_spa_diff: float | None = None
    # Near-boundary saddlepoint roots (0 < gap/S1 < 1e-10) have O(1e-5) cross-runtime (C++ FMA / Python / Base R)
    # stopping-band sensitivity inside |gap - delta(z)| <= 1e-13 * gap; keep strict `atol` everywhere else.
    _spa_rel_tol = float(atol)
    if receipt.design_type != "two_arm":
        _sc_arr = np.asarray(receipt.donor_scores, dtype=np.float64)
        if _sc_arr.size > 0 and bool(np.all(np.isfinite(_sc_arr))):
            _sp_s = float(np.sum(_sc_arr[_sc_arr > 0.0]))
            _sn_s = float(np.sum(-_sc_arr[_sc_arr < 0.0]))
            _s1_s = _sp_s + _sn_s
            _gp_s = 2.0 * min(_sp_s, _sn_s)
            if _s1_s > 0.0 and 0.0 < _gp_s < 1e-10 * _s1_s:
                _spa_rel_tol = max(_spa_rel_tol, 1e-4)
        if receipt.p_spa is None:
            failures.append(f"{receipt.design_type!r} receipt missing required p_spa")
        else:
            p_spa_rep = float(ns["p_spa"])
            # Use relative tolerance with tiny subnormal abs floor so 0.0 can never match 1e-20!
            spa_ok, p_spa_diff = _float_match(p_spa_rep, receipt.p_spa, rel=_spa_rel_tol, abs_min=1e-300)
            if not spa_ok:
                failures.append(
                    f"p_spa mismatch: replay={p_spa_rep!r} vs receipt={receipt.p_spa!r} (diff={p_spa_diff:.3e})"
                )
    elif receipt.p_spa is not None:
        failures.append(f"two_arm receipt unexpectedly sets p_spa={receipt.p_spa!r}")

    # Verify integer types on combinatorial counts (prevents float truncation bypasses like b_strict + 0.9)
    counts_are_ints = (
        _is_exact_int(receipt.b_strict)
        and _is_exact_int(receipt.b_tie)
        and _is_exact_int(receipt.n_total)
    )
    if not counts_are_ints:
        failures.append(
            f"combinatorial counts must be exact integers, got b_strict={receipt.b_strict!r}, "
            f"b_tie={receipt.b_tie!r}, n_total={receipt.n_total!r}"
        )

    all_fin_scores = all(math.isfinite(x) for x in receipt.donor_scores)

    # Verify skewness diagnostics on non-two_arm receipts and canonical p_floor on all receipts
    if receipt.design_type != "two_arm":
        scores_col = np.asarray(receipt.donor_scores, dtype=np.float64).reshape(-1, 1)
        sk_arr, sw_arr = _compute_score_skewness(scores_col)
        exp_sk = float(sk_arr[0])
        exp_sw = bool(sw_arr[0])
        if receipt.score_skewness is not None:
            sk_ok, sk_diff = _float_match(exp_sk, float(receipt.score_skewness), rel=1e-10, abs_min=1e-10)
            if not sk_ok:
                failures.append(
                    f"score_skewness mismatch: expected={exp_sk!r} vs receipt={receipt.score_skewness!r} (diff={sk_diff:.3e})"
                )
        if bool(receipt.skew_warning) != exp_sw:
            failures.append(f"skew_warning mismatch: expected={exp_sw!r} vs receipt={receipt.skew_warning!r}")

    if all_fin_scores:
        if receipt.is_exact:
            if receipt.design_type == "two_arm" and receipt.arm_labels is not None:
                n1_f = sum(int(a) for a in receipt.arm_labels)
                n0_f = len(receipt.arm_labels) - n1_f
                exp_floor = (2.0 if n0_f == n1_f else 1.0) / float(max(int(receipt.n_total), 1))
            else:
                p_eff_f = sum(1 for x in receipt.donor_scores if x != 0.0)
                exp_floor = 1.0 if p_eff_f <= 1 else (math.ldexp(1.0, 1 - p_eff_f) if p_eff_f <= 1075 else 0.0)
        else:
            exp_floor = 1.0 / (float(receipt.n_total) + 1.0) if counts_are_ints and int(receipt.n_total) >= 1 else math.nan
        if math.isfinite(exp_floor):
            pf_ok, pf_diff = _float_match(exp_floor, float(receipt.p_floor), rel=1e-12, abs_min=1e-300)
            if not pf_ok:
                failures.append(f"p_floor mismatch: expected={exp_floor!r} vs receipt={receipt.p_floor!r} (diff={pf_diff:.3e})")
    else:
        if not math.isnan(float(receipt.p_floor)):
            failures.append(f"non-finite scores must yield NaN p_floor, got {receipt.p_floor!r}")

    b_strict_match: bool | None = None
    b_tie_match: bool | None = None
    n_total_match: bool | None = None
    p_mc_py_val: float | None = None
    p_exact_diff = 0.0

    if not all_fin_scores:
        n_total_match = counts_are_ints and int(receipt.n_total) == 0
        b_strict_match = counts_are_ints and int(receipt.b_strict) == 0
        b_tie_match = counts_are_ints and int(receipt.b_tie) == 0
        if receipt.is_exact:
            failures.append("non-finite donor_scores cannot have is_exact=True")
        if not (n_total_match and b_strict_match and b_tie_match):
            failures.append(
                f"non-finite donor_scores must record zero counts, got "
                f"b_strict={receipt.b_strict!r}, b_tie={receipt.b_tie!r}, n_total={receipt.n_total!r}"
            )
        if not math.isnan(float(receipt.p_exact)):
            failures.append(f"non-finite donor_scores must yield NaN p_exact, got {receipt.p_exact!r}")
        if not math.isnan(float(receipt.p_mid)):
            failures.append(f"non-finite donor_scores must yield NaN p_mid, got {receipt.p_mid!r}")
    elif receipt.is_exact:
        n_total_match = counts_are_ints and int(ns["n_total"]) == int(receipt.n_total)
        if not n_total_match:
            failures.append(f"n_total mismatch: replay={ns['n_total']!r} vs receipt={receipt.n_total!r}")
        p_ex_rep = float(ns["p_exact"])
        p_exact_diff = (
            abs(p_ex_rep - receipt.p_exact)
            if (math.isfinite(p_ex_rep) and math.isfinite(receipt.p_exact))
            else (0.0 if (math.isnan(p_ex_rep) and math.isnan(receipt.p_exact)) else math.inf)
        )
        b_strict_match = counts_are_ints and int(ns["b_strict"]) == int(receipt.b_strict)
        b_tie_match = counts_are_ints and int(ns["b_tie"]) == int(receipt.b_tie)
        if not b_strict_match:
            failures.append(f"b_strict mismatch: replay={ns['b_strict']!r} vs receipt={receipt.b_strict!r}")
        if not b_tie_match:
            failures.append(f"b_tie mismatch: replay={ns['b_tie']!r} vs receipt={receipt.b_tie!r}")
        if not (p_exact_diff <= 1e-14):
            failures.append(
                f"p_exact mismatch: replay={ns['p_exact']!r} vs receipt={receipt.p_exact!r} (diff={p_exact_diff:.3e})"
            )
        p_mid_ok, p_mid_diff = _float_match(float(ns["p_mid"]), receipt.p_mid, rel=1e-13, abs_min=1e-14)
        if not p_mid_ok:
            failures.append(
                f"p_mid mismatch: replay={ns['p_mid']!r} vs receipt={receipt.p_mid!r} (diff={p_mid_diff:.3e})"
            )
    else:
        n_total_match = counts_are_ints and int(receipt.n_total) >= 1
        p_mc_py_val = float(ns["p_mc_py"])
        b_mc_py = int(ns["mc_draws_py"])
        mx_rep = float(ns["mx"])
        p_exact_diff = (
            abs(p_mc_py_val - receipt.p_exact)
            if (math.isfinite(p_mc_py_val) and math.isfinite(receipt.p_exact))
            else (0.0 if (math.isnan(p_mc_py_val) and math.isnan(receipt.p_exact)) else math.inf)
        )
        # In MC mode, verify BOTH Phipson-Smyth algebraic consistency AND statistical agreement with independent MC
        if (
            (not counts_are_ints)
            or receipt.n_total < 1
            or receipt.b_strict < 0
            or receipt.b_tie < 0
            or (receipt.b_strict + receipt.b_tie) > receipt.n_total
        ):
            failures.append("MC count invariants violated")
        elif mx_rep == 0.0:
            # Degenerate all-zero / constant centered scores: EVERY permutation is an exact tie
            if receipt.b_strict != 0 or receipt.b_tie != receipt.n_total:
                failures.append(
                    f"MC constant-score tie invariant violated: expected b_strict=0, b_tie={receipt.n_total}, "
                    f"got b_strict={receipt.b_strict}, b_tie={receipt.b_tie}"
                )
            if abs(float(receipt.p_exact) - 1.0) > 1e-14:
                failures.append(f"MC constant-score p_exact must be 1.0, got {receipt.p_exact!r}")
            if abs(float(receipt.p_mid) - 0.5) > 1e-14:
                failures.append(f"MC constant-score p_mid must be 0.5, got {receipt.p_mid!r}")
        else:
            exp_mc_p = min(1.0, max(0.0, (receipt.b_strict + receipt.b_tie + 1.0) / (receipt.n_total + 1.0)))
            exp_mc_mid = min(1.0, max(0.0, (receipt.b_strict + 0.5 * (receipt.b_tie + 1.0)) / (receipt.n_total + 1.0)))
            if not (0.0 <= receipt.p_exact <= 1.0 and abs(receipt.p_exact - exp_mc_p) <= 1e-14):
                failures.append(f"MC p_exact mismatch: receipt={receipt.p_exact!r} vs expected={exp_mc_p!r}")
            if not (0.0 <= receipt.p_mid <= 1.0 and abs(receipt.p_mid - exp_mc_mid) <= 1e-14):
                failures.append(f"MC p_mid mismatch: receipt={receipt.p_mid!r} vs expected={exp_mc_mid!r}")
            mc_ok, mc_diff, mc_se = _mc_consistent(
                receipt.p_exact,
                int(receipt.n_total),
                int(receipt.b_strict + receipt.b_tie),
                p_mc_py_val,
                b_mc_py,
            )
            if not mc_ok:
                failures.append(
                    f"MC p_exact inconsistent with independent Python replay: "
                    f"receipt={receipt.p_exact!r} vs p_mc_py={p_mc_py_val!r} "
                    f"(diff={mc_diff:.3e} > 4*SE={4.0 * mc_se:.3e})"
                )

    # 3. Optional live Base-R replay verification
    r_verified = False
    p_mc_r_val: float | None = None
    r_stdout = ""
    if verify_r:
        r_bin = _resolve_rscript_bin(rscript_bin)
        if r_bin is None:
            failures.append("verify_r=True requested but executable Rscript binary was not found")
        else:
            proc = subprocess.run(
                [r_bin, "--vanilla", "-"],
                input=expected_r,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            if proc.returncode != 0:
                failures.append(f"Rscript replay exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()}")
            else:
                r_stdout = proc.stdout.strip()
                r_fail_before = len(failures)
                ms = re.search(r"stat=([^\s]+)", r_stdout)
                if not ms:
                    failures.append(f"R replay output missing stat token: {r_stdout!r}")
                else:
                    r_stat = _parse_r_float(ms.group(1))
                    rs_ok, rs_diff = _float_match(r_stat, receipt.score_stat, rel=1e-10, abs_min=1e-10)
                    if not rs_ok:
                        failures.append(f"R stat mismatch: R={r_stat!r} vs receipt={receipt.score_stat!r} (diff={rs_diff:.3e})")
                if receipt.design_type == "two_arm":
                    md = re.search(r"diff=([^\s]+)", r_stdout)
                    if not md:
                        failures.append(f"R two-arm replay output missing diff token: {r_stdout!r}")
                    elif receipt.diff_obs is not None:
                        r_diff_v = _parse_r_float(md.group(1))
                        rd_ok, rd_err = _float_match(r_diff_v, receipt.diff_obs, rel=1e-10, abs_min=1e-10)
                        if not rd_ok:
                            failures.append(f"R diff mismatch: R={r_diff_v!r} vs receipt={receipt.diff_obs!r} (diff={rd_err:.3e})")
                if not all_fin_scores:
                    if receipt.design_type == "two_arm":
                        mpr = re.search(r"p_mc_r=([^\s]+)", r_stdout)
                        if not mpr or not math.isnan(_parse_r_float(mpr.group(1))):
                            failures.append(f"R non-finite two-arm replay expected p_mc_r=NA: {r_stdout!r}")
                elif receipt.is_exact:
                    mb = re.search(r"b=(\d+)/(\d+)", r_stdout)
                    mp = re.search(r"p_exact=([^\s]+)", r_stdout)
                    if not (mb and mp):
                        failures.append(f"R exact replay output missing b/p_exact tokens: {r_stdout!r}")
                    else:
                        if (not counts_are_ints) or int(mb.group(1)) != int(receipt.b_strict + receipt.b_tie) or int(mb.group(2)) != int(receipt.n_total):
                            failures.append(f"R exact count mismatch: {mb.group(0)} vs {receipt.b_strict + receipt.b_tie}/{receipt.n_total}")
                        r_pe = _parse_r_float(mp.group(1))
                        rpe_ok, rpe_diff = _float_match(r_pe, receipt.p_exact, rel=1e-10, abs_min=1e-12)
                        if not rpe_ok:
                            failures.append(f"R p_exact mismatch: R={r_pe!r} vs receipt={receipt.p_exact!r} (diff={rpe_diff:.3e})")
                elif receipt.design_type == "two_arm":
                    mm = re.search(r"mc_draws_r=(\d+)", r_stdout)
                    mpr = re.search(r"p_mc_r=([^\s]+)", r_stdout)
                    if not (mm and mpr):
                        failures.append(f"R two-arm MC replay output missing mc_draws_r/p_mc_r tokens: {r_stdout!r}")
                    else:
                        b_r = int(mm.group(1))
                        p_mc_r_val = _parse_r_float(mpr.group(1))
                        if float(ns["mx"]) == 0.0:
                            if abs(p_mc_r_val - 1.0) > 1e-14 or abs(float(receipt.p_exact) - 1.0) > 1e-14:
                                failures.append(f"R constant-score MC expected p=1.0, got R={p_mc_r_val!r}, receipt={receipt.p_exact!r}")
                        elif counts_are_ints and receipt.n_total >= 1:
                            rmc_ok, rmc_diff, rmc_se = _mc_consistent(
                                receipt.p_exact,
                                int(receipt.n_total),
                                int(receipt.b_strict + receipt.b_tie),
                                p_mc_r_val,
                                b_r,
                            )
                            if not rmc_ok:
                                failures.append(
                                    f"R p_mc_r inconsistent with Python p_exact: "
                                    f"receipt={receipt.p_exact!r} vs p_mc_r={p_mc_r_val!r} "
                                    f"(diff={rmc_diff:.3e} > 4*SE={4.0 * rmc_se:.3e})"
                                )
                if receipt.p_spa is not None:
                    msp = re.search(r"p_spa=([^\s]+)", r_stdout)
                    if not msp:
                        failures.append(f"R replay output missing p_spa token: {r_stdout!r}")
                    else:
                        r_pspa = _parse_r_float(msp.group(1))
                        rsp_ok, rsp_diff = _float_match(r_pspa, receipt.p_spa, rel=max(_spa_rel_tol, 1e-10), abs_min=1e-300)
                        if not rsp_ok:
                            failures.append(f"R p_spa mismatch: R={r_pspa!r} vs receipt={receipt.p_spa!r} (diff={rsp_diff:.3e})")
                if len(failures) == r_fail_before:
                    r_verified = True

    ok = len(failures) == 0
    report = {
        "verified": ok,
        "feature_id": receipt.feature_id,
        "verification_scope": receipt.verification_scope,
        "verifies_raw_estimator": receipt.verifies_raw_estimator,
        "r_replay_mode": receipt.r_replay_mode,
        "stat_diff": stat_diff,
        "diff_obs_diff": diff_obs_diff,
        "t_obs_diff": t_obs_diff,
        "p_spa_diff": p_spa_diff,
        "p_exact_diff": p_exact_diff,
        "p_mc_py": p_mc_py_val,
        "p_mc_r": p_mc_r_val,
        "r_verified": r_verified,
        "b_strict_match": b_strict_match,
        "b_tie_match": b_tie_match,
        "n_total_match": n_total_match,
        "replay_stdout": "\n".join(captured),
        "r_stdout": r_stdout,
        "failures": failures,
    }
    if not ok and raise_on_fail:
        raise AssertionError(f"Receipt replay verification failed for {receipt.feature_id!r}: " + "; ".join(failures))
    return report


# ---------------------------------------------------------------------------
# Bulk / AnnData / Oncology Layer 2 Per-Feature Receipt (`generate_bulk_feature_receipt`)
# ---------------------------------------------------------------------------


def _first_non_none(*values: Any) -> Any:
    """Return the first candidate that is not None (safe for NumPy arrays)."""
    for v in values:
        if v is not None:
            return v
    return None


def _apply_exact_copy_reduction_single_gene(
    y_g: np.ndarray,
    X_eff: np.ndarray,
    off_g: np.ndarray,
    grp_inv: np.ndarray,
    cl_inv_u: np.ndarray | None,
    sample_w: np.ndarray,
    cl_w: np.ndarray | None,
    fit: Mapping[str, Any],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    np.ndarray | None,
]:
    """Mirror ``fit_huber_nb_glm`` whole-panel AND per-gene exact-copy reductions (native & Python)."""
    if fit.get("_copy_keep") is not None:
        keep = np.asarray(fit["_copy_keep"], dtype=np.int64).reshape(-1)
        y_g = np.ascontiguousarray(y_g[:, keep])
        X_eff = np.ascontiguousarray(X_eff[keep])
        off_g = np.ascontiguousarray(off_g[keep])
        grp_inv = np.ascontiguousarray(grp_inv[keep])
        cl_inv_u = None if cl_inv_u is None else np.ascontiguousarray(cl_inv_u[keep])
        sample_w = np.ascontiguousarray(sample_w[keep])
        cl_w = None if cl_w is None else np.ascontiguousarray(cl_w[keep])

    # Both native C++ (quickmaffs_core.cpp) and Python fit_reduced_panel perform per-gene exact-copy
    # reduction whenever clusters are non-singleton, cluster_weights is None, and non-matrix-EB (or
    # _copy_reduced_per_gene is flagged on Python). Apply sequentially after any whole-panel reduction.
    if (
        cl_inv_u is not None
        and cl_w is None
        and (fit.get("_copy_reduced_per_gene") or fit.get("matrix_eb_info") is None)
    ):
        from ._nb_copies import _classes, _selection

        ids = _classes((cl_inv_u, X_eff, grp_inv, sample_w, off_g, y_g[0]))
        keep2, _ = _selection(ids)
        if keep2 is not None:
            y_g = np.ascontiguousarray(y_g[:, keep2])
            X_eff = np.ascontiguousarray(X_eff[keep2])
            off_g = np.ascontiguousarray(off_g[keep2])
            grp_inv = np.ascontiguousarray(grp_inv[keep2])
            cl_inv_u = np.ascontiguousarray(cl_inv_u[keep2])
            sample_w = np.ascontiguousarray(sample_w[keep2])
    return y_g, X_eff, off_g, grp_inv, cl_inv_u, sample_w, cl_w


def _single_gene_nb_cr2_df_res(
    y_g: np.ndarray,
    X_eff: np.ndarray,
    off_g: np.ndarray,
    beta_g: np.ndarray,
    c_eff: np.ndarray,
    phi_g: np.ndarray,
    phi_raw_g: np.ndarray,
    grp_inv: np.ndarray,
    cl_inv_u: np.ndarray | None,
    P_cl: int,
    sample_w: np.ndarray,
    cl_w: np.ndarray | None,
    c_huber: float,
    *,
    fast_moments: bool = True,
    use_native_moments: bool = True,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact single-gene Bell-McCaffrey CR2/HC2 residual df, model variance, weights, and equilibrated basis.

    Returns ``(df_res, model_var_phys, sw_hw, Q, c_q_phys, beta_q)`` where ``Q`` is the unit-RMS
    equilibrated basis used by ``fit_huber_nb_glm``, ``c_q_phys = c_q * c_scale`` satisfies
    ``c_q_phys @ beta_q.T == c_eff @ beta_g.T``, and ``Q @ beta_q.T == X_eff @ beta_g.T`` so
    all downstream CR2 score and sensitivity reconstructions are invariant to predictor units.
    """
    from ._design import explicit_intercept, predictor_basis
    from .huber_nb import _fit_moments, _mallows_leverage_weights, _sandwich_inputs

    N = int(X_eff.shape[0])
    X_b, c_b, _ = explicit_intercept(X_eff.copy(), c_eff.copy())
    const = np.flatnonzero((np.ptp(X_b, axis=0) == 0.0) & (X_b[0] != 0.0))
    if const.size:
        ic = int(const[0])
        shift = np.where(np.ptp(X_b, axis=0) > 0.0, np.min(X_b, axis=0), 0.0)
        shift_ratio = shift / X_b[0, ic]
        X_b = X_b - shift
        c_b = c_b - c_b[ic] * shift_ratio
    col_scale = np.max(np.abs(X_b), axis=0)
    col_scale[col_scale == 0.0] = 1.0
    X_b = X_b / col_scale
    c_b = c_b / col_scale
    Q, transform = predictor_basis(X_b)
    c_q_phys = c_b @ transform
    c_scale = float(np.max(np.abs(c_q_phys))) or 1.0
    c_q = c_q_phys / c_scale

    # Exact projection of eta_lin = beta_g @ X_eff.T onto unit-RMS orthonormal basis Q (Q^T Q = N I on active cols)
    eta_lin = beta_g @ X_eff.T  # (1, N)
    beta_q = (eta_lin @ Q) / float(max(N, 1))
    rank_x = int(np.sum(np.any(Q != 0.0, axis=0)))

    h_w = _mallows_leverage_weights(Q)
    hw_eff = h_w if cl_w is None else (h_w * cl_w)
    sw_hw = sample_w * hw_eff

    # Singleton clusters follow the exact HC2 branch matching huber_nb._fit_python_nb line 4260
    if cl_inv_u is None or P_cl >= N:
        cl_arg = None
        cl_inv_arg = None
        P_arg = N
    else:
        cl_arg = cl_inv_u
        cl_inv_arg = cl_inv_u
        P_arg = int(P_cl)

    moments = (
        _fit_moments(float(c_huber), bool(fast_moments), use_native=use_native_moments),
        _fit_moments(2.5, bool(fast_moments), use_native=use_native_moments),
    )
    stats, _, _, _ = _sandwich_inputs(
        y_g,
        Q,
        off_g.reshape(1, N),
        beta_q,
        c_q,
        phi_g,
        phi_raw_g,
        grp_inv,
        cl_arg,
        cl_inv_arg,
        P_arg,
        sw_hw,
        np.array([True], dtype=bool),
        True,
        rank_x,
        float(c_huber),
        *moments,
        return_scores=False,
        obs_weights=cl_w,
    )
    model_var_phys = float(stats[1][0]) * (c_scale * c_scale)
    df_res = float(stats[2][0])
    return df_res, model_var_phys, sw_hw, Q, c_q_phys, beta_q


def _extract_single_gene_counts(
    counts: Any,
    g_idx: int,
    G: int,
    N: int,
    *,
    layer: str | None = None,
) -> tuple[np.ndarray, tuple[Any, ...] | None, tuple[Any, ...] | None]:
    """Extract a single feature's length-N count vector as shape (1, N) without densifying sparse matrices."""
    from ._identifiers import _raw_scalar_tuple

    if counts is None:
        raise ValueError(
            "generate_bulk_feature_receipt requires `counts` (a (G, N) count array or sparse matrix, "
            "pandas DataFrame, AnnData object, or 1D length-N count vector for the selected feature)."
        )

    inferred_genes: tuple[Any, ...] | None = None
    inferred_samples: tuple[Any, ...] | None = None

    # 1. Duck-typed AnnData (obs x var)
    if hasattr(counts, "X") and hasattr(counts, "obs_names") and hasattr(counts, "var_names"):
        inferred_genes = _raw_scalar_tuple(counts.var_names)
        inferred_samples = _raw_scalar_tuple(counts.obs_names)
        mat = counts.layers[layer] if (layer is not None and hasattr(counts, "layers")) else counts.X
        if mat.shape != (N, G):
            raise ValueError(
                f"AnnData matrix shape {mat.shape} does not match expected (N={N}, G={G})."
            )
        col = mat[:, g_idx]
        if hasattr(col, "toarray"):
            col = col.toarray()
        y_g = np.asarray(col, dtype=np.float64).reshape(1, N)
        return y_g, inferred_genes, inferred_samples

    # 2. Duck-typed pandas DataFrame (genes x samples)
    if hasattr(counts, "iloc") and hasattr(counts, "index") and hasattr(counts, "columns"):
        if counts.shape != (G, N):
            raise ValueError(
                f"DataFrame shape {counts.shape} must be (G={G}, N={N}) (genes x samples)."
            )
        inferred_genes = _raw_scalar_tuple(counts.index)
        inferred_samples = _raw_scalar_tuple(counts.columns)
        y_g = np.asarray(counts.iloc[g_idx].to_numpy(dtype=np.float64), dtype=np.float64).reshape(1, N)
        return y_g, inferred_genes, inferred_samples

    # 3. 2D Sparse matrix (genes x samples, e.g. scipy.sparse CSR/CSC) without densifying full matrix
    if (hasattr(counts, "tocsr") or hasattr(counts, "toarray")) and hasattr(counts, "shape"):
        if tuple(counts.shape) != (G, N):
            raise ValueError(f"Sparse counts shape {counts.shape} does not match expected (G={G}, N={N}).")
        row = counts[g_idx]
        if hasattr(row, "toarray"):
            row = row.toarray()
        return np.asarray(row, dtype=np.float64).reshape(1, N), None, None

    # 4. NumPy / array-like (either 1D length-N for this feature, or 2D (G, N))
    arr = np.asarray(counts, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != N:
            raise ValueError(f"1D counts vector length {arr.shape[0]} does not match N={N}.")
        return arr.reshape(1, N), None, None
    if arr.ndim == 2:
        if arr.shape != (G, N):
            raise ValueError(f"2D counts shape {arr.shape} does not match expected (G={G}, N={N}).")
        return np.asarray(arr[g_idx], dtype=np.float64).reshape(1, N), None, None
    raise ValueError(f"counts must be 1D (N,), 2D (G, N), sparse matrix, DataFrame, or AnnData; got ndim={arr.ndim}.")


def _preserve_id_sequence(values: Any) -> list[Any]:
    """Convert cluster/group IDs to a Python list without coercing mixed int/str types."""
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"ID sequence must be 1D, got shape {values.shape}.")
        return list(values.tolist())
    return list(values)


def generate_bulk_feature_receipt(
    result: Mapping[str, Any],
    feature: int | str = 0,
    *,
    counts: Any = None,
    X: np.ndarray | None = None,
    contrast: np.ndarray | None = None,
    log_offset: np.ndarray | None = None,
    clusters: Sequence[Any] | np.ndarray | None = None,
    groups: Sequence[Any] | np.ndarray | None = None,
    gene_ids: Sequence[str] | None = None,
    sample_ids: Sequence[str] | None = None,
    layer: str | None = None,
    contrast_name: str | None = None,
    component: str = "total",
    cn_total: np.ndarray | None = None,
    purity: np.ndarray | None = None,
    is_tumor: np.ndarray | None = None,
    use_scale: bool = False,
    compute_rv_cr2: bool = False,
    rv_cr2: float | None = None,
    max_flips: int = 131072,
    seed: int = 0,
    alpha: float = 0.05,
    backend: str = "auto",
    studentized: bool | str = "auto",
) -> FeatureMathReceipt:
    """Emit a verified Layer 2 ``FeatureMathReceipt`` for one gene from bulk, AnnData, or Cancer Mode DE.

    Works directly on outputs from ``quickmaffs.run_de`` (single-contrast or multi-contrast via
    ``contrast_name``), ``quickmaffs.run_de_anndata`` (dense AnnData or sparse pseudobulk), and
    ``quickmaffs.plugins.oncology.run_oncology_de`` (``component='total'`` or ``'per_copy'``).

    Zero overhead is added to ``run_de`` itself: only the single requested feature's counts are
    sliced to construct exact design-matched ``DonorEvidence`` (exact two-arm permutation,
    within-donor paired sign-flip, or conditional CR2/HC2 score replay + SPA-CR2), exact
    Bell-McCaffrey ``df_residual`` decomposition, and standalone zero-dependency Python and
    Base-R replay scripts verifiable via ``verify_receipt_replay()``.
    """
    from ._identifiers import (
        _allclose_scale_rel,
        _offset_row_fingerprint,
        _raw_scalar_tuple,
        _unique_str_labels,
        factor_ids,
        id_key,
    )
    from .huber_nb import _shift_contrast_for_origin
    from .streaming import (
        _arm_blind_two_arm_null_scores,
        _build_pseudobulk_donor_evidence,
        _classify_pseudobulk_randomization_design,
        _paired_within_donor_null_scores,
    )

    if not isinstance(result, Mapping):
        raise TypeError(f"result must be a mapping from run_de/run_de_anndata/run_oncology_de, got {type(result).__name__}.")

    # Reject non-bulk cell-level / manifold result dicts even if caller supplies explicit X/contrast
    _mode_sel = str(result.get("mode_selected", "")).strip().lower()
    _mode_top = str(result.get("mode", "")).strip().lower()
    if (
        _mode_sel in ("cell_csr", "cell_csr_chunked", "streaming_cell_cr2", "moment_compressed_cr2")
        or _mode_top in ("cell_csr", "manifold")
        or ("compression_stats" in result and "_receipt_meta" not in result)
        or ("n_buckets" in result and "_receipt_meta" not in result)
    ):
        raise ValueError(
            f"generate_bulk_feature_receipt does not support {_mode_sel or _mode_top or 'cell-level/compressed'} "
            "results; use generate_streaming_feature_receipt for streaming single-cell analyses."
        )

    # 1. Multi-contrast routing
    outer_gene_ids = result.get("gene_ids")
    outer_cell_ids = result.get("cell_ids")
    sub_res: Mapping[str, Any] = result
    if result.get("mode") == "multi_contrast" or (
        isinstance(result.get("contrasts"), Mapping) and "fit" in result and "_receipt_meta" not in result
    ):
        cmap = result.get("contrasts")
        if not isinstance(cmap, Mapping) or len(cmap) == 0:
            raise ValueError("Multi-contrast result does not contain a non-empty 'contrasts' mapping.")
        if contrast_name is None:
            raise ValueError(
                f"Multi-contrast result requires `contrast_name=...` (available: {list(cmap.keys())})."
            )
        if contrast_name not in cmap:
            raise KeyError(f"contrast_name {contrast_name!r} not found in {list(cmap.keys())}.")
        sub_res = cmap[contrast_name]

    # 2. Oncology component routing ('total' vs 'per_copy')
    comp_l = str(component).strip().lower()
    if comp_l not in ("total", "per_copy"):
        raise ValueError(f"component must be 'total' or 'per_copy', got {component!r}.")
    is_oncology_per_copy = False
    if comp_l == "per_copy":
        cnv = sub_res.get("cnv_decomposition")
        if not isinstance(cnv, Mapping) or "fit" not in cnv:
            raise ValueError(
                "component='per_copy' requires a run_oncology_de result generated with `cn_total` and `purity`."
            )
        is_oncology_per_copy = True
        fit = cnv["fit"]
        meta = cnv.get("_receipt_meta") or {}
    else:
        fit = sub_res.get("fit")
        meta = sub_res.get("_receipt_meta") or {}

    if not isinstance(fit, Mapping) or "beta" not in fit or "phi_group" not in fit:
        raise ValueError(
            "result does not contain a valid bulk Huber NB 'fit' dictionary "
            "(for streaming single-cell results, use generate_streaming_feature_receipt)."
        )

    beta_all = np.asarray(fit["beta"], dtype=np.float64)
    if beta_all.ndim != 2:
        raise ValueError(f"fit['beta'] must be 2D (G, F), got shape {beta_all.shape}.")
    G, F = beta_all.shape

    meta_X = meta.get("X")
    if X is not None:
        X_use = np.asarray(X, dtype=np.float64)
        if meta_X is not None:
            mx_arr = np.asarray(meta_X, dtype=np.float64)
            if not _allclose_scale_rel(X_use, mx_arr, rtol=1e-10, per_column=True):
                raise ValueError(
                    "Explicit `X` override conflicts with the fitted design matrix stored in result['_receipt_meta']."
                )
    elif meta_X is not None:
        X_use = np.asarray(meta_X, dtype=np.float64)
    else:
        raise ValueError(
            "Design matrix `X` not found in result['_receipt_meta'] "
            "(cell_csr / manifold single-cell fits do not emit bulk receipts; use "
            "generate_streaming_feature_receipt for streaming single-cell, or pass `X=...` for raw bulk fits)."
        )
    if X_use.ndim != 2 or X_use.shape[1] != F:
        raise ValueError(f"X shape {X_use.shape} does not match fit['beta'] columns F={F}.")
    N = int(X_use.shape[0])

    meta_c = meta.get("contrast")
    if contrast is not None:
        c_use = np.asarray(contrast, dtype=np.float64).reshape(-1)
        if meta_c is not None:
            mc_arr = np.asarray(meta_c, dtype=np.float64).reshape(-1)
            if not _allclose_scale_rel(c_use, mc_arr, rtol=1e-10, per_entry=True):
                raise ValueError(
                    "Explicit `contrast` override conflicts with the fitted contrast stored in result['_receipt_meta']."
                )
    elif meta_c is not None:
        c_use = np.asarray(meta_c, dtype=np.float64).reshape(-1)
    else:
        raise ValueError(
            "Contrast vector `contrast` not found in result['_receipt_meta']; pass `contrast=...` explicitly."
        )
    if c_use.shape != (F,):
        raise ValueError(f"contrast length {c_use.shape[0]} does not match X columns F={F}.")

    def _labels_equal(a: Sequence[Any], b: Sequence[Any]) -> bool:
        if len(a) != len(b):
            return False
        ka = tuple(id_key(x) for x in a)
        kb = tuple(id_key(x) for x in b)
        if ka == kb:
            return True
        # Allow stringified explicit labels only when collision-free canonical string forms match
        if all(isinstance(x, str) for x in a) or all(isinstance(x, str) for x in b):
            ua = _unique_str_labels(a)
            ub = _unique_str_labels(b)
            if ua == ub and len(set(ua)) == len(a):
                return True
        return False

    # Resolve & strictly validate feature labels before indexing (preserving mixed scalar types)
    inferred_genes_counts_raw: tuple[Any, ...] | None = None
    if hasattr(counts, "var_names"):
        inferred_genes_counts_raw = _raw_scalar_tuple(counts.var_names)
    elif hasattr(counts, "index") and hasattr(counts, "iloc"):
        inferred_genes_counts_raw = _raw_scalar_tuple(counts.index)

    result_gids_raw_src = _first_non_none(
        meta.get("gene_ids_raw"),
        sub_res.get("gene_ids"),
        outer_gene_ids,
        meta.get("gene_ids"),
    )
    result_gids_raw = None if result_gids_raw_src is None else _raw_scalar_tuple(result_gids_raw_src)
    explicit_gids_raw = None if gene_ids is None else _raw_scalar_tuple(gene_ids)

    if explicit_gids_raw is not None and result_gids_raw is not None and not _labels_equal(explicit_gids_raw, result_gids_raw):
        raise ValueError("Explicit `gene_ids` do not match feature labels stored in result.")
    expected_gids_raw = _first_non_none(explicit_gids_raw, result_gids_raw)
    if expected_gids_raw is not None and inferred_genes_counts_raw is not None and not _labels_equal(inferred_genes_counts_raw, expected_gids_raw):
        raise ValueError(
            "counts feature labels/order do not match fitted result gene_ids; align counts before generating a receipt."
        )

    gids_src_raw = _first_non_none(expected_gids_raw, inferred_genes_counts_raw)
    if gids_src_raw is not None:
        gids = _unique_str_labels(gids_src_raw)
        if len(gids) != G:
            raise ValueError(f"gene_ids length ({len(gids)}) does not match G={G}.")
    else:
        gids = tuple(f"G{i}" for i in range(G))

    if isinstance(feature, (int, np.integer)) and not isinstance(feature, (bool, np.bool_)):
        g_idx = int(feature)
        if g_idx < 0:
            g_idx += G
        if g_idx < 0 or g_idx >= G:
            raise IndexError(f"Feature index {int(feature)} out of bounds for G={G}.")
    elif isinstance(feature, str):
        try:
            g_idx = gids.index(feature)
        except ValueError as exc:
            raise KeyError(f"Feature {feature!r} not found in gene_ids.") from exc
    else:
        raise TypeError(f"feature must be int or str, got {type(feature).__name__}.")
    fid = gids[g_idx]

    if "layer" in meta and layer is not None and layer != meta["layer"]:
        raise ValueError(
            f"Explicit `layer={layer!r}` conflicts with fitted layer {meta['layer']!r} stored in result['_receipt_meta']."
        )
    layer_use = layer if layer is not None else meta.get("layer")
    y_g, inferred_genes_chk, inferred_samples_raw = _extract_single_gene_counts(
        counts, g_idx, G, N, layer=layer_use
    )
    if expected_gids_raw is not None and inferred_genes_chk is not None and not _labels_equal(inferred_genes_chk, expected_gids_raw):
        raise ValueError(
            "counts feature labels/order do not match fitted result gene_ids; align counts before generating a receipt."
        )

    # Resolve & strictly validate per-sample log_offset for this feature (1D AND 2D!)
    if log_offset is not None:
        off_in = np.asarray(log_offset, dtype=np.float64)
        if off_in.ndim == 1 and off_in.shape == (N,):
            off_g = off_in.copy()
        elif off_in.ndim == 2 and off_in.shape == (G, N):
            off_g = np.asarray(off_in[g_idx], dtype=np.float64).copy()
        else:
            raise ValueError(f"log_offset shape {off_in.shape} must be (N={N},) or (G={G}, N={N}).")
        if meta.get("log_offset") is not None:
            meta_off_1d = np.asarray(meta["log_offset"], dtype=np.float64).reshape(N)
            if not _allclose_scale_rel(off_g, meta_off_1d, rtol=1e-10):
                raise ValueError(
                    "Explicit `log_offset` override conflicts with the fitted log_offset stored in result['_receipt_meta']."
                )
    elif is_oncology_per_copy and cn_total is not None and purity is not None:
        from .plugins.oncology import build_cnv_dosage_offset

        cn_arr = np.asarray(cn_total, dtype=np.float64)
        if cn_arr.ndim == 2 and cn_arr.shape == (G, N):
            cn_g = cn_arr[g_idx : g_idx + 1]
        elif cn_arr.ndim == 1 and cn_arr.shape == (N,):
            cn_g = cn_arr.reshape(1, N)
        else:
            raise ValueError(f"cn_total shape {cn_arr.shape} must be (G={G}, N={N}) or (N={N},).")
        pur_arr = np.asarray(purity, dtype=np.float64).reshape(N)
        it_arr = (
            np.asarray(is_tumor, dtype=bool).reshape(N)
            if is_tumor is not None
            else (pur_arr > 0.0)
        )
        log_cnv_g = build_cnv_dosage_offset(cn_g, pur_arr, is_tumor=it_arr)[0]
        base_off = np.asarray(meta["log_offset_base"], dtype=np.float64).reshape(N)
        cnv_med = np.asarray(meta.get("cnv_median_shift", np.zeros(N, dtype=np.float64)), dtype=np.float64).reshape(N)
        off_g = base_off + log_cnv_g - cnv_med
    elif meta.get("log_offset") is not None:
        off_g = np.asarray(meta["log_offset"], dtype=np.float64).reshape(N).copy()
    elif meta.get("log_offset_is_2d"):
        raise ValueError(
            "This result used a per-gene 2D log_offset (e.g. CNV per-copy offset); "
            "pass `log_offset=...` (shape (G, N) or length-N vector) or, for oncology per_copy, "
            "`cn_total=...`, `purity=...`, and `is_tumor=...`."
        )
    elif sub_res.get("size_factors") is not None:
        sf_arr = np.asarray(sub_res["size_factors"], dtype=np.float64).reshape(N)
        off_g = np.log(np.maximum(sf_arr, 1e-300))
        off_g = off_g - float(np.mean(off_g))
    else:
        off_g = np.zeros(N, dtype=np.float64)

    # Validate 2D per-gene offset against immutable fit-time fingerprint
    meta_off_fp = meta.get("log_offset_2d_fp")
    if meta_off_fp is not None:
        fp_ref = np.asarray(meta_off_fp[g_idx], dtype=np.float64)
        fp_got = _offset_row_fingerprint(off_g)[0]
        fp_scale = max(float(fp_ref[0]), 1.0)
        if fp_got[5] != fp_ref[5] or not bool(
            np.allclose(fp_got[:5], fp_ref[:5], rtol=1e-8, atol=1e-9 * fp_scale)
        ):
            raise ValueError(
                "Supplied 2D `log_offset` (or oncology CNV inputs) conflicts with the fitted per-gene "
                "log_offset fingerprint stored in result['_receipt_meta']."
            )

    # Validate clusters override against stored metadata (exact typed identities, incl. unclustered fits!)
    has_meta_cl = "clusters" in meta
    meta_cl = meta.get("clusters")
    if clusters is not None:
        cl_seq_in = _preserve_id_sequence(clusters)
        if len(cl_seq_in) != N:
            raise ValueError(f"clusters length ({len(cl_seq_in)}) does not match N={N}.")
        if has_meta_cl:
            if meta_cl is None:
                raise ValueError(
                    "Explicit `clusters` override conflicts with the originally unclustered fit stored in result['_receipt_meta']."
                )
            cl_seq_meta = _preserve_id_sequence(meta_cl)
            if len(cl_seq_meta) != N or [id_key(x) for x in cl_seq_in] != [id_key(x) for x in cl_seq_meta]:
                raise ValueError(
                    "Explicit `clusters` override conflicts with the fitted cluster identities stored in result['_receipt_meta']."
                )
        clusters_use: list[Any] | None = cl_seq_in
    elif meta_cl is not None:
        clusters_use = _preserve_id_sequence(meta_cl)
    else:
        clusters_use = None

    stored_groups = _first_non_none(fit.get("groups_effective"), meta.get("groups"))
    fit_k_grp = int(np.asarray(fit["phi_group"]).shape[1])
    fit_is_pooled = bool(meta.get("groups_pooled", fit_k_grp == 1))
    if groups is not None:
        if isinstance(groups, str):
            if groups.strip().lower() != "pooled":
                raise ValueError(f"Unsupported string groups={groups!r}; expected 'pooled' or length-N sequence.")
            if not fit_is_pooled:
                raise ValueError(
                    "Explicit `groups='pooled'` override conflicts with the multi-group dispersion fit stored in result."
                )
        else:
            grp_in_seq = _preserve_id_sequence(groups)
            if len(grp_in_seq) != N:
                raise ValueError(f"groups length ({len(grp_in_seq)}) must match N={N}.")
            u_gin, ginv_in = factor_ids(grp_in_seq, "groups")
            if fit_is_pooled:
                if len(u_gin) > 1:
                    raise ValueError(
                        "Explicit multi-group `groups` override conflicts with the pooled dispersion fit stored in result."
                    )
            elif stored_groups is not None:
                grp_st_seq = _preserve_id_sequence(stored_groups)
                if len(grp_st_seq) != N:
                    raise ValueError(f"groups length must match N={N}.")
                _, ginv_st = factor_ids(grp_st_seq, "groups")
                if not bool(np.array_equal(ginv_in, ginv_st)):
                    raise ValueError(
                        "Explicit `groups` override conflicts with the fitted dispersion groups stored in result."
                    )
    groups_raw = None if isinstance(groups, str) else _first_non_none(groups, stored_groups)
    c_huber = float(meta.get("c_huber", 1.8))
    gamma_scale_val = float(
        meta.get("gamma_scale", sub_res.get("gamma_scale", sub_res.get("gamma_used", 0.0)))
    )
    mu_scale_shift = float(meta.get("mu_scale_shift", 0.0))
    lfc_threshold = float(meta.get("lfc_threshold", 0.0))
    offset_label_dep = bool(meta.get("offset_label_dependent", False))
    modality = str(meta.get("modality", "bulk_rnaseq"))
    backend_meta = str(meta.get("backend", "auto")) if backend == "auto" else str(backend)
    from .native_backend import native_available as _qm_native_available

    use_native_eff = (backend_meta.lower() != "python") and _qm_native_available()

    # Validate sample_ids alignment (preserving mixed scalar types; only treat outer cell_ids as sample IDs when len == N)
    meta_sids_raw = _first_non_none(meta.get("sample_ids_raw"), meta.get("sample_ids"))
    sub_cids = sub_res.get("cell_ids")
    if sub_cids is not None and len(sub_cids) != N:
        sub_cids = None
    out_cids = outer_cell_ids
    if out_cids is not None and len(out_cids) != N:
        out_cids = None
    result_sids_raw_src = _first_non_none(meta_sids_raw, sub_cids, out_cids)
    result_sids_raw = None if result_sids_raw_src is None else _raw_scalar_tuple(result_sids_raw_src)
    explicit_sids_raw = None if sample_ids is None else _raw_scalar_tuple(sample_ids)

    if explicit_sids_raw is not None and result_sids_raw is not None and not _labels_equal(explicit_sids_raw, result_sids_raw):
        raise ValueError("Explicit `sample_ids` do not match sample labels stored in result.")
    expected_sids_raw = _first_non_none(explicit_sids_raw, result_sids_raw)
    if expected_sids_raw is not None and inferred_samples_raw is not None and not _labels_equal(inferred_samples_raw, expected_sids_raw):
        raise ValueError(
            "counts sample labels/order do not match fitted result sample_ids; align counts before generating a receipt."
        )
    meta_cnt_fp = meta.get("counts_fp")
    if meta_cnt_fp is not None:
        cfp_ref = np.asarray(meta_cnt_fp[g_idx], dtype=np.float64)
        cfp_got = _offset_row_fingerprint(y_g)[0]
        cfp_scale = max(float(cfp_ref[0]), 1.0)
        if cfp_got[5] != cfp_ref[5] or not bool(
            np.allclose(cfp_got[:5], cfp_ref[:5], rtol=1e-8, atol=1e-9 * cfp_scale)
        ):
            raise ValueError(
                "Supplied `counts` row values conflict with the fitted count-matrix fingerprint "
                "stored in result['_receipt_meta']."
            )
    sids_src_raw = _first_non_none(expected_sids_raw, inferred_samples_raw)
    if sids_src_raw is not None:
        sids = _unique_str_labels(sids_src_raw)
        if len(sids) != N:
            raise ValueError(f"sample_ids length ({len(sids)}) does not match N={N}.")
    else:
        sids = tuple(f"S{i:04d}" for i in range(N))

    if clusters_use is not None:
        if len(clusters_use) != N:
            raise ValueError(f"clusters length ({len(clusters_use)}) does not match N={N}.")
        uniq_cl, cl_inv_u = factor_ids(clusters_use, "clusters")
        cl_inv_u = cl_inv_u.astype(np.int64, copy=False)
        donor_labels = _unique_str_labels(uniq_cl)
        P_donors = len(donor_labels)
        n_obs_donor = np.bincount(cl_inv_u, minlength=P_donors).astype(np.int64)
    else:
        cl_inv_u = np.arange(N, dtype=np.int64)
        donor_labels = sids
        P_donors = N
        n_obs_donor = np.ones(N, dtype=np.int64)

    # Origin-detachment coordinate alignment (exact cancellation-free beta_sh when present)
    origin_shift = fit.get("_origin_shift")
    if origin_shift is not None and len(origin_shift) == 3:
        s_orig, u_orig, beta_sh = origin_shift
        X_eff = X_use - np.asarray(s_orig, dtype=np.float64)[None, :]
        c_eff = _shift_contrast_for_origin(c_use, s_orig, u_orig)
        beta_g = np.asarray(beta_sh[g_idx : g_idx + 1], dtype=np.float64)
    else:
        X_eff = X_use
        c_eff = c_use
        beta_g = beta_all[g_idx : g_idx + 1]

    phi_grp_all = np.asarray(fit["phi_group"], dtype=np.float64)
    phi_g = np.asarray(phi_grp_all[g_idx : g_idx + 1], dtype=np.float64)
    phi_raw_src = fit.get("phi_raw_group")
    phi_raw_g = (
        np.asarray(phi_raw_src[g_idx : g_idx + 1], dtype=np.float64)
        if phi_raw_src is not None
        else phi_g.copy()
    )
    K_grp = int(phi_g.shape[1])
    if groups_raw is not None and K_grp > 1:
        _, grp_inv = factor_ids(_preserve_id_sequence(groups_raw), "groups")
        grp_inv = np.clip(grp_inv.astype(np.int64, copy=False), 0, K_grp - 1)
    else:
        grp_inv = np.zeros(N, dtype=np.int64)

    # Extract headline parametric summaries
    if is_oncology_per_copy:
        cnv_m = sub_res["cnv_decomposition"]
        lfc_fit_g = float(fit["lfc_log2"][g_idx])
        eff_g = float(cnv_m["transcriptional_lfc_log2"][g_idx])
        se_fit_g = float(fit["se_log2"][g_idx])
        se_tot_g = float(cnv_m["transcriptional_se_total_log2"][g_idx])
        df_eff_g = float(cnv_m["transcriptional_df_eff"][g_idx])
        p_comp_g = float(cnv_m["transcriptional_p_comp"][g_idx])
        q_comp_g = float(cnv_m["transcriptional_q_comp"][g_idx])
        p_scale_g = float(cnv_m["transcriptional_p_scale"][g_idx])
        q_scale_g = float(cnv_m["transcriptional_q_scale"][g_idx])
        gamma_star_g = float(cnv_m["transcriptional_gamma_star"][g_idx])
        t_stat_arr = fit.get("t_stat")
    else:
        lfc_fit_g = float(fit["lfc_log2"][g_idx])
        eff_g = float(sub_res["lfc_log2"][g_idx]) if use_scale else lfc_fit_g
        se_fit_g = float(
            fit["se_log2"][g_idx]
            if "se_log2" in fit
            else (sub_res["se_comp_log2"][g_idx] if "se_comp_log2" in sub_res else sub_res["se_log2"][g_idx])
        )
        se_tot_g = float(
            sub_res["se_total_log2"][g_idx]
            if "se_total_log2" in sub_res
            else math.hypot(se_fit_g, gamma_scale_val)
        )
        df_eff_g = float(sub_res["df_eff"][g_idx])
        p_comp_g = float(sub_res["p_comp"][g_idx])
        q_comp_g = float(sub_res["q_comp"][g_idx])
        p_scale_g = float(sub_res["p_scale"][g_idx])
        q_scale_g = float(sub_res["q_scale"][g_idx])
        gs_arr = sub_res.get("gamma_star")
        gamma_star_g = None if gs_arr is None else float(gs_arr[g_idx])
        t_stat_arr = fit.get("t_stat", sub_res.get("t_stat"))

    testable_arr = np.asarray(fit.get("testable", sub_res.get("testable", np.ones(G, dtype=bool))), dtype=bool)
    testable_g = bool(testable_arr[g_idx])
    n_tests = max(int(np.sum(testable_arr)), 1)

    sep_arr = fit.get("is_separated", fit.get("separated"))
    is_separated_g = bool(np.asarray(sep_arr, dtype=bool)[g_idx]) if sep_arr is not None else False

    # Preserve compositional SE independently of mu_scale_shift (incl. Firth profile-deviance SE!)
    if not use_scale:
        if t_stat_arr is not None and math.isfinite(float(t_stat_arr[g_idx])):
            stat_use = float(t_stat_arr[g_idx])
        elif math.isfinite(eff_g) and math.isfinite(se_fit_g) and se_fit_g > 0.0:
            stat_use = eff_g / se_fit_g
        else:
            stat_use = math.nan
        se_use = se_fit_g
        if (
            testable_g
            and math.isfinite(stat_use)
            and stat_use != 0.0
            and math.isfinite(eff_g)
            and eff_g != 0.0
            and math.isfinite(se_fit_g)
            and se_fit_g > 0.0
        ):
            se_null = abs(eff_g) / abs(stat_use)
            if se_null < se_fit_g * (1.0 - 1e-6):
                se_use = se_null
        p_param_use = p_comp_g
        q_val_use = q_comp_g
    else:
        se_use = se_tot_g
        p_param_use = p_scale_g
        q_val_use = q_scale_g
        d_thr = max(abs(eff_g) - max(0.0, lfc_threshold), 0.0) if math.isfinite(eff_g) else math.nan
        if math.isfinite(d_thr) and math.isfinite(se_use) and se_use > 0.0:
            stat_use = math.copysign(d_thr / se_use, eff_g) if d_thr > 0.0 else 0.0
        else:
            stat_use = math.nan

    sample_w = np.asarray(fit.get("sample_weights", np.ones(N, dtype=np.float64)), dtype=np.float64).reshape(N)
    cl_w_raw = fit.get("cluster_weights")
    cl_w = None if cl_w_raw is None else np.asarray(cl_w_raw, dtype=np.float64).reshape(N)

    # Exact-copy reduction matching fit_huber_nb_glm (both whole-panel & per-gene Python layouts)
    y_red, X_red, off_red, grp_red, cl_inv_red, sw_red, clw_red = _apply_exact_copy_reduction_single_gene(
        y_g,
        X_eff,
        off_g,
        grp_inv,
        cl_inv_u if clusters_use is not None else None,
        sample_w,
        cl_w,
        fit,
    )
    N_red = int(X_red.shape[0])
    cl_inv_red_full = cl_inv_red if cl_inv_red is not None else np.arange(N_red, dtype=np.int64)

    # Classify randomization group on the exact reduced geometry; suppress exact-valid under label-dependent Hodge
    if offset_label_dep:
        r_kind = "unsupported"
        rand_info: dict[str, Any] = {
            "kind": "unsupported",
            "note": (
                "Normalization offsets used design/contrast-aware Hodge gauge estimation; "
                "unconditional label-permutation exactness does not hold without re-estimating "
                "Hodge inside each permutation."
            ),
        }
    else:
        rand_info = _classify_pseudobulk_randomization_design(X_red, c_eff, cl_inv_red_full, P_donors)
        r_kind = str(rand_info["kind"])

    fin_inputs = (
        testable_g
        and bool(np.all(np.isfinite(y_red) & (y_red >= 0.0)))
        and bool(np.all(np.isfinite(off_red)))
        and bool(np.all(np.isfinite(beta_g)))
        and bool(np.all(np.isfinite(phi_g)))
    )

    df_res_val: float | None = None
    df_prior_val: float | None = None
    rv_cr2_val: float | None = None if rv_cr2 is None else float(rv_cr2)
    extra_warnings: list[str] = []
    scale_boundary_guarded = bool(
        use_scale
        and testable_g
        and math.isfinite(p_param_use)
        and p_param_use >= 1.0 - 1e-12
        and math.isfinite(stat_use)
        and abs(stat_use) > 1e-6
        and (gamma_star_g is None or gamma_star_g == 0.0)
    )
    if is_separated_g:
        extra_warnings.append(
            "Separated / Firth-penalized feature: df and SE reflect Firth profile-likelihood rescue "
            "rather than ordinary NB sandwich."
        )
    if scale_boundary_guarded:
        extra_warnings.append(
            "Empty-arm scale boundary safeguard: scale_propagate_from_fit forced p_scale=1.0 and "
            "gamma_star=0.0 so a scale shift opposing an unbounded empty-arm estimate cannot "
            "manufacture false significance."
        )

    fast_moments_eff = (
        bool(meta["fast_moments"])
        if "fast_moments" in meta and meta["fast_moments"] is not None
        else bool(use_native_eff)
    )
    if fin_inputs:
        df_res_raw, model_var_phys, sw_hw, Q_eq, c_q_phys, beta_q = _single_gene_nb_cr2_df_res(
            y_red,
            X_red,
            off_red,
            beta_g,
            c_eff,
            phi_g,
            phi_raw_g,
            grp_red,
            cl_inv_red,
            P_donors,
            sw_red,
            clw_red,
            c_huber,
            fast_moments=fast_moments_eff,
            use_native_moments=use_native_eff,
        )
        # Never infer an ordinary-NB sandwich df_res or EB increment for Firth-rescued separated genes
        if (not is_separated_g) and math.isfinite(df_res_raw):
            df_res_val = df_res_raw
            df_tol_g = 1e-9 * max(1.0, abs(df_res_raw))
            if math.isfinite(df_eff_g) and df_eff_g >= df_res_raw - df_tol_g:
                df_prior_val = 0.0 if abs(df_eff_g - df_res_raw) <= df_tol_g else max(0.0, df_eff_g - df_res_raw)

        se_model_arr = fit.get("se_model_log2")
        if se_model_arr is not None and math.isfinite(float(se_model_arr[g_idx])) and float(se_model_arr[g_idx]) > 0.0:
            se_model_g = float(se_model_arr[g_idx])
        else:
            se_model_g = math.sqrt(max(model_var_phys, 1e-18)) / math.log(2.0)

        # Build CR2 DonorEvidence in the exact equilibrated unit-RMS basis (Q_eq, c_q_phys, beta_q)
        # so donor scores are 100% invariant to predictor column rescaling (e.g. 1e-8 or 1e+8).
        fit_1g: dict[str, Any] = {
            "beta": beta_q,
            "phi_group": phi_g,
            "sample_weights": sw_hw,
            "testable": np.array([True], dtype=bool),
            "lfc_log2": np.array([lfc_fit_g], dtype=np.float64),
            "se_model_log2": np.array([se_model_g], dtype=np.float64),
        }
        ev_cr2, prec_soa, _ = _build_pseudobulk_donor_evidence(
            y_red,
            Q_eq,
            off_red,
            c_q_phys,
            fit_1g,
            donor_labels,
            (fid,),
            n_obs_donor,
            clusters_pb=cl_inv_red,
            groups_pb=grp_red,
            c_huber=c_huber,
            use_native=use_native_eff,
            pre_equilibrated=True,
        )

        # Center log offsets before clipping so additive offset shifts preserve exact relative exposures
        off_red_c = off_red - float(np.median(off_red))
        E_unit = np.exp(np.clip(off_red_c, -50.0, 50.0))
        if r_kind == "donor_two_arm":
            donor_arm = np.asarray(rand_info["donor_arm"], dtype=np.uint8)
            if clusters_use is None:
                y_don = y_red
                E_don = E_unit
            else:
                y_don = np.zeros((1, P_donors), dtype=np.float64)
                E_don = np.zeros(P_donors, dtype=np.float64)
                for p_i in range(P_donors):
                    pm = cl_inv_red_full == p_i
                    y_don[0, p_i] = float(np.sum(y_red[0, pm]))
                    E_don[p_i] = float(np.sum(E_unit[pm]))
            null_soa = _arm_blind_two_arm_null_scores(
                y_don, E_don, np.array([True], dtype=bool), c_huber, use_native=use_native_eff
            )
            evidence = DonorEvidence(
                donor_ids=donor_labels,
                orth_scores=null_soa,
                feature_ids=(fid,),
                n_obs=n_obs_donor,
                beta_d=ev_cr2.beta_d,
                precision_d=prec_soa,
                arm_labels=donor_arm,
                design_type="two_arm",
                modality=modality,
                metadata={"randomization_group": "donor_two_arm", "exact_valid": True},
            )
        elif r_kind == "within_donor_paired":
            unit_arm = np.asarray(rand_info["unit_arm"], dtype=np.uint8)
            y_pair = np.zeros((1, P_donors, 2), dtype=np.float64)
            E_pair = np.zeros((P_donors, 2), dtype=np.float64)
            for p_i in range(P_donors):
                for a_i in (0, 1):
                    pm = (cl_inv_red_full == p_i) & (unit_arm == a_i)
                    if np.any(pm):
                        y_pair[0, p_i, a_i] = float(np.sum(y_red[0, pm]))
                        E_pair[p_i, a_i] = float(np.sum(E_unit[pm]))
            pair_soa = _paired_within_donor_null_scores(y_pair, E_pair, np.array([True], dtype=bool))
            evidence = DonorEvidence(
                donor_ids=donor_labels,
                orth_scores=pair_soa,
                feature_ids=(fid,),
                n_obs=n_obs_donor,
                beta_d=pair_soa,
                precision_d=prec_soa,
                arm_labels=None,
                design_type="paired",
                modality=modality,
                metadata={"randomization_group": "within_donor_paired", "exact_valid": True},
            )
        else:
            evidence = DonorEvidence(
                donor_ids=donor_labels,
                orth_scores=ev_cr2.orth_scores,
                feature_ids=(fid,),
                n_obs=n_obs_donor,
                beta_d=ev_cr2.beta_d,
                precision_d=prec_soa,
                arm_labels=None,
                design_type="cr2",
                modality=modality,
                metadata={
                    "randomization_group": "unsupported",
                    "exact_valid": False,
                    "randomization_note": str(rand_info.get("note", "")),
                },
            )

        if compute_rv_cr2 and rv_cr2_val is None:
            from .sensitivity import cr2_robustness_frontier, working_linearization_from_nb_fit

            mu_g = np.exp(np.clip(off_red[None, :] + beta_q @ Q_eq.T, -20.0, 40.0))
            phi_mat_g = np.where(
                np.isfinite(phi_g[:, grp_red]) & (phi_g[:, grp_red] > 0.0),
                phi_g[:, grp_red],
                1e-4,
            )
            yw, ww = working_linearization_from_nb_fit(
                y_red, Q_eq, beta_q, mu_g, phi_mat_g, sample_weights=sw_hw, c_huber=c_huber
            )
            if bool(np.all(np.isfinite(yw[0]))):
                rv_res = cr2_robustness_frontier(
                    Q_eq,
                    yw[0],
                    c_q_phys,
                    clusters=cl_inv_red,
                    weights=ww[0],
                    alpha=alpha,
                    gamma_scale=(gamma_scale_val if use_scale else 0.0),
                    mu_scale_shift=(mu_scale_shift if use_scale else 0.0),
                    lfc_threshold=(lfc_threshold if use_scale else 0.0),
                    effect_scale=1.0 / math.log(2.0),
                    compute_frontier=False,
                )
                rv_cand = float(rv_res["rv_cr2"])
                if math.isfinite(rv_cand):
                    rv_cr2_val = rv_cand
    else:
        extra_warnings.append(
            "Feature flagged untestable (separated, zero-count, non-finite, or unit-leverage cluster); "
            "receipt reflects null sentinel."
        )
        zeros = np.zeros((P_donors, 1), dtype=np.float64)
        if r_kind == "donor_two_arm":
            evidence = DonorEvidence(
                donor_ids=donor_labels,
                orth_scores=zeros,
                feature_ids=(fid,),
                n_obs=n_obs_donor,
                arm_labels=np.asarray(rand_info["donor_arm"], dtype=np.uint8),
                design_type="two_arm",
                modality=modality,
                metadata={"randomization_group": "donor_two_arm", "exact_valid": True},
            )
        elif r_kind == "within_donor_paired":
            evidence = DonorEvidence(
                donor_ids=donor_labels,
                orth_scores=zeros,
                feature_ids=(fid,),
                n_obs=n_obs_donor,
                design_type="paired",
                modality=modality,
                metadata={"randomization_group": "within_donor_paired", "exact_valid": True},
            )
        else:
            evidence = DonorEvidence(
                donor_ids=donor_labels,
                orth_scores=zeros,
                feature_ids=(fid,),
                n_obs=n_obs_donor,
                design_type="cr2",
                modality=modality,
                metadata={
                    "randomization_group": "unsupported",
                    "exact_valid": False,
                    "randomization_note": str(rand_info.get("note", "")),
                },
            )

    return generate_feature_receipt(
        evidence,
        feature=0,
        effect=eff_g,
        se=se_use,
        stat=stat_use,
        df=df_eff_g,
        df_residual=df_res_val,
        df_prior=df_prior_val,
        eb_mode=meta.get("eb_mode"),
        eb_sample=_bulk_eb_sample(fit.get("_eb_replay"), g_idx, se_fit_g) if testable_g else None,
        p_param=p_param_use,
        q_val=q_val_use,
        rv_cr2=rv_cr2_val,
        gamma_star=gamma_star_g,
        gamma_scale=gamma_scale_val,
        scale_test=bool(use_scale),
        mu_scale_shift=(mu_scale_shift if use_scale else None),
        lfc_threshold=(lfc_threshold if use_scale else None),
        scale_boundary_guarded=scale_boundary_guarded,
        extra_warnings=extra_warnings or None,
        max_flips=max_flips,
        seed=seed,
        alpha=alpha,
        n_tests=n_tests,
        backend=backend,
        studentized=studentized,
    )


def generate_proteomics_feature_receipt(
    result: Mapping[str, Any],
    feature: int | str = 0,
    *,
    max_flips: int = 131072,
    seed: int = 0,
    alpha: float = 0.05,
    studentized: bool | str = "auto",
    backend: str = "auto",
) -> FeatureMathReceipt:
    """Emit a verified Layer 2 ``FeatureMathReceipt`` for a protein from proteomics wrappers.

    Accepts outputs from ``run_proteomics_dataframe``, ``run_proteomics_gh_mnar_de``,
    or ``run_tobit_mnar_de`` (when ``result['donor_evidence']`` is populated).
    Automatically populates ``effect``, ``se``, ``stat``, ``df``, ``p_param``, ``q_val``,
    and ``n_tests`` so the receipt matches the published proteomics summary table.
    """
    if not isinstance(result, Mapping):
        raise TypeError(
            f"result must be a mapping from run_proteomics_dataframe / run_proteomics_gh_mnar_de, "
            f"got {type(result).__name__}."
        )
    ev = result.get("donor_evidence")
    if ev is None:
        raise ValueError(
            "result['donor_evidence'] is None; run run_proteomics_dataframe(..., return_evidence=True) "
            "or attach build_proteomics_donor_evidence(...) before generating a proteomics receipt."
        )
    idx = ev.feature_index(feature)

    def _pick(keys: tuple[str, ...]) -> float | None:
        for k in keys:
            v = result.get(k)
            if v is not None:
                arr = np.asarray(v, dtype=np.float64).reshape(-1)
                if idx < arr.size:
                    return float(arr[idx])
        return None

    eff = _pick(("lfc_log2",))
    se = _pick(("se_log2", "se_cr2_log2"))
    stat = _pick(("t_stat",))
    df = _pick(("df_eff", "df_cr2"))
    p_param = _pick(("p_raw", "p_comp"))
    q_val = _pick(("q_fdr", "q_bh", "q_comp"))
    n_tests: int | None = None
    extra_warnings: list[str] = []
    t_mask = result.get("testable", result.get("valid_protein"))
    if t_mask is not None:
        t_arr = np.asarray(t_mask, dtype=bool).reshape(-1)
        n_tests = int(np.sum(t_arr))
        if idx < t_arr.size and not bool(t_arr[idx]):
            eff = math.nan
            se = math.nan
            stat = math.nan
            df = math.nan
            p_param = math.nan
            q_val = math.nan
            extra_warnings.append(
                "Feature is marked untestable/invalid in the proteomics fit; parametric fields are NaN."
            )

    return generate_feature_receipt(
        ev,
        feature=idx,
        effect=eff,
        se=se,
        stat=stat,
        df=df,
        p_param=p_param,
        q_val=q_val,
        extra_warnings=extra_warnings or None,
        max_flips=max_flips,
        seed=seed,
        alpha=alpha,
        n_tests=n_tests,
        studentized=studentized,
        backend=backend,
    )
