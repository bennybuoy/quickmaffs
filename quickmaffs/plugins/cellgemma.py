"""Calibrated CellGemma (google/cellgemma-e4b) downstream perturbation bridge for quickmaffs.

Implements the empirically calibrated workflow established across 340 two-platform GBM runs:
  1. Per-perturbation assay-matched `mean_delta_global` (`k562` for CRISPR, `tahoe` for drugs,
     `parse` for cytokines) in `Mean Global prediction:` rather than zero-shift.
  2. Optional mitochondrial (`MT-*`) gene stripping on 10x Chromium pseudobulk baselines.
  3. Strict `bfloat16` compute (even under 4-bit NF4 on T4; Gemma 4 activations overflow `float16`).
  4. Paired empirical negative-control scoring (zero-expression genes for CRISPR; inert compounds
     for drugs) with strict platform inference (ignoring unknown `"default"`), automatic self-target
     exclusion (from `genes` or `pert_id`), case-insensitive deduplication, nominal Fisher exact
     scores, and Benjamini-Hochberg `q_bh` adjustment.
  5. Self-terminating Colab notebook generation with OOM-safe atomic batch commits, partial-result
     preservation on error, and fail-safe `try ... finally: time.sleep(35); runtime.unassign()`.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .._special import chi2_sf, t_sf_two_sided
from ..exact_inference import DonorEvidence, exact_perm_2arm_cr2
from ..multicontrast import _smyth_eb_parameters_pure
from ..receipts import FeatureMathReceipt, generate_feature_receipt
from .pathway import _hypergeom_sf

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

DEFAULT_ASSAY_BY_KIND: dict[str, str] = {
    "crispr": "k562",
    "drug": "tahoe",
    "cytokine": "parse",
}

DEFAULT_NEG_CRISPR_GENES: tuple[str, ...] = ("OR1A1", "OR4F5", "INS", "PRM1")
DEFAULT_NEG_DRUGS: tuple[dict[str, str], ...] = (
    {
        "id": "neg_acetaminophen",
        "kind": "drug",
        "name": "Acetaminophen",
        "smiles": "CC(=O)NC1=CC=C(C=C1)O",
        "conc": "0.5 uM",
    },
    {
        "id": "neg_aspirin",
        "kind": "drug",
        "name": "Aspirin",
        "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "conc": "0.5 uM",
    },
)

_PERT_ID_SINGLE_RE = re.compile(r"^(?:neg_)?(?:crispr|ko|cyto)_([A-Za-z0-9\-]+?)(?:_neg)?$", re.I)
_PERT_ID_DUAL_RE = re.compile(r"^dual_([A-Za-z0-9\-]+)_([A-Za-z0-9\-]+)$", re.I)


def pseudobulk_log1p_cp10k(
    linear_expr_by_gene: Mapping[str, float],
    kg_gene_universe: set[str],
    *,
    strip_mt: bool = False,
    strip_mt_after_norm: bool = True,
) -> dict[str, float]:
    """Normalize a pseudobulk linear expression vector to `log1p(CP10K)` inside CellGemma's KG universe.

    By default (`strip_mt_after_norm=True`), normalizes across all matched protein-coding genes first
    and then optionally removes `MT-*` genes before ranking, matching the archived two-platform pipeline.
    """
    kg_upper = {str(g).upper() for g in kg_gene_universe}
    filtered: dict[str, float] = {}
    for g, raw_v in linear_expr_by_gene.items():
        gu = str(g).upper()
        val = float(raw_v)
        if gu not in kg_upper or not np.isfinite(val) or val < 0.0:
            continue
        if strip_mt and not strip_mt_after_norm and gu.startswith("MT-"):
            continue
        filtered[gu] = filtered.get(gu, 0.0) + val

    total = sum(v for v in filtered.values() if v > 0.0)
    if total <= 0.0:
        return {}
    scale = 10000.0 / total
    out = {g: float(np.log1p(v * scale)) for g, v in filtered.items() if v > 0.0}
    if strip_mt and strip_mt_after_norm:
        out = {g: v for g, v in out.items() if not g.startswith("MT-")}
    return out


def build_calibrated_prompt(
    perturbation_text: str,
    log1p_cp10k: Mapping[str, float],
    mean_delta_global: Mapping[str, float],
    *,
    top_k: int = 1000,
) -> str:
    """Build a verbatim Gemma-4-wrapped CellGemma prompt with assay-matched `Mean Global prediction:`.

    Explicitly retains zero-valued genes in `log1p_cp10k` when applying positive `mean_delta_global`
    shifts, while filtering `Source:` strictly to `expr > 0`.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    md_upper = {str(k).upper(): float(v) for k, v in mean_delta_global.items()}
    all_expr = {str(g).upper(): float(v) for g, v in log1p_cp10k.items() if np.isfinite(float(v)) and float(v) >= 0.0}
    src_ranked = [
        g for g, v in sorted(all_expr.items(), key=lambda kv: (-kv[1], kv[0])) if v > 0.0
    ][:top_k]

    shifted: list[tuple[float, str]] = []
    for g, v in all_expr.items():
        nv = max(0.0, v + md_upper.get(g, 0.0))
        if nv > 0.0:
            shifted.append((nv, g))
    shifted.sort(key=lambda x: (-x[0], x[1]))
    mg_ranked = [g for _, g in shifted[:top_k]]

    prompt = (
        f"{PREAMBLE}\n\n{perturbation_text.strip()}\n\n"
        f"Source: {' '.join(src_ranked)}\n\n"
        f"Mean Global prediction: {' '.join(mg_ranked)}\n"
        "Target: "
    )
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def parse_residual_tokens(
    raw_text: str,
    *,
    valid_genes: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Parse ordered unique `+GENE` / `-GENE` residual tokens emitted by CellGemma.

    When `valid_genes` is provided, off-vocabulary or truncated tokens (e.g. `+M`) are discarded.
    """
    valid_upper = {str(g).upper() for g in valid_genes} if valid_genes is not None else None
    up: list[str] = []
    down: list[str] = []
    seen: set[str] = set()
    for tok in raw_text.split():
        if len(tok) < 2 or tok[0] not in ("+", "-"):
            continue
        g = tok[1:].upper()
        if valid_upper is not None and g not in valid_upper:
            continue
        if g in seen:
            continue
        seen.add(g)
        (up if tok[0] == "+" else down).append(g)
    return up, down


def infer_platform(rec: Mapping[str, Any]) -> str:
    """Infer sequencing platform from `platform` or `state` prefix (`ss2_` / `tenx_` / `neftel_`)."""
    explicit = rec.get("platform")
    if explicit:
        return str(explicit)
    st = str(rec.get("state", ""))
    if st.startswith("tenx_"):
        return "tenx"
    if st.startswith("ss2_") or st.startswith("neftel_"):
        return "ss2"
    return "default"


def _infer_target_genes(rec: Mapping[str, Any]) -> set[str]:
    """Extract self-target genes from `genes` or standard `pert_id` naming (`crispr_X`, `ko_X`, `dual_X_Y`)."""
    raw_genes = rec.get("genes")
    if isinstance(raw_genes, str):
        g_clean = raw_genes.strip().upper()
        out = {g_clean} if g_clean else set()
    else:
        out = {str(g).upper() for g in (raw_genes or ()) if str(g).strip()}
    if out:
        return out
    pid = str(rec.get("pert_id", "")).strip()
    if not pid:
        return out
    m_dual = _PERT_ID_DUAL_RE.match(pid)
    if m_dual:
        out.add(m_dual.group(1).upper())
        out.add(m_dual.group(2).upper())
        return out
    m_single = _PERT_ID_SINGLE_RE.match(pid)
    if m_single:
        out.add(m_single.group(1).upper())
    return out


def _bh_adjust(p_vals: Sequence[float]) -> list[float]:
    m = len(p_vals)
    if m == 0:
        return []
    order = np.argsort(p_vals)
    q = np.empty(m, dtype=float)
    running = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = int(order[rank_rev])
        val = min(running, float(p_vals[idx]) * m / (rank_rev + 1))
        running = val
        q[idx] = min(1.0, val)
    return q.tolist()


@dataclass(frozen=True)
class CalibratedGeneHit:
    gene: str
    direction: str
    active_hits: int
    n_active: int
    neg_hits: int
    n_neg: int
    fisher_p: float
    q_bh: float
    platforms_hit: tuple[str, ...]


def score_against_negative_controls(
    active_runs: Sequence[Mapping[str, Any]],
    neg_runs: Sequence[Mapping[str, Any]],
    *,
    direction: str = "down",
    exclude_genes: Iterable[str] = (),
    exclude_self: bool = True,
    min_active_hits: int = 3,
    require_multi_platform: bool = True,
    require_matched_control_platforms: bool = True,
    alpha: float = 0.05,
    use_bh: bool = False,
) -> list[CalibratedGeneHit]:
    """Rank reproducible perturbation genes via one-sided Fisher test against matched negative controls.

    Notes:
      - Unknown `"default"` platforms are never counted toward `require_multi_platform`.
      - When `require_matched_control_platforms=True`, raises `ValueError` if an active known
        platform has zero corresponding negative-control runs.
      - When `active_runs` or `neg_runs` include overlapping patient/pooled baselines, `fisher_p`
        and `q_bh` serve as nominal empirical-null enrichment scores rather than independent
        patient-level significance tests.
    """
    if direction not in ("up", "down"):
        raise ValueError("direction must be 'up' or 'down'")
    if min_active_hits < 1:
        raise ValueError("min_active_hits must be >= 1")
    excluded = {str(g).upper() for g in exclude_genes}
    if exclude_self:
        for r in active_runs:
            excluded.update(_infer_target_genes(r))
    n_act = len(active_runs)
    n_neg = len(neg_runs)
    if n_act == 0 or n_neg == 0:
        return []

    act_known_plats = {infer_platform(r) for r in active_runs} - {"default"}
    neg_known_plats = {infer_platform(r) for r in neg_runs} - {"default"}
    if require_matched_control_platforms and act_known_plats:
        missing = sorted(act_known_plats - neg_known_plats)
        if missing:
            raise ValueError(f"Negative controls missing for active platform(s): {missing}")

    act_cnt: Counter[str] = Counter()
    act_plats: dict[str, set[str]] = {}
    for r in active_runs:
        plat = infer_platform(r)
        uniq_genes = {str(g).upper() for g in r[direction]}
        for gu in uniq_genes:
            if gu in excluded:
                continue
            act_cnt[gu] += 1
            if plat != "default":
                act_plats.setdefault(gu, set()).add(plat)

    neg_cnt: Counter[str] = Counter()
    for r in neg_runs:
        uniq_genes = {str(g).upper() for g in r[direction]}
        for gu in uniq_genes:
            if gu in excluded:
                continue
            neg_cnt[gu] += 1

    universe = sorted(set(act_cnt.keys()) | set(neg_cnt.keys()))
    if universe:
        a_arr = np.fromiter((act_cnt[g] for g in universe), dtype=np.int64, count=len(universe))
        b_arr = np.fromiter((n_act - act_cnt[g] for g in universe), dtype=np.int64, count=len(universe))
        c_arr = np.fromiter((neg_cnt[g] for g in universe), dtype=np.int64, count=len(universe))
        d_arr = np.fromiter((n_neg - neg_cnt[g] for g in universe), dtype=np.int64, count=len(universe))
        raw_ps = _hypergeom_sf(a_arr, b_arr, c_arr, d_arr).tolist()
    else:
        raw_ps = []
    p_map = dict(zip(universe, raw_ps))
    q_map = dict(zip(universe, _bh_adjust(raw_ps)))

    hits: list[CalibratedGeneHit] = []
    for g, k in act_cnt.items():
        if k < min_active_hits:
            continue
        plats = tuple(sorted(act_plats.get(g, ())))
        if require_multi_platform and len(plats) < 2:
            continue
        pval = p_map[g]
        qval = q_map[g]
        metric = qval if use_bh else pval
        if metric <= alpha:
            hits.append(
                CalibratedGeneHit(
                    gene=g,
                    direction=direction,
                    active_hits=k,
                    n_active=n_act,
                    neg_hits=neg_cnt[g],
                    n_neg=n_neg,
                    fisher_p=pval,
                    q_bh=qval,
                    platforms_hit=plats,
                )
            )
    hits.sort(key=lambda h: (h.fisher_p, -h.active_hits, h.neg_hits, h.gene))
    return hits


ALLOWED_PRIOR_SOURCE_MODES: frozenset[str] = frozenset({"external_reference", "null_intercept"})


def _parse_both_directions_raw(raw_text: str, valid_upper: set[str]) -> tuple[set[str], set[str]]:
    """Extract independent +GENE and -GENE sets from raw_text so '+X -X' cancels symmetrically."""
    u_set: set[str] = set()
    d_set: set[str] = set()
    for tok in raw_text.split():
        if len(tok) < 2 or tok[0] not in ("+", "-"):
            continue
        g = tok[1:].upper()
        if g not in valid_upper:
            continue
        if tok[0] == "+":
            u_set.add(g)
        else:
            d_set.add(g)
    return u_set, d_set


def cellgemma_signed_prior_scores(
    active_runs: Sequence[Mapping[str, Any]],
    neg_runs: Sequence[Mapping[str, Any]],
    gene_universe: Sequence[str],
    *,
    source_mode: str = "external_reference",
    exclude_genes: Iterable[str] = (),
    exclude_self: bool = True,
    min_active_hits: int = 1,
    require_multi_platform: bool = False,
    require_matched_control_platforms: bool = True,
    return_details: bool = False,
) -> np.ndarray | dict[str, Any]:
    """Map calibrated CellGemma ``+GENE`` / ``-GENE`` residual tokens into signed prior scores in ``[-1, 1]``.

    Designed for direct pass-through into ``quickmaffs.fm_cr2.ai_ihw_adjust`` and
    ``quickmaffs.fm_cr2.ai_mash_cr2`` (pure NumPy, zero SciPy).

    Prompt-Leakage Guard
    --------------------
    ``source_mode`` (and any record-level ``rec["source_mode"]`` metadata) MUST be
    ``"external_reference"`` (independent reference atlas/cohort) or ``"null_intercept"``
    (treatment-blind pooled ``H_0`` intercept ``mu_{0, g}``). Passing
    ``"target_control_arm"`` via either the function argument or any run record raises
    ``ValueError``.

    Platform-Stratified Calibration
    -------------------------------
    To eliminate platform confounding (e.g. imbalanced ``ss2`` vs ``tenx`` counts between
    active and negative runs), rate excess and exact one-sided Fisher calibration are
    computed **within each matched platform stratum** and combined via Cochran-Mantel-Haenszel
    harmonic stratum weights ``w_p = n_act_p * n_neg_p / (n_act_p + n_neg_p)`` and Fisher
    p-value combination across matched strata.
    """
    if not isinstance(source_mode, str):
        raise ValueError(f"source_mode must be a string in {sorted(ALLOWED_PRIOR_SOURCE_MODES)}, got {source_mode!r}.")
    sm_norm = source_mode.strip().lower()
    if sm_norm == "target_control_arm":
        raise ValueError(
            "Prompt-leakage guard triggered: source_mode='target_control_arm' is forbidden! "
            "Conditioning CellGemma's 'Source:' prompt on the target experiment's control arm "
            "leaks control-arm noise into the prior and breaks null ancillarity under H_0. "
            "Use source_mode='external_reference' (independent atlas/cohort) or "
            "source_mode='null_intercept' (treatment-blind pooled H_0 intercept mu_{0,g})."
        )
    if sm_norm not in ALLOWED_PRIOR_SOURCE_MODES:
        raise ValueError(
            f"Unsupported source_mode={source_mode!r}. Allowed values: {sorted(ALLOWED_PRIOR_SOURCE_MODES)}."
        )
    # Inspect record-level source_mode metadata across ALL active & negative runs
    for rec in (*active_runs, *neg_runs):
        rec_sm = rec.get("source_mode")
        if rec_sm is not None:
            if not isinstance(rec_sm, str):
                raise ValueError(f"Record source_mode must be a string, got {rec_sm!r}.")
            rec_sm_norm = rec_sm.strip().lower()
            if rec_sm_norm == "target_control_arm":
                raise ValueError(
                    "Prompt-leakage guard triggered: run record carries source_mode='target_control_arm'! "
                    "Rebuild prompts from an external reference or null-intercept baseline."
                )
            if rec_sm_norm not in ALLOWED_PRIOR_SOURCE_MODES:
                raise ValueError(
                    f"Unsupported record source_mode={rec_sm!r}. Allowed: {sorted(ALLOWED_PRIOR_SOURCE_MODES)}."
                )

    if isinstance(min_active_hits, (bool, np.bool_)) or not isinstance(min_active_hits, (int, np.integer)) or int(min_active_hits) < 1:
        raise ValueError(f"min_active_hits must be an integer >= 1, got {min_active_hits!r}.")
    min_hits_i = int(min_active_hits)

    genes_u = [str(g).upper() for g in gene_universe]
    G = len(genes_u)
    zeros = np.zeros(G, dtype=np.float64)
    if G == 0:
        if return_details:
            return {
                "scores": zeros,
                "genes": [],
                "score_up": zeros.copy(),
                "score_down": zeros.copy(),
                "fisher_p_up": np.ones(0, dtype=np.float64),
                "fisher_p_down": np.ones(0, dtype=np.float64),
                "active_up_hits": np.zeros(0, dtype=np.int64),
                "active_down_hits": np.zeros(0, dtype=np.int64),
                "neg_up_hits": np.zeros(0, dtype=np.int64),
                "neg_down_hits": np.zeros(0, dtype=np.int64),
                "source_mode": sm_norm,
            }
        return zeros

    n_act = len(active_runs)
    n_neg = len(neg_runs)
    if n_act == 0 or n_neg == 0:
        if return_details:
            return {
                "scores": zeros,
                "genes": list(gene_universe),
                "score_up": zeros.copy(),
                "score_down": zeros.copy(),
                "fisher_p_up": np.ones(G, dtype=np.float64),
                "fisher_p_down": np.ones(G, dtype=np.float64),
                "active_up_hits": np.zeros(G, dtype=np.int64),
                "active_down_hits": np.zeros(G, dtype=np.int64),
                "neg_up_hits": np.zeros(G, dtype=np.int64),
                "neg_down_hits": np.zeros(G, dtype=np.int64),
                "source_mode": sm_norm,
            }
        return zeros

    act_known_plats = {infer_platform(r) for r in active_runs} - {"default"}
    neg_known_plats = {infer_platform(r) for r in neg_runs} - {"default"}
    if require_matched_control_platforms and act_known_plats:
        missing = sorted(act_known_plats - neg_known_plats)
        if missing:
            raise ValueError(f"Negative controls missing for active platform(s): {missing}")

    excluded = {str(g).upper() for g in exclude_genes}
    if exclude_self:
        for r in active_runs:
            excluded.update(_infer_target_genes(r))

    universe_set = set(genes_u)

    def _extract_dir_genes(rec: Mapping[str, Any]) -> tuple[set[str], set[str]]:
        if "up" in rec or "down" in rec:
            u_raw = rec.get("up")
            d_raw = rec.get("down")
            u_set = (
                {u_raw.strip().upper()} if isinstance(u_raw, str) and u_raw.strip()
                else {str(g).upper() for g in (u_raw or ()) if str(g).strip()}
            )
            d_set = (
                {d_raw.strip().upper()} if isinstance(d_raw, str) and d_raw.strip()
                else {str(g).upper() for g in (d_raw or ()) if str(g).strip()}
            )
            return u_set, d_set
        raw_txt = rec.get("raw_text")
        if isinstance(raw_txt, str):
            return _parse_both_directions_raw(raw_txt, universe_set)
        return set(), set()

    # Track total counts + per-platform stratified counts (eliminates platform confounding!)
    act_up_tot: Counter[str] = Counter()
    act_dn_tot: Counter[str] = Counter()
    neg_up_tot: Counter[str] = Counter()
    neg_dn_tot: Counter[str] = Counter()
    act_up_plats: dict[str, set[str]] = {}
    act_dn_plats: dict[str, set[str]] = {}

    plat_act_n: Counter[str] = Counter()
    plat_neg_n: Counter[str] = Counter()
    plat_act_up: dict[str, Counter[str]] = {}
    plat_act_dn: dict[str, Counter[str]] = {}
    plat_neg_up: dict[str, Counter[str]] = {}
    plat_neg_dn: dict[str, Counter[str]] = {}

    for r in active_runs:
        plat = infer_platform(r)
        plat_act_n[plat] += 1
        u_set, d_set = _extract_dir_genes(r)
        p_up_c = plat_act_up.setdefault(plat, Counter())
        p_dn_c = plat_act_dn.setdefault(plat, Counter())
        for gu in u_set:
            if gu in excluded or gu not in universe_set:
                continue
            act_up_tot[gu] += 1
            p_up_c[gu] += 1
            if plat != "default":
                act_up_plats.setdefault(gu, set()).add(plat)
        for gd in d_set:
            if gd in excluded or gd not in universe_set:
                continue
            act_dn_tot[gd] += 1
            p_dn_c[gd] += 1
            if plat != "default":
                act_dn_plats.setdefault(gd, set()).add(plat)

    for r in neg_runs:
        plat = infer_platform(r)
        plat_neg_n[plat] += 1
        u_set, d_set = _extract_dir_genes(r)
        p_up_c = plat_neg_up.setdefault(plat, Counter())
        p_dn_c = plat_neg_dn.setdefault(plat, Counter())
        for gu in u_set:
            if gu in excluded or gu not in universe_set:
                continue
            neg_up_tot[gu] += 1
            p_up_c[gu] += 1
        for gd in d_set:
            if gd in excluded or gd not in universe_set:
                continue
            neg_dn_tot[gd] += 1
            p_dn_c[gd] += 1

    a_up = np.fromiter((act_up_tot[g] for g in genes_u), dtype=np.int64, count=G)
    c_up = np.fromiter((neg_up_tot[g] for g in genes_u), dtype=np.int64, count=G)
    a_dn = np.fromiter((act_dn_tot[g] for g in genes_u), dtype=np.int64, count=G)
    c_dn = np.fromiter((neg_dn_tot[g] for g in genes_u), dtype=np.int64, count=G)

    matched_plats = sorted(p for p in plat_act_n if plat_act_n[p] > 0 and plat_neg_n[p] > 0)
    use_stratified = len(matched_plats) >= 2

    def _score_direction(
        tot_a: np.ndarray,
        tot_c: np.ndarray,
        p_act_map: dict[str, Counter[str]],
        p_neg_map: dict[str, Counter[str]],
    ) -> tuple[np.ndarray, np.ndarray]:
        if not use_stratified:
            p_dir = np.ones(G, dtype=np.float64)
            nz = (tot_a > 0) | (tot_c > 0)
            if np.any(nz):
                p_dir[nz] = _hypergeom_sf(tot_a[nz], n_act - tot_a[nz], tot_c[nz], n_neg - tot_c[nz])
            exc = np.maximum(0.0, tot_a / float(n_act) - tot_c / float(n_neg))
            return exc * np.clip(1.0 - p_dir, 0.0, 1.0), p_dir

        # CMH-weighted platform-stratified excess & Fisher-combined stratified p-value
        w_sum = 0.0
        exc_num = np.zeros(G, dtype=np.float64)
        fisher_stat = np.zeros(G, dtype=np.float64)
        for plat in matched_plats:
            na_p = int(plat_act_n[plat])
            nn_p = int(plat_neg_n[plat])
            w_p = (float(na_p) * float(nn_p)) / float(na_p + nn_p)
            w_sum += w_p
            ap_cnt = p_act_map.get(plat, Counter())
            np_cnt = p_neg_map.get(plat, Counter())
            ap = np.fromiter((ap_cnt[g] for g in genes_u), dtype=np.int64, count=G)
            cp = np.fromiter((np_cnt[g] for g in genes_u), dtype=np.int64, count=G)
            exc_num += w_p * (ap / float(na_p) - cp / float(nn_p))
            p_p = np.ones(G, dtype=np.float64)
            nz_p = (ap > 0) | (cp > 0)
            if np.any(nz_p):
                p_p[nz_p] = _hypergeom_sf(ap[nz_p], na_p - ap[nz_p], cp[nz_p], nn_p - cp[nz_p])
            fisher_stat += -2.0 * np.log(np.maximum(p_p, 1e-300))

        exc_std = np.maximum(0.0, exc_num / max(w_sum, 1e-300))
        p_comb = np.asarray(chi2_sf(fisher_stat, float(2 * len(matched_plats))), dtype=np.float64)
        return exc_std * np.clip(1.0 - p_comb, 0.0, 1.0), p_comb

    s_up, p_up = _score_direction(a_up, c_up, plat_act_up, plat_neg_up)
    s_dn, p_dn = _score_direction(a_dn, c_dn, plat_act_dn, plat_neg_dn)

    if min_hits_i > 1:
        s_up = np.where(a_up >= min_hits_i, s_up, 0.0)
        s_dn = np.where(a_dn >= min_hits_i, s_dn, 0.0)
    if require_multi_platform:
        mp_up = np.fromiter((len(act_up_plats.get(g, ())) >= 2 for g in genes_u), dtype=bool, count=G)
        mp_dn = np.fromiter((len(act_dn_plats.get(g, ())) >= 2 for g in genes_u), dtype=bool, count=G)
        s_up = np.where(mp_up, s_up, 0.0)
        s_dn = np.where(mp_dn, s_dn, 0.0)

    scores = np.clip(s_up - s_dn, -1.0, 1.0)
    if return_details:
        return {
            "scores": scores,
            "genes": list(gene_universe),
            "score_up": s_up,
            "score_down": s_dn,
            "fisher_p_up": p_up,
            "fisher_p_down": p_dn,
            "active_up_hits": a_up,
            "active_down_hits": a_dn,
            "neg_up_hits": c_up,
            "neg_down_hits": c_dn,
            "source_mode": sm_norm,
        }
    return scores


def build_colab_notebook(
    profiles: Mapping[str, Mapping[str, float]],
    perturbations: Sequence[Mapping[str, Any]],
    *,
    title: str = "CellGemma Calibrated Screen",
    assay: str | None = None,
    temperature: float = 0.0,
    seeds: Sequence[int] = (42,),
    max_new_tokens: int = 256,
    max_profile_genes: int = 2500,
    gpu_type: str = "L4",
    auto_unassign_delay_s: int = 35,
) -> dict[str, Any]:
    """Generate a self-contained, self-terminating Colab `.ipynb` dict for calibrated CellGemma inference.

    Each entry in `profiles` maps profile name -> `{GENE: log1p_cp10k}`.
    Each entry in `perturbations` must include `id`, `kind` (`crispr` | `cytokine` | `drug`),
    and either `genes` (list of HGNC symbols) or `name`/`smiles`/`conc`.
    Assay `mean_delta_global` is resolved per perturbation (`p["assay"]`, else `assay` override,
    else `DEFAULT_ASSAY_BY_KIND[p["kind"]]`).
    """
    if not profiles or not perturbations:
        raise ValueError("profiles and perturbations must be non-empty")
    if max_new_tokens < 32:
        raise ValueError("max_new_tokens must be >= 32")

    valid_assays = {"k562", "tahoe", "parse", "tisch"}
    norm_perts: list[dict[str, Any]] = []
    needed_assays: set[str] = set()
    for p in perturbations:
        if "id" not in p or "kind" not in p:
            raise ValueError(f"Each perturbation must define 'id' and 'kind': {p!r}")
        kind = str(p["kind"])
        if kind not in DEFAULT_ASSAY_BY_KIND:
            raise ValueError(f"Unsupported perturbation kind: {kind!r}")
        if kind in ("crispr", "cytokine") and not p.get("genes"):
            raise ValueError(f"Perturbation {p['id']!r} requires non-empty 'genes'")
        if kind == "drug" and not all(k in p for k in ("name", "smiles", "conc")):
            raise ValueError(f"Drug perturbation {p['id']!r} requires 'name', 'smiles', and 'conc'")
        p_assay = str(p.get("assay") or assay or DEFAULT_ASSAY_BY_KIND[kind])
        if p_assay not in valid_assays:
            raise ValueError(f"Unsupported assay mean_delta_global key: {p_assay!r}")
        needed_assays.add(p_assay)
        p_copy = dict(p)
        p_copy["assay"] = p_assay
        norm_perts.append(p_copy)

    compact_profiles = {
        str(pname): {
            str(g).upper(): float(v)
            for g, v in sorted(pvals.items(), key=lambda kv: (-float(kv[1]), str(kv[0])))[:max_profile_genes]
            if np.isfinite(float(v)) and float(v) >= 0.0
        }
        for pname, pvals in profiles.items()
    }
    bundle_lit = json.dumps(
        {
            "assays": sorted(needed_assays),
            "temperature": float(temperature),
            "seeds": [int(s) for s in seeds],
            "max_new_tokens": int(max_new_tokens),
            "auto_unassign_delay_s": int(auto_unassign_delay_s),
            "profiles": compact_profiles,
            "perturbations": norm_perts,
        },
        separators=(",", ":"),
    )

    def _code(src: str) -> dict[str, Any]:
        lines = src.splitlines()
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [ln + "\n" for ln in lines[:-1]] + ([lines[-1]] if lines else []),
        }

    cell1 = (
        '!pip install -q -U "transformers>=5.20.0" "huggingface-hub>=1.0.0" '
        '"accelerate>=1.2.0" "safetensors>=0.5.0" bitsandbytes\n\n'
        "import torch, transformers\n"
        'print("PyTorch:", torch.__version__, "| Transformers:", transformers.__version__)\n'
        "if not torch.cuda.is_available():\n"
        '    raise RuntimeError("No CUDA GPU detected.")\n'
        "props = torch.cuda.get_device_properties(0)\n"
        'print(f"GPU: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GB")\n'
    )

    cell2 = (
        "import gc, json, time, traceback\n"
        "import torch\n"
        "from huggingface_hub import hf_hub_download\n"
        "from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig\n\n"
        'MODEL_ID = "google/cellgemma-e4b"\n'
        f"NEEDED_ASSAYS = {sorted(needed_assays)!r}\n"
        "vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)\n"
        "tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)\n"
        'tokenizer.padding_side = "left"\n'
        "if tokenizer.pad_token_id is None:\n"
        "    tokenizer.pad_token_id = tokenizer.eos_token_id\n\n"
        "if vram_gb >= 20.0:\n"
        "    model = AutoModelForCausalLM.from_pretrained(\n"
        '        MODEL_ID, dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True\n'
        "    ).eval()\n"
        '    LOAD_MODE, BATCH_SIZE = "bfloat16", (8 if vram_gb >= 35.0 else 4)\n'
        "else:\n"
        "    qcfg = BitsAndBytesConfig(\n"
        '        load_in_4bit=True, bnb_4bit_quant_type="nf4",\n'
        "        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,\n"
        "    )\n"
        "    model = AutoModelForCausalLM.from_pretrained(\n"
        '        MODEL_ID, quantization_config=qcfg, device_map="auto", low_cpu_mem_usage=True\n'
        "    ).eval()\n"
        '    LOAD_MODE, BATCH_SIZE = "4bit_nf4_bfloat16", 2\n\n'
        'with open(hf_hub_download(MODEL_ID, "kg_sentences.json"), encoding="utf-8") as f:\n'
        "    KG = json.load(f)\n"
        "KG_GENES = {k.upper() for k in KG.keys()}\n"
        "MEAN_DELTAS = {}\n"
        "for _a in NEEDED_ASSAYS:\n"
        '    with open(hf_hub_download(MODEL_ID, f"decoders/{_a}/mean_delta_global.json"), encoding="utf-8") as f:\n'
        "        MEAN_DELTAS[_a] = {k.upper(): float(v) for k, v in json.load(f).items()}\n"
        'print(f"Loaded {MODEL_ID} ({LOAD_MODE}, bs={BATCH_SIZE}, assays={NEEDED_ASSAYS})")\n'
    )

    cell3 = f"""\
import base64, gzip

CFG = json.loads({bundle_lit!r})
PREAMBLE = {PREAMBLE!r}
EOT_ID = tokenizer.convert_tokens_to_ids("<turn|>")
EOS_IDS = [i for i in (tokenizer.eos_token_id, EOT_ID) if i is not None]

def format_pert(p: dict) -> str:
    kind = p["kind"]
    if kind == "crispr":
        return "\\n".join(f"Gene knockdown: {{KG[g.upper()].strip()}}" for g in p["genes"])
    if kind == "cytokine":
        g = p["genes"][0].upper()
        s = KG[g].strip()
        return s if s.startswith(g) else f"{{g}}\\n{{s}}"
    if kind == "drug":
        return f"Drug name: {{p['name']}}\\nDrug SMILES: {{p['smiles']}}\\nConcentration: {{p['conc']}}"
    raise ValueError(kind)

def build_prompt(pname: str, p: dict) -> str:
    vals = CFG["profiles"][pname]
    md = MEAN_DELTAS[p["assay"]]
    src = " ".join([g for g, v in sorted(vals.items(), key=lambda kv: (-kv[1], kv[0])) if v > 0.0][:1000])
    shifted = sorted(
        ((max(0.0, v + md.get(g, 0.0)), g) for g, v in vals.items()),
        key=lambda x: (-x[0], x[1]),
    )
    mg = " ".join([g for nv, g in shifted if nv > 0.0][:1000])
    body = f"{{PREAMBLE}}\\n\\n{{format_pert(p)}}\\n\\nSource: {{src}}\\n\\nMean Global prediction: {{mg}}\\nTarget: "
    return f"<bos><|turn>user\\n{{body}}<turn|>\\n<|turn>model\\n"

def parse_tokens(raw: str) -> tuple[list[str], list[str]]:
    up, dn, seen = [], [], set()
    for tok in raw.split():
        if len(tok) < 2 or tok[0] not in ("+", "-"):
            continue
        g = tok[1:].upper()
        if g not in KG_GENES or g in seen:
            continue
        seen.add(g)
        (up if tok[0] == "+" else dn).append(g)
    return up, dn

jobs = [
    (pname, p, s)
    for s in CFG["seeds"]
    for pname in CFG["profiles"].keys()
    for p in CFG["perturbations"]
]
runs = []
try:
    bs, i = BATCH_SIZE, 0
    temp = float(CFG["temperature"])
    while i < len(jobs):
        s_val = jobs[i][2]
        chunk = []
        while i + len(chunk) < len(jobs) and len(chunk) < bs and jobs[i + len(chunk)][2] == s_val:
            chunk.append(jobs[i + len(chunk)])
        try:
            prompts = [build_prompt(pn, p) for pn, p, _ in chunk]
            torch.manual_seed(s_val)
            torch.cuda.manual_seed_all(s_val)
            inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            pw = inputs["input_ids"].shape[1]
            kw = dict(
                **inputs, max_new_tokens=int(CFG["max_new_tokens"]),
                do_sample=(temp > 0.01), pad_token_id=tokenizer.pad_token_id, eos_token_id=EOS_IDS,
            )
            if temp > 0.01:
                kw["temperature"] = temp
            with torch.no_grad():
                out = model.generate(**kw)
            batch_records = []
            for idx, (pn, p, sv) in enumerate(chunk):
                raw = tokenizer.decode(out[idx, pw:], skip_special_tokens=True).strip()
                up, dn = parse_tokens(raw)
                batch_records.append({{
                    "state": pn, "pert_id": p["id"], "assay": p["assay"],
                    "genes": p.get("genes", []), "seed": sv, "up": up, "down": dn,
                }})
            runs.extend(batch_records)
            del inputs, out
            torch.cuda.empty_cache()
            i += len(chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            gc.collect()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"[OOM] Reduced batch size to {{bs}}", flush=True)
except Exception:
    print("RUN ERROR:\\n" + traceback.format_exc(), flush=True)
finally:
    if runs:
        b64 = base64.b64encode(gzip.compress(json.dumps({{"runs": runs}}, separators=(",", ":")).encode())).decode("ascii")
        print("BEGIN_CELLGEMMA_RESULTS_GZ_B64")
        for k in range(0, len(b64), 120):
            print(b64[k:k+120])
        print("END_CELLGEMMA_RESULTS_GZ_B64", flush=True)
    time.sleep(int(CFG["auto_unassign_delay_s"]))
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception as exc:
        print("runtime.unassign() note:", exc, flush=True)
"""

    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": gpu_type},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [f"# {title}\n"]},
            _code(cell1),
            _code(cell2),
            _code(cell3),
        ],
    }


# ---------------------------------------------------------------------------
# Spec 07.5: Closed-Loop CellGemma Concordance Audit (test_cellgemma_concordance_cr2)
# ---------------------------------------------------------------------------

ALLOWED_CONCORDANCE_PROVENANCE: frozenset[str] = frozenset(
    {"cellgemma_zero_shot", "foundation_frozen", "external_cohort"}
)
_CONCORDANCE_CLASSES = (
    "null_unconfirmed",
    "discordant_opposite",
    "concordant_calibrated",
    "concordant_attenuated",
    "concordant_amplified",
)


def _scalar_tukey_location(x: np.ndarray, scale: float, *, c_tukey: float = 4.685, c_huber: float = 2.0) -> float:
    """1D Tukey biweight M-location with Huber reversion safeguard (zero SciPy)."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    n = int(arr.size)
    if n == 0:
        return math.nan
    if n <= 2:
        return float(np.mean(arr))
    sig = max(float(scale), 1e-8)
    mu = float(np.median(arr))
    for _ in range(12):
        u = (arr - mu) / sig
        in_s = np.abs(u) < c_tukey
        w = np.where(in_s, (1.0 - (u / c_tukey) ** 2) ** 2, 0.0)
        sw = float(np.sum(w))
        if sw <= 1e-12:
            break
        mu = float(np.sum(w * arr)) / sw
    u = (arr - mu) / sig
    w = np.where(np.abs(u) < c_tukey, (1.0 - (u / c_tukey) ** 2) ** 2, 0.0)
    if float(np.sum(w)) < 0.25 * float(n):
        mu = float(np.median(arr))
        for _ in range(12):
            u = (arr - mu) / sig
            au = np.abs(u)
            w = np.where(au <= c_huber, 1.0, c_huber / np.maximum(au, 1e-12))
            sw = float(np.sum(w))
            if sw <= 1e-12:
                break
            mu = float(np.sum(w * arr)) / sw
    return float(mu)


def test_cellgemma_concordance_cr2(
    perturb_result: Mapping[str, Any],
    predicted_lfc: Mapping[str, float] | Sequence[float] | np.ndarray,
    *,
    prediction_provenance: str,
    target_gene: str | Sequence[str] | None = None,
    exclude_target_gene: bool = True,
    min_pred_lfc: float = 0.0,
    perturbation_id: str = "cellgemma_perturbation",
    alpha: float = 0.05,
    max_perms: int = 131072,
    seed: int = 0,
    backend: str = "auto",
) -> dict[str, Any]:
    """Spec 07.5 Closed-Loop CellGemma Concordance Audit via S_K-Invariant Permutation (Zero SciPy).

    Compares wet-lab hierarchical Perturb-seq unit profiles (``run_perturb_v4_cr2``) against
    frozen ``CellGemma`` predicted perturbation log2 fold-changes using paired negative-control
    units:
      1. Enforces external/frozen prediction provenance (``cellgemma_zero_shot``,
         ``foundation_frozen``, or ``external_cohort``).
      2. Computes strictly ``S_K``-permutation-invariant pooled-MAD-EB gene scales
         ``sigma_{pool,g}`` across all ``K = K_T + K_C`` units (ignoring arm labels),
         guaranteeing exact finite-sample exchangeability under arbitrary ``G x G`` gene
         covariance ``Sigma_gene`` and shared Cas9/vehicle cutting stress (Theorem 07.5.2).
      3. Collapses gene profiles onto unit-level concordance scores ``S_k``, runs exact
         two-arm combinatorial permutation (``exact_perm_2arm_cr2``) + Welch-Satterthwaite
         CR2 Student-t inference, evaluates the magnitude calibration slope ``beta_cal``,
         and emits a mutually exclusive calibration label plus a verifiable Layer 2
         ``FeatureMathReceipt``.
    """
    if not isinstance(prediction_provenance, str) or not prediction_provenance.strip():
        raise ValueError(
            f"prediction_provenance must be a non-empty string in {sorted(ALLOWED_CONCORDANCE_PROVENANCE)}, "
            f"got {prediction_provenance!r}."
        )
    prov_norm = prediction_provenance.strip().lower()
    if prov_norm not in ALLOWED_CONCORDANCE_PROVENANCE:
        raise ValueError(
            f"External provenance gate rejected prediction_provenance={prediction_provenance!r}. "
            f"Allowed values: {sorted(ALLOWED_CONCORDANCE_PROVENANCE)}."
        )
    if isinstance(alpha, (bool, np.bool_)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}.")
    if isinstance(min_pred_lfc, (bool, np.bool_)) or not (math.isfinite(float(min_pred_lfc)) and float(min_pred_lfc) >= 0.0):
        raise ValueError(f"min_pred_lfc must be a finite float >= 0, got {min_pred_lfc!r}.")
    alpha_f = float(alpha)
    min_pred_f = float(min_pred_lfc)

    if not isinstance(perturb_result, Mapping):
        raise TypeError(f"perturb_result must be a mapping, got {type(perturb_result).__name__}.")
    if "unit_profiles" not in perturb_result or "arm_labels" not in perturb_result:
        raise ValueError("perturb_result must contain 'unit_profiles' (K, G) and 'arm_labels' (K,).")

    unit_profiles = np.asarray(perturb_result["unit_profiles"], dtype=np.float64)
    if unit_profiles.ndim != 2:
        raise ValueError(f"unit_profiles must be 2D (K, G), got shape {unit_profiles.shape}.")
    K, G = unit_profiles.shape

    arm = np.asarray(perturb_result["arm_labels"])
    if arm.ndim != 1 or arm.shape[0] != K:
        raise ValueError(f"arm_labels must be 1D of length K={K}, got shape {arm.shape}.")
    if arm.dtype == bool or np.issubdtype(arm.dtype, np.bool_):
        arm_i = arm.astype(np.int8)
    elif np.issubdtype(arm.dtype, np.integer):
        if not np.all((arm == 0) | (arm == 1)):
            raise ValueError("arm_labels must contain only 0 (control) and 1 (target).")
        arm_i = arm.astype(np.int8)
    else:
        raise ValueError("arm_labels must contain integer 0/1 or boolean arm indicators.")

    K_T = int(np.sum(arm_i == 1))
    K_C = int(np.sum(arm_i == 0))
    if K_T < 2 or K_C < 2:
        raise ValueError(
            f"test_cellgemma_concordance_cr2 requires >= 2 target and >= 2 control units, got K_T={K_T}, K_C={K_C}."
        )

    raw_gids = perturb_result.get("gene_ids")
    if raw_gids is None:
        gene_ids = tuple(f"gene_{g}" for g in range(G))
    else:
        gene_ids = tuple(str(g) for g in raw_gids)
        if len(gene_ids) != G:
            raise ValueError(f"gene_ids length ({len(gene_ids)}) must match G={G}.")

    raw_uids = perturb_result.get("unit_ids")
    unit_ids = (
        tuple(str(u) for u in raw_uids)
        if (raw_uids is not None and len(raw_uids) == K)
        else tuple(f"unit_{k}" for k in range(K))
    )
    raw_n_cells = perturb_result.get("unit_n_cells")
    unit_n_cells = (
        np.asarray(raw_n_cells, dtype=np.int64).ravel()
        if (raw_n_cells is not None and len(raw_n_cells) == K)
        else np.ones(K, dtype=np.int64)
    )

    # Prefer strictly arm-blind perm_eligible when available (preserves exact randomization symmetry)
    raw_testable = perturb_result.get("perm_eligible")
    if raw_testable is None:
        raw_testable = perturb_result.get("testable")
    if raw_testable is None:
        testable_g = np.ones(G, dtype=bool)
    else:
        testable_g = np.asarray(raw_testable, dtype=bool).ravel()
        if testable_g.size != G:
            raise ValueError(f"testable mask length ({testable_g.size}) must match G={G}.")

    # Align predicted_lfc (mapping {gene: pred} or 1D array of length G)
    if isinstance(predicted_lfc, Mapping):
        pred_upper: dict[str, float] = {}
        for k_g, v_g in predicted_lfc.items():
            try:
                fv = float(v_g)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                pred_upper[str(k_g).upper()] = fv
        p_vec = np.array([pred_upper.get(g.upper(), math.nan) for g in gene_ids], dtype=np.float64)
    else:
        p_vec = np.asarray(predicted_lfc, dtype=np.float64)
        if p_vec.ndim != 1 or p_vec.shape[0] != G:
            raise ValueError(f"predicted_lfc array must be 1D of length G={G}, got shape {p_vec.shape}.")

    # Exclude target gene(s) by default to prevent cis-knockdown masking trans-network failure
    excluded_upper: set[str] = set()
    if exclude_target_gene and target_gene is not None:
        if isinstance(target_gene, str):
            if target_gene.strip():
                excluded_upper.add(target_gene.strip().upper())
        else:
            for tg in target_gene:
                s_tg = str(tg).strip().upper()
                if s_tg:
                    excluded_upper.add(s_tg)

    not_excl = np.array([g.upper() not in excluded_upper for g in gene_ids], dtype=bool)
    fin_units = np.all(np.isfinite(unit_profiles), axis=0)
    elig_mask = testable_g & not_excl & fin_units & np.isfinite(p_vec) & (np.abs(p_vec) >= min_pred_f)
    idx_E = np.flatnonzero(elig_mask)
    G_E = int(idx_E.size)

    if G_E < 10:
        return {
            "perturbation_id": str(perturbation_id),
            "prediction_provenance": prov_norm,
            "testable": False,
            "reason": "insufficient_genes",
            "n_genes_evaluated": G_E,
            "evaluated_genes": tuple(gene_ids[int(i)] for i in idx_E),
            "excluded_target_genes": tuple(sorted(excluded_upper)),
            "n_target_units": K_T,
            "n_control_units": K_C,
            "unit_ids": unit_ids,
            "arm_labels": arm_i,
            "unit_scores": np.full(K, np.nan, dtype=np.float64),
            "theta_cg": math.nan,
            "theta_cg_robust": math.nan,
            "se_theta_cg": math.nan,
            "t_cg": math.nan,
            "df_cg": math.nan,
            "p_cg": 1.0,
            "p_cg_exact": 1.0,
            "p_cg_mid": 1.0,
            "p_cg_cr2": 1.0,
            "is_exact": False,
            "beta_cal": math.nan,
            "se_beta_cal": math.nan,
            "p_cal": 1.0,
            "classification": "null_unconfirmed",
            "sigma_pool": np.empty(0, dtype=np.float64),
            "weights_cg": np.empty(0, dtype=np.float64),
            "d0_pool": 0.0,
            "s0_pool_sq": math.nan,
            "alpha": alpha_f,
            "evidence": None,
            "receipt": None,
        }

    # 1. Strictly S_K-permutation-invariant pooled-MAD-EB gene scaling sigma_{pool,g}
    D_E = unit_profiles[:, idx_E]  # (K, G_E)
    p_E = p_vec[idx_E]  # (G_E,)

    med_g = np.median(D_E, axis=0)
    s_pool = 1.4826 * np.median(np.abs(D_E - med_g[None, :]), axis=0)
    s2_pool = s_pool * s_pool
    d0_pool, s0_pool_sq, _ = _smyth_eb_parameters_pure(
        np.maximum(s2_pool, 1e-8),
        np.full(G_E, float(K - 1), dtype=np.float64),
        prior_lo=1e-6,
        prior_hi=1e4,
    )
    w_eb = float(d0_pool) / (float(K - 1) + float(d0_pool)) if (float(K - 1) + float(d0_pool)) > 0.0 else 0.0
    s2_post = (1.0 - w_eb) * s2_pool + w_eb * float(s0_pool_sq)
    sigma_pool = np.sqrt(np.maximum(np.maximum(s2_pool, s2_post), 1e-8))

    # 2. Inverse-variance weighted centering of CellGemma predictions (guarantees exact WLS
    #    calibration slope beta_cal == +1 on any perfect prediction under arbitrary heteroscedasticity
    #    and exact cancellation of constant gene shifts, while preserving 0-ulp S_K invariance!)
    inv_v = 1.0 / (sigma_pool * sigma_pool)
    p_wmean = float(np.sum(inv_v * p_E) / np.sum(inv_v))
    p_tilde = p_E - p_wmean
    if float(np.linalg.norm(p_tilde)) <= 1e-10:
        raise ValueError(
            "Predicted LFC vector has near-zero variance across evaluated genes (||p_tilde||_2 <= 1e-10)."
        )
    p_scaled = p_tilde / sigma_pool
    norm_p_scaled = float(np.linalg.norm(p_scaled))
    w_cg = p_scaled / norm_p_scaled  # sum(w_cg^2) == 1
    S = (D_E / sigma_pool[None, :]) @ w_cg  # (K,)

    # 3. Linearly commuting paired-control contrast, Welch-Satterthwaite CR2, & exact permutation
    S_T = S[arm_i == 1]
    S_C = S[arm_i == 0]
    theta_cg = float(np.mean(S_T) - np.mean(S_C))
    var_T = float(np.var(S_T, ddof=1))
    var_C = float(np.var(S_C, ddof=1))
    v_T = var_T / float(K_T)
    v_C = var_C / float(K_C)
    v_theta = v_T + v_C
    se_theta = math.sqrt(max(v_theta, 0.0))
    ws_den = (v_T * v_T) / float(K_T - 1) + (v_C * v_C) / float(K_C - 1)
    nu_cg = (v_theta * v_theta) / ws_den if ws_den > 0.0 else float(K_T + K_C - 2)
    nu_cg = max(float(nu_cg), 1.0)

    if se_theta > 0.0:
        t_cg = theta_cg / se_theta
        p_cg_cr2 = float(np.clip(t_sf_two_sided(t_cg, nu_cg), 0.0, 1.0))
    elif theta_cg != 0.0:
        t_cg = math.copysign(math.inf, theta_cg)
        p_cg_cr2 = 0.0
    else:
        t_cg = 0.0
        p_cg_cr2 = 1.0

    # Exact finite-sample two-arm permutation on S_k (immune to arbitrary G x G Sigma_gene & Cas9 stress!)
    perm_res = exact_perm_2arm_cr2(S, arm_i, max_perms=max_perms, seed=seed, backend=backend)
    p_cg_exact = float(perm_res["p_exact"])
    p_cg_mid = float(perm_res["p_mid"])
    is_exact = bool(perm_res["is_exact"])
    p_cg = p_cg_exact if is_exact else p_cg_cr2

    # M-robust rogue-guide diagnostic contrast (reported separately from linear commuting theta_cg)
    if K_T >= 3:
        s_scale_rob = max(math.sqrt(var_C), 1.4826 * float(np.median(np.abs(S - float(np.median(S))))), 1e-8)
        theta_cg_robust = _scalar_tukey_location(S_T, s_scale_rob) - _scalar_tukey_location(S_C, s_scale_rob)
    else:
        theta_cg_robust = theta_cg

    # 4. Magnitude calibration slope & mutually exclusive sequential decision tree
    beta_cal = theta_cg / norm_p_scaled
    se_beta_cal = se_theta / norm_p_scaled
    cal_tol = 1e-12
    se_cal_tol = 1e-14 * max(1.0, abs(beta_cal))
    if se_beta_cal > se_cal_tol:
        t_cal = (beta_cal - 1.0) / se_beta_cal
        p_cal = float(np.clip(t_sf_two_sided(t_cal, nu_cg), 0.0, 1.0))
    elif abs(beta_cal - 1.0) <= cal_tol:
        p_cal = 1.0
    else:
        p_cal = 0.0

    if p_cg > alpha_f or theta_cg == 0.0:
        classification = "null_unconfirmed"
    elif theta_cg < 0.0:
        classification = "discordant_opposite"
    elif p_cal > alpha_f:
        classification = "concordant_calibrated"
    elif beta_cal < 1.0:
        classification = "concordant_attenuated"
    else:
        classification = "concordant_amplified"

    # 5. Layer 2 DonorEvidence & verifiable FeatureMathReceipt
    evidence = DonorEvidence(
        donor_ids=unit_ids,
        orth_scores=S[:, None],
        feature_ids=(str(perturbation_id),),
        n_obs=unit_n_cells,
        arm_labels=arm_i,
        design_type="two_arm",
        modality="cellgemma_concordance",
        metadata={
            "prediction_provenance": prov_norm,
            "n_genes_evaluated": G_E,
            "excluded_target_genes": tuple(sorted(excluded_upper)),
            "classification": classification,
            "beta_cal": beta_cal,
        },
    )
    receipt: FeatureMathReceipt = generate_feature_receipt(
        evidence,
        feature=0,
        effect=theta_cg,
        se=se_theta,
        stat=t_cg,
        df=nu_cg,
        p_param=p_cg_cr2,
        max_flips=max_perms,
        seed=seed,
        alpha=alpha_f,
        n_tests=1,
        backend=backend,
    )

    return {
        "perturbation_id": str(perturbation_id),
        "prediction_provenance": prov_norm,
        "testable": True,
        "reason": "",
        "n_genes_evaluated": G_E,
        "evaluated_genes": tuple(gene_ids[int(i)] for i in idx_E),
        "excluded_target_genes": tuple(sorted(excluded_upper)),
        "n_target_units": K_T,
        "n_control_units": K_C,
        "unit_ids": unit_ids,
        "arm_labels": arm_i,
        "unit_scores": S,
        "theta_cg": theta_cg,
        "theta_cg_robust": theta_cg_robust,
        "se_theta_cg": se_theta,
        "t_cg": t_cg,
        "df_cg": nu_cg,
        "p_cg": p_cg,
        "p_cg_exact": p_cg_exact,
        "p_cg_mid": p_cg_mid,
        "p_cg_cr2": p_cg_cr2,
        "is_exact": is_exact,
        "beta_cal": beta_cal,
        "se_beta_cal": se_beta_cal,
        "p_cal": p_cal,
        "classification": classification,
        "sigma_pool": sigma_pool,
        "weights_cg": w_cg,
        "norm_p_scaled": norm_p_scaled,
        "d0_pool": float(d0_pool),
        "s0_pool_sq": float(s0_pool_sq),
        "alpha": alpha_f,
        "evidence": evidence,
        "receipt": receipt,
    }


test_cellgemma_concordance_cr2.__test__ = False  # type: ignore[attr-defined]
