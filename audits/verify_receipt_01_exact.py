"""Method Receipt 01 Standalone Verification & SIMD Benchmark (Zero SciPy).

Independently verifies native `libquickmaffs_exact.so` kernels against textbook
pure-NumPy reference formulas from `docs/math_receipts/01_donor_evidence_graycode_spa.md`:
  1. Exact Gray-code sign-flip parity (exact integer match on b_strict, b_tie, M).
  2. Exact two-arm revolving-door permutation parity (unbalanced 7v6 & balanced 6v6).
  3. Exact SPA-CR2 Lugannani-Rice parity (< 1e-12 abs diff, incl. saturation & small-z0).
  4. GH-16 MNAR log-likelihood & analytical gradient parity vs closed-form probit oracle.
  5. Layer 2 human receipt isolated replay verification (`verify_receipt_replay`).
  6. Runtime FMV throughput benchmark: Scalar vs AVX2 vs AVX-512 across 25,000 features.
"""
from __future__ import annotations

import itertools, math, sys, time
from pathlib import Path

sys.modules["scipy"] = None  # Strict zero-SciPy enforcement
import importlib.util as _importlib_util
_QM_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_QM_REPO_ROOT / "native" / "libquickmaffs_core.so").is_file() or _importlib_util.find_spec("quickmaffs") is None:
    if str(_QM_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_QM_REPO_ROOT))

import numpy as np
from quickmaffs.exact_inference import (
    DonorEvidence, exact_native_isa, exact_perm_2arm_cr2,
    exact_signflip_cr2, gh_mnar_loglik_eval, spa_signflip_cr2,
)
from quickmaffs.receipts import generate_feature_receipt, verify_receipt_replay


def ref_exact_signflip(S: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Textbook Gray-code reference on S[P, G] (Receipt 01 Section 4)."""
    P, G = S.shape
    M = 1 << (P - 1)
    mx = np.max(np.abs(S), axis=0)
    _, exps = np.frexp(np.where(mx > 0.0, mx, 1.0))
    exps = np.where(mx > 0.0, exps, 0)
    U = np.ldexp(S, -exps[None, :])
    t_obs = np.abs(np.sum(U, axis=0))
    tol = 1e-12 * np.maximum(1.0, t_obs)
    b_strict = np.zeros(G, dtype=np.uint64)
    b_tie = np.zeros(G, dtype=np.uint64)
    signs = np.ones(P, dtype=np.float64)
    cur = np.sum(U, axis=0).copy()
    for k in range(M):
        if k > 0:
            d = (k & -k).bit_length()
            signs[d] = -signs[d]
            cur = (signs @ U) if (k & 4095) == 0 else (cur + (2.0 * signs[d]) * U[d])
        ac = np.abs(cur)
        b_strict += (ac > t_obs + tol).astype(np.uint64)
        b_tie += (np.abs(ac - t_obs) <= tol).astype(np.uint64)
    return b_strict, b_tie, (b_strict + b_tie) / float(M), M


def ref_exact_perm_2arm(S: np.ndarray, arm: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Textbook itertools.combinations reference for two-arm permutation."""
    N, G = S.shape
    n1 = int(np.sum(arm == 1))
    k = min(n1, N - n1)
    target = 1 if n1 <= N - n1 else 0
    mx0 = np.max(np.abs(S), axis=0)
    _, exps0 = np.frexp(np.where(mx0 > 0.0, mx0, 1.0))
    exps0 = np.where(mx0 > 0.0, exps0, 0)
    U0 = np.ldexp(S, -exps0[None, :])
    mean0 = np.sum(U0 * (1.0 / float(N)), axis=0, keepdims=True)
    R = U0 - mean0
    C = R - np.sum(R * (1.0 / float(N)), axis=0, keepdims=True)
    mx = np.max(np.abs(C), axis=0)
    _, exps = np.frexp(np.where(mx > 0.0, mx, 1.0))
    exps = np.where(mx > 0.0, exps, 0)
    U = np.ldexp(C, -exps[None, :])
    au = np.abs(np.sum(U[arm == target, :], axis=0))
    tol = 1e-12 * np.maximum(1.0, au)
    bs, bt = np.zeros(G, dtype=np.uint64), np.zeros(G, dtype=np.uint64)
    for idx in itertools.combinations(range(N), k):
        av = np.abs(np.sum(U[list(idx), :], axis=0))
        bs += (av > au + tol).astype(np.uint64)
        bt += (np.abs(av - au) <= tol).astype(np.uint64)
    return bs, bt, math.comb(N, k)


def ref_spa_signflip_scalar(s: np.ndarray) -> tuple[float, int]:
    """Textbook zero-SciPy SPA-CR2 reference for a single donor score vector."""
    sv = np.asarray(s, dtype=np.float64)
    n_pos = int(np.sum(sv > 0.0))
    n_neg = int(np.sum(sv < 0.0))
    p_act = n_pos + n_neg
    mx = float(np.max(np.abs(sv))) if sv.size else 0.0
    if p_act == 0 or mx == 0.0:
        return 1.0, 0
    _, scale_exp = math.frexp(mx)
    u = np.ldexp(sv, -scale_exp)
    s_pos = float(np.sum(u[u > 0.0]))
    s_neg = float(np.sum(-u[u < 0.0]))
    t = abs(s_pos - s_neg)
    S1 = s_pos + s_neg
    gap = 2.0 * min(s_pos, s_neg)
    nz = np.abs(u[u != 0.0])
    p_floor = math.ldexp(1.0, 1 - p_act) if p_act <= 1075 else 0.0
    n_maj = n_pos if s_pos >= s_neg else n_neg
    p_bdry = math.ldexp(1.0, 1 - n_maj) if n_maj <= 1075 else 0.0
    if t == 0.0:
        return 1.0, 0
    if p_act <= 1 or gap == 0.0 or gap <= 1e-11 * S1:
        return p_bdry, 1
    S2 = float(np.sum(nz * nz))
    z0 = t / math.sqrt(S2)
    if z0 < 1e-4:
        k4 = -2.0 * float(np.sum(nz ** 4)) / (S2 * S2)
        p1 = 0.5 * math.erfc(z0 / math.sqrt(2.0)) + math.exp(-0.5 * z0 * z0) / math.sqrt(2.0 * math.pi) * (k4 / 24.0) * (z0 ** 3 - 3.0 * z0)
        return min(1.0, max(p_floor, 2.0 * p1)), 0
    s_cut = float(np.min(nz[nz >= gap / (2.0 * float(nz.size))]))
    lo = max(t / S2, (0.5 / float(np.max(nz))) * math.log((S1 + t) / gap))
    hi = (0.5 / s_cut) * math.log((4.01 * S1) / gap)
    z = lo
    f_tol = 1e-13 * min(t, gap)
    for _ in range(80):
        e2 = np.exp(-2.0 * np.minimum(z * nz, 350.0))
        kp = float(np.sum(nz * (1.0 - e2) / (1.0 + e2)))
        kpp = float(np.sum((nz * nz) * (4.0 * e2) / ((1.0 + e2) ** 2)))
        if abs(kp - t) <= f_tol:
            break
        if kp < t: lo = z
        else: hi = z
        zn = z - (kp - t) / max(kpp, 1e-300)
        z = zn if (lo < zn < hi) else 0.5 * (lo + hi)
    a = z * nz
    e2 = np.exp(-2.0 * np.minimum(a, 350.0))
    K = float(np.sum(np.where(a < 0.1, np.log1p(2.0 * np.sinh(0.5 * a) ** 2), a + np.log1p(e2) - math.log(2.0))))
    kpp = float(np.sum((nz * nz) * (4.0 * e2) / ((1.0 + e2) ** 2)))
    w = math.sqrt(max(2.0 * (z * t - K), 0.0))
    u_val = z * math.sqrt(kpp)
    p1 = 0.5 * math.erfc(w / math.sqrt(2.0)) - math.exp(-0.5 * w * w) / math.sqrt(2.0 * math.pi) * (1.0 / w - 1.0 / u_val)
    return min(1.0, max(p_floor, 2.0 * p1)), 0


def _best_ms(fn, reps: int = 5) -> float:
    fn()  # warmup
    best = math.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return best


def main() -> None:
    rng = np.random.default_rng(2026)
    print(f"QuickMAFFS v3.0 Receipt 01 Audit | active ISA: {exact_native_isa()} | scipy blocked: True")

    # 1. Exact Gray-code sign-flip parity across Scalar / AVX2 / AVX-512 vs reference
    S12 = rng.normal(0.35, 1.0, size=(12, 96))
    S12[:, 0] = np.abs(S12[:, 0])  # boundary saturation
    S12[:, 1] = np.array([1, -1, 1, -1, 2, -2, 1, -1, 0, 0, 0, 0], dtype=float)  # exact ties + zeros
    ref_bs, ref_bt, ref_p, ref_M = ref_exact_signflip(S12)
    for isa, tag in [(0, "scalar"), (1, "avx2"), (2, "avx512")]:
        res = exact_signflip_cr2(S12, backend="native", isa_mode=isa)
        assert np.array_equal(res["b_strict"], ref_bs), f"signflip b_strict mismatch ({tag})"
        assert np.array_equal(res["b_tie"], ref_bt), f"signflip b_tie mismatch ({tag})"
        assert np.all(res["n_total"] == ref_M)
        assert np.max(np.abs(res["p_exact"] - ref_p)) == 0.0
    print("[PASS] 1. Exact Gray-code sign-flip (P=12, G=96): 0 integer mismatches across Scalar/AVX2/AVX-512")

    # 2. Exact two-arm permutation parity (unbalanced 7v6 & balanced 6v6, explicit unstudentized oracle)
    for name, arm in [("7v6", np.array([0] * 7 + [1] * 6)), ("6v6", np.array([0] * 6 + [1] * 6))]:
        S_arm = rng.normal(0.0, 1.0, size=(arm.size, 48))
        ref_bs2, ref_bt2, ref_M2 = ref_exact_perm_2arm(S_arm, arm)
        for isa, tag in [(0, "scalar"), (1, "avx2"), (2, "avx512")]:
            res2 = exact_perm_2arm_cr2(S_arm, arm, backend="native", isa_mode=isa, studentized=False)
            assert np.array_equal(res2["b_strict"], ref_bs2), f"2arm {name} b_strict mismatch ({tag})"
            assert np.array_equal(res2["b_tie"], ref_bt2), f"2arm {name} b_tie mismatch ({tag})"
            assert np.all(res2["n_total"] == ref_M2)
    print("[PASS] 2. Exact 2-arm permutation (7v6 & 6v6): 0 integer mismatches across Scalar/AVX2/AVX-512")

    # 3. Exact SPA-CR2 parity
    spa_n = spa_signflip_cr2(S12, backend="native")
    ref_spa_vals = np.array([ref_spa_signflip_scalar(S12[:, g])[0] for g in range(S12.shape[1])])
    ref_spa_sat = np.array([bool(ref_spa_signflip_scalar(S12[:, g])[1]) for g in range(S12.shape[1])])
    max_spa_diff = float(np.max(np.abs(spa_n["p_spa"] - ref_spa_vals)))
    assert max_spa_diff < 1e-12, f"SPA parity failed: {max_spa_diff:.3e}"
    assert np.array_equal(spa_n["saturated"], ref_spa_sat)
    print(f"[PASS] 3. Exact SPA-CR2 parity (P=12, G=96): max |dp_spa| = {max_spa_diff:.3e} (< 1e-12)")

    # 4. GH-16 MNAR vs analytical probit closed form & finite-difference gradients
    mu = np.linspace(-3.0, 3.0, 16)
    sig = np.full(16, 0.4)
    alpha, beta = 0.5, 0.9  # beta * sigma = 0.36 -> GH-16 matches closed form to < 1e-13
    gh = gh_mnar_loglik_eval(mu, sig, alpha, beta, link="probit", backend="native")
    z_exact = -(alpha + beta * mu) / math.sqrt(1.0 + (beta * 0.4) ** 2)
    ll_oracle = np.array([math.log(0.5 * math.erfc(-zi / math.sqrt(2.0))) for zi in z_exact])
    max_gh_diff = float(np.max(np.abs(gh["loglik"] - ll_oracle)))
    eps = 1e-6
    fd_mu = (gh_mnar_loglik_eval(mu + eps, sig, alpha, beta)["loglik"] - gh_mnar_loglik_eval(mu - eps, sig, alpha, beta)["loglik"]) / (2 * eps)
    fd_ls = (gh_mnar_loglik_eval(mu, sig * math.exp(eps), alpha, beta)["loglik"] - gh_mnar_loglik_eval(mu, sig * math.exp(-eps), alpha, beta)["loglik"]) / (2 * eps)
    assert max_gh_diff < 1e-12, f"GH-16 oracle diff={max_gh_diff:.3e}"
    assert float(np.max(np.abs(gh["d_mu"] - fd_mu))) < 1e-8
    assert float(np.max(np.abs(gh["d_log_sigma"] - fd_ls))) < 1e-8
    print(f"[PASS] 4. GH-16 MNAR parity vs closed-form probit: max |dll| = {max_gh_diff:.3e}, FD grad < 1e-8")

    # 5. Layer 2 Receipt isolated replay check
    ev = DonorEvidence.from_scores(S12[:, :4], feature_ids=["SAT_GENE", "TIE_GENE", "RAND_A", "RAND_B"])
    for fid in ["SAT_GENE", "TIE_GENE", "RAND_A"]:
        rec = generate_feature_receipt(ev, fid, q_val=0.01, rv_cr2=0.35)
        rep = verify_receipt_replay(rec)
        assert rep["verified"]
    print("[PASS] 5. Layer 2 FeatureMathReceipt isolated replay verification (zero quickmaffs/scipy)")

    # 6. Throughput benchmark (Scalar vs AVX2 vs AVX-512)
    G = 25000
    S25k_12 = np.ascontiguousarray(rng.normal(0.2, 1.0, size=(12, G)))
    S10k_16 = np.ascontiguousarray(rng.normal(0.2, 1.0, size=(16, 10000)))
    S25k_13 = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(13, G)))
    S25k_20 = np.ascontiguousarray(rng.normal(0.2, 1.0, size=(20, G)))
    arm13 = np.array([0] * 7 + [1] * 6)

    t_sf_sc1 = _best_ms(lambda: exact_signflip_cr2(S25k_12, backend="native", isa_mode=0, n_threads=1))
    t_sf_a21 = _best_ms(lambda: exact_signflip_cr2(S25k_12, backend="native", isa_mode=1, n_threads=1))
    t_sf_5121 = _best_ms(lambda: exact_signflip_cr2(S25k_12, backend="native", isa_mode=2, n_threads=1))
    t_sf_512m = _best_ms(lambda: exact_signflip_cr2(S25k_12, backend="native", isa_mode=2, n_threads=6))
    t_sf16_m = _best_ms(lambda: exact_signflip_cr2(S10k_16, backend="native", isa_mode=2, n_threads=6))

    t_2a_sc1 = _best_ms(lambda: exact_perm_2arm_cr2(S25k_13, arm13, backend="native", isa_mode=0, n_threads=1, studentized=False))
    t_2a_a21 = _best_ms(lambda: exact_perm_2arm_cr2(S25k_13, arm13, backend="native", isa_mode=1, n_threads=1, studentized=False))
    t_2a_5121 = _best_ms(lambda: exact_perm_2arm_cr2(S25k_13, arm13, backend="native", isa_mode=2, n_threads=1, studentized=False))
    t_2a_512m = _best_ms(lambda: exact_perm_2arm_cr2(S25k_13, arm13, backend="native", isa_mode=2, n_threads=6, studentized=False))

    t_spa_m = _best_ms(lambda: spa_signflip_cr2(S25k_20, backend="native", n_threads=6))

    print("\n--- SIMD & OpenMP Throughput Summary ---")
    print(f"Signflip P=12 (2,048 flips) x 25k: 1T scalar={t_sf_sc1:.2f} ms | 1T AVX2={t_sf_a21:.2f} ms ({t_sf_sc1/t_sf_a21:.1f}x) | 1T AVX-512={t_sf_5121:.2f} ms ({t_sf_sc1/t_sf_5121:.1f}x) | 6T AVX-512={t_sf_512m:.2f} ms ({t_sf_sc1/t_sf_512m:.1f}x)")
    print(f"Signflip P=16 (32,768 flips) x 10k: 6T AVX-512={t_sf16_m:.2f} ms")
    print(f"2-arm 7v6 (1,716 splits) x 25k:     1T scalar={t_2a_sc1:.2f} ms | 1T AVX2={t_2a_a21:.2f} ms ({t_2a_sc1/t_2a_a21:.1f}x) | 1T AVX-512={t_2a_5121:.2f} ms ({t_2a_sc1/t_2a_5121:.1f}x) | 6T AVX-512={t_2a_512m:.2f} ms ({t_2a_sc1/t_2a_512m:.1f}x)")
    print(f"SPA-CR2 P=20 x 25k (end-to-end):    6T AVX-512={t_spa_m:.2f} ms")


if __name__ == "__main__":
    main()
