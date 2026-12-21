"""Zero-SciPy regression tests for fast single-pass VIF preflight in confounding.py."""
from __future__ import annotations

import time
import numpy as np

from quickmaffs._design import intercept_weights
from quickmaffs.confounding import _standardized_columns, confounding_preflight_gate


def _ref_lstsq_preflight(
    X: np.ndarray,
    *,
    col_names: list[str] | None = None,
    vif_warn: float = 5.0,
) -> dict[str, object]:
    """Reference O(p^2 N) lstsq VIF implementation with scale-invariant reference selection."""
    X_arr = np.asarray(X, dtype=np.float64)
    N, F = X_arr.shape
    if col_names is None:
        col_names = [f"x{j}" for j in range(F)]
    scale = np.max(np.abs(X_arr), axis=0) if N > 0 else np.zeros(F, dtype=np.float64)
    Xs = X_arr / np.where(scale > 0.0, scale, 1.0)
    non_const = np.flatnonzero(np.any(X_arr != X_arr[:1], axis=0)).tolist() if N > 0 else []
    if len(non_const) == F and F:
        weights_s = intercept_weights(Xs)
        if weights_s is not None:
            w_norm = np.abs(weights_s) * np.linalg.norm(Xs, axis=0)
            non_const.remove(int(np.argmax(w_norm)))
    vifs: dict[str, float] = {}
    if len(non_const) >= 2:
        Xc = _standardized_columns(Xs[:, non_const])
        for idx, j in enumerate(non_const):
            yj = Xc[:, idx]
            X_other = np.delete(Xc, idx, axis=1)
            coef, _, _, _ = np.linalg.lstsq(X_other, yj, rcond=None)
            resid = yj - X_other @ coef
            one_minus_r2 = float(np.dot(resid, resid)) / max(float(np.dot(yj, yj)), 1e-12)
            vifs[col_names[j]] = float("inf") if one_minus_r2 <= 1e-12 else float(1.0 / one_minus_r2)
    elif len(non_const) == 1:
        vifs[col_names[non_const[0]]] = 1.0
    max_vif = max(vifs.values()) if vifs else 1.0
    svals = np.linalg.svd(Xs, compute_uv=False) if (N > 0 and F > 0) else np.zeros(0)
    cond_num = (
        float("inf")
        if F > N or (F and svals[-1] <= 1e-12 * svals[0])
        else (float(svals[0] / svals[-1]) if F else 1.0)
    )
    return {
        "vifs": vifs,
        "max_vif": max_vif,
        "condition_number": cond_num,
        "collinearity_warning": bool(max_vif > vif_warn or cond_num > 1e4),
    }


def test_vif_r3_exact_tiny_collinearity_full_and_reduced_svd():
    """Astra R3 VIF #1: tiny-coefficient exact collinearity reports inf in both full and reduced SVD."""
    a = (-1.0) ** np.arange(8)
    b = (-1.0) ** (np.arange(8) // 2)

    # Full-SVD branch (M <= N): b + 2**-30 * a and b + 2**-40 * a (with & without intercept)
    for exp_pow in (30, 40):
        X_no_int = np.c_[a, b, b + (2.0 ** -exp_pow) * a]
        g_no_int = confounding_preflight_gate(X_no_int)
        for k in ("x0", "x1", "x2"):
            assert np.isinf(g_no_int["vifs"][k]), f"Expected inf for {k} at 2^-{exp_pow}, got {g_no_int['vifs']}"
        assert g_no_int["collinearity_warning"] is True

        X_with_int = np.c_[np.ones(8), a, b, b + (2.0 ** -exp_pow) * a]
        g_with_int = confounding_preflight_gate(X_with_int)
        for k in ("x1", "x2", "x3"):
            assert np.isinf(g_with_int["vifs"][k]), f"Expected inf for {k} at 2^-{exp_pow}, got {g_with_int['vifs']}"
        assert g_with_int["collinearity_warning"] is True

    # Fat reduced-SVD branch (M = 2002 > N = 8): 2**-17 and 2**-30 exact dependence
    for exp_pow in (17, 30):
        X_fat = np.c_[
            np.ones(8),
            a,
            b,
            b + (2.0 ** -exp_pow) * a,
            np.tile(b[:, None], (1, 1999)),
        ]
        g_fat = confounding_preflight_gate(X_fat)
        assert np.isinf(g_fat["vifs"]["x1"]), f"Fat reduced-SVD missed x1 at 2^-{exp_pow}: {g_fat['vifs']['x1']}"
        assert np.isinf(g_fat["vifs"]["x2"])
        assert np.isinf(g_fat["vifs"]["x3"])
        assert g_fat["collinearity_warning"] is True

    # Fat reduced-SVD control: truly orthogonal column x1 alongside 2000 duplicate copies of b stays VIF == 1.0
    X_fat_orth = np.c_[np.ones(8), a, np.tile(b[:, None], (1, 2000))]
    g_orth = confounding_preflight_gate(X_fat_orth)
    assert np.isclose(g_orth["vifs"]["x1"], 1.0, rtol=1e-12, atol=1e-12)
    assert np.isinf(g_orth["vifs"]["x2"])


def test_vif_r3_column_scaling_invariance_for_implicit_intercept():
    """Astra R3 VIF #2: positive/negative column rescaling never flips reference arm or warning."""
    X = np.eye(3).repeat([1, 9, 10], axis=0)
    g0 = confounding_preflight_gate(X)
    for scales in (
        [1.0, 0.1, 1.0],
        [100.0, 0.01, 1e-6],
        [1e300, -1e-300, 7.3],
        [-5.0, 0.1, -0.01],
    ):
        g_sc = confounding_preflight_gate(X * np.asarray(scales, dtype=np.float64))
        assert list(g_sc["vifs"].keys()) == list(g0["vifs"].keys())
        assert g_sc["collinearity_warning"] == g0["collinearity_warning"]
        np.testing.assert_allclose(
            list(g_sc["vifs"].values()),
            list(g0["vifs"].values()),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(g_sc["max_vif"], g0["max_vif"], rtol=1e-12)
        np.testing.assert_allclose(g_sc["condition_number"], g0["condition_number"], rtol=1e-12)


def test_vif_r3_extreme_magnitude_overflow_and_underflow_safety():
    """Astra R3 VIF #3: finite orthogonal designs at 1e308 / 1e-308 never overflow or crash."""
    a = (-1.0) ** np.arange(8)
    b = (-1.0) ** (np.arange(8) // 2)

    for scale_val in (1e308, 1e-308):
        g = confounding_preflight_gate(scale_val * np.c_[a, b])
        assert np.isclose(g["vifs"]["x0"], 1.0, rtol=1e-12, atol=1e-12)
        assert np.isclose(g["vifs"]["x1"], 1.0, rtol=1e-12, atol=1e-12)
        assert np.isclose(g["max_vif"], 1.0, rtol=1e-12)
        assert np.isclose(g["condition_number"], 1.0, rtol=1e-12)
        assert g["collinearity_warning"] is False

    # Huge common origin + small variation (no overflow, retains exact signal)
    X_origin = np.c_[1e308 + 1e298 * a, 1e308 + 1e298 * b]
    g_orig = confounding_preflight_gate(X_origin)
    assert np.isclose(g_orig["vifs"]["x0"], 1.0, rtol=1e-10)
    assert np.isclose(g_orig["vifs"]["x1"], 1.0, rtol=1e-10)


def test_vif_and_pca_be_large_common_origin_sterbenz_exactness():
    """Astra Final QA #7 / Carbon P1-3a: power-of-2 scaling preserves Sterbenz exactness at large origins."""
    from quickmaffs.pipeline import run_de

    # Exact alias with 1e14 common origin must remain inf VIF (not finite ~5.8e5)
    b = np.arange(8.0)
    g_alias = confounding_preflight_gate(np.c_[np.ones(8), b, b + 1e14])
    assert np.isinf(g_alias["vifs"]["x1"])
    assert np.isinf(g_alias["vifs"]["x2"])
    assert g_alias["collinearity_warning"] is True

    # Standardized columns must be bit-for-bit invariant under large representable origin shift
    Xc_0 = _standardized_columns(b[:, None])
    Xc_14 = _standardized_columns((b + 1e14)[:, None])
    assert float(np.max(np.abs(Xc_0 - Xc_14))) == 0.0

    # PCA-BE must not invent spurious PCs when covariate has 1e9 common origin
    a = np.arange(32, dtype=np.float64) % 5.0
    Y = np.tile(2.0**a - 1.0, (60, 1))
    s0 = run_de(
        Y,
        np.c_[np.ones(32), a],
        [0.0, 1.0],
        size_factors=np.ones(32),
        add_pca_be=True,
        groups="pooled",
        check_latent_clusters=False,
    )
    s9 = run_de(
        Y,
        np.c_[np.ones(32), a + 1e9],
        [0.0, 1.0],
        size_factors=np.ones(32),
        add_pca_be=True,
        groups="pooled",
        check_latent_clusters=False,
    )
    assert s0["pca_be"]["k_selected"] == 0
    assert s9["pca_be"]["k_selected"] == 0
    np.testing.assert_allclose(s9["p_comp"], s0["p_comp"], rtol=1e-12, atol=1e-15)


def test_vif_parity_against_lstsq_across_all_regimes_and_high_p_speed():
    """Verify exact parity (< 1e-10) vs O(p^2 N) lstsq across 20+ regimes and high-p speed."""
    rng = np.random.default_rng(42)
    z0, z1, z2 = rng.normal(size=(3, 200))
    a0, a1, a3 = rng.normal(size=(3, 80))

    X_corr = rng.normal(size=(80, 10))
    X_corr[:, 1] = 0.8 * X_corr[:, 0] + 0.6 * X_corr[:, 1]

    X_dup = np.column_stack([np.ones(60), rng.normal(size=(60, 5))])
    X_dup = np.column_stack([X_dup, X_dup[:, 1], X_dup[:, 2] + X_dup[:, 3]])

    X_fat = np.zeros((10, 15))
    X_fat[:, 0] = rng.normal(size=10)
    X_fat[:, 1:] = rng.normal(size=(10, 4)) @ rng.normal(size=(4, 14))

    N_b, F_b = 1075, 128
    X_fr = np.zeros((N_b, F_b))
    X_fr[np.arange(N_b), rng.integers(0, 8, size=N_b)] = 1.0
    ser = rng.integers(0, 120, size=N_b)
    for i in range(N_b):
        if ser[i] > 0:
            X_fr[i, 8 + ser[i] - 1] = 1.0
    X_fr[:, 127] = rng.normal(size=N_b)

    X_rd = np.zeros((N_b, F_b))
    X_rd[np.arange(N_b), rng.integers(0, 8, size=N_b)] = 1.0
    X_rd[np.arange(N_b), 8 + rng.integers(0, 120, size=N_b)] = 1.0

    N_p, F_p = 198, 181
    X_pat = np.zeros((N_p, F_p))
    X_pat[:99, 0] = 1.0
    X_pat[99:, 1] = 1.0
    for i in range(99):
        X_pat[i, 2 + i] = 1.0
        X_pat[99 + i, 2 + i] = 1.0
    for i in range(99, 179):
        X_pat[i % N_p, 2 + i] = 1.0

    # Medium FE designs for exact O(p^2 N) lstsq reference comparison (fast in pytest)
    N_m, F_m = 240, 40
    X_fr_m = np.zeros((N_m, F_m))
    X_fr_m[np.arange(N_m), rng.integers(0, 6, size=N_m)] = 1.0
    ser_m = rng.integers(0, 34, size=N_m)
    for i in range(N_m):
        if ser_m[i] > 0:
            X_fr_m[i, 6 + ser_m[i] - 1] = 1.0
    X_fr_m[:, 39] = rng.normal(size=N_m)

    X_rd_m = np.zeros((N_m, F_m))
    X_rd_m[np.arange(N_m), rng.integers(0, 6, size=N_m)] = 1.0
    X_rd_m[np.arange(N_m), 6 + rng.integers(0, 34, size=N_m)] = 1.0

    N_pm, F_pm = 60, 52
    X_pat_m = np.zeros((N_pm, F_pm))
    X_pat_m[:30, 0] = 1.0
    X_pat_m[30:, 1] = 1.0
    for i in range(30):
        X_pat_m[i, 2 + i] = 1.0
        X_pat_m[30 + i, 2 + i] = 1.0
    for i in range(30, 50):
        X_pat_m[i % N_pm, 2 + i] = 1.0

    cases = [
        ("empty_N0", np.zeros((0, 3))),
        ("empty_F0", np.zeros((10, 0))),
        ("single_const", np.ones((10, 1))),
        ("all_zero_F3", np.zeros((10, 3))),
        ("intercept_plus_1", np.column_stack([np.ones(20), rng.normal(size=20)])),
        ("full_rank_with_intercept", np.column_stack([np.ones(80), rng.normal(size=(80, 10))])),
        ("full_rank_no_intercept", rng.normal(size=(80, 10))),
        ("cell_means_plus_cov", np.column_stack([np.eye(5).repeat(12, axis=0), rng.normal(size=(60, 3))])),
        ("all_zero_plus_valid", np.column_stack([np.zeros(40), np.ones(40), rng.normal(size=(40, 4))])),
        ("correlated_no_intercept", X_corr),
        ("dup_and_3way_collinear", X_dup),
        ("wedin_mix_1e-3", np.column_stack([np.ones(200), z0, z0 + 1e-3 * z1, z2, z2])),
        ("wedin_mix_1e-4", np.column_stack([np.ones(200), z0, z0 + 1e-4 * z1, z2, z2])),
        ("wedin_mix_1e-5", np.column_stack([np.ones(200), z0, z0 + 1e-5 * z1, z2, z2])),
        ("wedin_mix_5e-6", np.column_stack([np.ones(200), z0, z0 + 5e-6 * z1, z2, z2])),
        ("wedin_mix_1e-6", np.column_stack([np.ones(200), z0, z0 + 1e-6 * z1, z2, z2])),
        ("tiny_coeff_1e-6", np.column_stack([np.ones(80), a0, a1, a0 + 1e-6 * a1, a3])),
        ("fat_M_gt_N", X_fat),
        ("extreme_col_scales", np.column_stack([np.ones(50), 1e12 * rng.normal(size=50), 1e-12 * rng.normal(size=50)])),
        ("full_rank_fe_240x40", X_fr_m),
        ("rank_def_fe_240x40", X_rd_m),
        ("paired_fe_60x52", X_pat_m),
    ]

    for name, X in cases:
        old = _ref_lstsq_preflight(X)
        new = confounding_preflight_gate(X)
        assert list(new["vifs"].keys()) == list(old["vifs"].keys()), f"keys mismatch on {name}"
        assert new["collinearity_warning"] == old["collinearity_warning"], f"warning mismatch on {name}"
        if np.isinf(old["condition_number"]):
            assert np.isinf(new["condition_number"]), f"cond inf mismatch on {name}"
        else:
            assert np.isclose(new["condition_number"], old["condition_number"], rtol=1e-10), f"cond mismatch on {name}"
        ov = np.array(list(old["vifs"].values()), dtype=float)
        nv = np.array(list(new["vifs"].values()), dtype=float)
        assert np.array_equal(np.isinf(nv), np.isinf(ov)), f"inf mismatch on {name}: old={ov} new={nv}"
        fin = np.isfinite(nv) & np.isfinite(ov)
        if np.any(fin):
            max_rel = float(np.max(np.abs(nv[fin] - ov[fin]) / np.maximum(np.abs(ov[fin]), 1e-12)))
            assert max_rel < 1e-10, f"max_rel={max_rel:.3e} on {name}"

    # High-p 1075 x 128 speed & exact algebra check (full-rank + rank-deficient FE)
    g_fr = confounding_preflight_gate(X_fr)
    non_const_fr = [int(k[1:]) for k in g_fr["vifs"]]
    Xc_fr = _standardized_columns(X_fr[:, non_const_fr])
    ref_vifs_fr = np.sum(Xc_fr * Xc_fr, axis=0) * np.diag(np.linalg.inv(Xc_fr.T @ Xc_fr))
    np.testing.assert_allclose(list(g_fr["vifs"].values()), ref_vifs_fr, rtol=1e-10, atol=1e-10)

    g_rd = confounding_preflight_gate(X_rd)
    rd_vals = np.array(list(g_rd["vifs"].values()), dtype=float)
    assert int(np.sum(np.isinf(rd_vals))) == 120
    assert int(np.sum(np.isfinite(rd_vals))) == 7

    t0 = time.perf_counter()
    confounding_preflight_gate(X_fr)
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    assert elapsed_ms < 250.0, f"Expected fast high-p preflight (<250ms), took {elapsed_ms:.1f}ms"
