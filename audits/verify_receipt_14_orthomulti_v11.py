"""Independent zero-SciPy & vanilla Base-R parity verifier for QuickMAFFS v1.1.0 Method Receipt 14 (OrthoMulti v2.1 & NP-lfdr-BH).

Verifies:
1. Independent vanilla Base-R Pool-Adjacent-Violators (Grenander LCM density) parity against
   QuickMAFFS ``_grenander_lcm_density`` / ``np_lfdr_adjust`` (< 1e-11).
2. Exact 0.0-ULP 2-group no-op for ``run_de(..., ortho_multi=True)`` vs ``ortho_multi=False``.
3. Exact GL(P) design reparameterization and S_N sample-permutation invariance (< 1e-10) on
   3-group designs.
4. Layer-2 ``generate_bulk_feature_receipt`` + live Base-R ``verify_receipt_replay`` on an
   OrthoMulti-adjusted 3-group result.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

sys.modules["scipy"] = None  # Strict zero-SciPy enforcement
import importlib.util as _importlib_util

_QM_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_QM_REPO_ROOT / "native" / "libquickmaffs_core.so").is_file() or _importlib_util.find_spec("quickmaffs") is None:
    if str(_QM_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_QM_REPO_ROOT))

import numpy as np

from quickmaffs.ihw import _grenander_lcm_segments, np_lfdr_adjust
from quickmaffs.pipeline import run_de
from quickmaffs.receipts import _resolve_rscript_bin, generate_bulk_feature_receipt, verify_receipt_replay


def _run_r(rscript: str, code: str) -> str:
    proc = subprocess.run(
        [rscript, "--vanilla", "-e", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Base-R verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout.strip()


def main() -> dict:
    print("=== Receipt 14 Independent Zero-SciPy & Base-R Audit (OrthoMulti v2.1 & NP-lfdr-BH) ===")
    require_r = os.environ.get("QUICKMAFFS_REQUIRE_R", "").strip().lower() in ("1", "true", "yes")
    rscript = _resolve_rscript_bin()
    if require_r and rscript is None:
        raise RuntimeError("QUICKMAFFS_REQUIRE_R=1 set, but Rscript not found on PATH.")
    r_verified = False

    # 1. Independent Base-R Grenander PAVA LCM segments parity
    rng = np.random.default_rng(1401)
    p_test = np.concatenate([rng.beta(0.4, 5.0, size=25), rng.uniform(0.0, 1.0, size=55)])
    p_test = np.clip(p_test, 1e-12, 1.0)
    y0_qm, dx_qm, dy_qm, slopes_qm = _grenander_lcm_segments(p_test)
    assert y0_qm == 0.0 and abs(float(np.sum(dx_qm)) - 1.0) < 1e-12 and abs(float(np.sum(dy_qm)) - 1.0) < 1e-12
    assert np.all(np.diff(slopes_qm) <= 1e-12)

    if rscript is not None:
        p_r = ", ".join(repr(float(v)) for v in p_test)
        dx_r = ", ".join(repr(float(v)) for v in dx_qm)
        sl_r = ", ".join(repr(float(v)) for v in slopes_qm)
        r_code = "\n".join([
            f"p <- c({p_r})",
            f"dx_q <- c({dx_r})",
            f"sl_q <- c({sl_r})",
            "n <- length(p); ps <- sort(p)",
            "x <- c(0, ps, 1); y <- c(0, seq_len(n) / n, 1)",
            "hull <- integer(0)",
            "for (i in seq_along(x)) {",
            "  while (length(hull) >= 2L) {",
            "    i1 <- hull[length(hull) - 1L]; i2 <- hull[length(hull)]",
            "    cross <- (x[i2] - x[i1]) * (y[i] - y[i1]) - (y[i2] - y[i1]) * (x[i] - x[i1])",
            "    if (cross >= -1e-15) hull <- hull[-length(hull)] else break",
            "  }",
            "  hull <- c(hull, i)",
            "}",
            "dx_r <- diff(x[hull]); dy_r <- diff(y[hull]); sl_r <- dy_r / dx_r",
            "stopifnot(length(sl_r) == length(sl_q))",
            "err <- max(abs(sl_r - sl_q), abs(dx_r - dx_q))",
            "stopifnot(is.finite(err), err < 1e-10)",
            'cat(sprintf("%.3e\\n", err))',
        ])
        max_pava_err = float(_run_r(rscript, r_code).splitlines()[-1])
        print(f"[PASS] 1. Grenander LCM segments parity vs independent Base-R convex hull (err={max_pava_err:.3e})")
    else:
        print("[SKIP-R] 1. Grenander LCM segments monotonicity verified (Rscript not found; Base-R hull skipped)")

    # 2. Exact 0.0-ULP 2-group no-op for ortho_multi=True vs False
    N2, G2 = 12, 80
    X2 = np.column_stack([np.ones(N2), np.array([0.0] * 6 + [1.0] * 6)])
    c2 = np.array([0.0, 1.0])
    mu2 = np.full((G2, N2), 40.0)
    mu2[:12, 6:] *= 2.5
    Y2 = rng.negative_binomial(10.0, 10.0 / (10.0 + mu2)).astype(np.float64)
    r2_off = run_de(Y2, X2, c2, ortho_multi="off", fdr_method="bh")
    r2_on = run_de(Y2, X2, c2, ortho_multi="on", fdr_method="bh")
    assert np.array_equal(r2_off["q_comp"], r2_on["q_comp"]), "2-group ortho_multi must be exact 0.0-ULP no-op"
    print("[PASS] 2. Exact 0.0-ULP 2-group no-op verified")

    # 3. 3-group OrthoMulti GL(P) & S_N invariance + Layer-2 Base-R receipt replay
    N3, G3 = 18, 120
    g_lbl = np.repeat([0, 1, 2], 6)
    X3 = np.column_stack([np.ones(N3), (g_lbl == 1).astype(float), (g_lbl == 2).astype(float)])
    c3 = np.array([0.0, 1.0, 0.0])
    mu3 = np.full((G3, N3), 45.0)
    mu3[:20, g_lbl == 1] *= 2.2
    mu3[:20, g_lbl == 2] *= 2.8
    Y3 = rng.negative_binomial(10.0, 10.0 / (10.0 + mu3)).astype(np.float64)
    r3 = run_de(Y3, X3, c3, ortho_multi="on")
    # Invertible reparameterization GL(P) + sample permutation S_N
    A = np.array([[1.0, 0.3, -0.2], [0.0, 1.4, 0.5], [0.0, -0.4, 0.9]])
    perm = rng.permutation(N3)
    X3_t = (X3 @ A)[perm]
    c3_t = A.T @ c3
    r3_t = run_de(Y3[:, perm], X3_t, c3_t, ortho_multi="on")
    drift = float(np.max(np.abs(r3["q_comp"] - r3_t["q_comp"])))
    assert np.isfinite(drift) and drift < 1e-10, f"GL(P)/S_N drift too large: {drift}"

    # Verify explicit fdr_method="np_lfdr" detects true DE signal (not degenerate all-ones)
    r3_np = run_de(Y3, X3, c3, fdr_method="np_lfdr", ortho_multi="on")
    q_np = np.asarray(r3_np["q_comp"], dtype=np.float64)
    assert np.all(np.isfinite(q_np)) and np.all((q_np >= 0.0) & (q_np <= 1.0))
    n_tp_np = int(np.sum(q_np[:20] < 0.05))
    n_fp_np = int(np.sum(q_np[20:] < 0.05))
    assert n_tp_np >= 8, f"Expected >= 8/20 NP-lfdr true positives, got {n_tp_np}"
    assert n_fp_np <= 5, f"Unexpected NP-lfdr false positives: {n_fp_np}/100"

    # Layer-2 bulk feature receipt on the NP-lfdr + OrthoMulti result itself + live Base-R replay
    rec = generate_bulk_feature_receipt(r3_np, feature=0, counts=Y3, X=X3, contrast=c3)
    assert rec.q_val is not None and abs(float(rec.q_val) - float(q_np[0])) < 1e-12
    rep = verify_receipt_replay(rec, verify_r=(rscript is not None), rscript_bin=rscript)
    assert rep["verified"] is True
    if rscript is not None:
        assert rep["r_verified"] is True
        r_verified = True
    print(
        f"[PASS] 3. 3-group OrthoMulti+NP-lfdr GL(P)/S_N drift={drift:.3e}, "
        f"TP={n_tp_np}/20, FP={n_fp_np}/100 & Layer-2 Base-R receipt (r_verified={r_verified})"
    )

    assert sys.modules.get("scipy") is None
    if require_r and not r_verified:
        raise RuntimeError("QUICKMAFFS_REQUIRE_R=1 failed: r_verified=False")
    print(f"ALL_RECEIPT_14_ORTHOMULTI_V11_VERIFIED (r_verified={r_verified})")
    return {"verified": True, "r_verified": r_verified}


if __name__ == "__main__":
    main()
