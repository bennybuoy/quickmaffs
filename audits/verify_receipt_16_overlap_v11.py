"""Independent zero-SciPy & vanilla Base-R parity verifier for QuickMAFFS v1.1.0 Method Receipt 16 (Bridge-TMT & Crossed/Nested Random-Slope GLMM).

Verifies:
1. Bridge-TMT with dropped bridge pool + MS1 & reporter missingness: live vanilla Base-R
   raw-estimator 7-step Woodbury + DPC Fisher-scoring replay via ``generate_bridge_tmt_receipt``
   (< 1e-9 parity on delta, se, t_stat, p_bh, p_fwer) + Base-R ``p.adjust(..., "BH")`` parity.
2. Bridge-TMT fail-closed confounded single-arm-per-plex identifiability guard.
3. Crossed, nested, single random-intercept, and MNAR random-slope GLMM: live vanilla Base-R
   exact GLS covariance-matrix replay (``V = var_res I + var_cl Z Z^T + var_batch B B^T``)
   and MNAR DPC + Student-t / Bonferroni replay via ``generate_glmm_receipt``.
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

from quickmaffs.glmm_bridge import (
    generate_bridge_tmt_receipt,
    generate_glmm_receipt,
    run_bridge_tmt_proteomics,
    run_glmm_dataframe,
)
from quickmaffs.receipts import _resolve_rscript_bin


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
    print("=== Receipt 16 Independent Zero-SciPy & Base-R Audit (Bridge-TMT & GLMM) ===")
    require_r = os.environ.get("QUICKMAFFS_REQUIRE_R", "").strip().lower() in ("1", "true", "yes")
    rscript = _resolve_rscript_bin()
    if require_r and rscript is None:
        raise RuntimeError("QUICKMAFFS_REQUIRE_R=1 set, but Rscript not found on PATH.")
    r_verified = False

    rng = np.random.default_rng(1601)

    # 1. Bridge-TMT with dropped bridge pool + MS1 & reporter missingness
    G, B, C = 16, 4, 6
    Y_bt = rng.normal(20.0, 0.35, size=(G, B * C))
    plex = np.repeat(np.arange(B), C)
    is_br = np.tile(np.array([1, 0, 0, 0, 0, 0]), B)
    arm = np.tile(np.array([0, 0, 0, 1, 1, 1]), B)
    X_bt = np.column_stack([np.ones(B * C), arm.astype(float)])
    Y_bt[:4, (arm == 1) & (is_br == 0)] += 1.6
    for m in range(B):
        Y_bt[:, plex == m] += 0.9 * (m - 1.5)
    Y_bt[:, 6] = np.nan       # dropped bridge pool in plex 1
    Y_bt[0, 14] = np.nan      # reporter missingness
    Y_bt[1, 18:24] = np.nan   # full-plex MS1 missingness
    res_bt = run_bridge_tmt_proteomics(Y_bt, X_bt, np.array([0.0, 1.0]), plex, is_br)
    assert np.all(res_bt["status"][:10] == 0)
    for gi in (0, 1, 8):
        rc = generate_bridge_tmt_receipt(res_bt, feature=gi, verify_r=(rscript is not None), rscript_bin=rscript)
        assert rc["verifies_raw_estimator"] is True
        if rscript is not None:
            assert rc["verified_r"] is True
    # Check full-vector BH adjustment against vanilla Base-R p.adjust(..., "BH")
    if rscript is not None:
        p_str = ", ".join(repr(float(v)) for v in res_bt["p_bh"])
        q_str = ", ".join(repr(float(v)) for v in res_bt["q_bh"])
        bh_err = float(
            _run_r(
                rscript,
                f"p <- c({p_str}); qm <- c({q_str}); err <- max(abs(p.adjust(p, 'BH') - qm)); "
                "stopifnot(err < 1e-12); cat(sprintf('%.3e\\n', err))",
            ).splitlines()[-1]
        )
        print(f"[PASS] 1. Bridge-TMT raw-estimator Base-R receipts (3 proteins) & BH parity (err={bh_err:.3e})")
    else:
        print("[SKIP-R] 1. Bridge-TMT fit & receipt generation OK (Rscript not found; live Base-R replay skipped)")

    # 2. Fail-closed confounded single-arm-per-plex Bridge-TMT guard
    arm_conf = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=float)
    plex_conf = np.array([0] * 6 + [1] * 6)
    br_conf = np.array([1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    Y_conf = rng.normal(20.0, 0.3, size=(6, 12))
    Y_conf[:, br_conf == 1] = np.nan
    try:
        run_bridge_tmt_proteomics(
            Y_conf, np.column_stack([np.ones(12), arm_conf]), np.array([0.0, 1.0]), plex_conf, br_conf
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for confounded single-arm-per-plex Bridge-TMT without bridges")
    print("[PASS] 2. Bridge-TMT confounded-plex fail-closed guard verified")

    # 3. Crossed, nested, single random-intercept, and MNAR random-slope GLMM Base-R receipts
    N = 40
    cl = np.repeat(np.arange(10), 4)
    bt_nest = np.repeat(np.arange(5), 8)
    bt_cross = np.tile(np.arange(4), 10)
    trt = np.tile(np.array([0.0, 0.0, 1.0, 1.0]), 10)
    X_g = np.column_stack([np.ones(N), trt])
    Y_g = 18.0 + rng.normal(0.0, 0.35, size=(14, N))
    Y_g += rng.normal(0.0, 0.45, size=(14, 10))[:, cl]
    Y_g[:4, trt == 1.0] += 1.25

    for top, bid in (("single", None), ("nested", bt_nest), ("crossed", bt_cross)):
        r_gl = run_glmm_dataframe(Y_g, X_g, np.array([0.0, 1.0]), cl, batch_id=bid, topology=top)
        rc_gl = generate_glmm_receipt(r_gl, feature=0, verify_r=(rscript is not None), rscript_bin=rscript)
        assert rc_gl["verifies_raw_estimator"] is True
        if rscript is not None:
            assert rc_gl["verified_r"] is True

    # MNAR random-slope GLMM
    Y_mnar = Y_g.copy()
    Y_mnar[Y_mnar < 17.55] = np.nan
    Z_slope = np.column_stack([np.ones(N), trt])
    r_mnar = run_glmm_dataframe(Y_mnar, X_g, np.array([0.0, 1.0]), cl, Z=Z_slope, topology="single")
    assert int(r_mnar["status"][0]) == 0, "Expected unmasked MNAR random-slope protein 0"
    rc_mnar = generate_glmm_receipt(r_mnar, feature=0, verify_r=(rscript is not None), rscript_bin=rscript)
    assert rc_mnar["verification_scope"] == "glmm_mnar_tail_and_dpc"
    if rscript is not None:
        assert rc_mnar["verified_r"] is True
        r_verified = True
    print(f"[PASS] 3. GLMM (single/nested/crossed exact GLS + MNAR random-slope) Base-R receipts (r_verified={r_verified})")

    assert sys.modules.get("scipy") is None
    if require_r and not r_verified:
        raise RuntimeError("QUICKMAFFS_REQUIRE_R=1 failed: r_verified=False")
    print(f"ALL_RECEIPT_16_OVERLAP_V11_VERIFIED (r_verified={r_verified})")
    return {"verified": True, "r_verified": r_verified}


if __name__ == "__main__":
    main()
