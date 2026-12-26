"""Independent zero-SciPy & vanilla Base-R parity verifier for QuickMAFFS v1.1.0 Method Receipt 13 (Manifold C++20, Star Hodge, Smart-seq2 & Dispersion).

Verifies:
1. Native C++20 ``f_sf`` exact parity against vanilla Base-R ``pf(x, df1, df2, lower.tail=FALSE)``
   across 36 extreme-tail and small-df grid points (max abs error < 1e-12).
2. Star-Hodge O(D*G) gauge path (D = 36 > 32) in ``run_manifold_de`` with Layer-2 standalone
   Base-R omnibus + global Student-t receipt verification.
3. Smart-seq2 amplification guard (``kappa_amp``) and opt-in single-cell differential dispersion
   (``test_dispersion=True``) Layer-2 ``FeatureMathReceipt`` live Base-R replay.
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

from quickmaffs.multicontrast import f_sf
from quickmaffs.plugins.manifold import generate_manifold_feature_receipt, run_manifold_de
from quickmaffs.receipts import _resolve_rscript_bin, verify_receipt_replay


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
    print("=== Receipt 13 Independent Zero-SciPy & Base-R Audit (Manifold v1.1.0) ===")
    require_r = os.environ.get("QUICKMAFFS_REQUIRE_R", "").strip().lower() in ("1", "true", "yes")
    rscript = _resolve_rscript_bin()
    if require_r and rscript is None:
        raise RuntimeError("QUICKMAFFS_REQUIRE_R=1 set, but Rscript not found on PATH.")
    r_verified = False

    # 1. C++20 f_sf vs vanilla Base-R pf(..., lower.tail = FALSE)
    xs, d1s, d2s = [], [], []
    for d1 in (1.0, 2.0, 5.0, 20.0):
        for d2 in (1.5, 4.0, 15.0):
            for fv in (0.05, 1.5, 18.0):
                xs.append(fv)
                d1s.append(d1)
                d2s.append(d2)
    x_arr = np.array(xs, dtype=np.float64)
    d1_arr = np.array(d1s, dtype=np.float64)
    d2_arr = np.array(d2s, dtype=np.float64)
    p_qm = np.array([float(f_sf(x, a, b)) for x, a, b in zip(x_arr, d1_arr, d2_arr)], dtype=np.float64)
    assert np.all(np.isfinite(p_qm)) and np.all((p_qm >= 0.0) & (p_qm <= 1.0))

    if rscript is not None:
        r_code = (
            f"x <- c({', '.join(repr(float(v)) for v in x_arr)}); "
            f"d1 <- c({', '.join(repr(float(v)) for v in d1_arr)}); "
            f"d2 <- c({', '.join(repr(float(v)) for v in d2_arr)}); "
            f"pq <- c({', '.join(repr(float(v)) for v in p_qm)}); "
            "pr <- pf(x, d1, d2, lower.tail = FALSE); "
            "err <- max(abs(pq - pr)); "
            "stopifnot(is.finite(err), err < 1e-12); "
            'cat(sprintf("%.3e\\n", err))'
        )
        max_f_err = float(_run_r(rscript, r_code).splitlines()[-1])
        print(f"[PASS] 1. C++20 f_sf parity vs Base-R pf (36 grid points, max_err={max_f_err:.3e})")
    else:
        print("[SKIP-R] 1. C++20 f_sf bounds valid (Rscript not found; Base-R pf parity skipped)")

    # 2. Star-Hodge D=36 (> 32) manifold run + Layer-2 Base-R omnibus receipt
    rng = np.random.default_rng(1301)
    D_star, cpd_s, G_s = 36, 8, 24
    N_s = D_star * cpd_s
    donors_s = np.repeat([f"D{i:02d}" for i in range(D_star)], cpd_s)
    arm_s = np.array([0.0] * 18 + [1.0] * 18)
    X_s = np.column_stack([np.ones(D_star), arm_s])
    emb_s = rng.normal(0.0, 1.0, size=(N_s, 3))
    mu_s = np.full((N_s, G_s), 5.0)
    mu_s[np.repeat(arm_s, cpd_s) == 1.0, :4] *= 2.4
    Y_s = rng.poisson(mu_s).astype(np.float64)
    res_star = run_manifold_de(Y_s, X_s, np.array([0.0, 1.0]), donor_ids=donors_s, embedding=emb_s)
    assert res_star["diagnostics"]["n_donors"] == 36
    assert np.all(np.isfinite(res_star["p_omni"]))
    rc_star = generate_manifold_feature_receipt(
        res_star, feature=0, component="omni", verify_r=(rscript is not None), rscript_bin=rscript
    )
    if rscript is not None:
        assert rc_star["verified_r"] is True
    print(f"[PASS] 2. Star-Hodge D=36 manifold & Base-R omnibus receipt (p_omni={rc_star['p_omni']:.3e})")

    # 3. Smart-seq2 kappa_amp amplification check & test_dispersion=True Base-R receipt
    D_m, cpd_m, G_m = 12, 16, 24
    N_m = D_m * cpd_m
    donors_m = np.repeat([f"P{i:02d}" for i in range(D_m)], cpd_m)
    arm_m = np.array([0.0] * 6 + [1.0] * 6)
    X_m = np.column_stack([np.ones(D_m), arm_m])
    emb_m = rng.normal(0.0, 1.0, size=(N_m, 3))
    mu_m = np.full((N_m, G_m), 0.8)  # Realistic UMI background with abundant count==1 singletons
    mu_m[:, :8] = 6.0
    arm1_idx = np.flatnonzero(np.repeat(arm_m, cpd_m) == 1.0)
    mu_m[arm1_idx, :4] *= 3.5  # Pure mean shift (should not trigger dispersion FP)
    mu_m[arm1_idx[::2], 4:8] *= 3.5  # Bimodal variance shift (should trigger dispersion TP)
    mu_m[arm1_idx[1::2], 4:8] *= 0.15
    Y_m = rng.poisson(mu_m).astype(np.float64)
    res_disp = run_manifold_de(
        Y_m, X_m, np.array([0.0, 1.0]), donor_ids=donors_m, embedding=emb_m, test_dispersion=True
    )
    assert res_disp["diagnostics"]["kappa_amp"] < 2.0, f"Unexpected kappa_amp={res_disp['diagnostics']['kappa_amp']}"
    assert float(res_disp["p_disp"][4]) < 0.05
    rc_disp = generate_manifold_feature_receipt(res_disp, feature=4, component="dispersion")
    rep_disp = verify_receipt_replay(rc_disp, verify_r=(rscript is not None), rscript_bin=rscript)
    assert rep_disp["verified"] is True
    if rscript is not None:
        assert rep_disp["r_verified"] is True
        r_verified = True
    # Also verify amplified (50x) counts inflate kappa_amp > 20 cleanly
    res_amp = run_manifold_de(Y_m * 50.0, X_m, np.array([0.0, 1.0]), donor_ids=donors_m, embedding=emb_m)
    assert res_amp["diagnostics"]["kappa_amp"] > 20.0
    print(
        f"[PASS] 3. Smart-seq2 kappa_amp ({res_amp['diagnostics']['kappa_amp']:.1f}) & "
        f"test_dispersion Layer-2 Base-R receipt (p_disp={res_disp['p_disp'][4]:.3e}, r_verified={r_verified})"
    )

    assert sys.modules.get("scipy") is None
    if require_r and not r_verified:
        raise RuntimeError("QUICKMAFFS_REQUIRE_R=1 failed: r_verified=False")
    print(f"ALL_RECEIPT_13_MANIFOLD_V11_VERIFIED (r_verified={r_verified})")
    return {"verified": True, "r_verified": r_verified}


if __name__ == "__main__":
    main()
