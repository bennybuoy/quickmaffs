"""Tests for QuickMAFFS v1.0.0 version metadata, public exports, zero-SciPy imports,
and the unified 14-check verify_all_receipts.py harness."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_v5_version_and_exports_zero_scipy() -> None:
    code = r"""
import sys
sys.modules["scipy"] = None
import quickmaffs
import quickmaffs.plugins as plugins

assert quickmaffs.__version__ == "1.1.0", quickmaffs.__version__
expected_top = [
    # Spec 08.2 Multiome
    "find_cis_peak_gene_pairs",
    "run_multiome_peak_gene_cr2",
    "generate_multiome_pair_receipt",
    # Spec 08.3 Fine-Gray & Longitudinal Survival
    "LongitudinalTrajectoryEncoder",
    "fit_finegray_single",
    "run_survival_finegray_cr2",
    "run_longitudinal_survival_cr2",
    "generate_finegray_feature_receipt",
    # Spec 08.4 Streaming 100M-Cell Atlas Engine
    "ChunkedCSRStream",
    "write_csr_shards",
    "run_streaming_pseudobulk_cr2",
    "run_streaming_cell_cr2",
    "generate_streaming_feature_receipt",
]
for sym in expected_top:
    assert hasattr(quickmaffs, sym), f"Missing top-level v5 export: {sym}"
    assert sym in quickmaffs.__all__, f"Missing from quickmaffs.__all__: {sym}"
    assert getattr(quickmaffs, sym) is not None

expected_plugins = [
    "find_cis_peak_gene_pairs",
    "run_multiome_peak_gene_cr2",
    "generate_multiome_pair_receipt",
    "LongitudinalTrajectoryEncoder",
    "fit_finegray_single",
    "run_survival_finegray_cr2",
    "run_longitudinal_survival_cr2",
    "generate_finegray_feature_receipt",
]
for sym in expected_plugins:
    assert hasattr(plugins, sym), f"Missing plugin export: {sym}"
    assert sym in plugins.__all__, f"Missing from quickmaffs.plugins.__all__: {sym}"
    assert getattr(plugins, sym) is getattr(quickmaffs, sym)

assert hasattr(plugins, "multiome")
print("V5_EXPORTS_OK")
"""
    import quickmaffs as _qm
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        cwd=str(Path(_qm.__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "V5_EXPORTS_OK" in proc.stdout


def test_verify_all_receipts_harness_passes() -> None:
    import quickmaffs as _qm
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "audits" / "verify_all_receipts.py"), "--skip-build", "--json-only"],
        cwd=str(Path(_qm.__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert proc.returncode == 0, f"verify_all_receipts failed:\n{proc.stdout}\n{proc.stderr}"
    summary = json.loads(proc.stdout)
    assert summary["status"] == "PASS"
    assert summary["quickmaffs_version"] == _qm.__version__
    assert summary["quickmaffs_version"] == "1.1.0"
    assert summary["checks_passed"] == 18
    assert summary["checks_total"] == 18
    assert summary["receipts_passed"] == 16
    assert summary["receipts_total"] == 16
    assert summary["native_build"]["libs_present"] == 16
    assert summary["quickmaffs_verify"]["gates_passed"] >= 21
