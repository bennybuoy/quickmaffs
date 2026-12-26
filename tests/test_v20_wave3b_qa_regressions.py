"""Wave 3B-2 regressions from 597afc6. No SciPy or external datasets."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from quickmaffs import causal_sens as C
from quickmaffs import joint_multiomic as J
from quickmaffs import proof_carrier as P
from quickmaffs import spatial_reml as S
from quickmaffs import thinning as T

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "native"
MODULES = ("robust_eb", "continuous", "glmm_eb", "thinning", "spatial",
           "joint_multiomic", "causal_sens", "proof_carrier")


def design(a):
    return np.c_[np.ones(len(a)), a]


def certified(y, a):
    return P.run_certified(y, design(a), [0, 1], family="log", units=np.arange(len(a)),
                           selection="none", assignment="random")


def test_constant_outcomes_never_enter_proof_prior():
    i = np.arange(10)
    a = i % 2
    result = certified(np.ones((1, 10)), a)
    assert not result["fit"][0]["testable"]
    assert result["calibration"]["assignments"] == 0
    # Three valid rows cannot learn a four-row prior from roundoff.
    mixed = certified(np.array([np.ones(10), 2 + 3*a, i, i**2, i % 3]), a)
    assert [r["testable"] for r in mixed["fit"]] == [0, 0, 1, 1, 1]
    assert all(r["prior_df"] == 0 for r in mixed["fit"][2:])


@pytest.mark.parametrize("shift", [0, -7, 2**44])
def test_inclusive_randomisation_and_both_replays(shift, tmp_path):
    a = [1, 0, 0, 1, 0, 0, 1]
    result = certified(np.array([[9, 6, 6, 8, 5, 7, 8]]) + shift, a)
    cal = result["calibration"]
    assert cal["exact"] and cal["assignments"] == 35
    assert cal["fpr"] == cal["fwer"] == 0
    job = result["_job"]
    job.opt.requested_scope = 1
    raw = P._collect(P._emit, *job.args, *job.handles, (P._u64*1)(0), 1)
    assert np.frombuffer(raw, "<f8")[-9] == 2/35
    proof = P.emit_proof(result, [0], directory=tmp_path, scope=4)
    row = json.loads((tmp_path / "receipt.json").read_text())["headline_features"][0]
    assert row["absolute_difference"] == pytest.approx(7/3)
    assert (row["strict"], row["ties"], row["p_randomisation_exact"]) == (0, 2, 2/35)
    if shutil.which("Rscript") is None:
        pytest.skip("Rscript unavailable")
    assert set(P.verify_proof(tmp_path, proof["manifest_sha256"], scope=4)) == {"C", "R"}


def test_constant_donor_model_is_untestable():
    i = np.arange(19)
    a = i % 2
    r = S.donor_model(np.ones((1, 19)), design(a), [0, 1])
    assert not r["testable"][0] and r["p_model"][0] == 1
    assert np.isnan(r["se"][0])
    r = S.donor_model(np.array([3*a, i, i+2**44]), design(a), [0, 1])
    assert r["testable"].tolist() == [False, True, True]
    for key in ("effect", "se", "p_model"):
        assert r[key][1] == r[key][2]


def paired(scale=1):
    i = np.arange(6)
    a = i // 3
    rna = np.array([[0, 1, 0]*2])
    prot = rna + [[-1, 0, 1, 1, 2, 3]]
    return J.run_joint_rna_prot(rna, prot, design(a)*[1, scale], [0, scale],
                                donor=i, sample_ids=[i, i], tissue=[i*0]*2, condition=[a, a])


def test_paired_student_covariance():
    r = paired()
    ref = T.gaussian_test([-1, 0, 1, 1, 2, 3], T.freeze(np.arange(6)//3))
    assert r["testable"][0] and r["df"][0] == ref["df_den"] == 4
    assert r["se"][0] == pytest.approx(np.sqrt(2/3), abs=1e-12)
    assert r["p"][0] == pytest.approx(ref["p_value"], abs=1e-12)
    assert r["p"][0] == pytest.approx(0.07048399691022, abs=1e-12)


@pytest.mark.parametrize("threads", [1, 2])
def test_allocation_ignores_donor_shifts(threads):
    i = np.arange(8)
    for shift in [0, 2**28]:
        z = np.c_[i % 2, (i % 4 < 2) + shift*(i//4)]
        r = T.allocation_test([3, 3, 0, 0]*2, z, donors=i//4, draws=9999, n_threads=threads)
        assert r["p_value"] == 0.0014


def test_extreme_alias():
    i = np.arange(8)
    a = i % 2
    for scale in [1, 1e160, 1e-170]:
        r = C.weighted_geometry(i, np.c_[design(a), scale*a], [0, 1, 0])
        assert r["status_name"][0] == "ALIAS"
        assert np.isnan(r["theta"][0])


def test_gaussian_shift():
    i = np.arange(8)
    for shift in [0, 2**44]:
        r = T.gaussian_test(i + i%3 + shift, T.freeze(i))
        assert r["testable"] and r["df_den"] == 6
        assert r["f_stat"] == pytest.approx(56 + 1/15)
        assert r["p_value"] == pytest.approx(0.0002931822105337163)


def test_both_folds_bound_to_receipt():
    i = np.arange(8)
    f = T.thin_counts(np.full((8, 1), 10))

    def run(folds):
        return T.selective_de(folds, lambda _: T.freeze(i % 2), donors=i*0, draws=999)

    assert run(f)["p_association"][0] == 1
    for key in ("inference", "discovery"):
        fold = getattr(f, key)
        assert not fold.flags.writeable
        with pytest.raises(ValueError):
            fold[:, 0] = (i % 2)*10
        changed = fold.copy()
        changed[:, 0] = (i % 2)*10
        changed.setflags(write=False)
        with pytest.raises(ValueError, match="intact"):
            run(f._replace(**{key: changed}))


def test_paired_predictor_units():
    base = paired()
    scaled = paired(10000)
    assert scaled["status"][0] == 0
    assert scaled["estimate"][0] == pytest.approx(2, abs=1e-12)
    for key in ("estimate", "se", "p", "var_R", "var_P", "cov_RP"):
        np.testing.assert_allclose(scaled[key], base[key], rtol=1e-12, atol=1e-12)


def test_censored_optimizer_predictor_units():
    # Exercise the numerical optimiser as well as the complete-pair QR path.
    rng = np.random.default_rng(151)
    i = np.arange(30)
    a = i % 2
    rna = rng.normal(size=(1, len(i)))
    y = 0.3*rna + rng.normal(size=rna.shape) + 0.8*a
    prot = np.where(y > 0, y, np.nan)

    def fit(scale):
        return J.run_joint_rna_prot(
            rna, prot, design(a)*[1, scale], [0, scale], missing="limit", limit=0,
            donor=i, sample_ids=[i, i], tissue=[i*0]*2, condition=[a, a],
        )

    base, scaled = fit(1), fit(10000)
    assert base["testable"][0] and scaled["testable"][0]
    assert base["n_nondetect"][0] > 0
    for key in ("estimate", "se", "p", "var_R", "var_P", "cov_RP"):
        np.testing.assert_allclose(scaled[key], base[key], rtol=1e-12, atol=1e-12)


def test_joint_headers_and_abi(tmp_path):
    headers = sorted(NATIVE.glob("qm_*.h"))
    assert {f"qm_{name}.h" for name in MODULES} <= {p.name for p in headers}
    source = tmp_path / "all_headers.c"
    source.write_text("".join(f'#include "{p.name}"\n' for p in headers) + """
typedef char abi_check[(QM_JOINT_DF == 5 && QM_CS_DF == 4 &&
                        QM_THIN_ENOMEM == -5 && QM_PROOF_ENOMEM == -3 &&
                        QM_THIN_OK == QM_CS_OK + QM_JOINT_OK + QM_PROOF_OK) ? 1 : -1];
""")
    subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-I", NATIVE,
                    "-fsyntax-only", source], check=True)
    for name in MODULES:
        for file in (f"qm_{name}.h", f"quickmaffs_{name}.c"):
            assert (NATIVE / file).read_bytes() == (ROOT / "r/src" / file).read_bytes()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux shared library targets")
def test_no_openmp_build(tmp_path):
    # Never clean or overwrite the live libraries loaded by this pytest process.
    for path in NATIVE.iterdir():
        if path.name == "Makefile" or path.suffix in {".c", ".h", ".cpp", ".hpp"}:
            shutil.copy(path, tmp_path)
    # Keep the audited -O3 C flags. Skip costly optimisation on legacy C++
    # kernels while checking the serial path across the entire Makefile.
    subprocess.run(["make", "NO_OPENMP=1", "CXXFLAGS=-O0", "-j8"], cwd=tmp_path, check=True)
    targets = list(tmp_path.glob("libquickmaffs_*.so"))
    assert {f"libquickmaffs_{name}.so" for name in MODULES} <= {p.name for p in targets}
    for target in targets:
        symbols = subprocess.check_output(["nm", "-Du", target], text=True)
        assert " omp_" not in symbols and " GOMP_" not in symbols
