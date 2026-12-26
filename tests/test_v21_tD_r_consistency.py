"""Cross-language checks against the installed native R package."""
import os
import shutil
import subprocess

import numpy as np
import pytest

from quickmaffs.glmm_eb import run_glmm_reml_eb
from quickmaffs.thinning import thin_counts


def _run_r(code):
    rscript = os.environ.get("QUICKMAFFS_RSCRIPT") or shutil.which("Rscript")
    if rscript is None:
        pytest.skip("Rscript unavailable")
    probe = subprocess.run(
        [rscript, "--vanilla", "-e", "quit(status = !requireNamespace('quickmaffs', quietly = TRUE))"],
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip("Native R quickmaffs package not installed")
    return subprocess.check_output(
        [rscript, "--vanilla", "-e", "library(quickmaffs)\n" + code],
        text=True,
    )


def test_glmm_eb_rejects_infinities_and_preserves_missing_values():
    y = np.random.default_rng(21).normal(size=(64, 24))
    x = np.column_stack((np.ones(24), np.arange(24) % 2))
    for value in (np.inf, -np.inf):
        y[-1, -1] = value
        with pytest.raises(ValueError, match="infinite"):
            run_glmm_reml_eb(y, x, [0, 1], np.arange(24) // 4)
    _run_r("""
        set.seed(21)
        Y <- matrix(rnorm(64 * 24), 64)
        X <- cbind(1, rep(0:1, 12))
        fit <- function(value) {
            Y[64, 24] <- value
            quickmaffs_glmm_eb_fit(Y, X, c(0, 1), rep(1:6, each = 4))
        }
        for (v in c(Inf, -Inf)) {
            msg <- tryCatch(fit(v), error = conditionMessage)
            stopifnot(is.character(msg), grepl("Y.*infinite", msg))
        }
        mar <- fit(NA_real_)
        stopifnot(identical(mar, fit(NaN)), mar$status[64] == 0,
                  is.finite(mar$delta[64]))
    """)


def test_poisson_scalar_rho_matches_python_and_integer_fraction():
    counts = np.arange(24).reshape(6, 4)
    fractions = [0.5, 0.35, 0.4, 1 / 3, 2**-20]
    result = _run_r("""
        counts <- matrix(0:23, 6, byrow = TRUE)
        split_counts <- function(r) quickmaffs_thin_poisson_split(counts, r, 1729, 3)
        stopifnot(identical(split_counts(.35), split_counts(c(35, 100))),
                  identical(split_counts(.4), split_counts(c(2, 5))))
        for (r in c(.5, .35, .4, 1/3, 2^-20)) {
            folds <- split_counts(r)
            stopifnot(all(folds$discovery + folds$inference == counts))
            cat(t(folds$discovery), "\\n")
        }
        for (r in list(0, 1, -1, 1.1, Inf, NA_real_, NaN, 1e-20, c(1, 1), c(1, 2, 3))) {
            msg <- tryCatch(split_counts(r), error = conditionMessage)
            stopifnot(is.character(msg), grepl("rho", msg))
        }
    """)
    expected = [thin_counts(counts, rho=r, seed=1729, split_id=3).discovery
                for r in fractions]
    np.testing.assert_array_equal(np.fromstring(result, sep=" ").reshape(-1, 6, 4), expected)
