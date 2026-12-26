# Native R and protein matrices

Run `R CMD INSTALL r` from the repository root with a C99 and C++20 toolchain.
R supplies the compiler and optional OpenMP flags. For a portable optimised
build, set `CFLAGS = -O3` and `CXX20FLAGS = -O3` in a user Makevars file.
R needs no Python interpreter. In a Python checkout, run `make -C native`.
The wheel build also discovers the C99 translation unit.

## Which results can I compare?

| Native R | Matched Python call | Interpretation |
|---|---|---|
| `quickmaffs_de` | `run_de` | Compare the same design, dispersion groups, cluster IDs, offsets and gamma. R refits named contrasts separately. |
| `quickmaffs_survival` | `run_survival_dataframe(..., estimator="marginal")` | Cox or pooled Fine-Gray partial likelihood with a cluster sandwich and a t reference. The default Python clustered analysis instead estimates hospital frailty. |
| `quickmaffs_splicing` | `run_splicing_counts(..., phi=0)` | Fixed dispersion QL-BB or QL-CM with the donor CR2 variance ratio floored at one. Python's default also fits dispersion trends and applies moderation and tail guards. |
| `quickmaffs_bridge_tmt` | `run_bridge_tmt_proteomics` | Two clinical arms with pooled reference channels. |
| `quickmaffs_glmm` | `run_glmm_dataframe` | Gaussian random intercepts and slopes for complete or left-censored measurements. |

The native longitudinal helper uses per-patient weighted slopes and levels at
the landmark. It omits mixed-model variance estimation. Oncology uses a diploid
baseline for copy offsets. Incomplete proteomics matrices use the censored
random-intercept model and need repeated clusters. These helpers retain their
R names but change the estimators from the earlier Python-backed package.
Use `quickmaffs_receipt(fit, feature=1L, verify_r=TRUE)$replay_r` for a
standalone R script. It checks the reported t tail and, when present, the
normalised score sum. Up to 16 independent units, it also enumerates sign
flips under score symmetry. The script does not refit the raw measurements.

## Repeated measurements

Use a numeric design with full column rank and a matching contrast. The
contrast must change with the column units. For example, multiplying column
two by 100 also multiplies contrast entry two by 100. Random-effect columns
have their own units. Keep them fixed when changing only the fixed effects.

```r
library(quickmaffs)
set.seed(24)
id <- rep(1:12, each=4)
visit <- rep(c(-1.5, -.5, .5, 1.5), 12)
X <- cbind(1, visit)
Y <- matrix(rnorm(16*48),16) + matrix(rnorm(16*12),16)[,id]
fit <- quickmaffs_glmm(Y, X, c(0,1), id, Z=X,
                       topology="crossed", batch_id=seq_along(id) %% 3)
attr(fit, "diag")$masked
```

With nested grouping, each patient must belong to one site. Use one to
three random columns. The second grouping factor adds a random intercept.
For Tobit censoring, replace values at or below the supplied limit by NA
in R or NaN in Python. For intensity-dependent dropout, supply logistic
detection intercept, slope and ceiling or allow the engine to fit them.
The automatic fit uses the bounded reporter-curve optimiser on
leave-one-run-out protein means. This differs from ICEMAN's probit fit.

## Pooled bridge channels

Start with summarised log2 measurements. Keep an all-missing reference
column when a plex loses its bridge. Supply a plex label and bridge flag
for every channel, including missing references. Clinical design rows must
take exactly two values, and their difference sets the contrast direction.

```python
import numpy as np
from quickmaffs import run_bridge_tmt_proteomics

plex = np.repeat(np.arange(12), 5)
ref = np.arange(60) % 5 == 4
arm = np.tile([0, 0, 1, 1, 0], 12)
X = np.column_stack((np.ones(60), arm))
Y = np.random.default_rng(24).normal(20, 1, (32, 60))
Y[:, ref & (plex < 3)] = np.nan
result = run_bridge_tmt_proteomics(Y, X, [0, 1], plex, ref)
assert result["diagnostics"]["n_clinical"] == 48
```

The two protein models report raw tails in `p_bh` and Benjamini-Hochberg
adjustments in `q_bh`. For family-wise screening, `p_fwer` applies Bonferroni
to t tails, limiting degrees of freedom to active plexes minus one or the
smaller grouping count minus one. This is a conservative heuristic. It can
cost power with few groups. Masked features stay in the family.

## Reproduction

Set `PYTHONPATH=.`, make the installed R library visible in `R_LIBS_USER`
and put its Rscript on PATH. Run `python audits/track5_parity.py`,
`python audits/track5_gates.py` and `python audits/track5_gates.py --start 20`.
The parity output records both matched calls and the gap to existing Python
defaults. The second simulation block uses fresh seeds. For a Linux host
sanitiser run, use `bash audits/track5_sanitize.sh /path/to/scratch`.
The R source copies are checked against native sources by
`tests/test_protein_overlap.py`. Update the corresponding R copies after
editing shared kernels or headers.
