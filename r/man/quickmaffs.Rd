\name{quickmaffs}
\alias{quickmaffs}
\alias{quickmaffs_de}
\alias{quickmaffs_oncology}
\alias{quickmaffs_survival}
\alias{quickmaffs_longitudinal}
\alias{quickmaffs_proteomics}
\alias{quickmaffs_splicing}
\alias{quickmaffs_receipt}
\alias{quickmaffs_doctor}
\alias{quickmaffs_verify}
\alias{quickmaffs_use_python}
\alias{quickmaffs_bridge_tmt}
\alias{quickmaffs_glmm}
\title{Native QuickMAFFS models and R receipts}
\description{
Fit feature rows using the native C99 and C++20 kernels. All matrices
have samples in columns except for fixed and random designs.
}
\usage{
quickmaffs_bridge_tmt(Y, design_matrix, contrast, plex_codes, is_bridge, dpc=NULL)

quickmaffs_glmm(Y, design_matrix, contrast, cluster_id, Z = NULL,
                batch_id = NULL, topology = "single", dpc = NULL,
                limit = NULL, gh_order = 15L, require_obs_estimable = FALSE,
                protein_ids = rownames(Y))

quickmaffs_de(
  counts,
  col_data = NULL,
  formula = NULL,
  contrast = NULL,
  contrasts = NULL,
  cluster_col = NULL,
  clusters = NULL,
  gamma_scale = 0.25,
  assay = "counts",
  ...
)

quickmaffs_oncology(
  counts,
  col_data = NULL,
  formula = NULL,
  contrast = NULL,
  is_tumor,
  purity = NULL,
  ploidy_tumor = NULL,
  tms = NULL,
  rnamp_fold = NULL,
  cn_total = NULL,
  batch = NULL,
  cluster_col = NULL,
  clusters = NULL,
  assay = "counts",
  ...
)

quickmaffs_survival(
  expr,
  clinical,
  time_col,
  status_col,
  cluster_col = NULL,
  covariate_cols = NULL,
  mode = "finegray",
  ...
)

quickmaffs_longitudinal(
  obs,
  surv,
  patient_col,
  obs_time_col,
  value_cols,
  surv_time_col,
  status_col,
  landmark_time,
  cluster_col = NULL,
  covariate_cols = NULL,
  endpoint = "cox",
  lme_robust = FALSE,
  lme_df = 4.0,
  ...
)

quickmaffs_proteomics(
  intensity,
  design,
  formula,
  contrast,
  cluster_col = NULL,
  mnar = TRUE,
  ...
)

quickmaffs_splicing(
  counts_k,
  counts_n = NULL,
  design,
  formula,
  contrast,
  intron_cluster_ids = NULL,
  donor_col = NULL,
  method = "auto",
  ...
)

quickmaffs_receipt(
  res,
  feature = 1L,
  contrast_name = NULL,
  component = NULL,
  verify_r = FALSE,
  ...
)

quickmaffs_doctor()

quickmaffs_verify()

quickmaffs_use_python(python, required = TRUE)
}
\arguments{
  \item{Y}{Numeric feature by sample matrix. Use NA for missing measurements.}
  \item{design_matrix}{Numeric fixed design with one row per sample, in assay order.}
  \item{plex_codes, is_bridge}{Plex labels and logical bridge indicators in channel order.
  The clinical design has two distinct rows whose difference equals the contrast.}
  \item{cluster_id, batch_id}{Repeated unit labels and optional second grouping factor.}
  \item{Z}{One to three random-effect columns. Defaults to a random intercept.}
  \item{topology}{One of single, nested or crossed. Supply batch labels for the latter two.}
  \item{dpc}{Logistic detection intercept, slope and ceiling, or one triple per
  sample. For Bridge-TMT use one row for the trigger followed by one per sorted plex.
  If omitted the model fits detection curves using other measurements.}
  \item{limit}{One or sample-specific hard censoring thresholds instead of dpc.
  Mark measurements at or below the threshold missing before fitting.}
  \item{gh_order}{Quadrature setting, 15 or 32.}
  \item{require_obs_estimable}{If true, require full observed fixed-effect rank.
  Both settings require at least four observed residual degrees of freedom
  (finite responses minus the rank of their fixed design) before fitting.
  This differs from the reported t-test \code{df}. Masked rows have
  \code{status = 1}, missing estimates and p-values of one. They count
  towards both multiple-testing corrections. For single random-intercept
  Tobit fits, excluding sparse rows from the shared variance prior can
  also change estimates for retained proteins.}
  \item{protein_ids}{One identifier per feature.}
  \item{counts}{A 2-D numeric matrix or data.frame of counts (features x samples), or a Bioconductor \code{DESeqDataSet}, \code{SummarizedExperiment}, or \code{DGEList} object.}
  \item{col_data}{Sample metadata data.frame (optional when \code{counts} is a Bioconductor object).}
  \item{formula}{Right-hand-side R formula or string (e.g. \code{~ condition + batch + (1 | donor)}).}
  \item{contrast}{Use a numeric vector for Bridge-TMT and GLMM. For formula models use a variable name string, 3-element character vector \code{c("var", "case", "ref")}, or named numeric weight vector.}
  \item{contrasts}{Named list of multiple contrast specifications for separate fits (mutually exclusive with \code{contrast}).}
  \item{cluster_col}{Optional metadata column name identifying biological replicate clusters.}
  \item{clusters}{Optional cluster column name or 1-D vector of cluster IDs.}
  \item{gamma_scale}{Prior SD of unmeasured global total-RNA shift in log2 fold-change units (default \code{0.25}).}
  \item{assay}{Assay name to extract from \code{SummarizedExperiment} / \code{DESeqDataSet} objects (default \code{"counts"}).}
  \item{is_tumor}{Logical indicator (or column name) marking tumour samples.}
  \item{purity, ploidy_tumor, tms, rnamp_fold, batch}{Optional per-sample oncology covariates (vectors or metadata column names).}
  \item{cn_total}{Optional features x samples matrix of total copy numbers for per-copy cis-CNV adjustment.}
  \item{expr}{2-D matrix of expression features x samples.}
  \item{clinical}{Clinical metadata data.frame with time and status columns.}
  \item{time_col, status_col}{Column names for follow-up time and event status (\code{0 = censored, 1 = primary, 2 = competing}).}
  \item{covariate_cols}{Optional character vector of clinical covariate column names.}
  \item{mode}{Survival mode (\code{"finegray"} or \code{"cox"}).}
  \item{obs, surv}{Longitudinal observation table and per-patient survival table.}
  \item{patient_col, obs_time_col, surv_time_col}{Patient ID, observation time, and survival time column names.}
  \item{value_cols}{Character vector of longitudinal biomarker column names.}
  \item{landmark_time}{Numeric landmark time cutoff (enforces zero post-landmark leakage).}
  \item{endpoint}{Longitudinal survival endpoint (\code{"cox"} or \code{"finegray"}).}
  \item{lme_robust}{Longitudinal slope fit (\code{FALSE} for least squares or \code{"student_t"} for Student-t reweighting).}
  \item{lme_df}{Student-t degrees of freedom when \code{lme_robust = "student_t"}.}
  \item{intensity}{2-D matrix of log2 protein intensities (proteins x samples).}
  \item{design}{Sample design metadata data.frame.}
  \item{mnar}{Logical; if \code{TRUE}, uses a censored random intercept model for incomplete matrices with repeated clusters.}
  \item{counts_k, counts_n}{Inclusion/junction count matrix and optional cluster total count matrix.}
  \item{intron_cluster_ids}{Optional per-feature intron cluster IDs for \code{method = "ql_cm"}.}
  \item{donor_col}{Optional sample/donor cluster column name in \code{design}.}
  \item{method}{Splicing model (\code{"auto"}, \code{"ql_cm"}, or \code{"ql_bb"}).}
  \item{res}{A \code{quickmaffs_result} data.frame returned by a \code{quickmaffs_*()} wrapper.}
  \item{feature}{1-based integer row index or character feature ID.}
  \item{contrast_name}{Contrast name for multi-contrast bulk receipts.}
  \item{component}{Receipt component (e.g. \code{"total"} / \code{"per_copy"} for oncology, or \code{"slope_given_level"} for longitudinal).}
  \item{verify_r}{Logical; if \code{TRUE}, executes the generated Base-R replay script in a clean base environment.}
  \item{python, required}{Ignored compatibility arguments.}
  \item{...}{Bulk options include \code{eb_mode} (default \code{"auto"},
  selecting Phipson-Smyth \code{"robust_two_sided"} on unclustered designs and
  \code{"upward_safe"} on clustered designs), \code{groups},
  \code{size_factors}, \code{log_offset}, \code{c_huber},
  \code{use_sample_weights} and \code{fast_moments}. Splicing accepts fixed
  \code{phi} (default zero).}
}
\details{
Survival fits Breslow Cox or pooled-censoring Fine-Gray partial likelihood
with cluster sandwich errors. This omits Python's hospital frailty model.
Splicing uses the native profile deviance and donor CR2 variance ratio,
without the Python empirical Bayes or exact-tail adjustments.
Longitudinal analysis uses per-patient pre-landmark slopes conditional
on fitted level, with optional Student-t weights. Oncology uses a
purity-weighted diploid copy baseline. For matched Python analyses use \code{estimator="marginal"} in
\code{run_survival_dataframe} or \code{phi=0} in \code{run_splicing_counts}.
These paths differ from
the Python high-level wrappers.
}
\value{
Models return data frames. Bridge-TMT and mixed models attach diagnostics
as the diag attribute. Their p_bh column contains unadjusted tail probabilities,
q_bh contains BH-adjusted values and p_fwer uses Bonferroni with Student
degrees of freedom capped at the smallest grouping count minus one.
Receipts replay the reported t tail and, where available, the normalised score sum and exact sign flips for 2 to 16 units.
These flips assume symmetric independent unit scores and do not refit raw observations (except \code{quickmaffs_bridge_tmt} and complete random-intercept \code{quickmaffs_glmm} rows, whose Base-R receipts replay the raw estimator directly). Doctor returns registration details,
verify runs a smoke test and use_python returns invisible NULL.
}
\examples{
set.seed(31)
meta <- data.frame(arm = rep(0:1, 12), donor = rep(1:12, each = 2))
counts <- matrix(rpois(24 * 20, 40), 20)
fit <- quickmaffs_de(counts, meta, ~arm, "arm", cluster_col = "donor")
head(fit$lfc_log2)
}
