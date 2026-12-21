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
\title{QuickMAFFS R Helpers}
\description{
Thin R interface to the QuickMAFFS Python and C++20 statistical inference engine
via \pkg{reticulate}. Provides 1-line R wrappers for bulk RNA-seq, Cancer Mode
oncology, competing-risks survival, longitudinal landmarking, clinical TMT/MNAR
proteomics, alternative splicing, and standalone Base-R verification receipts.
}
\usage{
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
  \item{counts}{A 2-D numeric matrix or data.frame of counts (features x samples), or a Bioconductor \code{DESeqDataSet}, \code{SummarizedExperiment}, or \code{DGEList} object.}
  \item{col_data}{Sample metadata data.frame (optional when \code{counts} is a Bioconductor object).}
  \item{formula}{Right-hand-side R formula or string (e.g. \code{~ condition + batch + (1 | donor)}).}
  \item{contrast}{Single contrast: variable name string, 3-element character vector \code{c("var", "case", "ref")}, or named numeric weight vector.}
  \item{contrasts}{Named list of multiple contrast specifications for single-pass multi-contrast fitting (mutually exclusive with \code{contrast}).}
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
  \item{lme_robust}{Robust longitudinal EM mode (\code{FALSE} for Gaussian EM or \code{"student_t"} for Student-t VB-EM).}
  \item{lme_df}{Student-t degrees of freedom when \code{lme_robust = "student_t"}.}
  \item{intensity}{2-D matrix of log2 protein intensities (proteins x samples).}
  \item{design}{Sample design metadata data.frame.}
  \item{mnar}{Logical; if \code{TRUE}, uses hierarchical GH-16 MNAR censoring model.}
  \item{counts_k, counts_n}{Inclusion/junction count matrix and optional cluster total count matrix.}
  \item{intron_cluster_ids}{Optional per-feature intron cluster IDs for \code{method = "ql_cm"}.}
  \item{donor_col}{Optional sample/donor cluster column name in \code{design}.}
  \item{method}{Splicing model (\code{"auto"}, \code{"ql_cm"}, or \code{"ql_bb"}).}
  \item{res}{A \code{quickmaffs_result} data.frame returned by a \code{quickmaffs_*()} wrapper.}
  \item{feature}{1-based integer row index or character feature ID.}
  \item{contrast_name}{Contrast name for multi-contrast bulk receipts.}
  \item{component}{Receipt component (e.g. \code{"total"} / \code{"per_copy"} for oncology, or \code{"slope_given_level"} / \code{"level"} for longitudinal).}
  \item{verify_r}{Logical; if \code{TRUE}, executes the generated Base-R replay script via \code{Rscript}.}
  \item{python}{Path to a Python executable with \code{quickmaffs} installed.}
  \item{required}{Logical passed to \code{reticulate::use_python()}.}
  \item{...}{Additional keyword arguments forwarded directly to the underlying Python QuickMAFFS function.}
}
\value{
Wrapper functions return a \code{quickmaffs_result} (a standard R \code{data.frame})
carrying Python receipt metadata for \code{quickmaffs_receipt()}.
}
