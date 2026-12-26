\name{v20_native}
\alias{quickmaffs_causal_sens_bounds}
\alias{quickmaffs_causal_sens_coupled}
\alias{quickmaffs_continuous_wls_huber}
\alias{quickmaffs_contrast_arm_leverage}
\alias{quickmaffs_glmm_crossed_eb}
\alias{quickmaffs_glmm_eb_fit}
\alias{quickmaffs_glmm_pair_eb}
\alias{quickmaffs_joint_rna_prot}
\alias{quickmaffs_mode_center_log2}
\alias{quickmaffs_proof_preflight}
\alias{quickmaffs_robust_eb}
\alias{quickmaffs_spatial_donor_el}
\alias{quickmaffs_spatial_match_eval}
\alias{quickmaffs_thin_gaussian_split}
\alias{quickmaffs_thin_poisson_split}
\alias{quickmaffs_thinned_bimodality_bc}
\alias{quickmaffs_tmm_norm_factors}
\alias{quickmaffs_treat_p}
\alias{quickmaffs_voom_weights}
\title{Native empirical Bayes, continuous, mixed model and diagnostic kernels}
\description{Run the C kernels directly from R. Supply dense numeric assay
matrices with features in rows and samples in columns, except for
\code{quickmaffs_thin_gaussian_split} and \code{quickmaffs_thin_poisson_split},
which take cells in rows and genes in columns (while
\code{quickmaffs_thinned_bimodality_bc} takes genes in rows and cells in
columns).}
\usage{
quickmaffs_causal_sens_bounds(theta, rss_raw, contrast_info, df_residual, df_prior = 0,
    s2_prior = 0, a = 0, b = 0, mu_scale = 0, gamma_scale = 0, q = 1,
    alpha = 0.05)

quickmaffs_causal_sens_coupled(theta, rss_raw, contrast_info, df_residual, df_prior = 0,
    s2_prior = 0, a = 0, b = 0, mu_scale = 0, gamma_scale = 0, q = 1,
    alpha = 0.05, pi_z = 0, r_y_max = NULL, winsor_lo = 0,
    winsor_hi = 0, g_total = NULL, panel = FALSE)

quickmaffs_continuous_wls_huber(Y, X, contrast, weights = NULL, c_huber = NULL)

quickmaffs_contrast_arm_leverage(X, contrast)

quickmaffs_glmm_crossed_eb(Y, X, contrast = NULL, donor, second_factor = NULL,
    weights = NULL, eb = TRUE, mode = "general", predictor = NULL,
    topology = "crossed", kr = TRUE, cap = TRUE)

quickmaffs_glmm_eb_fit(Y, X, contrast, cluster, eb_moderate = TRUE, eb_trend = TRUE,
    eb_robust = TRUE, d0_cap = 50)

quickmaffs_glmm_pair_eb(Y, predictor, cluster, covariates = NULL, eb_moderate = TRUE,
    eb_trend = TRUE, eb_robust = TRUE, d0_cap = 50)

quickmaffs_joint_rna_prot(rna, protein = NULL, X = NULL, contrast = NULL, donor = NULL,
    plex = NULL, sample_ids = NULL, tissue = NULL, condition = NULL,
    kappa = 1, vk = 0, gamma_scale = 0.25, mode = c("paired", "independent",
        "known_cov"), missing = c("complete", "limit", "dpc"),
    limit = NULL, dpc = NULL, state = NULL, dpc_cov = NULL,
    dpc_group = NULL, cal_df = 0)

quickmaffs_mode_center_log2(M, min_obs_frac = 0.5)

quickmaffs_proof_preflight(Y, X, contrast, units = NULL, family = c("auto", "counts",
    "log"), selection = c("unknown", "none", "reused", "holdout"),
    assignment = c("observational", "random"), seed = 1, exposure = NULL)

quickmaffs_robust_eb(s2, df, winsor_tail_p = c(0.05, 0.1), prior = c(0.01, 100))

quickmaffs_spatial_donor_el(effects, active_mask = NULL, mu0 = 0,
    el_mode = c("ael_bartlett_f", "el_bartlett_f", "el_owen"))

quickmaffs_spatial_match_eval(counts, coords, donor, section, niche,
    library_size, tile_width = 2048, min_cells = 3, min_fovs = 2, seed = 0)

quickmaffs_thin_gaussian_split(Y, noise_sd, rho = 0.5, seed = 0, split_id = 0)

quickmaffs_thin_poisson_split(counts, rho = c(1, 2), seed = 0, split_id = 0)

quickmaffs_thinned_bimodality_bc(counts, depth, arm, donor = NULL, seed = 0,
    repeats = 1L, draws = 1000000L, h_stop = 20L)

quickmaffs_tmm_norm_factors(counts, logratio_trim = 0.3, sum_trim = 0.05,
    a_cutoff = -1e+10)

quickmaffs_treat_p(lfc_log2, se_log2, df, lfc_threshold = 0, mu_scale_shift = 0)

quickmaffs_voom_weights(E, X, library_size)
}
\arguments{
  \item{Y, M, E, counts}{Assay values, log2 abundances, log2 counts per
  million, or non-negative counts, respectively. Poisson thinning requires
  integer counts. Pair GLMM requires finite outcomes and predictors.}
  \item{X, contrast}{Samples by covariates design and a numeric contrast over
  its columns. Leverage and continuous WLS also accept one contrast per row.}
  \item{s2, df, winsor_tail_p, prior}{Feature variances, residual degrees of
  freedom, lower and upper tail probabilities, and prior scale limits.}
  \item{lfc_log2, se_log2, lfc_threshold, mu_scale_shift}{Effects, standard
  errors, minimum absolute effect and additive shift, all in log2 units.}
  \item{logratio_trim, sum_trim, a_cutoff}{TMM trimming fractions and
  minimum average log abundance.}
  \item{min_obs_frac}{Minimum observed fraction for mode centring.}
  \item{library_size}{Positive library sizes. Voom also accepts a matrix
  of effective sizes matching the assay.}
  \item{weights, c_huber}{Precision weights and positive Huber threshold.
  For continuous WLS, NULL selects adaptive tuning and Inf disables clipping.}
  \item{cluster, donor, second_factor, plex, units}{One identifier per
  observation for the relevant grouping. Repeated units route preflight to
  the mixed model diagnostic.}
  \item{predictor, covariates}{Pair-specific predictor matrix matching Y
  and optional common covariates with one row per observation. The crossed
  model also accepts a shared predictor vector of length \code{ncol(Y)}.}
  \item{topology, kr, cap}{Random intercept structure (\code{"none"},
  \code{"donor"}, \code{"second"}, \code{"nested"} or \code{"crossed"}),
  Kenward-Roger correction and design-based degrees of freedom cap.}
  \item{eb, eb_moderate, eb_trend, eb_robust, d0_cap}{Empirical Bayes
  switches for crossed models, moderation, trend and robust fitting, and
  the upper limit on prior degrees of freedom.}
  \item{rho, noise_sd}{Discovery fraction and Gaussian noise standard
  deviation per gene. For Poisson splits give the numerator and denominator
  as an integer pair.}
  \item{seed, split_id}{Non-negative integer seed and split index.}
  \item{coords, section, niche}{Cell by two coordinates, globally unique
  section labels and niche codes (0 reference, 1 target, -1 excluded).}
  \item{tile_width, min_cells, min_fovs}{Tile width, minimum cells per niche
  and minimum fields of view per donor.}
  \item{rna, protein, mode}{Paired log2 matrices in identical order. For
  independent or known covariance summaries, supply six columns in rna
  giving RNA and protein effects, their variances, covariance, then df.
  For the crossed model, \code{"general"} uses a contrast over X and any
  appended predictor. Modes \code{"A"}, \code{"B"} and \code{"e2g_split"}
  (alias \code{"split"}) test the predictor with an intercept in X and
  \code{contrast = NULL}. B uses fixed second-factor indicators. Split
  separates within-group deviations from second-factor means.}
  \item{missing, limit, dpc, state}{For paired assays, use \code{"limit"}
  with a scalar or per-sample detection limit, or \code{"dpc"} with three
  detection curve parameters (intercept, positive slope, maximum probability)
  as a vector or a three-row matrix with one column per sample.
  The optional state matrix matches protein dimensions. Use 0 for observed,
  1 for non-detection (the default for NA), 2 for structural absence and
  3 for a lost plex. Lost plex modelling requires additional calibration
  unavailable through this wrapper.}
  \item{sample_ids, tissue, condition}{In paired mode, each is a list of
  two aligned vectors for RNA and protein. Specimen IDs must be unique.
  Donor may be a shared vector or a list of two aligned vectors.}
  \item{kappa, vk, gamma_scale}{RNA coupling coefficient, its variance,
  and the standard deviation of scale uncertainty.}
  \item{theta, rss_raw, contrast_info, df_residual}{Unshrunk effect,
  residual sum of squares, contrast information and residual degrees of
  freedom from the same fixed-weight model.}
  \item{df_prior, s2_prior}{Prior degrees of freedom and variance.}
  \item{a, b, mu_scale, q, alpha}{Partial R-squared strengths for exposure
  and outcome, additive scale shift, target effect fraction and test level.}
  \item{dpc_cov, dpc_group, cal_df}{Optional 3-row detection-curve parameter
  covariance matrix (rows var(a), cov(a,b), var(b)), optional zero-based group
  index per observation, and calibration degrees of freedom (0 for infinite).}
  \item{pi_z, r_y_max, winsor_lo, winsor_hi, g_total, panel}{Genome-wide
  confounder prevalence, maximum outcome partial R-squared, empirical Bayes
  winsorisation tail fractions, total panel size, and full-panel mode flag.}
  \item{effects, active_mask, mu0, el_mode}{Gene-by-donor effect matrix,
  optional binary active-donor mask, null mean, and empirical likelihood
  calibration mode.}
  \item{depth, arm, repeats, draws, h_stop}{Cell sequencing depths, binary arm
  indicators, thinning repeats, maximum Monte Carlo draws, and Besag-Clifford
  sequential stopping threshold (0 for fixed draws).}
  \item{family, selection, assignment, exposure}{Assay family, selection
  history, assignment mechanism and positive per-sample exposures required
  for count preflight.}
}
\value{
TREAT, leverage and TMM return numeric values. Voom returns a precision
matrix. Splits return discovery and inference matrices. Crossed and joint
models return data frames. In split mode the primary test is within groups.
The six additional columns give raw, capped and final between-group degrees
of freedom, the t statistic, \code{p_between} and its separate BH adjustment
\code{q_between}. Insufficient between-group support gives both values 1.
Preflight returns the native JSON fingerprint.
Other functions return named lists of estimates or diagnostics.
Check testability or status before interpreting estimates. Spatial
\code{p_exact} uses a Monte Carlo estimate when \code{monte_carlo} is true.
}
\examples{
quickmaffs_treat_p(c(-1, 0, 1), 0.2, 12, 0.5)
folds <- quickmaffs_thin_poisson_split(matrix(1:6, nrow = 3), seed = 42)
folds$discovery + folds$inference
}
