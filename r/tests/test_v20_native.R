# Standalone base-R test. audits/verify_v20_r.py optionally collects the
# exact inputs and outputs of this same run for cross-language comparison.
library(quickmaffs)
options(warn = 2)
stopifnot(!"reticulate" %in% loadedNamespaces())
set.seed(217)
g <- 64L
n <- 24L
donor <- rep(0:5, each = 4)
plex <- rep(0:3, 6)
arm <- (donor + plex) %% 2
X <- cbind(1, arm)
contrast <- c(0, 1)
Y <- matrix(rnorm(g * n), g) + rep(seq(2, 8, length.out = g), n) +
    matrix(rep(c(-0.4, 0.4, -0.3, 0.3, -0.35, 0.35), each = 4) +
           rep(c(-0.3, 0.3, -0.2, 0.2), 6), g, n, byrow = TRUE)
pred <- matrix(rnorm(g * n), g) +
    matrix(rep(c(-0.6, 0.6, -0.4, 0.4, -0.5, 0.5), each = 4) +
           rep(c(-0.5, 0.5, -0.3, 0.3), 6), g, n, byrow = TRUE)
weights <- matrix(runif(g * n, .5, 2), g)
counts <- matrix(rpois(g * n, 2^Y), g)
s2 <- c(rf(g - 1, 6, 12), 80)
partial <- Y
partial[1, 1] <- NA_real_
weights[2, 2] <- 0
ids <- list(seq_len(n), seq_len(n))
tissue <- list(rep("lung", n), rep("lung", n))
condition <- list(arm, arm)
summary_data <- rbind(c(.3, .9, .04, .09, .01, 12), c(-.8, .5, .07, .1, -.02, 25))

results <- list()
results$robust_eb <- quickmaffs_robust_eb(s2, 6)
results$treat_p <- quickmaffs_treat_p(Y[1, ], .45, 12, .5, -.1)
results$contrast_arm_leverage <- quickmaffs_contrast_arm_leverage(X, contrast)
results$tmm_norm_factors <- quickmaffs_tmm_norm_factors(counts)
results$mode_center_log2 <- quickmaffs_mode_center_log2(partial)
results$voom_weights <- quickmaffs_voom_weights(Y, X, colSums(counts))
results$continuous_wls_huber <- quickmaffs_continuous_wls_huber(partial, X, contrast, weights)
results$glmm_eb_fit <- quickmaffs_glmm_eb_fit(partial, X, contrast, donor)
results$glmm_pair_eb <- quickmaffs_glmm_pair_eb(Y, pred, donor)
results$thin_poisson_split <- quickmaffs_thin_poisson_split(t(counts), c(2, 5), 1729, 3)
results$thin_gaussian_split <- quickmaffs_thin_gaussian_split(t(Y), .75, .4, 1729, 3)
cells <- matrix(rpois(5 * 72, 10), 5)
coords <- cbind(seq_len(72), rep(1:6, 12))
results$spatial_match_eval <- quickmaffs_spatial_match_eval(
    cells, coords, rep(0:5, each = 12), rep(0:11, each = 6), rep(0:1, 36), colSums(cells))
results$glmm_crossed_eb <- quickmaffs_glmm_crossed_eb(Y, X, contrast, donor, plex)
results$joint_rna_prot <- quickmaffs_joint_rna_prot(
    Y, pred, X, contrast, donor, plex, ids, tissue, condition)
results$causal_sens_bounds <- quickmaffs_causal_sens_bounds(
    c(-1.4, .5), c(12, 18), 8, 22, a = .1, b = .15, gamma_scale = .05)
results$causal_sens_coupled <- quickmaffs_causal_sens_coupled(
    c(-1.4, .5), c(12, 18), 8, 22, df_prior = 6, s2_prior = .6, a = .1, b = .15,
    gamma_scale = .05, pi_z = .25, r_y_max = .3, winsor_lo = .05, winsor_hi = .10, g_total = 100)
coupled_scalar <- quickmaffs_causal_sens_coupled(
    -1.4, 12, 8, 22, df_prior = 6, s2_prior = .6, a = .1, b = .15, pi_z = .25)
coupled_batch <- quickmaffs_causal_sens_coupled(
    c(-1.4, .5), c(12, 18), 8, 22, df_prior = 6, s2_prior = .6,
    a = .1, b = c(.15, .45), pi_z = .25)
stopifnot(coupled_scalar$status == 0,
          abs(coupled_batch$d0_lo[1] - coupled_scalar$d0_lo[1]) < 1e-12,
          abs(coupled_batch$rv_diag[1] - coupled_scalar$rv_diag[1]) < 1e-12)
el_mat <- matrix(rnorm(3 * 12) + rep(c(0, 1.5, -1.0), 12), 3, 12)
results$spatial_donor_el <- quickmaffs_spatial_donor_el(el_mat, mu0 = 0, el_mode = "ael_bartlett_f")
bim_counts <- matrix(rpois(2 * 576, 8), 2, 576)
bim_arm <- rep(0:1, each = 288)
bim_depth <- colSums(bim_counts) + 100
results$thinned_bimodality_bc <- quickmaffs_thinned_bimodality_bc(
    bim_counts, bim_depth, bim_arm, seed = 42, repeats = 1L, draws = 500L, h_stop = 20L)
results$proof_preflight <- quickmaffs_proof_preflight(
    Y, X, contrast, seq_len(n), "log", "none", "random")
count_fp <- quickmaffs_proof_preflight(
    counts, X, contrast, seq_len(n), "counts", exposure = colSums(counts))
stopifnot(grepl("NB_HUBER_ROBUST_EB", count_fp, fixed = TRUE))
registered <- names(getDLLRegisteredRoutines("quickmaffs")$.Call)
stopifnot(length(results) == 19, setequal(paste0("r_", names(results)), grep("^r_", registered, value = TRUE)))
stopifnot(results$robust_eb$s02 > 0, all(results$treat_p >= 0 & results$treat_p <= 1),
          abs(results$contrast_arm_leverage - 2/n) < 1e-12,
          abs(sum(log(results$tmm_norm_factors))) < 1e-12,
          is.na(results$mode_center_log2$norm[1, 1]), all(results$voom_weights > 0),
          all(results$continuous_wls_huber$testable_g),
          any(results$glmm_eb_fit$status == 0), any(results$glmm_pair_eb$status == 0),
          all(with(results$thin_poisson_split, discovery + inference) == t(counts)),
          max(abs(with(results$thin_gaussian_split, discovery + inference) - t(Y))) < 1e-12,
          all(results$spatial_match_eval$n_active == 6), any(results$glmm_crossed_eb$testable),
          any(results$joint_rna_prot$testable), all(results$causal_sens_bounds$status == 0),
          all(results$causal_sens_coupled$status == 0),
          all(results$spatial_donor_el$status == 0),
          all(results$thinned_bimodality_bc$status == 0),
          grepl('"residual_df":22', results$proof_preflight, fixed = TRUE))
results$e2g_split <- quickmaffs_glmm_crossed_eb(
    Y, X[, 1, drop = FALSE], donor = plex, second_factor = donor,
    predictor = pred, mode = "e2g_split")
stopifnot(ncol(results$e2g_split) == 40L, any(results$e2g_split$testable))
results$known_cov <- quickmaffs_joint_rna_prot(summary_data, mode = "known_cov")
stopifnot(all(results$known_cov$testable))
stopifnot(identical(quickmaffs:::.v20_ids(c("a", "Z", "a", "A")), c(2L, 1L, 2L, 0L)))
protein <- pred[1:4, ]
protein[protein <= 0] <- NA_real_
paired <- function(...) quickmaffs_joint_rna_prot(
    Y[1:4, ], protein, X, contrast, seq_len(n), NULL, ids, tissue, condition, ...)
results$joint_limit <- paired(missing = "limit", limit = 0)
state <- 1 * is.na(protein)
state[, 1] <- 2
protein[, 1] <- NA_real_
results$joint_dpc <- paired(missing = "dpc", dpc = rbind(arm/4, 1, .875), state = state)
results$joint_dpc_cal <- paired(
    missing = "dpc", dpc = rbind(arm/4, 1, .875), state = state,
    vk = 0.04, dpc_cov = c(0.05, -0.01, 0.02), cal_df = 23)
stopifnot(all(results$joint_limit$testable), all(results$joint_dpc$testable),
          all(results$joint_dpc_cal$testable),
          all(results$joint_dpc_cal$se >= results$joint_dpc$se),
          all(results$joint_limit$n_nondetect == rowSums(pred[1:4, ] <= 0)),
          all(results$joint_dpc$n_nondetect == rowSums(state == 1)),
          all(results$joint_dpc$n_structural == 1))
# Losing a design column on a partial row must give the same Huber leverage
# and coefficients as fitting the observed intercept alone.
drop_y <- matrix(c(1:10, 80, NA_real_), 1)
drop_X <- cbind(1, c(rep(0, 11), 1))
drop_fit <- quickmaffs_continuous_wls_huber(drop_y, drop_X, c(1, 0), c_huber = 1.4)
reduced <- quickmaffs_continuous_wls_huber(drop_y, drop_X[, 1, drop = FALSE], 1, c_huber = 1.4)
wide <- matrix(0, 32, 32)
wide[, 1] <- 1
wide_fit <- quickmaffs_continuous_wls_huber(matrix(c(1:31, NA_real_), 1), wide, wide[1, ])
zero_hit <- quickmaffs_continuous_wls_huber(Y, cbind(X, 0), c(1, 0, 1e-10))
floor_fit <- quickmaffs_glmm_pair_eb(Y[, 1:5], pred[, 1:5], rep(1, 5))
repeated <- quickmaffs_proof_preflight(Y, X, contrast, donor, "log")
stopifnot(abs(drop_fit$s2_raw - reduced$s2_raw) < 1e-12,
          abs(drop_fit$beta_out[1] - reduced$beta_out[1]) < 1e-12,
          wide_fit$testable_g[1], !any(zero_hit$testable_g),
          all(floor_fit$status == 1), all(is.na(floor_fit$beta)),
          grepl("GLMM_EB", repeated, fixed = TRUE))
reject <- function(expr) stopifnot(inherits(try(force(expr), silent = TRUE), "try-error"))
reject(paired(missing = "limit"))
reject(paired(missing = "dpc", dpc = matrix(1, n, 3)))
reject(paired(missing = "dpc", dpc = rbind(arm/4, 1, .875), state = state,
              dpc_cov = matrix(c(0.05, 0, 0.02, 0.04, 0, 0.01), 3, 2)))
reject(paired(missing = "limit", limit = 0, state = state + .5))
reject(quickmaffs_glmm_pair_eb(partial, pred, donor))
reject(quickmaffs_proof_preflight(counts, X, contrast, family = "counts"))
reject(quickmaffs_treat_p(1:3, 1:2, 10))
reject(quickmaffs_glmm_eb_fit(Y, X, contrast, donor[-1]))
reject(quickmaffs_continuous_wls_huber(Y, X, contrast, t(weights)))
reject(quickmaffs_thin_poisson_split(matrix(1.5)))
reject(quickmaffs_thin_gaussian_split(Y, -1))
reject(quickmaffs_joint_rna_prot(Y, pred, X, contrast, donor, plex,
                               list(1:n, n:1), tissue, condition))
reject(quickmaffs_proof_preflight(Y, X, 1))
reject(.Call(quickmaffs:::C_r_contrast_arm_leverage, t(X), 1))
stopifnot(!"reticulate" %in% loadedNamespaces())

path <- Sys.getenv("QM_V20_PARITY_DIR")
if (nzchar(path)) {
    save_values <- function(x, name) {
        if (is.character(x)) return(writeLines(x, file.path(path, paste0(name, ".json"))))
        if (is.list(x)) {
            for (key in names(x)) save_values(x[[key]], paste(name, key, sep = "."))
        } else {
            shape <- paste(if (is.matrix(x)) dim(x) else length(x), collapse = "x")
            writeBin(as.double(if (is.matrix(x)) t(x) else x), file.path(path, paste(name, shape, sep = ".")))
        }
    }
    save_values(count_fp, "count_preflight")
    save_values(repeated, "repeated_preflight")
    save_values(list(Y = Y, X = X, pred = pred, weights = weights, counts = counts, s2 = s2,
                     donor = donor, plex = plex, cells = cells, coords = coords,
                     summary_data = summary_data, el_mat = el_mat,
                     bim_counts = bim_counts, bim_arm = bim_arm, bim_depth = bim_depth), "input")
    for (key in names(results)) save_values(results[[key]], key)
}
cat("19/19 native R entry points passed\n")
