#!/usr/bin/env Rscript
# QuickMAFFS v1.1.0 Vignette 06: Zero-Python Native R (.Call) Walkthrough
# Run with: Rscript --vanilla examples/06_native_r_zero_python.R

library(quickmaffs)
cat("=== QuickMAFFS Native R (Zero Python / Zero reticulate) ===\n")
cat("Package version:", as.character(packageVersion("quickmaffs")), "\n\n")

set.seed(1101)

# 1. Few-cluster GLMM-EB (sweeps limma::duplicateCorrelation)
G <- 120L; D <- 8L; reps <- 3L; N <- D * reps
donor <- rep(seq_len(D), each = reps)
trt <- rep(c(0, 1), each = N / 2L)
X <- cbind(intercept = 1, trt = trt)
cvec <- c(0, 1)
Y <- matrix(rnorm(G * N, 8, 0.5), nrow = G, ncol = N)
Y[1:10, trt == 1] <- Y[1:10, trt == 1] + 1.5
res_glmm <- quickmaffs_glmm_eb_fit(Y, X, cvec, cluster = donor)
cat(sprintf("1. quickmaffs_glmm_eb_fit: TP=%d/10, FP=%d/110\n",
            sum(res_glmm$q_bh[1:10] <= 0.05, na.rm = TRUE),
            sum(res_glmm$q_bh[11:G] <= 0.05, na.rm = TRUE)))

# 2. Genome-wide coupled-prior causal sensitivity bounds
res_cs <- quickmaffs_causal_sens_coupled(
  theta = c(2.2, 0.2), rss_raw = c(2.4, 2.8),
  contrast_info = c(0.5, 0.5), df_residual = c(6, 6),
  df_prior = 12, s2_prior = 0.4, a = 0.2, b = 0.35, pi_z = 0.30
)
cat(sprintf("2. quickmaffs_causal_sens_coupled: d0=[%.2f, %.2f], p_coupled_hi=(%.3e, %.3e)\n",
            res_cs$d0_lo[1], res_cs$d0_hi[1], res_cs$p_bracket[1, 2], res_cs$p_bracket[2, 2]))

# 3. Skewed-donor spatial Adjusted Empirical Likelihood (AEL)
effects <- matrix(rexp(100L * 32L, rate = 1) - 1, nrow = 100L, ncol = 32L)
effects[1:5, ] <- effects[1:5, ] + 2.2
res_el <- quickmaffs_spatial_donor_el(effects, active_mask = rep(TRUE, 32L), el_mode = "ael_bartlett_f")
q_by_el <- p.adjust(res_el$p_exact, method = "BY")
tp_el <- sum(q_by_el[1:5] <= 0.05, na.rm = TRUE)
fp_el <- sum(q_by_el[6:100] <= 0.05, na.rm = TRUE)
cat(sprintf("3. quickmaffs_spatial_donor_el (AEL): TP=%d/5, null BY FP=%d/95 (p_exact[1]=%.3e)\n",
            tp_el, fp_el, res_el$p_exact[1]))
stopifnot(tp_el == 5L, fp_el == 0L)

# 4. Besag-Clifford sequential Monte Carlo thinned bimodality (>= 24 cells per donor)
n_don_bc <- 8L; c_per <- 30L; n_bc <- n_don_bc * c_per
counts_bc <- matrix(rpois(20L * n_bc, lambda = 12), nrow = 20L, ncol = n_bc)
arm_bc <- rep(c(0L, 1L), each = n_bc / 2L)
counts_bc[1, arm_bc == 1L] <- rpois(n_bc / 2L, lambda = ifelse(runif(n_bc / 2L) < 0.5, 2, 45))
res_bc <- quickmaffs_thinned_bimodality_bc(
  counts_bc, depth = rep(1.0, n_bc), arm = arm_bc,
  donor = rep(seq_len(n_don_bc), each = c_per),
  draws = 100000L, h_stop = 20L, seed = 42L
)
cat(sprintf("4. quickmaffs_thinned_bimodality_bc: bimodal p_perm=%.3e, null median p_perm=%.3f\n",
            res_bc$p_perm[1], median(res_bc$p_perm[-1])))

cat("\nALL 4 NATIVE R (.Call) VIGNETTE SECTIONS PASSED (ZERO PYTHON).\n")
