library(quickmaffs)

set.seed(42)

# 1. Bulk RNA-seq (single contrast + shuffled col_data alignment + Base-R receipt verified LIVE in R!)
G <- 30L
N <- 24L
donors <- rep(paste0("D", seq_len(12L)), each = 2L)
cond <- rep(c("ctrl", "case"), times = 12L)
batch <- rep(c("B1", "B1", "B2", "B2"), times = 6L)
mu <- matrix(50, nrow = G, ncol = N)
mu[1:4, cond == "case"] <- 200
counts <- matrix(rpois(G * N, lambda = as.vector(mu)), nrow = G, ncol = N)
rownames(counts) <- paste0("GENE_", seq_len(G))
colnames(counts) <- paste0("S", seq_len(N))

col_data <- data.frame(
  condition = factor(cond),
  batch = factor(batch),
  donor = factor(donors),
  row.names = colnames(counts),
  stringsAsFactors = FALSE
)
# Shuffle col_data row order to verify automatic sample alignment
col_data_shuf <- col_data[sample(seq_len(N)), , drop = FALSE]

res_de <- quickmaffs_de(
  counts, col_data_shuf, ~ condition + batch + (1 | donor),
  contrast = c("condition", "case", "ctrl"),
  gamma_scale = 0.25
)
stopifnot(inherits(res_de, "data.frame"), nrow(res_de) == G)
stopifnot(res_de$lfc_log2[1] > 1.5, res_de$q_comp[1] < 0.05)

rec_de <- quickmaffs_receipt(res_de, feature = "GENE_1", verify_r = TRUE)
stopifnot(isTRUE(rec_de$verified), rec_de$feature == "GENE_1")
# Also verify 1-based integer indexing matches GENE_1
rec_de_idx <- quickmaffs_receipt(res_de, feature = 1L, verify_r = FALSE)
stopifnot(rec_de_idx$feature == "GENE_1")
cat("1. Bulk DE + alignment + LIVE Base-R receipt PASS\n")

# 2. Multi-contrast Bulk DE + DGEList duck-typed test
cond3 <- rep(c("norm", "tumor", "met"), times = 8L)
col_data3 <- data.frame(
  condition = cond3,
  donor = rep(paste0("D", seq_len(8L)), each = 3L),
  row.names = colnames(counts),
  stringsAsFactors = FALSE
)
dge_mock <- structure(list(counts = counts, samples = col_data3), class = "DGEList")
res_mc <- quickmaffs_de(
  dge_mock, ~ condition + (1 | donor),
  contrasts = list(
    tumor_vs_norm = c("condition", "tumor", "norm"),
    met_vs_norm = c("condition", "met", "norm")
  )
)
stopifnot(nrow(res_mc) == 2L * G, all(c("tumor_vs_norm", "met_vs_norm") %in% res_mc$contrast))
rec_mc <- quickmaffs_receipt(res_mc, feature = "GENE_1", contrast_name = "tumor_vs_norm", verify_r = TRUE)
stopifnot(isTRUE(rec_mc$verified))
cat("2. Multi-contrast DGEList + LIVE Base-R receipt PASS\n")

# 3. Cancer Mode oncology
is_tumor <- cond == "case"
purity <- ifelse(is_tumor, 0.75, 0.0)
ploidy <- rep(2.1, N)
cn_mat <- matrix(2.0, nrow = G, ncol = N)
res_onc <- suppressWarnings(quickmaffs_oncology(
  counts, col_data, ~ condition + (1 | donor),
  contrast = c("condition", "case", "ctrl"),
  is_tumor = is_tumor,
  purity = purity,
  ploidy_tumor = ploidy,
  cn_total = cn_mat
))
stopifnot(nrow(res_onc) == G, res_onc$lfc_log2[1] > 1.5)
rec_onc <- quickmaffs_receipt(res_onc, feature = "GENE_1", component = "per_copy", verify_r = TRUE)
stopifnot(isTRUE(rec_onc$verified))
cat("3. Cancer Mode oncology + per-copy LIVE Base-R receipt PASS\n")

# 4. Competing-risks Fine-Gray survival
n_pat <- 72L
expr_s <- matrix(rnorm(8L * n_pat), nrow = 8L, ncol = n_pat)
rownames(expr_s) <- paste0("SURV_G", seq_len(8L))
colnames(expr_s) <- paste0("P", seq_len(n_pat))
clin <- data.frame(
  time_years = rexp(n_pat, rate = 0.25) + 0.1,
  status = sample(c(0L, 1L, 2L), n_pat, replace = TRUE, prob = c(0.25, 0.45, 0.30)),
  hospital = rep(paste0("H", seq_len(6L)), each = 12L),
  age = rnorm(n_pat, 60, 10),
  row.names = colnames(expr_s),
  stringsAsFactors = FALSE
)
res_surv <- quickmaffs_survival(
  expr_s, clin,
  time_col = "time_years", status_col = "status",
  cluster_col = "hospital", covariate_cols = "age",
  mode = "finegray"
)
stopifnot(nrow(res_surv) == 8L, "log_shr" %in% names(res_surv), "p_el_spa" %in% names(res_surv))
rec_surv <- quickmaffs_receipt(res_surv, feature = "SURV_G1", verify_r = TRUE)
stopifnot(isTRUE(rec_surv$verified))
cat("4. Competing-risks survival + LIVE Base-R receipt PASS\n")

# 5. Longitudinal landmarking (Student-t weighted slopes)
pids <- paste0("LP", seq_len(60L))
surv_df <- data.frame(
  patient_id = pids,
  time_years = 1.0 + rexp(60L, rate = 0.3),
  event = rbinom(60L, 1L, 0.6),
  hospital = rep(paste0("H", seq_len(6L)), each = 10L),
  age = rnorm(60L, 55, 8),
  stringsAsFactors = FALSE
)
obs_df <- do.call(rbind, lapply(seq_len(60L), function(i) {
  ts <- c(0.0, 0.3, 0.6, 0.9, 1.5)
  data.frame(
    patient_id = pids[i],
    visit_year = ts,
    bilirubin = rnorm(length(ts), mean = 1.0 + 0.2 * ts, sd = 0.2),
    protime = rnorm(length(ts), mean = 11.0, sd = 0.5),
    stringsAsFactors = FALSE
  )
}))
res_long <- quickmaffs_longitudinal(
  obs_df, surv_df,
  patient_col = "patient_id", obs_time_col = "visit_year",
  value_cols = c("bilirubin", "protime"),
  surv_time_col = "time_years", status_col = "event",
  landmark_time = 1.0, cluster_col = "hospital", covariate_cols = "age",
  endpoint = "cox", lme_robust = "student_t", lme_df = 4.0
)
stopifnot(nrow(res_long) == 2L, "p_slope_given_level" %in% names(res_long))
rec_long <- quickmaffs_receipt(res_long, feature = "bilirubin", component = "slope_given_level", verify_r = TRUE)
stopifnot(isTRUE(rec_long$verified))
cat("5. Longitudinal Student-t weighted slopes + LIVE Base-R receipt PASS\n")

# 6. Clinical TMT / MNAR Proteomics
prot <- matrix(rnorm(12L * N, mean = 20, sd = 1.0), nrow = 12L, ncol = N)
prot[1, cond == "case"] <- prot[1, cond == "case"] + 2.5
prot[2, 1:4] <- NA_real_
rownames(prot) <- paste0("PROT_", seq_len(12L))
colnames(prot) <- colnames(counts)
des_prot <- data.frame(
  condition = cond,
  plex_id = rep(paste0("PLEX_", seq_len(6L)), each = 4L),
  row.names = colnames(counts),
  stringsAsFactors = FALSE
)
res_prot <- quickmaffs_proteomics(
  prot, des_prot, ~ condition,
  contrast = c("condition", "case", "ctrl"),
  cluster_col = "plex_id", mnar = TRUE
)
stopifnot(nrow(res_prot) == 12L, res_prot$lfc_log2[1] > 1.5)
rec_prot <- quickmaffs_receipt(res_prot, feature = "PROT_1", verify_r = TRUE)
stopifnot(isTRUE(rec_prot$verified))
# Also verify sorted proteomics data.frame still matches native result
res_prot_sorted <- res_prot[order(res_prot$p_raw), , drop = FALSE]
attr(res_prot_sorted, "quickmaffs_native") <- attr(res_prot, "quickmaffs_native")
rec_prot_sorted <- quickmaffs_receipt(res_prot_sorted, feature = 1L, verify_r = FALSE)
stopifnot(rec_prot_sorted$feature == res_prot_sorted$feature_id[1])
stopifnot(abs(rec_prot_sorted$p_param - res_prot_sorted$p_raw[1]) < 1e-12)
cat("6. Proteomics censored mixed model + sorted receipt + LIVE Base-R receipt PASS\n")

# 6b. Factor reference-level preservation (relevel: "wildtype" alphabetically after "mutant")
col_fac <- data.frame(
  geno = stats::relevel(factor(ifelse(cond == "ctrl", "wildtype", "mutant")), ref = "wildtype"),
  donor = factor(donors),
  row.names = colnames(counts),
  stringsAsFactors = FALSE
)
res_fac <- quickmaffs_de(
  counts, col_fac, ~ geno + (1 | donor),
  contrast = "geno", gamma_scale = 0.0
)
stopifnot(res_fac$lfc_log2[1] > 1.5)
cat("6b. R factor relevel() reference-level preservation PASS\n")

# 6c. Guard checks: fractional index, counts_n mismatch, and named vector alignment
err_frac <- tryCatch({ quickmaffs_receipt(res_de, feature = 1.5); FALSE }, error = function(e) TRUE)
stopifnot(isTRUE(err_frac))
bad_n <- matrix(40L, nrow = 10L, ncol = 20L, dimnames = list(paste0("WRONG_", 1:10), paste0("SP", 1:20)))
err_n <- tryCatch({
  quickmaffs_splicing(
    matrix(10L, 10L, 20L, dimnames = list(paste0("JUNC_", 1:10), paste0("SP", 1:20))),
    bad_n,
    data.frame(genotype = rep(c("wt", "mut"), each = 10L), row.names = paste0("SP", 1:20)),
    ~ genotype, contrast = c("genotype", "mut", "wt")
  )
  FALSE
}, error = function(e) TRUE)
stopifnot(isTRUE(err_n))
cat("6c. Guard checks (fractional index & counts_n mismatch) PASS\n")

# 7. Alternative Splicing / DTU (QL-CM)
k_mat <- matrix(0L, nrow = 10L, ncol = 20L)
for (cl_i in seq_len(5L)) {
  r1 <- 2L * cl_i - 1L
  r2 <- 2L * cl_i
  k_mat[r1, ] <- rbinom(20L, 40L, 0.4)
  if (cl_i == 1L) {
    k_mat[r1, 11:20] <- rbinom(10L, 40L, 0.85)
  }
  k_mat[r2, ] <- 40L - k_mat[r1, ]
}
n_mat <- matrix(40L, nrow = 10L, ncol = 20L)
rownames(k_mat) <- rownames(n_mat) <- paste0("JUNC_", seq_len(10L))
colnames(k_mat) <- colnames(n_mat) <- paste0("SP", seq_len(20L))
des_spl <- data.frame(
  genotype = rep(c("wt", "sf3b1_mut"), each = 10L),
  donor_id = rep(paste0("SD", seq_len(10L)), times = 2L),
  row.names = colnames(k_mat),
  stringsAsFactors = FALSE
)
intron_cl <- rep(paste0("CL_", seq_len(5L)), each = 2L)
res_spl <- quickmaffs_splicing(
  k_mat, n_mat, des_spl, ~ genotype,
  contrast = c("genotype", "sf3b1_mut", "wt"),
  intron_cluster_ids = intron_cl, donor_col = "donor_id"
)
stopifnot(nrow(res_spl) == 10L, res_spl$delta_psi[1] > 0.2)
rec_spl <- quickmaffs_receipt(res_spl, feature = "JUNC_1", verify_r = TRUE)
stopifnot(isTRUE(rec_spl$verified))
cat("7. Alternative splicing QL-CM + LIVE Base-R receipt PASS\n")

# 8. Unclustered quickmaffs_de() eb_mode = "auto" (robust_two_sided) vs "upward_safe"
uncl_meta <- data.frame(
  condition = factor(rep(c("ctrl", "case"), each = 6L), levels = c("ctrl", "case")),
  row.names = paste0("U", seq_len(12L))
)
mu_u <- matrix(60, nrow = 60L, ncol = 12L)
mu_u[1:8, 7:12] <- 220
y_u <- matrix(rpois(60L * 12L, lambda = as.vector(mu_u)), nrow = 60L, ncol = 12L)
rownames(y_u) <- paste0("UG_", seq_len(60L))
colnames(y_u) <- rownames(uncl_meta)
res_auto <- quickmaffs_de(y_u, uncl_meta, ~ condition, contrast = c("condition", "case", "ctrl"))
res_up <- quickmaffs_de(y_u, uncl_meta, ~ condition, contrast = c("condition", "case", "ctrl"),
                        eb_mode = "upward_safe")
stopifnot(nrow(res_auto) == 60L, all(res_auto$q_comp[1:8] < 0.05),
          all(is.finite(res_auto$p_scale)), all(is.finite(res_up$p_scale)),
          max(abs(res_auto$df_eff - res_up$df_eff)) > 1e-3)
cat("8. Unclustered quickmaffs_de() eb_mode=auto vs upward_safe PASS\n")

# 8b. No-intercept formula with random intercept: ~ 0 + condition + (1 | donor)
# Levels of col_data$condition are c("case", "ctrl"), so unnamed c(1, -1) is case - ctrl.
res_noint_re <- quickmaffs_de(
  counts, col_data, ~ 0 + condition + (1 | donor),
  contrast = c(1, -1), gamma_scale = 0.0
)
res_noint_cl <- quickmaffs_de(
  counts, col_data, ~ 0 + condition,
  contrast = c(1, -1), cluster_col = "donor", gamma_scale = 0.0
)
res_noint_lead <- quickmaffs_de(
  counts, col_data, ~ (1 | donor) - 1 + condition,
  contrast = c(1, -1), gamma_scale = 0.0
)
stopifnot(
  max(abs(res_noint_re$lfc_log2 - res_noint_cl$lfc_log2)) < 1e-12,
  max(abs(res_noint_re$p_comp - res_noint_cl$p_comp)) < 1e-12,
  max(abs(res_noint_lead$lfc_log2 - res_noint_cl$lfc_log2)) < 1e-12,
  max(abs(res_noint_lead$p_comp - res_noint_cl$p_comp)) < 1e-12,
  res_noint_re$lfc_log2[1] > 1.5,
  res_noint_re$lfc_log2[1] < 3.0
)
cat("8b. No-intercept formulas ~ 0 + condition + (1 | donor) and ~ (1 | donor) - 1 + condition parity PASS\n")

# 9. quickmaffs_doctor()
doc <- quickmaffs_doctor()
stopifnot(is.list(doc))
cat("9. quickmaffs_doctor() PASS\n")
cat("ALL 9 LIVE R HELPER END-TO-END TESTS PASSED!\n")
