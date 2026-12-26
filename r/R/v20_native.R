# Dense matrices enter the C ABI in row-major order. Only thinning takes
# cells by genes. All other assay matrices have one feature per row.
.v20_m <- function(x) {
    if (!is.matrix(x) || !is.numeric(x) || !length(x)) stop("Expected a numeric matrix")
    storage.mode(x) <- "double"
    t(x)
}
.v20_c <- function(x) .v20_m(if (is.null(dim(x))) rbind(x) else x)
.v20_opt <- function(x) if (!is.null(x)) .v20_m(x)
.v20_vec <- function(x, n = length(x)) {
    if (!is.numeric(x) || !length(x) || !length(x) %in% c(1L, n))
        stop("Expected a numeric scalar or a full-length vector")
    rep_len(as.double(x), n)
}
.v20_ids <- function(x) {
    if (!is.atomic(x) || !is.null(dim(x)) || anyNA(x) ||
        (is.numeric(x) && any(!is.finite(x))) || any(!nzchar(trimws(as.character(x)))))
        stop("Missing or invalid identifier")
    if (is.factor(x)) x <- as.character(x)
    match(x, sort(unique(x), method = "radix")) - 1L
}
.v20_result <- function(x, template)
    matrix(x, nrow(template), ncol(template), byrow = TRUE, dimnames = dimnames(template))

quickmaffs_robust_eb <- function(s2, df, winsor_tail_p = c(.05, .10), prior = c(.01, 100)) {
    .Call(C_r_robust_eb, .v20_vec(s2), .v20_vec(df, length(s2)),
          .v20_vec(winsor_tail_p), .v20_vec(prior))
}

quickmaffs_treat_p <- function(lfc_log2, se_log2, df, lfc_threshold = 0, mu_scale_shift = 0) {
    n <- max(length(lfc_log2), length(se_log2), length(df))
    .Call(C_r_treat_p, .v20_vec(lfc_log2, n), .v20_vec(se_log2, n), .v20_vec(df, n),
          .v20_vec(lfc_threshold), .v20_vec(mu_scale_shift))
}

quickmaffs_contrast_arm_leverage <- function(X, contrast)
    .Call(C_r_contrast_arm_leverage, .v20_m(X), .v20_c(contrast))

quickmaffs_tmm_norm_factors <- function(counts, logratio_trim = .30, sum_trim = .05,
                                        a_cutoff = -1e10)
    .Call(C_r_tmm_norm_factors, .v20_m(counts), .v20_vec(logratio_trim),
          .v20_vec(sum_trim), .v20_vec(a_cutoff))

quickmaffs_mode_center_log2 <- function(M, min_obs_frac = .5) {
    ans <- .Call(C_r_mode_center_log2, .v20_m(M), .v20_vec(min_obs_frac))
    ans$norm <- .v20_result(ans$norm, M)
    ans
}

# Mirror Python's equilibrated SVD. The C kernel re-fits incomplete rows.
.v20_basis <- function(X) {
    if (!is.matrix(X) || !is.numeric(X) || !all(is.finite(X))) stop("Invalid design")
    scale <- sqrt(colSums(X^2))
    zero <- scale == 0
    scale[zero] <- 1
    s <- svd(sweep(X, 2L, scale, "/"))
    keep <- s$d > max(dim(X)) * .Machine$double.eps * max(s$d)
    if (!any(keep) || sum(keep) >= nrow(X)) stop("Need positive rank and residual df")
    V <- s$v[, keep, drop = FALSE]
    back <- sweep(t(V) / s$d[keep], 2L, scale, "/")
    list(Q = s$u[, keep, drop = FALSE], back = back, V = V, scale = scale, zero = zero)
}

quickmaffs_voom_weights <- function(E, X, library_size) {
    libs <- if (is.matrix(library_size)) .v20_m(library_size) else .v20_vec(library_size, ncol(E))
    .v20_result(.Call(C_r_voom_weights, .v20_m(E), .v20_m(.v20_basis(X)$Q), libs), E)
}

quickmaffs_continuous_wls_huber <- function(Y, X, contrast, weights = NULL, c_huber = NULL) {
    b <- .v20_basis(X)
    C <- t(.v20_c(contrast))
    if (ncol(C) != ncol(X)) stop("Contrast must span the design")
    ce <- sweep(C, 2L, b$scale, "/")
    residual <- ce - tcrossprod(ce %*% b$V, b$V)
    cq <- tcrossprod(C, b$back)
    zero_hit <- rowSums(C[, b$zero, drop = FALSE] != 0) > 0
    cq[zero_hit | rowSums(residual^2) > 1e-16 * rowSums(ce^2), ] <- 0
    if (!is.null(weights) && is.null(dim(weights)))
        weights <- matrix(.v20_vec(weights, ncol(Y)), nrow(Y), ncol(Y), byrow = TRUE)
    ans <- .Call(C_r_continuous_wls_huber, .v20_m(Y), .v20_m(X), .v20_m(C), .v20_opt(weights),
                 .v20_m(b$Q), .v20_m(b$back), .v20_m(cq), if (!is.null(c_huber)) .v20_vec(c_huber))
    ans$beta_out <- matrix(ans$beta_out, nrow(Y), ncol(X), byrow = TRUE)
    ans$v_c_mat <- matrix(ans$v_c_mat, nrow(Y), nrow(C), byrow = TRUE)
    ans$testable_g <- matrix(as.logical(ans$testable_g), nrow(Y), nrow(C), byrow = TRUE)
    ans
}

.v20_eb <- function(moderate, trend, robust, cap) {
    if (any(lengths(list(moderate, trend, robust, cap)) != 1)) stop("Expected scalar EB options")
    as.double(c(moderate, trend, robust, cap))
}
# Pass NA and NaN through for missing-at-random fits. C rejects +/-Inf.
quickmaffs_glmm_eb_fit <- function(Y, X, contrast, cluster, eb_moderate = TRUE,
                                   eb_trend = TRUE, eb_robust = TRUE, d0_cap = 50)
    .Call(C_r_glmm_eb_fit, .v20_m(Y), .v20_m(X), .v20_vec(contrast), .v20_ids(cluster),
          .v20_eb(eb_moderate, eb_trend, eb_robust, d0_cap))

quickmaffs_glmm_pair_eb <- function(Y, predictor, cluster, covariates = NULL,
                                    eb_moderate = TRUE, eb_trend = TRUE, eb_robust = TRUE,
                                    d0_cap = 50)
    .Call(C_r_glmm_pair_eb, .v20_m(Y), .v20_m(predictor), .v20_ids(cluster),
          .v20_opt(covariates), .v20_eb(eb_moderate, eb_trend, eb_robust, d0_cap))

quickmaffs_thin_poisson_split <- function(counts, rho = c(1, 2), seed = 0, split_id = 0) {
    if (!is.numeric(rho) || !length(rho) %in% 1:2 || any(!is.finite(rho)))
        stop("rho must be a finite scalar in (0, 1) or c(numerator, denominator)")
    ans <- .Call(C_r_thin_poisson_split, .v20_m(counts), .v20_vec(rho),
                 .v20_vec(seed), .v20_vec(split_id))
    lapply(ans, .v20_result, template = counts)
}

quickmaffs_thin_gaussian_split <- function(Y, noise_sd, rho = .5, seed = 0, split_id = 0) {
    ans <- .Call(C_r_thin_gaussian_split, .v20_m(Y), .v20_vec(noise_sd, ncol(Y)),
                 .v20_vec(rho), .v20_vec(seed), .v20_vec(split_id))
    lapply(ans, .v20_result, template = Y)
}

quickmaffs_spatial_match_eval <- function(counts, coords, donor, section, niche, library_size,
                                          tile_width = 2048, min_cells = 3, min_fovs = 2, seed = 0) {
    id <- .v20_ids(donor)
    ans <- .Call(C_r_spatial_match_eval, .v20_m(counts), .v20_m(coords), id, .v20_ids(section),
                 .v20_vec(niche), .v20_vec(library_size), .v20_vec(tile_width),
                 .v20_vec(min_cells), .v20_vec(min_fovs), .v20_vec(seed))
    ans$monte_carlo <- ans$n_active[1L] > 20L
    ans$donor_effect <- matrix(ans$donor_effect, nrow(counts), byrow = TRUE)
    colnames(ans$donor_effect) <- as.character(donor[match(seq_len(ncol(ans$donor_effect)) - 1L, id)])
    ans
}

quickmaffs_spatial_donor_el <- function(effects, active_mask = NULL, mu0 = 0,
                                        el_mode = c("ael_bartlett_f", "el_bartlett_f", "el_owen")) {
    el_mode <- match.arg(el_mode)
    code_el <- switch(el_mode, el_owen = 3, el_bartlett_f = 4, ael_bartlett_f = 5)
    mask_vec <- if (!is.null(active_mask)) {
        m <- as.double(active_mask)
        if (length(m) != ncol(effects)) stop("active_mask must have length ncol(effects)")
        m
    }
    .Call(C_r_spatial_donor_el, .v20_m(effects), mask_vec, .v20_vec(mu0), as.double(code_el))
}

quickmaffs_thinned_bimodality_bc <- function(counts, depth, arm, donor = NULL, seed = 0,
                                             repeats = 1L, draws = 1000000L, h_stop = 20L) {
    ans <- .Call(C_r_thinned_bimodality_bc, .v20_m(counts), .v20_vec(depth, ncol(counts)),
                 .v20_vec(arm, ncol(counts)), if (!is.null(donor)) .v20_ids(donor),
                 .v20_vec(seed), .v20_vec(repeats), .v20_vec(draws), .v20_vec(h_stop))
    as.data.frame(ans)
}

.v20_table <- function(out, extra) {
    names <- strsplit(paste("estimate se df statistic p q df_raw n_observed n_A n_B rank rcond",
                            extra), " ", fixed = TRUE)[[1]]
    stopifnot(length(out$values) == length(names) * length(out$status))
    ans <- as.data.frame(matrix(out$values, ncol = length(names)))
    names(ans) <- names
    ans$status <- out$status
    ans$flags <- out$flags
    ans$testable <- out$status == 0L
    ans
}

quickmaffs_glmm_crossed_eb <- function(Y, X, contrast = NULL, donor, second_factor = NULL,
                                       weights = NULL, eb = TRUE, mode = "general",
                                       predictor = NULL, topology = "crossed", kr = TRUE, cap = TRUE) {
    mode <- match.arg(mode, c("general", "A", "B", "e2g_split", "split"))
    topology <- match.arg(topology, c("none", "donor", "second", "nested", "crossed"))
    method <- switch(mode, general = 0, A = 1, B = 2, 3)
    top <- switch(topology, none = 0, donor = 1, second = 2, nested = 3, crossed = 4)
    if (method && (is.null(predictor) || topology != "crossed"))
        stop("Predictor modes require a predictor and crossed topology")
    if (!is.null(predictor) && is.null(dim(predictor))) {
        if (length(predictor) != ncol(Y)) stop("Expected one predictor value per sample")
        predictor <- matrix(predictor, nrow(Y), ncol(Y), byrow = TRUE)
    }
    out <- .Call(C_r_glmm_crossed_eb, .v20_m(Y), .v20_m(X),
                 if (!method) .v20_vec(contrast), if (!is.null(donor)) .v20_ids(donor),
                 if (!is.null(second_factor)) .v20_ids(second_factor),
                 .v20_opt(weights), as.double(eb), method, .v20_opt(predictor),
                 top, as.double(kr), as.double(cap))
    extra <- paste("var_e var_A var_B var_e_post var_A_post var_B_post d0_e d0_A d0_B",
                   "df_cap kkt_error iterations log_reml beta_within beta_between",
                   "cov_within_between se_within se_between p_heterogeneity")
    if (method == 3)
        extra <- paste(extra, "df_between_raw df_between_cap df_between t_between p_between q_between")
    .v20_table(out, extra)
}

# Each paired metadata field is a list of RNA and protein vectors in assay order.
quickmaffs_joint_rna_prot <- function(rna, protein = NULL, X = NULL, contrast = NULL, donor = NULL,
                                      plex = NULL, sample_ids = NULL, tissue = NULL, condition = NULL,
                                      kappa = 1, vk = 0, gamma_scale = .25,
                                      mode = c("paired", "independent", "known_cov"),
                                      missing = c("complete", "limit", "dpc"),
                                      limit = NULL, dpc = NULL, state = NULL,
                                      dpc_cov = NULL, dpc_group = NULL, cal_df = 0) {
    mode <- match.arg(mode)
    missing <- match.arg(missing)
    if ((missing == "limit") != !is.null(limit) || (missing == "dpc") != !is.null(dpc))
        stop("Supply the detection curve matching 'missing'")
    if (mode != "paired" && (missing != "complete" || !is.null(state)))
        stop("Missingness models require paired assays")
    ids <- NULL
    if (mode == "paired") {
        if (!identical(dim(rna), dim(protein))) stop("Assay dimensions differ")
        n <- ncol(rna)
        if (!is.null(limit)) limit <- .v20_vec(limit, n)
        if (is.numeric(dpc) && length(dpc) == 3L) dpc <- matrix(dpc, 3L, n)
        if (!is.null(dpc_cov)) {
            if (is.numeric(dpc_cov) && is.null(dim(dpc_cov)) && length(dpc_cov) == 3L)
                dpc_cov <- matrix(dpc_cov, 3L, 1L)
            else if (!is.matrix(dpc_cov) || nrow(dpc_cov) != 3L)
                stop("dpc_cov must be a length-3 vector or a 3-row matrix")
        }
        if (!is.null(dpc_group)) {
            if (!is.numeric(dpc_group) || length(dpc_group) != n || any(!is.finite(dpc_group)) ||
                any(dpc_group != floor(dpc_group)))
                stop("dpc_group must be finite integer indices of length ncol(rna)")
            dpc_group <- as.integer(dpc_group)
        }
        paired <- function(x) {
            if (!is.list(x) || length(x) != 2L || any(lengths(x) != n) ||
                !identical(as.character(x[[1]]), as.character(x[[2]])))
                stop("Unpaired sample metadata")
            lapply(x, .v20_ids)
            x[[1]]
        }
        samples <- paired(sample_ids)
        paired(tissue)
        paired(condition)
        if (is.list(donor)) donor <- paired(donor)
        if (anyDuplicated(samples)) stop("Duplicate specimen")
        if ((!is.null(colnames(rna)) && !identical(colnames(rna), as.character(samples))) ||
            (!is.null(colnames(protein)) && !identical(colnames(protein), as.character(samples))))
            stop("Specimen IDs disagree with assay columns")
        ids <- rbind(seq_len(n) - 1L, match(sample_ids[[2]], samples) - 1L)
    } else if (!is.null(protein) || ncol(rna) != 6L) stop("Expected a six-column summary")
    out <- .Call(C_r_joint_rna_prot, .v20_m(rna), .v20_opt(protein), .v20_opt(X),
                 if (!is.null(contrast)) .v20_vec(contrast), if (!is.null(donor)) .v20_ids(donor),
                 if (!is.null(plex)) .v20_ids(plex), .v20_opt(ids), .v20_vec(kappa, nrow(rna)),
                 .v20_vec(vk, nrow(rna)), .v20_vec(gamma_scale),
                 as.double(match(mode, c("paired", "independent", "known_cov")) - 1L),
                 as.double(match(missing, c("complete", "limit", "dpc")) - 1L),
                 limit, .v20_opt(dpc), .v20_opt(state),
                 .v20_opt(dpc_cov), dpc_group, .v20_vec(cal_df))
    .v20_table(out, paste("beta_R beta_P var_R var_P cov_RP kappa se_scale p_scale q_scale",
                          "gamma_star n_nondetect n_structural"))
}

quickmaffs_causal_sens_bounds <- function(theta, rss_raw, contrast_info, df_residual, df_prior = 0,
                                          s2_prior = 0, a = 0, b = 0, mu_scale = 0,
                                          gamma_scale = 0, q = 1, alpha = .05) {
    args <- list(theta, rss_raw, contrast_info, df_residual, df_prior, s2_prior, a, b,
                 mu_scale, gamma_scale, q, alpha)
    scenarios <- do.call(cbind, lapply(args, .v20_vec, n = max(lengths(args))))
    ans <- .Call(C_r_causal_sens_bounds, .v20_m(scenarios))
    for (key in c("p", "gamma_star", "conf_star")) {
        bracket <- paste0(key, "_bracket")
        ans[[bracket]] <- matrix(ans[[bracket]], ncol = 2L, byrow = TRUE)
        ans[[key]] <- rowMeans(ans[[bracket]])
    }
    ans
}

quickmaffs_causal_sens_coupled <- function(theta, rss_raw, contrast_info, df_residual, df_prior = 0,
                                           s2_prior = 0, a = 0, b = 0, mu_scale = 0,
                                           gamma_scale = 0, q = 1, alpha = .05,
                                           pi_z = 0, r_y_max = NULL, winsor_lo = 0,
                                           winsor_hi = 0, g_total = NULL, panel = FALSE) {
    args <- list(theta, rss_raw, contrast_info, df_residual, df_prior, s2_prior, a, b,
                 mu_scale, gamma_scale, q, alpha)
    n <- max(lengths(args))
    scenarios <- do.call(cbind, lapply(args, .v20_vec, n = n))
    if (is.null(r_y_max)) r_y_max <- 0
    if (is.null(g_total)) g_total <- 0
    cfg <- as.double(c(pi_z, r_y_max, winsor_lo, winsor_hi, g_total, as.integer(isTRUE(panel))))
    ans <- .Call(C_r_causal_sens_coupled, .v20_m(scenarios), cfg)
    for (key in c("p", "gamma_star", "conf_star")) {
        bracket <- paste0(key, "_bracket")
        ans[[bracket]] <- matrix(ans[[bracket]], ncol = 2L, byrow = TRUE)
        ans[[key]] <- rowMeans(ans[[bracket]])
    }
    ans$p_coupled_hi <- ans$p_bracket[, 2L]
    ans
}

# Return the complete native JSON fingerprint without requiring a JSON package.
quickmaffs_proof_preflight <- function(Y, X, contrast, units = NULL, family = c("auto", "counts", "log"),
                                       selection = c("unknown", "none", "reused", "holdout"),
                                       assignment = c("observational", "random"), seed = 1, exposure = NULL) {
    .Call(C_r_proof_preflight, .v20_m(Y), .v20_m(X), .v20_vec(contrast),
          if (!is.null(units)) .v20_ids(units),
          as.double(match(match.arg(family), c("auto", "counts", "log")) - 1L),
          as.double(match(match.arg(selection), c("unknown", "none", "reused", "holdout")) - 1L),
          as.double(match(match.arg(assignment), c("observational", "random")) - 1L), .v20_vec(seed),
          if (!is.null(exposure)) .v20_vec(exposure))
}
