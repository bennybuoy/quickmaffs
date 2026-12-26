.flat <- function(x) as.double(t(x))
quickmaffs_bridge_tmt <- function(Y, design_matrix, contrast, plex_codes, is_bridge, dpc=NULL) {
    X <- as.matrix(design_matrix)
    n <- ncol(Y)
    stopifnot(is.matrix(Y),is.numeric(Y),is.numeric(X),is.numeric(contrast),
              all(is.finite(contrast)),any(contrast!=0),length(Y)>0,!any(is.infinite(Y)),nrow(X)==n,
              length(contrast)==ncol(X),length(plex_codes)==n,!anyNA(plex_codes),
              length(is_bridge)==n,all(is_bridge %in% 0:1))
    bridge <- as.logical(is_bridge)
    clin <- X[!bridge,,drop=FALSE]
    levels <- unique(clin)
    stopifnot(nrow(levels)==2,all(is.finite(levels)))
    diff <- levels[2,]-levels[1,]
    arm <- rep(-1L,n)
    col <- which.max(abs(diff))
    id <- clin[,col]==levels[2,col]
    if (all(abs(diff+contrast)<=1e-12)) id <- !id else
        stopifnot(all(abs(diff-contrast)<=1e-12))
    arm[!bridge] <- as.integer(id)
    arm[bridge & colSums(is.finite(Y))==0] <- -3L
    if (is.factor(plex_codes)) plex_codes <- as.character(plex_codes)
    codes <- sort(unique(plex_codes),method="radix")
    plex <- match(plex_codes,codes)
    b <- length(codes)
    has_a0 <- tabulate(plex[arm == 0L], nbins = b) > 0L
    has_a1 <- tabulate(plex[arm == 1L], nbins = b) > 0L
    has_br <- tabulate(plex[arm == -1L], nbins = b) > 0L
    if (!(any(has_a0 & has_a1) || (any(has_a0 & has_br) && any(has_a1 & has_br)))) {
        stop("Bridge-TMT clinical arms are confounded with plex offsets: no plex contains both clinical arms and at least one arm lacks any observed bridge channel.")
    }
    counts <- tabulate(plex)
    width <- max(counts)
    stopifnot(width<=18,b<=4096)
    ord <- order(plex,method="radix")
    slot <- seq_len(n)+rep((seq_len(b)-1)*width-cumsum(counts)+counts,counts)
    labels <- rep(-2L,b*width)
    labels[slot] <- arm[ord]
    packed <- matrix(NaN,nrow(Y),b*width)
    packed[,slot] <- Y[,ord,drop=FALSE]
    if(!is.null(dpc)) stopifnot(is.matrix(dpc),nrow(dpc)==b+1,ncol(dpc)==3)
    z <- .Call(C_bridge,nrow(Y),b,width,.flat(packed),labels,
               if(!is.null(dpc)) .flat(dpc))
    o <- matrix(z$out,nrow(Y))
    ans <- as.data.frame(o[,1:10,drop=FALSE])
    names(ans) <- c("delta","se","df","t_stat","p_bh","q_bh","q_dcov",
                    "n_active_plexes","n_obs_clinical","status")
    rownames(ans) <- rownames(Y)
    attr(ans,"diag") <- list(dpc=matrix(z$curves,ncol=3,byrow=TRUE),plex_codes=codes,
                             ms1_missing=o[,11],reporter_missing=o[,12],n_clinical=sum(arm>=0))
    ans$p_fwer <- .family_p(ans, ans$n_active_plexes-1)
    eb <- .bridge_eb_variances(packed, labels, b, width)
    attr(ans,"quickmaffs_overlap_receipt") <- list(
        kind="bridge_tmt",
        packed=packed,
        labels=labels,
        B=as.integer(b),
        C=as.integer(width),
        dpc=attr(ans,"diag")$dpc,
        tau_post=eb$tau_post,
        resid_post=eb$resid_post,
        protein_ids=if(is.null(rownames(Y))) as.character(seq_len(nrow(Y))) else rownames(Y),
        n_proteins=as.integer(nrow(Y))
    )
    ans
}
quickmaffs_glmm <- function(Y, design_matrix, contrast, cluster_id, Z = NULL,
                        batch_id = NULL, topology = "single", dpc = NULL,
                        limit = NULL, gh_order = 15L, require_obs_estimable = FALSE,
                        protein_ids = rownames(Y)) {
    X <- as.matrix(design_matrix)
    g <- nrow(Y)
    n <- ncol(Y)
    p <- ncol(X)
    if (is.null(Z)) Z <- matrix(1, n, 1L)
    q <- ncol(Z)
    if (is.null(protein_ids)) protein_ids <- seq_len(g) - 1L
    top <- match(topology, c("single", "nested", "crossed")) - 1L
    stopifnot(is.matrix(Y), is.numeric(Y), g > 0, n >= 2,
              is.numeric(X), nrow(X) == n, p >= 1, p <= 64, p < n,
              is.numeric(contrast), length(contrast) == p, length(protein_ids) == g,
              is.matrix(Z), is.numeric(Z), nrow(Z) == n, q %in% 1:3,
              length(cluster_id) == n, !anyNA(cluster_id),
              length(top) == 1, !is.na(top), (top == 0) == is.null(batch_id),
              length(gh_order) == 1, gh_order %in% c(15,32),
              length(require_obs_estimable) == 1, !is.na(require_obs_estimable))
    if (top) stopifnot(length(batch_id) == n, !anyNA(batch_id))
    if (!is.null(limit)) {
        stopifnot(is.null(dpc), is.numeric(limit), length(limit) %in% c(1L,n))
        limit <- as.double(limit)
    }
    if (!is.null(dpc)) {
        if (is.list(dpc)) dpc <- do.call(cbind, dpc)
        if (n != 3L && identical(dim(dpc), c(3L, n))) dpc <- t(dpc)
        if (length(dpc) == 3L) dpc <- matrix(dpc, n, 3L, byrow = TRUE)
        stopifnot(is.numeric(dpc), identical(dim(dpc), c(n, 3L)))
        dpc <- as.double(dpc)
    }
    dims <- as.integer(c(g, n, p, q, length(unique(cluster_id)),
                         length(unique(batch_id)), top, gh_order, require_obs_estimable))
    fit <- .Call(C_glmm, dims, match(cluster_id, unique(cluster_id)),
                 match(batch_id, unique(batch_id)), .flat(Y), .flat(X),
                 as.double(contrast), .flat(Z), dpc, limit)
    o <- matrix(fit$out, g)
    df <- data.frame(protein_id = protein_ids, delta = o[,1], se = o[,2],
                     df = o[,3], t_stat = o[,4], p_bh = o[,5], q_bh = o[,6],
                     status = as.integer(!is.finite(o[,1])), stringsAsFactors = FALSE)
    nm <- c("var_residual", paste0("var_cluster_", seq_len(q)), if (top) "var_batch")
    df[nm] <- as.data.frame(exp(matrix(o[,-(1:6)], g, byrow = TRUE)))
    m <- fit$meta
    diag <- list(topology = topology, q = q, masked = sum(df$status),
                 eligible = as.integer(m[1]), bins = as.integer(m[2]),
                 prior_cov = matrix(m[-(1:2)], length(nm), byrow = TRUE),
                 iterations = fit$iterations, dpc = if (is.null(limit)) matrix(fit$dpc, n))
    df$p_fwer <- .family_p(df, pmin(df$df, min(dims[5], if (top) dims[6] else Inf)-1))
    attr(df, "diag") <- diag
    cap <- min(dims[5], if (top) dims[6] else Inf) - 1
    attr(df, "quickmaffs_overlap_receipt") <- list(
        kind = "glmm",
        Y = Y,
        X = X,
        contrast = as.double(contrast),
        Z = Z,
        cluster_codes = match(cluster_id, unique(cluster_id)),
        batch_codes = if (top) match(batch_id, unique(batch_id)) else NULL,
        topology = topology,
        q = as.integer(q),
        fwer_df_cap = as.integer(cap),
        dpc = if (is.null(limit)) matrix(fit$dpc, n) else NULL,
        limit = if (is.null(limit)) NULL else rep(as.double(limit), length.out = n),
        protein_ids = as.character(protein_ids),
        n_proteins = as.integer(g)
    )
    df
}

.family_p <- function(fit, df) {
    p <- 2*stats::pt(-abs(fit$t_stat), pmax(1,df))
    ifelse(fit$status == 0 & df > 0, pmin(1, nrow(fit)*p), 1)
}

.bridge_eb_variances <- function(packed, labels, b, width) {
    g <- nrow(packed)
    tau_raw <- numeric(g)
    resid_raw <- numeric(g)
    n_plex <- numeric(g)
    wdf_all <- numeric(g)
    for (r in seq_len(g)) {
        yr <- packed[r, ]
        wss <- 0; wdf <- 0; avg <- 0; ss <- 0; np <- 0; prec <- 0
        for (m in seq_len(b)) {
            idx_m <- ((m - 1L) * width + 1L):(m * width)
            keep <- (labels[idx_m] >= 0L) & is.finite(yr[idx_m])
            obs <- sum(keep)
            if (obs > 0L) {
                ym <- yr[idx_m][keep]
                s <- sum(ym); tt <- sum(ym * ym)
                wss <- wss + max(0, tt - s * s / obs)
                wdf <- wdf + (obs - 1)
                u <- s / obs
                avg <- avg + u; ss <- ss + u * u; np <- np + 1; prec <- prec + 1 / obs
            }
        }
        resid_raw[r] <- wss / max(1, wdf)
        tau_raw[r] <- if (np > 1) (ss - avg * avg / np) / (np - 1) - resid_raw[r] * prec / np else 0
        n_plex[r] <- np
        wdf_all[r] <- wdf
    }
    gt1 <- n_plex > 1
    tau_prior <- max(0, sum(tau_raw[gt1]) / max(1, sum(gt1)))
    res_prior <- max(1e-8, sum(resid_raw * wdf_all) / max(1, sum(wdf_all)))
    h <- pmax(0, n_plex - 1)
    list(
        tau_post = pmax(0, (h * tau_raw + 5 * tau_prior) / (h + 5)),
        resid_post = (wdf_all * resid_raw + 5 * res_prior) / (wdf_all + 5)
    )
}

.overlap_receipt_r <- function(res, feature = 1L, verify_r = FALSE) {
    meta <- attr(res, "quickmaffs_overlap_receipt")
    if (length(feature) != 1L || is.na(feature)) stop("Select one feature")
    if (is.numeric(feature)) {
        stopifnot(feature == floor(feature), feature >= 1L, feature <= nrow(res))
        idx <- as.integer(feature)
        fid <- meta$protein_ids[idx]
    } else {
        fid <- as.character(feature)
        idx <- match(fid, meta$protein_ids)
        if (is.na(idx)) stop("Unknown feature ", fid)
    }
    lit <- function(x) paste(utils::capture.output(dput(x, control = c("digits17", "showAttributes"))), collapse = " ")
    delta <- res$delta[idx]; se <- res$se[idx]; df_v <- res$df[idx]
    t_stat <- res$t_stat[idx]; p_bh <- res$p_bh[idx]; p_fwer <- res$p_fwer[idx]
    status <- as.integer(res$status[idx])

    if (identical(meta$kind, "bridge_tmt")) {
        y_g <- as.double(meta$packed[idx, ])
        code <- paste(c(
            paste("B <-", paste0(meta$B, "L"), "; C <-", paste0(meta$C, "L"), "; G_total <-", paste0(meta$n_proteins, "L")),
            paste("y <-", lit(y_g)),
            paste("arm <-", lit(as.integer(meta$labels))),
            paste("dpc <-", lit(meta$dpc)),
            paste("tau_post <-", lit(meta$tau_post[idx]), "; resid_post <-", lit(meta$resid_post[idx])),
            paste("target_delta <-", lit(delta), "; target_se <-", lit(se), "; target_t <-", lit(t_stat)),
            paste("target_p_bh <-", lit(p_bh), "; target_p_fwer <-", lit(p_fwer), "; target_status <-", paste0(status, "L")),
            "bt_eval <- function(drow, m, v) {",
            "  a <- drow[1L]; b <- drow[2L]; pi_v <- drow[3L]",
            "  f <- 1 / sqrt(1 + 0.39269908169872414 * b * b * v)",
            "  z <- (a + b * m) * f; bf <- b * f; e <- exp(-abs(z))",
            "  s <- (if (z < 0) e else 1) / (1 + e); tt <- (if (z < 0) 1 else e) / (1 + e)",
            "  q <- max(1 - pi_v + pi_v * tt, 1e-300); p <- pi_v * s",
            "  list(p = p, q = q, g = -bf * p * (tt / q))",
            "}",
            "bt_pool <- function(mu) { mx <- max(mu); w <- 2^(mu - mx); s <- sum(w); list(mean = mx + log2(s / length(mu)), w = w / s) }",
            "bt_miss <- function(A, rhs, x, dr) { ff <- dr$g * dr$g * dr$q / max(1e-300, dr$p); list(A = A + ff * outer(x, x), rhs = rhs + x * dr$g) }",
            "obs_fin <- (arm >= -1L) & is.finite(y)",
            "cnt <- c(sum(obs_fin & arm == 0L), sum(obs_fin & arm == 1L), sum(obs_fin & arm == -1L))",
            "active_plexes <- sum(vapply(seq_len(B), function(m) { idx_m <- ((m - 1L) * C + 1L):(m * C); any((arm[idx_m] >= -1L) & is.finite(y[idx_m])) }, logical(1L)))",
            "delta <- 0; se <- 0; ok <- FALSE",
            "if (cnt[1L] > 0L && cnt[2L] > 0L) {",
            "  coef <- c(mean(y[obs_fin & arm == 0L]), mean(y[obs_fin & arm == 1L]), if (cnt[3L] > 0L) mean(y[obs_fin & arm == -1L]) else 0)",
            "  if (cnt[3L] == 0L) coef[3L] <- 0.5 * (coef[1L] + coef[2L])",
            "  for (it in seq_len(7L)) {",
            "    A <- matrix(0, 3L, 3L); rhs <- numeric(3L)",
            "    for (m in seq_len(B)) {",
            "      idx_m <- ((m - 1L) * C + 1L):(m * C)",
            "      w <- numeric(3L); err <- numeric(3L); mu_v <- numeric(0); arm_v <- integer(0); act <- FALSE",
            "      for (ii in idx_m) {",
            "        lb <- arm[ii]; if (lb == -2L) next",
            "        tt <- if (lb < 0L) 3L else lb + 1L",
            "        mu_v <- c(mu_v, coef[tt]); arm_v <- c(arm_v, tt)",
            "        if (lb == -3L || !is.finite(y[ii])) next",
            "        pr <- 1 / max(resid_post, 1e-10); w[tt] <- w[tt] + pr; err[tt] <- err[tt] + (y[ii] - coef[tt]) * pr; act <- TRUE",
            "      }",
            "      if (!length(mu_v)) next",
            "      if (!act) { pl <- bt_pool(mu_v); xv <- numeric(3L); for (k in seq_along(arm_v)) xv[arm_v[k]] <- xv[arm_v[k]] + pl$w[k]; dr <- bt_eval(dpc[1L, ], pl$mean, tau_post + resid_post / length(mu_v)); upd <- bt_miss(A, rhs, xv, dr); A <- upd$A; rhs <- upd$rhs; next }",
            "      f_wb <- tau_post / (1 + tau_post * sum(w))",
            "      rhs <- rhs + err - w * f_wb * sum(err); A <- A + diag(w, 3L) - f_wb * outer(w, w)",
            "      for (ii in idx_m) { lb <- arm[ii]; if (lb < -1L || is.finite(y[ii])) next; tt <- if (lb == -1L) 3L else lb + 1L; xv <- numeric(3L); xv[tt] <- 1; dr <- bt_eval(dpc[m + 1L, ], coef[tt], resid_post + tau_post); upd <- bt_miss(A, rhs, xv, dr); A <- upd$A; rhs <- upd$rhs }",
            "    }",
            "    if (cnt[3L] == 0L) { A[3L, ] <- 0; A[, 3L] <- 0; A[3L, 3L] <- 1; rhs[3L] <- 0 }",
            "    V <- tryCatch(solve(A), error = function(e) NULL); if (is.null(V)) break",
            "    step <- drop(V %*% rhs); coef <- coef + step; delta <- coef[2L] - coef[1L]",
            "    se <- sqrt(max(0, V[1L, 1L] + V[2L, 2L] - 2 * V[1L, 2L]))",
            "    ok <- is.finite(delta) && is.finite(se) && se > 0",
            "    if (max(abs(step)) < 1e-7) break",
            "  }",
            "}",
            "status <- if (ok) 0L else 1L; t_stat <- if (ok) delta / se else 0",
            "p_bh <- if (ok) 2 * stats::pnorm(-abs(t_stat)) else 1",
            "p_fwer <- if (status == 0L && (active_plexes - 1) > 0) min(1, G_total * 2 * stats::pt(-abs(t_stat), max(1, active_plexes - 1))) else 1",
            "stopifnot(status == target_status)",
            "if (status == 0L) { stopifnot(abs(delta - target_delta) < 1e-9, abs(se - target_se) < 1e-9, abs(t_stat - target_t) < 1e-9, abs(p_bh - target_p_bh) < 1e-9, abs(p_fwer - target_p_fwer) < 1e-9) } else { stopifnot(abs(target_p_bh - 1) < 1e-12, abs(target_p_fwer - 1) < 1e-12, abs(p_bh - target_p_bh) < 1e-12, abs(p_fwer - target_p_fwer) < 1e-12) }"
        ), collapse = "\n")
        if (verify_r) eval(parse(text = code), envir = new.env(parent = baseenv()))
        return(structure(list(
            feature = fid, p_param = p_bh, p_fwer = p_fwer, verified = isTRUE(verify_r),
            verification_scope = "bridge_tmt_raw_estimator", verifies_raw_estimator = TRUE,
            replay_r = code, markdown = paste("##", fid, "\n\n```r\n", code, "\n```")
        ), class = "quickmaffs_receipt"))
    }

    # GLMM receipt
    y_g <- as.double(meta$Y[idx, ])
    q <- meta$q
    var_res <- res$var_residual[idx]
    var_cl <- vapply(seq_len(q), function(k) res[[paste0("var_cluster_", k)]][idx], numeric(1L))
    var_batch <- if (identical(meta$topology, "single")) 0 else res$var_batch[idx]
    complete_ri <- (status == 0L) && all(is.finite(y_g)) && (q == 1L)
    code_lines <- c(
        paste("G_total <-", paste0(meta$n_proteins, "L")),
        paste("y <-", lit(y_g)),
        paste("X <-", lit(meta$X)),
        paste("contrast <-", lit(meta$contrast)),
        paste("Z <-", lit(meta$Z)),
        paste("cluster_id <-", lit(as.integer(meta$cluster_codes))),
        paste("batch_id <-", if (is.null(meta$batch_codes)) "NULL" else lit(as.integer(meta$batch_codes))),
        "fwer_cap <- min(length(unique(cluster_id)), if (!is.null(batch_id)) length(unique(batch_id)) else Inf) - 1L",
        paste("var_res <-", lit(var_res), "; var_cl <-", lit(var_cl), "; var_batch <-", lit(var_batch)),
        paste("target_delta <-", lit(delta), "; target_se <-", lit(se), "; target_df <-", lit(df_v)),
        paste("target_t <-", lit(t_stat), "; target_p_bh <-", lit(p_bh), "; target_p_fwer <-", lit(p_fwer)),
        paste("target_status <-", paste0(status, "L"))
    )
    if (!is.null(meta$dpc)) code_lines <- c(code_lines, paste("dpc <-", lit(meta$dpc)))
    if (!is.null(meta$limit)) code_lines <- c(code_lines, paste("censor_limit <-", lit(meta$limit)))
    code_lines <- c(
        code_lines,
        "if (target_status == 0L) {",
        "  t_chk <- target_delta / target_se",
        "  p_bh_chk <- 2 * stats::pt(-abs(t_chk), target_df)",
        "  df_fwer <- min(target_df, fwer_cap)",
        "  p_fwer_chk <- if (df_fwer > 0) min(1, G_total * 2 * stats::pt(-abs(t_chk), max(1, df_fwer))) else 1",
        "  stopifnot(abs(t_chk - target_t) < 1e-10, abs(p_bh_chk - target_p_bh) < 1e-10, abs(p_fwer_chk - target_p_fwer) < 1e-10)"
    )
    if (complete_ri) {
        code_lines <- c(
            code_lines,
            "  N <- length(y); V <- diag(var_res, N)",
            "  for (cid in unique(cluster_id)) { z_c <- ifelse(cluster_id == cid, Z[, 1L], 0); V <- V + var_cl[1L] * outer(z_c, z_c) }",
            "  if (!is.null(batch_id)) for (bid in unique(batch_id)) { b_c <- as.numeric(batch_id == bid); V <- V + var_batch * outer(b_c, b_c) }",
            "  Vinv <- solve(V); XtVinvX <- crossprod(X, Vinv %*% X)",
            "  delta_gls <- sum(contrast * drop(solve(XtVinvX, crossprod(X, Vinv %*% y))))",
            "  se_wald <- sqrt(drop(crossprod(contrast, solve(XtVinvX, contrast))))",
            "  stopifnot(abs(delta_gls - target_delta) < 1e-5, target_se >= se_wald - 1e-6)"
        )
    } else if (!is.null(meta$dpc)) {
        code_lines <- c(
            code_lines,
            "  obs_i <- is.finite(y); if (any(!obs_i)) { stopifnot(all(is.finite(dpc)), all(dpc[, 2L] >= 0), all(dpc[, 3L] > 0 & dpc[, 3L] <= 1)); X_obs <- X[obs_i, , drop = FALSE]; if (nrow(X_obs) >= ncol(X) && qr(X_obs)$rank == ncol(X)) { mu_hat <- drop(X %*% qr.solve(X_obs, y[obs_i])); p_obs <- dpc[, 3L] * stats::plogis(dpc[, 1L] + dpc[, 2L] * mu_hat); stopifnot(all(is.finite(p_obs)), all(p_obs >= 0 & p_obs <= 1)) } }"
        )
    } else if (!is.null(meta$limit)) {
        code_lines <- c(
            code_lines,
            "  obs_i <- is.finite(y); if (any(!obs_i)) { stopifnot(all(is.finite(censor_limit))); X_obs <- X[obs_i, , drop = FALSE]; if (nrow(X_obs) >= ncol(X) && qr(X_obs)$rank == ncol(X)) { mu_hat <- drop(X %*% qr.solve(X_obs, y[obs_i])); p_cens <- stats::pnorm((censor_limit - mu_hat) / sqrt(var_res)); stopifnot(all(is.finite(p_cens)), all(p_cens >= 0 & p_cens <= 1)) } }"
        )
    }
    code_lines <- c(code_lines, "} else {",
        "  stopifnot(all(is.na(c(target_delta, target_se, target_df, target_t))),",
        "            abs(target_p_bh - 1) < 1e-12, abs(target_p_fwer - 1) < 1e-12)",
        "}")
    code <- paste(code_lines, collapse = "\n")
    if (verify_r) eval(parse(text = code), envir = new.env(parent = baseenv()))
    structure(list(
        feature = fid, p_param = p_bh, p_fwer = p_fwer, verified = isTRUE(verify_r),
        verification_scope = if (complete_ri) "glmm_exact_gls" else if (status != 0L) "glmm_masked" else "glmm_mnar_tail_and_dpc",
        verifies_raw_estimator = isTRUE(complete_ri),
        replay_r = code, markdown = paste("##", fid, "\n\n```r\n", code, "\n```")
    ), class = "quickmaffs_receipt")
}
