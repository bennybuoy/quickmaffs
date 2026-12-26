.qm_formula_str <- function(formula) {
  if (inherits(formula, "formula")) {
    return(paste(trimws(deparse(formula, width.cutoff = 500L)), collapse = " "))
  }
  if (is.character(formula) && length(formula) == 1L && nzchar(trimws(formula))) {
    return(trimws(formula))
  }
  stop("`formula` must be an R formula (e.g. `~ condition + batch`) or a single character string.", call. = FALSE)
}

.qm_align_sample_vec <- function(vec, sample_ids, arg_name) {
  if (is.null(vec)) {
    return(NULL)
  }
  if (length(vec) != length(sample_ids)) {
    stop(
      sprintf("`%s` length (%d) must match number of samples (%d).", arg_name, length(vec), length(sample_ids)),
      call. = FALSE
    )
  }
  vn <- names(vec)
  if (!is.null(vn)) {
    if (anyDuplicated(vn) > 0L) {
      stop(sprintf("`%s` contains duplicate sample names.", arg_name), call. = FALSE)
    }
    if (!setequal(vn, sample_ids)) {
      missing_s <- setdiff(sample_ids, vn)
      extra_s <- setdiff(vn, sample_ids)
      stop(
        sprintf(
          "Sample names on `%s` do not match counts sample IDs (missing: %s; extra: %s).",
          arg_name,
          paste(utils::head(missing_s, 5L), collapse = ", "),
          paste(utils::head(extra_s, 5L), collapse = ", ")
        ),
        call. = FALSE
      )
    }
    vec <- vec[sample_ids]
  }
  vec
}

.qm_align_feature_sample_mat <- function(mat, feature_ids, sample_ids, arg_name) {
  if (inherits(mat, "Matrix")) {
    mat <- as.matrix(mat)
  } else if (is.data.frame(mat)) {
    rn <- rownames(mat)
    cn <- colnames(mat)
    mat <- as.matrix(mat)
    if (!is.null(rn)) rownames(mat) <- rn
    if (!is.null(cn)) colnames(mat) <- cn
  }
  if (!is.matrix(mat)) {
    stop(sprintf("`%s` must be a 2-D matrix (features x samples).", arg_name), call. = FALSE)
  }
  if (!identical(dim(mat), c(length(feature_ids), length(sample_ids)))) {
    stop(
      sprintf(
        "`%s` dimensions (%d x %d) must match counts (%d x %d).",
        arg_name, nrow(mat), ncol(mat), length(feature_ids), length(sample_ids)
      ),
      call. = FALSE
    )
  }
  cn <- colnames(mat)
  if (!is.null(cn)) {
    if (anyDuplicated(cn) > 0L) {
      stop(sprintf("`%s` contains duplicate column (sample) names.", arg_name), call. = FALSE)
    }
    if (!setequal(cn, sample_ids)) {
      missing_s <- setdiff(sample_ids, cn)
      extra_s <- setdiff(cn, sample_ids)
      stop(
        sprintf(
          "Column (sample) names in `%s` do not match counts (missing: %s; extra: %s).",
          arg_name,
          paste(utils::head(missing_s, 5L), collapse = ", "),
          paste(utils::head(extra_s, 5L), collapse = ", ")
        ),
        call. = FALSE
      )
    }
    mat <- mat[, sample_ids, drop = FALSE]
  }
  rn <- rownames(mat)
  if (!is.null(rn)) {
    if (anyDuplicated(rn) > 0L) {
      stop(sprintf("`%s` contains duplicate row (feature) names.", arg_name), call. = FALSE)
    }
    if (!setequal(rn, feature_ids)) {
      missing_f <- setdiff(feature_ids, rn)
      extra_f <- setdiff(rn, feature_ids)
      stop(
        sprintf(
          "Row (feature) names in `%s` do not match counts (missing: %s; extra: %s).",
          arg_name,
          paste(utils::head(missing_f, 5L), collapse = ", "),
          paste(utils::head(extra_f, 5L), collapse = ", ")
        ),
        call. = FALSE
      )
    }
    mat <- mat[feature_ids, , drop = FALSE]
  }
  mat
}

.qm_align_matrix_and_meta <- function(mat, meta, name_mat = "counts", name_meta = "col_data") {
  if (inherits(mat, "Matrix")) {
    mat <- as.matrix(mat)
  } else if (is.data.frame(mat)) {
    rn <- rownames(mat)
    cn <- colnames(mat)
    mat <- as.matrix(mat)
    if (!is.null(rn)) rownames(mat) <- rn
    if (!is.null(cn)) colnames(mat) <- cn
  }
  if (!is.matrix(mat)) {
    stop(sprintf("`%s` must be a 2-D matrix (features x samples).", name_mat), call. = FALSE)
  }
  meta <- as.data.frame(meta, stringsAsFactors = FALSE)
  n_samp <- ncol(mat)
  if (nrow(meta) != n_samp) {
    stop(
      sprintf("Number of rows in `%s` (%d) must match columns in `%s` (%d).", name_meta, nrow(meta), name_mat, n_samp),
      call. = FALSE
    )
  }

  cn <- colnames(mat)
  rn <- rownames(meta)
  if (!is.null(cn) && !is.null(rn)) {
    if (anyDuplicated(cn) > 0L) {
      stop(sprintf("`%s` contains duplicate column (sample) names.", name_mat), call. = FALSE)
    }
    if (anyDuplicated(rn) > 0L) {
      stop(sprintf("`%s` contains duplicate row (sample) names.", name_meta), call. = FALSE)
    }
    if (setequal(cn, rn)) {
      meta <- meta[cn, , drop = FALSE]
    } else {
      is_default_rn <- identical(rn, as.character(seq_len(n_samp)))
      disjoint <- length(intersect(cn, rn)) == 0L
      if (!(is_default_rn && disjoint)) {
        missing_in_meta <- setdiff(cn, rn)
        extra_in_meta <- setdiff(rn, cn)
        stop(
          sprintf(
            "Sample IDs in colnames(%s) do not match rownames(%s) (missing: %s; extra: %s).",
            name_mat,
            name_meta,
            paste(utils::head(missing_in_meta, 5L), collapse = ", "),
            paste(utils::head(extra_in_meta, 5L), collapse = ", ")
          ),
          call. = FALSE
        )
      }
    }
  }

  feature_ids <- rownames(mat)
  if (is.null(feature_ids)) {
    feature_ids <- paste0("feature_", seq_len(nrow(mat)))
  }
  sample_ids <- colnames(mat)
  if (is.null(sample_ids)) {
    sample_ids <- if (!is.null(rownames(meta))) rownames(meta) else paste0("sample_", seq_len(n_samp))
  }
  list(mat = mat, meta = meta, feature_ids = feature_ids, sample_ids = sample_ids)
}

.qm_extract_bioc_counts <- function(obj, col_data = NULL, formula = NULL, assay = "counts") {
  if (methods::is(obj, "SummarizedExperiment")) {
    if (!requireNamespace("SummarizedExperiment", quietly = TRUE)) {
      stop("Package `SummarizedExperiment` is required to read SummarizedExperiment/DESeqDataSet objects.", call. = FALSE)
    }
    anames <- SummarizedExperiment::assayNames(obj)
    if (!is.null(assay) && assay %in% anames) {
      mat <- SummarizedExperiment::assay(obj, assay)
    } else if (length(SummarizedExperiment::assays(obj)) == 1L && (is.null(anames) || !nzchar(anames[[1L]]))) {
      mat <- SummarizedExperiment::assay(obj, 1L)
    } else {
      stop(
        sprintf("Assay '%s' not found in object (available assays: %s).", assay, paste(anames, collapse = ", ")),
        call. = FALSE
      )
    }
    if (is.null(col_data)) {
      col_data <- as.data.frame(SummarizedExperiment::colData(obj), stringsAsFactors = FALSE)
    }
    if (is.null(formula) && methods::is(obj, "DESeqDataSet") && requireNamespace("DESeq2", quietly = TRUE)) {
      formula <- DESeq2::design(obj)
    }
    return(list(counts = mat, col_data = col_data, formula = formula))
  }

  if (inherits(obj, "DGEList")) {
    mat <- obj$counts
    if (is.null(col_data)) {
      col_data <- as.data.frame(obj$samples, stringsAsFactors = FALSE)
    }
    return(list(counts = mat, col_data = col_data, formula = formula))
  }

  list(counts = obj, col_data = col_data, formula = formula)
}

print.quickmaffs_result <- function(x, n = 10L, ...) {
  meta <- attr(x, "quickmaffs_native")
  kind <- if (!is.null(meta) && !is.null(meta$kind)) meta$kind else "result"
  cat(sprintf("<QuickMAFFS %s result: %d rows x %d cols>\n", kind, nrow(x), ncol(x)))
  print.data.frame(utils::head(x, n = n), ...)
  if (nrow(x) > n) {
    cat(sprintf("... (%d more rows; use as.data.frame() or standard indexing)\n", nrow(x) - n))
  }
  invisible(x)
}

print.quickmaffs_receipt <- function(x, ...) {
  cat(x$markdown, "\n", sep = "")
  invisible(x)
}

.codes <- function(x) {
    stopifnot(!anyNA(x))
    match(x, sort(unique(x),method="radix"))-1L
}
.resolve <- function(x, a) {
    if (is.character(x) && length(x)==1L) {
        if (!x %in% names(a$meta)) stop("Unknown metadata column ", x)
        return(a$meta[[x]])
    }
    .qm_align_sample_vec(x, a$sample_ids, "sample vector")
}
.qm_has_bar <- function(expr) {
    if (is.null(expr) || is.atomic(expr) || is.name(expr)) return(FALSE)
    if (is.call(expr) && identical(expr[[1L]], as.name("|"))) return(TRUE)
    any(vapply(as.list(expr), .qm_has_bar, logical(1L)))
}
.qm_is_rand_intercept <- function(expr) {
    if (is.call(expr) && identical(expr[[1L]], as.name("(")) && length(expr) == 2L) {
        inner <- expr[[2L]]
        if (is.call(inner) && identical(inner[[1L]], as.name("|")) && length(inner) == 3L &&
            is.numeric(inner[[2L]]) && length(inner[[2L]]) == 1L && inner[[2L]] == 1 &&
            is.name(inner[[3L]])) {
            return(as.character(inner[[3L]]))
        }
    }
    NULL
}
.qm_strip_rand_intercept <- function(expr) {
    found <- character(0L)
    walk <- function(node) {
        col <- .qm_is_rand_intercept(node)
        if (!is.null(col)) {
            found <<- c(found, col)
            return(NULL)
        }
        if (is.call(node) && identical(node[[1L]], as.name("+")) && length(node) == 3L) {
            lhs <- walk(node[[2L]])
            rhs <- walk(node[[3L]])
            if (is.null(lhs)) return(rhs)
            if (is.null(rhs)) return(lhs)
            return(call("+", lhs, rhs))
        }
        if (is.call(node) && identical(node[[1L]], as.name("-")) && length(node) == 3L) {
            lhs <- walk(node[[2L]])
            if (.qm_has_bar(node[[3L]])) stop("Only one random intercept is supported here")
            if (is.null(lhs)) return(call("-", node[[3L]]))
            return(call("-", lhs, node[[3L]]))
        }
        if (.qm_has_bar(node)) stop("Only one random intercept is supported here")
        node
    }
    rhs_clean <- walk(expr)
    if (length(found) > 1L) stop("Only one random intercept is supported here")
    if (is.null(rhs_clean)) rhs_clean <- 1
    list(rhs = rhs_clean, cluster = if (length(found) == 1L) found[1L] else NULL)
}
.design <- function(a, formula, cluster=NULL) {
    f_str <- .qm_formula_str(formula)
    if (!startsWith(f_str,"~")) f_str <- paste("~",f_str)
    f_parsed <- stats::as.formula(f_str)
    rhs_expr <- f_parsed[[length(f_parsed)]]
    stripped <- .qm_strip_rand_intercept(rhs_expr)
    if (!is.null(stripped$cluster)) {
        if (!is.null(cluster)) stop("Supply clustering only once")
        cluster <- stripped$cluster
    }
    f <- stats::as.formula(call("~", stripped$rhs), env = environment(f_parsed))
    meta <- a$meta
    for (j in names(meta)) if (is.character(meta[[j]])) meta[[j]] <- factor(meta[[j]])
    x <- stats::model.matrix(f, meta)
    if (nrow(x)!=ncol(a$mat) || any(!is.finite(x)) || qr(x)$rank<ncol(x))
        stop("Incomplete or rank-deficient design")
    cl <- if(is.null(cluster)) seq_len(nrow(x)) else .resolve(cluster,a)
    list(x=x, id=.codes(cl), meta=meta, f=f)
}
.contrast <- function(d, spec) {
    x <- d$x
    w <- setNames(numeric(ncol(x)), colnames(x))
    if (is.numeric(spec)) {
        if (is.null(names(spec))) {
            stopifnot(length(spec)==length(w))
            w[] <- spec
        } else {
            stopifnot(all(names(spec) %in% names(w)))
            w[names(spec)] <- spec
        }
    } else if (is.character(spec) && length(spec)==3L) {
        j <- spec[1]
        z <- d$meta
        stopifnot(is.factor(z[[j]]), all(spec[2:3] %in% levels(z[[j]])))
        z[[j]][1:2] <- spec[2:3]
        z[2,setdiff(names(z),j)] <- z[1,setdiff(names(z),j),drop=FALSE]
        m <- stats::model.matrix(d$f,z)
        w <- m[1,]-m[2,]
    } else if (is.character(spec) && length(spec)==1L) {
        k <- if (spec %in% names(w)) match(spec,names(w)) else which(startsWith(names(w),spec))
        stopifnot(length(k)==1L)
        w[k] <- 1
    } else stop("Invalid contrast")
    stopifnot(all(is.finite(w)), any(w!=0))
    as.double(w)
}
.wrap <- function(df,kind,scores=NULL) {
    attr(df,"quickmaffs_native") <- list(kind=kind, scores=scores, ids=df$feature_id,
                                         contrasts=df$contrast)
    class(df) <- c("quickmaffs_result","data.frame")
    df
}
.bulk_robust_eb <- function(y, X, w, gr, off_use, fit, c_eff, fast_moments, gamma) {
    G <- nrow(y); n <- ncol(y); p <- ncol(X)
    k_grp <- max(gr) + 1L
    cs_x <- apply(abs(X), 2L, max)
    cs_x[cs_x == 0] <- 1
    sv <- svd(sweep(X, 2L, cs_x, "/"))
    keep <- sv$d > max(sv$d) * .Machine$double.eps * max(dim(X))
    r <- sum(keep)
    U_r <- sv$u[, keep, drop = FALSE]
    V_r <- sv$v[, keep, drop = FALSE]
    Q <- U_r * sqrt(n)
    c_work <- drop(crossprod(V_r, w / cs_x) / sv$d[keep]) * sqrt(n)
    cs <- sqrt(sum(c_work^2))
    c_unit <- c_work / cs
    beta_mat <- matrix(fit$beta, nrow = G, ncol = p, byrow = TRUE)
    beta_mat[!is.finite(beta_mat)] <- 0
    beta_work <- ((beta_mat %*% t(X)) %*% Q) / n
    h_ii <- rowSums(U_r^2)
    thresh <- min(0.5, max(3.0 * r / max(n, 1), 0.025))
    h_w <- ifelse(h_ii > thresh, sqrt(thresh / pmax(h_ii, 1e-12)), 1.0)
    sw_hw <- fit$sw * h_w
    valid_gene <- rowSums(y > 0) >= 2L
    gmask <- valid_gene & (fit$is_sep == 0)
    ev <- .Call(C_eval_mc1d, as.integer(c(G, n, r, k_grp, r)), .flat(y), .flat(Q),
                off_use, .flat(beta_work), fit$phi, fit$phi_raw, sw_hw,
                if (k_grp > 1L) gr else NULL,
                c(c_unit, as.double(gmask), as.double(c_eff), as.double(fast_moments)))
    eb_apply <- valid_gene & (fit$conv != 0) & (ev$within_range != 0) &
                (ev$rep != 0) & (fit$is_sep == 0) &
                is.finite(ev$var_sand) & is.finite(ev$df_eff)
    n_apply <- sum(eb_apply)
    med_df <- if (n_apply > 0L) stats::median(ev$df_eff[eb_apply]) else 1.0
    model_prior <- ev$model_var
    bins <- min(10L, max(1L, n_apply %/% 50L))
    abund <- log1p(pmax(ev$mean_mu, 0))
    edges <- if (n_apply > 1L && bins > 1L)
        stats::quantile(abund[eb_apply], probs = seq_len(bins - 1L) / bins, names = FALSE)
        else numeric(0)
    strata <- if (length(edges)) findInterval(abund, edges, left.open = TRUE) else integer(G)
    off_mat <- matrix(off_use, nrow = G, ncol = n, byrow = TRUE)
    if (n_apply > 1L && med_df < 30.0) {
        eta <- beta_work %*% t(Q) + off_mat
        mu_full <- exp(pmin(pmax(eta, -20), 40))
        phi_mat <- matrix(fit$phi, nrow = G, ncol = k_grp, byrow = TRUE)
        for (b in 0:(bins - 1L)) {
            rows <- which(eb_apply & (strata == b))
            if (!length(rows)) next
            trend <- apply(phi_mat[rows, , drop = FALSE], 2L, stats::median)
            tr_n <- trend[gr + 1L]
            for (gi in rows) {
                wg <- sw_hw * mu_full[gi, ] / (1 + tr_n * mu_full[gi, ])
                gram <- crossprod(Q, Q * wg)
                diag(gram) <- diag(gram) + 1e-8
                model_prior[gi] <- sum(c_unit * solve(gram, c_unit))
            }
        }
    }
    ratio_sm <- ev$var_sand / pmax(model_prior, 1e-18)
    eb_fit <- eb_apply
    if (n_apply > 20L) {
        eb_fit <- eb_fit & (ratio_sm > 1e-3) & (ratio_sm < 1e3)
        if (sum(eb_fit) < 2L) eb_fit <- eb_apply
    }
    var_final <- ev$var_sand
    df_post <- ev$df_eff
    if (med_df < 30.0 && sum(eb_fit) > 1L) {
        rb_c <- quickmaffs_robust_eb(ratio_sm[eb_fit], ev$df_eff[eb_fit])
        d0_c_cap <- if (is.finite(rb_c$d0)) min(rb_c$d0, 50.0) else 50.0
        df_pr_c <- rep(d0_c_cap, G)
        df_pr_c[eb_fit] <- pmin(rb_c$d0_eff, 50.0)
        df_pr_c[eb_apply & (!eb_fit) & (ratio_sm >= 1e3)] <- 0.0
        df_pr_l <- df_pr_c
        df_resid <- n - r
        if (n_apply >= 3L && df_resid >= 2L) {
            log_y <- log(pmax(y, 0) + 0.5) - off_mat
            res_l <- log_y - (log_y %*% U_r) %*% t(U_r)
            s2_log <- rowSums(res_l^2) / df_resid
            s2_prior <- rep(1.0, G)
            for (b in 0:(bins - 1L)) {
                rw <- which(eb_apply & (strata == b))
                if (length(rw)) s2_prior[rw] <- max(stats::median(s2_log[rw]), 1e-12)
            }
            r_log <- s2_log / pmax(s2_prior, 1e-12)
            log_fit <- eb_apply & is.finite(r_log) & (r_log > 1e-4) & (r_log < 1e4)
            if (sum(log_fit) >= 3L) {
                rb_l <- quickmaffs_robust_eb(r_log[log_fit], rep(as.double(df_resid), sum(log_fit)))
                d0_l_cap <- if (is.finite(rb_l$d0)) min(rb_l$d0, 50.0) else 50.0
                df_pr_l <- rep(d0_l_cap, G)
                df_pr_l[log_fit] <- pmin(rb_l$d0_eff, 50.0)
                df_pr_l[eb_apply & (!log_fit) & (r_log >= 1e4)] <- 0.0
            }
        }
        df_prior <- pmin(df_pr_c, df_pr_l)
        post <- (ev$df_eff * ev$var_sand + df_prior * rb_c$s02 * model_prior) /
                pmax(ev$df_eff + df_prior, 1e-12)
        var_final[eb_apply] <- post[eb_apply]
        df_post[eb_apply] <- ev$df_eff[eb_apply] + df_prior[eb_apply]
    }
    pv_clean <- ifelse(is.finite(ev$poisson_var), ev$poisson_var, 0.0)
    var_final <- pmax(var_final, pv_clean)
    inv_ln2 <- 1.0 / log(2.0)
    lfc_u <- drop(beta_work %*% c_unit) * inv_ln2
    se_u <- sqrt(pmax(var_final, 1e-18)) * inv_ln2
    t_r <- lfc_u / pmax(se_u, 1e-12)
    p_r <- 2.0 * stats::pt(-abs(t_r), df = df_post)
    fit$lfc[eb_apply] <- lfc_u[eb_apply] * cs
    fit$se[eb_apply] <- se_u[eb_apply] * cs
    fit$t[eb_apply] <- t_r[eb_apply]
    fit$df[eb_apply] <- df_post[eb_apply]
    fit$p[eb_apply] <- p_r[eb_apply]
    keep_sep <- (fit$valid != 0) & (fit$is_sep != 0)
    fit$valid <- as.double(eb_apply | keep_sep)
    non_ok <- !(eb_apply | keep_sep)
    fit$lfc[non_ok] <- 0.0
    fit$se[non_ok] <- 1e6
    fit$t[non_ok] <- 0.0
    fit$df[non_ok] <- 1.0
    fit$p[non_ok] <- 1.0
    sp <- .Call(C_scale_p, fit$lfc, fit$se, fit$df, as.double(gamma))
    fit$total <- sp$total
    fit$scale <- sp$scale
    fit$star <- sp$star
    fit
}
.bulk <- function(a,d,w,gamma,groups=NULL,log_offset=NULL,size_factors=NULL,
                  c_huber=1.8,use_sample_weights=TRUE,fast_moments=TRUE,tmt=FALSE,
                  eb_mode="auto") {
    y <- a$mat
    n <- ncol(y)
    eb_mode <- match.arg(eb_mode, c("auto", "upward_safe", "robust_two_sided"))
    stopifnot(length(c_huber)==1L, c_huber>0, is.numeric(y), length(gamma)==1L, is.finite(gamma), gamma>=0)
    if (any(is.infinite(y))) stop("Infinite measurements are invalid")
    if (!tmt && any(!is.finite(y) | y<0)) stop("Invalid counts")
    if (!is.null(size_factors)) {
        sf <- .resolve(size_factors,a)
        stopifnot(is.null(log_offset), all(is.finite(sf)), all(sf>0))
        z <- log(sf)
        log_offset <- z-mean(z)
    }
    if (!is.null(log_offset)) {
        log_offset <- if(is.matrix(log_offset))
            .flat(.qm_align_feature_sample_mat(log_offset,a$feature_ids,a$sample_ids,"log_offset"))
            else as.double(.resolve(log_offset,a))
        stopifnot(all(is.finite(log_offset)))
    }
    if (is.null(groups)) {
        arm <- .codes(round(drop(d$x %*% w),12))
        gr <- if (max(arm)<32 && min(tabulate(arm+1L))>=3) arm else integer(n)
    } else gr <- .codes(.resolve(groups,a))
    unclustered <- (length(unique(d$id)) == n)
    eff_eb <- if (eb_mode == "auto") {
        if (!tmt && unclustered) "robust_two_sided" else "upward_safe"
    } else eb_mode
    use_robust_eb <- (!tmt) && unclustered && (eff_eb == "robust_two_sided")
    c_eff <- c_huber
    sw_eff <- use_sample_weights
    if (!tmt && unclustered) {
        h_raw <- quickmaffs_contrast_arm_leverage(d$x, w)
        h <- round(h_raw * 1073741824) / 1073741824
        if (isTRUE(sw_eff) && h > (1.0 / 6.25)) sw_eff <- FALSE
        if (use_robust_eb && is.finite(c_eff)) c_eff <- c_eff / (1.0 - min(h, 0.5))
    }
    fit <- .Call(C_bulk, c(dim(y),ncol(d$x)), .flat(y), .flat(d$x), w, gr, d$id,
                 log_offset, as.double(c(gamma,c_eff,sw_eff,fast_moments,tmt,use_robust_eb)))
    if (!is.null(log_offset)) fit$offset <- log_offset
    if (use_robust_eb) {
        fit <- .bulk_robust_eb(y, d$x, w, gr, fit$offset, fit, c_eff, fast_moments, gamma)
    }
    ok <- as.logical(fit$valid)
    bh <- function(p) {
        ans <- ifelse(is.finite(p),1,NA_real_)
        ans[ok] <- stats::p.adjust(p[ok],"BH")
        ans
    }
    df <- data.frame(feature_id=a$feature_ids,lfc_log2=fit$lfc,se_comp_log2=ifelse(ok,fit$se,NA),
                     t_stat=fit$t,df_eff=fit$df,testable=ok,p_raw=fit$p)
    if (!tmt) {
        neutral <- !ok & is.finite(fit$p)
        fit$scale[neutral] <- 1
        fit$star[neutral] <- 0
        if (gamma==0) fit$scale <- fit$p
        df$p_comp <- fit$p
        df$q_comp <- bh(fit$p)
        df$se_total_log2 <- ifelse(ok,fit$total,NA)
        df$p_scale <- fit$scale
        df$q_scale <- bh(fit$scale)
        df$gamma_star <- fit$star
        df$gamma_scale <- gamma
    }
    list(df=df, scores=if(!tmt) matrix(fit$scores,nrow(y),byrow=TRUE), offset=fit$offset)
}
quickmaffs_de <- function(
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
) {
  if ((inherits(col_data, "formula") || (is.character(col_data) && length(col_data) == 1L)) && is.null(formula)) {
    formula <- col_data
    col_data <- NULL
  }
  extracted <- .qm_extract_bioc_counts(counts, col_data = col_data, formula = formula, assay = assay)
    stopifnot(!is.null(extracted$col_data),!is.null(extracted$formula),
              xor(is.null(contrast),is.null(contrasts)),is.null(cluster_col)||is.null(clusters))
    a <- .qm_align_matrix_and_meta(extracted$counts,extracted$col_data)
    d <- .design(a,extracted$formula,if(is.null(cluster_col)) clusters else cluster_col)
    multi <- !is.null(contrasts)
    if (!multi) contrasts <- list(contrast)
    else stopifnot(length(contrasts)>0,!is.null(names(contrasts)),all(nzchar(names(contrasts))),
                   !anyDuplicated(names(contrasts)))
    fits <- lapply(contrasts,function(z) .bulk(a,d,.contrast(d,z),gamma_scale,...))
    df <- do.call(rbind,lapply(fits,"[[","df"))
    if (multi) df$contrast <- rep(names(contrasts),each=nrow(a$mat))
    result <- .wrap(df,"bulk",do.call(rbind,lapply(fits,"[[","scores")))
    attr(result,"offset") <- fits[[1]]$offset
    result
}
quickmaffs_survival <- function(
  expr,
  clinical,
  time_col,
  status_col,
  cluster_col = NULL,
  covariate_cols = NULL,
  mode = "finegray",
  ...
) {
    if (length(list(...))) stop("Unsupported survival options")
    aligned <- .qm_align_matrix_and_meta(expr,clinical,"expr","clinical")
    mode <- match.arg(mode,c("finegray","cox"))
    y <- aligned$mat
    m <- aligned$meta
    time <- m[[time_col]]
    s <- m[[status_col]]
    stopifnot(!is.factor(s),is.numeric(time),all(is.finite(time)),all(time>=0),length(time)==ncol(y),
              length(s)==ncol(y), all(s %in% if(mode=="cox") 0:1 else 0:2))
    ix <- order(time,s==0)
    id <- if(is.null(cluster_col)) seq_along(s) else .resolve(cluster_col,aligned)
    if(length(unique(id))<2 || anyNA(id)) stop("Need at least two clusters")
    z <- if(length(covariate_cols)) as.matrix(m[,covariate_cols,drop=FALSE]) else matrix(0,length(s),0)
    stopifnot(is.numeric(z),all(is.finite(z)),all(is.finite(y)))
    one <- function(v) {
        x <- cbind(v,z)[ix,,drop=FALSE]
        p <- ncol(x)
        a <- .Call(C_surv,.flat(x),as.double(time[ix]),as.integer(s[ix]),p)
        bread <- tryCatch(solve(matrix(a$hessian,p)),error=function(e) matrix(NA_real_,p,p))
        infl <- drop(matrix(a$score,ncol=p,byrow=TRUE) %*% bread[,1])
        e <- drop(rowsum(matrix(infl),id[ix],reorder=FALSE))
        h <- length(e)
        se <- sqrt(sum(e^2)*h/(h-1))
        ok <- a$ok==1 && is.finite(se) && se>0
        scores <- as.double(e+a$beta[1]/h)
        spa <- if(ok) .Call(C_spa,scores)[1] else NA_real_
        c(a$beta[1],se,h-1,a$loglik,spa,as.numeric(ok),scores)
    }
    out <- t(vapply(seq_len(nrow(y)),function(i) one(y[i,]),numeric(6+length(unique(id)))))
    df <- data.frame(feature_id=aligned$feature_ids,beta=out[,1],se=out[,2],df_eff=out[,3],
                     loglik=out[,4],p_el_spa=out[,5],testable=as.logical(out[,6]))
    df[[if(mode=="cox") "log_hr" else "log_shr"]] <- df$beta
    df$t_stat <- df$beta/df$se
    df$p_raw <- ifelse(df$testable,2*stats::pt(-abs(df$t_stat),df$df_eff),NA_real_)
    df$q_bh <- stats::p.adjust(df$p_raw,"BH")
    .wrap(df,mode,out[,-(1:6),drop=FALSE])
}
quickmaffs_splicing <- function(
  counts_k,
  counts_n = NULL,
  design,
  formula,
  contrast,
  intron_cluster_ids = NULL,
  donor_col = NULL,
  method = "auto",
  ...
) {
    a <- .qm_align_matrix_and_meta(counts_k,design)
    y <- a$mat
    g <- nrow(y)
    if (!is.null(counts_n))
        counts_n <- .qm_align_feature_sample_mat(counts_n,a$feature_ids,a$sample_ids,"counts_n")
    method <- match.arg(method,c("auto","ql_bb","ql_cm"))
    cm <- method=="ql_cm" || (method=="auto" && !is.null(intron_cluster_ids))
    ix <- seq_len(g)
    idx <- ix
    offsets <- NULL
    if (cm) {
        stopifnot(length(intron_cluster_ids)==g)
        stopifnot(!anyNA(intron_cluster_ids))
        idx <- match(intron_cluster_ids,unique(intron_cluster_ids))
        ix <- order(idx)
        totals <- rowsum(y,idx)
        stopifnot(all(tabulate(idx)>=2))
        offsets <- as.integer(c(0,cumsum(tabulate(idx))))
        if (!is.null(counts_n) && any(counts_n!=totals[idx,,drop=FALSE]))
            stop("Inconsistent intron totals")
    } else {
        stopifnot(!is.null(counts_n),is.null(intron_cluster_ids),all(counts_n>=y))
        totals <- counts_n
    }
    stopifnot(all(is.finite(y)),all(y>=0),all(is.finite(totals)))
    d <- .design(a,formula,donor_col)
    w <- .contrast(d,contrast)
    # Last orthogonal coordinate carries the tested direction.
    basis <- qr.Q(qr(matrix(w)),complete=TRUE)
    p <- length(w)
    q <- qr.Q(qr(d$x %*% basis[,c(seq_len(p)[-1],1),drop=FALSE]))
    # In a two-arm intercept design, avoid QR round-off in nearly equal
    # deviances by constructing the exact group indicator basis directly.
    if (p==2L && w[1]==0 && all(d$x[,1]==1) && length(unique(d$x[,2]))==2L) {
        z <- d$x[,2]-mean(d$x[,2])
        q <- cbind(rep(1/sqrt(ncol(y)),ncol(y)),z/sqrt(sum(z^2)))
    }
    q0 <- q[,-p,drop=FALSE]
    dual <- drop(d$x %*% solve(crossprod(d$x),w))
    if(sum(q[,p]*dual)<0) q[,p] <- -q[,p]
    opts <- list(...)
    if(length(opts) && !identical(names(opts),"phi")) stop("Only phi is supported")
    phi <- if(is.null(opts$phi)) 0 else opts$phi
    stopifnot(length(phi) %in% c(1,nrow(totals)),all(is.finite(phi)),all(phi>=0))
    fit <- .Call(C_splice,c(dim(y),p),.flat(y[ix,,drop=FALSE]),.flat(totals),
                 .flat(q),.flat(q0),d$id,offsets,rep_len(as.double(phi),nrow(totals)))
    rev <- order(ix)
    pi <- matrix(fit$pi,g,byrow=TRUE)[rev,,drop=FALSE]
    delta <- drop(pi %*% dual)
    dd <- pmax(0,fit$dd[rev])
    ratio <- pmax(1,fit$ratio[rev])
    df <- fit$df[rev]
    stat <- sign(delta)*sqrt(dd/ratio)
    ok <- fit$ok[idx]>0 & is.finite(stat) & is.finite(df) & df>0
    pv <- rep(NA_real_,g)
    pv[ok] <- 2*stats::pt(-abs(stat[ok]),df[ok])
    out <- data.frame(feature_id=a$feature_ids,delta_psi=delta,
                      dev_null=fit$null[idx],dev_full=fit$full[idx],df_eff=df,
                      t_stat=stat,p_raw=pv,q_bh=stats::p.adjust(pv,"BH"),testable=ok)
    .wrap(out,if(cm) "ql_cm" else "ql_bb",matrix(fit$scores,g,byrow=TRUE)[rev,,drop=FALSE])
}
quickmaffs_proteomics <- function(
  intensity,
  design,
  formula,
  contrast,
  cluster_col = NULL,
  mnar = TRUE,
  ...
) {
    a <- .qm_align_matrix_and_meta(intensity,design)
    d <- .design(a,formula,cluster_col)
    w <- .contrast(d,contrast)
    if (mnar && anyNA(a$mat)) {
        if (!anyDuplicated(d$id)) stop("Censored mixed models require repeated clusters")
        fit <- quickmaffs_glmm(a$mat,d$x,w,d$id,...)
        df <- data.frame(feature_id=a$feature_ids,lfc_log2=fit$delta,se_comp_log2=fit$se,
                         t_stat=fit$t_stat,df_eff=fit$df,p_raw=fit$p_bh,testable=fit$status==0)
    } else df <- .bulk(a,d,w,0,tmt=TRUE,...)$df
    df$q_bh <- stats::p.adjust(df$p_raw,"BH")
    .wrap(df,"proteomics")
}
quickmaffs_oncology <- function(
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
) {
  if ((inherits(col_data, "formula") || (is.character(col_data) && length(col_data) == 1L)) && is.null(formula)) {
    formula <- col_data
    col_data <- NULL
  }
  extracted <- .qm_extract_bioc_counts(counts, col_data = col_data, formula = formula, assay = assay)
    a <- .qm_align_matrix_and_meta(extracted$counts,extracted$col_data)
    tumour <- as.logical(.resolve(is_tumor,a))
    stopifnot(!anyNA(tumour),length(tumour)==ncol(a$mat))
    rho <- if(is.null(purity)) as.numeric(tumour) else .resolve(purity,a)
    rho[!tumour] <- 0
    stopifnot(all(rho>=0 & rho<=1))
    if (!is.null(batch)) {
        cells <- table(.resolve(batch,a),tumour)
        if(any(cells==0)) warning("Some batches lack one tumour arm")
    }
    if (!is.null(ploidy_tumor) && is.null(tms) && is.null(rnamp_fold))
        warning("Ploidy alone does not identify RNA load")
    if(!is.null(tms) && !is.null(rnamp_fold)) stop("Supply only one RNA-load measure")
    args <- list(counts=a$mat,col_data=a$meta,formula=extracted$formula,contrast=contrast,
                 cluster_col=cluster_col,clusters=clusters,...)
    if (!is.null(tms) || !is.null(rnamp_fold)) {
        load <- .resolve(if(is.null(tms)) rnamp_fold else tms,a)
        load[!tumour] <- 1
        stopifnot(all(load>0))
        args$size_factors <- colSums(a$mat)/(1-rho+rho*load)
        if(is.null(args$gamma_scale) && length(unique(load))>1) args$gamma_scale <- .15
    }
    total <- do.call(quickmaffs_de,args)
    if(!is.null(cn_total)) {
        cn <- .qm_align_feature_sample_mat(cn_total,a$feature_ids,a$sample_ids,"cn_total")
        cn[,!tumour] <- 2
        stopifnot(all(cn>=0))
        dosage <- 1+sweep(cn/2-1,2,rho,"*")
        args$size_factors <- NULL
        offset <- attr(total,"offset")
        offset <- matrix(offset,nrow(cn),ncol(cn),byrow=TRUE)
        args$log_offset <- log(pmax(dosage,1e-8))+offset
        per <- do.call(quickmaffs_de,args)
        total$lfc_per_copy <- per$lfc_log2
        attr(total,"per_copy") <- per
    }
    total
}
quickmaffs_longitudinal <- function(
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
) {
    # Estimate trajectories using only observations available at the landmark.
    stopifnot(!anyDuplicated(surv[[patient_col]]),lme_df>0,
              identical(lme_robust,FALSE)||identical(lme_robust,"student_t"))
    surv <- surv[surv[[surv_time_col]]>landmark_time,,drop=FALSE]
    obs <- obs[obs[[obs_time_col]]<=landmark_time,,drop=FALSE]
    patients <- split(obs,as.character(obs[[patient_col]]))
    fit <- function(key) {
        trajectory <- function(id) {
            v <- patients[[as.character(id)]]
            x <- v[[obs_time_col]]-landmark_time
            y <- v[[key]]
            ok <- is.finite(x)&is.finite(y)
            if(length(unique(x[ok]))<2) return(c(NA_real_,NA_real_))
            X <- cbind(1,x[ok])
            y <- y[ok]
            b <- stats::lm.fit(X,y)$coefficients
            if (identical(lme_robust,"student_t")) for (i in seq_len(20)) {
                r <- y-drop(X %*% b)
                w <- (lme_df+1)/(lme_df+r^2/max(1e-12,mean(r^2)))
                b <- stats::lm.wfit(X,y,w)$coefficients
            }
            b
        }
        mat <- vapply(as.character(surv[[patient_col]]),trajectory,numeric(2))
        keep <- colSums(is.finite(mat))==2
        m <- surv[keep,,drop=FALSE]
        m$.level <- mat[1,keep]
        slope <- matrix(mat[2,keep],1,dimnames=list(key,NULL))
        quickmaffs_survival(slope,m,surv_time_col,status_col,cluster_col,
                            c(".level",covariate_cols),endpoint,...)
    }
    fits <- lapply(value_cols,fit)
    df <- do.call(rbind,lapply(fits,as.data.frame))
    df$beta_slope_given_level <- df$beta
    df$p_slope_given_level <- df$p_raw
    .wrap(df,"landmark")
}
quickmaffs_receipt <- function(
  res,
  feature = 1L,
  contrast_name = NULL,
  component = NULL,
  verify_r = FALSE,
  ...
) {
    if (!is.null(attr(res, "quickmaffs_overlap_receipt"))) {
        return(.overlap_receipt_r(res, feature = feature, verify_r = verify_r))
    }
    if (is.null(res$feature_id) && !is.null(res$p_bh)) {
        ids <- if (is.null(res$protein_id)) rownames(res) else res$protein_id
        res <- .wrap(data.frame(feature_id=as.character(ids),p_raw=res$p_bh,
                                 df_eff=res$df,t_stat=res$t_stat),"protein")
    }
    if (!is.null(component) && !component %in% c("total","per_copy","slope_given_level"))
        stop("Unknown component")
    if (identical(component,"per_copy")) {
        per <- attr(res,"per_copy")
        if(is.null(per)) stop("No per-copy fit")
        if(is.numeric(feature)) feature <- res$feature_id[feature]
        res <- per
    }
    if(length(feature)!=1 || is.na(feature)) stop("Select one feature")
    if(is.numeric(feature)) {
        stopifnot(feature==floor(feature),feature>=1,feature<=nrow(res))
        if(is.null(contrast_name)) contrast_name <- res$contrast[feature]
        feature <- res$feature_id[feature]
    }
    meta <- attr(res,"quickmaffs_native")
    if(is.null(meta)) stop("Missing receipt metadata")
    if(!is.null(contrast_name) && is.null(res$contrast)) stop("No named contrasts")
    i <- res$feature_id==feature
    j <- meta$ids==feature
    if (!is.null(contrast_name)) {
        i <- i & res$contrast==contrast_name
        j <- j & meta$contrasts==contrast_name
    }
    stopifnot(sum(i)==1,sum(j)==1)
    z <- as.double(meta$scores[j,])
    t <- res$t_stat[i]
    df <- res$df_eff[i]
    p <- res$p_raw[i]
    if(!is.finite(t) || !is.finite(p) || is.na(df) || df<=0) stop("No finite test for this row")
    literal <- function(x) paste(utils::capture.output(dput(x,control="digits17")),collapse=" ")
    if (length(z) && any(!is.finite(z))) stop("Non-finite cluster evidence")
    score_stat <- if (sum(z^2)>0) sum(z)/sqrt(sum(z^2)) else 0
    p_sign <- NULL
    code <- c(paste("scores <-",literal(z)),paste("stat <-",literal(t)),
              paste("df <-",literal(df)),paste("target <-",literal(p)),
              "p <- 2*stats::pt(-abs(stat),df)",
              "stopifnot(abs(p-target)<1e-10)",
              paste("stopifnot(isTRUE(all.equal(sum(scores^2),",literal(sum(z^2)),")))"))
    if(length(z)) {
        code <- c(code, "norm <- sqrt(sum(scores^2))",
                  "score_stat <- if (norm>0) sum(scores)/norm else 0",
                  paste("stopifnot(abs(score_stat -",literal(score_stat),")<1e-12)"))
    }
    if (length(z)>1 && length(z)<=16) {
        sums <- 0
        for (v in z) sums <- c(sums+v,sums-v)
        p_sign <- mean(abs(sums)>=abs(sum(z))-1e-12)
        code <- c(code,"s <- 0","for (v in scores) s <- c(s+v,s-v)",
                  "p_sign <- mean(abs(s)>=abs(sum(scores))-1e-12)",
                  paste("stopifnot(p_sign ==",literal(p_sign),")"))
    }
    code <- paste(code,collapse="\n")
    if(verify_r) eval(parse(text=code),envir=new.env(parent=baseenv()))
    structure(list(feature=feature,p_param=p,scores=z,verified=isTRUE(verify_r),
                   score_stat=if(length(z)) score_stat, p_exact=p_sign,
                   verification_scope=if(length(z)) "cluster_score_replay" else "reported_t_tail",
                   verifies_raw_estimator=FALSE,
                   replay_r=code,markdown=paste("##",feature,"\n\n```r\n",code,"\n```")),
              class="quickmaffs_receipt")
}
