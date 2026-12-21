# ---------------------------------------------------------------------------
# Internal Conversion & Alignment Helpers (Zero Pandas Required in Python)
# ---------------------------------------------------------------------------

.qm_formula_str <- function(formula) {
  if (inherits(formula, "formula")) {
    return(paste(trimws(deparse(formula, width.cutoff = 500L)), collapse = " "))
  }
  if (is.character(formula) && length(formula) == 1L && nzchar(trimws(formula))) {
    return(trimws(formula))
  }
  stop("`formula` must be an R formula (e.g. `~ condition + batch`) or a single character string.", call. = FALSE)
}

.qm_py_contrast <- function(contrast) {
  if (is.null(contrast)) {
    return(NULL)
  }
  if (is.character(contrast)) {
    if (length(contrast) == 1L) {
      return(reticulate::r_to_py(contrast[[1L]]))
    }
    if (length(contrast) == 3L) {
      return(reticulate::tuple(contrast[[1L]], contrast[[2L]], contrast[[3L]]))
    }
    stop(
      "Character `contrast` must have length 1 (column/variable name) or length 3 (c('var', 'case', 'ref')).",
      call. = FALSE
    )
  }
  if (is.numeric(contrast) && !is.null(names(contrast)) && all(nzchar(names(contrast)))) {
    return(reticulate::r_to_py(stats::setNames(as.list(as.numeric(contrast)), names(contrast))))
  }
  if (is.list(contrast) && !is.null(names(contrast)) && all(nzchar(names(contrast)))) {
    return(reticulate::r_to_py(contrast))
  }
  stop(
    "`contrast` must be a column name string, c('var', 'case', 'ref'), or a named numeric weight vector.",
    call. = FALSE
  )
}

.qm_py_contrasts <- function(contrasts) {
  if (is.null(contrasts)) {
    return(NULL)
  }
  if (!is.list(contrasts) || length(contrasts) == 0L ||
      is.null(names(contrasts)) || any(!nzchar(names(contrasts)))) {
    stop("`contrasts` must be a non-empty named list of contrast specifications.", call. = FALSE)
  }
  reticulate::py_dict(
    keys = as.list(names(contrasts)),
    values = lapply(contrasts, .qm_py_contrast),
    convert = FALSE
  )
}

.qm_factor_reference_levels <- function(meta, formula_str, qm, user_ref_levels = NULL) {
  spec <- qm$parse_formula(formula_str)
  vars <- as.character(reticulate::py_to_r(spec$variables))
  formula_refs <- reticulate::py_to_r(spec$reference_levels)
  formula_ref_names <- if (is.list(formula_refs)) names(formula_refs) else character(0L)

  refs <- list()
  for (v in vars) {
    if (!(v %in% names(meta))) next
    if (v %in% formula_ref_names) next
    col <- meta[[v]]
    if (is.factor(col)) {
      lvls <- levels(col)
      obs <- unique(as.character(col[!is.na(col)]))
      first_obs <- lvls[lvls %in% obs]
      if (length(first_obs) > 0L) {
        refs[[v]] <- first_obs[[1L]]
      }
    }
  }
  if (!is.null(user_ref_levels)) {
    if (!is.list(user_ref_levels) && !is.character(user_ref_levels)) {
      stop("`reference_levels` must be a named list or named character vector.", call. = FALSE)
    }
    u_list <- as.list(user_ref_levels)
    for (nm in names(u_list)) {
      refs[[nm]] <- u_list[[nm]]
    }
  }
  if (length(refs) == 0L) {
    return(NULL)
  }
  reticulate::py_dict(
    keys = as.list(names(refs)),
    values = lapply(refs, reticulate::r_to_py),
    convert = FALSE
  )
}

.qm_to_py_vec <- function(x, np, force_float = FALSE) {
  if (is.null(x)) {
    return(NULL)
  }
  if (is.factor(x)) {
    x <- as.character(x)
  }
  n <- length(x)
  if (is.character(x)) {
    if (n == 1L) {
      val <- if (is.na(x[[1L]])) list(NULL) else list(x[[1L]])
      return(np$asarray(reticulate::r_to_py(val), dtype = "object"))
    }
    if (anyNA(x)) {
      lst <- as.list(x)
      lst[is.na(x)] <- list(NULL)
      return(np$asarray(reticulate::r_to_py(lst), dtype = "object"))
    }
    return(np$asarray(reticulate::r_to_py(x), dtype = "object"))
  }
  if (is.logical(x) && !force_float) {
    if (anyNA(x)) {
      lst <- as.list(x)
      lst[is.na(x)] <- list(NULL)
      return(np$asarray(reticulate::r_to_py(lst), dtype = "object"))
    }
    raw_in <- if (n == 1L) list(x[[1L]]) else x
    return(np$asarray(reticulate::r_to_py(raw_in), dtype = "bool"))
  }
  num <- as.numeric(x)
  raw_in <- if (n == 1L) list(num[[1L]]) else num
  np$asarray(reticulate::r_to_py(raw_in), dtype = "float64")
}

.qm_df_to_py_dict <- function(df, np) {
  if (!is.data.frame(df)) {
    df <- as.data.frame(df, stringsAsFactors = FALSE)
  }
  if (ncol(df) == 0L) {
    stop("Metadata / design data frame has zero columns.", call. = FALSE)
  }
  cols <- lapply(df, .qm_to_py_vec, np = np)
  reticulate::py_dict(
    keys = as.list(names(df)),
    values = cols,
    convert = FALSE
  )
}

.qm_mat_to_py_2d <- function(mat, np) {
  if (inherits(mat, "Matrix")) {
    mat <- as.matrix(mat)
  } else if (is.data.frame(mat)) {
    mat <- as.matrix(mat)
  }
  if (!is.matrix(mat)) {
    stop("Expected a 2-D matrix or data.frame of numeric counts/expression values.", call. = FALSE)
  }
  storage.mode(mat) <- "double"
  arr <- np$ascontiguousarray(reticulate::r_to_py(mat), dtype = "float64")
  if (length(reticulate::py_to_r(arr$shape)) != 2L) {
    arr <- arr$reshape(reticulate::tuple(as.integer(nrow(mat)), as.integer(ncol(mat))))
  }
  arr
}

.qm_py_str_list <- function(x) {
  if (is.null(x)) {
    return(NULL)
  }
  reticulate::r_to_py(as.list(as.character(x)))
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

.qm_py_col_to_r <- function(arr) {
  kind <- as.character(reticulate::py_to_r(arr$dtype$kind))
  if (kind %in% c("O", "U", "S")) {
    raw_list <- reticulate::py_to_r(arr$tolist())
    if (is.list(raw_list)) {
      return(vapply(raw_list, function(v) if (is.null(v)) NA_character_ else as.character(v), character(1L)))
    }
    return(as.character(raw_list))
  }
  as.vector(reticulate::py_to_r(arr))
}

.qm_py_dict_to_df <- function(py_dict) {
  builtins <- reticulate::import_builtins(convert = FALSE)
  keys <- as.character(reticulate::py_to_r(builtins$list(py_dict$keys())))
  r_cols <- stats::setNames(vector("list", length(keys)), keys)
  for (k in keys) {
    r_cols[[k]] <- .qm_py_col_to_r(py_dict[[k]])
  }
  as.data.frame(r_cols, stringsAsFactors = FALSE, check.names = FALSE)
}

.qm_result_to_df <- function(res_py, qm, feature_ids = NULL) {
  builtins <- reticulate::import_builtins(convert = FALSE)
  py_keys <- as.character(reticulate::py_to_r(builtins$list(res_py$keys())))
  if ("summary_dict" %in% py_keys) {
    return(.qm_py_dict_to_df(res_py[["summary_dict"]]))
  }
  fids_py <- if (!is.null(feature_ids)) .qm_py_str_list(feature_ids) else NULL
  cols_py <- qm$formula$`_result_to_columns_dict`(res_py, feature_ids = fids_py)
  .qm_py_dict_to_df(cols_py)
}

.qm_wrap_result <- function(df, kind, res_py, extra = list()) {
  meta <- c(list(kind = kind, res_py = res_py), extra)
  attr(df, "quickmaffs_py") <- meta
  class(df) <- c("quickmaffs_result", "data.frame")
  df
}

print.quickmaffs_result <- function(x, n = 10L, ...) {
  meta <- attr(x, "quickmaffs_py")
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

# ---------------------------------------------------------------------------
# Exported User-Facing Wrappers
# ---------------------------------------------------------------------------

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
  if (is.null(extracted$col_data)) {
    stop("`col_data` is required unless `counts` is a SummarizedExperiment, DESeqDataSet, or DGEList.", call. = FALSE)
  }
  if (is.null(extracted$formula)) {
    stop("`formula` must be supplied (e.g. `~ condition + batch + (1 | donor)`).", call. = FALSE)
  }
  if (!is.null(contrast) && !is.null(contrasts)) {
    stop("Pass either `contrast` or `contrasts`, not both.", call. = FALSE)
  }
  if (is.null(contrast) && is.null(contrasts)) {
    stop("Pass a `contrast` (e.g. c('condition', 'tumor', 'normal')) or named `contrasts` list.", call. = FALSE)
  }

  aligned <- .qm_align_matrix_and_meta(extracted$counts, extracted$col_data, "counts", "col_data")
  py <- .qm_py()
  f_str <- .qm_formula_str(extracted$formula)
  counts_py <- .qm_mat_to_py_2d(aligned$mat, py$np)
  meta_py <- .qm_df_to_py_dict(aligned$meta, py$np)

  dots <- list(...)
  user_refs <- dots$reference_levels
  dots$reference_levels <- NULL
  ref_levels_py <- .qm_factor_reference_levels(aligned$meta, f_str, py$qm, user_ref_levels = user_refs)

  call_args <- list(
    counts_df = counts_py,
    metadata = meta_py,
    formula = f_str,
    gamma_scale = as.numeric(gamma_scale)[[1L]],
    feature_ids = .qm_py_str_list(aligned$feature_ids),
    sample_ids = .qm_py_str_list(aligned$sample_ids)
  )
  if (!is.null(ref_levels_py)) {
    call_args$reference_levels <- ref_levels_py
  }
  if (!is.null(contrast)) {
    call_args$contrast <- .qm_py_contrast(contrast)
  } else {
    call_args$contrasts <- .qm_py_contrasts(contrasts)
  }
  if (!is.null(cluster_col)) {
    call_args$cluster_col <- as.character(cluster_col)[[1L]]
  }
  if (!is.null(clusters)) {
    if (is.character(clusters) && length(clusters) == 1L) {
      call_args$clusters <- clusters[[1L]]
    } else {
      cl_aligned <- .qm_align_sample_vec(clusters, aligned$sample_ids, "clusters")
      call_args$clusters <- .qm_to_py_vec(cl_aligned, py$np)
    }
  }
  if (length(dots) > 0L) {
    call_args <- c(call_args, dots)
  }

  res_py <- do.call(py$qm$run_de_dataframe, call_args)
  df <- .qm_result_to_df(res_py, py$qm, feature_ids = aligned$feature_ids)
  .qm_wrap_result(
    df,
    kind = "de",
    res_py = res_py,
    extra = list(
      counts_py = counts_py,
      feature_ids = aligned$feature_ids,
      is_multi_contrast = !is.null(contrasts)
    )
  )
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
  if (is.null(extracted$col_data) || is.null(extracted$formula) || is.null(contrast)) {
    stop("`col_data` (or Bioconductor object), `formula`, and `contrast` are required.", call. = FALSE)
  }

  aligned <- .qm_align_matrix_and_meta(extracted$counts, extracted$col_data, "counts", "col_data")
  py <- .qm_py()
  f_str <- .qm_formula_str(extracted$formula)
  counts_py <- .qm_mat_to_py_2d(aligned$mat, py$np)
  meta_py <- .qm_df_to_py_dict(aligned$meta, py$np)

  dots <- list(...)
  user_refs <- dots$reference_levels
  dots$reference_levels <- NULL
  ref_levels_py <- .qm_factor_reference_levels(aligned$meta, f_str, py$qm, user_ref_levels = user_refs)

  des_args <- list(formula = f_str, metadata = meta_py, contrast = .qm_py_contrast(contrast))
  if (!is.null(ref_levels_py)) {
    des_args$reference_levels <- ref_levels_py
  }
  des_py <- do.call(py$qm$design_from_formula, des_args)

  resolve_col_or_vec <- function(val, arg_name, force_float = FALSE) {
    if (is.null(val)) return(NULL)
    if (is.character(val) && length(val) == 1L && val %in% names(aligned$meta)) {
      return(.qm_to_py_vec(aligned$meta[[val]], py$np, force_float = force_float))
    }
    aligned_v <- .qm_align_sample_vec(val, aligned$sample_ids, arg_name)
    .qm_to_py_vec(aligned_v, py$np, force_float = force_float)
  }

  cl_py <- NULL
  if (!is.null(cluster_col)) {
    if (!(cluster_col %in% names(aligned$meta))) {
      stop(sprintf("cluster_col '%s' not found in col_data.", cluster_col), call. = FALSE)
    }
    cl_py <- .qm_to_py_vec(aligned$meta[[cluster_col]], py$np)
  } else if (!is.null(clusters)) {
    cl_py <- resolve_col_or_vec(clusters, "clusters")
  } else {
    cl_py <- des_py[["clusters"]]
  }

  is_tumor_py <- resolve_col_or_vec(is_tumor, "is_tumor")
  purity_py <- resolve_col_or_vec(purity, "purity", force_float = TRUE)
  cn_py <- NULL
  if (!is.null(cn_total)) {
    cn_aligned <- .qm_align_feature_sample_mat(cn_total, aligned$feature_ids, aligned$sample_ids, "cn_total")
    cn_py <- .qm_mat_to_py_2d(cn_aligned, py$np)
  }

  call_args <- list(
    counts = counts_py,
    X = des_py[["X"]],
    contrast = des_py[["contrast_vector"]],
    is_tumor = is_tumor_py,
    purity = purity_py,
    ploidy_tumor = resolve_col_or_vec(ploidy_tumor, "ploidy_tumor", force_float = TRUE),
    tms = resolve_col_or_vec(tms, "tms", force_float = TRUE),
    rnamp_fold = resolve_col_or_vec(rnamp_fold, "rnamp_fold", force_float = TRUE),
    cn_total = cn_py,
    batch = resolve_col_or_vec(batch, "batch"),
    clusters = cl_py
  )
  if (length(dots) > 0L) {
    call_args <- c(call_args, dots)
  }

  res_py <- do.call(py$qm$run_oncology_de, call_args)
  df <- .qm_result_to_df(res_py, py$qm, feature_ids = aligned$feature_ids)
  .qm_wrap_result(
    df,
    kind = "oncology",
    res_py = res_py,
    extra = list(
      counts_py = counts_py,
      feature_ids = aligned$feature_ids,
      sample_ids = aligned$sample_ids,
      cn_total_py = cn_py,
      purity_py = purity_py,
      is_tumor_py = is_tumor_py
    )
  )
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
  aligned <- .qm_align_matrix_and_meta(expr, clinical, "expr", "clinical")
  py <- .qm_py()
  expr_py <- .qm_mat_to_py_2d(aligned$mat, py$np)
  clin_py <- .qm_df_to_py_dict(aligned$meta, py$np)

  call_args <- list(
    expr_df = expr_py,
    clinical_df = clin_py,
    time_col = as.character(time_col)[[1L]],
    status_col = as.character(status_col)[[1L]],
    mode = as.character(mode)[[1L]],
    orientation = "features_by_samples",
    allow_positional = TRUE,
    feature_ids = .qm_py_str_list(aligned$feature_ids),
    sample_ids = .qm_py_str_list(aligned$sample_ids)
  )
  if (!is.null(cluster_col)) {
    call_args$cluster_col <- as.character(cluster_col)[[1L]]
  }
  if (!is.null(covariate_cols)) {
    call_args$covariate_cols <- .qm_py_str_list(covariate_cols)
  }
  dots <- list(...)
  if (length(dots) > 0L) {
    call_args <- c(call_args, dots)
  }

  res_py <- do.call(py$qm$run_survival_dataframe, call_args)
  df <- .qm_result_to_df(res_py, py$qm, feature_ids = aligned$feature_ids)
  .qm_wrap_result(df, kind = "survival", res_py = res_py, extra = list(feature_ids = aligned$feature_ids))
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
  py <- .qm_py()
  obs_py <- .qm_df_to_py_dict(obs, py$np)
  surv_py <- .qm_df_to_py_dict(surv, py$np)

  call_args <- list(
    obs_df = obs_py,
    surv_df = surv_py,
    patient_col = as.character(patient_col)[[1L]],
    obs_time_col = as.character(obs_time_col)[[1L]],
    value_cols = .qm_py_str_list(value_cols),
    surv_time_col = as.character(surv_time_col)[[1L]],
    status_col = as.character(status_col)[[1L]],
    landmark_time = as.numeric(landmark_time)[[1L]],
    endpoint = as.character(endpoint)[[1L]],
    lme_robust = if (is.logical(lme_robust)) isTRUE(lme_robust) else as.character(lme_robust)[[1L]],
    lme_df = as.numeric(lme_df)[[1L]]
  )
  if (!is.null(cluster_col)) {
    call_args$cluster_col <- as.character(cluster_col)[[1L]]
  }
  if (!is.null(covariate_cols)) {
    call_args$covariate_cols <- .qm_py_str_list(covariate_cols)
  }
  dots <- list(...)
  if (length(dots) > 0L) {
    call_args <- c(call_args, dots)
  }

  res_py <- do.call(py$qm$run_longitudinal_dataframe, call_args)
  df <- .qm_result_to_df(res_py, py$qm)
  .qm_wrap_result(df, kind = "longitudinal", res_py = res_py, extra = list(feature_ids = as.character(value_cols)))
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
  aligned <- .qm_align_matrix_and_meta(intensity, design, "intensity", "design")
  py <- .qm_py()
  f_str <- .qm_formula_str(formula)
  y_py <- .qm_mat_to_py_2d(aligned$mat, py$np)
  des_py <- .qm_df_to_py_dict(aligned$meta, py$np)

  dots <- list(...)
  user_refs <- dots$reference_levels
  dots$reference_levels <- NULL
  ref_levels_py <- .qm_factor_reference_levels(aligned$meta, f_str, py$qm, user_ref_levels = user_refs)

  call_args <- list(
    intensity_df = y_py,
    design_df = des_py,
    formula = f_str,
    contrast = .qm_py_contrast(contrast),
    mnar = isTRUE(mnar),
    orientation = "features_by_samples",
    allow_positional = TRUE,
    feature_ids = .qm_py_str_list(aligned$feature_ids),
    sample_ids = .qm_py_str_list(aligned$sample_ids)
  )
  if (!is.null(ref_levels_py)) {
    call_args$reference_levels <- ref_levels_py
  }
  if (!is.null(cluster_col)) {
    call_args$cluster_col <- as.character(cluster_col)[[1L]]
  }
  if (length(dots) > 0L) {
    call_args <- c(call_args, dots)
  }

  res_py <- do.call(py$qm$run_proteomics_dataframe, call_args)
  df <- .qm_result_to_df(res_py, py$qm, feature_ids = aligned$feature_ids)
  .qm_wrap_result(df, kind = "proteomics", res_py = res_py, extra = list(feature_ids = aligned$feature_ids))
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
  aligned <- .qm_align_matrix_and_meta(counts_k, design, "counts_k", "design")
  py <- .qm_py()
  f_str <- .qm_formula_str(formula)
  k_py <- .qm_mat_to_py_2d(aligned$mat, py$np)
  des_py <- .qm_df_to_py_dict(aligned$meta, py$np)

  n_py <- NULL
  if (!is.null(counts_n)) {
    n_aligned <- .qm_align_feature_sample_mat(counts_n, aligned$feature_ids, aligned$sample_ids, "counts_n")
    n_py <- .qm_mat_to_py_2d(n_aligned, py$np)
  }

  dots <- list(...)
  user_refs <- dots$reference_levels
  dots$reference_levels <- NULL
  ref_levels_py <- .qm_factor_reference_levels(aligned$meta, f_str, py$qm, user_ref_levels = user_refs)

  call_args <- list(
    counts_k = k_py,
    counts_n = n_py,
    design_df = des_py,
    formula = f_str,
    contrast = .qm_py_contrast(contrast),
    method = as.character(method)[[1L]],
    orientation = "features_by_samples",
    allow_positional = TRUE,
    feature_ids = .qm_py_str_list(aligned$feature_ids),
    sample_ids = .qm_py_str_list(aligned$sample_ids)
  )
  if (!is.null(ref_levels_py)) {
    call_args$reference_levels <- ref_levels_py
  }
  if (!is.null(intron_cluster_ids)) {
    call_args$intron_cluster_ids <- .qm_to_py_vec(intron_cluster_ids, py$np)
  }
  if (!is.null(donor_col)) {
    call_args$donor_col <- as.character(donor_col)[[1L]]
  }
  if (length(dots) > 0L) {
    call_args <- c(call_args, dots)
  }

  res_py <- do.call(py$qm$run_splicing_counts, call_args)
  df <- .qm_result_to_df(res_py, py$qm, feature_ids = aligned$feature_ids)
  .qm_wrap_result(df, kind = "splicing", res_py = res_py, extra = list(feature_ids = aligned$feature_ids))
}

quickmaffs_receipt <- function(
  res,
  feature = 1L,
  contrast_name = NULL,
  component = NULL,
  verify_r = FALSE,
  ...
) {
  meta <- attr(res, "quickmaffs_py")
  if (is.null(meta) || is.null(meta$res_py)) {
    stop("`res` must be a result returned by a quickmaffs_*() helper.", call. = FALSE)
  }
  py <- .qm_py()
  res_py <- meta$res_py
  kind <- meta$kind
  orig_fids <- meta$feature_ids

  feat_idx_0 <- NULL
  if (is.numeric(feature) && length(feature) == 1L) {
    if (!is.finite(feature) || feature != floor(feature)) {
      stop("Numeric `feature` must be a whole 1-based integer row index.", call. = FALSE)
    }
    idx_1 <- as.integer(feature)
    if (is.na(idx_1) || idx_1 < 1L || idx_1 > nrow(res)) {
      stop(sprintf("1-based feature index %d out of range [1, %d].", idx_1, nrow(res)), call. = FALSE)
    }
    # Map row of (possibly sorted or multi-contrast) R result back to original Python index
    if (isTRUE(meta$is_multi_contrast) && is.null(contrast_name) && "contrast" %in% names(res)) {
      contrast_name <- as.character(res$contrast[[idx_1]])
    }
    if (!is.null(orig_fids) && "feature_id" %in% names(res)) {
      fname <- as.character(res$feature_id[[idx_1]])
      m_orig <- match(fname, orig_fids)
      if (!is.na(m_orig)) {
        feat_idx_0 <- as.integer(m_orig - 1L)
      }
    }
    if (is.null(feat_idx_0)) {
      n_orig <- if (!is.null(orig_fids)) length(orig_fids) else nrow(res)
      if (idx_1 > n_orig) {
        stop(sprintf("1-based feature index %d exceeds number of unique features (%d).", idx_1, n_orig), call. = FALSE)
      }
      feat_idx_0 <- as.integer(idx_1 - 1L)
    }
    feat_py <- as.integer(feat_idx_0)
  } else if (is.character(feature) && length(feature) == 1L) {
    if (!is.null(orig_fids)) {
      m_orig <- match(feature, orig_fids)
      if (is.na(m_orig)) {
        stop(sprintf("Feature '%s' not found.", feature), call. = FALSE)
      }
      feat_idx_0 <- as.integer(m_orig - 1L)
    }
    feat_py <- feature
  } else {
    stop("`feature` must be a 1-based integer row index or a feature name string.", call. = FALSE)
  }

  dots <- list(...)
  if (kind == "de") {
    args <- c(list(result = res_py, feature = feat_py, counts = meta$counts_py), dots)
    if (!is.null(contrast_name)) args$contrast_name <- as.character(contrast_name)[[1L]]
    rec_py <- do.call(py$qm$generate_bulk_feature_receipt, args)
  } else if (kind == "oncology") {
    comp_use <- if (is.null(component)) "total" else as.character(component)[[1L]]
    args <- c(
      list(
        result = res_py,
        feature = feat_py,
        counts = meta$counts_py,
        gene_ids = .qm_py_str_list(meta$feature_ids),
        sample_ids = .qm_py_str_list(meta$sample_ids),
        component = comp_use
      ),
      dots
    )
    if (!is.null(meta$cn_total_py)) args$cn_total <- meta$cn_total_py
    if (!is.null(meta$purity_py)) args$purity <- meta$purity_py
    if (!is.null(meta$is_tumor_py)) args$is_tumor <- meta$is_tumor_py
    rec_py <- do.call(py$qm$generate_bulk_feature_receipt, args)
  } else if (kind == "survival") {
    ev_check <- reticulate::py_to_r(res_py$get("donor_evidence"))
    if (is.null(ev_check)) {
      stop("Unclustered Cox survival results do not carry cluster-level DonorEvidence for Base-R receipts; pass `cluster_col` or use `mode = 'finegray'`.", call. = FALSE)
    }
    args <- c(list(res = res_py, feature = feat_py), dots)
    rec_py <- do.call(py$qm$generate_finegray_feature_receipt, args)
  } else if (kind == "longitudinal") {
    comp_use <- if (is.null(component)) "slope_given_level" else as.character(component)[[1L]]
    ev_key <- paste0("donor_evidence_", comp_use)
    if (is.null(reticulate::py_to_r(res_py$get(ev_key))) && is.null(reticulate::py_to_r(res_py$get("donor_evidence")))) {
      stop("Unclustered longitudinal results do not carry cluster-level DonorEvidence for Base-R receipts; pass `cluster_col` for cluster-level receipts.", call. = FALSE)
    }
    args <- c(list(res = res_py, feature = feat_py, component = comp_use), dots)
    rec_py <- do.call(py$qm$generate_finegray_feature_receipt, args)
  } else if (kind == "splicing") {
    feat_arg <- if (!is.null(feat_idx_0)) as.integer(feat_idx_0) else feat_py
    args <- c(list(result = res_py, feature = feat_arg), dots)
    rec_py <- do.call(py$qm$generate_splicing_feature_receipt, args)
  } else if (kind == "proteomics") {
    if (is.null(feat_idx_0)) {
      stop("Could not resolve proteomics feature index.", call. = FALSE)
    }
    idx_0 <- as.integer(feat_idx_0)
    # Read summary scalars directly from immutable Python result dict (immune to R row sorting/subsetting)
    py_scalar <- function(key) {
      as.numeric(reticulate::py_to_r(res_py[[key]][[idx_0]]))
    }
    args <- c(
      list(
        evidence = res_py[["donor_evidence"]],
        feature = idx_0,
        effect = py_scalar("lfc_log2"),
        se = py_scalar("se_log2"),
        stat = py_scalar("t_stat"),
        df = py_scalar("df_eff"),
        p_param = py_scalar("p_raw"),
        q_val = py_scalar("q_fdr")
      ),
      dots
    )
    rec_py <- do.call(py$qm$generate_feature_receipt, args)
  } else {
    stop(sprintf("Unsupported result kind '%s' for receipt export.", kind), call. = FALSE)
  }

  ver_py <- py$qm$verify_receipt_replay(rec_py, verify_r = isTRUE(verify_r))
  out <- list(
    feature = as.character(reticulate::py_to_r(rec_py$feature_id)),
    modality = as.character(reticulate::py_to_r(rec_py$modality)),
    verification_scope = as.character(reticulate::py_to_r(rec_py$verification_scope)),
    r_replay_mode = as.character(reticulate::py_to_r(rec_py$r_replay_mode)),
    p_param = as.numeric(reticulate::py_to_r(rec_py$p_param)),
    p_exact = as.numeric(reticulate::py_to_r(rec_py$p_exact)),
    verified = isTRUE(reticulate::py_to_r(ver_py[["verified"]])),
    markdown = as.character(reticulate::py_to_r(py$qm$format_receipt_markdown(rec_py))),
    replay_r = as.character(reticulate::py_to_r(py$qm$render_replay_r(rec_py))),
    replay_python = as.character(reticulate::py_to_r(py$qm$render_replay_python(rec_py))),
    py_receipt = rec_py
  )
  class(out) <- "quickmaffs_receipt"
  out
}

quickmaffs_doctor <- function() {
  .qm_py()
  cli <- reticulate::import("quickmaffs.cli", convert = TRUE)
  cli$collect_doctor_report()
}

quickmaffs_verify <- function() {
  .qm_py()
  cli <- reticulate::import("quickmaffs.cli", convert = TRUE)
  res <- cli$run_verify(quiet = TRUE)
  res[[1L]]
}
