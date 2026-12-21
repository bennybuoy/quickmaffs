.qm_env <- new.env(parent = emptyenv())

.onLoad <- function(libname, pkgname) {
  py_override <- Sys.getenv("QUICKMAFFS_PYTHON", unset = "")
  ret_override <- Sys.getenv("RETICULATE_PYTHON", unset = "")

  if (nzchar(py_override)) {
    .qm_env$pin_python <- py_override
    if (!reticulate::py_available(initialize = FALSE)) {
      try(reticulate::use_python(py_override, required = FALSE), silent = TRUE)
    }
    return(invisible(NULL))
  }

  if (!nzchar(ret_override) &&
      !reticulate::py_available(initialize = FALSE) &&
      exists("py_require", envir = asNamespace("reticulate"), inherits = FALSE)) {
    try(reticulate::py_require("quickmaffs"), silent = TRUE)
  }
  invisible(NULL)
}

quickmaffs_use_python <- function(python, required = TRUE) {
  if (!is.character(python) || length(python) != 1L || !nzchar(python)) {
    stop("`python` must be a non-empty character path to a Python executable.", call. = FALSE)
  }
  .qm_env$qm <- NULL
  .qm_env$np <- NULL
  .qm_env$pin_python <- python
  reticulate::use_python(python, required = isTRUE(required))
  invisible(python)
}

.qm_py <- function() {
  if (!is.null(.qm_env$qm) && !is.null(.qm_env$np)) {
    return(list(qm = .qm_env$qm, np = .qm_env$np))
  }
  pin_py <- .qm_env$pin_python
  if (is.null(pin_py) || !nzchar(pin_py)) {
    pin_py <- Sys.getenv("QUICKMAFFS_PYTHON", unset = "")
  }
  if (nzchar(pin_py) && !reticulate::py_available(initialize = FALSE)) {
    reticulate::use_python(pin_py, required = TRUE)
  }
  np <- tryCatch(
    reticulate::import("numpy", convert = FALSE),
    error = function(e) {
      stop(
        "Failed to import Python `numpy` via reticulate: ",
        conditionMessage(e),
        "\nInstall QuickMAFFS in Python (`pip install quickmaffs`) or point R at your Python via `quickmaffs_use_python('/path/to/python')`.",
        call. = FALSE
      )
    }
  )
  qm <- tryCatch(
    reticulate::import("quickmaffs", convert = FALSE),
    error = function(e) {
      stop(
        "Failed to import Python `quickmaffs` via reticulate: ",
        conditionMessage(e),
        "\nInstall QuickMAFFS via `pip install quickmaffs` or `reticulate::py_install('quickmaffs')`, ",
        "or select an existing environment via `quickmaffs_use_python('/path/to/python')`.",
        call. = FALSE
      )
    }
  )
  .qm_env$np <- np
  .qm_env$qm <- qm
  list(qm = qm, np = np)
}
