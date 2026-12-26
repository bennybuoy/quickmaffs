quickmaffs_use_python <- function(python, required = TRUE) {
    warning("This native package ignores Python settings.", call. = FALSE)
    invisible(NULL)
}

quickmaffs_doctor <- function() {
    list(version = as.character(utils::packageVersion("quickmaffs")),
         routines = names(getDLLRegisteredRoutines("quickmaffs")$.Call))
}

quickmaffs_verify <- function() {
    stopifnot(all(c("bulk","surv","spa","splice","glmm","bridge") %in%
                  quickmaffs_doctor()$routines))
    x <- .Call(C_spa, c(-1,1,-2,2))
    stopifnot(is.finite(x[1]), x[1] >= 0, x[1] <= 1)
    invisible(TRUE)
}
