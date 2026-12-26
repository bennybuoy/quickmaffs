library(quickmaffs)
stopifnot(quickmaffs_verify())
set.seed(208)
id <- rep(1:12,each=4)
x <- cbind(1,rep(c(-1.5,-.5,.5,1.5),12))
y <- matrix(rnorm(16*48),16) + matrix(rnorm(16*12),16)[,id]
y[1,] <- y[1,]+2*x[,2]
for (top in c("single","nested","crossed")) {
    batch <- switch(top, single=NULL, nested=(id-1)%/%3, crossed=seq_along(id)%%3)
    a <- quickmaffs_glmm(y,x,c(0,1),id,batch_id=batch,topology=top)
    stopifnot(a$delta[1]>1,all(a$p_fwer>=0 & a$p_fwer<=1))
}
y[y< -1] <- NA_real_
a <- quickmaffs_glmm(y,x,c(0,1),id,Z=x,limit=-1)
stopifnot(a$delta[1]>1)
b <- quickmaffs_glmm(y,x,c(0,1),id,dpc=c(2,1,1))
stopifnot(b$delta[1]>1)
ref <- seq_along(id)%%4==0
y <- matrix(rnorm(16*48),16)
y[,ref & id<=3] <- NA_real_
a <- quickmaffs_bridge_tmt(y,cbind(1,seq_along(id)%%2),c(0,1),id,ref)
stopifnot(all(a$n_obs_clinical==36),attr(a,"diag")$n_clinical==36)
k <- matrix(rbinom(48*16,40,.5),16)
des <- data.frame(arm=seq_along(id)%%2,id=id)
s <- quickmaffs_splicing(k,k*0+40,des,~arm,"arm",donor_col="id")
stopifnot(all(is.finite(s$delta_psi)))
p <- quickmaffs_proteomics(matrix(rnorm(48*16),16),des,~arm,"arm","id",FALSE)
stopifnot(nrow(p)==16)
# Receipts replay in a fresh environment without loading the package.
receipt <- quickmaffs_receipt(a,1L,verify_r=TRUE)
eval(parse(text=receipt$replay_r),envir=new.env(parent=baseenv()))
stopifnot(receipt$verified, receipt$verifies_raw_estimator)
receipt_glmm <- quickmaffs_receipt(b,1L,verify_r=TRUE)
eval(parse(text=receipt_glmm$replay_r),envir=new.env(parent=baseenv()))
stopifnot(receipt_glmm$verified, !receipt_glmm$verifies_raw_estimator)
receipt_p <- quickmaffs_receipt(p,1L,verify_r=TRUE)
eval(parse(text=receipt_p$replay_r),envir=new.env(parent=baseenv()))
stopifnot(receipt_p$verified, !receipt_p$verifies_raw_estimator)
stopifnot(inherits(try(quickmaffs_glmm(y,x,c(0,1),id,batch_id=seq_along(id),
                                      topology="nested"),silent=TRUE),"try-error"))
# Keep user-supplied library offsets for the per-copy fit.
counts <- matrix(rpois(48*32,50),32)
des$sf <- seq(.5,1.5,length.out=48)
onco <- quickmaffs_oncology(counts,des,~arm,"arm",is_tumor="arm",
                            cn_total=counts*0+2,size_factors="sf")
stopifnot(isTRUE(all.equal(attr(onco,"offset"),log(des$sf)-mean(log(des$sf)))),
          isTRUE(all.equal(onco$lfc_per_copy,onco$lfc_log2)))

# Two fixed columns. Rows 1-5 have observed rank two and 0-4 residual df.
id_df <- rep(1:6, each = 2)
x_df <- cbind(1, rep(0:1, 6))
values <- c(1,4,3,2,4,6,2,4,1,5,3,6)
y_df <- matrix(NA_real_, 9, 12)
for (n in 2:6) y_df[n-1, seq_len(n)] <- values[seq_len(n)]
odd <- seq(1, 9, 2)
y_df[6, odd] <- values[odd]  # rank one, four residual df
y_df[7, 1] <- values[1]     # rank one, saturated
y_df[8, ] <- values         # complete control, followed by an empty row
for (strict in c(FALSE, TRUE)) {
    fit <- quickmaffs_glmm(y_df, x_df, c(0,1), id_df, require_obs_estimable = strict)
    masked <- c(TRUE, TRUE, TRUE, TRUE, FALSE, strict, TRUE, FALSE, TRUE)
    stopifnot(identical(fit$status, as.integer(masked)),
              all(attr(fit, "diag")$iterations[masked] == 0L),
              all(is.na(fit$delta[masked])), all(is.na(fit$se[masked])),
              all(is.na(fit$df[masked])), all(is.na(fit$t_stat[masked])),
              all(fit$p_bh[masked] == 1), all(fit$p_fwer[masked] == 1),
              isTRUE(all.equal(fit$q_bh, p.adjust(fit$p_bh, "BH"))),
              all(is.finite(fit$se[!masked]) & fit$se[!masked] > 0), fit$delta[8] > 1)
    rec <- quickmaffs_receipt(fit, 1L, verify_r = TRUE)
    stopifnot(rec$verified, rec$verification_scope == "glmm_masked")
}
