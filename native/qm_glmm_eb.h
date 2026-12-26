#ifndef QM_GLMM_EB_H
#define QM_GLMM_EB_H

/*
 * QuickMAFFS v1.2 Lane 3 — pure ISO C99 + OpenMP native port of the
 * zero-SciPy GLMM-EB engine (quickmaffs/glmm_eb.py):
 *
 *   - per-feature random-intercept FWL-REML / Henderson Method III
 *     variance-component estimation on observed-row subsets,
 *   - stratified Phipson-Smyth (2016) Winsorized log-F robust empirical
 *     Bayes moderation of both variance components,
 *   - exact GLS beta_hat with Kenward-Roger (1997) small-sample covariance
 *     inflation Phi_KR = Phi + 2 Phi Lambda Phi and posterior
 *     Fisher-information Satterthwaite df with finite-cluster cap,
 *   - pair-wise Multiome E2G designs (per-pair predictor + shared covariates),
 *   - exact two-sided Student-t p-values (TOMS 708 incomplete beta) and
 *     full-family Benjamini-Hochberg q-values.
 *
 * All arrays are row-major float64 unless noted.  NaN in Y marks missing
 * observations (MAR).  P <= 64 is enforced by the Python wrapper.
 *
 * Return codes (all three entry points):
 *    0  success
 *    1  (pair entry only) observed residual floor: U < P + 4 — caller must
 *       return the all-NaN / status=1 result dict without raising
 *   -1  design matrix or contrast contains non-finite values
 *   -2  design matrix contains an all-zero column
 *   -3  design matrix is rank deficient
 *   -4  contrast vector is zero
 *   -5  (pair entry only) too many covariates: P >= U
 *   -6  (pair entry only) fewer than 2 clusters with >= 2 units each
 *   -7  invalid cluster codes or empty pair cluster
 *   -99 internal error (allocation failure)
 */

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QM_GLMM_EB_MAX_P 64

/* Error / status codes shared by the three entry points. */
#define QM_GLMM_EB_OK 0
#define QM_GLMM_EB_RESIDUAL_FLOOR 1
#define QM_GLMM_EB_ERR_NONFINITE_DESIGN (-1)
#define QM_GLMM_EB_ERR_ZERO_COLUMN (-2)
#define QM_GLMM_EB_ERR_RANK_DEFICIENT (-3)
#define QM_GLMM_EB_ERR_ZERO_CONTRAST (-4)
#define QM_GLMM_EB_ERR_TOO_MANY_COVARIATES (-5)
#define QM_GLMM_EB_ERR_CLUSTERS (-6)
#define QM_GLMM_EB_ERR_CLUSTER_INDEX (-7)
#define QM_GLMM_EB_ERR_INTERNAL (-99)

/*
 * Stage A — per-gene FWL-REML / Henderson-III sufficient statistics and
 * variance components (OpenMP over genes).
 *
 * Computes, per gene f = 0..F-1, on the observed-row subset of Y[f]:
 *   Q_bar   (F, G, P)  cluster means of the orthonormalized design columns
 *   W_tot   (F, P, P)  within-cluster Gram matrix (symmetrized)
 *   YtQt    (F, P)     within-cluster response projections
 *   Y_bar   (F, G)     cluster mean responses (0 where cluster unobserved),
 *                   relative to the first observed value for shift-invariant
 *                   contrasts with an intercept in the design span
 *   m_fc    (F, G)     observed counts per cluster
 *   has_cl  (F, G)     int 0/1 cluster-observed mask
 *   N_obs, G_obs (F,)  observed sample / cluster counts
 *   nu_w, nu_b   (F,)  exact within / between residual degrees of freedom
 *   m_B     (F,)       Henderson Method III effective cluster size
 *   msw, msb (F,)      unbiased mean squares (NaN where untestable)
 *   full_rank (F,)     int 0/1: rank + 4-df residual floor (N_obs >= P + 4,
 *                      G_obs >= 2) passed
 * plus the shared orthonormal contrast c_q (P,) and its scale.
 *
 * The design orthonormalization (column-equilibrated Householder QR of X,
 * contrast solve R^T w = c_eq) is performed here once per call; the exact
 * ValueError conditions of the Python reference map to return codes
 * -1..-4 above.
 */
int qm_glmm_eb_reml_batch_c(
    int F, int N, int P, int G,
    const double *Y,        /* (F, N) response, NaN = missing */
    const double *X,        /* (N, P) fixed-effect design */
    const double *contrast, /* (P,)     contrast vector */
    const int *cl_inv,      /* (N,)     cluster codes in [0, G) */
    double *c_q_out,        /* (P,)     shared orthonormal contrast (out) */
    double *scale_out,      /* (1,)     contrast scale (out) */
    double *Q_bar,          /* (F, G, P) out */
    double *W_tot,          /* (F, P, P) out */
    double *YtQt,           /* (F, P)     out */
    double *Y_bar,          /* (F, G)     out */
    double *m_fc,           /* (F, G)     out */
    int *has_cl,            /* (F, G)     out */
    double *N_obs,          /* (F,)       out */
    double *G_obs,          /* (F,)       out */
    double *nu_w,           /* (F,)       out */
    double *nu_b,           /* (F,)       out */
    double *m_B,            /* (F,)       out */
    double *msw,            /* (F,)       out (NaN if untestable) */
    double *msb,            /* (F,)       out (NaN if untestable) */
    int *full_rank          /* (F,)       out */
);

/*
 * Stage B+C+D — stratified Phipson-Smyth robust EB moderation of
 * (sigma^2, df_w) and (V_B, df_b), exact GLS + Kenward-Roger SE, posterior
 * Satterthwaite df with finite-cluster identifiability cap, two-sided
 * Student-t p-values and full-family BH q-values (OpenMP over genes for
 * the per-gene KR stage; the across-gene EB / BH stages are serial).
 *
 * Consumes the Stage A outputs.  scale is per-gene (F,) (the single-design
 * path broadcasts one scalar).  c_q is the shared (P,) orthonormal contrast.
 *
 * EB parameters mirror fit_smyth_eb_robust / run_glmm_reml_eb exactly:
 *   eb_moderate  0 -> unmoderated REML + KR bypass (d0_w = d0_b = 0)
 *   eb_trend     0/1 -> df-centered Winsorized log-MSB trend on
 *                   log(sig2_post) (+ log(m_B) when unbalanced)
 *   eb_robust    0/1 -> Winsorized log-F moment matching + BH-calibrated
 *                   upper-tail outlier attenuation of d0_g
 *   d0_cap, d0_min           prior-df bounds
 *   win_lo, win_hi           Winsorization tail probabilities
 *   outlier_fdr              BH threshold for outlier attenuation (0 disables)
 *
 * Outputs (all (F,) unless noted):
 *   delta, se, df_out, t_stat, p_bh, q_bh, status (int; 0 = testable)
 *   var_residual, var_cluster_1   moderated variance components masked by
 *                                 status == 0 (NaN elsewhere)
 *   d0_w_vec, d0_b_vec       per-feature prior df (outlier-attenuated)
 *   s0_w, s0_b               per-feature prior scales (for medians)
 *   d0_w_global, d0_b_global scalar prior df estimates
 */
int qm_glmm_eb_fit_batch_c(
    int F, int P, int G,
    const double *Q_bar, const double *W_tot, const double *YtQt,
    const double *Y_bar, const double *m_fc, const int *has_cl,
    const double *N_obs, const double *G_obs,
    const double *nu_w, const double *nu_b, const double *m_B,
    const double *msw, const double *msb, const int *full_rank,
    const double *c_q, const double *scale,
    int eb_moderate, int eb_trend, int eb_robust,
    double d0_cap, double d0_min, double win_lo, double win_hi,
    double outlier_fdr,
    double *delta, double *se, double *df_out, double *t_stat,
    double *p_bh, double *q_bh, int *status,
    double *var_residual, double *var_cluster_1,
    double *d0_w_vec, double *d0_b_vec,
    double *s0_w, double *s0_b,
    double *d0_w_global, double *d0_b_global
);

/*
 * Pair-wise Multiome E2G engine (OpenMP over pairs) — full pipeline in one
 * call: per-pair design construction (shared covariate basis Qw from the
 * column-equilibrated SVD rank of [1, W_cov], per-pair orthogonalized
 * predictor u_k), exact FWL-REML / Henderson-III components, stratified
 * robust EB, Kenward-Roger SE/df, two-sided t p-values and full-family BH.
 *
 *   Y       (K, U) pair outcomes (must be finite)
 *   Xp      (K, U) pair-specific predictors (must be finite)
 *   W_cov   (U, C_cov) shared covariates, or NULL when C_cov == 0
 *   cl_inv  (U,)   cluster codes in [0, G)
 *
 * Returns QM_GLMM_EB_RESIDUAL_FLOOR (1) when U < P + 4 (caller returns the
 * all-NaN status=1 dict), QM_GLMM_EB_ERR_TOO_MANY_COVARIATES (-5) when
 * P >= U, QM_GLMM_EB_ERR_CLUSTERS (-6) when fewer than 2 clusters have
 * >= 2 units — matching the Python reference raise/return order exactly.
 *
 * Outputs (all (K,) unless noted): beta, se, df_out, t_stat, p_bh, q_bh,
 * status (int), var_residual / var_cluster (masked by status == 0),
 * d0_within / d0_between (scalars), s0_w / s0_b (per-pair prior scales).
 */
int qm_glmm_pair_eb_batch_c(
    int K, int U, int G, int C_cov,
    const double *Y, const double *Xp, const double *W_cov,
    const int *cl_inv,
    int eb_moderate, int eb_trend, int eb_robust,
    double d0_cap, double d0_min, double win_lo, double win_hi,
    double outlier_fdr,
    double *beta, double *se, double *df_out, double *t_stat,
    double *p_bh, double *q_bh, int *status,
    double *var_residual, double *var_cluster,
    double *d0_within, double *d0_between,
    double *s0_w, double *s0_b
);

#ifdef __cplusplus
}
#endif

#endif /* QM_GLMM_EB_H */
