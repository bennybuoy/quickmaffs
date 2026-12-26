/*
 * qm_continuous.h — Pure-C99 native ABI for the QuickMAFFS v1.2 continuous
 * WLS / Huber-M / geometric-voom / clustered-CR2 engine (Lane 2).
 *
 * All matrices are row-major float64. All functions return 0 on success and a
 * non-zero status code on invalid arguments or allocation failure. NaN handling
 * follows the Python reference implementation in quickmaffs/continuous.py
 * exactly (missing values are NaN; non-positive weights mask observations).
 *
 * Compiled as: gcc -std=c99 -O3 -Wall -Wextra -Werror -fPIC -shared -fopenmp
 *              native/quickmaffs_continuous.c -lm -o native/libquickmaffs_continuous.so
 *
 * Usable from both libquickmaffs_continuous.so (ctypes) and r/src/interface.c.
 */
#ifndef QM_CONTINUOUS_H
#define QM_CONTINUOUS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Optional thread-count override (no-op when OpenMP is unavailable or n <= 0). */
int qm_continuous_set_threads(int n_threads);

/* ---------------------------------------------------------------------------
 * Robinson & Oshlack (2010) TMM normalization factors.
 * counts: (G, N) non-negative counts. out_f: (N,) multiplicative factors with
 * geometric mean 1.0 over positive-library samples (1.0 elsewhere).
 * ------------------------------------------------------------------------- */
int qm_tmm_norm_factors_c(const double *counts, int64_t G, int64_t N,
                          double logratio_trim, double sum_trim, double a_cutoff,
                          double *out_f);

/* ---------------------------------------------------------------------------
 * Half-Sample Mode centering of a log2 abundance matrix (NaN allowed).
 * M: (G, N). out_norm: (G, N) centered matrix. out_shifts: (N,) median-zero
 * sample shifts. Replicates quickmaffs.scale.mode_center_log2(return_shifts=True).
 * ------------------------------------------------------------------------- */
int qm_mode_center_log2_c(const double *M, int64_t G, int64_t N, double min_obs_frac,
                          double *out_norm, double *out_shifts);

/* ---------------------------------------------------------------------------
 * Law et al. (2014) voom-class mean-variance LOWESS precision weights.
 * E: (G, N) log2-CPM matrix (masked rows are entirely NaN).
 * valid_e: (G,) int8 mask of usable rows. Q_des: (N, r) orthonormal design
 * basis. Exactly one of L_eff_1d (N,) / L_eff_2d (G, N) must be non-NULL.
 * out_W: (G, N) precision weights (1.0 on invalid rows).
 * ------------------------------------------------------------------------- */
int qm_voom_weights_c(const double *E, const int8_t *valid_e, int64_t G, int64_t N,
                      const double *Q_des, int64_t r, double df_v,
                      const double *L_eff_1d, const double *L_eff_2d,
                      double *out_W);

/* ---------------------------------------------------------------------------
 * Unclustered per-gene WLS + adaptive Donoho-Johnstone Huber Proposal 2 IRLS
 * + local Huber-bread guard + exact (X^T W_g X)^{-1} contrast covariance.
 *
 * Y: (G, N) response (NaN = missing). W: (G, N) weights or NULL (unweighted).
 * X_in: (N, P) raw design (used for per-gene canonicalization of partial rows).
 * C_use: (Q_c, P) contrast matrix in original coordinates.
 * Q_des: (N, r) full-design orthonormal basis (NULL when r == 0).
 * C_q: (Q_c, r) contrasts in Q-coordinates. est_mask: (Q_c,) int8 estimability.
 * back_proj: (r, P) min-norm back-projection. H_ols: (N,) OLS leverage.
 * v_c_ols: (Q_c,) OLS contrast variance factors.
 * comp_idx / n_comp: complete-row indices; part_idx / n_part: partial-row indices.
 * huber_adaptive / ch_explicit: Huber tuning ("adaptive" or explicit c, maybe inf).
 *
 * Outputs (all pre-initialized by the caller to the Python defaults):
 *   beta_out (G, P), beta_q_out (G, r), s2_raw (G), df_res_g (G),
 *   v_c_mat (G, Q_c), testable_g (G, Q_c) int8, G_inv_out (G, r, r).
 * Partial-row fit data for the omnibus F test (buffers sized n_part, may be NULL
 * when n_part == 0): part_Cqo (n_part, Q_c, r_max), part_est (n_part, Q_c) int8,
 *   part_bq (n_part, r_max), part_Ginv (n_part, r_max, r_max),
 *   part_r (n_part,) int64, part_ok (n_part,) int8 (1 = row was fitted).
 * ------------------------------------------------------------------------- */
int qm_continuous_wls_huber_batch_c(
    const double *Y, const double *W, const double *X_in, const double *C_use,
    const double *Q_des, const double *C_q, const int8_t *est_mask,
    const double *back_proj, const double *H_ols, const double *v_c_ols,
    int64_t G, int64_t N, int64_t P, int64_t r, int64_t Q_c, double df_full,
    int huber_adaptive, double ch_explicit,
    const int64_t *comp_idx, int64_t n_comp,
    const int64_t *part_idx, int64_t n_part, int64_t r_max,
    double *beta_out, double *beta_q_out, double *s2_raw, double *df_res_g,
    double *v_c_mat, int8_t *testable_g, double *G_inv_out,
    double *part_Cqo, int8_t *part_est, double *part_bq, double *part_Ginv,
    int64_t *part_r, int8_t *part_ok);

/* ---------------------------------------------------------------------------
 * Exact per-feature weighted omnibus F statistic on complete rows.
 * beta_q: (G, r) fitted Q-coordinates; G_inv: (G, r, r) WLS bread inverses.
 * comp_idx: (n_comp,) complete-row indices. U_C: (q_eff, r) orthonormal row
 * basis of the estimable contrasts. s2_post / df_post: (G,) post-EB scale/df.
 * out_f: (n_comp,) F statistics (NaN where not computable).
 * ------------------------------------------------------------------------- */
int qm_continuous_omnibus_f_c(const double *beta_q, const double *G_inv,
                              const int64_t *comp_idx, int64_t n_comp,
                              const double *U_C, int64_t q_eff, int64_t r,
                              const double *s2_post, const double *df_post,
                              double *out_f);

/* ---------------------------------------------------------------------------
 * Clustered path: weighted-mean shift-invariant centering + leverage-
 * studentized weighted Huber Proposal 2 IRLS producing W_tot_eff = w_o * wh_o
 * and the centered matrix Y_c (Carbon Bug #1 fix), for feeding the exact
 * Bell-McCaffrey CR2 evaluation.
 *
 * Y_cr2: (G, N) response with masked entries as NaN. weights: (G, N) >= 0.
 * X_in: (N, P) design. beta_intercept_vec: (P,) vector with X @ b == 1_N, or
 * NULL when 1_N is not in col(X). ch_w: Huber c (inf disables Huber).
 * Outputs: Y_w_centered (G, N), W_tot_eff (G, N), y_shift_w (G,).
 * ------------------------------------------------------------------------- */
int qm_continuous_cr2_huber_batch_c(const double *Y_cr2, const double *weights,
                                     const double *X_in,
                                     const double *beta_intercept_vec,
                                     int64_t G, int64_t N, int64_t P,
                                     double ch_w,
                                     double *Y_w_centered, double *W_tot_eff,
                                     double *y_shift_w);

#ifdef __cplusplus
}
#endif

#endif /* QM_CONTINUOUS_H */
