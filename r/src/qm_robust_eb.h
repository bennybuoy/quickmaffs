/* qm_robust_eb.h - Clean C99 C-ABI header for libquickmaffs_robust_eb.so
 *
 * Pure ISO C99 + OpenMP native port of QuickMAFFS v1.2:
 *   - Phipson-Smyth (2016) robust empirical-Bayes scaled-F variance moderation
 *     (qm_fit_f_dist_robustly_c), ported from quickmaffs/huber_nb.py
 *     (phipson_smyth_eb_parameters) at commit a531196.
 *   - McCarthy-Smyth (2009) composite-null TREAT p-values
 *     (qm_mccarthy_smyth_treat_p_c / qm_mccarthy_smyth_treat_p_batch_c),
 *     ported from quickmaffs/continuous.py (mccarthy_smyth_treat_p) for the
 *     exact gamma_scale == 0 Student-t path.
 *   - GL(P)/S_N-invariant Kish contrast arm leverage
 *     (qm_contrast_arm_leverage_c / qm_max_design_leverage_c), ported from
 *     quickmaffs/huber_nb.py (_contrast_effective_arm_leverage /
 *     _max_design_leverage).
 *
 * Usable from both the Python ctypes loader (quickmaffs/_native_robust_eb.py)
 * and the native R package bindings (r/src/interface.c).  Zero external
 * dependencies beyond standard C99 <math.h> and <omp.h>.
 *
 * All arrays are contiguous row-major float64.  All functions are
 * thread-safe (no global mutable state).
 */
#ifndef QM_ROBUST_EB_H
#define QM_ROBUST_EB_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------------------
 * Phipson-Smyth (2016) robust EB scaled-F variance moderation.
 *
 * Fits the winsorised log-F moment model of Phipson, Lee, Majewski,
 * Alexander & Smyth (2016, Ann. Appl. Stat. 10(2):946-963) to per-feature
 * variance ratios x[g] with residual degrees of freedom df[g], returning
 * the global prior df d0, prior scale s0^2, and per-feature robust
 * posterior prior df d0_eff[g] (= df2_shrunk) with outlier probabilities.
 *
 * Parameters
 *   x, df        : length-n input arrays (variance ratios / variances and
 *                  residual df).  Non-finite x, negative x, non-finite df,
 *                  or df <= 1e-6 entries are excluded exactly as in the
 *                  Python reference (scatter-back semantics preserved).
 *   n            : number of features (may be 0).
 *   winsor_lo    : lower winsor tail probability p_lo (e.g. 0.05).
 *   winsor_hi    : upper winsor tail probability p_hi (e.g. 0.10).
 *   prior_lo     : lower clip for s0^2 (e.g. 0.01).
 *   prior_hi     : upper clip for s0^2 (e.g. 100.0).
 *   d0_out       : output scalar prior df (may be +inf on the chi-squared
 *                  branch, mirroring the Python reference).
 *   s02_out      : output scalar prior scale s0^2.
 *   d0_eff_out   : output length-n array of per-feature robust posterior
 *                  prior df (df2_shrunk); entries for excluded inputs are
 *                  filled with d0 exactly as in the Python reference.
 *   prob_out_out : output length-n array of per-feature outlier
 *                  probabilities; excluded inputs get 0.0.
 *
 * Returns 0 on success, 1 on allocation failure.
 * ------------------------------------------------------------------------- */
int qm_fit_f_dist_robustly_c(
    const double *x, const double *df, int n,
    double winsor_lo, double winsor_hi,
    double prior_lo, double prior_hi,
    double *d0_out, double *s02_out,
    double *d0_eff_out, double *prob_out_out);

/* ---------------------------------------------------------------------------
 * McCarthy-Smyth (2009) composite-null TREAT p-value, scalar.
 *
 * Exact p-value for H0: |theta| <= tau with theta = lfc_log2 + mu_scale_shift
 * and tau = lfc_threshold >= 0, under the gamma_scale == 0 Student-t model:
 *
 *   p = P(s*T_df >= |theta| - tau) + P(s*T_df >= |theta| + tau)
 *
 * computed cancellation-free via the regularized incomplete beta
 * I_x(df/2, 1/2).  At tau == 0 this reduces exactly to the two-sided
 * Student-t p-value.  Matches R limma::treat to < 1e-13.
 *
 * The C ABI implements the exact gamma_scale == 0 path only; callers needing
 * the analytical Gaussian scale-uncertainty convolution (gamma_scale > 0)
 * must use the Python reference implementation.  Invalid inputs (NaN
 * lfc/se/df, se < 0, df <= 0) return NaN exactly as the Python reference;
 * se == 0 returns 0.0 when |theta| > tau and 1.0 otherwise.
 * ------------------------------------------------------------------------- */
double qm_mccarthy_smyth_treat_p_c(
    double lfc_log2, double se_log2, double df,
    double lfc_threshold, double mu_scale_shift);

/* ---------------------------------------------------------------------------
 * OpenMP batch version of qm_mccarthy_smyth_treat_p_c over flat arrays.
 *
 *   lfc, se, df : length-n input arrays.
 *   n           : number of elements (may be 0).
 *   p_out       : output length-n array of TREAT p-values (NaN where the
 *                 scalar function returns NaN).
 *   n_threads   : requested OpenMP thread count (<= 0 uses the runtime
 *                 default / OMP_NUM_THREADS).
 *
 * Returns 0 on success.  Per-element results are independent of the thread
 * count (bit-identical across n_threads).
 * ------------------------------------------------------------------------- */
int qm_mccarthy_smyth_treat_p_batch_c(
    const double *lfc, const double *se, const double *df, int n,
    double lfc_threshold, double mu_scale_shift,
    double *p_out, int n_threads);

/* ---------------------------------------------------------------------------
 * Strictly GL(P)- and S_N-invariant max hat-matrix leverage
 * max_i (X (X^T X)^+ X^T)_{ii} for the row-major n_rows x n_cols design X.
 *
 * Columns are equilibrated by their max absolute value before an economical
 * SVD; the numerical rank uses tol = s_max * eps * max(n_rows, n_cols)
 * exactly as the Python reference.  Returns 1.0 for empty designs and 0.0
 * for all-zero designs, matching _max_design_leverage.
 * ------------------------------------------------------------------------- */
double qm_max_design_leverage_c(const double *X, int n_rows, int n_cols);

/* ---------------------------------------------------------------------------
 * Strictly GL(P)/S_N/contrast-scale-invariant effective arm leverage along
 * the tested contrast(s), matching _contrast_effective_arm_leverage.
 *
 *   X           : row-major n_rows x n_cols design matrix.
 *   C           : row-major n_contrasts x n_cols contrast matrix (may be
 *                 NULL when n_contrasts == 0).
 *   n_contrasts : number of contrast rows; 0 (or NULL C) falls back to
 *                 qm_max_design_leverage_c(X), as does an empty or
 *                 width-mismatched contrast matrix or when no contrast row
 *                 yields a valid dual vector.
 *
 * For each valid contrast row the unit-norm dual vector d = Q c_q / ||c_q||
 * (Q orthonormal basis of col(X), c_q = V^T c / s) is formed and the Kish
 * effective arm size n_arm_eff = min((sum d_+)^2/||d_+||^2,
 * (sum d_-)^2/||d_-||^2) gives h_c = 1/max(n_arm_eff, 1); one-sided
 * contrasts fall back to ||d||_4^4 / ||d||_2^4.  The maximum h_c across
 * contrast rows is returned.
 * ------------------------------------------------------------------------- */
double qm_contrast_arm_leverage_c(
    const double *X, int n_rows, int n_cols,
    const double *C, int n_contrasts);

#ifdef __cplusplus
}
#endif

#endif /* QM_ROBUST_EB_H */
