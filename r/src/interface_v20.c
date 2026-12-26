#include "interface_v20.h"
#include "qm_continuous.h"
#include "qm_glmm_eb.h"
#include "qm_robust_eb.h"

SEXP r_robust_eb(SEXP s2, SEXP df, SEXP tails, SEXP prior) {
  int n = length32(s2);
  /* The native mergesort doubles a signed run width. */
  if (n > INT_MAX / 2 + 1)
    Rf_error("Too many variances for robust EB");
  double *t = finite_vec(tails, 2), *p = finite_vec(prior, 2);
  if (t[0] <= 0 || t[1] <= 0 || t[0] + t[1] >= 1 || p[0] <= 0 || p[1] < p[0])
    Rf_error("Invalid winsor tails or prior limits");
  const char *names[] = {"d0", "s02", "d0_eff", "prob_outlier"};
  SEXP ans = PROTECT(RESULTS(names));
  checked(qm_fit_f_dist_robustly_c(vec(s2, n), vec(df, n), n, t[0], t[1], p[0],
                                   p[1], out_d(ans, 0, 1), out_d(ans, 1, 1),
                                   out_d(ans, 2, n), out_d(ans, 3, n)));
  UNPROTECT(1);
  return ans;
}

SEXP r_treat_p(SEXP lfc, SEXP se, SEXP df, SEXP threshold, SEXP shift) {
  int n = length32(lfc);
  double tau = number(threshold);
  if (tau < 0)
    Rf_error("Negative threshold");
  SEXP ans = PROTECT(Rf_allocVector(REALSXP, n));
  checked(qm_mccarthy_smyth_treat_p_batch_c(vec(lfc, n), vec(se, n), vec(df, n),
                                            n, tau, number(shift), REAL(ans),
                                            0));
  UNPROTECT(1);
  return ans;
}

SEXP r_contrast_arm_leverage(SEXP design, SEXP contrast) {
  Matrix x = finite_mat(design, 0, 0), c = finite_mat(contrast, 0, x.cols);
  product(x.cols, x.cols);
  double h = qm_contrast_arm_leverage_c(x.data, x.rows, x.cols, c.data, c.rows);
  if (!R_FINITE(h))
    Rf_error("Leverage calculation failed");
  return Rf_ScalarReal(h);
}

SEXP r_tmm_norm_factors(SEXP counts, SEXP logtrim, SEXP sumtrim, SEXP cutoff) {
  Matrix y = finite_mat(counts, 0, 0);
  double a = number(logtrim), b = number(sumtrim);
  if (a < 0 || a >= .5 || b < 0 || b >= .5)
    Rf_error("Trim must be in [0, 0.5)");
  for (int i = 0; i < y.rows * y.cols; i++)
    if (y.data[i] < 0)
      Rf_error("Negative counts");
  SEXP ans = PROTECT(Rf_allocVector(REALSXP, y.cols));
  checked(qm_tmm_norm_factors_c(y.data, y.rows, y.cols, a, b, number(cutoff),
                                REAL(ans)));
  UNPROTECT(1);
  return ans;
}

SEXP r_mode_center_log2(SEXP values, SEXP fraction) {
  Matrix y = mat(values, 0, 0);
  double f = number(fraction);
  if (f < 0 || f > 1)
    Rf_error("Invalid observation fraction");
  const char *names[] = {"norm", "shifts"};
  SEXP ans = PROTECT(RESULTS(names));
  checked(qm_mode_center_log2_c(y.data, y.rows, y.cols, f,
                                out_d(ans, 0, length32(values)),
                                out_d(ans, 1, y.cols)));
  UNPROTECT(1);
  return ans;
}

SEXP r_voom_weights(SEXP values, SEXP basis, SEXP libs) {
  Matrix y = mat(values, 0, 0), q = finite_mat(basis, y.cols, 0);
  int g = y.rows, n = y.cols;
  if (q.cols >= n)
    Rf_error("No residual df");
  double *l1 = NULL, *l2 = NULL;
  if (Rf_isMatrix(libs))
    l2 = finite_mat(libs, g, n).data;
  else
    l1 = finite_vec(libs, n);
  const double *lib = l1 ? l1 : l2;
  int len = length32(libs);
  for (int i = 0; i < len; i++)
    if (lib[i] <= 0)
      Rf_error("Nonpositive library size");
  int8_t *valid = TEMP(g, int8_t);
  for (int i = 0; i < g; i++) {
    valid[i] = 1;
    for (int j = 0; j < n; j++)
      if (!R_FINITE(y.data[i * n + j]))
        valid[i] = 0;
  }
  SEXP ans = PROTECT(Rf_allocVector(REALSXP, length32(values)));
  checked(qm_voom_weights_c(y.data, valid, g, n, q.data, q.cols, n - q.cols, l1,
                            l2, REAL(ans)));
  UNPROTECT(1);
  return ans;
}

SEXP r_continuous_wls_huber(SEXP values, SEXP design, SEXP contrast,
                            SEXP weights, SEXP basis, SEXP back, SEXP projected,
                            SEXP tuning) {
  Matrix y = mat(values, 0, 0), x = finite_mat(design, y.cols, 0),
         c = finite_mat(contrast, 0, x.cols);
  int g = y.rows, n = y.cols, p = x.cols, k = c.rows;
  product(p, p); /* canonicalisation scratch */
  Matrix q = finite_mat(basis, n, 0);
  int r = q.cols, m = p < n ? p : n;
  if (r > m || r >= n)
    Rf_error("Invalid design rank");
  Matrix bp = finite_mat(back, r, p), cq = finite_mat(projected, k, r);
  double *w = weights == R_NilValue ? NULL : finite_mat(weights, g, n).data;
  int adaptive = tuning == R_NilValue;
  double ch = adaptive ? 0 : *vec(tuning, 1);
  if (!adaptive && !(ch > 0))
    Rf_error("Huber tuning must be positive");
  int64_t *full = TEMP(g, int64_t), *part = TEMP(g, int64_t);
  int nf = 0, np = 0;
  for (int i = 0; i < g; i++) {
    int ok = 1;
    for (int j = i * n; j < (i + 1) * n; j++) {
      if (w && w[j] < 0)
        Rf_error("Negative weight");
      if (!R_FINITE(y.data[j]) || (w && w[j] == 0))
        ok = 0;
    }
    if (ok)
      full[nf++] = i;
    else
      part[np++] = i;
  }
  double *hat = DOUBLES(n), *v = DOUBLES(k);
  int8_t *est = TEMP(k, int8_t);
  for (int i = 0; i < n; i++) {
    hat[i] = 0;
    for (int j = 0; j < r; j++)
      hat[i] += q.data[i * r + j] * q.data[i * r + j];
  }
  for (int i = 0; i < k; i++) {
    v[i] = 0;
    for (int j = 0; j < r; j++)
      v[i] += cq.data[i * r + j] * cq.data[i * r + j];
    est[i] = v[i] > 0;
  }
  const char *names[] = {"beta_out", "s2_raw", "df_res_g", "v_c_mat",
                         "testable_g"};
  SEXP ans = PROTECT(RESULTS(names));
  int gk = product(g, k), pk = product(np, k), pm = product(np, m);
  int8_t *ok = TEMP(gk, int8_t);
  memset(ok, 0, gk);
  double *df = out_d(ans, 2, g);
  memset(df, 0, sizeof(double) * (size_t)g);
  checked(qm_continuous_wls_huber_batch_c(
      y.data, w, x.data, c.data, q.data, cq.data, est, bp.data, hat, v, g, n, p,
      r, k, n - r, adaptive, ch, full, nf, part, np, m,
      out_d(ans, 0, product(g, p)), DOUBLES(product(g, r)), out_d(ans, 1, g),
      df, out_d(ans, 3, gk), ok, DOUBLES(product(product(g, r), r)),
      DOUBLES(product(pk, m)), TEMP(pk, int8_t), DOUBLES(pm),
      DOUBLES(product(pm, m)), TEMP(np, int64_t), TEMP(np, int8_t)));
  int *test = out_i(ans, 4, gk);
  for (int i = 0; i < gk; i++)
    test[i] = ok[i];
  UNPROTECT(1);
  return ans;
}

static double *eb_options(SEXP opts) {
  double *v = finite_vec(opts, 4);
  for (int i = 0; i < 3; i++)
    if (v[i] != 0 && v[i] != 1)
      Rf_error("Invalid EB switch");
  if (v[3] < .1)
    Rf_error("Invalid prior df cap");
  return v;
}

SEXP r_glmm_eb_fit(SEXP values, SEXP design, SEXP contrast, SEXP cluster,
                   SEXP opts) {
  Matrix y = mat(values, 0, 0), x = finite_mat(design, y.cols, 0);
  // The kernel treats non-finite entries as missing. Only NA and NaN qualify.
  int size = length32(values);
  for (int i = 0; i < size; i++)
    if (isinf(y.data[i]))
      Rf_error("Y must not contain infinite values (NA and NaN are allowed)");
  int f = y.rows, n = y.cols, p = x.cols, g;
  int *id = labels(cluster, n, &g);
  if (p > QM_GLMM_EB_MAX_P || p >= n || g < 2)
    Rf_error("Invalid design or clusters");
  double *c = finite_vec(contrast, p), *opt = eb_options(opts);
  int fg = product(f, g), fp = product(f, p);
  double *cq = DOUBLES(p), *scale = DOUBLES(f), *qb = DOUBLES(product(fg, p)),
         *wt = DOUBLES(product(fp, p)), *yt = DOUBLES(fp), *yb = DOUBLES(fg),
         *m = DOUBLES(fg), *no = DOUBLES(f), *go = DOUBLES(f), *nw = DOUBLES(f),
         *nb = DOUBLES(f), *mb = DOUBLES(f), *sw = DOUBLES(f), *sb = DOUBLES(f);
  int *has = TEMP(fg, int), *rank = TEMP(f, int);
  checked(qm_glmm_eb_reml_batch_c(f, n, p, g, y.data, x.data, c, id, cq, scale,
                                  qb, wt, yt, yb, m, has, no, go, nw, nb, mb,
                                  sw, sb, rank));
  for (int i = 1; i < f; i++)
    scale[i] = scale[0];
  const char *names[] = {
      "delta",    "se",     "df",           "t_stat",        "p_bh",
      "q_bh",     "status", "var_residual", "var_cluster_1", "d0_w_vec",
      "d0_b_vec", "s0_w",   "s0_b",         "d0_within",     "d0_between"};
  SEXP ans = PROTECT(RESULTS(names));
  checked(qm_glmm_eb_fit_batch_c(
      f, p, g, qb, wt, yt, yb, m, has, no, go, nw, nb, mb, sw, sb, rank, cq,
      scale, opt[0], opt[1], opt[2], opt[3], .1, .05, .10, .5, out_d(ans, 0, f),
      out_d(ans, 1, f), out_d(ans, 2, f), out_d(ans, 3, f), out_d(ans, 4, f),
      out_d(ans, 5, f), out_i(ans, 6, f), out_d(ans, 7, f), out_d(ans, 8, f),
      out_d(ans, 9, f), out_d(ans, 10, f), out_d(ans, 11, f), out_d(ans, 12, f),
      out_d(ans, 13, 1), out_d(ans, 14, 1)));
  UNPROTECT(1);
  return ans;
}

SEXP r_glmm_pair_eb(SEXP values, SEXP pred, SEXP cluster, SEXP covars,
                    SEXP opts) {
  Matrix y = finite_mat(values, 0, 0), x = finite_mat(pred, y.rows, y.cols);
  int k = y.rows, n = y.cols, g;
  int *id = labels(cluster, n, &g);
  Matrix w = {0};
  if (covars != R_NilValue)
    w = finite_mat(covars, n, 0);
  if (w.cols > QM_GLMM_EB_MAX_P - 2 || w.cols >= n ||
      n > (INT_MAX - w.cols - 1) / 2)
    Rf_error("Invalid covariates or pair workspace size");
  product(product(k, g), w.cols + 2);
  product(product(k, w.cols + 2), w.cols + 2);
  double *opt = eb_options(opts);
  const char *names[] = {
      "beta",       "se",     "df",           "t_stat",      "p_bh",
      "q_bh",       "status", "var_residual", "var_cluster", "d0_within",
      "d0_between", "s0_w",   "s0_b"};
  SEXP ans = PROTECT(RESULTS(names));
  int *status = out_i(ans, 6, k);
  int rc = qm_glmm_pair_eb_batch_c(
      k, n, g, w.cols, y.data, x.data, w.data, id, opt[0], opt[1], opt[2],
      opt[3], .1, .05, .10, .5, out_d(ans, 0, k), out_d(ans, 1, k),
      out_d(ans, 2, k), out_d(ans, 3, k), out_d(ans, 4, k), out_d(ans, 5, k),
      status, out_d(ans, 7, k), out_d(ans, 8, k), out_d(ans, 9, 1),
      out_d(ans, 10, 1), out_d(ans, 11, k), out_d(ans, 12, k));
  if (rc == QM_GLMM_EB_RESIDUAL_FLOOR) {
    for (int i = 0; i < k; i++)
      status[i] = 1;
  } else
    checked(rc);
  UNPROTECT(1);
  return ans;
}
