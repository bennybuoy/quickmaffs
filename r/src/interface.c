/* R-owned buffers and registered entry points. Protein bindings adapted from
 * ICEMAN 5a59ad48, MIT, copyright 2026 Ben Kamholtz. */
#define R_NO_REMAP
/* R 4.4 uses an anonymous C11 struct in Rcomplex, unused here. */
#define R_LEGACY_RCOMPLEX
#include <R.h>
#include <R_ext/Rdynload.h>
#include <R_ext/Visibility.h>
#include <Rinternals.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "interface_v20.h"

static int scalar(SEXP x, int lo, int hi, const char *name) {
  if (XLENGTH(x) != 1 || !(Rf_isNumeric(x) || Rf_isLogical(x)))
    Rf_error("Expected scalar %s", name);
  double a = Rf_asReal(x);
  if (!R_FINITE(a) || a < lo || a > hi || a != (int)a)
    Rf_error("Invalid %s", name);
  return (int)a;
}
static void *input(SEXP x, SEXPTYPE type, R_xlen_t n, const char *name) {
  if ((SEXPTYPE)TYPEOF(x) != type || XLENGTH(x) != n)
    Rf_error("Invalid type or length for %s", name);
  return type == REALSXP ? (void *)REAL(x) : (void *)INTEGER(x);
}
static void *output(SEXP res, int i, SEXPTYPE type, R_xlen_t n) {
  const size_t width = type == REALSXP ? sizeof(double) : sizeof(int);
  if (n < 0 || n > R_XLEN_T_MAX || (uint64_t)n > SIZE_MAX / width)
    Rf_error("Native output exceeds R allocation limits");
  SEXP x = PROTECT(Rf_allocVector(type, n));
  SET_VECTOR_ELT(res, i, x);
  void *ptr = type == REALSXP ? (void *)REAL(x) : (void *)INTEGER(x);
  /* Some kernels only fill a prefix after duplicate pooling or rank reduction.
   */
  memset(ptr, 0, (size_t)n * width);
  UNPROTECT(1);
  return ptr;
}
static SEXP result(int n, const char **names) {
  SEXP res = PROTECT(Rf_allocVector(VECSXP, n)),
       keys = PROTECT(Rf_allocVector(STRSXP, n));
  for (int i = 0; i < n; ++i)
    SET_STRING_ELT(keys, i, Rf_mkChar(names[i]));
  Rf_setAttrib(res, R_NamesSymbol, keys);
  UNPROTECT(2);
  return res;
}
int ice_bridge_tmt_c(int, int, int, const double *, const int *, const double *,
                     double *, double *);
static SEXP r_bridge_tmt(SEXP yg, SEXP xb, SEXP xc, SEXP y, SEXP arm,
                         SEXP dpc) {
  int g = scalar(yg, 1, INT_MAX, "G"), b = scalar(xb, 1, 4096, "B"),
      c = scalar(xc, 1, 18, "C");
  const char *names[] = {"curves", "out"};
  SEXP res = PROTECT(result(2, names));
  double *d = output(res, 0, REALSXP, 3 * (b + 1));
  double *o = output(res, 1, REALSXP, 12 * (R_xlen_t)g);
  if (ice_bridge_tmt_c(
          g, b, c, input(y, REALSXP, (R_xlen_t)g * b * c, "Y"),
          input(arm, INTSXP, b * c, "arm"),
          dpc == R_NilValue ? NULL : input(dpc, REALSXP, 3 * (b + 1), "dpc"), d,
          o))
    Rf_error("Invalid bridge input or fit failure");
  UNPROTECT(1);
  return res;
}
extern int ice_glmm_c(int, int, int, int, int, int, int, int, int, int,
                      const int *, const int *, const double *, const double *,
                      const double *, const double *, const double *,
                      const double *, double *, double *, double *, int *);

static SEXP r_glmm(SEXP dims, SEXP id, SEXP batch, SEXP y, SEXP x, SEXP c,
                   SEXP z, SEXP curves, SEXP limit) {
  const int *d = input(dims, INTSXP, 9, "dimensions");
  int g = d[0], n = d[1], p = d[2], q = d[3], top = d[6];
  if (g < 1 || n < 2 || p < 1 || p > 64 || q < 1 || q > 3 || top < 0 || top > 2)
    Rf_error("Invalid GLMM dimensions");
  int v = 1 + q + (top != 0);
  R_xlen_t nl = limit == R_NilValue ? 0 : XLENGTH(limit);
  if (limit != R_NilValue && nl != 1 && nl != n)
    Rf_error("Expected one or N limits");
  const char *names[] = {"out", "meta", "dpc", "iterations"};
  SEXP res = PROTECT(result(4, names));
  double *out = output(res, 0, REALSXP, (6 + v) * (R_xlen_t)g);
  double *meta = output(res, 1, REALSXP, 2 + v * v);
  double *fit = output(res, 2, REALSXP, 3 * (R_xlen_t)n);
  int *steps = output(res, 3, INTSXP, g);
  int rc = ice_glmm_c(
      g, n, p, q, d[4], d[5], top, d[7], d[8], (int)nl,
      input(id, INTSXP, n, "cluster_id"),
      top ? input(batch, INTSXP, n, "batch_id") : NULL,
      input(y, REALSXP, (R_xlen_t)g * n, "Y"),
      input(x, REALSXP, (R_xlen_t)n * p, "X"), input(c, REALSXP, p, "contrast"),
      input(z, REALSXP, (R_xlen_t)n * q, "Z"),
      curves == R_NilValue ? NULL
                           : input(curves, REALSXP, 3 * (R_xlen_t)n, "dpc"),
      nl ? input(limit, REALSXP, nl, "limit") : NULL, out, meta, fit, steps);
  if (rc < 0)
    Rf_error(
        "GLMM failed (%d). Check rank, replication, nesting, DPC and limits",
        rc);
  UNPROTECT(1);
  return res;
}

#include "kernels.h"

/* All inputs and results are R-owned. Temporary buffers live for one call. */
#define BUF(n, T) ((T *)R_alloc((n), sizeof(T)))
#define D(n) BUF(n, double)
#define B(n) BUF(n, uint8_t)
#define REAL_IN(x, n) ((double *)input(x, REALSXP, n, #x))
#define INT_IN(x, n) ((int *)input(x, INTSXP, n, #x))
#define OUT(i, n) ((double *)output(res, i, REALSXP, n))

static void check(int rc) {
  if (rc)
    Rf_error("QuickMAFFS kernel failed (%d)", rc);
}
static size_t unit_count(int *id, size_t n) {
  int max = -1;
  for (size_t i = 0; i < n; i++) {
    if (id[i] < 0 || (size_t)id[i] >= n)
      Rf_error("Invalid unit index");
    if (id[i] > max)
      max = id[i];
  }
  return (size_t)max + 1;
}
static SEXP r_bulk(SEXP dims, SEXP y, SEXP x, SEXP c, SEXP groups, SEXP id,
                   SEXP offset, SEXP opts) {
  int *d = INT_IN(dims, 3);
  if (d[0] < 1 || d[1] < 2 || d[2] < 1 || d[2] >= d[1])
    Rf_error("Invalid design");
  size_t g = d[0], n = d[1], p = d[2];
  double *Y = REAL_IN(y, g * n), *X = REAL_IN(x, n * p), *C = REAL_IN(c, p);
  R_xlen_t n_opts = XLENGTH(opts);
  if (n_opts != 5 && n_opts != 6)
    Rf_error("Invalid bulk options length");
  double *o = REAL_IN(opts, n_opts);
  int raw_mode = (n_opts == 6 && o[5] != 0.0);
  int *cl = INT_IN(id, n), *gr = INT_IN(groups, n);
  size_t h = unit_count(cl, n), k = unit_count(gr, n);
  if (h < 2)
    Rf_error("Need at least two independent units");
  const char *names_std[] = {"lfc",    "se",    "t",     "df",   "p",     "valid",
                             "scores", "total", "scale", "star", "offset"};
  const char *names_raw[] = {"lfc",    "se",    "t",     "df",   "p",     "valid",
                             "scores", "total", "scale", "star", "offset",
                             "beta",   "phi",   "phi_raw", "sw", "is_sep", "conv"};
  SEXP res = PROTECT(result(raw_mode ? 17 : 11, raw_mode ? names_raw : names_std));
  double *lfc = OUT(0, g), *se = OUT(1, g), *t = OUT(2, g), *df = OUT(3, g),
         *pv = OUT(4, g);
  double *valid = OUT(5, g), *z = OUT(6, g * h), *total = OUT(7, g),
         *ps = OUT(8, g), *gs = OUT(9, g);
  double *off = OUT(10, n);
  double *beta_o = raw_mode ? OUT(11, g * p) : D(g * p);
  double *phi_o = raw_mode ? OUT(12, g * k) : D(g * k);
  double *phi_raw_o = raw_mode ? OUT(13, g * k) : D(g * k);
  double *sw_o = raw_mode ? OUT(14, n) : D(n);
  double *sep_o = raw_mode ? OUT(15, g) : NULL;
  double *conv_o = raw_mode ? OUT(16, g) : NULL;
  uint8_t *ok = B(g), *conv = B(g);
  int32_t *is_sep = BUF(g, int32_t);
  if (o[4]) {
    check(quickmaffs_fit_tmt_cr2_f64_v3(
        Y, X, C, cl, g, n, p, o[1], 50, 1e-6, 30, 1, beta_o, lfc, se, D(g), t,
        df, pv, D(g), BUF(g, int64_t), BUF(g, int64_t), ok, conv,
        BUF(g, int32_t), 0, h == n, 1, D(g)));
  } else {
    int matrix = offset != R_NilValue && XLENGTH(offset) != (R_xlen_t)n;
    if (offset == R_NilValue) {
      check(quickmaffs_unbiased_sf_f64(Y, g, n, 1, off));
      double mean = 0;
      for (size_t i = 0; i < n; i++)
        mean += (off[i] = log(off[i]));
      for (size_t i = 0; i < n; i++)
        off[i] -= mean / n;
    } else
      off = REAL_IN(offset, matrix ? g * n : n);
    check(quickmaffs_fit_huber_nb_f64_v8(
        Y, X, off, matrix, C, k > 1 ? gr : NULL, h < n ? cl : NULL, g, n, p,
        o[1], o[2] != 0, 50, 1e-6, raw_mode ? 0.0 : 30.0, 1, o[3] != 0, beta_o,
        lfc, se, D(g), t, df, pv, phi_o, k, sw_o, conv, BUF(g, int32_t), ok, 0,
        0, NULL, D(g), D(g), is_sep, z, D(g), D(g), D(g), D(1), B(g),
        phi_raw_o));
    for (size_t j = 0; j < g; j++)
      if (ok[j] && isfinite(t[j]) && t[j] && lfc[j] && se[j] > 0)
        se[j] = fabs(lfc[j]) / fabs(t[j]);
    if (raw_mode) {
      for (size_t j = 0; j < g; j++) {
        sep_o[j] = is_sep[j];
        conv_o[j] = conv[j];
      }
    }
    check(quickmaffs_scale_propagated_pvalues_f64(lfc, se, df, g, o[0], 0, 0, 1,
                                                  D(g), total, ps));
    check(quickmaffs_gamma_star_f64(lfc, se, df, g, 0, .05, 1, 0, 1, gs));
  }
  for (size_t j = 0; j < g; j++)
    valid[j] = ok[j];
  UNPROTECT(1);
  return res;
}

static SEXP r_eval_mc1d(SEXP dims, SEXP y, SEXP x, SEXP off, SEXP beta,
                        SEXP phi, SEXP phi_raw, SEXP sw_hw, SEXP gr_id,
                        SEXP c_mask_opts) {
  int *d = INT_IN(dims, 5); /* g, n, f, k, rank_x */
  if (d[0] < 1 || d[1] < 2 || d[2] < 1 || d[3] < 1 || d[4] < 1)
    Rf_error("Invalid eval_mc1d dimensions");
  size_t g = (size_t)d[0], n = (size_t)d[1], f = (size_t)d[2], k = (size_t)d[3],
         rank_x = (size_t)d[4];
  int matrix_off = (XLENGTH(off) != (R_xlen_t)n);
  double *Y = REAL_IN(y, g * n), *X = REAL_IN(x, n * f),
         *O = REAL_IN(off, matrix_off ? g * n : n),
         *B_in = REAL_IN(beta, g * f), *P_in = REAL_IN(phi, g * k),
         *PR_in = REAL_IN(phi_raw, g * k), *SW = REAL_IN(sw_hw, n);
  int *gr = (gr_id == R_NilValue) ? NULL : INT_IN(gr_id, n);
  double *cmo = REAL_IN(c_mask_opts, f + g + 2);
  double *C_in = cmo;
  uint8_t *gmask = B(g);
  for (size_t j = 0; j < g; j++)
    gmask[j] = (cmo[f + j] != 0.0) ? 1 : 0;
  double c_huber = cmo[f + g];
  int fast_moments = (cmo[f + g + 1] != 0.0) ? 1 : 0;
  const char *names[] = {"var_sand", "model_var", "df_eff", "poisson_var",
                         "mean_mu",  "rep",       "within_range"};
  SEXP res = PROTECT(result(7, names));
  double *vs = OUT(0, g), *mv = OUT(1, g), *df = OUT(2, g), *pv = OUT(3, g),
         *mm = OUT(4, g), *rep_o = OUT(5, g), *wr_o = OUT(6, g);
  uint8_t *rep = B(g), *wr = B(g);
  check(quickmaffs_eval_multicontrast_1d_f64(
      Y, X, O, matrix_off, B_in, P_in, PR_in, SW, NULL, gr, NULL, C_in, gmask,
      NULL, NULL, g, n, f, k, 1, rank_x, c_huber, fast_moments, 1, vs, mv, df,
      pv, D(g), rep, mm, wr));
  for (size_t j = 0; j < g; j++) {
    rep_o[j] = rep[j];
    wr_o[j] = wr[j];
  }
  UNPROTECT(1);
  return res;
}

static SEXP r_scale_p(SEXP lfc_s, SEXP se_s, SEXP df_s, SEXP gamma_s) {
  R_xlen_t g = XLENGTH(lfc_s);
  double *lfc = REAL_IN(lfc_s, g), *se = REAL_IN(se_s, g), *df = REAL_IN(df_s, g);
  double gamma = *REAL_IN(gamma_s, 1);
  const char *names[] = {"total", "scale", "star"};
  SEXP res = PROTECT(result(3, names));
  double *total = OUT(0, g), *ps = OUT(1, g), *gs = OUT(2, g);
  check(quickmaffs_scale_propagated_pvalues_f64(lfc, se, df, (size_t)g, gamma,
                                                0, 0, 1, D(g), total, ps));
  check(quickmaffs_gamma_star_f64(lfc, se, df, (size_t)g, 0, .05, 1, 0, 1, gs));
  UNPROTECT(1);
  return res;
}

/* Sorted primary events precede censorings at ties. With no competing
   events the risk sets reduce to the Breslow Cox partial likelihood. */
static SEXP r_surv(SEXP x, SEXP time, SEXP status, SEXP np) {
  size_t p = scalar(np, 1, INT_MAX, "p"), n = XLENGTH(time);
  if (n < 2 || n > INT_MAX || p >= n)
    Rf_error("Invalid survival dimensions");
  double *X = REAL_IN(x, n * p), *t = REAL_IN(time, n);
  int *s = INT_IN(status, n);
  int64_t *st = BUF(n, int64_t), *cs = BUF(n, int64_t),
          *first = BUF(n, int64_t);
  int64_t *mi = BUF(n, int64_t), *end = BUF(n, int64_t),
          *after = BUF(n, int64_t);
  int64_t *risk = BUF(n, int64_t), *jump = BUF(n, int64_t);
  double *dm = D(n), *ge = D(n), *inv = D(n), *cnt = D(n), *nr = D(n);
  size_t m = 0, k = 0;
  double surv = 1;
  for (size_t i = 0, j; i < n; i = j) {
    size_t a = 0, b = 0;
    for (j = i; j < n && (j == i || t[j] == t[i]); j++) {
      if (!isfinite(t[j]) || s[j] < 0 || s[j] > 2 ||
          (j > 0 && t[j] < t[j - 1]) || (b && s[j] != 0))
        Rf_error("Invalid survival data order");
      a += s[j] == 1;
      b += s[j] == 0;
    }
    if (a) {
      first[m] = i;
      dm[m] = a;
      ge[m++] = surv;
    }
    for (size_t l = i; l < j; l++) {
      st[l] = s[l];
      cs[l] = 0;
      mi[l] = m;
      risk[l] = k + (s[l] == 0);
      jump[l] = s[l] == 0 ? (int64_t)k : -1;
      inv[l] = s[l] == 2 ? 1 / fmax(1e-12, surv) : 0;
    }
    if (b) {
      cnt[k] = b;
      nr[k] = n - j + b;
      end[k] = j - b;
      after[k] = m;
      surv *= (n - j) / nr[k];
      k++;
    }
  }
  if (!m)
    Rf_error("No primary events");
  int64_t off[] = {0, k};
  const char *names[] = {"beta", "loglik", "hessian", "score", "ok"};
  SEXP res = PROTECT(result(5, names));
  double *beta = OUT(0, p), *ll = OUT(1, 1), *h = OUT(2, p * p),
         *u = OUT(3, n * p), *ok = OUT(4, 1);
  double *init = D(p), *psi = D(n * p);
  memset(init, 0, p * sizeof(double));
  uint8_t conv = 0;
  check(quickmaffs_finegray_eval_single_f64(
      X, NULL, init, st, cs, first, mi, dm, ge, inv, off, cnt, nr, end, after,
      risk, jump, n, p, m, 1, k, 1, 40, 1e-11, beta, ll, D(p), h, u, psi,
      &conv));
  for (size_t i = 0; i < n * p; i++)
    u[i] += psi[i];
  *ok = conv;
  UNPROTECT(1);
  return res;
}
static SEXP r_spa(SEXP scores) {
  size_t h = XLENGTH(scores);
  SEXP ans = PROTECT(Rf_allocVector(REALSXP, 7));
  double *a = REAL(ans);
  check(quickmaffs_el_spa_cr2_f64(REAL_IN(scores, h), NULL, NULL, NULL, NULL, h,
                                  1, 1.5, 1, 1, a, a + 1, a + 2, a + 3, a + 4,
                                  a + 5, a + 6));
  UNPROTECT(1);
  return ans;
}

static SEXP r_splice(SEXP dims, SEXP y, SEXP totals, SEXP full, SEXP null,
                     SEXP donor, SEXP offsets, SEXP dispersion) {
  int *d = INT_IN(dims, 3);
  if (d[0] < 1 || d[1] < 2 || d[2] < 1 || d[2] >= d[1])
    Rf_error("Invalid splicing dimensions");
  size_t g = d[0], n = d[1], p = d[2];
  int *id = INT_IN(donor, n);
  size_t h = unit_count(id, n);
  if (h < 2)
    Rf_error("Need at least two donors");
  int cm = offsets != R_NilValue;
  if (cm && (XLENGTH(offsets) < 2 || XLENGTH(offsets) > d[0]))
    Rf_error("Invalid offsets");
  size_t k = cm ? (size_t)XLENGTH(offsets) - 1 : g;
  double *Y = REAL_IN(y, g * n), *N = REAL_IN(totals, k * n),
         *q = REAL_IN(full, n * p);
  double *q0 = REAL_IN(null, n * (p - 1)), *phi = REAL_IN(dispersion, k);
  const char *names[] = {"null", "full",   "pi", "ratio",
                         "df",   "scores", "dd", "ok"};
  SEXP res = PROTECT(result(8, names));
  double *a = OUT(0, k), *b = OUT(1, k), *pi = OUT(2, g * n),
         *ratio = OUT(3, g);
  double *df = OUT(4, g), *scores = OUT(5, g * h), *dd = OUT(6, g),
         *ok = OUT(7, k);
  uint8_t *conv = B(k), *conv0 = B(k);
  if (cm) {
    int *idx = INT_IN(offsets, k + 1);
    int64_t *off = BUF(k + 1, int64_t);
    for (size_t i = 0; i <= k; i++)
      off[i] = idx[i];
    check(quickmaffs_splicing_ql_cm_v3_f64(
        Y, N, off, q, q0, phi, id, NULL, NULL, k, g, n, p, h, 0, 50, 1e-11, 1,
        1, 1, a, b, D(k), D(k), NULL, NULL, B(k), conv, dd, D(g), D(g), D(g),
        ratio, df, D(g), scores, B(g), D(g), D(g), B(g), B(g), pi, NULL, NULL,
        NULL, NULL, NULL, NULL, NULL));
  } else {
    check(quickmaffs_bb_ql_profile_f64(
        Y, N, q, q0, phi, NULL, NULL, NULL, id, g, n, p, h, 0, 50, 1e-11, 1, 1,
        a, b, D(g * n), pi, D(g * p), D(g), NULL, D(g), D(g), ratio, df, D(g),
        scores, B(g), D(g), D(g), conv0, conv));
    for (size_t j = 0; j < g; j++)
      dd[j] = a[j] - b[j];
  }
  for (size_t j = 0; j < k; j++)
    ok[j] = conv[j] && (cm || conv0[j]);
  UNPROTECT(1);
  return res;
}

#define ENTRY(name, fn, n) {name, (DL_FUNC)(void (*)(void))fn, n}
static const R_CallMethodDef methods[] = {
    ENTRY("bulk", r_bulk, 8),
    ENTRY("eval_mc1d", r_eval_mc1d, 10),
    ENTRY("scale_p", r_scale_p, 4),
    ENTRY("surv", r_surv, 4),
    ENTRY("spa", r_spa, 1),
    ENTRY("splice", r_splice, 8),
    ENTRY("bridge", r_bridge_tmt, 6),
    ENTRY("glmm", r_glmm, 9),
    ENTRY("r_robust_eb", r_robust_eb, 4),
    ENTRY("r_treat_p", r_treat_p, 5),
    ENTRY("r_contrast_arm_leverage", r_contrast_arm_leverage, 2),
    ENTRY("r_tmm_norm_factors", r_tmm_norm_factors, 4),
    ENTRY("r_mode_center_log2", r_mode_center_log2, 2),
    ENTRY("r_voom_weights", r_voom_weights, 3),
    ENTRY("r_continuous_wls_huber", r_continuous_wls_huber, 8),
    ENTRY("r_glmm_eb_fit", r_glmm_eb_fit, 5),
    ENTRY("r_glmm_pair_eb", r_glmm_pair_eb, 5),
    ENTRY("r_thin_poisson_split", r_thin_poisson_split, 4),
    ENTRY("r_thin_gaussian_split", r_thin_gaussian_split, 5),
    ENTRY("r_spatial_match_eval", r_spatial_match_eval, 10),
    ENTRY("r_glmm_crossed_eb", r_glmm_crossed_eb, 12),
    ENTRY("r_joint_rna_prot", r_joint_rna_prot, 18),
    ENTRY("r_causal_sens_bounds", r_causal_sens_bounds, 1),
    ENTRY("r_causal_sens_coupled", r_causal_sens_coupled, 2),
    ENTRY("r_spatial_donor_el", r_spatial_donor_el, 4),
    ENTRY("r_thinned_bimodality_bc", r_thinned_bimodality_bc, 8),
    ENTRY("r_proof_preflight", r_proof_preflight, 9),
    {NULL, NULL, 0}};
void attribute_visible R_init_quickmaffs(DllInfo *dll) {
  R_registerRoutines(dll, NULL, methods, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
  R_forceSymbols(dll, TRUE);
}
