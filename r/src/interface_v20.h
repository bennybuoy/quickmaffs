#ifndef QM_R_INTERFACE_V20
#define QM_R_INTERFACE_V20
#define R_NO_REMAP
#define R_LEGACY_RCOMPLEX
#include <R.h>
#include <Rinternals.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

SEXP r_robust_eb(SEXP, SEXP, SEXP, SEXP);
SEXP r_treat_p(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP r_contrast_arm_leverage(SEXP, SEXP);
SEXP r_tmm_norm_factors(SEXP, SEXP, SEXP, SEXP);
SEXP r_mode_center_log2(SEXP, SEXP);
SEXP r_voom_weights(SEXP, SEXP, SEXP);
SEXP r_continuous_wls_huber(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP r_glmm_eb_fit(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP r_glmm_pair_eb(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP r_thin_poisson_split(SEXP, SEXP, SEXP, SEXP);
SEXP r_thin_gaussian_split(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP r_spatial_match_eval(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP,
                          SEXP);
SEXP r_glmm_crossed_eb(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP,
                       SEXP, SEXP, SEXP);
SEXP r_joint_rna_prot(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP,
                      SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP r_causal_sens_bounds(SEXP);
SEXP r_causal_sens_coupled(SEXP, SEXP);
SEXP r_spatial_donor_el(SEXP, SEXP, SEXP, SEXP);
SEXP r_thinned_bimodality_bc(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP r_proof_preflight(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);

/* Bound products before calling kernels with signed 32-bit offsets. */
static inline int product(int a, int b) {
  if (a < 0 || b < 0 || (a && b > INT_MAX / a))
    Rf_error("Dimensions exceed native indexing range");
  return a * b;
}
static inline void *workspace(size_t n, int bytes) {
  if (n > SIZE_MAX / bytes)
    Rf_error("Workspace overflow");
  return R_alloc(n, bytes);
}
#define TEMP(n, type) ((type *)workspace((n), sizeof(type)))
#define DOUBLES(n) TEMP(n, double)
static inline void checked(int rc) {
  if (rc)
    Rf_error("QuickMAFFS kernel returned status %d", rc);
}
static inline int length32(SEXP x) {
  if (XLENGTH(x) < 1 || XLENGTH(x) > INT_MAX)
    Rf_error("Invalid input length");
  return (int)XLENGTH(x);
}
static inline double *vec(SEXP x, int n) {
  if (TYPEOF(x) != REALSXP || XLENGTH(x) != n)
    Rf_error("Expected %d doubles", n);
  return REAL(x);
}
static inline double *finite_vec(SEXP x, int n) {
  double *v = vec(x, n);
  for (int i = 0; i < n; i++)
    if (!R_FINITE(v[i]))
      Rf_error("Expected finite values");
  return v;
}
static inline double number(SEXP x) { return *finite_vec(x, 1); }
static inline int code(SEXP x, int lo, int hi) {
  double v = number(x);
  if (v < lo || v > hi || v != floor(v))
    Rf_error("Invalid integer option");
  return (int)v;
}
static inline uint64_t seed64(SEXP x) {
  double v = number(x);
  if (v < 0 || v > 0x1p53 || v != floor(v))
    Rf_error("Invalid seed");
  return (uint64_t)v;
}
/* R wrappers transpose once. Columns in R storage are rows in the C ABI. */
typedef struct {
  int rows, cols;
  double *data;
} Matrix;
static inline Matrix mat(SEXP x, int rows, int cols) {
  SEXP d = Rf_getAttrib(x, R_DimSymbol);
  if (TYPEOF(d) != INTSXP || XLENGTH(d) != 2)
    Rf_error("Expected a matrix");
  int m = INTEGER(d)[1], n = INTEGER(d)[0];
  if (m < 1 || n < 1 || (rows && m != rows) || (cols && n != cols))
    Rf_error("Incompatible matrix dimensions");
  return (Matrix){m, n, vec(x, product(m, n))};
}
static inline Matrix finite_mat(SEXP x, int rows, int cols) {
  Matrix a = mat(x, rows, cols);
  finite_vec(x, length32(x));
  return a;
}
static inline int *labels(SEXP x, int n, int *levels) {
  if (TYPEOF(x) != INTSXP || XLENGTH(x) != n)
    Rf_error("Expected one label per observation");
  int *v = INTEGER(x);
  int k = 0;
  unsigned char *seen = TEMP(n, unsigned char);
  memset(seen, 0, n);
  for (int i = 0; i < n; i++) {
    if (v[i] < 0 || v[i] >= n)
      Rf_error("Invalid label");
    if (!seen[v[i]]) {
      seen[v[i]] = 1;
      k++;
    }
  }
  for (int i = 0; i < k; i++)
    if (!seen[i])
      Rf_error("Labels must be contiguous from zero");
  *levels = k;
  return v;
}
static inline SEXP outputs(int n, const char **names) {
  SEXP ans = PROTECT(Rf_allocVector(VECSXP, n));
  SEXP keys = PROTECT(Rf_allocVector(STRSXP, n));
  for (int i = 0; i < n; i++)
    SET_STRING_ELT(keys, i, Rf_mkChar(names[i]));
  Rf_setAttrib(ans, R_NamesSymbol, keys);
  UNPROTECT(2);
  return ans;
}
#define RESULTS(names) outputs(sizeof(names) / sizeof((names)[0]), names)
static inline double *out_d(SEXP ans, int i, int n) {
  SEXP a = PROTECT(Rf_allocVector(REALSXP, n));
  SET_VECTOR_ELT(ans, i, a);
  double *p = REAL(a);
  for (int j = 0; j < n; j++)
    p[j] = R_NaN;
  UNPROTECT(1);
  return p;
}
static inline int *out_i(SEXP ans, int i, int n) {
  SEXP a = PROTECT(Rf_allocVector(INTSXP, n));
  SET_VECTOR_ELT(ans, i, a);
  int *p = INTEGER(a);
  memset(p, 0, sizeof(int) * (size_t)n);
  UNPROTECT(1);
  return p;
}
#endif
