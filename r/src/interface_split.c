#include "interface_v20.h"
#include "qm_spatial.h"
#include "qm_thinning.h"
#include <stdio.h>
#include <stdlib.h>

static uint32_t *sequence(int n) {
  uint32_t *v = TEMP(n, uint32_t);
  for (int i = 0; i < n; i++)
    v[i] = i;
  return v;
}

/* Dense input in CSR order, retaining explicit zeros and their coordinates. */
static void dense_index(Matrix y, int64_t **ptr, int32_t **idx) {
  *ptr = TEMP((size_t)y.rows + 1, int64_t);
  *idx = TEMP(product(y.rows, y.cols), int32_t);
  for (int i = 0; i < y.rows; i++) {
    (*ptr)[i] = i * y.cols;
    for (int j = 0; j < y.cols; j++)
      (*idx)[i * y.cols + j] = j;
  }
  (*ptr)[y.rows] = y.rows * y.cols;
}
static const char *fold_names[] = {"discovery", "inference"};

static uint64_t gcd_u64(uint64_t a, uint64_t b) {
  while (b) {
    uint64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

/* Match Python Fraction(str(rho)). Using the binary fraction changes the
 * seeded split. For x >= 1/UINT64_MAX, 36 places cover 17 significant digits. */
static void poisson_fraction(SEXP rho, uint64_t *num, uint64_t *den) {
  if (XLENGTH(rho) == 1) {
    double x = number(rho);
    if (x <= 0 || x >= 1)
      Rf_error("Scalar rho must be strictly between 0 and 1");
    char buf[48];
    for (int digits = 1; digits <= 36; digits++) {
      int len = snprintf(buf, sizeof buf, "%.*f", digits, x);
      if (len > digits && len < (int)sizeof buf && strtod(buf, NULL) == x) {
        *num = strtoull(buf + len - digits, NULL, 10);
        *den = 1;
        // Cancel factors before multiplication so e.g. 2^-20 fits exactly.
        for (int i = 0; i < digits; i++) {
          uint64_t g = gcd_u64(*num, 10), factor = 10 / g;
          if (*den > UINT64_MAX / factor)
            Rf_error("Reduced rho denominator exceeds the uint64 range");
          *num /= g;
          *den *= factor;
        }
        return;
      }
    }
    Rf_error("Scalar rho is too small for a uint64 fraction");
  }
  if (XLENGTH(rho) != 2)
    Rf_error("Expected rho in (0, 1) or c(numerator, denominator)");
  double *f = finite_vec(rho, 2);
  for (int i = 0; i < 2; i++)
    if (f[i] < 1 || f[i] > 0x1p53 || f[i] != floor(f[i]) || f[0] >= f[1])
      Rf_error("Expected integer rho with 0 < numerator < denominator");
  uint64_t g = gcd_u64((uint64_t)f[0], (uint64_t)f[1]);
  *num = (uint64_t)f[0] / g;
  *den = (uint64_t)f[1] / g;
}

SEXP r_thin_poisson_split(SEXP counts, SEXP rho, SEXP seed, SEXP split) {
  Matrix y = finite_mat(counts, 0, 0);
  int n = length32(counts);
  uint64_t num, den;
  poisson_fraction(rho, &num, &den);
  uint64_t *v = TEMP(n, uint64_t), *d = TEMP(n, uint64_t),
           *z = TEMP(n, uint64_t);
  for (int i = 0; i < n; i++) {
    double x = y.data[i];
    if (x < 0 || x > 0x1p53 || x != floor(x))
      Rf_error("Counts must be exact nonnegative integers");
    v[i] = x;
  }
  int64_t *ptr;
  int32_t *idx;
  dense_index(y, &ptr, &idx);
  checked(qm_thin_csr_u64_v1(y.rows, y.cols, n, v, idx, ptr, sequence(y.rows),
                             sequence(y.cols), QM_THIN_CELLS_BY_GENES, QM_THIN_POISSON,
                             num, den, NULL, NULL,
                             seed64(seed), code(split, 0, INT_MAX), 1, d, z));
  SEXP ans = PROTECT(RESULTS(fold_names));
  double *left = out_d(ans, 0, n), *right = out_d(ans, 1, n);
  for (int i = 0; i < n; i++) {
    left[i] = d[i];
    right[i] = z[i];
  }
  UNPROTECT(1);
  return ans;
}

SEXP r_thin_gaussian_split(SEXP values, SEXP sd, SEXP rho, SEXP seed,
                           SEXP split) {
  Matrix y = finite_mat(values, 0, 0);
  int n = length32(values);
  SEXP ans = PROTECT(RESULTS(fold_names));
  checked(qm_thin_gaussian_diag_v1(
      y.rows, y.cols, y.data, finite_vec(sd, y.cols), sequence(y.rows),
      sequence(y.cols), number(rho), seed64(seed), code(split, 0, INT_MAX), 1,
      out_d(ans, 0, n), out_d(ans, 1, n)));
  UNPROTECT(1);
  return ans;
}

SEXP r_spatial_match_eval(SEXP counts, SEXP coords, SEXP donor, SEXP section,
                          SEXP niche, SEXP libs, SEXP width, SEXP cells,
                          SEXP fovs, SEXP seed) {
  Matrix y = finite_mat(counts, 0, 0), xy = finite_mat(coords, y.cols, 2);
  int g = y.rows, n = y.cols, nd, ns;
  int *d = labels(donor, n, &nd), *s = labels(section, n, &ns);
  double *x1 = DOUBLES(n), *x2 = DOUBLES(n), *v = finite_vec(niche, n);
  int8_t *arm = TEMP(n, int8_t);
  for (int i = 0; i < n; i++) {
    x1[i] = xy.data[2 * i];
    x2[i] = xy.data[2 * i + 1];
    if (v[i] != 0 && v[i] != 1 && v[i] != -1)
      Rf_error("Invalid niche");
    arm[i] = v[i];
  }
  qm_spatial_config config = {1,
                              nd,
                              ns,
                              code(cells, 1, INT_MAX),
                              code(fovs, 1, INT_MAX),
                              1,
                              QM_SPATIAL_DONOR_INDEPENDENT,
                              n,
                              number(width),
                              seed64(seed)};
  qm_spatial_cells data = {x1, x2, finite_vec(libs, n), d, s, arm};
  int64_t *ptr;
  int32_t *idx;
  dense_index(y, &ptr, &idx);
  qm_gene_csr csr = {g, length32(counts), ptr, idx, y.data};
  const char *names[] = {"effect",  "se",           "df",           "p_exact",
                         "p_model", "donor_effect", "p_min",        "n_active",
                         "status",  "n_extreme",    "n_assignments"};
  SEXP ans = PROTECT(RESULTS(names));
  qm_spatial_result out = {
      out_d(ans, 0, g),  out_d(ans, 1, g), out_d(ans, 2, g),
      out_d(ans, 3, g),  out_d(ans, 4, g), out_d(ans, 5, product(g, nd)),
      out_d(ans, 6, g),  out_i(ans, 7, g), out_i(ans, 8, g),
      TEMP(g, uint64_t), TEMP(g, uint64_t)};
  qm_spatial_plan *plan = NULL;
  int rc = qm_spatial_plan_create(&config, &data, &plan);
  if (!rc)
    rc = qm_spatial_fit(plan, &csr, &out);
  qm_spatial_plan_free(plan);
  checked(rc);
  double *extreme = out_d(ans, 9, g), *total = out_d(ans, 10, g);
  for (int i = 0; i < g; i++) {
    extreme[i] = out.n_extreme[i];
    total[i] = out.n_assignments[i];
  }
  UNPROTECT(1);
  return ans;
}

SEXP r_spatial_donor_el(SEXP effects, SEXP active_mask, SEXP mu0,
                        SEXP el_mode) {
  Matrix y = mat(effects, 0, 0);
  int g = y.rows, d = y.cols;
  uint8_t *mask = NULL;
  if (active_mask != R_NilValue) {
    double *mv = finite_vec(active_mask, d);
    mask = TEMP(d, uint8_t);
    for (int i = 0; i < d; i++) {
      if (mv[i] != 0 && mv[i] != 1)
        Rf_error("Active mask entries must be 0 or 1");
      mask[i] = (uint8_t)mv[i];
    }
  }
  const char *names[] = {"effect", "se",    "df",       "p_exact",
                         "p_model", "p_min", "n_active", "status"};
  SEXP ans = PROTECT(RESULTS(names));
  qm_spatial_result out = {
      out_d(ans, 0, g), out_d(ans, 1, g), out_d(ans, 2, g), out_d(ans, 3, g),
      out_d(ans, 4, g), NULL,             out_d(ans, 5, g), out_i(ans, 6, g),
      out_i(ans, 7, g), TEMP(g, uint64_t), TEMP(g, uint64_t)};
  checked(qm_spatial_donor_el_v1(y.data, g, d, mask, number(mu0),
                                 code(el_mode, QM_SPATIAL_EL_OWEN,
                                      QM_SPATIAL_AEL_BARTLETT_F),
                                 1, &out));
  UNPROTECT(1);
  return ans;
}

SEXP r_thinned_bimodality_bc(SEXP counts, SEXP depth, SEXP arm, SEXP donor,
                             SEXP seed, SEXP repeats, SEXP draws, SEXP h_stop) {
  Matrix y = finite_mat(counts, 0, 0);
  int g = y.rows, n = y.cols, gn = product(g, n);
  uint32_t *u = TEMP(gn, uint32_t);
  for (int i = 0; i < gn; i++) {
    double v = y.data[i];
    if (v < 0 || v > (double)UINT32_MAX || v != floor(v))
      Rf_error("Counts must be exact uint32 integers");
    u[i] = (uint32_t)v;
  }
  double *dep = finite_vec(depth, n);
  double *av = finite_vec(arm, n);
  int32_t *arm_i = TEMP(n, int32_t);
  for (int i = 0; i < n; i++) {
    if (av[i] != 0 && av[i] != 1)
      Rf_error("Arm indicators must be 0 or 1");
    arm_i[i] = (int32_t)av[i];
  }
  int nd = 0;
  const int32_t *don = donor == R_NilValue ? NULL : labels(donor, n, &nd);
  qm_bimodality_result *res = TEMP(g, qm_bimodality_result);
  checked(qm_thinned_bimodality_bc_v1(
      n, g, u, dep, arm_i, don, sequence(n), sequence(g), seed64(seed),
      code(repeats, 1, 10000), (uint32_t)code(draws, 1, INT_MAX),
      (uint32_t)code(h_stop, 0, INT_MAX), 1, res));
  const char *names[] = {"mu_star",     "mu_cap",   "effect",   "statistic",
                         "df",          "p_welch",  "p_perm",   "hits",
                         "assignments", "n0",       "n1",       "n_blocks",
                         "monte_carlo", "status"};
  SEXP ans = PROTECT(RESULTS(names));
  double *c0 = out_d(ans, 0, g), *c1 = out_d(ans, 1, g), *c2 = out_d(ans, 2, g),
         *c3 = out_d(ans, 3, g), *c4 = out_d(ans, 4, g), *c5 = out_d(ans, 5, g),
         *c6 = out_d(ans, 6, g), *c7 = out_d(ans, 7, g), *c8 = out_d(ans, 8, g);
  int *i0 = out_i(ans, 9, g), *i1 = out_i(ans, 10, g), *i2 = out_i(ans, 11, g),
      *i3 = out_i(ans, 12, g), *i4 = out_i(ans, 13, g);
  for (int i = 0; i < g; i++) {
    c0[i] = res[i].mu_star;
    c1[i] = res[i].mu_cap;
    c2[i] = res[i].effect;
    c3[i] = res[i].statistic;
    c4[i] = res[i].df;
    c5[i] = res[i].p_welch;
    c6[i] = res[i].p_perm;
    c7[i] = (double)res[i].hits;
    c8[i] = (double)res[i].assignments;
    i0[i] = res[i].n0;
    i1[i] = res[i].n1;
    i2[i] = res[i].n_blocks;
    i3[i] = res[i].monte_carlo;
    i4[i] = res[i].status;
  }
  UNPROTECT(1);
  return ans;
}
