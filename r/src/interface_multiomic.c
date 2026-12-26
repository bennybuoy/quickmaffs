#include "interface_v20.h"
#include "qm_joint_multiomic.h"

static qm_out output_table(SEXP ans, int g, int cols) {
  int size = product(g, cols);
  return (qm_out){1,
                  sizeof(qm_out),
                  out_d(ans, 0, size),
                  out_i(ans, 1, g),
                  out_i(ans, 2, g),
                  size,
                  g};
}
static const char *fields[] = {"values", "status", "flags"};

SEXP r_glmm_crossed_eb(SEXP values, SEXP design, SEXP contrast, SEXP donor,
                       SEXP second, SEXP weights, SEXP eb, SEXP mode,
                       SEXP predictor, SEXP topology, SEXP kr, SEXP cap) {
  Matrix y = mat(values, 0, 0), x = finite_mat(design, y.cols, 0);
  qm_cross q = {.h = {.abi = 1,
                      .bytes = sizeof(q),
                      .g = y.rows,
                      .n = y.cols,
                      .p = x.cols,
                      .top = code(topology, 0, 4),
                      .eb = code(eb, 0, 1) |
                            (code(kr, 0, 1) ? 0 : QM_JOINT_NO_KR) |
                            (code(cap, 0, 1) ? 0 : QM_JOINT_NO_CAP),
                      .x = x.data,
                      .alpha = .05},
                .mode = code(mode, 0, 3),
                .y = y.data};
  if (predictor != R_NilValue)
    q.pred = mat(predictor, y.rows, y.cols).data;
  if (!q.mode)
    q.h.c = finite_vec(contrast, x.cols + (q.pred != NULL));
  if (donor != R_NilValue)
    q.h.a = labels(donor, y.cols, &q.h.na);
  if (second != R_NilValue)
    q.h.b = labels(second, y.cols, &q.h.nb);
  if (weights != R_NilValue)
    q.w = finite_mat(weights, y.rows, y.cols).data;
  SEXP ans = PROTECT(RESULTS(fields));
  int cols = q.mode == 3 ? QM_JOINT_CROSS_COLS : QM_JOINT_CROSS_BASE_COLS;
  qm_out out = output_table(ans, y.rows, cols);
  checked(qm_glmm_crossed_eb_c(&q, &out));
  UNPROTECT(1);
  return ans;
}

SEXP r_joint_rna_prot(SEXP rna, SEXP protein, SEXP design, SEXP contrast,
                      SEXP donor, SEXP plex, SEXP ids, SEXP kappa, SEXP vk,
                      SEXP gamma, SEXP mode, SEXP missing, SEXP limit,
                      SEXP dpc, SEXP states, SEXP dpc_cov, SEXP dpc_group,
                      SEXP cal_df) {
  Matrix y = mat(rna, 0, 0);
  int g = y.rows, n = y.cols;
  double cdf = number(cal_df);
  if (cdf < 0)
    Rf_error("Calibration df must be nonnegative");
  qm_pair q = {.h = {.abi = 1, .bytes = sizeof(q), .g = g, .alpha = .05},
               .mode = code(mode, 0, 2),
               .missing = code(missing, 0, 2),
               .kappa = finite_vec(kappa, g),
               .vk = finite_vec(vk, g),
               .gamma_scale = number(gamma),
               .cal_df = cdf};
  if (q.mode) {
    if (n != 6 || q.missing || states != R_NilValue || dpc_cov != R_NilValue ||
        dpc_group != R_NilValue)
      Rf_error("Summary mode requires six columns");
    q.summary = y.data;
  } else {
    Matrix z = mat(protein, g, n), x = finite_mat(design, n, 0);
    if (n > 100000 || x.cols > 128)
      Rf_error("Paired design exceeds native limits");
    q.h.n = n;
    q.h.p = x.cols;
    q.h.x = x.data;
    q.h.c = finite_vec(contrast, x.cols);
    q.h.a = labels(donor, n, &q.h.na);
    if (plex != R_NilValue)
      q.h.b = labels(plex, n, &q.h.nb);
    Matrix key = finite_mat(ids, 2, n);
    int64_t *rid = TEMP(n, int64_t), *pid = TEMP(n, int64_t);
    for (int i = 0; i < n; i++) {
      if (key.data[i] != i || key.data[n + i] != i)
        Rf_error("Unpaired or duplicate specimen");
      rid[i] = key.data[i];
      pid[i] = key.data[n + i];
    }
    q.rid = rid;
    q.pid = pid;
    q.rna = y.data;
    q.prot = z.data;
    if (q.missing == 1)
      q.limit = finite_vec(limit, n);
    if (q.missing == 2)
      q.dpc = finite_mat(dpc, 3, n).data;
    if (dpc_cov != R_NilValue) {
      if (q.missing != 2)
        Rf_error("dpc_cov requires missing = 'dpc'");
      Matrix cov = finite_mat(dpc_cov, 3, 0);
      q.dpc_cov = cov.data;
      q.n_dpc_groups = cov.cols;
      if (dpc_group != R_NilValue) {
        if (TYPEOF(dpc_group) != INTSXP || XLENGTH(dpc_group) != n)
          Rf_error("dpc_group must have one integer per observation");
        int *dg = INTEGER(dpc_group);
        for (int i = 0; i < n; i++)
          if (dg[i] < 0 || dg[i] >= cov.cols)
            Rf_error("dpc_group index out of range");
        q.dpc_group = dg;
      } else if (cov.cols > 1 && cov.cols != n) {
        Rf_error("dpc_group is required when dpc_cov has multiple groups");
      }
    } else if (dpc_group != R_NilValue) {
      Rf_error("dpc_group requires dpc_cov");
    }
    const double *mask = states == R_NilValue ? NULL : finite_mat(states, g, n).data;
    uint8_t *state = TEMP(length32(protein), uint8_t);
    for (int i = 0; i < g * n; i++) {
      if (isinf(z.data[i]))
        Rf_error("Infinite protein value");
      double s = mask ? mask[i] : ISNAN(z.data[i]);
      if (s < 0 || s > 3 || s != floor(s) || (s != 0) != ISNAN(z.data[i]))
        Rf_error("Invalid detection state or inconsistent protein mask");
      state[i] = (uint8_t)s;
    }
    q.state = state;
  }
  SEXP ans = PROTECT(RESULTS(fields));
  qm_out out = output_table(ans, g, QM_JOINT_PAIR_COLS);
  checked(qm_joint_rna_prot_c(&q, &out));
  UNPROTECT(1);
  return ans;
}
