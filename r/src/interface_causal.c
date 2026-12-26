#include "interface_v20.h"
#include "qm_causal_sens.h"

SEXP r_causal_sens_bounds(SEXP scenarios) {
  Matrix x = finite_mat(scenarios, 0, 12);
  int n = x.rows;
  qm_sens_in *in = TEMP(n, qm_sens_in);
  qm_sens_out *out = TEMP(n, qm_sens_out);
  for (int i = 0; i < n; i++) {
    double *v = x.data + 12 * i;
    in[i] = (qm_sens_in){v[0], v[1], v[2], v[3],  v[4],  v[5], v[6], v[7],
                         1,    v[8], v[9], v[10], v[11], 0,    0};
  }
  checked(qm_sensitivity_bounds_c(QM_CS_ABI, n, in, out, 0));
  const char *names[] = {"bias",
                         "se",
                         "nu",
                         "point_lo",
                         "point_hi",
                         "rv_q",
                         "rv_diag",
                         "rv_box",
                         "p_bracket",
                         "gamma_star_bracket",
                         "conf_star_bracket",
                         "witness_b",
                         "status",
                         "flags"};
  SEXP ans = PROTECT(RESULTS(names));
  double *col[12];
  for (int j = 0; j < 12; j++)
    col[j] = out_d(ans, j, j >= 8 && j <= 10 ? 2 * n : n);
  int *status = out_i(ans, 12, n), *flags = out_i(ans, 13, n);
  for (int i = 0; i < n; i++) {
    qm_sens_out o = out[i];
    col[0][i] = o.bias;
    col[1][i] = o.se;
    col[2][i] = o.nu;
    col[3][i] = o.point_lo;
    col[4][i] = o.point_hi;
    col[5][i] = o.rv_q;
    col[6][i] = o.rv_diag;
    col[7][i] = o.rv_box;
    for (int j = 0; j < 2; j++) {
      col[8][2 * i + j] = o.p[j];
      col[9][2 * i + j] = o.gamma_star[j];
      col[10][2 * i + j] = o.conf_star[j];
    }
    col[11][i] = o.witness_b;
    status[i] = o.status;
    flags[i] = o.flags;
  }
  UNPROTECT(1);
  return ans;
}

SEXP r_causal_sens_coupled(SEXP scenarios, SEXP cfg_vec) {
  Matrix x = finite_mat(scenarios, 0, 12);
  double *cv = finite_vec(cfg_vec, 6);
  if (cv[4] < 0 || cv[4] > 0x1p53 || cv[4] != floor(cv[4]) ||
      (cv[5] != 0 && cv[5] != 1))
    Rf_error("Invalid coupled sensitivity configuration");
  int n = x.rows;
  qm_sens_in *in = TEMP(n, qm_sens_in);
  qm_sens_coupled_out *out = TEMP(n, qm_sens_coupled_out);
  for (int i = 0; i < n; i++) {
    double *v = x.data + 12 * i;
    in[i] = (qm_sens_in){v[0], v[1], v[2], v[3],  v[4],  v[5], v[6], v[7],
                         1,    v[8], v[9], v[10], v[11], 0,    0};
  }
  qm_sens_coupled_cfg cfg = {cv[0], cv[1], cv[2], cv[3], (uint64_t)cv[4],
                             cv[5] != 0 ? QM_CS_COUPLED_PANEL : 0u, 0u};
  checked(qm_causal_sens_coupled_c(QM_CS_ABI, n, in, &cfg, NULL, out, NULL, 0));
  const char *names[] = {"bias",
                         "se",
                         "nu",
                         "point_lo",
                         "point_hi",
                         "rv_q",
                         "rv_diag",
                         "rv_box",
                         "p_bracket",
                         "gamma_star_bracket",
                         "conf_star_bracket",
                         "witness_b",
                         "t_adj_lo",
                         "s02_contracted",
                         "s02_lo",
                         "s02_hi",
                         "d0_lo",
                         "d0_hi",
                         "d0_worst",
                         "s02_worst",
                         "status",
                         "flags"};
  SEXP ans = PROTECT(RESULTS(names));
  double *col[20];
  for (int j = 0; j < 20; j++)
    col[j] = out_d(ans, j, j >= 8 && j <= 10 ? 2 * n : n);
  int *status = out_i(ans, 20, n), *flags = out_i(ans, 21, n);
  for (int i = 0; i < n; i++) {
    qm_sens_out o = out[i].base;
    col[0][i] = o.bias;
    col[1][i] = o.se;
    col[2][i] = o.nu;
    col[3][i] = o.point_lo;
    col[4][i] = o.point_hi;
    col[5][i] = o.rv_q;
    col[6][i] = o.rv_diag;
    col[7][i] = o.rv_box;
    for (int j = 0; j < 2; j++) {
      col[8][2 * i + j] = o.p[j];
      col[9][2 * i + j] = o.gamma_star[j];
      col[10][2 * i + j] = o.conf_star[j];
    }
    col[11][i] = o.witness_b;
    col[12][i] = out[i].t_adj_lo;
    col[13][i] = out[i].s02_contracted;
    col[14][i] = out[i].s02_lo;
    col[15][i] = out[i].s02_hi;
    col[16][i] = out[i].d0_lo;
    col[17][i] = out[i].d0_hi;
    col[18][i] = out[i].d0_worst;
    col[19][i] = out[i].s02_worst;
    status[i] = o.status;
    flags[i] = o.flags;
  }
  UNPROTECT(1);
  return ans;
}
