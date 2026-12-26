/* Protein-summary subset adapted from ICEMAN 5a59ad48, MIT
 * Copyright (c) 2026 Ben Kamholtz. See LICENSE. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "qm_bridge.h"
#include "qm_glmm.h"

/* Estimate per-run detection on leave-one-run-out protein means.
   Use the same bounded logistic fitter as the reporter channels. */
static int estimate_curves(const double *y, size_t G, size_t n, bt_v3_dpc *d) {
  bt_bins *bins = calloc(n, sizeof *bins);
  if (!bins) return -1;
  double total = 0, count = 0;
  for (size_t j = 0; j < G*n; ++j)
    if (isfinite(y[j])) { total += y[j]; count++; }
  for (size_t i = 0; i < n; ++i) bins[i].mid = total / fmax(1, count);
  for (size_t g = 0; g < G; ++g) {
    const double *row = y + g*n;
    double sum = 0;
    int m = 0;
    for (size_t i = 0; i < n; ++i)
      if (isfinite(row[i])) { sum += row[i]; m++; }
    for (size_t i = 0; i < n; ++i) {
      int obs = isfinite(row[i]);
      if (m > obs) bt_add(bins+i, (sum - (obs ? row[i] : 0))/(m-obs), obs, 1);
    }
  }
  for (size_t i = 0; i < n; ++i) d[i] = bt_fit_curve(bins+i);
  free(bins);
  return 0;
}
/* Summary-data ABI for both language bindings. Curves are three contiguous
   run vectors in logistic units. Outputs are six G-vectors then G by v
   marginal log variances. The residual df floor applies in both modes.
   Masked tests stay in the BH denominator with a raw p-value of one. */
int ice_glmm_c(int g, int n, int p, int q, int nc, int nb, int top,
               int gh, int strict, int nl, const int *id, const int *batch,
               const double *y, const double *x, const double *c,
               const double *z, const double *curves, const double *limit,
               double *out, double *diag, double *dpc, int *steps) {
  if (g < 1 || n < 2 || p < 1 || p > 64 || p >= n || !c || !y ||
      !out || !diag || !dpc || (gh != 15 && gh != 32) ||
      (limit && curves) || (limit && nl != 1 && nl != n))
    return -1;
  int nonzero = 0;
  for (int j = 0; j < p; j++) {
    if (!isfinite(c[j])) return -1;
    nonzero |= c[j] != 0;
  }
  if (!nonzero) return -1;
  size_t G = (size_t)g, N = (size_t)n;
  if (!limit && !curves) {
    if (G > SIZE_MAX / N / sizeof(double)) return -1;
    bt_v3_dpc *fit = malloc(N * sizeof *fit);
    ig_key *key = malloc(N * sizeof *key);
    double *ordered = malloc(G * N * sizeof *ordered);
    int status = -2;
    if (fit && key && ordered) {
      for (size_t i = 0; i < N; i++)
        key[i] = (ig_key){y + i, G, N, i};
      qsort(key, N, sizeof *key, ig_compare_key);
      for (size_t j = 0; j < G; j++)
        for (size_t i = 0; i < N; i++)
          ordered[j*N+i] = y[j*N+key[i].index];
      status = estimate_curves(ordered, G, N, fit) ? -3 : 0;
      if (!status)
        for (size_t i = 0; i < N; i++) {
          size_t j = key[i].index;
          dpc[j] = fit[i].a;
          dpc[N + j] = fit[i].b;
          dpc[2*N + j] = fit[i].pi;
        }
    }
    free(ordered);
    free(key);
    free(fit);
    if (status) return status;
    curves = dpc;
  } else if (curves) {
    memcpy(dpc, curves, 3*N*sizeof(double));
  }
  /* A supplied unit ceiling is identical to the default. Keep the
     specialised five-visit tensor kernel available for that case. */
  const double *ceiling = NULL;
  if (curves) {
    for (size_t i = 0; i < N; i++)
      if (curves[2*N+i] != 1) { ceiling = curves+2*N; break; }
  }
  ice_glmm_input_v31 h = {
      .G=g, .N=n, .P=p, .q=q, .n_clusters=nc, .n_batches=nb, .topology=top,
      .cluster_id=id, .batch_id=batch, .X=x, .Z=z, .c_vec=c, .eta_obs=y,
      .dpc_alpha=curves, .dpc_beta=curves ? curves+N : NULL,
      .dpc_pi0_asym=ceiling, .limit=limit, .n_limit=nl,
      .gh_order=gh == 32, .require_obs_estimable=strict, .iterations=steps};
  int rc = ice_glmm_proteome_fit_v31_c(&h, out, out+G, out+2*G, out+3*G,
                                       out+4*G, out+6*G, diag);
  if (rc < 0) return rc;
  for (size_t i = 0; i < G; i++)
    if (!isfinite(out[4*G+i])) out[4*G+i] = 1;
  return bt_bh_adjust(out+4*G, g, out+5*G) ? -2 : rc;
}
