#ifndef ICE_GLMM_V31_H
#define ICE_GLMM_V31_H
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifndef ICE_GLMM_API
#define ICE_GLMM_API static inline
#endif
typedef struct {
  int G, N, P, q, n_clusters, n_batches, topology;
  const int *cluster_id, *batch_id;
  const double *X, *Z, *c_vec, *eta_obs;
  const double *dpc_alpha, *dpc_beta, *dpc_pi0_asym;
  int gh_order, require_obs_estimable;
  /* Hard left censoring of single summaries. Length 1 or N, no DPC. */
  const double *limit;
  int n_limit;
  double *uncapped_df; /* optional diagnostic, G entries */
  int *iterations;     /* optional G entries, pass 2 */
} ice_glmm_input_v31;
typedef ice_glmm_input_v31 ig_input;
#define IG_FOR(i, n) for (size_t i = 0; i < (size_t)(n); ++i)
#define IG_K 0.39269908169872414
static inline void ig_probit(double a, double b, double floor0, double *alpha,
                            double *beta, double *pi) {
  *alpha = a / sqrt(IG_K);
  *beta = b / sqrt(IG_K);
  *pi = 1 - floor0;
}
static double ig_missing(double z, double pi, double *g, double *k) {
  double e = exp(-fabs(z)), s = (z < 0 ? e : 1) / (1 + e),
         t = (z < 0 ? 1 : e) / (1 + e);
  double p = (1 - pi) + pi * t;
  if (pi == 1) {
    *g = -s;
    *k = s * t;
    return -fmax(z, 0) - log1p(e);
  }
  *g = -pi * s * (t / p);
  *k = -*g * ((t * t - (1 - pi) * s * s) / p);
  return log(fmax(1e-300, p));
}
static double ig_dot(size_t n, const double *a, const double *b) {
  double v = 0;
  IG_FOR(i, n) v += a[i] * b[i];
  return v;
}
static void ig_mv(size_t n, const double *a, const double *x, double *y) {
  IG_FOR(i, n) y[i] = ig_dot(n, a + i * n, x);
}
static double ig_chol(size_t n, double *a) {
  double logdet = 0;
  IG_FOR(i, n) IG_FOR(j, i + 1) {
    double v = a[i * n + j] - ig_dot(j, a + i * n, a + j * n);
    if (i == j) {
      if (!(v > 0) || !isfinite(v))
        return NAN;
      logdet += log(v);
      a[i * n + i] = sqrt(v);
    } else
      a[i * n + j] = v / a[j * n + j];
  }
  return logdet;
}
static void ig_solve(size_t n, const double *l, double *x) {
  IG_FOR(i, n) x[i] = (x[i] - ig_dot(i, l + i * n, x)) / l[i * n + i];
  for (size_t i = n; i-- > 0;) {
    for (size_t j = i + 1; j < n; j++)
      x[i] -= l[j * n + i] * x[j];
    x[i] /= l[i * n + i];
  }
}
static int ig_inv(size_t n, const double *a, double *v, double ridge) {
  double l[n * n];
  memcpy(l, a, sizeof l);
  IG_FOR(i, n) l[i * n + i] += ridge;
  if (!isfinite(ig_chol(n, l)))
    return 0;
  memset(v, 0, sizeof l);
  IG_FOR(i, n) {
    v[i * n + i] = 1;
    ig_solve(n, l, v + i * n);
  }
  return 1;
}
static int ig_cmp(double x, double y) {
  return isnan(x) ? (isnan(y) ? 0 : -1) : isnan(y) ? 1 : (x > y) - (x < y);
}
/* Canonical reductions for Householder QR and the empirical detection fit.
   Equal rows are evaluated with the same triangular solve. */
typedef struct {
  const double *x;
  size_t length, stride, index;
} ig_key;
static int ig_compare_key(const void *l, const void *r) {
  const ig_key *a = l, *b = r;
  IG_FOR(j, a->length) {
    int k = ig_cmp(a->x[j * a->stride], b->x[j * b->stride]);
    if (k) return k;
  }
  return 0;
}

/* An evenly spaced design can lose a bit when rescaled in binary64.
   Use integer coordinates only when every input, including the contrast,
   is reproduced exactly by multiplying the integer by the unit. Continuous
   predictors otherwise use the original long-double ratios. */
static long double ig_coordinate(double x, double unit, long double divisor) {
  return unit ? roundl((long double)x / unit) / divisor : x / divisor;
}

/* Factor column-equilibrated X = Q R. Solve R' w = c and rotate Q
   by a reflector sending w to the last coordinate. Extended precision
   keeps the rank test and contrast stable for differently scaled columns. */
static int ig_qr(const ig_input *in, double *Q, double *scale) {
  size_t n = in->N, p = in->P;
  long double *a = calloc(n * p, sizeof *a);
  ig_key *keys = calloc(n, sizeof *keys);
  long double col[64] = {0}, w[64], v[64], norm = 0;
  double unit[64] = {0};
  int rc = -2;
  if (!a || !keys) goto done;
  rc = -1;
  IG_FOR(i, n) {
    keys[i] = (ig_key){in->X + i * p, p, 1, i};
    IG_FOR(j, p) {
      double x = in->X[i * p + j];
      if (!isfinite(x)) goto done;
      col[j] = fmaxl(col[j], fabsl(x));
      if (x && (!unit[j] || fabs(x) < unit[j])) unit[j] = fabs(x);
    }
  }
  qsort(keys, n, sizeof *keys, ig_compare_key);
  IG_FOR(j, p) {
    if (!col[j]) goto done;
    for (size_t i = 0; i <= n; i++) {
      double x = i == n ? in->c_vec[j] : keys[i].x[j];
      long double k = roundl((long double)x / unit[j]);
      if (fabsl(k) > 65536 || (double)k * unit[j] != x) {
        unit[j] = 0;
        break;
      }
    }
    if (unit[j]) col[j] = roundl(col[j] / unit[j]);
    IG_FOR(i, n) a[j * n + i] = ig_coordinate(keys[i].x[j], unit[j], col[j]);
  }
  IG_FOR(j, p) {
    long double *h = a + n * j, ss = 0, t = ig_coordinate(in->c_vec[j], unit[j], col[j]);
    IG_FOR(k, j) t -= h[k] * w[k];
    for (size_t i = j; i < n; i++) ss += h[i] * h[i];
    long double diag = -copysignl(sqrtl(ss), h[j]);
    if (!(fabsl(diag) > 1e-13L)) goto done;
    w[j] = t / diag;
    norm = hypotl(norm, w[j]);
    h[j] -= diag;
    for (size_t k = j + 1; k < p; k++) {
      long double *u = a + k * n, dot = 0;
      for (size_t i = j; i < n; i++) dot += h[i] * u[i];
      dot /= -diag * h[j];
      for (size_t i = j; i < n; i++) u[i] -= dot * h[i];
    }
    h[j] = diag;
  }
  *scale = (double)norm;
  if (!(*scale > 0) || !isfinite(*scale)) goto done;
  long double sign = -copysignl(1, w[p - 1]);
  IG_FOR(j, p) w[j] /= norm;
  w[p - 1] -= sign;
  IG_FOR(i, n) {
    long double dot = 0;
    IG_FOR(j, p) {
      long double t = ig_coordinate(in->X[i * p + j], unit[j], col[j]);
      IG_FOR(k, j) t -= a[j * n + k] * v[k];
      v[j] = t / a[j * n + j];
      dot += v[j] * w[j];
    }
    dot /= -sign * w[p - 1];
    IG_FOR(j, p) Q[i * p + j] = (double)(v[j] - dot * w[j]);
    Q[i * p + p - 1] *= (double)sign;
  }
  rc = 0;
done:
  free(keys);
  free(a);
  return rc;
}
static int ig_double(const void *a, const void *b) {
  return ig_cmp(*(const double *)a, *(const double *)b);
}
typedef struct {
  double a, b, at, bt, att, btt, m;
} ig_term;
typedef struct {
  const double *x, *z;
  size_t p, q, batch, local;
  int id, raw;
  double y, v, a, b, pi;
  size_t k;
  ig_term *term;
  int tobit;
  double base, lz[3], prec, ratio;
} ig_row;
typedef struct {
  ig_row *r;
  size_t n;
} ig_block;
typedef struct {
  const ig_input *in;
  size_t p, q, d, n, nb, nc, obs, rep;
  int retry, pilot, ray, coarse, iterations;
  ig_row *r;
  ig_block *blocks;
  ig_term *terms;
  double *work, *sensitivity, resid;
  double mean, var, ridge, *warm;
#ifdef ICE_GLMM_GRID_AUDIT
  double *grid;
  int frozen;
#endif
} ig_data;
static void ig_free(ig_data *a) {
  free(a->warm);
  free(a->terms);
  free(a->blocks);
  free(a->r);
}
static int ig_values(const ig_row *a, const ig_row *b) {
  int k;
  IG_FOR(i, a->p) if ((k = ig_cmp(a->x[i], b->x[i]))) return k;
  IG_FOR(i, a->q) if ((k = ig_cmp(a->z[i], b->z[i]))) return k;
  if (a->batch != b->batch)
    return a->batch < b->batch ? -1 : 1;
  double l[] = {a->y, a->v, a->a, a->b, a->pi},
         r[] = {b->y, b->v, b->a, b->b, b->pi};
  IG_FOR(i, 5) if ((k = ig_cmp(l[i], r[i]))) return k;
  if (a->k != b->k)
    return a->k < b->k ? -1 : 1;
  return 0;
}
static int ig_patient(const void *l, const void *r) {
  const ig_row *a = l, *b = r;
  return a->id != b->id ? (a->id < b->id ? -1 : 1) : ig_values(a, b);
}
static int ig_batch(const void *l, const void *r) {
  const ig_row *a = l, *b = r;
  return a->raw != b->raw ? (a->raw < b->raw ? -1 : 1) : ig_values(a, b);
}
static int ig_blocks(const void *l, const void *r) {
  const ig_block *a = l, *b = r;
  if (a->n != b->n)
    return a->n < b->n ? -1 : 1;
  IG_FOR(i, a->n) {
    int k = ig_values(a->r + i, b->r + i);
    if (k)
      return k;
  }
  return 0;
}
static int ig_sites(const void *l, const void *r) {
  const ig_block *a = l, *b = r;
  return a->r->batch == b->r->batch ? ig_blocks(l, r)
                                    : (a->r->batch < b->r->batch ? -1 : 1);
}
/* Orthonormal row span and projected signed constraints. */
static int ig_extend(size_t p, double *u, size_t rank, double *x) {
  IG_FOR(j, 2) IG_FOR(i, rank) {
    double s = ig_dot(p, x, u + i * p);
    IG_FOR(k, p) x[k] -= s * u[i * p + k];
  }
  double t = sqrt(ig_dot(p, x, x));
  if (t <= 1e-10)
    return 0;
  IG_FOR(k, p) x[k] /= t;
  if (rank < p)
    memcpy(u + p * rank, x, p * sizeof(double));
  return 1;
}
static int ig_has_recession_ray(ig_data *a, double *u, size_t rank) {
  size_t p = a->p, n = 0;
  double *m = calloc(a->n * p, sizeof(double)), v[p], x[p], basis[(p + 1) * p];
  if (!m)
    return -1;
  memcpy(basis, u, rank * p * sizeof(double));
  memset(v, 0, sizeof v);
  IG_FOR(i, a->n) if (isnan(a->r[i].y)) {
    IG_FOR(j, p) x[j] = -a->r[i].x[j];
    if (ig_extend(p, basis, rank, x)) {
      memcpy(m + n * p, x, sizeof x);
      n++;
      IG_FOR(j, p) v[j] += x[j];
    }
  }
  int ray = 0;
  for (int it = 0; n && it < 500; it++) {
    double mn = INFINITY, mx = -INFINITY;
    size_t k = 0;
    IG_FOR(i, n) {
      double d = ig_dot(p, m + i * p, v);
      if (d < mn) {
        mn = d;
        k = i;
      }
      mx = fmax(mx, d);
    }
    if (mn >= -1e-10 && mx > 1e-10) {
      ray = 1;
      break;
    }
    IG_FOR(j, p) v[j] += (1e-3 - mn) * m[k * p + j];
  }
  free(m);
  return ray;
}
typedef struct {
  double a;
  size_t i;
} ig_index;
static int ig_order(const void *l, const void *r) {
  const ig_index *a = l, *b = r;
  int k = ig_cmp(a->a, b->a);
  return k ? k : (a->i > b->i) - (a->i < b->i);
}
/* Use the full-rank variance pilot's minimum replication for inference too. */
enum { IG_MIN_RESIDUAL_DF = 4 };

static int ig_setup(ig_data *a, const ig_input *h, size_t g) {
  size_t p = h->P, n = h->N, q = h->q;
  *a = (ig_data){.in = h,
                 .p = p,
                 .n = n,
                 .q = q,
                 .d = p + 1 + q * (q + 1) / 2 + (h->topology != 0),
                 .retry = h->gh_order > 0};
  a->r = calloc(n, sizeof(ig_row));
  a->blocks = calloc(n, sizeof(ig_block));
  a->terms = calloc(n, sizeof(ig_term));
  a->warm = calloc(n, sizeof(double));
  int rc = -2;
  double u[p * p], x[p], z[9];
  size_t rank = 0, nrep = 0, rz = 0;
  if (!a->r || !a->blocks || !a->terms || !a->warm)
    goto done;
  rc = -1;
  IG_FOR(i, n) {
    size_t t = g * n + i;
    ig_row *r = a->r + i;
    *r = (ig_row){.x = h->X + i * p,
                  .z = h->Z + i * q,
                  .p = p,
                  .q = q,
                  .id = h->cluster_id[i],
                  .raw = h->topology ? h->batch_id[i] : 0,
                  .y = h->eta_obs[t],
                  .a = h->dpc_alpha ? h->dpc_alpha[i] : 0,
                  .b = h->dpc_beta ? h->dpc_beta[i] : 1,
                  .pi = h->dpc_pi0_asym ? h->dpc_pi0_asym[i] : 1,
                  .term = a->terms + i};
    if (h->limit) {
      if (h->dpc_alpha || h->dpc_beta || h->dpc_pi0_asym ||
          (h->n_limit != 1 && h->n_limit != h->N))
        goto done;
      r->a = h->limit[h->n_limit == 1 ? 0 : i];
      r->tobit = 1;
      if (!isfinite(r->a) || r->y <= r->a)
        goto done;
    }
    if (isinf(r->y) || !(r->pi > 0 && r->pi <= 1) || !isfinite(r->a) || !isfinite(r->b) || !(r->b >= 0))
      goto done;
    if (isnan(r->y) && !r->tobit)
      r->v = 0;
    else if (!(r->v >= 0))
      goto done;
    IG_FOR(j, p) if (!isfinite(r->x[j])) goto done;
    IG_FOR(j, q) if (!isfinite(r->z[j])) goto done;
    r->k = isnan(r->y);
  }
  if (h->topology) {
    qsort(a->r, n, sizeof(ig_row), ig_batch);
    for (size_t i = 0, j; i < n; i = j) {
      j = i + 1;
      while (j < n && a->r[i].raw == a->r[j].raw)
        j++;
      a->blocks[a->nb++] = (ig_block){a->r + i, j - i};
    }
    if (a->nb != (size_t)h->n_batches)
      goto done;
    qsort(a->blocks, a->nb, sizeof(ig_block), ig_blocks);
    IG_FOR(i, a->nb) IG_FOR(j, a->blocks[i].n) a->blocks[i].r[j].batch = i;
  }
  qsort(a->r, n, sizeof(ig_row), ig_patient);
  for (size_t i = 0, j; i < n; i = j) {
    j = i + 1;
    while (j < n && a->r[i].id == a->r[j].id)
      j++;
    size_t nr = 0, obs = 0;
    for (size_t k = i; k < j; k++) {
      if (h->topology == 1 && a->r[k].batch != a->r[i].batch)
        goto done;
      obs += isfinite(a->r[k].y) != 0;
      if (nr < q) {
        double w[3];
        memcpy(w, a->r[k].z, q * sizeof(double));
        nr += ig_extend(q, z, nr, w);
      }
    }
    rz += nr == q;
    nrep += j - i >= 2;
    a->rep += obs >= 2;
    a->blocks[a->nc++] = (ig_block){a->r + i, j - i};
  }
  if (nrep < 2 || rz < 2 || a->nc != (size_t)h->n_clusters)
    goto done;
  qsort(a->blocks, a->nc, sizeof(ig_block),
        h->topology == 1 ? ig_sites : ig_blocks);
  IG_FOR(i, a->nc) IG_FOR(j, a->blocks[i].n) {
    ig_row *r = a->blocks[i].r + j;
    if (isfinite(r->y)) {
      a->mean += r->y;
      a->obs++;
      if (rank < p) {
        memcpy(x, r->x, sizeof x);
        rank += ig_extend(p, u, rank, x);
      }
    }
  }
  if (rank < p) {
    size_t full = rank;
    IG_FOR(i, n) if (full < p) {
      memcpy(x, a->r[i].x, sizeof x);
      full += ig_extend(p, u, full, x);
    }
    if (full < p)
      goto done;
  }
  /* Count only measured responses. Neither censoring nor a ridge penalty
     supplies observed residuals. Keep the original rank when the missing
     rows complete the design, even in permissive mode. */
  if (a->obs < rank + IG_MIN_RESIDUAL_DF || (rank < p && h->require_obs_estimable)) {
    rc = 1;
    goto done;
  }
  if (rank < p) {
    a->ray = ig_has_recession_ray(a, u, rank);
    if (a->ray < 0) {
      rc = -2;
      goto done;
    }
  }
  a->mean /= a->obs;
  IG_FOR(i, a->nc) IG_FOR(j, a->blocks[i].n) {
    double y = a->blocks[i].r[j].y;
    if (isfinite(y))
      a->var += (y - a->mean) * (y - a->mean);
  }
  a->var = fmax(.001, a->var / a->obs);
  a->ridge = rank == p ? 1e-5 : .01;
  rc = 0;
done:
  return rc;
}
static const double ig_x5[] = {-2.8569700138728056, -1.355626179974266, 0.0,
                               1.355626179974266, 2.8569700138728056};
static const double ig_w5[] = {-0.4055897524646115, -0.5858747946433724,
                               -0.6286086594223738, -0.5858747946433724,
                               -0.4055897524646115};
static const double ig_x7[] = {
    -3.7504397177257425, -2.366759410734541, -1.1544053947399682, 0.0,
    1.1544053947399682,  2.366759410734541,  3.7504397177257425};
static const double ig_w7[] = {-0.47584574009214897, -0.6808585836689205,
                               -0.7602773354149712,  -0.7827593392496323,
                               -0.7602773354149712,  -0.6808585836689205,
                               -0.47584574009214897};
static const double ig_x9[] = {-4.512745863399783,
                               -3.20542900285647,
                               -2.07684797867783,
                               -1.0232556637891326,
                               0.0,
                               1.0232556637891326,
                               2.07684797867783,
                               3.20542900285647,
                               4.512745863399783};
static const double ig_w9[] = {
    -0.526432590816091,  -0.7446339545109337, -0.8407567741059698,
    -0.8866614547418527, -0.9005423749060159, -0.8866614547418527,
    -0.8407567741059698, -0.7446339545109337, -0.526432590816091};
static const double ig_x15[] = {-6.363947888829839,  -5.190093591304781,
                                -4.1962077112690155, -3.2890824243987664,
                                -2.432436827009758,  -1.6067100690287297,
                                -0.799129068324548,  0.0,
                                0.799129068324548,   1.6067100690287297,
                                2.432436827009758,   3.2890824243987664,
                                4.1962077112690155,  5.190093591304781,
                                6.363947888829839};
static const double ig_w15[] = {
    -0.6253765856405167, -0.8619055867615604, -0.9785813255053064,
    -1.0493325991712252, -1.094879534327477,  -1.1236769399625384,
    -1.1397236112090305, -1.144888133870829,  -1.1397236112090305,
    -1.1236769399625384, -1.094879534327477,  -1.0493325991712252,
    -0.9785813255053064, -0.8619055867615604, -0.6253765856405167};
static const double ig_x32[] = {
    -10.077422674229465,  -9.064399210702405,  -8.219728765382245,
    -7.460755754121519,   -6.755930830540705,  -6.088964309076987,
    -5.450033273623428,   -4.832604613244489,  -4.23202110999541,
    -3.644781249880833,   -3.0681351690131216, -2.4998404151873954,
    -1.9380049059257174,  -1.3809801992721442, -0.8272849037797652,
    -0.27554641923027584, 0.27554641923027584, 0.8272849037797652,
    1.3809801992721442,   1.9380049059257174,  2.4998404151873954,
    3.0681351690131216,   3.644781249880833,   4.23202110999541,
    4.832604613244489,    5.450033273623428,   6.088964309076987,
    6.755930830540705,    7.460755754121519,   8.219728765382245,
    9.064399210702405,    10.077422674229465};
static const double ig_w32[] = {
    -0.7652624002441613, -1.0171680130339524, -1.1490650649154475,
    -1.2358809264517312, -1.2989211604598694, -1.3471855059889215,
    -1.3853025051344208, -1.4159543626976632, -1.4408237003057263,
    -1.4610256034209446, -1.4773274278750073, -1.4902698653576012,
    -1.5002376390668197, -1.507502504881913,  -1.5122499826361198,
    -1.5145958763594944, -1.5145958763594944, -1.5122499826361198,
    -1.507502504881913,  -1.5002376390668197, -1.4902698653576012,
    -1.4773274278750073, -1.4610256034209446, -1.4408237003057263,
    -1.4159543626976632, -1.3853025051344208, -1.3471855059889215,
    -1.2989211604598694, -1.2358809264517312, -1.1490650649154475,
    -1.0171680130339524, -0.7652624002441613};
/* theta = beta, log residual variance, lower triangular L (row major,
   log squared diagonal), optional log site or batch variance.
   Integrate standard normal h with u=Lh, so its density is parameter free. */
static void ig_prepare(ig_data *a, const double *b, double *L) {
  size_t q = a->q, p = a->p, j = p + 1;
  double e = exp(b[p]);
  a->resid = e;
  IG_FOR(i, q) IG_FOR(k, i + 1) {
    L[i * q + k] = k == i ? exp(.5 * b[j]) : b[j];
    j++;
  }
  IG_FOR(i, a->n) {
    ig_row *r = a->r + i;
    r->base = ig_dot(p, r->x, b);
    IG_FOR(k, q) {
      r->lz[k] = 0;
      for (size_t l = k; l < q; l++)
        r->lz[k] += r->z[l] * L[l * q + k];
    }
    r->prec = 1 / (e + r->v);
    r->ratio = e * r->prec;
    double f = isnan(r->y) ? 1 : r->v * r->prec, y = isnan(r->y) ? 0 : r->y;
    double v = e * f, vt = v * f, vtt = vt * (2 * f - 1), ft = f * (f - 1),
           ftt = ft * (2 * f - 1);
    IG_FOR(k, r->k) {
      if (r->tobit) {
        double l = sqrt(r->prec), dt = -.5 * r->ratio, dtt = 3 * dt * dt + dt;
        ig_term *t = r->term + k;
        t->a = r->a * l;
        t->b = -l;
        t->m = 1;
        t->at = dt * t->a;
        t->bt = dt * t->b;
        t->att = dtt * t->a;
        t->btt = dtt * t->b;
        continue;
      }
      ig_term *t = r->term + k;
      double B = r->b, D = 1 + IG_K * B * B * v,
             l = 1 / sqrt(D);
      double dt = -.5 * IG_K * B * B * vt / D,
             dtt = 3 * dt * dt - .5 * IG_K * B * B * vtt / D;
      t->a = l * (r->a + B * (1 - f) * y);
      t->b = l * B * f;
      t->m = 1;
      t->at = dt * t->a - l * B * ft * y;
      t->bt = dt * t->b + l * B * ft;
      t->att = dtt * t->a - l * B * (ftt + 2 * dt * ft) * y;
      t->btt = dtt * t->b + l * B * (ftt + 2 * dt * ft);
    }
  }
}
static inline double ig_cdf(double x, double *g, double *k) {
  double v;
  if (x < -10) {
    double r = -x;
    for (int i = 14; i; i--)
      r = -x + i / r;
    *g = r;
    v = -.5 * x * x - .91893853320467274 - log(r);
  } else {
    double p = .5 * erfc(-x * .7071067811865475244);
    *g = .398942280401432678 * exp(-.5 * x * x) / p;
    v = log(p);
  }
  *k = *g * (*g + x);
  return v;
}
static void ig_mode(ig_block block, size_t q, const double *h, const double *A,
                    const double *m, double *g, double *H) {
  double diff[3];
  IG_FOR(i, q) diff[i] = m[i] - h[i];
  ig_mv(q, A, diff, g);
  memcpy(H, A, q * q * sizeof(double));
  IG_FOR(i, block.n) {
    ig_row *r = block.r + i;
    if (!r->k)
      continue;
    double mu = r->base + ig_dot(q, h, r->lz), s = 0, w = 0;
    IG_FOR(j, r->k) {
      ig_term *t = r->term + j;
      double u, k;
      double x = t->a + t->b * mu;
      if (r->tobit)
        ig_cdf(x, &u, &k);
      else if (r->pi == 1) {
        double e = exp(-fabs(x));
        u = -(x < 0 ? e : 1) / (1 + e);
        k = e / ((1 + e) * (1 + e));
      } else
        ig_missing(x, r->pi, &u, &k);
      s += t->m * t->b * u;
      w += t->m * t->b * t->b * fmax(k, 0);
    }
    IG_FOR(j, q) {
      g[j] += s * r->lz[j];
      IG_FOR(l, q) H[j * q + l] += w * r->lz[j] * r->lz[l];
    }
  }
}
/* Smolyak combination 1 - 2 sum GH3 + sum GH5 + sum GH3 x GH3.
   Combine the origins but retain coincident signed axis contributions.
   The reduced grid has 31 nodes (1 + 12 + 6 + 12). */
static double ig_node(size_t q, int retry, int k, double *x, int *sign) {
  *sign = 1;
  if (q == 3 && !retry) {
    if (!k) {
      *sign = -1;
      return log(1. / 15);
    }
    k--;
    if (k < 12) {
      int j = k % 4;
      j += j >= 2;
      x[k / 4] = ig_x5[j];
      return ig_w5[j];
    }
    k -= 12;
    if (k < 6) {
      x[k / 2] = (k % 2 ? 1 : -1) * sqrt(3);
      *sign = -1;
      return log(1. / 9) + 1.5;
    }
    k -= 6;
    int i = k / 4;
    x[i] = (k % 2 ? 1 : -1) * sqrt(3);
    x[(i + 1) % 3] = (k % 4 < 2 ? 1 : -1) * sqrt(3);
    return log(1. / 36) + 3;
  }
  const double *x0 = q == 1            ? (retry ? ig_x32 : ig_x15)
                     : q == 2 && retry ? ig_x7
                                       : ig_x5;
  const double *w = q == 1            ? (retry ? ig_w32 : ig_w15)
                    : q == 2 && retry ? ig_w7
                                      : ig_w5;
  int n = q == 1 ? (retry ? 32 : 15) : q == 2 && retry ? 7 : 5;
  double s = 0;
  IG_FOR(i, q) {
    x[i] = x0[k % n];
    s += w[k % n];
    k /= n;
  }
  return s;
}
/* Analytic second moments for the same five-visit tensor design.
   With Q=1 this integrates a Taylor expansion of the complete scores
   under the local Gaussian, retaining the variance trace terms. */
static double ig_quadratic5(ig_block block, const double *L, const double *A,
                            const double *mode, const double *m,
                            const double *C, double *g, double *H) {
  double h = mode[0], u = mode[1], b = h - m[0], c = u - m[1];
  double ll = -.5 * (A[0] * b * b + 2 * A[1] * b * c + A[3] * c * c);
  double U[9] = {0}, V0[9] = {0}, V[4][4] = {{0}};
  memset(g, 0, 9 * sizeof(double));
  memset(H, 0, 81 * sizeof(double));
  IG_FOR(i, 5) {
    const ig_row *r = block.r + i;
    double mu = r->base + r->lz[0] * h + r->lz[1] * u;
    double x = -r->lz[0] * C[0] - r->lz[1] * C[2], y = -r->lz[1] * C[3];
    double s, k, me;
    if (!r->k) {
      k = r->prec;
      s = me = (r->y - mu) * k;
      double e = .5 * ((r->y - mu) * s + k * (x * x + y * y));
      g[5] += e - .5;
      H[50] += e;
      V[0][0] += .5 * k * x * x;
      V[0][1] += .5 * k * x * y;
      V[0][2] += .5 * k * y * x;
      V[0][3] += .5 * k * y * y;
    } else {
      const ig_term *t = r->term;
      double a = t->a + t->b * mu, dt = t->at + t->bt * mu;
      double v, w;
      ll += ig_missing(a, 1, &v, &w);
      s = v * t->b;
      k = w * t->b * t->b;
      me = w * dt * t->b - v * t->bt;
      g[5] += v * dt;
      H[50] += w * dt * dt - v * (t->att + t->btt * mu);
    }
    U[i] = k * x;
    V0[i] = k * y;
    g[i] = s;
    H[i * 10] = k;
    U[5] += me * x;
    V0[5] += me * y;
    H[45 + i] = me;
    double f = .5 * L[0] * r->z[0], z = r->z[1], t = .5 * L[3] * z;
    double B[] = {f * C[0], z * C[0], t * C[2]}, D[] = {0, 0, t * C[3]},
           F[] = {f * h, z * h, t * u};
    IG_FOR(j, 3) {
      double dv = k * (x * B[j] + y * D[j]);
      g[6 + j] += s * F[j] + dv;
      H[(6 + j) * 9 + i] = k * F[j];
      H[(6 + j) * 9 + 5] += me * F[j] + (r->k ? 0 : dv);
      IG_FOR(l, j + 1)
      H[(6 + j) * 9 + 6 + l] += k * (F[j] * F[l] + B[j] * B[l] + D[j] * D[l]);
      U[6 + j] += U[i] * F[j] + s * B[j];
      V0[6 + j] += V0[i] * F[j] + s * D[j];
      V[j + 1][0] += k * x * B[j];
      V[j + 1][1] += .5 * k * (x * D[j] + y * B[j]);
      V[j + 1][2] = V[j + 1][1];
      V[j + 1][3] += k * y * D[j];
    }
  }
  H[60] -= .5 * g[6];
  H[80] -= .5 * g[8];
  IG_FOR(i, 9) IG_FOR(j, i + 1) {
    H[9 * i + j] -= U[i] * U[j] + V0[i] * V0[j] +
                    (j >= 5 ? 2 * ig_dot(4, V[i - 5], V[j - 5]) : 0);
    H[9 * j + i] = H[9 * i + j];
  }
  return ll;
}

/* Single-summary, unit-asymptote logistic, two random coefficients.
   The only distinct L curvature sums are z0^2, z0 z1 and z1^2.
   Keep the node-independent loadings outside the tensor loop. */
static double ig_tensor5(ig_data *a, ig_block block, const double *L,
                         const double *A, const double *mode, const double *m,
                         const double *C, double *S, double *H) {
  const double x3[] = {-1.7320508075688772, 0, 1.7320508075688772};
  const double w3[] = {-.291759469228055, -.4054651081081644,
                       -.291759469228055};
  int n = a->coarse ? 3 : 5;
  const double *x = n == 3 ? x3 : ig_x5, *l = n == 3 ? w3 : ig_w5;
  double mass = 0, peak = -INFINITY, t = .5 * L[3], f[5], z[5];
  memset(S, 0, 9 * sizeof(double));
  memset(H, 0, 81 * sizeof(double));
  IG_FOR(i, 5) {
    f[i] = .5 * L[0] * block.r[i].z[0];
    z[i] = block.r[i].z[1];
  }
  for (int k0 = 0; k0 < n; k0++)
    for (int k1 = 0; k1 < n; k1++) {
      int i = (k0 + n / 2) % n, j = (k1 + n / 2) % n;
      double h = mode[0] + C[0] * x[i], u = mode[1] + C[2] * x[i] + C[3] * x[j],
             b = h - m[0], c = u - m[1], v = u * t;
      double product = 1,
             lw = l[i] + l[j] -
                  .5 * (A[0] * b * b + 2 * A[1] * b * c + A[3] * c * c);
      double g[9], K[5], M[5], ee = 0, se = 0, g0 = 0, g1 = 0;
      IG_FOR(k, 5) {
        const ig_row *r = block.r + k;
        double mu = r->base + r->lz[0] * h + r->lz[1] * u;
        if (!r->k) {
          double e = r->y - mu;
          K[k] = r->prec;
          M[k] = g[k] = e * K[k];
          ee += e * g[k];
          se += .5 * (e * g[k] - 1);
        } else {
          const ig_term *y = r->term;
          double a0 = y->a + y->b * mu, dt = y->at + y->bt * mu;
          double e = exp(-fabs(a0)), inv = 1 / (1 + e),
                 s = -(a0 < 0 ? e : 1) * inv, w = e * inv * inv;
          lw -= (a0 > 0 ? a0 : 0);
          product *= inv;
          g[k] = s * y->b;
          K[k] = w * y->b * y->b;
          M[k] = w * dt * y->b - s * y->bt;
          se += s * dt;
          ee += 2 * (w * dt * dt - s * (y->att + y->btt * mu));
        }
        g0 += g[k] * f[k];
        g1 += g[k] * z[k];
      }
      g[5] = se;
      g[6] = g0 * h;
      g[7] = g1 * h;
      g[8] = g1 * v;
      if (lw > peak) {
        double r = exp(peak - lw);
        mass *= r;
        IG_FOR(k, 9) {
          S[k] *= r;
          IG_FOR(b0, k + 1) H[9 * k + b0] *= r;
        }
        peak = lw;
      }
      double w = product * exp(lw - peak);
      mass += w;
      IG_FOR(k, 9) {
        double y = w * g[k];
        S[k] += y;
        IG_FOR(r, k + 1) H[9 * k + r] -= y * g[r];
      }
      double aa = 0, ab = 0, bb = 0, e0 = 0, e1 = 0;
      IG_FOR(k, 5) {
        double r = w * K[k], s = w * M[k], a0 = r * f[k], b0 = r * z[k];
        H[k * 10] += r;
        H[45 + k] += s;
        H[54 + k] += a0 * h;
        H[63 + k] += b0 * h;
        H[72 + k] += b0 * v;
        aa += a0 * f[k];
        ab += a0 * z[k];
        bb += b0 * z[k];
        e0 += s * f[k];
        e1 += s * z[k];
      }
      H[50] += .5 * w * ee;
      H[59] += e0 * h;
      H[68] += e1 * h;
      H[77] += e1 * v;
      H[60] += aa * h * h;
      H[69] += ab * h * h;
      H[70] += bb * h * h;
      H[78] += ab * h * v;
      H[79] += bb * h * v;
      H[80] += bb * v * v;
    }
  double r = 1 / mass;
  IG_FOR(i, 9) {
    S[i] *= r;
    IG_FOR(j, i + 1)
    H[9 * j + i] = H[9 * i + j] = H[9 * i + j] * r + S[i] * S[j];
  }
  H[60] -= .5 * S[6];
  H[80] -= .5 * S[8];
  return peak + log(mass);
}

/* Local coordinates are visit offsets, log residual variance and L.
   No fixed-effect dimension enters quadrature. */
static double ig_local(ig_data *a, ig_block block, const double *L, double *G,
                       double *H, int only_w) {
  size_t q = a->q, p = block.n, qq = q * q, d = p + 1 + q * (q + 1) / 2;
  double A[9] = {0}, m[3] = {0}, mode[3], J[9], C[9], ll = 0;
  int cens = 0;
  IG_FOR(j, q) A[j * q + j] = 1;
  IG_FOR(i, block.n) {
    ig_row *r = block.r + i;
    cens |= r->k != 0;
    if (isnan(r->y))
      continue;
    double y = r->y - r->base, w = r->prec;
    ll += .5 * (log(w) - 1.8378770664093455 - w * y * y);
    IG_FOR(j, q) {
      m[j] += y * w * r->lz[j];
      IG_FOR(l, q) A[j * q + l] += w * r->lz[j] * r->lz[l];
    }
  }
  memcpy(J, A, qq * sizeof(double));
  double ld = ig_chol(q, J);
  memcpy(mode, m, q * sizeof(double));
  ig_solve(q, J, mode);
  ll += .5 * (ig_dot(q, m, mode) - ld);
  memcpy(m, mode, q * sizeof(double));
  memcpy(J, A, qq * sizeof(double));
  if (cens) {
    double grad[3];
    for (int it = 0; it < 12; it++) {
      ig_mode(block, q, mode, A, m, grad, J);
      double step[3], R[9];
      if (q == 1)
        step[0] = grad[0] / J[0];
      else if (q == 2) {
        double v = 1 / (J[0] * J[3] - J[1] * J[1]);
        step[0] = (J[3] * grad[0] - J[1] * grad[1]) * v;
        step[1] = (J[0] * grad[1] - J[1] * grad[0]) * v;
      } else {
        memcpy(step, grad, q * sizeof(double));
        memcpy(R, J, qq * sizeof(double));
        ig_chol(q, R);
        ig_solve(q, R, step);
      }
      double ss = ig_dot(q, step, step);
      if (ss < 1e-16 || it == 11)
        break;
      double f = ss > 9 ? 3 / sqrt(ss) : 1;
      IG_FOR(j, q) mode[j] += f * step[j];
    }
  }
  double logscale;
  if (q == 2 && p == 5 && !a->in->dpc_pi0_asym) {
    double det = J[0] * J[3] - J[1] * J[1];
    C[0] = sqrt(J[3] / det);
    C[1] = 0;
    C[2] = -C[0] * J[1] / J[3];
    C[3] = 1 / sqrt(J[3]);
    logscale = .5 * (ld - log(det));
  } else {
    if (!ig_inv(q, J, C, 0))
      return NAN;
    logscale = .5 * (ig_chol(q, C) + ld);
  }
  IG_FOR(i, q) for (size_t j = i + 1; j < q; j++) C[i * q + j] = 0;
#ifdef ICE_GLMM_GRID_AUDIT
  /* Freezing the physical integration grid in whitened coordinates
     separates the complete-score identity from adaptation error. */
  if (cens && a->grid) {
    double *grid = a->grid + 12 * (block.r - a->r);
    if (a->frozen) {
      memcpy(mode, grid, q * sizeof(double));
      memcpy(C, grid + 3, qq * sizeof(double));
      logscale = .5 * ld;
      IG_FOR(i, q) logscale += log(C[i * q + i]);
    } else {
      memcpy(grid, mode, q * sizeof(double));
      memcpy(grid + 3, C, qq * sizeof(double));
    }
  }
#endif
  if (only_w == 2) {
    /* Integrated local curvature diag(k) - diag(k) Z L J^-1 L' Z' diag(k). */
    double R[p][3], k[p];
    IG_FOR(i, p) {
      ig_row *r = block.r + i;
      double mu = r->base + ig_dot(q, mode, r->lz);
      k[i] = isfinite(r->y) ? r->prec : 0;
      G[i] = k[i] ? (r->y - mu) * k[i] : 0;
      IG_FOR(j, r->k) {
        ig_term *t = r->term + j;
        double u, v, x = t->a + t->b * mu;
        if (r->tobit)
          ig_cdf(x, &u, &v);
        else {
          double e = exp(-fabs(x)), s = (x < 0 ? e : 1) / (1 + e),
                 b = (x < 0 ? 1 : e) / (1 + e);
          u = r->pi == 1 ? -s : -r->pi * s * b / (1 - r->pi + r->pi * b);
          v = -u * (1 - 2 * s - u);
        }
        G[i] += u * t->b * t->m;
        k[i] += fmax(v, 0) * t->b * t->b * t->m;
      }
      IG_FOR(j, q) {
        R[i][j] = 0;
        IG_FOR(l, q) R[i][j] += k[i] * r->lz[l] * C[l * q + j];
      }
      IG_FOR(j, i + 1)
      H[i * d + j] = H[j * d + i] = (i == j ? k[i] : 0) - ig_dot(q, R[i], R[j]);
    }
    return 0;
  }
  int lap = !cens || (a->pilot && !a->retry);
  if (!a->retry && p == 5 && q == 2 && !a->in->limit &&
      !a->in->dpc_pi0_asym) {
    if (lap)
      return ll + logscale + ig_quadratic5(block, L, A, mode, m, C, G, H);
    return ll + logscale + ig_tensor5(a, block, L, A, mode, m, C, G, H);
  }
  int Q = lap        ? 1
          : q == 1   ? (a->retry    ? 32
                        : a->coarse ? 9
                                    : 15)
          : q == 2   ? (a->retry    ? 49
                        : a->coarse ? 9
                                    : 25)
          : a->retry ? 125
                     : 31;
  size_t z = d - p;
  double mass = 0, peak = -INFINITY;
  memset(G, 0, d * sizeof(double));
  memset(H, 0, d * d * sizeof(double));
  double F[p][7], U[d][3], V[7][9] = {{0}};
  int ix[7] = {0}, diag[7] = {0};
  if (lap)
    memset(U, 0, sizeof U);
  IG_FOR(i, p) {
    size_t j = 1;
    IG_FOR(l, q) IG_FOR(k, l + 1) {
      F[i][j] = block.r[i].z[l] * (k == l ? .5 * L[l * q + l] : 1);
      ix[j] = (int)k;
      diag[j++] = k == l;
    }
  }
  for (int node = 0; node < Q; node++) {
    double h[3], x[3] = {0}, diff[3], w[3], g[d], mm[p], me[p], ee = 0;
    int sign = 1;
    double lw = 0;
    if (!lap) {
      if (a->coarse && q == 1) {
        x[0] = ig_x9[node];
        lw = ig_w9[node];
      } else if (a->coarse && q == 2) {
        const double w3[] = {-.291759469228055, -.4054651081081644,
                             -.291759469228055};
        x[0] = (node % 3 - 1) * sqrt(3);
        x[1] = (node / 3 - 1) * sqrt(3);
        lw = w3[node % 3] + w3[node / 3];
      } else
        lw = ig_node(q, a->retry, node, x, &sign);
    }
    IG_FOR(j, q) {
      h[j] = mode[j] + ig_dot(q, C + j * q, x);
      diff[j] = h[j] - m[j];
    }
    ig_mv(q, A, diff, w);
    lw += logscale - .5 * ig_dot(q, diff, w);
    memset(g + p, 0, z * sizeof(double));
    IG_FOR(i, p) {
      ig_row *r = block.r + i;
      double mu = r->base + ig_dot(q, h, r->lz), s = 0, k = 0, t = r->ratio,
             em = 0;
      if (isfinite(r->y)) {
        double e = r->y - mu, v = e * e * r->prec;
        s = e * r->prec;
        k = r->prec;
        em = t * s;
        g[p] += .5 * t * (v - 1);
        ee += .5 * t * (t * v - (1 - t) * (v - 1));
      }
      IG_FOR(j, r->k) {
        ig_term *l = r->term + j;
        double u, bv, dt = l->at + l->bt * mu, y = l->a + l->b * mu;
        lw += l->m *
              (r->tobit ? ig_cdf(y, &u, &bv) : ig_missing(y, r->pi, &u, &bv));
        u *= l->m;
        bv *= l->m;
        s += u * l->b;
        k += bv * l->b * l->b;
        em += bv * dt * l->b - u * l->bt;
        g[p] += u * dt;
        ee += bv * dt * dt - u * (l->att + l->btt * mu);
      }
      g[i] = s;
      mm[i] = k;
      me[i] = em;
      for (size_t j = 1; j < z; j++)
        g[p + j] += s * F[i][j] * h[ix[j]];
    }
    if (lap) {
      /* Integrate the local quadratic analytically. In whitened coordinates
         score = const + U x + x' V x. Cov = U U' + 2 tr(V_i V_j). */
      IG_FOR(i, p) {
        ig_row *r = block.r + i;
        double rc[3] = {0};
        IG_FOR(b, q) {
          IG_FOR(k, q) rc[b] -= r->lz[k] * C[k * q + b];
          U[i][b] = mm[i] * rc[b];
          U[p][b] += me[i] * rc[b];
        }
        if (isfinite(r->y)) {
          double t = r->ratio, delta = .5 * t * r->prec * ig_dot(q, rc, rc);
          g[p] += delta;
          ee += (2 * t - 1) * delta;
          IG_FOR(b, q)
          IG_FOR(k, q) V[0][b * q + k] += .5 * t * r->prec * rc[b] * rc[k];
        }
        for (size_t j = 1; j < z; j++) {
          double *B = C + ix[j] * q, f = F[i][j],
                 v = f * mm[i] * ig_dot(q, rc, B);
          g[p + j] += v;
          H[(p + j) * d + p] += isfinite(r->y) ? r->ratio * v : 0;
          IG_FOR(b, q) {
            U[p + j][b] += f * (mm[i] * rc[b] * h[ix[j]] + g[i] * B[b]);
            IG_FOR(k, q)
            V[j][b * q + k] += .5 * mm[i] * f * (rc[b] * B[k] + rc[k] * B[b]);
          }
          for (size_t k = 1; k <= j; k++)
            H[(p + j) * d + p + k] +=
                mm[i] * f * F[i][k] * ig_dot(q, B, C + ix[k] * q);
        }
      }
      IG_FOR(i, d)
      IG_FOR(j, i + 1)
      H[i * d + j] -= ig_dot(q, U[i], U[j]) +
                      (j >= p ? 2 * ig_dot(qq, V[i - p], V[j - p]) : 0);
    }
    if (lw > peak) {
      if (node) {
        double f = exp(peak - lw);
        mass *= f;
        IG_FOR(i, d) {
          G[i] *= f;
          IG_FOR(j, i + 1) H[i * d + j] *= f;
        }
      }
      peak = lw;
    }
    double wt = sign * exp(lw - peak);
    mass += wt;
    IG_FOR(i, d) {
      double t = wt * g[i];
      G[i] += t;
      if (!lap)
        IG_FOR(j, i + 1) H[i * d + j] -= t * g[j];
    }
    H[p * d + p] += wt * ee;
    double sum[7][7] = {{0}}, em[7] = {0};
    IG_FOR(i, p) {
      double k = wt * mm[i], s = wt * me[i];
      H[i * d + i] += k;
      H[p * d + i] += s;
      for (size_t j = 1; j < z; j++) {
        double v = k * F[i][j];
        H[(p + j) * d + i] += v * h[ix[j]];
        em[j] += s * F[i][j];
        for (size_t l = 1; l <= j; l++)
          sum[j][l] += v * F[i][l];
      }
    }
    for (size_t j = 1; j < z; j++) {
      H[(p + j) * d + p] += em[j] * h[ix[j]];
      for (size_t k = 1; k <= j; k++)
        H[(p + j) * d + p + k] += sum[j][k] * h[ix[j]] * h[ix[k]];
    }
  }
  if (!(mass > 0))
    return NAN;
  IG_FOR(i, d) G[i] /= mass;
  IG_FOR(i, d) {
    IG_FOR(j, i + 1)
    H[i * d + j] = H[i * d + j] / mass + (lap ? 0 : G[i] * G[j]);
    if (i > p && diag[i - p])
      H[i * d + i] -= .5 * G[i];
    IG_FOR(j, i) H[j * d + i] = H[i * d + j];
  }
  return ll + peak + log(mass);
}
/* Project visit information once, with optional extra site column. */
static inline void ig_project_block(ig_block t, size_t p, size_t z, size_t d,
                                    double *G, double *H, const double *g,
                                    const double *M) {
  size_t n = t.n, D = n + z;
  IG_FOR(i, n) {
    const double *x = t.r[i].x;
    double v[p];
    memset(v, 0, sizeof v);
    IG_FOR(j, n) IG_FOR(k, p) v[k] += M[i * D + j] * t.r[j].x[k];
    IG_FOR(j, p) {
      G[j] += x[j] * g[i];
      IG_FOR(k, j + 1) H[j * d + k] += x[j] * v[k];
    }
    IG_FOR(j, z) IG_FOR(k, p) H[(p + j) * d + k] += M[(n + j) * D + i] * x[k];
    if (d > p + z && t.r->local == d - 1) {
      G[d - 1] += g[i];
      IG_FOR(k, p) H[(d - 1) * d + k] += v[k];
      IG_FOR(j, z) H[(d - 1) * d + p + j] += M[(n + j) * D + i];
      IG_FOR(j, n) H[d * d - 1] += M[i * D + j];
    }
  }
  IG_FOR(j, z) {
    G[p + j] += g[n + j];
    IG_FOR(k, j + 1) H[(p + j) * d + p + k] += M[(n + j) * D + n + k];
  }
}
/* Working Gaussian sensitivity: -dK = K dV K for fixed working noise.
   Form T = K X once per block. This avoids 2*z whole-proteome sweeps. */
static inline void ig_sensitivity(ig_data *a, ig_block t, const double *M,
                                  const double *L, size_t p, size_t q) {
  size_t n = t.n, D = n + 1 + q * (q + 1) / 2;
  double Z[3 * p], U[3 * p], *S = a->sensitivity;
  memset(Z, 0, sizeof Z);
  memset(U, 0, sizeof U);
  IG_FOR(i, n) {
    double T[p];
    memset(T, 0, sizeof T);
    IG_FOR(j, n) IG_FOR(k, p) T[k] += M[i * D + j] * t.r[j].x[k];
    IG_FOR(k, p) {
      IG_FOR(l, q) {
        Z[l * p + k] += t.r[i].z[l] * T[k];
        U[l * p + k] += t.r[i].lz[l] * T[k];
      }
      IG_FOR(l, p) S[k * p + l] += a->resid * T[k] * T[l];
    }
  }
  size_t m = 1;
  IG_FOR(i, q) IG_FOR(j, i + 1) {
    double c = i == j ? .5 * L[i * q + i] : 1;
    IG_FOR(k, p)
    IG_FOR(l, p)
    S[(m * p + k) * p + l] +=
        c * (Z[i * p + k] * U[j * p + l] + Z[i * p + l] * U[j * p + k]);
    m++;
  }
}
static double ig_cluster(ig_data *a, ig_block t, const double *L, size_t d,
                         double *G, double *H, int only) {
  size_t n = t.n, z = 1 + a->q * (a->q + 1) / 2, D = n + z;
  double small[16 * 17],
      *g = D <= 16 ? small : calloc(D * (D + 1), sizeof(double));
  if (!g)
    return NAN;
  double *M = g + D, ll = ig_local(a, t, L, g, M, only);
  if (only) {
    IG_FOR(i, n) {
      *G += g[i];
      IG_FOR(j, n) *H += M[i * D + j];
    }
  } else if (a->p == 8 && n == 5 && z == 4 && d == 12) {
    ig_block b = {t.r, 5};
    ig_project_block(b, 8, 4, 12, G, H, g, M);
    if (a->sensitivity)
      ig_sensitivity(a, b, M, L, 8, 2);
  } else {
    ig_project_block(t, a->p, z, d, G, H, g, M);
    if (a->sensitivity)
      ig_sensitivity(a, t, M, L, a->p, a->q);
  }
  if (g != small)
    free(g);
  return ll;
}
static void ig_sym(size_t d, double *H) {
  IG_FOR(i, d) IG_FOR(j, i) H[j * d + i] = H[i * d + j];
}
static double ig_site(ig_data *a, size_t lo, size_t hi, const double *L,
                      const double *beta, double v, size_t d, double *g,
                      double *H, int only) {
  memset(g, 0, d * sizeof(double));
  memset(H, 0, d * d * sizeof(double));
  double ll = 0;
  for (size_t i = lo; i < hi; i++) {
    ig_block b = a->blocks[i];
    IG_FOR(j, b.n) {
      b.r[j].local = d - 1;
      b.r[j].base += v;
    }
    ll += ig_cluster(a, b, L, d, g, H, only);
    IG_FOR(j, b.n) b.r[j].base = ig_dot(a->p, b.r[j].x, beta);
  }
  return ll;
}
static double ig_nested(ig_data *a, const double *b, const double *L, double *G,
                        double *H) {
  size_t d = a->d, last = d - 1;
  double tau = exp(b[last]), ll = 0;
  for (size_t lo = 0, hi; lo < a->nc; lo = hi) {
    hi = lo + 1;
    while (hi < a->nc && a->blocks[hi].r->batch == a->blocks[lo].r->batch)
      hi++;
    double mode = 0, scale = sqrt(tau), g[d], M[d * d], S[d], T[d * d],
           mass = 0, peak = -INFINITY;
    memset(S, 0, sizeof S);
    memset(T, 0, sizeof T);
    for (int it = 0; it < 8; it++) {
      ig_site(a, lo, hi, L, b, mode, 1, g, M, 1);
      scale = 1 / sqrt(1 / tau + fmax(M[0], 0));
      double step = (g[0] - mode / tau) * scale * scale;
      mode += step;
      if (fabs(step) < 1e-10)
        break;
    }
    IG_FOR(i, 9) {
      double v = mode + scale * ig_x9[i], s = v * v / tau;
      double lw = ig_w9[i] + log(scale / sqrt(tau)) - .5 * s +
                  ig_site(a, lo, hi, L, b, v, d, g, M, 0);
      g[last] = .5 * (s - 1);
      IG_FOR(j, last) M[last * d + j] = 0;
      M[d * d - 1] = .5 * s;
      if (lw > peak) {
        double f = exp(peak - lw);
        mass *= f;
        IG_FOR(j, d) {
          S[j] *= f;
          IG_FOR(k, j + 1) T[j * d + k] *= f;
        }
        peak = lw;
      }
      double wt = exp(lw - peak);
      mass += wt;
      IG_FOR(j, d) {
        S[j] += wt * g[j];
        IG_FOR(k, j + 1) T[j * d + k] += wt * (M[j * d + k] - g[j] * g[k]);
      }
    }
    ll += peak + log(mass);
    IG_FOR(j, d) {
      G[j] += S[j] / mass;
      IG_FOR(k, j + 1)
      H[j * d + k] += T[j * d + k] / mass + S[j] * S[k] / (mass * mass);
    }
  }
  return ll;
}
/* Laplace mode for w. With no censored visits K is constant in w:
   store its quadratic once. For the other patients work in local offsets. */
static double ig_cross(ig_data *a, const double *b, double *g, double *H,
                       size_t unused) {
  (void)unused;
  size_t B = a->nb, d = a->d, h = d - 1, p = a->p, q = a->q, z = h - p,
         BB = B * B, max = 0, sz = 0;
  double *w = a->warm, L[9], v = exp(b[h]), ll = NAN;
  ig_prepare(a, b, L);
  IG_FOR(i, a->nc) {
    size_t n = a->blocks[i].n;
    if (n > max)
      max = n;
    sz += n * n;
  }
  size_t D = max + z;
  double *buf =
      calloc(3 * BB + B * (3 + 2 * h) + sz + D * (D + 1), sizeof(double));
  if (!buf)
    return NAN;
  double *A = buf, *R = A + BB, *C = R + BB, *s = C + BB, *gw = s + B,
         *step = gw + B, *T = step + B, *U = T + h * B, *cache = U + h * B,
         *u = cache + sz, *M = u + D;
  IG_FOR(i, a->nc) {
    ig_block t = a->blocks[i];
    size_t n = t.n;
    int cens = 0;
    IG_FOR(j, n) cens |= t.r[j].k != 0;
    t.r->local = cens;
    if (!cens) {
      ig_local(a, t, L, u, M, 2);
      IG_FOR(j, n) {
        size_t k = t.r[j].batch;
        s[k] += u[j];
        IG_FOR(l, n) R[k * B + t.r[l].batch] += M[j * (n + z) + l];
      }
    }
  }
  IG_FOR(i, B) R[i * B + i] += 1 / v;
  for (int it = 0; it < 6; it++) {
    memcpy(A, R, BB * sizeof(double));
    IG_FOR(i, B) step[i] = s[i] - ig_dot(B, R + i * B, w);
    IG_FOR(i, a->nc) {
      ig_block t = a->blocks[i];
      size_t n = t.n;
      if (!t.r->local)
        continue;
      IG_FOR(j, n) t.r[j].base = ig_dot(p, t.r[j].x, b) + w[t.r[j].batch];
      ig_local(a, t, L, u, M, 2);
      IG_FOR(j, n) {
        size_t k = t.r[j].batch;
        step[k] += u[j];
        IG_FOR(l, n) A[k * B + t.r[l].batch] += M[j * (n + z) + l];
      }
    }
    if (!isfinite(ig_chol(B, A)))
      goto end;
    ig_solve(B, A, step);
    IG_FOR(i, B) w[i] += step[i];
    if (ig_dot(B, step, step) < 1e-12 * B)
      break;
  }
  /* Re-evaluate full conditional Louis information at this mode. */
  memset(A, 0, BB * sizeof(double));
  ll = -.5 * ig_dot(B, w, w) / v;
  IG_FOR(i, B) {
    gw[i] = -w[i] / v;
    A[i * B + i] = 1 / v;
  }
  size_t start = 0;
  IG_FOR(i, a->nc) {
    ig_block t = a->blocks[i];
    size_t n = t.n, r = n + z;
    IG_FOR(j, n) t.r[j].base = ig_dot(p, t.r[j].x, b) + w[t.r[j].batch];
    ll += ig_local(a, t, L, u, M, 0);
    ig_project_block(t, p, z, d, g, H, u, M);
    IG_FOR(j, n) {
      size_t k = t.r[j].batch;
      gw[k] += u[j];
      IG_FOR(l, n) {
        double m = M[j * r + l];
        cache[start++] = m;
        A[k * B + t.r[l].batch] += m;
        IG_FOR(m0, p) T[m0 * B + k] += m * t.r[l].x[m0];
      }
      IG_FOR(l, z) T[(p + l) * B + k] += M[(n + l) * r + j];
    }
  }
  double ld = ig_chol(B, A);
  if (!isfinite(ld)) {
    ll = NAN;
    goto end;
  }
  ll -= .5 * (ld + B * b[h]);
  IG_FOR(i, B) {
    C[i * B + i] = 1;
    ig_solve(B, A, C + i * B);
  }
  /* Profile Schur complement and one Newton correction for the difference
     between the Laplace and AGHQ batch scores. */
  IG_FOR(i, h) {
    IG_FOR(j, B) U[i * B + j] = ig_dot(B, T + i * B, C + j * B);
    g[i] -= ig_dot(B, U + i * B, gw);
    IG_FOR(j, i + 1) H[i * d + j] -= ig_dot(B, U + i * B, T + j * B);
  }
  ig_mv(B, C, gw, step);
  ll += .5 * ig_dot(B, step, gw);
  double tr = 0, fish = 0;
  IG_FOR(i, B) {
    step[i] += w[i];
    tr += C[i * B + i];
    IG_FOR(j, B) {
      double e = (i == j) - C[i * B + j] / v;
      fish += e * e;
    }
  }
  g[h] = .5 * ((ig_dot(B, step, step) + tr) / v - B);
  H[h * d + h] = .5 * fish;
  /* Working-Gaussian derivative of the determinant in variance
     coordinates: +trace(C W' K dV K W)/2. Orthogonal Fisher scoring
     for log batch variance. Higher censoring derivatives are omitted. */
  start = 0;
  IG_FOR(i, a->nc) {
    ig_block t = a->blocks[i];
    size_t n = t.n;
    double *K = cache + start;
    IG_FOR(j, n) IG_FOR(l, n) {
      double m = 0;
      IG_FOR(k, n) m += K[j * n + k] * C[t.r[k].batch * B + t.r[l].batch];
      M[j * n + l] = m;
    }
    IG_FOR(j, n) IG_FOR(l, n) {
      double m = ig_dot(n, M + j * n, K + l * n);
      if (j == l)
        g[p] += .5 * a->resid * m;
      size_t k = p + 1;
      IG_FOR(y, q) IG_FOR(x, y + 1) {
        g[k++] +=
            m * t.r[j].z[y] * t.r[l].lz[x] * (x == y ? .5 * L[y * q + x] : 1);
      }
    }
    start += n * n;
  }
end:
  free(buf);
  return ll;
}
static double ig_eval(ig_data *a, const double *b, double *g, double *H,
                      int beta_only) {
  size_t d = a->d;
  double L[9], ll = 0;
  memset(g, 0, d * sizeof(double));
  memset(H, 0, d * d * sizeof(double));
  if (a->in->topology == 2)
    ll = ig_cross(a, b, g, H, beta_only ? a->p : d);
  else {
    ig_prepare(a, b, L);
    if (a->in->topology == 1)
      ll = ig_nested(a, b, L, g, H);
    else
      IG_FOR(i, a->nc) ll += ig_cluster(a, a->blocks[i], L, d, g, H, 0);
  }
  ig_sym(d, H);
  return ll;
}
/* Marginal log variances xi are row log squared norms of L, not log
   squared Cholesky diagonals. J and K differentiate this map. */
static size_t ig_xi(size_t q, int extra, const double *t, double *x, double *J,
                    double *K) {
  size_t z = 1 + q * (q + 1) / 2 + extra, v = q + 1 + extra, k = 1;
  memset(J, 0, v * z * sizeof(double));
  memset(K, 0, v * z * z * sizeof(double));
  x[0] = t[0];
  J[0] = 1;
  IG_FOR(i, q) {
    double r = exp(t[k + i]) + ig_dot(i, t + k, t + k);
    x[i + 1] = log(r);
    double *j = J + (i + 1) * z, *h = K + (i + 1) * z * z;
    IG_FOR(l, i + 1) {
      j[k + l] = (l == i ? exp(t[k + i]) : 2 * t[k + l]) / r;
      h[(k + l) * z + k + l] = (l == i ? exp(t[k + i]) : 2) / r;
    }
    IG_FOR(l, i + 1)
    IG_FOR(m, i + 1) h[(k + l) * z + k + m] -= j[k + l] * j[k + m];
    k += i + 1;
  }
  if (extra) {
    x[v - 1] = t[z - 1];
    J[v * z - 1] = 1;
  }
  return v;
}
typedef struct {
  double x[5], V[25], mu[5], prec[25], mean, weight;
  int eligible, ok;
} ig_prior;
static double ig_objective(ig_data *a, const double *b, ig_prior *r, double *g,
                           double *H) {
  if (a->sensitivity)
    memset(a->sensitivity, 0, (a->d - a->p) * a->p * a->p * sizeof(double));
  double ll = ig_eval(a, b, g, H, 0);
  size_t p = a->p, d = a->d, z = d - p;
  double x[5], J[40], K[320], u[5];
  size_t v = ig_xi(a->q, a->nb > 0, b + p, x, J, K);
  IG_FOR(i, v) x[i] -= r->mu[i];
  ig_mv(v, r->prec, x, u);
  ll -= .5 * ig_dot(v, x, u);
  IG_FOR(i, v) IG_FOR(j, z) {
    g[p + j] -= J[i * z + j] * u[i];
    IG_FOR(k, z) {
      double s = K[(i * z + j) * z + k] * u[i];
      IG_FOR(l, v) s += J[i * z + j] * r->prec[i * v + l] * J[l * z + k];
      H[(p + j) * d + p + k] += s;
    }
  }
  for (size_t i = 0; i < p; i++) {
    ll -= .5 * a->ridge * b[i] * b[i];
    g[i] -= a->ridge * b[i];
    H[i * d + i] += a->ridge;
  }
  size_t k = p + 1;
  IG_FOR(i, a->q) {
    size_t m = k + i;
    double w = .25 * exp(-b[m]);
    IG_FOR(l, i) {
      size_t j = k + l;
      double t = w * b[j], s = .5 * b[j] * t;
      ll -= s;
      g[j] -= t;
      g[m] += s;
      H[j * d + j] += w;
      H[m * d + m] += s;
      H[m * d + j] -= t;
      H[j * d + m] -= t;
    }
    k += i + 1;
  }
  return ll;
}
static int ig_optim(ig_data *a, double *b, ig_prior *r, double *W) {
  size_t d = a->d;
  double oldg[d], oldb[d];
  double g[d], H[d * d], trial[d], step[d], gt[d], Ht[d * d];
  double ll = ig_objective(a, b, r, g, H);
  for (int it = 0; it < 40 && isfinite(ll); it++) {
    double ridge = 0;
    /* Q has unit column norms. Match the scale of the variance
       component block by damping the mean squared fitted change. */
    while (!ig_inv(d, ridge ? Ht : H, W, 0)) {
      ridge = ridge ? ridge * 5 : .01;
      if (ridge > 1e7)
        return 0;
      memcpy(Ht, H, sizeof Ht);
      IG_FOR(i, d) Ht[i * d + i] += i < a->p ? ridge / a->n : ridge;
    }
    ig_mv(d, W, g, step);
    if (a->q == 1 && a->in->topology == 2 && !a->pilot && it > 0 && !ridge) {
      /* One-step multisecant correction to the working Hessian solve.
         Ignore the secant when switching quadrature or outside its trust
         radius. */
      double r0[d], dx[d], u[d];
      IG_FOR(j, d) {
        r0[j] = oldg[j] - g[j];
        dx[j] = b[j] - oldb[j];
      }
      ig_mv(d, W, r0, u);
      double den = ig_dot(d, u, u);
      if (den > 0 && ig_dot(d, dx, dx) < 4 * den &&
          ig_dot(d, dx, u) > .2 * den) {
        double f = ig_dot(d, u, step) / den;
        IG_FOR(j, d) step[j] += f * (dx[j] - u[j]);
      }
    }
    IG_FOR(j, d) {
      oldg[j] = g[j];
      oldb[j] = b[j];
    }
    /* RMS fitted-value change, invariant under orthogonal rotations. */
    double mx = sqrt(ig_dot(a->p, step, step) / a->n);
    for (size_t i = a->p; i < d; i++) {
      if (!isfinite(step[i]))
        return 0;
      mx = fmax(mx, fabs(step[i]));
    }
    if (!isfinite(mx))
      return 0;
    if (a->pilot && !a->retry && (it >= 4 || (!ridge && mx < .002)))
      return 1;
    if (!a->pilot)
      a->iterations++;
    if (a->coarse && (mx < .005 || it >= 5)) {
      a->coarse = 0;
      if (a->q >= 2 && !a->nb)
        a->sensitivity = a->work;
      ll = ig_objective(a, b, r, g, H);
      continue;
    }
    if (!ridge && mx < 1e-6)
      return 1;
    double f = 1 / fmax(1, mx);
    for (;; f *= .5) {
      IG_FOR(i, d) trial[i] = b[i] + step[i] * f;
      double y = ig_objective(a, trial, r, gt, Ht);
      if (isfinite(y) &&
          (y >= ll - 1e-7 || (a->pilot && !a->retry) ||
           ((a->nb || a->q > 1 || a->in->limit) && mx * f < .15))) {
        memcpy(b, trial, sizeof trial);
        memcpy(H, Ht, sizeof Ht);
        memcpy(g, gt, sizeof gt);
        ll = y;
        break;
      }
      if (f < 1e-6)
        return 0;
    }
  }
  return 0;
}
/* Symmetric Jacobi eigensolver for the small prior covariance. */
static void ig_project(size_t v, double *A) {
  double Q[25] = {0};
  IG_FOR(i, v) Q[i * v + i] = 1;
  for (int it = 0; it < 128; it++) {
    double best = 1e-14;
    size_t j = 0, k = 0;
    IG_FOR(i, v) IG_FOR(l, i) if (fabs(A[i * v + l]) > best) {
      best = fabs(A[i * v + l]);
      j = i;
      k = l;
    }
    if (j == k)
      break;
    double t = .5 * atan2(2 * A[j * v + k], A[k * v + k] - A[j * v + j]),
           c = cos(t), s = sin(t);
    IG_FOR(i, v) {
      double x = A[i * v + j], y = A[i * v + k];
      A[i * v + j] = c * x - s * y;
      A[i * v + k] = s * x + c * y;
      x = Q[i * v + j];
      y = Q[i * v + k];
      Q[i * v + j] = c * x - s * y;
      Q[i * v + k] = s * x + c * y;
    }
    IG_FOR(i, v) {
      double x = A[j * v + i], y = A[k * v + i];
      A[j * v + i] = c * x - s * y;
      A[k * v + i] = s * x + c * y;
    }
  }
  double eig[5];
  IG_FOR(i, v) eig[i] = fmin(2.5, fmax(.04, A[i * v + i]));
  IG_FOR(i, v) IG_FOR(j, v) {
    double s = 0;
    IG_FOR(k, v) s += Q[i * v + k] * eig[k] * Q[j * v + k];
    A[i * v + j] = s;
  }
}
static double ig_quant(const double *x, size_t n, double f) {
  double k = (n - 1) * f;
  size_t i = (size_t)k;
  return x[i] + (k - i) * (x[i + (i + 1 < n)] - x[i]);
}
static int ig_eb(size_t G, size_t v, ig_prior *r, double *diag) {
  ig_index *ix = calloc(G, sizeof *ix);
  double *buf = calloc(G, sizeof(double));
  if (!ix || !buf) {
    free(ix);
    free(buf);
    return -2;
  }
  size_t n = 0;
  IG_FOR(i, G) if (r[i].eligible) ix[n++] = (ig_index){r[i].mean, i};
  qsort(ix, n, sizeof *ix, ig_order);
  size_t bins = (size_t)fmin(5, fmax(1, n / 40));
  double edge[5], mu[25] = {0}, A[25] = {0}, prec[25], low[5], high[5];
  if (n >= 2) {
    IG_FOR(j, bins) {
      size_t lo = n * j / bins, hi = n * (j + 1) / bins, len = hi - lo,
             trim = len / 10;
      edge[j] = ix[hi - 1].a;
      IG_FOR(k, v) {
        IG_FOR(i, len) buf[i] = r[ix[lo + i].i].x[k];
        qsort(buf, len, sizeof(double), ig_double);
        for (size_t i = trim; i < len - trim; i++)
          mu[j * v + k] += buf[i] / (len - 2 * trim);
      }
    }
    IG_FOR(i, G) {
      size_t j = 0;
      while (j + 1 < bins && r[i].mean > edge[j])
        j++;
      memcpy(r[i].mu, mu + j * v, v * sizeof(double));
    }
    IG_FOR(k, v) {
      IG_FOR(i, n) {
        ig_prior *t = r + ix[i].i;
        buf[i] = t->x[k] - t->mu[k];
      }
      qsort(buf, n, sizeof(double), ig_double);
      low[k] = ig_quant(buf, n, .05);
      high[k] = ig_quant(buf, n, .92);
    }
    IG_FOR(i, n) {
      ig_prior *t = r + ix[i].i;
      double d[5];
      IG_FOR(k, v) d[k] = fmin(high[k], fmax(low[k], t->x[k] - t->mu[k]));
      IG_FOR(j, v)
      IG_FOR(k, v) A[j * v + k] += d[j] * d[k] / (n - 1) - t->V[j * v + k] / n;
    }
    ig_project(v, A);
    ig_inv(v, A, prec, 0);
    IG_FOR(i, G) if (r[i].ok) {
      double B[25], W[25], d[5], u[5];
      IG_FOR(j, v * v) B[j] = A[j] + r[i].V[j];
      IG_FOR(j, v) d[j] = r[i].x[j] - r[i].mu[j];
      double dist = 0;
      if (ig_inv(v, B, W, 0)) {
        ig_mv(v, W, d, u);
        dist = ig_dot(v, d, u) / 9;
      }
      r[i].weight = fmax(.02, 1 / (1 + dist * dist));
      IG_FOR(j, v * v) r[i].prec[j] = prec[j] * r[i].weight;
    }
  }
  if (diag) {
    diag[0] = n;
    diag[1] = bins;
    memcpy(diag + 2, A, v * v * sizeof(double));
  }
  free(ix);
  free(buf);
  return 0;
}
/* Regularised incomplete beta via continued fraction. */
static inline double ig_t_sf_two_sided(double t, double df) {
  if (!(df > 0) || isnan(t))
    return NAN;
  if (!t)
    return 1;
  if (isinf(t))
    return 0;
  double a = .5 * df, b = .5, x = df / (df + t * t);
  if (x == 1)
    return 1;
  if (x == 0)
    return 0;
  int rev = x > (a + 1) / (a + b + 2);
  if (rev) {
    x = 1 - x;
    b = a;
    a = .5;
  }
  double f =
      exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log1p(-x)) /
      a;
  double c = 1, d = 1 / (1 - (a + b) * x / (a + 1)), h = d;
  for (int m = 1; m <= 512; m++) {
    double delta = 1;
    for (int i = 0; i < 2; i++) {
      double z =
          i ? -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
            : m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m));
      d = 1 + z * d;
      c = 1 + z / c;
      if (fabs(c) < 1e-300)
        c = 1e-300;
      if (fabs(d) < 1e-300)
        d = 1e-300;
      d = 1 / d;
      delta = d * c;
      h *= delta;
    }
    if (fabs(delta - 1) < 1e-14)
      break;
  }
  return rev ? 1 - f * h : f * h;
}
static int ig_kr(ig_data *a, double *b, const double *W, double *out) {
  size_t p = a->p, d = a->d, z = d - p;
  const double *c = a->in->c_vec;
  double H[d * d], g[d], A[p * p], phi[p * p], x[p], D[z * p], grad[z];
  /* A fourth-order centred stencil avoids amplifying basis roundoff
     in the variance derivatives used for the degrees of freedom. */
  const double h = .01;
  const int shift[] = {-2, -1, 1, 2}, weight[] = {1, -8, 8, -1};
  double v = 0, den = 0;
  if (a->in->limit && a->q == 1 && !a->nb) {
    double u[2] = {0}, R[d * d];
    IG_FOR(i, p) IG_FOR(j, p) v += c[i] * W[i * d + j] * c[j];
    IG_FOR(k, 2) {
      double saved = b[p + k];
      IG_FOR(side, 4) {
        b[p + k] = saved + shift[side] * h;
        double ll = ig_eval(a, b, g, H, 0);
        b[p + k] = saved;
        H[p * d + p] += 4;
        H[d * d - 1] += 4;
        for (size_t i = 0; i < p; i++)
          H[i * d + i] += a->ridge;
        if (!isfinite(ll) || !ig_inv(d, H, R, 0))
          return 0;
        IG_FOR(i, p)
        IG_FOR(j, p) u[k] += weight[side] * c[i] * R[i * d + j] * c[j] / (12 * h);
      }
    }
    IG_FOR(i, 2) IG_FOR(j, 2) den += u[i] * W[(p + i) * d + p + j] * u[j];
  } else if (a->nb) {
    IG_FOR(i, p) IG_FOR(j, p) v += c[i] * W[i * d + j] * c[j];
  } else {
    if (a->sensitivity) {
      if (!ig_inv(d, W, H, 0))
        return 0;
    } else if (!isfinite(ig_eval(a, b, g, H, 1)))
      return 0;
    IG_FOR(i, p) IG_FOR(j, p) {
      A[i * p + j] =
          H[i * d + j] + (i == j && !a->sensitivity ? a->ridge : 0);
      v += c[i] * c[j] * W[i * d + j];
    }
    if (!ig_inv(p, A, phi, 0))
      return 0;
    ig_mv(p, phi, c, x);
    memset(D, 0, sizeof D);
    IG_FOR(k, z) {
      if (a->sensitivity) {
        ig_mv(p, a->sensitivity + k * p * p, x, D + k * p);
        grad[k] = ig_dot(p, x, D + k * p);
        continue;
      }
      double t = b[p + k];
      IG_FOR(side, 4) {
        b[p + k] = t + h * shift[side];
        double ll = ig_eval(a, b, g, H, 1);
        b[p + k] = t;
        if (!isfinite(ll))
          return 0;
        IG_FOR(i, p) D[k * p + i] -= weight[side] * ig_dot(p, H + i * d, x) / (12 * h);
      }
      grad[k] = ig_dot(p, x, D + k * p);
    }
    IG_FOR(i, z) {
      double y[p];
      ig_mv(p, phi, D + i * p, y);
      IG_FOR(j, z) {
        double w = W[(p + i) * d + p + j];
        v += w * ig_dot(p, y, D + j * p);
        den += w * grad[i] * grad[j];
      }
    }
  }
  if (!(v > 0 && v <= 100) || !isfinite(den))
    return 0;
  out[0] = ig_dot(p, b, c);
  out[1] = sqrt(v);
  out[2] = fmax(1, fmin((double)a->obs - p + 15, 2 * v * v / fmax(den, 1e-30)));
  out[5] = out[2];
  if (a->q > 1 || a->nb) {
    /* Slope covariance needs replication. Cap by independent replicated
       subjects and use a residual-df correction for estimating the mean. */
    double units = a->q > 1 ? a->rep : a->nc;
    out[2] = fmax(1, fmin(out[2], units - p));
    if (units > p)
      out[1] *= sqrt(units / (units - p));
  }
  if (a->in->limit && a->q == 1 && !a->nb)
    out[2] = fmax(1, 2 * v * v / fmax(den, 1e-30));
  out[3] = out[0] / out[1];
  out[4] = ig_t_sf_two_sided(out[3], out[2]);
  return isfinite(out[4]);
}
static int ig_fit(ig_data *a, ig_prior *r, double *b, int pass, double *out) {
  size_t d = a->d, p = a->p, z = d - p, v = a->q + 1 + (a->nb > 0);
  double sensitivity[z * p * p];
  double W[d * d], J[40], K[320], init[d];
  a->pilot = !pass;
  a->coarse = pass && !a->retry && a->q <= 2 && a->in->topology != 1;
  if (!pass) {
    r->mean = a->mean;
    memset(b, 0, sizeof init);
    /* Start at the projection of the constant mean, even when
       there is no explicit intercept in the fixed design. */
    IG_FOR(i, a->nc) IG_FOR(l, a->blocks[i].n) {
      const double *x = a->blocks[i].r[l].x;
      IG_FOR(j, p) b[j] += a->mean * x[j];
    }
    IG_FOR(i, v) {
      r->prec[i * v + i] = a->in->limit ? .1 : .05;
      r->mu[i] = 0;
    }
    b[p] = log(.5 * a->var);
    size_t k = p + 1;
    IG_FOR(i, a->q) {
      b[k + i] = log(.5 * a->var / a->q);
      k += i + 1;
    }
    if (a->nb)
      b[d - 1] = log(.25 * a->var);
  }
  /* A single crossed fit has no between-protein variance estimate. */
  if (pass && a->in->topology == 2 && a->in->G == 1 && a->q > 1) {
    IG_FOR(j, v) {
      r->mu[j] = log(a->var / v);
      r->prec[j * v + j] = 1;
    }
  }
  if (a->in->topology == 2 && a->q == 1 && pass) {
    /* When few patient pairs identify the random effects, avoid
       downweighting the EB prior on the basis of a weak pilot. */
    if (a->rep < 2 * p || a->obs < a->n / 5) {
      IG_FOR(j, v) {
        IG_FOR(k, v) r->prec[j * v + k] /= r->weight > 0 ? r->weight : 1;
        r->prec[j * v + j] += 1;
        b[p + j] = r->mu[j];
      }
    }
  }
  memcpy(init, b, sizeof init);
  for (;;) {
    if (pass && a->q >= 2 && !a->nb && !a->coarse)
      a->sensitivity = sensitivity;
    a->work = sensitivity;
    if (ig_optim(a, b, r, W) && (!pass || ig_kr(a, b, W, out)))
      break;
    if (a->retry ||
        (a->q == 1 && a->in->topology == 2 && pass && a->iterations >= 30))
      return 0;
    a->retry = 1;
    a->coarse = 0;
    memcpy(b, init, sizeof init);
    memset(a->warm, 0, a->nb * sizeof(double));
  }
  ig_xi(a->q, a->nb > 0, b + p, r->x, J, K);
  if (!pass) {
    double trace = 0;
    IG_FOR(i, v) IG_FOR(j, v) {
      double s = 0;
      IG_FOR(l, z)
      IG_FOR(k, z) s += J[i * z + l] * W[(p + l) * d + p + k] * J[j * z + k];
      r->V[i * v + j] = s;
      if (i == j)
        trace += s;
    }
    r->eligible = a->obs >= p + IG_MIN_RESIDUAL_DF && a->rep && trace < 4;
    r->ok = 1;
  }
  return 1;
}
ICE_GLMM_API int ice_glmm_proteome_fit_v31_c(const ig_input *in, double *delta,
                                             double *se, double *df, double *t,
                                             double *pv, double *theta,
                                             double *diag) {
  if (!in || in->G < 1 || in->N < 1 || in->P < 1 ||
      in->P > in->N || in->P > 64 || in->q < 1 || in->q > 3 || in->topology < 0 ||
      in->topology > 2 || !in->X || !in->Z || !in->eta_obs || !in->cluster_id ||
      !in->c_vec || (in->topology && !in->batch_id))
    return -1;
  size_t G = in->G, q = in->q, v = q + 1 + (in->topology != 0),
         d = (size_t)in->P + 1 + q * (q + 1) / 2 + (in->topology != 0);
  double scale, unit[64] = {0};
  double *Q = calloc((size_t)in->N * in->P, sizeof *Q);
  if (!Q) return -2;
  int status_qr = ig_qr(in, Q, &scale);
  if (status_qr) {
    free(Q);
    return status_qr;
  }
  ig_input rotated = *in;
  unit[in->P - 1] = 1;
  rotated.X = Q;
  rotated.c_vec = unit;
  in = &rotated;
  double *B = calloc(G * d, sizeof(double));
  ig_prior *r = calloc(G, sizeof *r);
  int rc = 0, fail = 0;
  double *cols[] = {delta, se, df, t, pv};
  if (!B || !r) {
    free(Q);
    free(B);
    free(r);
    return -2;
  }
  for (int pass = 0; pass < 2; pass++) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) reduction(min : rc)             \
    reduction(+ : fail)
#endif
    for (size_t i = 0; i < G; i++) {
      ig_data a = {0};
      double out[6] = {0};
      int status = pass && !r[i].ok ? 1 : ig_setup(&a, in, i);
      if (status < rc)
        rc = status;
      int ok = !status && ig_fit(&a, r + i, B + i * d, pass, out);
      if (pass) {
        fail += !ok;
        if (in->iterations)
          in->iterations[i] = a.iterations;
        if (in->uncapped_df)
          in->uncapped_df[i] = ok ? out[5] : NAN;
        if (ok) {
          out[0] *= scale;
          out[1] *= scale;
        }
        IG_FOR(j, 5) if (cols[j]) cols[j][i] = ok ? out[j] : NAN;
        if (theta)
          IG_FOR(j, v) theta[i * v + j] = ok ? r[i].x[j] : NAN;
      }
      ig_free(&a);
    }
    if (rc < 0)
      break;
    if (!pass) {
      if (in->limit && q == 1 && !in->topology) {
        /* Match the CSF reference independent log-variance penalties. */
        double *tmp = calloc(G, sizeof(double));
        if (!tmp) {
          rc = -2;
          break;
        }
        size_t n = 0;
        IG_FOR(j, 2) {
          n = 0;
          IG_FOR(i, G) if (r[i].ok) tmp[n++] = r[i].x[j];
          if (!n)
            break;
          qsort(tmp, n, sizeof(double), ig_double);
          double lo = ig_quant(tmp, n, .05), hi = ig_quant(tmp, n, .95),
                 avg = 0;
          IG_FOR(i, n) avg += fmin(hi, fmax(lo, tmp[i])) / n;
          IG_FOR(i, G) {
            r[i].mu[j] = avg;
            r[i].prec[3 * j] = 4;
          }
        }
        free(tmp);
        if (diag) {
          memset(diag, 0, 6 * sizeof(double));
          diag[0] = n;
          diag[1] = 1;
          diag[2] = diag[5] = .25;
        }
      } else if ((rc = ig_eb(G, v, r, diag)) < 0)
        break;
    }
  }
  free(Q);
  free(B);
  free(r);
  return rc < 0 ? rc : fail;
}
#undef IG_FOR
#undef IG_K
#endif
