#include "qm_spatial.h"
#include <float.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
static int thread_index(void) { return omp_get_thread_num(); }
static int max_threads(void) { return omp_get_max_threads(); }
static int num_procs(void) { return omp_get_num_procs(); }
#else
static int thread_index(void) { return 0; }
static int max_threads(void) { return 1; }
static int num_procs(void) { return 1; }
#endif
#include <stdlib.h>
#include <string.h>

#define MC_TOTAL 10000
#define MAX_ORBIT 1048576
#define LOG2E_QM 1.4426950408889634074

struct qm_spatial_plan {
  qm_spatial_config cfg;
  qm_spatial_support diag;
  int32_t *donor, *tile, *component, *fovs;
  double *scale, *weight;
  int has_slides, mode;
};

static void *array(int64_t n, size_t size) {
  return n > 0 && (uint64_t)n <= SIZE_MAX / size ? calloc((size_t)n, size)
                                                 : NULL;
}

void qm_spatial_plan_free(qm_spatial_plan *p) {
  if (!p)
    return;
  free(p->donor);
  free(p->tile);
  free(p->component);
  free(p->fovs);
  free(p->scale);
  free(p->weight);
  free(p);
}

int qm_spatial_diagnostics(const qm_spatial_plan *p, qm_spatial_support *s) {
  if (!p || !s)
    return -1;
  *s = p->diag;
  return 0;
}

typedef struct {
  int64_t x, y;
  int32_t f, i;
} record;

static unsigned digit(record r, int pass) {
  const uint64_t bias = UINT64_C(1) << 63;
  uint64_t key = pass < 8    ? ((uint64_t)r.y ^ bias)
                 : pass < 16 ? ((uint64_t)r.x ^ bias)
                             : (uint32_t)r.f;
  return (unsigned)(key >> (8 * (pass % 8))) & 255u;
}

/* Stable LSD radix passes, even number of passes leaves output in a. */
static void radix(record *a, record *b, int n) {
  for (int pass = 0; pass < 20; pass++) {
    int count[256] = {0};
    for (int i = 0; i < n; i++)
      count[digit(a[i], pass)]++;
    int offset = 0;
    for (int j = 0; j < 256; j++) {
      int k = count[j];
      count[j] = offset;
      offset += k;
    }
    for (int i = 0; i < n; i++)
      b[count[digit(a[i], pass)]++] = a[i];
    record *tmp = a;
    a = b;
    b = tmp;
  }
}

static int root(int *parent, int d) {
  while (parent[d] != d) {
    parent[d] = parent[parent[d]];
    d = parent[d];
  }
  return d;
}

int qm_spatial_plan_create_ex(const qm_spatial_config *c,
                              const qm_spatial_cells *a, int mode,
                              const int32_t *slide, qm_spatial_plan **out) {
  if (!out)
    return -1;
  *out = NULL;
  if (!c || !a || !a->x || !a->y || !a->donor || !a->section || !a->library ||
      !a->niche || c->abi_version != 1 || c->n_cells <= 0 ||
      c->n_cells > INT32_MAX || c->n_donors < 1 || c->n_sections < 1 ||
      c->n_donors > c->n_cells || c->n_sections > c->n_cells ||
      c->min_cells < 1 || c->min_fovs < 1 || !isfinite(c->tile_width) ||
      c->tile_width <= 0 || c->n_threads < 1 || c->inference < 0 ||
      c->inference > QM_SPATIAL_AEL_BARTLETT_F ||
      (c->inference == QM_SPATIAL_DONOR_SLIDE_COMPONENT && !slide) ||
      mode < QM_SPATIAL_MATCHED || mode > QM_SPATIAL_BROAD)
    return -1;
  int n = (int)c->n_cells, D = c->n_donors, F = c->n_sections, rc = -2;
  qm_spatial_plan *p = calloc(1, sizeof(*p));
  if (!p)
    return -2;
  p->cfg = *c;
  p->mode = mode;
  p->has_slides = slide != NULL;
  p->donor = array(n, sizeof(int32_t));
  p->scale = array(n, sizeof(double));
  p->tile = array(n, sizeof(int32_t));
  p->weight = array(n, sizeof(double));
  p->component = array(D, sizeof(int32_t));
  p->fovs = array(D, sizeof(int32_t));
  record *rows = array(n, sizeof(record)), *tmp = array(n, sizeof(record));
  int *first = array(F, sizeof(int)), *owner = array(F, sizeof(int)),
      *tiles = array(F, sizeof(int));
  int *parent = array(D, sizeof(int)), *label = array(D, sizeof(int));
  int *seen = array(F, sizeof(int));
  if (!p->donor || !p->scale || !p->tile || !p->weight || !p->component ||
      !p->fovs || !rows || !tmp || !first || !owner || !tiles || !parent ||
      !label || !seen)
    goto done;
  rc = -1;
  for (int d = 0; d < D; d++)
    parent[d] = d;
  int used = 0;
  for (int i = 0; i < n; i++) {
    int d = a->donor[i], f = a->section[i], z = a->niche[i];
    if (d < 0 || d >= D || f < 0 || f >= F || z < -1 || z > 1 ||
        !isfinite(a->x[i]) || !isfinite(a->y[i]) || !isfinite(a->library[i]) ||
        a->library[i] <= 0)
      goto done;
    if (first[f]) {
      int j = first[f] - 1;
      if (d != a->donor[j] || (slide && slide[i] != slide[j]))
        goto done;
    } else {
      first[f] = i + 1;
      if (slide) {
        int s = slide[i];
        if (s < 0 || s >= F)
          goto done;
      }
    }
    p->donor[i] = d;
    p->scale[i] = 1000 / a->library[i];
    p->tile[i] = -1;
    if (!isfinite(p->scale[i]))
      goto done;
    if (z < 0)
      continue;
    double x = mode == QM_SPATIAL_MATCHED ? floor(a->x[i] / c->tile_width) : 0;
    double y = mode == QM_SPATIAL_MATCHED ? floor(a->y[i] / c->tile_width) : 0;
    if (x < -0x1p63 || x >= 0x1p63 || y < -0x1p63 || y >= 0x1p63)
      goto done;
    rows[used++] =
        (record){(int64_t)x, (int64_t)y, mode == QM_SPATIAL_BROAD ? d : f, i};
  }
  radix(rows, tmp, used);
  /* First pass stores the signed within-tile coefficients. Broad contrasts
     pool niches over the donor, irrespective of their spatial overlap. */
  int group = 0;
  for (int j = 0, k; j < used; j = k) {
    record r = rows[j];
    int count[2] = {0};
    for (k = j;
         k < used && rows[k].f == r.f && rows[k].x == r.x && rows[k].y == r.y;
         k++)
      count[a->niche[rows[k].i]]++;
    if (mode == QM_SPATIAL_BETWEEN
            ? k - j < c->min_cells
            : (count[0] < c->min_cells || count[1] < c->min_cells))
      continue;
    int d = p->donor[r.i];
    if (mode != QM_SPATIAL_BROAD && !tiles[r.f]++)
      p->fovs[d]++;
    for (int m = j; m < k; m++) {
      int i = rows[m].i, z = a->niche[i], f = a->section[i];
      if (mode == QM_SPATIAL_BROAD && !seen[f]++)
        p->fovs[d]++;
      p->tile[i] = group;
      p->weight[i] =
          mode == QM_SPATIAL_BETWEEN ? 1.0 / (k - j) : (z ? 1.0 : -1.0) / count[z];
    }
    group++;
  }
  qm_spatial_support *s = &p->diag;
  s->weight = p->weight;
  s->tile = p->tile;
  s->component = p->component;
  s->fovs = p->fovs;
  s->tile_width = c->tile_width;
  for (int d = 0; d < D; d++) {
    p->component[d] = -1;
    if (p->fovs[d] < c->min_fovs) {
      p->fovs[d] = 0;
      continue;
    }
    s->n_active++;
    s->n_fovs += p->fovs[d];
  }
  int last = -1;
  for (int j = 0; j < used; j++) {
    int i = rows[j].i, d = p->donor[i], f = a->section[i];
    if (p->tile[i] < 0)
      continue;
    if (!p->fovs[d]) {
      p->weight[i] = 0;
      p->tile[i] = -1;
      continue;
    }
    if (last != p->tile[i]) {
      last = p->tile[i];
      s->n_tiles++;
    }
    p->tile[i] = s->n_tiles - 1;
    if (mode != QM_SPATIAL_BROAD)
      p->weight[i] /= (double)p->fovs[d] * tiles[f];
    s->n_included++;
  }
  s->n_excluded = n - s->n_included;
  /* Only retained cells can link active donors through a slide. */
  if (slide)
    for (int i = 0; i < n; i++) {
      int d = p->donor[i], id = slide[i];
      if (!p->fovs[d] || p->weight[i] == 0)
        continue;
      if (owner[id])
        parent[root(parent, d)] = root(parent, owner[id] - 1);
      owner[id] = d + 1;
    }
  for (int d = 0; d < D; d++) {
    if (!p->fovs[d])
      continue;
    int r = root(parent, d);
    if (!label[r])
      label[r] = ++s->n_components;
    p->component[d] = label[r] - 1;
  }
  *out = p;
  rc = 0;
done:
  free(rows);
  free(tmp);
  free(first);
  free(owner);
  free(tiles);
  free(parent);
  free(label);
  free(seen);
  if (rc)
    qm_spatial_plan_free(p);
  return rc;
}

int qm_spatial_plan_create(const qm_spatial_config *c,
                           const qm_spatial_cells *a, qm_spatial_plan **out) {
  return qm_spatial_plan_create_ex(c, a, QM_SPATIAL_MATCHED, NULL, out);
}

static int dimensions(int64_t G, int D) {
  return G > 0 && D > 0 &&
         (uint64_t)G <= SIZE_MAX / sizeof(double) / (unsigned)D;
}

static int threads_for(int n, int64_t g) {
  if (n > num_procs())
    n = num_procs();
  return n > g ? (int)g : n;
}

int qm_spatial_accumulate(const qm_spatial_plan *p, const qm_gene_csr *a,
                          int threads, double *out) {
  if (!p || !a || !out || threads < 1 ||
      !dimensions(a->n_genes, p->cfg.n_donors) || a->nnz < 0 ||
      (uint64_t)a->nnz > SIZE_MAX / sizeof(double) || !a->indptr ||
      (a->nnz && (!a->indices || !a->data)) || a->indptr[0] != 0 ||
      a->indptr[a->n_genes] != a->nnz)
    return -1;
  int D = p->cfg.n_donors, bad = 0, nt = threads_for(threads, a->n_genes);
  for (int64_t g = 0; g < a->n_genes; g++)
    if (a->indptr[g] > a->indptr[g + 1])
      return -1;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) reduction(| : bad)
#endif
  for (int64_t g = 0; g < a->n_genes; g++) {
    int prev = -1;
    for (int64_t k = a->indptr[g]; k < a->indptr[g + 1]; k++) {
      int i = a->indices[k];
      if (i <= prev || i >= p->cfg.n_cells || !isfinite(a->data[k]) ||
          a->data[k] < 0)
        bad = 1;
      prev = i;
    }
  }
  if (bad)
    return -1;
  /* Sum the two nonnegative arms separately in extended precision. Bound
     cancellation by the scale of the two means, not by their difference. */
  long double *buf = array((int64_t)nt * D * 2, sizeof(long double));
  if (!buf)
    return -2;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(dynamic, 8)
#endif
  for (int64_t g = 0; g < a->n_genes; g++) {
    double *z = out + g * D;
    long double *arms = buf + (int64_t)thread_index() * D * 2;
    memset(arms, 0, 2 * (size_t)D * sizeof(*arms));
    for (int64_t k = a->indptr[g]; k < a->indptr[g + 1]; k++) {
      int i = a->indices[k];
      double w = p->weight[i];
      if (!w)
        continue;
      double v = a->data[k] * p->scale[i];
      double y = isfinite(v) ? log1p(v) : log(a->data[k]) + log(p->scale[i]);
      arms[2 * (size_t)p->donor[i] + (w < 0)] += fabs(w) * y;
    }
    for (int d = 0; d < D; d++) {
      long double l = arms[2 * (size_t)d], h = arms[2 * (size_t)d + 1];
      long double tol =
          (8 * DBL_EPSILON + (a->indptr[g + 1] - a->indptr[g]) * LDBL_EPSILON) *
          (l + h);
      z[d] = !p->fovs[d]           ? NAN
             : fabsl(l - h) <= tol ? 0
                                   : (double)((l - h) * LOG2E_QM);
    }
  }
  free(buf);
  return 0;
}

/* Regularised incomplete beta via a reflected continued fraction. Used for
 * Student, F and binomial directional tails. */
static double beta_fraction(double x, double a, double b) {
  const double tiny = 1e-290;
  double c = 1, d = 1 - (a + b) * x / (a + 1);
  d = 1 / fmax(tiny, d);
  double f = d;
  for (int m = 1; m < 2000; m++) {
    double t = a + 2 * m;
    double u = m * (b - m) * x / ((t - 1) * t),
           v = -(a + m) * (a + b + m) * x / (t * (t + 1));
    for (int j = 0; j < 2; j++) {
      double w = j ? v : u;
      d = 1 + w * d;
      c = 1 + w / c;
      if (fabs(d) < tiny)
        d = tiny;
      if (fabs(c) < tiny)
        c = tiny;
      d = 1 / d;
      f *= d * c;
    }
    if (fabs(d * c - 1) < 8 * DBL_EPSILON)
      return fmin(1, fmax(0, f *
                                 exp(lgamma(a + b) - lgamma(a) - lgamma(b) +
                                     a * log(x) + b * log1p(-x)) /
                                 a));
  }
  return NAN;
}

static double ibeta(double x, double a, double b) {
  if (x <= 0 || x >= 1)
    return x;
  return x > (a + 1) / (a + b + 2) ? 1 - beta_fraction(1 - x, b, a)
                                   : beta_fraction(x, a, b);
}

static double f_tail(double f, double df) {
  return f < 1 ? 1 - ibeta(f / (df + f), 0.5, df / 2)
               : ibeta(df / (df + f), df / 2, 0.5);
}

static int valid(const qm_spatial_result *r) {
  return r && r->effect && r->se && r->df && r->p_exact && r->p_model &&
         r->p_min && r->n_active && r->status && r->n_extreme &&
         r->n_assignments;
}

static void neutral(qm_spatial_result *r, int64_t g, int n) {
  r->effect[g] = r->df[g] = r->se[g] = NAN;
  r->n_active[g] = n;
  r->status[g] = 1;
  r->p_exact[g] = r->p_min[g] = r->p_model[g] = 1;
  r->n_extreme[g] = r->n_assignments[g] = 0;
}

static void model(qm_spatial_result *r, int64_t g, double effect,
                  double variance, double df) {
  r->effect[g] = effect;
  r->se[g] = sqrt(variance);
  r->df[g] = df;
  r->status[g] = 0;
  if (variance > 0) {
    double t = effect / r->se[g];
    r->p_model[g] = f_tail(t * t, df);
  } else if (effect != 0)
    r->p_model[g] = NAN;
}

/* SplitMix64. Reset on each feature for batch/thread invariant draws. */
static uint64_t draw(uint64_t *state) {
  uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
  z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
  return z ^ (z >> 31);
}

static void sign_test(qm_spatial_result *r, int64_t g, int pos, int neg) {
  int n = pos + neg, k = pos < neg ? pos : neg;
  if (n < 2) {
    r->p_model[g] = 1;
    r->status[g] = 1;
    return;
  }
  r->p_min[g] = fmax(nextafter(0.0, 1.0), ldexp(1.0, 1 - n));
  if (n >= 64) {
    /* 2^n no longer fits the receipt. Zero denominator signals overflow. */
    r->p_exact[g] = fmax(r->p_min[g], fmin(1, 2 * ibeta(0.5, n - k, k + 1)));
    return;
  }
  uint64_t m = UINT64_C(1) << n, b = 1, sum = 1;
  for (int i = 1; i <= k; i++) {
    /* Exact recurrence without overflowing b*(n-i+1). */
    uint64_t a = n - i + 1;
    b = (b / i) * a + (b % i) * a / i;
    sum += b;
  }
  r->n_assignments[g] = m;
  r->n_extreme[g] = sum >= m / 2 ? m : 2 * sum;
  r->p_exact[g] = (double)r->n_extreme[g] / m;
}

/* Fix the first sign and visit both children in donor order. No
 * accumulated Gray-code drift and O(2^D) additions, depth at most 20. */
static uint64_t visit(const long double *x, int n, long double sum,
                      long double cutoff) {
  if (n == 0)
    return fabsl(sum) >= cutoff;
  return visit(x + 1, n - 1, sum + *x, cutoff) +
         visit(x + 1, n - 1, sum - *x, cutoff);
}

static void flips(qm_spatial_result *r, int64_t g, const long double *x, int n,
                  uint64_t seed) {
  int nonzero = 0;
  long double obs = 0, scale = 0;
  for (int j = 0; j < n; j++) {
    nonzero += x[j] != 0;
    obs += x[j];
    scale += fabsl(x[j]);
  }
  long double cutoff = fabsl(obs) - 8 * n * LDBL_EPSILON * scale;
  int mc = n > 20;
  uint64_t M = mc ? MC_TOTAL : UINT64_C(1) << (n - 1), hits = 1;
  if (!mc)
    hits = visit(x + 1, n - 1, x[0], cutoff);
  else
    for (uint64_t b = 1; b < M; b++) {
      uint64_t bits = b;
      long double v = x[0];
      for (int j = 1; j < n; j++) {
        if (mc && (j - 1) % 64 == 0)
          bits = draw(&seed);
        v += (bits & 1) ? -x[j] : x[j];
        bits >>= 1;
      }
      if (fabsl(v) >= cutoff)
        hits++;
    }
  r->n_assignments[g] = mc ? M : 2 * M;
  r->n_extreme[g] = mc ? hits : 2 * hits;
  r->p_min[g] = mc ? 1.0 / M : ldexp(1.0, nonzero ? 1 - nonzero : 0);
  r->p_exact[g] = (double)hits / M;
}

/* The score is strictly decreasing on the feasible interval. Accumulate
 * its negative derivative at the same time for the Newton step. */
static long double el_score(const long double *z, size_t m, long double lambda,
                            long double *curvature) {
  long double score = 0, curv = 0;
  for (size_t i = 0; i < m; ++i) {
    long double v = z[i] / (1 + lambda * z[i]);
    score += v;
    curv += v * v;
  }
  *curvature = curv;
  return score;
}

static long double el_ratio(const long double *z, size_t m, long double sum,
                            long double pole) {
  /* Approach the relevant pole from zero until the score changes sign. */
  long double curv, edge = pole / 2;
  /* The nearest pole contributes at least as much as all other terms
   * combined by fraction m/(m+1) of the distance to it. */
  for (int j = 0; j < 32; ++j) {
    long double score = el_score(z, m, edge, &curv);
    if (sum > 0 ? score <= 0 : score >= 0)
      break;
    edge += (pole - edge) / 2;
  }
  long double lo = fminl(0, edge), hi = fmaxl(0, edge);
  /* If the opposite donor is tiny, Newton from zero can spend all
   * 60 iterations just doubling its distance from the origin. */
  long double lambda = fabsl(edge) > 1024 ? edge : 0;
  for (int iter = 0; iter < 60; ++iter) {
    long double score = el_score(z, m, lambda, &curv);
    if (!lambda)
      score = sum;
    else if (fabsl(lambda) < 1e-6L) {
      /* Near zero use g(0) - lambda * sum(z^2/(1+lambda*z)). */
      long double slope = 0;
      for (size_t i = 0; i < m; ++i)
        slope += z[i] * z[i] / (1 + lambda * z[i]);
      score = sum - lambda * slope;
    }
    if (score == 0)
      break;
    if (score > 0)
      lo = lambda;
    else
      hi = lambda;
    long double step = score / curv;
    if (fabsl(step) <= 4 * LDBL_EPSILON * fabsl(lambda))
      break;
    long double next = lambda + step;
    if (next <= lo || next >= hi)
      next = lambda + step / 2;
    if (next <= lo || next >= hi)
      next = lo + (hi - lo) / 2;
    if (next == lambda)
      break;
    lambda = next;
  }

  /* At the solution sum(u/(1+u)) = 0. Subtract termwise so the
   * remaining terms are non-negative even for a nearly zero mean. */
  long double ratio = 0;
  for (size_t i = 0; i < m; ++i) {
    long double u = lambda * z[i];
    ratio += fabsl(u) < 1e-4L
                 ? u * u * (0.5L + u * (-2.L / 3 + u * (0.75L - 0.8L * u)))
                 : log1pl(u) - u / (1 + u);
  }
  return 2 * ratio;
}

/* Compensated sums prevent rounding drift across nearly equal donors
 * and preserve small residuals when opposing effects cancel. */
static long double el_sum(const long double *x, int n) {
  long double sum = 0, error = 0;
  for (int i = 0; i < n; ++i) {
    long double t = sum + x[i];
    error += fabsl(sum) >= fabsl(x[i]) ? (sum - t) + x[i] : (x[i] - t) + sum;
    sum = t;
  }
  return sum + error;
}

static void donor_el(const double *x, int D, const uint8_t *mask, double mu0,
                     int mode, long double *z, qm_spatial_result *r, int64_t g) {
  int n = 0;
  long double scale = 0;
  for (int d = 0; d < D; ++d)
    if (mask ? mask[d] : isfinite(x[d])) {
      z[n++] = x[d];
      scale = fmaxl(scale, fabsl(x[d]));
    }
  neutral(r, g, n);
  if (n < 3 || !scale || !isfinite(scale))
    return;

  /* Exact binary rescaling keeps the guard and fourth moments in range.
   * Sum the residuals directly to preserve small shifts about mu0. */
  int exponent;
  long double peak = frexpl(scale, &exponent);
  for (int i = 0; i < n; ++i) {
    if (!isfinite(z[i]))
      return;
    z[i] = scalbnl(z[i], -exponent);
  }
  /* A distant null needs its own scale, especially when long double
   * and double have the same exponent range. */
  int shift_exp = exponent;
  if (fabs(mu0) > scale)
    frexpl(mu0, &shift_exp);
  long double mean = el_sum(z, n) / n, null_mean = scalbnl(mu0, -shift_exp);
  long double m2 = 0, m3 = 0, m4 = 0;
  for (int i = 0; i < n; ++i) {
    long double v = z[i] - mean;
    m2 += v * v;
    m3 += v * v * v;
    m4 += v * v * v * v;
    z[i] = scalbnl(z[i], exponent - shift_exp) - null_mean;
  }
  long double residual = el_sum(z, n), shift = residual / n;
  m2 /= n;
  m3 /= n;
  m4 /= n;
  long double threshold = 64 * DBL_EPSILON * peak;
  if (m2 <= threshold * threshold)
    return;

  long double se = sqrtl(m2 / (n - 1));
  long double t = scalbnl(shift / se, shift_exp - exponent);
  r->effect[g] = (double)scalbnl(mean, exponent);
  r->se[g] = (double)scalbnl(se, exponent);
  r->df[g] = n - 1;
  r->p_model[g] = f_tail((double)(t * t), n - 1);
  r->status[g] = 0;
  r->p_min[g] = 0;
  if (fabsl(shift) <= 1e-15L * scalbnl(sqrtl(m2), exponent - shift_exp))
    return;

  size_t m = n;
  if (mode == QM_SPATIAL_AEL_BARTLETT_F) {
    z[m++] = -fmaxl(1, 0.5L * logl(n)) * shift;
    residual += z[n];
  }
  long double opposite = 0;
  for (size_t i = 0; i < m; ++i)
    opposite = residual > 0 ? fminl(opposite, z[i]) : fmaxl(opposite, z[i]);
  if (!opposite) {
    r->p_exact[g] = 0;
    return;
  }
  long double ratio = el_ratio(z, m, residual, -1 / opposite);
  if (mode == QM_SPATIAL_EL_OWEN) {
    r->p_exact[g] = (double)erfcl(sqrtl(ratio / 2));
  } else {
    /* DHR uses only real donors. The F reference already accounts for
     * the Gaussian part of the Bartlett correction. */
    long double b = (m4 / 2 - m3 * m3 / (3 * m2)) / (m2 * m2);
    long double factor = 1 + fminl(fmaxl(0, b - 1.5L), 0.5L * n) / n;
    r->p_exact[g] = f_tail((double)(ratio / factor), n - 1);
  }
}

int qm_spatial_donor_el_v1(const double *effects, int64_t G, int32_t D,
                           const uint8_t *mask, double mu0, int mode,
                           int threads, qm_spatial_result *r) {
  if (!effects || !valid(r) || !dimensions(G, D) || !isfinite(mu0) ||
      mode < QM_SPATIAL_EL_OWEN || mode > QM_SPATIAL_AEL_BARTLETT_F || threads < 1)
    return -1;
  int nt = threads_for(threads, G);
  int64_t stride = (int64_t)D + 1;
  long double *buf = array(nt * stride, sizeof(*buf));
  if (!buf)
    return -2;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(static)
#endif
  for (int64_t g = 0; g < G; ++g)
    donor_el(effects + g * D, D, mask, mu0, mode, buf + thread_index() * stride, r, g);
  free(buf);
  return 0;
}

int qm_spatial_fit_ex(const qm_spatial_plan *p, const qm_gene_csr *a,
                      int inference, int threads, qm_spatial_result *r) {
  if (!p || !valid(r) || p->mode == QM_SPATIAL_BETWEEN || inference < 0 ||
      inference > QM_SPATIAL_AEL_BARTLETT_F ||
      (inference == QM_SPATIAL_DONOR_SLIDE_COMPONENT && !p->has_slides))
    return -1;
  int rc = qm_spatial_accumulate(p, a, threads, r->donor_effect);
  if (rc)
    return rc;
  return qm_spatial_infer(p, a->n_genes, inference, threads, r);
}

int qm_spatial_infer(const qm_spatial_plan *p, int64_t G, int inference,
                     int threads, qm_spatial_result *r) {
  if (!p || !valid(r) || !r->donor_effect || !dimensions(G, p->cfg.n_donors) ||
      threads < 1 || p->mode == QM_SPATIAL_BETWEEN || inference < 0 ||
      inference > QM_SPATIAL_AEL_BARTLETT_F ||
      (inference == QM_SPATIAL_DONOR_SLIDE_COMPONENT && !p->has_slides))
    return -1;
  int D = p->cfg.n_donors, n = p->diag.n_active, nt = threads_for(threads, G);
  if (inference >= QM_SPATIAL_EL_OWEN) {
    uint8_t *mask = array(D, sizeof(*mask));
    if (!mask)
      return -2;
    for (int d = 0; d < D; ++d)
      mask[d] = p->fovs[d] > 0;
    int rc = qm_spatial_donor_el_v1(r->donor_effect, G, D, mask, 0, inference,
                                    threads, r);
    free(mask);
    return rc;
  }
  int component = inference == QM_SPATIAL_DONOR_SLIDE_COMPONENT;
  int units = component ? p->diag.n_components : n;
  long double *buf = array((int64_t)nt * D, sizeof(long double));
  if (!buf)
    return -2;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(dynamic, 8)
#endif
  for (int64_t g = 0; g < G; g++) {
    neutral(r, g, n);
    if (n < 2)
      continue;
    const double *z = r->donor_effect + g * D;
    long double *v = buf + (int64_t)thread_index() * D;
    memset(v, 0, units * sizeof(*v));
    long double sum = 0, ss = 0;
    int j = 0, pos = 0, neg = 0;
    for (int d = 0; d < D; d++)
      if (p->fovs[d]) {
        sum += z[d];
        pos += z[d] > 0;
        neg += z[d] < 0;
        v[component ? p->component[d] : j++] += z[d];
      }
    if (!isfinite(sum))
      continue;
    for (int d = 0; d < D; d++)
      if (p->fovs[d]) {
        long double e = z[d] - sum / n;
        ss += e * e;
      }
    model(r, g, (double)(sum / n), ss / n / (n - 1), n - 1);
    if (units < 2) {
      r->status[g] = 1;
      r->p_model[g] = 1;
      continue;
    }
    if (inference == QM_SPATIAL_SIGN_TEST)
      sign_test(r, g, pos, neg);
    else
      flips(r, g, v, units, p->cfg.seed);
  }
  free(buf);
  return 0;
}

int qm_spatial_fit(const qm_spatial_plan *p, const qm_gene_csr *a,
                   qm_spatial_result *r) {
  return p ? qm_spatial_fit_ex(p, a, p->cfg.inference, p->cfg.n_threads, r)
           : -1;
}

typedef struct {
  int start, n, k;
} stratum;
typedef struct {
  int B, balanced, mc;
  uint64_t size;
  stratum *s;
  int *order;
} design;

static void release(design *x) {
  free(x->order);
  free(x->s);
}

static int layout(design *x, int D, const int32_t *t, const int32_t *blocks) {
  if (D < 1 || !t)
    return -1;
  x->s = array(D, sizeof(stratum));
  x->order = array(D, sizeof(int));
  if (!x->s || !x->order)
    return -2;
  int n = 0;
  x->balanced = 1;
  x->size = 1;
  for (int i = 0; i < D; i++) {
    if (t[i] < 0 || t[i] > 1)
      return -1;
    int b = 0;
    if (blocks)
      while (b < x->B && blocks[x->order[x->s[b].start]] != blocks[i])
        b++;
    if (b < x->B)
      continue;
    stratum *s = &x->s[x->B++];
    s->start = n;
    for (int j = i; j < D; j++)
      if (!blocks || blocks[j] == blocks[i]) {
        x->order[n++] = j;
        s->n++;
        s->k += t[j] == 1;
      }
    if (s->k < 2 || s->n - s->k < 2)
      x->size = 0;
    if (s->k != s->n - s->k)
      x->balanced = 0;
    uint64_t m = 1;
    for (int j = 1; j <= s->k && j <= s->n - s->k && m <= MAX_ORBIT; j++)
      m = m * (s->n - j + 1) / j;
    if (x->size && x->size <= MAX_ORBIT)
      x->size *= m;
  }
  x->mc = x->size > MAX_ORBIT;
  return 0;
}

int qm_spatial_is_mc(int32_t D, const int32_t *t, const int32_t *blocks) {
  if (!t)
    return D > 20;
  design x = {0};
  int rc = layout(&x, D, t, blocks);
  release(&x);
  return rc ? rc : x.mc;
}

/* Mixed radix counter over combinations, one sorted selection per block. */
static void advance(const design *x, int *sel) {
  for (int b = 0; b < x->B; b++) {
    stratum s = x->s[b];
    int *v = sel + s.start;
    int j = s.k - 1;
    while (j >= 0 && v[j] == s.n - s.k + j)
      j--;
    if (j >= 0)
      v[j]++;
    for (int i = j + 1; i < s.k; i++)
      v[i] = i ? v[i - 1] + 1 : 0;
    if (j >= 0)
      break;
  }
}

static void blocked(const double *y, int D, const int32_t *t, const design *x,
                    qm_spatial_result *r, int64_t g, int *sel, uint64_t seed) {
  neutral(r, g, D);
  if (!x->size)
    return;
  long double obs = 0, base = 0, ss = 0, tr = 0, tr2 = 0, scale = 0;
  for (int b = 0; b < x->B; b++) {
    stratum s = x->s[b];
    int n[2] = {s.n - s.k, s.k};
    long double w = (long double)s.n / D, avg[2] = {0};
    for (int j = 0; j < s.n; j++) {
      int i = x->order[s.start + j];
      if (!isfinite(y[i]))
        return;
      long double centered = (long double)y[i] - y[x->order[s.start]];
      avg[t[i]] += centered;
      sel[s.start + j] = j;
      scale += fabsl(centered);
    }
    base -= w * (avg[0] + avg[1]) / n[0];
    for (int h = 0; h < 2; h++) {
      avg[h] /= n[h];
      long double u = w * w / n[h] / (n[h] - 1);
      tr += u * (n[h] - 1);
      tr2 += u * u * (n[h] - 1);
    }
    obs += w * (avg[1] - avg[0]);
    for (int j = 0; j < s.n; j++) {
      int i = x->order[s.start + j], h = t[i];
      long double e = (long double)y[i] - y[x->order[s.start]] - avg[h];
      ss += w * w * e * e / n[h] / (n[h] - 1);
    }
  }
  model(r, g, obs, ss, tr * tr / tr2);
  uint64_t M = x->mc ? MC_TOTAL : x->size, hits = x->mc;
  long double cutoff = fabsl(obs) - 16 * D * LDBL_EPSILON * scale;
  for (uint64_t a = x->mc; a < M; a++) {
    long double stat = base;
    for (int b = 0; b < x->B; b++) {
      stratum s = x->s[b];
      int *v = sel + s.start;
      long double sum = 0;
      for (int j = 0; j < s.k; j++) {
        if (x->mc) {
          uint64_t range = s.n - j, u;
          do {
            u = draw(&seed);
          } while (u < (-range) % range);
          int h = j + (int)(u % range), tmp = v[j];
          v[j] = v[h];
          v[h] = tmp;
        }
        sum += (long double)y[x->order[s.start + v[j]]] - y[x->order[s.start]];
      }
      stat += sum * ((long double)s.n / D) * (1.0L / s.k + 1.0L / (s.n - s.k));
    }
    if (fabsl(stat) >= cutoff)
      hits++;
    if (!x->mc)
      advance(x, sel);
  }
  r->n_extreme[g] = hits;
  r->n_assignments[g] = M;
  r->p_exact[g] = (double)hits / M;
  r->p_min[g] = (!x->mc && x->balanced ? 2.0 : 1.0) / M;
}

int qm_spatial_donor_test_ex(const double *y, int64_t G, int32_t D,
                             const int32_t *t, const int32_t *blocks,
                             int threads, uint64_t seed, qm_spatial_result *r) {
  if (!dimensions(G, D) || !y || !valid(r) || threads < 1)
    return -1;
  design x = {0};
  int rc = layout(&x, D, t, blocks);
  if (rc) {
    release(&x);
    return rc;
  }
  int nt = threads_for(threads, G);
  int *sel = array((int64_t)nt * D, sizeof(int));
  if (!sel) {
    release(&x);
    return -2;
  }
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(dynamic, 8)
#endif
  for (int64_t g = 0; g < G; g++)
    blocked(y + g * D, D, t, &x, r, g, sel + (int64_t)thread_index() * D,
            seed);
  free(sel);
  release(&x);
  return 0;
}

int qm_spatial_donor_test(const double *y, int64_t G, int32_t D,
                          const int32_t *t, const int32_t *blocks,
                          qm_spatial_result *r) {
  return qm_spatial_donor_test_ex(y, G, D, t, blocks, max_threads(), 0,
                                  r);
}

typedef struct {
  double p;
  int64_t i;
} rank_entry;
static int compare(const void *a, const void *b) {
  double u = ((const rank_entry *)a)->p, v = ((const rank_entry *)b)->p;
  return (u > v) - (u < v);
}
int qm_spatial_by(const double *p, int64_t G, double *q) {
  if (!p || !q || G <= 0)
    return -1;
  rank_entry *order = array(G, sizeof(*order));
  if (!order)
    return -2;
  double H = 0, cap = 1;
  for (int64_t g = 0; g < G; g++) {
    order[g] = (rank_entry){p[g] >= 0 && p[g] <= 1 ? p[g] : 1, g};
    H += 1.0 / (g + 1);
  }
  qsort(order, G, sizeof(*order), compare);
  for (int64_t i = G; i > 0; i--) {
    cap = fmin(cap, order[i - 1].p * H * G / i);
    q[order[i - 1].i] = cap;
  }
  free(order);
  return 0;
}

/* QR on the compressed donor design. Subtract each projection twice,
 * carrying c through exactly the same column operations as X. If X = QR,
 * the transformed contrast is R^{-T}c and a = QR^{-T}c. */
int qm_spatial_model(const double *y, int64_t G, int32_t D, const double *X,
                     int32_t P, const double *contrast, qm_spatial_result *r) {
  if (!dimensions(G, D) || !dimensions(D, P) || !y || !X || !contrast ||
      !valid(r))
    return -1;
  for (int64_t g = 0; g < G; g++)
    neutral(r, g, D);
  if (P >= D)
    return 0;
  long double *Q = array((int64_t)P * D, sizeof(long double));
  long double *c = array(P, sizeof(long double)),
              *a = array(D, sizeof(long double));
  long double *u = array(D, sizeof(long double));
  int nt = threads_for(max_threads(), G), rc = 0;
  long double *scratch = array((int64_t)nt * P, sizeof(long double));
  if (!Q || !c || !a || !u || !scratch) {
    rc = -2;
    goto done;
  }
  const double eps = 64 * DBL_EPSILON * D;
  for (int k = 0; k < P; k++) {
    long double norm = 0, *col = Q + (int64_t)k * D;
    if (!isfinite(contrast[k]))
      goto done;
    for (int i = 0; i < D; i++) {
      col[i] = X[(int64_t)i * P + k];
      if (!isfinite(col[i]))
        goto done;
      norm = fmaxl(norm, fabsl(col[i]));
    }
    if (!norm)
      goto done;
    c[k] = contrast[k] / norm;
    for (int i = 0; i < D; i++)
      col[i] /= norm;
    for (int pass = 0; pass < 2; pass++) {
      for (int j = 0; j < k; j++) {
        long double dot = 0, *prev = Q + (int64_t)j * D;
        for (int i = 0; i < D; i++)
          dot += prev[i] * col[i];
        for (int i = 0; i < D; i++)
          col[i] -= dot * prev[i];
        c[k] -= dot * c[j];
      }
    }
    norm = 0;
    for (int i = 0; i < D; i++)
      norm += col[i] * col[i];
    norm = sqrtl(norm);
    if (norm <= eps)
      goto done;
    c[k] /= norm;
    for (int i = 0; i < D; i++) {
      col[i] /= norm;
      a[i] += col[i] * c[k];
    }
  }
  /* Project 1 onto Q. The dual sum a'1 is the level to restore. */
  long double error = 0, level = 0, size = 0;
  for (int i = 0; i < D; i++) {
    u[i] = 1;
    level += a[i];
    size += fabsl(a[i]);
  }
  for (int k = 0; k < P; k++) {
    long double *col = Q + (int64_t)k * D, dot = 0;
    for (int i = 0; i < D; i++) dot += col[i] * u[i];
    for (int i = 0; i < D; i++) u[i] -= dot * col[i];
  }
  for (int i = 0; i < D; i++) error += u[i] * u[i];
  int intercept = error <= 1e-22L * D;
  if (fabsl(level) <= 1e-11L * size) level = 0;
  long double tr = 0, tr2 = 0;
  for (int i = 0; i < D; i++) {
    long double h = 0;
    for (int k = 0; k < P; k++) {
      long double q = Q[(int64_t)k * D + i];
      h += q * q;
    }
    if (1 - h <= eps)
      goto done;
    u[i] = a[i] / sqrtl(1 - h);
    tr += a[i] * a[i];
    tr2 += a[i] * a[i] * a[i] * a[i];
    /* Accumulate off-diagonal pairs once. No donor-square storage. */
    for (int j = 0; j < i; j++) {
      long double proj = 0;
      for (int k = 0; k < P; k++) {
        const long double *col = Q + (int64_t)k * D;
        proj += col[i] * col[j];
      }
      long double entry = u[i] * u[j] * proj;
      tr2 += 2 * entry * entry;
    }
  }
  if (!(tr2 > 0) || !isfinite(tr2))
    goto done;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(static)
#endif
  for (int64_t g = 0; g < G; g++) {
    long double *coef = scratch + (int64_t)thread_index() * P;
    const double *row = y + g * D;
    /* Keep the fitted intercept on its original scale for level contrasts. */
    long double ref = intercept ? row[0] : 0;
    long double effect = ref * level;
    long double var = 0, rss = 0, norm2 = 0;
    for (int k = 0; k < P; k++) {
      coef[k] = 0;
      for (int i = 0; i < D; i++)
        coef[k] += Q[(int64_t)k * D + i] * (row[i] - ref);
      effect += coef[k] * c[k];
    }
    for (int i = 0; i < D; i++) {
      long double e = row[i] - ref;
      norm2 += e * e;
      for (int k = 0; k < P; k++)
        e -= Q[(int64_t)k * D + i] * coef[k];
      rss += e * e;
      var += u[i] * u[i] * e * e;
    }
    if (rss > eps * eps * norm2 && (double)var > 0 &&
        isfinite((double)effect) && isfinite((double)var))
      model(r, g, effect, var, tr * tr / tr2);
  }
done:
  free(Q);
  free(c);
  free(a);
  free(u);
  free(scratch);
  return rc;
}

/* One implicit balanced k-d tree per coordinate frame. Splitting at the
 * median bounds stack depth even for repeated or collinear centroids. */
typedef struct {
  double x, y;
} centroid;

static int order_x(const void *a, const void *b) {
  double x = ((const centroid *)a)->x, y = ((const centroid *)b)->x;
  return (x > y) - (x < y);
}
static int order_y(const void *a, const void *b) {
  double x = ((const centroid *)a)->y, y = ((const centroid *)b)->y;
  return (x > y) - (x < y);
}

static void build_tree(centroid *p, int n, int axis) {
  if (n < 2)
    return;
  qsort(p, n, sizeof(*p), axis ? order_y : order_x);
  int m = n / 2;
  build_tree(p, m, !axis);
  build_tree(p + m + 1, n - m - 1, !axis);
}

static double nearest(const centroid *p, int n, int axis, double x, double y,
                      double best) {
  if (!n || best == 0)
    return best;
  int m = n / 2;
  double dx = x - p[m].x, dy = y - p[m].y;
  double delta = axis ? dy : dx;
  best = fmin(best, hypot(dx, dy));
  const centroid *right = p + m + 1;
  int nr = n - m - 1;
  best = nearest(delta < 0 ? p : right, delta < 0 ? m : nr, !axis, x, y, best);
  if (fabs(delta) < best)
    best =
        nearest(delta < 0 ? right : p, delta < 0 ? nr : m, !axis, x, y, best);
  return best;
}

static int overlaps(const void *a, size_t na, const void *b, size_t nb) {
  uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
  return x <= y ? y - x < na : x - y < nb;
}

int qm_spatial_radial_v1(int64_t n, const double *xy, const int32_t *frame,
                         const int8_t *positive, double *distance,
                         int8_t *niche) {
  return qm_spatial_radial_scaled_v1(n, xy, frame, positive, 1, distance, niche);
}

int qm_spatial_radial_scaled_v1(int64_t n, const double *xy, const int32_t *frame,
                                const int8_t *positive, double um_per_unit,
                                double *distance, int8_t *niche) {
  if (!(um_per_unit > 0) || !isfinite(um_per_unit))
    return -1;
  if (n < 1 || n > INT32_MAX || !xy || !frame || !positive || !distance ||
      !niche || (uint64_t)n > SIZE_MAX / (2 * sizeof(double)))
    return -1;
  size_t nd = (size_t)n * sizeof(double), nf = (size_t)n * sizeof(int32_t);
  if (overlaps(niche, n, distance, nd) || overlaps(niche, n, xy, 2 * nd) ||
      overlaps(niche, n, frame, nf) || overlaps(niche, n, positive, n) ||
      overlaps(distance, nd, xy, 2 * nd) || overlaps(distance, nd, frame, nf) ||
      overlaps(distance, nd, positive, n))
    return -1;
  int *start = array(n + 1, sizeof(int));
  if (!start)
    return -2;
  for (int64_t i = 0; i < n; i++) {
    if (frame[i] < 0 || frame[i] >= n || !isfinite(xy[2 * i]) ||
        !isfinite(xy[2 * i + 1]) || (positive[i] != 0 && positive[i] != 1)) {
      free(start);
      return -1;
    }
    start[frame[i]] += positive[i];
  }
  for (int i = 1; i < n; i++)
    start[i] += start[i - 1];
  start[n] = start[n - 1];
  centroid *points = array(start[n] ? start[n] : 1, sizeof(*points));
  if (!points) {
    free(start);
    return -2;
  }
  for (int64_t i = 0; i < n; i++)
    if (positive[i])
      points[--start[frame[i]]] = (centroid){xy[2 * i], xy[2 * i + 1]};
  for (int i = 0; i < n; i++)
    build_tree(points + start[i], start[i + 1] - start[i], 0);
  for (int64_t i = 0; i < n; i++) {
    int f = frame[i];
    double d = positive[i] ? 0
                           : nearest(points + start[f], start[f + 1] - start[f],
                                     0, xy[2 * i], xy[2 * i + 1], INFINITY);
    d *= um_per_unit;
    distance[i] = d;
    niche[i] = d < 15 || d > 250 ? -1 : d < 60;
  }
  free(points);
  free(start);
  return 0;
}
