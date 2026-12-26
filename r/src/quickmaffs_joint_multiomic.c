#include "qm_joint_multiomic.h"
#include <float.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
static int thread_index(void) { return omp_get_thread_num(); }
#else
static int thread_index(void) { return 0; }
#endif
#include <stdlib.h>
#include <string.h>

#define FOR(i, n) for (int i = 0; i < (n); ++i)
#define AT(j) out->val[(size_t)(j) * h->g + g]
#define SQ(x) ((x) * (x))
static void *array(size_t n, size_t s) {
  return s && n <= SIZE_MAX / s ? calloc(n, s) : NULL;
}
typedef struct {
  double *base;
  size_t used;
} Pool;
static double *take(Pool *w, size_t n) {
  double *v = w->base + w->used;
  w->used += n;
  memset(v, 0, n * sizeof(double));
  return v;
}
typedef struct {
  double x;
  int i;
} Key;
static int cmp(const void *a, const void *b) {
  const Key *x = a, *y = b;
  return x->x == y->x ? x->i - y->i : (x->x > y->x ? 1 : -1);
}
static void adjust(Key *k, int n, double *q) {
  qsort(k, n, sizeof(Key), cmp);
  double v = 1;
  for (int i = n; i > 0; --i) {
    v = fmin(v, k[i - 1].x * n / i);
    q[k[i - 1].i] = v;
  }
}
static void bh(const qm_plan *h, qm_out *out, Key *k, int j) {
  FOR(g, h->g) k[g] = (Key){AT(j), g};
  adjust(k, h->g, out->val + (size_t)(j + 1) * h->g);
}
static int init(const qm_plan *h, qm_out *out, size_t bytes, int cols) {
  if (!h || !out || h->abi != 1 || out->abi != 1 || h->bytes != bytes ||
      out->bytes != sizeof *out || h->g < 1 || h->g > 100000000 || h->n < 0 ||
      h->n > 1000000 || h->p < 0 || h->p > 1024 || h->na < 0 || h->nb < 0 ||
      h->na > h->n || h->nb > h->n || h->threads < 0 || !out->val ||
      !out->flags || !out->status || out->nrow < (size_t)h->g ||
      out->nval < (size_t)cols * h->g)
    return -1;
  FOR(i, h->n)
  if ((h->na && (!h->a || h->a[i] < 0 || h->a[i] >= h->na)) ||
      (h->nb && (!h->b || h->b[i] < 0 || h->b[i] >= h->nb)))
    return -1;
  FOR(g, h->g) {
    FOR(j, cols) AT(j) = NAN;
    AT(4) = 1;
    out->flags[g] = 0;
    out->status[g] = QM_JOINT_MASK;
  }
  return 0;
}
static int threads(const qm_plan *h) {
#ifdef _OPENMP
  int t = h->threads ? h->threads : omp_get_max_threads();
  return (int)fmin(h->g, fmin(t, omp_get_thread_limit()));
#else
  (void)h;
  return 1;
#endif
}
static Pool *pools(int t, size_t count) {
  if (count > SIZE_MAX / sizeof(double))
    return NULL;
  Pool *p = array(t, sizeof *p);
  if (!p)
    return NULL;
  double *v = array(t, count * sizeof(double));
  if (!v) {
    free(p);
    return NULL;
  }
  FOR(i, t) p[i].base = v + count * i;
  return p;
}
static void release(Pool *p) {
  if (p)
    free(p[0].base);
  free(p);
}
static double dot(const double *x, const double *y, int n) {
  double s = 0, c = 0;
  FOR(i, n) {
    double u = x[i] * y[i] - c, v = s + u;
    c = (v - s) - u;
    s = v;
  }
  return s;
}
/* Householder QR with column pivoting. Apply every reflector to the
   trailing response and incidence columns. perm maps back to input. */
static int qr(double *a, int n, int stride, int p, int all, double *perm,
              double *rc) {
  double first = 0, last = 0;
  FOR(i, p) perm[i] = i;
  FOR(i, p) {
    int k = i;
    double best = 0;
    for (int j = i; j < p; ++j) {
      double *v = a + j * stride + i;
      double d = dot(v, v, n - i);
      if (d > best) {
        best = d;
        k = j;
      }
    }
    double norm = sqrt(best);
    if (!i)
      first = norm;
    if (!(norm > 1e-13 * fmax(1, first)) || !isfinite(norm))
      return i;
    last = norm;
    double *v = a + stride * i, *u = a + stride * k;
    if (k != i) {
      FOR(j, n) {
        double z = v[j];
        v[j] = u[j];
        u[j] = z;
      }
      double z = perm[i];
      perm[i] = perm[k];
      perm[k] = z;
    }
    double r = -copysign(norm, v[i]);
    v[i] -= r;
    for (int j = i + 1; j < all; ++j) {
      double *b = a + stride * j;
      double d = dot(v + i, b + i, n - i) / (r * v[i]);
      for (int l = i; l < n; ++l)
        b[l] += v[l] * d;
    }
    v[i] = r;
    for (int l = i + 1; l < n; ++l)
      v[l] = 0;
  }
  if (rc)
    *rc = last / first;
  return p;
}
/* Equilibrate before rank decisions. Estimate 1/cond_1(R) by triangular solves.
 */
static int design(double *x, int n, int p, int all, double *perm, double *scale,
                  double *rc, double *tmp) {
  if (n < p)
    return QM_JOINT_XRANK;
  FOR(j, p) {
    double *v = x + j * n;
    scale[j] = sqrt(dot(v, v, n));
    if (!(scale[j] > 0 && isfinite(scale[j])))
      return QM_JOINT_XRANK;
    FOR(i, n) v[i] /= scale[j];
  }
  if (qr(x, n, n, p, all, perm, rc) < p)
    return QM_JOINT_XRANK;
  double nr = 0, ni = 0;
  FOR(j, p) {
    double s = 0, t = 0;
    for (int i = j; i >= 0; --i) {
      double b = i == j;
      for (int k = i + 1; k <= j; ++k)
        b -= x[k * n + i] * tmp[k];
      tmp[i] = b / x[i * n + i];
      s += fabs(x[j * n + i]);
      t += fabs(tmp[i]);
    }
    nr = fmax(nr, s);
    ni = fmax(ni, t);
  }
  *rc = 1 / (nr * ni);
  return *rc < 1e-10 ? QM_JOINT_WEAK_ID : 0;
}
static void back(double *x, int n, int p, double *perm, double *scale,
                 double *y, double *beta) {
  for (int i = p - 1; i >= 0; --i) {
    double s = y[i];
    for (int j = i + 1; j < p; ++j)
      s -= x[j * n + i] * y[j];
    y[i] = s / x[i * n + i];
    int k = (int)perm[i];
    beta[k] = y[i] / scale[k];
  }
}
/* Find X b = 1 on the actual observation mask, before weighting. The
   trailing QR coordinates measure the projection error without subtraction. */
static int constant_direction(const double *x, int n, int p, int row_major,
                              double *b, double *work, double *pm, double *sc) {
  if (n < p)
    return 0;
  FOR(j, p) {
    double *col = work + j * n;
    int constant = 1;
    FOR(i, n) {
      col[i] = x[row_major ? i * p + j : j * n + i];
      constant &= col[i] == col[0];
    }
    if (constant && col[0]) {
      memset(b, 0, p * sizeof(double));
      b[j] = 1 / col[0];
      return 1;
    }
  }
  double *one = work + p * n, rc;
  FOR(i, n) one[i] = 1;
  if (design(work, n, p, p + 1, pm, sc, &rc, b) ||
      dot(one + p, one + p, n - p) > 1e-22 * n)
    return 0;
  back(work, n, p, pm, sc, one, b);
  return 1;
}
static double level(const double *c, const double *b, int p) {
  double v = dot(c, b, p), size = 0;
  FOR(i, p) size += fabs(c[i] * b[i]);
  return fabs(v) <= 1e-11 * size ? 0 : v;
}
/* Split the mean into a reference and a small correction so centring
   preserves the low bits even when the reference is very large. */
static double centre(double *y, const uint8_t *state, int n, double *ref) {
  int count = 0;
  double sum = 0;
  FOR(i, n) if (!state || !state[i]) {
    if (!count)
      *ref = y[i];
    ++count;
    y[i] -= *ref;
    sum += y[i];
  }
  double correction = sum / count;
  FOR(i, n) if (!state || !state[i]) y[i] -= correction;
  return correction;
}
/* Symmetric positive definite, lower Cholesky. */
static double chol(double *a, int m) {
  double ld = 0;
  FOR(i, m) FOR(j, i + 1) {
    double t = a[i * m + j];
    FOR(k, j) t -= a[i * m + k] * a[j * m + k];
    if (i == j) {
      if (!(t > 0))
        return NAN;
      a[i * m + i] = sqrt(t);
      ld += log(t);
    } else
      a[i * m + j] = t / a[j * m + j];
  }
  return ld;
}
static void solve(const double *l, int m, double *b) {
  FOR(i, m) {
    double s = b[i];
    FOR(j, i) s -= l[i * m + j] * b[j];
    b[i] = s / l[i * m + i];
  }
  for (int i = m - 1; i >= 0; --i) {
    double s = b[i];
    for (int j = i + 1; j < m; ++j)
      s -= l[j * m + i] * b[j];
    b[i] = s / l[i * m + i];
  }
}
static int inverse(double *a, int m, double *v) {
  if (!isfinite(chol(a, m)))
    return 0;
  FOR(i, m) {
    double *b = v + i * m;
    FOR(j, m) b[j] = i == j;
    solve(a, m, b);
  }
  return 1;
}
static double beta_cf(double a, double b, double x) {
  double c = 1, d = 1 - (a + b) * x / (a + 1);
  if (fabs(d) < 1e-290)
    d = 1e-290;
  double r = 1 / d;
  d = r;
  for (int i = 1; i <= 512; ++i) {
    int m = i / 2;
    if (i == 1)
      continue;
    double z;
    /* even index starts the positive term */
    if (!(i % 2))
      z = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m));
    else
      z = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1));
    d = 1 + z * d;
    c = 1 + z / c;
    if (fabs(d) < 1e-290)
      d = 1e-290;
    if (fabs(c) < 1e-290)
      c = 1e-290;
    d = 1 / d;
    r *= d * c;
    if (i % 2 && fabs(d * c - 1) < 3e-15)
      break;
  }
  return r;
}
static double ibeta(double x, double a, double b) {
  if (x <= 0 || x >= 1)
    return x;
  double v =
      exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log1p(-x));
  return x < (a + 1) / (a + b + 2) ? v * beta_cf(a, b, x) / a
                                   : 1 - v * beta_cf(b, a, 1 - x) / b;
}
static double tail(double t, double df) {
  return ibeta(df / (df + t * t), df / 2, .5);
}
static double critical(double alpha, double df) {
  double a = 0, b = 1;
  while (tail(b, df) > alpha && b < 1e100)
    b *= 2;
  FOR(i, 56) {
    double t = (a + b) * .5;
    if (tail(t, df) > alpha)
      a = t;
    else
      b = t;
  }
  return (a + b) * .5;
}
static void test(const qm_plan *h, qm_out *out, int g, double est, double v,
                 double df) {
  AT(0) = est;
  AT(1) = sqrt(v);
  AT(2) = df;
  AT(3) = est / AT(1);
  AT(4) = tail(AT(3), df);
}
/* Residualise once against the full fixed design (including the feature
   predictor). In this basis Woodbury only needs G=Z'M_X Z and z=Z'M_X y.
   PZ and Py never need to be formed at observation resolution. */
typedef struct {
  int n, p, a, m, df, mask;
  double yy, ld, *G, *z, *x, *perm, *scale, *T, *H, *work, *t;
} Model;
typedef struct {
  int df;
  double within, precision;
} Limit;
typedef struct {
  Limit limits[3][3]; /* primary, split difference and between, for [A B], A, B */
  double raw[3], ms[3], nu[3], d[3], prior[3], l[9];
  int group, n, na, nb;
  unsigned char *mask;
  size_t mask_bytes;
} Cache;
typedef struct {
  double obj, ll, s[3], J[9], err;
  int iter, face;
} Fit;
static int factor(const Model *f, int i) { return i < f->a ? 1 : 2; }
static int likelihood(Model *f, Cache *c, double *v, Fit *r, int full) {
  int m = f->m;
  double e = v[0], *G = f->G, *z = f->z, *T = f->T, *H = f->H, *u = f->work,
         *t = f->t;
  double ld = f->ld + f->df * log(e);
  FOR(i, m) u[i] = sqrt(v[factor(f, i)] / e);
  FOR(i, m) FOR(j, i + 1) T[i * m + j] = (i == j) + u[i] * G[i * m + j] * u[j];
  ld += chol(T, m);
  if (!isfinite(ld))
    return 0;
  FOR(i, m) t[i] = u[i] * z[i];
  solve(T, m, t);
  FOR(i, m) t[i] *= u[i];
  double rss = (f->yy - dot(z, t, m)) / e;
  r->obj = r->ll = -.5 * (ld + rss);
  memset(r->s, 0, sizeof r->s);
  memset(r->J, 0, sizeof r->J);
  if (full) {
    /* H=Z'PZ. Store T=D^1/2 (eI+D^1/2 G D^1/2)^-1 D^1/2
       by its Cholesky solve and the diagonal multipliers u. */
    FOR(i, m) {
      double *b = H + i * m;
      FOR(j, m) b[j] = u[j] * G[i * m + j];
      solve(T, m, b);
      FOR(j, m) b[j] *= u[j];
    }
    double *b = u + m;
    FOR(i, m) {
      memcpy(b, H + i * m, m * sizeof(double));
      FOR(j, m) {
        double s = 0;
        FOR(k, m) s += G[j * m + k] * b[k];
        H[i * m + j] = (G[i * m + j] - s) / e;
      }
    }
    FOR(i, m) b[i] = z[i] * u[i];
    solve(T, m, b);
    FOR(i, m) b[i] *= u[i];
    double tr[3] = {f->df, 0, 0}, quad[3] = {rss, 0, 0};
    FOR(i, m) {
      int j = factor(f, i);
      t[i] = (z[i] - dot(G + i * m, b, m)) / e;
      tr[j] += H[i * m + i];
      quad[j] += t[i] * t[i];
      FOR(k, m) r->J[3 * j + factor(f, k)] += .5 * SQ(H[i * m + k]);
    }
    for (int j = 1; j < 3; ++j) {
      tr[0] -= v[j] * tr[j];
      quad[0] -= v[j] * quad[j];
      r->J[j] = r->J[3 * j] =
          (.5 * tr[j] - v[1] * r->J[3 * j + 1] - v[2] * r->J[3 * j + 2]) / e;
    }
    tr[0] /= e;
    quad[0] /= e;
    r->J[0] = (.5 * tr[0] - v[1] * r->J[1] - v[2] * r->J[2]) / e;
    FOR(j, 3) r->s[j] = .5 * (quad[j] - tr[j]);
  }
  FOR(j, 3) if (c->d[j] > 0) {
    double *l = c->l + j * 3, x = dot(v, l, 3), w = .5 * c->d[j] / (x * x);
    r->obj -= .5 * c->d[j] * (log(x) + c->prior[j] / x);
    FOR(k, 3) {
      r->s[k] += w * (c->prior[j] - x) * l[k];
      FOR(i, 3) r->J[3 * k + i] += w * l[k] * l[i];
    }
  }
  return isfinite(r->obj);
}
static int omega(Fit *r, int face, double *o) {
  double a[9], b[9];
  int idx[3], n = 0;
  FOR(i, 3) if (face & (1 << i)) idx[n++] = i;
  FOR(i, n) FOR(j, n) a[i * n + j] = r->J[3 * idx[i] + idx[j]];
  if (!inverse(a, n, b))
    return 0;
  memset(o, 0, 9 * sizeof(double));
  FOR(i, n) FOR(j, n) o[3 * idx[i] + idx[j]] = b[i * n + j];
  return 1;
}
/* If Fisher scoring stalls, recover the observed information from the
   average information on the active face. Retain Fisher scoring if
   the observed curvature is indefinite. J for KR is never changed. */
static int refine(Model *f, Cache *c, double *x, Fit *r, int face,
                  double *step) {
  double z[9] = {0}, o[9], s[3] = {0};
  int m = f->m;
  FOR(i, m) {
    int a = factor(f, i);
    s[a] += SQ(f->t[i]);
    FOR(l, m) z[a * 3 + factor(f, l)] += f->t[i] * f->H[i * m + l] * f->t[l];
  }

  double tr[3] = {f->df, 0, 0};
  FOR(i, m) tr[factor(f, i)] += f->H[i * m + i];
  tr[0] = (tr[0] - x[1] * tr[1] - x[2] * tr[2]) / x[0];
  s[0] = 2 * r->s[0] + tr[0];
  Fit curv = {0};
  FOR(i, 3) if (c->d[i] > 0) {
    double *l = c->l + i * 3, ms = dot(x, l, 3), a = c->d[i] / (ms * ms);
    s[0] -= a * (c->prior[i] - ms) * l[0];
    FOR(j, 3) FOR(k, 3) curv.J[3 * j + k] += a * c->prior[i] / ms * l[j] * l[k];
  }
  for (int j = 1; j < 3; ++j)
    z[j] = z[3 * j] = (s[j] - x[1] * z[3 * j + 1] - x[2] * z[3 * j + 2]) / x[0];
  z[0] = (s[0] - x[1] * z[1] - x[2] * z[2]) / x[0];
  FOR(i, 9) curv.J[i] += z[i] - r->J[i];
  if (!omega(&curv, face, o))
    return 0;
  FOR(i, 3) step[i] = dot(o + 3 * i, r->s, 3);
  return 1;
}
static int optimise(Model *f, Cache *c, double *v, Fit *best) {
  best->obj = -INFINITY;
  for (int face = 1; face <= f->mask; face += 2) {
    if (face & ~f->mask)
      continue;
    double x[3] = {v[0], 0, 0}, prev = -INFINITY;
    if (face == 1) {
      double num = f->yy, den = f->df;
      FOR(i, 3) {
        num += c->d[i] * c->prior[i];
        den += c->d[i];
      }
      x[0] = num / den;
    }
    for (int j = 1; j < 3; ++j)
      if (face & (1 << j))
        x[j] = fmax(v[j], .01 * v[0]);
    FOR(it, 64) {
      Fit r = {0};
      double o[9], step[3] = {0};
      if (!likelihood(f, c, x, &r, 1) || !omega(&r, face, o))
        break;
      double err = 0, kkt = 0;
      FOR(j, 3) if (f->mask & (1 << j)) {
        double z = r.s[j] / sqrt(r.J[3 * j + j]);
        if (face & (1 << j))
          err = fmax(err, fabs(z));
        else
          kkt = fmax(kkt, z);
        step[j] = dot(o + 3 * j, r.s, 3);
      }
      if (err < 1e-7 &&
          (it == 0 || fabs(r.obj - prev) < 1e-10 * (1 + fabs(r.obj)))) {
        if (kkt <= 1e-7 && r.obj > best->obj) {
          *best = r;
          best->err = fmax(err, kkt);
          best->face = face;
          best->iter = it + 1;
          memcpy(c->raw, x, 3 * sizeof(double));
        }
        break;
      }
      /* A vanishing coordinate with a proposed outward step belongs
         on a lower face, which is solved separately. */
      if ((step[1] < 0 && x[1] < -1e-9 * step[1]) ||
          (step[2] < 0 && x[2] < -1e-9 * step[2]))
        break;
      if (it >= 5 && err < .5)
        refine(f, c, x, &r, face, step);
      prev = r.obj;
      int ok = 0;
      for (double a = 1; a > 1e-12; a *= .5) {
        double b[3];
        FOR(j, 3) b[j] = x[j] + a * step[j];
        if (b[0] <= 0 || b[1] < 0 || b[2] < 0)
          continue;
        Fit q;
        if (likelihood(f, c, b, &q, 0) &&
            q.obj >= r.obj - 1e-13 * (1 + fabs(r.obj))) {
          memcpy(x, b, sizeof x);
          ok = 1;
          break;
        }
      }
      if (!ok)
        break;
    }
  }
  if (!isfinite(best->obj))
    return 0;
  memcpy(v, c->raw, 3 * sizeof(double));
  return likelihood(f, c, v, best, 1);
}
/* a = R_X^-T c, d = Z'Q_X a in the precision-weighted QR basis. */
static void contrast_coordinates(Model *f, double *c, double *a, double *d) {
  int n = f->n, p = f->p;
  FOR(i, p) {
    int k = (int)f->perm[i];
    double s = c[k] / f->scale[k];
    FOR(j, i) s -= f->x[n * i + j] * a[j];
    a[i] = s / f->x[n * i + i];
  }
  FOR(i, f->m) d[i] = dot(a, f->x + (p + i) * n, p);
}

/* Reuse the moment QR of M_X Z. Its rank is the number of observed
   levels less the fixed directions constant within levels. For the full
   block it also removes dependencies between the two incidence matrices.
   Evaluate glmm_eb.py's unit variance-ratio reference separately per factor,
   so a fitted variance of zero cannot erase an allocation constraint. */
static int reference(Model *f, Cache *c, int block, int rank, double *R,
                     double *pm, double *cc, int split, double *a) {
  int p = f->p, m = f->m, n = f->n, start = block == 2 ? f->a : 0;
  int count = block == 1 ? f->a : m - start;
  double *L = f->T, *z = f->work, *d = a + p;
  FOR(i, count) FOR(j, i + 1)
  L[i * count + j] = (i == j) + f->G[(start + i) * m + start + j];
  if (!isfinite(chol(L, count)))
    return QM_JOINT_COV;
  FOR(t, 1 + 2 * split) {
    Limit *lim = &c->limits[t][block];
    lim->df = rank;
    if (t) {
      cc[p - 2] = t == 1 ? -1 : 0;
      cc[p - 1] = 1;
    }
    contrast_coordinates(f, cc, a, d);
    if (t) {
      cc[p - 2] = 1;
      cc[p - 1] = 0;
    }
    /* The least-norm within-only estimator adds e orthogonal to X
       with R' e = -perm(d). Inconsistency requires between comparisons.
       A nearly singular within design can make its variance enormous. */
    double norm = 0, err = 0;
    FOR(i, count) {
      double b = -d[start + (int)pm[i]];
      norm = fmax(norm, fabs(b));
      b -= dot(R + f->df * i, z, i < rank ? i : rank);
      if (i < rank)
        z[i] = b / R[f->df * i + i];
      else
        err = fmax(err, fabs(b));
    }
    double base = dot(a, a, p);
    if (err > 1e-10 * fmax(norm, sqrt(base))) {
      lim->precision = lim->within = 0;
      if (!t && rank < 4)
        return QM_JOINT_DF;
      continue;
    }
    double within_var = base + dot(z, z, rank);
    /* Under V = I + ZZ', z = (I + Z'M_X Z)^-1 d holds level sums
       of GLS weights. Between variance includes residual level means. */
    memcpy(z, d + start, count * sizeof(double));
    solve(L, count, z);
    double total = base + dot(d + start, z, count), between = 0;
    if (block || !f->a || f->a == m) {
      FOR(i, count) {
        int j = start + i;
        double *col = f->x + (p + j) * n;
        double mass = dot(col, col, p) + f->G[j * m + j];
        between += z[i] * z[i] * (1 + 1 / mass);
      }
    }
    if (!(total > 0 && within_var > 0) || !isfinite(between + total))
      return QM_JOINT_COV;
    lim->within = fmax(0, 1 - between / total);
    lim->precision = fmin(1, total / within_var);
  }
  return 0;
}

static double df_limit(Model *f, Limit *limits, double raw) {
  if (!f->m)
    return f->df;
  double cap = INFINITY;
  /* Interpolate only the excess over between df. The extra df cannot
     exceed the share of raw information retained by a within-only fit.
     Check the combined block too: an additive donor + lineage predictor
     may look within each factor separately while having no grid residual. */
  FOR(k, f->a && f->a < f->m ? 3 : 1) {
    Limit l = limits[k];
    double excess = l.within * fmax(0, raw - l.df);
    cap = fmin(cap, l.df + fmin(excess, raw * l.precision));
  }
  return cap;
}
/* Return residual SS and tr(H K), tr(H K H K) for the added block
   after projecting out the other incidence matrix. */
static int stratum(Model *f, int j, double *buf, double *pm, double *ss,
                   double *tr, double *tr2) {
  int n = f->n, p = f->p, m = f->m, df = f->df,
      first = j == 1 ? f->a : m - f->a;
  int skip = m - first;
  double *z = f->x + n * p, *y = z + n * m;
  FOR(k, m) {
    int idx = j == 1 ? (k + f->a) % m : k;
    memcpy(buf + k * df, z + idx * n + p, df * sizeof(double));
  }
  memcpy(buf + m * df, y + p, df * sizeof(double));
  int r = qr(buf, df, df, skip, m + 1, pm, NULL);
  *ss = dot(buf + m * df + r, buf + m * df + r, df - r);
  *tr = *tr2 = 0;
  for (int i = skip; i < m; ++i)
    for (int l = skip; l <= i; ++l) {
      double a = dot(buf + i * df + r, buf + l * df + r, df - r);
      if (i == l)
        *tr += a;
      *tr2 += (i == l ? 1 : 2) * a * a;
    }
  return r;
}
static int moments(Model *f, Cache *c, int nested, double *buf, double *pm,
                   double *v, double *tr2, double *cc, int split) {
  int n = f->n, p = f->p, m = f->m, df = f->df;
  FOR(i, m + 1)
  memcpy(buf + i * df, f->x + (p + i) * n + p, df * sizeof(double));
  int r = qr(buf, df, df, m, m + 1, pm, NULL);
  if (r >= df)
    return QM_JOINT_VRANK;
  double *coords = buf + (m + 1) * df;
  if (m) {
    int status = reference(f, c, 0, r, buf, pm, cc, split, coords);
    if (status)
      return status;
  }
  double rss = dot(buf + m * df + r, buf + m * df + r, df - r);
  if (!(rss > 1e-26 * f->yy && rss > 0))
    return QM_JOINT_COV;
  c->l[0] = 1;
  c->ms[0] = rss / (df - r);
  c->nu[0] = df - r;
  double rank[3] = {df - r, 0, 0}, ssB = 0;
  for (int j = 1; j < 3; ++j)
    if (f->mask & (1 << j)) {
      double ss, tr;
      int q = stratum(f, j, buf, pm, &ss, &tr, tr2 + j);
      if (f->a && f->a < m) {
        /* stratum(j) projected out the other factor first. */
        int status = reference(f, c, 3 - j, q, buf, pm, cc, split, coords);
        if (status)
          return status;
      }
      if (j == 1)
        ssB = ss;
      if (nested && j == 2) {
        q = 0;
        ss = f->yy;
        tr = 0;
        tr2[j] = 0;
        for (int i = f->a; i < m; ++i)
          for (int k = f->a; k < m; ++k) {
            double a = f->G[i * m + k];
            tr2[j] += a * a;
            if (i == k)
              tr += a;
          }
        int rb = 0;
        FOR(i, m - f->a)
        memcpy(buf + i * df, f->x + (p + f->a + i) * n + p,
               df * sizeof(double));
        FOR(i, f->a)
        memcpy(buf + (m - f->a + i) * df, f->x + (p + i) * n + p,
               df * sizeof(double));
        rb = qr(buf, df, df, m - f->a, m, pm, NULL);
        /* Extra traces of H_B K_A H_B K_A and H_B K_A H_B K_B. */
        for (int i = m - f->a; i < m; ++i)
          FOR(l, m) {
            double b = dot(buf + i * df, buf + l * df, rb);
            tr2[l < m - f->a ? 4 : 3] += b * b;
          }
        rank[j] = rb;
        if (!rb)
          return QM_JOINT_VRANK;
        double ta = 0;
        FOR(i, f->a) ta += f->G[i * m + i];
        c->l[7] = (ta - c->l[4] * rank[1]) / rb;
      } else
        rank[j] = r - q;
      if (rank[j] < 1 || tr <= 1e-14)
        return QM_JOINT_VRANK;
      c->ms[j] = fmax(0, ss - ((nested && j == 2) ? ssB : rss)) / rank[j];
      c->l[3 * j] = 1;
      c->l[4 * j] = tr / rank[j];
      c->nu[j] = rank[j];
    }
  double best = INFINITY;
  for (int face = 1; face <= f->mask; face += 2) {
    if (face & ~f->mask)
      continue;
    int k = 0, idx[3];
    double a[12] = {0}, b[3], s[3] = {1, 1, 1};
    FOR(j, 3) if (face & (1 << j)) {
      idx[k] = j;
      FOR(i, 3) a[k * 3 + i] = sqrt(rank[i]) * c->l[i * 3 + j];
      ++k;
    }
    FOR(i, 3) a[k * 3 + i] = sqrt(rank[i]) * c->ms[i];
    if (qr(a, 3, 3, k, k + 1, pm, NULL) != k)
      continue;
    back(a, 3, k, pm, s, a + 3 * k, b);
    double t[3] = {0}, err = 0;
    FOR(i, k) t[idx[i]] = b[i];
    if (t[0] <= 0 || t[1] < 0 || t[2] < 0)
      continue;
    FOR(i, 3) err += rank[i] * SQ((c->ms[i] - dot(c->l + 3 * i, t, 3)));
    if (err < best) {
      best = err;
      memcpy(v, t, sizeof t);
    }
  }
  return isfinite(best) ? 0 : QM_JOINT_NOFIT;
}
typedef struct {
  double est, v, df;
} Result;
static int contrast(Model *f, Fit *r, double *v, double *c, double *buf, int kr,
                    Result *res) {
  int n = f->n, p = f->p, m = f->m;
  double *a = buf, *d = a + p, *z = d + m, *w = z + m, *u = f->work, *x = f->x;
  double grad[3] = {0}, o[9];
  if (!omega(r, r->face, o))
    return QM_JOINT_VRANK;
  contrast_coordinates(f, c, a, d);
  res->est = dot(a, x + (p + m) * n, p);
  FOR(i, m) z[i] = u[i] * d[i];
  solve(f->T, m, z);
  FOR(i, m) {
    z[i] *= u[i];
    res->est -= z[i] * f->z[i];
  }
  grad[0] = dot(a, a, p);
  FOR(i, m) {
    double b = dot(f->G + i * m, z, m);
    grad[0] += z[i] * b;
    w[i] = d[i] - b;
    grad[factor(f, i)] += w[i] * w[i];
  }
  double raw = dot(grad, v, 3), den = 0, corr = 0;
  FOR(i, 3) den += grad[i] * dot(o + 3 * i, grad, 3);
  /* PK_e u = -P Z z, PK_A u = P A w_A, and similarly for B. */
  if (kr)
    FOR(i, m) FOR(j, m) {
      int l = factor(f, i), k = factor(f, j);
      corr += f->H[i * m + j] * (o[0] * z[i] * z[j] - 2 * o[l] * w[i] * z[j] +
                                 o[3 * l + k] * w[i] * w[j]);
    }
  res->v = raw + 2 * corr;
  res->df = 2 * raw * raw / den;
  return res->v > 0 && isfinite(res->v) && isfinite(res->df) && res->df > 0 &&
                 isfinite(res->est)
             ? 0
             : QM_JOINT_COV;
}
static int crossed(const qm_cross *q, qm_out *out, int g, Pool *w, Cache *c,
                   int post) {
  const qm_plan *h = &q->h;
  int N = h->n, n = 0, na = 0, nb = 0;
  w->used = 0;
  double *idx = take(w, N), *ia = take(w, N), *ib = take(w, N),
         *ma = take(w, N), *mb = take(w, N);
  double *sm = take(w, N), *sw = take(w, N), *parent = take(w, N);
  size_t off = (size_t)g * N;
  FOR(i, N) {
    double y = q->y[off + i], b = q->pred ? q->pred[off + i] : 0,
           a = q->w ? q->w[off + i] : 1;
    if (!isfinite(y) || !isfinite(b) || !isfinite(a) || a <= 0)
      continue;
    if (!post && c->mask)
      c->mask[i / 8] |= (unsigned char)(1u << (i % 8));
    idx[n] = i;
    if (h->na) {
      int j = h->a[i];
      if (!ma[j])
        ma[j] = ++na;
      ia[n] = ma[j] - 1;
    }
    if (h->nb) {
      int j = h->b[i];
      if (!mb[j])
        mb[j] = ++nb;
      ib[n] = mb[j] - 1;
      sm[j] += a * b;
      sw[j] += a;
      if (h->top == 3) {
        int l = h->a[i];
        if (parent[l] && parent[l] != j + 1)
          return QM_JOINT_VRANK;
        parent[l] = j + 1;
      }
    }
    ++n;
  }
  AT(7) = n;
  AT(8) = na;
  AT(9) = nb;
  if (!n)
    return QM_JOINT_MASK;
  int A = h->top == 0 || h->top == 2 ? 0 : na,
      B = h->top < 2 || q->mode == 2 ? 0 : nb;
  int m = A + B, p = h->p + (q->pred != NULL) + (q->mode == 2 ? nb - 1 : 0) +
                     (q->mode == 3);
  if (n <= p || p < 1)
    return QM_JOINT_DF;
  double *x = take(w, n * (p + m + 1)), *y = x + n * (p + m), *cc = take(w, p);
  FOR(i, n) {
    int j = (int)idx[i];
    double b = q->pred ? q->pred[off + j] : 0;
    FOR(k, h->p) x[k * n + i] = h->x[j * h->p + k];
    if (q->mode == 2 && ib[i] > 0)
      x[(h->p + (int)ib[i] - 1) * n + i] = 1;
    if (q->mode == 3) {
      double mean = sm[h->b[j]] / sw[h->b[j]];
      x[(p - 2) * n + i] = b - mean;
      x[(p - 1) * n + i] = mean;
    } else if (q->pred)
      x[(p - 1) * n + i] = b;
    if (A)
      x[(p + (int)ia[i]) * n + i] = 1;
    if (B)
      x[(p + A + (int)ib[i]) * n + i] = 1;
    y[i] = q->y[off + j];
  }
  if (q->mode)
    cc[p - 1 - (q->mode == 3)] = 1;
  else
    memcpy(cc, h->c, p * sizeof(double));
  double *pm = take(w, p + m + 1), *scale = take(w, p),
         *buf = take(w, n * (p + m + 1));
  if (n - p < 4)
    return QM_JOINT_DF;
  double *ones = take(w, p), shift = 0, restore = 0;
  int centred = constant_direction(x, n, p, 0, ones, buf, pm, scale);
  if (centred) {
    double ref = 0;
    double correction = centre(y, NULL, n, &ref);
    shift = ref + correction;
    restore = shift * level(cc, ones, p);
  }
  if (q->w)
    FOR(i, n) {
      double s = sqrt(q->w[off + (int)idx[i]]);
      FOR(j, p + m + 1) x[j * n + i] *= s;
    }
  double rc = 0;
  int status = design(x, n, p, p + m + 1, pm, scale, &rc, buf);
  AT(11) = rc;
  if (status)
    return status;
  AT(10) = p;
  Model f = {.n = n,
             .p = p,
             .a = A,
             .m = m,
             .df = n - p,
             .mask = 1 + (A ? 2 : 0) + (B ? 4 : 0),
             .x = x,
             .perm = pm,
             .scale = scale,
             .G = take(w, m * m),
             .z = take(w, m),
             .T = take(w, m * m),
             .H = take(w, m * m),
             .work = take(w, 2 * m),
             .t = take(w, m)};
  FOR(i, p) f.ld += 2 * log(fabs(x[n * i + i]) * scale[(int)pm[i]]);
  if (q->w)
    FOR(i, n) f.ld -= log(q->w[off + (int)idx[i]]);
  f.yy = dot(y + p, y + p, n - p);
  if (!(f.yy > 1e-26 * dot(y, y, n)))
    return QM_JOINT_COV;
  FOR(i, m) {
    double *l = x + (p + i) * n + p;
    f.z[i] = dot(l, y + p, n - p);
    FOR(j, i + 1)
    f.G[i * m + j] = f.G[j * m + i] = dot(l, x + (p + j) * n + p, n - p);
  }
  double v[3], tr2[5] = {0};
  if (!post) {
    c->group = h->stratum ? h->stratum[g] : 0;
    c->n = n;
    c->na = na;
    c->nb = nb;
    status = moments(&f, c, h->top == 3, buf, take(w, m + 3), v, tr2, cc, q->mode == 3);
    if (status)
      return status;
  } else
    memcpy(v, c->raw, sizeof v);
  Fit r;
  if (post && !c->d[0] && !c->d[1] && !c->d[2]) {
    memset(&r, 0, sizeof r);
    r.face = 1 + (v[1] > 0 ? 2 : 0) + (v[2] > 0 ? 4 : 0);
    r.err = AT(22);
    r.iter = (int)AT(23);
    if (!likelihood(&f, c, v, &r, 1))
      return QM_JOINT_NOFIT;
  } else if (!optimise(&f, c, v, &r))
    return QM_JOINT_NOFIT;
  if (!post) {
    FOR(j, 3) AT(12 + j) = v[j];
    for (int j = 1; j < 3; ++j)
      if (c->nu[j] > 0) {
        double rank = c->nu[j], ms = dot(c->l + j * 3, v, 3);
        double denom =
            rank * ms * ms + v[j] * v[j] * (tr2[j] - rank * SQ(c->l[4 * j]));
        if (h->top == 3 && j == 2) {
          denom += v[1] * v[1] * (tr2[3] - rank * SQ(c->l[7])) +
                   2 * v[1] * v[2] * (tr2[4] - rank * c->l[7] * c->l[8]);
        }
        c->nu[j] = rank * rank * ms * ms / denom;
      }
    if (h->eb & 1) {
      AT(22) = r.err;
      AT(23) = r.iter;
      return 0;
    }
  }
  FOR(j, 3) {
    AT(15 + j) = v[j];
    AT(18 + j) = c->d[j];
  }
  AT(22) = r.err;
  AT(23) = r.iter;
  AT(24) = r.ll;
  int kr = !(h->eb & QM_JOINT_NO_KR);
  Result a, b, d;
  status = contrast(&f, &r, v, cc, buf, kr, &a);
  if (status)
    return status;
  a.est += restore;
  if (q->mode == 3) {
    cc[p - 2] = 0;
    cc[p - 1] = 1;
    if (contrast(&f, &r, v, cc, buf, kr, &b))
      return QM_JOINT_COV;
    if (centred)
      b.est += shift * level(cc, ones, p);
    cc[p - 2] = -1;
    if (contrast(&f, &r, v, cc, buf, kr, &d))
      return QM_JOINT_COV;
    if (centred)
      d.est += shift * level(cc, ones, p);
    AT(25) = a.est;
    AT(26) = b.est;
    AT(27) = .5 * (a.v + b.v - d.v);
    AT(28) = sqrt(a.v);
    AT(29) = sqrt(b.v);
    /* The last column is in col(Z_B), including on the zero-variance
       face. Inadequate between support leaves the within test intact. */
    Limit *between = c->limits[2];
    double bcap = fmin(between[2].df, df_limit(&f, between, b.df));
    /* Snap both balanced-design boundaries before testing eligibility. */
    if (fabs(b.df - 4) < 1e-11)
      b.df = 4;
    if (fabs(bcap - 4) < 1e-11)
      bcap = 4;
    AT(31) = b.df;
    AT(32) = bcap;
    if (bcap >= 4) {
      AT(33) = (h->eb & QM_JOINT_NO_CAP) ? b.df : fmin(bcap, b.df);
      if (b.v > 0 && AT(33) >= 4 && isfinite(b.est / AT(29))) {
        AT(34) = b.est / AT(29);
        AT(35) = tail(AT(34), AT(33));
      }
    }
    double diff_cap = df_limit(&f, c->limits[1], d.df);
    if (diff_cap >= 4)
      AT(30) = tail(d.est / sqrt(d.v),
                    (h->eb & QM_JOINT_NO_CAP) ? d.df : fmin(diff_cap, d.df));
  }
  double cap = df_limit(&f, c->limits[0], a.df);
  AT(21) = cap;
  AT(6) = a.df;
  test(h, out, g, a.est, a.v, h->eb & QM_JOINT_NO_CAP ? a.df : fmin(cap, a.df));
  return 0;
}
/* Log-F moments integrated on the log scale, including both point
   masses from Winsorisation. */
static double fprob(double x, double a, double b) {
  return ibeta(1 / (1 + a / b * exp(x)), b / 2, a / 2);
}
static double fq(double u, double a, double b) {
  double l = -100, r = 100;
  FOR(i, 54) {
    double x = (l + r) / 2;
    if (fprob(x, a, b) > u)
      l = x;
    else
      r = x;
  }
  return (l + r) / 2;
}
static const double node[16] = {
    .0483076656877383, .1444719615827965, .2392873622521371, .3318686022821277,
    .4213512761306353, .5068999089322294, .5877157572407623, .6630442669302152,
    .7321821187402897, .7944837959679424, .8493676137325700, .8963211557660521,
    .9349060759377397, .9647622555875064, .9856115115452683, .9972638618494816};
static const double weight[16] = {
    .0965400885147278, .0956387200792749, .0938443990808046, .0911738786957639,
    .0876520930044038, .0833119242269468, .0781938957870703, .0723457941088485,
    .0658222227763618, .0586840934785355, .0509980592623762, .0428358980222267,
    .0342738629130214, .0253920653092621, .0162743947309057, .0070186100094701};
static void fmom(double a, double b, double *mean, double *var) {
  double l = fq(.95, a, b), r = fq(.1, a, b), s = .05 * l + .1 * r,
         t = .05 * l * l + .1 * r * r;
  double k = lgamma((a + b) / 2) - lgamma(a / 2) - lgamma(b / 2);
  FOR(i, 16) for (int j = -1; j <= 1; j += 2) {
    double x = .5 * (r + l + (r - l) * j * node[i]), z = x + log(a / b);
    double w = .5 * (r - l) * weight[i] *
               exp(k + .5 * (a * z - (a + b) * log1p(exp(z))));
    s += w * x;
    t += w * x * x;
  }
  *mean = s;
  *var = t - s * s;
}
static double quant(Key *k, int n, double p) {
  double z = (n - 1) * p;
  int i = (int)z;
  return k[i].x + (z - i) * (k[i + 1].x - k[i].x);
}
static int same(Cache *a, Cache *b) {
  return a->group == b->group && a->n == b->n && a->na == b->na &&
         a->nb == b->nb && !memcmp(a->mask, b->mask, a->mask_bytes);
}
static double offset(double x) {
  x *= .5;
  double s = -log(x);
  while (x < 10) {
    s -= 1 / x;
    x++;
  }
  double t = 1 / (x * x);
  return s + log(x) - .5 / x - t * (1. / 12 - t * (1. / 120 - t / 252));
}
static void priors(Cache *c, int G, qmi *status, Key *k, double *q) {
  FOR(j, 3) {
    FOR(i, G) q[i] = -1;
    FOR(i, G) if (!status[i] && q[i] < 0) {
      int n = 0;
      for (int g = i; g < G; ++g)
        if (!status[g] && same(c + i, c + g)) {
          q[g] = 1;
          if (c[g].nu[j] >= .999999 && c[g].ms[j] > 0)
            k[n++] = (Key){c[g].nu[j], g};
        }
      if (n < 10)
        continue;
      qsort(k, n, sizeof(Key), cmp);
      double df = quant(k, n, .5), ref = offset(df);
      FOR(l, n) {
        int g = k[l].i;
        k[l].x = log(c[g].ms[j]) - offset(k[l].x) + ref;
      }
      qsort(k, n, sizeof(Key), cmp);
      double lo = quant(k, n, .05), hi = quant(k, n, .9), s = 0, t = 0;
      FOR(l, n) {
        double z = fmin(hi, fmax(lo, k[l].x));
        s += z;
        t += z * z;
      }
      double emp = (t - s * s / n) / (n - 1), a = .1, b = 50, mean, var, d = 0;
      FOR(l, 36) {
        d = sqrt(a * b);
        fmom(df, d, &mean, &var);
        if (var > emp)
          a = d;
        else
          b = d;
      }
      double prior = exp(s / n - mean);
      FOR(l, n) {
        int g = k[l].i;
        c[g].prior[j] = prior;
        k[l].x = fprob(log(c[g].ms[j] / prior), c[g].nu[j], d);
      }
      adjust(k, n, q);
      FOR(l, n) {
        int g = k[l].i;
        c[g].d[j] = d * fmin(1, 2 * q[g]);
      }
    }
  }
}
int qm_glmm_crossed_eb_c(const qm_cross *q, qm_out *out) {
  if (!q || q->h.bytes != sizeof *q ||
      init(&q->h, out, sizeof *q,
           q->mode == 3 ? QM_JOINT_CROSS_COLS : QM_JOINT_CROSS_BASE_COLS))
    return -1;
  const qm_plan *h = &q->h;
  if (!q->y || !h->x || !h->p || !h->n || (!q->mode && !h->c) || q->mode < 0 ||
      q->mode > 3 || h->top < 0 || h->top > 4 ||
      (h->top != 0 && h->top != 2 && !h->na) || (h->top >= 2 && !h->nb) ||
      (q->mode && (!q->pred || h->top != 4)))
    return -1;
  int G = h->g, t = threads(h);
  size_t m = (size_t)h->na + h->nb + h->p + 5;
  if (m > 4096 || m * h->n > 100000000)
    return -1;
  Pool *ws = pools(t, 2 * m * h->n + 16 * (size_t)h->n + 4 * m * m + 16 * m);
  Cache *c = array(G, sizeof *c);
  Key *k = array(G, sizeof *k);
  double *v = array(G, sizeof *v);
  size_t bytes = ((size_t)h->n + 7) / 8;
  unsigned char *mask = (h->eb & 1) ? array(G, bytes) : NULL;
  int err = 0;
  if (!ws || !c || !k || !v || ((h->eb & 1) && !mask))
    err = -2;
  else {
    if (q->mode == 3)
      FOR(g, G) AT(35) = 1;
    if (mask)
      FOR(g, G) {
        c[g].mask = mask + g * bytes;
        c[g].mask_bytes = bytes;
      }
    FOR(pass, 1 + (h->eb & 1)) {
      if (pass)
        priors(c, G, out->status, k, v);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(t)
#endif
      FOR(g, G)
      if (!pass || !out->status[g])
        out->status[g] =
            crossed(q, out, g, &ws[thread_index()], c + g, pass);
    }
    bh(h, out, k, 4);
    if (q->mode == 3)
      bh(h, out, k, 35);
  }
  release(ws);
  free(c);
  free(mask);
  free(k);
  free(v);
  return err;
}

/* Composition: refit arm means, mixing weights and all nuisance
   coefficients after each donor deletion. */
static int mix_fit(const qm_mix *q, int g, int omit, Pool w, double *f,
                   double *rc) {
  const qm_plan *h = &q->h;
  int n = 0, k = q->k, p = 2 * k + h->p, count[2] = {0};
  FOR(i, h->n) if (h->a[i] != omit)++ n;
  double *pi = take(&w, 2 * k), *mu = take(&w, p), *x = NULL, *y = NULL;
  if (!q->mode) {
    x = take(&w, n * (p + 1));
    y = x + n * p;
  }
  int r = 0;
  FOR(i, h->n) if (h->a[i] != omit) {
    int a = q->arm[i];
    count[a]++;
    size_t row = (size_t)g * h->n + i;
    FOR(j, k) {
      double b = q->pi[i * k + j];
      int l = a * k + j;
      pi[l] += b;
      if (q->mode) {
        double z = q->y[row * k + j];
        if (b > 0) {
          if (!isfinite(z))
            return QM_JOINT_MASK;
          mu[l] += b * z;
        }
      } else
        x[l * n + r] = b;
    }
    if (!q->mode) {
      FOR(j, h->p) x[(2 * k + j) * n + r] = h->x[i * h->p + j];
      y[r] = q->y[row];
      if (!isfinite(y[r]))
        return QM_JOINT_MASK;
    }
    ++r;
  }
  FOR(j, 2 * k) {
    if (!(pi[j] > 0))
      return QM_JOINT_NONID;
    if (q->mode)
      mu[j] /= pi[j];
    pi[j] /= count[j / k];
  }
  if (!q->mode) {
    double *pm = take(&w, p), *s = take(&w, p), *tmp = take(&w, p);
    int status = design(x, n, p, p + 1, pm, s, rc, tmp);
    if (status)
      return status == QM_JOINT_XRANK ? QM_JOINT_NONID : status;
    back(x, n, p, pm, s, y, mu);
  }
  f[0] = f[1] = f[2] = 0;
  FOR(j, k) {
    f[0] += .5 * (pi[j] + pi[k + j]) * (mu[k + j] - mu[j]);
    f[1] += .5 * (pi[k + j] - pi[j]) * (mu[k + j] + mu[j]);
    f[2] += pi[k + j] * mu[k + j] - pi[j] * mu[j];
  }
  return isfinite(f[0]) && isfinite(f[1]) && isfinite(f[2]) ? 0 : QM_JOINT_COV;
}
static int mix_row(const qm_mix *q, qm_out *out, int g, Pool w) {
  const qm_plan *h = &q->h;
  int G = h->na, p = q->mode ? 2 : 2 * q->k + h->p;
  double *group = take(&w, G), *jk = take(&w, 3 * G), f[3], rc = NAN;
  FOR(i, h->n) {
    int j = h->a[i], a = 1 + q->arm[i];
    if (q->mode && (group[j] == a || group[j] == 3))
      return QM_JOINT_SUPPORT;
    if (group[j] && group[j] != a)
      group[j] = 3;
    else
      group[j] = a;
  }
  int cnt[4] = {0};
  FOR(i, G)++ cnt[(int)group[i]];
  if (cnt[0] || (cnt[3] && cnt[3] != G))
    return QM_JOINT_SUPPORT;
  int df = G - (cnt[3] ? 1 : 2);
  AT(7) = h->n;
  AT(8) = G;
  AT(9) = q->k;
  AT(6) = h->n - p;
  int status = mix_fit(q, g, -1, w, f, &rc);
  AT(11) = rc;
  if (status)
    return status;
  AT(10) = p;
  df = (int)fmin(df, h->n - p);
  if (df < 4)
    return QM_JOINT_DF;
  double means[4][3] = {{0}};
  FOR(i, G) {
    int j = (int)group[i];
    double *b = jk + 3 * i;
    status = mix_fit(q, g, i, w, b, &rc);
    if (status)
      return status;
    FOR(l, 3) means[j][l] += b[l] / cnt[j];
  }
  double a = 0, b = 0, c = 0, t = 0;
  FOR(i, G) {
    int j = (int)group[i];
    double z = 1 - 1. / cnt[j];
    double u = jk[3 * i] - means[j][0], v = jk[3 * i + 1] - means[j][1],
           s = jk[3 * i + 2] - means[j][2];
    a += z * u * u;
    b += z * v * v;
    c += z * u * v;
    t += z * s * s;
  }
  AT(12) = f[0];
  AT(13) = f[1];
  AT(14) = f[2];
  AT(15) = a;
  AT(16) = b;
  AT(17) = c;
  AT(25) = f[2] - f[0] - f[1];
  double tol = 1e-25 * fmax(a + b, dot(f, f, 3));
  if (a > tol)
    AT(18) = tail(f[0] / sqrt(a), df);
  if (b > tol)
    AT(20) = tail(f[1] / sqrt(b), df);
  double det = a * b - c * c;
  if (det > 1e-12 * (a + b) * (a + b)) {
    AT(22) = (b * f[0] * f[0] + a * f[1] * f[1] - 2 * c * f[0] * f[1]) / det;
    /* Hotelling F = (df-1) W / (2 df). For numerator df 2 the F
       survival function reduces to (1 + W/df)^(-(df-1)/2). */
    AT(23) = exp(-.5 * (df - 1) * log1p(AT(22) / df));
  }
  if (!(t > tol))
    return QM_JOINT_COV;
  test(h, out, g, f[2], t, df);
  return 0;
}
int qm_composition_decompose_c(const qm_mix *q, qm_out *out) {
  if (!q || init(&q->h, out, sizeof *q, 26))
    return -1;
  const qm_plan *h = &q->h;
  if (!q->y || !q->arm || !h->na || q->k < 1 || q->k > 1024 || q->mode < 0 ||
      q->mode > 1 || (h->p && (!h->x || q->mode)))
    return -1;
  int p = 2 * q->k + h->p, t = threads(h);
  if ((size_t)p * h->n > 100000000)
    return -1;
  int invalid = !q->pi;
  FOR(i, h->n) {
    if (q->arm[i] != 0 && q->arm[i] != 1)
      return -1;
    if (q->pi) {
      double s = 0;
      FOR(j, q->k) {
        double b = q->pi[i * q->k + j];
        if (!isfinite(b) || b < 0)
          invalid = 1;
        s += b;
      }
      if (fabs(s - 1) > 1e-9)
        invalid = 1;
    }
  }
  Pool *ws = pools(t, (size_t)h->n * (q->mode ? 5 : p + 5) + 6 * p);
  Key *k = array(h->g, sizeof *k);
  if (!ws || !k) {
    release(ws);
    free(k);
    return -2;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(t)
#endif
  FOR(g, h->g) {
    AT(18) = AT(20) = AT(23) = 1;
    out->status[g] =
        invalid ? QM_JOINT_NONID : mix_row(q, out, g, ws[thread_index()]);
  }
  bh(h, out, k, 4);
  bh(h, out, k, 18);
  bh(h, out, k, 20);
  bh(h, out, k, 23);
  release(ws);
  free(k);
  return 0;
}
/* Standard normal quadrature nodes and weights. */
static const double node15[] = {-6.3639478888298395,  -5.1900935913047821,
                                -4.1962077112690155,  -3.2890824243987669,
                                -2.4324368270097581,  -1.6067100690287297,
                                -0.79912906832454811, 0,
                                0.79912906832454811,  1.6067100690287297,
                                2.4324368270097581,   3.2890824243987669,
                                4.1962077112690155,   5.1900935913047821,
                                6.3639478888298395};
static const double weight15[] = {
    8.5896498996332932e-10, 5.9754195979205823e-07, 5.642146405189015e-05,
    0.0015673575035499558,  0.017365774492137616,   0.089417795399844388,
    0.23246229360973231,    0.3182595182595182,     0.23246229360973231,
    0.089417795399844388,   0.017365774492137616,   0.0015673575035499558,
    5.642146405189015e-05,  5.9754195979205823e-07, 8.5896498996332932e-10};
static const double node21[] = {-7.8493828951138243,
                                -6.7514447187174635,
                                -5.8293820073044715,
                                -4.9949639447820235,
                                -4.2143439816884225,
                                -3.4698466904753760,
                                -2.7505929810523719,
                                -2.0491024682571632,
                                -1.3597658232112302,
                                -0.67804569244064439,
                                0.0,
                                0.67804569244064439,
                                1.3597658232112302,
                                2.0491024682571632,
                                2.7505929810523719,
                                3.4698466904753760,
                                4.2143439816884225,
                                4.9949639447820235,
                                5.8293820073044715,
                                6.7514447187174635,
                                7.8493828951138243};
static const double weight21[] = {
    2.0989912195656757e-14, 4.9753686041217122e-11, 1.4506612844930811e-08,
    1.2253548361482596e-06, 4.2192347425516882e-05, 0.00070804779548153628,
    0.0064396970514087803,  0.033952729786542887,   0.10839228562641952,
    0.21533371569505957,    0.27026018357287718,    0.21533371569505957,
    0.10839228562641952,    0.033952729786542887,   0.0064396970514087803,
    0.00070804779548153628, 4.2192347425516882e-05, 1.2253548361482596e-06,
    1.4506612844930811e-08, 4.9753686041217122e-11, 2.0989912195656757e-14};
static const double log_w15[] = {
    -20.87529295151139,  -14.330441330013045, -9.782660903562082,
    -6.458364196415658,  -4.053253993024127,  -2.414435562921691,
    -1.4590272451296604, -1.1448881338708288, -1.4590272451296604,
    -2.414435562921691,  -4.053253993024127,  -6.458364196415658,
    -9.782660903562082,  -14.330441330013045, -20.87529295151139};
static const double log_w21[] = {
    -31.494734444238073, -23.723936563787824, -18.048661233211757,
    -13.612280093749725, -10.07327169399407,  -7.252998958806817,
    -5.045273781679081,  -3.38278602212609,   -2.2219983583169354,
    -1.53556628819557,   -1.3083701411269708, -1.53556628819557,
    -2.2219983583169354, -3.38278602212609,   -5.045273781679081,
    -7.252998958806817,  -10.07327169399407,  -13.612280093749725,
    -18.048661233211757, -23.723936563787824, -31.494734444238073};
static const double node32[] = {
    -10.077422674229467,  -9.0643992107024065, -8.2197287653822464,
    -7.4607557541215197,  -6.7559308305407049, -6.0889643090769878,
    -5.4500332736234292,  -4.8326046132444889, -4.2320211099954097,
    -3.6447812498808334,  -3.0681351690131216, -2.4998404151873954,
    -1.9380049059257174,  -1.3809801992721442, -0.82728490377976516,
    -0.27554641923027584, 0.27554641923027584, 0.82728490377976516,
    1.3809801992721442,   1.9380049059257174,  2.4998404151873954,
    3.0681351690131216,   3.6447812498808334,  4.2320211099954097,
    4.8326046132444889,   5.4500332736234292,  6.0889643090769878,
    6.7559308305407049,   7.4607557541215197,  8.2197287653822464,
    9.0643992107024065,   10.077422674229467};
static const double log_w32[32] = {
    -51.542486277781236, -42.098834538525139, -34.931035553141605,
    -29.067319137780409, -24.120221853985079, -19.884928684595614,
    -16.236733846935671, -13.092988036673621, -10.395825038029116,
    -8.1032407831623878, -6.1840541355425955, -4.6148709160597461,
    -3.378169146762894, -2.4610556602727787, -1.8544501386470675,
    -1.552558790934808, -1.552558790934808, -1.8544501386470675,
    -2.4610556602727787, -3.378169146762894, -4.6148709160597461,
    -6.1840541355425955, -8.1032407831623878, -10.395825038029116,
    -13.092988036673621, -16.236733846935671, -19.884928684595614,
    -24.120221853985079, -29.067319137780409, -34.931035553141605,
    -42.098834538525139, -51.542486277781236};
/* 12-point Gauss-Legendre on each interval between -42, -12, -3, 0,
   3, 12 and 42. Include the logistic density in the log weights. */
static const double T_FUB[72] = {
    -41.723409513700787, -40.561758845557122, -38.548540112914573,
    -35.80976931429926, -32.5174724849727, -28.878501127672031,
    -25.121498872327969, -21.482527515027297, -18.19023068570074,
    -15.451459887085431, -13.438241154442878, -12.276590486299213,
    -11.917022854110236, -11.568527653667136, -10.964562033874371,
    -10.142930794289779, -9.1552417454918107, -8.0635503383016101,
    -6.9364496616983899, -5.8447582545081893, -4.8570692057102214,
    -4.0354379661256292, -3.4314723463328622, -3.0829771458897639,
    -2.9723409513700787, -2.8561758845557121, -2.6548540112914569,
    -2.3809769314299265, -2.0517472484972701, -1.6878501127672034,
    -1.3121498872327968, -0.94825275150272992, -0.61902306857007394,
    -0.34514598870854307, -0.14382411544428741, -0.027659048629921301,
    0.027659048629921135, 0.1438241154442878, 0.34514598870854296,
    0.61902306857007372, 0.94825275150272981, 1.3121498872327966,
    1.6878501127672032, 2.0517472484972701, 2.3809769314299261,
    2.6548540112914569, 2.8561758845557126, 2.9723409513700787,
    3.0829771458897635, 3.4314723463328636, 4.0354379661256292,
    4.8570692057102214, 5.8447582545081893, 6.9364496616983899,
    8.0635503383016101, 9.1552417454918107, 10.142930794289779,
    10.964562033874371, 11.568527653667138, 11.917022854110236,
    12.276590486299211, 13.438241154442878, 15.451459887085431,
    18.190230685700737, 21.4825275150273, 25.121498872327969,
    28.878501127672031, 32.5174724849727, 35.80976931429926,
    38.548540112914566, 40.561758845557122, 41.723409513700787};
static const double LOG_W_FUB[72] = {
    -42.069243369741848, -40.089202296579685, -37.672581941956928,
    -34.695443990884243, -31.264027449687703, -27.560162937955809,
    -23.80316068263577, -20.229082480678308, -17.075905387469057,
    -14.575502105662517, -12.965687522057568, -12.622433661429696,
    -13.46684286601473, -12.299962827233298, -11.292611275318224,
    -10.232656980246514, -9.1059808323330778, -7.9498144681220504,
    -6.8240267594748447, -5.8010677274446119, -4.9622030393572976,
    -4.3984995970944025, -4.2265433685602982, -4.722391374393248,
    -5.7205929638306241, -4.7979973412989549, -4.2173759080564883,
    -3.7461011463994325, -3.3426839612564399, -3.0114418799223004,
    -2.773234323206573, -2.6522807992022779, -2.6688599682785799,
    -2.8425560626424642, -3.2214897981859911, -4.0349045598016264,
    -4.0349045598016264, -3.2214897981859916, -2.8425560626424642,
    -2.6688599682785799, -2.6522807992022774, -2.773234323206573,
    -3.0114418799223004, -3.3426839612564399, -3.746101146399432,
    -4.2173759080564883, -4.7979973412989549, -5.7205929638306241,
    -4.7223913743932471, -4.2265433685602991, -4.3984995970944025,
    -4.9622030393572976, -5.8010677274446119, -6.8240267594748447,
    -7.9498144681220504, -9.1059808323330778, -10.232656980246514,
    -11.292611275318224, -12.299962827233299, -13.46684286601473,
    -12.622433661429694, -12.965687522057568, -14.575502105662517,
    -17.075905387469053, -20.229082480678311, -23.80316068263577,
    -27.560162937955809, -31.264027449687703, -34.695443990884243,
    -37.672581941956921, -40.089202296579685, -42.069243369741848};
typedef struct {
  double s, scale, coef[24][16];
  unsigned ready;
} LossCache;
typedef struct {
  double *z;
  double log_norm[2];
  int active;
} T7Rule;
typedef struct {
  T7Rule *rules;
  int free_dim;
  LossCache *cache;
  double residual_sd;
  const qm_pair *q;
  int p, n, nd, np, m, k, quad_order;
  double icc, steep;
  const double *r, *y;
  const uint8_t *state;
  const double *loss, *norm;
  Pool pool;
} Joint;
static double logistic(double a) {
  double b = exp(-fabs(a));
  return a >= 0 ? 1 / (1 + b) : b / (1 + b);
}
static double mills_delta(double a) {
  double delta = 0;
  for (int j = 32; j > 0; --j)
    delta = j / (a + delta);
  return delta;
}

/* Return -log Phi(z). Keep the small part of the inverse Mills ratio
   separate for the second derivative in the far left tail. */
static double normal_loss(double z, double *g, double *h) {
  double t, delta, value;
  if (z < -10) {
    delta = mills_delta(-z);
    t = delta - z;
    value = .5 * z * z + .91893853320467274 + log(t);
  } else {
    double p = .5 * erfc(-z * .70710678118654752);
    value = -log(p);
    if (!g && !h)
      return value;
    t = exp(-.5 * z * z - .91893853320467274) / p;
    delta = t + z;
  }
  if (g)
    *g = t;
  if (h)
    *h = t * delta;
  return value;
}

/* Sum exp(lw) in log space. For a mixture of losses the curvature is
   the mean component curvature minus the variance of component scores. */
static double marginal_loss(double *lw, double *score, double *curv, int n,
                            double *g, double *h) {
  double peak = lw[0], sum = 0, d = 0, e = 0;
  FOR(k, n) if (lw[k] > peak) peak = lw[k];
  FOR(k, n) {
    double w = exp(lw[k] - peak);
    sum += w;
    if (g || h) {
      d += w * score[k];
      e += w * (curv[k] - SQ(score[k]));
    }
  }
  d /= sum;
  if (g)
    *g = d;
  if (h)
    *h = e / sum + d * d;
  return -(peak + log(sum));
}

/* Pure logistic-normal loss and derivatives with respect to u. */
static double logistic_loss(double u, double s, double *g, double *h) {
  if (s < .77) {
    int m = s < .55 ? 15 : 21;
    const double *x = m == 15 ? node15 : node21;
    const double *w = m == 15 ? weight15 : weight21;
    double p = 0, d = 0, e = 0;
    FOR(j, m) {
      double t = logistic(-u - s * x[j]);
      p += w[j] * t;
      if (g || h) {
        double r = w[j] * t * (1 - t);
        d += r;
        e += r * (2 * t - 1);
      }
    }
    if (p > 1e-290) {
      if (g)
        *g = d / p;
      if (h)
        *h = e / p + SQ(d / p);
      return -log(p);
    }
  }
  double lw[74], score[74], curv[74];
  if (s < 2) {
    double z = -s * logistic(u - .5 * s * s);
    FOR(it, 5) {
      double p = logistic(u + s * z);
      z -= (z + s * p) / (1 + s * s * p * (1 - p));
    }
    /* Narrow the proposal near the steep transition. Unit-width GH32
       already loses seven digits at s=2, even after mode centring. */
    double scale = s < 1.1 ? 1 : .65;
    FOR(k, 32) {
      double x = node32[k], v = z + scale * x, a = u + s * v;
      double r = exp(-fabs(a));
      lw[k] = log_w32[k] + .5 * (x * x - v * v) - fmax(a, 0) - log1p(r);
      if (g || h) {
        score[k] = (a >= 0 ? 1 : r) / (1 + r);
        curv[k] = r / SQ(1 + r);
      }
    }
    return marginal_loss(lw, score, curv, 32, g, h) - log(scale);
  }
  /* Swap the integrals to smooth a steep logistic step. Beyond t=42
     the density is exp(-t) to working precision. Integrate that tail
     analytically after completing the square in the Gaussian. */
  FOR(k, 72) {
    double z = (T_FUB[k] - u) / s;
    lw[k] = LOG_W_FUB[k] - normal_loss(z, g || h ? score + k : NULL,
                                      g || h ? curv + k : NULL);
  }
  int count = 72;
  if (u > 30 && s > 8) {
    /* At the tilted argument u <= s^2/2, z+s >= sqrt(84). Use the
       Mills ratio to avoid subtracting two terms of order s^2. */
    double z = (42 - u) / s, delta = mills_delta(z + s);
    lw[72] = -42 - normal_loss(z, score + 72, curv + 72);
    lw[73] = -42 - .5 * z * z - .91893853320467274 - log(z + s + delta);
    score[73] = -z - delta;
    curv[73] = (z + s + delta) * delta;
    count += 2;
  }
  /* log(sum(exp(LOG_W_FUB))) corrects the fixed logistic mass error. */
  double loss = marginal_loss(lw, score, curv, count, g, h) + 8.038014698283e-13;
  if (g)
    *g /= s;
  if (h)
    *h /= s * s;
  return loss;
}

/* Nested rules evaluate the same residual scale thousands of times.
   Interpolate the smooth pure loss on short intervals at Chebyshev
   points. Store coefficients per fit, never across workers or scales. */
static double cached_loss(LossCache *cache, double u, double s, double *g, double *h) {
  static const double x[16] = {
      .9951847266721969, .9569403357322088, .8819212643483550, .7730104533627370,
      .6343932841636455, .4713967368259978, .2902846772544623, .0980171403295606,
      -.0980171403295606, -.2902846772544623, -.4713967368259978, -.6343932841636455,
      -.7730104533627370, -.8819212643483550, -.9569403357322088, -.9951847266721969};
  if (s != cache->s) {
    cache->s = s;
    cache->scale = 1 / sqrt(1 + s * s);
    cache->ready = 0;
  }
  double z = u * cache->scale;
  if (!(z >= -16 && z < 8))
    return logistic_loss(u, s, g, h);
  int k = (int)floor(z) + 16;
  double mid = k - 15.5, *a = cache->coef[k];
  if (!(cache->ready & (1u << k))) {
    /* Newton divided differences, then convert once to power basis. */
    FOR(i, 16) a[i] = logistic_loss((mid + .5 * x[i]) / cache->scale, s, NULL, NULL);
    for (int i = 1; i < 16; i++)
      for (int j = 15; j >= i; --j)
        a[j] = (a[j] - a[j - 1]) / (x[j] - x[j - i]);
    for (int i = 14; i >= 0; --i)
      for (int j = i; j < 15; j++)
        a[j] -= x[i] * a[j + 1];
    cache->ready |= 1u << k;
  }
  double t = 2 * (z - mid), f = a[15];
  if (!g && !h) {
    for (int i = 14; i >= 0; --i)
      f = f * t + a[i];
    return f;
  }
  double d = 0, e = 0;
  for (int i = 14; i >= 0; --i) {
    e = e * t + 2 * d;
    d = d * t + f;
    f = f * t + a[i];
  }
  if (g)
    *g = 2 * cache->scale * d;
  if (h)
    *h = 4 * SQ(cache->scale) * e;
  return f;
}

static double nondetect_impl(const qm_pair *q, int i, double mu, double sd,
                             LossCache *cache, double *g, double *h) {
  int n = q->h.n;
  double d = 0, e = 0;
  if (q->missing == 1) {
    double loss = normal_loss((q->limit[i] - mu) / sd, g ? &d : NULL, h ? &e : NULL);
    if (g)
      *g = d / sd;
    if (h)
      *h = e / (sd * sd);
    return loss;
  }
  double b = q->dpc[n + i], pi = q->dpc[2 * n + i];
  double u = q->dpc[i] + b * mu, s = b * sd;
  /* Exact exponential tilt: J(u,s) = exp(s^2/2-u) J(s^2-u,s).
     A gap of 38 alone does not bound the remainder for large s.
     For v<0, 1-J(v,s) <= exp(t*v + (t*s)^2/2), 0<t<=1. */
  int flip = u > .5 * s * s;
  double v = flip ? s * s - u : u;
  double loss = 0;
  int negligible = v < -38 && (v > -s * s ? -v / s >= 9 : v + .5 * s * s <= -38);
  if (!negligible)
    loss = cache ? cached_loss(cache, v, s, g || h ? &d : NULL, h ? &e : NULL)
                 : logistic_loss(v, s, g || h ? &d : NULL, h ? &e : NULL);
  if (flip) {
    loss += u - .5 * s * s;
    d = 1 - d;
  }
  if (pi < 1 - 1e-15) {
    double l0 = log1p(-pi), l1 = log(pi) - loss;
    loss = -(fmax(l0, l1) + log1p(exp(-fabs(l0 - l1))));
    double posterior = exp(l1 + loss);
    e = posterior * (e - (1 - posterior) * d * d);
    d *= posterior;
  }
  if (g)
    *g = b * d;
  if (h)
    *h = b * (b * e);
  return loss;
}
static double nondetect(const qm_pair *q, int i, double mu, double sd,
                        double *g, double *h) {
  return nondetect_impl(q, i, mu, sd, NULL, g, h);
}
/* Each active reporter has at most two loadings after conditioning on
   RNA. A negative index denotes a missing loading. Loss Bernoulli terms
   use i >= n, one term per plex (including retained plexes). */
typedef struct Term {
  struct Term *next;
  double mu, sd, da, db;
  int a, b, i;
} Term;

typedef struct {
  const Joint *j;
  Term *terms;
  int m, donors;
  const double *nodes, *logw;
  int order;
} Component;

static double term_value(const Joint *j, const Term *t, double mu, double *g,
                         double *h) {
  int i = t->i;
  if (i >= j->n) {
    double lost = j->loss[i - j->n] == 2;
    if (g) {
      double p = logistic(mu);
      *g = p - lost;
      *h = p * (1 - p);
    }
    return fmax(mu, 0) + log1p(exp(-fabs(mu))) - lost * mu;
  }
  if (j->state && j->state[i])
    return nondetect_impl(j->q, i, mu, t->sd,
                          t->sd == j->residual_sd ? j->cache : NULL, g, h);
  double r = mu - j->y[i], precision = 1 / SQ(t->sd);
  if (g) {
    *h = precision;
    *g = r * precision;
  }
  return log(t->sd) + .5 * r * (r * precision);
}

static double predictor(const Term *t, const double *u) {
  return t->mu + (t->a < 0 ? 0 : t->da * u[t->a]) +
         (t->b < 0 ? 0 : t->db * u[t->b]);
}

static double objective(const Component *c, const double *u, double *grad,
                        double *H, int safe) {
  int m = c->m;
  double val = .5 * dot(u, u, m);
  if (H) {
    memset(H, 0, m * m * sizeof(double));
    FOR(i, m) {
      H[i * m + i] = 1;
      grad[i] = u[i];
    }
  }
  for (Term *t = c->terms; t; t = t->next) {
    double g = 0, z = 0;
    val += term_value(c->j, t, predictor(t, u), H ? &g : NULL, H ? &z : NULL);
    if (!H)
      continue;
    if (safe)
      z = fmax(z, 0);
    int a = t->a, b = t->b;
    if (a >= 0) {
      grad[a] += g * t->da;
      H[a * m + a] += z * SQ(t->da);
    }
    if (b >= 0) {
      grad[b] += g * t->db;
      H[b * m + b] += z * SQ(t->db);
      if (a >= 0)
        H[b * m + a] += z * t->da * t->db;
    }
  }
  return val;
}

static double find_mode(const Component *c, double *u, double *L, double *ld,
                        Pool w) {
  int m = c->m;
  double *g = take(&w, m), *trial = take(&w, m);
  FOR(it, 100) {
    double val = objective(c, u, g, L, 1);
    if (!isfinite(val))
      break;
    if (dot(g, g, m) < 1e-16 * (1 + m)) {
      objective(c, u, g, L, 0);
      *ld = chol(L, m);
      if (!isfinite(*ld)) {
        objective(c, u, g, L, 1);
        *ld = chol(L, m);
      }
      return val;
    }
    if (!isfinite(chol(L, m)))
      break;
    memcpy(trial, g, m * sizeof(double));
    solve(L, m, g);
    double descent = dot(trial, g, m);
    for (double step = 1;; step *= .5) {
      FOR(i, m) trial[i] = u[i] - step * g[i];
      if (objective(c, trial, NULL, NULL, 0) <=
          val - 1e-4 * step * descent + 16 * DBL_EPSILON * (1 + fabs(val)))
        break;
      if (step < 1e-12)
        return INFINITY;
    }
    memcpy(u, trial, m * sizeof(double));
  }
  return INFINITY;
}

static double log_sum(const double *a, int n) {
  double peak = -INFINITY, sum = 0;
  FOR(i, n) peak = fmax(peak, a[i]);
  if (!isfinite(peak))
    return peak;
  FOR(i, n) sum += exp(a[i] - peak);
  return peak + log(sum);
}

/* Joe-Kuo new-joe-kuo-6.21201, dimensions 2..32. Each row contains
   the binary polynomial followed by the initial odd numerators. */
static void sobol_directions(int d, uint32_t *v) {
  static const uint8_t data[31][8] = {{3, 1},
                                      {7, 1, 3},
                                      {11, 1, 3, 1},
                                      {13, 1, 1, 1},
                                      {19, 1, 1, 3, 3},
                                      {25, 1, 3, 5, 13},
                                      {37, 1, 1, 5, 5, 17},
                                      {41, 1, 1, 5, 5, 5},
                                      {47, 1, 1, 7, 11, 19},
                                      {55, 1, 1, 5, 1, 1},
                                      {59, 1, 1, 1, 3, 11},
                                      {61, 1, 3, 5, 5, 31},
                                      {67, 1, 3, 3, 9, 7, 49},
                                      {91, 1, 1, 1, 15, 21, 21},
                                      {97, 1, 3, 1, 13, 27, 49},
                                      {103, 1, 1, 1, 15, 7, 5},
                                      {109, 1, 3, 1, 15, 13, 25},
                                      {115, 1, 1, 5, 5, 19, 61},
                                      {131, 1, 3, 7, 11, 23, 15, 103},
                                      {137, 1, 3, 7, 13, 13, 15, 69},
                                      {143, 1, 1, 3, 13, 7, 35, 63},
                                      {145, 1, 3, 5, 9, 1, 25, 53},
                                      {157, 1, 3, 1, 13, 9, 35, 107},
                                      {167, 1, 3, 1, 5, 27, 61, 31},
                                      {171, 1, 1, 5, 11, 19, 41, 61},
                                      {185, 1, 3, 5, 3, 3, 13, 69},
                                      {191, 1, 1, 7, 13, 1, 19, 1},
                                      {193, 1, 3, 7, 5, 13, 19, 59},
                                      {203, 1, 1, 3, 9, 25, 29, 41},
                                      {211, 1, 3, 5, 13, 23, 1, 55},
                                      {213, 1, 3, 7, 3, 13, 59, 17}};
  if (!d) {
    FOR(i, 10) v[i] = UINT32_C(1) << (31 - i);
    return;
  }
  unsigned poly = data[d - 1][0];
  int deg = 0;
  while (poly >> (deg + 1))
    ++deg;
  FOR(i, deg) v[i] = (uint32_t)data[d - 1][i + 1] << (31 - i);
  for (int i = deg; i < 10; ++i) {
    v[i] = v[i - deg] >> deg;
    FOR(j, deg) if ((poly >> j) & 1u) v[i] ^= v[i - deg + j];
  }
}

static uint32_t reverse_bits(uint32_t x) {
  x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
  x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
  x = ((x & 0x0f0f0f0fu) << 4) | ((x >> 4) & 0x0f0f0f0fu);
  x = ((x & 0x00ff00ffu) << 8) | ((x >> 8) & 0x00ff00ffu);
  return (x << 16) | (x >> 16);
}

/* Laine-Karras nested uniform scramble, then use open bin midpoints. */
static double scramble(uint32_t x, uint32_t seed) {
  x = reverse_bits(x);
  x += seed;
  x ^= x * 0x6c50b47cu;
  x ^= x * 0xb82f1e52u;
  x ^= x * 0xc7afe638u;
  x ^= x * 0x8d22f6e6u;
  return (reverse_bits(x) + .5) * 0x1p-32;
}

static int next_prime(int p) {
  for (;;) {
    ++p;
    int j = 2;
    while (j * j <= p && p % j)
      ++j;
    if (j * j > p)
      return p;
  }
}
static int faure(int b, int x) {
  if (b <= 2)
    return x;
  int h = b / 2;
  if (!(b % 2))
    return 2 * faure(h, x % h) + x / h;
  if (x == h)
    return h;
  int y = faure(b - 1, x - (x > h));
  return y + (y >= h);
}
static uint32_t halton(int r, int base) {
  double u = 0, f = 1.;
  while (r) {
    f /= base;
    u += f * faure(base, r % base);
    r /= base;
  }
  return (uint32_t)(u * 0x1p32);
}

/* Acklam initializer (same coefficients as quickmaffs_core.cpp).
   Refine the smaller tail to avoid subtracting probabilities near 1. */
static double normal_node(double u) {
  double p = fmin(u, 1 - u);
  static const double a1 = -3.969683028665376e+01;
  static const double a2 = 2.209460984245205e+02;
  static const double a3 = -2.759285104469687e+02;
  static const double a4 = 1.383577518672690e+02;
  static const double a5 = -3.066479806614716e+01;
  static const double a6 = 2.506628277459239e+00;

  static const double b1 = -5.447609879822406e+01;
  static const double b2 = 1.615858368580409e+02;
  static const double b3 = -1.556989798598866e+02;
  static const double b4 = 6.680131188771972e+01;
  static const double b5 = -1.328068155288572e+01;

  static const double c1 = -7.784894002430293e-03;
  static const double c2 = -3.223964580411365e-01;
  static const double c3 = -2.400758277161838e+00;
  static const double c4 = -2.549732539343734e+00;
  static const double c5 = 4.374664141464968e+00;
  static const double c6 = 2.938163982698783e+00;

  static const double d1 = 7.784695709041462e-03;
  static const double d2 = 3.224671290700398e-01;
  static const double d3 = 2.445134137142996e+00;
  static const double d4 = 3.754408661907416e+00;

  double z;
  if (p < 0.02425) {
    const double q = sqrt(-2.0 * log(p));
    z = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
        ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  } else {
    const double q = p - 0.5;
    const double r = q * q;
    z = -(((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
        (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
  }
  FOR(i, 2)
  z += (.5 * erfc(z / sqrt(2.)) - p) * 2.5066282746310005 * exp(.5 * z * z);
  return u < .5 ? -z : z;
}

/* Gamma(7/2,1) survival by three half-integer recurrences. */
static double gamma_scale7(double u) {
  double lo = 0, hi = 48;
  FOR(i, 60) {
    double x = .5 * (lo + hi), r = sqrt(x);
    double tail = erfc(r) + 1.1283791670955126 * r * exp(-x) *
                                (1 + x * (2. / 3 + x * 4. / 15));
    if (tail > 1 - u)
      lo = x;
    else
      hi = x;
  }
  return sqrt(7 / (lo + hi));
}

/* Both budgets share a prefix. Store just the positive member of each
   antithetic pair, plus its common log proposal factor. */
static void prepare_t7(T7Rule *rule, int m, Pool *pool) {
  double *z = rule->z = take(pool, 1024 * (m + 1));
  int base = 1;
  FOR(d, m + 1) {
    uint32_t v[10], x = 0, seed = 0x9e3779b9u * (d + 1);
    if (m < 32)
      sobol_directions(d, v);
    else
      base = next_prime(base);
    FOR(r, 1024) {
      if (m >= 32)
        x = halton(r, base);
      else if (r) {
        int bit = 0;
        while (!((r >> bit) & 1))
          ++bit;
        x ^= v[bit];
      }
      double u = scramble(x, seed);
      z[r * (m + 1) + d] = d < m ? normal_node(u) : gamma_scale7(u);
    }
  }
  double logw[2048];
  FOR(r, 1024) {
    double *v = z + r * (m + 1);
    FOR(i, m) v[i] *= v[m];
    double norm = dot(v, v, m);
    v[m] = .5 * (7 + m) * log1p(norm / 7);
    logw[2 * r] = logw[2 * r + 1] = v[m] - .5 * norm;
  }
  rule->log_norm[0] = log_sum(logw, 512);
  rule->log_norm[1] = log_sum(logw, 2048);
}

static void whiten(double *v, const double *L, int m) {
  for (int i = m - 1; i >= 0; --i) {
    for (int k = i + 1; k < m; ++k)
      v[i] -= L[k * m + i] * v[k];
    v[i] /= L[i * m + i];
  }
}

static double t7_correction(const Component *c, const double *u, double f,
                            const double *L, Pool w) {
  int m = c->m, high = c->order == 21, K = high ? 2048 : 512;
  const T7Rule *rule = c->j->rules + m;
  double *v = take(&w, m), *trial = take(&w, m), logw[2048];
  FOR(r, K / 2) {
    const double *z = rule->z + r * (m + 1);
    memcpy(v, z, m * sizeof(double));
    whiten(v, L, m);
    FOR(sign, 2) {
      FOR(i, m) trial[i] = u[i] + (sign ? -v[i] : v[i]);
      logw[2 * r + sign] = z[m] - (objective(c, trial, NULL, NULL, 0) - f);
    }
  }
  return log_sum(logw, K) - rule->log_norm[high];
}

static double correction(const Component *c, const double *u, double f,
                         const double *v, const double *w, double *trial) {
  int n = 0;
  double terms[21 * 21];
  FOR(i, c->order) FOR(k, w ? c->order : 1) {
    double x = c->nodes[i], y = w ? c->nodes[k] : 0;
    FOR(l, c->m) trial[l] = u[l] + x * v[l] + (w ? y * w[l] : 0);
    terms[n++] = c->logw[i] + (w ? c->logw[k] : 0) + .5 * (x * x + y * y) -
                 (objective(c, trial, NULL, NULL, 0) - f);
  }
  return log_sum(terms, n);
}

/* With one plex, each repeated donor has a separate scalar integral
   conditional on w. The last list contains singleton and loss terms. */
static double conditional(const Component *c, Term *head, double w, double v,
                          double *grad, double *H, int safe) {
  double val = .5 * v * v;
  if (grad) {
    *grad = v;
    *H = 1;
  }
  for (Term *t = head; t; t = t->next) {
    double g = 0, z = 0;
    val += term_value(c->j, t, t->mu + t->db * w + t->da * v,
                      grad ? &g : NULL, grad ? &z : NULL);
    if (grad) {
      *grad += t->da * g;
      *H += SQ(t->da) * (safe ? fmax(z, 0) : z);
    }
  }
  return val;
}

/* Conditional on the plex, observed reporters give a Gaussian posterior
   for the donor. With one non-detection, convolve its residual noise with
   that posterior once instead of nesting a second quadrature rule. */
static int single_dpc(const Joint *j, const Term *head, double w, double *value) {
  if (j->q->missing != 2 || !j->state)
    return 0;
  const Term *missing = NULL;
  double g = 0, h = 1;
  for (const Term *t = head; t; t = t->next) {
    if (j->state[t->i]) {
      if (missing)
        return 0;
      missing = t;
    } else {
      double r = (t->mu + t->db * w - j->y[t->i]) / t->sd;
      g += r * (t->da / t->sd);
      h += SQ(t->da / t->sd);
    }
  }
  if (!missing)
    return 0;
  double v = -g / h;
  *value += .5 * (log(h) + v * v);
  for (const Term *t = head; t; t = t->next)
    if (t != missing)
      *value += term_value(j, t, t->mu + t->db * w + t->da * v, NULL, NULL);
  double mu = missing->mu + missing->db * w + missing->da * v;
  double sd = hypot(missing->sd, missing->da / sqrt(h));
  *value += nondetect(j->q, missing->i, mu, sd, NULL, NULL);
  return 1;
}

static double outer_value(const Component *c, Term **list, const double *u,
                          double w) {
  double g, h, terms[21];
  double val = .5 * w * w + conditional(c, list[c->donors], w, 0, NULL, NULL, 0);
  FOR(a, c->donors) {
    if (single_dpc(c->j, list[a], w, &val))
      continue;
    double v = u[a];
    /* Two modified Newton updates re-centre the inner rule. */
    FOR(it, 2) {
      double f = conditional(c, list[a], w, v, &g, &h, 1), step = g / h;
      if (!isfinite(f))
        return INFINITY;
      if (fabs(g) <= 1e-9 * sqrt(h))
        break;
      FOR(bt, 32) {
        if (conditional(c, list[a], w, v - step, NULL, NULL, 0) <=
            f + 16 * DBL_EPSILON * (1 + fabs(f))) {
          v -= step;
          break;
        }
        step *= .5;
      }
    }
    conditional(c, list[a], w, v, &g, &h, 0);
    if (!(h > 0))
      conditional(c, list[a], w, v, &g, &h, 1);
    double scale = 1 / sqrt(h);
    FOR(i, c->order) {
      double z = c->nodes[i];
      terms[i] = c->logw[i] + .5 * z * z -
                 conditional(c, list[a], w, v + scale * z, NULL, NULL, 0);
    }
    val -= log(scale) + log_sum(terms, c->order);
  }
  return val;
}

static double nested(const Component *c, const double *u, double scale,
                     Pool w) {
  Term **list = (Term **)take(&w, c->m);
  for (Term *t = c->terms, *next; t; t = next) {
    next = t->next;
    int a = t->a >= 0 ? t->a : c->donors;
    t->next = list[a];
    list[a] = t;
  }
  /* Differentiate the marginal, including the donor normalisations.
     Start at the joint mode with the Schur-complement scale. */
  double centre = u[c->donors], terms[21];
  FOR(it, 10) {
    double d = 1e-3 * scale;
    double f = outer_value(c, list, u, centre);
    double l = outer_value(c, list, u, centre - d) - f;
    double r = outer_value(c, list, u, centre + d) - f;
    double H = (l + r) / (d * d);
    if (!(H > 0) || !isfinite(H))
      break;
    scale = 1 / sqrt(H);
    double step = (r - l) / (2 * d * H);
    if (!isfinite(step) || fabs(step) < 1e-7 * scale)
      break;
    while (fabs(step) > 1e-8 * scale &&
           outer_value(c, list, u, centre - step) >
               f + 16 * DBL_EPSILON * (1 + fabs(f)))
      step *= .5;
    centre -= step;
  }
  FOR(i, c->order) {
    double z = c->nodes[i];
    terms[i] =
        c->logw[i] + .5 * z * z - outer_value(c, list, u, centre + scale * z);
  }
  return -log(scale) - log_sum(terms, c->order);
}

static double integrate(Component *c, Pool w, double *probe) {
  int m = c->m;
  double *u = take(&w, m), *L = take(&w, m * m), ld = 0;
  double f = find_mode(c, u, L, &ld, w);
  if (!isfinite(f + ld))
    return INFINITY;
  double result = f + .5 * ld;
  if (!probe && !c->order)
    return result;
  if (!probe && m > 2 && c->donors == m - 1)
    return nested(c, u, 1 / L[m * m - 1], w);
  if (m > 2 && c->donors != m - 1) {
    /* Gaussian directions integrate exactly. Orthonormalise the L^-1-whitened
       non-Gaussian loading vectors; if their span has rank <= 2, use exact
       1-D or 2-D tensor AGHQ instead of Monte Carlo QMC-SNIS. */
    double *basis = take(&w, 2 * m), *cand = take(&w, m);
    int rank = 0;
    for (const Term *t = c->terms; t; t = t->next) {
      int loss = t->i >= c->j->n;
      if (loss ? c->j->q->summary[c->j->np + t->i - c->j->n] == 0
               : !c->j->state || c->j->state[t->i] != 1)
        continue;
      FOR(i, m) {
        double a = (i == t->a ? t->da : 0) + (i == t->b ? t->db : 0);
        cand[i] = (a - dot(L + i * m, cand, i)) / L[i * m + i];
      }
      double orig = sqrt(dot(cand, cand, m));
      if (!(orig > 0))
        continue;
      FOR(r, rank) {
        double *br = basis + r * m;
        double proj = dot(cand, br, m);
        FOR(i, m) cand[i] -= proj * br[i];
      }
      double rem = sqrt(dot(cand, cand, m));
      if (rem > 1e-12 * orig) {
        if (rank == 2) {
          rank = 3;
          break;
        }
        double *dst = basis + rank * m;
        FOR(i, m) dst[i] = cand[i] / rem;
        ++rank;
      }
    }
    if (!rank)
      return result;
    if (rank >= 3) {
      if (!probe)
        return result - t7_correction(c, u, f, L, w);
      c->j->rules[m].active = 1;
      return result; /* The crossed rule always starts at order >= 15. */
    }
    double *trial = take(&w, m);
    FOR(r, rank) {
      double *v = basis + r * m;
      whiten(v, L, m);
      if (probe) {
        double delta[4];
        FOR(k, 4) {
          double z = (1 + k / 2) * (k % 2 ? 1 : -1);
          FOR(l, m) trial[l] = u[l] + z * v[l];
          delta[k] = .5 * z * z - (objective(c, trial, NULL, NULL, 0) - f);
        }
        *probe = fmax(*probe, fmax(fmax(fabs(delta[0]), fabs(delta[1])),
                                   .25 * fabs(delta[2] + delta[3])));
      }
    }
    if (probe)
      return result;
    return result - correction(c, u, f, basis, rank > 1 ? basis + m : NULL, trial);
  }
  double *E = take(&w, m * m), *trial = take(&w, m);
  FOR(i, m) E[i * m + i] = 1;
  FOR(r, m) {
    double *v = E + r * m;
    whiten(v, L, m);
    if (probe) {
      double delta[4];
      FOR(k, 4) {
        double z = (1 + k / 2) * (k % 2 ? 1 : -1);
        FOR(l, m) trial[l] = u[l] + z * v[l];
        delta[k] = .5 * z * z - (objective(c, trial, NULL, NULL, 0) - f);
      }
      *probe = fmax(*probe, fmax(fmax(fabs(delta[0]), fabs(delta[1])),
                                 .25 * fabs(delta[2] + delta[3])));
    }
  }
  if (probe)
    return result;
  result -= correction(c, u, f, E, m > 1 ? E + m : NULL, trial);
  return result;
}

static int root(int *parent, int i) {
  while (parent[i] != i) {
    parent[i] = parent[parent[i]];
    i = parent[i];
  }
  return i;
}

/* Condition on every RNA measurement, including specimens with a
   structural protein absence. Build components only from active terms. */
static double joint_eval(Joint *j, const double *x, int order, double *probe) {
  const qm_pair *q = j->q;
  const qm_plan *h = &q->h;
  int p = j->p, n = j->n, m = j->m;
  const double *s = x + 2 * p;
  double sr = exp(s[0]), slope = s[1] / sr, sp = exp(s[2]);
  j->residual_sd = sp;
  double ar = j->nd ? exp(s[3]) : 0, c1 = j->nd ? s[4] - slope * ar : 0,
         at = j->nd ? exp(s[5]) : 0, bp = j->np ? exp(x[j->k - 1]) : 0;
  if (!(sr > 0 && sp > 0 &&
        isfinite(sr + sp + ar + at + bp + fabs(c1) + fabs(slope))))
    return INFINITY;
  Pool w = j->pool;
  double *res = take(&w, n), *count = take(&w, j->nd),
         *active = take(&w, j->nd), *mean = take(&w, j->nd),
         *sd = take(&w, j->nd);
  double val = n * s[0], max_sd = 0, steep = 0;
  FOR(i, n) {
    res[i] = j->r[i] - dot(h->x + i * p, x, p);
    if (j->nd) {
      int a = h->a[i];
      count[a]++;
      mean[a] += res[i];
      active[a] += !j->state || j->state[i] <= 1;
    }
  }
  FOR(a, j->nd) {
    double den = 1 + count[a] * SQ((ar / sr));
    mean[a] *= (ar / sr) / (den * sr);
    sd[a] = hypot(c1 / sqrt(den), at);
    max_sd = fmax(max_sd, sd[a]);
    val += .5 * (log(den) + SQ(mean[a]));
  }
  /* Sum squared conditional residuals plus the posterior mean penalty
     above to avoid cancellation in the rank-one RNA quadratic form. */
  int *parent = (int *)take(&w, m), *index = (int *)take(&w, m);
  Component *groups = (Component *)take(&w, m * ((sizeof(Component) + 7) / 8));
  Term *rows = (Term *)take(&w, (n + j->np) * ((sizeof(Term) + 7) / 8));
  FOR(i, m) parent[i] = i;
  int used = 0;
  FOR(i, n) {
    int a = j->nd ? h->a[i] : -1, b = j->np ? j->nd + h->b[i] : -1;
    double centre = a < 0 ? 0 : mean[a];
    val += .5 * SQ(((res[i] - ar * centre) / sr));
    int state = j->state ? j->state[i] : 0;
    if (state > 1)
      continue;
    if (b >= 0)
      index[b] = 1; /* Reuse the component index until groups are numbered. */
    double mu = dot(h->x + i * p, x + p, p) + slope * res[i] + c1 * centre;
    double noise = sp;
    if (a >= 0 && active[a] == 1) {
      noise = hypot(sp, sd[a]);
      a = -1;
    }
    if (q->missing == 2) {
      steep = fmax(steep, q->dpc[n + i] * noise);
      if (!state) {
        double z = q->dpc[i] + q->dpc[n + i] * j->y[i];
        val += fmax(-z, 0) + log1p(exp(-fabs(z))) - log(q->dpc[2 * n + i]);
      }
    }
    Term t = {NULL, mu, noise, a < 0 ? 0 : sd[a], bp, a, b, i};
    if (a < 0 && b < 0) {
      val += term_value(j, &t, mu, NULL, NULL);
      continue;
    }
    if (a >= 0 && b >= 0)
      parent[root(parent, b)] = root(parent, a);
    rows[used++] = t;
  }
  if (q->summary) {
    FOR(l, j->np) {
      /* Without active reporters, loss and retention both integrate to
         one half at zero intercept by Gaussian symmetry. */
      if (!index[j->nd + l] && q->summary[l] == 0) {
        val += log(2.);
        continue;
      }
      rows[used++] =
          (Term){NULL, q->summary[l], 0,    0, q->summary[j->np + l] * bp,
                 -1,   j->nd + l,     n + l};
    }
  }
  if (probe) {
    double v = SQ(max_sd) + SQ(bp);
    j->icc = v / (v + SQ(sp));
    j->steep = steep;
  }
  /* Label permutations must not change the Cholesky axes in a tied
     eigenspace. Number donors, then plexes, by first active specimen. */
  FOR(i, m) index[i] = -1;
  FOR(pass, 2) FOR(i, used) {
    int id = pass ? rows[i].b : rows[i].a;
    if (id < 0 || index[id] >= 0)
      continue;
    Component *c = groups + root(parent, id);
    index[id] = c->m++;
    c->donors += !pass;
  }
  FOR(i, used) {
    Term *t = rows + i;
    Component *c = groups + root(parent, t->a < 0 ? t->b : t->a);
    if (t->a >= 0)
      t->a = index[t->a];
    if (t->b >= 0)
      t->b = index[t->b];
    t->next = c->terms;
    c->terms = t;
  }
  FOR(i, m) if (groups[i].terms) {
    Component *c = groups + i;
    c->j = j;
    c->order = order;
    c->nodes = order == 21 ? node21 : node15;
    c->logw = order == 21 ? log_w21 : log_w15;
    val += integrate(c, w, probe);
  }
  return val;
}

/* Discover active dimensions in the initial mode probe. Distinct widths
   sum to at most j->m, so all cached prefixes fit in the thread pool. */
static int prepare_rules(Joint *j, const double *x, double *probe, Pool *nodes) {
  j->rules = (T7Rule *)take(&j->pool, (j->m + 1) * ((sizeof(T7Rule) + 7) / 8));
  if (!isfinite(joint_eval(j, x, 0, probe)))
    return -1;
  int active = 0;
  FOR(m, j->m + 1) if (j->rules[m].active) {
    prepare_t7(j->rules + m, m, nodes);
    active++;
  }
  return active;
}

static double joint_value(Joint *j, const double *x) {
  /* Standalone objective callers can omit the profile's persistent cache. */
  if (!j->rules && j->quad_order && j->np > 1 && j->nd) {
    Joint local = *j;
    Pool *temp = pools(1, 2048 * (j->m + 2) + 8 * (j->m + 1));
    if (!temp)
      return INFINITY;
    double probe = 0;
    int ok = prepare_rules(&local, x, &probe, temp);
    double val = ok < 0 ? INFINITY : joint_eval(&local, x, j->quad_order, NULL);
    release(temp);
    return val;
  }
  return joint_eval(j, x, j->quad_order, NULL);
}
static double step_scale(const Joint *j, const double *x, int i) {
  int p = j->p;
  return i < 2 * p ? exp(x[2 * p + (i < p ? 0 : 2)]) / j->norm[i % p]
                   : 1 + fabs(x[i]);
}
static void gradient(Joint *j, double *x, double *g) {
  FOR(i, j->k) {
    double z = x[i], d = 1e-5 * step_scale(j, x, i);
    x[i] = z + d;
    double a = joint_value(j, x);
    x[i] = z - d;
    double b = joint_value(j, x);
    x[i] = z;
    g[i] = (a - b) / (2 * d);
  }
}
/* BFGS on the integrated likelihood. The full observed information,
   inverted before extracting fixed-effect contrasts, profiles nuisance
   covariance parameters via the Schur complement. */
static int profile(Joint *j, double *x, double *cov) {
  int k = j->k;
  Pool w = j->pool;
  double *B = take(&w, k * k), *g = take(&w, k), *y = take(&w, k),
         *z = take(&w, k), *d = take(&w, k), *t = take(&w, k);
  j->pool = w;
  double previous = INFINITY;
restart:
  FOR(i, k) B[i * k + i] = 1. / j->n;
  double val = joint_value(j, x);
  if (!isfinite(val))
    return QM_JOINT_INTEGRATION;
  gradient(j, x, g);
  FOR(it, 250) {
    double err = dot(g, g, k);
    if (!isfinite(err))
      return QM_JOINT_NOFIT;
    if (err < 1e-10 * j->n)
      break;
    if (it == 249)
      return QM_JOINT_NOFIT;
    FOR(i, k) d[i] = -dot(B + i * k, g, k);
    double a = dot(g, d, k), step = 1;
    for (;; step *= .5) {
      FOR(i, k) z[i] = x[i] + step * d[i];
      double v = joint_value(j, z);
      if (isfinite(v) && v <= val + 1e-4 * a * step) {
        val = v;
        break;
      }
      if (step < 1e-12)
        return QM_JOINT_NOFIT;
    }
    memcpy(x, z, k * sizeof(double));
    gradient(j, x, y);
    FOR(i, k) {
      d[i] *= step;
      z[i] = y[i] - g[i];
      g[i] = y[i];
    }
    double den = dot(d, z, k);
    if (den > 1e-15) {
      FOR(i, k) t[i] = dot(B + i * k, z, k);
      double b = 1 + dot(z, t, k) / den;
      FOR(i, k)
      FOR(l, k)
      B[i * k + l] += (b * d[i] * d[l] - d[i] * t[l] - t[i] * d[l]) / den;
    }
  }
  /* As the leading donor SD vanishes the two protein loadings become
     interchangeable. Restart once from zero covariance, preserving their
     combined variance. This is a starting point only, not a variance floor. */
  if (j->nd && !isfinite(previous)) {
    double *s = x + 2 * j->p;
    if (s[3] < s[0] + log(1e-3) && s[4] != 0) {
      previous = val;
      s[3] = s[0] + log(.01);
      s[5] = log(hypot(s[4], exp(s[5])));
      s[4] = 0;
      memset(B, 0, k * k * sizeof(double));
      goto restart;
    }
  }
  if (val > previous + 1e-10 * j->n)
    return QM_JOINT_NOFIT;
  /* Compare once outside all finite differences. A changed rule must
     optimise the new objective before computing its information. */
  if (j->quad_order != 21 && (j->q->missing || j->q->summary)) {
    double check = joint_eval(j, x, 21, NULL);
    if (!isfinite(check))
      return QM_JOINT_INTEGRATION;
    if (fabs(check - val) > 1e-7) {
      j->quad_order = 21;
      previous = INFINITY;
      memset(B, 0, k * k * sizeof(double));
      goto restart;
    }
  }
  /* The log-SD is unidentified at zero plex variance. Check the
     boundary value and the one-sided slope in variance before taking
     the information matrix on the remaining free parameters. */
  int m = k;
  double log_sp = x[2 * j->p + 2];
  if (j->np && j->q->missing == 2 && x[k - 1] < log_sp + log(1e-4)) {
    double saved = x[k - 1], tol = 512 * DBL_EPSILON * (1 + fabs(val));
    x[k - 1] = -INFINITY;
    double zero = joint_value(j, x);
    x[k - 1] = log_sp + log(1e-3);
    double trial = joint_value(j, x);
    x[k - 1] = saved;
    if (zero <= val + tol && isfinite(trial) && trial > zero + tol) {
      x[k - 1] = -INFINITY;
      val = zero;
      m--;
    }
  }
  FOR(i, m) {
    double xi = x[i], di = 2e-4 * step_scale(j, x, i);
    /* Near zero random-effect variance a log-SD step can change the
       likelihood by less than one ulp. Resolve that curvature before
       forming mixed derivatives, without regularising the information. */
    double curvature;
    for (;;) {
      x[i] = xi + di;
      double a = joint_value(j, x);
      x[i] = xi - di;
      double b = joint_value(j, x);
      x[i] = xi;
      curvature = (a - val) + (b - val);
      if (i < 2 * j->p + 3 || i == 2 * j->p + 4 || di >= .125 ||
          fabs(curvature) > 512 * DBL_EPSILON * (1 + fabs(val)))
        break;
      di = fmin(.125, 4 * di);
    }
    d[i] = di;
    B[i * m + i] = curvature / (di * di);
    FOR(l, i) {
      double xl = x[l], dl = d[l], s = 0;
      for (int u = -1; u <= 1; u += 2)
        for (int v = -1; v <= 1; v += 2) {
          x[i] = xi + u * di;
          x[l] = xl + v * dl;
          s += u * v * joint_value(j, x);
        }
      x[i] = xi;
      x[l] = xl;
      B[i * m + l] = B[l * m + i] = s / (4 * di * dl);
    }
  }
  if (!inverse(B, m, cov))
    return QM_JOINT_COV;
  j->free_dim = m;
  /* Restore the original stride for the fixed-effect contrast blocks. */
  if (m != k)
    for (int i = m - 1; i >= 0; --i)
      memmove(cov + i * k, cov + i * m, m * sizeof(double));
  return 0;
}
static int calibration_group(const qm_pair *q, int i) {
  return q->dpc_group ? q->dpc_group[i] : q->n_dpc_groups == q->h.n ? i : 0;
}

/* Differentiate only along H^-1 c. The copy isolates the perturbed curve,
   scratch space and cache from both the fit and other OpenMP workers. */
static int dpc_variance(Joint j, double shift,
                        const double *x, const double *cov, double *extra) {
  qm_pair local = *j.q;
  int n = j.n, p = j.p, m = j.free_dim, groups = local.n_dpc_groups;
  const double *base = local.dpc;
  double *curve = take(&j.pool, 3 * n), *trial = take(&j.pool, j.k);
  double *direction = take(&j.pool, 2 * m), norm[2], eps[2];
  memcpy(curve, base, 3 * n * sizeof(double));
  memcpy(trial, x, j.k * sizeof(double));
  local.dpc = curve;
  j.q = &local;
  j.cache = NULL;
  FOR(a, 2) {
    double *v = direction + a * m;
    FOR(i, m) v[i] = dot(cov + i * j.k + a * p, local.h.c, p);
    norm[a] = sqrt(dot(v, v, m));
    if (!(norm[a] > 0 && isfinite(norm[a])))
      return QM_JOINT_COV;
    eps[a] = INFINITY;
    FOR(i, m) {
      v[i] /= norm[a];
      eps[a] = fmin(eps[a], step_scale(&j, x, i) / fmax(fabs(v[i]), .1));
    }
    eps[a] *= 2e-4;
  }
  FOR(u, groups) {
    double aa = local.dpc_cov[u], ab = local.dpc_cov[groups + u],
           bb = local.dpc_cov[2 * groups + u];
    if (!aa && !bb)
      continue;
    int first = 0;
    while (first < n && (j.state[first] != 1 ||
                         calibration_group(&local, first) != u))
      ++first;
    if (first == n)
      continue;
    double J[2][2];
    FOR(r, 2) {
      double h = 2e-4 * fmax(1, fabs(base[r * n + first]));
      double diff[2] = {0, 0};
      for (int sign = -1; sign <= 1; sign += 2) {
        /* Differentiate in the local basis. A pure local slope step
           corresponds to da = -shift * db on the original scale. */
        double db = r ? sign * h : 0, da = r ? -shift * db : sign * h;
        FOR(i, n) if (j.state[i] == 1 && calibration_group(&local, i) == u) {
          curve[i] = base[i] + (da + shift * db);
          curve[n + i] = base[n + i] + db;
        }
        FOR(a, 2) {
          double values[2];
          FOR(side, 2) {
            double step = side ? eps[a] : -eps[a];
            FOR(i, m) trial[i] = x[i] + step * direction[a * m + i];
            values[side] = joint_value(&j, trial);
          }
          diff[a] += sign * (values[1] - values[0]);
        }
      }
      FOR(a, 2) {
        J[a][r] = -norm[a] * diff[a] / (4 * eps[a] * h);
        if (!isfinite(J[a][r]))
          return QM_JOINT_COV;
      }
    }
    /* d(a_local) = da + shift * db. Apply this Jacobian exactly
       instead of differencing along a potentially very long shear. */
    FOR(a, 2) J[a][1] += shift * J[a][0];
    memcpy(curve, base, 2 * n * sizeof(double));
    /* Square root factorisation keeps rank-one inputs nonnegative even
       when intercept and slope uncertainties nearly cancel. */
    double l = sqrt(aa), t = l ? ab / l : 0, d = sqrt(fmax(0, bb - t * t));
    double z[2][2];
    FOR(a, 2) {
      z[a][0] = J[a][0] * l + J[a][1] * t;
      z[a][1] = J[a][1] * d;
      extra[a] += dot(z[a], z[a], 2);
    }
    extra[2] += dot(z[0], z[1], 2);
  }
  return 0;
}

static int raw(const qm_pair *q, qm_out *out, int g, Pool w, double *b,
               double *extra) {
  const qm_plan *h = &q->h;
  int n = h->n, p = h->p;
  size_t off = (size_t)g * n;
  Joint j = {.q = q,
             .p = p,
             .n = n,
             .nd = h->na < n ? h->na : 0,
             .np = h->nb,
             .r = q->rna + off,
             .y = q->prot + off,
             .state = q->state ? q->state + off : NULL};
  j.m = j.nd + j.np;
  j.k = 2 * p + 3 + (j.nd ? 3 : 0) + (j.np ? 1 : 0);
  double *x = take(&w, j.k), *cov = take(&w, j.k * j.k),
         *ls = take(&w, (p + 1) * n);
  double *pm = take(&w, p), *sc = take(&w, p), *tmp = take(&w, p),
         *lost = take(&w, h->nb);
  int obs = 0, nd = 0, ns = 0;
  FOR(i, n) {
    int s = j.state ? j.state[i] : 0;
    if (s > 3 || !isfinite(j.r[i]) || (!s && !isfinite(j.y[i])) ||
        (s && isfinite(j.y[i])))
      return QM_JOINT_MASK;
    if (s == 1 && !q->missing)
      return QM_JOINT_CURVE;
    if (s == 3 && !h->nb)
      return QM_JOINT_PLEX_EVENT;
    if (h->nb) {
      int l = h->b[i], v = s == 3 ? 2 : 1;
      if (lost[l] && lost[l] != v)
        return QM_JOINT_PLEX_EVENT;
      lost[l] = v;
    }
    if (s == 3)
      out->flags[g] |= QM_JOINT_LOST_PLEX;
    if (s < 2 && q->missing == 1 &&
        (!q->limit || !isfinite(q->limit[i]) || (!s && j.y[i] <= q->limit[i])))
      return QM_JOINT_CURVE;
    if (s < 2 && q->missing == 2 &&
        (!q->dpc || !isfinite(q->dpc[i]) || !isfinite(q->dpc[n + i]) ||
         !(q->dpc[n + i] > 0 && q->dpc[2 * n + i] > 0 &&
           q->dpc[2 * n + i] <= 1)))
      return QM_JOINT_CURVE;
    nd += s == 1;
    ns += s == 2;
    obs += !s;
  }
  j.loss = lost;
  if (q->summary)
    FOR(l, h->nb)
  if (!isfinite(q->summary[l]) || !isfinite(q->summary[h->nb + l]))
    return QM_JOINT_CURVE;
  if ((out->flags[g] & QM_JOINT_LOST_PLEX) && !q->summary)
    return QM_JOINT_PLEX_EVENT;
  AT(7) = obs;
  AT(8) = h->na;
  AT(9) = h->nb;
  AT(22) = nd;
  AT(23) = ns;
  if (obs <= p)
    return QM_JOINT_SUPPORT;
  double *seen = take(&w, h->na);
  int observed_donors = 0;
  FOR(i, n) if ((!j.state || !j.state[i]) && !seen[h->a[i]]) {
    seen[h->a[i]] = 1;
    observed_donors++;
  }
  int df = observed_donors - p;
  /* A calibrated non-detection contributes a likelihood term, unlike
     a structural absence or lost plex. Require four residual donors
     with evidence and four residual measurements, retaining the lower
     measured-donor df for the t reference. */
  int active_donors = observed_donors;
  if (q->missing == 2 && nd) {
    FOR(i, n) if (j.state && j.state[i] == 1 && !seen[h->a[i]]) {
      seen[h->a[i]] = 1;
      active_donors++;
    }
  }
  if (df < 3 || active_donors - p < 4 || obs - p < 4)
    return QM_JOINT_DF;
  b[5] = df;
  qm_pair local = *q;
  double shift = 0;
  if (constant_direction(h->x, n, p, 1, tmp, ls, pm, sc) &&
      level(h->c, tmp, p) == 0) {
    double *r = take(&w, n), *y = take(&w, n), ref = 0;
    memcpy(r, j.r, n * sizeof(double));
    memcpy(y, j.y, n * sizeof(double));
    centre(r, NULL, n, &ref);
    double correction = centre(y, j.state, n, &ref);
    shift = ref + correction;
    j.r = r;
    j.y = y;
    /* Transform both observed and censored likelihoods on a row-local
       copy. The input detection curves are shared across features. */
    if (q->missing == 1 && q->limit) {
      double *limit = take(&w, n);
      FOR(i, n) limit[i] = (q->limit[i] - ref) - correction;
      local.limit = limit;
    } else if (q->missing == 2 && q->dpc) {
      double *dpc = take(&w, 3 * n);
      memcpy(dpc, q->dpc, 3 * n * sizeof(double));
      FOR(i, n) dpc[i] = fma(dpc[n + i], ref, dpc[i]) + dpc[n + i] * correction;
      /* A change of origin can leave a few ulps of subtraction noise.
         Keep 40 fractional bits relative to the centred range before
         finite differences amplify that noise by 1/(h_theta*h_eta). */
      double span = 0;
      FOR(i, n) if (!j.state || !j.state[i]) span = fmax(span, fabs(y[i]));
      if (nd && span > 0 && isfinite(span)) {
        double unit = scalbn(1., ilogb(span) - 40);
        FOR(i, n) {
          if (unit > 0 && (!j.state || !j.state[i]))
            y[i] = nearbyint(y[i] / unit) * unit;
          if (isfinite(dpc[i])) {
            double step = scalbn(1., ilogb(fmax(1., fabs(dpc[i]))) - 40);
            dpc[i] = nearbyint(dpc[i] / step) * step;
          }
        }
      }
      local.dpc = dpc;
    }
    j.q = &local;
  }
  /* With a common design and independent complete pairs, the two OLS
     fits are the joint Gaussian MLE. The same QR rotates both responses,
     so their trailing coordinates give the residual cross-products. */
  int complete = !j.m && obs == n;
  double *resid = complete ? take(&w, n - p) : NULL;
  FOR(a, 2) {
    int N = a ? obs : n, r = 0;
    FOR(i, n) if (!a || !j.state || !j.state[i]) {
      FOR(l, p) ls[l * N + r] = h->x[i * p + l];
      ls[p * N + r] = a ? j.y[i] : j.r[i];
      r++;
    }
    double rc;
    int status = design(ls, N, p, p + 1, pm, sc, &rc, tmp);
    if (status)
      return status;
    if (!a) {
      double *norm = take(&w, p);
      memcpy(norm, sc, p * sizeof(double));
      j.norm = norm;
    }
    AT(10) = p;
    AT(11) = rc;
    double *y = ls + p * N;
    double rss = dot(y + p, y + p, N - p);
    if (!(rss > 1e-26 * dot(y, y, N)))
      return QM_JOINT_COV;
    if (complete) {
      b[2 + a] = rss;
      if (!a)
        memcpy(resid, y + p, (n - p) * sizeof(double));
      else
        b[4] = dot(resid, y + p, n - p);
    }
    back(ls, N, p, pm, sc, y, x + a * p);
    x[2 * p + 2 * a] = .5 * log(rss / N);
  }
  if (complete) {
    b[0] = dot(x, h->c, p);
    b[1] = dot(x + p, h->c, p);
    /* Solve R' t = permuted, scaled contrast. ||t||^2 is the unscaled
       contrast variance. Dividing by n-p applies n/(n-p) to ML covariance. */
    FOR(i, p) {
      int l = (int)pm[i];
      tmp[i] = (h->c[l] / sc[l] - dot(ls + i * n, tmp, i)) / ls[i * n + i];
    }
    double factor = dot(tmp, tmp, p) / (n - p);
    FOR(i, 3) b[2 + i] *= factor;
    return 0;
  }
  if (j.nd) {
    x[2 * p + 3] = x[2 * p] - 1;
    x[2 * p + 5] = x[2 * p + 2] - 1;
  }
  if (j.np)
    x[j.k - 1] = x[2 * p + 2] - 1;
  LossCache cache;
  if (q->missing == 2 && j.nd && j.np && nd > 1) {
    cache.s = -1;
    j.cache = &cache;
    FOR(i, n) if (j.state[i] == 1 && q->dpc[n + i] != q->dpc[n])
      j.cache = NULL;
  }
  j.pool = w;
  int crossed_rules = 0;
  if (q->missing || q->summary) {
    double probe = 0;
    crossed_rules = prepare_rules(&j, x, &probe, &j.pool);
    if (crossed_rules < 0)
      return QM_JOINT_INTEGRATION;
    double cens = (double)(n - ns - obs) / (n - ns);
    if ((out->flags[g] & QM_JOINT_LOST_PLEX) || cens >= .30 ||
        (cens > 0 && j.icc >= .50) || j.steep >= .55)
      j.quad_order = 21;
    else if (!(cens < .05 && j.icc < .15 && probe < 1e-6))
      j.quad_order = 15;
  }
  if (crossed_rules && !j.quad_order)
    j.quad_order = 15;
  int status = profile(&j, x, cov);
  if (crossed_rules)
    out->flags[g] |= QM_JOINT_QMC_T7;
  if (j.m)
    out->flags[g] |= j.quad_order == 21   ? QM_JOINT_AGHQ21
                     : j.quad_order == 15 ? QM_JOINT_AGHQ15
                                          : QM_JOINT_LAPLACE;
  if (status)
    return status;
  b[0] = dot(x, h->c, p);
  b[1] = dot(x + p, h->c, p);
  FOR(l, 3) {
    int a = l == 1 ? p : 0, z = l == 0 ? 0 : p;
    double s = 0;
    FOR(i, p) FOR(k, p) s += h->c[i] * cov[(a + i) * j.k + z + k] * h->c[k];
    b[2 + l] = s;
  }
  if (nd && q->dpc_cov)
    return dpc_variance(j, shift, x, cov, extra);
  return 0;
}
static int discrepancy(const qm_pair *q, qm_out *out, int g, Pool w) {
  const qm_plan *h = &q->h;
  double b[6], extra[3] = {0};
  if (q->mode) {
    memcpy(b, q->summary + (size_t)6 * g, sizeof b);
    if (q->mode == 1)
      b[4] = 0;
    AT(22) = AT(23) = 0;
  } else {
    int status = raw(q, out, g, w, b, extra);
    if (status)
      return status;
  }
  FOR(i, 6) if (!isfinite(b[i])) return QM_JOINT_MASK;
  if (q->mode && b[5] < 4)
    return QM_JOINT_DF;
  if (b[2] < 0 || b[3] < 0 ||
      fabs(b[4]) > sqrt(b[2]) * sqrt(b[3]) * (1 + 1e-14))
    return QM_JOINT_COV;
  double k = q->kappa ? q->kappa[g] : 1, vk = q->vk ? q->vk[g] : 0;
  if (!(vk >= 0 && isfinite(vk) && isfinite(k)))
    return QM_JOINT_COV;
  double model = b[3] + k * k * b[2] - 2 * k * b[4];
  FOR(i, 3) b[i + 2] += extra[i];
  double calibration = extra[1] + k * k * extra[0] - 2 * k * extra[2] +
                       vk * (b[0] * b[0] + b[2]);
  double v = model + calibration, d = b[1] - k * b[0];
  if (!(v > 0 && isfinite(v) && isfinite(d)))
    return QM_JOINT_COV;
  if (q->cal_df > 0 && calibration > 0)
    b[5] = 1 / (SQ((model / v)) / b[5] + SQ((calibration / v)) / q->cal_df);
  double def[3] = {1, 0, 1};
  const double *s = q->shape ? q->shape + 3 * g : def;
  if (!(s[0] >= 0 && s[2] >= 0 && isfinite(s[0]) && isfinite(s[1]) &&
        isfinite(s[2])))
    return QM_JOINT_SCALE;
  if (!q->scale && fabs(s[1]) > sqrt(s[0]) * sqrt(s[2]) * (1 + 1e-14))
    return QM_JOINT_SCALE;
  double a = q->scale ? s[2] + fabs(k) * s[0]
                      : fmax(0, s[2] + k * k * s[0] - 2 * k * s[1]);
  double crit = critical(h->alpha, b[5]), gamma = q->gamma_scale, se = sqrt(v);
  double margin = q->scale ? fabs(d) - crit * se : SQ((d / crit)) - v;
  FOR(i, 5) AT(12 + i) = b[i];
  AT(17) = k;
  AT(6) = b[5];
  test(h, out, g, d, v, b[5]);
  AT(18) = q->scale ? se : sqrt(v + a * gamma * gamma);
  AT(19) =
      tail((q->scale ? fmax(0, fabs(d) - gamma * a) : fabs(d)) / AT(18), b[5]);
  AT(21) = margin <= 0 ? 0
           : a == 0    ? INFINITY
           : q->scale  ? margin / a
                       : sqrt(margin / a);
  return 0;
}
int qm_joint_rna_prot_c(const qm_pair *q, qm_out *out) {
  qm_pair legacy = {0};
  if (q && q->h.bytes == offsetof(qm_pair, dpc_cov)) {
    memcpy(&legacy, q, offsetof(qm_pair, dpc_cov));
    legacy.h.bytes = sizeof legacy;
    q = &legacy;
  }
  if (!q || init(&q->h, out, sizeof *q, 24))
    return -1;
  const qm_plan *h = &q->h;
  if (q->mode < 0 || q->mode > 2 || q->missing < 0 || q->missing > 2 ||
      q->scale < 0 || q->scale > 1 ||
      !(h->alpha > 0 && h->alpha < 1 && q->gamma_scale >= 0 &&
        isfinite(q->gamma_scale)))
    return -1;
  int groups = q->n_dpc_groups, valid_cov = 1;
  if (!(q->cal_df >= 0 && isfinite(q->cal_df)) || groups < 0 ||
      (!groups && (q->dpc_cov || q->dpc_group)) ||
      (groups && (q->mode || q->missing != 2 || !q->dpc_cov ||
                  (groups != 1 && groups != h->nb && groups != h->n) ||
                  (groups > 1 && groups != h->n && !q->dpc_group))))
    return -1;
  if (q->dpc_group)
    FOR(i, h->n) if (q->dpc_group[i] < 0 || q->dpc_group[i] >= groups)
      return -1;
  FOR(u, groups) {
    double a = q->dpc_cov[u], c = q->dpc_cov[groups + u],
           b = q->dpc_cov[2 * groups + u];
    if (!(a >= 0 && b >= 0 && isfinite(a) && isfinite(b) && isfinite(c) &&
          fabs(c) <= sqrt(a) * sqrt(b) * (1 + 1e-12)))
      valid_cov = 0;
  }
  int paired = 1;
  size_t count = 1;
  if (!q->mode) {
    if (!h->x || !h->c || !h->p || !h->na || !q->rna || !q->prot)
      return -1;
    if (!q->rid || !q->pid)
      paired = 0;
    int m = (h->na < h->n ? h->na : 0) + h->nb, k = 2 * h->p + 7;
    if (m > 4096 || h->n > 100000 || h->p > 128)
      return -1;
    /* QR, centring, conditional terms, graph, BFGS, calibration
       directions, Cholesky and persistent antithetic prefixes. */
    count = (size_t)(h->p + 18) * h->n + 3 * k * k + 20 * k +
            (h->n + h->nb) * ((sizeof(Term) + 7) / 8) +
            m * ((sizeof(Component) + 7) / 8 + 16) + 3 * m * m +
            (m + 1) * ((sizeof(T7Rule) + 7) / 8);
    if (m >= 3 && h->nb > 1 && h->na < h->n && (q->missing || q->summary))
      count += 2048 * (m + 2);
    if (paired)
      FOR(i, h->n) {
        if (q->rid[i] != q->pid[i]) {
          paired = 0;
          break;
        }
        FOR(l, i) if (q->rid[i] == q->rid[l]) {
          paired = 0;
          break;
        }
        if (!paired)
          break;
      }
  } else if (!q->summary)
    return -1;
  /* Optimise both fixed-effect blocks in units of X / scale. Applying
     c / scale to each block also maps the profile covariance back on
     both sides. The equilibrated design is shared read-only by all rows. */
  qm_pair scaled = *q;
  double *design_data = NULL;
  if (!q->mode && paired) {
    size_t size = (size_t)h->n * h->p;
    design_data = array(size + h->p, sizeof(double));
    if (!design_data)
      return -2;
    double *contrast = design_data + size;
    FOR(l, h->p) {
      double scale = 0;
      FOR(i, h->n) scale = fmax(scale, fabs(h->x[i * h->p + l]));
      if (!scale)
        scale = 1; /* leave rank rejection to design() */
      FOR(i, h->n) design_data[i * h->p + l] = h->x[i * h->p + l] / scale;
      contrast[l] = h->c[l] / scale;
    }
    scaled.h.x = design_data;
    scaled.h.c = contrast;
    q = &scaled;
  }
  int t = threads(h);
  Pool *ws = pools(t, count);
  Key *k = array(h->g, sizeof *k);
  if (!ws || !k) {
    free(design_data);
    release(ws);
    free(k);
    return -2;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(t)
#endif
  FOR(g, h->g) {
    AT(19) = 1;
    out->status[g] =
        !paired ? QM_JOINT_UNPAIRED
        : !valid_cov ? QM_JOINT_COV
                     : discrepancy(q, out, g, ws[thread_index()]);
  }
  free(design_data);
  bh(h, out, k, 4);
  bh(h, out, k, 19);
  release(ws);
  free(k);
  return 0;
}
