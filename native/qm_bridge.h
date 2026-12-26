#ifndef ICEMAN_BRIDGE_TMT_V3_H
#define ICEMAN_BRIDGE_TMT_V3_H
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef struct {
    double p;
    int idx;
} bt_p_idx_t;

static int bt_cmp_p_idx(const void *a, const void *b) {
    const bt_p_idx_t *pa = (const bt_p_idx_t *)a;
    const bt_p_idx_t *pb = (const bt_p_idx_t *)b;
    if (pa->p != pb->p) return (pa->p > pb->p) - (pa->p < pb->p);
    return (pa->idx > pb->idx) - (pa->idx < pb->idx);
}

static int bt_bh_adjust(const double *pvals, int n, double *out_q) {
    if (!pvals || !out_q || n < 0) return -1;
    if (n == 0) return 0;

    bt_p_idx_t *arr = (bt_p_idx_t *)malloc((size_t)n * sizeof(bt_p_idx_t));
    if (!arr) return -2;
    int m = 0;
    for (int i = 0; i < n; ++i) {
        out_q[i] = NAN;
        if (isfinite(pvals[i])) {
            double pv = pvals[i];
            if (pv < 0.0) pv = 0.0;
            if (pv > 1.0) pv = 1.0;
            arr[m].p = pv;
            arr[m].idx = i;
            m++;
        }
    }
    if (m == 0) { free(arr); return 0; }

    qsort(arr, (size_t)m, sizeof(bt_p_idx_t), bt_cmp_p_idx);
    double run_min = 1.0;
    for (int r = m - 1; r >= 0; --r) {
        double adj = arr[r].p * (double)m / (double)(r + 1);
        if (adj < run_min) run_min = adj;
        double qv = (run_min < 0.0) ? 0.0 : ((run_min > 1.0) ? 1.0 : run_min);
        out_q[arr[r].idx] = qv;
    }
    free(arr);
    return 0;
}

#if SIZE_MAX < UINT64_MAX
#error Requires 64 bit size_t
#endif
#ifdef _OPENMP
#define V3_PAR _Pragma("omp parallel for schedule(static)")
#else
#define V3_PAR
#endif
#define V3_FOR(i, n) for (size_t i = 0; i < (n); ++i)
typedef struct {
  double a, b, pi;
} bt_v3_dpc;
typedef struct {
  double p, q, g, h;
} bt_v3_drop;
static inline bt_v3_drop bt_v3_eval(bt_v3_dpc d, double m, double v) {
  double f = 1 / sqrt(1 + .39269908169872414 * d.b * d.b * v),
         z = (d.a + d.b * m) * f, b = d.b * f;
  double e = exp(-fabs(z)), s = (z < 0 ? e : 1) / (1 + e),
         t = (z < 0 ? 1 : e) / (1 + e);
  double q = fmax(1 - d.pi + d.pi * t, 1e-300), p = d.pi * s,
         g = -b * p * (t / q);
  return (bt_v3_drop){p, q, g, g * g - g * b * (t - s)};
}
static inline double bt_v3_dot(const double *a, const double *b, size_t n) {
  double s = 0;
  V3_FOR(i, n) s += a[i] * b[i];
  return s;
}
/* Pivoted Gauss-Jordan. A is scratch. */
static inline int bt_v3_inv(double *a, double *v, size_t n) {
  memset(v, 0, n * n * sizeof *v);
  V3_FOR(i, n) v[i * n + i] = 1;
  V3_FOR(i, n) {
    size_t k = i;
    for (size_t j = i + 1; j < n; j++)
      if (fabs(a[j * n + i]) > fabs(a[k * n + i]))
        k = j;
    if (!(fabs(a[k * n + i]) > 1e-14))
      return 0;
    V3_FOR(j, n) {
      double t = a[i * n + j];
      a[i * n + j] = a[k * n + j];
      a[k * n + j] = t;
      t = v[i * n + j];
      v[i * n + j] = v[k * n + j];
      v[k * n + j] = t;
    }
    double f = 1 / a[i * n + i];
    V3_FOR(j, n) {
      a[i * n + j] *= f;
      v[i * n + j] *= f;
    }
    V3_FOR(l, n) if (l != i) {
      f = a[l * n + i];
      V3_FOR(j, n) {
        a[l * n + j] -= f * a[i * n + j];
        v[l * n + j] -= f * v[i * n + j];
      }
    }
  }
  return 1;
}

/* Rectangular plexes, pad unused slots with -2. -1 denotes the pool,
   -3 an intentionally masked pool, 0/1 the two clinical arms.
   One summary precursor per input row. */
typedef struct {
  size_t G, B, C;
  const double *y, *tech, *poolvar;
  const int *arm;
  double msvar, intercept, slope, frailty;
} bt_input;
typedef struct {
  double delta, se, tau, resid, mslog, ms_n, rep_n, observed;
} bt_row;
static inline double bt_cond(double tau, double precision) {
  return tau / (1 + tau * precision);
}
static inline double bt_pool(double *mu, double *w, size_t n) {
  double mx = mu[0];
  V3_FOR(i, n) mx = fmax(mx, mu[i]);
  double s = 0;
  V3_FOR(i, n) {
    w[i] = exp2(mu[i] - mx);
    s += w[i];
  }
  V3_FOR(i, n) w[i] /= s;
  return mx + log2(s / n);
}
typedef struct {
  double n[128], obs[128], sum[128], mid;
} bt_bins;
static inline void bt_add(bt_bins *b, double x, double y, double weight) {
  size_t j = (size_t)fmax(0, fmin(127, 64 + floor(4 * (x - b->mid))));
  b->n[j] += weight;
  b->obs[j] += weight * y;
  b->sum[j] += weight * x;
}
/* Profile asymptote by binomial likelihood, iterate a,b by scoring.
   Bins compress repeated predictors and keep the fit linear in cells. */
static inline bt_v3_dpc bt_fit_curve(const bt_bins *b) {
  double best = -DBL_MAX;
  bt_v3_dpc ans = {0, 0, .5};
  V3_FOR(h, 21) {
    double pi = 1 - .025 * h, a = 0, s = .5;
    V3_FOR(it, 16) {
      double xx = .0001, xy = 0, yy = .0001, u = 0, v = 0, L = 0;
      V3_FOR(j, 128) if (b->n[j] > 0) {
        double n = b->n[j], x = b->sum[j] / n - b->mid;
        bt_v3_drop d = bt_v3_eval((bt_v3_dpc){a, s, pi}, x, 0);
        double f = (1 - d.p / pi) / d.q, g = f * (b->obs[j] - n * d.p),
               w = n * d.p * f * (1 - d.p / pi);
        u += g;
        v += g * x;
        xx += w;
        xy += x * w;
        yy += x * x * w;
        L += b->obs[j] * log(fmax(1e-300, d.p)) + (n - b->obs[j]) * log(d.q);
      }
      if (L > best) {
        best = L;
        ans = (bt_v3_dpc){a - s * b->mid, s, pi};
      }
      double det = xx * yy - xy * xy, da = (yy * u - xy * v) / det,
             ds = (xx * v - xy * u) / det;
      double f = fmax(1, fmax(fabs(da) / 2, fabs(ds)));
      a += da / f;
      s = fmin(12, fmax(0, s + ds / f));
      if (fabs(da) + fabs(ds) < 1e-6)
        break;
    }
  }
  return ans;
}
static inline void bt_calibrate(const bt_input *in, bt_bins *rep,
                                bt_v3_dpc *d) {
  size_t G = in->G, B = in->B, C = in->C;
  bt_bins ms = {0};
  double sum = 0, count = 0;
  V3_FOR(g, G)
  V3_FOR(i, B * C) if (in->arm[i] >= -1 && isfinite(in->y[g * B * C + i])) {
    sum += in->y[g * B * C + i];
    count++;
  }
  ms.mid = sum / fmax(1, count);
  V3_FOR(m, B) rep[m].mid = ms.mid;
  V3_FOR(g, G) {
    double local[B], n[B], total = 0, hits = 0;
    V3_FOR(m, B) {
      local[m] = n[m] = 0;
      V3_FOR(j, C) {
        size_t i = m * C + j;
        double y = in->y[g * B * C + i];
        if (in->arm[i] >= -1 && isfinite(y)) {
          local[m] += y;
          n[m]++;
        }
      }
      if (n[m]) {
        total += local[m] / n[m];
        hits++;
        V3_FOR(j, C) {
          size_t i = m * C + j;
          double y = in->y[g * B * C + i];
          if (in->arm[i] < -1)
            continue;
          double num = local[m], den = n[m];
          if (isfinite(y)) {
            num -= y;
            den--;
          }
          if (den)
            bt_add(rep + m, num / den, isfinite(y) ? 1 : 0, 1);
        }
      }
    }
    V3_FOR(m, B) {
      double obs = n[m] > 0;
      if (hits > obs)
        bt_add(&ms, (total - local[m] / fmax(1, n[m])) / (hits - obs), obs, 1);
    }
  }
  d[0] = bt_fit_curve(&ms);
  V3_PAR
  V3_FOR(m, B) d[m + 1] = bt_fit_curve(rep + m);
}
static inline void bt_mom(const bt_input *in, size_t g, bt_row *r) {
  size_t B = in->B, C = in->C;
  double avg = 0, ss = 0, wss = 0, wdf = 0, n = 0, prec = 0;
  V3_FOR(m, B) {
    double s = 0, t = 0, obs = 0;
    V3_FOR(j, C) {
      size_t i = m * C + j;
      double y = in->y[g * B * C + i];
      if (in->arm[i] >= 0 && isfinite(y)) {
        s += y;
        t += y * y;
        obs++;
      }
    }
    if (obs) {
      wss += fmax(0, t - s * s / obs);
      wdf += obs - 1;
      double u = s / obs;
      avg += u;
      ss += u * u;
      n++;
      prec += 1 / obs;
    }
  }
  r->resid = wss / fmax(1, wdf);
  r->tau = n > 1 ? (ss - avg * avg / n) / (n - 1) - r->resid * prec / n : 0;
  r->observed = n;
  r->rep_n = wdf;
}
static inline void bt_miss(double *a, double *rhs, const double *x,
                           bt_v3_drop d, double weight) {
  /* Expected Bernoulli information for scoring; use the exact missing score. */
  double f = weight * d.g * d.g * d.q / fmax(1e-300, d.p);
  V3_FOR(j, 3) {
    rhs[j] += weight * x[j] * d.g;
    V3_FOR(l, 3) a[3 * j + l] += f * x[j] * x[l];
  }
}
/* Comparators let the two misspecifications be switched independently. */
enum bt_model { BT_FULL, BT_NAIVE, BT_REPEAT_ONLY, BT_INDEPENDENT_ONLY };
static inline void bt_gls(const bt_input *in, size_t g, const bt_v3_dpc *d,
                          bt_row *r, int naive) {
  int repeat = naive == BT_NAIVE || naive == BT_REPEAT_ONLY;
  int independent = naive == BT_NAIVE || naive == BT_INDEPENDENT_ONLY;
  size_t B = in->B, C = in->C, N = B * C;
  double coef[3] = {0}, counts[3] = {0};
  const double *y = in->y + g * N;
  V3_FOR(i, N) if (in->arm[i] >= -1 && isfinite(y[i])) {
    size_t j = in->arm[i] == -1 ? 2 : (size_t)in->arm[i];
    coef[j] += y[i];
    counts[j]++;
  }
  if (!counts[0] || !counts[1]) {
    r->observed = counts[0] + counts[1] + counts[2];
    r->ms_n = r->rep_n = 0;
    V3_FOR(m, B) {
      size_t present = 0, missing = 0, used = 0;
      V3_FOR(j, C) {
        size_t i = m * C + j;
        used += in->arm[i] != -2;
        if (in->arm[i] >= -1) {
          if (isfinite(y[i]))
            present++;
          else
            missing++;
        }
      }
      if (used && !present && !repeat)
        r->ms_n++;
      else
        r->rep_n += missing;
    }
    return;
  }
  V3_FOR(j, 3) coef[j] /= fmax(1, counts[j]);
  if (!counts[2])
    coef[2] = (coef[0] + coef[1]) / 2;
  V3_FOR(it, 7) {
    double a[9] = {0}, rhs[3] = {0}, v[9];
    r->mslog = r->ms_n = r->rep_n = r->observed = 0;
    V3_FOR(m, B) {
      double w[3] = {0}, err[3] = {0}, mu[18], soft[18];
      size_t arm[18], n = 0;
      int active = 0;
      V3_FOR(j, C) {
        size_t i = m * C + j;
        int label = in->arm[i];
        if (label == -2)
          continue;
        size_t t = label < 0 ? 2 : (size_t)label;
        mu[n] = coef[t];
        arm[n++] = t;
        if (label == -3 || !isfinite(y[i]))
          continue;
        double var =
            (t == 2 ? (in->poolvar ? in->poolvar[g] : r->resid) : r->resid) +
            (in->tech ? in->tech[g * N + i] : 0);
        double pr = 1 / fmax(var, 1e-10);
        w[t] += pr;
        err[t] += (y[i] - coef[t]) * pr;
        active = 1;
        r->observed++;
      }
      if (!n)
        continue;
      if (!active && !repeat) {
        double mean = bt_pool(mu, soft, n), x[3] = {0};
        V3_FOR(j, n) x[arm[j]] += soft[j] * in->slope;
        double variance =
            in->msvar + in->slope * in->slope * (r->tau + r->resid / n);
        bt_v3_drop drop =
            bt_v3_eval(d[0], in->intercept + in->slope * mean, variance);
        r->mslog += in->frailty * log(drop.q);
        r->ms_n++;
        bt_miss(a, rhs, x, drop, in->frailty);
        continue;
      }
      /* Joint clinical + bridge Woodbury inverse, retaining unknown pool mean.
       */
      double f = independent ? 0 : bt_cond(r->tau, w[0] + w[1] + w[2]);
      V3_FOR(j, 3) {
        rhs[j] += err[j] - w[j] * f * (err[0] + err[1] + err[2]);
        a[j * 3 + j] += w[j];
        V3_FOR(l, 3) a[j * 3 + l] -= f * w[j] * w[l];
      }
      V3_FOR(j, C) {
        size_t i = m * C + j;
        if (in->arm[i] < -1 || isfinite(y[i]))
          continue;
        size_t t = in->arm[i] == -1 ? 2 : (size_t)in->arm[i];
        double x[3] = {0};
        x[t] = 1;
        double var = t == 2 && in->poolvar ? in->poolvar[g] : r->resid;
        bt_miss(a, rhs, x,
                bt_v3_eval(d[active ? m + 1 : 0], coef[t],
                           var + r->tau + (in->tech ? in->tech[g * N + i] : 0)),
                1);
        r->rep_n++;
      }
    }
    if (!counts[2]) {
      a[2] = a[5] = a[6] = a[7] = rhs[2] = 0;
      a[8] = 1;
    }
    if (!bt_v3_inv(a, v, 3))
      return;
    double diff = 0;
    V3_FOR(j, 3) {
      double t = bt_v3_dot(v + 3 * j, rhs, 3);
      coef[j] += t;
      diff = fmax(diff, fabs(t));
    }
    r->delta = coef[1] - coef[0];
    r->se = sqrt(fmax(0, v[0] + v[4] - 2 * v[1]));
    if (diff < 1e-7)
      break;
  }
}
static inline int bt_fit(const bt_input *in, bt_row *rows, bt_v3_dpc *d,
                         int naive, int supplied) {
  size_t G = in->G, B = in->B, C = in->C;
  if (!G || !B || B > 4096 || !C || C > 18 ||
      G > SIZE_MAX / sizeof(double) / (B * C))
    return -1;
  V3_FOR(i, B * C) if (in->arm[i] < -3 || in->arm[i] > 1) return -1;
  if (!supplied) {
    bt_bins *rep = calloc(B, sizeof *rep);
    if (!rep)
      return -1;
    bt_calibrate(in, rep, d);
    free(rep);
  }
  memset(rows, 0, G * sizeof *rows);
  V3_PAR
  V3_FOR(g, G) bt_mom(in, g, rows + g);
  double tau = 0, res = 0, n = 0, df = 0;
  V3_FOR(g, G) {
    bt_row *r = rows + g;
    if (r->observed > 1) {
      tau += r->tau;
      n++;
    }
    res += r->resid * r->rep_n;
    df += r->rep_n;
  }
  tau = fmax(0, tau / fmax(1, n));
  res = fmax(1e-8, res / fmax(1, df));
  V3_PAR
  V3_FOR(g, G) {
    bt_row *r = rows + g;
    double h = fmax(0, r->observed - 1);
    r->tau = fmax(0, (h * r->tau + 5 * tau) / (h + 5));
    r->resid = (r->rep_n * r->resid + 5 * res) / (r->rep_n + 5);
    bt_gls(in, g, d, r, naive);
  }
  return 0;
}
/* Output columns are contiguous for direct use from R and Python.
   The reference test is asymptotic normal with BH over all rows. */
int ice_bridge_tmt_c(int G, int B, int C, const double *y, const int *arm,
                     const double *given, double *curves, double *out) {
  if (G < 1 || B < 1 || B > 4096 || C < 1 || C > 18)
    return -1;
  size_t gcount = G, n = (size_t)B * C;
  bt_row *rows = calloc(gcount, sizeof *rows);
  bt_v3_dpc *d = calloc((size_t)B + 1, sizeof *d);
  int rc = -1;
  if (!rows || !d)
    goto done;
  if (given)
    V3_FOR(j, (size_t)B + 1) {
      double a = given[3 * j], b = given[3 * j + 1], p = given[3 * j + 2];
      if (!isfinite(a) || !isfinite(b) || b < 0 || !(p > 0 && p <= 1))
        goto done;
      d[j] = (bt_v3_dpc){a, b, p};
    }
  bt_input in = {gcount, (size_t)B, (size_t)C, y, NULL, NULL, arm, 0, 0, 1, 1};
  rc = bt_fit(&in, rows, d, BT_FULL, given != NULL);
  if (rc)
    goto done;
  V3_FOR(j, (size_t)B + 1) {
    curves[3 * j] = d[j].a;
    curves[3 * j + 1] = d[j].b;
    curves[3 * j + 2] = d[j].pi;
  }
  V3_FOR(g, gcount) {
    bt_row r = rows[g];
    double active = 0, clinical = 0;
    V3_FOR(m, (size_t)B) {
      int hit = 0;
      V3_FOR(j, (size_t)C) {
        size_t i = m * C + j;
        if (arm[i] >= -1 && isfinite(y[g * n + i])) {
          hit = 1;
          clinical += arm[i] >= 0;
        }
      }
      active += hit;
    }
    int ok = r.se > 0 && isfinite(r.se) && isfinite(r.delta);
    double z = ok ? r.delta / r.se : 0;
    double vals[] = {
        r.delta, r.se,   INFINITY, z,        erfc(fabs(z) / sqrt(2.)),
        1,       1,      active,   clinical, !ok,
        r.ms_n,  r.rep_n};
    V3_FOR(j, 12u) out[j * gcount + g] = vals[j];
  }
  rc = bt_bh_adjust(out + 4 * gcount, G, out + 5 * gcount);
  memcpy(out + 6 * gcount, out + 5 * gcount, gcount * sizeof(double));
done:
  free(d);
  free(rows);
  return rc;
}
#undef V3_PAR
#undef V3_FOR
#endif
