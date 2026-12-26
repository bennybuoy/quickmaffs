/* QuickMAFFS proof carrier. No global fit state or shared random stream. */
#include "qm_proof_carrier.h"
#include <limits.h>
#include <stdarg.h>
#ifdef _OPENMP
#include <omp.h>
#endif
/* BEGIN PORTABLE */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846
/* Regularised incomplete beta, modified Lentz fraction on the short side. */
static double ibeta(double a, double b, double x) {
    if (x == 0 || x == 1)
        return x;
    if (!(a > 0 && b > 0 && x > 0 && x < 1))
        return NAN;
    int reverse = x > (a + 1) / (a + b + 2);
    if (reverse) {
        double t = a;
        a = b;
        b = t;
        x = 1 - x;
    }
    double h = 1 / (1 - (a + b) * x / (a + 1)), c = 1, d = h;
    for (int m = 1; m <= 10000; m++) {
        double t = a + 2 * m;
        for (int j = 0; j < 2; j++) {
            double u = j ? -(a + m) * (a + b + m) * x / (t * (t + 1)) : m * (b - m) * x / ((t - 1) * t);
            c = 1 + u / c;
            d = 1 + u * d;
            if (fabs(c) < 1e-290)
                c = 1e-290;
            if (fabs(d) < 1e-290)
                d = 1e-290;
            d = 1 / d;
            h *= c * d;
            if (j && fabs(c * d - 1) < 4 * DBL_EPSILON) {
                double value =
                    exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log1p(-x)) * h / a;
                return reverse ? 1 - value : value;
            }
        }
    }
    return NAN;
}
static double tail(double t, double df) {
    double q = 0.5 * ibeta(df / 2, 0.5, df / (df + t * t));
    return t < 0 ? 1 - q : q;
}
static double treat(double b, double s, double df, double tau) {
    double p = tail((fabs(b) - tau) / s, df) + tail((fabs(b) + tau) / s, df);
    return isfinite(p) ? fmin(1, p) : p;
}
static int order(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *x, int n) {
    qsort(x, n, sizeof(double), order);
    return x[n / 2] / 2 + x[(n - 1) / 2] / 2;
}
static const uint32_t rounds[] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
    0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
    0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0xfc19dc6u,  0x240ca1ccu, 0x2de92c6fu,
    0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x6ca6351u,  0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
    0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
    0xc67178f2u};
static const uint32_t initial[] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
static uint32_t rot(uint32_t v, int n) { return (v >> n) | (v << (32 - n)); }
static void sha(const void *data, size_t n, char hex[65]) {
    const unsigned char *p = data;
    uint32_t state[8];
    memcpy(state, initial, sizeof state);
    size_t total = (n + 72) / 64 * 64;
    for (size_t pos = 0; pos < total; pos += 64) {
        uint32_t w[64] = {0};
        for (size_t i = 0; i < 64; i++) {
            size_t k = pos + i;
            unsigned char byte = k < n    ? p[k]
                                 : k == n ? 128
                                 : k >= total - 8
                                     ? (unsigned char)(((uint64_t)n * 8) >> (8 * (total - 1 - k)))
                                     : 0;
            w[i / 4] = (w[i / 4] << 8) | byte;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3], e = state[4], f = state[5],
                 g = state[6], h = state[7];
        for (int i = 0; i < 64; i++) {
            if (i >= 16) {
                uint32_t x = w[i - 15], y = w[i - 2];
                w[i] = w[i - 16] + (rot(x, 7) ^ rot(x, 18) ^ (x >> 3)) + w[i - 7] +
                       (rot(y, 17) ^ rot(y, 19) ^ (y >> 10));
            }
            uint32_t t =
                h + (rot(e, 6) ^ rot(e, 11) ^ rot(e, 25)) + ((e & f) ^ (~e & g)) + rounds[i] + w[i];
            uint32_t u = (rot(a, 2) ^ rot(a, 13) ^ rot(a, 22)) + ((a & b) ^ (b & c) ^ (c & a));
            h = g;
            g = f;
            f = e;
            e = d + t;
            d = c;
            c = b;
            b = a;
            a = t + u;
        }
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }
    for (int i = 0; i < 8; i++)
        snprintf(hex + 8 * i, 9, "%08x", (unsigned)state[i]);
}
/* Projecting an exactly fitted row leaves roundoff of order eps * n.
 * Use the centred, weighted response as the scale, including in replay. */
static int residual_ok(double ss, double norm2, int n) {
    double tol = 64 * DBL_EPSILON * n;
    return isfinite(ss) && ss > tol * tol * norm2;
}

/* Compare cross-products before rounding either arm mean. The denominator
 * matters when a missingness mask changes the active arm sizes. */
static long double arm_difference(long double u, long double v, int n0, int n1) {
    return n0 && n1 ? fabsl(u * n1 - v * n0) / ((long double)n0 * n1) : 0;
}
static int score_order(const void *a, const void *b) {
    long double x = *(const long double *)a, y = *(const long double *)b;
    return (x > y) - (x < y);
}
/* Inclusive upper tail. Keep the sort strictly ordered, applying the same
 * binary64 roundoff allowance as Base R only at the comparison boundary. */
static double right_tail(const long double *sorted, int n, long double x, long double tol) {
    int l = 0, r = n;
    while (l < r) {
        int m = (l + r) / 2;
        if (sorted[m] < x - tol)
            l = m + 1;
        else
            r = m;
    }
    return (n - l) / (double)n;
}
/* END PORTABLE */
typedef qm_data_v2 Data;
typedef qm_proof_options_v2 Opt;
typedef qm_fingerprint_v2 FP;
typedef qm_fit_v2 Fit;
typedef qm_certificate_v2 Cert;
void qm_proof_defaults(Opt *o) {
    if (o)
        *o = (Opt){QM_PROOF_ABI_VERSION,
                   sizeof(Opt),
                   .05,
                   .001,
                   0,
                   0,
                   0,
                   1,
                   .065,
                   1,
                   256,
                   4096,
                   4,
                   20,
                   0,
                   2,
                   0};
}
double qm_binomial_tail(int k, int n, double p) {
    if (n < 0 || !(p >= 0 && p <= 1))
        return NAN;
    return k <= 0 ? 1 : k > n ? 0 : ibeta(k, n - k + 1, p);
}
static double quantile(double a, double b, double prob) {
    double lo = 0, hi = 1;
    for (int i = 0; i < 60; i++) {
        double m = (lo + hi) / 2, u = ibeta(a, b, m);
        if (!isfinite(u))
            return NAN;
        if (u < prob)
            lo = m;
        else
            hi = m;
    }
    return (lo + hi) / 2;
}

/* Integrate in z=sqrt(k)*log(U/df), k=df/2. This resolves the density
 * peak even for high df. Omitted tails bounded by gamma Chernoff bounds. */
typedef struct {
    double k, norm, s, g, a, b, err;
} Quad;
static double integrand(Quad *q, double z) {
    double x = z / sqrt(q->k), v = hypot(q->s * exp(-x / 2), q->g) * sqrt(2);
    return .5 * (erfc(q->a / v) + erfc(q->b / v)) * exp(q->norm + q->k * (x - expm1(x)));
}
static double adaptive(Quad *q, double x, double y, double a, double b, double c, double tol,
                       int depth) {
    double m = (x + y) / 2, l = integrand(q, (x + m) / 2), r = integrand(q, (y + m) / 2);
    double whole = (a + 4 * b + c) * (y - x) / 6, half = (a + 4 * l + 2 * b + 4 * r + c) * (y - x) / 12;
    double delta = (half - whole) / 15;
    if (!isfinite(delta) || depth == 0)
        return NAN;
    if (fabs(delta) <= tol) {
        q->err += fabs(delta);
        return half + delta;
    }
    return adaptive(q, x, m, a, l, b, tol / 2, depth - 1) +
           adaptive(q, m, y, b, r, c, tol / 2, depth - 1);
}
static double convolution(Quad *q, double g) {
    q->g = g;
    q->err = 0;
    double l = -12, r = 12;
    while (q->k * (l / sqrt(q->k) - expm1(l / sqrt(q->k))) > -40)
        l *= 2;
    double a = adaptive(q, l, 0, integrand(q, l), integrand(q, l / 2), integrand(q, 0), 2e-14, 28);
    double b = adaptive(q, 0, r, integrand(q, 0), integrand(q, r / 2), integrand(q, r), 2e-14, 28);
    q->err += 2 * exp(-40);
    return a + b;
}
int qm_sensitivity(double effect, double s, double df, double tau, double alpha, double *lo, double *hi,
                   double *err) {
    if (!lo || !hi || !err || !(s > 0 && df >= 1 && tau >= 0 && alpha > 0 && alpha < 1) ||
        !isfinite(fabs(effect) + s + df + tau))
        return QM_PROOF_EINVAL;
    double d = fabs(effect), k = df / 2;
    *lo = *hi = *err = 0;
    double zero = treat(d, s, df, tau);
    if (!isfinite(zero))
        return QM_PROOF_ENUMERIC;
    if (d <= tau || zero >= alpha)
        return 0;
    Quad q = {k, (k - .5) * log(k) - k - lgamma(k), s, 0, d - tau, d + tau, 0};
    *hi = fmax(fmax(d, s), 1e-8);
    for (int i = 0; i < 1024; i++) {
        double p = convolution(&q, *hi);
        if (!isfinite(p) || !isfinite(*hi))
            return QM_PROOF_ENUMERIC;
        if (p >= alpha)
            break;
        *hi *= 2;
        if (i == 1023)
            return QM_PROOF_ENUMERIC;
    }
    for (int i = 0; i < 120; i++) {
        double m = (*lo + *hi) / 2, p = convolution(&q, m);
        if (!isfinite(p))
            return QM_PROOF_ENUMERIC;
        *err = fmax(*err, q.err);
        if (p < alpha)
            *lo = m;
        else
            *hi = m;
        if (*hi - *lo <= 1e-10 * (*hi))
            return 0;
    }
    return QM_PROOF_ENUMERIC;
}

typedef struct Design {
    struct Design *next;
    int n, p, rank, df, count, delete_fail, fragile;
    int reference;
    double level;
    double *u, *v, *a, *w, *h;
    double error, condition, positive, negative, share, leverage, cluster, pairs, variance;
    const char *reason;
} Design;
typedef struct {
    Design *design;
    double detection, var, effect, spike;
    int suspect;
} Row;
struct qm_fingerprint_v2 {
    const Data *input, *data;
    Data crossed;
    Opt options;
    Design **cache, *base;
    Row *rows;
    double *sums, integer, zeros, minimum, maximum, drift, drift_lo, drift_hi;
    double min_pair, spectral, threshold, split, hetero_p, slope, drop[2], depletion;
    size_t missing, negative;
    int regime, regimes, latent, alarms, masks, valid, controls, repeated, supported, eligible, warning;
    const char *family, *route, *reason;
};
typedef struct {
    double effect, var, se, df, p, q, rv, prior, d0;
    int ok;
} Result;
struct qm_fit_v2 {
    const FP *fp;
    Result *rows;
    double *witness;
    int valid;
};
struct qm_certificate_v2 {
    const Fit *fit;
    double fpr, low, high, fwer, masked, gc, parametric;
    int param_status;
    int status, exact, b, hits;
    uint8_t *labels;
    int *sample, *strict, *ties;
};
static void release(Design *s) {
    if (s) {
        free(s->u);
        free(s->v);
        free(s->a);
        free(s->w);
        free(s->h);
        free(s);
    }
}
#define BUCKETS 257
void qm_fingerprint_free(FP *f) {
    if (!f)
        return;
    if (f->cache)
        for (int i = 0; i < BUCKETS; i++) {
            Design *s = f->cache[i];
            while (s) {
                Design *n = s->next;
                release(s);
                s = n;
            }
        }
    free(f->cache);
    free(f->rows);
    free(f->sums);
    free(f);
}
void qm_fit_free(Fit *f) {
    if (f) {
        free(f->rows);
        free(f->witness);
        free(f);
    }
}
void qm_certificate_free(Cert *c) {
    if (c) {
        free(c->labels);
        free(c->sample);
        free(c->strict);
        free(c->ties);
        free(c);
    }
}
static int unit(const Data *d, int i) { return d->unit ? d->unit[i] : i; }
static double weight(const Data *d, int i) { return d->weight ? d->weight[i] : 1; }
static int seen(const Data *d, size_t j) {
    return (!d->observed || d->observed[j]) && isfinite(d->Y[j]);
}
static int active(const Data *d, int g, int i) {
    return weight(d, i) > 0 && (g < 0 || seen(d, g * d->N + i));
}
static double val(const Data *d, int g, int i) {
    return d->Y[g * d->N + i] - ((d->offset && d->family != QM_PROOF_COUNT) ? d->offset[i] : 0);
}
static double dot(const double *a, const double *b, int n) {
    double s = 0;
    for (int i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}
static int root(int *a, int x) {
    while (a[x] != x) {
        a[x] = a[a[x]];
        x = a[x];
    }
    return x;
}
static int connected(const Data *d, const Design *s, int skip, int *parent) {
    int n = s->n;
    for (int i = 0; i < 2 * n + 2; i++)
        parent[i] = i;
    for (int i = 0; i < n; i++)
        if (i != skip && s->w[i]) {
            int j = d->arm[i] < 0 ? 2 + d->bridge_pool[i] : d->arm[i];
            parent[root(parent, j)] = root(parent, n + 2 + d->plex[i]);
        }
    return root(parent, 0) == root(parent, 1);
}
/* Column-major one-sided Jacobi, retaining the right basis for reduced fits.
 * Never form the design Gram matrix to decide rank. */
static int decompose(const Data *d, const Opt *o, Design *s, int check) {
    int n = s->n, p = s->p;
    double *u = s->u = calloc((size_t)n * p, sizeof(double)),
           *v = s->v = calloc((size_t)p * p, sizeof(double));
    double *a = s->a = calloc(n, sizeof(double)), *h = s->h = calloc(n, sizeof(double));
    double *tmp = calloc(4 * p + 4 * n, sizeof(double));
    if (!tmp || !u || !v || !a || !h) {
        free(tmp);
        return QM_PROOF_ENOMEM;
    }
    double *b = tmp, *scale = b + p, *sig = scale + p, *res = sig + p, *pos = res + p, *neg = pos + n,
           *z = neg + n, *y = z + n;
    double norm = 0;
    for (int i = 0; i < n; i++)
        s->count += s->w[i] > 0;
    for (int j = 0; j < p; j++) {
        v[j * p + j] = 1;
        for (int i = 0; i < n; i++)
            if (s->w[i])
                scale[j] = fmax(scale[j], fabs(d->X[i * p + j]));
        if (!scale[j]) {
            if (d->C[j])
                s->reason = "CONTRAST_ALIASED";
            scale[j] = 1;
        }
        for (int i = 0; i < n; i++)
            if (s->w[i])
                u[j * n + i] = (d->X[i * p + j] / scale[j]) * s->w[i];
        res[j] = b[j] = d->C[j] / scale[j];
        norm = hypot(norm, b[j]);
    }
    if (!norm)
        s->reason = "INVALID_CONTRAST";
    for (int sweep = 0; sweep < 100; sweep++) {
        int changed = 0;
        for (int j = 0; j < p; j++)
            for (int k = j + 1; k < p; k++) {
                double *x = u + j * n, *q = u + k * n, xx = dot(x, x, n), yy = dot(q, q, n),
                       xy = dot(x, q, n);
                if (fabs(xy) <= 8 * DBL_EPSILON * sqrt(xx) * sqrt(yy) || fmin(xx, yy) < DBL_MIN)
                    continue;
                double t = (yy - xx) / (2 * xy);
                t = copysign(1, t) / (fabs(t) + hypot(1, t));
                double co = 1 / hypot(1, t), si = t * co;
                for (int i = 0; i < n; i++) {
                    double r = x[i];
                    x[i] = co * r - si * q[i];
                    q[i] = si * r + co * q[i];
                }
                for (int i = 0; i < p; i++) {
                    double r = v[j * p + i];
                    v[j * p + i] = co * r - si * v[k * p + i];
                    v[k * p + i] = si * r + co * v[k * p + i];
                }
                changed++;
            }
        if (!changed)
            break;
        if (sweep == 99)
            s->reason = "NUMERICAL_RANK_AMBIGUOUS";
    }
    double top = 0;
    for (int j = 0; j < p; j++) {
        sig[j] = sqrt(dot(u + j * n, u + j * n, n));
        top = fmax(top, sig[j]);
    }
    double cut = 1e-10 * fmax(s->count, p) * top;
    for (int j = 0; j < p; j++) {
        if (top && fabs(sig[j] - cut) <= 64 * DBL_EPSILON * top)
            s->reason = "NUMERICAL_RANK_AMBIGUOUS";
        if (sig[j] <= cut)
            continue;
        int r = s->rank++;
        double t = dot(v + j * p, b, p);
        for (int i = 0; i < p; i++) {
            res[i] -= t * v[j * p + i];
            v[r * p + i] = v[j * p + i] / scale[i] / sig[j];
        }
        t /= sig[j];
        s->variance += t * t;
        s->condition = fmax(s->condition, top / sig[j]);
        for (int i = 0; i < n; i++) {
            double x = u[r * n + i] = u[j * n + i] / sig[j];
            h[i] += x * x;
            a[i] += s->w[i] * x * t;
        }
    }
    s->df = s->count - s->rank;
    for (int i = 0; i < p; i++)
        s->error = hypot(s->error, res[i]);
    if (norm)
        s->error /= norm;
    if (!isfinite(norm + s->error + s->variance + top))
        s->reason = "NUMERICAL_RANK_AMBIGUOUS";
    if (!s->reason && !s->rank)
        s->reason = "NO_INFORMATION";
    if (!s->reason && s->error > 1e-7)
        s->reason = "CONTRAST_ALIASED";
    if (!check || s->reason) {
        free(tmp);
        return 0;
    }
    if (s->df < (int)o->min_residual_df)
        s->reason = "INSUFFICIENT_RESIDUAL_DF";
    double plus = 0, minus = 0, pair = 0, pair2 = 0;
    for (int i = 0; i < n; i++) {
        int k = unit(d, i);
        pos[k] += fmax(0, a[i]);
        neg[k] += fmax(0, -a[i]);
        plus += fmax(0, a[i]);
        minus += fmax(0, -a[i]);
        s->leverage = fmax(s->leverage, h[i]);
        z[k] += h[i];
        y[k]++;
    }
    for (int k = 0; k < n; k++)
        if (y[k]) {
            double vmin = fmin(pos[k], neg[k]);
            pair += vmin;
            pair2 += vmin * vmin;
            if (plus)
                s->share = fmax(s->share, pos[k] / plus);
            if (minus)
                s->share = fmax(s->share, neg[k] / minus);
            if (y[k] == 1)
                s->cluster = fmax(s->cluster, z[k]);
            else {
                /* Largest eigenvalue of U_unit' U_unit via cyclic Jacobi. */
                int r = s->rank;
                double *m = calloc((size_t)r * r, sizeof(double));
                if (!m) {
                    free(tmp);
                    return QM_PROOF_ENOMEM;
                }
                for (int i = 0; i < n; i++)
                    if (unit(d, i) == k)
                        for (int j = 0; j < r; j++)
                            for (int l = 0; l < r; l++)
                                m[j * r + l] += u[j * n + i] * u[l * n + i];
                for (int it = 0; it < 50; it++) {
                    int swaps = 0;
                    for (int j = 0; j < r; j++)
                        for (int l = j + 1; l < r; l++) {
                            double off = m[j * r + l];
                            if (fabs(off) < 1e-14)
                                continue;
                            double t = (m[l * r + l] - m[j * r + j]) / (2 * off);
                            t = copysign(1, t) / (fabs(t) + hypot(1, t));
                            double c = 1 / hypot(1, t);
                            for (int i = 0; i < r; i++)
                                if (i != j && i != l) {
                                    double x = m[i * r + j], q = m[i * r + l];
                                    m[i * r + j] = m[j * r + i] = c * (x - t * q);
                                    m[i * r + l] = m[l * r + i] = c * (q + t * x);
                                }
                            m[j * r + j] -= t * off;
                            m[l * r + l] += t * off;
                            m[j * r + l] = m[l * r + j] = 0;
                            swaps++;
                        }
                    if (!swaps)
                        break;
                }
                for (int j = 0; j < r; j++)
                    s->cluster = fmax(s->cluster, m[j * r + j]);
                free(m);
            }
            /* trace(H_uu)<1 guarantees that deletion preserves rank. */
            if (z[k] >= 1 - 1e-8 || s->condition > 1e4) {
                Design *sub = calloc(1, sizeof *sub);
                if (!sub) {
                    free(tmp);
                    return QM_PROOF_ENOMEM;
                }
                sub->n = n;
                sub->p = p;
                sub->w = calloc(n, sizeof(double));
                if (!sub->w) {
                    release(sub);
                    free(tmp);
                    return QM_PROOF_ENOMEM;
                }
                for (int i = 0; i < n; i++)
                    if (unit(d, i) != k)
                        sub->w[i] = s->w[i];
                int rc = decompose(d, o, sub, 0);
                s->delete_fail |= sub->reason != NULL;
                release(sub);
                if (rc) {
                    free(tmp);
                    return rc;
                }
            }
        }
    s->pairs = pair2 ? pair * pair / pair2 : 0;
    s->positive = plus ? plus * plus / dot(pos, pos, n) : 0;
    s->negative = minus ? minus * minus / dot(neg, neg, n) : 0;
    if (!s->reason && s->delete_fail)
        s->reason = "SINGLE_UNIT_IDENTIFICATION";
    if (!s->reason &&
        (s->share > .8 || (plus && s->positive < 2 - 1e-9) || (minus && s->negative < 2 - 1e-9)))
        s->reason = "INSUFFICIENT_SUPPORT";
    free(tmp);
    return 0;
}
static int design(FP *f, const Opt *o, int g, Design **out) {
    const Data *d = f->data;
    int n = d->N, key = 0;
    for (int i = 0; i < n; i++)
        key = (key * 31 + active(d, g, i)) % BUCKETS;
    for (Design *s = f->cache[key]; s; s = s->next) {
        int i = 0;
        while (i < n && (s->w[i] != 0) == active(d, g, i))
            i++;
        if (i == n) {
            *out = s;
            return 0;
        }
    }
    Design *s = calloc(1, sizeof *s);
    if (!s)
        return QM_PROOF_ENOMEM;
    s->next = f->cache[key];
    f->cache[key] = s;
    f->masks++;
    s->n = n;
    s->p = d->P;
    s->w = calloc(n, sizeof(double));
    if (!s->w)
        return QM_PROOF_ENOMEM;
    for (int i = 0; i < n; i++)
        if (active(d, g, i))
            s->w[i] = sqrt(weight(d, i));
    int rc = decompose(d, o, s, 1);
    if (rc)
        return rc;
    /* Test the weighted constant against the retained left singular basis.
     * The contrast dual sums to c' b_1 for every X b_1 = 1. */
    s->reference = -1;
    if (!s->reason) {
        double *r = malloc(n * sizeof(double));
        if (!r)
            return QM_PROOF_ENOMEM;
        memcpy(r, s->w, n * sizeof(double));
        for (int j = 0; j < s->rank; j++) {
            const double *u = s->u + j * n;
            double t = dot(u, r, n);
            for (int i = 0; i < n; i++)
                r[i] -= t * u[i];
        }
        if (dot(r, r, n) <= 1e-22 * dot(s->w, s->w, n)) {
            double size = 0;
            for (int i = 0; i < n; i++) {
                if (s->reference < 0 && s->w[i])
                    s->reference = i;
                s->level += s->a[i];
                size += fabs(s->a[i]);
            }
            if (fabs(s->level) <= 1e-11 * size)
                s->level = 0;
        }
        free(r);
    }
    if (d->plex) {
        int *parent = calloc(2 * n + 2, sizeof(int));
        if (!parent)
            return QM_PROOF_ENOMEM;
        if (!connected(d, s, -1, parent))
            s->reason = "BRIDGE_COLLAPSE";
        else
            for (int i = 0; i < n; i++)
                if (s->w[i] && !connected(d, s, i, parent)) {
                    s->fragile = 1;
                    break;
                }
        free(parent);
    }
    *out = s;
    return 0;
}
static double residual(const Data *d, const Design *s, int g, double *e, double *effect) {
    int n = s->n;
    double ref = s->reference < 0 ? 0 : val(d, g, s->reference);
    double estimate = ref * s->level;
    for (int i = 0; i < n; i++) {
        double y = s->w[i] ? val(d, g, i) - ref : 0;
        e[i] = s->w[i] * y;
        estimate += s->a[i] * y;
    }
    if (effect)
        *effect = estimate;
    double norm2 = dot(e, e, n);
    for (int j = 0; j < s->rank; j++) {
        double t = dot(e, s->u + j * n, n);
        for (int i = 0; i < n; i++)
            e[i] -= t * s->u[j * n + i];
    }
    double ss = dot(e, e, n);
    return residual_ok(ss, norm2, s->count) ? ss : 0;
}
int qm_latent_status(const FP *f) { return f ? f->latent : QM_PROOF_EINVAL; }
static int latent(FP *f, const Opt *o) {
    const Data *d = f->data;
    Design *s = f->base;
    f->latent = QM_PROOF_UNKNOWN;
    f->min_pair = 1;
    if (!d->controls || s->reason || s->df < 2 || d->family != QM_PROOF_LOG || f->missing ||
        !(d->flags & QM_PROOF_SPHERICAL))
        return 0;
    int n = s->n, m = 0, L = 0, rc = 0;
    double *S = calloc((size_t)n * n, sizeof(double)), *e = calloc(n, sizeof(double));
    int *K = calloc((size_t)n * n, sizeof(int));
    if (!S || !K || !e) {
        rc = QM_PROOF_ENOMEM;
        goto done;
    }
    for (int i = 0; i < n; i++)
        if (s->w[i] && s->h[i] < 1 - 1e-12)
            for (int j = 0; j < i; j++)
                if (s->w[j] && s->h[j] < 1 - 1e-12)
                    L++;
    if (!L)
        goto done;
    for (int g = 0; g < (int)d->G; g++)
        if (d->controls[g]) {
            double r = residual(d, s, g, e, NULL);
            if (!(r > 0 && isfinite(r)))
                goto done;
            m++;
            for (int i = 0; i < n; i++) {
                if (s->w[i] && s->h[i] < 1 - 1e-12 && e[i] == 0)
                    goto done;
                for (int j = 0; j <= i; j++) {
                    S[i * n + j] += e[i] * e[j] / r;
                    K[i * n + j] += (e[i] > 0) == (e[j] > 0);
                }
            }
        }
    if (m < 2)
        goto done;
    f->controls = m;
    double alpha = o->latent_alpha / 2, df = s->df, comb = m * (m - 1.) / 2, trace = 0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j <= i; j++) {
            trace += (1 + (i != j)) * S[i * n + j] * S[i * n + j];
            if (i == j || !s->w[i] || !s->w[j] || s->h[i] >= 1 - 1e-12 || s->h[j] >= 1 - 1e-12)
                continue;
            double rho = 0;
            for (int r = 0; r < s->rank; r++)
                rho -= s->u[r * n + i] * s->u[r * n + j];
            rho /= sqrt((1 - s->h[i]) * (1 - s->h[j]));
            if (fabs(rho) >= 1 - 1e-12)
                goto done;
            double prob = qm_binomial_tail(K[i * n + j], m, .5 + asin(rho) / PI);
            if (!isfinite(prob)) {
                f->latent = QM_PROOF_NUMERICAL_FAILURE;
                goto done;
            }
            f->min_pair = fmin(f->min_pair, prob);
            f->alarms += prob <= alpha / L;
        }
    f->spectral = (trace - m) / 2;
    f->threshold = comb / df + sqrt(comb * 2 * (df - 1) / (df * df * (df + 2)) * (1 - alpha) / alpha);
    f->latent = f->alarms || f->spectral > f->threshold ? QM_PROOF_DETECTED : QM_PROOF_CLEAR;
done:
    free(S);
    free(K);
    free(e);
    return rc;
}
/* Fixed sample intercepts, common missingness slope. Exclude the entire
 * biological unit from its own reference abundance. */
static int missingness(FP *f) {
    const Data *d = f->data;
    int n = d->N, G = d->G;
    double *mem = calloc(6 * n, sizeof(double));
    if (!mem)
        return QM_PROOF_ENOMEM;
    double *ref = mem, *cnt = ref + n, *a = cnt + n, *score = a + n, *info = score + n,
           *cross = info + n;
    double b = 0;
    for (int it = 0; it < 30; it++) {
        double sb = 0, ib = 0, sy = 0, sm = 0, sym = 0, num = 0;
        memset(score, 0, 3 * n * sizeof(double));
        for (int g = 0; g < G; g++) {
            double total = 0, k = 0;
            memset(ref, 0, 2 * n * sizeof(double));
            for (int i = 0; i < n; i++)
                if (active(d, g, i)) {
                    total += val(d, g, i);
                    k++;
                    ref[unit(d, i)] += val(d, g, i);
                    cnt[unit(d, i)]++;
                }
            for (int i = 0; i < n; i++)
                if (weight(d, i) && k > cnt[unit(d, i)]) {
                    double m = (total - ref[unit(d, i)]) / (k - cnt[unit(d, i)]);
                    double p = 1 / (1 + exp(-a[i] - b * m)), v = p * (1 - p), y = active(d, g, i);
                    score[i] += y - p;
                    info[i] += v;
                    cross[i] += v * m;
                    sb += m * (y - p);
                    ib += m * m * v;
                    sy += y;
                    sm += m;
                    sym += m * y;
                    num++;
                }
        }
        if (sy > 0 && num > sy)
            f->depletion = sym / sy - (sm - sym) / (num - sy);
        for (int i = 0; i < n; i++)
            if (info[i] > 0) {
                sb -= cross[i] * score[i] / info[i];
                ib -= cross[i] * cross[i] / info[i];
            }
        if (!(ib > 1e-10))
            break;
        double step = sb / ib;
        b += step;
        for (int i = 0; i < n; i++)
            if (info[i] > 0)
                a[i] += (score[i] - step * cross[i]) / info[i];
        if (fabs(step) < 1e-8) {
            f->slope = b;
            break;
        }
    }
    free(mem);
    return 0;
}
static int drift(FP *f, const Opt *o) {
    const Data *d = f->data;
    int n = d->N;
    if (!d->anchors || d->family != QM_PROOF_COUNT || f->base->reason)
        return 0;
    double *x = calloc(n, sizeof(double));
    if (!x)
        return QM_PROOF_ENOMEM;
    for (int i = 0; i < n; i++) {
        for (int g = 0; g < (int)d->G; g++)
            if (d->anchors[g] && active(d, g, i))
                x[i] += val(d, g, i);
        if (!(x[i] > 0 && f->sums[i] > 0)) {
            free(x);
            return 0;
        }
        x[i] = log2(f->sums[i] / x[i]);
    }
    f->drift = dot(f->base->a, x, n);
    f->drift_lo = INFINITY;
    f->drift_hi = -INFINITY;
    for (int i = 0; i < n; i++) {
        Design *sub = calloc(1, sizeof *sub);
        if (!sub) {
            free(x);
            return QM_PROOF_ENOMEM;
        }
        sub->n = n;
        sub->p = d->P;
        sub->w = calloc(n, sizeof(double));
        if (!sub->w) {
            release(sub);
            free(x);
            return QM_PROOF_ENOMEM;
        }
        for (int j = 0; j < n; j++)
            if (unit(d, i) != unit(d, j))
                sub->w[j] = f->base->w[j];
        int rc = decompose(d, o, sub, 0);
        if (!rc && !sub->reason) {
            double v = dot(sub->a, x, n);
            f->drift_lo = fmin(f->drift_lo, v);
            f->drift_hi = fmax(f->drift_hi, v);
        }
        release(sub);
        if (rc) {
            free(x);
            return rc;
        }
    }
    free(x);
    return 0;
}
static void regimes(FP *f, double *x, int k) {
    f->hetero_p = NAN;
    f->split = NAN;
    if (k < 2)
        return;
    double df = f->base->df;
    qsort(x, k, sizeof(double), order);
    /* Equal-df stratum: the extreme ratio attains the smallest F tail. */
    double p = ibeta(df / 2, df / 2, x[0] / (x[0] + x[k - 1]));
    if (!isfinite(p))
        return;
    f->hetero_p = fmin(1, p * k * (k - 1.));
    f->regimes = f->hetero_p <= .05;
    double sum = 0, partial = 0, best = -1;
    for (int i = 0; i < k; i++)
        sum += log(x[i]);
    for (int i = 1; i < k; i++) {
        partial += log(x[i - 1]);
        double score = partial * partial / i + (sum - partial) * (sum - partial) / (k - i);
        if (score > best) {
            best = score;
            f->split = sqrt(x[i - 1]) * sqrt(x[i]);
        }
    }
}
static int basic(const Data *d, const Opt *o) {
    if (!d || !o || d->abi_version != QM_PROOF_ABI_VERSION || o->abi_version != QM_PROOF_ABI_VERSION ||
        d->struct_size != sizeof *d || o->struct_size != sizeof *o || !d->X || !d->Y || !d->C || !d->G ||
        !d->N || !d->P || d->family > QM_PROOF_CENSORED || d->estimand > QM_PROOF_ABSOLUTE ||
        d->assignment > QM_PROOF_CLUSTER || d->topology > QM_PROOF_SPATIAL ||
        (d->plex && !d->bridge_pool &&
         (d->topology != QM_PROOF_CROSSED || d->family != QM_PROOF_LOG || d->batch)) ||
        (d->bridge_pool && (!d->plex || !d->arm)) ||
        !(o->alpha > 0 && o->alpha < 1 && o->latent_alpha > 0 && o->latent_alpha < 1 && o->tau >= 0 &&
          o->gamma_scale >= 0 && o->rv_fraction >= 0 && o->fpr_limit > 0 && o->fpr_limit < 1) ||
        !isfinite(o->tau + o->gamma_scale + fabs(o->mu_scale_shift) + o->rv_fraction) ||
        o->min_residual_df < 4 || o->min_residual_df > INT_MAX || o->n_threads > 1024 ||
        o->requested_scope > 4)
        return QM_PROOF_EINVAL;
    if (d->Q != 1 || d->flags & ~31ULL || o->flags || o->gamma_scale != 0 || d->metadata_bytes)
        return QM_PROOF_EUNSUPPORTED;
    if (d->G > INT_MAX || d->N > 32768 || d->P > 4096 || d->G > SIZE_MAX / sizeof(Row) ||
        d->G > SIZE_MAX / 8 / d->N || d->coord_dim > SIZE_MAX / 8 / d->N ||
        d->z_dim > SIZE_MAX / 8 / d->N || o->permutations > 1000000 || o->enumeration_limit > 1000000 ||
        d->metadata_bytes > INT_MAX || (d->metadata_bytes && !d->metadata))
        return QM_PROOF_ESIZE;
    return 0;
}
/* The proof stream encodes arm 1 minus arm 0. Its dual must be the
 * signed within-arm averaging weights in any basis, including cell means. */
static int two_arm(const Data *d, const Design *s) {
    if (!d->arm || s->rank != 2 || s->reference < 0 || s->level != 0)
        return 0;
    double total[2] = {0};
    for (int i = 0; i < s->n; i++) {
        if (d->arm[i] < 0 || d->arm[i] > 1)
            return 0;
        total[d->arm[i]] += weight(d, i);
    }
    if (!total[0] || !total[1])
        return 0;
    for (int i = 0; i < s->n; i++) {
        int a = d->arm[i];
        double expected = (a ? 1 : -1) * weight(d, i) / total[a];
        if (fabs(s->a[i] - expected) > 1e-11 * fabs(expected))
            return 0;
    }
    return 1;
}
static int levels21(const int32_t *,int);
static int arm_direction21(const Data *d);
static void route(FP *f) {
    const Data *d = f->data;
    f->route = "REFUSE";
    if (f->reason)
        return;
    if (f->base->reason) {
        f->reason = f->base->reason;
        return;
    }
    if (!f->valid) {
        f->reason = f->rows[0].design->reason;
        return;
    }
    if (f->latent == QM_PROOF_DETECTED && !d->unit) {
        f->route = "REFUSE_PENDING_UNIT_METADATA";
        f->reason = "RESIDUAL_DEPENDENCE";
        return;
    }
    if (d->flags & QM_PROOF_LEAKAGE) {
        f->reason = f->route = "REFUSE_SELECTION_LEAKAGE";
        return;
    }
    if (d->estimand == QM_PROOF_ABSOLUTE && !isfinite(f->drift)) {
        f->reason = "ABSOLUTE_SCALE_UNIDENTIFIED";
        return;
    }
    if (f->missing && d->family != QM_PROOF_CENSORED && !d->plex) {
        f->reason = "MISSING_UNKNOWN";
        return;
    }
    if (d->family == QM_PROOF_AUTO) {
        f->reason = f->integer == 1 ? "AMBIGUOUS_INTEGER" : "FAMILY_UNKNOWN";
        return;
    }
    if (d->topology == QM_PROOF_SPATIAL || d->coords)
        f->route = "SPATIAL_REML";
    else if (d->plex)
        f->route = "BRIDGE_TMT_DPC";
    else if (d->family == QM_PROOF_CENSORED) {
        f->route = "TOBIT";
        f->supported = two_arm(d, f->base) && d->dpc && !d->weight && !d->offset && !f->repeated &&
                       d->topology == QM_PROOF_INDEPENDENT;
    } else if (d->topology == QM_PROOF_CROSSED)
        f->route = "CROSSED_GLMM_EB";
    else if (d->topology == QM_PROOF_REPEATED)
        f->route = "GLMM_EB";
    else if (d->family == QM_PROOF_COUNT)
        f->route = d->estimand == QM_PROOF_GEOMETRIC ? "LOG_WLS_HUBER_EB" : "NB_HUBER_ROBUST_EB";
    else {
        f->route = "CONTINUOUS_WLS_ROBUST_EB";
        f->supported = !f->repeated && !d->coords && !d->Z;
    }
    /* Keep unlabelled observational diagnostics on the v2.0 path. */
    if (!d->coords && !d->Z && !d->plex && !f->missing && d->P <= 64 && d->arm && d->unit &&
        f->base->rank == (int)d->P && (d->assignment || (d->flags & QM_PROOF_SELECTION_DECLARED))) {
        if (d->family == QM_PROOF_COUNT && d->estimand == QM_PROOF_RELATIVE && !f->repeated &&
            d->topology == QM_PROOF_INDEPENDENT)
            f->regime = 1;
        if (d->family == QM_PROOF_LOG && d->topology == QM_PROOF_INDEPENDENT &&
            (f->repeated || d->assignment == QM_PROOF_CLUSTER))
            f->regime = 2;
        if (d->family == QM_PROOF_LOG && f->repeated &&
            (d->topology == QM_PROOF_REPEATED || (d->topology == QM_PROOF_CROSSED && d->batch)))
            f->regime = 3;
    }
    if (f->regime) {
        f->route = f->regime == 1 ? "S4_NB_HUBER" : f->regime == 2 ? "S4_CR2_CLUSTERED" : "S4_GLMM_EB";
        f->supported = 0;
        if (d->assignment && !arm_direction21(d)) {
            f->reason = "INVALID_ARM_CONTRAST";
            return;
        }
        if (f->regime == 2 && f->base->cluster >= 1 - 1e-8) {
            f->reason = "SINGLE_UNIT_IDENTIFICATION";
            return;
        }
        if (f->regime == 2 && d->assignment && d->assignment != QM_PROOF_CLUSTER) {
            f->reason = "CLUSTER_ASSIGNMENT_REQUIRED";
            return;
        }
        int first[32768] = {0}, levels = 0, ones = 0;
        for (int i = 0; i < (int)d->N; i++) {
            int k = d->unit[i], j = first[k] - 1;
            if (weight(d, i) <= 0 || (f->regime == 1 && weight(d, i) != 1)) {
                f->reason = "INVALID_WEIGHT";
                return;
            }
            if (j < 0) {
                first[k] = i + 1;
                levels++;
                ones += d->arm[i];
            } else if (d->assignment == QM_PROOF_CLUSTER &&
                       (d->arm[i] != d->arm[j] || (d->stratum && d->stratum[i] != d->stratum[j]))) {
                f->reason = "INVALID_CLUSTER_ASSIGNMENT";
                return;
            }
        }
        if (levels != levels21(d->unit, d->N) ||
            (d->assignment == QM_PROOF_CLUSTER && (ones < 2 || levels - ones < 2))) {
            f->reason = "SINGLE_UNIT_IDENTIFICATION";
            return;
        }
        if (f->regime == 3 && d->topology == QM_PROOF_CROSSED && levels21(d->batch, d->N) < 2) {
            f->reason = "INVALID_INPUT";
            return;
        }
        f->supported = 1;
    }
    if (!f->supported)
        f->reason = "REFUSE_UNSUPPORTED_REGIME";
    else if (f->latent == QM_PROOF_DETECTED)
        f->reason = "RESIDUAL_DEPENDENCE";
    else if (!d->unit)
        f->reason = "UNIT_METADATA_UNKNOWN";
    else if (!(d->flags & QM_PROOF_SELECTION_DECLARED))
        f->reason = "SELECTION_UNKNOWN";
    else if (d->controls && f->latent != QM_PROOF_CLEAR)
        f->reason = "LATENT_NULL_UNVERIFIED";
    else if (f->base->fragile)
        f->reason = "BRIDGE_FRAGILE";
    else
        f->eligible = 1;
}
static int scan(FP *f, const Opt *o) {
    const Data *d = f->data;
    int n = d->N, G = d->G, p = d->P;
    f->family = "INVALID_INPUT";
    f->latent = QM_PROOF_UNKNOWN;
    f->route = "REFUSE";
    f->drift = f->drift_lo = f->drift_hi = f->slope = f->depletion = f->split = f->hetero_p = NAN;
    f->minimum = INFINITY;
    f->maximum = -INFINITY;
    f->rows = calloc(G, sizeof(Row));
    f->cache = calloc(BUCKETS, sizeof(Design *));
    f->sums = calloc(n, sizeof(double));
    if (!f->rows || !f->cache || !f->sums)
        return QM_PROOF_ENOMEM;
    int invalid = 0;
    for (int i = 0; i < n; i++) {
        if (unit(d, i) < 0 || unit(d, i) >= n ||
            (d->arm && (d->arm[i] < (d->plex ? -1 : 0) || d->arm[i] > 1)) ||
            (d->stratum && (d->stratum[i] < 0 || d->stratum[i] >= n)) ||
            (d->plex && (d->plex[i] < 0 || d->plex[i] >= n || d->bridge_pool[i] >= n ||
                         (d->arm[i] < 0) != (d->bridge_pool[i] >= 0))))
            return QM_PROOF_EINVAL;
        if (f->sums[unit(d, i)]++)
            f->repeated = 1;
        if (!(weight(d, i) >= 0 && isfinite(weight(d, i))) || (d->offset && !isfinite(d->offset[i])) ||
            (d->family == QM_PROOF_COUNT && (!d->offset || d->offset[i] <= 0)) ||
            (d->family == QM_PROOF_CENSORED && (!d->limit || !isfinite(d->limit[i]) ||
                                          (d->dpc && !(d->dpc[i] > 0 && isfinite(d->dpc[i]))))))
            invalid = 1;
        for (int j = 0; j < p; j++)
            if (!isfinite(d->X[i * p + j]) || !isfinite(d->C[j]))
                invalid = 1;
    }
    memset(f->sums, 0, n * sizeof(double));
    double count = 0, den[2] = {0};
    for (int g = 0; g < G; g++) {
        Row *r = f->rows + g;
        r->suspect = -1;
        for (int i = 0; i < n; i++) {
            size_t j = g * d->N + i;
            double x = d->Y[j];
            int arm = d->arm ? d->arm[i] : -1;
            if (arm >= 0)
                den[arm]++;
            if (isinf(x) || (d->observed && (d->observed[j] > 1 || (d->observed[j] && !isfinite(x)))))
                invalid = 1;
            if (!seen(d, j)) {
                f->missing++;
                if (arm >= 0)
                    f->drop[arm]++;
                continue;
            }
            int integer = x >= 0 && floor(x) == x;
            if ((d->family == QM_PROOF_COUNT && (!integer || x > 0x1p53)) ||
                (d->family == QM_PROOF_CENSORED && d->limit && x < d->limit[i]))
                invalid = 1;
            count++;
            f->integer += integer;
            f->negative += x < 0;
            f->zeros += !x;
            f->sums[i] += x;
            r->detection++;
            f->minimum = fmin(x, f->minimum);
            f->maximum = fmax(x, f->maximum);
        }
        r->detection /= n;
    }
    for (int i = 0; i < 2; i++)
        f->drop[i] = den[i] ? f->drop[i] / den[i] : NAN;
    if (invalid || !count) {
        f->reason = "INVALID_INPUT";
        return 0;
    }
    f->integer /= count;
    f->zeros /= count;
    f->family = d->family == QM_PROOF_CENSORED ? "LEFT_CENSORED"
                : f->missing             ? "MISSING_UNKNOWN"
                : d->family == QM_PROOF_COUNT  ? "COUNT"
                : d->family == QM_PROOF_LOG    ? "LOG_CONTINUOUS"
                : f->integer == 1        ? "AMBIGUOUS_INTEGER"
                                         : "UNKNOWN";
    int rc = design(f, o, -1, &f->base);
    if (rc)
        return rc;
    for (int g = 0; g < G; g++) {
        Design *s = f->base;
        if (f->missing && (rc = design(f, o, g, &s)))
            return rc;
        f->rows[g].design = s;
        f->valid += !s->reason;
    }
    Design *s = f->base;
    f->warning = s->df < 8 || s->condition > 1e4 || s->share > .4 || s->positive < 4 - 1e-9 ||
                 s->negative < 4 - 1e-9;
    if ((rc = latent(f, o)) || (rc = drift(f, o)))
        return rc;
    if (f->missing && (rc = missingness(f)))
        return rc;
    double *e = calloc(n, sizeof(double)), *x = calloc(G, sizeof(double));
    if (!e || !x) {
        free(e);
        free(x);
        return QM_PROOF_ENOMEM;
    }
    int k = 0;
    for (int g = 0; g < G; g++) {
        Row *r = f->rows + g;
        s = r->design;
        if (s->reason)
            continue;
        double ss = residual(d, s, g, e, &r->effect);
        r->var = ss / s->df;
        if (r->var > 0 && isfinite(r->var) && s == f->base)
            x[k++] = r->var;
        for (int i = 0; i < n; i++)
            if (s->w[i]) {
                if (ss > 0 && s->h[i] < 1 - 1e-12) {
                    double influence = e[i] * e[i] / ((1 - s->h[i]) * ss);
                    if (influence > r->spike) {
                        r->spike = influence;
                        r->suspect = i;
                    }
                }
            }
    }
    if (d->flags & QM_PROOF_COMPARABLE)
        regimes(f, x, k);
    free(e);
    free(x);
    route(f);
    return 0;
}
int qm_regime_fingerprint_c(const Data *d, const Opt *o, FP **out) {
    if (!out)
        return QM_PROOF_EINVAL;
    *out = NULL;
    int rc = basic(d, o);
    if (rc)
        return rc;
    FP *f = calloc(1, sizeof *f);
    if (!f)
        return QM_PROOF_ENOMEM;
    f->input = f->data = d;
    /* A crossed plex without bridge channels is factor B. Keep the
     * caller's object immutable and retain its identity for handle checks. */
    if (d->plex && !d->bridge_pool) {
        f->crossed = *d;
        f->crossed.batch = d->plex;
        f->crossed.plex = NULL;
        f->data = &f->crossed;
    }
    f->options = *o;
    rc = scan(f, o);
    if (rc) {
        qm_fingerprint_free(f);
        return rc;
    }
    *out = f;
    return 0;
}
/* Left-censored Gaussian likelihood with externally measured sigma_i.
 * The location score is monotone in each arm. */
static double mills(double z) {
    if (z < -10) {
        double r = 0;
        for (int k = 32; k > 0; k--)
            r = k / (-z + r);
        return -z + r;
    }
    return sqrt(2 / PI) * exp(-z * z / 2) / erfc(-z / sqrt(2));
}
static double tobit_score(const Data *d, int g, int arm, double mu, double *info) {
    double score = 0;
    *info = 0;
    for (int i = 0; i < (int)d->N; i++)
        if (d->arm[i] == arm) {
            double s = d->dpc[i], z = (d->limit[i] - mu) / s;
            if (active(d, g, i)) {
                score += (val(d, g, i) - mu) / (s * s);
                *info += 1 / (s * s);
            } else {
                double m = mills(z);
                score -= m / s;
                *info += m * (m + z) / (s * s);
            }
        }
    return score;
}
static void tobit(const Data *d, const Opt *o, int g, Result *r) {
    double mu[2], v = 0;
    for (int a = 0; a < 2; a++) {
        double hi = -INFINITY, lo = INFINITY, s = 0, info;
        for (int i = 0; i < (int)d->N; i++)
            if (d->arm[i] == a) {
                if (active(d, g, i))
                    hi = fmax(hi, val(d, g, i));
                lo = fmin(lo, d->limit[i]);
                s = fmax(s, d->dpc[i]);
            }
        lo -= s;
        for (int it = 0; it < 60 && tobit_score(d, g, a, lo, &info) < 0; it++) {
            s *= 2;
            lo -= s;
        }
        if (!isfinite(hi) || !(tobit_score(d, g, a, lo, &info) >= 0))
            return;
        for (int it = 0; it < 90; it++) {
            double m = (hi + lo) / 2;
            if (tobit_score(d, g, a, m, &info) > 0)
                lo = m;
            else
                hi = m;
        }
        mu[a] = (lo + hi) / 2;
        v += 1 / info;
    }
    r->effect = mu[1] - mu[0];
    r->var = v;
    r->se = sqrt(v);
    r->df = INFINITY;
    double b = fabs(r->effect), s = sqrt(2 * v);
    r->p = .5 * (erfc((b - o->tau) / s) + erfc((b + o->tau) / s));
    r->rv = NAN;
    r->ok = isfinite(r->effect + r->se + r->p) && r->se > 0;
}
typedef struct {
    double p;
    int g;
} Index;
static int by_p(const void *a, const void *b) {
    const Index *x = a, *y = b;
    return x->p == y->p ? x->g - y->g : order(&x->p, &y->p);
}
static void bh(Result *r, Index *idx, int G) {
    for (int g = 0; g < G; g++)
        idx[g] = (Index){r[g].ok ? r[g].p : 1, g};
    qsort(idx, G, sizeof *idx, by_p);
    double q = 1;
    for (int i = G - 1; i >= 0; i--) {
        q = fmin(q, idx[i].p * G / (i + 1));
        r[idx[i].g].q = q;
    }
}
/* BEGIN MODELS */
/* Self-contained subset of quickmaffs_joint_multiomic.c (abb6120).
 * The portable verifier cannot link to the production library. Only
 * complete observations, one contrast and crossed or single factors. */
#define FOR(i, n) for (int i = 0; i < (n); ++i)
#define SQ(x) ((x) * (x))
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
static double prod21(const double *x, const double *y, int n) {
    double s = 0, c = 0;
    FOR (i, n) {
        double u = x[i] * y[i] - c, v = s + u;
        c = (v - s) - u;
        s = v;
    }
    return s;
}
/* Householder QR with column pivoting. Apply every reflector to the
   trailing response and incidence columns. perm maps back to input. */
static int qr(double *a, int n, int stride, int p, int all, double *perm, double *rc) {
    double first = 0, last = 0;
    FOR (i, p)
        perm[i] = i;
    FOR (i, p) {
        if (i >= n)
            return n;
        int k = i;
        double best = 0;
        for (int j = i; j < p; ++j) {
            double *v = a + j * stride + i;
            double d = prod21(v, v, n - i);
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
            FOR (j, n) {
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
            double d = prod21(v + i, b + i, n - i) / (r * v[i]);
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
static int fit_qr(double *x, int n, int p, int all, double *perm, double *scale, double *rc,
                  double *tmp) {
    if (n < p)
        return 1;
    FOR (j, p) {
        double *v = x + j * n;
        scale[j] = sqrt(prod21(v, v, n));
        if (!(scale[j] > 0 && isfinite(scale[j])))
            return 1;
        FOR (i, n)
            v[i] /= scale[j];
    }
    if (qr(x, n, n, p, all, perm, rc) < p)
        return 1;
    double nr = 0, ni = 0;
    FOR (j, p) {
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
    return *rc < 1e-10 ? 1 : 0;
}
static void back(double *x, int n, int p, double *perm, double *scale, double *y, double *beta) {
    for (int i = p - 1; i >= 0; --i) {
        double s = y[i];
        for (int j = i + 1; j < p; ++j)
            s -= x[j * n + i] * y[j];
        y[i] = s / x[i * n + i];
        int k = (int)perm[i];
        beta[k] = y[i] / scale[k];
    }
}
/* Weighted least squares for a binary assignment or the constant vector.
 * The trailing QR entries give the residual norm without cancellation. */
static int project21(const Data *d, const int32_t *arm, double *x, double *level) {
    int n = d->N, p = d->P;
    double perm[64], scale[64], tmp[64], beta[64], rc, total = 0, *y = x + n * p;
    FOR (i, n) {
        double w = sqrt(weight(d, i));
        total += weight(d, i);
        FOR (j, p)
            x[j * n + i] = d->X[i * p + j] * w;
        y[i] = w * (arm ? arm[i] : 1);
    }
    if (fit_qr(x, n, p, p + 1, perm, scale, &rc, tmp))
        return 0;
    if (!arm && !(prod21(y + p, y + p, n - p) <= 1e-22 * total))
        return 0;
    back(x, n, p, perm, scale, y, beta);
    FOR (i, n)
        if (!(fabs(prod21(d->X + i * p, beta, p) - (arm ? arm[i] : 1)) <= 1e-10))
            return 0;
    *level = prod21(d->C, beta, p);
    return isfinite(*level);
}
static int arm_direction21(const Data *d) {
    double *x = malloc(d->N * (d->P + 1) * sizeof(double)), level = 0, base = 0;
    int ok = x && project21(d, d->arm, x, &level) && fabs(fabs(level) - 1) <= 1e-10 &&
             project21(d, NULL, x, &base) && fabs(base) <= 1e-10;
    free(x);
    return ok ? (level < 0 ? -1 : 1) : 0;
}
/* Symmetric positive definite, lower Cholesky. */
static double chol(double *a, int m) {
    double ld = 0;
    FOR (i, m)
        FOR (j, i + 1) {
            double t = a[i * m + j];
            FOR (k, j)
                t -= a[i * m + k] * a[j * m + k];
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
    FOR (i, m) {
        double s = b[i];
        FOR (j, i)
            s -= l[i * m + j] * b[j];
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
    FOR (i, m) {
        double *b = v + i * m;
        FOR (j, m)
            b[j] = i == j;
        solve(a, m, b);
    }
    return 1;
}
/* Residualise once against the full fixed fit_qr (including the feature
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
    Limit limits[3]; /* combined incidence block and individual factors */
    double raw[3], ms[3], nu[3], d[3], prior[3], l[9];
} Cache;
typedef struct {
    double obj, ll, s[3], J[9], err;
    int iter, face;
} FaceFit;
static int factor(const Model *f, int i) { return i < f->a ? 1 : 2; }
static int likelihood(Model *f, Cache *c, double *v, FaceFit *r, int full) {
    int m = f->m;
    double e = v[0], *G = f->G, *z = f->z, *T = f->T, *H = f->H, *u = f->work, *t = f->t;
    double ld = f->ld + f->df * log(e);
    FOR (i, m)
        u[i] = sqrt(v[factor(f, i)] / e);
    FOR (i, m)
        FOR (j, i + 1)
            T[i * m + j] = (i == j) + u[i] * G[i * m + j] * u[j];
    ld += chol(T, m);
    if (!isfinite(ld))
        return 0;
    FOR (i, m)
        t[i] = u[i] * z[i];
    solve(T, m, t);
    FOR (i, m)
        t[i] *= u[i];
    double rss = (f->yy - prod21(z, t, m)) / e;
    r->obj = r->ll = -.5 * (ld + rss);
    memset(r->s, 0, sizeof r->s);
    memset(r->J, 0, sizeof r->J);
    if (full) {
        /* H=Z'PZ. Store T=D^1/2 (eI+D^1/2 G D^1/2)^-1 D^1/2
           by its Cholesky solve and the diagonal multipliers u. */
        FOR (i, m) {
            double *b = H + i * m;
            FOR (j, m)
                b[j] = u[j] * G[i * m + j];
            solve(T, m, b);
            FOR (j, m)
                b[j] *= u[j];
        }
        double *b = u + m;
        FOR (i, m) {
            memcpy(b, H + i * m, m * sizeof(double));
            FOR (j, m) {
                double s = 0;
                FOR (k, m)
                    s += G[j * m + k] * b[k];
                H[i * m + j] = (G[i * m + j] - s) / e;
            }
        }
        FOR (i, m)
            b[i] = z[i] * u[i];
        solve(T, m, b);
        FOR (i, m)
            b[i] *= u[i];
        double tr[3] = {f->df, 0, 0}, quad[3] = {rss, 0, 0};
        FOR (i, m) {
            int j = factor(f, i);
            t[i] = (z[i] - prod21(G + i * m, b, m)) / e;
            tr[j] += H[i * m + i];
            quad[j] += t[i] * t[i];
            FOR (k, m)
                r->J[3 * j + factor(f, k)] += .5 * SQ(H[i * m + k]);
        }
        for (int j = 1; j < 3; ++j) {
            tr[0] -= v[j] * tr[j];
            quad[0] -= v[j] * quad[j];
            r->J[j] = r->J[3 * j] = (.5 * tr[j] - v[1] * r->J[3 * j + 1] - v[2] * r->J[3 * j + 2]) / e;
        }
        tr[0] /= e;
        quad[0] /= e;
        r->J[0] = (.5 * tr[0] - v[1] * r->J[1] - v[2] * r->J[2]) / e;
        FOR (j, 3)
            r->s[j] = .5 * (quad[j] - tr[j]);
    }
    FOR (j, 3)
        if (c->d[j] > 0) {
            double *l = c->l + j * 3, x = prod21(v, l, 3), w = .5 * c->d[j] / (x * x);
            r->obj -= .5 * c->d[j] * (log(x) + c->prior[j] / x);
            FOR (k, 3) {
                r->s[k] += w * (c->prior[j] - x) * l[k];
                FOR (i, 3)
                    r->J[3 * k + i] += w * l[k] * l[i];
            }
        }
    return isfinite(r->obj);
}
static int omega(FaceFit *r, int face, double *o) {
    double a[9], b[9];
    int idx[3], n = 0;
    FOR (i, 3)
        if (face & (1 << i))
            idx[n++] = i;
    FOR (i, n)
        FOR (j, n)
            a[i * n + j] = r->J[3 * idx[i] + idx[j]];
    if (!inverse(a, n, b))
        return 0;
    memset(o, 0, 9 * sizeof(double));
    FOR (i, n)
        FOR (j, n)
            o[3 * idx[i] + idx[j]] = b[i * n + j];
    return 1;
}
/* If Fisher scoring stalls, recover the observed information from the
   average information on the active face. Retain Fisher scoring if
   the observed curvature is indefinite. J for KR is never changed. */
static int refine(Model *f, Cache *c, double *x, FaceFit *r, int face, double *step) {
    double z[9] = {0}, o[9], s[3] = {0};
    int m = f->m;
    FOR (i, m) {
        int a = factor(f, i);
        s[a] += SQ(f->t[i]);
        FOR (l, m)
            z[a * 3 + factor(f, l)] += f->t[i] * f->H[i * m + l] * f->t[l];
    }

    double tr[3] = {f->df, 0, 0};
    FOR (i, m)
        tr[factor(f, i)] += f->H[i * m + i];
    tr[0] = (tr[0] - x[1] * tr[1] - x[2] * tr[2]) / x[0];
    s[0] = 2 * r->s[0] + tr[0];
    FaceFit curv = {0};
    FOR (i, 3)
        if (c->d[i] > 0) {
            double *l = c->l + i * 3, ms = prod21(x, l, 3), a = c->d[i] / (ms * ms);
            s[0] -= a * (c->prior[i] - ms) * l[0];
            FOR (j, 3)
                FOR (k, 3)
                    curv.J[3 * j + k] += a * c->prior[i] / ms * l[j] * l[k];
        }
    for (int j = 1; j < 3; ++j)
        z[j] = z[3 * j] = (s[j] - x[1] * z[3 * j + 1] - x[2] * z[3 * j + 2]) / x[0];
    z[0] = (s[0] - x[1] * z[1] - x[2] * z[2]) / x[0];
    FOR (i, 9)
        curv.J[i] += z[i] - r->J[i];
    if (!omega(&curv, face, o))
        return 0;
    FOR (i, 3)
        step[i] = prod21(o + 3 * i, r->s, 3);
    return 1;
}
static int optimise(Model *f, Cache *c, double *v, FaceFit *best) {
    best->obj = -INFINITY;
    for (int face = 1; face <= f->mask; face += 2) {
        if (face & ~f->mask)
            continue;
        double x[3] = {v[0], 0, 0}, prev = -INFINITY;
        if (face == 1) {
            double num = f->yy, den = f->df;
            FOR (i, 3) {
                num += c->d[i] * c->prior[i];
                den += c->d[i];
            }
            x[0] = num / den;
        }
        for (int j = 1; j < 3; ++j)
            if (face & (1 << j))
                x[j] = fmax(v[j], .01 * v[0]);
        FOR (it, 64) {
            FaceFit r = {0};
            double o[9], step[3] = {0};
            if (!likelihood(f, c, x, &r, 1) || !omega(&r, face, o))
                break;
            double err = 0, kkt = 0;
            FOR (j, 3)
                if (f->mask & (1 << j)) {
                    double z = r.s[j] / sqrt(r.J[3 * j + j]);
                    if (!isfinite(z)) {
                        err = INFINITY;
                        break;
                    }
                    if (face & (1 << j))
                        err = fmax(err, fabs(z));
                    else
                        kkt = fmax(kkt, z);
                    step[j] = prod21(o + 3 * j, r.s, 3);
                }
            if (err < 1e-11 && (it == 0 || fabs(r.obj - prev) < 1e-10 * (1 + fabs(r.obj)))) {
                if (kkt <= 1e-11 && r.obj > best->obj) {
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
            if ((step[1] < 0 && x[1] < -1e-9 * step[1]) || (step[2] < 0 && x[2] < -1e-9 * step[2]))
                break;
            if (it >= 2 && err < .5)
                refine(f, c, x, &r, face, step);
            prev = r.obj;
            int ok = 0;
            for (double a = 1; a > 1e-12; a *= .5) {
                double b[3];
                FOR (j, 3)
                    b[j] = x[j] + a * step[j];
                if (b[0] <= 0 || ((face & 2) && b[1] <= 0) || ((face & 4) && b[2] <= 0))
                    continue;
                FaceFit q;
                if (likelihood(f, c, b, &q, 0) && q.obj >= r.obj - 1e-13 * (1 + fabs(r.obj))) {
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
    FOR (i, p) {
        int k = (int)f->perm[i];
        double s = c[k] / f->scale[k];
        FOR (j, i)
            s -= f->x[n * i + j] * a[j];
        a[i] = s / f->x[n * i + i];
    }
    FOR (i, f->m)
        d[i] = prod21(a, f->x + (p + i) * n, p);
}

/* Reuse the moment QR of M_X Z. Its rank is the number of observed
   levels less the fixed directions constant within levels. For the full
   block it also removes dependencies between the two incidence matrices.
   Evaluate glmm_eb.py's unit variance-ratio reference separately per factor,
   so a fitted variance of zero cannot erase an allocation constraint. */
static int reference(Model *f, Cache *c, int block, int rank, double *R, double *pm, double *cc,
                     double *a) {
    int p = f->p, m = f->m, n = f->n, start = block == 2 ? f->a : 0;
    int count = block == 1 ? f->a : m - start;
    double *L = f->T, *z = f->work, *d = a + p;
    FOR (i, count)
        FOR (j, i + 1)
            L[i * count + j] = (i == j) + f->G[(start + i) * m + start + j];
    if (!isfinite(chol(L, count)))
        return 1;
    Limit *lim = &c->limits[block];
    lim->df = rank;
    contrast_coordinates(f, cc, a, d);
    /* The least-norm within-only estimator adds e orthogonal to X
       with R' e = -perm(d). Inconsistency requires between comparisons.
       A nearly singular within fit_qr can make its variance enormous. */
    double norm = 0, err = 0;
    FOR (i, count) {
        double b = -d[start + (int)pm[i]];
        norm = fmax(norm, fabs(b));
        b -= prod21(R + f->df * i, z, i < rank ? i : rank);
        if (i < rank)
            z[i] = b / R[f->df * i + i];
        else
            err = fmax(err, fabs(b));
    }
    double base = prod21(a, a, p);
    if (err > 1e-10 * fmax(norm, sqrt(base))) {
        lim->precision = lim->within = 0;
        return rank < 1;
    }
    double within_var = base + prod21(z, z, rank);
    /* Under V = I + ZZ', z = (I + Z'M_X Z)^-1 d holds level sums
       of GLS weights. Between variance includes residual level means. */
    memcpy(z, d + start, count * sizeof(double));
    solve(L, count, z);
    double total = base + prod21(d + start, z, count), between = 0;
    if (block || !f->a || f->a == m) {
        FOR (i, count) {
            int j = start + i;
            double *col = f->x + (p + j) * n;
            double mass = prod21(col, col, p) + f->G[j * m + j];
            between += z[i] * z[i] * (1 + 1 / mass);
        }
    }
    if (!(total > 0 && within_var > 0) || !isfinite(between + total))
        return 1;
    lim->within = fmax(0, 1 - between / total);
    lim->precision = fmin(1, total / within_var);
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
    FOR (k, f->a && f->a < f->m ? 3 : 1) {
        Limit l = limits[k];
        double excess = l.within * fmax(0, raw - l.df);
        cap = fmin(cap, l.df + fmin(excess, raw * l.precision));
    }
    return cap;
}
/* Return residual SS and tr(H K), tr(H K H K) for the added block
   after projecting out the other incidence matrix. */
static int stratum(Model *f, int j, double *buf, double *pm, double *ss, double *tr, double *tr2) {
    int n = f->n, p = f->p, m = f->m, df = f->df, first = j == 1 ? f->a : m - f->a;
    int skip = m - first;
    double *z = f->x + n * p, *y = z + n * m;
    FOR (k, m) {
        int idx = j == 1 ? (k + f->a) % m : k;
        memcpy(buf + k * df, z + idx * n + p, df * sizeof(double));
    }
    memcpy(buf + m * df, y + p, df * sizeof(double));
    int r = qr(buf, df, df, skip, m + 1, pm, NULL);
    *ss = prod21(buf + m * df + r, buf + m * df + r, df - r);
    *tr = *tr2 = 0;
    for (int i = skip; i < m; ++i)
        for (int l = skip; l <= i; ++l) {
            double a = prod21(buf + i * df + r, buf + l * df + r, df - r);
            if (i == l)
                *tr += a;
            *tr2 += (i == l ? 1 : 2) * a * a;
        }
    return r;
}
static int moments(Model *f, Cache *c, double *buf, double *pm, double *v, double *tr2, double *cc) {
    int n = f->n, p = f->p, m = f->m, df = f->df;
    FOR (i, m + 1)
        memcpy(buf + i * df, f->x + (p + i) * n + p, df * sizeof(double));
    int r = qr(buf, df, df, m, m + 1, pm, NULL);
    if (r >= df)
        return 1;
    double *coords = buf + (m + 1) * df;
    if (m) {
        int status = reference(f, c, 0, r, buf, pm, cc, coords);
        if (status)
            return status;
    }
    double rss = prod21(buf + m * df + r, buf + m * df + r, df - r);
    if (!(rss > 1e-26 * f->yy && rss > 0))
        return 1;
    c->l[0] = 1;
    c->ms[0] = rss / (df - r);
    c->nu[0] = df - r;
    double rank[3] = {df - r, 0, 0};
    for (int j = 1; j < 3; ++j)
        if (f->mask & (1 << j)) {
            double ss, tr;
            int q = stratum(f, j, buf, pm, &ss, &tr, tr2 + j);
            if (f->a && f->a < m) {
                /* stratum(j) projected out the other factor first. */
                int status = reference(f, c, 3 - j, q, buf, pm, cc, coords);
                if (status)
                    return status;
            }
            rank[j] = r - q;
            if (rank[j] < 1 || tr <= 1e-14)
                return 1;
            c->ms[j] = fmax(0, ss - rss) / rank[j];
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
        FOR (j, 3)
            if (face & (1 << j)) {
                idx[k] = j;
                FOR (i, 3)
                    a[k * 3 + i] = sqrt(rank[i]) * c->l[i * 3 + j];
                ++k;
            }
        FOR (i, 3)
            a[k * 3 + i] = sqrt(rank[i]) * c->ms[i];
        if (qr(a, 3, 3, k, k + 1, pm, NULL) != k)
            continue;
        back(a, 3, k, pm, s, a + 3 * k, b);
        double t[3] = {0}, err = 0;
        FOR (i, k)
            t[idx[i]] = b[i];
        if (t[0] <= 0 || t[1] < 0 || t[2] < 0)
            continue;
        FOR (i, 3)
            err += rank[i] * SQ((c->ms[i] - prod21(c->l + 3 * i, t, 3)));
        if (err < best) {
            best = err;
            memcpy(v, t, sizeof t);
        }
    }
    return isfinite(best) ? 0 : 1;
}
typedef struct {
    double est, v, df;
} KRResult;
static int contrast(Model *f, FaceFit *r, double *v, double *c, double *buf, int kr, KRResult *res) {
    int n = f->n, p = f->p, m = f->m;
    double *a = buf, *d = a + p, *z = d + m, *w = z + m, *u = f->work, *x = f->x;
    double grad[3] = {0}, o[9];
    if (!omega(r, r->face, o))
        return 1;
    contrast_coordinates(f, c, a, d);
    res->est = prod21(a, x + (p + m) * n, p);
    FOR (i, m)
        z[i] = u[i] * d[i];
    solve(f->T, m, z);
    FOR (i, m) {
        z[i] *= u[i];
        res->est -= z[i] * f->z[i];
    }
    grad[0] = prod21(a, a, p);
    FOR (i, m) {
        double b = prod21(f->G + i * m, z, m);
        grad[0] += z[i] * b;
        w[i] = d[i] - b;
        grad[factor(f, i)] += w[i] * w[i];
    }
    double raw = prod21(grad, v, 3), den = 0, corr = 0;
    FOR (i, 3)
        den += grad[i] * prod21(o + 3 * i, grad, 3);
    /* PK_e u = -P Z z, PK_A u = P A w_A, and similarly for B. */
    if (kr)
        FOR (i, m)
            FOR (j, m) {
                int l = factor(f, i), k = factor(f, j);
                corr += f->H[i * m + j] *
                        (o[0] * z[i] * z[j] - 2 * o[l] * w[i] * z[j] + o[3 * l + k] * w[i] * w[j]);
            }
    res->v = raw + 2 * corr;
    res->df = 2 * raw * raw / den;
    return res->v > 0 && isfinite(res->v) && isfinite(res->df) && res->df > 0 && isfinite(res->est) ? 0
                                                                                                    : 1;
}
/* Log-F moments integrated on the log scale, including both point
   masses from Winsorisation. */
static double fprob(double x, double a, double b) {
    return ibeta(b / 2, a / 2, 1 / (1 + a / b * exp(x)));
}
static double fq(double u, double a, double b) {
    double l = -100, r = 100;
    FOR (i, 54) {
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
static const double gl_weight[16] = {
    .0965400885147278, .0956387200792749, .0938443990808046, .0911738786957639,
    .0876520930044038, .0833119242269468, .0781938957870703, .0723457941088485,
    .0658222227763618, .0586840934785355, .0509980592623762, .0428358980222267,
    .0342738629130214, .0253920653092621, .0162743947309057, .0070186100094701};
static void fmom(double a, double b, double *mean, double *var) {
    double l = fq(.95, a, b), r = fq(.1, a, b), s = .05 * l + .1 * r, t = .05 * l * l + .1 * r * r;
    double k = lgamma((a + b) / 2) - lgamma(a / 2) - lgamma(b / 2);
    FOR (i, 16)
        for (int j = -1; j <= 1; j += 2) {
            double x = .5 * (r + l + (r - l) * j * node[i]), z = x + log(a / b);
            double w = .5 * (r - l) * gl_weight[i] * exp(k + .5 * (a * z - (a + b) * log1p(exp(z))));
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
static double offset(double x) {
    x *= .5;
    double s = -log(x);
    while (x < 32) {
        s -= 1 / x;
        x++;
    }
    double t = 1 / (x * x);
    return s + log(x) - .5 / x - t * (1. / 12 - t * (1. / 120 - t / 252));
}
static void priors(Cache *c, int G, int *status, Key *k, double *q, double *witness) {
    FOR (j, 3) {
        FOR (i, G)
            q[i] = -1;
        FOR (i, G)
            if (!status[i] && q[i] < 0) {
                int n = 0;
                for (int g = i; g < G; ++g)
                    if (!status[g]) {
                        q[g] = 1;
                        if (c[g].nu[j] >= .999999 && c[g].ms[j] > 0)
                            k[n++] = (Key){c[g].nu[j], g};
                    }
                if (n < 10)
                    continue;
                qsort(k, n, sizeof(Key), cmp);
                double df = quant(k, n, .5), ref = offset(df);
                FOR (l, n) {
                    int g = k[l].i;
                    k[l].x = log(c[g].ms[j]) - offset(k[l].x) + ref;
                }
                qsort(k, n, sizeof(Key), cmp);
                double lo = quant(k, n, .05), hi = quant(k, n, .9), s = 0, t = 0;
                FOR (l, n) {
                    double z = fmin(hi, fmax(lo, k[l].x));
                    s += z;
                    t += z * z;
                }
                double emp = (t - s * s / n) / (n - 1), a = .1, b = 50, mean, var, d = 0;
                FOR (l, 48) {
                    d = sqrt(a * b);
                    fmom(df, d, &mean, &var);
                    if (var > emp)
                        a = d;
                    else
                        b = d;
                }
                double prior = exp(s / n - mean);
                witness[j] = prior;
                witness[3 + j] = d;
                FOR (l, n) {
                    int g = k[l].i;
                    c[g].prior[j] = prior;
                    k[l].x = fprob(log(c[g].ms[j] / prior), c[g].nu[j], d);
                }
                adjust(k, n, q);
                FOR (l, n) {
                    int g = k[l].i;
                    c[g].d[j] = d * fmin(1, 2 * q[g]);
                }
            }
    }
}

/* NB2. Each outer step freezes both the pseudo-response and robust weights. */
static double information(const double *X, int n, int p, const double *w, double *M) {
    memset(M, 0, p * p * sizeof(double));
    FOR (i, n)
        FOR (j, p)
            FOR (k, j + 1)
                M[j * p + k] += X[i * p + j] * w[i] * X[i * p + k];
    return chol(M, p);
}
static double leverage21(const double *x, const double *L, int p) {
    double b[64];
    memcpy(b, x, p * sizeof(double));
    solve(L, p, b);
    return prod21(x, b, p);
}
static void wls21(const double *X, int n, int p, const double *w, const double *z, const double *L,
                  double *b) {
    FOR (j, p) {
        b[j] = 0;
        FOR (i, n)
            b[j] += X[i * p + j] * w[i] * z[i];
    }
    solve(L, p, b);
}
/* Digamma difference for the log-dispersion derivative. Keep extra
 * precision when the two size parameters are close to 10,000. */
static long double psi21(long double x) {
    long double s = 0;
    while (x < 32) {
        s -= 1 / x;
        x++;
    }
    long double t = 1 / (x * x);
    return s + logl(x) - .5L / x - t * (1.L / 12 - t * (1.L / 120 - t * (1.L / 252 - t / 240)));
}
static double profile21(const double *X, int n, int p, const double *y, const double *mu, double a,
                        double *w, double *L, double *score) {
    FOR (i, n)
        w[i] = mu[i] / (1 + a * mu[i]);
    long double ll = -.5 * information(X, n, p, w, L), r = 1.L / a, der = 0, ps = psi21(r),
                lg = lgammal(r);
    long double ur = r >= 32.L ? 1.L / (r * r) : 0.L;
    long double rr = ur * (1.L / 12 - ur * (1.L / 120 - ur * (1.L / 252 - ur / 240)));
    FOR (i, n) {
        long double m = mu[i], v = y[i], h = w[i] * leverage21(X + i * p, L, p), t = log1pl(m / r);
        ll += lgammal(v + r) - lg - (r + v) * t + v * logl(m / r);
        long double dpsi_plus_t;
        if (r >= 32.L) {
            long double rv = r + v, uv = 1.L / (rv * rv);
            long double rrv = uv * (1.L / 12 - uv * (1.L / 120 - uv * (1.L / 252 - uv / 240)));
            dpsi_plus_t = log1pl((m - v) / rv) - .5L * v / (r * rv) - (rr - rrv);
        } else {
            dpsi_plus_t = ps - psi21(v + r) + t;
        }
        der += r * dpsi_plus_t + (v - m) * r / (r + m) + .5L * h * m / (r + m);
    }
    *score = (double)der;
    return (double)ll;
}
static double dispersion21(const Data *d, const double *y, double *work, double *L,
                           const double *reported) {
    int n = d->N, p = d->P, k = 0;
    double *X = work, *mu = X + n * p, *w = mu + n, *z = w + n, b[64];
    FOR (j, p)
        if (fabs(d->C[j]) > fabs(d->C[k]))
            k = j;
    if (!d->C[k])
        return NAN;
    /* A basis for the null space of C. Removing the tested direction
     * makes this WLS start identical on the entire assignment orbit. */
    FOR (i, n) {
        int l = 0;
        FOR (j, p)
            if (j != k)
                X[i * (p - 1) + l++] = d->X[i * p + j] - d->X[i * p + k] * d->C[j] / d->C[k];
        w[i] = y[i] + .5;
        z[i] = log(w[i] / d->offset[i]);
    }
    p--;
    if (!isfinite(information(X, n, p, w, L)))
        return NAN;
    wls21(X, n, p, w, z, L, b);
    FOR (i, n)
        mu[i] = d->offset[i] * exp(prod21(X + i * p, b, p));
    if (reported) {
        double score;
        if (!(*reported >= 1e-4 && *reported <= 100))
            return NAN;
        profile21(X, n, p, y, mu, *reported, w, L, &score);
        if (!isfinite(score) || (*reported > 1e-4 && score < -1e-10) ||
            (*reported < 100 && score > 1e-10))
            return NAN;
    }
    double lo = log(.0001), hi = log(100.), step = (hi - lo) / 15, best = -INFINITY, x = lo, s = 0;
    FOR (j, 16) {
        double t = lo + j * step, v = profile21(X, n, p, y, mu, exp(t), w, L, &s);
        if (v > best) {
            best = v;
            x = t;
        }
    }
    lo = fmax(lo, x - step);
    hi = fmin(hi, x + step);
    /* Safeguarded Newton, falling back to bisection if curvature is
     * positive. Check signed KKT at the two constrained endpoints. */
    FOR (it, 64) {
        double a = fmin(100, fmax(.0001, exp(x)));
        profile21(X, n, p, y, mu, a, w, L, &s);
        if (!isfinite(s))
            return NAN;
        if (a <= .000100000000000001 && s < 0)
            return 1e-4;
        if (a >= 99.999999999999 && s > 0)
            return 100;
        if (fabs(s) <= 1e-12)
            return a;
        double left, right;
        profile21(X, n, p, y, mu, exp(x - 1e-5), w, L, &left);
        profile21(X, n, p, y, mu, exp(x + 1e-5), w, L, &right);
        if (s > 0)
            lo = x;
        else
            hi = x;
        double t = x - 2e-5 * s / (right - left);
        if (!(t > lo && t < hi))
            t = .5 * (lo + hi);
        if (x == t)
            return fabs(s) <= 1e-11 ? a : NAN;
        x = t;
    }
    return NAN;
}
static double dev21(double y, double m, double a) {
    return 2 * fmax(0, (y ? y * log(y / m) : 0) - (y + 1 / a) * log1p(a * (y - m) / (1 + a * m)));
}
static int nbrow(const Data *d, int g, double a, double *b, Cache *c, Result *r, double *work, double *L,
                 const double *reported) {
    int n = d->N, p = d->P;
    const double *X = d->X, *y = d->Y + g * d->N;
    double *u = work, *w = u + n, *z = w + n, *h = z + n, *mu = h + n, *D = mu + n, scale = 0;
    FOR (i, n) {
        u[i] = 1;
        w[i] = (y[i] + .5) / (1 + a * (y[i] + .5));
        z[i] = log((y[i] + .5) / d->offset[i]);
        scale += y[i];
    }
    if (!isfinite(information(X, n, p, w, L)))
        return 0;
    wls21(X, n, p, w, z, L, b);
    FOR (stage, 3) {
        FOR (i, n) {
            h[i] = w[i] * leverage21(X + i * p, L, p);
            if (stage) {
                double t = sqrt(dev21(y[i], mu[i], a) / fmax(1 - h[i], .0001));
                u[i] = t > 2.5 ? fmax(.0001, 2.5 / t) : 1;
            }
            z[i] = y[i] + .5 * h[i];
        }
        FOR (it, 80) {
            double grad[64] = {0}, err = 0;
            FOR (i, n) {
                mu[i] = d->offset[i] * exp(prod21(X + i * p, b, p));
                double v = 1 + a * mu[i], s = u[i] * (mu[i] - z[i]) / v;
                D[i] = u[i] * mu[i] * (1 + a * z[i]) / (v * v);
                FOR (j, p)
                    grad[j] += X[i * p + j] * s;
            }
            if (!isfinite(information(X, n, p, D, L)))
                return 0;
            FOR (j, p)
                err = fmax(err, fabs(grad[j]));
            if (err <= 1e-12 * fmax(1, scale + .5 * p))
                break;
            if (it == 79)
                return 0;
            solve(L, p, grad);
            double step = 1;
            FOR (i, n)
                step = fmax(step, fabs(prod21(X + i * p, grad, p)) / 2);
            /* Convex line search using the change in objective, so small
             * steps do not subtract two large log likelihoods. */
            double delta = 0;
            do {
                delta = 0;
                FOR (i, n) {
                    double t = -prod21(X + i * p, grad, p) / step;
                    delta += u[i] *
                             ((z[i] + 1 / a) * log1p(a * mu[i] * expm1(t) / (1 + a * mu[i])) - z[i] * t);
                }
                if (delta <= 1e-15 * fmax(scale, 1))
                    break;
                step *= 2;
            } while (step < 1e16);
            FOR (j, p)
                b[j] -= grad[j] / step;
        }
        if (stage < 2) {
            FOR (i, n)
                w[i] = u[i] * mu[i] / (1 + a * mu[i]);
            if (!isfinite(information(X, n, p, w, L)))
                return 0;
        }
    }
    if (reported) {
        double grad[64] = {0};
        FOR (i, n) {
            double m = d->offset[i] * exp(prod21(X + i * p, reported, p));
            double score = u[i] * (m - z[i]) / (1 + a * m);
            FOR (j, p)
                grad[j] += X[i * p + j] * score;
        }
        FOR (j, p)
            if (!(fabs(grad[j]) <= 1e-9 * fmax(1, scale + .5 * p)))
                return 0;
    }
    double norm = 0, inv = 0, nu = -p, ss = 0;
    FOR (j, p) {
        double col[64] = {0}, s = 0, t = 0;
        col[j] = 1;
        solve(L, p, col);
        FOR (k, p) {
            double v = 0;
            FOR (i, n)
                v += D[i] * X[i * p + j] * X[i * p + k];
            s += fabs(v);
            t += fabs(col[k]);
        }
        norm = fmax(norm, s);
        inv = fmax(inv, t);
    }
    FOR (i, n) {
        nu += u[i];
        ss += u[i] * dev21(y[i], mu[i], a);
    }
    if (nu >= 4 && ss > 0 && norm * inv <= 1e12) {
        c->nu[0] = nu;
        c->ms[0] = ss / nu;
        r->var = ss / nu;
        r->effect = prod21(d->C, b, p) / log(2.);
        r->se = leverage21(d->C, L, p) / SQ(log(2.));
        r->ok = 1;
    }
    return 1;
}
/* Thin, twice-orthogonalised QR followed by cluster-local Jacobi
 * rotations. No observation-square or cluster-square matrices. */
static int cr21(const Data *d, Result *rows, int C, int centre, double level) {
    int n = d->N, p = d->P;
    double *buf = calloc((size_t)n * (p + 3) + 3 * p * p, sizeof(double));
    int *list = calloc(C + n, sizeof(int));
    if (!list || !buf) {
        free(list);
        free(buf);
        return -3;
    }
    double *Q = buf, *a = Q + n * p, *e = a + n, *score = e + n, *S = score + n, *V = S + p * p,
           *F = V + p * p;
    double qc[64], den = 0;
    int rc = -7;
    FOR (i, n) {
        int k = unit(d, i);
        list[C + i] = list[k];
        list[k] = i + 1;
    }
    FOR (j, p) {
        double *q = Q + j * n;
        FOR (i, n)
            q[i] = sqrt(weight(d, i)) * d->X[i * p + j];
        qc[j] = d->C[j];
        FOR (pass, 2)
            FOR (k, j) {
                double t = prod21(q, Q + k * n, n);
                FOR (i, n)
                    q[i] -= t * Q[k * n + i];
                qc[j] -= t * qc[k];
            }
        double norm = sqrt(prod21(q, q, n));
        if (!(norm > 1e-13))
            goto finish;
        FOR (i, n)
            q[i] /= norm;
        qc[j] /= norm;
    }
    FOR (u, C) {
        memset(S, 0, 2 * p * p * sizeof(double));
        FOR (j, p)
            V[j * p + j] = 1;
        for (int i = list[u] - 1; i >= 0; i = list[C + i] - 1)
            FOR (j, p)
                FOR (k, p)
                    S[j * p + k] += Q[j * n + i] * Q[k * n + i];
        FOR (it, 64) {
            int swaps = 0;
            FOR (j, p)
                FOR (k, j) {
                    double v = S[k * p + j];
                    if (fabs(v) < 2 * DBL_EPSILON)
                        continue;
                    double t = (S[j * p + j] - S[k * p + k]) / (2 * v);
                    t = copysign(1, t) / (fabs(t) + hypot(1, t));
                    double c = 1 / hypot(1, t);
                    FOR (l, p) {
                        if (l != j && l != k) {
                            double x = S[l * p + k], y = S[l * p + j];
                            S[l * p + k] = S[k * p + l] = c * (x - t * y);
                            S[l * p + j] = S[j * p + l] = c * (y + t * x);
                        }
                        double x = V[l * p + k], y = V[l * p + j];
                        V[l * p + k] = c * (x - t * y);
                        V[l * p + j] = c * (y + t * x);
                    }
                    S[k * p + k] -= t * v;
                    S[j * p + j] += t * v;
                    S[k * p + j] = S[j * p + k] = 0;
                    swaps++;
                }
            if (!swaps)
                break;
            if (it == 63)
                goto finish;
        }
        double f[64] = {0}, b[64] = {0}, a2 = 0;
        FOR (j, p) {
            double l = S[j * p + j], t = 0;
            if (!(l < 1 - 1e-8))
                goto finish;
            FOR (k, p)
                t += V[k * p + j] * qc[k];
            a2 += l * t * t;
            FOR (k, p) {
                double z = V[k * p + j] * t / sqrt(1 - l);
                b[k] += z;
                f[k] += l * z;
            }
        }
        for (int i = list[u] - 1; i >= 0; i = list[C + i] - 1)
            FOR (j, p)
                a[i] += Q[j * n + i] * b[j];
        /* Accumulate only off-diagonal contributions against the preceding
         * clusters, avoiding subtraction of nearly equal fourth powers. */
        den += SQ(a2);
        FOR (j, p)
            FOR (k, p) {
                double v = f[j] * f[k];
                den += 2 * v * F[j * p + k];
                F[j * p + k] += v;
            }
    }
    double df = SQ(prod21(qc, qc, p)) / den;
    if (!(df >= 2 - 1e-12 && isfinite(df)))
        goto finish;
    FOR (g, (int)d->G) {
        Result *r = rows + g;
        double ref = centre ? val(d, g, 0) : 0;
        FOR (i, n)
            e[i] = sqrt(weight(d, i)) * (val(d, g, i) - ref);
        double norm = prod21(e, e, n);
        FOR (j, p) {
            double t = prod21(e, Q + j * n, n);
            r->effect += t * qc[j];
            FOR (i, n)
                e[i] -= t * Q[j * n + i];
        }
        r->effect += ref * level;
        memset(score, 0, C * sizeof(double));
        FOR (i, n)
            score[unit(d, i)] += a[i] * e[i];
        r->var = prod21(score, score, C);
        r->se = sqrt(r->var);
        r->df = fmax(2, df);
        r->ok = residual_ok(prod21(e, e, n), norm, n) && residual_ok(r->var, norm, n);
    }
    rc = 0;
finish:
    free(buf);
    free(list);
    return rc;
}
static int levels21(const int32_t *id, int n) {
    int m = 0;
    if (id)
        FOR (i, n) {
            if (id[i] < 0 || id[i] >= n)
                return -1;
            if (id[i] >= m)
                m = id[i] + 1;
        }
    return m;
}
static int mixed21(const Data *d, int g, Cache *c, Result *row, double *witness, int post, double *buf,
                   int A, int B, const double *reported, int centre, double level) {
    int p = d->P, n = d->N, m = A + B;
    double *x = buf, *y = x + n * (p + m), *pm = y + n, *scale = pm + p, *G = scale + p, *z = G + m * m,
           *T = z + m, *H = T + m * m, *work = H + m * m, *t = work + 2 * m, *scratch = t + m,
           *perm = scratch + n * (p + m + 1) + p + m;
    memset(x, 0, n * (p + m + 1) * sizeof(double));
    Model f = {.n = n,
               .p = p,
               .a = A,
               .m = m,
               .df = n - p,
               .mask = B ? 7 : 3,
               .x = x,
               .perm = pm,
               .scale = scale,
               .G = G,
               .z = z,
               .T = T,
               .H = H,
               .work = work,
               .t = t};
    double cc[64], rc, ref = centre ? val(d, g, 0) : 0;
    memcpy(cc, d->C, p * sizeof(double));
    FOR (i, n) {
        double w = sqrt(weight(d, i));
        FOR (j, p)
            x[j * n + i] = d->X[i * p + j] * w;
        x[(p + unit(d, i)) * n + i] = w;
        if (B)
            x[(p + A + d->batch[i]) * n + i] = w;
        y[i] = w * (val(d, g, i) - ref);
        f.ld -= log(weight(d, i));
    }
    if (fit_qr(x, n, p, p + m + 1, pm, scale, &rc, scratch))
        return -7;
    FOR (j, p)
        f.ld += 2 * log(fabs(x[n * j + j]) * scale[(int)pm[j]]);
    f.yy = prod21(y + p, y + p, n - p);
    if (!(f.yy > 1e-26 * prod21(y, y, n)))
        return 1;
    FOR (i, m) {
        double *l = x + (p + i) * n + p;
        z[i] = prod21(l, y + p, n - p);
        FOR (j, i + 1)
            G[i * m + j] = G[j * m + i] = prod21(l, x + (p + j) * n + p, n - p);
    }
    double v[3], tr2[5] = {0};
    if (!post) {
        if (moments(&f, c, scratch, perm, v, tr2, cc))
            return 1;
    } else
        memcpy(v, c->raw, sizeof v);
    if (post && reported) {
        FaceFit check = {0};
        double candidate[3];
        memcpy(candidate, reported + 6 + 3 * (size_t)g, sizeof candidate);
        if (!(candidate[0] > 0) || candidate[1] < 0 || candidate[2] < 0 || (!B && candidate[2] != 0) ||
            !likelihood(&f, c, candidate, &check, 1))
            return -6;
        FOR (j, B ? 3 : 2) {
            double score = check.s[j] / sqrt(check.J[j * 3 + j]);
            if (!isfinite(score) || score > 1e-11 || (candidate[j] > 0 && score < -1e-11))
                return -6;
        }
    }
    FaceFit fit = {0};
    if (!optimise(&f, c, v, &fit))
        return -4;
    if (!post) {
        for (int j = 1; j < 3; j++)
            if (c->nu[j] > 0) {
                double rank = c->nu[j], ms = prod21(c->l + j * 3, v, 3);
                c->nu[j] =
                    SQ(rank * ms) / (rank * ms * ms + SQ(v[j]) * (tr2[j] - rank * SQ(c->l[4 * j])));
            }
        return 0;
    }
    KRResult kr;
    if (contrast(&f, &fit, v, cc, scratch, 1, &kr))
        return -4;
    memcpy(witness + 6 + 3 * (size_t)g, v, sizeof v);
    witness[6 + 3 * d->G + g] = fit.face;
    row->effect = kr.est + ref * level;
    row->se = sqrt(kr.v);
    row->df = fmin(kr.df, df_limit(&f, c->limits, kr.df));
    row->var = v[0];
    row->prior = c->prior[0];
    row->d0 = c->d[0];
    row->ok = row->df >= 1;
    return 0;
}
static size_t witness_size(int regime, size_t G, int p) {
    return regime == 1 ? 2 + G * (1 + p) : regime == 3 ? 6 + 4 * G : 0;
}
static int family21(const Data *d, const Opt *o, int regime, Fit *fit, const double *fixed,
                    const double *reported) {
    int n = d->N, p = d->P, G = d->G, A = levels21(d->unit, n),
        B = d->topology == QM_PROOF_CROSSED ? levels21(d->batch, n) : 0;
    int rc = -3;
    size_t m = A + B;
    if (regime == 3 && (A < 1 || B < 0 || m > (size_t)n + 1))
        return -7;
    Result *rows = fit->rows;
    Index *idx = calloc(G, sizeof(Index));
    Cache *cache = calloc(G, sizeof(Cache));
    Key *keys = calloc(G, sizeof(Key));
    double *q = calloc(G, sizeof(double)), pri[6] = {0};
    int *mask = calloc(G, sizeof(int));
    size_t count =
        regime == 3 ? 2 * n * (p + m + 1) + 3 * m * m + 8 * m + 4 * p + 8 : (size_t)n * (p + 6) + p * p;
    double *buf = calloc(count, sizeof(double));
    double *wit = fit->witness = calloc(1 + witness_size(regime, G, p), sizeof(double));
    if (!idx || !cache || !keys || !q || !mask || !buf || !wit)
        goto end;
    double level = 0;
    int centre = regime != 1 && project21(d, NULL, buf, &level);
    if (!centre || fabs(level) <= 1e-11)
        level = 0;
    if (regime == 2) {
        rc = cr21(d, rows, A, centre, level);
        if (rc)
            goto end;
    } else {
        FOR (g, G) {
            if (regime == 1) {
                /* No expression: leave the entire witness zero and exclude
                 * this row before leverage pseudocounts or EB estimation. */
                int i = 0;
                while (i < n && d->Y[g * d->N + i] == 0)
                    i++;
                if (i == n) {
                    mask[g] = 1;
                    continue;
                }
                double *L = buf + n * (p + 6);
                double a = wit[2 + g] =
                    fixed ? fixed[g]
                          : dispersion21(d, d->Y + g * d->N, buf, L, reported ? reported + 2 + g : NULL);
                if (!isfinite(a) || !nbrow(d, g, a, wit + 2 + G + (size_t)g * p, cache + g, rows + g, buf,
                                           L, reported ? reported + 2 + G + (size_t)g * p : NULL)) {
                    rc = -4;
                    goto end;
                }
                mask[g] = !rows[g].ok;
            } else {
                rc = mixed21(d, g, cache + g, rows + g, wit, 0, buf, A, B, reported, centre, level);
                if (rc < 0)
                    goto end;
                mask[g] = rc;
            }
        }
        priors(cache, G, mask, keys, q, pri);
        if (regime == 3)
            memcpy(wit, pri, sizeof pri);
        else {
            wit[0] = pri[0];
            wit[1] = pri[3];
        }
        FOR (g, G)
            if (!mask[g]) {
                Result *r = rows + g;
                if (regime == 1) {
                    Cache *c = cache + g;
                    double nu = c->nu[0], C = r->se;
                    r->prior = c->prior[0];
                    r->d0 = c->d[0];
                    r->df = nu + r->d0;
                    r->rv = o->rv_fraction * fabs(r->effect) / sqrt(C * r->var * nu);
                    r->se = sqrt(C * (nu * r->var + r->d0 * r->prior) / r->df);
                } else {
                    rc = mixed21(d, g, cache + g, r, wit, 1, buf, A, B, reported, centre, level);
                    if (rc)
                        goto end;
                }
            }
    }
    FOR (g, G) {
        Result *r = rows + g;
        if (r->ok) {
            if (regime != 1)
                r->rv = o->rv_fraction * fabs(r->effect) / (r->se * sqrt(r->df));
            r->rv = 2 * r->rv / (hypot(r->rv, 2) + r->rv);
            r->p = treat(r->effect, r->se, r->df, o->tau);
            r->ok = r->p > 0 && r->p <= 1 && isfinite(r->rv + r->df + r->se + r->var + r->effect);
        }
        if (!r->ok)
            r->p = 1;
        fit->valid += r->ok;
    }
    bh(rows, idx, G);
    rc = 0;
end:
    free(idx);
    free(keys);
    free(cache);
    free(mask);
    free(q);
    free(buf);
    return rc;
}
#undef FOR
#undef SQ
/* END MODELS */
/* Bounded robust prior: median variance and log-MAD effective prior df.
 * Fixed formula, no assumption of a bimodal population. */
static void prior(double *x, int k, double *v, double *df) {
    *v = *df = 0;
    if (k < 4)
        return;
    *v = median(x, k);
    for (int i = 0; i < k; i++)
        x[i] = fabs(log(x[i]) - log(*v));
    double mad = 1.4826 * median(x, k);
    *df = 2 / (.25 + mad * mad);
}
static int fit_rows(const Data *d, const Opt *o, const FP *f, Fit *fit) {
    int G = d->G;
    double *x = calloc(G, sizeof(double));
    Index *idx = calloc(G, sizeof(Index));
    if (!x || !idx) {
        free(x);
        free(idx);
        return QM_PROOF_ENOMEM;
    }
    double v[2] = {0}, df[2] = {0};
    for (int j = 0; j <= f->regimes; j++) {
        int k = 0;
        for (int g = 0; g < G; g++) {
            Row *r = f->rows + g;
            if (!r->design->reason && r->var > 0 && isfinite(r->var) && r->spike < .99 &&
                j == (f->regimes && r->var > f->split))
                x[k++] = r->var;
        }
        prior(x, k, v + j, df + j);
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)                                                               \
    num_threads(o->n_threads ? (int)o->n_threads : omp_get_max_threads()) if (G >= 128)
#endif
    for (int g = 0; g < G; g++) {
        Row *w = f->rows + g;
        Result *r = fit->rows + g;
        Design *s = w->design;
        r->p = 1;
        if (s->reason || s->fragile)
            continue;
        if (d->family == QM_PROOF_CENSORED) {
            tobit(d, o, g, r);
            continue;
        }
        if (w->spike >= .99 || !(w->var > 0))
            continue;
        int j = f->regimes && w->var > f->split;
        r->effect = w->effect;
        r->var = w->var;
        r->prior = v[j];
        r->d0 = df[j];
        r->df = s->df + r->d0;
        r->se = sqrt((s->df * r->var + r->d0 * r->prior) / r->df * s->variance);
        double fq = o->rv_fraction * fabs(w->effect) / sqrt(s->variance * w->var * s->df);
        r->rv = 2 * fq / (hypot(fq, 2) + fq);
        r->p = treat(r->effect, r->se, r->df, o->tau);
        r->ok = isfinite(r->p + r->effect + r->se + r->rv) && r->se > 0 && r->p > 0 && r->p <= 1;
    }
    bh(fit->rows, idx, G);
    for (int g = 0; g < G; g++)
        fit->valid += fit->rows[g].ok;
    free(idx);
    free(x);
    return 0;
}
/* Scope is selected at emission. All analysis settings stay bound to
 * the preflight, even if the caller reuses its options storage. */
static int same_options(const Opt *o, const FP *f) {
    if (!o || !f)
        return 0;
    const Opt *a = &f->options;
    return o->alpha == a->alpha && o->latent_alpha == a->latent_alpha && o->tau == a->tau &&
           o->mu_scale_shift == a->mu_scale_shift && o->rv_fraction == a->rv_fraction &&
           o->fpr_limit == a->fpr_limit && o->seed == a->seed && o->permutations == a->permutations &&
           o->enumeration_limit == a->enumeration_limit && o->min_residual_df == a->min_residual_df;
}
int qm_fit_certified_c(const Data *d, const Opt *o, const FP *f, Fit **out) {
    if (!out || !same_options(o, f) || f->input != d)
        return QM_PROOF_EINVAL;
    *out = NULL;
    d = f->data;
    int rc = basic(d, o);
    if (rc)
        return rc;
    if (!f->supported)
        return f->base && f->valid ? QM_PROOF_EUNSUPPORTED : QM_PROOF_EIDENTIFICATION;
    Fit *fit = calloc(1, sizeof *fit);
    if (!fit)
        return QM_PROOF_ENOMEM;
    fit->fp = f;
    fit->rows = calloc(d->G, sizeof(Result));
    if (!fit->rows) {
        free(fit);
        return QM_PROOF_ENOMEM;
    }
    rc = f->regime ? family21(d, o, f->regime, fit, NULL, NULL) : fit_rows(d, o, f, fit);
    if (rc) {
        qm_fit_free(fit);
        return rc;
    }
    *out = fit;
    return 0;
}
static uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}
static int uniform(uint64_t *state, uint64_t n) {
    uint64_t r;
    do {
        *state += UINT64_C(0x9e3779b97f4a7c15);
        r = mix(*state);
    } while (r < (-n) % n);
    return (int)(r % n);
}
/* Product of fixed-size assignment spaces. Pairs are strata of size two. */
static int assignments(const Data *d, const Opt *o, Cert *c) {
    int n = d->N, G = d->G;
    int restricted = d->assignment == QM_PROOF_STRATIFIED || d->assignment == QM_PROOF_PAIRED;
    if (restricted && !d->stratum)
        return 0;
    int *work = calloc(4 * n, sizeof(int));
    if (!work)
        return QM_PROOF_ENOMEM;
    int *size = work, *num = size + n, *list = num + n, *ways = list + n;
    for (int i = 0; i < n; i++) {
        int k = restricted ? d->stratum[i] : 0;
        size[k]++;
        num[k] += d->arm[i];
    }
    uint64_t total = 1;
    int variable = 0;
    for (int k = 0; k < n; k++)
        if (size[k]) {
            if (d->assignment == QM_PROOF_PAIRED && (size[k] != 2 || num[k] != 1)) {
                free(work);
                return 0;
            }
            variable |= num[k] && num[k] < size[k];
            uint64_t t = 1;
            int count = num[k] < size[k] - num[k] ? num[k] : size[k] - num[k];
            for (int i = 1; i <= count && t <= o->enumeration_limit; i++)
                t = t * (size[k] - i + 1) / i;
            ways[k] = t > o->enumeration_limit ? 0 : (int)t;
            if (total <= o->enumeration_limit)
                total *= t;
        }
    if (!variable) {
        free(work);
        return 0;
    }
    c->exact = total <= o->enumeration_limit;
    c->b = (int)(c->exact ? total : o->permutations);
    if (!c->b) {
        free(work);
        return 0;
    }
    if ((size_t)c->b > SIZE_MAX / (size_t)n || (size_t)c->b > SIZE_MAX / sizeof(long double) / G) {
        free(work);
        return QM_PROOF_ESIZE;
    }
    c->labels = calloc((size_t)n * c->b, 1);
    c->sample = calloc(c->b, sizeof(int));
    c->strict = calloc(G, sizeof(int));
    c->ties = calloc(G, sizeof(int));
    if (!c->labels || !c->sample || !c->strict || !c->ties) {
        free(work);
        return QM_PROOF_ENOMEM;
    }
    for (int b = 0; b < c->b; b++) {
        uint64_t state = mix(o->seed ^ ((uint64_t)b << 1)),
                 feature = mix(o->seed ^ ((uint64_t)b << 1) ^ 1);
        c->sample[b] = uniform(&feature, G);
        int index = b;
        for (int k = 0; k < n; k++)
            if (size[k]) {
                int m = 0;
                for (int i = 0; i < n; i++)
                    if (!restricted || d->stratum[i] == k)
                        list[m++] = i;
                uint8_t *labels = c->labels + (size_t)b * n;
                if (!c->exact) {
                    for (int j = 0; j < num[k]; j++) {
                        int a = j + uniform(&state, m - j), u = list[a];
                        list[a] = list[j];
                        list[j] = u;
                        labels[u] = 1;
                    }
                } else {
                    int rank = index % ways[k], left = num[k], w = ways[k];
                    index /= ways[k];
                    for (int j = 0; j < m && left; j++) {
                        int first = (int)((int64_t)w * left / (m - j));
                        if (rank < first) {
                            labels[list[j]] = 1;
                            left--;
                            w = first;
                        } else {
                            w -= first;
                            rank -= first;
                        }
                    }
                }
            }
    }
    free(work);
    return 0;
}
static long double statistic(const Data *d, int g, const int32_t *label, long double *tol) {
    long double sum[2] = {0}, ref = 0, scale = 0;
    int size[2] = {0};
    for (int i = 0; i < (int)d->N; i++)
        if (active(d, g, i)) {
            long double y = val(d, g, i);
            if (!size[0] && !size[1])
                ref = y;
            sum[label[i]] += y - ref;
            size[label[i]]++;
            if (tol)
                scale = fmaxl(scale, fabsl(y - ref));
        }
    if (tol)
        *tol = 8 * DBL_EPSILON * scale;
    return arm_difference(sum[0], sum[1], size[0], size[1]);
}
static int calibrate(const Data *d, const Opt *o, Cert *c) {
    int n = d->N, G = d->G, B = c->b, rc = 0;
    c->fpr = c->masked = c->fwer = 0;
    size_t count = (size_t)B * G;
    long double *stats = c->exact ? calloc(count, sizeof *stats) : NULL;
    long double *tmp = calloc(B, sizeof *tmp), *obs = calloc(G, sizeof *obs),
                *tol = calloc(G, sizeof *tol);
    double *X = calloc(2 * n, sizeof(double));
    int32_t *arm = calloc(n, sizeof(int32_t));
    Index *idx = calloc(G, sizeof(Index));
    Result *rr = calloc(G, sizeof(Result));
    if (!tmp || !X || !obs || !tol || !arm || !idx || !rr || (c->exact && !stats)) {
        rc = QM_PROOF_ENOMEM;
        goto done;
    }
    Data perm = *d;
    perm.arm = arm;
    /* The permuted rows below use treatment coding, regardless of input basis. */
    const double contrast[] = {0, 1};
    perm.P = 2;
    perm.C = contrast;
    perm.X = X;
    for (int g = 0; g < G; g++)
        obs[g] = statistic(d, g, d->arm, tol + g);
    for (int b = 0; b < B; b++) {
        for (int i = 0; i < n; i++) {
            arm[i] = c->labels[(size_t)b * n + i];
            X[2 * i] = 1;
            X[2 * i + 1] = arm[i];
        }
        FP *fp = NULL;
        Fit *fit = NULL;
        rc = qm_regime_fingerprint_c(&perm, o, &fp);
        if (rc)
            goto done;
        if (fp->eligible)
            rc = qm_fit_certified_c(&perm, o, fp, &fit);
        if (rc) {
            qm_fingerprint_free(fp);
            goto done;
        }
        int any = 0;
        for (int g = 0; g < G; g++) {
            int ok = fit && fit->rows[g].ok;
            long double t = statistic(d, g, arm, NULL);
            c->strict[g] += t > obs[g] + tol[g];
            c->ties[g] += t >= obs[g] - tol[g] && t <= obs[g] + tol[g];
            if (!ok)
                c->masked++;
            else
                c->parametric += fit->rows[g].p <= o->alpha;
            if (c->exact)
                stats[(size_t)g * B + b] = ok ? t : -1;
            else if (ok) {
                any |= fit->rows[g].q <= o->alpha;
                if (fit->rows[g].p <= o->alpha) {
                    c->fpr++;
                    c->hits += g == c->sample[b];
                }
            }
        }
        c->fwer += any;
        qm_fit_free(fit);
        qm_fingerprint_free(fp);
    }
    if (c->exact) {
        /* Inclusive right ranks; masked assignments contribute p=1.
         * Include their raw statistics in the reference distribution. */
        for (int g = 0; g < G; g++) {
            long double *x = stats + (size_t)g * B;
            for (int b = 0; b < B; b++) {
                if (x[b] >= 0)
                    tmp[b] = x[b];
                else {
                    for (int i = 0; i < n; i++)
                        arm[i] = c->labels[(size_t)b * n + i];
                    tmp[b] = statistic(d, g, arm, NULL);
                }
            }
            qsort(tmp, B, sizeof *tmp, score_order);
            for (int b = 0; b < B; b++) {
                x[b] = x[b] < 0 ? 1 : right_tail(tmp, B, x[b], tol[g]);
                c->fpr += x[b] <= o->alpha;
            }
        }
        for (int b = 0; b < B; b++) {
            for (int g = 0; g < G; g++) {
                rr[g].ok = 1;
                rr[g].p = stats[(size_t)g * B + b];
            }
            bh(rr, idx, G);
            c->fwer += rr[idx[0].g].q <= o->alpha;
        }
    }
    c->fpr /= count;
    c->parametric /= count;
    c->masked /= count;
    c->fwer /= B;
    c->low = c->exact ? c->fpr : c->hits ? quantile(c->hits, B - c->hits + 1, .005) : 0;
    c->high = c->exact ? c->fpr : c->hits == B ? 1 : quantile(c->hits + 1, B - c->hits, .995);
    if (isfinite(c->high + c->low)) {
        c->status = c->low > o->fpr_limit                                          ? QM_PROOF_FAIL
                    : c->high > o->fpr_limit || c->masked > .1 || B < 1 / o->alpha ? QM_PROOF_WARN
                                                                                   : QM_PROOF_PASS;
    }
    c->param_status = !c->exact                            ? c->status
                      : c->parametric > o->fpr_limit       ? QM_PROOF_FAIL
                      : c->masked > .1 || B < 1 / o->alpha ? QM_PROOF_WARN
                                                           : QM_PROOF_PASS;
done:
    free(stats);
    free(tmp);
    free(X);
    free(obs);
    free(tol);
    free(arm);
    free(idx);
    free(rr);
    return rc;
}
static int orbit21(const Data *d, const Opt *o, Cert *c) {
    if (!d->assignment || !d->arm ||
        ((d->assignment == QM_PROOF_STRATIFIED || d->assignment == QM_PROOF_PAIRED) && !d->stratum))
        return 0;
    int n = d->N, L = d->assignment == QM_PROOF_CLUSTER ? levels21(d->unit, n) : n;
    int32_t *ids = calloc(2 * n, sizeof(int32_t));
    if (!ids)
        return -3;
    Data a = *d;
    a.N = L;
    a.arm = ids;
    a.stratum = d->stratum ? ids + n : NULL;
    a.assignment = d->assignment == QM_PROOF_PAIRED ? QM_PROOF_PAIRED
                   : d->stratum                     ? QM_PROOF_STRATIFIED
                                                    : QM_PROOF_RANDOM;
    for (int i = 0; i < n; i++) {
        int k = d->assignment == QM_PROOF_CLUSTER ? unit(d, i) : i;
        ids[k] = d->arm[i];
        if (d->stratum) {
            if (d->stratum[i] >= L) {
                free(ids);
                return -1;
            }
            ids[n + k] = d->stratum[i];
        }
    }
    Opt opt = *o;
    opt.permutations = 0;
    size_t limit = 4096, G = d->G;
    if (c->fit->fp->regime == 1)
        limit = 2000000 / G / n;
    if (c->fit->fp->regime == 3)
        limit = 32768 / G;
    if (opt.enumeration_limit > limit)
        opt.enumeration_limit = limit;
    int rc = assignments(&a, &opt, c);
    free(ids);
    return rc;
}
static int audit21(const Data *d, const Opt *o, Cert *c) {
    int n = d->N, p = d->P, G = d->G, B = c->b, regime = c->fit->fp->regime;
    int cluster = d->assignment == QM_PROOF_CLUSTER, L = cluster ? levels21(d->unit, n) : n;
    int direction = arm_direction21(d);
    if (!direction)
        return -7;
    size_t count = (size_t)G * B;
    int rc = -3;
    double *X = calloc(n * p, sizeof(double)), *prob = calloc(count, sizeof(double)),
           *adj = calloc(G, sizeof(double));
    long double *sort = calloc(B, sizeof(long double));
    Key *key = calloc(G, sizeof(Key));
    Result *r = calloc(G, sizeof(Result));
    if (!X || !prob || !sort || !key || !adj || !r)
        goto end;
    Data a = *d;
    a.X = X;
    /* With an intercept and a single binary treatment column, exchanging
     * arms only negates the coefficient. Use one coding for both members
     * of a complementary pair so roundoff cannot break an exact tie. */
    int paired = p >= 2 && fabs(d->C[1]) == 1;
    for (int j = 0; paired && j < p; j++)
        paired = j == 1 || d->C[j] == 0;
    for (int i = 0; paired && i < n; i++)
        paired = d->X[i * p] == 1 &&
                 d->X[i * p + 1] == (direction * d->C[1] > 0 ? d->arm[i] : 1 - d->arm[i]);
    double tol = 64 * DBL_EPSILON, hits = 0, mask = 0, param = 0, fwer = 0;
    for (int b = 0; b < B; b++) {
        const uint8_t *label = c->labels + (size_t)L * b;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < p; j++)
                X[i * p + j] = d->X[i * p + j] +
                               direction * (label[cluster ? unit(d, i) : i] - d->arm[i]) * d->C[j];
        if (paired && X[1] != d->X[1])
            for (int i = 0; i < n; i++)
                X[i * p + 1] = 1 - X[i * p + 1];
        Fit fit = {.rows = r};
        memset(r, 0, G * sizeof(Result));
        rc = family21(&a, o, regime, &fit, regime == 1 ? c->fit->witness + 2 : NULL, NULL);
        free(fit.witness);
        if (rc)
            goto end;
        for (int g = 0; g < G; g++) {
            double t = 1 - r[g].p, obs = 1 - c->fit->rows[g].p;
            prob[(size_t)b * G + g] = t;
            mask += !r[g].ok;
            param += r[g].p <= o->alpha;
            if (t > obs + tol)
                c->strict[g]++;
            else if (t >= obs - tol)
                c->ties[g]++;
        }
    }
    for (int g = 0; g < G; g++) {
        for (int b = 0; b < B; b++)
            sort[b] = prob[(size_t)b * G + g];
        qsort(sort, B, sizeof(long double), score_order);
        for (int b = 0; b < B; b++) {
            double *v = prob + (size_t)b * G + g;
            *v = right_tail(sort, B, *v, tol);
            hits += *v <= o->alpha;
            c->hits += c->sample[b] == g && *v <= o->alpha;
        }
    }
    for (int b = 0; b < B; b++) {
        for (int g = 0; g < G; g++)
            key[g] = (Key){prob[(size_t)b * G + g], g};
        adjust(key, G, adj);
        fwer += adj[key[0].i] <= o->alpha;
    }
    c->low = c->high = c->fpr = hits / count;
    c->fwer = fwer / B;
    c->masked = mask / count;
    c->parametric = param / count;
    int warn = c->masked > .1 || B < 1 / o->alpha;
    c->status = c->fpr > o->fpr_limit ? 2 : warn;
    c->param_status = c->parametric > o->fpr_limit ? 2 : warn;
end:
    free(X);
    free(prob);
    free(adj);
    free(sort);
    free(key);
    free(r);
    return rc;
}
int qm_self_audit_cert_c(const Data *d, const Opt *o, const FP *f, const Fit *fit, Cert **out) {
    if (!out || !same_options(o, f) || d != f->input || !fit || fit->fp != f)
        return QM_PROOF_EINVAL;
    *out = NULL;
    d = f->data;
    int rc = basic(d, o);
    if (rc)
        return rc;
    Cert *c = calloc(1, sizeof *c);
    if (!c)
        return QM_PROOF_ENOMEM;
    c->status = QM_PROOF_FAIL;
    c->fit = fit;
    c->low = c->high = c->fpr = c->fwer = c->masked = NAN;
    int G = d->G;
    double *x = calloc(G, sizeof(double));
    if (!x) {
        free(c);
        return QM_PROOF_ENOMEM;
    }
    for (int g = 0; g < G; g++) {
        double l = 0, h = 40, p = fit->rows[g].ok ? fit->rows[g].p : 1;
        for (int k = 0; k < 60; k++) {
            double m = (l + h) / 2;
            if (erfc(m / sqrt(2)) > p)
                l = m;
            else
                h = m;
        }
        x[g] = p == 1 ? 0 : h * h;
    }
    c->gc = median(x, G) / .4549364231195727;
    free(x);
    if (f->eligible && fit->valid) {
        if(f->regime)rc=orbit21(d,o,c);
        else if(two_arm(d,f->base) && d->assignment && !(d->assignment==QM_PROOF_CLUSTER && f->repeated))
            rc=assignments(d,o,c);
        if (!rc && c->b)
            rc = f->regime?audit21(d,o,c):calibrate(d, o, c);
    }
    if (rc) {
        qm_certificate_free(c);
        return rc;
    }
    *out = c;
    return 0;
}
typedef struct {
    qm_write_fn write;
    void *ctx;
    int error;
    size_t used;
    uint8_t bytes[8192];
} Writer;
static int flush(Writer *w) {
    if (!w->error && w->used && w->write(w->ctx, w->bytes, w->used))
        w->error = QM_PROOF_ESIZE;
    w->used = 0;
    return w->error;
}
static void append(Writer *w, const void *p, size_t n) {
    if (w->used + n > sizeof w->bytes)
        flush(w);
    if (!w->error) {
        memcpy(w->bytes + w->used, p, n);
        w->used += n;
    }
}
static void put(Writer *w, const char *fmt, ...) {
    if (w->error)
        return;
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n < 0 || n >= (int)sizeof buf)
        w->error = QM_PROOF_ESIZE;
    else
        append(w, buf, n);
}
static void num(Writer *w, double x) {
    if (isfinite(x))
        put(w, "%.17g", x);
    else
        put(w, "null");
}
static void field(Writer *w, const char *name, double x) {
    put(w, ",\"%s\":", name);
    num(w, x);
}
static void array(Writer *w, const char *name, const double *x, int n) {
    put(w, ",\"%s\":[", name);
    for (int i = 0; i < n; i++) {
        if (i)
            put(w, ",");
        num(w, x[i]);
    }
    put(w, "]");
}
static void export_fp(Writer *w, const FP *f) {
    const Data *d = f->data;
    Design *s = f->base;
    put(w,
        "{\"family\":\"%s\",\"route\":\"%s\",\"reason\":\"%s\",\"supported\":%d,\"eligible\":%d,"
        "\"valid\":%d",
        f->family, f->route, f->reason ? f->reason : "CLEAR", f->supported, f->eligible, f->valid);
    if (!s) {
        put(w, "}");
        return;
    }
    put(w,
        ",\"rank\":%d,\"residual_df\":%d,\"masks\":%d,\"warning\":%d,\"negative\":%zu,\"missing\":%zu",
        s->rank, s->df, f->masks, f->warning, f->negative, f->missing);
    field(w, "integer_fraction", f->integer);
    field(w, "zero_fraction", f->zeros);
    field(w, "minimum", f->minimum);
    field(w, "maximum", f->maximum);
    field(w, "estimability_error", s->error);
    field(w, "condition", s->condition);
    field(w, "positive", s->positive);
    field(w, "negative_support", s->negative);
    field(w, "pairs", s->pairs);
    field(w, "max_share", s->share);
    field(w, "max_leverage", s->leverage);
    field(w, "cluster_leverage", s->cluster);
    array(w, "dual", s->a, s->n);
    array(w, "transform", s->v, s->rank * s->p);
    array(w, "sums", f->sums, s->n);
    array(w, "arm_missingness", f->drop, 2);
    field(w, "missingness_slope", f->slope);
    field(w, "abundance_gap", f->depletion);
    field(w, "scale_discrepancy", f->drift);
    field(w, "scale_min", f->drift_lo);
    field(w, "scale_max", f->drift_hi);
    field(w, "heterogeneity_p", f->hetero_p);
    field(w, "variance_split", f->split);
    put(w, ",\"heterogeneous\":%d,\"latent\":\"%s\",\"controls\":%d,\"flagged_pairs\":%d", f->regimes,
        f->latent == QM_PROOF_CLEAR               ? "CLEAR"
        : f->latent == QM_PROOF_DETECTED          ? "DETECTED"
        : f->latent == QM_PROOF_NUMERICAL_FAILURE ? "NUMERICAL_FAILURE"
                                            : "LATENT_NULL_UNVERIFIED",
        f->controls, f->alarms);
    field(w, "min_pair_p", f->min_pair);
    field(w, "spectral", f->spectral);
    field(w, "spectral_threshold", f->threshold);
    put(w, ",\"rows\":[");
    for (int i = 0; i < (int)d->G; i++) {
        Row *r = f->rows + i;
        Design *t = r->design;
        put(w, "%s{\"status\":\"%s\",\"df\":%d,\"influential_sample\":%d", i ? "," : "",
            t->reason         ? t->reason
            : t->fragile      ? "BRIDGE_FRAGILE"
            : r->spike >= .99 ? "SINGLE_SAMPLE_SPIKE"
                              : "CLEAR",
            t->df, r->spike >= .99 ? r->suspect : -1);
        field(w, "detection", r->detection);
        field(w, "variance", r->var);
        field(w, "influence", r->spike);
        put(w, "}");
    }
    put(w, "]}");
}
int qm_proof_export_json(const void *obj, uint32_t kind, qm_write_fn fn, void *ctx) {
    if (!obj || !fn)
        return QM_PROOF_EINVAL;
    Writer w = {.write = fn, .ctx = ctx};
    if (kind == QM_PROOF_FP)
        export_fp(&w, obj);
    else if (kind == QM_PROOF_FIT) {
        const Fit *f = obj;
        put(&w, "[");
        for (int g = 0; g < (int)f->fp->data->G; g++) {
            const Result *r = f->rows + g;
            put(&w, "%s{\"testable\":%d", g ? "," : "", r->ok);
            if (r->ok) {
                if(f->fp->regime==2 && r->df<4)put(&w,",\"warning\":\"LOW_CR2_DF\"");
                field(&w, "effect", r->effect);
                field(&w, "se", r->se);
                field(&w, "df", r->df);
                field(&w, "p_parametric", r->p);
                field(&w, "p_adjusted", r->q);
                field(&w, "rv_q_working_ols", r->rv);
                field(&w, "prior_df", r->d0);
                field(&w, "prior_variance", r->prior);
            }
            put(&w, "}");
        }
        put(&w, "]");
    } else if (kind == QM_PROOF_CERT) {
        const Cert *c = obj;
        put(&w, "{\"status\":\"%s\",\"assignments\":%d,\"exact\":%d,\"sample_hits\":%d",
            !c->b                  ? "CALIBRATION_UNIDENTIFIED"
            : c->status == QM_PROOF_PASS ? "PASS"
            : c->status == QM_PROOF_WARN ? "WARN"
                                   : "FAIL",
            c->b, c->exact, c->hits);
        field(&w, "fpr", c->fpr);
        if (c->b) {
            field(&w, "parametric_fpr", c->parametric);
            put(&w, ",\"target\":\"%s\",\"parametric_status\":\"%s\"",
                c->exact ? "inclusive randomisation" : "parametric",
                c->param_status == QM_PROOF_PASS   ? "PASS"
                : c->param_status == QM_PROOF_WARN ? "WARN"
                                             : "FAIL");
        }
        field(&w, "lower", c->low);
        field(&w, "upper", c->high);
        field(&w, "fwer", c->fwer);
        field(&w, "mask_frequency", c->masked);
        field(&w, "lambda_gc", c->gc);
        if (c->b) {
            char digest[65];
            const Data *d=c->fit->fp->data;
            sha(c->labels,(size_t)c->b*(d->assignment==QM_PROOF_CLUSTER?(size_t)levels21(d->unit,d->N):d->N),digest);
            put(&w, ",\"assignment_sha256\":\"%s\"", digest);
        }
        put(&w, "}");
    } else
        return QM_PROOF_EINVAL;
    return flush(&w);
}

/* Leave out all observations from each biological unit and rerun the
 * estimator including prior selection, without spending calibration draws. */
int qm_influence_c(const FP *f, const uint64_t *head, uint64_t H, qm_write_fn fn, void *ctx) {
    if (!f || !head || !H || !fn || H > f->data->G)
        return QM_PROOF_EINVAL;
    Data d = *f->data;
    if (f->regime || !f->supported || !d.unit || d.family != QM_PROOF_LOG)
        return QM_PROOF_EUNSUPPORTED;
    for (uint64_t j = 0; j < H; j++)
        if (head[j] >= d.G)
            return QM_PROOF_EINVAL;
    int n = d.N, rc = 0;
    double *w = calloc(n, sizeof(double));
    if (!w)
        return QM_PROOF_ENOMEM;
    Writer out = {.write = fn, .ctx = ctx};
    d.weight = w;
    put(&out, "[");
    int first = 1;
    for (int k = 0; k < n; k++) {
        int present = 0;
        for (int i = 0; i < n; i++) {
            present |= d.unit[i] == k;
            w[i] = d.unit[i] == k ? 0 : weight(f->data, i);
        }
        if (!present)
            continue;
        FP *sub = NULL;
        Fit *fit = NULL;
        rc = qm_regime_fingerprint_c(&d, &f->options, &sub);
        if (!rc && sub->supported)
            rc = qm_fit_certified_c(&d, &f->options, sub, &fit);
        if (!rc)
            for (uint64_t j = 0; j < H; j++) {
                Result *r = fit ? fit->rows + head[j] : NULL;
                put(&out, "%s{\"unit\":%d,\"feature\":%llu,\"testable\":%d", first ? "" : ",", k,
                    (unsigned long long)head[j], r && r->ok);
                first = 0;
                if (r && r->ok) {
                    field(&out, "effect", r->effect);
                    field(&out, "se", r->se);
                    field(&out, "p_parametric", r->p);
                    field(&out, "sign", (r->effect > 0) - (r->effect < 0));
                }
                put(&out, "}");
            }
        qm_fit_free(fit);
        qm_fingerprint_free(sub);
        if (rc || out.error)
            break;
    }
    free(w);
    put(&out, "]");
    return rc ? rc : flush(&out);
}
/* One length-delimited little-endian binary64 evidence section. The wrapper
 * supplies IDs and provenance in the manifest. A non-finite value is never
 * encoded in numerical replay. Diagnostic-only bundles have no fit rows. */
static void number(Writer *w, double x) {
    uint64_t u;
    uint8_t b[8];
    if (w->error)
        return;
    if (!isfinite(x)) {
        w->error = QM_PROOF_ENUMERIC;
        return;
    }
    memcpy(&u, &x, 8);
    for (int i = 0; i < 8; i++)
        b[i] = (uint8_t)(u >> (8 * i));
    append(w, b, 8);
}
int qm_emit_proof_receipt(const Data *d, const Opt *o, const FP *f, const Fit *fit, const Cert *c,
                          const uint64_t *head, uint64_t H, qm_write_fn fn, void *ctx) {
    if (!d || !same_options(o, f) || !fn || f->input != d || (H && !head) || H > d->G || !o)
        return QM_PROOF_EINVAL;
    d = f->data;
    int rc = basic(d, o);
    if (rc)
        return rc;
    Writer w = {.write = fn, .ctx = ctx};
    int scope = o->requested_scope, n = d->N, G = d->G;
    if (!scope) {
        number(&w, 0);
        return flush(&w);
    }
    if (f->regime) {
        if (!fit || fit->fp != f || !c || c->fit != fit || !H || scope < 3 || o->min_residual_df != 4 ||
            (scope == 4 && (!c->b || !c->exact || !f->eligible || d->controls || d->anchors)))
            return -5;
        int m = f->regime, p = d->P, A = levels21(d->unit, n),
            B = d->topology == QM_PROOF_CROSSED ? levels21(d->batch, n) : 0;
        int L = d->assignment == QM_PROOF_CLUSTER ? A : n, b = scope == 4 ? c->b : 0;
        double header[] = {QM_PROOF_MAGIC_21,
                           scope,
                           m,
                           n,
                           G,
                           H,
                           p,
                           b,
                           b != 0,
                           o->tau,
                           o->alpha,
                           o->mu_scale_shift,
                           o->rv_fraction,
                           o->fpr_limit,
                           (m == 1   ? 2
                            : m == 2 ? 0
                                     : 14) +
                               !!(d->flags & QM_PROOF_COMPARABLE),
                           m == 1   ? 2500.
                           : m == 2 ? A
                                    : 65536. * A + B};
        for (int i = 0; i < 16; i++)
            number(&w, header[i]);
        for (int i = 0; i < n * p; i++)
            number(&w, d->X[i]);
        for (int i = 0; i < p; i++)
            number(&w, d->C[i]);
        for (int i = 0; i < n; i++)
            number(&w, d->arm[i]);
        for (int i = 0; i < n; i++)
            number(&w, weight(d, i));
        for (int i = 0; i < n; i++)
            number(&w, d->offset ? d->offset[i] : 0);
        for (int i = 0; i < n; i++)
            number(&w, unit(d, i));
        if (B)
            for (int i = 0; i < n; i++)
                number(&w, d->batch[i]);
        if (b && d->stratum)
            for (int i = 0; i < n; i++)
                number(&w, d->stratum[i]);
        for (int j = 0; j < b; j++) {
            for (int i = 0; i < L; i++)
                number(&w, c->labels[(size_t)L * j + i]);
            number(&w, c->sample[j]);
        }
        if (b) {
            double meta[] = {c->fpr,       c->fwer,   c->masked,      c->parametric,
                             o->fpr_limit, c->status, c->param_status};
            for (int i = 0; i < 7; i++)
                number(&w, meta[i]);
        }
        for (size_t j = 0; j < d->G * d->N; j++)
            number(&w, d->Y[j]);
        for (size_t j = 0; j < witness_size(m, G, p); j++)
            number(&w, fit->witness[j]);
        goto headlines;
    }
    if (!fit || fit->fp != f || !c || c->fit != fit || !H || d->family != QM_PROOF_LOG ||
        !two_arm(d, f->base) || f->missing || f->repeated || (scope == QM_PROOF_SCORE && !c->b))
        return QM_PROOF_EUNSUPPORTED;
    for (int i = 0; i < n; i++)
        if (weight(d, i) <= 0)
            return QM_PROOF_EUNSUPPORTED;
    /* Full replay is deliberately bounded to complete randomisation of a
     * single, prespecified two-arm contrast with no adaptive covariates. */
    if (scope == QM_PROOF_FULL &&
        (!c->exact || !c->b || c->b > 4096 || n > 16 || !f->eligible ||
         d->flags != QM_PROOF_SELECTION_DECLARED || d->assignment != QM_PROOF_RANDOM || d->controls || d->anchors ||
         d->weight || d->offset || d->batch || d->stratum || d->estimand != QM_PROOF_RELATIVE ||
         o->min_residual_df != 4 || o->gamma_scale != 0))
        return QM_PROOF_EUNSUPPORTED;
    double header[] = {scope,
                       n,
                       G,
                       H,
                       c->b,
                       c->exact,
                       o->tau,
                       o->alpha,
                       o->mu_scale_shift,
                       o->rv_fraction,
                       f->regimes,
                       isfinite(f->split) ? f->split : 0,
                       !!(d->flags & QM_PROOF_COMPARABLE)};
    for (size_t j = 0; j < sizeof header / 8; j++)
        number(&w, header[j]);
    for (int i = 0; i < n; i++)
        number(&w, d->arm[i]);
    for (int i = 0; i < n; i++)
        number(&w, weight(d, i));
    for (int i = 0; i < n; i++)
        number(&w, d->offset ? d->offset[i] : 0);
    for (int b = 0; b < c->b; b++) {
        for (int i = 0; i < n; i++)
            number(&w, c->labels[(size_t)b * n + i]);
        number(&w, c->sample[b]);
    }
    if (scope == QM_PROOF_FULL) {
        number(&w, c->fpr);
        number(&w, c->fwer);
        number(&w, c->masked);
        number(&w, c->parametric);
        number(&w, o->fpr_limit);
        number(&w, c->status);
        number(&w, c->param_status);
    }
    if (scope >= 3)
        for (size_t j = 0; j < d->G * d->N; j++)
            number(&w, d->Y[j]);
headlines:
    for (uint64_t h = 0; h < H; h++) {
        if (head[h] >= d->G)
            return QM_PROOF_EINVAL;
        int g = head[h];
        Result *r = fit->rows + g;
        if (!r->ok)
            return QM_PROOF_EIDENTIFICATION;
        double lo, hi, err;
        rc = qm_sensitivity(r->effect + o->mu_scale_shift, r->se, r->df, o->tau, o->alpha, &lo, &hi,
                            &err);
        if (rc)
            return rc;
        int draws=f->regime && scope<4?0:c->b;
        int a = draws ? c->strict[g] : 0, b = draws ? c->ties[g] : 0;
        double fields[] = {g,
                           r->effect,
                           r->var,
                           r->se,
                           r->df,
                           r->p,
                           r->prior,
                           r->d0,
                           r->rv,
                           lo,
                           hi,
                           err,
                           f->regime ? 1-r->p : statistic(d, g, d->arm, NULL),
                           a,
                           b,
                           draws ? (a + b + !c->exact) / (double)(c->b + !c->exact) : 1,
                           r->q};
        for (size_t j = 0; j < sizeof fields / 8; j++)
            number(&w, fields[j]);
        for (int i = 0; i < n; i++)
            number(&w, d->Y[g * d->N + i]);
    }
    return flush(&w);
}
static int integer21(double x, int max) { return x >= 0 && x <= max && floor(x) == x; }
static int replay21(const double *x, size_t len, unsigned scope, int layout) {
    if (len < 16 || x[1] < scope || (x[1] != 3 && x[1] != 4) || x[2] < 1 || x[2] > 3 || x[3] < 6 ||
        x[3] > 32768 || x[4] < 1 || x[4] > INT_MAX || x[5] < 1 || x[5] > x[4] || x[6] < 1 || x[6] > 64 ||
        x[3] - x[6] < 4 || x[7] < 0 || x[7] > 1000000 || x[8] != (x[1] == 4) ||
        (x[7] > 0) != (x[1] == 4) || x[9] < 0 || x[10] <= 0 || x[10] >= 1 || x[12] < 0 || x[13] <= 0 ||
        x[13] >= 1 || !integer21(x[14], 15) || x[15] < 1 || x[15] > UINT32_MAX || floor(x[15]) != x[15])
        return 0;
    for (int j = 1; j <= 8; j++)
        if (floor(x[j]) != x[j])
            return 0;
    int m = x[2], n = x[3], G = x[4], H = x[5], p = x[6], B = x[7], ok = 0;
    uint32_t aux = (uint32_t)x[15];
    int A = m == 3                   ? (int)(aux >> 16)
            : m == 2 && aux <= 32768 ? (int)aux
                                     : n,
        nb = m == 3 ? (int)(aux & 65535) : 0;
    if ((m == 1 && aux != 2500) || (m == 2 && (A < (B ? 4 : 3) || aux > 32768 || B > 4096)) || A > n || A < 1 ||
        nb > n || (m == 3 && (A >= n || nb == 1)) ||
        ((int)x[14] & 14) != (m == 1   ? 2
                              : m == 2 ? 0
                                       : 14) ||
        (m == 1 && (double)G * B * n > 2000000) || (m == 3 && (double)G * B > 32768))
        return 0;
    size_t nw = witness_size(m, G, p), base = 16 + n * p + p + (4 + (nb > 0)) * n,
           fixed = base + (B ? 7 : 0) + (size_t)G * n + nw + (size_t)H * (17 + n);
    int cluster = layout & 1, strat = layout >> 1, L = cluster ? A : n;
    if ((!B && layout) || (B && m == 2 && !cluster) || (m == 1 && cluster) ||
        len != fixed + (size_t)B * (L + 1) + strat * n)
        return 0;
    const double *arm = x + 16 + n * p + p, *stream = x + base + strat * n,
                 *meta = stream + (size_t)B * (L + 1), *Y = meta + (B ? 7 : 0), *wit = Y + (size_t)G * n,
                 *rec = wit + nw;
    int32_t *ids = calloc(n * 4, sizeof(int32_t));
    uint8_t *seen21 = calloc(G, 1);
    Fit fit = {0};
    Cert cert = {.fit = &fit};
    if (!ids || !seen21)
        goto end;
    Data d = {.G = G,
              .N = n,
              .P = p,
              .Q = 1,
              .Y = Y,
              .X = x + 16,
              .C = x + 16 + n * p,
              .arm = ids,
              .weight = arm + n,
              .offset = arm + 2 * n,
              .unit = ids + n,
              .batch = nb ? ids + 2 * n : NULL,
              .stratum = strat ? ids + 3 * n : NULL,
              .topology = m == 3 ? (nb ? QM_PROOF_CROSSED : QM_PROOF_REPEATED) : QM_PROOF_INDEPENDENT,
              .family = m == 1 ? QM_PROOF_COUNT : QM_PROOF_LOG,
              .assignment = cluster ? QM_PROOF_CLUSTER : QM_PROOF_RANDOM};
    FP fp = {.data = &d, .regime = m};
    fit.fp = &fp;
    Opt opt = {.alpha = x[10],
               .tau = x[9],
               .mu_scale_shift = x[11],
               .rv_fraction = x[12],
               .fpr_limit = x[13],
               .enumeration_limit = B};
    int first[32768] = {0}, levels = 0, ones = 0;
    for (int i = 0; i < n; i++) {
        if (!integer21(arm[i], 1) || !(d.weight[i] > 0) || !integer21(arm[3 * n + i], A - 1) ||
            (nb && !integer21(arm[4 * n + i], nb - 1)) || (strat && !integer21(x[base + i], L - 1)) ||
            (m == 1 && (d.weight[i] != 1 || d.offset[i] <= 0)))
            goto end;
        ids[i] = arm[i];
        ids[n + i] = arm[3 * n + i];
        if (nb)
            ids[2 * n + i] = arm[4 * n + i];
        if (strat)
            ids[3 * n + i] = x[base + i];
        int k = ids[n + i], j = first[k] - 1;
        if (j < 0) {
            first[k] = i + 1;
            levels++;
            ones += ids[i];
        } else if (d.assignment == QM_PROOF_CLUSTER &&
                   (ids[j] != ids[i] || ids[3 * n + i] != ids[3 * n + j]))
            goto end;
    }
    if (levels != A || (B && d.assignment == QM_PROOF_CLUSTER && (ones < 2 || A - ones < 2)) ||
        (nb && levels21(d.batch, n) != nb))
        goto end;
    if (m == 1)
        for (size_t i = 0; i < (size_t)G * n; i++)
            if (Y[i] < 0 || Y[i] > 0x1p53 || floor(Y[i]) != Y[i])
                goto end;
    fit.rows = calloc(G, sizeof(Result));
    if (!fit.rows || family21(&d, &opt, m, &fit, NULL, wit))
        goto end;
    for (size_t j = 0; j < nw; j++)
        if (!(fabs(wit[j] - fit.witness[j]) < 1e-10))
            goto end;
    if (m == 3)
        for (int g = 0; g < G; g++) {
            double face = wit[6 + 3 * (size_t)G + g];
            if (!integer21(face, 7))
                goto end;
            for (int j = 0; j < 3; j++) {
                double v = wit[6 + 3 * (size_t)g + j];
                if (v < 0 || (v > 0) != !!((int)face & (1 << j)))
                    goto end;
            }
        }
    if (B) {
        /* Canonical enumeration is a bijection of the product orbit.
         * Comparing each block also rules out duplicate bit masks. */
        if (orbit21(&d, &opt, &cert) || cert.b != B || !cert.exact)
            goto end;
        for (int b = 0; b < B; b++) {
            for (int i = 0; i < L; i++)
                if (stream[i] != cert.labels[(size_t)b * L + i])
                    goto end;
            if (!integer21(stream[L], G - 1))
                goto end;
            cert.sample[b] = stream[L];
            stream += L + 1;
        }
        if (audit21(&d, &opt, &cert))
            goto end;
        double stats[] = {cert.fpr,      cert.fwer,   cert.masked,      cert.parametric,
                          opt.fpr_limit, cert.status, cert.param_status};
        for (int i = 0; i < 7; i++)
            if (meta[i] != stats[i])
                goto end;
    }
    for (int h = 0; h < H; h++, rec += 17 + n) {
        if (!integer21(rec[0], G - 1))
            goto end;
        int g = rec[0];
        Result r = fit.rows[g];
        if (seen21[g]++ || !r.ok || memcmp(rec + 17, Y + (size_t)g * n, n * sizeof(double)))
            goto end;
        int a = B ? cert.strict[g] : 0, b = B ? cert.ties[g] : 0;
        double lo, hi, err;
        if (qm_sensitivity(r.effect + opt.mu_scale_shift, r.se, r.df, opt.tau, opt.alpha, &lo, &hi, &err))
            goto end;
        double expected[] = {
            g,    r.effect, r.var, r.se, r.df,    r.p, r.prior, r.d0,
            r.rv, lo,       hi,    err,  1 - r.p, a,   b,       B ? (a + b) / (double)B : 1,
            r.q};
        for (int j = 1; j <= 16; j++) {
            if (j == 5 || j == 16) {
                if (rec[j] <= 0 || fabs(log(expected[j]) - log(rec[j])) >= 1e-7 ||
                    (rec[j] <= opt.alpha) != (expected[j] <= opt.alpha))
                    goto end;
            } else if (j == 9 || j == 10) {
                if (fabs(expected[j] - rec[j]) > 1e-7 * expected[j])
                    goto end;
            } else if (j >= 13 ? rec[j] != expected[j] : !(fabs(rec[j] - expected[j]) < 1e-10))
                goto end;
        }
    }
    ok = 1;
end:
    free(ids);
    free(seen21);
    free(fit.rows);
    free(fit.witness);
    free(cert.labels);
    free(cert.sample);
    free(cert.strict);
    free(cert.ties);
    return ok;
}
/* BEGIN REPLAY */
/* Independent two-cell normal equations and fixed-grid chi-square quadrature. */
static long double difference(const double *y, const double *offset, const double *arm, int n) {
    long double sum[2] = {0}, ref = y[0] - offset[0];
    int cnt[2] = {0};
    for (int i = 0; i < n; i++) {
        int a = arm[i] != 0;
        sum[a] += (y[i] - offset[i]) - ref;
        cnt[a]++;
    }
    return arm_difference(sum[0], sum[1], cnt[0], cnt[1]);
}
static long double replay_tolerance(const double *y, const double *offset, int n) {
    long double scale = 0, ref = y[0] - offset[0];
    for (int i = 0; i < n; i++)
        scale = fmaxl(scale, fabsl((y[i] - offset[i]) - ref));
    return 8 * DBL_EPSILON * scale;
}
static double replay_variance(const double *y, const double *a, const double *w, const double *offset,
                              int n, double *beta, double *cov, double *spike) {
    double s[2] = {0}, u[2] = {0}, ss = 0, largest = 0;
    double ref = y[0] - offset[0], norm2 = 0;
    for (int i = 0; i < n; i++) {
        int j = a[i] != 0;
        s[j] += w[i];
        double z = y[i] - offset[i] - ref;
        u[j] += w[i] * z;
        norm2 += w[i] * z * z;
    }
    u[0] /= s[0];
    u[1] /= s[1];
    *beta = u[1] - u[0];
    *cov = 1 / s[0] + 1 / s[1];
    for (int i = 0; i < n; i++) {
        int j = a[i] != 0;
        double e = y[i] - offset[i] - ref - u[j], v = w[i] * e * e;
        ss += v;
        largest = fmax(largest, v / (1 - w[i] / s[j]));
    }
    if (!residual_ok(ss, norm2, n)) {
        *spike = 1;
        return 0;
    }
    *spike = largest / ss;
    return ss / (n - 2);
}
static double replay_gamma(double b, double s, double df, double tau, double gamma) {
    double k = df / 2, sum = 0, den = 0;
    for (int i = -2400; i <= 1200; i++) {
        double x = i / (100 * sqrt(k)), w = exp(k * (x - expm1(x)));
        double v = sqrt(2 * (s * s * exp(-x) + gamma * gamma));
        sum += w * (erfc((fabs(b) - tau) / v) + erfc((fabs(b) + tau) / v));
        den += w;
    }
    return sum / (2 * den);
}
static int close_value(double a, double b) { return fabs(a - b) <= 1e-10 + 1e-8 * fabs(b); }
/* Exact whole-pipeline replay. Validate the randomisation orbit by
 * cardinality, arm sizes and uniqueness, not by trusting the generator. */
static int full_replay(const double *x, const double *stream, const double *Y) {
    int n = x[1], G = x[2], B = x[4], k = 0;
    const double *arm = x + 13, *w = arm + n, *off = w + n, *meta = Y - 7;
    if (n > 16 || !B || B > 4096 || x[5] != 1 || x[10] || x[12])
        return 0;
    for (int i = 0; i < n; i++) {
        if (w[i] != 1 || off[i] != 0)
            return 0;
        k += arm[i] != 0;
    }
    if (k < 2 || n - k < 2)
        return 0;
    int possible = 1;
    for (int j = 1; j <= k; j++)
        possible = possible * (n - j + 1) / j;
    if (possible != B)
        return 0;
    uint8_t seen[65536] = {0};
    for (int j = 0; j < B; j++) {
        const double *label = stream + (size_t)j * (n + 1);
        unsigned id = 0;
        int count = 0;
        for (int i = 0; i < n; i++) {
            if (label[i] != 0 && label[i] != 1)
                return 0;
            id = (id << 1) | (label[i] != 0);
            count += label[i] != 0;
        }
        if (count != k || seen[id]++ || label[n] < 0 || label[n] >= G || label[n] != floor(label[n]))
            return 0;
    }
    size_t total = (size_t)G * B;
    long double *scores = calloc(total, sizeof *scores), *ordered = calloc(B, sizeof *ordered);
    double *sort = calloc(G, sizeof(double));
    double *v = calloc(G, sizeof(double)), *beta = calloc(G, sizeof(double));
    uint8_t *mask = calloc(total, 1);
    int ok = 0;
    if (!scores || !ordered || !sort || !mask || !v || !beta)
        goto finish;
    double hits = 0, masked = 0, fwer = 0, param = 0, alpha = x[7];
    for (int j = 0; j < B; j++) {
        const double *label = stream + (size_t)j * (n + 1);
        int m = 0;
        double cov = 0;
        for (int g = 0; g < G; g++) {
            size_t idx = (size_t)g * B + j;
            const double *y = Y + (size_t)g * n;
            double spike;
            scores[idx] = difference(y, off, label, n);
            v[g] = replay_variance(y, label, w, off, n, beta + g, &cov, &spike);
            mask[idx] = !(v[g] > 0 && spike < .99);
            if (!mask[idx])
                sort[m++] = v[g];
        }
        double pv = 0, pd = 0;
        if (m >= 4) {
            pv = median(sort, m);
            for (int i = 0; i < m; i++)
                sort[i] = fabs(log(sort[i] / pv));
            double t = median(sort, m) * 1.4826;
            pd = 2 / (.25 + t * t);
        }
        for (int g = 0; g < G; g++) {
            size_t idx = (size_t)g * B + j;
            if (!mask[idx]) {
                double df = n - 2 + pd, se = sqrt(cov * ((n - 2) * v[g] + pd * pv) / df);
                double p = treat(beta[g], se, df, x[6]);
                mask[idx] = !(p > 0 && p <= 1);
                param += !mask[idx] && p <= alpha;
            }
            masked += mask[idx];
        }
    }
    for (int g = 0; g < G; g++) {
        long double *row = scores + (size_t)g * B;
        long double tol = replay_tolerance(Y + (size_t)g * n, off, n);
        memcpy(ordered, row, B * sizeof *ordered);
        qsort(ordered, B, sizeof *ordered, score_order);
        for (int j = 0; j < B; j++) {
            row[j] = mask[(size_t)g * B + j] ? 1 : right_tail(ordered, B, row[j], tol);
            hits += row[j] <= alpha;
        }
    }
    for (int j = 0; j < B; j++) {
        for (int g = 0; g < G; g++)
            sort[g] = scores[(size_t)g * B + j];
        qsort(sort, G, sizeof(double), order);
        for (int g = 0; g < G; g++)
            if (sort[g] * G / (g + 1) <= alpha) {
                fwer++;
                break;
            }
    }
    int weak = masked / total > .1 || B < 1 / alpha;
    ok = hits / total == meta[0] && fwer / B == meta[1] && masked / total == meta[2] &&
         param / total == meta[3] && (hits / total > meta[4] ? 2 : weak) == meta[5] &&
         (param / total > meta[4] ? 2 : weak) == meta[6];
finish:
    free(scores);
    free(ordered);
    free(sort);
    free(v);
    free(beta);
    free(mask);
    return ok;
}
static int replay_v20(const double *x, size_t len, unsigned scope) {
    if (!len || *x < scope || *x > 4)
        return 0;
    if (!*x)
        return len == 1;
    if (len < 13 || ((scope == 1 || *x == 1) && !x[4]) || (x[5] != 0 && x[5] != 1) || x[1] < 6 ||
        x[1] > 32768 || x[2] < 1 || x[2] > 2147483647 || x[3] < 1 || x[3] > x[2] || x[4] < 0 ||
        x[4] > 1000000)
        return 0;
    for (int j = 0; j <= 5; j++)
        if (x[j] != floor(x[j]))
            return 0;
    int n = x[1], G = x[2], H = x[3], B = x[4], exact = x[5], raw = *x >= 3;
    size_t start = 13 + 7 * (*x == 4) + 3 * n + (size_t)B * (n + 1), rows = raw ? (size_t)G * n : 0;
    if (start + rows + (size_t)H * (17 + n) != len)
        return 0;
    const double *a = x + 13, *w = a + n, *offset = w + n, *stream = offset + n, *Y = x + start,
                 *r = Y + rows;
    double tau = x[6], alpha = x[7], shift = x[8], fraction = x[9], split = x[11], pv[2] = {0},
           pd[2] = {0};
    for (int i = 0; i < n; i++)
        if ((a[i] != 0 && a[i] != 1) || w[i] <= 0)
            return 0;
    if (*x == 4 && !full_replay(x, stream, Y))
        return 0;
    if (raw) {
        double *var = calloc(G, sizeof(double)), *z = calloc(G, sizeof(double));
        if (!var || !z) {
            free(var);
            free(z);
            return 0;
        }
        int k = 0;
        for (int g = 0; g < G; g++) {
            double b, v, l, t = replay_variance(Y + (size_t)g * n, a, w, offset, n, &b, &v, &l);
            if (t > 0)
                z[k++] = t;
            if (l < .99)
                var[g] = t;
        }
        int hetero = 0;
        if (x[12] && k > 1) {
            qsort(z, k, sizeof(double), order);
            hetero = ibeta((n - 2) / 2., (n - 2) / 2., z[0] / (z[0] + z[k - 1])) * k * (k - 1.) <= .05;
            double total = 0, left = 0, best = -1;
            for (int i = 0; i < k; i++)
                total += log(z[i]);
            for (int i = 1; i < k; i++) {
                left += log(z[i - 1]);
                double between = (left / i - (total - left) / (k - i)) * sqrt(i * (double)(k - i));
                if (between * between > best) {
                    best = between * between;
                    split = sqrt(z[i - 1]) * sqrt(z[i]);
                }
            }
        }
        if (hetero != x[10] || (hetero && !close_value(split, x[11]))) {
            free(var);
            free(z);
            return 0;
        }
        for (int j = 0; j <= hetero; j++) {
            k = 0;
            for (int g = 0; g < G; g++)
                if (var[g] > 0 && (hetero && var[g] > split) == j)
                    z[k++] = var[g];
            if (k < 4)
                continue;
            pv[j] = median(z, k);
            for (int i = 0; i < k; i++)
                z[i] = fabs(log(z[i] / pv[j]));
            double t = median(z, k) * 1.4826;
            pd[j] = 2 / (.25 + t * t);
        }
        /* Independently reconstruct the full BH family, including p=1 masks. */
        for (int g = 0; g < G; g++) {
            z[g] = 1;
            if (var[g] <= 0)
                continue;
            double b, v, l;
            replay_variance(Y + (size_t)g * n, a, w, offset, n, &b, &v, &l);
            int j = hetero && var[g] > split;
            double df = n - 2 + pd[j], se = sqrt(v * ((n - 2) * var[g] + pd[j] * pv[j]) / df);
            double p = treat(b, se, df, tau);
            if (p > 0 && p <= 1)
                z[g] = p;
        }
        memcpy(var, z, G * sizeof(double));
        qsort(z, G, sizeof(double), order);
        int ok = 1;
        for (int h = 0; h < H; h++) {
            const double *t = r + (size_t)h * (17 + n);
            if (t[0] < 0 || t[0] >= G || floor(t[0]) != t[0]) {
                ok = 0;
                break;
            }
            double p = var[(int)t[0]], q = 1;
            for (int g = G - 1; g >= 0 && z[g] >= p; g--)
                q = fmin(q, z[g] * G / (g + 1));
            if (!(q > 0 && t[16] > 0 && fabs(log(q) - log(t[16])) < 1e-7) ||
                (q <= alpha) != (t[16] <= alpha))
                ok = 0;
        }
        free(var);
        free(z);
        if (!ok)
            return 0;
    }
    for (int h = 0; h < H; h++, r += 17 + n) {
        if (r[0] < 0 || r[0] >= G || floor(r[0]) != r[0])
            return 0;
        const double *y = r + 17;
        if (raw && memcmp(y, Y + (size_t)r[0] * n, n * sizeof(double)))
            return 0;
        long double obs = difference(y, offset, a, n);
        long double tol = replay_tolerance(y, offset, n);
        int gt = 0, eq = 0;
        for (int b = 0; b < B; b++) {
            const double *label = stream + (size_t)b * (n + 1);
            for (int i = 0; i < n; i++)
                if (label[i] != 0 && label[i] != 1)
                    return 0;
            long double t = difference(y, offset, label, n);
            if (!isfinite(t))
                return 0;
            gt += t > obs + tol;
            eq += t >= obs - tol && t <= obs + tol;
        }
        if (!close_value(obs, r[12]) || gt != r[13] || eq != r[14] ||
            (B && (gt + eq + !exact) / (double)(B + !exact) != r[15]))
            return 0;
        if (*x == 1)
            continue;
        double b, v, l, var = replay_variance(y, a, w, offset, n, &b, &v, &l);
        int j = x[10] && var > split;
        double prior_v = raw ? pv[j] : r[6], df0 = raw ? pd[j] : r[7];
        double df = n - 2 + df0, se = sqrt(v * ((n - 2) * var + df0 * prior_v) / df);
        double p = treat(b, se, df, tau);
        double f = fraction * fabs(b) / sqrt(v * var * (n - 2)), rv = 2 * f / (hypot(f, 2) + f);
        if (l >= .99 || !close_value(b, r[1]) || !close_value(var, r[2]) || !close_value(se, r[3]) ||
            !close_value(df, r[4]) || !close_value(prior_v, r[6]) || !close_value(df0, r[7]) ||
            !(p > 0 && r[5] > 0 && fabs(log(p) - log(r[5])) <= (p < 1e-100 ? 1e-6 : 9.99e-8)) ||
            (p <= alpha) != (r[5] <= alpha) || !(fabs(rv - r[8]) <= 1e-8))
            return 0;
        if (treat(b + shift, se, df, tau) >= alpha || fabs(b + shift) <= tau) {
            if (r[9] || r[10])
                return 0;
        } else if (!(r[9] >= 0 && r[10] > 0 && r[10] >= r[9] && r[10] - r[9] <= 1.01e-10 * r[10] &&
                     replay_gamma(b + shift, se, df, tau, r[10] * (1 - 1e-7)) <= alpha &&
                     replay_gamma(b + shift, se, df, tau, r[10] * (1 + 1e-7)) >= alpha))
            return 0;
    }
    return 1;
}
int qm_verify_proof_c(const uint8_t *manifest, uint64_t m, const uint8_t *evidence, uint64_t n,
                      uint32_t scope) {
    const char key[] = "{\"content_sha256\":\"";
    const char second[] = "\",\"evidence_sha256\":\"";
    if (!manifest || !evidence || m < 256 || m > SIZE_MAX - 72 || !n || n > SIZE_MAX - 72 || n % 8 ||
        scope > 4 || memcmp(manifest, key, sizeof key - 1))
        return -6;
    size_t pos = sizeof key - 1 + 64;
    if (memcmp(manifest + pos, second, sizeof second - 1))
        return -6;
    char hex[65];
    sha(evidence, n, hex);
    if (memcmp(manifest + pos + sizeof second - 1, hex, 64))
        return -6;
    /* The run record is separate from deterministic analysis content. */
    const char run[] = ",\"run_sha256\":\"";
    const size_t end = m - (sizeof run - 1 + 64 + 2);
    if (end <= pos || memcmp(manifest + end, run, sizeof run - 1) || manifest[m - 2] != '"' ||
        manifest[m - 1] != '}')
        return -6;
    /* A 2.1 content seal also binds the run digest. */
    const uint8_t magic[] = {0, 0, 0, 0, 0, 0x94, 0x9f, 0x40};
    int modern = n >= 8 && !memcmp(evidence, magic, 8);
    sha(manifest + pos, (modern ? m : end) - pos, hex);
    if (memcmp(manifest + sizeof key - 1, hex, 64))
        return -6;
    double *x = malloc(n);
    if (!x)
        return -3;
    for (size_t i = 0; i < n / 8; i++) {
        uint64_t u = 0;
        for (int j = 7; j >= 0; j--)
            u = (u << 8) | evidence[8 * i + j];
        memcpy(x + i, &u, 8);
        if (!isfinite(x[i])) {
            free(x);
            return -6;
        }
    }
    int ok;
#ifndef QM_LEGACY_ONLY
    if (modern) {
        const char prefix[] = "\",\"assignment_layout\":";
        size_t j = pos + sizeof second - 1 + 64;
        int layout = manifest[j + sizeof prefix - 1] - '0';
        ok = !memcmp(manifest + j, prefix, sizeof prefix - 1) && layout >= 0 && layout <= 3 &&
             manifest[j + sizeof prefix] == ',' && replay21(x, n / 8, scope, layout);
    } else
#endif
        ok = replay_v20(x, n / 8, scope);
    free(x);
    return ok ? 0 : -6;
}
#ifdef QM_STANDALONE
static uint8_t *read_file(const char *file, size_t *n) {
    FILE *f = fopen(file, "rb");
    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END)) {
        fclose(f);
        return NULL;
    }
    long size = ftell(f);
    rewind(f);
    if (size <= 0) {
        fclose(f);
        return NULL;
    }
    uint8_t *buf = malloc(size);
    if (buf && fread(buf, 1, size, f) != (size_t)size) {
        free(buf);
        buf = NULL;
    }
    fclose(f);
    *n = size;
    return buf;
}
/* Check both source files alongside the evidence. The caller still
 * needs a separately held receipt digest before running bundled code. */
static int source_seals(const char *receipt) {
    const char *slash = strrchr(receipt, '/');
    size_t dir = slash ? (size_t)(slash - receipt) + 1 : 0;
    char *path = malloc(dir + 16), hash[65];
    if (!path)
        return 0;
    memcpy(path, receipt, dir);
    strcpy(path + dir, "SHA256SUMS");
    size_t length = 0;
    uint8_t *sums = read_file(path, &length);
    int ok = sums != NULL;
    const char *names[] = {"receipt.json", "evidence.qmb", "verify.c", "verify.R"};
    size_t pos = 0;
    for (int i = 0; i < 4 && ok; i++) {
        size_t len = strlen(names[i]), n = 0;
        if (pos + 67 + len > length || memcmp(sums + pos + 66, names[i], len)) {
            ok = 0;
            break;
        }
        strcpy(path + dir, names[i]);
        uint8_t *bytes = read_file(path, &n);
        if (!bytes) {
            ok = 0;
            break;
        }
        sha(bytes, n, hash);
        free(bytes);
        ok = !memcmp(hash, sums + pos, 64);
        pos += 67 + len;
    }
    free(sums);
    free(path);
    return ok && length == pos;
}
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    size_t m = 0, n = 0;
    char hash[65];
    uint8_t *manifest = read_file(argv[1], &m), *data = read_file(argv[2], &n);
    if (manifest)
        sha(manifest, m, hash);
    int ok = manifest && data && !strcmp(hash, TRUSTED) && source_seals(argv[1]) &&
             !qm_verify_proof_c(manifest, m, data, n, REQUIRED);
    free(manifest);
    free(data);
    if (ok)
        puts("PASS");
    return !ok;
}
#endif
/* END REPLAY */
