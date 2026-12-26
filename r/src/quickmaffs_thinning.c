#include "qm_thinning.h"
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

uint32_t qm_thinning_abi(void) { return QM_THIN_ABI; }

typedef struct {
    uint64_t lo, hi, il, ih;
} rng;

static uint64_t mix(uint64_t *s)
{
    uint64_t z = (*s += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static uint64_t high_product(uint64_t a, uint64_t b)
{
    uint64_t al = (uint32_t)a, bl = (uint32_t)b, ah = a >> 32, bh = b >> 32;
    uint64_t t = ah * bl + ((al * bl) >> 32);
    return ah * bh + (t >> 32) + ((al * bh + (uint32_t)t) >> 32);
}

static uint64_t next64(rng *r)
{
    const uint64_t ml = UINT64_C(0x4385df649fccf645), mh = UINT64_C(0x2360ed051fc65da4);
    uint64_t lo = r->lo * ml + r->il;
    r->hi = r->hi * ml + r->lo * mh + high_product(r->lo, ml) + r->ih + (lo < r->il);
    r->lo = lo;
    uint64_t x = r->hi ^ lo, rot = r->hi >> 58;
    return (x >> rot) | (x << ((-rot) & 63));
}

static rng stream(uint64_t seed, uint32_t domain, uint32_t split, uint32_t cell, uint32_t gene)
{
    uint64_t h = ((uint64_t)domain << 32) | split, l = ((uint64_t)cell << 32) | gene;
    uint64_t s = seed ^ h;
    s = mix(&s) ^ l;
    rng r;
    r.il = (l << 1) | 1;
    r.ih = (h << 1) | (l >> 63);
    r.lo = mix(&s) + r.il;
    r.hi = mix(&s) + r.ih + (r.lo < r.il);
    next64(&r);
    return r;
}

int32_t qm_rng_vector_v1(uint64_t seed, uint32_t domain, uint32_t split, uint32_t cell, uint32_t gene,
                         int32_t n, uint64_t *out)
{
    if (!domain || domain > INT32_MAX || n < 1 || !out) return QM_THIN_EINVAL;
    rng r = stream(seed, domain, split, cell, gene);
    for (int i = 0; i < n; i++) out[i] = next64(&r);
    return QM_THIN_OK;
}

static uint64_t bounded(rng *r, uint64_t bound)
{
    uint64_t x, threshold = (-bound) % bound;
    do x = next64(r);
    while (x < threshold);
    return x % bound;
}

static int cmp_id(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static int ids(const uint32_t *id, int64_t n)
{
    if (!id || n <= 0) return QM_THIN_EINVAL;
    if (n > INT32_MAX || (uint64_t)n > SIZE_MAX / 8) return QM_THIN_EOVERFLOW;
    for (int64_t i = 1; i < n; i++) {
        if (id[i] > id[i - 1]) continue;
        uint32_t *tmp = malloc(n * sizeof(*tmp));
        if (!tmp) return QM_THIN_ENOMEM;
        memcpy(tmp, id, n * sizeof(*tmp));
        qsort(tmp, n, sizeof(*tmp), cmp_id);
        int rc = QM_THIN_OK;
        for (int64_t j = 1; j < n; j++)
            if (tmp[j] == tmp[j - 1]) rc = QM_THIN_EINVAL;
        free(tmp);
        return rc;
    }
    return QM_THIN_OK;
}

static uint64_t gcd64(uint64_t a, uint64_t b)
{
    while (b) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

int32_t qm_thin_csr_u64_v1(int64_t nc, int64_t ng, int64_t nz, const uint64_t *y, const int32_t *ix,
                           const int64_t *ptr, const uint32_t *ci, const uint32_t *gi, int32_t trans,
                           int32_t family, uint64_t a, uint64_t b, const uint64_t *c, const uint64_t *d,
                           uint64_t seed, uint32_t split, int32_t nt, uint64_t *A, uint64_t *B)
{
    int nb = family == QM_THIN_NB_KNOWN || family == QM_THIN_NB_PLUGIN;
    if (!ptr || nz < 0 || (nz && (!y || !ix || !A || !B || A == B || A == y || B == y)) ||
        (trans != 0 && trans != 1) || nt < 1 || nt > 1024 || family < 1 || family > 4 || !a || a >= b ||
        gcd64(a, b) != 1 || (nb && (!c || !d)))
        return QM_THIN_EINVAL;
    if ((uint64_t)nz > SIZE_MAX / 8 || nc > INT32_MAX || ng > INT32_MAX) return QM_THIN_EOVERFLOW;
    int rc = ids(ci, nc);
    if (rc || (rc = ids(gi, ng))) return rc;
    int64_t nr = trans ? ng : nc, cols = trans ? nc : ng;
    if (ptr[0] || ptr[nr] != nz) return QM_THIN_ECSR;
    if (nb)
        for (int64_t g = 0; g < ng; g++) {
            if (!c[g] || !d[g] || gcd64(c[g], d[g]) != 1) return QM_THIN_EINVAL;
            if (c[g] > UINT64_MAX / b || d[g] > UINT64_MAX / b) return QM_THIN_EOVERFLOW;
        }
    /* One row stamp per column, no allocation in the coordinate loop. */
    uint32_t *seen = calloc(cols, sizeof(*seen));
    if (!seen) return QM_THIN_ENOMEM;
    for (int64_t i = 0; i < nr && !rc; i++) {
        if (ptr[i + 1] < ptr[i] || ptr[i + 1] > nz) {
            rc = QM_THIN_ECSR;
            break;
        }
        for (int64_t j = ptr[i]; j < ptr[i + 1]; j++) {
            int32_t x = ix[j];
            if (x < 0 || x >= cols || seen[x] == i + 1) {
                rc = QM_THIN_ECSR;
                break;
            }
            seen[x] = (uint32_t)i + 1;
            int64_t g = trans ? i : x;
            if (nb && y[j] && y[j] - 1 > (UINT64_MAX - b * c[g]) / (b * d[g])) {
                rc = QM_THIN_EOVERFLOW;
                break;
            }
        }
    }
    free(seen);
    if (rc) return rc;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (int64_t i = 0; i < nr; i++) {
        for (int64_t j = ptr[i]; j < ptr[i + 1]; j++) {
            int64_t g = trans ? i : ix[j], cell = trans ? ix[j] : i;
            rng r = stream(seed, nb ? 2 : 1, split, ci[cell], gi[g]);
            uint64_t m = 0;
            if (nb) {
                uint64_t step = b * d[g], first = a * c[g], total = b * c[g];
                for (uint64_t k = 0; k < y[j]; k++)
                    m += bounded(&r, total + step * k) < first + step * m;
            } else {
                for (uint64_t k = 0; k < y[j]; k++) m += bounded(&r, b) < a;
            }
            A[j] = m;
            B[j] = y[j] - m;
        }
    }
    return QM_THIN_OK;
}

static double normal(uint64_t seed, uint32_t split, uint32_t cell, uint32_t gene)
{
    rng r = stream(seed, 3, split, cell, gene);
    double u = ((next64(&r) >> 12) + .5) * 0x1p-52;
    double v = (next64(&r) >> 11) * 0x1p-53;
    return sqrt(-2 * log(u)) * cos(6.2831853071795864769 * v);
}

static int finite_vec(const double *x, int64_t n)
{
    if (!x) return 0;
    for (int64_t i = 0; i < n; i++)
        if (!isfinite(x[i])) return 0;
    return 1;
}

int32_t qm_thin_gaussian_diag_v1(int64_t nc, int64_t ng, const double *y, const double *sd,
                                 const uint32_t *ci, const uint32_t *gi, double rho, uint64_t seed,
                                 uint32_t split, int32_t nt, double *A, double *B)
{
    if (!A || !B || !y || !sd || A == B || y == A || y == B || nt < 1 || nt > 1024 ||
        !(rho > 0 && rho < 1) || nc < 1 || ng < 1)
        return QM_THIN_EINVAL;
    if ((uint64_t)nc > SIZE_MAX / 8 / (uint64_t)ng) return QM_THIN_EOVERFLOW;
    int rc = ids(ci, nc);
    if (rc || (rc = ids(gi, ng))) return rc;
    for (int64_t j = 0; j < ng; j++)
        if (!(sd[j] > 0 && sd[j] < DBL_MAX / 16)) return QM_THIN_ERANGE;
    for (int64_t i = 0; i < nc * ng; i++)
        if (!(fabs(y[i]) < DBL_MAX / 2)) return QM_THIN_ERANGE;
    double scale = sqrt(rho * (1 - rho));
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt)
#endif
    for (int64_t i = 0; i < nc; i++) {
        for (int64_t j = 0; j < ng; j++) {
            int64_t t = i * ng + j;
            double w = scale * sd[j] * normal(seed, split, ci[i], gi[j]);
            A[t] = rho * y[t] + w;
            B[t] = (1 - rho) * y[t] - w;
        }
    }
    return QM_THIN_OK;
}

int32_t qm_thin_gaussian_block_v1(int64_t n, const double *y, const double *L, double rho, uint64_t seed,
                                  uint32_t split, uint32_t block, int32_t nt, double *A, double *B)
{
    if (n < 1 || !A || !B || !L || !y || A == B || A == y || B == y || nt < 1 || nt > 1024 ||
        !(rho > 0 && rho < 1))
        return QM_THIN_EINVAL;
    if (n > INT32_MAX || (uint64_t)n > SIZE_MAX / 8 / (uint64_t)n) return QM_THIN_EOVERFLOW;
    for (int64_t i = 0; i < n; i++) {
        if (!(L[i * n + i] > 0) || !(fabs(y[i]) < DBL_MAX / 2)) return QM_THIN_ERANGE;
        for (int64_t j = 0; j < n; j++)
            if (!(fabs(L[i * n + j]) < DBL_MAX / 16 / n) || (j > i && L[i * n + j])) return QM_THIN_EINVAL;
    }
    double *z = malloc(n * sizeof(*z));
    if (!z) return QM_THIN_ENOMEM;
    for (int64_t i = 0; i < n; i++) z[i] = normal(seed, split, block, (uint32_t)i);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt)
#endif
    for (int64_t i = 0; i < n; i++) {
        double w = 0;
        for (int64_t j = 0; j <= i; j++) w += L[i * n + j] * z[j];
        w *= sqrt(rho * (1 - rho));
        A[i] = rho * y[i] + w;
        B[i] = (1 - rho) * y[i] - w;
    }
    free(z);
    return QM_THIN_OK;
}

/* Rejection sampling on unordered pairs. Sort the discovery counts and
 * original counts separately so the random map is invariant to orientation. */
static int crossed(rng *r, uint64_t u, uint64_t v, uint64_t a, uint64_t b)
{
    if (u == v || b > u) return 0;
    while (next64(r) & 1) {
        uint64_t j = a;
        while (j < b && bounded(r, v - j) < u - j) j++;
        if (j == b) return 1;
    }
    return 0;
}

static int check_score(int64_t n, int k, const double *z, const double *m, uint64_t draws, int nt,
                       uint64_t *ge, double *p)
{
    if (n <= 0 || k <= 0 || !draws || !ge || !p || nt < 1 || nt > 1024) return QM_THIN_EINVAL;
    if (draws > UINT32_MAX || n > INT32_MAX || (uint64_t)n > SIZE_MAX / 8 / k ||
        (uint64_t)k > SIZE_MAX / 8 / k || (uint64_t)nt > SIZE_MAX / 8 / k)
        return QM_THIN_EOVERFLOW;
    if (!finite_vec(z, n * k) || !finite_vec(m, (int64_t)k * k)) return QM_THIN_EINVAL;
    for (int64_t i = 0; i < k; i++)
        for (int64_t j = 0; j < i; j++)
            if (m[i * k + j] != m[j * k + i]) return QM_THIN_EINVAL;
    return QM_THIN_OK;
}

static double quadratic(int k, const double *s, const double *m)
{
    double t = 0;
    for (int64_t j = 0; j < k; j++)
        for (int i = 0; i < k; i++) t += s[j] * m[j * k + i] * s[i];
    return t;
}

static void add_score(int k, double *s, const double *z, uint64_t b)
{
    for (int j = 0; j < k; j++) s[j] += b * z[j];
}

static int tail(uint64_t hits, uint64_t draws, int bad, uint64_t *ge, double *p)
{
    if (bad) return QM_THIN_ERANGE;
    *ge = hits;
    *p = (hits + 1.0) / (draws + 1.0);
    return QM_THIN_OK;
}

int32_t qm_conditional_pair_mc_v1(int64_t pairs, int32_t k, const uint64_t *y, const uint64_t *a,
                                  const double *z, const double *m, uint32_t gene, uint64_t seed,
                                  uint32_t split, uint64_t draws, int32_t nt, uint64_t *ge, double *p)
{
    if (!y || !a || pairs < 1) return QM_THIN_EINVAL;
    if (pairs > INT32_MAX / 2) return QM_THIN_EOVERFLOW;
    int rc = check_score(2 * pairs, k, z, m, draws, nt, ge, p);
    if (rc) return rc;
    int variable = 0;
    for (int64_t i = 0; i < 2 * pairs; i += 2) {
        if (a[i] > y[i] || a[i + 1] > y[i + 1]) return QM_THIN_EINVAL;
        if (y[i] != y[i + 1] && a[i] <= y[i + 1] && a[i + 1] <= y[i])
            for (int j = 0; j < k; j++) variable |= z[i * k + j] != z[(i + 1) * k + j];
    }
    if (!variable) return QM_THIN_ENOTEST;
    double *obs = calloc(k, sizeof(double));
    if (!obs) return QM_THIN_ENOMEM;
    for (int64_t i = 0; i < 2 * pairs; i++) add_score(k, obs, z + i * k, y[i] - a[i]);
    double t = quadratic(k, obs, m);
    free(obs);
    if (!isfinite(t)) return QM_THIN_ERANGE;
    uint64_t hits = 0;
    int bad = 0, oom = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(nt) reduction(+ : hits) reduction(| : bad, oom)
#endif
    {
        double *s = malloc(k * sizeof(double));
        oom = !s;
#ifdef _OPENMP
#pragma omp for
#endif
        for (uint64_t l = 0; l < draws; l++) {
            if (!s) continue;
            memset(s, 0, k * sizeof(double));
            rng r = stream(seed, 4, split, (uint32_t)l, gene);
            for (int64_t i = 0; i < 2 * pairs; i += 2) {
                int64_t h = i + (y[i] > y[i + 1]), j = i + (a[i] > a[i + 1]);
                uint64_t u = y[h], v = y[h ^ 1];
                int rev = crossed(&r, u, v, a[j], a[j ^ 1]) ^ (j != i);
                add_score(k, s, z + i * k, (rev ? v : u) - a[i]);
                add_score(k, s, z + (i + 1) * k, (rev ? u : v) - a[i + 1]);
            }
            double ref = quadratic(k, s, m);
            bad |= !isfinite(ref);
            /* Include ties separated only by floating-point reduction error. */
            hits += ref >= t - 64 * DBL_EPSILON * fmax(fabs(t), fabs(ref));
        }
        free(s);
    }
    return oom ? QM_THIN_ENOMEM : tail(hits, draws, bad, ge, p);
}

int32_t qm_allocation_mc_v1(int64_t n, int32_t groups, int32_t k, const int64_t *off, const uint64_t *b,
                            const uint64_t *w, uint64_t step, const double *z, const double *m,
                            uint32_t gene, uint64_t seed, uint32_t split, uint64_t draws, int32_t nt,
                            uint64_t *ge, double *p)
{
    if (!off || !b || !w || groups < 1 || groups > n) return QM_THIN_EINVAL;
    int rc = check_score(n, k, z, m, draws, nt, ge, p);
    if (rc) return rc;
    if (off[0] || off[groups] != n) return QM_THIN_EINVAL;
    int variable = 0;
    for (int g = 0; g < groups; g++) {
        if (off[g + 1] <= off[g] || off[g + 1] > n) return QM_THIN_EINVAL;
        uint64_t total = 0, mass = 0;
        int differs = 0;
        for (int64_t i = off[g]; i < off[g + 1]; i++) {
            if (!w[i]) return QM_THIN_EINVAL;
            if (UINT64_MAX - total < b[i] || UINT64_MAX - mass < w[i]) return QM_THIN_EOVERFLOW;
            total += b[i];
            mass += w[i];
            for (int j = 0; j < k; j++) differs |= z[i * k + j] != z[off[g] * k + j];
        }
        if (step && total > (UINT64_MAX - mass) / step) return QM_THIN_EOVERFLOW;
        variable |= total && differs;
    }
    if (!variable) return QM_THIN_ENOTEST;
    double *obs = calloc(k, sizeof(double));
    if (!obs) return QM_THIN_ENOMEM;
    for (int64_t i = 0; i < n; i++) add_score(k, obs, z + i * k, b[i]);
    double t = quadratic(k, obs, m);
    free(obs);
    if (!isfinite(t)) return QM_THIN_ERANGE;
    uint64_t hits = 0;
    int bad = 0, oom = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(nt) reduction(+ : hits) reduction(| : bad, oom)
#endif
    {
        double *s = malloc(k * sizeof(double));
        uint64_t *counts = malloc(n * sizeof(*counts));
        uint64_t *tree = malloc(n * sizeof(*tree));
        oom = !s || !counts || !tree;
#ifdef _OPENMP
#pragma omp for
#endif
        for (uint64_t l = 0; l < draws; l++) {
            if (!s || !counts || !tree) continue;
            rng r = stream(seed, 5, split, (uint32_t)l, gene);
            memset(s, 0, k * sizeof(double));
            memset(counts, 0, n * sizeof(*counts));
            for (int g = 0; g < groups; g++) {
                uint64_t total = 0, mass = 0;
                for (int64_t i = off[g]; i < off[g + 1]; i++) {
                    total += b[i];
                    mass += w[i];
                }
                if (!total) continue;
                /* Zero-based Fenwick tree. Prefix search exactly reproduces
                 * the ordered urn in O(log stratum size) per molecule. */
                int64_t width = off[g + 1] - off[g], bit = 1;
                while (bit <= width / 2) bit *= 2;
                memcpy(tree, w + off[g], width * sizeof(*tree));
                for (int64_t i = 0; i < width; i++) {
                    int64_t parent = i | (i + 1);
                    if (parent < width) tree[parent] += tree[i];
                }
                for (uint64_t j = 0; j < total; j++) {
                    uint64_t x = bounded(&r, mass);
                    int64_t pos = 0;
                    for (int64_t h = bit; h; h >>= 1) {
                        int64_t next = pos + h;
                        if (next <= width && x >= tree[next - 1]) {
                            x -= tree[next - 1];
                            pos = next;
                        }
                    }
                    counts[off[g] + pos]++;
                    if (step) {
                        for (int64_t i = pos; i < width; i |= i + 1) tree[i] += step;
                        mass += step;
                    }
                }
            }
            /* Identical reduction order for observed and simulated ties. */
            for (int64_t i = 0; i < n; i++) add_score(k, s, z + i * k, counts[i]);
            double ref = quadratic(k, s, m);
            bad |= !isfinite(ref);
            /* Include ties separated only by floating-point reduction error. */
            hits += ref >= t - 64 * DBL_EPSILON * fmax(fabs(t), fabs(ref));
        }
        free(s);
        free(counts);
        free(tree);
    }
    return oom ? QM_THIN_ENOMEM : tail(hits, draws, bad, ge, p);
}

int32_t qm_donor_sign_v1(int32_t n, const double *x, uint32_t gene, uint64_t seed, uint32_t split,
                         uint64_t draws, uint64_t *ge, double *p)
{
    if (n < 1 || !ge || !p || !finite_vec(x, n)) return QM_THIN_EINVAL;
    if (n < 2) return QM_THIN_ENOTEST;
    if (draws > UINT32_MAX || (!draws && n > 24)) return QM_THIN_ERANGE;
    double obs = 0, norm = 0;
    for (int i = 0; i < n; i++) {
        obs += x[i];
        norm += fabs(x[i]);
    }
    if (!isfinite(norm)) return QM_THIN_ERANGE;
    if (!norm) return QM_THIN_ENOTEST;
    /* Pin first sign by global symmetry of the absolute statistic. */
    uint64_t hits = 0, count = draws ? draws : UINT64_C(1) << (n - 1);
    for (uint64_t j = 0; j < count; j++) {
        rng r = stream(seed, 6, split, (uint32_t)j, gene);
        double sum = x[0];
        for (int i = 1; i < n; i++) {
            uint64_t sign = draws ? next64(&r) : j >> (i - 1);
            sum += (sign & 1) ? -x[i] : x[i];
        }
        hits += fabs(sum) >= fabs(obs) - 8 * DBL_EPSILON * n * norm;
    }
    if (draws) return tail(hits, draws, 0, ge, p);
    *ge = hits;
    *p = (double)hits / count;
    return QM_THIN_OK;
}

/* Regularised incomplete beta via modified Lentz continued fraction.
 * Evaluate the small tail directly; never subtract a tiny F tail from 1. */
static double nonzero(double x) { return fabs(x) < 1e-290 ? copysign(1e-290, x) : x; }

static double beta_lower(double a, double b, double x)
{
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    double c = 1, d = 1 / nonzero(1 - (a + b) * x / (a + 1)), h = d;
    for (int i = 1; i <= 10000; i++) {
        double u = a + 2 * i;
        double v = i * (b - i) * x / ((u - 1) * u);
        d = 1 / nonzero(1 + v * d);
        c = nonzero(1 + v / c);
        h *= c * d;
        v = -(a + i) * (a + b + i) * x / (u * (u + 1));
        d = 1 / nonzero(1 + v * d);
        c = nonzero(1 + v / c);
        h *= c * d;
        if (fabs(c * d - 1) < 8 * DBL_EPSILON)
            return exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log1p(-x) + log(h / a));
    }
    return NAN;
}

static double dot(int64_t n, const double *x, const double *y)
{
    double sum = 0;
    for (int64_t i = 0; i < n; i++) sum += x[i] * y[i];
    return sum;
}

static double scale_column(int64_t n, double *x)
{
    double scale = 0;
    for (int64_t i = 0; i < n; i++) scale = fmax(scale, fabs(x[i]));
    if (scale)
        for (int64_t i = 0; i < n; i++) x[i] /= scale;
    return dot(n, x, x);
}

int32_t qm_gaussian_partial_f_v1(int64_t n, int32_t p0, int32_t k, const double *b, const double *x0,
                                 const double *a, const double *z, double *f_stat, int32_t *df_num,
                                 int32_t *df_den, double *p)
{
    if (n < 1 || p0 < 0 || k < 1 || !f_stat || !df_num || !df_den || !p) return QM_THIN_EINVAL;
    int64_t base = (int64_t)p0 + (a != NULL), cols = base + k;
    if (n > INT32_MAX || cols > INT32_MAX || (uint64_t)n > SIZE_MAX / 8 / (cols + 1))
        return QM_THIN_EOVERFLOW;
    if (!finite_vec(b, n) || (p0 && !finite_vec(x0, n * p0)) || (a && !finite_vec(a, n)) ||
        !finite_vec(z, n * k))
        return QM_THIN_EINVAL;
    double *res = malloc(n * (cols + 1) * sizeof(double));
    if (!res) return QM_THIN_ENOMEM;
    /* A constant nuisance column absorbs reference shifts of both the
     * response and the other columns. Never centre a through-origin fit. */
    int intercept = -1;
    for (int j = 0; j < p0 && intercept < 0; j++) {
        if (!x0[j]) continue;
        int64_t i = 1;
        while (i < n && x0[i * p0 + j] == x0[j]) i++;
        if (i == n) intercept = j;
    }
    double norm = 0, added = 0, *q = res + n;
    int rank = 0, r0 = 0;
    /* Twice-reorthogonalised modified Gram-Schmidt. Accumulate added
     * projection lengths directly, avoiding RSS subtraction cancellation. */
    double tol = 64 * DBL_EPSILON * fmax(n, cols);
    for (int64_t col = 0; col < cols && rank < n; col++) {
        if (col == base) {
            /* The nuisance span may contain 1 without a constant column.
             * Test it before projecting the large response onto Q. */
            for (int64_t i = 0; i < n; i++) res[i] = 1;
            for (int j = 0; j < rank; j++) {
                double *u = q + n * j, w = dot(n, u, res);
                for (int64_t i = 0; i < n; i++) res[i] -= w * u[i];
            }
            if (dot(n, res, res) <= 1e-22 * n) intercept = 0;
            for (int64_t i = 0; i < n; i++)
                res[i] = intercept >= 0 ? b[i] - b[0] : b[i];
            if (!finite_vec(res, n)) {
                free(res);
                return QM_THIN_ERANGE;
            }
            norm = scale_column(n, res);
            for (int j = 0; j < rank; j++) {
                double *u = q + n * j, w = dot(n, u, res);
                for (int64_t i = 0; i < n; i++) res[i] -= w * u[i];
            }
        }
        double *v = q + n * rank;
        for (int64_t i = 0; i < n; i++)
            v[i] = col < p0 ? x0[i * p0 + col] : col < base ? a[i] : z[i * k + col - base];
        if (intercept >= 0 && col != intercept) {
            double first = v[0];
            for (int64_t i = 0; i < n; i++) v[i] -= first;
            if (!finite_vec(v, n)) {
                free(res);
                return QM_THIN_ERANGE;
            }
        }
        double orig = scale_column(n, v);
        for (int pass = 0; pass < 2; pass++)
            for (int j = 0; j < rank; j++) {
                double *u = q + n * j;
                double w = dot(n, u, v);
                for (int64_t i = 0; i < n; i++) v[i] -= w * u[i];
            }
        double len = sqrt(dot(n, v, v));
        if (len <= tol * sqrt(orig)) continue;
        for (int64_t i = 0; i < n; i++) v[i] /= len;
        rank++;
        if (col < base) {
            r0++;
            continue;
        }
        double projection = dot(n, v, res);
        for (int64_t i = 0; i < n; i++) res[i] -= projection * v[i];
        added += projection * projection;
    }
    double rss = rank > r0 ? dot(n, res, res) : 0;
    free(res);
    if (rank <= r0 || n <= rank || rss <= tol * tol * norm) return QM_THIN_ENOTEST;
    double u = (n - rank) * .5, v = (rank - r0) * .5;
    double prob = rss * (v + 1) < added * (u + 1) ? beta_lower(u, v, rss / (rss + added))
                                                  : 1 - beta_lower(v, u, added / (rss + added));
    if (!isfinite(prob)) return QM_THIN_ERANGE;
    *f_stat = (added / rss) * (u / v);
    *df_num = rank - r0;
    *df_den = (int32_t)n - rank;
    *p = fmin(1, fmax(prob, DBL_MIN));
    return QM_THIN_OK;
}

/* Block thinning. The grouping/dealing pass is shared across genes. */
typedef struct {
    int group, index;
    uint32_t id;
    double depth;
} thin_cell;

typedef struct {
    int start, end, arm, last;
    long double pilot_depth;
} thin_block;

static int by_depth(const void *a, const void *b)
{
    const thin_cell *x = a, *y = b;
    if (x->group != y->group) return x->group < y->group ? -1 : 1;
    if (x->depth != y->depth) return x->depth < y->depth ? -1 : 1;
    return (x->id > y->id) - (x->id < y->id);
}

static int by_intensity(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Compare uniform random bits with the binary expansion of p. For tiny
 * probabilities consume more bits only if the preceding digit matched. */
static uint32_t binomial_bits(rng *r, uint32_t n, double p)
{
    if (p >= 1) return n;
    uint32_t k = 0;
    double scaled = ldexp(p, 64);
    uint64_t threshold = (uint64_t)scaled;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t u = next64(r);
        if (u != threshold) {
            k += u < threshold;
            continue;
        }
        double rem = scaled - threshold;
        while (rem > 0) {
            double digit = ldexp(rem, 64);
            uint64_t t = (uint64_t)digit;
            u = next64(r);
            if (u != t) {
                k += u < t;
                break;
            }
            rem = digit - t;
        }
    }
    return k;
}

/* Keep cross-products within a block: separate pilots imply separate scales.
 * All repeats have the same K, including those with zero cross-products. */
typedef struct {
    long double excess, cross;
    int blocks;
} thin_moments;

static void add_block(thin_block b, const thin_cell *cells, const uint32_t *y, const double *mu,
                      double target, uint64_t seed, uint32_t gene, int repeats, thin_moments *unit)
{
    int k = 0;
    for (int i = b.start; i < b.end; i++)
        if ((i - b.start) % 3 && mu[i] >= target) k++;
    if (k < 8) return;
    unit->blocks++;
    for (int r = 0; r < repeats; r++) {
        long double s = 0, pairs = 0, factorial = 0;
        for (int i = b.start; i < b.end; i++) {
            if (!((i - b.start) % 3) || mu[i] < target) continue;
            rng state = stream(seed, 7, r, cells[i].id, gene);
            long double x = binomial_bits(&state, y[i], target / mu[i]);
            /* Incremental cross-products avoid subtracting two large squares. */
            pairs += 2 * s * x;
            s += x;
            factorial += x * (x - 1);
        }
        long double u = pairs / k / (k - 1);
        unit->excess += factorial / k - u;
        unit->cross += u;
    }
}

/* Use the same two-pass centred Welch calculation for observed and
 * permuted labels. An all-constant allocation has T=0 or +infinity. */
static double welch(const double *x, const int *label, int n0, int n1, qm_bimodality_result *out)
{
    long double ref = x[0], sums[2] = {0}, ss[2] = {0};
    double first[2] = {NAN, NAN};
    int variable[2] = {0};
    for (int i = 0; i < n0 + n1; i++) {
        int arm = label[i];
        if (isnan(first[arm])) first[arm] = x[i];
        variable[arm] |= x[i] != first[arm];
        sums[arm] += x[i] - ref;
    }
    if (!variable[0] && !variable[1]) {
        if (out) out->effect = first[1] - first[0];
        return first[1] == first[0] ? 0 : INFINITY;
    }
    sums[0] /= n0;
    sums[1] /= n1;
    for (int i = 0; i < n0 + n1; i++) {
        long double d = (x[i] - ref) - sums[label[i]];
        ss[label[i]] += d * d;
    }
    long double a = ss[0] / n0 / (n0 - 1), b = ss[1] / n1 / (n1 - 1);
    double delta = (double)(sums[1] - sums[0]);
    if (out) {
        out->effect = delta;
        if (a + b > 0)
            out->df = (double)((a + b) * (a + b) / (a * a / (n0 - 1) + b * b / (n1 - 1)));
    }
    return a + b > 0 ? fabs(delta) / sqrt((double)(a + b)) : delta ? INFINITY : 0;
}

static uint64_t allocations(int n, int k)
{
    uint64_t m = 1;
    for (int j = 1; j <= k && m <= 262144; j++)
        m = m * (n - k + j) / j;
    return m;
}

/* For balanced groups, total SS is fixed and within SS decreases with
 * squared mean difference. Thus Welch orders assignments exactly as the
 * absolute signed sum. Pin the first label and count both complements.
 * Exact balanced enumeration has depth at most 20. */
static uint64_t balanced_tail(const long double *x, int plus, int minus, long double sum,
                              long double cutoff)
{
    if (!plus || !minus) {
        for (int i = 0; i < plus + minus; i++)
            sum += plus ? x[i] : -x[i];
        return fabsl(sum) >= cutoff;
    }
    return balanced_tail(x + 1, plus - 1, minus, sum + *x, cutoff) +
           balanced_tail(x + 1, plus, minus - 1, sum - *x, cutoff);
}

static void permutation(const double *x, int *label, int *idx, uint64_t seed, uint32_t gene,
                        uint32_t draws, uint32_t h_stop, qm_bimodality_result *out)
{
    int a = out->n0, b = out->n1, n = a + b, k = a < b ? a : b;
    uint64_t ways = allocations(n, k);
    int mc = ways > 262144;
    out->monte_carlo = mc;
    out->assignments = mc ? draws : ways;
    if (!mc && a == b) {
        /* Centre before setting the tie tolerance. A common offset must
         * not turn a small, perfectly separating contrast into a tie. */
        long double centred[20], sum = 0, norm = 0;
        for (int i = 0; i < n; i++) {
            centred[i] = (long double)x[i] - x[0];
            sum += label[i] ? centred[i] : -centred[i];
            norm += fabsl(centred[i]);
        }
        long double cutoff = fabsl(sum) - 8 * n * LDBL_EPSILON * norm;
        out->hits = 2 * balanced_tail(centred + 1, k - 1, k, 0, cutoff);
        out->p_perm = (double)out->hits / ways;
        return;
    }
    double cutoff = out->statistic * (1 - 64 * DBL_EPSILON);
    for (uint64_t j = 0; j < out->assignments; j++) {
        /* Each MC draw starts from the same order, even after a shuffle. */
        if (mc || !j)
            for (int i = 0; i < n; i++)
                idx[i] = i;
        if (mc) {
            rng state = stream(seed, 8, 0, (uint32_t)j, gene);
            for (int i = 0; i < k; i++) {
                int pos = i + (int)bounded(&state, n - i);
                int tmp = idx[pos];
                idx[pos] = idx[i];
                idx[i] = tmp;
            }
        } else if (j) {
            int i = k - 1;
            while (idx[i] == n - k + i)
                i--;
            idx[i]++;
            for (++i; i < k; i++)
                idx[i] = idx[i - 1] + 1;
        }
        memset(label, 0, (size_t)n * sizeof(*label));
        for (int i = 0; i < k; i++)
            label[idx[i]] = 1;
        out->hits += welch(x, label, n - k, k, NULL) >= cutoff;
        if (mc && h_stop && out->hits == h_stop) {
            out->assignments = j + 1;
            out->p_perm = (double)h_stop / out->assignments;
            return;
        }
    }
    out->p_perm = (double)(out->hits + mc) / (out->assignments + mc);
}

static int thin_gene(int n, const thin_cell *cells, const thin_block *blocks, int nb,
                     const uint32_t *y, uint32_t gene, uint64_t seed, int repeats, uint32_t draws,
                     uint32_t h_stop, int minimum, qm_bimodality_result *out)
{
    *out = (qm_bimodality_result){.p_welch = 1,
                                  .p_perm = 1,
                                  .status = QM_THIN_ENOTEST,
                                  .effect = NAN,
                                  .df = NAN,
                                  .statistic = NAN};
    double *mu = malloc((size_t)n * sizeof(*mu)), *pool = malloc((size_t)n * sizeof(*pool));
    uint32_t *input = malloc((size_t)n * sizeof(*input));
    int *label = malloc((size_t)nb * sizeof(*label)), *idx = malloc((size_t)nb * sizeof(*idx));
    int rc = QM_THIN_ENOMEM;
    if (!mu || !pool || !input || !label || !idx) goto done;
    int count = 0;
    for (int j = 0; j < nb; j++) {
        thin_block b = blocks[j];
        long double sum = 0;
        for (int64_t i = b.start; i < b.end; i += 3)
            sum += y[cells[i].index];
        long double rate = sum / b.pilot_depth;
        for (int i = b.start; i < b.end; i++) {
            if (!((i - b.start) % 3)) continue;
            mu[i] = (double)(rate * cells[i].depth);
            if (!isfinite(mu[i])) {
                rc = QM_THIN_ERANGE;
                goto done;
            }
            pool[count++] = mu[i];
        }
    }
    /* Linear interpolation at the pooled 15th percentile. Reuse pool for
     * unit scores only after freezing the target. */
    qsort(pool, count, sizeof(*pool), by_intensity);
    int64_t q = 3LL * (count - 1);
    double target = pool[q / 20] + (q % 20) / 20.0 * (pool[q / 20 + 1] - pool[q / 20]);
    /* Reusing raw counts across draws induces stronger dependence where
     * retention is high. First thin to a common pilot-based ceiling (upper
     * order statistic at 25%), once per cell. Each subsequent draw still
     * has marginal retention target / mu. No shared stage for one draw. */
    double cap = repeats == 1 ? INFINITY : pool[count / 4];
    out->mu_star = target;
    out->mu_cap = cap;
    rc = QM_THIN_OK;
    if (target < .25) goto done;
    int units = 0;
    thin_moments unit = {0};
    for (int j = 0; j < nb; j++) {
        thin_block b = blocks[j];
        for (int i = b.start; i < b.end; i++) {
            if (!((i - b.start) % 3)) continue;
            /* Include predictions tied to the target up to roundoff,
             * even when the same depths are expressed in different units. */
            if (mu[i] < target && target - mu[i] <= 8 * DBL_EPSILON * target)
                mu[i] = target;
            if (mu[i] < target) continue;
            input[i] = y[cells[i].index];
            if (mu[i] > cap) {
                rng common = stream(seed, 9, 0, cells[i].id, gene);
                input[i] = binomial_bits(&common, input[i], cap / mu[i]);
                mu[i] = cap;
            }
        }
        add_block(b, cells, input, mu, target, seed, gene, repeats, &unit);
        if (!blocks[j].last) continue;
        /* Equal block and draw weights cancel in the ratio. Apply the
         * denominator guard once to the mean, before transforming. */
        if (unit.cross > 0.02L * unit.blocks * repeats) {
            label[units] = blocks[j].arm;
            if (label[units])
                out->n1++;
            else
                out->n0++;
            out->n_blocks += unit.blocks;
            pool[units++] = asinh((double)(unit.excess / unit.cross));
        }
        unit = (thin_moments){0};
    }
    if (out->n0 < minimum || out->n1 < minimum) goto done;
    double t = welch(pool, label, out->n0, out->n1, out);
    out->statistic = t;
    if (!isfinite(out->df)) {
        /* No model tail for two constant arms. Distinct constants still
         * define a permutation test, with infinite observed statistic. */
        if (isinf(t)) {
            permutation(pool, label, idx, seed, gene, draws, h_stop, out);
            out->status = QM_THIN_OK;
        }
        goto done;
    }
    double a = out->df / 2, z = out->df / (out->df + t * t);
    double p = z < (a + 1) / (a + 2.5) ? beta_lower(a, .5, z)
                                       : 1 - beta_lower(.5, a, t * t / (out->df + t * t));
    if (!isfinite(p)) {
        rc = QM_THIN_ERANGE;
        goto done;
    }
    out->p_welch = fmin(1, fmax(0, p));
    permutation(pool, label, idx, seed, gene, draws, h_stop, out);
    out->status = QM_THIN_OK;
done:
    free(input);
    free(mu);
    free(pool);
    free(label);
    free(idx);
    return rc;
}

int32_t qm_thinned_bimodality_v1(int32_t n, int32_t ng, const uint32_t *counts, const double *depth,
                                 const int32_t *arm, const int32_t *donor, const uint32_t *ci,
                                 const uint32_t *gi, uint64_t seed, int32_t repeats, uint32_t draws,
                                 int32_t threads, qm_bimodality_result *out)
{
    return qm_thinned_bimodality_bc_v1(n, ng, counts, depth, arm, donor, ci, gi, seed, repeats,
                                       draws, 20u, threads, out);
}

int32_t qm_thinned_bimodality_bc_v1(int32_t n, int32_t ng, const uint32_t *counts, const double *depth,
                                 const int32_t *arm, const int32_t *donor, const uint32_t *ci,
                                 const uint32_t *gi, uint64_t seed, int32_t repeats, uint32_t draws,
                                 uint32_t h_stop, int32_t threads, qm_bimodality_result *out)
{
    if (!counts || !depth || !arm || !out || n < 1 || ng < 1 || repeats < 1 || !draws ||
        threads < 1 || threads > 1024)
        return QM_THIN_EINVAL;
    if ((uint64_t)n * ng > SIZE_MAX / sizeof(*counts) ||
        (uint64_t)n > SIZE_MAX / sizeof(thin_cell) || (uint64_t)n > SIZE_MAX / sizeof(thin_block) ||
        (uint64_t)ng > SIZE_MAX / sizeof(*out))
        return QM_THIN_EOVERFLOW;
    int rc = ids(ci, n);
    if (rc || (rc = ids(gi, ng))) return rc;
    thin_cell *order = malloc((size_t)n * sizeof(*order)),
              *cells = malloc((size_t)n * sizeof(*cells));
    thin_block *blocks = malloc((size_t)n * sizeof(*blocks));
    rc = QM_THIN_ENOMEM;
    if (!order || !cells || !blocks) goto done;
    rc = QM_THIN_EINVAL;
    for (int i = 0; i < n; i++) {
        if (!isfinite(depth[i]) || depth[i] <= 0 || arm[i] < 0 || arm[i] > 1 ||
            (donor && (donor[i] < 0 || donor[i] >= n)))
            goto done;
        order[i] = (thin_cell){donor ? donor[i] : arm[i], i, ci[i], depth[i]};
    }
    qsort(order, n, sizeof(*order), by_depth);
    int nb = 0, pos = 0, groups[2] = {0};
    for (int lo = 0, hi; lo < n; lo = hi) {
        int a = arm[order[lo].index];
        for (hi = lo + 1; hi < n && order[hi].group == order[lo].group; hi++)
            if (arm[order[hi].index] != a) goto done;
        /* Aim for at least 96 pilot and 192 inference cells per block.
         * A smaller donor stays intact. Without donors each of the twelve
         * depth-balanced blocks per arm is itself an inference unit. */
        int m = donor ? (hi - lo) / 288 : 12;
        if (!m) m = 1;
        if (hi - lo < 24 * m) goto done;
        groups[a]++;
        for (int j = 0; j < m; j++) {
            int start = pos;
            long double pilot = 0;
            for (int64_t i = lo + j; i < hi; i += m) {
                if ((pos - start) % 3 == 0) pilot += order[i].depth;
                cells[pos++] = order[i];
            }
            if (!isfinite(pilot)) goto done;
            blocks[nb++] = (thin_block){start, pos, a, !donor || j == m - 1, pilot};
        }
    }
    if (!groups[0] || !groups[1]) goto done;
    rc = QM_THIN_OK;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads) reduction(min : rc)
#endif
    for (int g = 0; g < ng; g++) {
        int err = thin_gene(n, cells, blocks, nb, counts + (size_t)g * n, gi[g], seed, repeats,
                            draws, h_stop, donor ? 2 : 6, out + g);
        if (err < rc) rc = err;
    }
done:
    free(order);
    free(cells);
    free(blocks);
    return rc;
}
